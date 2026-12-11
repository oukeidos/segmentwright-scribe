"""Contiguous FireRed DP planning and one offline Cohere worker per cache miss."""

import hashlib
import json
import re
import sys
import wave
from dataclasses import asdict

from ..chunking import ChunkPlannerConfig, plan_chunks
from ..local.runtime import atomic_json, supported
from ..media import hash_file, normalize_to_wav, require_ffmpeg
from ..transcript_chunks import write_transcript_chunks
from ..vad import FireRedVadBackend
from . import runtime
from .contract import SAMPLE_RATE, validate_bounds, validate_result


def clean(text):
    return "\n".join(s.strip() for s in re.split(r"(?<=[.!?。！？])\s*|\n+", text) if s.strip())


def run(config):
    supported()
    require_ffmpeg()
    directory = runtime.load_installation()
    output = config.artifacts_dir
    audio = output / "source.wav"
    normalize_to_wav(config.input_path, audio)
    with wave.open(str(audio), "rb") as source:
        if source.getnchannels() != 1 or source.getframerate() != SAMPLE_RATE:
            raise ValueError("Expected mono 16 kHz input")
        samples = source.getnframes()
    source_id = hash_file(audio)
    vad = FireRedVadBackend(model_dir=directory / "vad", device="cuda")
    try:
        speech = vad.detect(audio)
    finally:
        vad.close()
    atomic_json(output / "vad.json", asdict(speech))
    planner = ChunkPlannerConfig(
        target_chunk_sec=config.target_chunk_sec,
        max_chunk_sec=config.max_chunk_sec,
        min_chunk_sec=config.min_retry_split_sec,
    )
    plan = plan_chunks(
        duration_sec=samples / SAMPLE_RATE,
        speech_segments=speech.speech_segments,
        source_id=source_id,
        config=planner,
    )
    bounds = [[c.start_sample, c.end_sample] for c in plan.chunks]
    validate_bounds(bounds, samples)
    if any(b - a > round(planner.max_chunk_sec * SAMPLE_RATE) for a, b in bounds):
        raise ValueError("Cohere plan exceeds configured maximum")
    atomic_json(
        output / "chunk_plan.json",
        dict(
            bounds=bounds,
            planner=asdict(planner),
            forced_count=plan.forced_count,
            sample_rate=SAMPLE_RATE,
        ),
    )
    metadata = dict(
        producer="segmentwright-scribe",
        backend="cohere",
        preset="cohere",
        policy=runtime.POLICY,
        runtime_profile=runtime.profile(),
        source_id=source_id,
        model=runtime.MODEL_REPO,
        revision=runtime.MODEL_REVISION,
        batch_size=config.cohere_batch_size,
        precision="bfloat16",
        beta=True,
        timing="audio_chunk_boundaries",
    )
    key = dict(**metadata, bounds=bounds, planner=asdict(planner), language=config.language)
    fingerprint = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    cache = config.cache_dir / "cohere_transcripts" / f"{fingerprint}.json"
    hit = config.cache_enabled and cache.is_file()
    if hit:
        cached = json.loads(cache.read_text())
        if cached.get("key") != key:
            raise ValueError("Cohere cache key mismatch")
        result = cached["result"]
    else:
        print(
            f"Cohere: transcribing {len(bounds)} chunks (batch {config.cohere_batch_size})...",
            file=sys.stderr,
        )
        job = dict(
            audio=str(audio),
            bounds=bounds,
            language=config.language,
            batch_size=config.cohere_batch_size,
        )
        result = runtime.invoke(directory, job, output, config.timeout_sec or 3600)
    validate_result(result, len(bounds))
    if config.cache_enabled and not hit and not result["unresolved"]:
        atomic_json(cache, dict(key=key, result=result))
    atomic_json(output / "raw_transcript.json", result["raw"])
    atomic_json(
        output / "recovery.json", dict(attempts=result["recovery"], unresolved=result["unresolved"])
    )
    for attempt in result["recovery"]:
        if attempt["warnings"] or attempt["reject"]:
            details = attempt["reject"] or attempt["warnings"]
            action = "kept original" if attempt["reject"] else "accepted retry"
            print(
                f"Cohere: chunk {attempt['chunk']} {action} ({', '.join(details)})", file=sys.stderr
            )
    if result["unresolved"]:
        print(
            f"Cohere warning: repetition or limit in chunks {result['unresolved']}",
            file=sys.stderr,
        )
    chunks = [
        dict(
            id=f"chunk_{i}",
            start=a / SAMPLE_RATE,
            end=b / SAMPLE_RATE,
            text=clean(text),
            source="cohere-local",
        )
        for i, ((a, b), text) in enumerate(zip(bounds, result["texts"], strict=True), 1)
    ]
    empty = [c["id"] for c in chunks if not c["text"]]
    if empty:
        print(f"Cohere warning: empty chunks {empty}", file=sys.stderr)
    metadata.update(cache_hit=hit, unresolved=result["unresolved"])
    write_transcript_chunks(
        config.output_path, language=config.language, metadata=metadata, chunks=chunks
    )
    atomic_json(
        output / "run_summary.json",
        dict(
            **metadata,
            status="warning" if result["unresolved"] else "success",
            duration_sec=samples / SAMPLE_RATE,
            chunk_count=len(bounds),
            forced_count=plan.forced_count,
            empty_chunks=empty,
            retries=len(result["recovery"]),
            worker=result["stats"] if not hit else None,
            cache_fingerprint=fingerprint,
        ),
    )
