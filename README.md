# Segmentwright Scribe

Segmentwright Scribe is a companion tool for Segmentwright: it transcribes audio
or video into JSON that Segmentwright uses to create subtitles.

Scribe splits audio with FireRedVAD and sends the chunks to OpenRouter, using
`microsoft/mai-transcribe-2.5` by default. It runs independently during transcription;
then you pass the resulting JSON to Segmentwright with `--transcript`.

## Setup

You need:

- `uv` and Python 3.12 (`uv` can manage Python for you).
- `ffmpeg` and `ffprobe` on `PATH`.
- An OpenRouter API key for cloud transcription. [Local presets](#optional-local-transcription-beta) need network access for initial installation only.
- A separate Segmentwright installation for the subtitle step.

Run these commands from the Scribe repository directory:

```bash
uv sync
uv run segmentwright-scribe --help
uv run segmentwright-scribe --version
```

On Ubuntu, install the media tools with `sudo apt install ffmpeg`.

Set your API key for the current shell:

```bash
export OPENROUTER_API_KEY=sk-or-v1-your-key-here
```

For persistent configuration, create `~/.segmentwright-scribe/.env` containing:

```dotenv
OPENROUTER_API_KEY=sk-or-v1-your-key-here
```

Keep the file private with `chmod 600 ~/.segmentwright-scribe/.env`. The shell
variable takes priority over the file. Use `--env-file` to choose another file or
`--openrouter-api-key-env` to change the variable name. API key values are not
accepted as CLI arguments.

## Transcribe

Pass an input media file and an output `.json` path. Japanese is the default:

```bash
uv run segmentwright-scribe input.mp4 transcript_chunks.json
```

For English:

```bash
uv run segmentwright-scribe input.webm transcript_chunks.json --language en
```

Supported inputs: `.mp4`, `.mkv`, `.mov`, `.webm`, `.mp3`, `.m4a`, and `.wav`.
Add `--verbose` for progress details and `--overwrite` to replace an existing output.

To keep diagnostics and cache in predictable locations:

```bash
uv run segmentwright-scribe input.mp4 runs/example/transcript_chunks.json \
  --artifacts runs/example/artifacts \
  --cache-dir runs/example/cache \
  --verbose
```

Cache is enabled by default and is temporary unless `--artifacts` or `--cache-dir`
is specified. Reuse the same `--cache-dir` across runs to reuse
cached transcripts, or add `--no-cache` to request fresh transcriptions.

Use `--model MODEL_ID` to choose an OpenRouter audio-input model. Scribe checks
server metadata and automatically selects the API:

- **ASR models:** transcription API, without a prompt.
- **Multimodal LLMs:** chat API, with Segmentwright's English/Japanese plain
  transcription prompt bundled in Scribe.

Model discovery requires network access, including when using cached transcripts.

Use `--preset NAME` for model-specific transcription and line breaks:

| Preset | Output |
| --- | --- |
| `mai-transcribe-2.5` | MAI-Transcribe 2.5 verbatim transcription with profanity preserved, one line per server segment. |
| `astra` | GPT-6.3 Astra subtitle lines split at speaker changes and natural phrase boundaries. |
| `scribe-v2` | Original text with newlines at speaker changes. |
| `qwen-audio-3.1-asr-flash` | Plain ASR text. A chunk that returns HTTP 400 `ASR_RESPONSE_HAVE_NO_WORDS` keeps its timestamps and has empty text. |
| `qwen-3.8-omni-flash` | Subtitle-style lines, preserving returned text and line breaks. |

```bash
uv run segmentwright-scribe --list-presets
uv run segmentwright-scribe input.mp4 output.json --preset mai-transcribe-2.5 --language ja
uv run segmentwright-scribe input.mp4 output.json --preset astra --language ja
```

`--preset` and `--model` are mutually exclusive. Omitting both uses MAI without
preset options. Segmentwright handles further splitting and alignment.

## Create Subtitles with Segmentwright

Pass the JSON and the **same media file** to your Segmentwright installation.
Replace the paths below with your own:

```bash
uv run --project /path/to/segmentwright \
  segmentwright /path/to/input.mp4 /path/to/output.srt \
  --transcript /path/to/transcript_chunks.json \
  --language ja \
  --preset cheaper-candidate \
  --segmentation resegmentation \
  --resegmentation-model gemma4:12b \
  --resegmentation-prompt medium
```

Use `--language en` for English. The preset and resegmentation options are an
example; choose settings and a model available in your Segmentwright installation.
Add `--overwrite` when replacing an existing subtitle file.

## Local Voice Detection

FireRedVAD finds speech and plans chunks locally before OpenRouter transcribes them.
The default target and maximum chunk lengths are both 180 seconds.

Model files are downloaded automatically when the model directory is absent:

```text
~/.cache/segmentwright-scribe/FireRedVAD/VAD
```

Use `--firered-vad-model-dir DIR` for an existing model directory, or
`--no-firered-vad-auto-download` to disable downloads. The directory must contain
`model.pth.tar` and `cmvn.ark`.

`--device auto`, `cpu`, or `cuda` selects the device for FireRedVAD only.
Transcription runs remotely on OpenRouter.

## Outputs

The requested output uses the `segmentwright.transcript_chunks.v1` schema.
By default, intermediate audio, diagnostic JSON, and transcript cache are created
in a system temporary directory and deleted after success, failure, or Ctrl+C.
Only the requested output JSON remains; downloaded VAD models remain available
for reuse. Use `--artifacts PATH` to preserve work files at that path, or
`--cache-dir PATH` to preserve only the transcript cache. Temporary artifact paths
are recorded as `null` in the final JSON. Forced termination (such as SIGKILL) or
power loss can leave temporary files behind. On the next run, app-marked temporary
directories created at least 24 hours ago are removed from the system temporary
directory. Age is measured from the creation timestamp stored in the marker, not
file modification times. Unmarked directories, symlinks, and explicitly selected
artifact/cache paths are excluded.

The work directory contains:

| File or directory | Contents |
| --- | --- |
| `run_config.json`, `media.json` | Run settings and media information. |
| `vad.json`, `chunk_manifest.json` | Speech regions and planned chunks. |
| `source.wav`, `chunks/` | Normalized audio and audio chunks. |
| `openrouter_calls/` | Request metadata, responses, available usage, timing, retries, and empty-transcript status. |
| `transcript_chunks.json`, `run_summary.json` | Transcript copy and run summary. |
| `errors.json` | Pipeline failure details, when a run fails. |
| `cache/` | Cached transcripts, unless `--cache-dir` points elsewhere. |

The CLI rejects missing or unsupported inputs, output paths without `.json`,
and existing outputs unless `--overwrite` is set. Input and output must differ;
`--artifacts` cannot equal the output path. The cache directory cannot equal,
contain, or be inside the output path.

## CLI Options

Usage: `segmentwright-scribe INPUT OUTPUT [OPTIONS]`.
`--help` and `--version` work without inputs or an API key.

| Flag | Default | Description |
| --- | --- | --- |
| `--version` | — | Print the installed package version and exit. No inputs or API key required. |
| `--language {en,ja}` | `ja` | Language hint sent to the ASR model. |
| `--preset PRESET` | None | Model-specific transcription options and line formatting; excludes `--model`. |
| `--list-presets` | — | List available presets and exit. |
| `--model MODEL` | `microsoft/mai-transcribe-2.5` | OpenRouter audio-input model ID; route discovered automatically. |
| `--artifacts ARTIFACTS` | Temporary directory, deleted after the run | Preserve run artifacts at this path. |
| `--env-file ENV_FILE` | `~/.segmentwright-scribe/.env` | Dotenv file used after process environment lookup. |
| `--openrouter-api-key-env NAME` | `OPENROUTER_API_KEY` | Environment variable name containing the OpenRouter API key. |
| `--openrouter-base-url URL` | `https://openrouter.ai/api/v1` | OpenRouter API base URL. |
| `--target-chunk-sec SECONDS` | `180.0` | Preferred chunk duration. |
| `--max-chunk-sec SECONDS` | `180.0` | Hard maximum chunk duration before forced splitting. |
| `--min-retry-split-sec SECONDS` | `30.0` | Minimum duration considered for fallback chunk splitting. |
| `--firered-vad-model-dir DIR` | `~/.cache/segmentwright-scribe/FireRedVAD/VAD` | FireRedVAD model directory. |
| `--no-firered-vad-auto-download` | `False` | Fail if FireRedVAD files are missing. |
| `--device {auto,cuda,cpu}` | `auto` | Device used by FireRedVAD. |
| `--timeout-sec SECONDS` | `None` | Per-request OpenRouter timeout. If omitted, the timeout is computed per chunk. |
| `--max-request-retries N` | `3` | Retry count for transient OpenRouter failures. |
| `--cache-dir DIR` | `<artifacts>/cache` | Transcript cache directory. |
| `--no-cache` | `False` | Disable transcript cache reads and writes. |
| `--overwrite` | `False` | Allow replacing an existing `OUTPUT` file. |
| `--verbose` | `False` | Print progress details to stderr. |

## Troubleshooting

| Problem | Fix |
| --- | --- |
| API key not found | Set `OPENROUTER_API_KEY` in the shell or `.env` file. If you changed the variable name, use that name in both places. |
| `ffmpeg` or `ffprobe` missing | Install FFmpeg and check that both commands are on `PATH`. |
| Output already exists | Choose a new path or add `--overwrite`. |
| Unsupported input | Convert to one of the supported formats listed above. |
| FireRedVAD download fails | Check network access or supply a complete local model directory. For a partial download, remove the incomplete directory and retry. |
| `uv` cache permission error | Prefix the command with `UV_CACHE_DIR=/tmp/segmentwright-scribe-uv-cache`. |

## Development

```bash
uv sync --extra dev
uv run pytest
uv run ruff check
```

The release version is defined in `pyproject.toml` (`project.version`).
Python's `segmentwright_scribe.__version__` and CLI `--version` read the installed
package metadata. After a version change, run `uv lock` and `uv sync --extra dev`;
leave generated lock and package metadata files to those tools.

See [CHANGELOG.md](CHANGELOG.md) for releases and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party components and licenses.

## License

Segmentwright Scribe is licensed under the [MIT License](LICENSE).
Copyright (c) 2026 oukeidos.

Third-party dependencies, model files, and external tools retain their own
licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Optional local transcription (beta)

Local presets run offline without an API key. They require Linux x86_64,
an NVIDIA CUDA GPU, `uv`, `ffmpeg`, and `ffprobe`. Installation downloads
isolated worker environments and model weights; Haas and Cohere require native BF16 support.

| Preset         | Languages         | Transcription |
| -------------- | ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `granite` | English, Japanese | `ibm-granite/granite-speech-5.0-470m-turboctc` with FireRed VAD chunks up to 20 seconds, 10 seconds of context on each side, and selective same-model retries for speech gaps and empty chunks. |
| `haas-ja`      | Japanese          | `third-intelligence/Haas-ja-v1.0` full transcription with `nvidia/Nemotron-3-Diarization` speaker-turn chunks and FireRedVAD splits for long turns (target 25s, maximum 29.5s), BF16 and batch 4. |
| `cohere`       | English, Japanese | `CohereLabs/cohere-transcribe-2.0` with FireRedVAD, independent chunks, BF16 and batch 8. Long repetitions trigger one retry whose text becomes the final transcript for that chunk. |

All local presets use `FireRedTeam/FireRedVAD` for voice activity detection.

The `local install` and `local doctor` commands default to `granite` when you omit `--preset`.

```bash
# Granite
segmentwright-scribe local install --preset granite
segmentwright-scribe local doctor --preset granite
segmentwright-scribe input.mp4 transcript.json --preset granite --language ja

# Cohere Transcribe 2.0
segmentwright-scribe local install --preset cohere
segmentwright-scribe local doctor --preset cohere
segmentwright-scribe input.mp4 transcript.json --preset cohere --language en

# Haas Japanese
segmentwright-scribe local install --preset haas-ja
segmentwright-scribe local doctor --preset haas-ja
segmentwright-scribe input.mp4 transcript.json --preset haas-ja --language ja
```

Re-run the Haas install command to upgrade an existing runtime. Pass `--no-haas-speaker-split` to use the FireRedVAD-only planner.

If GPU memory is limited, use `--haas-batch-size 1` for Haas or
`--cohere-batch-size 1` for Cohere.

All local presets produce transcript chunks. Segmentwright handles subtitle
segmentation and alignment. Use `--artifacts DIR` to keep diagnostic files
and `--cache-dir DIR` to reuse transcripts.

Models and workers default to `~/.local/share/segmentwright-scribe/local`
(or `$XDG_DATA_HOME/segmentwright-scribe/local`). Override this with
`SEGMENTWRIGHT_SCRIBE_LOCAL_HOME`; keep job files outside that directory.
