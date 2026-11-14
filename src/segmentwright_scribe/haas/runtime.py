"""Independent, pinned Haas installation; the existing local runtime is untouched."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

from ..local.runtime import atomic_json, digest, execute, home, supported

PACKAGE = Path(__file__).parent
MODEL_REPO = "third-intelligence/Haas-ja-v1.0"
MODEL_REVISION = "660728d39019e5e065046154beca44ac9a66a540"
MODEL_FILE = "Haas-ja-v1.0.nemo"
MODEL_SHA256 = "c6ed38698300a371a86eadab4b56d5458f47623f7fc4a5f1e938b5adbe8458aa"
VAD_REVISION = "7990aaccc6b7aec1e527743bd30201f2c4a03b8c"
POLICY = "haas-ja-nemotron-b2-v1"
DIAR_REPO = "nvidia/Nemotron-3-Diarization"
DIAR_REVISION = "52a432672732425e4c19765b9fec9b5810e6f4ba"
DIAR_FILES = {
    "config.json": "dd795ec07ffa09acf18d231aa3fa8642aa5c521760953754e02559a7413b6873",
    "processor_config.json": "91726746788a024a2f0f2f699a6c3667f0d74e6a0e9288fc44fe3018e23af68e",
    "model.safetensors": "c074d86335b3b794f8fa5edc25594558f128bdb3914d27806a3a5a2e44963cb6",
}
INSTALL_HINT = "segmentwright-scribe local install --preset haas-ja"


def bundle_files() -> list[Path]:
    return sorted(p for p in PACKAGE.rglob("*") if p.is_file() and "__pycache__" not in p.parts)


def profile() -> str:
    import hashlib

    hashes = {str(p.relative_to(PACKAGE)): digest(p) for p in bundle_files()}
    for name in ("chunking.py", "vad.py"):
        hashes[name] = digest(PACKAGE.parent / name)
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:20]


def root() -> Path:
    return home() / "haas-ja"


def load_installation() -> dict:
    active = root() / "active.json"
    if not active.is_file():
        raise RuntimeError(f"Haas runtime is not installed. Run: {INSTALL_HINT}")
    data = json.loads(active.read_text())
    if data.get("profile") != profile():
        raise RuntimeError(f"Haas runtime is outdated. Run: {INSTALL_HINT}")
    directory = Path(data["directory"])
    if not directory.resolve().is_relative_to((root() / "installs").resolve()):
        raise RuntimeError("Invalid Haas installation path")
    manifest = directory / "manifest.json"
    if digest(manifest) != data["manifest_sha256"]:
        raise RuntimeError(f"Damaged Haas manifest. Run: {INSTALL_HINT}")
    result = json.loads(manifest.read_text())
    if result["profile"] != data["profile"] or result["directory"] != str(directory):
        raise RuntimeError("Haas manifest identity mismatch")
    if not (directory / "runtime/.venv/bin/python").is_file():
        raise RuntimeError(f"Missing Haas worker environment. Run: {INSTALL_HINT}")
    for name, expected in result["files"].items():
        path = directory / name
        if not path.resolve().is_relative_to(directory.resolve()) or digest(path) != expected:
            raise RuntimeError(f"Haas integrity check failed: {name}")
    return result


def probe(installation: dict, output: Path) -> dict:
    directory = Path(installation["directory"])
    result = output / "haas-probe.json"
    execute(
        [
            str(directory / "runtime/.venv/bin/python"),
            "-I",
            str(directory / "worker.py"),
            "--probe",
            installation["model_path"],
            str(result),
        ],
        log=output / "haas-probe.log",
        timeout=300,
    )
    return json.loads(result.read_text())


def install() -> dict:
    supported()
    from huggingface_hub import hf_hub_download

    from ..model_download import locked_file

    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError(f"uv is required. Install uv, then run {INSTALL_HINT}")
    root().mkdir(parents=True, exist_ok=True)
    with locked_file(root() / "install.lock"):
        expected = profile()
        directory = root() / "installs" / f"{expected}-{uuid.uuid4().hex}"
        directory.mkdir(parents=True)
        try:
            print("Installing isolated Haas runtime (Python 3.13, CUDA/NeMo).", file=sys.stderr)
            shutil.copytree(PACKAGE / "vendor", directory / "runtime")
            shutil.copy2(PACKAGE / "worker.py", directory / "worker.py")
            shutil.copy2(PACKAGE / "contract.py", directory / "contract.py")
            execute(
                [
                    uv,
                    "sync",
                    "--project",
                    str(directory / "runtime"),
                    "--python",
                    "3.13",
                    "--frozen",
                    "--no-dev",
                ],
                log=directory / "install.log",
                offline=False,
            )
            model_dir = directory / "models"
            model_dir.mkdir()
            cached = Path(hf_hub_download(MODEL_REPO, MODEL_FILE, revision=MODEL_REVISION))
            if digest(cached) != MODEL_SHA256:
                raise RuntimeError("Haas weight checksum does not match pinned revision")
            shutil.copy2(cached, model_dir / MODEL_FILE)
            diar_dir = model_dir / "diarization"
            diar_dir.mkdir()
            for name, checksum in DIAR_FILES.items():
                cached = hf_hub_download(DIAR_REPO, name, revision=DIAR_REVISION)
                if digest(Path(cached)) != checksum:
                    raise RuntimeError(f"Unexpected Nemotron checksum for {name}")
                shutil.copy2(cached, diar_dir / name)
            vad_dir = model_dir / "VAD"
            vad_dir.mkdir()
            for name in ("model.pth.tar", "cmvn.ark"):
                cached = hf_hub_download(
                    "FireRedTeam/FireRedVAD", f"VAD/{name}", revision=VAD_REVISION
                )
                shutil.copy2(cached, vad_dir / name)
            paths = [directory / "worker.py", directory / "contract.py"]
            paths += [
                directory / "runtime" / p.relative_to(PACKAGE / "vendor")
                for p in bundle_files()
                if p.is_relative_to(PACKAGE / "vendor")
            ]
            paths += [p for p in model_dir.rglob("*") if p.is_file()]
            installation = {
                "profile": expected,
                "directory": str(directory),
                "policy": POLICY,
                "model_repo": MODEL_REPO,
                "model_revision": MODEL_REVISION,
                "model_path": str(model_dir / MODEL_FILE),
                "diar_path": str(diar_dir),
                "vad_path": str(vad_dir),
                "vad_revision": VAD_REVISION,
                "files": {str(p.relative_to(directory)): digest(p) for p in paths},
            }
            installation["probe"] = probe(installation, directory)
            if profile() != expected:
                raise RuntimeError("Package changed during installation; reinstall Haas")
            atomic_json(directory / "manifest.json", installation)
            atomic_json(
                root() / "active.json",
                {
                    "profile": expected,
                    "directory": str(directory),
                    "manifest_sha256": digest(directory / "manifest.json"),
                },
            )
            return {
                "status": "ready",
                "preset": "haas-ja",
                "home": str(root()),
                "profile": expected,
                "probe": installation["probe"],
            }
        except BaseException:
            print(
                f"Haas install failed; previous activation unchanged. Logs: {directory}",
                file=sys.stderr,
            )
            raise


def doctor() -> dict:
    supported()
    installation = load_installation()
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("ffmpeg and ffprobe must be available on PATH")
    with tempfile.TemporaryDirectory(prefix="scribe-haas-doctor-") as directory:
        checks = probe(installation, Path(directory))
    return {
        "status": "ready",
        "preset": "haas-ja",
        "profile": installation["profile"],
        "checks": checks,
        "free_disk_bytes": shutil.disk_usage(root()).free,
    }
