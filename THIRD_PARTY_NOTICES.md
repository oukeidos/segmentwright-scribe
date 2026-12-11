# Third-Party Notices

Segmentwright Scribe uses the third-party projects listed below. Their code,
model files, names, and trademarks belong to their respective owners.

This document identifies direct dependencies, development tools, and external
components. Dependency declarations are maintained in `pyproject.toml`, and
resolved package versions are recorded in `uv.lock`. License identifiers below
were checked against the installed distributions on September 8, 2026.

## Python Runtime Dependencies

| Package | Project | Declared license | Purpose |
| --- | --- | --- | --- |
| `fireredvad` | [FireRedTeam/FireRedVAD](https://github.com/FireRedTeam/FireRedVAD) | Apache-2.0 | Voice activity detection. |
| `huggingface-hub` | [Hugging Face Hub](https://github.com/huggingface/huggingface_hub) | Apache-2.0 | Download FireRedVAD model files. |
| `httpx` | [HTTPX](https://github.com/encode/httpx) | BSD-3-Clause | HTTP requests to OpenRouter. |
| `pydantic` | [Pydantic](https://github.com/pydantic/pydantic) | MIT | Transcript schema validation. |
| `python-dotenv` | [python-dotenv](https://github.com/theskumar/python-dotenv) | BSD-3-Clause | Read environment configuration files. |
| `torch` | [PyTorch](https://github.com/pytorch/pytorch) | BSD-3-Clause, with additional bundled-component licenses | Run the local VAD model. |

Copyright acknowledgments from the installed license files include:

- HTTPX: Copyright © 2019, Encode OSS Ltd. All rights reserved.
- Pydantic: Copyright (c) 2017 to present Pydantic Services Inc. and individual contributors.
- python-dotenv: Copyright (c) 2014, Saurabh Kumar (python-dotenv), 2013,
  Ted Tieken (django-dotenv-rw), 2013, Jacob Kaplan-Moss (django-dotenv).
- PyTorch: the PyTorch and Caffe2 contributors and the additional copyright
  holders identified in the distribution's `LICENSE` and `NOTICE` files.

## Build and Development Tools

| Package | Project | Declared license | Purpose |
| --- | --- | --- | --- |
| `setuptools` | [Setuptools](https://github.com/pypa/setuptools) | MIT | Build backend. |
| `pytest` | [pytest](https://github.com/pytest-dev/pytest) | MIT | Optional test runner. |
| `ruff` | [Ruff](https://github.com/astral-sh/ruff) | MIT | Optional linter. |

## FireRedVAD Model Files

The application can download `VAD/model.pth.tar` and `VAD/cmvn.ark` from
`FireRedTeam/FireRedVAD`. The upstream
[model card](https://huggingface.co/FireRedTeam/FireRedVAD/blob/main/README.md)
declares Apache-2.0. These files are downloaded separately into the model cache;
they are not included in this source repository.

## FFmpeg and ffprobe

The application invokes separately installed `ffmpeg` and `ffprobe` executables
to inspect and process media. This source repository does not include their
binaries. FFmpeg is licensed under LGPL-2.1-or-later, with optional GPL components
that can change the license of a particular build. See the official
[FFmpeg license information](https://ffmpeg.org/legal.html) and the license
information supplied with the installed build.

## Hosted Transcription

The application calls OpenRouter to access the configured ASR model. OpenRouter
and the model provider operate external services; their server code and ASR
model weights are not distributed with this project. Service access is governed
by the applicable provider terms.

## Complete License Texts and Transitive Dependencies

The tables above are an inventory of direct dependencies, not a complete license
bundle for an installed environment. Python distributions include their own
license and notice files, typically under `<package>-<version>.dist-info/licenses/`.
PyTorch in particular includes extensive third-party license texts and a separate
`NOTICE`. Transitive dependencies and platform-specific binary components carry
their own notices as well.

When distributing dependency packages or binaries with Segmentwright Scribe,
retain the applicable copyright notices, complete license texts, and notice
files from those exact distributions. This inventory does not replace them.

## Optional local workers

The optional local installer uses separately resolved dependencies and model
weights; they are not bundled into the base Scribe environment. Granite Speech
5.0 TurboCTC (IBM), Qwen3-ASR and Qwen3-ForcedAligner (Qwen), and FireRedVAD retain
their upstream licenses and model documentation. The installer records fixed
model revisions and file hashes and downloads available model cards/license
files. Consult those files and the worker lock files for the installed components.

## Optional Haas Japanese runtime

The bundled `src/segmentwright_scribe/haas/vendor/` contains unmodified inference
source, README, dependency project and lockfile from
[Third Intelligence Haas-ASR](https://github.com/third-intelligence/Haas-ASR),
commit `acc614f68769dcbfae9dba96b48439c4a66295af`. Its Apache-2.0 license is retained
in `vendor/LICENSE`; file hashes and source identity are in `vendor/ORIGIN.json`.
The upstream source is installed only in the optional isolated Haas environment.

The separately downloaded `third-intelligence/Haas-ja-v1.0` model is pinned to
revision `660728d39019e5e065046154beca44ac9a66a540` and declares Apache-2.0.
NeMo, flash-linear-attention, Triton, PyTorch and their dependencies retain their
own licenses. Versions and distribution hashes are recorded in the bundled
upstream `uv.lock`; weights and dependency binaries are not included in the
Segmentwright Scribe wheel.

## Optional Cohere worker

The opt-in Cohere preset downloads [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/tree/8a0c7272cdf99168c6e10da85da28d532502f50c)
separately. Its model card declares Apache-2.0. The Scribe wheel contains a
checksum manifest and no model weights. The isolated environment uses PyTorch,
TorchAudio, Transformers, Accelerate, SoundFile and their dependencies,
including NVIDIA CUDA libraries. See `src/segmentwright_scribe/cohere/cohere.lock`
for pinned versions and the installed distributions for their license terms.
