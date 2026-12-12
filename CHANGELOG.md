# Changelog

## [0.6.1] - 2026-12-12

- The Cohere preset now uses the transcription returned by its single retry for a long repetition, including when the retry contains repeated dialogue.

## [0.6.0] - 2026-12-12

- Added `--preset astra` for English and Japanese subtitle lines from GPT-6.3 Astra.
- Replaced `--preset granite-qwen` with `--preset granite`, which uses Granite for transcription and selective retries of speech gaps and empty chunks.

## [0.5.0] - 2026-12-11

- Added the optional `cohere` preset for local English and Japanese transcription with Cohere Transcribe 2.0 and automatic retries for repetitive output.
- Renamed `--preset local` to `--preset granite-qwen` and removed the old name.

## [0.4.2] - 2026-12-09

- Updated the default OpenRouter model to `microsoft/mai-transcribe-2.5` and renamed `--preset mai-transcribe-2` to `--preset mai-transcribe-2.5`. The updated preset disables profanity masking for verbatim transcription with speaker-based line breaks.
- Added the optional `qwen-audio-3.1-asr-flash` preset. When this model returns HTTP 400 `ASR_RESPONSE_HAVE_NO_WORDS`, transcription preserves the chunk timestamps, records empty text, and continues with the next chunk.

## [0.4.1] - 2026-11-15

- The `haas-ja` preset now splits audio at confident speaker changes using NVIDIA Nemotron 3 Diarization. Use `--no-haas-speaker-split` to keep the previous FireRedVAD-only chunking.

## [0.4.0] - 2026-11-02

- Added the optional Japanese `haas-ja` preset with isolated Haas workers, FireRedVAD chunking, preset-specific installation and diagnostics, and configurable batch size.

## [0.3.0] - 2026-10-24

- Added the optional beta `local` preset with isolated Granite and Qwen workers and `local install` / `local doctor` commands, while preserving existing cloud functionality.

## [0.2.1] - 2026-10-23

- Made intermediate files temporary by default with cleanup after each run and next-run cleanup of app-marked temporary folders older than 24 hours, while preserving explicitly selected artifact/cache paths and VAD models.

## [0.2.0] - 2026-10-22

- Added `--preset` and `--list-presets` with MAI-Transcribe 2, Scribe v2, and Qwen 3.8 Omni Flash presets for improved line breaks.

- Added automatic API routing from OpenRouter model metadata, with prompt-free ASR and Segmentwright plain prompts for multimodal LLMs.

## [0.1.0] - 2026-09-08

- Initial release.
