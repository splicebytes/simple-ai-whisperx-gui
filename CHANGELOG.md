# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `large-v3-turbo` model option.
- Min/max speaker count for diarization.
- Vocabulary field (names, jargon, acronyms) passed to WhisperX as hotwords.
- Bundled WhisperX runner script, run with the WhisperX environment's own Python. It exposes a repetition penalty (default 1.1), which stops the "no, no, no, …" loops that hotwords could trigger, and passes the Hugging Face token through the environment instead of the command line. Falls back to the `whisperx` CLI when the interpreter can't be found.
- Voice activity detection setting: Silero (new default) or Pyannote. Silero skipped less speech in far-mic meeting recordings.
- Diarization progress is shown in the console.
- Configurable max context window for LLM summaries, with a warning when a transcription does not fit.
- Reasoning from models that stream it in a separate field (Ollama `thinking`, `reasoning_content` / `reasoning`) is shown in the collapsible Reasoning block.

### Changed
- Ollama summaries use the native `/api/chat` API so the context window (`num_ctx`) can be sized to the transcription instead of the small server default.
- Diarization setup now points to `pyannote/speaker-diarization-community-1`, used by current WhisperX releases.
- Saved summaries no longer include the model's reasoning.

### Fixed
- Non-ASCII characters (e.g. Polish diacritics) could be garbled when a multi-byte character was split across stream chunks (LLM output and the WhisperX console).

## [0.2.0] - 2026-03-13

### Added
- Real-time streaming for LLM summaries (tokens appear as they are generated).
- Parsing of reasoning/thinking blocks (e.g. `<think>` from DeepSeek models) into beautiful collapsible UI widgets.
- LLM generation statistics (tokens per second, total duration) displayed post-generation.

### Fixed
- Fixed markdown wrapping issues for LLM results by removing forced whitespace wrapping.

## [0.1.1] - 2026-03-03

### Fixed
- Improved GitHub Release automation to correctly extract release notes from CHANGELOG.md based on the pushed tag version.
- Fixed automated binary attachment to GitHub Releases for all platforms.

## [0.1.0] - 2026-03-01

### Added
- Audio transcription using WhisperX with support for multiple languages and models (tiny → large-v3).
- Speaker diarization with HuggingFace pyannote integration.
- Speaker identification view with audio playback preview and name assignment.
- LLM summary integration supporting Ollama, LM Studio, and OpenAI-compatible endpoints.
- Customizable prompt templates for LLM summarization (Summary, Action Items, Meeting Minutes).
- Multiple output formats: TXT, SRT, VTT, TSV, JSON.
- Configurable auto-save or manual "Save As…" file saving strategy.
- Sound notification on transcription completion.
- Settings panel for HuggingFace token, FFmpeg/WhisperX paths, compute device, and default preferences.
- Markdown rendering toggle for LLM summary results.
- Cross-platform support via Tauri (Windows, macOS, Linux).
