# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A fully local, subscription-free macOS meeting recorder: global-hotkey audio
capture, WhisperX transcription + pyannote speaker diarization, and LLM-based
action-item extraction (Claude, OpenAI, or local Ollama — swappable via
config). No Docker, no cloud dependency required. See README.md for full
setup/usage instructions (HF token setup, LaunchAgent install, config options)
— don't duplicate that here, just note the architecture below.

## Commands

```sh
make test                      # run pytest suite (.venv/bin/python -m pytest tests/ -v)
.venv/bin/python -m pytest tests/test_recorder.py -v          # single test file
.venv/bin/python -m pytest tests/test_recorder.py::test_name  # single test

make install                   # rebuild MeetingRecorder.app (py2app) + install/reinstall both LaunchAgents (./install.sh)
.venv/bin/python setup_recorder_app.py py2app  # rebuild MeetingRecorder.app alone, without touching LaunchAgents
make status                    # check if LaunchAgents are loaded
make start / stop / restart    # load/unload LaunchAgents
make restart-recorder / make restart-transcribeserver   # restart just one
make logs / make logs-recorder / make logs-transcribeserver  # tail logs

make run-recorder              # run recorder.py in foreground (debug mic/hotkey permission issues)
make run-transcribeserver      # run transcribe_server.py in foreground (debug model loading)
```

There is no lint/format command configured in this repo.

## Architecture

Two independent native macOS processes, each managed as its own `launchd`
LaunchAgent (not LaunchDaemon — both need the logged-in GUI session; see
README.md "Why LaunchAgent" for the full rationale). They communicate only
over local HTTP.

- **`recorder.py`** — `rumps` menu bar app. `pynput.GlobalHotKeys` toggles
  recording on the configured hotkey (default F9); `sounddevice` captures
  16kHz mono mic audio, optionally blended (`_mix`) with system audio from
  `system_audio.SystemAudioCapture` if `system_audio.enabled` is set (see
  below) — the two capture pipelines start independently and are summed
  with per-source gain, not sample-accurately aligned. On stop: writes a
  `.wav` to `save_dir` plus an initial `.met` metadata file
  (`_write_initial_metadata` — save-time facts only, so a failed
  transcription still leaves metadata), then streams the file through
  `transcribe_server`'s `/transcribe-stream`: unlabeled ASR segment lines
  are appended to `<stem>-transcribe.txt` as they arrive (watchable with
  `tail -f`), and the file is rewritten with the final speaker-labeled
  `full_text` on the `complete` event. It then POSTs the transcript to
  `/extract-tasks`, completes the `.met` file (`_write_metadata` —
  preserves the initial `recorded:` timestamp, records the model/provider
  info the server actually used), and shows a macOS notification.
  Transcription failure aborts the flow (it's the primary deliverable) and
  deletes any partial transcript — the invariant "`-transcribe.txt` exists
  iff transcription completed" is what the "Retry Pending Transcriptions"
  menu item uses to find `.wav` files to re-run through the shared
  `_process_wav` flow. Task-extraction failure is swallowed — the
  transcript is still saved and the user still notified, just without
  tasks. A near-zero peak amplitude in the captured
  audio is treated as a mic-permission failure (a bare CLI python process
  spawned by launchd has no bundled-app ancestor for macOS TCC to attribute
  a Microphone grant to, unlike a Terminal-launched process — see
  "MeetingRecorder.app" below) rather than an actually silent room.
- **`system_audio.py`** — `SystemAudioCapture`, a ScreenCaptureKit (PyObjC)
  audio-only capture used to blend system audio (e.g. the far side of a
  call) into the recording. Needs its own "Screen & System Audio Recording"
  TCC grant, separate from Microphone/Input Monitoring but subject to the
  same per-bundle-identity mechanics as `MeetingRecorder.app`. `Recorder`
  treats any `start()` failure here as non-fatal (records
  `system_audio_error`, falls back to mic-only) since this is a nice-to-have
  blend, not the primary deliverable.
- **`transcribe_server.py`** — FastAPI service. Loads the WhisperX ASR model,
  alignment model, and pyannote `DiarizationPipeline` **once** at startup via
  a `lifespan` context manager, held resident in the module-level `_state`
  dict — this persistent-process model is the entire performance argument
  over shelling out to the `whisperx` CLI per file. Exposes `/transcribe`
  (audio → aligned, speaker-labeled segments, plus a `model_info` dict of
  what was actually used — `recorder.py` writes this into the `.met` file
  rather than trusting its own possibly-stale bundled `config.yaml`),
  `/transcribe-stream` (same pipeline, but an NDJSON stream: one
  `{"type": "segment", "text": ...}` event per ASR segment as it completes
  — observed by temporarily shadowing `postprocess` on the resident
  pipeline instance in `_run_asr`, the only per-segment seam whisperx 3.8.6
  exposes; the whole pipeline runs on one worker thread feeding a queue,
  serialized by `_pipeline_lock` — plus `{"type": "heartbeat"}` events
  emitted whenever the pipeline goes `HEARTBEAT_INTERVAL_S` without output
  (the VAD pass, the wait for the first ASR segment, and the align+diarize
  span each fall silent for minutes on CPU; the heartbeat keeps the
  connection from tripping `recorder.py`'s per-read timeout), then a
  `complete` event with the full `/transcribe` response fields; post-200
  errors arrive in-band as
  `{"type": "error", ...}`), `/extract-tasks` (transcript → LLM-extracted
  action items + `provider` name, via `llm_providers`), and `/health`. Requires `HF_TOKEN` in the
  environment (pyannote models are gated); raises at startup if absent.
- **`llm_providers.py`** — strategy pattern (`LLMProvider` ABC) with
  `ClaudeProvider`, `OpenAIProvider`, `OllamaProvider` implementations, all
  sharing one prompt template (`TASK_EXTRACTION_PROMPT`) that asks for a bare
  JSON array of `{owner, task, due}` objects. `get_provider(config)` selects
  the implementation purely from `config.yaml`'s `llm_provider` key — no code
  changes needed to switch providers. `parse_tasks_json` best-effort-strips
  markdown code fences before `json.loads`, returning `[]` on any parse
  failure rather than raising (task extraction must never break the request).
- **`MeetingRecorder.app/`** — a standalone [py2app](https://py2app.readthedocs.io/)
  build of `recorder.py` (built from `setup_recorder_app.py`) that
  `recorder`'s LaunchAgent launches instead of `.venv/bin/python
  recorder.py` directly. It exists because the venv's `python` binary
  re-execs at runtime into a shared, machine-wide
  `Resources/Python.app/Contents/MacOS/Python` process (bundle id
  `org.python.python`) the moment `rumps` needs a WindowServer connection —
  an identity shared by every GUI-capable Python script on the machine, so
  macOS TCC can never grant Microphone/Input Monitoring to this app
  specifically through it. A py2app build embeds its own interpreter and
  never re-execs, giving `MeetingRecorder` an independently grantable
  identity — see the comment block in `com.anmol.recorder.plist` and the
  README's "Why MeetingRecorder.app" section for the full rationale.
  `install.sh` rebuilds and ad-hoc re-signs the bundle
  (`codesign --force -s -`) on every install so it always reflects the
  current `recorder.py`/`config.yaml`.

Both `recorder.py` and `transcribe_server.py` load `config.yaml` independently
at their own startup (`load_config()` in each file) — there is no shared
runtime config object between the two processes, only the shared file on disk.

Because they communicate only over HTTP (`recorder.py` POSTs to
`config.yaml`'s `server_url`), the two processes need not live on the same
machine. `transcribe_server.py` can run on a remote GPU host (see the CPU
constraint below) while `recorder.py` stays on the Mac with the microphone;
point the Mac's `server_url` at the remote host and run the server bound to
`0.0.0.0` there. Dependencies are split for this: `requirements.txt` is the
full Mac set (includes the macOS-only recorder + py2app packages), while
`requirements-server.txt` is `transcribe_server.py`'s subset with those
Mac-only packages removed so it installs on Linux. On a CUDA host, install the
matching `cuXXX` torch build first, then `requirements-server.txt`.

### Testing conventions

Tests mock out everything requiring real hardware/models/network:
`tests/test_recorder.py` fakes `sounddevice.InputStream`, the pynput
listener, and rumps notifications — no real audio hardware or Accessibility
permissions touched. `tests/test_transcribe_server.py` fakes the ASR/align/
diarize models and drives the FastAPI app via `TestClient` — no real WhisperX
model is loaded or downloaded. `tests/test_llm_providers.py` covers the
provider strategy selection and JSON parsing. Follow this pattern for new
tests: fake the boundary (hardware, model, network), not the logic under test.

### Key constraint affecting any ASR/diarization changes

No GPU acceleration is available *on Apple Silicon*: faster-whisper
(CTranslate2) has no MPS backend, only CUDA/CPU, and pyannote/PyTorch
diarization has no MPS path wired up in WhisperX either. So when
`transcribe_server.py` runs locally on the Mac (`device: cpu`), all
ASR/diarization runs on CPU — slow: a 90-minute recording can take tens of
minutes, dominated by the single blocking pyannote diarization pass (which is
why `/transcribe-stream` heartbeats through it). The escape hatch is running
the server on a remote **CUDA** host (`device: cuda`, `compute_type:
float16`), where the same code is ~10-30x faster; the Mac's recorder just
points `server_url` at it. There is no MPS path — GPU means CUDA, elsewhere.
