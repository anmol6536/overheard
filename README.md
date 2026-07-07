# Local Meeting Recorder & Diarization Tool

A fully local, subscription-free macOS tool that records meetings on a
global hotkey, transcribes them with real multi-speaker diarization, and
extracts action items using a swappable LLM (Claude, OpenAI, or a fully
local Ollama model). No cloud dependency is required and there is no
recurring cost.

Built for a power user with ~4hrs/week of 1:1 calls and ~2hrs/week of small
group meetings (2–5 speakers, in-person + hybrid) who wants full data
ownership and speaker diarization that actually works for in-person
meetings — something Granola/Otter's mic-vs-system-audio architecture
cannot do.

## Architecture

```
┌─────────────────────────┐         ┌──────────────────────────┐
│  recorder.py             │  HTTP   │  transcribe_server.py     │
│  (rumps + sounddevice     │ ──────► │  (FastAPI + WhisperX,      │
│   + pynput, native macOS) │         │   models loaded once)     │
│  LaunchAgent-managed      │         │  LaunchAgent-managed       │
└─────────────────────────┘         └──────────────────────────┘
                                              │
                                              ▼
                                     ┌──────────────────────────┐
                                     │  LLMProvider (strategy)   │
                                     │  Claude / OpenAI / Ollama │
                                     └──────────────────────────┘
```

Two native macOS processes, no Docker, both managed by `launchd` via
LaunchAgents:

- **`recorder.py`** — a `rumps` menu bar app. `pynput` listens globally for a
  hotkey (default `F9`) to toggle recording; `sounddevice` captures the mic
  at 16kHz mono. On stop, it writes a `.wav` to `~/Recordings/`, POSTs it to
  `transcribe_server`, then POSTs the transcript to `/extract-tasks`, and
  shows a macOS notification when done.
- **`transcribe_server.py`** — a FastAPI service that loads the WhisperX ASR
  model, alignment model, and pyannote diarization pipeline **once at
  startup**, then serves `/transcribe` and `/extract-tasks` against those
  resident models.
- **`llm_providers.py`** — a strategy-pattern `LLMProvider` with Claude,
  OpenAI, and Ollama implementations, selected purely by `config.yaml`.

Because the two processes talk only over HTTP (`recorder.py` POSTs to
whatever `server_url` in `config.yaml` points at), they don't have to live
on the same machine: the recorder stays on the Mac with the microphone,
while `transcribe_server.py` can run on a remote CUDA GPU box for a
~10–30x transcription speedup. See
[Running the transcription server on a remote GPU host](#running-the-transcription-server-on-a-remote-gpu-host).

### Why no Docker

`rumps` (menu bar UI), `sounddevice` (mic access), and `pynput` (global
hotkeys) all require native access to CoreAudio and the GUI session. Docker
Desktop on macOS runs a Linux VM with no access to any of that — so the
recorder has to run natively, full stop. Since `transcribe_server.py` has no
such native requirement, running *it* in Docker too would only add an
unnecessary VM layer with no isolation benefit on a single-user machine.
Both processes are kept native and managed the same way (LaunchAgents) for
consistency.

### Why LaunchAgent, not LaunchDaemon

LaunchDaemons run as root, start before any user logs in, and have no
connection to a GUI session. `recorder.py` needs the logged-in user's
CoreAudio session for mic access and a menu bar to render in — neither
exists under a LaunchDaemon. LaunchAgents run in the user's session, so mic
access, global hotkeys, and the menu bar all work as expected.
`transcribe_server.py` doesn't strictly need the GUI session, but it's kept
as a LaunchAgent too so its lifecycle, user, and venv path stay consistent
with `recorder.py` rather than mixing daemon/agent conventions for two
processes on one machine.

## Setup

### 1. Prerequisites

- macOS
- Python 3.10+ (a venv is already set up at `.venv/` in this repo)
- A Hugging Face account with a **Read**-scope access token

### 2. Hugging Face token + gated model access

Diarization uses pyannote models gated behind a license acceptance click.
Before anything will work:

1. Create a token at <https://huggingface.co/settings/tokens> (Read scope is enough).
2. Visit and accept access on **both**:
   - <https://huggingface.co/pyannote/speaker-diarization-community-1>
   - <https://huggingface.co/pyannote/segmentation-3.0>
3. Put the token in `.env` in this directory:

   ```sh
   export HF_TOKEN=hf_your_token_here
   ```

`install.sh` reads `.env` and bakes `HF_TOKEN` into the transcribe_server
LaunchAgent's environment (LaunchAgents don't inherit your shell's env, so
this has to happen at install time, not left to `source .env` at runtime).

### 3. Install Python dependencies

```sh
python3 -m venv .venv        # if not already created
./.venv/bin/pip install -r requirements.txt
```

### 4. Configure

Edit `config.yaml`:

- `hotkey` — global toggle key (default `f9`)
- `save_dir` — where `.wav` + `.txt` transcripts land (default `~/Recordings`)
- `min_speakers` / `max_speakers` — diarization bounds (default 2–5)
- `llm_provider` — `ollama` (fully local, default), `claude`, or `openai`

For `claude` or `openai`, set the corresponding API key in your environment
(`ANTHROPIC_API_KEY` / `OPENAI_API_KEY`) before the LaunchAgent starts. For
`ollama`, install [Ollama](https://ollama.com), pull a model
(`ollama pull llama3.1`), and make sure `ollama serve` is running — this is
the fully offline, zero-API-cost path.

### 5. SSL certs (python.org Python only)

If you installed Python from python.org rather than Homebrew, the first
model download may fail with `CERTIFICATE_VERIFY_FAILED`. Fix with either:

```sh
/Applications/Python\ 3.x/Install\ Certificates.command
```

or by setting `SSL_CERT_FILE` to the `certifi` bundle path:

```sh
export SSL_CERT_FILE=$(./.venv/bin/python -c "import certifi; print(certifi.where())")
```

### 6. Install the LaunchAgents

```sh
./install.sh
```

This builds `MeetingRecorder.app` from `recorder.py` (see below) and
code-signs it, copies both `.plist` files into `~/Library/LaunchAgents/`
(substituting in the project path, venv Python interpreter path, and your
`HF_TOKEN`), and runs `launchctl load` on each. `transcribe_server`'s
`.plist` points at `.venv/bin/python` directly; `recorder`'s points at
`MeetingRecorder.app`. Both redirect stdout/stderr to `logs/*.log` since
they run headless with no visible terminal.

Check status and logs:

```sh
launchctl list | grep com.anmol
tail -f logs/*.log
```

**Grant permissions:** the first time `recorder`'s LaunchAgent runs, macOS
will prompt for Microphone access and, once you press the hotkey, Input
Monitoring access — attributed to **MeetingRecorder**, not Terminal or
Python. Approve both in System Settings > Privacy & Security. If no prompt
appears, add `MeetingRecorder` manually under Privacy & Security >
Microphone and > Input Monitoring, then `make restart-recorder`.

#### Why `MeetingRecorder.app`

`recorder.py` runs via `MeetingRecorder.app/Contents/MacOS/MeetingRecorder`
— a standalone app built with [py2app](https://py2app.readthedocs.io/) from
`setup_recorder_app.py` — rather than invoking `.venv/bin/python
recorder.py` directly. The venv's `python` binary is a symlink chain down
to the system framework interpreter, which **re-execs itself at runtime**
into a shared, machine-wide
`Resources/Python.app/Contents/MacOS/Python` process (bundle id
`org.python.python`) the instant `rumps` needs a WindowServer connection
for the menu bar. That shared binary is the actual identity macOS's TCC
sees for Microphone/Input Monitoring — and it's shared by *every*
GUI-capable Python script on the machine, not just this one, so it can
never be granted or managed independently, regardless of whether it was
launched from Terminal or by `launchd`.

A py2app build embeds its own interpreter inside the bundle and never
does that re-exec, so `MeetingRecorder` shows up — and can be
independently granted — in Privacy & Security. `install.sh` rebuilds the
bundle from scratch and ad-hoc code-signs it (`codesign --force -s -`) on
every install, so it always reflects the current `recorder.py`/
`config.yaml`.

### 7. Use it

Press `F9` to start recording, `F9` again to stop. When the transcript and
action items are ready, you'll get a macOS notification. Recordings,
transcripts, and (if needed) manual speaker renames all live in
`~/Recordings/`. Each recording produces three files:

- `meeting-<timestamp>.wav` — the audio
- `meeting-<timestamp>-transcribe.txt` — the speaker-labeled transcript
- `meeting-<timestamp>.met` — a small text file recording what actually
  produced the transcript (whisper model, compute type, diarization model,
  speaker bounds, whether system audio was blended in, which LLM extracted
  tasks) — since `config.yaml` can change between recordings and the
  transcript text alone doesn't say what generated it

### System audio (optional)

Set `system_audio.enabled: true` in `config.yaml` to blend system audio
(e.g. the far side of a call, meeting app audio) into the recording
alongside the mic, captured via ScreenCaptureKit (`system_audio.py`). This
needs its own grant: **System Settings > Privacy & Security > Screen &
System Audio Recording** for `MeetingRecorder.app` (separate from
Microphone/Input Monitoring, subject to the same ad-hoc-signing
re-grant-after-rebuild caveat above), and macOS 13+. If it's unavailable —
permission not granted, or capture fails to start — the recorder falls back
to mic-only rather than failing the recording; check `logs/recorder.err.log`
for `System audio capture unavailable` if a recording's `.met` file shows
`system_audio: False` unexpectedly.

The mic and system audio streams start independently and are summed with
per-source gain (`_mix` in `recorder.py`) rather than sample-accurately
aligned — fine for meeting audio where a few tens of milliseconds of drift
isn't perceptible.

## Running the transcription server on a remote GPU host

Locally on Apple Silicon everything runs on CPU (see
[Known constraints](#known-constraints)), which is fine for short meetings
but slow for long ones. Since the recorder only ever talks to
`server_url`, the heavy lifting can be moved to any Linux box with a CUDA
GPU while the recorder stays on the Mac — same code, ~10–30x faster.

On the GPU host:

1. Clone this repo and create a venv.
2. Install the CUDA-matched torch build **first**, then the server-only
   dependency set (`requirements-server.txt` is `requirements.txt` minus
   the macOS-only recorder/py2app packages, which won't build on Linux):

   ```sh
   pip install torch --index-url https://download.pytorch.org/whl/cu124  # match your CUDA version
   pip install -r requirements-server.txt
   ```

3. Set `HF_TOKEN` in the environment (same gated-model acceptance as in
   Setup step 2 — the server raises at startup without it).
4. In that host's `config.yaml`, set `device: cuda` and
   `compute_type: float16`. The two processes each read their own local
   `config.yaml`, so the Mac's `device`/`compute_type` values are ignored
   for remote transcription — only the server's copy matters. Each
   recording's `.met` file records what the server actually used, so
   there's no ambiguity after the fact.
5. Run the server bound to all interfaces (running
   `python transcribe_server.py` directly binds `127.0.0.1` only):

   ```sh
   uvicorn transcribe_server:app --host 0.0.0.0 --port 8000
   ```

   That's fine for a quick test, but it dies with your SSH session. For a
   persistent setup, install the systemd unit in
   [`service/`](service/README.md) instead — it starts the server at boot,
   restarts it on crash, and handles `HF_TOKEN` via a root-only env file.

On the Mac, point `config.yaml`'s `server_url` at the host (e.g.
`http://10.0.0.5:8000`) and `make restart-recorder`. Verify with
`curl http://<host>:8000/health`.

Note the connection is plain HTTP and carries your meeting audio and
transcripts — only do this over a network you trust (LAN, VPN, or an SSH
tunnel/Tailscale), not the open internet.

## Known constraints

- **No local GPU acceleration on Apple Silicon.** faster-whisper
  (CTranslate2) only supports CUDA/CPU, not Apple Metal/MPS — it throws
  `unsupported device mps` if forced. pyannote/PyTorch diarization has no
  MPS path wired up in WhisperX either. Expect roughly 1–1.5x realtime on
  CPU with `small` + `int8` — fine for batch/near-real-time notes, not
  live captioning. GPU acceleration *is* fully supported, just not on the
  Mac itself: run the server on a remote CUDA host (see
  [above](#running-the-transcription-server-on-a-remote-gpu-host)).
- **Speaker labels are anonymous** (`SPEAKER_00`, `SPEAKER_01`, ...) —
  WhisperX has no identity/name knowledge. V1 renaming is manual
  find-and-replace on the saved transcript. A natural stretch goal is a small
  web UI or CLI prompt loop for renaming speakers per session, with optional
  voice-fingerprint caching so recurring speakers auto-label in future
  sessions.
- **Diarization requires an internet connection the first time** each
  pyannote model is downloaded and cached; after that, everything (ASR,
  alignment, diarization, and the Ollama LLM path) runs fully offline.

## Comparison vs. Granola / Otter

| | This tool | Granola | Otter |
|---|---|---|---|
| **Cost** | One-time setup, $0/mo (or LLM API usage if not using Ollama) | Subscription (~$10–20+/mo) | Subscription (~$10–20+/mo) |
| **Data ownership** | 100% local — audio, transcripts, and (with Ollama) LLM inference never leave your machine | Audio/notes processed on Granola's servers | Audio/notes processed on Otter's servers |
| **True multi-speaker diarization** | Yes — pyannote diarization on the actual room audio, 2–5+ speakers | No — distinguishes "you" (mic) vs. "everyone else" (system audio); can't tell in-person speakers apart | Partial — works for dial-in calls with per-participant audio, weak for in-person/single-mic meetings |
| **In-person meeting support** | Full diarization from a single mic in the room | Falls back to a single "them" bucket | Same single-mic limitation as Granola |
| **Offline capable** | Yes, fully (with Ollama) | No — requires their cloud | No — requires their cloud |
| **LLM for action items** | Swappable: Claude, OpenAI, or local Ollama | Fixed, cloud-hosted | Fixed, cloud-hosted |
| **Customization** | Full source access — hotkey, models, prompts, storage all yours to change | None | None |

The core architectural gap this closes: Granola and Otter both key off
"mic audio = me, system/call audio = everyone else," which works for
video calls but falls apart the moment multiple humans share a room and a
single microphone. Running real diarization (pyannote) directly on the
room's audio is what makes multi-speaker in-person meetings actually
usable here.
