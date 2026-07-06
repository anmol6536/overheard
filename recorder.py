"""Native macOS menu bar recorder.

Press the configured hotkey (default F9) to start recording from the
microphone; press it again to stop. On stop, the recording is saved to disk
and sent to the transcribe_server for transcription + diarization + action
item extraction. Requires rumps (menu bar UI), sounddevice (CoreAudio mic
capture), and pynput (global hotkey) — all of which need native macOS access
that Docker's Linux VM cannot provide, which is why this runs as a plain
LaunchAgent rather than in a container.
"""

from __future__ import annotations

import datetime
import json
import threading
import wave
from pathlib import Path
from typing import Optional

import numpy as np
import requests
import rumps
import sounddevice as sd
import yaml
from pynput import keyboard

from system_audio import SystemAudioCapture

CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _mix(mic: np.ndarray, system: np.ndarray) -> np.ndarray:
    """Blend two independently-captured int16 PCM streams by summing with
    per-source gain to avoid clipping.

    The mic (CoreAudio InputStream) and system audio (ScreenCaptureKit)
    pipelines start independently, so there's no frame-accurate alignment
    here — good enough for meeting audio where a few tens of milliseconds of
    drift isn't perceptible, but this is not sample-accurate sync.
    """
    if system.size == 0:
        return mic
    if mic.size == 0:
        return system
    length = min(len(mic), len(system))
    blended = mic[:length].astype(np.int32) // 2 + system[:length].astype(np.int32) // 2
    return np.clip(blended, -32768, 32767).astype(np.int16)


class Recorder:
    def __init__(self, sample_rate: int, channels: int, capture_system_audio: bool = False):
        self.sample_rate = sample_rate
        self.channels = channels
        self._frames: list[np.ndarray] = []
        self._stream: Optional[sd.InputStream] = None
        self.is_recording = False
        self.system_audio_enabled = capture_system_audio
        self.system_audio_error: Optional[str] = None
        self._system_audio: Optional[SystemAudioCapture] = (
            SystemAudioCapture(sample_rate, channels) if capture_system_audio else None
        )

    def _callback(self, indata, frames, time_info, status) -> None:
        self._frames.append(indata.copy())

    def start(self) -> None:
        self._frames = []
        self.system_audio_error = None
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="int16",
            callback=self._callback,
        )
        self._stream.start()

        if self._system_audio is not None:
            try:
                self._system_audio.start()
            except Exception as exc:  # noqa: BLE001 - system audio is a best-effort blend
                # System audio is a nice-to-have blend, not the primary
                # deliverable (e.g. the "Screen & System Audio Recording"
                # permission hasn't been granted yet) — fall back to
                # mic-only rather than failing the whole recording.
                self.system_audio_error = str(exc)
                self._system_audio = None

        self.is_recording = True

    def stop(self) -> np.ndarray:
        self._stream.stop()
        self._stream.close()
        self._stream = None
        self.is_recording = False

        mic_audio = np.concatenate(self._frames, axis=0) if self._frames else np.zeros((0, self.channels), dtype="int16")

        if self._system_audio is None:
            return mic_audio

        system_audio = self._system_audio.stop()
        return _mix(mic_audio, system_audio)


# Menu bar status icons (regenerate with scripts/generate_menubar_icons.py).
# Idle/processing are template images — black-on-transparent PNGs that macOS
# recolors for light/dark menu bars and the menu-open highlight. The recording
# icon is a color image (template=None) so it stays red as a live indicator.
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
ICON_IDLE = str(ASSETS_DIR / "menubar_idle.png")
ICON_RECORDING = str(ASSETS_DIR / "menubar_recording.png")
ICON_PROCESSING = str(ASSETS_DIR / "menubar_processing.png")


class MeetingRecorderApp(rumps.App):
    def __init__(self):
        super().__init__("meeting-recorder", icon=ICON_IDLE, template=True)
        self.config = load_config()
        self.save_dir = Path(self.config.get("save_dir", "~/Recordings")).expanduser()
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.server_url = self.config.get("server_url", "http://localhost:8000").rstrip("/")
        self.recorder = Recorder(
            sample_rate=self.config.get("sample_rate", 16000),
            channels=self.config.get("channels", 1),
            capture_system_audio=self.config.get("system_audio", {}).get("enabled", False),
        )
        self.hotkey = self.config.get("hotkey", "f9")
        self._listener = keyboard.GlobalHotKeys({self._normalize_hotkey(self.hotkey): self.toggle_recording})
        self._listener.start()

    @staticmethod
    def _normalize_hotkey(hotkey: str) -> str:
        # pynput's GlobalHotKeys expects combos like "<f9>" for bare function keys
        if hotkey.startswith("<") or "+" in hotkey:
            return hotkey
        return f"<{hotkey}>"

    def _set_status_icon(self, icon_path: str, template: bool | None) -> None:
        # Order matters: rumps' template setter re-applies the current icon,
        # so set the mode first and then the new icon.
        self.template = template
        self.icon = icon_path

    def toggle_recording(self) -> None:
        if self.recorder.is_recording:
            self._set_status_icon(ICON_PROCESSING, template=True)
            threading.Thread(target=self._stop_and_process, daemon=True).start()
        else:
            self.recorder.start()
            self._set_status_icon(ICON_RECORDING, template=None)

    # Below this int16 peak amplitude, treat a recording as effectively silent —
    # most commonly caused by macOS denying microphone access to this process
    # (e.g. a LaunchAgent-spawned process that was never granted mic permission
    # in System Settings > Privacy & Security > Microphone) rather than an
    # actually-quiet room.
    SILENCE_PEAK_THRESHOLD = 50

    def _stop_and_process(self) -> None:
        audio = self.recorder.stop()
        wav_path = self._save_wav(audio)
        self._write_initial_metadata(wav_path)
        self._set_status_icon(ICON_IDLE, template=True)

        if self.recorder.system_audio_error:
            print(f"System audio capture unavailable, falling back to mic-only: {self.recorder.system_audio_error}")

        if audio.size == 0 or int(np.abs(audio).max()) < self.SILENCE_PEAK_THRESHOLD:
            rumps.notification(
                title="Meeting Recorder",
                subtitle="Recording appears silent",
                message=(
                    f"{wav_path.name} has little/no signal — check System Settings > "
                    "Privacy & Security > Microphone for this Python process."
                ),
            )
            return

        self._process_wav(wav_path)

    def _process_wav(self, wav_path: Path) -> None:
        """Transcribe a saved recording and extract tasks — the shared
        post-save flow used both right after a recording stops and when
        retrying a previously failed transcription from the menu.
        """
        # Transcription is the primary deliverable — if this fails, stop and
        # notify. Task extraction is a best-effort add-on: if the configured
        # LLM provider is unreachable (e.g. Ollama not running), the transcript
        # is still saved and the user is still notified, just without tasks.
        try:
            transcript, model_info = self._transcribe(wav_path)
        except requests.RequestException as exc:
            rumps.notification(
                title="Meeting Recorder",
                subtitle="Transcription failed",
                message=f"Could not reach transcribe_server: {exc}",
            )
            return

        try:
            tasks, llm_provider = self._extract_tasks(transcript)
            message = f"{wav_path.name} — {len(tasks)} action item(s) found"
        except requests.RequestException as exc:
            tasks, llm_provider = None, None
            message = f"{wav_path.name} — transcript saved, task extraction failed ({exc})"

        self._write_metadata(wav_path, model_info, llm_provider, tasks)

        rumps.notification(
            title="Meeting Recorder",
            subtitle="Transcript ready" if tasks is None else "Transcript + tasks ready",
            message=message,
        )

    def _save_wav(self, audio: np.ndarray) -> Path:
        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        wav_path = self.save_dir / f"meeting-{timestamp}.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(self.recorder.channels)
            wf.setsampwidth(2)  # int16
            wf.setframerate(self.recorder.sample_rate)
            wf.writeframes(audio.tobytes())
        return wav_path

    def _transcribe(self, wav_path: Path) -> tuple[str, dict]:
        """Stream the transcription, writing each ASR segment line to the
        transcript file as it arrives (watchable with tail -f), then rewrite
        the file with the final speaker-labeled text on completion.

        On any failure the partial transcript file is removed — retry relies
        on the invariant that a `-transcribe.txt` exists iff transcription
        completed.
        """
        transcript_path = wav_path.with_name(f"{wav_path.stem}-transcribe.txt")
        with open(wav_path, "rb") as f:
            response = requests.post(
                f"{self.server_url}/transcribe-stream",
                files={"file": (wav_path.name, f, "audio/wav")},
                # With stream=True this is the between-chunks read timeout, not
                # a total-request timeout. The server heartbeats every ~30s
                # through the long align+diarize span, so a modest value here
                # fails fast if the server actually dies without falsely
                # timing out a still-working (but silent) transcription.
                timeout=180,
                stream=True,
            )
        try:
            response.raise_for_status()
            data = None
            with open(transcript_path, "w") as out:
                for line in response.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    event = json.loads(line)
                    if event.get("type") == "segment":
                        out.write(event["text"] + "\n")
                        out.flush()
                    elif event.get("type") == "complete":
                        data = event
                    elif event.get("type") == "error":
                        raise requests.RequestException(f"transcription failed on server: {event['detail']}")
                    # unknown event types (e.g. "stage") are informational — ignore
            if data is None:
                raise requests.RequestException("transcription stream ended without a complete event")
        except (requests.RequestException, json.JSONDecodeError) as exc:
            transcript_path.unlink(missing_ok=True)
            if isinstance(exc, json.JSONDecodeError):
                raise requests.RequestException(f"malformed transcription stream: {exc}") from exc
            raise

        transcript_path.write_text(data["full_text"])
        return data["full_text"], data.get("model_info", {})

    def _extract_tasks(self, transcript: str) -> tuple[list[dict], Optional[str]]:
        response = requests.post(
            f"{self.server_url}/extract-tasks",
            json={"transcript": transcript},
            timeout=300,
        )
        response.raise_for_status()
        data = response.json()
        return data.get("tasks", []), data.get("provider")

    def _write_initial_metadata(self, wav_path: Path) -> None:
        """Writes the `.met` companion file with the save-time facts as soon
        as the `.wav` exists — so even a failed/aborted transcription leaves
        metadata behind. `_write_metadata` completes it after processing.
        """
        lines = [f"recorded: {datetime.datetime.now().isoformat(timespec='seconds')}"]
        lines.append(f"system_audio: {self.recorder.system_audio_enabled and not self.recorder.system_audio_error}")
        if self.recorder.system_audio_error:
            lines.append(f"system_audio_error: {self.recorder.system_audio_error}")

        met_path = wav_path.with_name(f"{wav_path.stem}.met")
        met_path.write_text("\n".join(lines) + "\n")

    def _write_metadata(
        self,
        wav_path: Path,
        model_info: dict,
        llm_provider: Optional[str],
        tasks: Optional[list[dict]],
    ) -> None:
        """Writes a small companion `.met` text file recording what actually
        produced this transcript — model/compute settings, whether system
        audio was blended in, which LLM extracted tasks — since config.yaml
        can change between recordings and the transcript text alone doesn't
        say what generated it.

        If `_write_initial_metadata` already wrote the file, its `recorded:`
        timestamp is preserved — it reflects save time, not processing time
        (which can differ by days when retrying a failed transcription).
        """
        met_path = wav_path.with_name(f"{wav_path.stem}.met")
        recorded = datetime.datetime.now().isoformat(timespec="seconds")
        if met_path.exists():
            for existing_line in met_path.read_text().splitlines():
                if existing_line.startswith("recorded: "):
                    recorded = existing_line.removeprefix("recorded: ")
                    break

        lines = [f"recorded: {recorded}"]
        for key in ("whisper_model", "compute_type", "device", "language", "diarization_model", "min_speakers", "max_speakers"):
            if key in model_info:
                lines.append(f"{key}: {model_info[key]}")
        lines.append(f"system_audio: {self.recorder.system_audio_enabled and not self.recorder.system_audio_error}")
        if self.recorder.system_audio_error:
            lines.append(f"system_audio_error: {self.recorder.system_audio_error}")
        lines.append(f"llm_provider: {llm_provider or 'unavailable'}")
        lines.append(f"tasks_found: {len(tasks) if tasks is not None else 'extraction failed'}")

        met_path.write_text("\n".join(lines) + "\n")

    @rumps.clicked("Open Recordings Folder")
    def open_recordings(self, _) -> None:
        import subprocess

        subprocess.run(["open", str(self.save_dir)])

    def _pending_wavs(self) -> list[Path]:
        """Recordings whose transcription never completed — a `.wav` with no
        `-transcribe.txt` sibling (`_transcribe` deletes partial transcripts
        on failure, so the sibling exists iff transcription completed).
        """
        return [
            p for p in sorted(self.save_dir.glob("*.wav"))
            if not p.with_name(f"{p.stem}-transcribe.txt").exists()
        ]

    @rumps.clicked("Retry Pending Transcriptions")
    def retry_pending(self, _) -> None:
        if self.recorder.is_recording:
            rumps.notification(
                title="Meeting Recorder",
                subtitle="Recording in progress",
                message="Finish the current recording before retrying pending transcriptions.",
            )
            return

        pending = self._pending_wavs()
        if not pending:
            rumps.notification(
                title="Meeting Recorder",
                subtitle="Nothing to retry",
                message="No pending transcriptions found.",
            )
            return

        threading.Thread(target=self._retry_pending, args=(pending,), daemon=True).start()

    def _retry_pending(self, pending: list[Path]) -> None:
        self._set_status_icon(ICON_PROCESSING, template=True)
        try:
            for wav_path in pending:
                self._process_wav(wav_path)
        finally:
            self._set_status_icon(ICON_IDLE, template=True)

    @rumps.clicked("Quit")
    def quit_app(self, _) -> None:
        self._listener.stop()
        rumps.quit_application()


if __name__ == "__main__":
    MeetingRecorderApp().run()
