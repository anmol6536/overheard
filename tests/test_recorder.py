"""Tests for recorder.py.

sounddevice, pynput's global hotkey listener, and rumps notifications are all
mocked — these tests never touch real audio hardware, macOS accessibility
permissions, or the menu bar event loop.
"""

from __future__ import annotations

import json
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import requests

import recorder


# --- Recorder ------------------------------------------------------------


class _FakeInputStream:
    instances = []

    def __init__(self, samplerate, channels, dtype, callback):
        self.samplerate = samplerate
        self.channels = channels
        self.dtype = dtype
        self.callback = callback
        self.started = False
        self.stopped = False
        self.closed = False
        _FakeInputStream.instances.append(self)

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def _reset_fake_stream_registry():
    _FakeInputStream.instances.clear()
    yield
    _FakeInputStream.instances.clear()


def test_recorder_start_opens_stream_with_configured_params(monkeypatch):
    monkeypatch.setattr(recorder.sd, "InputStream", _FakeInputStream)
    rec = recorder.Recorder(sample_rate=16000, channels=1)

    rec.start()

    assert rec.is_recording is True
    stream = _FakeInputStream.instances[0]
    assert stream.samplerate == 16000
    assert stream.channels == 1
    assert stream.dtype == "int16"
    assert stream.started is True


def test_recorder_stop_concatenates_captured_frames(monkeypatch):
    monkeypatch.setattr(recorder.sd, "InputStream", _FakeInputStream)
    rec = recorder.Recorder(sample_rate=16000, channels=1)
    rec.start()

    stream = _FakeInputStream.instances[0]
    stream.callback(np.array([[1], [2], [3]], dtype="int16"), 3, None, None)
    stream.callback(np.array([[4], [5]], dtype="int16"), 2, None, None)

    audio = rec.stop()

    assert rec.is_recording is False
    assert stream.stopped is True
    assert stream.closed is True
    assert audio.tolist() == [[1], [2], [3], [4], [5]]


def test_recorder_stop_with_no_frames_returns_empty_array(monkeypatch):
    monkeypatch.setattr(recorder.sd, "InputStream", _FakeInputStream)
    rec = recorder.Recorder(sample_rate=16000, channels=2)
    rec.start()

    audio = rec.stop()

    assert audio.shape == (0, 2)


# --- Recorder system audio blending ---------------------------------------


class _FakeSystemAudioCapture:
    """Stand-in for system_audio.SystemAudioCapture — no real ScreenCaptureKit call."""

    instances = []

    def __init__(self, sample_rate, channels):
        self.sample_rate = sample_rate
        self.channels = channels
        self.started = False
        self.start_error = None
        self.stop_frames = np.zeros((0, channels), dtype="int16")
        _FakeSystemAudioCapture.instances.append(self)

    def start(self):
        if self.start_error is not None:
            raise self.start_error
        self.started = True

    def stop(self):
        return self.stop_frames


@pytest.fixture(autouse=True)
def _reset_fake_system_audio_registry():
    _FakeSystemAudioCapture.instances.clear()
    yield
    _FakeSystemAudioCapture.instances.clear()


def test_recorder_without_system_audio_returns_mic_only(monkeypatch):
    monkeypatch.setattr(recorder.sd, "InputStream", _FakeInputStream)
    rec = recorder.Recorder(sample_rate=16000, channels=1, capture_system_audio=False)
    rec.start()

    assert _FakeSystemAudioCapture.instances == []
    stream = _FakeInputStream.instances[0]
    stream.callback(np.array([[10], [20]], dtype="int16"), 2, None, None)

    audio = rec.stop()

    assert audio.tolist() == [[10], [20]]
    assert rec.system_audio_error is None


def test_recorder_blends_system_audio_when_enabled(monkeypatch):
    monkeypatch.setattr(recorder.sd, "InputStream", _FakeInputStream)
    monkeypatch.setattr(recorder, "SystemAudioCapture", _FakeSystemAudioCapture)
    rec = recorder.Recorder(sample_rate=16000, channels=1, capture_system_audio=True)
    rec.start()

    fake_sys_audio = _FakeSystemAudioCapture.instances[0]
    assert fake_sys_audio.started is True
    fake_sys_audio.stop_frames = np.array([[4000], [4000]], dtype="int16")

    stream = _FakeInputStream.instances[0]
    stream.callback(np.array([[6000], [6000]], dtype="int16"), 2, None, None)

    audio = rec.stop()

    # _mix halves each source before summing to avoid clipping.
    assert audio.tolist() == [[5000], [5000]]
    assert rec.system_audio_error is None


def test_recorder_falls_back_to_mic_only_when_system_audio_fails_to_start(monkeypatch):
    monkeypatch.setattr(recorder.sd, "InputStream", _FakeInputStream)

    class _FailingCapture(_FakeSystemAudioCapture):
        def __init__(self, sample_rate, channels):
            super().__init__(sample_rate, channels)
            self.start_error = RuntimeError("permission not granted")

    monkeypatch.setattr(recorder, "SystemAudioCapture", _FailingCapture)
    rec = recorder.Recorder(sample_rate=16000, channels=1, capture_system_audio=True)
    rec.start()

    stream = _FakeInputStream.instances[-1]
    stream.callback(np.array([[10], [20]], dtype="int16"), 2, None, None)

    audio = rec.stop()

    assert audio.tolist() == [[10], [20]]
    assert rec.system_audio_error == "permission not granted"


# --- MeetingRecorderApp._normalize_hotkey (static, no instantiation needed) ---


@pytest.mark.parametrize(
    "hotkey,expected",
    [
        ("f9", "<f9>"),
        ("f8", "<f8>"),
        ("<f9>", "<f9>"),
        ("<ctrl>+<alt>+r", "<ctrl>+<alt>+r"),
    ],
)
def test_normalize_hotkey(hotkey, expected):
    assert recorder.MeetingRecorderApp._normalize_hotkey(hotkey) == expected


# --- MeetingRecorderApp (fully mocked pynput/rumps side effects) -------------


class _FakeGlobalHotKeys:
    """Stand-in for pynput.keyboard.GlobalHotKeys that never touches the OS."""

    last_instance = None

    def __init__(self, mapping):
        self.mapping = mapping
        self.started = False
        self.stopped = False
        _FakeGlobalHotKeys.last_instance = self

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(recorder.keyboard, "GlobalHotKeys", _FakeGlobalHotKeys)
    monkeypatch.setattr(recorder.sd, "InputStream", _FakeInputStream)

    config = {
        "save_dir": str(tmp_path / "recordings"),
        "server_url": "http://localhost:8000",
        "sample_rate": 16000,
        "channels": 1,
        "hotkey": "f9",
    }
    monkeypatch.setattr(recorder, "load_config", lambda: config)

    instance = recorder.MeetingRecorderApp()
    yield instance
    instance._listener.stop()


def test_app_registers_global_hotkey_listener(app):
    assert isinstance(app._listener, _FakeGlobalHotKeys)
    assert "<f9>" in app._listener.mapping
    assert app._listener.started is True


def test_app_creates_save_dir(app, tmp_path):
    assert (tmp_path / "recordings").is_dir()


def test_toggle_recording_starts_then_stops(app, monkeypatch):
    processed = {}
    monkeypatch.setattr(app, "_stop_and_process", lambda: processed.setdefault("called", True))

    assert app.icon == recorder.ICON_IDLE
    assert app.template is True
    app.toggle_recording()
    assert app.recorder.is_recording is True
    assert app.icon == recorder.ICON_RECORDING
    assert app.template is None  # color icon — stays red as a live indicator

    # toggle again — should flip to a transient "processing" state and hand off
    # to a background thread for the (mocked) upload/transcribe/notify work.
    class ImmediateThread:
        def __init__(self, target, daemon=True):
            self._target = target

        def start(self):
            self._target()

    monkeypatch.setattr(recorder.threading, "Thread", ImmediateThread)
    app.toggle_recording()

    # the icon flips to processing synchronously in toggle_recording();
    # resetting it back to idle is _stop_and_process's job, which is mocked
    # out here on purpose.
    assert app.icon == recorder.ICON_PROCESSING
    assert app.template is True
    assert processed.get("called") is True


def test_save_wav_writes_valid_pcm16_wav_file(app):
    audio = np.array([[100], [-100], [32000]], dtype="int16")
    wav_path = app._save_wav(audio)

    assert wav_path.exists()
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        frames = wf.readframes(wf.getnframes())
        assert np.frombuffer(frames, dtype="int16").tolist() == [100, -100, 32000]


class _FakeStreamingResponse:
    """Stand-in for a requests streaming response serving NDJSON lines.

    `on_line` fires just before each line is yielded — a hook for snapshotting
    observable state (e.g. partial transcript file contents) mid-stream.
    """

    def __init__(self, lines, on_line=None, status_error=None):
        self._lines = lines
        self._on_line = on_line
        self._status_error = status_error

    def raise_for_status(self):
        if self._status_error is not None:
            raise self._status_error

    def iter_lines(self, decode_unicode=True):
        for line in self._lines:
            if self._on_line:
                self._on_line(line)
            yield line


def _ndjson(*events: dict) -> list[str]:
    return [json.dumps(e) for e in events]


_COMPLETE_EVENT = {
    "type": "complete",
    "language": "en",
    "segments": [],
    "full_text": "[SPEAKER_00] hello",
    "model_info": {"whisper_model": "small"},
}


def test_transcribe_posts_file_and_saves_transcript(app, monkeypatch, tmp_path):
    wav_path = app._save_wav(np.zeros((10, 1), dtype="int16"))

    captured = {}

    def fake_post(url, files, timeout, stream):
        captured["url"] = url
        captured["filename"] = files["file"][0]
        captured["stream"] = stream
        return _FakeStreamingResponse(_ndjson({"type": "segment", "text": "hello"}, _COMPLETE_EVENT))

    monkeypatch.setattr(recorder.requests, "post", fake_post)

    text, model_info = app._transcribe(wav_path)

    assert text == "[SPEAKER_00] hello"
    assert model_info == {"whisper_model": "small"}
    assert captured["url"] == "http://localhost:8000/transcribe-stream"
    assert captured["filename"] == wav_path.name
    assert captured["stream"] is True
    transcript_path = wav_path.with_name(f"{wav_path.stem}-transcribe.txt")
    assert transcript_path.read_text() == "[SPEAKER_00] hello"


def test_transcribe_writes_progressive_lines_before_final_rewrite(app, monkeypatch):
    wav_path = app._save_wav(np.zeros((10, 1), dtype="int16"))
    transcript_path = wav_path.with_name(f"{wav_path.stem}-transcribe.txt")

    complete = dict(_COMPLETE_EVENT, full_text="[SPEAKER_00] hello\n[SPEAKER_01] world")
    lines = _ndjson(
        {"type": "segment", "text": "hello"},
        {"type": "segment", "text": "world"},
        # unknown-to-client event types are ignored — neither written to the
        # transcript nor treated as an error (heartbeats fire during the
        # server's long align+diarize span to keep the connection alive)
        {"type": "stage", "stage": "aligning"},
        {"type": "heartbeat"},
        {"type": "heartbeat"},
        complete,
    )

    snapshots = []

    def snapshot(line):
        if json.loads(line)["type"] == "complete":
            snapshots.append(transcript_path.read_text())

    monkeypatch.setattr(
        recorder.requests, "post", lambda *a, **k: _FakeStreamingResponse(lines, on_line=snapshot)
    )

    text, _ = app._transcribe(wav_path)

    # mid-stream the file held the unlabeled ASR lines, watchable with tail -f
    assert snapshots == ["hello\nworld\n"]
    # ...and on completion it was rewritten with the speaker-labeled text
    assert transcript_path.read_text() == "[SPEAKER_00] hello\n[SPEAKER_01] world"
    assert text == "[SPEAKER_00] hello\n[SPEAKER_01] world"


def test_transcribe_raises_on_error_event_and_removes_partial_file(app, monkeypatch):
    wav_path = app._save_wav(np.zeros((10, 1), dtype="int16"))
    transcript_path = wav_path.with_name(f"{wav_path.stem}-transcribe.txt")

    lines = _ndjson(
        {"type": "segment", "text": "hello"},
        {"type": "error", "detail": "align blew up"},
    )
    monkeypatch.setattr(recorder.requests, "post", lambda *a, **k: _FakeStreamingResponse(lines))

    with pytest.raises(requests.RequestException, match="align blew up"):
        app._transcribe(wav_path)

    # the partial transcript must not survive — a `-transcribe.txt` existing
    # is what marks a recording as successfully transcribed (see retry)
    assert not transcript_path.exists()


def test_transcribe_raises_if_stream_ends_without_complete(app, monkeypatch):
    wav_path = app._save_wav(np.zeros((10, 1), dtype="int16"))
    transcript_path = wav_path.with_name(f"{wav_path.stem}-transcribe.txt")

    lines = _ndjson({"type": "segment", "text": "hello"})
    monkeypatch.setattr(recorder.requests, "post", lambda *a, **k: _FakeStreamingResponse(lines))

    with pytest.raises(requests.RequestException, match="without a complete event"):
        app._transcribe(wav_path)

    assert not transcript_path.exists()


def test_extract_tasks_posts_transcript_and_returns_tasks(app, monkeypatch):
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"tasks": [{"owner": "A", "task": "do X", "due": None}], "provider": "ollama"}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["json"] = json
        return FakeResponse()

    monkeypatch.setattr(recorder.requests, "post", fake_post)

    tasks, provider = app._extract_tasks("[SPEAKER_00] hello")

    assert captured["url"] == "http://localhost:8000/extract-tasks"
    assert captured["json"] == {"transcript": "[SPEAKER_00] hello"}
    assert tasks == [{"owner": "A", "task": "do X", "due": None}]
    assert provider == "ollama"


# --- MeetingRecorderApp._write_metadata -----------------------------------


def test_write_metadata_records_model_info_and_provider(app):
    wav_path = Path(app.save_dir) / "meeting-test.wav"
    wav_path.parent.mkdir(parents=True, exist_ok=True)

    app._write_metadata(
        wav_path,
        model_info={"whisper_model": "small", "compute_type": "int8", "min_speakers": 2, "max_speakers": 5},
        llm_provider="ollama",
        tasks=[{"owner": None, "task": "t", "due": None}],
    )

    met_path = wav_path.with_name("meeting-test.met")
    content = met_path.read_text()
    assert "whisper_model: small" in content
    assert "compute_type: int8" in content
    assert "llm_provider: ollama" in content
    assert "tasks_found: 1" in content
    assert "system_audio: False" in content


def test_write_metadata_reports_extraction_failure(app):
    wav_path = Path(app.save_dir) / "meeting-test.wav"
    wav_path.parent.mkdir(parents=True, exist_ok=True)

    app._write_metadata(wav_path, model_info={}, llm_provider=None, tasks=None)

    content = wav_path.with_name("meeting-test.met").read_text()
    assert "llm_provider: unavailable" in content
    assert "tasks_found: extraction failed" in content


def test_write_initial_metadata_records_save_time_facts(app):
    wav_path = Path(app.save_dir) / "meeting-test.wav"

    app._write_initial_metadata(wav_path)

    content = wav_path.with_name("meeting-test.met").read_text()
    assert "recorded: " in content
    assert "system_audio: False" in content
    assert "whisper_model" not in content


def test_write_metadata_preserves_recorded_timestamp_from_initial_file(app):
    """The `recorded:` timestamp must reflect when the recording was saved,
    not when it was (re)processed — a retry can happen days later."""
    wav_path = Path(app.save_dir) / "meeting-test.wav"
    met_path = wav_path.with_name("meeting-test.met")
    met_path.write_text("recorded: 2026-01-02T03:04:05\nsystem_audio: False\n")

    app._write_metadata(wav_path, model_info={"whisper_model": "small"}, llm_provider="ollama", tasks=[])

    content = met_path.read_text()
    assert "recorded: 2026-01-02T03:04:05" in content
    assert "whisper_model: small" in content
    assert "tasks_found: 0" in content


# A short burst of plainly-audible int16 samples — well above SILENCE_PEAK_THRESHOLD.
_NON_SILENT_AUDIO = np.full((10, 1), 5000, dtype="int16")


def test_stop_and_process_notifies_on_success(app, monkeypatch):
    monkeypatch.setattr(app.recorder, "stop", lambda: _NON_SILENT_AUDIO.copy())
    monkeypatch.setattr(app, "_save_wav", lambda audio: Path(app.save_dir) / "meeting-test.wav")
    monkeypatch.setattr(app, "_transcribe", lambda wav_path: ("[SPEAKER_00] hi", {"whisper_model": "small"}))
    monkeypatch.setattr(
        app, "_extract_tasks", lambda transcript: ([{"owner": None, "task": "t", "due": None}], "ollama")
    )

    notifications = []
    monkeypatch.setattr(recorder.rumps, "notification", lambda **kwargs: notifications.append(kwargs))

    app._stop_and_process()

    assert app.icon == recorder.ICON_IDLE
    assert len(notifications) == 1
    assert "1 action item" in notifications[0]["message"]


def test_stop_and_process_notifies_on_transcription_failure(app, monkeypatch):
    monkeypatch.setattr(app.recorder, "stop", lambda: _NON_SILENT_AUDIO.copy())
    monkeypatch.setattr(app, "_save_wav", lambda audio: Path(app.save_dir) / "meeting-test.wav")

    def fail_transcribe(wav_path):
        raise requests.exceptions.ConnectionError("server is down")

    monkeypatch.setattr(app, "_transcribe", fail_transcribe)
    extract_tasks_called = []
    monkeypatch.setattr(app, "_extract_tasks", lambda transcript: extract_tasks_called.append(transcript))

    notifications = []
    monkeypatch.setattr(recorder.rumps, "notification", lambda **kwargs: notifications.append(kwargs))

    app._stop_and_process()

    assert len(notifications) == 1
    assert "failed" in notifications[0]["subtitle"].lower()
    # transcription is the primary deliverable — if it fails, task extraction
    # is never attempted at all (there's no transcript to extract from).
    assert extract_tasks_called == []


def test_stop_and_process_saves_transcript_even_if_task_extraction_fails(app, monkeypatch):
    """The transcript must still be produced and the user notified, even when
    the configured LLM provider (e.g. Ollama) is unreachable — task extraction
    is best-effort and must never take down the primary transcription step."""
    monkeypatch.setattr(app.recorder, "stop", lambda: _NON_SILENT_AUDIO.copy())
    monkeypatch.setattr(app, "_save_wav", lambda audio: Path(app.save_dir) / "meeting-test.wav")
    monkeypatch.setattr(app, "_transcribe", lambda wav_path: ("[SPEAKER_00] hi", {"whisper_model": "small"}))

    def fail_extract_tasks(transcript):
        raise requests.exceptions.ConnectionError("Failed to establish a new connection: [Errno 61]")

    monkeypatch.setattr(app, "_extract_tasks", fail_extract_tasks)

    notifications = []
    monkeypatch.setattr(recorder.rumps, "notification", lambda **kwargs: notifications.append(kwargs))

    app._stop_and_process()

    assert app.icon == recorder.ICON_IDLE
    assert len(notifications) == 1
    assert notifications[0]["subtitle"] == "Transcript ready"
    assert "task extraction failed" in notifications[0]["message"]


@pytest.mark.parametrize(
    "silent_audio",
    [
        np.zeros((100, 1), dtype="int16"),
        np.array([], dtype="int16").reshape(0, 1),
        np.full((100, 1), 10, dtype="int16"),  # below SILENCE_PEAK_THRESHOLD but not exactly zero
    ],
)
def test_stop_and_process_flags_silent_recording_without_calling_server(app, monkeypatch, silent_audio):
    monkeypatch.setattr(app.recorder, "stop", lambda: silent_audio)
    monkeypatch.setattr(app, "_save_wav", lambda audio: Path(app.save_dir) / "meeting-test.wav")

    transcribe_called = []
    monkeypatch.setattr(app, "_transcribe", lambda wav_path: transcribe_called.append(wav_path))

    notifications = []
    monkeypatch.setattr(recorder.rumps, "notification", lambda **kwargs: notifications.append(kwargs))

    app._stop_and_process()

    assert transcribe_called == []
    assert len(notifications) == 1
    assert notifications[0]["subtitle"] == "Recording appears silent"
    assert "Microphone" in notifications[0]["message"]


def test_stop_and_process_proceeds_when_audio_is_above_silence_threshold(app, monkeypatch):
    monkeypatch.setattr(app.recorder, "stop", lambda: _NON_SILENT_AUDIO.copy())
    monkeypatch.setattr(app, "_save_wav", lambda audio: Path(app.save_dir) / "meeting-test.wav")
    monkeypatch.setattr(app, "_transcribe", lambda wav_path: ("[SPEAKER_00] hi", {"whisper_model": "small"}))
    monkeypatch.setattr(app, "_extract_tasks", lambda transcript: ([], "ollama"))

    notifications = []
    monkeypatch.setattr(recorder.rumps, "notification", lambda **kwargs: notifications.append(kwargs))

    app._stop_and_process()

    assert notifications[0]["subtitle"] != "Recording appears silent"


def test_stop_and_process_writes_initial_metadata_even_when_transcription_fails(app, monkeypatch):
    """The `.met` companion is written the moment the `.wav` is saved, so a
    failed transcription still leaves metadata behind for a later retry."""
    monkeypatch.setattr(app.recorder, "stop", lambda: _NON_SILENT_AUDIO.copy())
    monkeypatch.setattr(app, "_save_wav", lambda audio: Path(app.save_dir) / "meeting-test.wav")

    def fail_transcribe(wav_path):
        raise requests.exceptions.ConnectionError("server is down")

    monkeypatch.setattr(app, "_transcribe", fail_transcribe)
    monkeypatch.setattr(recorder.rumps, "notification", lambda **kwargs: None)

    app._stop_and_process()

    content = (Path(app.save_dir) / "meeting-test.met").read_text()
    assert "recorded: " in content
    assert "system_audio: False" in content
    assert "whisper_model" not in content


# --- MeetingRecorderApp retry ----------------------------------------------


class ImmediateThread:
    """Runs the target synchronously — keeps 'background' work in-test."""

    def __init__(self, target, args=(), daemon=True):
        self._target = target
        self._args = args

    def start(self):
        self._target(*self._args)


def test_retry_pending_processes_only_wavs_without_transcripts(app, monkeypatch):
    save_dir = Path(app.save_dir)
    (save_dir / "meeting-a.wav").touch()
    (save_dir / "meeting-b.wav").touch()
    (save_dir / "meeting-b-transcribe.txt").touch()  # already transcribed
    (save_dir / "meeting-c.wav").touch()

    processed = []
    monkeypatch.setattr(app, "_process_wav", lambda wav_path: processed.append(wav_path))
    monkeypatch.setattr(recorder.threading, "Thread", ImmediateThread)
    monkeypatch.setattr(recorder.rumps, "notification", lambda **kwargs: None)

    app.retry_pending(None)

    assert processed == [save_dir / "meeting-a.wav", save_dir / "meeting-c.wav"]
    assert app.icon == recorder.ICON_IDLE


def test_retry_pending_notifies_when_nothing_pending(app, monkeypatch):
    (Path(app.save_dir) / "meeting-a.wav").touch()
    (Path(app.save_dir) / "meeting-a-transcribe.txt").touch()

    processed = []
    monkeypatch.setattr(app, "_process_wav", lambda wav_path: processed.append(wav_path))
    monkeypatch.setattr(recorder.threading, "Thread", ImmediateThread)

    notifications = []
    monkeypatch.setattr(recorder.rumps, "notification", lambda **kwargs: notifications.append(kwargs))

    app.retry_pending(None)

    assert processed == []
    assert len(notifications) == 1
    assert notifications[0]["subtitle"] == "Nothing to retry"


def test_retry_pending_refuses_while_recording(app, monkeypatch):
    (Path(app.save_dir) / "meeting-a.wav").touch()
    app.recorder.is_recording = True

    processed = []
    monkeypatch.setattr(app, "_process_wav", lambda wav_path: processed.append(wav_path))
    monkeypatch.setattr(recorder.threading, "Thread", ImmediateThread)

    notifications = []
    monkeypatch.setattr(recorder.rumps, "notification", lambda **kwargs: notifications.append(kwargs))

    app.retry_pending(None)

    assert processed == []
    assert len(notifications) == 1
    assert notifications[0]["subtitle"] == "Recording in progress"
