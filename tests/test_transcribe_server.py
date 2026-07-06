"""Tests for transcribe_server.py.

All WhisperX/pyannote model loading is mocked out — these tests exercise the
FastAPI wiring (request/response shapes, error handling) without downloading
or running any real ML models.
"""

from __future__ import annotations

import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

import transcribe_server


class _FakeAsrModel:
    # The real FasterWhisperPipeline funnels every segment through
    # self.postprocess({'text': ...}) as it completes — the seam
    # transcribe_server._run_asr shadows to observe streaming segments.
    # The fake honors that contract so the shadow is exercised.
    def postprocess(self, model_outputs):
        return model_outputs

    def transcribe(self, audio, batch_size=8):
        segments = [
            {"start": 0.0, "end": 1.5, "text": " Hello there."},
            {"start": 1.5, "end": 3.0, "text": " General Kenobi."},
        ]
        for seg in segments:
            self.postprocess({"text": seg["text"], "avg_logprob": -0.1})
        return {"language": "en", "segments": segments}


class _FakeDiarizeModel:
    def __call__(self, audio, min_speakers=None, max_speakers=None):
        self.last_call = {"min_speakers": min_speakers, "max_speakers": max_speakers}
        return "fake-diarize-df"


def _fake_align(segments, align_model, align_metadata, audio, device, return_char_alignments=False):
    return {"segments": segments}


def _fake_assign_word_speakers(diarize_df, transcript_result):
    labels = ["SPEAKER_00", "SPEAKER_01"]
    for i, seg in enumerate(transcript_result["segments"]):
        seg["speaker"] = labels[i % len(labels)]
    return transcript_result


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_dummy_token_for_tests")

    fake_diarize_model = _FakeDiarizeModel()
    fake_asr_model = _FakeAsrModel()

    monkeypatch.setattr(transcribe_server.whisperx, "load_model", lambda *a, **k: fake_asr_model)
    monkeypatch.setattr(
        transcribe_server.whisperx, "load_align_model", lambda *a, **k: (SimpleNamespace(), SimpleNamespace())
    )
    monkeypatch.setattr(transcribe_server.whisperx, "align", _fake_align)
    monkeypatch.setattr(transcribe_server.whisperx, "assign_word_speakers", _fake_assign_word_speakers)
    monkeypatch.setattr(transcribe_server.whisperx, "load_audio", lambda path: np.zeros(16000, dtype=np.float32))
    monkeypatch.setattr(
        transcribe_server.whisperx.diarize, "DiarizationPipeline", lambda *a, **k: fake_diarize_model
    )

    with TestClient(transcribe_server.app) as test_client:
        test_client._fake_diarize_model = fake_diarize_model
        test_client._fake_asr_model = fake_asr_model
        yield test_client


def test_health_reports_models_loaded(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "models_loaded": True}


def test_transcribe_returns_speaker_labeled_segments(client):
    fake_wav_bytes = b"RIFF....WAVEfmt "  # content is irrelevant; load_audio is mocked
    response = client.post(
        "/transcribe",
        files={"file": ("meeting.wav", io.BytesIO(fake_wav_bytes), "audio/wav")},
    )
    assert response.status_code == 200
    body = response.json()

    assert body["language"] == "en"
    assert len(body["segments"]) == 2
    assert body["segments"][0]["speaker"] == "SPEAKER_00"
    assert body["segments"][0]["text"] == "Hello there."
    assert body["segments"][1]["speaker"] == "SPEAKER_01"
    assert "[SPEAKER_00] Hello there." in body["full_text"]
    assert "[SPEAKER_01] General Kenobi." in body["full_text"]
    assert body["model_info"]["whisper_model"] == transcribe_server.config.get("whisper_model", "small")
    assert body["model_info"]["diarization_model"] == transcribe_server.DIARIZATION_MODEL
    assert body["model_info"]["min_speakers"] == transcribe_server.config.get("min_speakers", 2)
    assert body["model_info"]["max_speakers"] == transcribe_server.config.get("max_speakers", 5)


def test_transcribe_passes_speaker_bounds_through_to_diarizer(client):
    fake_wav_bytes = b"RIFF....WAVEfmt "
    response = client.post(
        "/transcribe",
        params={"min_speakers": 3, "max_speakers": 4},
        files={"file": ("meeting.wav", io.BytesIO(fake_wav_bytes), "audio/wav")},
    )
    assert response.status_code == 200
    assert client._fake_diarize_model.last_call == {"min_speakers": 3, "max_speakers": 4}


def test_transcribe_uses_config_defaults_for_speaker_bounds(client):
    fake_wav_bytes = b"RIFF....WAVEfmt "
    response = client.post(
        "/transcribe",
        files={"file": ("meeting.wav", io.BytesIO(fake_wav_bytes), "audio/wav")},
    )
    assert response.status_code == 200
    expected = {
        "min_speakers": transcribe_server.config.get("min_speakers", 2),
        "max_speakers": transcribe_server.config.get("max_speakers", 5),
    }
    assert client._fake_diarize_model.last_call == expected


def _stream_events(response) -> list[dict]:
    return [json.loads(line) for line in response.text.strip().splitlines()]


def test_transcribe_stream_emits_segments_then_complete(client):
    fake_wav_bytes = b"RIFF....WAVEfmt "
    response = client.post(
        "/transcribe-stream",
        files={"file": ("meeting.wav", io.BytesIO(fake_wav_bytes), "audio/wav")},
    )
    assert response.status_code == 200
    events = _stream_events(response)

    segments = [e for e in events if e["type"] == "segment"]
    assert [s["text"] for s in segments] == ["Hello there.", "General Kenobi."]

    complete = events[-1]
    assert complete["type"] == "complete"
    assert complete["language"] == "en"
    assert len(complete["segments"]) == 2
    assert complete["segments"][0]["speaker"] == "SPEAKER_00"
    assert "[SPEAKER_00] Hello there." in complete["full_text"]
    assert "[SPEAKER_01] General Kenobi." in complete["full_text"]
    assert complete["model_info"]["whisper_model"] == transcribe_server.config.get("whisper_model", "small")


def test_transcribe_stream_emits_error_event_when_alignment_fails(client, monkeypatch):
    monkeypatch.setattr(
        transcribe_server.whisperx, "align", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("align blew up"))
    )
    fake_wav_bytes = b"RIFF....WAVEfmt "
    response = client.post(
        "/transcribe-stream",
        files={"file": ("meeting.wav", io.BytesIO(fake_wav_bytes), "audio/wav")},
    )
    # The stream is already HTTP 200 by the time the failure happens — the
    # error travels in-band as the terminal event instead.
    assert response.status_code == 200
    events = _stream_events(response)
    assert events[-1]["type"] == "error"
    assert "align blew up" in events[-1]["detail"]
    assert not any(e["type"] == "complete" for e in events)


def test_transcribe_stream_emits_heartbeats_during_slow_finalize(client, monkeypatch):
    import time

    # Shrink the interval and make align slow enough to cross it a few times,
    # so the align+diarize span is guaranteed to emit at least one heartbeat.
    monkeypatch.setattr(transcribe_server, "HEARTBEAT_INTERVAL_S", 0.05)

    real_align = transcribe_server.whisperx.align

    def slow_align(*args, **kwargs):
        time.sleep(0.2)
        return real_align(*args, **kwargs)

    monkeypatch.setattr(transcribe_server.whisperx, "align", slow_align)

    fake_wav_bytes = b"RIFF....WAVEfmt "
    response = client.post(
        "/transcribe-stream",
        files={"file": ("meeting.wav", io.BytesIO(fake_wav_bytes), "audio/wav")},
    )
    assert response.status_code == 200
    events = _stream_events(response)

    heartbeats = [e for e in events if e["type"] == "heartbeat"]
    assert heartbeats, "expected at least one heartbeat during the slow finalize"
    # heartbeats must precede the terminal complete event, never follow it
    assert events[-1]["type"] == "complete"


def test_transcribe_stream_restores_postprocess_after_request(client):
    fake_wav_bytes = b"RIFF....WAVEfmt "
    client.post(
        "/transcribe-stream",
        files={"file": ("meeting.wav", io.BytesIO(fake_wav_bytes), "audio/wav")},
    )
    # the instance-level shadow must be gone, leaving the class method
    assert "postprocess" not in vars(client._fake_asr_model)


def test_extract_tasks_returns_parsed_and_raw(client, monkeypatch):
    class FakeProvider:
        def extract_tasks(self, transcript):
            assert "Hello there" in transcript
            return '[{"owner": "SPEAKER_00", "task": "say hi back", "due": null}]'

    monkeypatch.setattr(transcribe_server, "get_provider", lambda config: FakeProvider())

    response = client.post("/extract-tasks", json={"transcript": "[SPEAKER_00] Hello there."})
    assert response.status_code == 200
    body = response.json()
    assert body["tasks"] == [{"owner": "SPEAKER_00", "task": "say hi back", "due": None}]
    assert "SPEAKER_00" in body["raw"]
    assert body["provider"] == transcribe_server.config.get("llm_provider", "ollama")


def test_extract_tasks_handles_unparseable_provider_output(client, monkeypatch):
    class FakeProvider:
        def extract_tasks(self, transcript):
            return "I couldn't find any action items."

    monkeypatch.setattr(transcribe_server, "get_provider", lambda config: FakeProvider())

    response = client.post("/extract-tasks", json={"transcript": "small talk only"})
    assert response.status_code == 200
    assert response.json()["tasks"] == []


def test_extract_tasks_degrades_gracefully_when_provider_unreachable(client, monkeypatch):
    """An unreachable LLM backend (e.g. Ollama not running) must not 500 the
    request — task extraction is best-effort on top of transcription."""
    import requests as requests_module

    class FakeUnreachableProvider:
        def extract_tasks(self, transcript):
            raise requests_module.exceptions.ConnectionError(
                "HTTPConnectionPool(host='localhost', port=11434): Max retries exceeded"
            )

    monkeypatch.setattr(transcribe_server, "get_provider", lambda config: FakeUnreachableProvider())

    response = client.post("/extract-tasks", json={"transcript": "[SPEAKER_00] Hello there."})

    assert response.status_code == 200
    body = response.json()
    assert body["tasks"] == []
    assert "task extraction unavailable" in body["raw"]
    assert body["provider"] == transcribe_server.config.get("llm_provider", "ollama")


def test_startup_without_hf_token_raises(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(transcribe_server.whisperx, "load_model", lambda *a, **k: _FakeAsrModel())

    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        with TestClient(transcribe_server.app):
            pass
