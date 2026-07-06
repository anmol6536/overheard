"""FastAPI transcription + diarization + task-extraction service.

Models (WhisperX ASR, alignment, pyannote diarization) are loaded ONCE at
process startup and kept resident in memory — this is the whole performance
argument for running a persistent server instead of shelling out to the
whisperx CLI per file.
"""

from __future__ import annotations

import json
import os
import queue
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Callable, Optional

import yaml
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

import whisperx
import whisperx.diarize  # whisperx's top-level package only lazy-loads submodules on
                          # demand; DiarizationPipeline must be imported explicitly
                          # rather than relying on whisperx.diarize being reachable as
                          # an attribute (it otherwise only becomes so as a side effect
                          # of the VAD backend's own internal import of this module).
from llm_providers import get_provider, parse_tasks_json

CONFIG_PATH = Path(__file__).parent / "config.yaml"
DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


config = load_config()

# Populated once at startup (see `lifespan` below); never re-loaded per-request.
_state: dict = {
    "asr_model": None,
    "align_model": None,
    "align_metadata": None,
    "diarize_model": None,
}

# `_run_asr` temporarily shadows `postprocess` on the resident (shared) ASR
# pipeline, so concurrent transcription requests must be serialized or one
# request's segments would be routed into another's stream.
_pipeline_lock = threading.Lock()


def load_models() -> None:
    device = config.get("device", "cpu")
    compute_type = config.get("compute_type", "int8")
    whisper_model = config.get("whisper_model", "small")
    language = config.get("language", "en")

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise RuntimeError(
            "HF_TOKEN is not set. A Hugging Face token (Read scope) with access "
            "accepted on pyannote/speaker-diarization-community-1 and "
            "pyannote/segmentation-3.0 is required for diarization."
        )

    print(f"Loading WhisperX ASR model '{whisper_model}' (device={device}, compute_type={compute_type})...")
    _state["asr_model"] = whisperx.load_model(whisper_model, device=device, compute_type=compute_type, language=language)

    print(f"Loading alignment model for language '{language}'...")
    align_model, align_metadata = whisperx.load_align_model(language_code=language, device=device)
    _state["align_model"] = align_model
    _state["align_metadata"] = align_metadata

    print("Loading pyannote diarization pipeline...")
    _state["diarize_model"] = whisperx.diarize.DiarizationPipeline(model_name=DIARIZATION_MODEL, token=hf_token, device=device)

    print("All models loaded — server ready.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_models()
    yield


app = FastAPI(title="Local Meeting Recorder — Transcription Service", lifespan=lifespan)


class TaskExtractionRequest(BaseModel):
    transcript: str


class SpeakerSegment(BaseModel):
    start: float
    end: float
    speaker: Optional[str] = None
    text: str


class TranscribeResponse(BaseModel):
    language: str
    segments: list[SpeakerSegment]
    full_text: str
    model_info: dict


class ExtractTasksResponse(BaseModel):
    tasks: list[dict]
    raw: str
    provider: Optional[str] = None


BATCH_SIZE = 8

# How often /transcribe-stream emits a heartbeat while align+diarize runs
# (that span produces no output of its own). Must stay well under the client's
# per-read timeout (recorder.py's requests timeout) so the connection never
# looks stalled.
HEARTBEAT_INTERVAL_S = 30


def _run_asr(asr_model, audio, batch_size: int, on_segment_text: Optional[Callable[[str], None]] = None) -> dict:
    """Run the stock FasterWhisperPipeline.transcribe(), optionally observing
    each segment's text as it completes.

    whisperx 3.8.6 has no text-bearing progress hook (progress_callback is
    percent-only), but every segment funnels through
    ``pipeline.postprocess({'text': ..., ...})`` exactly once, in order, via
    the HF PipelineIterator — so shadowing `postprocess` on the instance for
    the duration of the call observes segment text without altering results.
    Callers must hold `_pipeline_lock`.
    """
    if on_segment_text is None:
        return asr_model.transcribe(audio, batch_size=batch_size)

    original = asr_model.postprocess

    def wrapped(model_outputs):
        out = original(model_outputs)
        text = out["text"]
        # batch_size in {0, 1, None} leaves the per-item list un-unwrapped
        texts = text if isinstance(text, list) else [text]
        for t in texts:
            on_segment_text(t.strip())
        return out

    asr_model.postprocess = wrapped
    try:
        return asr_model.transcribe(audio, batch_size=batch_size)
    finally:
        del asr_model.postprocess


def _finalize_transcription(result: dict, audio, min_speakers: int, max_speakers: int) -> TranscribeResponse:
    """Align + diarize a raw ASR result and build the full response."""
    device = config.get("device", "cpu")
    language = result.get("language", config.get("language", "en"))

    result = whisperx.align(
        result["segments"],
        _state["align_model"],
        _state["align_metadata"],
        audio,
        device,
        return_char_alignments=False,
    )

    diarize_df = _state["diarize_model"](
        audio,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
    )
    result = whisperx.assign_word_speakers(diarize_df, result)

    segments = [
        SpeakerSegment(
            start=seg.get("start", 0.0),
            end=seg.get("end", 0.0),
            speaker=seg.get("speaker"),
            text=seg.get("text", "").strip(),
        )
        for seg in result.get("segments", [])
    ]
    full_text = "\n".join(f"[{s.speaker or 'UNKNOWN'}] {s.text}" for s in segments)

    model_info = {
        "whisper_model": config.get("whisper_model", "small"),
        "compute_type": config.get("compute_type", "int8"),
        "device": device,
        "language": language,
        "diarization_model": DIARIZATION_MODEL,
        "min_speakers": min_speakers,
        "max_speakers": max_speakers,
    }
    return TranscribeResponse(language=language, segments=segments, full_text=full_text, model_info=model_info)


async def _save_upload_to_tempfile(file: UploadFile) -> str:
    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        return tmp.name


@app.post("/transcribe", response_model=TranscribeResponse)
async def transcribe(
    file: UploadFile = File(...),
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
) -> TranscribeResponse:
    if _state["asr_model"] is None:
        raise HTTPException(status_code=503, detail="Models are still loading")

    min_speakers = min_speakers or config.get("min_speakers", 2)
    max_speakers = max_speakers or config.get("max_speakers", 5)

    tmp_path = await _save_upload_to_tempfile(file)
    try:
        with _pipeline_lock:
            audio = whisperx.load_audio(tmp_path)
            result = _run_asr(_state["asr_model"], audio, BATCH_SIZE)
            return _finalize_transcription(result, audio, min_speakers, max_speakers)
    finally:
        os.unlink(tmp_path)


@app.post("/transcribe-stream")
async def transcribe_stream(
    file: UploadFile = File(...),
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
) -> StreamingResponse:
    """NDJSON streaming variant of /transcribe.

    Emits one JSON object per line: ``{"type": "segment", "text": ...}`` for
    each ASR segment as it completes (unlabeled — speakers can only be
    assigned once diarization has seen the whole file), informational
    ``{"type": "stage", ...}`` events, periodic ``{"type": "heartbeat"}``
    events emitted whenever the pipeline goes ``HEARTBEAT_INTERVAL_S`` without
    producing anything (the VAD pass, the wait for the first ASR segment, and
    the align+diarize span each fall silent for minutes on CPU — the
    heartbeat keeps the connection from tripping the client's read timeout),
    then a final ``{"type": "complete", ...}`` carrying the same fields as the
    /transcribe response. Errors after the stream has started arrive in-band
    as ``{"type": "error", "detail": ...}`` (the HTTP 200 status is already on
    the wire by then).
    """
    if _state["asr_model"] is None:
        raise HTTPException(status_code=503, detail="Models are still loading")

    resolved_min = min_speakers or config.get("min_speakers", 2)
    resolved_max = max_speakers or config.get("max_speakers", 5)

    tmp_path = await _save_upload_to_tempfile(file)

    def generate():
        # Sync generator: Starlette iterates it in a threadpool, so the
        # CPU-bound ASR/align/diarize work never blocks the event loop.
        # Temp-file cleanup must live here, not in the handler — the
        # response outlives the handler call.
        #
        # The whole pipeline (load_audio → VAD+ASR → align+diarize) runs on a
        # single worker thread that pushes typed events onto `q`. The
        # generator drains `q` with a HEARTBEAT_INTERVAL_S timeout on every
        # get(), emitting a heartbeat on any silent gap — this matters because
        # several phases (the VAD pass and the wait for the first ASR segment,
        # then the align+diarize span) produce no output for minutes on CPU,
        # and each would otherwise trip the client's per-read timeout.
        q: queue.Queue = queue.Queue()

        def worker() -> None:
            try:
                with _pipeline_lock:
                    audio = whisperx.load_audio(tmp_path)
                    result = _run_asr(
                        _state["asr_model"], audio, BATCH_SIZE,
                        lambda text: q.put({"type": "segment", "text": text}),
                    )
                    q.put({"type": "stage", "stage": "aligning"})
                    response = _finalize_transcription(result, audio, resolved_min, resolved_max)
                    q.put({"type": "complete", **response.model_dump()})
            except Exception as exc:  # noqa: BLE001 - reported in-band by the generator
                q.put({"type": "error", "detail": str(exc)})
            finally:
                q.put(None)  # sentinel: worker is done

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        try:
            while True:
                try:
                    event = q.get(timeout=HEARTBEAT_INTERVAL_S)
                except queue.Empty:
                    # No pipeline event this interval — the current phase is
                    # mid-computation and silent. Keep the connection alive.
                    yield json.dumps({"type": "heartbeat"}) + "\n"
                    continue
                if event is None:
                    break
                yield json.dumps(event) + "\n"
        finally:
            thread.join()
            os.unlink(tmp_path)

    return StreamingResponse(generate(), media_type="application/x-ndjson")


@app.post("/extract-tasks", response_model=ExtractTasksResponse)
async def extract_tasks(request: TaskExtractionRequest) -> ExtractTasksResponse:
    # Task extraction is a best-effort add-on to transcription, not a required
    # step — an unreachable/misconfigured LLM provider (e.g. Ollama not
    # running) degrades to an empty task list instead of failing the request.
    provider_name = config.get("llm_provider", "ollama")
    try:
        provider = get_provider(config)
        raw = provider.extract_tasks(request.transcript)
    except Exception as exc:
        return ExtractTasksResponse(tasks=[], raw=f"task extraction unavailable: {exc}", provider=provider_name)

    tasks = parse_tasks_json(raw)
    return ExtractTasksResponse(tasks=tasks, raw=raw, provider=provider_name)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "models_loaded": _state["asr_model"] is not None}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
