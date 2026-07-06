"""macOS system audio capture via ScreenCaptureKit's audio-only capture
(macOS 13+), used to blend call/app audio into the meeting recording
alongside the mic.

This needs the "Screen & System Audio Recording" grant in Privacy &
Security for MeetingRecorder.app — a separate TCC entry from Microphone /
Input Monitoring, but the same per-bundle-identity mechanics (see the
comment in com.anmol.recorder.plist for why that identity has to be a real
py2app-built bundle rather than a bare venv python process).
"""

from __future__ import annotations

import threading

import numpy as np
import CoreMedia
import objc
import ScreenCaptureKit as sck
from Foundation import NSObject


class _StreamOutput(NSObject, protocols=[objc.protocolNamed("SCStreamOutput")]):
    """Receives CMSampleBuffers from SCStream and forwards decoded PCM frames."""

    def stream_didOutputSampleBuffer_ofType_(self, stream, sample_buffer, output_type):
        if output_type != sck.SCStreamOutputTypeAudio:
            return

        block_buffer = CoreMedia.CMSampleBufferGetDataBuffer(sample_buffer)
        if not block_buffer:
            return

        length = CoreMedia.CMBlockBufferGetDataLength(block_buffer)
        if length == 0:
            return

        status, raw = CoreMedia.CMBlockBufferCopyDataBytes(block_buffer, 0, length, bytearray(length))
        if status != 0:
            return

        # SCStreamConfiguration audio is 32-bit float PCM at the sample
        # rate/channel count we requested — scale into the int16 range the
        # rest of the pipeline (Recorder, wave.open) uses for the mic.
        floats = np.frombuffer(bytes(raw), dtype=np.float32)
        ints = np.clip(floats * 32767.0, -32768, 32767).astype(np.int16).reshape(-1, self.channels)
        self.sink(ints)


class SystemAudioCapture:
    """Captures whatever audio macOS is currently outputting system-wide
    (e.g. the far side of a call, meeting app audio) independently of and in
    parallel with the mic InputStream in Recorder.
    """

    def __init__(self, sample_rate: int, channels: int = 1):
        self.sample_rate = sample_rate
        self.channels = channels
        self._frames: list[np.ndarray] = []
        self._lock = threading.Lock()
        self._stream = None
        self._output: _StreamOutput | None = None

    def _on_audio(self, frame: np.ndarray) -> None:
        with self._lock:
            self._frames.append(frame)

    def start(self) -> None:
        self._frames = []
        ready = threading.Event()
        errors: list[Exception] = []

        def _content_handler(content, error):
            if error is not None:
                errors.append(RuntimeError(str(error)))
                ready.set()
                return

            displays = content.displays()
            if not displays:
                errors.append(RuntimeError("No displays available for ScreenCaptureKit"))
                ready.set()
                return

            content_filter = sck.SCContentFilter.alloc().initWithDisplay_excludingWindows_(displays[0], [])

            config = sck.SCStreamConfiguration.alloc().init()
            config.setCapturesAudio_(True)
            config.setExcludesCurrentProcessAudio_(True)
            config.setSampleRate_(self.sample_rate)
            config.setChannelCount_(self.channels)

            self._output = _StreamOutput.alloc().init()
            self._output.channels = self.channels
            self._output.sink = self._on_audio

            self._stream = sck.SCStream.alloc().initWithFilter_configuration_delegate_(
                content_filter, config, None
            )
            ok, add_error = self._stream.addStreamOutput_type_sampleHandlerQueue_error_(
                self._output, sck.SCStreamOutputTypeAudio, None, None
            )
            if not ok:
                errors.append(RuntimeError(str(add_error)))
                ready.set()
                return

            def _start_handler(start_error):
                if start_error is not None:
                    errors.append(RuntimeError(str(start_error)))
                ready.set()

            self._stream.startCaptureWithCompletionHandler_(_start_handler)

        sck.SCShareableContent.getShareableContentWithCompletionHandler_(_content_handler)

        if not ready.wait(timeout=10):
            raise RuntimeError("Timed out starting ScreenCaptureKit system audio capture")
        if errors:
            raise errors[0]

    def stop(self) -> np.ndarray:
        if self._stream is not None:
            done = threading.Event()
            self._stream.stopCaptureWithCompletionHandler_(lambda error: done.set())
            done.wait(timeout=5)
            self._stream = None

        with self._lock:
            frames, self._frames = self._frames, []

        if not frames:
            return np.zeros((0, self.channels), dtype="int16")
        return np.concatenate(frames, axis=0)
