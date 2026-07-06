"""py2app build script for MeetingRecorder.app.

Builds recorder.py into a real, standalone .app bundle with its own embedded
interpreter — as opposed to running via `.venv/bin/python` directly (whose
underlying framework binary re-execs into a shared, machine-wide
`Resources/Python.app/Contents/MacOS/Python` process the moment rumps needs a
WindowServer connection, which has its own fixed `org.python.python` bundle
identity). A py2app-built app never needs that re-exec — it's already a
proper bundle — so macOS TCC can grant Microphone/Input Monitoring to this
app specifically, independent of every other Python script on the machine.

Build with:
    .venv/bin/python setup_recorder_app.py py2app

Output lands in dist/MeetingRecorder.app; install.sh copies it to
MeetingRecorder.app at the project root and (re-)signs it.
"""

from setuptools import setup

APP = ["recorder.py"]
# The assets/ menu bar icons land in Contents/Resources/assets/, next to the
# main script — matching recorder.py's Path(__file__).parent / "assets" lookup.
DATA_FILES = [
    "config.yaml",
    (
        "assets",
        [
            "assets/menubar_idle.png",
            "assets/menubar_recording.png",
            "assets/menubar_processing.png",
        ],
    ),
]
OPTIONS = {
    "argv_emulation": False,
    "iconfile": None,
    "plist": {
        "CFBundleName": "MeetingRecorder",
        "CFBundleDisplayName": "Meeting Recorder",
        "CFBundleIdentifier": "com.anmol.meetingrecorder",
        "CFBundleShortVersionString": "1.0",
        "CFBundleVersion": "1",
        "LSUIElement": True,
        "NSMicrophoneUsageDescription": (
            "Meeting Recorder needs microphone access to record meetings for transcription."
        ),
    },
    # rumps/pynput/sounddevice aren't picked up by modulegraph's static
    # analysis alone (sounddevice loads its bundled libportaudio.dylib via
    # ctypes at runtime; pynput picks its backend module dynamically based on
    # platform) — list them explicitly so py2app includes their package data.
    # ScreenCaptureKit/CoreMedia (system_audio.py) are PyObjC framework
    # bindings — pure Python + generated metadata, no bundled binaries of
    # their own (they call into /System/Library/Frameworks/ at runtime), but
    # still need to be listed for the same static-analysis reason.
    "packages": [
        "rumps",
        "pynput",
        "sounddevice",
        "_sounddevice_data",
        "ScreenCaptureKit",
        "CoreMedia",
    ],
}

setup(
    app=APP,
    data_files=DATA_FILES,
    options={"py2app": OPTIONS},
    setup_requires=["py2app"],
)
