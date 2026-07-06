#!/usr/bin/env bash
# Installs the recorder + transcribe_server LaunchAgents for the current user.
#
# LaunchAgents (not LaunchDaemons) are used because both processes need the
# logged-in GUI session: recorder.py needs CoreAudio mic access + global
# hotkeys + a menu bar, and while transcribe_server.py has no GUI needs of its
# own, running it as the same user/session keeps permissions and the venv
# path consistent with recorder.py. LaunchDaemons run as root with no GUI
# session at all, before any user logs in — wrong model for a personal tool
# tied to one user's mic and desktop session.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PYTHON="$PROJECT_DIR/.venv/bin/python"
LAUNCH_AGENTS_DIR="$HOME/Library/LaunchAgents"
# A stable local code-signing identity (Keychain Access > Certificate
# Assistant > Create a Certificate..., type Code Signing) rather than ad-hoc
# ("-"). Ad-hoc signatures embed a hash of the binary's own content, so every
# rebuild produces a different cdhash and silently invalidates any
# Accessibility/Input Monitoring/Microphone grant already made in System
# Settings. Signing with a certificate instead makes the designated
# requirement "identifier ... and certificate leaf = <cert hash>", which
# stays constant across rebuilds as long as the same certificate is used.
CODESIGN_IDENTITY="MeetingRecorderSigning"

if [[ ! -x "$VENV_PYTHON" ]]; then
    echo "error: venv python not found at $VENV_PYTHON" >&2
    echo "Create it first, e.g.: python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt" >&2
    exit 1
fi

if [[ -f "$PROJECT_DIR/.env" ]]; then
    # shellcheck disable=SC1091
    source "$PROJECT_DIR/.env"
fi

if [[ -z "${HF_TOKEN:-}" ]]; then
    echo "error: HF_TOKEN is not set (checked environment and .env)." >&2
    echo "Get a Hugging Face token with Read scope, accept access to" >&2
    echo "  https://huggingface.co/pyannote/speaker-diarization-community-1" >&2
    echo "  https://huggingface.co/pyannote/segmentation-3.0" >&2
    echo "then put 'export HF_TOKEN=hf_...' in $PROJECT_DIR/.env" >&2
    exit 1
fi

mkdir -p "$PROJECT_DIR/logs"
mkdir -p "$LAUNCH_AGENTS_DIR"

# MeetingRecorder.app wraps recorder.py in a real, standalone py2app bundle
# so it has its own bundle identity for macOS TCC (Microphone / Input
# Monitoring / Accessibility / Screen & System Audio Recording) — see
# setup_recorder_app.py and the comment in com.anmol.recorder.plist for why
# a plain `.venv/bin/python recorder.py` LaunchAgent doesn't work. Rebuild +
# re-sign on every install so it always reflects the current
# recorder.py/config.yaml.
APP_BUNDLE="$PROJECT_DIR/MeetingRecorder.app"
echo "Building $APP_BUNDLE (py2app)..."
rm -rf "$PROJECT_DIR/build" "$PROJECT_DIR/dist" "$APP_BUNDLE"
(cd "$PROJECT_DIR" && "$VENV_PYTHON" setup_recorder_app.py py2app) > "$PROJECT_DIR/logs/py2app-build.log" 2>&1
mv "$PROJECT_DIR/dist/MeetingRecorder.app" "$APP_BUNDLE"
rm -rf "$PROJECT_DIR/build" "$PROJECT_DIR/dist"
codesign --force -s "$CODESIGN_IDENTITY" --identifier com.anmol.meetingrecorder "$APP_BUNDLE"
echo "Built and signed $APP_BUNDLE with identity '$CODESIGN_IDENTITY'"

for name in com.anmol.recorder com.anmol.transcribeserver; do
    src="$PROJECT_DIR/$name.plist"
    dest="$LAUNCH_AGENTS_DIR/$name.plist"

    sed \
        -e "s#__VENV_PYTHON__#$VENV_PYTHON#g" \
        -e "s#__PROJECT_DIR__#$PROJECT_DIR#g" \
        -e "s#__HF_TOKEN__#$HF_TOKEN#g" \
        "$src" > "$dest"

    echo "Installed $dest"

    launchctl unload "$dest" 2>/dev/null || true
    launchctl load "$dest"
    echo "Loaded $name"
done

echo
echo "Done. Check status with:"
echo "  launchctl list | grep com.anmol"
echo "Tail logs with:"
echo "  tail -f $PROJECT_DIR/logs/*.log"
