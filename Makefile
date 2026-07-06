.PHONY: help install build-app test status start start-transcribe start-recorder stop restart \
        restart-recorder restart-transcribeserver \
        logs logs-recorder logs-transcribeserver \
        run-recorder run-transcribeserver

LAUNCH_AGENTS_DIR := $(HOME)/Library/LaunchAgents
RECORDER_PLIST    := $(LAUNCH_AGENTS_DIR)/com.anmol.recorder.plist
SERVER_PLIST      := $(LAUNCH_AGENTS_DIR)/com.anmol.transcribeserver.plist
VENV_PYTHON       := .venv/bin/python
# A stable local code-signing identity (Keychain Access > Certificate
# Assistant > Create a Certificate..., type Code Signing) rather than ad-hoc
# ("-"). Ad-hoc signatures embed a hash of the binary's own content, so every
# rebuild produces a different cdhash and silently invalidates any
# Accessibility/Input Monitoring/Microphone grant already made in System
# Settings (confirmed via `log show --predicate 'process == "tccd"'` showing
# "Failed to match existing code requirement" against stale cdhashes).
# Signing with a certificate instead makes the designated requirement
# "identifier ... and certificate leaf = <cert hash>", which stays constant
# across rebuilds as long as the same certificate is used.
CODESIGN_IDENTITY := MeetingRecorderSigning

help:
	@echo "Targets:"
	@echo "  make install               - rebuild MeetingRecorder.app + install/reinstall both LaunchAgents (./install.sh)"
	@echo "  make build-app             - rebuild + re-sign MeetingRecorder.app only, without touching LaunchAgents"
	@echo "  make test                  - run the pytest suite"
	@echo "  make status                - show whether both LaunchAgents are loaded/running"
	@echo "  make start                 - load both LaunchAgents"
	@echo "  make start-transcribe      - load the transcribe server"
	@echo "  make start-recorder        - load the recorder"
	@echo "  make stop                  - unload both LaunchAgents"
	@echo "  make restart               - unload + load both LaunchAgents"
	@echo "  make restart-recorder      - unload + load just the recorder"
	@echo "  make restart-transcribeserver - unload + load just the transcribe server"
	@echo "  make logs                  - tail all four log files"
	@echo "  make logs-recorder         - tail recorder logs only"
	@echo "  make logs-transcribeserver - tail transcribe server logs only"
	@echo "  make run-recorder          - run recorder.py directly in the foreground (general debugging only — see note above run-recorder)"
	@echo "  make run-transcribeserver  - run transcribe_server.py in the foreground (for debugging)"

install:
	./install.sh

# Rebuilds MeetingRecorder.app (see setup_recorder_app.py) without touching
# LaunchAgents — useful after editing recorder.py/config.yaml. Follow with
# `make restart-recorder` to pick it up. install.sh does the same as part of
# `make install`.
build-app:
	rm -rf build dist MeetingRecorder.app
	$(VENV_PYTHON) setup_recorder_app.py py2app
	mv dist/MeetingRecorder.app MeetingRecorder.app
	rm -rf build dist
	codesign --force -s "$(CODESIGN_IDENTITY)" --identifier com.anmol.meetingrecorder MeetingRecorder.app

test:
	$(VENV_PYTHON) -m pytest tests/ -v

status:
	@launchctl list | grep com.anmol || echo "Neither LaunchAgent is currently loaded."

start: start-transcribe start-recorder

start-transcribe:
	launchctl load $(SERVER_PLIST)
	@$(MAKE) status

start-recorder:
	launchctl load $(RECORDER_PLIST)
	@$(MAKE) status

stop:
	-launchctl unload $(RECORDER_PLIST)
	-launchctl unload $(SERVER_PLIST)
	@$(MAKE) status

restart: restart-recorder restart-transcribeserver

restart-recorder:
	-launchctl unload $(RECORDER_PLIST)
	launchctl load $(RECORDER_PLIST)
	@launchctl list | grep com.anmol.recorder

restart-transcribeserver:
	-launchctl unload $(SERVER_PLIST)
	launchctl load $(SERVER_PLIST)
	@launchctl list | grep com.anmol.transcribeserver

logs:
	tail -f logs/recorder.out.log logs/recorder.err.log logs/transcribeserver.out.log logs/transcribeserver.err.log

logs-recorder:
	tail -f logs/recorder.out.log logs/recorder.err.log

logs-transcribeserver:
	tail -f logs/transcribeserver.out.log logs/transcribeserver.err.log

# Runs recorder.py directly via the venv's python rather than through
# MeetingRecorder.app — fine for general logic debugging, but NOT
# representative of mic/hotkey permission behavior: this path re-execs into
# a shared, machine-wide Python.app (see setup_recorder_app.py) with a
# different TCC identity than the built app LaunchAgents actually run. To
# debug permission issues, use `make restart-recorder` + `make logs-recorder`
# against the real MeetingRecorder.app instead.
run-recorder:
	$(VENV_PYTHON) recorder.py

run-transcribeserver:
	$(VENV_PYTHON) transcribe_server.py
