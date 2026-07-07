# Running transcribe_server as a systemd service (GPU host)

`transcribe-server.service` runs `transcribe_server.py` on the remote CUDA box
(`vm-ollama-ds-sandbox`, NVIDIA T4) so it starts at boot, restarts on crash,
and survives SSH disconnects. The Mac's `recorder.py` reaches it over the Azure
VPN via `server_url` in `config.yaml`.

This assumes the repo is cloned at `/home/ubuntu/overheard` with a `.venv`
holding the CUDA torch build + `requirements-server.txt`, and `config.yaml`
on the VM set to `device: cuda`, `compute_type: float16` — see "Running the
transcription server on a remote GPU host" in the repo README for that setup.

## Install (on the VM)

```sh
# 1. Copy the unit into place
sudo cp /home/ubuntu/overheard/service/transcribe-server.service \
        /etc/systemd/system/transcribe-server.service

# 2. Provide HF_TOKEN via a root-only env file (pyannote models are gated)
echo 'HF_TOKEN=hf_...' | sudo tee /etc/transcribe-server.env > /dev/null
sudo chmod 600 /etc/transcribe-server.env

# 3. Stop any foreground uvicorn first (frees port 8000), then enable + start
sudo systemctl daemon-reload
sudo systemctl enable transcribe-server.service   # start at boot
sudo systemctl start transcribe-server.service
```

## Verify

```sh
sudo systemctl status transcribe-server.service --no-pager
journalctl -u transcribe-server.service -f    # watch for "All models loaded — server ready."
curl -s http://localhost:8000/health          # {"status":"ok","models_loaded":true}
```

## Notes

- systemd starts the server when the VM **boots** — but something still has to
  start the VM itself (`az vm start -g RG-VRE-PD-EU-01 -n vm-ollama-ds-sandbox`),
  since it's deallocated when idle to save cost.
- `Restart=on-failure` (not `always`) so a deliberate `systemctl stop` stays
  stopped.
- After editing `config.yaml` on the VM (e.g. changing the whisper model),
  `sudo systemctl restart transcribe-server.service` to reload it.
- The token in `/etc/transcribe-server.env` is the same HF read token the Mac
  uses; rotate it at huggingface.co/settings/tokens if it's ever exposed.
