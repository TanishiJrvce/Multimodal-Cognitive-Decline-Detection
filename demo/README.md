# Live demo

Pick a dataset clip and watch two models score it step by step. Every score is a held-out prediction (the model never saw that speaker). Research prototype, not a diagnostic tool.

## Run it

```bash
# 1. environment (Python 3.10+)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install torch torchaudio transformers scikit-learn soundfile flask joblib

# 2. audio (about 2.5 GB, public DementiaNet folders; takes a while)
python scripts/00_download_audio.py

# 3. 16 kHz audio and WavLM windows (about 5 minutes on an Apple-silicon laptop)
python scripts/20_segment_wavlm.py

# 4. start the server, then open http://localhost:8765
python demo/server.py
```

The saved models (`data/models/demo/`), the Whisper transcripts (`data/processed/seg/transcripts/`) and `demo/clips.csv` are committed, so no ASR or training is needed.

If loading a model fails with a scikit-learn or torch version error, rebuild them (about a minute): `python scripts/24_train_demo_models.py`.

## Notes
- Speaker names and raw file names are omitted from `demo/clips.csv` (which stores only `C000`–`C274`, `S001`–`S141`, and 16-char SHA-256 file hashes) and are never sent to the browser.
- `demo/server.py` automatically selects `cuda`, `mps`, or `cpu`.
- Server start-up takes 10 to 20 seconds while WavLM and BERT load.
- Port 8765 must be free.
