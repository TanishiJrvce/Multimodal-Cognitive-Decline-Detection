"""Preprocess audio to 16 kHz mono and extract per-window, per-layer WavLM embeddings.

Windows: 10 s, hop 5 s; a final window shorter than 4 s is dropped (unless the whole recording is shorter).
Output (data/processed/seg/):
  audio16k/<file>.wav
  wavlm_layers.npy   float16 (n_windows, 13, 768)  mean over time of each hidden state (layer 0 = CNN/pos embeddings)
  seg_index.csv      file, speaker, label, win, start_s, end_s
Frozen model, no fine-tuning. Usage: python scripts/20_segment_wavlm.py [--limit N]
"""
import argparse, math, glob
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, torch
from scipy.signal import resample_poly
from tqdm import tqdm
from transformers import Wav2Vec2FeatureExtractor, WavLMModel

ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int); a = ap.parse_args()
root = Path(__file__).resolve().parents[1]; out = root / "data/processed/seg"; (out / "audio16k").mkdir(parents=True, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"); print("device", dev)
WIN, HOP, MIN_TAIL = 10.0, 5.0, 4.0
try:
    proc = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus", local_files_only=True)
    model = WavLMModel.from_pretrained("microsoft/wavlm-base-plus", local_files_only=True).to(dev).eval()
except OSError:
    proc = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")
    model = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").to(dev).eval()
m = pd.read_csv(root / "data/processed/manifest.csv")
if a.limit: m = m.head(a.limit)

def load16k(p):
    x, sr = sf.read(p, always_2d=True, dtype="float32"); x = x.mean(1); x -= x.mean()
    g = math.gcd(16000, sr); x = resample_poly(x, 16000 // g, sr // g).astype("float32")
    return x / max(1e-9, np.abs(x).max()) * 10 ** (-1 / 20)

FILES = glob.glob(str(root / "data/raw/audio/*/*/*.wav"))
emb, idx = [], []
for r in tqdm(m.itertuples(), total=len(m)):
    hits = [h for h in FILES if Path(h).stem == r.file]  # match on file stem (speaker folder names may differ in punctuation)
    if len(hits) != 1 and hasattr(r, "audio_path") and isinstance(r.audio_path, str) and (root / r.audio_path).exists():
        hits = [str(root / r.audio_path)]
    assert len(hits) == 1, (r.file, hits)
    x = load16k(hits[0]); sf.write(out / "audio16k" / f"{r.file}.wav", x, 16000)
    n = len(x) / 16000; starts = [0.0]
    while starts[-1] + WIN < n: starts.append(starts[-1] + HOP)
    starts = [s for s in starts if (n - s) >= MIN_TAIL or s == 0.0]
    for w, s in enumerate(starts):
        seg = x[int(s * 16000): int(min(n, s + WIN) * 16000)]
        inp = proc(seg, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            hs = model(inp.input_values.to(dev), output_hidden_states=True).hidden_states
        emb.append(torch.stack([h[0].mean(0) for h in hs]).cpu().numpy().astype("float16"))
        idx.append(dict(file=r.file, speaker=r.speaker, label=r.label, win=w, start_s=s, end_s=min(n, s + WIN)))
np.save(out / "wavlm_layers.npy", np.stack(emb)); pd.DataFrame(idx).to_csv(out / "seg_index.csv", index=False)
print("windows", len(idx), "recordings", m.file.nunique())
