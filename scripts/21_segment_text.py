"""Transcribe with ONE fixed ASR model (faster-whisper small.en, disfluency-preserving prompt),
then build per-window text and frozen BERT embeddings aligned to scripts/20 windows.

Output (data/processed/seg/): transcripts/<file>.json, bert_seg.npy float16 (n_windows, 768) mean-pooled last layer,
  text_stats.csv (n_words per window). Windows with <3 words get a zero vector and n_words recorded (masked in training).
Usage: python scripts/21_segment_text.py [--model small.en] [--limit N]
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, torch, soundfile as sf
from tqdm import tqdm
ap = argparse.ArgumentParser(); ap.add_argument("--model", default="small.en"); ap.add_argument("--limit", type=int)
ap.add_argument("--overwrite-asr", action="store_true", help="Re-transcribe if cached JSON model differs")
a = ap.parse_args()
root = Path(__file__).resolve().parents[1]; out = root / "data/processed/seg"; (out / "transcripts").mkdir(exist_ok=True)
idx = pd.read_csv(out / "seg_index.csv"); files = idx.file.drop_duplicates().tolist()
if a.limit: files = files[: a.limit]
PROMPT = "Um, so, uh, I was, I was thinking, you know, like, hmm... well, I mean, yeah."
todo_asr = []
for f in files:
    p = out / "transcripts" / f"{f}.json"
    if p.exists():
        meta = json.loads(p.read_text(encoding="utf-8"))
        if meta.get("model") != a.model:
            if not a.overwrite_asr:
                raise ValueError(f"Transcript {p.name} has model={meta.get('model')!r}, expected {a.model!r}. Pass --overwrite-asr to regenerate.")
            todo_asr.append(f)
    else:
        todo_asr.append(f)
if todo_asr:
    from faster_whisper import WhisperModel
    asr = WhisperModel(a.model, device="cpu", compute_type="int8")
    for f in tqdm(todo_asr, desc="ASR"):
        p = out / "transcripts" / f"{f}.json"
        segs, _ = asr.transcribe(sf.read(out / "audio16k" / f"{f}.wav", dtype="float32")[0], language="en", word_timestamps=True,
                                 initial_prompt=PROMPT, condition_on_previous_text=False, vad_filter=False, beam_size=1)
        words = [dict(w=w.word.strip(), s=w.start, e=w.end) for s in segs for w in (s.words or [])]
        p.write_text(json.dumps(dict(model=a.model, words=words)), encoding="utf-8")
from transformers import BertTokenizerFast, BertModel
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
try:
    tok = BertTokenizerFast.from_pretrained("bert-base-uncased", local_files_only=True)
    bert = BertModel.from_pretrained("bert-base-uncased", local_files_only=True).to(dev).eval()
except OSError:
    tok = BertTokenizerFast.from_pretrained("bert-base-uncased")
    bert = BertModel.from_pretrained("bert-base-uncased").to(dev).eval()
idx = idx[idx.file.isin(files)].reset_index(drop=True); X = np.zeros((len(idx), 768), "float16"); nw = []
cache = {f: json.loads((out / "transcripts" / f"{f}.json").read_text(encoding="utf-8"))["words"] for f in files}
for i, r in enumerate(idx.itertuples()):
    ws = [w["w"] for w in cache[r.file] if r.start_s <= (w["s"] + w["e"]) / 2 < r.end_s]; nw.append(len(ws))
    if len(ws) >= 3:
        t = tok(" ".join(ws), return_tensors="pt", truncation=True, max_length=128).to(dev)
        with torch.no_grad(): h = bert(**t).last_hidden_state[0]
        X[i] = h.mean(0).cpu().numpy()
np.save(out / "bert_seg.npy", X); idx.assign(n_words=nw).to_csv(out / "text_stats.csv", index=False)
print("done", len(idx), "windows; with text:", sum(n >= 3 for n in nw))
