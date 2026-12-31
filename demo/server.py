"""Local live demo: pick a dataset clip, watch the pipeline run, see held-out model outputs.

Run:  python demo/server.py        then open http://localhost:8765
Needs: data/models/demo/ (scripts/24_train_demo_models.py), data/processed/seg/ (scripts/20, 21), data/results/v4/oof_predictions_v4.csv.

Models A and B (V3) run live. V4 is a saved held-out score, looked up rather than computed (see demo/v4_scores.py).

Honesty rules baked in:
  * every clip is scored by the fold model that never saw that clip's speaker (held-out prediction);
  * speaker names / file names are never sent to the browser (anonymised clip + speaker ids);
  * the ground-truth group is revealed only in the final event, after the prediction.
Research prototype: NOT a diagnostic tool.
"""
import hashlib, importlib.util, json, sys, threading, math
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, torch, joblib
from flask import Flask, Response, abort, jsonify, send_file, send_from_directory

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("v3", ROOT / "scripts/22_train_segments_v3.py")
v3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v3)
from transformers import Wav2Vec2FeatureExtractor, WavLMModel, BertTokenizerFast, BertModel
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v4_scores import load_v4

SEG = ROOT / "data/processed/seg"; MODELS = ROOT / "data/models/demo"
WIN, HOP, MIN_TAIL, KMAX = 10.0, 5.0, 4.0, v3.KMAX
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
clips = pd.read_csv(ROOT / "demo/clips.csv").set_index("clip_id")
feat = pd.read_csv(ROOT / "data/processed/features_acoustic.csv").merge(
    pd.read_csv(ROOT / "data/processed/features_linguistic.csv"), on="file").set_index("file")
HASH_TO_FILE = {hashlib.sha256(str(fn).encode("utf-8")).hexdigest()[:16]: str(fn) for fn in feat.index}


def resolve_clip_file(row) -> str:
    if "file" in row.index and pd.notna(row["file"]):
        return str(row["file"])
    h = str(row["file_sha256"])
    if h not in HASH_TO_FILE:
        abort(404)
    return HASH_TO_FILE[h]
FEATS = {"speech_rate": "Speech rate (words/s)", "pause_ratio": "Share of time paused", "pause_mean_s": "Mean pause length (s)",
         "mattr50": "Lexical diversity", "filler_rate": "Filler rate"}

print("loading models on", dev, flush=True)
try:
    proc = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus", local_files_only=True)
    wavlm = WavLMModel.from_pretrained("microsoft/wavlm-base-plus", local_files_only=True).to(dev).eval()
    tok = BertTokenizerFast.from_pretrained("bert-base-uncased", local_files_only=True)
    bert = BertModel.from_pretrained("bert-base-uncased", local_files_only=True).to(dev).eval()
except OSError:
    proc = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")
    wavlm = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").to(dev).eval()
    tok = BertTokenizerFast.from_pretrained("bert-base-uncased")
    bert = BertModel.from_pretrained("bert-base-uncased").to(dev).eval()
_W = np.load(SEG / "wavlm_layers.npy").astype(np.float32); _norm = np.linalg.norm(_W, axis=2)       # (windows, 13)
NORM_MU, NORM_SD = _norm.mean(0), _norm.std(0) + 1e-6; del _W
LR = {k: joblib.load(MODELS / f"lr_fold{k}.joblib") for k in range(5)}
ATT = {}
for k in range(5):
    ck = torch.load(MODELS / f"att_fold{k}.pt", weights_only=False); net = v3.SegNet(True, True); net.load_state_dict(ck["state"]); net.eval()
    ATT[k] = (net, np.asarray(ck["train_prog"]))
V4, V4_SUMMARY = load_v4(ROOT, clips)
LOCK = threading.Lock()
app = Flask(__name__, static_folder=str(Path(__file__).parent / "static"))


def ev(kind, **kw): return f"data: {json.dumps(dict(kind=kind, **kw), default=float)}\n\n"
sig = lambda x: 1 / (1 + math.exp(-x))


def windows_for(n):
    starts = [0.0]
    while starts[-1] + WIN < n: starts.append(starts[-1] + HOP)
    return [(s, min(n, s + WIN)) for s in starts if (n - s) >= MIN_TAIL or s == 0.0][:KMAX]


@app.get("/")
def index(): return send_from_directory(app.static_folder, "index.html")


@app.get("/api/clips")
def api_clips():
    return jsonify([dict(id=i, speaker=r.speaker_id, duration=round(float(r.duration_s), 1)) for i, r in clips.iterrows()])


@app.get("/api/audio/<cid>")
def api_audio(cid):
    if cid not in clips.index: abort(404)
    fname = resolve_clip_file(clips.loc[cid])
    return send_file(SEG / "audio16k" / f"{fname}.wav", mimetype="audio/wav")


def analyze(cid):
    r = clips.loc[cid]; fname = resolve_clip_file(r); fold = int(r.fold); x, sr = sf.read(SEG / "audio16k" / f"{fname}.wav", dtype="float32"); n = len(x) / sr
    yield ev("start", clip=cid, speaker=r.speaker_id, device=dev, fold=fold)
    env = np.abs(x[: len(x) // 400 * 400]).reshape(400, -1).max(1)
    wins = windows_for(n)
    yield ev("audio", duration=n, sr=sr, envelope=(env / max(env.max(), 1e-9)).round(3).tolist(), windows=[list(w) for w in wins])
    # --- WavLM, window by window (live) ---
    layers = []
    for w, (s, e) in enumerate(wins):
        inp = proc(x[int(s * sr): int(e * sr)], sampling_rate=sr, return_tensors="pt")
        with torch.no_grad(): hs = wavlm(inp.input_values.to(dev), output_hidden_states=True).hidden_states
        emb = torch.stack([h[0].mean(0) for h in hs]).cpu().numpy(); layers.append(emb)
        energy = ((np.linalg.norm(emb, axis=1) - NORM_MU) / NORM_SD).round(2).tolist()
        yield ev("wavlm_window", w=w, energy=energy)
    A = np.stack(layers).astype(np.float16); K = len(wins)
    # --- transcript (cached Whisper small.en) + live BERT per window ---
    words = json.loads((SEG / "transcripts" / f"{fname}.json").read_text(encoding="utf-8"))["words"]
    T = np.zeros((K, 768), np.float32); tmask = np.zeros(K, np.float32); wcount = []
    for w, (s, e) in enumerate(wins):
        ws = [q["w"] for q in words if s <= (q["s"] + q["e"]) / 2 < e]; wcount.append(len(ws))
        if len(ws) >= 3:
            t = tok(" ".join(ws), return_tensors="pt", truncation=True, max_length=128).to(dev)
            with torch.no_grad(): T[w] = bert(**t).last_hidden_state[0].mean(0).cpu().numpy()
            tmask[w] = 1
    yield ev("transcript", words=[dict(w=q["w"], s=round(q["s"], 2), e=round(q["e"], 2)) for q in words], per_window=wcount, source="Whisper small.en (cached)")
    # --- Model A: linear probe on WavLM layers 4-9 ---
    lr = LR[fold]; rec = A[:, 4:10].astype(np.float32).mean((0, 1))[None]
    sc, pca, clf = lr.named_steps["standardscaler"], lr.named_steps["pca"], lr.named_steps["logisticregression"]
    pcs = pca.transform(sc.transform(rec))[0]; contrib = pcs * clf.coef_[0]; logit = float(contrib.sum() + clf.intercept_[0]); p_lr = sig(logit)
    wprobe = lr.predict_proba(A[:, 4:10].astype(np.float32).mean(1))[:, 1]
    yield ev("probe", pcs=pcs.round(3).tolist(), contrib=contrib.round(3).tolist(), intercept=float(clf.intercept_[0]), logit=logit, prob=p_lr,
             window_scores=wprobe.round(3).tolist(), var_explained=pca.explained_variance_ratio_.round(4).tolist())
    # --- Model B: attention network (audio+text, joint with ranking loss) ---
    net, train_prog = ATT[fold]
    Ab = np.zeros((1, v3.KMAX, 13, 768), np.float32); Tb = np.zeros((1, v3.KMAX, 768), np.float32)
    tm = np.zeros((1, v3.KMAX), np.float32); sm = np.zeros((1, v3.KMAX), bool)
    Ab[0, :K] = A; Tb[0, :K] = T; tm[0, :K] = tmask; sm[0, :K] = True
    with torch.no_grad():
        lg, ps, wt = net(torch.as_tensor(Ab), torch.as_tensor(Tb), torch.as_tensor(tm), torch.as_tensor(sm), return_attn=True)
        lw = torch.softmax(net.layer_w, 0).numpy()
    prog = float(ps[0]); pct = float((train_prog < prog).mean())
    yield ev("attention", weights=wt[0, :K].numpy().round(4).tolist(), layer_weights=lw.round(4).tolist(), prob=sig(float(lg[0])), prog=prog, prog_percentile=pct)
    # --- V4 multi-encoder ensemble (saved held-out score, not run live) ---
    yield ev("v4", **V4[cid])
    # --- interpretable handcrafted features (precomputed) ---
    fr = feat.loc[fname]; out = []
    for k, label in FEATS.items():
        col = feat[k].dropna(); out.append(dict(key=k, label=label, value=float(fr[k]), percentile=float((col < fr[k]).mean())))
    yield ev("features", items=out)
    # --- verdict (ground truth revealed only here) ---
    h0 = np.histogram(clips[clips.label == 0].lr_prob, bins=10, range=(0.2, 0.8))[0].tolist()
    h1 = np.histogram(clips[clips.label == 1].lr_prob, bins=10, range=(0.2, 0.8))[0].tolist()
    yield ev("verdict", prob_probe=p_lr, prob_att=sig(float(lg[0])), prob_v4=V4[cid]["prob"], truth=int(r.label), hist=dict(comparison=h0, dementia=h1, lo=0.2, hi=0.8),
             scores=dict(comparison=clips[clips.label == 0].lr_prob.round(3).tolist(), dementia=clips[clips.label == 1].lr_prob.round(3).tolist()),
             heldout_auc=dict(probe=0.691, attention=0.666, v4=V4_SUMMARY["rec_auc"]), v4_rec_acc=V4_SUMMARY["rec_acc"],
             note="Model trained without this speaker. Held-out recording AUC is about 0.67 to 0.77: many individuals are misclassified.")
    yield ev("done")


@app.get("/api/analyze/<cid>")
def api_analyze(cid):
    if cid not in clips.index: abort(404)
    def gen():
        with LOCK:
            yield from analyze(cid)
    return Response(gen(), mimetype="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


if __name__ == "__main__":
    print("open http://localhost:8765", flush=True); app.run(host="127.0.0.1", port=8765, threaded=True)
