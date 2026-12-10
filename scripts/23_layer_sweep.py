"""Descriptive per-layer sensitivity of the speaker-grouped logistic probe (same folds as V2/V3). Not used for model selection."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd, importlib.util
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from mcd.protocol import load_candidates, outer_splits
root = Path(__file__).resolve().parents[1]; d, _ = load_candidates(root)
seg = pd.read_csv(root / "data/processed/seg/seg_index.csv"); W = np.load(root / "data/processed/seg/wavlm_layers.npy").astype(np.float32)
rec = np.stack([W[g.index.to_numpy()].mean(0) for f in d.file for g in [seg[seg.file == f]]])  # (n_rec, 13, 768)
y = d.label.to_numpy(); res = []
for L in range(13):
    aucs = []
    for seed in range(5):
        for otr, ote in outer_splits(d, seed):
            m = make_pipeline(StandardScaler(), PCA(20, random_state=0), LogisticRegression(C=0.1, max_iter=2000)).fit(rec[otr, L], y[otr])
            aucs.append(roc_auc_score(y[ote], m.predict_proba(rec[ote, L])[:, 1]))
    res.append((L, np.mean(aucs), np.std(aucs)))
r = pd.DataFrame(res, columns=["layer", "auc_mean", "auc_std"]).round(3); r.to_csv(root / "data/results/v3/layer_sweep.csv", index=False); print(r.to_string(index=False))
