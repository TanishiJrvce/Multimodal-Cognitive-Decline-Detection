"""Train the models used by the live demo, one set per outer fold (seed 0 folds of scripts/22).

Each clip is scored by the fold model whose training set did NOT contain that clip's speaker, so every demo
prediction is a genuine held-out prediction. Saves to data/models/demo/ (git-ignored) and writes demo/clips.csv.
"""
import hashlib, importlib.util, sys, json
from pathlib import Path
import numpy as np, pandas as pd, torch, joblib
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / "src"))
spec = importlib.util.spec_from_file_location("v3", root / "scripts/22_train_segments_v3.py"); v3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v3)
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from mcd.protocol import load_candidates, outer_splits, inner_split, QUALITY

SEED = 0; out = root / "data/models/demo"; out.mkdir(parents=True, exist_ok=True)
d, _ = load_candidates(root); order = pd.read_csv(root / "data/processed/recording_order.csv")
tens = v3.build_tensors(d, root); y = d.label.to_numpy(); m_ = tens[3]
Am = np.array([tens[0][i][m_[i]][:, 4:10].astype(np.float32).mean((0, 1)) for i in range(len(d))])
rng = np.random.default_rng(7); anon = rng.permutation(len(d)); spk_ids = {s: i + 1 for i, s in enumerate(rng.permutation(d.speaker.unique()))}
rows = []; oof_lr = np.zeros(len(d)); oof_att = np.zeros(len(d))
for fold, (otr, ote) in enumerate(outer_splits(d, SEED)):
    otr, ote = np.asarray(otr), np.asarray(ote); itr, iva = inner_split(d, otr, SEED)
    lr = make_pipeline(StandardScaler(), PCA(20, random_state=0), LogisticRegression(C=0.1, max_iter=2000)).fit(Am[otr], y[otr])
    _, ep = v3.fit_model("seg_joint", tens, y, d, itr, None, order, "cpu", SEED * 100 + fold, val=iva)
    att, _ = v3.fit_model("seg_joint", tens, y, d, otr, None, order, "cpu", SEED * 100 + fold, epochs=ep)
    lg, ps = v3.predict(att, tens, np.arange(len(d)), "cpu")
    joblib.dump(lr, out / f"lr_fold{fold}.joblib")
    torch.save(dict(state=att.state_dict(), epochs=ep, train_prog=ps[otr].tolist()), out / f"att_fold{fold}.pt")
    oof_lr[ote] = lr.predict_proba(Am[ote])[:, 1]; oof_att[ote] = 1 / (1 + np.exp(-lg[ote]))
    for i in ote: rows.append(dict(i=i, fold=fold))
    print(fold, "epochs", ep, "lr AUC", round(roc_auc_score(y[ote], oof_lr[ote]), 3), "att AUC", round(roc_auc_score(y[ote], oof_att[ote]), 3), flush=True)
f = pd.DataFrame(rows).sort_values("i")
dur = d.duration_s.to_numpy()
file_sha = [hashlib.sha256(str(fn).encode("utf-8")).hexdigest()[:16] for fn in d.file]
clips = pd.DataFrame(dict(
    clip_id=[f"C{k:03d}" for k in anon],
    speaker_id=d.speaker.map(lambda s: f"S{spk_ids[s]:03d}"),
    file_sha256=file_sha,
    label=y,
    fold=f.fold.to_numpy(),
    duration_s=dur,
    lr_prob=oof_lr,
    att_prob=oof_att,
))
(root / "demo").mkdir(exist_ok=True); clips.sort_values("clip_id").to_csv(root / "demo/clips.csv", index=False)  # pseudonymised: no plain-text speaker/file names
print("overall held-out AUC  lr", round(roc_auc_score(y, oof_lr), 3), " att", round(roc_auc_score(y, oof_att), 3))
