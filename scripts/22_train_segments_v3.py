"""V3: segment-level attention model vs. baselines under the SAME speaker-grouped folds as V2.

Per recording: K windows (10 s) -> frozen WavLM (learned softmax mix of 13 layers) and frozen BERT per window ->
per-window encoder -> gated attention pooling -> recording vector -> group head + progression head.
Group head is trained with BCE; the progression head with a soft pairwise ranking loss (same defensible pairs as V2).

Leakage rules (identical to V2): outer folds = protocol.outer_splits (speaker-grouped); early-stopping epoch chosen on a
speaker-disjoint inner split of the outer-train set; the final model is refit on outer-train only. Optional deconfounding
(--deconf) fits a ridge regression of window embeddings on recording-quality covariates using TRAIN windows only and
removes the predicted part from train and test windows.

Usage: python scripts/22_train_segments_v3.py --variants seg_fused,seg_joint --seeds 0,1,2,3,4
"""
import argparse, json, sys, random, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from mcd.protocol import load_candidates, outer_splits, inner_split, rank_pairs, QUALITY

VARIANTS = {
    "seg_audio": (True, False, 0.0, "attn"),
    "seg_text": (False, True, 0.0, "attn"),
    "seg_fused": (True, True, 0.0, "attn"),
    "seg_joint": (True, True, 0.5, "attn"),
    "seg_mean_audio": (True, False, 0.0, "mean"),
    "seg_mean_text": (False, True, 0.0, "mean"),
    "seg_mean_fused": (True, True, 0.0, "mean"),
    "seg_mean_joint": (True, True, 0.5, "mean"),
}
KMAX = 32


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


class SegNet(nn.Module):
    def __init__(self, use_a, use_t, n_layers=13, dim=768, hid=64, drop=0.3, pool="attn"):
        super().__init__()
        if pool not in ("attn", "mean"):
            raise ValueError(f"Unsupported pooling mode: {pool!r}")
        self.use_a, self.use_t, self.pool = use_a, use_t, pool
        self.layer_w = nn.Parameter(torch.zeros(n_layers))
        self.enc_a = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(drop), nn.Linear(dim, hid), nn.GELU())
        self.enc_t = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(drop), nn.Linear(dim, hid), nn.GELU())
        d = hid * (int(use_a) + int(use_t))
        self.proj = nn.Sequential(nn.Linear(d, hid), nn.GELU(), nn.Dropout(drop))
        if pool == "attn":
            self.att_v, self.att_u, self.att_w = nn.Linear(hid, hid), nn.Linear(hid, hid), nn.Linear(hid, 1)
        self.group_head, self.prog_head = nn.Linear(hid, 1), nn.Linear(hid, 1)

    def forward(self, A, T, tmask, smask, return_attn=False):
        # A (B,K,L,D) T (B,K,D) tmask (B,K) smask (B,K) bool
        parts = []
        if self.use_a:
            a = torch.einsum("bkld,l->bkd", A, F.softmax(self.layer_w, 0))
            parts.append(self.enc_a(a))
        if self.use_t:
            parts.append(self.enc_t(T) * tmask[..., None])
        h = self.proj(torch.cat(parts, -1))
        if self.pool == "attn":
            s = self.att_w(torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h))).squeeze(-1)
            s = s.masked_fill(~smask, -1e9); w = F.softmax(s, 1)
        else:
            mf = smask.to(h.dtype)
            w = mf / mf.sum(1, keepdim=True).clamp(min=1.0)
        z = (w[..., None] * h).sum(1)
        out = (self.group_head(z).squeeze(-1), self.prog_head(z).squeeze(-1))
        return (*out, w) if return_attn else out


def build_tensors(d, root):
    seg = pd.read_csv(root / "data/processed/seg/seg_index.csv")
    Wl = np.load(root / "data/processed/seg/wavlm_layers.npy")
    if (root / "data/processed/seg/bert_seg.npy").exists():
        Bt = np.load(root / "data/processed/seg/bert_seg.npy"); stats = pd.read_csv(root / "data/processed/seg/text_stats.csv")
    else:  # text not extracted yet: audio-only variants still run
        Bt = np.zeros((len(seg), 768), np.float16); stats = seg.assign(n_words=0)
    assert len(seg) == len(Wl) == len(Bt) == len(stats)
    n = len(d); fidx = {f: i for i, f in enumerate(d.file)}
    A = np.zeros((n, KMAX, Wl.shape[1], Wl.shape[2]), np.float16); T = np.zeros((n, KMAX, Bt.shape[1]), np.float16)
    tm = np.zeros((n, KMAX), np.float32); sm = np.zeros((n, KMAX), bool)
    for f, g in seg.groupby("file"):
        i = fidx[f]; rows = g.index.to_numpy()[:KMAX]; k = len(rows)
        A[i, :k] = Wl[rows]; T[i, :k] = Bt[rows]; sm[i, :k] = True
        tm[i, :k] = (stats.n_words.to_numpy()[rows] >= 3)
    return A, T, tm, sm


def deconfound(A, T, Q, sm, tm, train_idx, alpha=10.0):
    """Remove quality-predictable part of window embeddings; fit on TRAIN windows only."""
    qs = StandardScaler().fit(Q[train_idx]); Qz = qs.transform(Q).astype(np.float32)
    rep = lambda X, m, idx: (X[idx][m[idx]].astype(np.float32), np.repeat(Qz[idx][:, None], KMAX, 1)[m[idx]])
    out = []
    for X, mask in [(A.reshape(len(A), KMAX, -1), sm), (T, sm & (tm > 0))]:
        Xt, Qt = rep(X, mask, train_idx); r = Ridge(alpha=alpha).fit(Qt, Xt)
        pred_rec = r.predict(Qz).astype(np.float32)  # (N, D_flat), constant across windows of a recording
        Xn = X.astype(np.float32) - pred_rec[:, None, :] * mask[:, :, None].astype(np.float32)
        out.append(Xn)
    return out[0].reshape(A.shape).astype(np.float16), out[1].astype(np.float16)


def to_torch_tensors(tens, dev="cpu"):
    A, T, tm, sm = tens
    return (
        torch.as_tensor(A, dtype=torch.float32, device=dev),
        torch.as_tensor(T, dtype=torch.float32, device=dev),
        torch.as_tensor(tm, dtype=torch.float32, device=dev),
        torch.as_tensor(sm, dtype=torch.bool, device=dev),
    )


def batch(tens, idx, dev):
    A, T, tm, sm = tens
    if isinstance(A, torch.Tensor):
        return A[idx], T[idx], tm[idx], sm[idx]
    return (torch.as_tensor(A[idx], dtype=torch.float32, device=dev), torch.as_tensor(T[idx], dtype=torch.float32, device=dev),
            torch.as_tensor(tm[idx], device=dev), torch.as_tensor(sm[idx], device=dev))


def train_epoch(model, opt, tens, y, tr, pairs, lam, rng, dev, bs=16, seg_drop=0.2):
    model.train(); order = rng.permutation(tr); P = np.asarray(pairs, int) if len(pairs) else None
    for s in range(0, len(order), bs):
        bi = order[s:s + bs]; A, T, tm, sm = batch(tens, bi, dev)
        keep = (torch.rand(sm.shape, device=dev) > seg_drop) | ~sm.any(1, keepdim=True)  # segment dropout
        sm2 = sm & keep | (sm & ~(sm & keep).any(1, keepdim=True))
        logit, _ = model(A, T, tm, sm2)
        loss = F.binary_cross_entropy_with_logits(logit, torch.as_tensor(y[bi], dtype=torch.float32, device=dev))
        if lam and P is not None:
            pi = P[rng.choice(len(P), size=min(16, len(P)), replace=False)]
            flat = pi.reshape(-1)  # pairs already hold global recording indices
            A2, T2, tm2, s2 = batch(tens, flat, dev); _, ps = model(A2, T2, tm2, s2); ps = ps.reshape(-1, 2)
            loss = loss + lam * F.softplus(-(ps[:, 1] - ps[:, 0])).mean()
        opt.zero_grad(); loss.backward(); opt.step()


@torch.no_grad()
def predict(model, tens, idx, dev):
    model.eval(); P, G = [], []
    for s in range(0, len(idx), 64):
        A, T, tm, sm = batch(tens, idx[s:s + 64], dev); lg, ps = model(A, T, tm, sm)
        P.append(lg.cpu().numpy()); G.append(ps.cpu().numpy())
    return np.concatenate(P), np.concatenate(G)


def val_bce(model, tens, y, idx, dev):
    lg, _ = predict(model, tens, idx, dev)
    return float(F.binary_cross_entropy_with_logits(torch.as_tensor(lg), torch.as_tensor(y[idx], dtype=torch.float32)))


def fit_model(variant, tens, y, d, tr, pairs_local_to_global, order, dev, init_seed, epochs=None, val=None, max_epochs=60, patience=8):
    cfg = VARIANTS[variant]
    use_a, use_t, lam = cfg[0], cfg[1], cfg[2]
    pool = cfg[3] if len(cfg) > 3 else "attn"
    seed_all(init_seed)
    model = SegNet(use_a, use_t, pool=pool).to(dev); opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    rng = np.random.default_rng(init_seed); pairs, _ = rank_pairs(d, tr, order)
    gp = [(tr[a], tr[b]) for a, b in pairs]  # global indices
    best, best_ep, wait = np.inf, 1, 0
    for ep in range(1, (epochs or max_epochs) + 1):
        train_epoch(model, opt, tens, y, tr, gp, lam, rng, dev)
        if val is not None:
            v = val_bce(model, tens, y, val, dev)
            if v < best: best, best_ep, wait = v, ep, 0
            else:
                wait += 1
                if wait >= patience: break
    return model, best_ep


def concordance(d, ote, prog_all, order):
    pairs, _ = rank_pairs(d, ote, order)
    if not pairs: return np.nan
    return float(np.mean([prog_all[ote[b]] > prog_all[ote[a]] for a, b in pairs]))


def speaker_auc(d, idx, prob):
    s = pd.DataFrame(dict(sp=d.speaker.to_numpy()[idx], y=d.label.to_numpy()[idx], p=prob)).groupby("sp").agg(y=("y", "first"), p=("p", "mean"))
    return roc_auc_score(s.y, s.p) if s.y.nunique() > 1 else np.nan


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--variants", default="seg_audio,seg_text,seg_fused,seg_joint")
    ap.add_argument("--seeds", default="0,1,2,3,4"); ap.add_argument("--deconf", action="store_true")
    ap.add_argument("--no-baselines", action="store_true"); ap.add_argument("--tag", default="v3"); a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]; dev = "cpu"; torch.set_num_threads(4)
    d, _ = load_candidates(root); order = pd.read_csv(root / "data/processed/recording_order.csv")
    tens0 = build_tensors(d, root); m_ = tens0[3]
    Am = np.array([tens0[0][i][m_[i]][:, 4:10].astype(np.float32).mean((0, 1)) for i in range(len(d))])
    y = d.label.to_numpy(); Q = d[QUALITY].to_numpy(float)
    out = root / "data/results/v3"; out.mkdir(exist_ok=True); rows = []; scores = []
    tag = a.tag + ("_deconf" if a.deconf else "")
    for seed in map(int, a.seeds.split(",")):
        for fold, (otr, ote) in enumerate(outer_splits(d, seed)):
            otr, ote = np.asarray(otr), np.asarray(ote); itr, iva = inner_split(d, otr, seed)
            assert not set(d.speaker.iloc[otr]) & set(d.speaker.iloc[ote])
            if a.deconf:
                tens_in = (*deconfound(tens0[0], tens0[1], Q, tens0[3], tens0[2], itr), tens0[2], tens0[3])
                tens_out = (*deconfound(tens0[0], tens0[1], Q, tens0[3], tens0[2], otr), tens0[2], tens0[3])
                tens_in = (tens_in[0], tens_in[1], tens0[2], tens0[3]); tens_out = (tens_out[0], tens_out[1], tens0[2], tens0[3])
            else: tens_in = tens_out = tens0
            if not a.no_baselines and not a.deconf:
                qs = StandardScaler().fit(Q[otr]); rg = Ridge(alpha=10.0).fit(qs.transform(Q[otr]), Am[otr])
                Am_dc = Am - rg.predict(qs.transform(Q))  # quality-predictable part removed; fit on outer-train only
                for name, mdl, X in [("B_lr_wavlm", make_pipeline(StandardScaler(), PCA(20, random_state=0), LogisticRegression(C=0.1, max_iter=2000)), Am),
                                      ("B_lr_wavlm_deconf", make_pipeline(StandardScaler(), PCA(20, random_state=0), LogisticRegression(C=0.1, max_iter=2000)), Am_dc),
                                      ("B_quality_rf", RandomForestClassifier(300, min_samples_leaf=5, random_state=0), Q)]:
                    mdl.fit(X[otr], y[otr]); p = mdl.predict_proba(X[ote])[:, 1]
                    rows.append(dict(model=name, seed=seed, fold=fold, auc=roc_auc_score(y[ote], p), bac=balanced_accuracy_score(y[ote], p > .5),
                                     spk_auc=speaker_auc(d, ote, p), conc=np.nan))
            for v in a.variants.split(","):
                init = seed * 100 + fold
                _, best_ep = fit_model(v, tens_in, y, d, itr, None, order, dev, init, val=iva)
                model, _ = fit_model(v, tens_out, y, d, otr, None, order, dev, init, epochs=best_ep)
                lg, ps = predict(model, tens_out, np.arange(len(d)), dev); p = 1 / (1 + np.exp(-lg))
                rows.append(dict(model=v + ("_deconf" if a.deconf else ""), seed=seed, fold=fold, auc=roc_auc_score(y[ote], p[ote]),
                                 bac=balanced_accuracy_score(y[ote], p[ote] > .5), spk_auc=speaker_auc(d, ote, p[ote]),
                                 conc=concordance(d, ote, ps, order), best_epoch=best_ep))
                print(json.dumps(rows[-1]), flush=True)
            pd.DataFrame(rows).to_csv(out / f"results_{tag}.csv", index=False)
    r = pd.DataFrame(rows); print(r.groupby("model")[["auc", "bac", "spk_auc", "conc"]].agg(["mean", "std"]).round(3))


if __name__ == "__main__":
    main()
