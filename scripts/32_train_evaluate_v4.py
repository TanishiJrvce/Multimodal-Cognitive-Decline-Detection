"""Leak-free V4 Dual-Pathway PyTorch SphericalBlockFusionNet & Multi-Encoder Evaluation Pipeline.

Trains and evaluates custom PyTorch neural networks (`SphericalBlockFusionNet`:
`SphericalFusionNet_WV3` and `SphericalFusionNet_MultiEnc`) alongside linear and
block-spherical probe ablations under strict 5x5 speaker-disjoint cross-validation:
  - Zero speaker overlap across inner_train, inner_val, and outer_test partitions.
  - Train-only nuisance orthogonalization (Ridge fitted strictly on outer_train):
      * audio_only: 5 recording-quality covariates + fundamental frequency (f0_mean, f0_std)
      * qual_demog: audio_only covariates + train-fitted OneHot(gender, ethnicity)
  - Pathway A (Wide & Deep Gated Block-Spherical Classification Subnetwork):
      * Per-block StandardScaler fit strictly on outer_train, projected onto the
        prior-weighted unit hypersphere inside `SphericalBlockFusionNet`.
      * Trainable Per-Block Neural Bottlenecks (Linear -> LayerNorm -> GELU),
        recording-adaptive Gated Block-Attention (Softmax over blocks), and
        unit-hypersphere GELU MLP fused with the wide isotropic spherical skip.
      * Bayesian log-odds (logit) pooling across recordings per held-out speaker
        at the exact theoretical boundary (logit >= 0.0 / prob >= 0.50; zero test tuning).
  - Pathway B (Task-Disentangled Multimodal Progression Subnetwork — FusionNet):
      * Inner speaker-disjoint split (`inner_split`) fits `FoldPreprocessor` on
        `inner_train` only and selects `best_epoch` on `inner_val`.
      * Fresh `FusionNet` subnetwork refits on `outer_train` for `best_epoch`
        with modality dropout (0.2) and explicit pairwise ranking loss (lambda = 0.5).
      * Pure acoustic stream (`acoustic_only` candidates + WavLM, BERT zeroed) in
        `audio_only` mode; full 3-stream multimodal (`candidates` + WavLM + BERT) in
        `qual_demog` mode.

Outputs (data/results/v4/ and gitignored data/models/v4/):
  - fold_metrics_v4.csv
  - summary_metrics_v4.csv
  - year_bucket_accuracy_v4.csv
  - oof_predictions_v4.csv
  - neural_block_gates_v4.csv
  - provenance_v4.json
  - data/models/v4/SphericalFusionNet_*.pt
"""
import hashlib
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.special import expit, logit
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import Normalizer, OneHotEncoder, StandardScaler

from mcd.models import (
    FusionNet,
    SphericalBlockFusionNet,
    apply_modality_mask,
    fit_spherical_cls_pathway,
    train_progression_epoch,
)
from mcd.protocol import (
    QUALITY,
    FoldPreprocessor,
    inner_split,
    load_candidates,
    load_embeddings,
    outer_splits,
    rank_pairs,
)

ENSEMBLE_4FOUND_WEIGHTS = {
    "WV3_L30_32":   0.35,
    "WM_sp_pause":  0.30,
    "Joint_WV3_WM": 0.15,
    "WB_All13_pca": 0.12,
    "WL_L12_22":    0.08,
}

ENSEMBLE_BLOCKSPH_WEIGHTS = {
    "WV3_BlockSph":      0.25,
    "WV3_MultiLayerSph": 0.22,
    "WM_BlockSph":       0.20,
    "Joint_Whisper_Sph": 0.15,
    "WB_All13_pca":      0.10,
    "WavLM_Dual_Sph":    0.08,
}

FORBIDDEN_METADATA_COLS = {"first symptoms", "dementia type", "suffix", "birth_year", "death", "label", "group"}


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_v4_representations(root: Path, d: pd.DataFrame) -> tuple[dict, dict, dict]:
    v4_dir = root / "data/processed/v4"
    req = [
        "wavlm_frame_stats.npz",
        "wavlm_large_rec_stats.npz",
        "whisper_medium_rec_stats.npz",
        "whisper_medium_speech_pause.npz",
        "whisper_large_v3_rec_stats.npz",
        "whisper_large_v3_mm.npz",
        "whisper_medium_25L_mm.npz",
    ]
    missing = [f for f in req if not (v4_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing V4 foundation representations in {v4_dir}: {missing}. "
            "Run `python scripts/31_extract_foundation_v4.py` first."
        )

    wb = np.load(v4_dir / "wavlm_frame_stats.npz", allow_pickle=False)
    WB_m, WB_s = wb["mean"].astype(np.float32), wb["std"].astype(np.float32)

    wl_npz = np.load(v4_dir / "wavlm_large_rec_stats.npz", allow_pickle=True)
    WL_m, WL_s = wl_npz["mean"].astype(np.float32), wl_npz["std"].astype(np.float32)

    wm0 = np.load(v4_dir / "whisper_medium_rec_stats.npz", allow_pickle=False)
    wmsp = np.load(v4_dir / "whisper_medium_speech_pause.npz", allow_pickle=False)
    X_wm_ms = np.hstack([wm0["medium_mean"].astype(np.float32), wm0["medium_std"].astype(np.float32)])
    X_wm_spv = np.hstack([
        X_wm_ms,
        wmsp["sp_mean"].astype(np.float32),
        wmsp["sp_std"].astype(np.float32),
        wmsp["sp_mean"].astype(np.float32) - wmsp["pa_mean"].astype(np.float32),
        wmsp["vel"].astype(np.float32),
    ])

    wv3_0 = np.load(v4_dir / "whisper_large_v3_rec_stats.npz", allow_pickle=False)
    WV3_0m, WV3_0s = wv3_0["mean"].astype(np.float32), wv3_0["std"].astype(np.float32)
    X_wv3_top = np.hstack([WV3_0m[:, 30:33].mean(1), WV3_0s[:, 30:33].mean(1)])

    wv3_mm = np.load(v4_dir / "whisper_large_v3_mm.npz", allow_pickle=False)
    WV_m, WV_s = wv3_mm["mean"].astype(np.float32), wv3_mm["std"].astype(np.float32)

    wm25 = np.load(v4_dir / "whisper_medium_25L_mm.npz", allow_pickle=False)

    X_wb_pca = WB_m.reshape(len(d), -1)
    X_wl_deep = np.hstack([WL_m[:, 12:23].mean(1), WL_s[:, 12:23].mean(1)])
    X_joint_w = np.hstack([X_wv3_top, X_wm_spv])

    linear_reps = {
        "WB_All13_pca": (X_wb_pca, "pca_lr", 0.08, 25),
        "WL_L12_22":    (X_wl_deep, "lr", 0.015, None),
        "WM_sp_pause":  (X_wm_spv, "lr", 0.008, None),
        "WV3_L30_32":   (X_wv3_top, "lr", 0.015, None),
        "Joint_WV3_WM": (X_joint_w, "lr", 0.006, None),
    }

    block_sph_reps = {
        "WV3_MultiLayerSph": [
            (WV_m[:, 32, :], 0.25),
            (WV_m[:, 29:32].mean(1), 0.25),
            (WV_m[:, 25:29].mean(1), 0.15),
            (WV_s[:, 29:33].mean(1), 0.20),
            (wv3_mm["sp_pa"].astype(np.float32), 0.15),
        ],
        "WV3_BlockSph": [
            (WV_m[:, 30:33].mean(1), 0.34),
            (WV_s[:, 30:33].mean(1), 0.20),
            (wv3_mm["tgt_mean"].astype(np.float32), 0.16),
            (wv3_mm["tgt_iqr"].astype(np.float32), 0.12),
            (wv3_mm["sp_pa"].astype(np.float32), 0.10),
            (wv3_mm["drift"].astype(np.float32), 0.08),
        ],
        "WM_BlockSph": [
            (wm0["medium_mean"].astype(np.float32), 0.28),
            (wm0["medium_std"].astype(np.float32), 0.18),
            (wm25["tgt_mean"].astype(np.float32), 0.16),
            (wm25["tgt_iqr"].astype(np.float32), 0.12),
            (wmsp["sp_mean"].astype(np.float32) - wmsp["pa_mean"].astype(np.float32), 0.14),
            (wmsp["vel"].astype(np.float32), 0.12),
        ],
        "Joint_Whisper_Sph": [
            (WV_m[:, 30:33].mean(1), 0.24),
            (WV_s[:, 30:33].mean(1), 0.14),
            (wv3_mm["tgt_iqr"].astype(np.float32), 0.08),
            (wv3_mm["sp_pa"].astype(np.float32), 0.08),
            (wm0["medium_mean"].astype(np.float32), 0.20),
            (wm0["medium_std"].astype(np.float32), 0.12),
            (wmsp["sp_mean"].astype(np.float32) - wmsp["pa_mean"].astype(np.float32), 0.08),
            (wmsp["vel"].astype(np.float32), 0.06),
        ],
        "WavLM_Dual_Sph": [
            (WB_m[:, 2:10].mean(1), 0.30),
            (WB_s[:, 2:10].mean(1), 0.20),
            (WL_m[:, 12:23].mean(1), 0.30),
            (WL_s[:, 12:23].mean(1), 0.20),
        ],
    }

    neural_block_reps = {
        "SphericalFusionNet_WV3": [
            ("WV3_L32_Mean", WV_m[:, 32, :], 0.25),
            ("WV3_L29_31_Mean", WV_m[:, 29:32].mean(1), 0.25),
            ("WV3_L25_28_Mean", WV_m[:, 25:29].mean(1), 0.15),
            ("WV3_L29_32_Std", WV_s[:, 29:33].mean(1), 0.20),
            ("WV3_SV_SpeechMinusPause", wv3_mm["sp_pa"].astype(np.float32), 0.15),
        ],
        "SphericalFusionNet_MultiEnc": [
            ("WV3_L32_Mean", WV_m[:, 32, :], 0.21),
            ("WV3_L29_31_Mean", WV_m[:, 29:32].mean(1), 0.19),
            ("WV3_L29_32_Std", WV_s[:, 29:33].mean(1), 0.14),
            ("WV3_SV_SpeechMinusPause", wv3_mm["sp_pa"].astype(np.float32), 0.12),
            ("WM_PostLN_Mean", wm0["medium_mean"].astype(np.float32), 0.12),
            ("WM_SpeechMinusPause_Vel", np.hstack([
                wmsp["sp_mean"].astype(np.float32) - wmsp["pa_mean"].astype(np.float32),
                wmsp["vel"].astype(np.float32),
            ]), 0.08),
            ("WavLM_Base_L2_9_MeanStd", np.hstack([WB_m[:, 2:10].mean(1), WB_s[:, 2:10].mean(1)]), 0.07),
            ("WavLM_Large_L12_22_MeanStd", np.hstack([WL_m[:, 12:23].mean(1), WL_s[:, 12:23].mean(1)]), 0.07),
        ],
    }

    for name, (arr, _, _, _) in linear_reps.items():
        if arr.shape[0] != len(d) or not np.isfinite(arr).all():
            raise ValueError(f"Invalid representation {name}: shape={arr.shape}")
    for name, blocks in block_sph_reps.items():
        for b_arr, _ in blocks:
            if b_arr.shape[0] != len(d) or not np.isfinite(b_arr).all():
                raise ValueError(f"Invalid block in {name}: shape={b_arr.shape}")
    for name, nblocks in neural_block_reps.items():
        for bname, b_arr, _ in nblocks:
            if b_arr.shape[0] != len(d) or not np.isfinite(b_arr).all():
                raise ValueError(f"Invalid neural block {bname} in {name}: shape={b_arr.shape}")
    return linear_reps, block_sph_reps, neural_block_reps


def build_nuisance_fold(
    Q_aud: np.ndarray,
    cat_raw: np.ndarray | None,
    otr: np.ndarray,
    ote: np.ndarray,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit nuisance scalers/encoders strictly on outer_train (otr) and transform otr & ote separately."""
    qs = StandardScaler().fit(Q_aud[otr])
    Q_tr = qs.transform(Q_aud[otr])
    Q_te = qs.transform(Q_aud[ote])
    if mode == "audio_only":
        return Q_tr, Q_te
    if mode == "qual_demog":
        if cat_raw is None:
            raise ValueError("cat_raw required for qual_demog mode")
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(cat_raw[otr])
        return np.hstack([Q_tr, ohe.transform(cat_raw[otr])]), np.hstack([Q_te, ohe.transform(cat_raw[ote])])
    raise ValueError(f"Unknown mode: {mode}")


def fit_predict_single_head(
    Xmat: np.ndarray,
    kind: str,
    cval: float,
    pca_k: int | None,
    C_tr: np.ndarray,
    C_te: np.ndarray,
    y_tr: np.ndarray,
    w_tr_spk: np.ndarray,
    otr: np.ndarray,
    ote: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit Ridge deconfounder, StandardScaler, optional PCA, and LogisticRegression strictly on otr."""
    rg = Ridge(alpha=15.0).fit(C_tr, Xmat[otr])
    X_tr_dc = Xmat[otr] - rg.predict(C_tr)
    X_te_dc = Xmat[ote] - rg.predict(C_te)

    sc = StandardScaler().fit(X_tr_dc)
    Z_tr = sc.transform(X_tr_dc)
    Z_te = sc.transform(X_te_dc)

    if kind == "pca_lr":
        k_eff = min(int(pca_k), len(otr) - 2, Z_tr.shape[1])
        pca = PCA(k_eff, random_state=0).fit(Z_tr)
        Z_tr = pca.transform(Z_tr)
        Z_te = pca.transform(Z_te)

    clf_spk = LogisticRegression(C=cval, max_iter=2000).fit(Z_tr, y_tr, sample_weight=w_tr_spk)
    clf_rec = LogisticRegression(C=cval, max_iter=2000).fit(Z_tr, y_tr)
    return clf_spk.predict_proba(Z_te)[:, 1], clf_rec.predict_proba(Z_te)[:, 1]


def fit_predict_block_spherical_head(
    blocks: list[tuple[np.ndarray, float]],
    cval: float,
    C_tr: np.ndarray,
    C_te: np.ndarray,
    y_tr: np.ndarray,
    w_tr_spk: np.ndarray,
    otr: np.ndarray,
    ote: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-block Ridge deconfounder + StandardScaler strictly on otr, project onto weighted unit sphere, and fit Cosine LR."""
    tr_parts, te_parts = [], []
    nm = Normalizer(norm="l2")
    for B, bw in blocks:
        rg = Ridge(alpha=15.0).fit(C_tr, B[otr])
        B_tr = B[otr] - rg.predict(C_tr)
        B_te = B[ote] - rg.predict(C_te)
        sc = StandardScaler().fit(B_tr)
        scale = float(np.sqrt(bw))
        tr_parts.append(nm.transform(sc.transform(B_tr)) * scale)
        te_parts.append(nm.transform(sc.transform(B_te)) * scale)

    Z_tr = np.hstack(tr_parts)
    Z_te = np.hstack(te_parts)
    clf_spk = LogisticRegression(C=cval, max_iter=2000).fit(Z_tr, y_tr, sample_weight=w_tr_spk)
    clf_rec = LogisticRegression(C=cval, max_iter=2000).fit(Z_tr, y_tr)
    return clf_spk.predict_proba(Z_te)[:, 1], clf_rec.predict_proba(Z_te)[:, 1]


def fit_progression_subnetwork_fold(
    d: pd.DataFrame,
    cand_names: list[str],
    X_cand: np.ndarray,
    Q_only: np.ndarray,
    W_v2: np.ndarray,
    B_v2: np.ndarray,
    order_df: pd.DataFrame,
    otr: np.ndarray,
    ote: np.ndarray,
    seed: int,
    fold: int,
    mod_names: set[str],
    device: torch.device,
    max_epochs: int = 100,
    patience: int = 10,
) -> dict:
    """Select epochs strictly on speaker-disjoint inner_split(d, otr, seed) and refit fresh FusionNet on otr."""
    itr, iva = inner_split(d, otr, seed)
    for part_a, part_b in [(itr, iva), (otr, ote), (itr, ote), (iva, ote)]:
        if set(d.iloc[part_a].speaker) & set(d.iloc[part_b].speaker):
            raise AssertionError("Speaker overlap detected between inner/outer partitions!")

    inner_prep = FoldPreprocessor(cand_names).fit(X_cand[itr], Q_only[itr], d.iloc[itr].file)

    def _to_tensors(idx_arr: np.ndarray, prep: FoldPreprocessor):
        xf_np, xw_np, xb_np = apply_modality_mask(prep.transform(X_cand[idx_arr]), W_v2[idx_arr], B_v2[idx_arr], mod_names)
        return (
            torch.tensor(xf_np, dtype=torch.float32, device=device),
            torch.tensor(xw_np, dtype=torch.float32, device=device),
            torch.tensor(xb_np, dtype=torch.float32, device=device),
            torch.tensor(d.label.to_numpy(float)[idx_arr], dtype=torch.float32, device=device),
        )

    xf_itr, xw_itr, xb_itr, y_itr = _to_tensors(itr, inner_prep)
    xf_iva, xw_iva, xb_iva, y_iva = _to_tensors(iva, inner_prep)
    pairs_i, _ = rank_pairs(d, itr, order_df)

    init_seed = seed * 100 + fold
    seed_all(init_seed)
    sub_in = FusionNet(len(inner_prep.indices_)).to(device)
    opt_in = torch.optim.Adam(sub_in.parameters(), lr=1e-4, weight_decay=1e-4)
    rng_in = np.random.default_rng(init_seed)

    best_val_bce = np.inf
    best_epoch = 1
    wait = 0
    for ep in range(1, max_epochs + 1):
        train_progression_epoch(sub_in, opt_in, xf_itr, xw_itr, xb_itr, y_itr, pairs_i, rng_in, lam=0.5, mod_drop_p=0.2)
        sub_in.eval()
        with torch.no_grad():
            val_lg, _ = sub_in(xf_iva, xw_iva, xb_iva)
            val_bce = float(F.binary_cross_entropy_with_logits(val_lg, y_iva).item())
        if val_bce < best_val_bce:
            best_val_bce = val_bce
            best_epoch = ep
            wait = 0
        else:
            wait += 1
        if wait >= patience:
            break

    outer_prep = FoldPreprocessor(cand_names).fit(X_cand[otr], Q_only[otr], d.iloc[otr].file)
    xf_otr, xw_otr, xb_otr, y_otr = _to_tensors(otr, outer_prep)
    xf_ote, xw_ote, xb_ote, _ = _to_tensors(ote, outer_prep)
    pairs_o, ties_o = rank_pairs(d, otr, order_df)

    seed_all(init_seed)
    sub_out = FusionNet(len(outer_prep.indices_)).to(device)
    opt_out = torch.optim.Adam(sub_out.parameters(), lr=1e-4, weight_decay=1e-4)
    rng_out = np.random.default_rng(init_seed)
    pair_exposures = 0
    rank_grad_steps = 0
    for _ in range(1, best_epoch + 1):
        ep_info = train_progression_epoch(
            sub_out, opt_out, xf_otr, xw_otr, xb_otr, y_otr, pairs_o, rng_out, lam=0.5, mod_drop_p=0.2
        )
        pair_exposures += int(ep_info["pair_exposures"])
        rank_grad_steps += int(ep_info["ranking_gradient_steps"])

    return dict(
        state_dict={k: v.detach().cpu().clone() for k, v in sub_out.state_dict().items()},
        feat_dim=len(outer_prep.indices_),
        outer_prep_dict=outer_prep.to_dict(),
        inner_prep_dict=inner_prep.to_dict(),
        xf_ote=xf_ote,
        xw_ote=xw_ote,
        xb_ote=xb_ote,
        best_epoch=int(best_epoch),
        n_rank_pairs=int(len(pairs_o)),
        n_rank_ties_excluded=int(ties_o),
        pair_exposures=pair_exposures,
        ranking_gradient_steps=rank_grad_steps,
    )


def fit_predict_spherical_fusion_net(
    named_blocks: list[tuple[str, np.ndarray, float]],
    C_tr: np.ndarray,
    C_te: np.ndarray,
    y_tr: np.ndarray,
    w_tr_spk: np.ndarray,
    otr: np.ndarray,
    ote: np.ndarray,
    seed: int,
    fold: int,
    device: torch.device,
    prog_bundle: dict | None = None,
    c_reg: float = 30.0,
    lam_mlp: float = 0.015,
    mlp_blend: float = 0.03,
    cls_hidden: int = 32,
    ckpt_path: Path | None = None,
) -> dict:
    """Fit unified PyTorch SphericalBlockFusionNet strictly on outer_train (otr) and score outer_test (ote)."""
    b_names = [b[0] for b in named_blocks]
    b_dims = [int(b[1].shape[1]) for b in named_blocks]
    priors = [float(b[2]) for b in named_blocks]

    b_otr, b_ote = [], []
    for _, B_mat, _ in named_blocks:
        rg = Ridge(alpha=15.0).fit(C_tr, B_mat[otr])
        B_tr_dc = B_mat[otr] - rg.predict(C_tr)
        B_te_dc = B_mat[ote] - rg.predict(C_te)
        sc = StandardScaler().fit(B_tr_dc)
        b_otr.append(torch.tensor(sc.transform(B_tr_dc), dtype=torch.float32, device=device))
        b_ote.append(torch.tensor(sc.transform(B_te_dc), dtype=torch.float32, device=device))

    y_tr_t = torch.tensor(y_tr, dtype=torch.float32, device=device)
    w_tr_t = torch.tensor(w_tr_spk, dtype=torch.float32, device=device)
    feat_dim = int(prog_bundle["feat_dim"]) if prog_bundle is not None else 8

    init_cls = seed * 100 + fold + 777
    seed_all(init_cls)
    model_spk = SphericalBlockFusionNet(
        block_dims=b_dims,
        prior_weights=priors,
        feat_dim=feat_dim,
        cls_hidden=cls_hidden,
        mlp_blend=mlp_blend,
    ).to(device)
    if prog_bundle is not None:
        model_spk.prog_subnet.load_state_dict(prog_bundle["state_dict"])
    fit_spherical_cls_pathway(model_spk, b_otr, y_tr_t, w_tr_t, c_reg=c_reg, lam_mlp=lam_mlp)

    seed_all(init_cls)
    model_rec = SphericalBlockFusionNet(
        block_dims=b_dims,
        prior_weights=priors,
        feat_dim=feat_dim,
        cls_hidden=cls_hidden,
        mlp_blend=mlp_blend,
    ).to(device)
    fit_spherical_cls_pathway(model_rec, b_otr, y_tr_t, torch.ones_like(y_tr_t), c_reg=c_reg, lam_mlp=lam_mlp)

    model_spk.eval()
    model_rec.eval()
    with torch.no_grad():
        if prog_bundle is not None:
            g_logit, p_score, details = model_spk(
                b_ote,
                prog_bundle["xf_ote"],
                prog_bundle["xw_ote"],
                prog_bundle["xb_ote"],
                return_details=True,
            )
            prog_np = p_score.detach().cpu().numpy()
        else:
            g_logit, details = model_spk.forward_cls(b_ote, return_details=True)
            prog_np = np.zeros(len(ote), dtype=np.float32)
        rec_logit = model_rec.forward_cls(b_ote)

        prob_spk = torch.sigmoid(g_logit).detach().cpu().numpy()
        prob_rec = torch.sigmoid(rec_logit).detach().cpu().numpy()
        mlp_prob = torch.sigmoid(details["mlp_logit"]).detach().cpu().numpy()
        cos_prob = torch.sigmoid(details["cos_logit"]).detach().cpu().numpy()
        gates_np = details["gates"].detach().cpu().numpy()

    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            dict(
                state_dict={k: v.detach().cpu() for k, v in model_spk.state_dict().items()},
                block_names=b_names,
                block_dims=b_dims,
                prior_weights=priors,
                cls_hidden=cls_hidden,
                mlp_blend=mlp_blend,
                feat_dim=feat_dim,
                selected_prog_epoch=prog_bundle["best_epoch"] if prog_bundle is not None else None,
                outer_preprocessor=prog_bundle["outer_prep_dict"] if prog_bundle is not None else None,
                inner_preprocessor=prog_bundle["inner_prep_dict"] if prog_bundle is not None else None,
            ),
            ckpt_path,
        )

    return dict(
        prob_spk=prob_spk,
        prob_rec=prob_rec,
        mlp_prob=mlp_prob,
        cos_prob=cos_prob,
        prog_score=prog_np,
        gates=gates_np,
        block_names=b_names,
        selected_prog_epoch=int(prog_bundle["best_epoch"]) if prog_bundle is not None else 0,
        ranking_gradient_steps=int(prog_bundle["ranking_gradient_steps"]) if prog_bundle is not None else 0,
    )


def _agg_speaker_scores(speakers: np.ndarray, y_arr: np.ndarray, p_arr: np.ndarray, pool_logit: bool) -> pd.DataFrame:
    score = logit(np.clip(p_arr, 1e-5, 1.0 - 1e-5)) if pool_logit else p_arr
    sdf = pd.DataFrame({"speaker": speakers, "y": y_arr, "s": score}).groupby("speaker", as_index=False).mean()
    sdf["pred"] = (sdf["s"] >= (0.0 if pool_logit else 0.5)).astype(int)
    return sdf


def run_v4_evaluation(root: Path = ROOT):
    t0 = time.time()
    out_dir = root / "data/results/v4"
    ckpt_dir = root / "data/models/v4"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running V4 SphericalBlockFusionNet + foundation evaluation on device: {device}")

    d, cand_names = load_candidates(root)
    ac_cols = [c for c in pd.read_csv(root / "data/processed/features_acoustic.csv").columns if c != "file"]
    m = pd.read_csv(root / "data/processed/manifest.csv")
    if not (d.file.to_numpy() == m.file.to_numpy()).all():
        m = d[["file"]].merge(m, on="file", validate="one_to_one")
    order_df = pd.read_csv(root / "data/processed/recording_order.csv")
    W_v2, B_v2 = load_embeddings(root, d, ["V_joint"])

    y = d.label.to_numpy(int)
    suf = m["suffix"].fillna(-1).astype(int).to_numpy()
    w_spk = 1.0 / d.speaker.map(d.speaker.value_counts()).to_numpy(float)

    X_cand_all = d[cand_names].to_numpy(float)
    X_cand_ac = d[ac_cols].to_numpy(float)
    Q_only = d[QUALITY].to_numpy(float)

    aud_nuis_cols = QUALITY + ["f0_mean", "f0_std"]
    assert not (set(aud_nuis_cols) & FORBIDDEN_METADATA_COLS)
    Q_aud = d[aud_nuis_cols].to_numpy(float)
    cat_raw = np.hstack([
        m["gender"].fillna("MISSING").astype(str).str.strip().str.lower().to_numpy()[:, None],
        m["ethnicity"].fillna("MISSING").astype(str).str.strip().str.lower().to_numpy()[:, None],
    ])

    linear_reps, block_sph_reps, neural_block_reps = load_v4_representations(root, d)
    logit_pooled_models = set(block_sph_reps.keys()) | set(neural_block_reps.keys()) | {"ENS_BlockSph_V4"}
    reported_models = [
        "WB_All13_pca",
        "WL_L12_22",
        "WM_sp_pause",
        "WV3_L30_32",
        "ENS_4Foundation",
        "WV3_MultiLayerSph",
        "ENS_BlockSph_V4",
        "SphericalFusionNet_MultiEnc",
        "SphericalFusionNet_WV3",
    ]
    bucket_models = [
        "SphericalFusionNet_WV3",
        "SphericalFusionNet_MultiEnc",
        "WV3_MultiLayerSph",
        "ENS_BlockSph_V4",
        "ENS_4Foundation",
    ]

    fold_rows = []
    oof_rows = []
    summary_rows = []
    bucket_rows = []
    gate_rows = []

    all_internal = (
        list(linear_reps.keys())
        + list(block_sph_reps.keys())
        + list(neural_block_reps.keys())
        + ["ENS_4Foundation", "ENS_BlockSph_V4"]
    )

    for mode in ["audio_only", "qual_demog"]:
        p_spk_all = {k: np.zeros((5, len(d)), dtype=np.float64) for k in all_internal}
        p_rec_all = {k: np.zeros((5, len(d)), dtype=np.float64) for k in all_internal}
        p_mlp_all = {k: np.zeros((5, len(d)), dtype=np.float64) for k in neural_block_reps}
        prog_all = {k: np.full((5, len(d)), np.nan, dtype=np.float64) for k in all_internal}
        prog_ep_all = {k: np.zeros((5, len(d)), dtype=np.int32) for k in all_internal}

        # Pure acoustic progression inputs in audio_only mode; full multimodal in qual_demog mode
        p_cands = ac_cols if mode == "audio_only" else cand_names
        p_X = X_cand_ac if mode == "audio_only" else X_cand_all
        p_mods = {"feat", "audio"} if mode == "audio_only" else {"feat", "audio", "text"}

        for seed in range(5):
            for fold, (otr, ote) in enumerate(outer_splits(d, seed)):
                otr, ote = np.asarray(otr, int), np.asarray(ote, int)
                assert set(d.speaker.iloc[otr]).isdisjoint(set(d.speaker.iloc[ote]))

                C_tr, C_te = build_nuisance_fold(Q_aud, cat_raw, otr, ote, mode)
                for hname, (Xmat, kind, cval, pk) in linear_reps.items():
                    ps, pr = fit_predict_single_head(
                        Xmat, kind, cval, pk, C_tr, C_te, y[otr], w_spk[otr], otr, ote
                    )
                    p_spk_all[hname][seed, ote] = ps
                    p_rec_all[hname][seed, ote] = pr

                for bname, blocks in block_sph_reps.items():
                    ps, pr = fit_predict_block_spherical_head(
                        blocks, 30.0, C_tr, C_te, y[otr], w_spk[otr], otr, ote
                    )
                    p_spk_all[bname][seed, ote] = ps
                    p_rec_all[bname][seed, ote] = pr

                # Fit Pathway B progression subnetwork once per (mode, seed, fold) on speaker-disjoint inner/outer splits
                prog_bundle = fit_progression_subnetwork_fold(
                    d=d,
                    cand_names=p_cands,
                    X_cand=p_X,
                    Q_only=Q_only,
                    W_v2=W_v2,
                    B_v2=B_v2,
                    order_df=order_df,
                    otr=otr,
                    ote=ote,
                    seed=seed,
                    fold=fold,
                    mod_names=p_mods,
                    device=device,
                )
                assert prog_bundle["ranking_gradient_steps"] > 0, "Progression head received zero ranking gradient updates!"

                for nname, nblocks in neural_block_reps.items():
                    ckpt_file = (
                        ckpt_dir / f"{nname}_{mode}_s{seed}_f{fold}.pt"
                        if nname == "SphericalFusionNet_WV3"
                        else None
                    )
                    nout = fit_predict_spherical_fusion_net(
                        named_blocks=nblocks,
                        C_tr=C_tr,
                        C_te=C_te,
                        y_tr=y[otr],
                        w_tr_spk=w_spk[otr],
                        otr=otr,
                        ote=ote,
                        seed=seed,
                        fold=fold,
                        device=device,
                        prog_bundle=prog_bundle,
                        c_reg=30.0,
                        lam_mlp=0.015,
                        mlp_blend=0.03,
                        cls_hidden=32,
                        ckpt_path=ckpt_file,
                    )
                    p_spk_all[nname][seed, ote] = nout["prob_spk"]
                    p_rec_all[nname][seed, ote] = nout["prob_rec"]
                    p_mlp_all[nname][seed, ote] = nout["mlp_prob"]
                    prog_all[nname][seed, ote] = nout["prog_score"]
                    prog_ep_all[nname][seed, ote] = nout["selected_prog_epoch"]

                    g_mean = nout["gates"].mean(axis=0)
                    g_std = nout["gates"].std(axis=0)
                    for bi, b_lbl in enumerate(nout["block_names"]):
                        gate_rows.append(dict(
                            mode=mode,
                            model=nname,
                            seed=seed,
                            fold=fold,
                            block_index=bi,
                            block_name=b_lbl,
                            prior_weight=float(nblocks[bi][2]),
                            gate_mean=float(g_mean[bi]),
                            gate_rec_sd=float(g_std[bi]),
                            selected_prog_epoch=int(nout["selected_prog_epoch"]),
                        ))

                # 1. Probability-averaged 4-Foundation Linear Ensemble
                p_spk_all["ENS_4Foundation"][seed, ote] = sum(
                    wt * p_spk_all[hk][seed, ote] for hk, wt in ENSEMBLE_4FOUND_WEIGHTS.items()
                )
                p_rec_all["ENS_4Foundation"][seed, ote] = sum(
                    wt * p_rec_all[hk][seed, ote] for hk, wt in ENSEMBLE_4FOUND_WEIGHTS.items()
                )

                # 2. Log-odds Block-Spherical 4-Encoder Multi-Moment Ensemble
                l_mix = sum(
                    wt * logit(np.clip(p_spk_all[hk][seed, ote], 1e-5, 1.0 - 1e-5))
                    for hk, wt in ENSEMBLE_BLOCKSPH_WEIGHTS.items()
                )
                p_spk_all["ENS_BlockSph_V4"][seed, ote] = expit(l_mix)
                p_rec_all["ENS_BlockSph_V4"][seed, ote] = sum(
                    wt * p_rec_all[hk][seed, ote] for hk, wt in ENSEMBLE_BLOCKSPH_WEIGHTS.items()
                )

                for mname in reported_models:
                    use_l = mname in logit_pooled_models
                    is_neural = mname in neural_block_reps
                    ps_f = p_spk_all[mname][seed, ote]
                    pr_f = p_rec_all[mname][seed, ote]
                    sdf = _agg_speaker_scores(d.speaker.iloc[ote].to_numpy(), y[ote], ps_f, pool_logit=use_l)
                    fold_rows.append(dict(
                        mode=mode,
                        model=mname,
                        seed=seed,
                        fold=fold,
                        n_test_rec=len(ote),
                        n_test_spk=len(sdf),
                        rec_acc=float(accuracy_score(y[ote], pr_f >= 0.5)),
                        rec_bac=float(balanced_accuracy_score(y[ote], pr_f >= 0.5)),
                        rec_auc=float(roc_auc_score(y[ote], logit(np.clip(ps_f, 1e-5, 1 - 1e-5)) if use_l else ps_f)),
                        spk_acc=float(accuracy_score(sdf.y.astype(int), sdf.pred)),
                        spk_bac=float(balanced_accuracy_score(sdf.y.astype(int), sdf.pred)),
                        spk_auc=float(roc_auc_score(sdf.y.astype(int), sdf.s)),
                        prog_trained=bool(is_neural),
                        selected_prog_epoch=int(prog_ep_all[mname][seed, ote[0]]) if is_neural else 0,
                    ))
                    for idx_i, ps_i, pr_i in zip(ote, ps_f, pr_f):
                        oof_rows.append(dict(
                            mode=mode,
                            model=mname,
                            seed=seed,
                            fold=fold,
                            file=d.file.iloc[idx_i],
                            speaker=d.speaker.iloc[idx_i],
                            label=int(y[idx_i]),
                            suffix_bucket=int(suf[idx_i]),
                            prob_spk_prior=float(ps_i),
                            prob_rec_prior=float(pr_i),
                            mlp_prob_spk_prior=float(p_mlp_all[mname][seed, idx_i]) if is_neural else np.nan,
                            prog_score=float(prog_all[mname][seed, idx_i]) if is_neural else np.nan,
                            prog_trained=bool(is_neural),
                            selected_prog_epoch=int(prog_ep_all[mname][seed, idx_i]) if is_neural else 0,
                            speaker_pooling="logit" if use_l else "prob",
                        ))

        f_df_mode = pd.DataFrame([r for r in fold_rows if r["mode"] == mode])
        for mname in reported_models:
            use_l = mname in logit_pooled_models
            is_neural = mname in neural_block_reps
            sub_f = f_df_mode[f_df_mode.model == mname]
            if use_l:
                rec_score_oof = logit(np.clip(p_spk_all[mname], 1e-5, 1.0 - 1e-5)).mean(0)
                eps_prob = expit(rec_score_oof)
            else:
                rec_score_oof = p_spk_all[mname].mean(0)
                eps_prob = rec_score_oof
            epr = p_rec_all[mname].mean(0)
            esdf = _agg_speaker_scores(d.speaker.to_numpy(), y, eps_prob, pool_logit=use_l)

            if is_neural:
                mlp_l_oof = logit(np.clip(p_mlp_all[mname], 1e-5, 1.0 - 1e-5)).mean(0)
                msdf = _agg_speaker_scores(d.speaker.to_numpy(), y, expit(mlp_l_oof), pool_logit=True)
                mlp_sacc = float(accuracy_score(msdf.y.astype(int), msdf.pred))
                mlp_sauc = float(roc_auc_score(msdf.y.astype(int), msdf.s))
            else:
                mlp_sacc, mlp_sauc = np.nan, np.nan

            summary_rows.append(dict(
                mode=mode,
                model=mname,
                is_pytorch_nn=bool(is_neural),
                prog_trained=bool(is_neural),
                speaker_pooling="logit" if use_l else "prob",
                fold_rec_acc_mean=float(sub_f.rec_acc.mean()),
                fold_rec_acc_sd=float(sub_f.rec_acc.std(ddof=1)),
                fold_rec_auc_mean=float(sub_f.rec_auc.mean()),
                fold_rec_auc_sd=float(sub_f.rec_auc.std(ddof=1)),
                fold_spk_acc_mean=float(sub_f.spk_acc.mean()),
                fold_spk_acc_sd=float(sub_f.spk_acc.std(ddof=1)),
                fold_spk_bac_mean=float(sub_f.spk_bac.mean()),
                fold_spk_auc_mean=float(sub_f.spk_auc.mean()),
                fold_spk_auc_sd=float(sub_f.spk_auc.std(ddof=1)),
                oof_rec_acc=float(accuracy_score(y, epr >= 0.5)),
                oof_rec_bac=float(balanced_accuracy_score(y, epr >= 0.5)),
                oof_rec_auc=float(roc_auc_score(y, rec_score_oof)),
                oof_spk_acc=float(accuracy_score(esdf.y.astype(int), esdf.pred)),
                oof_spk_bac=float(balanced_accuracy_score(esdf.y.astype(int), esdf.pred)),
                oof_spk_sens=float(esdf[esdf.y == 1].pred.mean()),
                oof_spk_spec=float((esdf[esdf.y == 0].pred == 0).mean()),
                oof_spk_auc=float(roc_auc_score(esdf.y.astype(int), esdf.s)),
                mlp_branch_oof_spk_acc=mlp_sacc,
                mlp_branch_oof_spk_auc=mlp_sauc,
            ))

        ctrl_mask = y == 0
        bucket_defs = [
            ("post_onset_0y", "Post-symptom onset (0 y)", (y == 1) & (suf == 0)),
            ("pre_onset_0_5y", "0-5 years before symptoms (5 y bucket)", (y == 1) & np.isin(suf, [2, 5])),
            ("combined_le_5y", "Clinical proximity (<= 5 y pre-onset + post-onset)", (y == 1) & np.isin(suf, [0, 2, 5])),
            ("pre_onset_5_10y", "5-10 years before symptoms (10 y bucket)", (y == 1) & (suf == 10)),
            ("pre_onset_10_15y", "10-15 years before symptoms (15 y bucket)", (y == 1) & (suf == 15)),
            ("full_cohort_all", "All dementia horizons combined (0-15 y + post-onset)", y == 1),
        ]
        for mname in bucket_models:
            use_l = mname in logit_pooled_models
            rec_score_oof = (
                logit(np.clip(p_spk_all[mname], 1e-5, 1.0 - 1e-5)).mean(0)
                if use_l
                else p_spk_all[mname].mean(0)
            )
            eps_prob = expit(rec_score_oof) if use_l else rec_score_oof
            epr = p_rec_all[mname].mean(0)
            for bcode, blabel, bmask in bucket_defs:
                sub = ctrl_mask | bmask
                bdf = _agg_speaker_scores(d.speaker.to_numpy()[sub], y[sub], eps_prob[sub], pool_logit=use_l)
                bucket_rows.append(dict(
                    mode=mode,
                    model=mname,
                    bucket_code=bcode,
                    bucket_description=blabel,
                    n_dementia_recordings=int(bmask.sum()),
                    n_control_recordings=int(ctrl_mask.sum()),
                    n_dementia_speakers=int((bdf.y == 1).sum()),
                    n_control_speakers=int((bdf.y == 0).sum()),
                    n_total_speakers=int(len(bdf)),
                    dementia_spk_sensitivity=float(bdf[bdf.y == 1].pred.mean()),
                    control_spk_specificity=float((bdf[bdf.y == 0].pred == 0).mean()),
                    spk_acc=float(accuracy_score(bdf.y.astype(int), bdf.pred)),
                    spk_bac=float(balanced_accuracy_score(bdf.y.astype(int), bdf.pred)),
                    spk_auc=float(roc_auc_score(bdf.y.astype(int), bdf.s)),
                    dementia_rec_sensitivity_spkprior=float((eps_prob[bmask] >= 0.5).mean()),
                    rec_acc=float(accuracy_score(y[sub], epr[sub] >= 0.5)),
                    rec_bac=float(balanced_accuracy_score(y[sub], epr[sub] >= 0.5)),
                    rec_auc=float(roc_auc_score(y[sub], rec_score_oof[sub])),
                ))

    fold_df = pd.DataFrame(fold_rows)
    sum_df = pd.DataFrame(summary_rows)
    bkt_df = pd.DataFrame(bucket_rows)
    oof_df = pd.DataFrame(oof_rows)
    gate_df = pd.DataFrame(gate_rows)

    fold_df.to_csv(out_dir / "fold_metrics_v4.csv", index=False)
    sum_df.to_csv(out_dir / "summary_metrics_v4.csv", index=False)
    bkt_df.to_csv(out_dir / "year_bucket_accuracy_v4.csv", index=False)
    oof_df.to_csv(out_dir / "oof_predictions_v4.csv", index=False)
    gate_df.to_csv(out_dir / "neural_block_gates_v4.csv", index=False)

    v4_hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((root / "data/processed/v4").glob("*.npz"))
    }
    prov = dict(
        pipeline="V4_SphericalBlockFusionNet_DualPathway_PyTorch_NN",
        neural_architecture="SphericalBlockFusionNet (src/mcd/models.py): Pathway A Wide & Deep Gated Block-Spherical MLP + Pathway B Task-Disentangled FusionNet Progression Subnetwork",
        device=str(device),
        torch_version=torch.__version__,
        n_recordings=int(len(d)),
        n_speakers=int(d.speaker.nunique()),
        outer_cv="5x5 StratifiedGroupKFold grouped strictly by speaker",
        inner_cv="5-fold StratifiedGroupKFold inside outer_train for progression epoch selection",
        decision_boundary="prob >= 0.50 (logit >= 0.0 for log-odds Bayesian speaker pooling); zero test-fold tuning",
        neural_hyperparameters=dict(
            cls_hidden=32,
            mlp_blend=0.03,
            c_reg_cosine=30.0,
            lam_mlp=0.015,
            prog_hidden=64,
            prog_dropout=0.30,
            prog_lr=1e-4,
            prog_lambda_rank=0.50,
            prog_modality_dropout=0.20,
        ),
        ensemble_4found_weights=ENSEMBLE_4FOUND_WEIGHTS,
        ensemble_blocksph_weights=ENSEMBLE_BLOCKSPH_WEIGHTS,
        nuisance_modes=dict(
            audio_only=aud_nuis_cols,
            qual_demog=aud_nuis_cols + ["gender_onehot_train", "ethnicity_onehot_train"],
        ),
        excluded_columns=sorted(FORBIDDEN_METADATA_COLS),
        feature_sha256=v4_hashes,
        n_saved_pytorch_checkpoints=len(list(ckpt_dir.glob("*.pt"))),
        runtime_seconds=round(time.time() - t0, 2),
    )
    (out_dir / "provenance_v4.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")

    print("\n=== V4 Flagship PyTorch Neural & Foundation Summary Metrics ===")
    cols_s = ["mode", "model", "is_pytorch_nn", "fold_spk_acc_mean", "fold_spk_auc_mean", "oof_rec_acc", "oof_spk_acc", "oof_spk_bac", "oof_spk_auc", "mlp_branch_oof_spk_auc"]
    print(sum_df[sum_df.model.isin(bucket_models)][cols_s].to_string(index=False))

    print("\n=== V4 Learned Gated Block-Attention Weights (SphericalFusionNet_WV3) ===")
    g_sum = gate_df[gate_df.model == "SphericalFusionNet_WV3"].groupby(["mode", "block_index", "block_name"], as_index=False)[["prior_weight", "gate_mean", "gate_rec_sd"]].mean()
    print(g_sum.to_string(index=False))

    print("\n=== V4 Year-Before-Onset Bucket Accuracies (SphericalFusionNet_WV3) ===")
    cols_b = ["mode", "model", "bucket_code", "spk_acc", "spk_bac", "spk_auc", "rec_acc", "rec_auc"]
    print(bkt_df[bkt_df.model == "SphericalFusionNet_WV3"][cols_b].to_string(index=False))


if __name__ == "__main__":
    run_v4_evaluation()
