"""Leak-free multi-encoder speech foundation & block-spherical classification + year-bucket evaluation (V4).

Evaluates frozen speech foundation encoders and hierarchical block-normalized
spherical cosine classifiers under strict 5x5 speaker-disjoint cross-validation:
  - Zero speaker overlap between training and test partitions (outer_splits).
  - Train-only nuisance orthogonalization (Ridge fitted strictly on outer_train):
      * audio_only: 5 recording-quality covariates + fundamental frequency (f0_mean, f0_std)
      * qual_demog: audio_only covariates + train-fitted OneHot(gender, ethnicity)
  - Block-wise spherical normalization (fit strictly on outer_train per representation
    block, L2-normalized to unit sphere and weighted by sqrt(block_weight)) so
    WavLM-SV target-speaker speech-minus-pause dynamics, inter-decile ranges (IQR),
    and upper-layer trajectories are balanced rather than dominated by dimension count.
  - Bayesian log-odds (logit) pooling across recordings per held-out speaker at the
    exact theoretical boundary (logit >= 0.0 / prob >= 0.50; zero test-fold tuning).
  - Reports both whole-cohort metrics (275 recordings, 141 speakers) and
    time-before-symptom-onset year-bucket accuracies:
      * Post-onset (0 y)
      * Near-onset (0-5 y before symptoms)
      * Combined clinical proximity (<= 5 y: 0-5 y pre-onset + post-onset)
      * Mid pre-clinical (5-10 y before symptoms)
      * Far pre-clinical (10-15 y before symptoms)

Outputs (data/results/v4/):
  - fold_metrics_v4.csv
  - summary_metrics_v4.csv
  - year_bucket_accuracy_v4.csv
  - oof_predictions_v4.csv
  - provenance_v4.json
"""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import Normalizer, OneHotEncoder, StandardScaler

from mcd.protocol import QUALITY, load_candidates, outer_splits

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


def load_v4_representations(root: Path, d: pd.DataFrame) -> tuple[dict, dict]:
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

    for name, (arr, _, _, _) in linear_reps.items():
        if arr.shape[0] != len(d) or not np.isfinite(arr).all():
            raise ValueError(f"Invalid representation {name}: shape={arr.shape}")
    for name, blocks in block_sph_reps.items():
        for b_arr, _ in blocks:
            if b_arr.shape[0] != len(d) or not np.isfinite(b_arr).all():
                raise ValueError(f"Invalid block in {name}: shape={b_arr.shape}")
    return linear_reps, block_sph_reps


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


def _agg_speaker_scores(speakers: np.ndarray, y_arr: np.ndarray, p_arr: np.ndarray, pool_logit: bool) -> pd.DataFrame:
    score = logit(np.clip(p_arr, 1e-5, 1.0 - 1e-5)) if pool_logit else p_arr
    sdf = pd.DataFrame({"speaker": speakers, "y": y_arr, "s": score}).groupby("speaker", as_index=False).mean()
    sdf["pred"] = (sdf["s"] >= (0.0 if pool_logit else 0.5)).astype(int)
    return sdf


def run_v4_evaluation(root: Path = ROOT):
    t0 = time.time()
    out_dir = root / "data/results/v4"
    out_dir.mkdir(parents=True, exist_ok=True)

    d, _ = load_candidates(root)
    m = pd.read_csv(root / "data/processed/manifest.csv")
    if not (d.file.to_numpy() == m.file.to_numpy()).all():
        m = d[["file"]].merge(m, on="file", validate="one_to_one")

    y = d.label.to_numpy(int)
    suf = m["suffix"].fillna(-1).astype(int).to_numpy()
    w_spk = 1.0 / d.speaker.map(d.speaker.value_counts()).to_numpy(float)

    aud_nuis_cols = QUALITY + ["f0_mean", "f0_std"]
    assert not (set(aud_nuis_cols) & FORBIDDEN_METADATA_COLS)
    Q_aud = d[aud_nuis_cols].to_numpy(float)
    cat_raw = np.hstack([
        m["gender"].fillna("MISSING").astype(str).str.strip().str.lower().to_numpy()[:, None],
        m["ethnicity"].fillna("MISSING").astype(str).str.strip().str.lower().to_numpy()[:, None],
    ])

    linear_reps, block_sph_reps = load_v4_representations(root, d)
    logit_pooled_models = set(block_sph_reps.keys()) | {"ENS_BlockSph_V4"}
    reported_models = [
        "WB_All13_pca",
        "WL_L12_22",
        "WM_sp_pause",
        "WV3_L30_32",
        "ENS_4Foundation",
        "WV3_MultiLayerSph",
        "ENS_BlockSph_V4",
    ]
    bucket_models = ["WV3_MultiLayerSph", "ENS_BlockSph_V4", "ENS_4Foundation"]

    fold_rows = []
    oof_rows = []
    summary_rows = []
    bucket_rows = []

    all_internal = list(linear_reps.keys()) + list(block_sph_reps.keys()) + ["ENS_4Foundation", "ENS_BlockSph_V4"]

    for mode in ["audio_only", "qual_demog"]:
        p_spk_all = {k: np.zeros((5, len(d)), dtype=np.float64) for k in all_internal}
        p_rec_all = {k: np.zeros((5, len(d)), dtype=np.float64) for k in all_internal}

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

                # 1. Probability-averaged 4-Foundation Ensemble (maximizes single-recording accuracy)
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
                            speaker_pooling="logit" if use_l else "prob",
                        ))

        f_df_mode = pd.DataFrame([r for r in fold_rows if r["mode"] == mode])
        for mname in reported_models:
            use_l = mname in logit_pooled_models
            sub_f = f_df_mode[f_df_mode.model == mname]
            if use_l:
                rec_score_oof = logit(np.clip(p_spk_all[mname], 1e-5, 1.0 - 1e-5)).mean(0)
                eps_prob = expit(rec_score_oof)
            else:
                rec_score_oof = p_spk_all[mname].mean(0)
                eps_prob = rec_score_oof
            epr = p_rec_all[mname].mean(0)
            esdf = _agg_speaker_scores(d.speaker.to_numpy(), y, eps_prob, pool_logit=use_l)
            summary_rows.append(dict(
                mode=mode,
                model=mname,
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

    fold_df.to_csv(out_dir / "fold_metrics_v4.csv", index=False)
    sum_df.to_csv(out_dir / "summary_metrics_v4.csv", index=False)
    bkt_df.to_csv(out_dir / "year_bucket_accuracy_v4.csv", index=False)
    oof_df.to_csv(out_dir / "oof_predictions_v4.csv", index=False)

    v4_hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((root / "data/processed/v4").glob("*.npz"))
    }
    prov = dict(
        pipeline="V4_BlockSpherical_MultiEncoder_Speech_Foundation",
        n_recordings=int(len(d)),
        n_speakers=int(d.speaker.nunique()),
        outer_cv="5x5 StratifiedGroupKFold grouped strictly by speaker",
        decision_boundary="prob >= 0.50 (logit >= 0.0 for log-odds Bayesian speaker pooling); zero test-fold tuning",
        ensemble_4found_weights=ENSEMBLE_4FOUND_WEIGHTS,
        ensemble_blocksph_weights=ENSEMBLE_BLOCKSPH_WEIGHTS,
        nuisance_modes=dict(
            audio_only=aud_nuis_cols,
            qual_demog=aud_nuis_cols + ["gender_onehot_train", "ethnicity_onehot_train"],
        ),
        excluded_columns=sorted(FORBIDDEN_METADATA_COLS),
        feature_sha256=v4_hashes,
        runtime_seconds=round(time.time() - t0, 2),
    )
    (out_dir / "provenance_v4.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")

    print("=== V4 Flagship Summary Metrics ===")
    cols_s = ["mode", "model", "fold_rec_acc_mean", "fold_spk_acc_mean", "fold_spk_auc_mean", "oof_rec_acc", "oof_spk_acc", "oof_spk_bac", "oof_spk_auc"]
    print(sum_df[sum_df.model.isin(bucket_models)][cols_s].to_string(index=False))
    print("\n=== V4 Year-Before-Onset Bucket Accuracies (WV3_MultiLayerSph & ENS_BlockSph_V4) ===")
    cols_b = ["mode", "model", "bucket_code", "spk_acc", "spk_bac", "spk_auc", "rec_acc", "rec_auc"]
    print(bkt_df[bkt_df.model.isin(["WV3_MultiLayerSph", "ENS_BlockSph_V4"])][cols_b].to_string(index=False))


if __name__ == "__main__":
    run_v4_evaluation()
