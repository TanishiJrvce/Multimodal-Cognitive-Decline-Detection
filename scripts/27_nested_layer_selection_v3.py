"""Prospective nested WavLM layer selection & learned layer-weight analysis (Priority 3).

1. Evaluates prospective inner-loop WavLM layer selection strictly within
   outer-training speakers (outer-test recordings never touch layer choice,
   scaling, PCA, or classifier fitting):
     - nested_single_layer_1split: best single layer on V3 inner_split(otr)
     - nested_single_layer_inner5cv: best single layer via 5-fold speaker-grouped
       CV inside outer_train
     - nested_top3_layers_inner5cv: mean of top-3 inner-CV layers inside outer_train
     - nested_combo_inner5cv: best among single layers {0..12} and contiguous
       layer spans {(1..4), (2..5), (2..6), (3..7), (4..9), (6..11), (0..12)}
       via 5-fold speaker-grouped CV inside outer_train
     - B_lr_wavlm_all13: fixed uniform mean of all 13 layers (0..12)
     - B_lr_wavlm_fixed4_9: prespecified layers 4..9 probe (V3 baseline)

2. Quantifies the optimism gap vs post-hoc outer-test best layer (Layer 3 from
   exploratory layer_sweep.csv).

3. Summarises learned 13-layer softmax weight distributions and normalized
   Shannon entropies across all 25 folds of seg_audio, seg_fused, seg_joint
   (and deconfounded counterparts).

Outputs (data/results/v3/):
  - nested_layer_selection_folds_v3.csv
  - nested_layer_oof_predictions_v3.csv
  - nested_layer_selection_summary_v3.csv
  - nested_layer_contrasts_v3.csv
  - learned_layer_weight_distribution_v3.csv
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mcd.protocol import inner_split, load_candidates, outer_splits


def make_probe():
    return make_pipeline(StandardScaler(), PCA(20, random_state=0), LogisticRegression(C=0.1, max_iter=2000))


def speaker_auc(d: pd.DataFrame, idx: np.ndarray, prob: np.ndarray) -> float:
    s = (
        pd.DataFrame(dict(sp=d.speaker.to_numpy()[idx], y=d.label.to_numpy()[idx], p=prob))
        .groupby("sp")
        .agg(y=("y", "first"), p=("p", "mean"))
    )
    return float(roc_auc_score(s.y, s.p)) if s.y.nunique() > 1 else np.nan


def inner_5cv_auc(X_otr: np.ndarray, y_otr: np.ndarray, spk_otr: np.ndarray, seed: int) -> float:
    aucs = []
    for tr_i, va_i in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X_otr, y_otr, spk_otr):
        mdl = make_probe().fit(X_otr[tr_i], y_otr[tr_i])
        p = mdl.predict_proba(X_otr[va_i])[:, 1]
        if len(np.unique(y_otr[va_i])) > 1:
            aucs.append(roc_auc_score(y_otr[va_i], p))
    return float(np.mean(aucs))


def main():
    out_res = ROOT / "data/results/v3"
    out_res.mkdir(parents=True, exist_ok=True)

    d, _ = load_candidates(ROOT)
    seg = pd.read_csv(ROOT / "data/processed/seg/seg_index.csv")
    W = np.load(ROOT / "data/processed/seg/wavlm_layers.npy").astype(np.float32)
    # Recording-level mean per layer across each recording's valid windows (consistent with scripts/22 & 23)
    # Note: scripts/22 caps at KMAX=32 windows; let's verify both full-window mean and KMAX=32 mean!
    KMAX = 32
    rec_kmax = np.stack([
        W[seg[seg.file == f].index.to_numpy()[:KMAX]].mean(0)
        for f in d.file
    ])  # (275, 13, 768)
    y = d.label.to_numpy(int)
    spk = d.speaker.to_numpy()

    # Candidate dictionary for combo selection
    combo_specs = {f"L{L}": [L] for L in range(13)}
    combo_specs.update({
        "span_1_4": list(range(1, 5)),
        "span_2_5": list(range(2, 6)),
        "span_2_6": list(range(2, 7)),
        "span_3_7": list(range(3, 8)),
        "span_4_9": list(range(4, 10)),
        "span_6_11": list(range(6, 12)),
        "span_0_12": list(range(0, 13)),
    })

    fold_rows = []
    oof_rows = []

    for seed in range(5):
        for fold, (otr, ote) in enumerate(outer_splits(d, seed)):
            otr, ote = np.asarray(otr, int), np.asarray(ote, int)
            itr, iva = inner_split(d, otr, seed)
            assert not (set(spk[otr]) & set(spk[ote]))

            # 1. Single-split inner validation scores per layer
            iva_scores = {}
            for L in range(13):
                m_in = make_probe().fit(rec_kmax[itr, L], y[itr])
                iva_scores[L] = float(roc_auc_score(y[iva], m_in.predict_proba(rec_kmax[iva, L])[:, 1]))
            best_L_1split = max(range(13), key=lambda L: iva_scores[L])

            # 2. 5-fold speaker-grouped inner-CV scores on outer_train
            icv_scores = {}
            for cname, layers in combo_specs.items():
                Xc_otr = rec_kmax[otr][:, layers].mean(1)
                icv_scores[cname] = inner_5cv_auc(Xc_otr, y[otr], spk[otr], seed * 10 + fold)

            single_icv = {L: icv_scores[f"L{L}"] for L in range(13)}
            best_L_5cv = max(range(13), key=lambda L: single_icv[L])
            top3_L_5cv = sorted(range(13), key=lambda L: single_icv[L], reverse=True)[:3]
            best_combo_5cv = max(combo_specs.keys(), key=lambda c: icv_scores[c])

            evaluations = [
                ("B_lr_wavlm_fixed4_9", list(range(4, 10)), "fixed_4_9", np.nan),
                ("B_lr_wavlm_all13", list(range(0, 13)), "fixed_0_12", np.nan),
                ("nested_single_layer_1split", [best_L_1split], f"L{best_L_1split}", iva_scores[best_L_1split]),
                ("nested_single_layer_inner5cv", [best_L_5cv], f"L{best_L_5cv}", single_icv[best_L_5cv]),
                ("nested_top3_layers_inner5cv", top3_L_5cv, "+".join(f"L{x}" for x in top3_L_5cv), float(np.mean([single_icv[x] for x in top3_L_5cv]))),
                ("nested_combo_inner5cv", combo_specs[best_combo_5cv], best_combo_5cv, icv_scores[best_combo_5cv]),
                ("posthoc_outer_best_L3_BIASED", [3], "L3_posthoc_biased", single_icv[3]),
            ]

            for mname, layers, sel_desc, inner_val_auc in evaluations:
                X_mat = rec_kmax[:, layers].mean(1)
                mdl = make_probe().fit(X_mat[otr], y[otr])
                p_te = mdl.predict_proba(X_mat[ote])[:, 1]
                lg_te = mdl.decision_function(X_mat[ote])
                fold_rows.append(dict(
                    model=mname,
                    seed=seed,
                    fold=fold,
                    selected_layers=sel_desc,
                    inner_selection_auc=float(inner_val_auc) if np.isfinite(inner_val_auc) else np.nan,
                    auc=float(roc_auc_score(y[ote], p_te)),
                    bac=float(balanced_accuracy_score(y[ote], p_te > 0.5)),
                    spk_auc=speaker_auc(d, ote, p_te),
                    is_prospective=(mname != "posthoc_outer_best_L3_BIASED"),
                ))
                for idx_i, lg_i, p_i in zip(ote, lg_te, p_te):
                    oof_rows.append(dict(
                        model=mname,
                        seed=seed,
                        fold=fold,
                        selected_layers=sel_desc,
                        file=d.file.iloc[idx_i],
                        speaker=d.speaker.iloc[idx_i],
                        label=int(y[idx_i]),
                        group_logit=float(lg_i),
                        group_prob=float(p_i),
                    ))

    folds_df = pd.DataFrame(fold_rows)
    folds_df.to_csv(out_res / "nested_layer_selection_folds_v3.csv", index=False)
    pd.DataFrame(oof_rows).to_csv(out_res / "nested_layer_oof_predictions_v3.csv", index=False)

    # Summary + selection frequencies
    sum_rows = []
    for mname, g in folds_df.groupby("model", sort=False):
        top_choices = g.selected_layers.value_counts().to_dict()
        choices_str = "; ".join(f"{k}:{v}" for k, v in list(top_choices.items())[:5])
        sum_rows.append(dict(
            model=mname,
            is_prospective=bool(g.is_prospective.iloc[0]),
            auc_mean=float(g.auc.mean()),
            auc_sd=float(g.auc.std(ddof=1)),
            bac_mean=float(g.bac.mean()),
            bac_sd=float(g.bac.std(ddof=1)),
            spk_auc_mean=float(g.spk_auc.mean()),
            spk_auc_sd=float(g.spk_auc.std(ddof=1)),
            selection_counts=choices_str,
        ))
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(out_res / "nested_layer_selection_summary_v3.csv", index=False)

    # Matched contrasts vs fixed 4..9 probe and vs learned softmax mixture (seg_audio)
    piv = folds_df.pivot(index=["seed", "fold"], columns="model", values="auc")
    fm_path = out_res / "fold_metrics_v3.csv"
    if fm_path.exists():
        fm = pd.read_csv(fm_path)
        for neural_m in ["seg_audio", "seg_mean_audio", "seg_fused"]:
            sub = fm[fm.model == neural_m].set_index(["seed", "fold"])["auc"]
            if len(sub) == 25:
                piv[neural_m] = sub

    c_rows = []
    pairs = [
        ("nested_single_layer_inner5cv", "B_lr_wavlm_fixed4_9"),
        ("nested_top3_layers_inner5cv", "B_lr_wavlm_fixed4_9"),
        ("nested_combo_inner5cv", "B_lr_wavlm_fixed4_9"),
        ("nested_single_layer_1split", "B_lr_wavlm_fixed4_9"),
        ("B_lr_wavlm_fixed4_9", "B_lr_wavlm_all13"),
        ("posthoc_outer_best_L3_BIASED", "nested_single_layer_inner5cv"),
    ]
    if "seg_audio" in piv.columns:
        pairs.append(("nested_top3_layers_inner5cv", "seg_audio"))
        pairs.append(("B_lr_wavlm_fixed4_9", "seg_audio"))
    for left, right in pairs:
        diff = piv[left] - piv[right]
        se = float(diff.std(ddof=1) * np.sqrt(1.0 / 25.0 + 1.0 / 4.0))
        crit = float(stats.t.ppf(0.975, 24))
        c_rows.append(dict(
            left=left,
            right=right,
            mean_diff=float(diff.mean()),
            sd_diff=float(diff.std(ddof=1)),
            wins=int((diff > 0).sum()),
            positive_seed_means=int((diff.groupby(level=0).mean() > 0).sum()),
            heuristic_ci_low=float(diff.mean() - crit * se),
            heuristic_ci_high=float(diff.mean() + crit * se),
        ))
    c_df = pd.DataFrame(c_rows)
    c_df.to_csv(out_res / "nested_layer_contrasts_v3.csv", index=False)

    # Learned layer-weight distribution summary across all 25 folds
    lw_path = out_res / "layer_weights_v3.csv"
    if lw_path.exists():
        lw = pd.read_csv(lw_path)
        uniform_w = 1.0 / 13.0
        dist_rows = []
        for mname, g in lw.groupby("model", sort=False):
            for L in range(13):
                col = g[f"layer_{L}"]
                dist_rows.append(dict(
                    model=mname,
                    layer=L,
                    mean_weight=float(col.mean()),
                    sd_weight=float(col.std(ddof=1)),
                    min_weight=float(col.min()),
                    max_weight=float(col.max()),
                    diff_from_uniform=float(col.mean() - uniform_w),
                    model_mean_norm_entropy=float(g.norm_entropy.mean()),
                    model_min_norm_entropy=float(g.norm_entropy.min()),
                ))
        dist_df = pd.DataFrame(dist_rows)
        dist_df.to_csv(out_res / "learned_layer_weight_distribution_v3.csv", index=False)

    print("\n=== Nested WavLM Layer Selection Summary (25 Outer Folds) ===")
    print(sum_df.round(4).to_string(index=False))
    print("\n=== Nested Layer Matched Contrasts ===")
    print(c_df.round(4).to_string(index=False))
    if lw_path.exists():
        print("\n=== Learned Softmax Layer Mixture Entropy Summary ===")
        ent_sum = lw.groupby("model")[["norm_entropy", "min_weight", "max_weight"]].agg(["mean", "min", "max"])
        print(ent_sum.round(5).to_string())


if __name__ == "__main__":
    main()
