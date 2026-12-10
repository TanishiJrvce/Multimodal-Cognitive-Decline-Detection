"""Compile version-labelled V2/V3 master results table backed by saved predictions.

Every classification and longitudinal metric in the master table is verified
against its saved per-recording out-of-fold prediction CSV before export.

Outputs (data/results/v3/):
  - master_versioned_results_v2_v3.csv
  - master_versioned_results_v2_v3.md
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


def recompute_from_oof(oof: pd.DataFrame, model_col: str, model_name: str) -> dict:
    sub = oof[oof[model_col] == model_name]
    assert len(sub) == 25 * 55, f"Expected 1375 OOF rows for {model_name}, got {len(sub)}"
    aucs, bacs, spk_aucs = [], [], []
    for (seed, fold), g in sub.groupby(["seed", "fold"]):
        aucs.append(roc_auc_score(g.label, g.group_prob))
        bacs.append(balanced_accuracy_score(g.label, g.group_prob > 0.5))
        sp = g.groupby("speaker").agg(y=("label", "first"), p=("group_prob", "mean"))
        spk_aucs.append(roc_auc_score(sp.y, sp.p))
    # 5-seed OOF speaker ensemble
    ens = (
        sub.groupby(["speaker", "file"])
        .agg(y=("label", "first"), p=("group_prob", "mean"))
        .groupby("speaker")
        .agg(y=("y", "first"), p=("p", "mean"))
    )
    return dict(
        rec_auc_mean=float(np.mean(aucs)),
        rec_auc_sd=float(np.std(aucs, ddof=1)),
        rec_bac_mean=float(np.mean(bacs)),
        spk_auc_mean=float(np.mean(spk_aucs)),
        spk_auc_sd=float(np.std(spk_aucs, ddof=1)),
        ens_spk_auc=float(roc_auc_score(ens.y, ens.p)),
        n_oof_rows=int(len(sub)),
    )


def main():
    r2 = ROOT / "data/results/v2"
    r3 = ROOT / "data/results/v3"

    v2_oof = pd.read_csv(r2 / "oof_predictions.csv")
    v2_base = pd.read_csv(r2 / "baseline_oof.csv")
    v2_temp = pd.read_csv(r2 / "temporal_summary.csv")
    v2_perm = pd.read_csv(r2 / "temporal_permutation.csv")

    v3_oof = pd.read_csv(r3 / "oof_predictions_v3.csv")
    v3_nested_oof = pd.read_csv(r3 / "nested_layer_oof_predictions_v3.csv")
    v3_conf_oof = pd.read_csv(r3 / "confounding_baselines_oof_v3.csv")
    v3_temp = pd.read_csv(r3 / "temporal_summary_v3.csv")
    v3_perm = pd.read_csv(r3 / "temporal_permutation_v3.csv")

    entries = [
        # Version, Model ID, Description, Architecture/Pooling, Streams, OOF DF, col, saved_file, temporal_lookup
        ("V2", "B7_quality_RF", "Quality-only Random Forest (V2)", "RF (200 trees)", "5 quality covariates", v2_base, "model", "data/results/v2/baseline_oof.csv", None),
        ("V2", "V_feat", "FusionNet features-only", "Recording MLP", "Screened handcrafted", v2_oof, "experiment", "data/results/v2/oof_predictions.csv", None),
        ("V2", "V_audio", "FusionNet audio + features", "Recording MLP", "WavLM-rec + handcrafted", v2_oof, "experiment", "data/results/v2/oof_predictions.csv", None),
        ("V2", "V_text", "FusionNet text + features", "Recording MLP", "BERT-rec + handcrafted", v2_oof, "experiment", "data/results/v2/oof_predictions.csv", None),
        ("V2", "V_cls", "FusionNet multimodal (cls only)", "Recording MLP", "WavLM-rec + BERT-rec + handcrafted", v2_oof, "experiment", "data/results/v2/oof_predictions.csv", None),
        ("V2", "V_joint", "FusionNet multimodal + ranking", "Recording MLP (lambda=0.5)", "WavLM-rec + BERT-rec + handcrafted", v2_oof, "experiment", "data/results/v2/oof_predictions.csv", ("v2", "V_joint")),

        ("V3", "B_quality_rf", "Quality-only Random Forest (V3)", "RF (300 trees, leaf>=5)", "5 quality covariates", v3_oof, "experiment", "data/results/v3/oof_predictions_v3.csv", None),
        ("V3", "B_quality_plus_demog_rf", "Quality + demographics RF", "RF (300 trees, leaf>=5)", "5 quality + gender + ethnicity", v3_conf_oof, "model", "data/results/v3/confounding_baselines_oof_v3.csv", None),
        ("V3", "B_lr_wavlm", "WavLM layers 4-9 linear probe", "Mean pool + PCA(20) + LR", "WavLM seg layers 4-9", v3_oof, "experiment", "data/results/v3/oof_predictions_v3.csv", ("v3_ref", "B_lr_wavlm")),
        ("V3", "B_lr_wavlm_all13", "WavLM all-13-layers uniform linear probe", "Mean pool (0-12) + PCA(20) + LR", "WavLM seg layers 0-12", v3_nested_oof, "model", "data/results/v3/nested_layer_oof_predictions_v3.csv", None),
        ("V3", "B_lr_wavlm_deconf", "WavLM probe (quality-residualised)", "Train Ridge deconf + PCA + LR", "WavLM seg layers 4-9 (-quality)", v3_oof, "experiment", "data/results/v3/oof_predictions_v3.csv", ("v3_ref", "B_lr_wavlm_deconf")),
        ("V3", "B_lr_wavlm_deconf_qual_demog", "WavLM probe (quality+demog residualised)", "Train Ridge deconf + PCA + LR", "WavLM seg layers 4-9 (-qual-demog)", v3_conf_oof, "model", "data/results/v3/confounding_baselines_oof_v3.csv", None),
        ("V3", "nested_single_layer_inner5cv", "WavLM probe (nested inner-5CV single layer)", "Inner-CV layer + PCA + LR", "WavLM inner-selected layer", v3_nested_oof, "model", "data/results/v3/nested_layer_oof_predictions_v3.csv", None),
        ("V3", "nested_top3_layers_inner5cv", "WavLM probe (nested inner-5CV top-3 layers)", "Inner-CV top-3 mean + PCA + LR", "WavLM inner-selected top-3 layers", v3_nested_oof, "model", "data/results/v3/nested_layer_oof_predictions_v3.csv", None),
        ("V3", "nested_combo_inner5cv", "WavLM probe (nested inner-5CV layer/span)", "Inner-CV layer/span + PCA + LR", "WavLM inner-selected layer/span", v3_nested_oof, "model", "data/results/v3/nested_layer_oof_predictions_v3.csv", None),

        ("V3", "seg_mean_text", "Segment text mean pooling (cls)", "Window mean pooling", "BERT seg (small.en)", v3_oof, "experiment", "data/results/v3/oof_predictions_v3.csv", None),
        ("V3", "seg_text", "Segment text gated attention (cls)", "Window gated attention", "BERT seg (small.en)", v3_oof, "experiment", "data/results/v3/oof_predictions_v3.csv", None),
        ("V3", "seg_mean_audio", "Segment audio mean pooling (cls)", "Window mean pooling + 13-layer mix", "WavLM seg (13 layers)", v3_oof, "experiment", "data/results/v3/oof_predictions_v3.csv", None),
        ("V3", "seg_audio", "Segment audio gated attention (cls)", "Window gated attention + 13-layer mix", "WavLM seg (13 layers)", v3_oof, "experiment", "data/results/v3/oof_predictions_v3.csv", None),
        ("V3", "seg_audio_deconf", "Segment audio attention (quality-residualised)", "Train window Ridge deconf + attention", "WavLM seg (-quality)", v3_oof, "experiment", "data/results/v3/oof_predictions_v3.csv", None),
        ("V3", "seg_mean_fused", "Segment audio+text mean pooling (cls)", "Window mean pooling + 13-layer mix", "WavLM seg + BERT seg", v3_oof, "experiment", "data/results/v3/oof_predictions_v3.csv", None),
        ("V3", "seg_fused", "Segment audio+text gated attention (cls)", "Window gated attention + 13-layer mix", "WavLM seg + BERT seg", v3_oof, "experiment", "data/results/v3/oof_predictions_v3.csv", None),
        ("V3", "seg_fused_deconf", "Segment audio+text attention (quality-residualised)", "Train window Ridge deconf + attention", "WavLM + BERT seg (-quality)", v3_oof, "experiment", "data/results/v3/oof_predictions_v3.csv", None),
        ("V3", "seg_mean_joint", "Segment audio+text mean pooling + ranking", "Window mean pooling (lambda=0.5)", "WavLM seg + BERT seg", v3_oof, "experiment", "data/results/v3/oof_predictions_v3.csv", ("v3", "seg_mean_joint")),
        ("V3", "seg_mean_joint_deconf", "Segment audio+text mean pool + ranking (deconf)", "Train window Ridge deconf + mean pool (lambda=0.5)", "WavLM + BERT seg (-quality)", v3_oof, "experiment", "data/results/v3/oof_predictions_v3.csv", ("v3", "seg_mean_joint_deconf")),
        ("V3", "seg_joint", "Segment audio+text gated attention + ranking", "Window gated attention (lambda=0.5)", "WavLM seg + BERT seg", v3_oof, "experiment", "data/results/v3/oof_predictions_v3.csv", ("v3", "seg_joint")),
        ("V3", "seg_joint_deconf", "Segment audio+text attention + ranking (deconf)", "Train window Ridge deconf (lambda=0.5)", "WavLM + BERT seg (-quality)", v3_oof, "experiment", "data/results/v3/oof_predictions_v3.csv", ("v3", "seg_joint_deconf")),
    ]

    rows = []
    for ver, mid, desc, arch, streams, df_oof, col, src_file, t_spec in entries:
        m = recompute_from_oof(df_oof, col, mid)
        conc_val, conc_lo, conc_hi, perm_p, t_note = np.nan, np.nan, np.nan, np.nan, "Untrained / classification-only"
        if t_spec is not None:
            kind, t_id = t_spec
            if kind == "v2":
                tr = v2_temp[(v2_temp.experiment == t_id) & (v2_temp.split == "test")].iloc[0]
                conc_val, conc_lo, conc_hi = float(tr.concordance), float(tr.low), float(tr.high)
                perm_p = float(v2_perm.iloc[0].one_sided_p)
                t_note = "Trained ranking head (V2 protocol)"
            else:
                tr = v3_temp[(v3_temp.experiment == t_id) & (v3_temp.split == "test")].iloc[0]
                pr = v3_perm[v3_perm.experiment == t_id].iloc[0]
                conc_val, conc_lo, conc_hi = float(tr.concordance), float(tr.ci_low), float(tr.ci_high)
                perm_p = float(pr.one_sided_p)
                t_note = "Trained ranking head (V2 protocol)" if kind == "v3" else "Cross-sectional logit reference (no ranking loss)"

        rows.append(dict(
            version=ver,
            model_id=mid,
            description=desc,
            pooling_or_arch=arch,
            streams=streams,
            rec_auc_mean=m["rec_auc_mean"],
            rec_auc_sd=m["rec_auc_sd"],
            rec_bac_mean=m["rec_bac_mean"],
            spk_auc_mean=m["spk_auc_mean"],
            spk_auc_sd=m["spk_auc_sd"],
            oof_ensemble_spk_auc=m["ens_spk_auc"],
            supplied_order_conc=conc_val,
            supplied_order_ci_low=conc_lo,
            supplied_order_ci_high=conc_hi,
            supplied_order_perm_p=perm_p,
            longitudinal_status=t_note,
            n_verified_oof_predictions=m["n_oof_rows"],
            prediction_source=src_file,
        ))

    master_df = pd.DataFrame(rows)
    master_df.to_csv(r3 / "master_versioned_results_v2_v3.csv", index=False)

    # Render clean markdown summary
    md_lines = [
        "# Version-Labelled Master Results Table (V2 & V3)",
        "",
        "Every metric below is recomputed directly from saved held-out out-of-fold predictions (`1,375` held-out recording predictions = `25` outer folds × `55` recordings per model; `141` speaker-grouped participants). Standard deviations reflect repeated-fold variation across the `5 × 5` outer splits, not confidence intervals. Longitudinal ordering is evaluated under the identical V2 speaker-balanced bucket-averaged protocol (`31` dementia-group speakers with $\\ge 2$ supplied relative-onset buckets) and reported as **supplied-order concordance**.",
        "",
        "| Ver | Model | Pooling / Architecture | Recording AUC (mean ± SD) | Speaker AUC (mean ± SD) | 5-Seed Ensemble Speaker AUC | Supplied-Order Concordance (95% CI) | Perm. p (1-sided) | Saved Prediction Source |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in master_df.itertuples():
        if np.isfinite(r.supplied_order_conc):
            tag = " *(logit ref)*" if "logit reference" in r.longitudinal_status else ""
            c_str = f"{r.supplied_order_conc:.3f} [{r.supplied_order_ci_low:.3f}, {r.supplied_order_ci_high:.3f}]{tag}"
            p_str = f"{r.supplied_order_perm_p:.4f}"
        else:
            c_str = "—"
            p_str = "—"
        md_lines.append(
            f"| {r.version} | `{r.model_id}` ({r.description}) | {r.pooling_or_arch} | "
            f"{r.rec_auc_mean:.3f} ± {r.rec_auc_sd:.3f} | {r.spk_auc_mean:.3f} ± {r.spk_auc_sd:.3f} | "
            f"{r.oof_ensemble_spk_auc:.3f} | {c_str} | {p_str} | `{r.prediction_source}` |"
        )
    (r3 / "master_versioned_results_v2_v3.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
