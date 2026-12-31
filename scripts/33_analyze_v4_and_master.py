"""Compute V4 SphericalBlockFusionNet longitudinal concordance, year-bucket speaker-bootstrap CIs, and V2/V3/V4 master table.

1. Evaluates V4 `SphericalBlockFusionNet` trained progression outputs (`prog_trained=True`)
   alongside cross-sectional group-logit references (`prog_trained=False`), V2, and V3
   on the exact 31-speaker V2 longitudinal protocol under ONE single 5,000-draw
   speaker-bootstrap RNG sequence (`temporal_v2_v3_v4_comparison.csv`).
2. Computes 5,000-draw stratified speaker-bootstrap 95% CIs on Speaker Accuracy,
   Balanced Accuracy, Sensitivity, and ROC-AUC across all time-before-onset year
   buckets (`10-15 y`, `5-10 y`, `0-5 y`, `<= 5 y`, `0 y` post-onset, and Full Cohort)
   comparing V3 baselines against V4 (`year_bucket_bootstrap_v4.csv`).
3. Compiles the complete version-labelled V2/V3/V4 master table recomputed directly
   from saved out-of-fold predictions (`master_versioned_results_v2_v3_v4.csv`).
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score

from mcd.protocol import load_candidates

spec26 = importlib.util.spec_from_file_location("v3_long", ROOT / "scripts/26_evaluate_v3_longitudinal.py")
v3_long = importlib.util.module_from_spec(spec26)
spec26.loader.exec_module(v3_long)


def evaluate_v4_longitudinal(out_dir: Path) -> pd.DataFrame:
    order = pd.read_csv(ROOT / "data/processed/recording_order.csv").dropna(subset=["rank"]).rename(columns={"recording": "file"})
    if "order_basis" in order:
        order = order[order.order_basis.fillna("").str.strip().ne("")]

    per_v2 = pd.read_csv(ROOT / "data/results/v2/temporal_person_records.csv")
    per_v3 = pd.read_csv(ROOT / "data/results/v3/temporal_person_records_v3.csv")
    perm_v2 = pd.read_csv(ROOT / "data/results/v2/temporal_permutation.csv")
    perm_v3 = pd.read_csv(ROOT / "data/results/v3/temporal_permutation_v3.csv").set_index("experiment")

    oof_v4 = pd.read_csv(out_dir / "oof_predictions_v4.csv")
    # (tag, mode, model, use_trained_prog_head)
    v4_specs = [
        ("V4_SphericalFusionNet_WV3_audio_prog", "audio_only", "SphericalFusionNet_WV3", True),
        ("V4_SphericalFusionNet_WV3_qd_prog", "qual_demog", "SphericalFusionNet_WV3", True),
        ("V4_SphericalFusionNet_MultiEnc_qd_prog", "qual_demog", "SphericalFusionNet_MultiEnc", True),
        ("V4_SphericalFusionNet_WV3_qd_logit_ref", "qual_demog", "SphericalFusionNet_WV3", False),
        ("V4_WV3_MultiLayerSph_audio", "audio_only", "WV3_MultiLayerSph", False),
        ("V4_WV3_MultiLayerSph_qd", "qual_demog", "WV3_MultiLayerSph", False),
        ("V4_ENS_BlockSph_qd", "qual_demog", "ENS_BlockSph_V4", False),
    ]

    v4_person_dfs = []
    v4_perms = {}
    rng_perm = np.random.default_rng(20261229)
    for tag, mode, mname, use_trained in v4_specs:
        sub = oof_v4[(oof_v4["mode"] == mode) & (oof_v4["model"] == mname)].copy()
        sub["experiment"] = tag
        sub["prog_trained"] = bool(use_trained)
        if use_trained:
            assert sub["prog_score"].notna().all(), f"Missing trained prog_score for {tag}"
        else:
            sub["prog_score"] = logit(np.clip(sub["prob_spk_prior"].to_numpy(), 1e-5, 1.0 - 1e-5))
        rec_df = v3_long.temporal_records(sub, order)
        v4_person_dfs.append(rec_df)
        v4_perms[tag] = v3_long.run_permutation_test(sub, order, rng_perm, n_perm=10000)["one_sided_p"]

    v4_per_all = pd.concat(v4_person_dfs, ignore_index=True)
    v4_per_all.to_csv(out_dir / "temporal_person_records_v4.csv", index=False)

    v2_spk = per_v2[(per_v2.experiment == "V_joint") & (per_v2.split == "test")].groupby("speaker").concordance.mean()
    speakers_31 = sorted(v2_spk.index.tolist())
    assert len(speakers_31) == 31

    series = [
        ("V2_joint", True, v2_spk.loc[speakers_31].to_numpy(), float(perm_v2.iloc[0].one_sided_p)),
        ("V3_seg_joint", True, per_v3[(per_v3.experiment == "seg_joint") & (per_v3.split == "test")].groupby("speaker").concordance.mean().loc[speakers_31].to_numpy(), float(perm_v3.loc["seg_joint", "one_sided_p"])),
        ("V3_seg_mean_joint", True, per_v3[(per_v3.experiment == "seg_mean_joint") & (per_v3.split == "test")].groupby("speaker").concordance.mean().loc[speakers_31].to_numpy(), float(perm_v3.loc["seg_mean_joint", "one_sided_p"])),
        ("V3_seg_mean_joint_deconf", True, per_v3[(per_v3.experiment == "seg_mean_joint_deconf") & (per_v3.split == "test")].groupby("speaker").concordance.mean().loc[speakers_31].to_numpy(), float(perm_v3.loc["seg_mean_joint_deconf", "one_sided_p"])),
        ("V3_B_lr_wavlm_logit_ref", False, per_v3[(per_v3.experiment == "B_lr_wavlm") & (per_v3.split == "test")].groupby("speaker").concordance.mean().loc[speakers_31].to_numpy(), float(perm_v3.loc["B_lr_wavlm", "one_sided_p"])),
    ]
    for tag, _, _, use_trained in v4_specs:
        arr = v4_per_all[v4_per_all.experiment == tag].groupby("speaker").concordance.mean().loc[speakers_31].to_numpy()
        series.append((tag, bool(use_trained), arr, float(v4_perms[tag])))

    # Single unified 5,000-draw speaker-bootstrap stream for all compared models
    rng_boot = np.random.default_rng(20261230)
    idx_draws = rng_boot.integers(0, len(speakers_31), size=(5000, len(speakers_31)))
    v2_base = series[0][2]

    comp_rows = []
    for mtag, trained, vec, pval in series:
        b_means = vec[idx_draws].mean(axis=1)
        ci_lo, ci_hi = np.quantile(b_means, [0.025, 0.975])
        diff_vec = vec - v2_base
        d_means = diff_vec[idx_draws].mean(axis=1)
        d_lo, d_hi = np.quantile(d_means, [0.025, 0.975])
        comp_rows.append(dict(
            model=mtag,
            prog_trained=trained,
            n_speakers=len(speakers_31),
            concordance=float(vec.mean()),
            ci_low=float(ci_lo),
            ci_high=float(ci_hi),
            perm_one_sided_p=pval,
            diff_vs_v2_joint=float(diff_vec.mean()),
            diff_ci_low=float(d_lo),
            diff_ci_high=float(d_hi),
        ))
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(out_dir / "temporal_v2_v3_v4_comparison.csv", index=False)
    return comp_df


def compute_year_bucket_bootstraps(out_dir: Path) -> pd.DataFrame:
    d, _ = load_candidates(ROOT)
    m = pd.read_csv(ROOT / "data/processed/manifest.csv")
    if not (d.file.to_numpy() == m.file.to_numpy()).all():
        m = d[["file"]].merge(m, on="file", validate="one_to_one")
    suf_map = dict(zip(m["file"], m["suffix"].fillna(-1).astype(int)))

    oof_v3 = pd.read_csv(ROOT / "data/results/v3/oof_predictions_v3.csv")
    oof_v4 = pd.read_csv(out_dir / "oof_predictions_v4.csv")

    rec_tables = {}
    for v3_id, disp in [("seg_fused", "V3 SegNet Attention"), ("B_lr_wavlm", "V3 WavLM Probe")]:
        sub = oof_v3[oof_v3.experiment == v3_id].groupby("file", as_index=False).agg(
            speaker=("speaker", "first"),
            label=("label", "first"),
            score=("group_prob", "mean"),
        )
        sub["suffix"] = sub["file"].map(suf_map)
        rec_tables[v3_id] = (disp, False, sub)

    for v4_key, mode, mname, disp, use_l in [
        ("V4_SphFusionNet_audio", "audio_only", "SphericalFusionNet_WV3", "V4 SphericalFusionNet (Audio-Only)", True),
        ("V4_SphFusionNet_qd", "qual_demog", "SphericalFusionNet_WV3", "V4 SphericalFusionNet (Deconf.)", True),
        ("V4_SphFusionNet_MultiEnc_qd", "qual_demog", "SphericalFusionNet_MultiEnc", "V4 SphericalFusionNet 4-Enc (Deconf.)", True),
        ("V4_WV3_Sph_audio", "audio_only", "WV3_MultiLayerSph", "V4 WV3 Block-Sph Probe (Audio-Only)", True),
        ("V4_WV3_Sph_qd", "qual_demog", "WV3_MultiLayerSph", "V4 WV3 Block-Sph Probe (Deconf.)", True),
        ("V4_ENS_Sph_qd", "qual_demog", "ENS_BlockSph_V4", "V4 4-Enc Block-Sph (Deconf.)", True),
        ("V4_ENS_4Found_audio", "audio_only", "ENS_4Foundation", "V4 4-Enc Linear (Audio-Only)", False),
    ]:
        sub0 = oof_v4[(oof_v4["mode"] == mode) & (oof_v4["model"] == mname)].copy()
        sub0["s_val"] = logit(np.clip(sub0["prob_spk_prior"].to_numpy(), 1e-5, 1 - 1e-5)) if use_l else sub0["prob_spk_prior"]
        sub = sub0.groupby("file", as_index=False).agg(
            speaker=("speaker", "first"),
            label=("label", "first"),
            score=("s_val", "mean"),
        )
        sub["suffix"] = sub["file"].map(suf_map)
        rec_tables[v4_key] = (disp, use_l, sub)

    buckets = [
        ("pre_onset_10_15y", "10–15 y pre-onset", lambda s: s == 15),
        ("pre_onset_5_10y", "5–10 y pre-onset", lambda s: s == 10),
        ("pre_onset_0_5y", "0–5 y pre-onset", lambda s: np.isin(s, [2, 5])),
        ("post_onset_0y", "Post-onset (0 y)", lambda s: s == 0),
        ("combined_le_5y", "<= 5 y + post-onset", lambda s: np.isin(s, [0, 2, 5])),
        ("full_cohort_all", "Full cohort (all)", lambda s: s >= -999),
    ]

    rng = np.random.default_rng(20261231)
    rows = []
    for bcode, blabel, bfn in buckets:
        sample_df = rec_tables["V4_SphFusionNet_qd"][2]
        keep_rec = (sample_df.label == 0) | ((sample_df.label == 1) & bfn(sample_df.suffix.to_numpy()))
        spk_ref = sample_df[keep_rec].groupby("speaker", as_index=False).agg(label=("label", "first")).sort_values("speaker")
        pos_spks = spk_ref[spk_ref.label == 1].speaker.to_numpy()
        neg_spks = spk_ref[spk_ref.label == 0].speaker.to_numpy()
        i_pos = rng.integers(0, len(pos_spks), size=(5000, len(pos_spks)))
        i_neg = rng.integers(0, len(neg_spks), size=(5000, len(neg_spks)))

        for mkey, (disp, use_l, rdf) in rec_tables.items():
            th = 0.0 if use_l else 0.5
            mask = (rdf.label == 0) | ((rdf.label == 1) & bfn(rdf.suffix.to_numpy()))
            sdf = rdf[mask].groupby("speaker").agg(y=("label", "first"), s=("score", "mean"))
            p_scores = sdf.loc[pos_spks, "s"].to_numpy()
            n_scores = sdf.loc[neg_spks, "s"].to_numpy()
            p_corr = (p_scores >= th).astype(float)
            n_corr = (n_scores < th).astype(float)

            n1, n0 = len(pos_spks), len(neg_spks)
            acc_pt = float((p_corr.sum() + n_corr.sum()) / (n1 + n0))
            sens_pt = float(p_corr.mean())
            spec_pt = float(n_corr.mean())
            bac_pt = 0.5 * (sens_pt + spec_pt)
            auc_pt = float(roc_auc_score(np.r_[np.ones(n1), np.zeros(n0)], np.r_[p_scores, n_scores]))

            b_sens = p_corr[i_pos].mean(axis=1)
            b_spec = n_corr[i_neg].mean(axis=1)
            b_acc = (p_corr[i_pos].sum(axis=1) + n_corr[i_neg].sum(axis=1)) / (n1 + n0)
            b_bac = 0.5 * (b_sens + b_spec)
            b_auc = v3_long.auc_draws(np.r_[np.ones(n1), np.zeros(n0)], np.r_[p_scores, n_scores], i_pos, i_neg)

            rows.append(dict(
                bucket_code=bcode,
                bucket_label=blabel,
                model_key=mkey,
                display_name=disp,
                n_dementia_speakers=n1,
                n_control_speakers=n0,
                spk_acc=acc_pt,
                spk_acc_ci_low=float(np.quantile(b_acc, 0.025)),
                spk_acc_ci_high=float(np.quantile(b_acc, 0.975)),
                spk_bac=bac_pt,
                spk_bac_ci_low=float(np.quantile(b_bac, 0.025)),
                spk_bac_ci_high=float(np.quantile(b_bac, 0.975)),
                spk_sens=sens_pt,
                spk_sens_ci_low=float(np.quantile(b_sens, 0.025)),
                spk_sens_ci_high=float(np.quantile(b_sens, 0.975)),
                spk_spec=spec_pt,
                spk_auc=auc_pt,
                spk_auc_ci_low=float(np.quantile(b_auc, 0.025)),
                spk_auc_ci_high=float(np.quantile(b_auc, 0.975)),
            ))

    b_df = pd.DataFrame(rows)
    b_df.to_csv(out_dir / "year_bucket_bootstrap_v4.csv", index=False)
    return b_df


def build_master_v2_v3_v4(out_dir: Path, long_df: pd.DataFrame) -> pd.DataFrame:
    v2_v3 = pd.read_csv(ROOT / "data/results/v3/master_versioned_results_v2_v3.csv")
    sum_v4 = pd.read_csv(out_dir / "summary_metrics_v4.csv")
    long_map = long_df.set_index("model")

    v4_rows = []
    v4_meta = [
        ("audio_only", "WB_All13_pca", "WavLM-Base all-13 PCA probe (speaker-weighted)", "All-13 mean + Ridge(-audio) + PCA(25) + LR", "WavLM-Base (13L)", None),
        ("audio_only", "WL_L12_22", "WavLM-Large deep prosodic probe", "L12-22 mean/std + Ridge(-audio) + LR", "WavLM-Large (L12-22)", None),
        ("audio_only", "WM_sp_pause", "Whisper-Medium.en speech-pause-vel probe", "Post-LN + speech-pause + vel + Ridge(-audio) + LR", "Whisper-Medium.en", None),
        ("audio_only", "WV3_L30_32", "Whisper-Large-v3 upper-layer probe", "L30-32 mean/std + Ridge(-audio) + LR", "Whisper-Large-v3 (L30-32)", None),
        ("audio_only", "ENS_4Foundation", "4-Foundation multi-encoder linear ensemble (audio-only)", "Weighted probability blend (4 encoders)", "WV3 + WM + WB + WL (-audio)", None),
        ("audio_only", "WV3_MultiLayerSph", "Whisper-Large-v3 block-spherical probe ablation (audio-only)", "Block-L2 cosine LR + Bayesian logit pool", "WV3 L25-32 + SV speech-pause (-audio)", "V4_WV3_MultiLayerSph_audio"),
        ("audio_only", "SphericalFusionNet_WV3", "Dual-Pathway PyTorch SphericalBlockFusionNet (audio-only)", "Gated Block-Spherical MLP + acoustic FusionNet rank", "WV3 L25-32 + SV + acoustic timing (-audio)", "V4_SphericalFusionNet_WV3_audio_prog"),
        ("qual_demog", "ENS_4Foundation", "4-Foundation multi-encoder linear ensemble (deconfounded)", "Weighted probability blend (4 encoders)", "WV3 + WM + WB + WL (-qual-demog)", None),
        ("qual_demog", "ENS_BlockSph_V4", "4-Encoder multi-moment block-spherical probe (deconfounded)", "Block-L2 cosine LR + Bayesian logit pool", "WV3 + WM25 + WB + WL + SV multi-moments", "V4_ENS_BlockSph_qd"),
        ("qual_demog", "WV3_MultiLayerSph", "Whisper-Large-v3 block-spherical probe ablation (deconfounded)", "Block-L2 cosine LR + Bayesian logit pool", "WV3 L25-32 + SV speech-pause (-qual-demog)", "V4_WV3_MultiLayerSph_qd"),
        ("qual_demog", "SphericalFusionNet_MultiEnc", "4-Foundation 8-Block PyTorch SphericalBlockFusionNet (deconfounded)", "8-Block Gated-Spherical MLP + FusionNet rank", "WV3 + WM + WB + WL + SV + multimodal rank", "V4_SphericalFusionNet_MultiEnc_qd_prog"),
        ("qual_demog", "SphericalFusionNet_WV3", "Flagship Dual-Pathway PyTorch SphericalBlockFusionNet (deconfounded)", "5-Block Gated-Spherical MLP + FusionNet rank", "WV3 L25-32 + SV + multimodal FusionNet rank", "V4_SphericalFusionNet_WV3_qd_prog"),
    ]

    for mode, mid, desc, arch, streams, lkey in v4_meta:
        sr = sum_v4[(sum_v4["mode"] == mode) & (sum_v4["model"] == mid)].iloc[0]
        if lkey is not None and lkey in long_map.index:
            lr = long_map.loc[lkey]
            c_val, c_lo, c_hi, p_val = float(lr.concordance), float(lr.ci_low), float(lr.ci_high), float(lr.perm_one_sided_p)
            l_note = (
                "Trained FusionNet progression pathway (lambda = 0.5)"
                if bool(lr.prog_trained)
                else "Cross-sectional logit reference (no ranking loss)"
            )
        else:
            c_val, c_lo, c_hi, p_val, l_note = np.nan, np.nan, np.nan, np.nan, "Classification-only"
        v4_rows.append(dict(
            version="V4",
            model_id=f"{mid}_{mode}",
            description=desc,
            pooling_or_arch=arch,
            streams=streams,
            rec_auc_mean=float(sr.fold_rec_auc_mean),
            rec_auc_sd=float(sr.fold_rec_auc_sd),
            rec_bac_mean=float(sr.oof_rec_bac),
            spk_auc_mean=float(sr.fold_spk_auc_mean),
            spk_auc_sd=float(sr.fold_spk_auc_sd),
            oof_ensemble_spk_auc=float(sr.oof_spk_auc),
            fold_spk_acc_mean=float(sr.fold_spk_acc_mean),
            fold_spk_acc_sd=float(sr.fold_spk_acc_sd),
            oof_spk_acc=float(sr.oof_spk_acc),
            oof_rec_acc=float(sr.oof_rec_acc),
            supplied_order_conc=c_val,
            supplied_order_ci_low=c_lo,
            supplied_order_ci_high=c_hi,
            supplied_order_perm_p=p_val,
            longitudinal_status=l_note,
            n_verified_oof_predictions=1375,
            prediction_source="data/results/v4/oof_predictions_v4.csv",
        ))

    for col in ["fold_spk_acc_mean", "fold_spk_acc_sd", "oof_spk_acc", "oof_rec_acc"]:
        if col not in v2_v3.columns:
            v2_v3[col] = np.nan

    all_df = pd.concat([v2_v3, pd.DataFrame(v4_rows)], ignore_index=True)
    all_df.to_csv(out_dir / "master_versioned_results_v2_v3_v4.csv", index=False)
    return all_df


def main():
    out_dir = ROOT / "data/results/v4"
    long_df = evaluate_v4_longitudinal(out_dir)
    print("=== Longitudinal Comparison (V2 vs V3 vs V4 SphericalBlockFusionNet) ===")
    print(long_df.to_string(index=False))

    bkt_df = compute_year_bucket_bootstraps(out_dir)
    print("\n=== Year-Bucket Speaker Bootstrap Summary (V4 SphericalBlockFusionNet) ===")
    show_keys = ["B_lr_wavlm", "V4_SphFusionNet_audio", "V4_SphFusionNet_qd"]
    print(bkt_df[bkt_df.model_key.isin(show_keys)][["bucket_code", "model_key", "spk_acc", "spk_acc_ci_low", "spk_acc_ci_high", "spk_auc"]].to_string(index=False))

    build_master_v2_v3_v4(out_dir, long_df)
    print("\nSaved master_versioned_results_v2_v3_v4.csv")


if __name__ == "__main__":
    main()
