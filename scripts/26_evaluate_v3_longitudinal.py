"""V2-consistent longitudinal & speaker-ensemble evaluation for V3 (Priority 1).

Applies the exact V2 temporal protocol (scripts/18_analyze_v2.py) to saved V3
same-model train and held-out (test) predictions:
  1. Average predictions within equal-rank supplied buckets per speaker.
  2. Compare distinct buckets within each speaker (0.5 credit for exact score ties).
  3. Weight each speaker equally (31 multi-bucket dementia speakers).
  4. 5,000-draw speaker bootstrap 95% CIs on concordance and endpoint hit rate.
  5. 10,000-draw within-speaker bucket-ordering permutation test (keeping a
     speaker's permutation synchronized across all 5 seeds).
  6. Report train and held-out test splits separately, with prog_trained clearly
     flagged so untrained progression heads are never misreported as trained
     temporal models.
  7. Direct paired 31-speaker bootstrap comparison between V3 (seg_joint,
     seg_mean_joint, seg_joint_deconf) and V2 (V_joint).

Outputs (data/results/v3/):
  - temporal_person_records_v3.csv
  - temporal_summary_v3.csv
  - temporal_permutation_v3.csv
  - temporal_v2_vs_v3_comparison.csv
  - v3_joint_normalized_scores.csv
  - speaker_ensemble_summary_v3.csv
  - speaker_ensemble_contrasts_v3.csv
"""
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score


def temporal_records(pred: pd.DataFrame, order: pd.DataFrame) -> pd.DataFrame:
    rows = []
    merged = pred.merge(order[["file", "speaker", "rank"]], on=["file", "speaker"])
    for (exp, seed, fold, speaker), g in merged.groupby(["experiment", "seed", "fold", "speaker"]):
        b = g.groupby("rank").prog_score.mean().sort_index().to_numpy()
        if len(b) < 2:
            continue
        pairs = [float(b[j] > b[i]) + 0.5 * float(b[j] == b[i]) for i in range(len(b)) for j in range(i + 1, len(b))]
        strict_wins = [float(b[j] > b[i]) for i in range(len(b)) for j in range(i + 1, len(b))]
        ties = [float(b[j] == b[i]) for i in range(len(b)) for j in range(i + 1, len(b))]
        rows.append(dict(
            experiment=exp,
            prog_trained=bool(g.prog_trained.iloc[0]),
            seed=int(seed),
            fold=int(fold),
            speaker=speaker,
            n_buckets=int(len(b)),
            n_pairs=int(len(pairs)),
            n_ties=int(sum(ties)),
            concordance=float(np.mean(pairs)),
            concordance_ties_fail=float(np.mean(strict_wins)),
            endpoint_hit=float(b[-1] > b[0]) + 0.5 * float(b[-1] == b[0]),
        ))
    return pd.DataFrame(rows)


def boot_ci(x, rng: np.random.Generator, n_boot: int = 5000):
    arr = np.asarray(x, float)
    draws = arr[rng.integers(0, len(arr), (n_boot, len(arr)))].mean(1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(lo), float(hi)


def auc_draws(y: np.ndarray, s: np.ndarray, i1: np.ndarray, i0: np.ndarray) -> np.ndarray:
    pos = np.asarray(s)[np.flatnonzero(y == 1)][i1]
    neg = np.asarray(s)[np.flatnonzero(y == 0)][i0]
    out = []
    for k in range(0, len(i1), 200):
        dif = pos[k:k + 200, :, None] - neg[k:k + 200, None, :]
        out.extend(((dif > 0) + 0.5 * (dif == 0)).mean((1, 2)))
    return np.asarray(out, float)


def run_permutation_test(oof_exp: pd.DataFrame, order: pd.DataFrame, rng: np.random.Generator, n_perm: int = 10000) -> dict:
    sub = oof_exp.merge(order[["file", "speaker", "rank"]], on=["file", "speaker"])
    bucket = sub.groupby(["speaker", "seed", "rank"]).prog_score.mean().reset_index()
    null = np.zeros(n_perm, float)
    observed = []
    for _, g in bucket.groupby("speaker"):
        mat = g.pivot(index="seed", columns="rank", values="prog_score").sort_index(axis=1).to_numpy()
        if mat.shape[1] < 2:
            continue

        def conc(m):
            return np.mean([
                np.mean((m[:, j] > m[:, i]) + 0.5 * (m[:, j] == m[:, i]))
                for i in range(m.shape[1]) for j in range(i + 1, m.shape[1])
            ])

        observed.append(conc(mat))
        perms = list(itertools.permutations(range(mat.shape[1])))
        values = np.array([conc(mat[:, perm]) for perm in perms], float)
        null += values[rng.integers(0, len(values), n_perm)]

    null /= len(observed)
    obs = float(np.mean(observed))
    return dict(
        n_speakers=int(len(observed)),
        concordance=obs,
        null_mean=float(null.mean()),
        null_q95=float(np.quantile(null, 0.95)),
        one_sided_p=float((1 + (null >= obs - 1e-12).sum()) / (n_perm + 1)),
        two_sided_p=float((1 + (np.abs(null - 0.5) >= abs(obs - 0.5) - 1e-12).sum()) / (n_perm + 1)),
    )


def main():
    out_v3 = ROOT / "data/results/v3"
    scores_dir = out_v3 / "per_model_scores"
    order = (
        pd.read_csv(ROOT / "data/processed/recording_order.csv")
        .rename(columns={"recording": "file"})
        .dropna(subset=["rank"])
    )

    score_files = sorted(scores_dir.glob("*.csv"))
    assert score_files, "Run scripts/25_train_v3_enhanced.py first."
    all_scores = pd.concat([pd.read_csv(f) for f in score_files], ignore_index=True)

    # Verify 100% same-model score provenance
    assert all_scores.scored_by_model.eq(all_scores.model_id).all(), "Cross-model proxy scores detected!"

    # 1. Train-CDF percentile normalisation for joint models
    norm_parts = []
    for exp_name in ["seg_joint", "seg_mean_joint", "seg_joint_deconf", "seg_mean_joint_deconf"]:
        sub = all_scores[all_scores.experiment == exp_name]
        for _, g in sub.groupby("model_id"):
            tr = np.sort(g[g.split == "train"].prog_score.to_numpy())
            g = g.copy()
            left = np.searchsorted(tr, g.prog_score, side="left")
            right = np.searchsorted(tr, g.prog_score, side="right")
            g["percentile"] = (left + 0.5 * (right - left)) / len(tr)
            norm_parts.append(g)
    norm_df = pd.concat(norm_parts, ignore_index=True)
    norm_df.to_csv(out_v3 / "v3_joint_normalized_scores.csv", index=False)

    # 2. V2-protocol temporal evaluation on train and held-out test separately
    temporal_parts = []
    for mode in ["train", "test"]:
        rec = temporal_records(all_scores[all_scores.split == mode], order)
        rec["split"] = mode
        temporal_parts.append(rec)
    per_df = pd.concat(temporal_parts, ignore_index=True)
    per_df.to_csv(out_v3 / "temporal_person_records_v3.csv", index=False)

    rng = np.random.default_rng(20261120)
    ts_rows = []
    for (exp, mode), g in per_df.groupby(["experiment", "split"], sort=False):
        by_spk = g.groupby("speaker")[["concordance", "concordance_ties_fail", "endpoint_hit"]].mean()
        lo, hi = boot_ci(by_spk.concordance, rng)
        elo, ehi = boot_ci(by_spk.endpoint_hit, rng)
        prog_tr = bool(g.prog_trained.iloc[0])
        note = (
            "Trained pairwise ranking objective (lambda=0.5)"
            if prog_tr
            else (
                "Cross-sectional group logit reference (no ranking loss)"
                if exp.startswith("B_")
                else "UNTRAINED random progression head (lambda=0.0; not a temporal model)"
            )
        )
        ts_rows.append(dict(
            experiment=exp,
            split=mode,
            prog_trained=prog_tr,
            n_speakers=int(len(by_spk)),
            evaluations=int(len(g)),
            total_ties=int(g.n_ties.sum()),
            concordance=float(by_spk.concordance.mean()),
            ci_low=lo,
            ci_high=hi,
            concordance_ties_fail=float(by_spk.concordance_ties_fail.mean()),
            endpoint_hit=float(by_spk.endpoint_hit.mean()),
            endpoint_low=elo,
            endpoint_high=ehi,
            head_status=note,
        ))
    ts_df = pd.DataFrame(ts_rows)
    ts_df.to_csv(out_v3 / "temporal_summary_v3.csv", index=False)

    # 3. Within-person permutation tests on held-out test scores
    perm_targets = [
        "seg_joint", "seg_mean_joint", "seg_joint_deconf", "seg_mean_joint_deconf",
        "B_lr_wavlm", "B_lr_wavlm_deconf",
    ]
    oof = all_scores[all_scores.split == "test"]
    perm_rows = []
    for exp in perm_targets:
        rng_p = np.random.default_rng(20261120)
        sub = oof[oof.experiment == exp]
        res = run_permutation_test(sub, order, rng_p)
        res["experiment"] = exp
        res["prog_trained"] = bool(sub.prog_trained.iloc[0])
        perm_rows.append(res)
    perm_df = pd.DataFrame(perm_rows)
    perm_df.to_csv(out_v3 / "temporal_permutation_v3.csv", index=False)

    # 4. Direct paired 31-speaker comparison against V2 V_joint
    v2_per_path = ROOT / "data/results/v2/temporal_person_records.csv"
    v2_perm_path = ROOT / "data/results/v2/temporal_permutation.csv"
    comp_rows = []
    if v2_per_path.exists():
        v2_per = pd.read_csv(v2_per_path)
        v2_test_joint = (
            v2_per[(v2_per.experiment == "V_joint") & (v2_per.split == "test")]
            .groupby("speaker")[["concordance", "endpoint_hit"]]
            .mean()
        )
        v2_perm = pd.read_csv(v2_perm_path).iloc[0]
        rng_c = np.random.default_rng(20261120)
        lo2, hi2 = boot_ci(v2_test_joint.concordance, rng_c)
        comp_rows.append(dict(
            version="V2",
            model="V_joint (recording-level WavLM+BERT+37 handcrafted)",
            prog_trained=True,
            n_speakers=int(len(v2_test_joint)),
            v2_protocol_concordance=float(v2_test_joint.concordance.mean()),
            ci_low=lo2,
            ci_high=hi2,
            endpoint_hit=float(v2_test_joint.endpoint_hit.mean()),
            perm_one_sided_p=float(v2_perm.one_sided_p),
            legacy_v3_pair_pooled_conc=np.nan,
            diff_vs_v2_joint=0.0,
            diff_ci_low=0.0,
            diff_ci_high=0.0,
            speaker_wins_vs_v2=0,
            speaker_ties_vs_v2=int(len(v2_test_joint)),
            speaker_losses_vs_v2=0,
        ))

        fold_metrics = pd.read_csv(out_v3 / "fold_metrics_v3.csv")
        for exp, label in [
            ("seg_joint", "V3 seg_joint (window attention, WavLM+BERT, lambda=0.5)"),
            ("seg_mean_joint", "V3 seg_mean_joint (window mean pool, WavLM+BERT, lambda=0.5)"),
            ("seg_joint_deconf", "V3 seg_joint_deconf (quality-residualised attention, lambda=0.5)"),
            ("seg_mean_joint_deconf", "V3 seg_mean_joint_deconf (quality-residualised mean pool, lambda=0.5)"),
            ("B_lr_wavlm", "V3 B_lr_wavlm group logit (cross-sectional probe, lambda=0.0)"),
        ]:
            v3_spk = (
                per_df[(per_df.experiment == exp) & (per_df.split == "test")]
                .groupby("speaker")[["concordance", "endpoint_hit"]]
                .mean()
                .reindex(v2_test_joint.index)
            )
            assert not v3_spk.isna().any().any(), f"Speaker mismatch for {exp}"
            diff_spk = (v3_spk.concordance - v2_test_joint.concordance).to_numpy()
            d_lo, d_hi = boot_ci(diff_spk, rng_c)
            c_lo, c_hi = boot_ci(v3_spk.concordance, rng_c)
            p_row = perm_df[perm_df.experiment == exp].iloc[0]
            fm_sub = fold_metrics[fold_metrics.model == exp]
            comp_rows.append(dict(
                version="V3",
                model=label,
                prog_trained=bool(p_row.prog_trained),
                n_speakers=int(len(v3_spk)),
                v2_protocol_concordance=float(v3_spk.concordance.mean()),
                ci_low=c_lo,
                ci_high=c_hi,
                endpoint_hit=float(v3_spk.endpoint_hit.mean()),
                perm_one_sided_p=float(p_row.one_sided_p),
                legacy_v3_pair_pooled_conc=float(fm_sub.legacy_pair_conc_raw_head.mean()),
                diff_vs_v2_joint=float(diff_spk.mean()),
                diff_ci_low=d_lo,
                diff_ci_high=d_hi,
                speaker_wins_vs_v2=int((diff_spk > 1e-12).sum()),
                speaker_ties_vs_v2=int((np.abs(diff_spk) <= 1e-12).sum()),
                speaker_losses_vs_v2=int((diff_spk < -1e-12).sum()),
            ))
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(out_v3 / "temporal_v2_vs_v3_comparison.csv", index=False)

    # 5. Conditional OOF 5-seed speaker-ensemble bootstrap & paired contrasts
    ensembles = {}
    for exp, g in oof.groupby("experiment", sort=False):
        ensembles[exp] = (
            g.groupby(["speaker", "file"])
            .agg(label=("label", "first"), prob=("group_prob", "mean"))
            .groupby("speaker")
            .agg(label=("label", "first"), prob=("prob", "mean"))
        )
    speakers = sorted(ensembles["B_lr_wavlm"].index)
    y_sp = ensembles["B_lr_wavlm"].loc[speakers].label.to_numpy(int)
    rng_e = np.random.default_rng(20261120)
    i1 = rng_e.integers(0, int((y_sp == 1).sum()), (5000, int((y_sp == 1).sum())))
    i0 = rng_e.integers(0, int((y_sp == 0).sum()), (5000, int((y_sp == 0).sum())))
    ens_rows = []
    draws = {}
    for name, g in ensembles.items():
        s = g.loc[speakers].prob.to_numpy(float)
        dr = auc_draws(y_sp, s, i1, i0)
        draws[name] = dr
        lo, hi = np.quantile(dr, [0.025, 0.975])
        ens_rows.append(dict(
            model=name,
            n_speakers=len(speakers),
            ensemble_speaker_auc=float(roc_auc_score(y_sp, s)),
            ci_low=float(lo),
            ci_high=float(hi),
            ensemble_speaker_bac=float(balanced_accuracy_score(y_sp, s > 0.5)),
            brier=float(brier_score_loss(y_sp, s)),
        ))
    ens_df = pd.DataFrame(ens_rows)
    ens_df.to_csv(out_v3 / "speaker_ensemble_summary_v3.csv", index=False)

    ens_pairs = [
        ("B_lr_wavlm", "B_quality_rf"),
        ("B_lr_wavlm_deconf", "B_lr_wavlm"),
        ("B_lr_wavlm", "seg_fused"),
        ("B_lr_wavlm", "seg_mean_fused"),
        ("seg_audio", "seg_mean_audio"),
        ("seg_fused", "seg_mean_fused"),
        ("seg_joint", "seg_mean_joint"),
        ("seg_fused", "seg_audio"),
        ("seg_mean_fused", "seg_mean_audio"),
        ("seg_joint", "seg_fused"),
        ("seg_fused_deconf", "seg_fused"),
    ]
    ec_rows = []
    auc_lookup = {r["model"]: r["ensemble_speaker_auc"] for r in ens_rows}
    for left, right in ens_pairs:
        d_dr = draws[left] - draws[right]
        ec_rows.append(dict(
            left=left,
            right=right,
            auc_diff=float(auc_lookup[left] - auc_lookup[right]),
            ci_low=float(np.quantile(d_dr, 0.025)),
            ci_high=float(np.quantile(d_dr, 0.975)),
            prob_left_gt_right=float((d_dr > 0).mean()),
        ))
    pd.DataFrame(ec_rows).to_csv(out_v3 / "speaker_ensemble_contrasts_v3.csv", index=False)

    print("\n=== V2-Protocol Longitudinal Evaluation (Held-out Test Split, 31 Speakers) ===")
    test_ts = ts_df[ts_df.split == "test"][["experiment", "prog_trained", "concordance", "ci_low", "ci_high", "endpoint_hit", "total_ties"]]
    print(test_ts.round(4).to_string(index=False))
    print("\n=== Within-Person Bucket Permutation Tests ===")
    print(perm_df[["experiment", "prog_trained", "concordance", "one_sided_p", "two_sided_p"]].round(4).to_string(index=False))
    if not comp_df.empty:
        print("\n=== Direct V2 vs V3 Longitudinal Comparison ===")
        print(comp_df[["version", "model", "v2_protocol_concordance", "ci_low", "ci_high", "legacy_v3_pair_pooled_conc", "diff_vs_v2_joint", "diff_ci_low", "diff_ci_high"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
