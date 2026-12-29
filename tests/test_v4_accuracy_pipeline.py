"""Verification and anti-leakage regression tests for the V4 block-spherical multi-encoder pipeline."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import accuracy_score, roc_auc_score

from mcd.protocol import load_candidates

ROOT = Path(__file__).resolve().parents[1]


def load_v4_module():
    spec = importlib.util.spec_from_file_location("v4_eval", ROOT / "scripts/32_train_evaluate_v4.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_v4_train_test_strict_isolation_linear_and_block_spherical():
    """Corrupting held-out test rows by +-1e6 must have ZERO effect on training or uncorrupted test rows."""
    v4 = load_v4_module()
    rng = np.random.default_rng(42)
    N = 60
    X = rng.normal(size=(N, 40)).astype(np.float32)
    B1 = rng.normal(size=(N, 32)).astype(np.float32)
    B2 = rng.normal(size=(N, 16)).astype(np.float32)
    Q = rng.normal(size=(N, 7)).astype(np.float64)
    cats = np.column_stack([
        rng.choice(["m", "f"], size=N),
        rng.choice(["a", "b", "c"], size=N),
    ])
    y = rng.integers(0, 2, size=N)
    w = rng.uniform(0.3, 1.0, size=N)
    otr = np.arange(0, 44)
    ote = np.arange(44, 60)

    C_tr1, C_te1 = v4.build_nuisance_fold(Q, cats, otr, ote, "qual_demog")
    ps1, pr1 = v4.fit_predict_single_head(X, "pca_lr", 0.08, 10, C_tr1, C_te1, y[otr], w[otr], otr, ote)
    bs1, br1 = v4.fit_predict_block_spherical_head([(B1, 0.6), (B2, 0.4)], 30.0, C_tr1, C_te1, y[otr], w[otr], otr, ote)

    # Corrupt ONLY held-out test rows [52:60]; rows [44:52] must receive identical predictions!
    X_c, B1_c, B2_c, Q_c, cats_c = X.copy(), B1.copy(), B2.copy(), Q.copy(), cats.copy()
    X_c[52:] = 1e6
    B1_c[52:] = -1e6
    B2_c[52:] = 1e6
    Q_c[52:] = -1e6
    cats_c[52:] = "unseen_corrupt_category"

    C_tr2, C_te2 = v4.build_nuisance_fold(Q_c, cats_c, otr, ote, "qual_demog")
    ps2, pr2 = v4.fit_predict_single_head(X_c, "pca_lr", 0.08, 10, C_tr2, C_te2, y[otr], w[otr], otr, ote)
    bs2, br2 = v4.fit_predict_block_spherical_head([(B1_c, 0.6), (B2_c, 0.4)], 30.0, C_tr2, C_te2, y[otr], w[otr], otr, ote)

    assert np.allclose(C_tr1, C_tr2, atol=0.0)
    assert np.allclose(ps1[:8], ps2[:8], atol=1e-12)
    assert np.allclose(pr1[:8], pr2[:8], atol=1e-12)
    assert np.allclose(bs1[:8], bs2[:8], atol=1e-12)
    assert np.allclose(br1[:8], br2[:8], atol=1e-12)


def test_v4_saved_results_speaker_disjoint_and_reproducible():
    res_dir = ROOT / "data/results/v4"
    for fn in ["fold_metrics_v4.csv", "summary_metrics_v4.csv", "year_bucket_accuracy_v4.csv", "oof_predictions_v4.csv", "provenance_v4.json"]:
        assert (res_dir / fn).exists(), f"Missing expected V4 output {fn}"

    d, _ = load_candidates(ROOT)
    oof = pd.read_csv(res_dir / "oof_predictions_v4.csv")
    summ = pd.read_csv(res_dir / "summary_metrics_v4.csv")
    bkt = pd.read_csv(res_dir / "year_bucket_accuracy_v4.csv")
    prov = json.loads((res_dir / "provenance_v4.json").read_text(encoding="utf-8"))

    # 1. Verify forbidden target/longevity metadata never appear in nuisance inputs
    for mode_cols in prov["nuisance_modes"].values():
        assert not (set(mode_cols) & {"first symptoms", "dementia type", "suffix", "birth_year", "death"})

    # 2. Verify every single outer fold in OOF predictions is 100% speaker-disjoint from training
    for mcheck in ["WV3_MultiLayerSph", "ENS_BlockSph_V4", "ENS_4Foundation"]:
        sub_m = oof[(oof["mode"] == "qual_demog") & (oof["model"] == mcheck)]
        assert len(sub_m) == 5 * len(d)
        for seed in range(5):
            sub_s = sub_m[sub_m.seed == seed]
            assert set(sub_s.file) == set(d.file)
            fold_speakers = [set(g.speaker) for _, g in sub_s.groupby("fold")]
            assert len(fold_speakers) == 5
            for i in range(5):
                for j in range(i + 1, 5):
                    assert fold_speakers[i].isdisjoint(fold_speakers[j])

    # 3. Recompute OOF speaker & recording metrics directly from oof_predictions_v4.csv
    for mode in ["audio_only", "qual_demog"]:
        for mcheck, use_l in [("WV3_MultiLayerSph", True), ("ENS_BlockSph_V4", True), ("ENS_4Foundation", False)]:
            sub = oof[(oof["mode"] == mode) & (oof["model"] == mcheck)].copy()
            sub["score_spk"] = logit(np.clip(sub["prob_spk_prior"].to_numpy(), 1e-5, 1.0 - 1e-5)) if use_l else sub["prob_spk_prior"]
            rec_agg = sub.groupby("file", as_index=False).agg(
                speaker=("speaker", "first"),
                label=("label", "first"),
                ss=("score_spk", "mean"),
                pr=("prob_rec_prior", "mean"),
            )
            spk_agg = rec_agg.groupby("speaker", as_index=False).agg(
                label=("label", "first"),
                ss=("ss", "mean"),
            )
            srow = summ[(summ["mode"] == mode) & (summ["model"] == mcheck)].iloc[0]
            th = 0.0 if use_l else 0.5
            assert abs(accuracy_score(rec_agg.label, rec_agg.pr >= 0.5) - srow.oof_rec_acc) < 1e-12
            assert abs(accuracy_score(spk_agg.label, spk_agg.ss >= th) - srow.oof_spk_acc) < 1e-12
            assert abs(roc_auc_score(spk_agg.label, spk_agg.ss) - srow.oof_spk_auc) < 1e-12

    # 4. Verify flagship accuracy benchmarks (>= 80% pure-audio speaker accuracy, >= 83.5% qual_demog speaker accuracy)
    wv3_aud = summ[(summ["mode"] == "audio_only") & (summ["model"] == "WV3_MultiLayerSph")].iloc[0]
    wv3_qd = summ[(summ["mode"] == "qual_demog") & (summ["model"] == "WV3_MultiLayerSph")].iloc[0]
    assert wv3_aud.oof_spk_acc >= 0.800
    assert wv3_qd.oof_spk_acc >= 0.835
    assert wv3_qd.oof_spk_auc >= 0.860

    expected_buckets = {
        "post_onset_0y",
        "pre_onset_0_5y",
        "combined_le_5y",
        "pre_onset_5_10y",
        "pre_onset_10_15y",
        "full_cohort_all",
    }
    assert set(bkt["bucket_code"]) == expected_buckets
