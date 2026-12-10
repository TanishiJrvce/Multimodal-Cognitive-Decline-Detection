"""Comprehensive regression and verification tests for the V3 segment pipeline."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from mcd.protocol import load_candidates

ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_segnet_attention_and_mean_pooling_window_permutation_invariance():
    v3 = load_script("v3_seg", "scripts/22_train_segments_v3.py")
    torch.manual_seed(123)
    A = torch.randn(2, 8, 13, 768)
    T = torch.randn(2, 8, 768)
    tm = torch.tensor([[1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
                       [1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0]])
    sm = torch.tensor([[True, True, True, True, True, False, False, False],
                       [True, True, True, True, True, True, False, False]])
    # Corrupt padded positions to prove padding is strictly ignored
    A_pad_corrupt = A.clone()
    A_pad_corrupt[0, 5:] = 1e4
    A_pad_corrupt[1, 6:] = -1e4

    for pool in ["attn", "mean"]:
        net = v3.SegNet(True, True, pool=pool).eval()
        with torch.no_grad():
            lg1, ps1, w1 = net(A, T, tm, sm, return_attn=True)
            lg2, ps2, w2 = net(A_pad_corrupt, T, tm, sm, return_attn=True)
        assert torch.allclose(lg1, lg2, atol=1e-6)
        assert torch.allclose(ps1, ps2, atol=1e-6)
        assert float(w1[0, 5:].sum()) == 0.0 and float(w1[1, 6:].sum()) == 0.0

        # Permute valid windows of sample 0
        perm = torch.tensor([3, 0, 4, 1, 2])
        Ap, Tp, tmp = A.clone(), T.clone(), tm.clone()
        Ap[0, :5] = A[0, perm]
        Tp[0, :5] = T[0, perm]
        tmp[0, :5] = tm[0, perm]
        with torch.no_grad():
            lg_p, ps_p = net(Ap, Tp, tmp, sm)
        assert abs(float(lg1[0]) - float(lg_p[0])) < 1e-5
        assert abs(float(ps1[0]) - float(ps_p[0])) < 1e-5


def test_segnet_text_mask_zeroes_low_word_windows_strictly():
    v3 = load_script("v3_seg_tm", "scripts/22_train_segments_v3.py")
    torch.manual_seed(7)
    net = v3.SegNet(True, True, pool="attn").eval()
    A = torch.randn(1, 4, 13, 768)
    T1 = torch.randn(1, 4, 768)
    T2 = T1.clone()
    T2[0, 1] = 9999.0  # Window 1 has tmask == 0 (<3 words)
    tm = torch.tensor([[1.0, 0.0, 1.0, 1.0]])
    sm = torch.tensor([[True, True, True, True]])
    with torch.no_grad():
        out1 = net(A, T1, tm, sm, return_attn=True)
        out2 = net(A, T2, tm, sm, return_attn=True)
    for x, y in zip(out1, out2):
        assert torch.allclose(x, y, atol=1e-7)


def test_v3_deconfound_uses_train_windows_only():
    v3 = load_script("v3_seg_dc", "scripts/22_train_segments_v3.py")
    rng = np.random.default_rng(19)
    N, K = 20, v3.KMAX
    A = rng.normal(size=(N, K, 13, 16)).astype(np.float16)
    T = rng.normal(size=(N, K, 16)).astype(np.float16)
    Q = rng.normal(size=(N, 5)).astype(np.float64)
    sm = np.zeros((N, K), dtype=bool)
    sm[:, :4] = True
    tm = np.ones((N, K), dtype=np.float32)
    train_idx = np.arange(14)

    A_dc1, T_dc1 = v3.deconfound(A, T, Q, sm, tm, train_idx)
    A2, T2, Q2 = A.copy(), T.copy(), Q.copy()
    A2[14:] = 1000.0
    T2[14:] = -1000.0
    Q2[14:] = 500.0
    A_dc2, T_dc2 = v3.deconfound(A2, T2, Q2, sm, tm, train_idx)

    assert np.array_equal(A_dc1[:14], A_dc2[:14])
    assert np.array_equal(T_dc1[:14], T_dc2[:14])


def test_v3_all_275_transcripts_pin_small_en():
    d, _ = load_candidates(ROOT)
    tr_dir = ROOT / "data/processed/seg/transcripts"
    files = list(tr_dir.glob("*.json"))
    assert len(files) == 275
    assert {f.stem for f in files} == set(d.file)
    for f in files:
        meta = json.loads(f.read_text(encoding="utf-8"))
        assert meta.get("model") == "small.en", f"{f.name} model={meta.get('model')}"
        assert isinstance(meta.get("words"), list)


def test_v2_consistent_temporal_protocol_handles_ties_and_speaker_balance():
    ev = load_script("v3_long", "scripts/26_evaluate_v3_longitudinal.py")
    # Speaker A has 3 recordings in 2 buckets (rank 1 has 2 clips averaged to 0.5; rank 2 has 0.5 -> tie -> 0.5)
    # Speaker B has 2 buckets (rank 1 = 0.2, rank 3 = 0.8 -> win -> 1.0)
    # Equal speaker weighting => (0.5 + 1.0) / 2 = 0.75
    pred = pd.DataFrame([
        dict(experiment="M", prog_trained=True, seed=0, fold=0, file="a1", speaker="A", prog_score=0.4),
        dict(experiment="M", prog_trained=True, seed=0, fold=0, file="a2", speaker="A", prog_score=0.6),
        dict(experiment="M", prog_trained=True, seed=0, fold=0, file="a3", speaker="A", prog_score=0.5),
        dict(experiment="M", prog_trained=True, seed=0, fold=0, file="b1", speaker="B", prog_score=0.2),
        dict(experiment="M", prog_trained=True, seed=0, fold=0, file="b2", speaker="B", prog_score=0.8),
    ])
    order = pd.DataFrame([
        dict(file="a1", speaker="A", rank=1),
        dict(file="a2", speaker="A", rank=1),
        dict(file="a3", speaker="A", rank=2),
        dict(file="b1", speaker="B", rank=1),
        dict(file="b2", speaker="B", rank=3),
    ])
    rec = ev.temporal_records(pred, order)
    assert len(rec) == 2
    by_spk = rec.set_index("speaker")
    assert abs(by_spk.loc["A", "concordance"] - 0.5) < 1e-12
    assert abs(by_spk.loc["A", "concordance_ties_fail"] - 0.0) < 1e-12
    assert abs(by_spk.loc["B", "concordance"] - 1.0) < 1e-12
    assert abs(by_spk["concordance"].mean() - 0.75) < 1e-12


def test_v3_saved_predictions_speaker_disjoint_and_reproduce_metrics():
    r3 = ROOT / "data/results/v3"
    oof_p = r3 / "oof_predictions_v3.csv"
    mem_p = r3 / "fold_membership_v3.csv"
    met_p = r3 / "fold_metrics_v3.csv"
    if not (oof_p.exists() and mem_p.exists() and met_p.exists()):
        pytest.skip("Enhanced V3 predictions not generated yet")

    mem = pd.read_csv(mem_p)
    for (seed, fold), g in mem.groupby(["seed", "fold"]):
        s_itr = set(g[g.partition_role == "inner_train"].speaker)
        s_iva = set(g[g.partition_role == "inner_val"].speaker)
        s_ote = set(g[g.partition_role == "outer_test"].speaker)
        assert not (s_itr & s_iva)
        assert not ((s_itr | s_iva) & s_ote)

    oof = pd.read_csv(oof_p)
    met = pd.read_csv(met_p).set_index(["model", "seed", "fold"])
    for exp, g_exp in oof.groupby("experiment"):
        assert len(g_exp) == 5 * 275
        for (seed, fold), g in g_exp.groupby(["seed", "fold"]):
            auc = roc_auc_score(g.label, g.group_prob)
            bac = balanced_accuracy_score(g.label, g.group_prob > 0.5)
            saved = met.loc[(exp, seed, fold)]
            assert abs(auc - saved.auc) < 1e-10
            assert abs(bac - saved.bac) < 1e-10


def test_v3_same_model_scores_no_cross_fold_proxy():
    scores_dir = ROOT / "data/results/v3/per_model_scores"
    if not scores_dir.exists() or not list(scores_dir.glob("*.csv")):
        pytest.skip("per_model_scores not generated yet")
    for p in scores_dir.glob("*.csv"):
        df = pd.read_csv(p)
        assert df.scored_by_model.eq(df.model_id).all()
        assert len(df) == 25 * 275


def test_privacy_no_named_speakers_in_dashboard_demo_clips_or_trajectory_figures():
    d, _ = load_candidates(ROOT)
    real_speakers = {str(s).strip() for s in d.speaker.unique() if len(str(s).strip()) >= 5}

    # 1. demo/clips.csv must not have speaker/file columns or real speaker names
    clips = pd.read_csv(ROOT / "demo/clips.csv")
    assert "speaker" not in clips.columns and "file" not in clips.columns
    assert "file_sha256" in clips.columns
    clips_txt = (ROOT / "demo/clips.csv").read_text(encoding="utf-8")

    # 2. dashboard/index.html must not embed real speaker names
    dash_txt = (ROOT / "dashboard/index.html").read_text(encoding="utf-8")

    for spk in real_speakers:
        assert spk not in clips_txt, f"Real speaker {spk!r} leaked in demo/clips.csv"
        assert spk not in dash_txt, f"Real speaker {spk!r} leaked in dashboard/index.html"

    # 3. figures/trajectory_*.png must use pseudonyms, not real speaker names
    for fig_p in (ROOT / "figures").glob("trajectory_*.png"):
        for spk in real_speakers:
            assert spk.lower() not in fig_p.name.lower(), f"Named trajectory figure found: {fig_p.name}"
