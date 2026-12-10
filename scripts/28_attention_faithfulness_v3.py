"""Explanation faithfulness via window/span removal & blinded phenomenon audit (Priority 4).

Tests whether SegNet attention weights faithfully identify windows that drive
the model's held-out predictions:
  1. Window-permutation invariance check on held-out outer-test recordings.
  2. Discrete window removal on held-out outer-test recordings (K >= 4):
       - Remove top-1 vs random-1 (50 draws) vs bottom-1 attention window.
       - Remove top-20% vs random-20% (50 draws) vs bottom-20% attention windows.
  3. Contiguous time-region removal on held-out outer-test recordings (K >= 6):
       - Because 10 s windows with 5 s hop overlap by 50%, removing one window
         leaves its speech in w-1 and w+1. We mask a 3-window contiguous span
         {w*-1, w*, w*+1} (20 s span) centred on the highest-attention interior
         window vs lowest-attention 3-window span vs random 3-window spans.
  4. Blinded observable-phenomenon audit on held-out windows (60-window blinded
     sample + full cohort top- vs bottom-attention acoustic/transcript profile):
     measures pauses, speech activity, filler/repetition counts, interviewer-turn
     cues (pitch register shift >3.5 semitones from recording median, question
     marks, 2nd-person pronouns), and spectral flatness/noise — distinct from
     clinical diagnoses.

Outputs (data/results/v3/):
  - attention_faithfulness_records_v3.csv
  - attention_faithfulness_summary_v3.csv
  - blinded_window_phenomena_sample_v3.csv
  - window_phenomena_summary_v3.csv
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from mcd.protocol import load_candidates, outer_splits

spec = importlib.util.spec_from_file_location("v3", ROOT / "scripts/22_train_segments_v3.py")
v3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v3)

FILLERS = {"um", "uh", "er", "ah", "hmm", "uhm", "erm", "mm"}
SECOND_PERSON = {"you", "your", "yours", "yourself"}


def boot_ci(x, rng: np.random.Generator, n_boot: int = 5000):
    arr = np.asarray(x, float)
    draws = arr[rng.integers(0, len(arr), (n_boot, len(arr)))].mean(1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(lo), float(hi)


def estimate_f0_autocorr(seg: np.ndarray, sr: int = 16000) -> tuple[float, float]:
    """Fast autocorrelation pitch tracker on voiced 40 ms frames (75-350 Hz)."""
    frame_len = int(0.040 * sr)
    hop_len = int(0.020 * sr)
    if len(seg) < frame_len:
        return np.nan, 0.0
    min_lag = int(sr / 350.0)
    max_lag = int(sr / 75.0)
    rms_all = np.sqrt(np.mean(seg ** 2) + 1e-12)
    f0s = []
    n_frames = 0
    for start in range(0, len(seg) - frame_len + 1, hop_len):
        n_frames += 1
        fr = seg[start:start + frame_len]
        fr = fr - fr.mean()
        e = np.sqrt(np.mean(fr ** 2) + 1e-12)
        if e < 0.25 * rms_all or e < 1e-4:
            continue
        ac = np.correlate(fr, fr, mode="full")[frame_len - 1:]
        ac = ac / (ac[0] + 1e-12)
        search = ac[min_lag:min(max_lag, len(ac))]
        if len(search) == 0:
            continue
        pk_idx = int(np.argmax(search)) + min_lag
        if ac[pk_idx] >= 0.35:
            f0s.append(sr / float(pk_idx))
    voicing_frac = len(f0s) / max(1, n_frames)
    return (float(np.median(f0s)) if len(f0s) >= 3 else np.nan), float(voicing_frac)


def measure_window_phenomena(wav: np.ndarray, sr: int, start_s: float, end_s: float, words_all: list, rec_f0_med: float) -> dict:
    seg = wav[int(start_s * sr):int(end_s * sr)]
    dur = max(1e-3, len(seg) / float(sr))
    rms = float(np.sqrt(np.mean(seg ** 2) + 1e-12))
    rms_db = float(20.0 * np.log10(max(rms, 1e-8)))

    # 25 ms frame silence ratio (frames > 25 dB below window 95th-percentile frame RMS)
    fl = int(0.025 * sr)
    if len(seg) >= fl:
        frames = seg[:len(seg) // fl * fl].reshape(-1, fl)
        frms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
        ref = max(float(np.quantile(frms, 0.95)), 1e-6)
        silence_share = float(np.mean(20.0 * np.log10(frms / ref) < -25.0))
        # Spectral flatness mean
        spec_mag = np.abs(np.fft.rfft(frames * np.hanning(fl)[None, :], axis=1)) + 1e-10
        gmean = np.exp(np.mean(np.log(spec_mag), axis=1))
        amean = np.mean(spec_mag, axis=1)
        flatness = float(np.mean(gmean / amean))
    else:
        silence_share = np.nan
        flatness = np.nan

    f0_med, voicing_frac = estimate_f0_autocorr(seg, sr)
    if np.isfinite(f0_med) and np.isfinite(rec_f0_med) and rec_f0_med > 0:
        f0_semitone_shift = float(abs(12.0 * np.log2(f0_med / rec_f0_med)))
    else:
        f0_semitone_shift = np.nan

    # Words inside [start_s, end_s)
    ws = [w for w in words_all if start_s <= 0.5 * (w["s"] + w["e"]) < end_s]
    raw_tokens = [w["w"] for w in ws]
    clean_tokens = [re.sub(r"[^a-z']", "", t.lower()) for t in raw_tokens]
    clean_tokens = [t for t in clean_tokens if t]

    gaps = []
    for a, b in zip(ws[:-1], ws[1:]):
        gaps.append(max(0.0, float(b["s"]) - float(a["e"])))
    long_pauses = sum(g > 0.40 for g in gaps)
    max_gap = max(gaps) if gaps else dur

    n_fillers = sum(t in FILLERS for t in clean_tokens)
    n_imm_rep = sum(a == b for a, b in zip(clean_tokens[:-1], clean_tokens[1:]))
    n_qmark = sum("?" in t for t in raw_tokens)
    n_you = sum(t in SECOND_PERSON for t in clean_tokens)

    return dict(
        dur_s=round(dur, 3),
        rms_dbfs=round(rms_db, 3),
        silence_frame_share=round(silence_share, 4) if np.isfinite(silence_share) else np.nan,
        spectral_flatness=round(flatness, 4) if np.isfinite(flatness) else np.nan,
        voicing_fraction=round(voicing_frac, 4),
        f0_hz=round(f0_med, 2) if np.isfinite(f0_med) else np.nan,
        f0_shift_semitones=round(f0_semitone_shift, 3) if np.isfinite(f0_semitone_shift) else np.nan,
        pitch_register_shift_flag=bool(np.isfinite(f0_semitone_shift) and f0_semitone_shift > 3.5),
        n_words=len(clean_tokens),
        words_per_sec=round(len(clean_tokens) / dur, 3),
        long_pauses_gt_0p4s=int(long_pauses),
        max_interword_gap_s=round(float(max_gap), 3),
        filler_count=int(n_fillers),
        immediate_rep_count=int(n_imm_rep),
        question_mark_count=int(n_qmark),
        second_person_count=int(n_you),
        interviewer_cue_flag=bool(n_qmark > 0 or n_you >= 2 or (np.isfinite(f0_semitone_shift) and f0_semitone_shift > 3.5)),
    )


@torch.no_grad()
def precompute_window_states(model, A1, T1, tm1):
    """Compute per-window hidden states h (1,K,hid) and unmasked attention logits s (1,K) once."""
    parts = []
    if model.use_a:
        a = torch.einsum("bkld,l->bkd", A1, torch.softmax(model.layer_w, 0))
        parts.append(model.enc_a(a))
    if model.use_t:
        parts.append(model.enc_t(T1) * tm1[..., None])
    h = model.proj(torch.cat(parts, -1))
    s = model.att_w(torch.tanh(model.att_v(h)) * torch.sigmoid(model.att_u(h))).squeeze(-1)
    return h[0], s[0]  # (KMAX, hid), (KMAX,)


@torch.no_grad()
def eval_masks_fast(model, h0, s0, masks_bool_2d: np.ndarray):
    """Evaluate (M, KMAX) boolean window masks identically to SegNet.forward."""
    sm_t = torch.as_tensor(masks_bool_2d, dtype=torch.bool, device=h0.device)
    s_m = s0[None, :].masked_fill(~sm_t, -1e9)
    w_m = torch.softmax(s_m, dim=1)
    z_m = w_m @ h0  # (M, hid)
    lg = model.group_head(z_m).squeeze(-1).cpu().numpy()
    ps = model.prog_head(z_m).squeeze(-1).cpu().numpy()
    prob = 1.0 / (1.0 + np.exp(-np.clip(lg, -40.0, 40.0)))
    return lg, prob, ps


def main():
    out_res = ROOT / "data/results/v3"
    models_dir = ROOT / "data/models/v3"
    seg_dir = ROOT / "data/processed/seg"

    d, _ = load_candidates(ROOT)
    tens0 = v3.build_tensors(d, ROOT)
    A_all, T_all, tm_all, sm_all = tens0

    rng = np.random.default_rng(20261210)
    n_rand = 50

    rec_rows = []
    perm_inv_errors = []

    for exp_name in ["seg_joint", "seg_fused"]:
        for seed in range(5):
            for fold, (_, ote) in enumerate(outer_splits(d, seed)):
                ote = np.asarray(ote, int)
                ck_path = models_dir / f"{exp_name}_s{seed}_f{fold}.pt"
                assert ck_path.exists(), f"Missing checkpoint {ck_path}"
                ck = torch.load(ck_path, map_location="cpu", weights_only=False)
                model = v3.SegNet(ck["use_a"], ck["use_t"], pool=ck["pool"]).eval()
                model.load_state_dict(ck["state_dict"])

                for idx in ote:
                    K = int(sm_all[idx].sum())
                    A1 = torch.as_tensor(A_all[idx:idx + 1], dtype=torch.float32)
                    T1 = torch.as_tensor(T_all[idx:idx + 1], dtype=torch.float32)
                    tm1 = torch.as_tensor(tm_all[idx:idx + 1], dtype=torch.float32)
                    sm1 = torch.as_tensor(sm_all[idx:idx + 1], dtype=torch.bool)

                    with torch.no_grad():
                        lg0_t, ps0_t, wt_t = model(A1, T1, tm1, sm1, return_attn=True)
                    lg0 = float(lg0_t[0])
                    p0 = float(1.0 / (1.0 + np.exp(-np.clip(lg0, -40.0, 40.0))))
                    ps0 = float(ps0_t[0])
                    w = wt_t[0, :K].cpu().numpy()

                    # Window-order permutation invariance verification (seed 0)
                    if seed == 0 and K >= 2:
                        perm = rng.permutation(K)
                        Ap = A1.clone(); Tp = T1.clone(); tmp = tm1.clone()
                        Ap[0, :K] = A1[0, perm]; Tp[0, :K] = T1[0, perm]; tmp[0, :K] = tm1[0, perm]
                        with torch.no_grad():
                            lg_p, ps_p = model(Ap, Tp, tmp, sm1)
                        perm_inv_errors.append(max(abs(lg0 - float(lg_p[0])), abs(ps0 - float(ps_p[0]))))

                    if K < 4:
                        continue

                    h0, s0 = precompute_window_states(model, A1, T1, tm1)
                    # Verify exact equivalence against full forward pass on first sample
                    if not rec_rows:
                        lg_chk, _, ps_chk = eval_masks_fast(model, h0, s0, sm_all[idx:idx + 1])
                        assert abs(float(lg_chk[0]) - lg0) < 1e-6 and abs(float(ps_chk[0]) - ps0) < 1e-6

                    pred_sign = 1.0 if lg0 >= 0.0 else -1.0
                    order_desc = np.argsort(-w)  # highest to lowest attention
                    order_asc = np.argsort(w)    # lowest to highest attention

                    # Test 1: Discrete removal (top1 and top20pct)
                    for scheme, m in [("discrete_top1", 1), ("discrete_top20pct", max(1, int(round(0.20 * K))))]:
                        if m >= K:
                            continue
                        masks = np.repeat(sm_all[idx:idx + 1], 2 + n_rand, axis=0)
                        masks[0, order_desc[:m]] = False
                        masks[1, order_asc[:m]] = False
                        for r_i in range(n_rand):
                            r_idx = rng.choice(K, size=m, replace=False)
                            masks[2 + r_i, r_idx] = False

                        lgs, probs, pss = eval_masks_fast(model, h0, s0, masks)
                        lg_top, p_top, ps_top = float(lgs[0]), float(probs[0]), float(pss[0])
                        lg_bot, p_bot, ps_bot = float(lgs[1]), float(probs[1]), float(pss[1])

                        rand_d_lg = np.abs(lg0 - lgs[2:])
                        rand_drop_lg = pred_sign * (lg0 - lgs[2:])
                        rand_d_ps = np.abs(ps0 - pss[2:])

                        top_d_lg = abs(lg0 - lg_top)
                        bot_d_lg = abs(lg0 - lg_bot)
                        top_drop_lg = pred_sign * (lg0 - lg_top)
                        bot_drop_lg = pred_sign * (lg0 - lg_bot)
                        top_d_ps = abs(ps0 - ps_top)
                        bot_d_ps = abs(ps0 - ps_bot)

                        rec_rows.append(dict(
                            experiment=exp_name, seed=seed, fold=fold,
                            file=d.file.iloc[idx], speaker=d.speaker.iloc[idx], label=int(d.label.iloc[idx]),
                            K=K, n_removed=m, scheme=scheme,
                            attn_max=float(w.max()), attn_min=float(w.min()),
                            attn_ratio_max_uniform=float(w.max() * K),
                            top_abs_dlogit=top_d_lg, rand_abs_dlogit=float(np.mean(rand_d_lg)), bot_abs_dlogit=bot_d_lg,
                            top_pred_drop_logit=top_drop_lg, rand_pred_drop_logit=float(np.mean(rand_drop_lg)), bot_pred_drop_logit=bot_drop_lg,
                            top_abs_dprob=abs(p0 - p_top), bot_abs_dprob=abs(p0 - p_bot),
                            top_abs_dprog=top_d_ps, rand_abs_dprog=float(np.mean(rand_d_ps)), bot_abs_dprog=bot_d_ps,
                            top_exceeds_rand_pct_logit=float(np.mean(top_d_lg > rand_d_lg)),
                            top_exceeds_rand_pct_prog=float(np.mean(top_d_ps > rand_d_ps)),
                            top_gt_bot_logit=float(top_d_lg > bot_d_lg),
                            top_gt_bot_prog=float(top_d_ps > bot_d_ps),
                        ))

                    # Test 2: Contiguous 3-window span removal {c-1, c, c+1} (20 s contiguous time region)
                    if K >= 6:
                        centers = np.arange(1, K - 1)
                        c_top = int(centers[np.argmax(w[centers])])
                        c_bot = int(centers[np.argmin(w[centers])])

                        masks_c = np.repeat(sm_all[idx:idx + 1], 2 + len(centers), axis=0)
                        masks_c[0, c_top - 1:c_top + 2] = False
                        masks_c[1, c_bot - 1:c_bot + 2] = False
                        for ci, c_r in enumerate(centers):
                            masks_c[2 + ci, int(c_r) - 1:int(c_r) + 2] = False

                        lgs_c, probs_c, pss_c = eval_masks_fast(model, h0, s0, masks_c)
                        lg_top, p_top, ps_top = float(lgs_c[0]), float(probs_c[0]), float(pss_c[0])
                        lg_bot, p_bot, ps_bot = float(lgs_c[1]), float(probs_c[1]), float(pss_c[1])
                        rand_d_lg = np.abs(lg0 - lgs_c[2:])
                        rand_drop_lg = pred_sign * (lg0 - lgs_c[2:])
                        rand_d_ps = np.abs(ps0 - pss_c[2:])

                        top_d_lg = abs(lg0 - lg_top)
                        bot_d_lg = abs(lg0 - lg_bot)
                        top_d_ps = abs(ps0 - ps_top)
                        bot_d_ps = abs(ps0 - ps_bot)

                        rec_rows.append(dict(
                            experiment=exp_name, seed=seed, fold=fold,
                            file=d.file.iloc[idx], speaker=d.speaker.iloc[idx], label=int(d.label.iloc[idx]),
                            K=K, n_removed=3, scheme="contiguous_span3_20s",
                            attn_max=float(w.max()), attn_min=float(w.min()),
                            attn_ratio_max_uniform=float(w.max() * K),
                            top_abs_dlogit=top_d_lg, rand_abs_dlogit=float(np.mean(rand_d_lg)), bot_abs_dlogit=bot_d_lg,
                            top_pred_drop_logit=pred_sign * (lg0 - lg_top), rand_pred_drop_logit=float(np.mean(rand_drop_lg)), bot_pred_drop_logit=pred_sign * (lg0 - lg_bot),
                            top_abs_dprob=abs(p0 - p_top), bot_abs_dprob=abs(p0 - p_bot),
                            top_abs_dprog=top_d_ps, rand_abs_dprog=float(np.mean(rand_d_ps)), bot_abs_dprog=bot_d_ps,
                            top_exceeds_rand_pct_logit=float(np.mean(top_d_lg > rand_d_lg)),
                            top_exceeds_rand_pct_prog=float(np.mean(top_d_ps > rand_d_ps)),
                            top_gt_bot_logit=float(top_d_lg > bot_d_lg),
                            top_gt_bot_prog=float(top_d_ps > bot_d_ps),
                        ))

    rec_df = pd.DataFrame(rec_rows)
    rec_df.to_csv(out_res / "attention_faithfulness_records_v3.csv", index=False)

    # Speaker-grouped bootstrap summaries
    rng_b = np.random.default_rng(20261210)
    max_perm_err = float(max(perm_inv_errors)) if perm_inv_errors else np.nan
    sum_rows = []
    for (exp_name, scheme), g in rec_df.groupby(["experiment", "scheme"], sort=False):
        by_spk = g.groupby("speaker")[
            ["top_abs_dlogit", "rand_abs_dlogit", "bot_abs_dlogit",
             "top_pred_drop_logit", "rand_pred_drop_logit", "bot_pred_drop_logit",
             "top_abs_dprog", "rand_abs_dprog", "bot_abs_dprog",
             "top_gt_bot_logit", "top_gt_bot_prog", "attn_ratio_max_uniform"]
        ].mean()
        diff_tr_lg = (by_spk.top_abs_dlogit - by_spk.rand_abs_dlogit).to_numpy()
        diff_tb_lg = (by_spk.top_abs_dlogit - by_spk.bot_abs_dlogit).to_numpy()
        diff_tr_ps = (by_spk.top_abs_dprog - by_spk.rand_abs_dprog).to_numpy()
        tr_lo, tr_hi = boot_ci(diff_tr_lg, rng_b)
        tb_lo, tb_hi = boot_ci(diff_tb_lg, rng_b)
        ps_lo, ps_hi = boot_ci(diff_tr_ps, rng_b)
        sum_rows.append(dict(
            experiment=exp_name,
            scheme=scheme,
            n_speakers=int(len(by_spk)),
            n_evaluations=int(len(g)),
            mean_max_over_uniform_attn=float(by_spk.attn_ratio_max_uniform.mean()),
            top_abs_dlogit=float(by_spk.top_abs_dlogit.mean()),
            rand_abs_dlogit=float(by_spk.rand_abs_dlogit.mean()),
            bot_abs_dlogit=float(by_spk.bot_abs_dlogit.mean()),
            diff_top_minus_rand_dlogit=float(diff_tr_lg.mean()),
            diff_top_minus_rand_ci_low=tr_lo,
            diff_top_minus_rand_ci_high=tr_hi,
            diff_top_minus_bot_dlogit=float(diff_tb_lg.mean()),
            diff_top_minus_bot_ci_low=tb_lo,
            diff_top_minus_bot_ci_high=tb_hi,
            top_gt_bot_logit_rate=float(by_spk.top_gt_bot_logit.mean()),
            top_pred_drop_logit=float(by_spk.top_pred_drop_logit.mean()),
            rand_pred_drop_logit=float(by_spk.rand_pred_drop_logit.mean()),
            bot_pred_drop_logit=float(by_spk.bot_pred_drop_logit.mean()),
            top_abs_dprog=float(by_spk.top_abs_dprog.mean()),
            rand_abs_dprog=float(by_spk.rand_abs_dprog.mean()),
            bot_abs_dprog=float(by_spk.bot_abs_dprog.mean()),
            diff_top_minus_rand_dprog=float(diff_tr_ps.mean()),
            diff_top_minus_rand_dprog_ci_low=ps_lo,
            diff_top_minus_rand_dprog_ci_high=ps_hi,
            max_window_permutation_invariance_err=max_perm_err,
        ))
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(out_res / "attention_faithfulness_summary_v3.csv", index=False)

    # 4. Blinded observable-phenomenon window audit on seed-0 held-out recordings (seg_joint)
    seg_idx = pd.read_csv(seg_dir / "seg_index.csv")
    pheno_all = []
    for fold, (_, ote) in enumerate(outer_splits(d, 0)):
        ck = torch.load(models_dir / f"seg_joint_s0_f{fold}.pt", map_location="cpu", weights_only=False)
        model = v3.SegNet(ck["use_a"], ck["use_t"], pool=ck["pool"]).eval()
        model.load_state_dict(ck["state_dict"])
        for idx in ote:
            K = int(sm_all[idx].sum())
            if K < 4:
                continue
            fname = d.file.iloc[idx]
            A1 = torch.as_tensor(A_all[idx:idx + 1], dtype=torch.float32)
            T1 = torch.as_tensor(T_all[idx:idx + 1], dtype=torch.float32)
            tm1 = torch.as_tensor(tm_all[idx:idx + 1], dtype=torch.float32)
            sm1 = torch.as_tensor(sm_all[idx:idx + 1], dtype=torch.bool)
            with torch.no_grad():
                _, _, wt_t = model(A1, T1, tm1, sm1, return_attn=True)
            w = wt_t[0, :K].cpu().numpy()
            top_w, bot_w = int(np.argmax(w)), int(np.argmin(w))

            wav, sr = sf.read(seg_dir / "audio16k" / f"{fname}.wav", dtype="float32")
            rec_f0_med, _ = estimate_f0_autocorr(wav, sr)
            words_all = json.loads((seg_dir / "transcripts" / f"{fname}.json").read_text(encoding="utf-8"))["words"]
            g_win = seg_idx[seg_idx.file == fname].iloc[:K].reset_index(drop=True)

            for role, wi in [("highest_attn", top_w), ("lowest_attn", bot_w)]:
                r_w = g_win.iloc[wi]
                ph = measure_window_phenomena(wav, sr, float(r_w.start_s), float(r_w.end_s), words_all, rec_f0_med)
                pheno_all.append(dict(
                    fold=fold,
                    recording_idx=int(idx),
                    window_idx=wi,
                    K=K,
                    attn_role=role,
                    attn_weight=round(float(w[wi]), 5),
                    attn_over_uniform=round(float(w[wi] * K), 3),
                    label_unblinded_posthoc=int(d.label.iloc[idx]),
                    **ph,
                ))

    pheno_df = pd.DataFrame(pheno_all)

    # Create blinded 60-window sample (30 recordings: 15 group 1, 15 group 0, top & bottom window each, shuffled with blinded IDs W001..W060 and NO speaker/file names!)
    rng_s = np.random.default_rng(20261210)
    eligible_recs_1 = pheno_df[pheno_df.label_unblinded_posthoc == 1].recording_idx.unique()
    eligible_recs_0 = pheno_df[pheno_df.label_unblinded_posthoc == 0].recording_idx.unique()
    pick_1 = rng_s.choice(eligible_recs_1, size=min(15, len(eligible_recs_1)), replace=False)
    pick_0 = rng_s.choice(eligible_recs_0, size=min(15, len(eligible_recs_0)), replace=False)
    sample_df = pheno_df[pheno_df.recording_idx.isin(np.concatenate([pick_1, pick_0]))].copy()
    sample_df = sample_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    sample_df.insert(0, "blinded_window_id", [f"W{i + 1:03d}" for i in range(len(sample_df))])
    # Drop recording_idx in public blinded export so no identity mapping is leaked
    sample_df.drop(columns=["recording_idx"]).to_csv(out_res / "blinded_window_phenomena_sample_v3.csv", index=False)

    num_cols = [
        "attn_over_uniform", "rms_dbfs", "silence_frame_share", "spectral_flatness",
        "voicing_fraction", "f0_shift_semitones", "pitch_register_shift_flag",
        "n_words", "words_per_sec", "long_pauses_gt_0p4s", "max_interword_gap_s",
        "filler_count", "immediate_rep_count", "question_mark_count",
        "second_person_count", "interviewer_cue_flag",
    ]
    ph_sum = []
    for scope_name, df_sub in [("all_heldout_multiwin_recordings", pheno_df), ("blinded_60_window_sample", sample_df)]:
        for col in num_cols:
            hi_vals = df_sub[df_sub.attn_role == "highest_attn"][col].dropna().astype(float)
            lo_vals = df_sub[df_sub.attn_role == "lowest_attn"][col].dropna().astype(float)
            ph_sum.append(dict(
                scope=scope_name,
                phenomenon=col,
                n_high=int(len(hi_vals)),
                n_low=int(len(lo_vals)),
                highest_attn_mean=float(hi_vals.mean()),
                lowest_attn_mean=float(lo_vals.mean()),
                difference_high_minus_low=float(hi_vals.mean() - lo_vals.mean()),
            ))
    ph_sum_df = pd.DataFrame(ph_sum)
    ph_sum_df.to_csv(out_res / "window_phenomena_summary_v3.csv", index=False)

    print("\n=== Attention Faithfulness (Window & Contiguous Span Removal on Held-Out Recordings) ===")
    print(sum_df[["experiment", "scheme", "top_abs_dlogit", "rand_abs_dlogit", "bot_abs_dlogit", "diff_top_minus_rand_dlogit", "diff_top_minus_rand_ci_low", "diff_top_minus_rand_ci_high", "top_gt_bot_logit_rate"]].round(5).to_string(index=False))
    print(f"\nMax window-order permutation invariance error: {max_perm_err:.2e}")
    print("\n=== Observable Phenomena in Highest- vs Lowest-Attention Windows (All Held-Out Multi-Window Clips) ===")
    print(ph_sum_df[ph_sum_df.scope == "all_heldout_multiwin_recordings"][["phenomenon", "highest_attn_mean", "lowest_attn_mean", "difference_high_minus_low"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
