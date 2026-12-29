"""Extract frozen multi-encoder speech foundation & WavLM-SV target-speaker representations (V4).

Extracts recording-aligned (275 recordings, ordered identically to load_candidates)
representations with zero label access during feature extraction:
  1. microsoft/wavlm-base-plus-sv     (50 Hz unsupervised target-interviewee cosine similarity curve)
  2. microsoft/wavlm-base-plus        (13 layers x 768-d frame mean, std, velocity; 10s windows, 5s hop)
  3. microsoft/wavlm-large            (25 layers x 1024-d frame mean, std, velocity; 10s windows, 5s hop)
  4. Systran/faster-whisper-medium.en (post-LN top encoder x 1024-d + speech/pause/vel; 30s windows, 15s hop)
  5. openai/whisper-medium.en         (25 layers x 1024-d + target-speaker multi-moments: mean, std, IQR, q90, drift, speech-pause)
  6. openai/whisper-large-v3-turbo    (33 layers x 1280-d + target-speaker multi-moments: mean, std, IQR, q90, drift, speech-pause)

Outputs are written to data/processed/v4/*.npz (gitignored regenerable arrays).

Usage:
  python scripts/31_extract_foundation_v4.py [--only sv_diar|wavlm_base|wavlm_large|whisper_medium_ct2|whisper_medium_25l|whisper_large_v3]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import soundfile as sf
from mcd.protocol import load_candidates


def _speech_mask_50hz(file_id: str, dur_s: float, total_frames: int | None = None) -> np.ndarray:
    words = json.load(
        open(ROOT / "data/processed/seg/transcripts" / f"{file_id}.json", encoding="utf-8")
    ).get("words", [])
    if total_frames is None:
        total_frames = max(4, int(round(dur_s * 50.0)) + 2)
    mask = np.zeros(total_frames, dtype=bool)
    for w in words:
        a = max(0, int(np.floor(float(w["s"]) * 50.0)))
        b = min(total_frames, int(np.ceil(float(w["e"]) * 50.0)) + 1)
        if b > a:
            mask[a:b] = True
    return mask


def extract_sv_diarization(out_path: Path):
    """Unsupervised per-recording dominant-speaker (interviewee) 50 Hz similarity curves via WavLM-SV."""
    import torch
    from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector

    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d, _ = load_candidates(ROOT)
    fe = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    sv_model = WavLMForXVector.from_pretrained(
        "microsoft/wavlm-base-plus-sv", torch_dtype=torch.float16 if dev == "cuda" else torch.float32
    ).to(dev).eval()

    WIN_S, HOP_S = 2.0, 0.5
    sim_curves = {}
    for f in d.file:
        x, _ = sf.read(ROOT / "data/processed/seg/audio16k" / f"{f}.wav", dtype="float32")
        dur = len(x) / 16000.0
        total_50hz = max(4, int(round(dur * 50.0)) + 2)
        sp_mask = _speech_mask_50hz(f, dur, total_50hz)

        starts = np.arange(0.0, max(0.1, dur - 0.5), HOP_S)
        segs, active_flags, centers = [], [], []
        for s in starts:
            e = min(dur, s + WIN_S)
            seg = x[int(round(s * 16000)) : int(round(e * 16000))]
            if len(seg) < int(WIN_S * 16000):
                seg = np.pad(seg, (0, int(WIN_S * 16000) - len(seg)))
            segs.append(seg)
            a_50, b_50 = max(0, int(round(s * 50.0))), min(total_50hz, int(round(e * 50.0)))
            sp_frac = float(sp_mask[a_50:b_50].mean()) if b_50 > a_50 else 0.0
            rms = float(np.sqrt(np.mean(seg ** 2)))
            active_flags.append((sp_frac >= 0.20) and (rms >= 0.015))
            centers.append((s + e) * 0.5)

        embs = []
        for b0 in range(0, len(segs), 32):
            iv = fe(segs[b0 : b0 + 32], sampling_rate=16000, return_tensors="pt", padding=False).input_values
            iv = iv.to(dev, dtype=torch.float16 if dev == "cuda" else torch.float32)
            with torch.no_grad():
                eb = torch.nn.functional.normalize(sv_model(iv).embeddings.float(), p=2, dim=-1)
            embs.append(eb.cpu().numpy())
        E = np.vstack(embs)
        act = np.array(active_flags, dtype=bool)
        if act.sum() < 3:
            act[:] = True

        E_act = E[act]
        S_mat = E_act @ E_act.T
        med_idx = int(np.argmax(np.maximum(0.0, S_mat - 0.50).sum(axis=1)))
        c0 = E_act[med_idx]
        inliers = (E_act @ c0) >= 0.55
        centroid = E_act[inliers].mean(0) if inliers.sum() >= 2 else c0
        centroid = centroid / (np.linalg.norm(centroid) + 1e-8)

        sims = E @ centroid
        sim_curves[f] = np.interp(np.arange(total_50hz) / 50.0, np.array(centers), sims).astype(np.float16)

    np.savez_compressed(out_path, **sim_curves)
    print(f"Saved {out_path.name} in {time.time()-t0:.1f}s")


def extract_wavlm(model_id: str, n_layers: int, dim: int, out_path: Path):
    import torch
    from transformers import Wav2Vec2FeatureExtractor, WavLMModel

    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d, _ = load_candidates(ROOT)
    seg_idx = pd.read_csv(ROOT / "data/processed/seg/seg_index.csv")

    proc = Wav2Vec2FeatureExtractor.from_pretrained(model_id)
    model = WavLMModel.from_pretrained(model_id, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()

    win_m = np.zeros((len(seg_idx), n_layers, dim), dtype=np.float16)
    win_s = np.zeros((len(seg_idx), n_layers, dim), dtype=np.float16)
    win_v = np.zeros((len(seg_idx), n_layers, dim), dtype=np.float16)

    for file_id, grp in seg_idx.groupby("file", sort=False):
        x, sr = sf.read(ROOT / "data/processed/seg/audio16k" / f"{file_id}.wav", dtype="float32")
        assert sr == 16000
        by_len = {}
        for ridx, r in grp.iterrows():
            seg = x[int(round(r.start_s * 16000)) : int(round(r.end_s * 16000))]
            by_len.setdefault(len(seg), []).append((ridx, seg))
        for _, items in by_len.items():
            idxs = [it[0] for it in items]
            arrs = [it[1] for it in items]
            iv = proc(arrs, sampling_rate=16000, return_tensors="pt", padding=False).input_values
            iv = iv.to(dev, dtype=torch.float16 if dev == "cuda" else torch.float32)
            with torch.no_grad():
                hs = model(iv, output_hidden_states=True).hidden_states
                st = torch.stack(hs, dim=1).float()
                m = st.mean(dim=2).cpu().numpy().astype(np.float16)
                s = st.std(dim=2).cpu().numpy().astype(np.float16)
                v = (st[:, :, 1:, :] - st[:, :, :-1, :]).abs().mean(dim=2).cpu().numpy().astype(np.float16)
            win_m[idxs], win_s[idxs], win_v[idxs] = m, s, v

    f2rows = {f: grp.index.to_numpy() for f, grp in seg_idx.groupby("file", sort=False)}
    rec_m = np.zeros((len(d), n_layers, dim), dtype=np.float16)
    rec_s = np.zeros((len(d), n_layers, dim), dtype=np.float16)
    rec_v = np.zeros((len(d), n_layers, dim), dtype=np.float16)
    for i, f in enumerate(d.file):
        ridx = f2rows[f]
        rec_m[i] = win_m[ridx].astype(np.float32).mean(0).astype(np.float16)
        rec_s[i] = win_s[ridx].astype(np.float32).mean(0).astype(np.float16)
        rec_v[i] = win_v[ridx].astype(np.float32).mean(0).astype(np.float16)

    np.savez_compressed(out_path, mean=rec_m, std=rec_s, vel=rec_v)
    print(f"Saved {out_path.name} in {time.time()-t0:.1f}s")


def extract_whisper_multimoment(model_id: str, top_slice: slice, sv_path: Path, out_mm_path: Path, out_legacy_path: Path | None = None):
    """Extract all hidden states + WavLM-SV target-speaker multi-moments (mean, std, IQR, q90, fatigue drift, speech-pause)."""
    import torch
    from transformers import WhisperFeatureExtractor, WhisperModel

    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d, _ = load_candidates(ROOT)
    sv_sims = np.load(sv_path)

    fe = WhisperFeatureExtractor.from_pretrained(model_id)
    enc = WhisperModel.from_pretrained(
        model_id, torch_dtype=torch.float16 if dev == "cuda" else torch.float32
    ).encoder.to(dev).eval()
    n_layers = enc.config.encoder_layers + 1
    dim = enc.config.d_model

    rec_mean = np.zeros((len(d), n_layers, dim), dtype=np.float16)
    rec_std = np.zeros((len(d), n_layers, dim), dtype=np.float16)
    tgt_mean = np.zeros((len(d), dim), dtype=np.float16)
    tgt_std = np.zeros((len(d), dim), dtype=np.float16)
    tgt_iqr = np.zeros((len(d), dim), dtype=np.float16)
    tgt_q90 = np.zeros((len(d), dim), dtype=np.float16)
    drift = np.zeros((len(d), dim), dtype=np.float16)
    sp_pa = np.zeros((len(d), dim), dtype=np.float16)
    vel = np.zeros((len(d), dim), dtype=np.float16)

    WIN, HOP = 30.0, 15.0
    for i, f in enumerate(d.file):
        x, _ = sf.read(ROOT / "data/processed/seg/audio16k" / f"{f}.wav", dtype="float32")
        dur = len(x) / 16000.0
        sim_curve = sv_sims[f].astype(np.float32)
        sp_mask = _speech_mask_50hz(f, dur, len(sim_curve))
        sp_sims = sim_curve[sp_mask] if sp_mask.sum() >= 10 else sim_curve
        thr_sv = min(0.925, float(np.median(sp_sims)) - 0.035)

        starts = [0.0]
        while starts[-1] + WIN < dur:
            starts.append(starts[-1] + HOP)
        if len(starts) > 1 and (dur - starts[-1]) < 4.0:
            starts.pop()

        w_sum = np.zeros((n_layers, dim), dtype=np.float32)
        s_sum = np.zeros((n_layers, dim), dtype=np.float32)
        tot_w = 0.0
        vel_sum = np.zeros(dim, dtype=np.float32); tot_v = 0
        top_trajs, top_times, top_sp, top_tgt = [], [], [], []

        for s in starts:
            seg = x[int(round(s * 16000)) : int(round(min(dur, s + WIN) * 16000))]
            if len(seg) < 1600:
                seg = np.pad(seg, (0, 1600 - len(seg)))
            nf = max(2, min(1500, int(round((len(seg) / 16000.0) * 50.0))))
            mel = fe(seg, sampling_rate=16000, return_tensors="pt").input_features
            mel = mel.to(dev, dtype=torch.float16 if dev == "cuda" else torch.float32)
            with torch.no_grad():
                hs = enc(mel, output_hidden_states=True).hidden_states
                m_l = torch.stack([h[0, :nf, :].float().mean(0) for h in hs]).cpu().numpy()
                s_l = torch.stack([h[0, :nf, :].float().std(0) for h in hs]).cpu().numpy()
                tb = torch.stack([h[0, :nf, :].float() for h in hs[top_slice]]).mean(0).cpu().numpy()
            w_sum += m_l * nf
            s_sum += s_l * nf
            tot_w += nf
            vel_sum += np.abs(tb[1:] - tb[:-1]).sum(0); tot_v += (nf - 1)

            f0 = int(round(s * 50.0))
            sm = sp_mask[f0 : f0 + nf]
            sv_sub = sim_curve[f0 : f0 + nf]
            if len(sm) < nf:
                sm = np.pad(sm, (0, nf - len(sm)))
            if len(sv_sub) < nf:
                sv_sub = np.pad(sv_sub, (0, nf - len(sv_sub)), mode="edge")

            top_trajs.append(tb)
            top_times.append(s + np.arange(nf) / 50.0)
            top_sp.append(sm)
            top_tgt.append(sv_sub >= thr_sv)

        rec_mean[i] = (w_sum / tot_w).astype(np.float16)
        rec_std[i] = (s_sum / tot_w).astype(np.float16)
        vel[i] = (vel_sum / max(1, tot_v)).astype(np.float16)

        all_tb = np.vstack(top_trajs)
        all_t = np.concatenate(top_times)
        all_sp = np.concatenate(top_sp)
        all_tgt = np.concatenate(top_tgt)

        keep_tgt = all_tgt & all_sp
        if keep_tgt.sum() < 10:
            keep_tgt = all_tgt if all_tgt.sum() >= 10 else np.ones(len(all_tb), dtype=bool)
        T_mat, T_time = all_tb[keep_tgt], all_t[keep_tgt]

        tgt_mean[i] = T_mat.mean(0).astype(np.float16)
        tgt_std[i] = T_mat.std(0).astype(np.float16)
        q10, q90 = np.quantile(T_mat, [0.10, 0.90], axis=0)
        tgt_iqr[i] = (q90 - q10).astype(np.float16)
        tgt_q90[i] = q90.astype(np.float16)

        mid_t = 0.5 * (T_time.min() + T_time.max())
        early_m = T_mat[T_time <= mid_t].mean(0) if (T_time <= mid_t).any() else T_mat.mean(0)
        late_m = T_mat[T_time > mid_t].mean(0) if (T_time > mid_t).any() else T_mat.mean(0)
        drift[i] = (late_m - early_m).astype(np.float16)

        pa_frames = all_tb[~all_sp] if (~all_sp).sum() >= 5 else T_mat
        sp_pa[i] = (T_mat.mean(0) - pa_frames.mean(0)).astype(np.float16)

    np.savez_compressed(
        out_mm_path,
        mean=rec_mean,
        std=rec_std,
        tgt_mean=tgt_mean,
        tgt_std=tgt_std,
        tgt_iqr=tgt_iqr,
        tgt_q90=tgt_q90,
        drift=drift,
        sp_pa=sp_pa,
    )
    if out_legacy_path is not None:
        np.savez_compressed(
            out_legacy_path,
            mean=rec_mean,
            std=rec_std,
            sp_mean=tgt_mean,
            pa_mean=(tgt_mean.astype(np.float32) - sp_pa.astype(np.float32)).astype(np.float16),
            vel=vel,
        )
    print(f"Saved {out_mm_path.name} in {time.time()-t0:.1f}s")


def extract_whisper_medium_ct2_worker(out_rec: Path, out_sp: Path):
    """Run in an isolated process without importing PyTorch to prevent Windows OpenMP/CUDA DLL collision."""
    torch_lib = Path(sys.prefix) / "Lib/site-packages/torch/lib"
    if torch_lib.exists() and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(torch_lib))
        os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ.get("PATH", "")

    import ctranslate2
    import faster_whisper

    t0 = time.time()
    use_cuda = ctranslate2.get_cuda_device_count() > 0
    fw = faster_whisper.WhisperModel(
        "medium.en",
        device="cuda" if use_cuda else "cpu",
        compute_type="float16" if use_cuda else "float32",
    )
    d, _ = load_candidates(ROOT)
    wm_m = np.zeros((len(d), 1024), dtype=np.float32)
    wm_s = np.zeros((len(d), 1024), dtype=np.float32)
    wm_sp_m = np.zeros((len(d), 1024), dtype=np.float32)
    wm_sp_s = np.zeros((len(d), 1024), dtype=np.float32)
    wm_pa_m = np.zeros((len(d), 1024), dtype=np.float32)
    wm_vel = np.zeros((len(d), 1024), dtype=np.float32)

    WIN, HOP = 30.0, 15.0
    for i, f in enumerate(d.file):
        x, _ = sf.read(ROOT / "data/processed/seg/audio16k" / f"{f}.wav", dtype="float32")
        dur = len(x) / 16000.0
        sp_mask = _speech_mask_50hz(f, dur)
        starts = [0.0]
        while starts[-1] + WIN < dur:
            starts.append(starts[-1] + HOP)
        if len(starts) > 1 and (dur - starts[-1]) < 4.0:
            starts.pop()

        w_sum = np.zeros(1024, dtype=np.float32)
        s_sum = np.zeros(1024, dtype=np.float32)
        tot_w = 0.0
        sp_frames, pa_frames = [], []
        vel_sum = np.zeros(1024, dtype=np.float32); tot_v = 0.0

        for s in starts:
            seg = x[int(round(s * 16000)) : int(round(min(dur, s + WIN) * 16000))]
            if len(seg) < 1600:
                seg = np.pad(seg, (0, 1600 - len(seg)))
            nf = max(2, min(1500, int(round((len(seg) / 16000.0) * 50.0))))
            feat = fw.feature_extractor(seg)[..., :3000]
            if feat.shape[-1] < 3000:
                feat = np.pad(feat, ((0, 0), (0, 3000 - feat.shape[-1])))
            arr_c = np.ascontiguousarray(feat[None, :, :].astype(np.float32))
            sv = ctranslate2.StorageView.from_array(arr_c)
            enc_cpu = fw.model.encode(sv).to_device(ctranslate2.Device.cpu)
            enc_out = np.array(enc_cpu, dtype=np.float32)[0, :nf, :]

            w_sum += enc_out.mean(0) * nf
            s_sum += enc_out.std(0) * nf
            tot_w += nf

            f0 = int(round(s * 50.0))
            sm = sp_mask[f0 : f0 + nf]
            if len(sm) < nf:
                sm = np.pad(sm, (0, nf - len(sm)))
            if sm.sum() >= 3:
                sp_frames.append(enc_out[sm])
            if (~sm).sum() >= 3:
                pa_frames.append(enc_out[~sm])
            vel_sum += np.abs(enc_out[1:] - enc_out[:-1]).mean(0) * (nf - 1)
            tot_v += (nf - 1)

        wm_m[i] = w_sum / tot_w
        wm_s[i] = s_sum / tot_w
        if sp_frames:
            all_sp = np.vstack(sp_frames)
            wm_sp_m[i] = all_sp.mean(0)
            wm_sp_s[i] = all_sp.std(0)
        else:
            wm_sp_m[i] = wm_m[i]
            wm_sp_s[i] = wm_s[i]
        wm_pa_m[i] = np.vstack(pa_frames).mean(0) if pa_frames else wm_sp_m[i]
        wm_vel[i] = vel_sum / max(1.0, tot_v)

    np.savez_compressed(out_rec, medium_mean=wm_m.astype(np.float16), medium_std=wm_s.astype(np.float16))
    np.savez_compressed(
        out_sp,
        sp_mean=wm_sp_m.astype(np.float16),
        sp_std=wm_sp_s.astype(np.float16),
        pa_mean=wm_pa_m.astype(np.float16),
        vel=wm_vel.astype(np.float16),
    )
    print(f"Saved {out_rec.name} & {out_sp.name} in {time.time()-t0:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--only",
        choices=["sv_diar", "wavlm_base", "wavlm_large", "whisper_medium_ct2", "whisper_medium_25l", "whisper_large_v3"],
    )
    ap.add_argument("--ct2-worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    out_dir = ROOT / "data/processed/v4"
    out_dir.mkdir(parents=True, exist_ok=True)
    sv_path = out_dir / "sv_target_sim_50hz.npz"

    if args.ct2_worker:
        extract_whisper_medium_ct2_worker(
            out_dir / "whisper_medium_rec_stats.npz",
            out_dir / "whisper_medium_speech_pause.npz",
        )
        os._exit(0)

    if args.only in (None, "sv_diar"):
        extract_sv_diarization(sv_path)
    if args.only in (None, "wavlm_base"):
        extract_wavlm("microsoft/wavlm-base-plus", 13, 768, out_dir / "wavlm_frame_stats.npz")
    if args.only in (None, "wavlm_large"):
        extract_wavlm("microsoft/wavlm-large", 25, 1024, out_dir / "wavlm_large_rec_stats.npz")
    if args.only in (None, "whisper_medium_25l"):
        if not sv_path.exists():
            extract_sv_diarization(sv_path)
        extract_whisper_multimoment("openai/whisper-medium.en", slice(18, 25), sv_path, out_dir / "whisper_medium_25L_mm.npz")
    if args.only in (None, "whisper_large_v3"):
        if not sv_path.exists():
            extract_sv_diarization(sv_path)
        extract_whisper_multimoment(
            "openai/whisper-large-v3-turbo",
            slice(27, 33),
            sv_path,
            out_dir / "whisper_large_v3_mm.npz",
            out_legacy_path=out_dir / "whisper_large_v3_rec_stats.npz",
        )
    if args.only in (None, "whisper_medium_ct2"):
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--ct2-worker"], check=True)


if __name__ == "__main__":
    main()
