"""Extract frozen multi-encoder speech foundation representations (V4 accuracy pipeline).

Extracts recording-aligned (275 recordings, ordered identically to load_candidates)
frame-level mean, temporal standard deviation, frame-to-frame velocity, and
word-timestamp-conditioned speech-active vs. pause-frame representations from:
  1. microsoft/wavlm-base-plus     (13 layers x 768-d; 10s windows, 5s hop)
  2. microsoft/wavlm-large         (25 layers x 1024-d; 10s windows, 5s hop)
  3. Systran/faster-whisper-medium.en (top encoder x 1024-d + speech/pause/vel; 30s windows, 15s hop)
  4. openai/whisper-large-v3-turbo (33 encoder layers x 1280-d + speech/pause/vel; 30s windows, 15s hop)

All backbones remain 100% frozen (zero label access during extraction).
Outputs are written to data/processed/v4/*.npz.

Usage:
  python scripts/31_extract_foundation_v4.py [--only wavlm_base|wavlm_large|whisper_medium|whisper_large_v3]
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


def _speech_mask_50hz(file_id: str, dur_s: float) -> np.ndarray:
    words = json.load(
        open(ROOT / "data/processed/seg/transcripts" / f"{file_id}.json", encoding="utf-8")
    ).get("words", [])
    total_frames = max(4, int(round(dur_s * 50.0)) + 2)
    mask = np.zeros(total_frames, dtype=bool)
    for w in words:
        a = max(0, int(np.floor(float(w["s"]) * 50.0)))
        b = min(total_frames, int(np.ceil(float(w["e"]) * 50.0)) + 1)
        if b > a:
            mask[a:b] = True
    return mask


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


def extract_whisper_large_v3(out_path: Path):
    import torch
    from transformers import WhisperFeatureExtractor, WhisperModel

    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d, _ = load_candidates(ROOT)
    fe = WhisperFeatureExtractor.from_pretrained("openai/whisper-large-v3-turbo")
    enc = WhisperModel.from_pretrained(
        "openai/whisper-large-v3-turbo", torch_dtype=torch.float16 if dev == "cuda" else torch.float32
    ).encoder.to(dev).eval()
    n_layers = enc.config.encoder_layers + 1
    dim = enc.config.d_model

    wl_m = np.zeros((len(d), n_layers, dim), dtype=np.float32)
    wl_s = np.zeros((len(d), n_layers, dim), dtype=np.float32)
    wl_sp = np.zeros((len(d), dim), dtype=np.float32)
    wl_pa = np.zeros((len(d), dim), dtype=np.float32)
    wl_vel = np.zeros((len(d), dim), dtype=np.float32)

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

        w_sum = np.zeros((n_layers, dim), dtype=np.float32)
        s_sum = np.zeros((n_layers, dim), dtype=np.float32)
        tot_w = 0.0
        sp_sum = np.zeros(dim, dtype=np.float32); n_sp = 0
        pa_sum = np.zeros(dim, dtype=np.float32); n_pa = 0
        vel_sum = np.zeros(dim, dtype=np.float32); n_vel = 0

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
                top_band = torch.stack([h[0, :nf, :].float() for h in hs[20:]]).mean(0).cpu().numpy()
            w_sum += m_l * nf
            s_sum += s_l * nf
            tot_w += nf

            f0 = int(round(s * 50.0))
            sm = sp_mask[f0 : f0 + nf]
            if len(sm) < nf:
                sm = np.pad(sm, (0, nf - len(sm)))
            if sm.any():
                sp_sum += top_band[sm].sum(0); n_sp += int(sm.sum())
            if (~sm).any():
                pa_sum += top_band[~sm].sum(0); n_pa += int((~sm).sum())
            vel_sum += np.abs(top_band[1:] - top_band[:-1]).sum(0); n_vel += (nf - 1)

        wl_m[i] = w_sum / tot_w
        wl_s[i] = s_sum / tot_w
        wl_sp[i] = (sp_sum / n_sp) if n_sp > 0 else wl_m[i, 20:].mean(0)
        wl_pa[i] = (pa_sum / n_pa) if n_pa > 0 else wl_sp[i]
        wl_vel[i] = vel_sum / max(1, n_vel)

    np.savez_compressed(
        out_path,
        mean=wl_m.astype(np.float16),
        std=wl_s.astype(np.float16),
        sp_mean=wl_sp.astype(np.float16),
        pa_mean=wl_pa.astype(np.float16),
        vel=wl_vel.astype(np.float16),
    )
    print(f"Saved {out_path.name} in {time.time()-t0:.1f}s")


def extract_whisper_medium_worker(out_rec: Path, out_sp: Path):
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
    ap.add_argument("--only", choices=["wavlm_base", "wavlm_large", "whisper_medium", "whisper_large_v3"])
    ap.add_argument("--ct2-worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    out_dir = ROOT / "data/processed/v4"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.ct2_worker:
        extract_whisper_medium_worker(
            out_dir / "whisper_medium_rec_stats.npz",
            out_dir / "whisper_medium_speech_pause.npz",
        )
        os._exit(0)

    if args.only in (None, "wavlm_base"):
        extract_wavlm("microsoft/wavlm-base-plus", 13, 768, out_dir / "wavlm_frame_stats.npz")
    if args.only in (None, "wavlm_large"):
        extract_wavlm("microsoft/wavlm-large", 25, 1024, out_dir / "wavlm_large_rec_stats.npz")
    if args.only in (None, "whisper_large_v3"):
        extract_whisper_large_v3(out_dir / "whisper_large_v3_rec_stats.npz")
    if args.only in (None, "whisper_medium"):
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--ct2-worker"], check=True)


if __name__ == "__main__":
    main()
