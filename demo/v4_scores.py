"""Held-out V4 scores for the demo, read from data/results/v4/oof_predictions_v4.csv.

V4 saved predictions but no fitted models, and its encoders (Whisper large-v3-turbo, Whisper medium, WavLM-large)
are too heavy to run per click, so the demo looks V4 up instead of running it. Seed 0 uses the same speaker-grouped
folds as the demo's V3 models; `load_v4` checks this for every clip. Nothing returned here contains a file or speaker name.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

MODE, MODEL = "audio_only", "ENS_BlockSph_V4"  # audio_only: does not use the speaker's sex or ethnicity
ENCODERS = {"WV3_L30_32": "Whisper large-v3", "WM_sp_pause": "Whisper medium", "WB_All13_pca": "WavLM base", "WL_L12_22": "WavLM large"}


def sha16(name) -> str:
    return hashlib.sha256(str(name).encode("utf-8")).hexdigest()[:16]


def load_v4(root: Path, clips: pd.DataFrame):
    """Return ({clip_id: scores}, summary). `clips` is demo/clips.csv indexed by clip_id."""
    o = pd.read_csv(root / "data/results/v4/oof_predictions_v4.csv",
                    usecols=["mode", "model", "seed", "fold", "file", "speaker", "label", "prob_spk_prior", "prob_rec_prior"], low_memory=False)
    o = o[(o["mode"] == MODE) & o.model.isin([MODEL, *ENCODERS])]
    ens = o[o.model == MODEL]
    aucs = [roc_auc_score(g.label, g.prob_rec_prior) for _, g in ens.groupby(["seed", "fold"])]
    accs = [((g.prob_rec_prior >= 0.5) == (g.label == 1)).mean() for _, g in ens.groupby(["seed", "fold"])]

    s0 = o[o.seed == 0].assign(h=lambda d: d.file.map(sha16))
    e0 = s0[s0.model == MODEL].set_index("h")
    enc = s0[s0.model != MODEL].pivot(index="h", columns="model", values="prob_rec_prior")
    p = e0.prob_spk_prior.clip(1e-5, 1 - 1e-5)
    pooled = np.log(p / (1 - p)).groupby(e0.speaker).mean()  # V4's speaker rule: mean log-odds over the speaker's recordings
    n_rec = e0.groupby("speaker").size()

    out = {}
    for cid, r in clips.iterrows():
        v = e0.loc[r.file_sha256]
        if int(v.fold) != int(r.fold) or int(v.label) != int(r.label):
            raise ValueError(f"V4 fold or label differs from the demo for {cid}")
        out[cid] = dict(prob=float(v.prob_rec_prior), speaker_prob=float(1 / (1 + np.exp(-pooled[v.speaker]))), n_recordings=int(n_rec[v.speaker]),
                        encoders=[dict(name=n, prob=float(enc.loc[r.file_sha256, m])) for m, n in ENCODERS.items()])
    return out, dict(rec_auc=round(float(np.mean(aucs)), 3), rec_acc=round(float(np.mean(accs)), 3))
