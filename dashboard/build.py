"""Build dashboard/index.html from the committed V2 result tables, plus the V2/V3/V4 comparison tables.

Run from the repository root:  python3 dashboard/build.py
Reads only files under data/; writes dashboard/index.html (self-contained, data embedded).
"""
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R2 = ROOT / "data" / "results" / "v2"
R1 = ROOT / "data" / "results"
R4 = R1 / "v4"
P = ROOT / "data" / "processed"
HERE = Path(__file__).resolve().parent


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def multi_header(path):
    """Read a pandas multi-index CSV (3 header lines) into {name: {col_stat: value}}."""
    with open(path, newline="") as f:
        lines = list(csv.reader(f))
    cols, stats = lines[0], lines[1]
    keys = [f"{c}_{s}" for c, s in zip(cols, stats)]
    out = {}
    for line in lines[3:]:
        out[line[0]] = {k: float(v) for k, v in zip(keys[1:], line[1:])}
    return out


def r(x, n=4):
    return round(float(x), n)


# ---- dataset -------------------------------------------------------------
manifest = rows(P / "manifest.csv")
by_speaker = {m["speaker"]: m for m in manifest}
types = Counter(m["dementia type"] or "Comparison" for m in by_speaker.values())
dataset = {
    "recordings": len(manifest),
    "speakers": len(by_speaker),
    "dementia_speakers": sum(m["label"] == "1" for m in by_speaker.values()),
    "comparison_speakers": sum(m["label"] == "0" for m in by_speaker.values()),
    "dementia_recordings": sum(m["label"] == "1" for m in manifest),
    "comparison_recordings": sum(m["label"] == "0" for m in manifest),
    "types": [{"type": k, "n": v} for k, v in types.most_common() if k != "Comparison"],
}

# ---- models --------------------------------------------------------------
NAMES = {
    "V_joint": "FusionNet · all streams + ranking",
    "V_cls": "FusionNet · all streams, classification only",
    "V_audio": "FusionNet · WavLM + features",
    "V_text": "FusionNet · BERT + features",
    "V_feat": "FusionNet · features only",
    "B7_quality_RF": "Quality-only random forest",
    "B5_SVM": "SVM · handcrafted",
    "B4_RF": "Random forest · handcrafted",
    "B2_acoustic": "Logistic · acoustic",
    "B1_rule": "Rule baseline",
    "B6_GBM": "Gradient boosting · handcrafted",
    "B3_linguistic": "Logistic · linguistic",
}
verified = multi_header(R2 / "verified_summary.csv")
baselines = multi_header(R2 / "baseline_summary.csv")
models = []
for k, v in verified.items():
    models.append({"id": k, "name": NAMES[k], "family": "fusion", "auc": r(v["auc_mean"]), "auc_sd": r(v["auc_std"]),
                   "bac": r(v["bac_mean"]), "spk_auc": r(v["speaker_auc_mean"]), "spk_auc_sd": r(v["speaker_auc_std"])})
for k, v in baselines.items():
    models.append({"id": k, "name": NAMES[k], "family": "quality" if k == "B7_quality_RF" else "baseline",
                   "auc": r(v["auc_mean"]), "auc_sd": r(v["auc_std"]), "bac": r(v["bac_mean"]),
                   "spk_auc": None, "spk_auc_sd": None})

folds = defaultdict(list)
for x in rows(R2 / "verified_metrics.csv"):
    folds[x["experiment"]].append({"seed": int(x["seed"]), "fold": int(x["fold"]), "auc": r(x["auc"])})
for x in rows(R2 / "baseline_runs.csv"):
    folds[x["model"]].append({"seed": int(x["seed"]), "fold": int(x["fold"]), "auc": r(x["auc"])})

ensemble = [{"id": x["model"], "auc": r(x["auc"]), "low": r(x["low"]), "high": r(x["high"])}
            for x in rows(R2 / "ensemble_summary.csv")]
contrasts = [{k: (r(v) if k not in ("left", "right") else v) for k, v in x.items()}
             for x in rows(R2 / "ensemble_contrasts.csv")]

# ---- temporal ------------------------------------------------------------
temporal = [{"id": x["experiment"], "split": x["split"], "c": r(x["concordance"]), "low": r(x["low"]),
             "high": r(x["high"]), "n": int(x["n_speakers"])} for x in rows(R2 / "temporal_summary.csv")]
perm = rows(R2 / "temporal_permutation.csv")[0]

# ---- longitudinal --------------------------------------------------------
COMP = {"log_r": "Word rate", "log_a": "Delivery rate (pauses excluded)",
        "log_nonpause": "Share of time speaking", "log_duration": "Recording duration"}
rate = [{"id": x["component"], "name": COMP[x["component"]], "pct": r(x["percent"], 2),
         "low": r((2.718281828 ** float(x["low"]) - 1) * 100, 2),
         "high": r((2.718281828 ** float(x["high"]) - 1) * 100, 2), "p": r(x["p"]), "q": r(x["q"])}
        for x in rows(R2 / "rate_decomposition.csv")]

# ---- attribution ---------------------------------------------------------
family = [{"family": x["family"], "share": r(x["share"]), "low": r(x["share_low"]), "high": r(x["share_high"]),
           "n": int(x["n_features_max"])} for x in rows(R2 / "shap_family_summary.csv")]
shap = sorted(({"f": x["feature"], "v": r(x["mean_abs"], 5), "low": r(x["low"], 5), "high": r(x["high"], 5)}
               for x in rows(R2 / "shap_feature_summary.csv")), key=lambda d: -d["v"])[:15]

# ---- group effects (speaker-averaged, V1 analysis) ------------------------
groups = sorted(({"f": x["feature"], "g": r(x["hedges_g"]), "p": r(x["permutation_p"]),
                  "q": r(x["q_bh_37"]), "adj_p": r(x["adjusted_p"])}
                 for x in rows(R1 / "speaker_group_effects_v1.csv")), key=lambda d: -abs(d["g"]))[:14]

# ---- score associations ---------------------------------------------------
assoc = sorted(({"f": x["feature"], "rho": r(x["rho"]), "p": r(x["p"]), "partial": r(x["partial_rho_quality"])}
                for x in rows(R2 / "score_associations.csv") if x["partial_rho_quality"]), key=lambda d: -abs(d["rho"]))[:10]
quality_assoc = [{"f": x["feature"], "rho": r(x["rho"]), "p": r(x["p"])}
                 for x in rows(R2 / "score_associations.csv") if not x["partial_rho_quality"]]

# ---- states ----------------------------------------------------------------
ksel = Counter(int(x["k"]) for x in rows(R2 / "states_kselect.csv"))

# ---- verification ----------------------------------------------------------
checks = rows(R2 / "verification_checks.csv")
verification = {
    "fits": len(checks),
    "speaker_disjoint": sum(x["speaker_disjoint"] == "True" for x in checks),
    "reloaded": sum(x["checkpoint_reloaded"] == "True" for x in checks),
    "inner": sum(x["inner_fit_verified"] == "True" for x in checks),
    "outer": sum(x["outer_fit_verified"] == "True" for x in checks),
    "max_err": max(float(x["max_score_error"]) for x in checks),
}

# ---- per-speaker trajectories (V_joint, outer-test only, mean over seeds) --
order = {x["recording"]: int(x["rank"]) for x in rows(P / "recording_order.csv")}
scores = defaultdict(list)
for x in rows(R2 / "joint_normalized_scores.csv"):
    if x["experiment"] == "V_joint" and x["split"] == "test" and x["file"] in order:
        scores[x["file"]].append(float(x["percentile"]))
speakers = defaultdict(list)
file_speaker = {m["file"]: m["speaker"] for m in manifest}
for f, vals in scores.items():
    speakers[file_speaker[f]].append({"file": f, "rank": order[f], "pct": r(statistics.mean(vals)), "n": len(vals)})
trajectories = []
for s, pts in sorted(speakers.items()):
    pts.sort(key=lambda d: (d["rank"], d["file"]))
    if len({p["rank"] for p in pts}) < 2:
        continue
    m = by_speaker[s]
    anon_spk = f"Speaker P{len(trajectories) + 1:02d}"
    anon_pts = [
        {"file": f"{anon_spk} · Clip {idx_c}", "rank": p["rank"], "pct": p["pct"], "n": p["n"]}
        for idx_c, p in enumerate(pts, 1)
    ]
    trajectories.append({"speaker": anon_spk, "label": int(m["label"]), "type": m["dementia type"] or "Comparison",
                         "points": anon_pts})

# ---- versions (V2 / V3 / V4 comparison) -------------------------------------
VERSION_NAMES = {
    "B7_quality_RF": "Quality-only random forest", "V_joint": "FusionNet, joint", "V_cls": "FusionNet, classification only",
    "seg_fused": "Attention network, audio + text", "B_lr_wavlm": "WavLM probe, layers 4–9",
    "B_lr_wavlm_deconf_qual_demog": "WavLM probe, adjusted*",
    "ENS_4Foundation_audio_only": "4-encoder average", "WV3_MultiLayerSph_audio_only": "Whisper large-v3 head",
    "WV3_MultiLayerSph_qual_demog": "Whisper large-v3 head, adjusted*", "ENS_BlockSph_V4_qual_demog": "4-encoder ensemble, adjusted*",
}
versions = [{"id": x["model_id"], "version": x["version"], "name": VERSION_NAMES[x["model_id"]],
             "auc": r(x["rec_auc_mean"]), "auc_sd": r(x["rec_auc_sd"]), "spk_auc": r(x["spk_auc_mean"]), "spk_auc_sd": r(x["spk_auc_sd"]),
             "spk_acc": r(x["oof_spk_acc"]) if x["oof_spk_acc"] else None}
            for x in rows(R4 / "master_versioned_results_v2_v3_v4.csv") if x["model_id"] in VERSION_NAMES]
assert len(versions) == len(VERSION_NAMES), "a compared model is missing from the V4 master table"
BUCKETS = {"post_onset_0y": "After onset", "pre_onset_0_5y": "0–5 years before", "pre_onset_5_10y": "5–10 years before",
           "pre_onset_10_15y": "10–15 years before"}
boot = {x["bucket_code"]: x for x in rows(R4 / "year_bucket_bootstrap_v4.csv") if x["model_key"] == "V4_WV3_Sph_qd"}
buckets = [{"name": n, "n": int(boot[c]["n_dementia_speakers"]), "sens": r(boot[c]["spk_sens"]), "low": r(boot[c]["spk_sens_ci_low"]),
            "high": r(boot[c]["spk_sens_ci_high"]), "spec": r(boot[c]["spk_spec"]), "acc": r(boot[c]["spk_acc"]), "auc": r(boot[c]["spk_auc"])}
           for c, n in BUCKETS.items()]
ORDER_NAMES = {"V2_joint": "V2 FusionNet, joint", "V3_seg_joint": "V3 attention network, joint", "V3_B_lr_wavlm_logit_ref": "V3 WavLM probe",
               "V4_WV3_MultiLayerSph_qd": "V4 Whisper large-v3 head", "V4_ENS_BlockSph_qd": "V4 4-encoder ensemble"}
ordering = [{"id": x["model"], "name": ORDER_NAMES[x["model"]], "c": r(x["concordance"]), "low": r(x["ci_low"]), "high": r(x["ci_high"]),
             "p": r(x["perm_one_sided_p"]), "trained": x["prog_trained"] == "True", "n": int(x["n_speakers"])}
            for x in rows(R4 / "temporal_v2_v3_v4_comparison.csv") if x["model"] in ORDER_NAMES]

data = {
    "versions": versions, "buckets": buckets, "ordering": ordering,
    "dataset": dataset, "models": models, "folds": folds, "ensemble": ensemble, "contrasts": contrasts,
    "temporal": temporal, "perm": {"n": int(perm["n_speakers"]), "c": r(perm["concordance"]),
                                   "p": r(perm["one_sided_p"])},
    "rate": rate, "family": family, "shap": shap, "groups": groups, "assoc": assoc, "quality_assoc": quality_assoc,
    "ksel": [{"k": k, "n": n} for k, n in sorted(ksel.items())], "verification": verification,
    "trajectories": trajectories,
}

template = (HERE / "template.html").read_text(encoding="utf-8")
out = template.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
(HERE / "index.html").write_text(out, encoding="utf-8")
print(f"wrote {HERE / 'index.html'} ({len(out) // 1024} KB, {len(trajectories)} trajectories)")
