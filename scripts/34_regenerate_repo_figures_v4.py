"""Update repository figures/ directory with V2->V3->V4 SphericalBlockFusionNet progression and year-bucket plots.

Updates/creates:
  - figures/fig_model_comparison.png
  - figures/09_v4_multiencoder_progression.png / .pdf
  - figures/10_v4_year_bucket_accuracy.png / .pdf
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def build_model_progression_figures():
    v3_oof = pd.read_csv(ROOT / "data/results/v3/oof_predictions_v3.csv")
    v2_oof = pd.read_csv(ROOT / "data/results/v2/oof_predictions.csv")
    v2_base = pd.read_csv(ROOT / "data/results/v2/baseline_oof.csv")
    v4_sum = pd.read_csv(ROOT / "data/results/v4/summary_metrics_v4.csv")

    from sklearn.metrics import accuracy_score, roc_auc_score

    def oof_v23(df, col, mid):
        sub = df[df[col] == mid]
        rec = sub.groupby("file").agg(speaker=("speaker", "first"), y=("label", "first"), p=("group_prob", "mean"))
        spk = rec.groupby("speaker").agg(y=("y", "first"), p=("p", "mean"))
        return (
            float(accuracy_score(spk.y, spk.p >= 0.5) * 100.0),
            float(roc_auc_score(spk.y, spk.p) * 100.0),
            float(accuracy_score(rec.y, rec.p >= 0.5) * 100.0),
        )

    def oof_v4(mode, mid):
        r = v4_sum[(v4_sum["mode"] == mode) & (v4_sum["model"] == mid)].iloc[0]
        return float(r.oof_spk_acc * 100.0), float(r.oof_spk_auc * 100.0), float(r.oof_rec_acc * 100.0)

    items = [
        ("V2 Quality-only RF", *oof_v23(v2_base, "model", "B7_quality_RF"), "#64748B"),
        ("V2 FusionNet (Joint)", *oof_v23(v2_oof, "experiment", "V_joint"), "#D97706"),
        ("V3 SegNet Attention", *oof_v23(v3_oof, "experiment", "seg_fused"), "#3B82F6"),
        ("V3 WavLM Probe (L4–9)", *oof_v23(v3_oof, "experiment", "B_lr_wavlm"), "#0284C7"),
        ("V4 4-Enc Linear (Audio-Only)", *oof_v4("audio_only", "ENS_4Foundation"), "#0D9488"),
        ("V4 SphericalFusionNet (Audio-Only)", *oof_v4("audio_only", "SphericalFusionNet_WV3"), "#0F766E"),
        ("V4 WV3 Block-Sph Probe (Deconf.)", *oof_v4("qual_demog", "WV3_MultiLayerSph"), "#7C3AED"),
        ("V4 SphericalFusionNet (Deconf.)", *oof_v4("qual_demog", "SphericalFusionNet_WV3"), "#882255"),
    ]

    labels = [x[0] for x in items]
    spk_acc = np.array([x[1] for x in items])
    spk_auc = np.array([x[2] for x in items])
    rec_acc = np.array([x[3] for x in items])
    colors = [x[4] for x in items]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), sharey=True)
    y_pos = np.arange(len(items))

    ax1.axvline(50.0, color="#9CA3AF", linestyle=":", linewidth=1.0)
    bars1 = ax1.barh(y_pos, spk_acc, height=0.62, color=colors, alpha=0.90, edgecolor="#FFFFFF")
    for b, v, rv in zip(bars1, spk_acc, rec_acc):
        ax1.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.1f}% (rec {rv:.1f}%)", va="center", fontsize=8.3, fontweight="bold", color="#1E293B")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.9, fontweight="bold")
    ax1.set_xlim(40, 104)
    ax1.set_xlabel("5-Seed Held-Out Speaker Accuracy (%)")
    ax1.set_title("A. Speaker & Recording Accuracy Progression (V2 → V4)", loc="left", fontweight="bold")
    ax1.grid(axis="x", color="#E2E8F0", linewidth=0.6)
    ax1.set_axisbelow(True)

    ax2.axvline(50.0, color="#9CA3AF", linestyle=":", linewidth=1.0)
    bars2 = ax2.barh(y_pos, spk_auc, height=0.62, color=colors, alpha=0.90, edgecolor="#FFFFFF")
    for b, v in zip(bars2, spk_auc):
        ax2.text(v + 0.8, b.get_y() + b.get_height() / 2, f"0.{int(round(v*10)):03d}", va="center", fontsize=8.5, fontweight="bold", color="#1E293B")
    ax2.set_xlim(40, 98)
    ax2.set_xlabel("5-Seed Held-Out Speaker ROC-AUC (×100)")
    ax2.set_title("B. Speaker Discrimination Progression (ROC-AUC)", loc="left", fontweight="bold")
    ax2.grid(axis="x", color="#E2E8F0", linewidth=0.6)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(FIGS / "fig_model_comparison.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGS / "09_v4_multiencoder_progression.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGS / "09_v4_multiencoder_progression.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved figures/fig_model_comparison.png and figures/09_v4_multiencoder_progression.{png,pdf}")


def build_year_bucket_figure():
    b_df = pd.read_csv(ROOT / "data/results/v4/year_bucket_bootstrap_v4.csv")
    horizons = [
        ("pre_onset_10_15y", "10–15 y pre\n(25 dem spk)"),
        ("pre_onset_5_10y", "5–10 y pre\n(30 dem spk)"),
        ("pre_onset_0_5y", "0–5 y pre\n(37 dem spk)"),
        ("post_onset_0y", "Post-onset (0 y)\n(23 dem spk)"),
        ("full_cohort_all", "Full Cohort\n(80 dem spk)"),
    ]
    x = np.arange(len(horizons))
    width = 0.20

    models = [
        ("seg_fused", "V3 SegNet Attention", "#94A3B8", -1.5 * width),
        ("B_lr_wavlm", "V3 WavLM Probe", "#0284C7", -0.5 * width),
        ("V4_SphFusionNet_audio", "V4 SphericalFusionNet (Audio-Only)", "#0F766E", +0.5 * width),
        ("V4_SphFusionNet_qd", "V4 SphericalFusionNet (Deconfounded)", "#882255", +1.5 * width),
    ]

    fig, ax = plt.subplots(figsize=(10.3, 4.5))
    ax.axhline(50.0, color="#9CA3AF", linestyle=":", linewidth=1.0)
    ax.axvline(3.5, color="#CBD5E1", linestyle="--", linewidth=1.0)
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.6)
    ax.set_axisbelow(True)

    for mkey, lbl, col, offset in models:
        sub = b_df[b_df.model_key == mkey].set_index("bucket_code")
        vals = np.array([sub.loc[h[0], "spk_acc"] * 100.0 for h in horizons])
        lo = np.array([sub.loc[h[0], "spk_acc_ci_low"] * 100.0 for h in horizons])
        hi = np.array([sub.loc[h[0], "spk_acc_ci_high"] * 100.0 for h in horizons])
        bars = ax.bar(x + offset, vals, width=width * 0.92, color=col, alpha=0.92, label=lbl, edgecolor="#FFFFFF")
        ax.errorbar(x + offset, vals, yerr=[vals - lo, hi - vals], fmt="none", ecolor="#1E293B", elinewidth=0.9, capsize=2.5)
        for b, v, h_top in zip(bars, vals, hi):
            if "V4" in mkey:
                ax.text(b.get_x() + b.get_width() / 2, h_top + 0.9, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)

    ax.set_xticks(x)
    ax.set_xticklabels([h[1] for h in horizons], fontsize=9.2, fontweight="bold")
    ax.set_ylim(45, 101.0)
    ax.set_ylabel("Held-Out Speaker Accuracy (%, vs. 61 Controls)")
    ax.set_title("Held-Out Speaker Accuracy Across Time-Before-Symptom-Onset Year Buckets (V4 SphericalBlockFusionNet)", loc="left", fontweight="bold", pad=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.1)

    fig.tight_layout()
    fig.savefig(FIGS / "10_v4_year_bucket_accuracy.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGS / "10_v4_year_bucket_accuracy.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved figures/10_v4_year_bucket_accuracy.{png,pdf}")


if __name__ == "__main__":
    build_model_progression_figures()
    build_year_bucket_figure()
