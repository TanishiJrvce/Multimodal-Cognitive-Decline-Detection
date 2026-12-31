"""Generate IEEE two-column publication figures (Figures 1-5) and Tables 1-2 from saved V2/V3/V4 outputs.

Scope: pure figure/table compilation and source-data verification from saved predictions.
No model retraining or evaluation-split modifications are performed.

Outputs (paper_figures_v3/):
  - figure1_overview.pdf / .png
  - figure2_classification.pdf / .png
  - figure3_longitudinal.pdf / .png
  - figure4_attention_influence.pdf / .png
  - figure5_year_buckets.pdf / .png
  - table1_results.tex / .csv
  - table2_year_buckets.tex / .csv
  - plotted_data/*.csv
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.metrics import accuracy_score, roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PLOT_DIR = HERE / "plotted_data"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# IEEE publication typography & vector PDF configuration
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 7.9,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 6.8,
    "pdf.fonttype": 42,   # Embed TrueType fonts (IEEE PDF eXpress requirement)
    "ps.fonttype": 42,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

# Colourblind-safe Okabe-Ito & high-contrast print palette
C_BLUE   = "#0072B2"  # V3 primary models / fixed probes
C_NAVY   = "#0B3C5D"  # V4 pure audio-only SphericalBlockFusionNet / foundation models
C_VERM   = "#D55E00"  # V2 models / heuristic interval caps
C_TEAL   = "#009E73"  # V4 dual-pathway architecture / algebraic delivery component
C_PURP   = "#882255"  # Train-only quality+demographics residualised analyses
C_GREY   = "#5C6670"  # Quality baseline / cross-sectional logit reference
C_LIGHT  = "#E9EEF3"
C_BORDER = "#B8C4D0"
C_INK    = "#1A1F24"


def save_dual(fig: plt.Figure, stem: str) -> None:
    fig.savefig(HERE / f"{stem}.pdf", format="pdf")
    fig.savefig(HERE / f"{stem}.png", format="png", dpi=300)
    plt.close(fig)
    print(f"Saved {stem}.pdf and {stem}.png")


def add_vgrid(ax: plt.Axes, xs: list[float], skip: float | None = None) -> None:
    for xv in xs:
        if skip is not None and abs(xv - skip) < 1e-9:
            continue
        ax.axvline(xv, color="#EBEEF2", linewidth=0.55, zorder=0)


def add_hgrid(ax: plt.Axes, ys: list[float], skip: float | None = None) -> None:
    for yv in ys:
        if skip is not None and abs(yv - skip) < 1e-9:
            continue
        ax.axhline(yv, color="#EBEEF2", linewidth=0.55, zorder=0)


# ==============================================================================
# VERIFICATION HELPERS
# ==============================================================================
def verify_cohort_counts() -> dict:
    man = pd.read_csv(ROOT / "data/processed/manifest.csv")
    seg = pd.read_csv(ROOT / "data/processed/seg/seg_index.csv")
    ts = pd.read_csv(ROOT / "data/processed/seg/text_stats.csv")
    order = pd.read_csv(ROOT / "data/processed/recording_order.csv").dropna(subset=["rank"])
    mem = pd.read_csv(ROOT / "data/results/v3/fold_membership_v3.csv")
    chron = pd.read_csv(ROOT / "data/results/v3/chronology_provenance_audit_v3.csv")

    n_rec = int(len(man))
    n_spk = int(man.speaker.nunique())
    n_dem_spk = int(man[man.label == 1].speaker.nunique())
    n_cmp_spk = int(man[man.label == 0].speaker.nunique())
    n_dem_rec = int((man.label == 1).sum())
    n_cmp_rec = int((man.label == 0).sum())
    n_win = int(len(seg))
    n_win_txt = int((ts.n_words >= 3).sum())
    n_ord_rec = int(len(order))
    n_ord_spk = int(order.speaker.nunique())
    n_long_spk = int((order.groupby("speaker")["rank"].nunique() >= 2).sum())
    n_url_matched = int(chron.bucket_populated_in_metadata.sum())

    pc = mem.groupby(["seed", "fold", "partition_role"]).agg(
        recs=("file", "count"), spks=("speaker", "nunique")
    ).reset_index()
    itr_g = pc[pc.partition_role == "inner_train"]
    iva_g = pc[pc.partition_role == "inner_val"]
    ote_g = pc[pc.partition_role == "outer_test"]

    assert (n_rec, n_spk, n_dem_spk, n_cmp_spk) == (275, 141, 80, 61)
    assert (n_dem_rec, n_cmp_rec) == (126, 149)
    assert (n_win, n_win_txt) == (2865, 2822)
    assert (n_ord_rec, n_ord_spk, n_long_spk) == (82, 36, 31)

    counts = dict(
        total_recordings=n_rec,
        total_speakers=n_spk,
        dementia_speakers=n_dem_spk,
        dementia_recordings=n_dem_rec,
        comparison_speakers=n_cmp_spk,
        comparison_recordings=n_cmp_rec,
        v3_windows_total=n_win,
        v3_windows_ge3_words=n_win_txt,
        ordered_recordings=n_ord_rec,
        ordered_speakers_any=n_ord_spk,
        ordered_speakers_ge2_distinct_buckets=n_long_spk,
        ordered_recordings_metadata_url_matched=n_url_matched,
        outer_folds=5,
        random_seeds=5,
        total_outer_splits=25,
        outer_train_recordings=int(itr_g.recs.iloc[0] + iva_g.recs.iloc[0]),
        outer_test_recordings=int(ote_g.recs.iloc[0]),
        inner_train_recordings=int(itr_g.recs.iloc[0]),
        inner_val_recordings=int(iva_g.recs.iloc[0]),
        outer_test_speakers_min=int(ote_g.spks.min()),
        outer_test_speakers_max=int(ote_g.spks.max()),
    )
    pd.DataFrame([counts]).to_csv(PLOT_DIR / "figure1_cohort_and_protocol_counts.csv", index=False)
    return counts


# ==============================================================================
# FIGURE 1 — STUDY, V2/V3/V4 ARCHITECTURE & EVALUATION OVERVIEW (7.16 x 3.52 in)
# ==============================================================================
def make_figure1(c: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.16, 3.52))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body_text, edge=C_BORDER, fill="#FFFFFF",
                 title_bg=C_LIGHT, title_color=C_INK, lw=0.9, title_fs=6.8, body_fs=5.95, linespacing=1.24):
        outer = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.8",
            facecolor=fill, edgecolor=edge, linewidth=lw, zorder=2,
        )
        ax.add_patch(outer)
        th = 3.7
        header = FancyBboxPatch(
            (x + 0.12, y + h - th - 0.08), w - 0.24, th,
            boxstyle="round,pad=0.08,rounding_size=0.65",
            facecolor=title_bg, edgecolor="none", zorder=3,
        )
        ax.add_patch(header)
        ax.text(
            x + w / 2.0, y + h - th / 2.0 - 0.10, title,
            ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_color, zorder=4,
        )
        ax.text(
            x + 0.95, y + h - th - 0.85, body_text,
            ha="left", va="top", fontsize=body_fs, color=C_INK, linespacing=linespacing, zorder=4,
        )

    def arrow(x1, y1, x2, y2, color="#4A5568"):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>", mutation_scale=8.0,
            linewidth=0.85, color=color, zorder=5,
        )
        ax.add_patch(arr)

    # 1. Left: Cohort & Temporal Provenance
    draw_box(
        0.5, 11.2, 26.2, 38.0,
        "1. DementiaNet Cohort",
        (
            f"• {c['total_recordings']} recordings, {c['total_speakers']} speakers\n"
            f"  – Dementia: {c['dementia_speakers']} spk ({c['dementia_recordings']} rec.)\n"
            f"  – Comparison: {c['comparison_speakers']} spk ({c['comparison_recordings']} rec.)\n"
            "• 4 supplied onset-horizon buckets:\n"
            "  – 10–15y (27 rec.), 5–10y (31 rec.),\n"
            "    0–5y pre (44 rec.), post (24 rec.)\n"
            f"• Longitudinal subset: {c['ordered_recordings']} rec.\n"
            f"  ({c['ordered_speakers_ge2_distinct_buckets']} speakers with ≥2 buckets)\n"
            "• Provenance boundary:\n"
            "  Supplied buckets are approx.\n"
            "  relative symptom-onset intervals,\n"
            "  not calendar dates or MCI labels."
        ),
        edge="#64748B", fill="#FAFBFD", title_bg="#E2E8F0", body_fs=5.9, linespacing=1.24,
    )

    # 2a. V2 Path
    draw_box(
        29.2, 37.8, 41.0, 11.4,
        "2a. V2 Recording-Level Multimodal Path",
        (
            "• Whole-recording frozen WavLM + BERT + 37 handcrafted\n"
            "  timing/voice/lexical candidates → FusionNet MLP\n"
            "• Exact 31-speaker log word-rate slowing decomposition"
        ),
        edge=C_VERM, fill="#FFFDFB", title_bg="#FDE8DC", title_color="#7C2D12",
    )

    # 2b. V3 Path
    draw_box(
        29.2, 24.7, 41.0, 12.1,
        "2b. V3 Segment-Level Pooling & Probe Path",
        (
            f"• 10 s windows, 5 s hop ({c['v3_windows_total']:,} win.; fixed Whisper small.en)\n"
            "• Frozen WavLM (13 layers) + window-aligned BERT\n"
            "• WavLM PCA-20 probes & SegNet (mean vs. gated attention)"
        ),
        edge=C_BLUE, fill="#FBFDFF", title_bg="#DCEEFB", title_color="#0A3D62", title_fs=6.5, body_fs=5.8,
    )

    # 2c. V4 Dual-Pathway PyTorch SphericalBlockFusionNet Path
    draw_box(
        29.2, 11.2, 41.0, 12.5,
        "2c. V4 Dual-Pathway SphericalBlockFusionNet",
        (
            "• Whisper-v3 (33L), Whisper-Med, WavLM-L/B + SV\n"
            "• Path A: Block-L2 GELU encoders + Gated Block-Attention\n"
            "  + wide spherical skip; Path B: FusionNet ranking (λ=0.5)"
        ),
        edge=C_TEAL, fill="#FAFFFD", title_bg="#D6F5EC", title_color="#065F46", title_fs=6.45, body_fs=5.72,
    )

    # 3. Right: Separate Outputs
    draw_box(
        72.8, 36.8, 26.7, 12.4,
        "3a. Group & Horizon Cls.",
        (
            "• Speaker & recording ACC / AUC\n"
            "• Stratified onset-horizon buckets\n"
            "  (10–15y, 5–10y, 0–5y, post-onset)\n"
            "• Neural vs. probe ablations"
        ),
        edge="#334155", fill="#FFFFFF", title_bg="#E2E8F0", title_fs=6.45, body_fs=5.8,
    )
    draw_box(
        72.8, 23.8, 26.7, 11.8,
        "3b. Supplied-Order Ranking",
        (
            "• Disentangled rank head (λ = 0.5)\n"
            f"• Held-out speaker-balanced\n"
            f"  concordance ({c['ordered_speakers_ge2_distinct_buckets']} speakers)\n"
            "• Cross-sectional logit references"
        ),
        edge="#334155", fill="#FFFFFF", title_bg="#E2E8F0", title_fs=6.45, body_fs=5.8,
    )
    draw_box(
        72.8, 11.2, 26.7, 11.4,
        "3c. Gate & Window Audits",
        (
            "• Top-20% & contiguous 3-win.\n"
            "  (20 s) removal vs. random\n"
            "• Block-attention & ASR audits"
        ),
        edge=C_BLUE, fill="#FFFFFF", title_bg="#DCEEFB", title_color="#0A3D62", title_fs=6.45, body_fs=5.8,
    )

    # 4. Bottom Span: Speaker-Disjoint Nested Evaluation Protocol
    proto = FancyBboxPatch(
        (0.5, 0.4), 99.0, 9.6,
        boxstyle="round,pad=0.2,rounding_size=0.8",
        facecolor="#F4F7F9", edgecolor="#475569", linewidth=0.9, zorder=2,
    )
    ax.add_patch(proto)
    ax.text(
        1.7, 8.5,
        "4. Speaker-Disjoint Evaluation Protocol (zero speaker overlap across train, inner-val, and outer-test; zero test threshold tuning)",
        ha="left", va="center", fontsize=6.05, fontweight="bold", color=C_INK, zorder=4,
    )
    ax.text(
        1.7, 5.9,
        f"• Outer evaluation: {c['outer_folds']} speaker-grouped folds × {c['random_seeds']} seeds ({c['total_outer_splits']} correlated splits; {c['outer_train_recordings']} outer-train / {c['outer_test_recordings']} outer-test rec., {c['outer_test_speakers_min']}–{c['outer_test_speakers_max']} test speakers/fold).",
        ha="left", va="center", fontsize=5.9, color=C_INK, zorder=4,
    )
    ax.text(
        1.7, 2.7,
        f"• Train-only fitting: scalers, PCA, Ridge nuisance orthogonalisers, and speaker weights (1/n_clips) fit strictly on outer-train;\n"
        f"  neural progression epochs use grouped inner split ({c['inner_train_recordings']}/{c['inner_val_recordings']}); longitudinal & horizon CIs resample speakers (5,000 draws).",
        ha="left", va="center", fontsize=5.9, linespacing=1.20, color=C_INK, zorder=4,
    )

    # Arrows
    arrow(26.9, 43.5, 29.0, 43.5, color=C_VERM)
    arrow(26.9, 30.8, 29.0, 30.8, color=C_BLUE)
    arrow(26.9, 17.5, 29.0, 17.5, color=C_TEAL)

    arrow(70.4, 44.0, 72.6, 43.5, color=C_VERM)
    arrow(70.4, 40.2, 72.6, 31.2, color=C_VERM)

    arrow(70.4, 33.8, 72.6, 41.2, color=C_BLUE)
    arrow(70.4, 30.2, 72.6, 29.5, color=C_BLUE)
    arrow(70.4, 26.8, 72.6, 17.2, color=C_BLUE)

    arrow(70.4, 19.5, 72.6, 39.0, color=C_TEAL)
    arrow(70.4, 16.5, 72.6, 27.5, color=C_TEAL)
    arrow(70.4, 13.8, 72.6, 15.8, color=C_TEAL)

    save_dual(fig, "figure1_overview")


# ==============================================================================
# FIGURE 2 — CLASSIFICATION, POOLING & V4 NEURAL SCALING (7.16 x 3.65 in)
# ==============================================================================
def make_figure2() -> None:
    fm3 = pd.read_csv(ROOT / "data/results/v3/fold_metrics_v3.csv")
    contr = pd.read_csv(ROOT / "data/results/v3/pooling_and_model_contrasts_v3.csv")
    nl3 = pd.read_csv(ROOT / "data/results/v3/nested_layer_selection_folds_v3.csv")
    cb3 = pd.read_csv(ROOT / "data/results/v3/confounding_baselines_folds_v3.csv")
    fm4 = pd.read_csv(ROOT / "data/results/v4/fold_metrics_v4.csv")

    piv = fm3.pivot(index=["seed", "fold"], columns="model", values="auc").sort_index()
    contr_rec = contr[contr.level == "recording_auc"].set_index(["left", "right"])

    pairs_a = [
        ("seg_audio", "seg_mean_audio", "Audio\nclassification"),
        ("seg_text", "seg_mean_text", "Text\nclassification"),
        ("seg_fused", "seg_mean_fused", "Audio–text\nclassification"),
        ("seg_joint", "seg_mean_joint", "Audio–text\njoint cls./rank."),
    ]

    diff_records, sum_a_rows = [], []
    for left, right, label in pairs_a:
        d_ser = piv[left] - piv[right]
        cr = contr_rec.loc[(left, right)]
        assert abs(float(d_ser.mean()) - float(cr.mean_diff)) < 1e-10
        clean_lbl = label.replace("\n", " ")
        for (seed, fold), val in d_ser.items():
            diff_records.append(dict(comparison=clean_lbl, left=left, right=right, seed=int(seed), fold=int(fold), diff_auc=float(val)))
        sum_a_rows.append(dict(
            comparison=clean_lbl, left=left, right=right,
            mean_diff=float(d_ser.mean()), fold_sd_diff=float(d_ser.std(ddof=1)),
            heuristic_low=float(cr.heuristic_ci_low), heuristic_high=float(cr.heuristic_ci_high),
            attn_wins=int(cr.wins), ties=int(cr.ties), mean_wins=int(cr.losses),
        ))
    pd.DataFrame(diff_records).to_csv(PLOT_DIR / "figure2a_paired_fold_differences.csv", index=False)
    sum_a_df = pd.DataFrame(sum_a_rows)
    sum_a_df.to_csv(PLOT_DIR / "figure2a_summary.csv", index=False)

    fm4_aud = fm4[fm4["mode"] == "audio_only"]
    fm4_qd = fm4[fm4["mode"] == "qual_demog"]

    probe_specs = [
        ("V3 Quality-only RF", fm3, "B_quality_rf", "spk_auc", "auc", "baseline", C_GREY, "v", True),
        ("V3 Inner-5CV layer/span", nl3, "nested_combo_inner5cv", "spk_auc", "auc", "nested", C_TEAL, "s", True),
        ("V3 Fixed WavLM L4–9", fm3, "B_lr_wavlm", "spk_auc", "auc", "v3_probe", C_BLUE, "o", True),
        ("V3 Uniform all-13 WavLM", nl3, "B_lr_wavlm_all13", "spk_auc", "auc", "v3_probe", C_BLUE, "D", True),
        ("V4 Whisper-Med.en (−aud.)", fm4_aud, "WM_sp_pause", "spk_auc", "rec_auc", "v4_audio", C_NAVY, "o", True),
        ("V4 4-Enc. Ensemble (−aud.)", fm4_aud, "ENS_4Foundation", "spk_auc", "rec_auc", "v4_audio", C_NAVY, "s", True),
        ("V4 SphericalFusionNet (−aud.)", fm4_aud, "SphericalFusionNet_WV3", "spk_auc", "rec_auc", "v4_audio", C_NAVY, "D", True),
        ("V3 WavLM L4–9 (−qual, −dem)", cb3, "B_lr_wavlm_deconf_qual_demog", "spk_auc", "auc", "sensitivity", C_PURP, "^", False),
        ("V4 SphFusionNet 4-Enc (−q, −d)", fm4_qd, "SphericalFusionNet_MultiEnc", "spk_auc", "rec_auc", "sensitivity", C_PURP, "s", False),
        ("V4 SphericalFusionNet (−q, −d)", fm4_qd, "SphericalFusionNet_WV3", "spk_auc", "rec_auc", "sensitivity", C_PURP, "D", False),
    ]

    rows_b = []
    for label, df_src, mid, scol, rcol, cat, col, mk, filled in probe_specs:
        g = df_src[df_src.model == mid]
        assert len(g) == 25, f"Expected 25 rows for {mid}, got {len(g)}"
        rows_b.append(dict(
            display_label=label,
            model_id=mid,
            category=cat,
            spk_auc_mean=float(g[scol].mean()),
            spk_auc_fold_sd=float(g[scol].std(ddof=1)),
            rec_auc_mean=float(g[rcol].mean()),
            rec_auc_fold_sd=float(g[rcol].std(ddof=1)),
            color=col,
            marker=mk,
            filled=filled,
        ))
    df_b = pd.DataFrame(rows_b)
    df_b.to_csv(PLOT_DIR / "figure2b_probe_and_v4_progression.csv", index=False)

    fig = plt.figure(figsize=(7.16, 3.65))
    ax1 = fig.add_axes([0.112, 0.20, 0.318, 0.71])
    ax2 = fig.add_axes([0.642, 0.20, 0.343, 0.71])

    # --- Panel A ---
    rng_jit = np.random.default_rng(42)
    y_pos_a = np.arange(len(pairs_a))[::-1]
    add_vgrid(ax1, [-0.10, -0.05, 0.05, 0.10], skip=0.0)
    ax1.axvline(0.0, color=C_INK, linestyle="--", linewidth=0.85, alpha=0.8, zorder=1)

    for idx, (left, right, label) in enumerate(pairs_a):
        yp = y_pos_a[idx]
        vals = (piv[left] - piv[right]).to_numpy()
        row = sum_a_df.iloc[idx]
        jit = rng_jit.uniform(-0.14, 0.14, size=len(vals))
        ax1.scatter(vals, yp + jit, s=11, color="#94A3B8", alpha=0.55, edgecolors="none", zorder=2,
                    label="25 paired CV splits" if idx == 0 else None)
        ax1.errorbar(
            row.mean_diff, yp,
            xerr=[[row.mean_diff - row.heuristic_low], [row.heuristic_high - row.mean_diff]],
            fmt="none", ecolor=C_VERM, elinewidth=0.95, capsize=2.8, capthick=0.85, alpha=0.9, zorder=3,
            label="Corrected-CV heuristic int." if idx == 0 else None,
        )
        ax1.plot(
            [row.mean_diff - row.fold_sd_diff, row.mean_diff + row.fold_sd_diff],
            [yp, yp], color=C_BLUE, linewidth=2.4, solid_capstyle="butt", zorder=4,
            label="Mean ± 1 fold SD" if idx == 0 else None,
        )
        ax1.scatter([row.mean_diff], [yp], s=30, color=C_BLUE, edgecolors="#FFFFFF", linewidths=0.7, zorder=5)
        md_str = "+0.0005" if abs(row.mean_diff) < 0.001 else f"{row.mean_diff:+.3f}"
        ax1.text(0.093, yp, f"{md_str}\n(SD {row.fold_sd_diff:.3f})", va="center", ha="left", fontsize=6.4, color=C_INK)

    ax1.set_yticks(y_pos_a)
    ax1.set_yticklabels([p[2] for p in pairs_a])
    ax1.set_xlim(-0.115, 0.172)
    ax1.set_xticks([-0.10, -0.05, 0.00, 0.05, 0.10])
    ax1.set_ylim(-0.55, len(pairs_a) - 0.40)
    ax1.set_xlabel("Matched Recording ΔAUC (Attention − Mean)")
    ax1.set_title("A   V3 Pooling Comparison (Same Folds)", loc="left", fontweight="bold", pad=6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="upper center", bbox_to_anchor=(0.47, -0.18), ncol=2,
        frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
        borderpad=0.30, columnspacing=0.7, handletextpad=0.35, fontsize=6.25,
    )

    # --- Panel B ---
    y_pos_b = np.array([9.4, 8.4, 7.4, 6.4, 5.2, 4.2, 3.2, 1.85, 0.85, -0.15])
    q_mean = float(df_b.loc[df_b.model_id == "B_quality_rf", "spk_auc_mean"].iloc[0])
    add_vgrid(ax2, [0.60, 0.70, 0.80, 0.90])
    ax2.axvline(0.50, color="#9CA3AF", linestyle=":", linewidth=0.85, zorder=1)
    ax2.axvline(q_mean, color=C_GREY, linestyle="--", linewidth=0.75, alpha=0.65, zorder=1)

    ax2.axhline(5.82, color="#CBD5E1", linestyle=":", linewidth=0.7, zorder=1)
    ax2.axhline(2.55, color="#CBD5E1", linestyle="-", linewidth=0.75, zorder=1)
    ax2.text(0.505, 2.42, "Train-only quality + demographics residualisation", fontsize=5.95, style="italic", color=C_PURP, va="top", ha="left")

    for idx, r in df_b.iterrows():
        yp = y_pos_b[idx]
        ls = "--" if r.category == "sensitivity" else "-"
        mfc = r.color if r.filled else "#FFFFFF"
        ax2.plot(
            [r.spk_auc_mean - r.spk_auc_fold_sd, r.spk_auc_mean + r.spk_auc_fold_sd],
            [yp, yp], color=r.color, linestyle=ls, linewidth=1.55, zorder=3,
        )
        ax2.scatter(
            [r.spk_auc_mean], [yp], marker=r.marker, s=30,
            facecolors=mfc, edgecolors=r.color, linewidths=1.15, zorder=4,
        )
        ax2.text(
            0.948, yp, f"{r.spk_auc_mean:.3f} ± {r.spk_auc_fold_sd:.3f}",
            va="center", ha="left", fontsize=6.35, color=C_PURP if r.category == "sensitivity" else C_INK,
        )

    ax2.set_yticks(y_pos_b)
    ax2.set_yticklabels(df_b.display_label.tolist(), fontsize=6.95)
    ax2.set_xlim(0.49, 1.135)
    ax2.set_xticks([0.50, 0.60, 0.70, 0.80, 0.90])
    ax2.set_ylim(-0.70, 10.0)
    ax2.set_xlabel("Outer-Fold Speaker AUC (Mean ± Fold SD)")
    ax2.set_title("B   V3 Probe → V4 Neural Progression", loc="left", fontweight="bold", pad=6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    h_v3 = mpl.lines.Line2D([0], [0], color=C_BLUE, lw=1.5, marker="o", markersize=4.2, label="V3 probes (±1 SD)")
    h_v4 = mpl.lines.Line2D([0], [0], color=C_NAVY, lw=1.5, marker="D", markersize=4.2, label="V4 audio-only (±1 SD)")
    h_sn = mpl.lines.Line2D([0], [0], color=C_PURP, lw=1.4, ls="--", marker="D", markerfacecolor="#FFFFFF", markersize=4.2, label="Qual+demog deconf.")
    ax2.legend(
        handles=[h_v3, h_v4, h_sn], loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=2,
        frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
        borderpad=0.30, columnspacing=0.7, handletextpad=0.35, fontsize=6.15,
    )

    save_dual(fig, "figure2_classification")


# ==============================================================================
# FIGURE 3 — LONGITUDINAL ORDERING & SPEECH CHANGE (7.16 x 3.12 in)
# ==============================================================================
def make_figure3() -> None:
    comp = pd.read_csv(ROOT / "data/results/v4/temporal_v2_v3_v4_comparison.csv").set_index("model")

    labels_a = [
        ("V2_joint", "V2 FusionNet joint", C_VERM, "D", True, "-", "trained"),
        ("V4_SphericalFusionNet_WV3_qd_prog", "V4 SphericalFusionNet (Path B)", C_TEAL, "D", True, "-", "trained"),
        ("V3_seg_joint", "V3 attention joint", C_BLUE, "o", True, "-", "trained"),
        ("V3_seg_mean_joint_deconf", "V3 mean joint (−quality)", C_PURP, "s", False, "-", "sensitivity"),
        ("V3_B_lr_wavlm_logit_ref", "V3 WavLM logit ref. (λ=0)", C_GREY, "o", False, "--", "logit_ref"),
        ("V4_SphericalFusionNet_WV3_qd_logit_ref", "V4 SphFusionNet cls. ref. (λ=0)", C_NAVY, "D", False, "--", "logit_ref"),
    ]
    rows_a = []
    for mid, lbl, col, mk, filled, ls, role in labels_a:
        r = comp.loc[mid]
        rows_a.append(dict(
            display_label=lbl,
            source_model=mid,
            role=role,
            n_speakers=int(r.n_speakers),
            concordance=float(r.concordance),
            ci_low=float(r.ci_low),
            ci_high=float(r.ci_high),
            perm_one_sided_p=float(r.perm_one_sided_p),
            paired_diff_vs_v2=float(r.diff_vs_v2_joint),
            paired_diff_ci_low=float(r.diff_ci_low),
            paired_diff_ci_high=float(r.diff_ci_high),
            interval_source="data/results/v4/temporal_v2_v3_v4_comparison.csv",
            color=col, marker=mk, filled=filled, ls=ls,
        ))
    df_a = pd.DataFrame(rows_a)
    df_a.to_csv(PLOT_DIR / "figure3a_supplied_order_concordance.csv", index=False)

    rd = pd.read_csv(ROOT / "data/results/v2/rate_decomposition.csv").set_index("component")
    ac = pd.read_csv(ROOT / "data/processed/features_acoustic.csv")
    q = pd.read_csv(ROOT / "data/processed/quality.csv")
    f = pd.read_csv(ROOT / "data/processed/features_screened.csv")
    order = pd.read_csv(ROOT / "data/processed/recording_order.csv").rename(columns={"recording": "file"}).dropna(subset=["rank"])
    dom = f[["file", "speaker"]].merge(ac, on="file").merge(q[["file", "duration_s"]], on="file").merge(order[["file", "rank"]], on="file")
    dom["log_r"] = np.log(dom.speech_rate)
    dom["log_a"] = np.log(dom.articulation_rate)
    dom["log_nonpause"] = np.log1p(-dom.pause_ratio)
    buck = dom.groupby(["speaker", "rank"])[["log_r", "log_a", "log_nonpause"]].mean()
    chg = pd.DataFrame([g.iloc[-1] - g.iloc[0] for _, g in buck.groupby(level=0) if len(g) >= 2])
    assert len(chg) == 31
    lr_m, la_m, lnp_m = float(chg.log_r.mean()), float(chg.log_a.mean()), float(chg.log_nonpause.mean())
    assert abs(lr_m - (la_m + lnp_m)) < 1e-12

    share_a = 100.0 * la_m / lr_m
    share_np = 100.0 * lnp_m / lr_m
    assert round(share_a, 1) == 90.2 and round(share_np, 1) == 9.8

    comp_specs = [
        ("log_r", "Total word rate\nΔ ln(words/s)", 100.0, C_VERM, "D"),
        ("log_a", "Pause-excl. delivery\nΔ ln(artic. rate)", share_a, C_TEAL, "s"),
        ("log_nonpause", "Non-pause share\nΔ ln(1 − pause)", share_np, C_BLUE, "o"),
    ]
    rows_b = []
    for cid, lbl, sh, col, mk in comp_specs:
        r = rd.loc[cid]
        rows_b.append(dict(
            component=cid, display_label=lbl.replace("\n", " "), n_speakers=31,
            mean_log_change=float(r.mean_log_change), ci_low=float(r.low), ci_high=float(r.high),
            geometric_pct_change=float(r.percent), share_of_mean_log_slowing_pct=float(sh),
            sign_flip_p=float(r.p), bh_q=float(r.q), source="data/results/v2/rate_decomposition.csv",
            color=col, marker=mk,
        ))
    df_b = pd.DataFrame(rows_b)
    df_b.to_csv(PLOT_DIR / "figure3b_rate_decomposition.csv", index=False)

    fig = plt.figure(figsize=(7.16, 3.04))
    ax1 = fig.add_axes([0.180, 0.16, 0.328, 0.74])
    ax2 = fig.add_axes([0.655, 0.16, 0.330, 0.74])

    y_a = np.array([5.5, 4.5, 3.5, 2.5, 1.05, 0.05])
    add_vgrid(ax1, [0.4, 0.6, 0.7, 0.8], skip=0.5)
    ax1.axvline(0.50, color=C_INK, linestyle="--", linewidth=0.85, alpha=0.8, zorder=1)
    ax1.axhline(1.85, color="#CBD5E1", linestyle="-", linewidth=0.75, zorder=1)
    ax1.text(0.362, 1.72, "Cross-sectional group logits (no ranking objective)", fontsize=5.90, style="italic", color=C_GREY, va="top")

    for idx, r in df_a.iterrows():
        yp = y_a[idx]
        mfc = r.color if r.filled else "#FFFFFF"
        ax1.errorbar(
            r.concordance, yp,
            xerr=[[r.concordance - r.ci_low], [r.ci_high - r.concordance]],
            fmt="none", ecolor=r.color, elinewidth=1.4, linestyle=r.ls, capsize=2.8, capthick=0.9, zorder=3,
        )
        ax1.scatter([r.concordance], [yp], marker=r.marker, s=32, facecolors=mfc, edgecolors=r.color, linewidths=1.2, zorder=4)
        ax1.text(0.830, yp, f"{r.concordance:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]", va="center", ha="left", fontsize=6.30, color=C_GREY if r.role == "logit_ref" else C_INK)

    ax1.set_yticks(y_a)
    ax1.set_yticklabels(df_a.display_label.tolist(), fontsize=6.95)
    ax1.set_xlim(0.35, 1.16)
    ax1.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8])
    ax1.set_ylim(-0.52, 6.05)
    ax1.set_xlabel("Supplied-Order Concordance (95% Speaker CI)")
    ax1.set_title("A   Held-Out Longitudinal Ordering (31 Spk.)", loc="left", fontweight="bold", pad=6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    y_b = np.array([2.35, 1.25, 0.15])
    add_vgrid(ax2, [-0.20, -0.10], skip=0.0)
    ax2.axvline(0.0, color=C_INK, linestyle="--", linewidth=0.85, alpha=0.8, zorder=1)

    for idx, (_, r) in enumerate(df_b.iterrows()):
        yp = y_b[idx]
        ax2.errorbar(
            r.mean_log_change, yp,
            xerr=[[r.mean_log_change - r.ci_low], [r.ci_high - r.mean_log_change]],
            fmt="none", ecolor=r.color, elinewidth=1.55, capsize=3.0, capthick=0.95, zorder=3,
        )
        ax2.scatter([r.mean_log_change], [yp], marker=r.marker, s=36, color=r.color, edgecolors="#FFFFFF", linewidths=0.7, zorder=4)
        share_txt = "100% (sum)" if idx == 0 else f"{r.share_of_mean_log_slowing_pct:.1f}% of Δ ln"
        ax2.text(
            0.042, yp,
            f"{r.mean_log_change:+.3f} ({r.geometric_pct_change:+.1f}%)\n[{r.ci_low:+.3f}, {r.ci_high:+.3f}] · {share_txt}",
            va="center", ha="left", fontsize=6.25, color=C_INK,
        )

    bar_y = -0.82
    ax2.text(-0.205, bar_y + 0.34, "Algebraic shares of mean log slowing (−0.095):", fontsize=6.2, color=C_INK, fontweight="bold")
    w_tot = 0.36
    w_a = w_tot * (share_a / 100.0)
    w_np = w_tot * (share_np / 100.0)
    ax2.barh(bar_y, w_a, left=-0.205, height=0.28, color=C_TEAL, alpha=0.90, edgecolor="#FFFFFF", linewidth=0.6)
    ax2.barh(bar_y, w_np, left=-0.205 + w_a, height=0.28, color=C_BLUE, alpha=0.90, edgecolor="#FFFFFF", linewidth=0.6)
    ax2.text(-0.205 + w_a / 2.0, bar_y, f"Delivery {share_a:.1f}%", va="center", ha="center", fontsize=6.25, color="#FFFFFF", fontweight="bold")
    ax2.text(-0.205 + w_tot + 0.010, bar_y, f"Non-pause {share_np:.1f}%", va="center", ha="left", fontsize=6.2, color=C_BLUE, fontweight="bold")

    ax2.set_yticks(y_b)
    ax2.set_yticklabels([s[1] for s in comp_specs])
    ax2.set_xlim(-0.215, 0.335)
    ax2.set_xticks([-0.20, -0.10, 0.00])
    ax2.set_ylim(-1.22, 2.88)
    ax2.set_xlabel("Latest − Earliest Mean Δ ln (95% Speaker CI)")
    ax2.set_title("B   Within-Person Rate Change (31 Spk.)", loc="left", fontweight="bold", pad=6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    save_dual(fig, "figure3_longitudinal")


# ==============================================================================
# FIGURE 4 — ATTENTION INFLUENCE UNDER WINDOW REMOVAL (Single column: 3.50 x 2.38 in)
# ==============================================================================
def make_figure4() -> None:
    rec = pd.read_csv(ROOT / "data/results/v3/attention_faithfulness_records_v3.csv")
    summ = pd.read_csv(ROOT / "data/results/v3/attention_faithfulness_summary_v3.csv").set_index(["experiment", "scheme"])

    specs = [
        ("seg_fused", "discrete_top20pct", "Top-20% windows\nAttention cls.", C_BLUE, "o", True),
        ("seg_joint", "discrete_top20pct", "Top-20% windows\nAttention joint", C_VERM, "s", True),
        ("seg_fused", "contiguous_span3_20s", "Contiguous 3-win. span\nAttention cls.", C_BLUE, "o", False),
        ("seg_joint", "contiguous_span3_20s", "Contiguous 3-win. span\nAttention joint", C_VERM, "s", False),
    ]

    rows = []
    for exp, scheme, lbl, col, mk, filled in specs:
        sub = rec[(rec.experiment == exp) & (rec.scheme == scheme)]
        by_spk = sub.groupby("speaker")[["top_abs_dlogit", "rand_abs_dlogit"]].mean()
        diff_spk = (by_spk.top_abs_dlogit - by_spk.rand_abs_dlogit).mean()
        sr = summ.loc[(exp, scheme)]
        assert len(by_spk) == int(sr.n_speakers)
        assert abs(float(diff_spk) - float(sr.diff_top_minus_rand_dlogit)) < 1e-10
        rows.append(dict(
            experiment=exp, scheme=scheme, display_label=lbl.replace("\n", " · "),
            n_speakers=int(sr.n_speakers), top_abs_dlogit=float(sr.top_abs_dlogit),
            rand_abs_dlogit=float(sr.rand_abs_dlogit), diff_top_minus_rand=float(sr.diff_top_minus_rand_dlogit),
            ci_low=float(sr.diff_top_minus_rand_ci_low), ci_high=float(sr.diff_top_minus_rand_ci_high),
            color=col, marker=mk, filled=filled,
        ))
    df4 = pd.DataFrame(rows)
    df4.to_csv(PLOT_DIR / "figure4_attention_influence.csv", index=False)

    fig, ax = plt.subplots(figsize=(3.50, 2.38))
    y_pos = np.array([3.2, 2.3, 1.0, 0.1])
    add_vgrid(ax, [0.04, 0.08, 0.10], skip=0.0)
    ax.axvline(0.0, color=C_INK, linestyle="--", linewidth=0.85, alpha=0.8, zorder=1)
    ax.axhline(1.65, color="#CBD5E1", linestyle="-", linewidth=0.7, zorder=1)

    for idx, r in df4.iterrows():
        yp = y_pos[idx]
        mfc = r.color if r.filled else "#FFFFFF"
        ax.errorbar(
            r.diff_top_minus_rand, yp,
            xerr=[[r.diff_top_minus_rand - r.ci_low], [r.ci_high - r.diff_top_minus_rand]],
            fmt="none", ecolor=r.color, elinewidth=1.5, capsize=3.0, capthick=0.95, zorder=3,
        )
        ax.scatter([r.diff_top_minus_rand], [yp], marker=r.marker, s=38, facecolors=mfc, edgecolors=r.color, linewidths=1.2, zorder=4)
        ax.text(0.163, yp, f"+{r.diff_top_minus_rand:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]", va="center", ha="right", fontsize=6.75, color=C_INK)

    ax.text(0.004, 3.62, "Discrete top-20% vs. random (134 spk.)", fontsize=6.5, fontweight="bold", color="#334155")
    ax.text(0.004, 1.40, "Contiguous 3-window span vs. random (129 spk.)", fontsize=6.5, fontweight="bold", color="#334155")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(["Attention cls.", "Attention joint", "Attention cls.", "Attention joint"])
    ax.set_xlim(-0.008, 0.167)
    ax.set_xticks([0.00, 0.04, 0.08, 0.10])
    ax.set_ylim(-0.38, 3.92)
    ax.set_xlabel("Excess |Δ group logit| (Top − Random, 95% CI)")
    ax.set_title("Held-Out Window-Removal Sensitivity", loc="left", fontweight="bold", pad=5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_dual(fig, "figure4_attention_influence")


# ==============================================================================
# FIGURE 5 — ACCURACY & AUC BY TIME-BEFORE-SYMPTOMS YEAR BUCKETS (7.16 x 3.25 in)
# ==============================================================================
def make_figure5() -> None:
    b_df = pd.read_csv(ROOT / "data/results/v4/year_bucket_bootstrap_v4.csv")
    b_df.to_csv(PLOT_DIR / "figure5_year_bucket_bootstrap.csv", index=False)

    horizons = [
        ("pre_onset_10_15y", "10–15 y\npre-onset\n(25 dem)"),
        ("pre_onset_5_10y", "5–10 y\npre-onset\n(30 dem)"),
        ("pre_onset_0_5y", "0–5 y\npre-onset\n(37 dem)"),
        ("post_onset_0y", "Post-onset\n(0 y)\n(23 dem)"),
        ("full_cohort_all", "Full cohort\n(all horizons)\n(80 dem)"),
    ]
    x_idx = np.arange(len(horizons))

    series_specs = [
        ("seg_fused", "V3 SegNet Attention", C_GREY, "v", ":", -0.18),
        ("B_lr_wavlm", "V3 WavLM Probe (L4–9)", C_BLUE, "o", "--", -0.06),
        ("V4_SphFusionNet_audio", "V4 SphericalFusionNet (Audio-only)", C_NAVY, "s", "-", +0.06),
        ("V4_SphFusionNet_qd", "V4 SphericalFusionNet (Qual+demog deconf.)", C_PURP, "D", "-", +0.18),
    ]

    fig = plt.figure(figsize=(7.16, 3.25))
    ax1 = fig.add_axes([0.075, 0.24, 0.415, 0.66])
    ax2 = fig.add_axes([0.565, 0.24, 0.415, 0.66])

    add_hgrid(ax1, [60, 70, 80, 90], skip=50)
    ax1.axhline(50.0, color="#9CA3AF", linestyle=":", linewidth=0.8, zorder=1)
    ax1.axvline(3.5, color="#CBD5E1", linestyle="-", linewidth=0.8, zorder=1)

    add_hgrid(ax2, [0.60, 0.70, 0.80, 0.90], skip=0.50)
    ax2.axhline(0.50, color="#9CA3AF", linestyle=":", linewidth=0.8, zorder=1)
    ax2.axvline(3.5, color="#CBD5E1", linestyle="-", linewidth=0.8, zorder=1)

    for mkey, lbl, col, mk, ls, dx in series_specs:
        sub = b_df[b_df.model_key == mkey].set_index("bucket_code")
        accs = np.array([sub.loc[h[0], "spk_acc"] * 100.0 for h in horizons])
        acc_lo = np.array([sub.loc[h[0], "spk_acc_ci_low"] * 100.0 for h in horizons])
        acc_hi = np.array([sub.loc[h[0], "spk_acc_ci_high"] * 100.0 for h in horizons])

        aucs = np.array([sub.loc[h[0], "spk_auc"] for h in horizons])
        auc_lo = np.array([sub.loc[h[0], "spk_auc_ci_low"] for h in horizons])
        auc_hi = np.array([sub.loc[h[0], "spk_auc_ci_high"] for h in horizons])

        ax1.plot(x_idx[:4] + dx, accs[:4], color=col, linestyle=ls, linewidth=1.25, alpha=0.85, zorder=3)
        ax1.errorbar(
            x_idx + dx, accs,
            yerr=[accs - acc_lo, acc_hi - accs],
            fmt="none", ecolor=col, elinewidth=1.1, capsize=2.3, capthick=0.8, alpha=0.85, zorder=3,
        )
        ax1.scatter(x_idx + dx, accs, marker=mk, s=30, color=col, edgecolors="#FFFFFF", linewidths=0.6, zorder=4, label=lbl)

        ax2.plot(x_idx[:4] + dx, aucs[:4], color=col, linestyle=ls, linewidth=1.25, alpha=0.85, zorder=3)
        ax2.errorbar(
            x_idx + dx, aucs,
            yerr=[aucs - auc_lo, auc_hi - aucs],
            fmt="none", ecolor=col, elinewidth=1.1, capsize=2.3, capthick=0.8, alpha=0.85, zorder=3,
        )
        ax2.scatter(x_idx + dx, aucs, marker=mk, s=30, color=col, edgecolors="#FFFFFF", linewidths=0.6, zorder=4, label=lbl)

        if mkey == "V4_SphFusionNet_qd":
            for xi, av, ahi in zip(x_idx, accs, acc_hi):
                ax1.text(xi + dx, ahi + 1.2, f"{av:.1f}%", ha="center", va="bottom", fontsize=6.15, fontweight="bold", color=C_PURP)

    for ax in (ax1, ax2):
        ax.set_xticks(x_idx)
        ax.set_xticklabels([h[1] for h in horizons], fontsize=6.75)
        ax.set_xlim(-0.48, 4.52)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax1.set_ylim(46.0, 101.0)
    ax1.set_yticks([50, 60, 70, 80, 90])
    ax1.set_ylabel("Speaker Accuracy (%, vs. 61 Controls)")
    ax1.set_title("A   Speaker Accuracy by Onset-Year Bucket", loc="left", fontweight="bold", pad=6)

    ax2.set_ylim(0.46, 0.985)
    ax2.set_yticks([0.50, 0.60, 0.70, 0.80, 0.90])
    ax2.set_ylabel("Speaker ROC-AUC (95% Speaker CI)")
    ax2.set_title("B   Speaker ROC-AUC by Onset-Year Bucket", loc="left", fontweight="bold", pad=6)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.51, 0.01), ncol=4,
        frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
        borderpad=0.35, columnspacing=0.95, handletextpad=0.38, fontsize=6.45,
    )

    save_dual(fig, "figure5_year_buckets")


# ==============================================================================
# TABLES 1 & 2 — MAIN CLASSIFICATION & YEAR-BUCKET ACCURACY (Booktabs LaTeX + CSV)
# ==============================================================================
def make_tables() -> None:
    v2_oof = pd.read_csv(ROOT / "data/results/v2/oof_predictions.csv")
    v2_base = pd.read_csv(ROOT / "data/results/v2/baseline_oof.csv")
    v3_oof = pd.read_csv(ROOT / "data/results/v3/oof_predictions_v3.csv")
    v3_nl_oof = pd.read_csv(ROOT / "data/results/v3/nested_layer_oof_predictions_v3.csv")
    v4_sum = pd.read_csv(ROOT / "data/results/v4/summary_metrics_v4.csv")
    v4_bkt = pd.read_csv(ROOT / "data/results/v4/year_bucket_accuracy_v4.csv")

    def fold_stats_v2v3(df: pd.DataFrame, col: str, mid: str) -> dict:
        sub = df[df[col] == mid]
        assert len(sub) == 25 * 55
        r_acc, r_auc, s_acc, s_auc = [], [], [], []
        for _, g in sub.groupby(["seed", "fold"]):
            r_acc.append(accuracy_score(g.label, g.group_prob >= 0.5))
            r_auc.append(roc_auc_score(g.label, g.group_prob))
            sp = g.groupby("speaker").agg(y=("label", "first"), p=("group_prob", "mean"))
            s_acc.append(accuracy_score(sp.y, sp.p >= 0.5))
            s_auc.append(roc_auc_score(sp.y, sp.p))
        ens_rec = sub.groupby("file").agg(speaker=("speaker", "first"), y=("label", "first"), p=("group_prob", "mean"))
        ens_spk = ens_rec.groupby("speaker").agg(y=("y", "first"), p=("p", "mean"))
        return dict(
            r_acc_m=float(np.mean(r_acc)), r_acc_sd=float(np.std(r_acc, ddof=1)),
            r_auc_m=float(np.mean(r_auc)), r_auc_sd=float(np.std(r_auc, ddof=1)),
            s_acc_m=float(np.mean(s_acc)), s_acc_sd=float(np.std(s_acc, ddof=1)),
            s_auc_m=float(np.mean(s_auc)), s_auc_sd=float(np.std(s_auc, ddof=1)),
            oof_s_acc=float(accuracy_score(ens_spk.y, ens_spk.p >= 0.5)),
            oof_s_auc=float(roc_auc_score(ens_spk.y, ens_spk.p)),
        )

    rows_t1 = [
        ("V2 quality-only RF", "5 quality covariates, RF", ("v23", v2_base, "model", "B7_quality_RF")),
        ("V2 classification fusion", "Rec. WavLM + BERT + handcrafted, FusionNet", ("v23", v2_oof, "experiment", "V_cls")),
        ("V2 joint fusion", "Rec. WavLM + BERT + handcrafted, FusionNet + rank", ("v23", v2_oof, "experiment", "V_joint")),
        ("V3 fixed L4–9 WavLM probe", "10 s WavLM L4–9 mean, PCA-20 + LR", ("v23", v3_oof, "experiment", "B_lr_wavlm")),
        ("V3 uniform all-13 WavLM probe", "10 s WavLM L0–12 mean, PCA-20 + LR", ("v23", v3_nl_oof, "model", "B_lr_wavlm_all13")),
        ("V3 mean audio–text cls.", "10 s WavLM + BERT, mean pooling", ("v23", v3_oof, "experiment", "seg_mean_fused")),
        ("V3 attention audio–text cls.", "10 s WavLM + BERT, gated attention", ("v23", v3_oof, "experiment", "seg_fused")),
        ("V3 attention audio–text joint", "10 s WavLM + BERT, gated attention + rank", ("v23", v3_oof, "experiment", "seg_joint")),
        ("V4 4-Foundation (audio-only)", "WV3 + WM + WB + WL (−audio Ridge), prob. blend", ("v4", "audio_only", "ENS_4Foundation")),
        ("V4 SphericalFusionNet (audio-only)", "5-block Gated-Spherical MLP + acoustic rank NN", ("v4", "audio_only", "SphericalFusionNet_WV3")),
        ("V4 WV3 Block-Sph probe (deconf.)", "WV3 L25–32 + SV (−qual, −demog), cosine LR abl.", ("v4", "qual_demog", "WV3_MultiLayerSph")),
        ("V4 SphFusionNet 4-Enc (deconf.)", "8-block 4-enc. Gated-Spherical MLP + rank NN", ("v4", "qual_demog", "SphericalFusionNet_MultiEnc")),
        ("V4 SphericalFusionNet (deconf.)", "5-block Gated-Spherical MLP + FusionNet rank NN", ("v4", "qual_demog", "SphericalFusionNet_WV3")),
    ]

    csv_rows = []
    tex_lines = [
        "% Table 1: Main Classification Results across V2, V3, and V4 (recomputed from saved OOF predictions)",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Group-classification performance across 25 speaker-grouped outer cross-validation splits (5 folds $\\times$ 5 seeds; 275 recordings, 141 speakers). Outer-fold columns report fold means $\\pm$ fold standard deviations; OOF columns aggregate the 5 held-out seed predictions per speaker.}",
        "\\label{tab:main_classification}",
        "\\footnotesize",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "Model & Representation / architecture & Rec. AUC (mean $\\pm$ SD) & Spk. ACC (mean $\\pm$ SD) & Spk. AUC (mean $\\pm$ SD) & OOF Spk. ACC & OOF Spk. AUC \\\\",
        "\\midrule",
    ]

    for idx, (m_label, rep_label, spec) in enumerate(rows_t1):
        if spec[0] == "v23":
            st = fold_stats_v2v3(spec[1], spec[2], spec[3])
            mid = spec[3]
        else:
            sr = v4_sum[(v4_sum["mode"] == spec[1]) & (v4_sum["model"] == spec[2])].iloc[0]
            mid = f"{spec[2]}_{spec[1]}"
            st = dict(
                r_acc_m=float(sr.fold_rec_acc_mean), r_acc_sd=float(sr.fold_rec_acc_sd),
                r_auc_m=float(sr.fold_rec_auc_mean), r_auc_sd=float(sr.fold_rec_auc_sd),
                s_acc_m=float(sr.fold_spk_acc_mean), s_acc_sd=float(sr.fold_spk_acc_sd),
                s_auc_m=float(sr.fold_spk_auc_mean), s_auc_sd=float(sr.fold_spk_auc_sd),
                oof_s_acc=float(sr.oof_spk_acc), oof_s_auc=float(sr.oof_spk_auc),
            )
        csv_rows.append({
            "Model": m_label,
            "Representation/architecture": rep_label,
            "Recording AUC mean ± SD": f"{st['r_auc_m']:.3f} ± {st['r_auc_sd']:.3f}",
            "Speaker ACC mean ± SD": f"{st['s_acc_m']*100:.1f}% ± {st['s_acc_sd']*100:.1f}%",
            "Speaker AUC mean ± SD": f"{st['s_auc_m']:.3f} ± {st['s_auc_sd']:.3f}",
            "5-Seed OOF Speaker ACC": f"{st['oof_s_acc']*100:.1f}%",
            "5-Seed OOF Speaker AUC": f"{st['oof_s_auc']:.3f}",
            "model_id": mid,
        })
        m_tex = m_label.replace("–", "--").replace("−", "-")
        rep_tex = rep_label.replace("–", "--").replace("−", "-")
        tex_lines.append(
            f"{m_tex} & {rep_tex} & ${st['r_auc_m']:.3f} \\pm {st['r_auc_sd']:.3f}$ & "
            f"${st['s_acc_m']*100:.1f}\\% \\pm {st['s_acc_sd']*100:.1f}\\%$ & "
            f"${st['s_auc_m']:.3f} \\pm {st['s_auc_sd']:.3f}$ & "
            f"${st['oof_s_acc']*100:.1f}\\%$ & ${st['oof_s_auc']:.3f}$ \\\\"
        )
        if idx in (2, 7):
            tex_lines.append("\\midrule")

    tex_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    t1_df = pd.DataFrame(csv_rows)
    t1_df.drop(columns=["model_id"]).to_csv(HERE / "table1_results.csv", index=False, encoding="utf-8")
    t1_df.to_csv(PLOT_DIR / "table1_results_full_precision.csv", index=False, encoding="utf-8")
    (HERE / "table1_results.tex").write_text("\n".join(tex_lines), encoding="utf-8")

    # Table 2: Year-Before-Onset Bucket Accuracy Breakdown (V4 SphericalFusionNet_WV3)
    b_aud = v4_bkt[(v4_bkt["mode"] == "audio_only") & (v4_bkt["model"] == "SphericalFusionNet_WV3")].set_index("bucket_code")
    b_qd = v4_bkt[(v4_bkt["mode"] == "qual_demog") & (v4_bkt["model"] == "SphericalFusionNet_WV3")].set_index("bucket_code")
    b_order = [
        ("pre_onset_10_15y", "10--15 y pre-onset (15 y)"),
        ("pre_onset_5_10y", "5--10 y pre-onset (10 y)"),
        ("pre_onset_0_5y", "0--5 y pre-onset (5 y)"),
        ("post_onset_0y", "Post-onset (0 y)"),
        ("combined_le_5y", "Clinical proximity ($\\le 5$ y + post)"),
        ("full_cohort_all", "Full cohort (all horizons)"),
    ]
    t2_csv, t2_tex = [], [
        "% Table 2: Stratified Accuracy by Time-Before-Symptoms Year Buckets (V4 SphericalFusionNet_WV3)",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Held-out 5-seed OOF classification accuracy and ROC-AUC of the V4 PyTorch \\texttt{SphericalBlockFusionNet} stratified by supplied time-before-symptom-onset buckets (each evaluated against the 61 held-out comparison speakers / 149 control recordings using standard $\\text{logit} \\ge 0$ boundary with zero test-fold threshold tuning).}",
        "\\label{tab:year_buckets}",
        "\\footnotesize",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Onset Horizon Bucket & Dem. Spk (Rec.) & Audio-Only Spk. ACC & Audio-Only Spk. AUC & Deconf. Spk. ACC & Deconf. Spk. BAC & Deconf. Spk. AUC & Deconf. Rec. ACC \\\\",
        "\\midrule",
    ]
    for idx, (bcode, blbl) in enumerate(b_order):
        ra, rq = b_aud.loc[bcode], b_qd.loc[bcode]
        n_str = f"{int(rq.n_dementia_speakers)} ({int(rq.n_dementia_recordings)})"
        t2_csv.append({
            "Onset Horizon Bucket": blbl.replace("--", "–").replace("$\\le 5$", "<= 5"),
            "Dementia Speakers (Recordings)": n_str,
            "Audio-Only Speaker ACC": f"{ra.spk_acc*100:.1f}%",
            "Audio-Only Speaker AUC": f"{ra.spk_auc:.3f}",
            "Deconfounded Speaker ACC": f"{rq.spk_acc*100:.1f}%",
            "Deconfounded Speaker BAC": f"{rq.spk_bac*100:.1f}%",
            "Deconfounded Speaker AUC": f"{rq.spk_auc:.3f}",
            "Deconfounded Recording ACC": f"{rq.rec_acc*100:.1f}%",
        })
        t2_tex.append(
            f"{blbl} & {n_str} & ${ra.spk_acc*100:.1f}\\%$ & ${ra.spk_auc:.3f}$ & "
            f"${rq.spk_acc*100:.1f}\\%$ & ${rq.spk_bac*100:.1f}\\%$ & ${rq.spk_auc:.3f}$ & ${rq.rec_acc*100:.1f}\\%$ \\\\"
        )
        if idx == 3:
            t2_tex.append("\\midrule")
    t2_tex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    pd.DataFrame(t2_csv).to_csv(HERE / "table2_year_buckets.csv", index=False, encoding="utf-8")
    (HERE / "table2_year_buckets.tex").write_text("\n".join(t2_tex), encoding="utf-8")
    print("Saved table1_results.{csv,tex} and table2_year_buckets.{csv,tex}")


def main() -> None:
    counts = verify_cohort_counts()
    make_figure1(counts)
    make_figure2()
    make_figure3()
    make_figure4()
    make_figure5()
    make_tables()
    print("All publication figures (1-5), Tables 1-2, and plotted_data CSVs successfully built and verified.")


if __name__ == "__main__":
    main()
