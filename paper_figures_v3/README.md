# IEEE Publication Figures (1–5) & Tables (1–2) Package (`paper_figures_v3`)

Generated directly from verified repository outputs across **V2**, **V3**, and **V4** (`data/results/v2/`, `data/results/v3/`, `data/results/v4/`) under the identical `5 × 5` speaker-disjoint cross-validation protocol.

## Regeneration Command

```bash
python paper_figures_v3/make_figures.py
```

Exports vector PDFs (TrueType Type-42 embedded fonts for IEEE PDF eXpress compliance), `300`-dpi PNGs, booktabs LaTeX tables, and exact plotted-data CSVs (`plotted_data/`):

- `figure1_overview.pdf` / `.png` — Cohort, V2/V3/V4 architectures, and speaker-disjoint protocol overview
- `figure2_classification.pdf` / `.png` — Matched V3 pooling differences (Panel A) & V3-to-V4 foundation scaling progression (Panel B)
- `figure3_longitudinal.pdf` / `.png` — 31-speaker supplied-order concordance across V2/V3/V4 (Panel A) & within-person log word-rate decomposition (Panel B)
- `figure4_attention_influence.pdf` / `.png` — Held-out discrete & contiguous-span window-removal sensitivity
- `figure5_year_buckets.pdf` / `.png` — Stratified Speaker Accuracy (Panel A) & Speaker ROC-AUC (Panel B) across time-before-symptoms year buckets (`10–15 y`, `5–10 y`, `0–5 y`, `0 y` post-onset, and full cohort)
- `table1_results.tex` / `.csv` — Main V2/V3/V4 classification table (`25`-fold `mean ± SD` + `5`-seed OOF)
- `table2_year_buckets.tex` / `.csv` — Stratified accuracy & AUC across time-before-symptom-onset horizons
