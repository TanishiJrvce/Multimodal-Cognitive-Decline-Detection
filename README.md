# Explainable Multimodal Learning of Cognitive Decline Trajectories from Longitudinal Spontaneous Speech

**DementiaNet Cohort (`275` recordings · `141` speakers · `2,865` 10-second windows)** · MIT Licence

---

## Executive Summary & Version Separation

This repository investigates acoustic and linguistic representations of longitudinal spontaneous speech in the publicly available DementiaNet corpus (`80` dementia-associated speakers, `61` comparison speakers; `5` outer speaker-grouped folds × `5` random seeds = `25` outer splits). No speaker appears in both training and evaluation partitions at any stage.

Across the verified **V2** (recording-level representations + `37` handcrafted timing/voice/spectral/linguistic features) and **V3** (overlapping 10-second window WavLM 13-layer and Whisper-`small.en` aligned BERT representations with matched pooling, prospective nested layer selection, deconfounding, and window-removal faithfulness audits) pipelines, three primary empirical conclusions emerge:

1. **Frozen acoustic linear probes provide the strongest group discrimination.** A PCA-regularised logistic probe on window-averaged WavLM representations reaches **`0.691 ± 0.079` recording AUC (`0.733 ± 0.074` speaker AUC)** using prespecified layers 4–9, and **`0.709 ± 0.070` recording AUC (`0.731 ± 0.088` speaker AUC)** using the uniform mean of all 13 WavLM layers. Discrimination persists after train-only linear residualisation against five recording-quality covariates (`0.686 ± 0.072`), quality plus gender and ethnicity (`0.722 ± 0.069`), and quality plus demographics and birth year (`0.696 ± 0.078`), outperforming quality-only (`0.609 ± 0.069`) and quality-plus-demographics (`0.586 ± 0.068`) baselines on `22/25` and `24/25` matched folds, respectively.
2. **Multimodal fusion modestly complements audio inside window encoders, whereas gated window attention does not outperform matched uniform mean pooling.** Under identical windows, embeddings, folds, and optimisation, gated attention and uniform mean pooling achieve nearly identical classification performance across audio-only (`0.652` vs `0.658`), text-only (`0.588` vs `0.587`), multimodal classification (`0.674` vs `0.673`), and multimodal joint ranking (`0.667` vs `0.671`). Adding aligned BERT window features improves audio-only window models by **`+0.022` AUC** under attention (`17/25` folds, positive mean in `5/5` seeds) and **`+0.015` AUC** under mean pooling (`17/25` folds), while still trailing the simpler WavLM linear probe (`0.691`).
3. **Longitudinal ordering is a distinct, weakly supervised objective evaluated as supplied-order concordance.** Auditing `recording_order.csv` (`82` recordings) against raw `metadata.xlsx` confirms that `79/82` (`96.3%`) map directly to populated YouTube URL cells in DementiaNet's four relative symptom-onset buckets (`10–15y before`, `5–10y before`, `0–5y before`, `after symptoms`), with no independent calendar recording dates in the metadata sheet. Under the identical speaker-balanced, equal-bucket-averaged V2 temporal protocol (`31` dementia speakers with $\ge 2$ distinct buckets), **V2 `V_joint`** (which retains handcrafted speech-timing features) achieves **`70.3%` supplied-order concordance** (`95% CI [59.1%, 80.9%]`, permutation $p = 0.0012$), whereas **V3 `seg_joint`** (embedding windows without handcrafted timing) achieves **`58.7%`** (`[46.0%, 70.3%]`, $p = 0.100$; **`63.9%`**, $p = 0.0357$ for quality-residualised mean-pooled joint training). Notably, the cross-sectional WavLM linear probe logit orders within-person buckets at **`68.0%`** (`[54.0%, 81.1%]`, $p = 0.0086$) without ranking supervision, while quality-only RF scores **`44.3%`**.

> **Interface & version boundaries.**
> - `dashboard/index.html` (built via `python dashboard/build.py`) visualises **V2** result tables (`data/results/v2/`), plus one section comparing **V2, V3 and V4** (`data/results/v4/`), using pseudonymised speaker IDs (`Speaker P01`–`Speaker P31`).
> - `demo/server.py` runs the **V3** held-out clip analysis prototype (`data/models/demo/`, `demo/clips.csv` pseudonymised via `C000`–`C274`, `S001`–`S141`, and SHA-256 file hashes) with CUDA, MPS, or CPU inference. It also shows each clip's saved held-out **V4** score (`ENS_BlockSph_V4`, `audio_only`, seed 0), looked up from `data/results/v4/oof_predictions_v4.csv`. V4 is not run live, because no fitted V4 models are saved. Figures and metrics from V2, V3 and V4 correspond to distinct fitted models and must not be merged without explicit version labels.

---

## Master Version-Labelled Results (V2 & V3)

Every figure below is recomputed directly from saved held-out out-of-fold predictions (`1,375` held-out recording predictions = `25` outer folds × `55` test recordings per model; complete table in [`data/results/v3/master_versioned_results_v2_v3.csv`](data/results/v3/master_versioned_results_v2_v3.csv) and [`.md`](data/results/v3/master_versioned_results_v2_v3.md)). Standard deviations describe repeated-fold variation across the `5 × 5` outer splits, not confidence intervals.

| Ver | Model | Pooling / Architecture | Recording AUC (mean ± SD) | Speaker AUC (mean ± SD) | 5-Seed Ensemble Speaker AUC | Supplied-Order Concordance (95% CI) | Perm. $p$ (1-sided) | Saved Prediction Source |
|---|---|---|---:|---:|---:|---:|---:|---|
| **V2** | `B7_quality_RF` | RF (5 quality covariates) | 0.610 ± 0.068 | 0.658 ± 0.084 | 0.667 | — | — | `data/results/v2/baseline_oof.csv` |
| **V2** | `V_feat` | Recording MLP (handcrafted only) | 0.535 ± 0.072 | 0.540 ± 0.099 | 0.559 | — | — | `data/results/v2/oof_predictions.csv` |
| **V2** | `V_audio` | Recording MLP (WavLM + handcrafted) | 0.622 ± 0.081 | 0.622 ± 0.107 | 0.649 | — | — | `data/results/v2/oof_predictions.csv` |
| **V2** | `V_text` | Recording MLP (BERT + handcrafted) | 0.584 ± 0.070 | 0.599 ± 0.086 | 0.618 | — | — | `data/results/v2/oof_predictions.csv` |
| **V2** | `V_cls` | Recording MLP (all streams, cls only) | 0.637 ± 0.079 | 0.644 ± 0.100 | 0.680 | — | — | `data/results/v2/oof_predictions.csv` |
| **V2** | `V_joint` | Recording MLP (all streams, $\lambda=0.5$) | 0.628 ± 0.097 | 0.638 ± 0.115 | 0.684 | **0.703** [0.591, 0.809] | **0.0012** | `data/results/v2/oof_predictions.csv` |
| **V3** | `B_quality_rf` | RF (5 quality covariates) | 0.609 ± 0.069 | 0.642 ± 0.092 | 0.661 | 0.443 *(logit ref)* | — | `data/results/v3/oof_predictions_v3.csv` |
| **V3** | `B_quality_plus_demog_rf` | RF (quality + gender + ethnicity) | 0.586 ± 0.068 | 0.625 ± 0.080 | 0.636 | — | — | `data/results/v3/confounding_baselines_oof_v3.csv` |
| **V3** | `B_lr_wavlm` | Layers 4–9 mean + PCA(20) + LR | **0.691 ± 0.079** | **0.733 ± 0.074** | **0.744** | **0.680** [0.540, 0.811] *(logit ref)* | **0.0086** | `data/results/v3/oof_predictions_v3.csv` |
| **V3** | `B_lr_wavlm_all13` | Layers 0–12 mean + PCA(20) + LR | **0.709 ± 0.070** | **0.731 ± 0.088** | **0.752** | — | — | `data/results/v3/nested_layer_oof_predictions_v3.csv` |
| **V3** | `B_lr_wavlm_deconf` | Layers 4–9 (-quality Ridge) + PCA + LR | 0.686 ± 0.072 | 0.731 ± 0.068 | 0.749 | 0.632 [0.490, 0.770] *(logit ref)* | 0.0356 | `data/results/v3/oof_predictions_v3.csv` |
| **V3** | `B_lr_wavlm_deconf_qual_demog` | Layers 4–9 (-qual-demog) + PCA + LR | **0.722 ± 0.069** | **0.771 ± 0.062** | **0.779** | — | — | `data/results/v3/confounding_baselines_oof_v3.csv` |
| **V3** | `nested_single_layer_inner5cv` | Inner-5CV single layer + PCA + LR | 0.654 ± 0.090 | 0.676 ± 0.098 | 0.715 | — | — | `data/results/v3/nested_layer_oof_predictions_v3.csv` |
| **V3** | `nested_combo_inner5cv` | Inner-5CV layer/span + PCA + LR | 0.663 ± 0.074 | 0.686 ± 0.092 | 0.730 | — | — | `data/results/v3/nested_layer_oof_predictions_v3.csv` |
| **V3** | `seg_mean_text` | Window mean pooling (BERT `small.en`) | 0.587 ± 0.088 | 0.602 ± 0.106 | 0.624 | — | — | `data/results/v3/oof_predictions_v3.csv` |
| **V3** | `seg_text` | Window gated attention (BERT `small.en`) | 0.588 ± 0.078 | 0.607 ± 0.097 | 0.625 | — | — | `data/results/v3/oof_predictions_v3.csv` |
| **V3** | `seg_mean_audio` | Window mean pooling (WavLM 13-layer mix) | 0.658 ± 0.081 | 0.665 ± 0.111 | 0.684 | — | — | `data/results/v3/oof_predictions_v3.csv` |
| **V3** | `seg_audio` | Window gated attention (WavLM 13-layer mix) | 0.652 ± 0.087 | 0.659 ± 0.121 | 0.697 | — | — | `data/results/v3/oof_predictions_v3.csv` |
| **V3** | `seg_mean_fused` | Window mean pooling (WavLM + BERT, cls) | 0.673 ± 0.084 | 0.687 ± 0.114 | 0.699 | — | — | `data/results/v3/oof_predictions_v3.csv` |
| **V3** | `seg_fused` | Window gated attention (WavLM + BERT, cls) | 0.674 ± 0.086 | 0.683 ± 0.113 | 0.685 | — | — | `data/results/v3/oof_predictions_v3.csv` |
| **V3** | `seg_fused_deconf` | Window attention (-quality Ridge, cls) | 0.647 ± 0.069 | 0.682 ± 0.087 | 0.695 | — | — | `data/results/v3/oof_predictions_v3.csv` |
| **V3** | `seg_mean_joint` | Window mean pooling (WavLM + BERT, $\lambda=0.5$) | 0.671 ± 0.088 | 0.676 ± 0.110 | 0.684 | 0.557 [0.422, 0.690] | 0.2215 | `data/results/v3/oof_predictions_v3.csv` |
| **V3** | `seg_mean_joint_deconf` | Window mean pool (-quality, $\lambda=0.5$) | 0.660 ± 0.077 | 0.691 ± 0.098 | 0.720 | **0.639** [0.497, 0.772] | **0.0357** | `data/results/v3/oof_predictions_v3.csv` |
| **V3** | `seg_joint` | Window gated attention (WavLM + BERT, $\lambda=0.5$) | 0.667 ± 0.089 | 0.673 ± 0.112 | 0.690 | 0.587 [0.460, 0.703] | 0.1001 | `data/results/v3/oof_predictions_v3.csv` |
| **V3** | `seg_joint_deconf` | Window attention (-quality, $\lambda=0.5$) | 0.654 ± 0.079 | 0.688 ± 0.100 | 0.715 | 0.596 [0.469, 0.712] | 0.0784 | `data/results/v3/oof_predictions_v3.csv` |

---

## Key V3 Analyses & Methodological Findings

### 1. Matched Pooling & Modality Contrasts (`data/results/v3/pooling_and_model_contrasts_v3.csv`)
- **Attention vs. Mean Pooling:** Holding windows, embeddings, encoders, folds, and hyperparameters fixed, gated attention yields `-0.007` recording AUC vs. mean pooling on audio-only (`10/25` wins), `+0.0005` on multimodal classification (`16/25` wins), and `-0.003` on multimodal joint ranking (`11/25` wins). Both pooling operators are permutation-invariant across valid windows (`max error 9.5e-7`).
- **Multimodal Complementation:** Adding window-aligned BERT embeddings improves audio-only `SegNet` by `+0.022` recording AUC under attention (`17/25` folds, `5/5` seeds positive) and `+0.015` under mean pooling (`17/25` folds, `4/5` seeds positive).
- **Probe vs. Neural Encoder:** `B_lr_wavlm` exceeds `seg_fused` by `+0.017` recording AUC (`+0.050` speaker AUC) and `B_quality_rf` by `+0.083` recording AUC (`22/25` folds, `5/5` seeds positive).

### 2. Prospective Nested WavLM Layer Selection & Learned Layer Mixtures (`data/results/v3/nested_layer_selection_summary_v3.csv`)
- Exploratory outer-fold layer probing (`data/results/v3/layer_sweep.csv`) peaks at Layer 3 (`0.715 ± 0.062` vs. Layer 12 `0.642 ± 0.078`).
- When Layer 3 or layer combinations are selected **prospectively inside outer-training folds** via 5-fold speaker-grouped inner CV (`scripts/27_nested_layer_selection_v3.py`), Layer 3 is selected in `11/25` folds, but outer-test AUC is `0.654 ± 0.090` (single layer) and `0.663 ± 0.074` (layer/span combinations) — demonstrating a `+0.061` post-hoc selection-optimism gap on $N \approx 113$ outer-training speakers. Fixed multi-layer averaging avoids discrete selection variance (`0.691` for layers 4–9; `0.709` for all 13 layers).
- Across all `275` audio-using `SegNet` fits (`data/results/v3/layer_weights_v3.csv`), learned softmax layer mixtures remain near-uniform (`0.070`–`0.083` vs. uniform `1/13 = 0.0769`; mean normalised Shannon entropy `0.99994`–`0.99998`).

### 3. Explanation Faithfulness via Window & Contiguous-Span Removal (`data/results/v3/attention_faithfulness_summary_v3.csv`)
- Although attention weights are gently peaked (`1.09×` uniform at maximum vs. `0.93×` at minimum), removing high-attention windows on held-out test recordings produces roughly **`2×` larger group-logit perturbations** than random window removal:
  - `seg_joint` top-20% removal: `|\Delta\text{logit}| = 0.131` vs. random `0.065` ($\Delta = +0.066$, 95% speaker bootstrap CI `[+0.054, +0.079]`).
  - `seg_fused` top-20% removal: `|\Delta\text{logit}| = 0.154` vs. random `0.070` ($\Delta = +0.083$, 95% CI `[+0.072, +0.096]`).
  - **20-second contiguous 3-window span removal** (preventing 50%-overlapping adjacent windows from retaining target speech): `|\Delta\text{logit}| = 0.154` vs. random `0.112` ($\Delta = +0.042$, 95% CI `[+0.031, +0.055]`) for `seg_joint`, and `0.173` vs. `0.120` ($\Delta = +0.053$, 95% CI `[+0.041, +0.065]`) for `seg_fused`.
- Blinded acoustic/transcript inspection (`data/results/v3/window_phenomena_summary_v3.csv`, `blinded_window_phenomena_sample_v3.csv`) shows highest-attention windows contain slightly more pauses $> 0.4\text{ s}$ (`1.53` vs. `1.39`) and **fewer interviewer cues** (`18.3%` vs. `24.4%`) than lowest-attention windows. Attention weights reflect model allocations, not clinical proof of impairment in individual windows.

### 4. Confounding, Speaker-Turn, ASR & Chronology Audits (`scripts/29_confounding_and_provenance_v3.py`)
- **Structural & Demographic Confounders:** Simple grouped probes on window count (`0.515`), overlapping word count (`0.460`), text-validity fraction (`0.501`), and gender+ethnicity (`0.440`–`0.455`) stay near chance. Retrospective birth-year differences reflect DementiaNet's comparison-cohort longevity criterion (`>85–90` years), yet residualising WavLM representations on outer-train against quality + gender + ethnicity + birth year preserves classification (`0.696 ± 0.078`).
- **High-Scoring WavLM Probe Windows (`data/results/v3/wavlm_probe_window_audit_v3.csv`):** Across `259` multi-window held-out recordings, highest-scoring probe windows (`mean prob 0.664`) match recording speaker pitch (`1.10` vs. `1.14` semitone deviation from recording median; `0.0%` low-voicing music/noise flags) and exhibit **lower** interviewer-cue rates (`21.2%` vs. `29.3%`) and slightly slower word rates (`2.66` vs. `2.86` words/s) than lowest-scoring windows (`mean prob 0.262`).
- **ASR Disfluency Sensitivity (`data/results/v3/asr_audit_summary_v3.csv`):** All `275` V3 transcripts explicitly record `"model": "small.en"`. Comparing V3 prompted `small.en` transcripts against the `275` historical V0/V2 transcripts (whose generating model config remained unresolved) shows high stability for word count ($\rho = 0.985$, vocabulary Jaccard `0.906`) and bigram repetition ($\rho = 0.925$), but substantial ASR sensitivity for fine-grained `filler_rate` ($\rho = 0.686$) and `immediate_rep_rate` ($\rho = 0.652$, speaker Hedges $g$ shifting from `-0.025` to `-0.326`).
- **Interpretable Domain Measurements (V2):** Within-speaker longitudinal log-rate decomposition (`31` speakers: `-9.0%` geometric mean word-rate change, $p = 0.047$, decomposing into `-8.2%` pause-excluded delivery rate and `-0.9%` speaking-time share), speaker-averaged feature contrasts, and GMM BIC k-selection (`k = 1` in `24/25` V2 folds) remain valid exploratory corpus measurements alongside V3.

---

## Reproducing V2 & V3 Workflows

```bash
pip install -e .
pip install -r requirements.txt
```

### V4 Dual-Pathway PyTorch `SphericalBlockFusionNet` & Multi-Encoder Speech Foundation Pipeline (`src/mcd/models.py`, `data/results/v4/`)

V4 extends the repository's original `FusionNet` into **`SphericalBlockFusionNet`** (`nn.Module` in `src/mcd/models.py`), a dual-pathway trainable PyTorch neural architecture over frozen multi-encoder speech foundation representations (`Whisper-Large-v3-Turbo` 33 layers, `Whisper-Medium.en` 25 layers + post-LN states, `WavLM-Base-Plus`, and `WavLM-Large`) combined with unsupervised `WavLM-SV` target-interviewee diarisation and word-timestamp speech-minus-pause contrast under strict `5 × 5` speaker-disjoint CV (zero speaker overlap across `inner_train`, `inner_val`, and `outer_test`; zero test-fold threshold tuning at `logit >= 0.0` / `prob >= 0.50`):

1. **Pathway A (Wide & Deep Gated Block-Spherical Classification Subnetwork):** Projects train-only Ridge-deconfounded blocks onto the prior-weighted unit hypersphere, encodes each block via a trainable `Linear -> LayerNorm -> GELU` neural bottleneck, learns recording-adaptive **Gated Block-Attention** (`Softmax` weights across blocks: `0.330` `WV3 L32`, `0.227` `WV3 L29–32 Temporal Std`, `0.169` `WavLM-SV Target-Speech-Minus-Pause`, `0.141` `WV3 L29–31`, `0.132` `WV3 L25–28`), and fuses a unit-hypersphere GELU MLP head (standalone deep-MLP OOF speaker AUC `0.814`–`0.836`) with an isotropic spherical cosine margin skip.
2. **Pathway B (Task-Disentangled Multimodal Progression Subnetwork — `FusionNet`):** Trains a dedicated `FusionNet` (`FoldPreprocessor` handcrafted timing/linguistic features + `WavLM` + `BERT` -> 64-unit GELU shared layer -> auxiliary group head + pairwise longitudinal ranking head, $\lambda = 0.5$, early-stopped strictly on speaker-disjoint `inner_split`), resolving the gradient conflict between `10–15 y` prodromal detection and within-person longitudinal ordering.

- **`SphericalFusionNet_WV3` (Flagship Dual-Pathway PyTorch Neural Network):**
  - **Pure audio-only (`audio_only`):** **`77.7% ± 7.4%` per-fold speaker accuracy** (**`80.9%` 5-seed OOF speaker accuracy** `[74.5%, 87.2%]`, `114 / 141` speakers, `81.4%` balanced accuracy, **`0.845` OOF speaker AUC**, `0.776` recording AUC).
  - **Quality + sex/ethnicity deconfounded (`qual_demog`):** **`78.4% ± 7.7%` per-fold speaker accuracy** (**`84.4%` 5-seed OOF speaker accuracy** `[78.0%, 90.1%]`, `119 / 141` speakers, `84.9%` balanced accuracy, **`0.849 ± 0.086` per-fold speaker AUC**, **`0.860` OOF speaker AUC**, `72.4%` OOF recording accuracy).
  - **31-Speaker Held-Out Longitudinal Supplied-Order Concordance (Pathway B):** **`71.2%` (`0.712`, 95% speaker-bootstrap CI `[0.598, 0.815]`, permutation $p = 0.0006$)** under the exact V2 temporal protocol (`+0.009 [-0.019, +0.037]` paired vs. `V2_joint` `0.703`).
- **`SphericalFusionNet_MultiEnc` (8-Block 4-Foundation Dual-Pathway PyTorch Neural Network):** **`77.4%` per-fold / `78.7%` OOF speaker accuracy**, **`0.847` per-fold / `0.854` OOF speaker AUC** (`0.836` standalone deep-MLP AUC), and **`71.2%` (`p = 0.0004`) longitudinal concordance**.
- **Matched Block-Spherical & Linear Probe Ablations:** `WV3_MultiLayerSph` (`80.1%` `audio_only` / `83.7%` `qual_demog` OOF speaker accuracy, `0.861` AUC), `ENS_BlockSph_V4` (`81.6%` OOF speaker accuracy, `0.857` AUC), and `ENS_4Foundation` (`73.8%` pure-audio OOF recording accuracy, `78.0%–78.7%` speaker accuracy).
- **Stratified speaker accuracy by time-before-symptom-onset bucket (`SphericalFusionNet_WV3` 5-seed OOF vs. 61 comparison controls, `data/results/v4/year_bucket_accuracy_v4.csv`):**
  - **Post-onset (`0 y`, `23` dementia speakers):** **`83.3%` (`audio_only`) · `85.7%` (`qual_demog`, 95% CI `[77.4%, 92.9%]`)**
  - **`0–5 y` pre-onset (`5 y`, `37` dementia speakers):** **`82.7%` (`audio_only`) · `84.7%` (`qual_demog`, 95% CI `[77.6%, 91.8%]`)**
  - **Clinical proximity (`<= 5 y` pre-onset + post-onset, `52` dementia speakers):** **`81.4%` (`audio_only`) · `83.2%` (`qual_demog`)**
  - **`5–10 y` pre-onset (`10 y`, `30` dementia speakers):** **`83.5%` (`audio_only`) · `86.8%` (`qual_demog`, 95% CI `[79.1%, 93.4%]`, `0.874` AUC)**
  - **`10–15 y` pre-onset (`15 y`, `25` dementia speakers):** **`80.2%` (`audio_only`) · `82.6%` (`qual_demog`, 95% CI `[74.4%, 90.7%]`)**

```bash
# 1. Extract frozen V4 speech foundation & WavLM-SV target-speaker multi-moment representations
python scripts/31_extract_foundation_v4.py

# 2. Train & evaluate V4 PyTorch SphericalBlockFusionNet + probe ablations (writes data/results/v4/*)
python scripts/32_train_evaluate_v4.py
python scripts/33_analyze_v4_and_master.py

# 3. Regenerate IEEE publication figures (1-5), LaTeX tables (1-2), and repository figures
python paper_figures_v3/make_figures.py
python scripts/34_regenerate_repo_figures_v4.py

# 4. Run full 36-test verification suite (V1, V2, V3, and V4 PyTorch & anti-leakage tests)
python -m pytest -v
```

### V3 Segment Pipeline & Enhanced Verification Suite
```bash
# 1. Extract 16 kHz audio, 13-layer WavLM windows, and Whisper-small.en aligned BERT windows (uses CUDA/MPS/CPU)
python scripts/20_segment_wavlm.py
python scripts/21_segment_text.py

# 2. Train matched pooling, modality, and deconfounded V3 models (saves predictions, checkpoints & provenance)
python scripts/25_train_v3_enhanced.py

# 3. Evaluate V3 longitudinal progression under the exact V2 temporal protocol
python scripts/26_evaluate_v3_longitudinal.py

# 4. Run prospective inner-fold WavLM layer selection & learned layer-weight analysis
python scripts/27_nested_layer_selection_v3.py

# 5. Run held-out window & contiguous-span removal faithfulness tests + blinded window audit
python scripts/28_attention_faithfulness_v3.py

# 6. Run chronology provenance, demographics/confounding, probe-window speaker, and ASR audits
python scripts/29_confounding_and_provenance_v3.py

# 7. Compile verified V2/V3 master results table directly from saved OOF predictions
python scripts/30_build_master_v3_table.py

# 8. Run full regression & verification test suite (V1, V2, and V3 tests)
python -m pytest tests
```

### V2 Recording-Level Pipeline
```bash
python scripts/06_train_baselines_v2.py
python scripts/07_train_joint_v2.py
python scripts/08_states_v2.py
python scripts/18_analyze_v2.py
python scripts/19_verify_v2_outputs.py
python dashboard/build.py
```

---

## Ethical Scope & Limitations

All models and progression scores are retrospective research analyses on public speech recordings without clinical severity anchors (no MMSE, MoCA, CDR, neuropsychological testing, or neuroimaging). Results support group-level acoustic discrimination and weak agreement with supplied relative-onset buckets, **not** clinical diagnosis, MCI staging, individual conversion risk, or diagnostic screening. Named individual trajectories are excluded from public figures, dashboard builds, and demo metadata tables.
