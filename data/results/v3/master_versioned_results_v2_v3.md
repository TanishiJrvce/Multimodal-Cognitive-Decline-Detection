# Version-Labelled Master Results Table (V2 & V3)

Every metric below is recomputed directly from saved held-out out-of-fold predictions (`1,375` held-out recording predictions = `25` outer folds × `55` recordings per model; `141` speaker-grouped participants). Standard deviations reflect repeated-fold variation across the `5 × 5` outer splits, not confidence intervals. Longitudinal ordering is evaluated under the identical V2 speaker-balanced bucket-averaged protocol (`31` dementia-group speakers with $\ge 2$ supplied relative-onset buckets) and reported as **supplied-order concordance**.

| Ver | Model | Pooling / Architecture | Recording AUC (mean ± SD) | Speaker AUC (mean ± SD) | 5-Seed Ensemble Speaker AUC | Supplied-Order Concordance (95% CI) | Perm. p (1-sided) | Saved Prediction Source |
|---|---|---|---:|---:|---:|---:|---:|---|
| V2 | `B7_quality_RF` (Quality-only Random Forest (V2)) | RF (200 trees) | 0.610 ± 0.068 | 0.658 ± 0.084 | 0.667 | — | — | `data/results/v2/baseline_oof.csv` |
| V2 | `V_feat` (FusionNet features-only) | Recording MLP | 0.535 ± 0.072 | 0.540 ± 0.099 | 0.559 | — | — | `data/results/v2/oof_predictions.csv` |
| V2 | `V_audio` (FusionNet audio + features) | Recording MLP | 0.622 ± 0.081 | 0.622 ± 0.107 | 0.649 | — | — | `data/results/v2/oof_predictions.csv` |
| V2 | `V_text` (FusionNet text + features) | Recording MLP | 0.584 ± 0.070 | 0.599 ± 0.086 | 0.618 | — | — | `data/results/v2/oof_predictions.csv` |
| V2 | `V_cls` (FusionNet multimodal (cls only)) | Recording MLP | 0.637 ± 0.079 | 0.644 ± 0.100 | 0.680 | — | — | `data/results/v2/oof_predictions.csv` |
| V2 | `V_joint` (FusionNet multimodal + ranking) | Recording MLP (lambda=0.5) | 0.628 ± 0.097 | 0.638 ± 0.115 | 0.684 | 0.703 [0.591, 0.809] | 0.0012 | `data/results/v2/oof_predictions.csv` |
| V3 | `B_quality_rf` (Quality-only Random Forest (V3)) | RF (300 trees, leaf>=5) | 0.609 ± 0.069 | 0.642 ± 0.092 | 0.661 | — | — | `data/results/v3/oof_predictions_v3.csv` |
| V3 | `B_quality_plus_demog_rf` (Quality + demographics RF) | RF (300 trees, leaf>=5) | 0.586 ± 0.068 | 0.625 ± 0.080 | 0.636 | — | — | `data/results/v3/confounding_baselines_oof_v3.csv` |
| V3 | `B_lr_wavlm` (WavLM layers 4-9 linear probe) | Mean pool + PCA(20) + LR | 0.691 ± 0.079 | 0.733 ± 0.074 | 0.744 | 0.680 [0.540, 0.811] *(logit ref)* | 0.0086 | `data/results/v3/oof_predictions_v3.csv` |
| V3 | `B_lr_wavlm_all13` (WavLM all-13-layers uniform linear probe) | Mean pool (0-12) + PCA(20) + LR | 0.709 ± 0.070 | 0.731 ± 0.088 | 0.750 | — | — | `data/results/v3/nested_layer_oof_predictions_v3.csv` |
| V3 | `B_lr_wavlm_deconf` (WavLM probe (quality-residualised)) | Train Ridge deconf + PCA + LR | 0.686 ± 0.072 | 0.731 ± 0.068 | 0.749 | 0.632 [0.490, 0.770] *(logit ref)* | 0.0356 | `data/results/v3/oof_predictions_v3.csv` |
| V3 | `B_lr_wavlm_deconf_qual_demog` (WavLM probe (quality+demog residualised)) | Train Ridge deconf + PCA + LR | 0.722 ± 0.069 | 0.771 ± 0.062 | 0.779 | — | — | `data/results/v3/confounding_baselines_oof_v3.csv` |
| V3 | `nested_single_layer_inner5cv` (WavLM probe (nested inner-5CV single layer)) | Inner-CV layer + PCA + LR | 0.654 ± 0.090 | 0.676 ± 0.098 | 0.715 | — | — | `data/results/v3/nested_layer_oof_predictions_v3.csv` |
| V3 | `nested_top3_layers_inner5cv` (WavLM probe (nested inner-5CV top-3 layers)) | Inner-CV top-3 mean + PCA + LR | 0.656 ± 0.070 | 0.674 ± 0.079 | 0.705 | — | — | `data/results/v3/nested_layer_oof_predictions_v3.csv` |
| V3 | `nested_combo_inner5cv` (WavLM probe (nested inner-5CV layer/span)) | Inner-CV layer/span + PCA + LR | 0.663 ± 0.074 | 0.686 ± 0.092 | 0.730 | — | — | `data/results/v3/nested_layer_oof_predictions_v3.csv` |
| V3 | `seg_mean_text` (Segment text mean pooling (cls)) | Window mean pooling | 0.587 ± 0.088 | 0.602 ± 0.106 | 0.624 | — | — | `data/results/v3/oof_predictions_v3.csv` |
| V3 | `seg_text` (Segment text gated attention (cls)) | Window gated attention | 0.588 ± 0.078 | 0.607 ± 0.097 | 0.625 | — | — | `data/results/v3/oof_predictions_v3.csv` |
| V3 | `seg_mean_audio` (Segment audio mean pooling (cls)) | Window mean pooling + 13-layer mix | 0.658 ± 0.081 | 0.665 ± 0.111 | 0.684 | — | — | `data/results/v3/oof_predictions_v3.csv` |
| V3 | `seg_audio` (Segment audio gated attention (cls)) | Window gated attention + 13-layer mix | 0.652 ± 0.087 | 0.659 ± 0.121 | 0.697 | — | — | `data/results/v3/oof_predictions_v3.csv` |
| V3 | `seg_audio_deconf` (Segment audio attention (quality-residualised)) | Train window Ridge deconf + attention | 0.641 ± 0.072 | 0.664 ± 0.096 | 0.695 | — | — | `data/results/v3/oof_predictions_v3.csv` |
| V3 | `seg_mean_fused` (Segment audio+text mean pooling (cls)) | Window mean pooling + 13-layer mix | 0.673 ± 0.084 | 0.687 ± 0.114 | 0.699 | — | — | `data/results/v3/oof_predictions_v3.csv` |
| V3 | `seg_fused` (Segment audio+text gated attention (cls)) | Window gated attention + 13-layer mix | 0.674 ± 0.086 | 0.683 ± 0.113 | 0.685 | — | — | `data/results/v3/oof_predictions_v3.csv` |
| V3 | `seg_fused_deconf` (Segment audio+text attention (quality-residualised)) | Train window Ridge deconf + attention | 0.647 ± 0.069 | 0.682 ± 0.087 | 0.695 | — | — | `data/results/v3/oof_predictions_v3.csv` |
| V3 | `seg_mean_joint` (Segment audio+text mean pooling + ranking) | Window mean pooling (lambda=0.5) | 0.671 ± 0.088 | 0.676 ± 0.110 | 0.684 | 0.557 [0.422, 0.690] | 0.2215 | `data/results/v3/oof_predictions_v3.csv` |
| V3 | `seg_mean_joint_deconf` (Segment audio+text mean pool + ranking (deconf)) | Train window Ridge deconf + mean pool (lambda=0.5) | 0.660 ± 0.077 | 0.691 ± 0.098 | 0.718 | 0.639 [0.497, 0.772] | 0.0357 | `data/results/v3/oof_predictions_v3.csv` |
| V3 | `seg_joint` (Segment audio+text gated attention + ranking) | Window gated attention (lambda=0.5) | 0.667 ± 0.089 | 0.673 ± 0.112 | 0.690 | 0.587 [0.460, 0.703] | 0.1001 | `data/results/v3/oof_predictions_v3.csv` |
| V3 | `seg_joint_deconf` (Segment audio+text attention + ranking (deconf)) | Train window Ridge deconf (lambda=0.5) | 0.654 ± 0.079 | 0.688 ± 0.100 | 0.715 | 0.596 [0.469, 0.712] | 0.0784 | `data/results/v3/oof_predictions_v3.csv` |
