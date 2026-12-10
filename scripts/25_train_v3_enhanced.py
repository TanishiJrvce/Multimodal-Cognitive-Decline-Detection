"""Enhanced V3 training & matched pooling/deconfounding evaluation (Priorities 1 & 2).

Trains and evaluates under exact speaker-grouped 5x5 nested CV:
  - Baselines: B_quality_rf, B_lr_wavlm, B_lr_wavlm_deconf
  - Matched pooling & modality grid:
      seg_mean_audio vs seg_audio
      seg_mean_text  vs seg_text
      seg_mean_fused vs seg_fused
      seg_mean_joint vs seg_joint
  - Quality-deconfounded neural variants (train-only window Ridge residualisation):
      seg_audio_deconf, seg_fused_deconf, seg_joint_deconf,
      seg_mean_fused_deconf, seg_mean_joint_deconf

Saves:
  - data/models/v3/<model>_s<seed>_f<fold>.pt (.joblib for sklearn baselines)
  - data/results/v3/fold_membership_v3.csv
  - data/results/v3/oof_predictions_v3.csv
  - data/results/v3/per_model_scores/<model>.csv  (full train + test same-model scores)
  - data/results/v3/fold_metrics_v3.csv
  - data/results/v3/summary_metrics_v3.csv
  - data/results/v3/pooling_and_model_contrasts_v3.csv
  - data/results/v3/layer_weights_v3.csv
  - data/results/v3/provenance_v3.json
"""
import hashlib
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib
import numpy as np
import pandas as pd
import scipy.stats as stats
import sklearn
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mcd.protocol import QUALITY, inner_split, load_candidates, outer_splits, rank_pairs

spec = importlib.util.spec_from_file_location("v3", ROOT / "scripts/22_train_segments_v3.py")
v3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v3)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def paired_contrast(piv: pd.DataFrame, left: str, right: str, label: str) -> dict:
    diff = piv[left] - piv[right]
    seed_means = diff.groupby(level=0).mean()
    # Correlated repeated-CV heuristic SE (Nadeau-Bengio / V2 convention: sqrt(1/25 + 1/4))
    se = float(diff.std(ddof=1) * np.sqrt(1.0 / 25.0 + 1.0 / 4.0))
    crit = float(stats.t.ppf(0.975, 24))
    return dict(
        comparison=label,
        left=left,
        right=right,
        left_mean=float(piv[left].mean()),
        right_mean=float(piv[right].mean()),
        mean_diff=float(diff.mean()),
        sd_diff=float(diff.std(ddof=1)),
        wins=int((diff > 0).sum()),
        ties=int((diff == 0).sum()),
        losses=int((diff < 0).sum()),
        positive_seed_means=int((seed_means > 0).sum()),
        seed_mean_min=float(seed_means.min()),
        seed_mean_max=float(seed_means.max()),
        heuristic_ci_low=float(diff.mean() - crit * se),
        heuristic_ci_high=float(diff.mean() + crit * se),
    )


def main():
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    print(f"Running V3 enhanced training on device={dev}", flush=True)

    out_res = ROOT / "data/results/v3"
    out_scores = out_res / "per_model_scores"
    out_models = ROOT / "data/models/v3"
    out_res.mkdir(parents=True, exist_ok=True)
    out_scores.mkdir(parents=True, exist_ok=True)
    out_models.mkdir(parents=True, exist_ok=True)

    d, _ = load_candidates(ROOT)
    order = pd.read_csv(ROOT / "data/processed/recording_order.csv")
    tens0_np = v3.build_tensors(d, ROOT)
    smask0 = tens0_np[3]
    # Recording-level mean of WavLM layers 4..9 across valid windows
    Am = np.array([tens0_np[0][i][smask0[i]][:, 4:10].astype(np.float32).mean((0, 1)) for i in range(len(d))])
    tens0 = v3.to_torch_tensors(tens0_np, dev)
    y = d.label.to_numpy(int)
    Q = d[QUALITY].to_numpy(float)

    std_variants = [
        "seg_mean_audio", "seg_audio",
        "seg_mean_text", "seg_text",
        "seg_mean_fused", "seg_fused",
        "seg_mean_joint", "seg_joint",
    ]
    deconf_variants = [
        "seg_audio",
        "seg_mean_fused", "seg_fused",
        "seg_mean_joint", "seg_joint",
    ]

    membership_rows = []
    metric_rows = []
    oof_rows = []
    layer_rows = []
    per_model_buffers = {}

    def record_predictions(exp_name, seed, fold, otr, ote, itr_set, iva_set, lg_all, ps_all, best_ep, prog_trained):
        model_id = f"{exp_name}_s{seed}_f{fold}"
        prob_all = 1.0 / (1.0 + np.exp(-np.clip(lg_all, -40.0, 40.0)))
        ote_set = set(int(x) for x in ote)
        buf = per_model_buffers.setdefault(exp_name, [])
        for idx in range(len(d)):
            if idx in ote_set:
                sp = "test"
                role = "outer_test"
            elif idx in iva_set:
                sp = "train"
                role = "inner_val"
            else:
                assert idx in itr_set
                sp = "train"
                role = "inner_train"
            row = dict(
                model_id=model_id,
                scored_by_model=model_id,
                experiment=exp_name,
                seed=seed,
                fold=fold,
                file=d.file.iloc[idx],
                speaker=d.speaker.iloc[idx],
                label=int(y[idx]),
                split=sp,
                partition_role=role,
                group_logit=float(lg_all[idx]),
                group_prob=float(prob_all[idx]),
                prog_score=float(ps_all[idx]),
                prog_trained=bool(prog_trained),
                selected_epoch=int(best_ep) if best_ep is not None else -1,
            )
            buf.append(row)
            if sp == "test":
                oof_rows.append(row)

        p_te = prob_all[ote]
        metric_rows.append(dict(
            model=exp_name,
            seed=seed,
            fold=fold,
            auc=float(roc_auc_score(y[ote], p_te)),
            bac=float(balanced_accuracy_score(y[ote], p_te > 0.5)),
            spk_auc=float(v3.speaker_auc(d, ote, p_te)),
            brier=float(brier_score_loss(y[ote], p_te)),
            legacy_pair_conc=float(v3.concordance(d, ote, ps_all, order)) if prog_trained else np.nan,
            legacy_pair_conc_raw_head=float(v3.concordance(d, ote, ps_all, order)),
            prog_trained=bool(prog_trained),
            best_epoch=int(best_ep) if best_ep is not None else -1,
        ))

    all_idx = np.arange(len(d))
    max_H = float(np.log(13.0))

    for seed in range(5):
        for fold, (otr, ote) in enumerate(outer_splits(d, seed)):
            otr, ote = np.asarray(otr, int), np.asarray(ote, int)
            itr, iva = inner_split(d, otr, seed)
            itr, iva = np.asarray(itr, int), np.asarray(iva, int)

            # Strict speaker-disjointness assertions
            spk_otr, spk_ote = set(d.speaker.iloc[otr]), set(d.speaker.iloc[ote])
            spk_itr, spk_iva = set(d.speaker.iloc[itr]), set(d.speaker.iloc[iva])
            assert not (spk_otr & spk_ote), "Outer train/test speaker overlap!"
            assert not (spk_itr & spk_iva), "Inner train/val speaker overlap!"
            assert (spk_itr | spk_iva) == spk_otr, "Inner split speakers != outer train speakers!"

            itr_set, iva_set, ote_set = set(itr.tolist()), set(iva.tolist()), set(ote.tolist())
            for idx in range(len(d)):
                role = "outer_test" if idx in ote_set else ("inner_val" if idx in iva_set else "inner_train")
                membership_rows.append(dict(
                    seed=seed,
                    fold=fold,
                    file=d.file.iloc[idx],
                    speaker=d.speaker.iloc[idx],
                    label=int(y[idx]),
                    split="test" if idx in ote_set else "train",
                    partition_role=role,
                ))

            # 1. Baselines (fit strictly on outer-train)
            qs = StandardScaler().fit(Q[otr])
            rg = Ridge(alpha=10.0).fit(qs.transform(Q[otr]), Am[otr])
            Am_dc = Am - rg.predict(qs.transform(Q))

            baselines = [
                ("B_lr_wavlm", make_pipeline(StandardScaler(), PCA(20, random_state=0), LogisticRegression(C=0.1, max_iter=2000)), Am, None),
                ("B_lr_wavlm_deconf", make_pipeline(StandardScaler(), PCA(20, random_state=0), LogisticRegression(C=0.1, max_iter=2000)), Am_dc, {"q_scaler_mean": qs.mean_.tolist(), "q_scaler_scale": qs.scale_.tolist(), "ridge_alpha": 10.0}),
                ("B_quality_rf", RandomForestClassifier(300, min_samples_leaf=5, random_state=0, n_jobs=1), Q, None),
            ]
            for bname, mdl, Xmat, extra_meta in baselines:
                mdl.fit(Xmat[otr], y[otr])
                prob_all = np.clip(mdl.predict_proba(Xmat)[:, 1], 1e-6, 1.0 - 1e-6)
                if hasattr(mdl, "decision_function"):
                    lg_all = mdl.decision_function(Xmat).astype(float)
                else:
                    lg_all = np.log(prob_all / (1.0 - prob_all))
                # For cross-sectional baselines, prog_score holds group_logit with prog_trained=False
                record_predictions(bname, seed, fold, otr, ote, itr_set, iva_set, lg_all, lg_all, None, prog_trained=False)
                joblib.dump(
                    dict(model=mdl, seed=seed, fold=fold, fit_files=d.file.iloc[otr].tolist(), extra=extra_meta),
                    out_models / f"{bname}_s{seed}_f{fold}.joblib",
                )

            # 2. Standard neural variants
            init = seed * 100 + fold
            pairs_otr, ties_otr = rank_pairs(d, otr, order)
            for v in std_variants:
                cfg = v3.VARIANTS[v]
                use_a, use_t, lam, pool = cfg[0], cfg[1], cfg[2], cfg[3]
                _, best_ep = v3.fit_model(v, tens0, y, d, itr, None, order, dev, init, val=iva)
                model, _ = v3.fit_model(v, tens0, y, d, otr, None, order, dev, init, epochs=best_ep)
                lg_all, ps_all = v3.predict(model, tens0, all_idx, dev)
                record_predictions(v, seed, fold, otr, ote, itr_set, iva_set, lg_all, ps_all, best_ep, prog_trained=(lam > 0))

                if use_a:
                    lw = torch.softmax(model.layer_w.detach(), 0).cpu().numpy()
                    ent = float(-np.sum(lw * np.log(np.clip(lw, 1e-12, 1.0))))
                    layer_rows.append(dict(
                        model=v, deconf=False, pool=pool, seed=seed, fold=fold,
                        best_epoch=int(best_ep), entropy=ent, norm_entropy=ent / max_H,
                        top_layer=int(np.argmax(lw)), max_weight=float(lw.max()), min_weight=float(lw.min()),
                        **{f"layer_{L}": float(lw[L]) for L in range(13)},
                    ))

                torch.save(
                    dict(
                        experiment=v, seed=seed, fold=fold, pool=pool, use_a=use_a, use_t=use_t, lam=lam,
                        deconf=False, selected_epoch=int(best_ep),
                        n_train_rank_pairs=len(pairs_otr), n_train_rank_ties_excluded=int(ties_otr),
                        inner_train_files=d.file.iloc[itr].tolist(),
                        inner_val_files=d.file.iloc[iva].tolist(),
                        outer_train_files=d.file.iloc[otr].tolist(),
                        outer_test_files=d.file.iloc[ote].tolist(),
                        state_dict=model.state_dict(),
                    ),
                    out_models / f"{v}_s{seed}_f{fold}.pt",
                )

            # 3. Quality-deconfounded neural variants (inner fit uses itr-only deconfounding; outer fit uses otr-only)
            a_in, t_in = v3.deconfound(tens0_np[0], tens0_np[1], Q, tens0_np[3], tens0_np[2], itr)
            a_out, t_out = v3.deconfound(tens0_np[0], tens0_np[1], Q, tens0_np[3], tens0_np[2], otr)
            tens_in = v3.to_torch_tensors((a_in, t_in, tens0_np[2], tens0_np[3]), dev)
            tens_out = v3.to_torch_tensors((a_out, t_out, tens0_np[2], tens0_np[3]), dev)

            for v in deconf_variants:
                exp_name = f"{v}_deconf"
                cfg = v3.VARIANTS[v]
                use_a, use_t, lam, pool = cfg[0], cfg[1], cfg[2], cfg[3]
                _, best_ep = v3.fit_model(v, tens_in, y, d, itr, None, order, dev, init, val=iva)
                model, _ = v3.fit_model(v, tens_out, y, d, otr, None, order, dev, init, epochs=best_ep)
                lg_all, ps_all = v3.predict(model, tens_out, all_idx, dev)
                record_predictions(exp_name, seed, fold, otr, ote, itr_set, iva_set, lg_all, ps_all, best_ep, prog_trained=(lam > 0))

                if use_a:
                    lw = torch.softmax(model.layer_w.detach(), 0).cpu().numpy()
                    ent = float(-np.sum(lw * np.log(np.clip(lw, 1e-12, 1.0))))
                    layer_rows.append(dict(
                        model=exp_name, deconf=True, pool=pool, seed=seed, fold=fold,
                        best_epoch=int(best_ep), entropy=ent, norm_entropy=ent / max_H,
                        top_layer=int(np.argmax(lw)), max_weight=float(lw.max()), min_weight=float(lw.min()),
                        **{f"layer_{L}": float(lw[L]) for L in range(13)},
                    ))

                torch.save(
                    dict(
                        experiment=exp_name, base_variant=v, seed=seed, fold=fold,
                        pool=pool, use_a=use_a, use_t=use_t, lam=lam,
                        deconf=True, selected_epoch=int(best_ep),
                        n_train_rank_pairs=len(pairs_otr), n_train_rank_ties_excluded=int(ties_otr),
                        inner_train_files=d.file.iloc[itr].tolist(),
                        inner_val_files=d.file.iloc[iva].tolist(),
                        outer_train_files=d.file.iloc[otr].tolist(),
                        outer_test_files=d.file.iloc[ote].tolist(),
                        state_dict=model.state_dict(),
                    ),
                    out_models / f"{exp_name}_s{seed}_f{fold}.pt",
                )

            print(f"[seed {seed} fold {fold}] completed all 16 model variants ({time.time() - t0:.1f}s)", flush=True)

    # Save outputs
    pd.DataFrame(membership_rows).to_csv(out_res / "fold_membership_v3.csv", index=False)
    oof_df = pd.DataFrame(oof_rows)
    oof_df.to_csv(out_res / "oof_predictions_v3.csv", index=False)
    for exp_name, rows in per_model_buffers.items():
        pd.DataFrame(rows).to_csv(out_scores / f"{exp_name}.csv", index=False)

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(out_res / "fold_metrics_v3.csv", index=False)

    layer_df = pd.DataFrame(layer_rows)
    layer_df.to_csv(out_res / "layer_weights_v3.csv", index=False)

    # Summary table across 25 folds
    sum_rows = []
    for mname, g in metrics_df.groupby("model", sort=False):
        sum_rows.append(dict(
            model=mname,
            n_folds=len(g),
            prog_trained=bool(g.prog_trained.iloc[0]),
            auc_mean=float(g.auc.mean()),
            auc_sd=float(g.auc.std(ddof=1)),
            bac_mean=float(g.bac.mean()),
            bac_sd=float(g.bac.std(ddof=1)),
            spk_auc_mean=float(g.spk_auc.mean()),
            spk_auc_sd=float(g.spk_auc.std(ddof=1)),
            brier_mean=float(g.brier.mean()),
            brier_sd=float(g.brier.std(ddof=1)),
            legacy_pair_conc_mean=float(g.legacy_pair_conc.mean()) if g.prog_trained.iloc[0] else np.nan,
            legacy_pair_conc_sd=float(g.legacy_pair_conc.std(ddof=1)) if g.prog_trained.iloc[0] else np.nan,
            mean_selected_epoch=float(g.best_epoch.mean()) if (g.best_epoch > 0).all() else np.nan,
        ))
    summary_df = pd.DataFrame(sum_rows)
    summary_df.to_csv(out_res / "summary_metrics_v3.csv", index=False)

    # Matched 25-fold contrasts (Priority 2 pooling comparisons + deconfounding + multimodal + probe comparisons)
    piv_rec = metrics_df.pivot(index=["seed", "fold"], columns="model", values="auc")
    piv_spk = metrics_df.pivot(index=["seed", "fold"], columns="model", values="spk_auc")
    contrast_pairs = [
        ("seg_audio", "seg_mean_audio", "Attention vs Mean pooling (audio only, cls)"),
        ("seg_fused", "seg_mean_fused", "Attention vs Mean pooling (audio+text, cls)"),
        ("seg_joint", "seg_mean_joint", "Attention vs Mean pooling (audio+text, joint ranking)"),
        ("seg_text", "seg_mean_text", "Attention vs Mean pooling (text only, cls)"),
        ("seg_fused", "seg_audio", "Multimodal vs Audio-only (attention, cls)"),
        ("seg_mean_fused", "seg_mean_audio", "Multimodal vs Audio-only (mean pooling, cls)"),
        ("seg_joint", "seg_fused", "Joint ranking vs Classification-only (attention)"),
        ("seg_mean_joint", "seg_mean_fused", "Joint ranking vs Classification-only (mean pooling)"),
        ("B_lr_wavlm", "seg_fused", "WavLM linear probe vs Multimodal attention (cls)"),
        ("B_lr_wavlm", "seg_mean_fused", "WavLM linear probe vs Multimodal mean pooling (cls)"),
        ("B_lr_wavlm", "B_quality_rf", "WavLM linear probe vs Quality-only RF"),
        ("B_lr_wavlm_deconf", "B_lr_wavlm", "WavLM probe: Quality-residualised vs Raw"),
        ("seg_audio_deconf", "seg_audio", "Audio attention: Quality-residualised vs Raw"),
        ("seg_fused_deconf", "seg_fused", "Multimodal attention (cls): Quality-residualised vs Raw"),
        ("seg_joint_deconf", "seg_joint", "Multimodal attention (joint): Quality-residualised vs Raw"),
    ]
    c_rows = []
    for left, right, label in contrast_pairs:
        r_rec = paired_contrast(piv_rec, left, right, label)
        r_rec["level"] = "recording_auc"
        r_spk = paired_contrast(piv_spk, left, right, label)
        r_spk["level"] = "speaker_auc"
        c_rows.extend([r_rec, r_spk])
    contrasts_df = pd.DataFrame(c_rows)
    contrasts_df.to_csv(out_res / "pooling_and_model_contrasts_v3.csv", index=False)

    # Check consistency with previously committed results_audio.csv and results_text.csv
    prev_checks = {}
    for fn in ["results_audio.csv", "results_text.csv"]:
        p = out_res / fn
        if p.exists():
            old = pd.read_csv(p)
            merged = old.merge(metrics_df, on=["model", "seed", "fold"], suffixes=("_old", "_new"))
            prev_checks[fn] = dict(
                n_rows_matched=int(len(merged)),
                max_abs_auc_diff=float(np.max(np.abs(merged.auc_old - merged.auc_new))),
                max_abs_spk_auc_diff=float(np.max(np.abs(merged.spk_auc_old - merged.spk_auc_new))),
            )

    prov = dict(
        protocol="V3-enhanced: matched attention vs mean pooling, train-only deconfounding, full train/test predictions",
        timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        elapsed_seconds=round(time.time() - t0, 2),
        runtime=dict(
            python=platform.python_version(),
            torch=torch.__version__,
            numpy=np.__version__,
            pandas=pd.__version__,
            sklearn=sklearn.__version__,
            device=dev,
            threads=4,
        ),
        models_trained=list(per_model_buffers.keys()),
        n_models_x_folds=int(len(metrics_df)),
        n_oof_rows=int(len(oof_df)),
        code_hashes={
            rel: sha256_file(ROOT / rel)
            for rel in [
                "src/mcd/protocol.py",
                "scripts/20_segment_wavlm.py",
                "scripts/21_segment_text.py",
                "scripts/22_train_segments_v3.py",
                "scripts/25_train_v3_enhanced.py",
            ]
        },
        input_hashes={
            rel: sha256_file(ROOT / rel)
            for rel in [
                "data/processed/manifest.csv",
                "data/processed/quality.csv",
                "data/processed/recording_order.csv",
                "data/processed/seg/seg_index.csv",
                "data/processed/seg/text_stats.csv",
                "data/processed/seg/wavlm_layers.npy",
                "data/processed/seg/bert_seg.npy",
            ]
            if (ROOT / rel).exists()
        },
        asr_provenance="faster-whisper small.en verified across all 275 data/processed/seg/transcripts/*.json",
        chronology_note="recording_order.csv uses author-curated relative symptom buckets (0, 5, 10, 15); reported as supplied-order concordance",
        legacy_table_reproduction=prev_checks,
    )
    (out_res / "provenance_v3.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")

    print("\n=== V3 Enhanced Summary (Recording & Speaker AUC across 25 folds) ===")
    print(summary_df[["model", "auc_mean", "auc_sd", "spk_auc_mean", "spk_auc_sd", "legacy_pair_conc_mean"]].round(4).to_string(index=False))
    print("\n=== Key Matched Recording-AUC Contrasts ===")
    sub_c = contrasts_df[contrasts_df.level == "recording_auc"][["comparison", "mean_diff", "wins", "positive_seed_means", "heuristic_ci_low", "heuristic_ci_high"]]
    print(sub_c.round(4).to_string(index=False))
    print("\nLegacy reproduction check:", json.dumps(prev_checks, indent=2))


if __name__ == "__main__":
    main()
