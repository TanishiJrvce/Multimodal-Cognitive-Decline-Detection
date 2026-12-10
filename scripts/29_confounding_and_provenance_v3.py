"""Confounding checks, demographics, speaker-turn check, ASR audit & chronology provenance (Priority 5).

Executes five domain-grounding checks on V3:
  1. Chronology provenance audit against data/raw/metadata.xlsx (if available locally)
     and manifest.csv: verifies bucket column mapping (0, 5, 10, 15) for all 82
     rows of recording_order.csv and documents why supplied buckets are relative
     symptom intervals rather than verified calendar interview dates.
  2. Demographics missingness table + matched 5x5 outer-fold confounding baselines:
       - B_quality_rf (5 quality covariates)
       - B_demog_only_rf / B_demog_only_lr (gender + ethnicity + missingness flags)
       - B_quality_plus_demog_rf / B_quality_plus_demog_lr
       - B_quality_demog_birth_rf (cohort-selection sensitivity including birth year)
       - B_lr_wavlm_deconf_qual_demog (WavLM probe residualised on outer-train
         against quality + gender + ethnicity)
       - B_lr_wavlm_deconf_qual_demog_birth (WavLM probe residualised against
         quality + gender + ethnicity + birth year)
       - Structural probes: window_count, overlapping_word_count, text_valid_fraction
  3. High-scoring WavLM probe window audit: checks whether windows receiving the
     highest held-out WavLM probe scores contain the intended target speaker or
     show disproportionate interviewer turns, pitch-register shifts, silence,
     zero-word music/noise segments, or acoustic-outlier distance.
  4. ASR audit: compares all 275 V3 faster-whisper small.en (disfluency-prompted)
     transcripts against V0/V2 linguistic measurements (and historical transcripts
     when present) on word counts, filler rates, immediate repetitions, bigram
     repetitions, prompt-echo artifacts, and group-difference stability.

Outputs (data/results/v3/):
  - chronology_provenance_audit_v3.csv
  - chronology_provenance_summary_v3.json
  - demographics_missingness_v3.csv
  - confounding_baselines_folds_v3.csv
  - confounding_baselines_summary_v3.csv
  - confounding_baselines_oof_v3.csv
  - wavlm_probe_window_audit_v3.csv
  - asr_audit_recordings_v3.csv
  - asr_audit_summary_v3.csv
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import scipy.stats as stats
import soundfile as sf
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mcd.protocol import QUALITY, load_candidates, outer_splits

spec_v3 = importlib.util.spec_from_file_location("v3", ROOT / "scripts/22_train_segments_v3.py")
v3 = importlib.util.module_from_spec(spec_v3)
spec_v3.loader.exec_module(v3)

spec_f = importlib.util.spec_from_file_location("faith", ROOT / "scripts/28_attention_faithfulness_v3.py")
faith = importlib.util.module_from_spec(spec_f)
spec_f.loader.exec_module(faith)

FILLERS = {"um", "uh", "er", "ah", "hmm", "uhm", "erm", "mm"}
PROMPT_PHRASES = ["i was thinking", "you know like hmm", "well i mean yeah"]


def count_urls(val) -> int:
    if pd.isna(val):
        return 0
    s = str(val).strip()
    if not s:
        return 0
    return len(re.findall(r"https?://\S+", s))


def audit_chronology(out_res: Path):
    man = pd.read_csv(ROOT / "data/processed/manifest.csv")
    order = pd.read_csv(ROOT / "data/processed/recording_order.csv")
    meta_path = ROOT / "data/raw/metadata.xlsx"

    norm_key = lambda s: re.sub(r"[^a-z]", "", str(s).lower())
    man["key"] = man.speaker.map(norm_key)

    bucket_col_map = {
        0: "URLs after symptoms",
        5: "5 years",
        10: "5 < 10 years",
        15: "10 < 15 years",
    }

    meta_lookup = {}
    has_raw_xlsx = meta_path.exists()
    if has_raw_xlsx:
        dm_sheet = pd.read_excel(meta_path, sheet_name="dementia")
        dm_sheet["key"] = dm_sheet["name"].map(norm_key)
        for _, r in dm_sheet.drop_duplicates("key").iterrows():
            meta_lookup[r["key"]] = r

    man_idx = man.set_index("file")
    rows = []
    for r in order.itertuples():
        rec = r.recording
        mrow = man_idx.loc[rec]
        suf = int(round(float(mrow["suffix"]))) if pd.notna(mrow["suffix"]) else -1
        clip_no = int(round(float(mrow["clip"]))) if pd.notna(mrow["clip"]) else 1
        key = norm_key(r.speaker)
        col_name = bucket_col_map.get(suf, "UNKNOWN")
        in_meta = key in meta_lookup
        n_urls = count_urls(meta_lookup[key][col_name]) if (in_meta and col_name in meta_lookup[key]) else np.nan
        first_sym = float(mrow["first symptoms"]) if pd.notna(mrow["first symptoms"]) else np.nan
        rows.append(dict(
            speaker=r.speaker,
            recording=rec,
            suffix_bucket=suf,
            clip_index_in_bucket=clip_no,
            assigned_rank=int(r.rank),
            expected_meta_column=col_name,
            speaker_matched_in_metadata_xlsx=bool(in_meta) if has_raw_xlsx else None,
            n_urls_in_expected_bucket=int(n_urls) if pd.notna(n_urls) else -1,
            bucket_populated_in_metadata=bool(n_urls >= 1) if pd.notna(n_urls) else None,
            url_count_covers_clip_index=bool(n_urls >= clip_no) if pd.notna(n_urls) else None,
            first_symptoms_year=first_sym,
            exact_interview_calendar_date_available=False,
            verified_order_status=(
                "metadata_bucket_confirmed_no_calendar_date"
                if (pd.notna(n_urls) and n_urls >= 1)
                else ("speaker_unmatched_in_metadata_xlsx" if (has_raw_xlsx and not in_meta) else "suffix_only_bucket_empty_in_sheet")
            ),
        ))

    aud_df = pd.DataFrame(rows)
    aud_df.to_csv(out_res / "chronology_provenance_audit_v3.csv", index=False)

    summary = dict(
        n_ordered_recordings=int(len(aud_df)),
        n_ordered_speakers=int(aud_df.speaker.nunique()),
        raw_metadata_xlsx_checked=bool(has_raw_xlsx),
        rank_mapping={"15 (10-15y before symptoms)": 1, "10 (5-10y before symptoms)": 2, "5 (0-5y before symptoms)": 3, "0 (after symptoms)": 4},
        direction_verified="Monotonic increasing toward/after symptom onset (rank 1 = earliest pre-onset bucket, rank 4 = post-symptom bucket)",
        status_counts=aud_df.verified_order_status.value_counts().to_dict(),
        n_bucket_populated_in_sheet=int(aud_df.bucket_populated_in_metadata.sum()) if has_raw_xlsx else None,
        n_url_count_covers_clip_index=int(aud_df.url_count_covers_clip_index.sum()) if has_raw_xlsx else None,
        calendar_dates_present_in_metadata=False,
        recommended_terminology="supplied-order concordance (agreement with DementiaNet relative symptom-onset buckets)",
    )
    (out_res / "chronology_provenance_summary_v3.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_demographics_and_confounders(d: pd.DataFrame, out_res: Path):
    man = pd.read_csv(ROOT / "data/processed/manifest.csv")
    m = d[["file", "speaker", "label"]].merge(
        man[["file", "gender", "ethnicity", "birth", "death", "first symptoms", "dementia type", "language"]],
        on="file", validate="one_to_one",
    )

    # Parse numeric birth year safely
    birth_num = pd.to_numeric(m["birth"], errors="coerce")
    m["birth_year"] = birth_num

    # Speaker-level and recording-level missingness audit
    spk_m = m.groupby("speaker").first().reset_index()
    miss_rows = []
    for col, role_note in [
        ("gender", "Included in demographics baseline"),
        ("ethnicity", "Included in demographics baseline"),
        ("birth_year", "Sensitivity only: retrospective longevity selection confounds birth cohort"),
        ("death", "Excluded: survival >85/90 defines comparison cohort"),
        ("language", "Sparse annotation (mostly blank in dementia sheet); documented only"),
        ("first symptoms", "Excluded: target-defining (only exists for dementia group)"),
        ("dementia type", "Excluded: target-defining (only exists for dementia group)"),
    ]:
        miss_rows.append(dict(
            variable=col,
            recordings_non_missing=int(m[col].notna().sum()),
            recordings_missing=int(m[col].isna().sum()),
            recordings_missing_pct=round(float(m[col].isna().mean() * 100.0), 2),
            speakers_non_missing=int(spk_m[col].notna().sum()),
            speakers_missing=int(spk_m[col].isna().sum()),
            speakers_missing_pct=round(float(spk_m[col].isna().mean() * 100.0), 2),
            dementia_speakers_missing=int(spk_m[spk_m.label == 1][col].isna().sum()),
            comparison_speakers_missing=int(spk_m[spk_m.label == 0][col].isna().sum()),
            modeling_treatment=role_note,
        ))
    miss_df = pd.DataFrame(miss_rows)
    miss_df.to_csv(out_res / "demographics_missingness_v3.csv", index=False)

    # Run matched 5x5 outer-fold baselines & deconfounded WavLM probes
    tens0 = v3.build_tensors(d, ROOT)
    smask0 = tens0[3]
    tmask0 = tens0[2]
    Am = np.array([tens0[0][i][smask0[i]][:, 4:10].astype(np.float32).mean((0, 1)) for i in range(len(d))])
    stats_df = pd.read_csv(ROOT / "data/processed/seg/text_stats.csv")
    win_counts = smask0.sum(1).astype(float)[:, None]
    word_counts = np.array([stats_df[stats_df.file == f].n_words.iloc[:v3.KMAX].sum() for f in d.file], float)[:, None]
    tvalid_frac = np.array([tmask0[i, smask0[i]].mean() for i in range(len(d))], float)[:, None]

    Q = d[QUALITY].to_numpy(float)
    y = d.label.to_numpy(int)

    gender_raw = m["gender"].fillna("MISSING").astype(str).str.strip().str.lower().to_numpy()[:, None]
    eth_raw = m["ethnicity"].fillna("MISSING").astype(str).str.strip().str.lower().to_numpy()[:, None]
    cat_raw = np.hstack([gender_raw, eth_raw])
    birth_arr = m["birth_year"].to_numpy(float)

    fold_rows = []
    oof_rows = []

    for seed in range(5):
        for fold, (otr, ote) in enumerate(outer_splits(d, seed)):
            otr, ote = np.asarray(otr, int), np.asarray(ote, int)

            # Fold-local categorical one-hot for gender + ethnicity
            ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(cat_raw[otr])
            D_cat = ohe.transform(cat_raw)

            # Fold-local birth year imputation + missing indicator
            b_med = float(np.nanmedian(birth_arr[otr]))
            b_miss = np.isnan(birth_arr).astype(float)[:, None]
            b_imp = np.where(np.isnan(birth_arr), b_med, birth_arr)[:, None]

            qs = StandardScaler().fit(Q[otr])
            Qz = qs.transform(Q)
            bs = StandardScaler().fit(b_imp[otr])
            Bz = bs.transform(b_imp)

            X_demog = D_cat
            X_qual_demog = np.hstack([Qz, D_cat])
            X_qual_demog_birth = np.hstack([Qz, D_cat, Bz, b_miss])

            # Residualise WavLM layers 4-9 on outer-train against quality + demographics (+ birth)
            rg_q = Ridge(alpha=10.0).fit(Qz[otr], Am[otr])
            Am_dc_q = Am - rg_q.predict(Qz)

            rg_qd = Ridge(alpha=10.0).fit(X_qual_demog[otr], Am[otr])
            Am_dc_qd = Am - rg_qd.predict(X_qual_demog)

            rg_qdb = Ridge(alpha=10.0).fit(X_qual_demog_birth[otr], Am[otr])
            Am_dc_qdb = Am - rg_qdb.predict(X_qual_demog_birth)

            specs = [
                ("B_quality_rf", RandomForestClassifier(300, min_samples_leaf=5, random_state=0, n_jobs=1), Q),
                ("B_demog_only_lr", LogisticRegression(C=1.0, max_iter=2000), X_demog),
                ("B_demog_only_rf", RandomForestClassifier(300, min_samples_leaf=5, random_state=0, n_jobs=1), X_demog),
                ("B_quality_plus_demog_lr", LogisticRegression(C=1.0, max_iter=2000), X_qual_demog),
                ("B_quality_plus_demog_rf", RandomForestClassifier(300, min_samples_leaf=5, random_state=0, n_jobs=1), X_qual_demog),
                ("B_quality_demog_birth_rf_SENSITIVITY", RandomForestClassifier(300, min_samples_leaf=5, random_state=0, n_jobs=1), X_qual_demog_birth),
                ("probe_window_count_lr", make_pipeline(StandardScaler(), LogisticRegression(C=1.0)), win_counts),
                ("probe_word_count_lr", make_pipeline(StandardScaler(), LogisticRegression(C=1.0)), word_counts),
                ("probe_text_valid_frac_lr", make_pipeline(StandardScaler(), LogisticRegression(C=1.0)), tvalid_frac),
                ("B_lr_wavlm_raw", make_pipeline(StandardScaler(), PCA(20, random_state=0), LogisticRegression(C=0.1, max_iter=2000)), Am),
                ("B_lr_wavlm_deconf_quality", make_pipeline(StandardScaler(), PCA(20, random_state=0), LogisticRegression(C=0.1, max_iter=2000)), Am_dc_q),
                ("B_lr_wavlm_deconf_qual_demog", make_pipeline(StandardScaler(), PCA(20, random_state=0), LogisticRegression(C=0.1, max_iter=2000)), Am_dc_qd),
                ("B_lr_wavlm_deconf_qual_demog_birth", make_pipeline(StandardScaler(), PCA(20, random_state=0), LogisticRegression(C=0.1, max_iter=2000)), Am_dc_qdb),
            ]

            for mname, mdl, Xmat in specs:
                mdl.fit(Xmat[otr], y[otr])
                p_te = mdl.predict_proba(Xmat[ote])[:, 1]
                fold_rows.append(dict(
                    model=mname,
                    seed=seed,
                    fold=fold,
                    auc=float(roc_auc_score(y[ote], p_te)),
                    bac=float(balanced_accuracy_score(y[ote], p_te > 0.5)),
                    spk_auc=float(v3.speaker_auc(d, ote, p_te)),
                ))
                for ii, pp in zip(ote, p_te):
                    oof_rows.append(dict(
                        model=mname, seed=seed, fold=fold,
                        file=d.file.iloc[ii], speaker=d.speaker.iloc[ii],
                        label=int(y[ii]), group_prob=float(pp),
                    ))

    f_df = pd.DataFrame(fold_rows)
    f_df.to_csv(out_res / "confounding_baselines_folds_v3.csv", index=False)
    pd.DataFrame(oof_rows).to_csv(out_res / "confounding_baselines_oof_v3.csv", index=False)

    piv = f_df.pivot(index=["seed", "fold"], columns="model", values="auc")
    sum_rows = []
    for mname, g in f_df.groupby("model", sort=False):
        diff_vs_raw = piv[mname] - piv["B_lr_wavlm_raw"]
        sum_rows.append(dict(
            model=mname,
            auc_mean=float(g.auc.mean()),
            auc_sd=float(g.auc.std(ddof=1)),
            bac_mean=float(g.bac.mean()),
            spk_auc_mean=float(g.spk_auc.mean()),
            spk_auc_sd=float(g.spk_auc.std(ddof=1)),
            diff_vs_wavlm_raw=float(diff_vs_raw.mean()),
            wins_vs_wavlm_raw=int((diff_vs_raw > 0).sum()),
        ))
    s_df = pd.DataFrame(sum_rows)
    s_df.to_csv(out_res / "confounding_baselines_summary_v3.csv", index=False)
    return miss_df, s_df


def audit_wavlm_probe_windows(d: pd.DataFrame, out_res: Path):
    """Check whether high-scoring WavLM probe windows reflect target speaker vs interviewer/music/other."""
    seg_dir = ROOT / "data/processed/seg"
    seg_idx = pd.read_csv(seg_dir / "seg_index.csv")
    tens0 = v3.build_tensors(d, ROOT)
    A_all, _, _, sm_all = tens0
    Am = np.array([A_all[i][sm_all[i]][:, 4:10].astype(np.float32).mean((0, 1)) for i in range(len(d))])
    y = d.label.to_numpy(int)

    rows = []
    # Evaluate on seed 0 outer-test folds (every speaker scored by a probe that never saw them)
    for fold, (otr, ote) in enumerate(outer_splits(d, 0)):
        otr, ote = np.asarray(otr, int), np.asarray(ote, int)
        lr = make_pipeline(StandardScaler(), PCA(20, random_state=0), LogisticRegression(C=0.1, max_iter=2000)).fit(Am[otr], y[otr])
        for idx in ote:
            K = int(sm_all[idx].sum())
            if K < 3:
                continue
            fname = d.file.iloc[idx]
            win_embs = A_all[idx, :K, 4:10].astype(np.float32).mean(1)  # (K, 768)
            wprobs = lr.predict_proba(win_embs)[:, 1]

            # Cosine distance of each window embedding from recording centroid
            centroid = win_embs.mean(0)
            c_norm = np.linalg.norm(centroid) + 1e-9
            w_norms = np.linalg.norm(win_embs, axis=1) + 1e-9
            cos_dist = 1.0 - (win_embs @ centroid) / (w_norms * c_norm)

            wav, sr = sf.read(seg_dir / "audio16k" / f"{fname}.wav", dtype="float32")
            rec_f0_med, _ = faith.estimate_f0_autocorr(wav, sr)
            words_all = json.loads((seg_dir / "transcripts" / f"{fname}.json").read_text(encoding="utf-8"))["words"]
            g_win = seg_idx[seg_idx.file == fname].iloc[:K].reset_index(drop=True)

            order_w = np.argsort(wprobs)
            picks = [
                ("highest_probe_window", int(order_w[-1])),
                ("median_probe_window", int(order_w[len(order_w) // 2])),
                ("lowest_probe_window", int(order_w[0])),
            ]
            for role, wi in picks:
                rw = g_win.iloc[wi]
                ph = faith.measure_window_phenomena(wav, sr, float(rw.start_s), float(rw.end_s), words_all, rec_f0_med)
                rows.append(dict(
                    role=role,
                    label=int(y[idx]),
                    K=K,
                    window_probe_prob=float(wprobs[wi]),
                    emb_cosine_dist_from_rec_centroid=float(cos_dist[wi]),
                    zero_or_lt3_words_flag=bool(ph["n_words"] < 3),
                    low_voicing_music_noise_flag=bool(ph["voicing_fraction"] < 0.15 and ph["n_words"] < 3),
                    **ph,
                ))

    w_df = pd.DataFrame(rows)
    metrics = [
        "window_probe_prob", "emb_cosine_dist_from_rec_centroid",
        "voicing_fraction", "silence_frame_share", "spectral_flatness",
        "f0_shift_semitones", "pitch_register_shift_flag",
        "n_words", "words_per_sec", "zero_or_lt3_words_flag",
        "low_voicing_music_noise_flag", "question_mark_count",
        "second_person_count", "interviewer_cue_flag",
    ]
    sum_rows = []
    for col in metrics:
        hi = w_df[w_df.role == "highest_probe_window"][col].dropna().astype(float)
        md = w_df[w_df.role == "median_probe_window"][col].dropna().astype(float)
        lo = w_df[w_df.role == "lowest_probe_window"][col].dropna().astype(float)
        sum_rows.append(dict(
            metric=col,
            n_recordings=int(len(hi)),
            highest_probe_win_mean=float(hi.mean()),
            median_probe_win_mean=float(md.mean()),
            lowest_probe_win_mean=float(lo.mean()),
            diff_high_minus_low=float(hi.mean() - lo.mean()),
            diff_high_minus_median=float(hi.mean() - md.mean()),
        ))
    out_df = pd.DataFrame(sum_rows)
    out_df.to_csv(out_res / "wavlm_probe_window_audit_v3.csv", index=False)
    return out_df


def extract_old_transcript_tokens(p: Path) -> list[str]:
    obj = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(obj, dict):
        if "words" in obj and isinstance(obj["words"], list):
            return [str(w["w"] if isinstance(w, dict) else w) for w in obj["words"]]
        if "segments" in obj and isinstance(obj["segments"], list):
            words = []
            for s in obj["segments"]:
                if isinstance(s, dict) and "words" in s and s["words"]:
                    for w in s["words"]:
                        words.append(str(w.get("word", w.get("w", ""))))
                elif isinstance(s, dict) and "text" in s:
                    words.extend(str(s["text"]).split())
            return words
        if "text" in obj:
            return str(obj["text"]).split()
    return []


def compute_text_metrics(raw_words: list[str]) -> dict:
    toks = [re.sub(r"[^a-z']", "", w.lower()) for w in raw_words]
    toks = [t for t in toks if t]
    n = len(toks)
    if n == 0:
        return dict(n_words=0, filler_count=0, filler_rate=0.0, imm_rep_count=0, imm_rep_rate=0.0, bigram_rep_rate=0.0, prompt_echo_hits=0)
    fillers = sum(t in FILLERS for t in toks)
    imm_rep = sum(a == b for a, b in zip(toks[:-1], toks[1:]))
    bigrams = list(zip(toks[:-1], toks[1:]))
    bg_rep = (1.0 - len(set(bigrams)) / len(bigrams)) if bigrams else 0.0
    joined = " ".join(toks)
    echo_hits = sum(joined.count(ph) for ph in PROMPT_PHRASES)
    return dict(
        n_words=n,
        filler_count=int(fillers),
        filler_rate=float(fillers / n),
        imm_rep_count=int(imm_rep),
        imm_rep_rate=float(imm_rep / max(1, n - 1)),
        bigram_rep_rate=float(bg_rep),
        prompt_echo_hits=int(echo_hits),
    )


def audit_asr(d: pd.DataFrame, out_res: Path):
    seg_tr_dir = ROOT / "data/processed/seg/transcripts"
    old_tr_dir = ROOT / "data/processed/transcripts"
    old_ling = pd.read_csv(ROOT / "data/processed/features_linguistic.csv").set_index("file")

    has_old_json = old_tr_dir.exists() and len(list(old_tr_dir.glob("*.json"))) >= 275
    rec_rows = []
    for r in d.itertuples():
        f = r.file
        v3_obj = json.loads((seg_tr_dir / f"{f}.json").read_text(encoding="utf-8"))
        assert v3_obj.get("model") == "small.en", f"Unexpected model in {f}: {v3_obj.get('model')}"
        v3_raw = [w["w"] for w in v3_obj["words"]]
        v3_m = compute_text_metrics(v3_raw)

        ol = old_ling.loc[f]
        row = dict(
            file=f,
            speaker=r.speaker,
            label=int(r.label),
            v3_asr_model=v3_obj.get("model"),
            v3_n_words=v3_m["n_words"],
            v0_n_words=int(ol["n_words"]),
            word_count_diff_v3_minus_v0=int(v3_m["n_words"] - int(ol["n_words"])),
            v3_filler_rate=v3_m["filler_rate"],
            v0_filler_rate=float(ol["filler_rate"]),
            v3_imm_rep_rate=v3_m["imm_rep_rate"],
            v0_imm_rep_rate=float(ol["immediate_rep_rate"]),
            v3_bigram_rep_rate=v3_m["bigram_rep_rate"],
            v0_bigram_rep_rate=float(ol["bigram_rep"]),
            v3_prompt_echo_hits=v3_m["prompt_echo_hits"],
        )
        if has_old_json and (old_tr_dir / f"{f}.json").exists():
            old_raw = extract_old_transcript_tokens(old_tr_dir / f"{f}.json")
            old_m = compute_text_metrics(old_raw)
            s_v3 = set(re.sub(r"[^a-z']", "", w.lower()) for w in v3_raw) - {""}
            s_v0 = set(re.sub(r"[^a-z']", "", w.lower()) for w in old_raw) - {""}
            jacc = len(s_v3 & s_v0) / max(1, len(s_v3 | s_v0))
            row["vocab_jaccard_v3_vs_v0"] = float(jacc)
            row["v0_json_filler_count"] = old_m["filler_count"]
            row["v3_json_filler_count"] = v3_m["filler_count"]
        rec_rows.append(row)

    asr_df = pd.DataFrame(rec_rows)
    asr_df.to_csv(out_res / "asr_audit_recordings_v3.csv", index=False)

    # Speaker-level group contrasts under V0 ASR vs V3 prompted small.en ASR
    spk_asr = asr_df.groupby("speaker").agg(
        label=("label", "first"),
        v3_n_words=("v3_n_words", "mean"),
        v0_n_words=("v0_n_words", "mean"),
        v3_filler_rate=("v3_filler_rate", "mean"),
        v0_filler_rate=("v0_filler_rate", "mean"),
        v3_imm_rep_rate=("v3_imm_rep_rate", "mean"),
        v0_imm_rep_rate=("v0_imm_rep_rate", "mean"),
        v3_bigram_rep_rate=("v3_bigram_rep_rate", "mean"),
        v0_bigram_rep_rate=("v0_bigram_rep_rate", "mean"),
    )

    def hedges_g(x1, x0):
        n1, n0 = len(x1), len(x0)
        s = np.sqrt(((n1 - 1) * np.var(x1, ddof=1) + (n0 - 1) * np.var(x0, ddof=1)) / (n1 + n0 - 2))
        if s < 1e-12:
            return 0.0
        J = 1.0 - 3.0 / (4.0 * (n1 + n0) - 9.0)
        return float(J * (np.mean(x1) - np.mean(x0)) / s)

    sum_rows = []
    for feat_base, v3_col, v0_col in [
        ("n_words", "v3_n_words", "v0_n_words"),
        ("filler_rate", "v3_filler_rate", "v0_filler_rate"),
        ("immediate_rep_rate", "v3_imm_rep_rate", "v0_imm_rep_rate"),
        ("bigram_rep_rate", "v3_bigram_rep_rate", "v0_bigram_rep_rate"),
    ]:
        rho, _ = stats.spearmanr(asr_df[v3_col], asr_df[v0_col])
        g_v3 = hedges_g(spk_asr[spk_asr.label == 1][v3_col], spk_asr[spk_asr.label == 0][v3_col])
        g_v0 = hedges_g(spk_asr[spk_asr.label == 1][v0_col], spk_asr[spk_asr.label == 0][v0_col])
        sum_rows.append(dict(
            measure=feat_base,
            v3_recording_mean=float(asr_df[v3_col].mean()),
            v0_recording_mean=float(asr_df[v0_col].mean()),
            ratio_v3_over_v0=float(asr_df[v3_col].mean() / max(1e-12, asr_df[v0_col].mean())),
            spearman_r_across_275_recordings=float(rho),
            hedges_g_dementia_vs_comp_v3=g_v3,
            hedges_g_dementia_vs_comp_v0=g_v0,
            total_prompt_echo_hits_v3=int(asr_df.v3_prompt_echo_hits.sum()),
            mean_vocab_jaccard=float(asr_df["vocab_jaccard_v3_vs_v0"].mean()) if "vocab_jaccard_v3_vs_v0" in asr_df else np.nan,
        ))
    asr_sum_df = pd.DataFrame(sum_rows)
    asr_sum_df.to_csv(out_res / "asr_audit_summary_v3.csv", index=False)
    return asr_sum_df


def main():
    out_res = ROOT / "data/results/v3"
    out_res.mkdir(parents=True, exist_ok=True)
    d, _ = load_candidates(ROOT)

    print("1. Running chronology provenance audit...")
    chron = audit_chronology(out_res)
    print(json.dumps(chron, indent=2))

    print("\n2. Running demographics missingness & confounding baselines...")
    miss_df, conf_df = build_demographics_and_confounders(d, out_res)
    print("\n=== Demographics Missingness ===")
    print(miss_df[["variable", "speakers_non_missing", "speakers_missing_pct", "dementia_speakers_missing", "comparison_speakers_missing", "modeling_treatment"]].to_string(index=False))
    print("\n=== Confounding & Deconfounded Probe Summary (25 Outer Folds) ===")
    print(conf_df.round(4).to_string(index=False))

    print("\n3. Running targeted high-scoring WavLM probe window audit...")
    win_aud = audit_wavlm_probe_windows(d, out_res)
    print("\n=== High- vs Median- vs Low-Scoring WavLM Probe Windows ===")
    print(win_aud.round(4).to_string(index=False))

    print("\n4. Running ASR disfluency & transcript consistency audit...")
    asr_sum = audit_asr(d, out_res)
    print("\n=== ASR Audit Summary (V3 prompted small.en vs Historical V0/V2 Transcripts) ===")
    print(asr_sum.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
