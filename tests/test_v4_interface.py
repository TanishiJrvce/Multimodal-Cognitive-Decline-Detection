"""The demo and dashboard must show V4 results that match the saved tables, held out, without real names."""
import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))
import v4_scores


@pytest.fixture(scope="module")
def clips():
    return pd.read_csv(ROOT / "demo/clips.csv").set_index("clip_id")


@pytest.fixture(scope="module")
def loaded(clips):
    return v4_scores.load_v4(ROOT, clips)


def test_every_clip_has_its_own_heldout_v4_score(clips, loaded):
    scores, _ = loaded
    assert set(scores) == set(clips.index)
    o = pd.read_csv(ROOT / "data/results/v4/oof_predictions_v4.csv", low_memory=False)
    o = o[(o["mode"] == v4_scores.MODE) & (o.model == v4_scores.MODEL) & (o.seed == 0)]
    raw = {v4_scores.sha16(f): (p, k) for f, p, k in zip(o.file, o.prob_rec_prior, o.fold)}
    for cid, r in clips.iterrows():
        p, fold = raw[r.file_sha256]
        assert scores[cid]["prob"] == p and fold == r.fold


def test_summary_matches_v4_table(loaded):
    s = pd.read_csv(ROOT / "data/results/v4/summary_metrics_v4.csv")
    row = s[(s["mode"] == v4_scores.MODE) & (s.model == v4_scores.MODEL)].iloc[0]
    assert loaded[1]["rec_acc"] == round(row.fold_rec_acc_mean, 3)


def test_fold_mismatch_is_refused(clips):
    bad = clips.copy()
    bad.loc[bad.index[0], "fold"] = (bad.fold.iloc[0] + 1) % 5
    with pytest.raises(ValueError):
        v4_scores.load_v4(ROOT, bad)


def test_no_names_reach_the_browser(loaded):
    m = pd.read_csv(ROOT / "data/processed/manifest.csv")
    page = (ROOT / "dashboard/index.html").read_text(encoding="utf-8")
    payload = json.dumps(loaded[0])
    for name in set(m.speaker) | set(m.file):
        assert name not in page and name not in payload


def test_page_handles_every_server_event():
    kinds = set(re.findall(r'ev\("(\w+)"', (ROOT / "demo/server.py").read_text(encoding="utf-8"))) - {"done"}
    page = (ROOT / "demo/static/index.html").read_text(encoding="utf-8")
    assert "v4" in kinds
    assert kinds <= set(re.findall(r"async (\w+)\(e\)", page))


def test_static_ids_do_not_clash_with_generated_rows():
    """Rows get ids such as pv0..pv19 at run time; a static id of the same form would swallow its value."""
    page = (ROOT / "demo/static/index.html").read_text(encoding="utf-8")
    static = re.findall(r'id="([\w-]+)"', page.split("<script>")[0])
    generated = re.findall(r'id="(\w+)\$\{i\}"', page)
    assert len(static) == len(set(static))
    assert generated and not [s for s in static for g in generated if re.fullmatch(g + r"\d+", s)]
