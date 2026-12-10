"""Download only the audio files listed in the train/valid manifests from the public DementiaNet Drive folders.

Resumable: existing non-empty files are skipped. Output: data/raw/audio/<group>/<speaker>/<file>.wav
Missing/unmatched manifest entries are written to data/raw/download_missing.csv.
Usage: python scripts/00_download_audio.py [--limit N]
"""
import argparse, time
from pathlib import Path
import gdown, pandas as pd

FOLDERS = {
    "dementia": "https://drive.google.com/drive/folders/1GKlvbU57g80-ofCOXGwatDD4U15tpJ4S",
    "nodementia": "https://drive.google.com/drive/folders/1jm7w7J8SfuwKHpEALIK6uxR9aQZR1q8I",
}
raw = Path("data/raw")
ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=None)
args = ap.parse_args()

man = pd.concat([pd.read_csv(raw / f, sep="\t") for f in ("train_dm.csv", "valid_dm.csv")], ignore_index=True)
man["group"] = man.path.str.extract(r"/data/([^/]+)/")[0]
man["speaker"] = man.path.str.split("/").str[-2]
man["rel"] = man.speaker + "/" + man.path.str.split("/").str[-1]

listing = {}
for g, url in FOLDERS.items():
    for f in gdown.download_folder(url, skip_download=True, quiet=True, use_cookies=False):
        listing[(g, f.path)] = f.id
print("listed", len(listing), "files on Drive")

todo, missing = [], []
for r in man.itertuples():
    fid = listing.get((r.group, r.rel))
    (todo if fid else missing).append((r, fid))
print(f"manifest {len(man)} | matched {len(todo)} | missing {len(missing)}")
pd.DataFrame([{"group": r.group, "rel": r.rel} for r, _ in missing]).to_csv(raw / "download_missing.csv", index=False)

if args.limit:
    todo = todo[: args.limit]
for i, (r, fid) in enumerate(todo, 1):
    dst = raw / "audio" / r.group / r.rel
    if dst.exists() and dst.stat().st_size > 0:
        continue
    dst.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            if gdown.download(id=fid, output=str(dst), quiet=True):
                break
        except Exception as e:
            print("retry", r.rel, repr(e)[:120]); time.sleep(5 * (attempt + 1))
    print(f"[{i}/{len(todo)}] {r.rel} {dst.stat().st_size / 1e6:.1f} MB" if dst.exists() else f"[{i}/{len(todo)}] FAILED {r.rel}", flush=True)
