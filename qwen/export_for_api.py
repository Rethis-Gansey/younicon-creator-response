#!/usr/bin/env python
"""Cluster side: list the videos a second judge should see and write them, already cut to the prompt's length, to one compact file.

  ~/.conda/envs/jup-env/bin/python export_for_api.py [--low 0.2] [--high 1.0] [--all] [--out videos_to_score.csv.gz]

Selects every video whose calibrated Qwen score is in [low, high] (default 0.2 to 1.0, i.e. everything not confidently negative),
plus the whole random test set. --all exports every video. Reads llm_runs/full_results.jsonl and llm_runs/frozen_config.json.
"""
import sys, os, json, math, gzip, csv, argparse
from pathlib import Path
import pandas as pd, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default="/home/rg6905/YouNiCon"); ap.add_argument("--low", type=float, default=0.2); ap.add_argument("--high", type=float, default=1.0)
ap.add_argument("--all", action="store_true"); ap.add_argument("--out", default="videos_to_score.csv.gz")
a = ap.parse_args(); D = Path(a.data_dir); R = D / "llm_runs"
fz = json.load(open(R / "frozen_config.json")); slope, icpt = fz["calibration"]
tag = f"{fz['model']}:{fz['prompt_hash']}"
rows = [json.loads(l) for l in open(R / "full_results.jsonl")]
q = pd.DataFrame([r for r in rows if r["tag"] == tag and r["ok"]]).drop_duplicates("video_id", keep="last")
p = np.clip(q.p.to_numpy(float), 1e-12, 1 - 1e-12); q["p_cal"] = 1 / (1 + np.exp(-(slope * np.log(p / (1 - p)) + icpt)))
test_ids = set(pd.read_csv(R / "test_ids.csv", dtype={"video_id": "string"}).video_id)
keep = set(q.video_id) if a.all else set(q[(q.p_cal >= a.low) & (q.p_cal <= a.high)].video_id) | (test_ids & set(q.video_id))
print(f"Qwen scores: {len(q):,} videos | selected {len(keep):,} ({len(keep) / len(q):.0%}) | of them in the test set: {len(keep & test_ids):,}")
col = dict(id="video_id", title="Title", tags="Tags", desc="Video_Description", transcript="transcript")
cols = list(col.values()); n = 0
fw = lambda s, k=200: " ".join(str(s if isinstance(s, str) else "").split()[:k])
with gzip.open(a.out, "wt", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["video_id", "title", "tags", "desc", "transcript"]); seen = set()
    for ch in pd.read_csv(D / "all_videos.csv", usecols=cols, chunksize=20_000, low_memory=False, dtype={"video_id": "string"}):
        ch = ch[ch.video_id.isin(keep)]
        for r in ch.itertuples(index=False):
            vid, title, tags, desc, tr = r
            if vid in seen: continue
            seen.add(vid); n += 1
            w.writerow([vid, title if isinstance(title, str) else "", tags if isinstance(tags, str) else "", fw(desc), (tr if isinstance(tr, str) else "")[:1000]])
print(f"wrote {n:,} videos to {a.out} ({os.path.getsize(a.out) / 1e6:.0f} MB)")
print(f"estimated cost with gpt-6-luna: about ${n * (890 * 0.10 + 42 * 0.50) / 1e6:.0f}; at about 400 videos/min per 8 workers")
