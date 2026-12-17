"""Estimate the input tokens needed to classify every video in all_videos.csv with the judge prompt.
Reads the file in chunks (only the text columns), so memory stays small. Run next to prompt.py.

  python count_tokens.py --videos /home/rg6905/YouNiCon/all_videos.csv
  python count_tokens.py --videos all_videos.csv --api-sample 300 --model claude-haiku-5-5   # exact calibration (needs ANTHROPIC_API_KEY)
Paste the printed JSON summary back to Claude."""
import argparse, json, os, re, sys, numpy as np, pandas as pd
import prompt as P

ap = argparse.ArgumentParser()
ap.add_argument("--videos", required=True)
ap.add_argument("--chunk", type=int, default=20_000)      # rows per chunk; text columns are large, keep this small
ap.add_argument("--max-rows", type=int, default=0)        # 0 = all rows (use for a quick test)
ap.add_argument("--api-sample", type=int, default=0)      # >0: count real tokens for this many rows via Anthropic API
ap.add_argument("--model", default="claude-haiku-5-5")
ap.add_argument("--out-tokens", type=int, default=40)     # assumed reply length per video
a = ap.parse_args()

head = pd.read_csv(a.videos, nrows=0).columns.tolist()
print("columns:", head)
want = ["video_id", "Title", "Tags", "Video_Description", "Video_Description_200", "transcript", "transcript_200"]
use = [c for c in want if c in head]
missing = [c for c in ("Title", "Tags") if c not in head]
if missing or not ({"Video_Description", "Video_Description_200"} & set(head)) or not ({"transcript", "transcript_200"} & set(head)):
    sys.exit(f"Need Title, Tags, a description column and a transcript column. Found: {head}")

def first200(s): return s.fillna("").astype(str).str.split().str[:200].str.join(" ")
def prep(df):
    for c in ("Title", "Tags", "Video_Description", "transcript", "Video_Description_200", "transcript_200"):
        if c in df: df[c] = df[c].fillna("").astype(str)
    if "Video_Description_200" not in df: df["Video_Description_200"] = first200(df["Video_Description"])
    if "transcript_200" not in df: df["transcript_200"] = first200(df["transcript"])
    return df

empty = dict(Title="", Tags="", Video_Description_200="", transcript_200="")
fixed_chars = len(P.SYSTEM) + len(P.build(empty))
fixed_words = len((P.SYSTEM + " " + P.build(empty)).split())
fields = ["Title", "Tags", "Video_Description_200", "transcript_200"]

chars, words, nodesc = [], [], 0
raw_style = dict(upper=0, punct=0, n=0)
rows = 0; sample_rows = []
for ch in pd.read_csv(a.videos, usecols=use, chunksize=a.chunk, low_memory=False):
    ch = prep(ch)
    c = sum(ch[f].str.len() for f in fields) + fixed_chars
    w = sum(ch[f].str.split().str.len() for f in fields) + fixed_words
    chars.append(c.to_numpy()); words.append(w.to_numpy())
    nodesc += int((ch["transcript_200"].str.len() == 0).sum())
    s = ch["transcript_200"].head(200)
    raw_style["upper"] += int(s.str.contains(r"[A-Z]").sum()); raw_style["punct"] += int(s.str.contains(r"[.,!?]").sum()); raw_style["n"] += len(s)
    if a.api_sample and len(sample_rows) < a.api_sample:
        sample_rows += ch.sample(min(len(ch), max(1, a.api_sample // 20)), random_state=len(sample_rows)).to_dict("records")
    rows += len(ch)
    if rows % 100_000 < a.chunk: print(f"  {rows:,} rows", flush=True)
    if a.max_rows and rows >= a.max_rows: break
chars = np.concatenate(chars); words = np.concatenate(words)

res = dict(videos=int(rows), missing_transcript=nodesc,
           fixed_prompt_words=fixed_words, fixed_prompt_chars=fixed_chars,
           mean_words=float(words.mean()), mean_chars=float(chars.mean()),
           p50_chars=float(np.percentile(chars, 50)), p95_chars=float(np.percentile(chars, 95)), max_chars=int(chars.max()),
           tokens_low_1p3_per_word=float(1.3 * words.sum()), tokens_high_chars_div4=float(chars.sum() / 4),
           output_tokens=int(a.out_tokens * rows),
           text_looks_preprocessed=bool(raw_style["n"] and raw_style["upper"] / raw_style["n"] < .01 and raw_style["punct"] / raw_style["n"] < .01))
if a.api_sample and sample_rows:
    import anthropic
    cl = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    tok = []; ch_ = []
    for r in sample_rows[:a.api_sample]:
        n = cl.messages.count_tokens(model=a.model, system=P.SYSTEM, messages=[{"role": "user", "content": P.build(r)}]).input_tokens
        tok.append(n); ch_.append(len(P.SYSTEM) + len(P.build(r)))
    ratio = sum(tok) / sum(ch_)
    res.update(api_sample_n=len(tok), api_mean_tokens=float(np.mean(tok)), api_tokens_per_char=ratio,
               tokens_calibrated_total=float(ratio * chars.sum()), calibrated_model=a.model)
print(json.dumps(res, indent=2))
