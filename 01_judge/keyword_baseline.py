"""Cheap baseline: share of the video's text matching the topic keyword lists. Usage: python keyword_baseline.py data.csv keywords.csv out.jsonl"""
import sys, re, json, pandas as pd
d = pd.read_csv(sys.argv[1]); k = pd.read_csv(sys.argv[2])
kws = {w.replace("_", " ").lower() for cell in k["Final List"] for w in re.findall(r"[\wÀ-ɏıʼ]+(?:_[\wÀ-ɏı]+)*", cell)}
def score(r):
    t = " " + " ".join([r["Title"], r["Tags"], r["Video_Description_200"], r["transcript_200"]]) + " "
    hits = sum(t.count(" " + w + " ") for w in kws); return hits / (len(t.split()) / 100)
s = d.apply(score, axis=1); p = (s / s.quantile(.99)).clip(0, 1)
with open(sys.argv[3], "w") as f:
    for v, x in zip(d.video_id, p): f.write(json.dumps(dict(video_id=v, tag="keyword", p=float(x), label=int(x >= .5), reason="", ok=True, tok_in=0, tok_out=0)) + "\n")
print(len(kws), "keywords")
