"""Score judge output against labels. Usage: python evaluate.py --data test_final.csv --pred out.jsonl [--tag-contains X]"""
import argparse, json, numpy as np, pandas as pd

def auc(y, s):
    r = pd.Series(s).rank().values; n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def prf(y, yh):
    tp = ((y == 1) & (yh == 1)).sum(); fp = ((y == 0) & (yh == 1)).sum(); fn = ((y == 1) & (yh == 0)).sum()
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1); return p, r, 2 * p * r / max(p + r, 1e-9)

def ece(y, s, bins=10):
    b = np.minimum((s * bins).astype(int), bins - 1); return sum(abs(y[b == k].mean() - s[b == k].mean()) * (b == k).mean() for k in range(bins) if (b == k).any())

def boot(y, s, f, B=1000, seed=0):
    rng = np.random.default_rng(seed); v = [f(y[i], s[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(B))]
    return np.percentile(v, [2.5, 97.5])

def report(y, s, thr=.5, ref_prev=None):
    yh = (s >= thr).astype(int); p, r, f = prf(y, yh)
    out = dict(n=len(y), prevalence=y.mean(), acc=(yh == y).mean(), precision=p, recall=r, f1=f, auc=auc(y, s), ece=ece(y, s))
    lo, hi = boot(y, s, lambda a, b: prf(a, (b >= thr).astype(int))[2]); out["f1_ci"] = (round(float(lo), 3), round(float(hi), 3))
    if ref_prev:  # precision if the positive rate were ref_prev (test sets are often not representative)
        tpr = r; fpr = ((y == 0) & (yh == 1)).sum() / max((y == 0).sum(), 1)
        out[f"precision@prev={ref_prev}"] = tpr * ref_prev / max(tpr * ref_prev + fpr * (1 - ref_prev), 1e-9)
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data"); ap.add_argument("--pred"); ap.add_argument("--ref-prev", type=float, default=0.362)
    a = ap.parse_args(); d = pd.read_csv(a.data)[["video_id", "majority_label"]]
    pr = pd.DataFrame([json.loads(l) for l in open(a.pred)]); n_bad = (~pr.ok).sum()
    m = d.merge(pr[pr.ok].drop_duplicates("video_id", keep="last"), on="video_id")
    print(f"scored {len(m)} of {len(d)}; unparseable/errors {n_bad}; tokens in/out {pr.tok_in.sum()}/{pr.tok_out.sum()}")
    y = m.majority_label.values; s = m.p.values.astype(float)
    for k, v in report(y, s, ref_prev=a.ref_prev).items(): print(f"  {k}: {round(v, 3) if isinstance(v, float) else v}")
    print("threshold sweep (thr: precision / recall / F1)")
    for t in (.2, .3, .4, .5, .6, .7, .8): print(f"  {t}: " + " / ".join(f"{x:.2f}" for x in prf(y, (s >= t).astype(int))))
