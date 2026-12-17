#!/usr/bin/env python
"""Score a small sample of the dev set with an Azure OpenAI / OpenAI model, outside the notebook.

Use it when the notebook session cannot reach the internet (DNS error) but the login node can.
It re-uses sections 1, 2 and 6 of your notebook, so the prompt and the cache tag are identical, and it writes
llm_runs/dev_results_gpt-6-luna.jsonl. The notebook then loads those results without calling the API.

  export AZURE_OPENAI_API_KEY=...        (type it with:  read -s AZURE_OPENAI_API_KEY; export AZURE_OPENAI_API_KEY)
  python score_sample_api.py 100

Optional environment variables: NOTEBOOK, BACKEND (azure | openai), SCORE_MODE (logprob | verbalized), EFFORT (none | low | ... | omit), MAX_OUT, API_VERSION, AZURE_ENDPOINT
"""
import sys, os, json, glob, socket, time
from pathlib import Path
from urllib.parse import urlparse

def find_notebook():
    """The newest notebook that has the Azure/OpenAI backend (older copies of the notebook cannot run this script)."""
    if os.environ.get("NOTEBOOK"): return os.environ["NOTEBOOK"]
    here = Path(__file__).resolve().parent; found = []; seen = []
    for d in (here, here.parent, Path("/home/rg6905/YouNiCon")):
        for p in glob.glob(str(d / "*LLM_classification*.ipynb")):
            seen.append(p)
            if "AZURE_ENDPOINT" in open(p).read(): found.append(p)
    if not found:
        sys.exit("no notebook with the Azure backend found. Notebooks seen: " + (", ".join(seen) or "none") +
                 ". Upload the newest YouNICon_LLM_classification.ipynb to /home/rg6905/YouNiCon (or set NOTEBOOK=/path).")
    return max(found, key=os.path.getmtime)

def load_cells(nb_path, backend):
    cells = json.load(open(nb_path))["cells"]; ns = {"__name__": "score_sample"}
    for key in ("## 1. Config", "## 2. Prompt", "## 6. The judge"):
        for i, c in enumerate(cells):
            if c["cell_type"] == "markdown" and "".join(c["source"]).lstrip().startswith(key):
                src = "".join(next(x for x in cells[i + 1:] if x["cell_type"] == "code")["source"])
                if key == "## 1. Config":
                    src = src.replace('BACKEND  = "vllm"', f'BACKEND  = "{backend}"')
                    if os.environ.get("SCORE_MODE"): src += f'\nSCORE_MODE = "{os.environ["SCORE_MODE"]}"\n'     # logprob | verbalized
                exec(compile(src, f"<{key}>", "exec"), ns); break
        else: sys.exit(f"section not found in the notebook: {key}")
    return ns

def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    nbp = find_notebook(); print("notebook:", nbp)
    backend = os.environ.get("BACKEND", "azure"); ns = load_cells(nbp, backend)
    if "AZURE_ENDPOINT" not in ns or ns["MODEL"] != "gpt-6-luna": sys.exit(f"this notebook gives model {ns['MODEL']}, not gpt-6-luna: it has no Azure backend")
    keyvar = "AZURE_OPENAI_API_KEY" if backend == "azure" else "OPENAI_API_KEY"
    if not os.environ.get(keyvar): sys.exit(f"set {keyvar} first (read -s {keyvar}; export {keyvar})")
    if os.environ.get("EFFORT"): ns["OPENAI_EFFORT"] = None if os.environ["EFFORT"] == "omit" else os.environ["EFFORT"]
    if os.environ.get("MAX_OUT"): ns["MAX_OUT"] = int(os.environ["MAX_OUT"])
    if os.environ.get("API_VERSION"): ns["AZURE_API_VERSION"] = os.environ["API_VERSION"]
    if os.environ.get("AZURE_ENDPOINT"): ns["AZURE_ENDPOINT"] = os.environ["AZURE_ENDPOINT"]
    host = urlparse(ns["AZURE_ENDPOINT"] if backend == "azure" else ns["OPENAI_BASE"]).hostname
    try: socket.getaddrinfo(host, 443); print(f"DNS ok for {host}")
    except OSError as e: sys.exit(f"cannot resolve {host}: {e}. This machine has no internet access.")
    pd, np, OUT_DIR, COL = ns["pd"], ns["np"], ns["OUT_DIR"], ns["COL"]
    lab = pd.read_pickle(OUT_DIR / "labeled_with_text.pkl")
    dev_ids = set(pd.read_csv(OUT_DIR / "dev_ids.csv", dtype={"video_id": "string"}).video_id)
    dev = lab[lab.video_id.isin(dev_ids)].copy()                         # the notebook's dev set, in the same order
    sample = dev.sample(min(n, len(dev)), random_state=ns["SEED"])       # the same videos as the notebook's N_PILOT sample
    print(f"model {ns['MODEL']} | effort {ns['OPENAI_EFFORT']} | score mode {ns['SCORE_MODE']} | {len(sample)} dev videos")
    for _, r in sample.head(3).iterrows():                               # connection and feature check
        user = ns["build_prompt"](r[COL["title"]], r[COL["tags"]], r[COL["desc"]], r[COL["transcript"]])
        text, ti, to, plp = ns["_model_call"](user)
        print(f"  human label {int(r.majority_label)} | tokens in {ti} out {to} | score {plp} | {text[:100]!r}")
    ns["WORKERS"] = int(os.environ.get("WORKERS", 8)); out = OUT_DIR / f"dev_results{ns['SUFFIX']}.jsonl"
    t0 = time.time(); res = ns["run_judge"](sample, out)
    rows = [json.loads(l) for l in open(out)]; tag = f"{ns['MODEL']}:{ns['PROMPT_HASH']}"
    mine = [r for r in rows if r["tag"] == tag and r["video_id"] in set(sample.video_id)]
    rej = [r for r in mine if str(r.get("reason", "")).startswith("rejected")]
    bad = [r for r in mine if not r["ok"] and r not in rej]
    print(f"\n{len(res)} scored | {len(rej)} rejected by the service (content filter or bad request) | {len(bad)} other failures | {time.time() - t0:.0f}s")
    print("tokens in/out:", int(res.tok_in.sum()), "/", int(res.tok_out.sum()), "| per video:", round(res.tok_in.mean()), "/", round(res.tok_out.mean(), 1))
    for r in rej[:3]: print("  rejected example:", r["reason"][:200])
    m = sample[["video_id", "majority_label"]].merge(res[["video_id", "p"]], on="video_id")
    if m.majority_label.nunique() == 2 and len(m) >= 10:
        y, s = m.majority_label.to_numpy(), m.p.to_numpy(); rk = pd.Series(s).rank().to_numpy()
        auc = (rk[y == 1].sum() - (y == 1).sum() * ((y == 1).sum() + 1) / 2) / ((y == 1).sum() * (y == 0).sum())
        print(f"raw scores: accuracy at 0.5 = {((s >= .5) == y).mean():.3f} | AUC = {auc:.3f} | distinct values {len(set(np.round(s, 3)))}")
    print(f"results saved in {out}. In the notebook (section 8) use  res_dev = load_results(OUT_DIR / f\"dev_results{{SUFFIX}}.jsonl\")")
main()
