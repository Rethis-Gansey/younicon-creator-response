#!/usr/bin/env python
"""Standalone full-corpus run of the YouNICon LLM judge (no notebook needed).

It executes sections 1, 2 and 6 of YouNICon_LLM_classification.ipynb, so the prompt, the model and the cache tag
are exactly those of your notebook, and it appends to the same llm_runs/full_results.jsonl.
It can be stopped and restarted at any time: finished videos are skipped.

Environment variables:
  NOTEBOOK       path of the notebook (default: first *LLM_classification*.ipynb next to this script or in DATA_DIR)
  ENDPOINT_FILE  file holding the vLLM address (required)
  WORKERS        parallel requests (default 160)
  CHUNK          rows read from the CSV at a time (default 10000)
  TOTAL          number of videos, only for the progress line (default 596967)
  MAX_VIDEOS     stop after this many new videos in this run (for a test)
"""
import sys, os, json, time, glob, collections
import concurrent.futures as cf
from pathlib import Path


def find_notebook():
    if os.environ.get("NOTEBOOK"): return os.environ["NOTEBOOK"]
    here = Path(__file__).resolve().parent
    for d in (here, here.parent, Path("/home/rg6905/YouNiCon")):
        hits = sorted(glob.glob(str(d / "*LLM_classification*.ipynb")))
        if hits: return hits[0]
    sys.exit("notebook not found: set NOTEBOOK=/path/to/YouNICon_LLM_classification.ipynb")


def load_cells(nb_path):
    cells = json.load(open(nb_path))["cells"]
    ns = {"__name__": "run_full"}
    for key in ("## 1. Config", "## 2. Prompt", "## 6. The judge"):
        for i, c in enumerate(cells):
            if c["cell_type"] == "markdown" and "".join(c["source"]).lstrip().startswith(key):
                code = next(x for x in cells[i + 1:] if x["cell_type"] == "code")
                exec(compile("".join(code["source"]), f"<{key}>", "exec"), ns)
                break
        else:
            sys.exit(f"section not found in the notebook: {key}")
    return ns


def trim_partial_line(path):
    """If a killed job left half a line at the end of the file, cut it so every line stays valid JSON."""
    if not path.exists() or path.stat().st_size == 0: return
    with open(path, "rb+") as f:
        f.seek(-1, 2)
        if f.read(1) == b"\n": return
        size = f.tell(); pos = size
        while pos > 0:
            step = min(1 << 20, pos); pos -= step
            f.seek(pos); block = f.read(step)
            k = block.rfind(b"\n")
            if k >= 0:
                f.truncate(pos + k + 1); print("trimmed a partial last line", flush=True); return
        f.truncate(0)


def main():
    t_start = time.time()
    nb = find_notebook(); print("notebook:", nb, flush=True)
    ns = load_cells(nb)
    if ns["MOCK"] or ns["BACKEND"] != "vllm":
        sys.exit("the notebook config must have MOCK=False and BACKEND='vllm'")
    ns["VLLM_ENDPOINT_FILE"] = Path(os.environ["ENDPOINT_FILE"])
    pd = ns["pd"]; COL = ns["COL"]; judge_one = ns["judge_one"]
    WORKERS = int(os.environ.get("WORKERS", 160)); CHUNK = int(os.environ.get("CHUNK", 10_000))
    TOTAL = int(os.environ.get("TOTAL", 596_967)); MAX_VIDEOS = int(os.environ.get("MAX_VIDEOS", 0)) or None
    FULL_FILE = ns["OUT_DIR"] / "full_results.jsonl"
    tag = f"{ns['MODEL']}:{ns['PROMPT_HASH']}"
    print("tag:", tag, "| workers", WORKERS, "| chunk", CHUNK, flush=True)

    trim_partial_line(FULL_FILE)
    done = set()
    if FULL_FILE.exists():
        with open(FULL_FILE) as f:
            for line in f:
                try: d = json.loads(line)
                except ValueError: continue
                if d.get("tag") == tag and d.get("ok"): done.add(d["video_id"])
    print(f"already done: {len(done):,}", flush=True)

    cols = [COL[k] for k in ("id", "title", "tags", "desc", "transcript")]
    n_new = n_err = n_parse_fail = n_seen = 0
    recent = collections.deque(maxlen=300)          # 1 = answered, 0 = server error
    t0 = time.time(); last_print = 0; aborted = False
    with cf.ThreadPoolExecutor(WORKERS) as ex, open(FULL_FILE, "a") as out:
        for ch in pd.read_csv(ns["VIDEOS_FILE"], usecols=cols, chunksize=CHUNK, low_memory=False):
            ch = ch.rename(columns={COL["id"]: "video_id"})
            n_seen += len(ch)
            ch = ch[~ch.video_id.isin(done)]
            if MAX_VIDEOS: ch = ch.head(max(0, MAX_VIDEOS - n_new))
            if len(ch) == 0:
                if MAX_VIDEOS and n_new >= MAX_VIDEOS: break
                continue
            futs = {ex.submit(judge_one, r): r["video_id"] for r in ch.to_dict("records")}
            for fu in cf.as_completed(futs):
                res = fu.result()
                if res.get("reason") == "api_error":            # server problem: do not save, it is retried next time
                    n_err += 1; recent.append(0)
                    if len(recent) == recent.maxlen and sum(recent) < 0.5 * recent.maxlen:
                        for x in futs: x.cancel()
                        aborted = True; break
                    continue
                recent.append(1); n_new += 1
                if not res.get("ok"): n_parse_fail += 1
                out.write(json.dumps(dict(video_id=futs[fu], tag=tag, **res)) + "\n")
                if n_new % 200 == 0: out.flush()
                if n_new - last_print >= 2000:
                    last_print = n_new; el = time.time() - t0; rate = n_new / el * 60
                    left = TOTAL - len(done) - n_new
                    print(f"{len(done) + n_new:,} / {TOTAL:,} done | {rate:,.0f} videos/min | about {left / rate / 60:.1f} h left"
                          f" | server errors {n_err} | unparsed {n_parse_fail}", flush=True)
            out.flush()
            if aborted or (MAX_VIDEOS and n_new >= MAX_VIDEOS): break
    el = time.time() - t0
    print(f"run finished: {n_new:,} new videos in {el / 60:.1f} min ({n_new / max(el, 1) * 60:,.0f}/min) | server errors {n_err} | unparsed {n_parse_fail}", flush=True)
    if aborted:
        print("ABORTED: more than half of the last 300 requests failed (is the vLLM server alive?)", flush=True); sys.exit(3)
    if MAX_VIDEOS:
        sys.exit(0)
    if n_err == 0:
        (ns["OUT_DIR"] / "full_DONE").write_text(f"{len(done) + n_new} videos, tag {tag}, {time.ctime()}\n")
        print("COMPLETE: marker file llm_runs/full_DONE written", flush=True)
    else:
        print("some requests failed; run again to retry them", flush=True)


if __name__ == "__main__":
    main()
