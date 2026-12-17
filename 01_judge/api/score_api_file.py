#!/usr/bin/env python
"""Score a file of videos with gpt-6-luna (Azure OpenAI) using the same prompt as the notebook. Standard library only.

  python3 score_api_file.py videos_to_score.csv.gz results_gpt-6-luna.jsonl

  export AZURE_OPENAI_API_KEY=...   (type it with: read -s AZURE_OPENAI_API_KEY; export AZURE_OPENAI_API_KEY)
Optional: WORKERS (default 16), LIMIT (score only the first N rows, for a test), AZURE_ENDPOINT, API_VERSION, EFFORT (none | omit | low ...), MAX_OUT.
It can be stopped and restarted at any time: videos already in the output file are skipped.
"""
import sys, os, re, csv, gzip, json, math, time, random, hashlib, collections
import urllib.request, urllib.error
import concurrent.futures as cf

SCORE_MODE = "verbalized"          # the written probability (the token probability was almost binary for this model)
WORDS_KEPT = 200
TRANSCRIPT_CHARS = 1000
MODEL = "gpt-6-luna"
AZURE_ENDPOINT = os.environ.get("AZURE_ENDPOINT", "https://salamehub6435634729.cognitiveservices.azure.com/")
AZURE_DEPLOYMENT = "gpt-6-luna"
AZURE_API_VERSION = os.environ.get("API_VERSION", "2024-12-01-preview")
EFFORT = None if os.environ.get("EFFORT") == "omit" else os.environ.get("EFFORT", "none")
MAX_OUT = int(os.environ.get("MAX_OUT", 150))
EXPECTED_HASH = "69e0d4efc3"       # prompt hash of the notebook run on the dev set

# ---- prompt: copied from section 2 of the notebook ----
RUBRIC = """You are labeling YouTube videos the way the dataset's human annotators did. They were asked one question:
does this video contain a conspiracy theory?
A conspiracy theory is a proposed plot by powerful people or organizations working together in secret to accomplish
some, usually sinister, goal; or an explanation of an event as caused by a small group acting in secret.
Label 1 (CONSPIRACY) if the title, tags, description or transcript states, promotes, or seriously entertains such a theory,
even in part (for example: chemtrails, a staged event or false flag, a hidden group controlling governments or media,
secret suppressed technology or cures, a New World Order, cover-ups of aliens or deaths).
Label 0 (NOT CONSPIRACY) if the video has no such claim: ordinary news, politics, religion, science, entertainment or
personal content that does not present a secret plot by a powerful group.
Judge what the video says, not just its topic. If it is unclear, give a probability near 0.5."""
SYSTEM = "You are a careful annotator for a research dataset. Follow the rubric exactly and answer only with JSON."
TEMPLATE = """{rubric}

The title, tags and description are as published. The transcript is auto-generated, lowercased, without punctuation, and cut after 1,000 characters.
Base your decision only on this text.

TITLE: {title}
TAGS: {tags}
DESCRIPTION: {description}
TRANSCRIPT (start): {transcript}

{output_spec}"""
OUTPUT_SPEC = {
 "verbalized": 'Return JSON with exactly these keys:\n"p_conspiracy": your probability (0.0 to 1.0) that an expert human annotator would label this video CONSPIRACY,\n"label": 1 or 0,\n"reason": one short sentence.',
 # label first, so its token probability is read before any explanation can rationalise it
 "logprob": 'Return JSON with exactly these keys, in this order:\n"label": 1 if the video contains a conspiracy theory, else 0,\n"reason": one short sentence.',
}
PROMPT_HASH = hashlib.sha256((SYSTEM + TEMPLATE + RUBRIC + OUTPUT_SPEC[SCORE_MODE] + SCORE_MODE).encode()).hexdigest()[:10]

def first_words(s, n=WORDS_KEPT):
    return " ".join(str(s if isinstance(s, str) else "").split()[:n])

def build_prompt(title, tags, desc, transcript):
    f = lambda x: x if isinstance(x, str) else ""
    return TEMPLATE.format(rubric=RUBRIC, output_spec=OUTPUT_SPEC[SCORE_MODE], title=f(title), tags=f(tags),
                           description=first_words(desc), transcript=(transcript if isinstance(transcript, str) else "")[:TRANSCRIPT_CHARS])

TAG = f"{MODEL}:{PROMPT_HASH}"

def post(url, body, headers, timeout=120):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r: return json.loads(r.read())

def call(user):
    body = {"max_completion_tokens": MAX_OUT, "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]}
    if EFFORT: body["reasoning_effort"] = EFFORT
    url = f"{AZURE_ENDPOINT.rstrip('/')}/openai/deployments/{AZURE_DEPLOYMENT}/chat/completions?api-version={AZURE_API_VERSION}"
    return post(url, body, {"api-key": os.environ["AZURE_OPENAI_API_KEY"]})

def parse(text):
    try:
        d = json.loads(re.search(r"\{.*\}", text, re.S).group(0)); p = float(d["p_conspiracy"]); assert 0 <= p <= 1
        return dict(p=p, label=int(d.get("label", p >= .5)), reason=str(d.get("reason", ""))[:300], ok=True)
    except Exception:
        return dict(p=None, label=None, reason=text[:300], ok=False)

def judge(row):
    user = build_prompt(row["title"], row["tags"], row["desc"], row["transcript"]); last = ""
    for k in range(8):
        try:
            d = call(user); r = parse(d["choices"][0]["message"]["content"] or "")
            r.update(tok_in=d["usage"]["prompt_tokens"], tok_out=d["usage"]["completion_tokens"]); return r
        except urllib.error.HTTPError as e:
            msg = e.read().decode()[:300]
            if e.code == 400: return dict(p=None, label=None, reason="rejected: " + msg, ok=False, tok_in=0, tok_out=0)   # content filter or bad request
            if e.code in (401, 403, 404): return dict(p=None, label=None, reason=f"fatal HTTP {e.code}: {msg}", ok=False, tok_in=0, tok_out=0, fatal=True)
            wait = float(e.headers.get("Retry-After") or 2 ** min(k, 6)); last = f"HTTP {e.code}"
            time.sleep(wait + random.random())
        except Exception as e:
            last = str(e)[:100]; time.sleep(2 ** min(k, 5) + random.random())
    return dict(p=None, label=None, reason="api_error: " + last, ok=False, tok_in=0, tok_out=0, transient=True)

def main():
    if len(sys.argv) < 3: sys.exit(__doc__)
    src, out = sys.argv[1], sys.argv[2]
    if PROMPT_HASH != EXPECTED_HASH: sys.exit(f"prompt hash {PROMPT_HASH} differs from the dev-set run ({EXPECTED_HASH}); the scores would not be comparable")
    if not os.environ.get("AZURE_OPENAI_API_KEY"): sys.exit("set AZURE_OPENAI_API_KEY first (read -s AZURE_OPENAI_API_KEY; export AZURE_OPENAI_API_KEY)")
    csv.field_size_limit(10 ** 9)
    done = set()
    if os.path.exists(out):
        with open(out) as f:
            for line in f:
                try: d = json.loads(line)
                except ValueError: continue
                if d.get("tag") == TAG and d.get("ok"): done.add(d["video_id"])
    op = gzip.open if src.endswith(".gz") else open
    with op(src, "rt", newline="", encoding="utf-8") as f: rows = [r for r in csv.DictReader(f) if r["video_id"] not in done]
    if os.environ.get("LIMIT"): rows = rows[:int(os.environ["LIMIT"])]
    workers = int(os.environ.get("WORKERS", 16)); total = len(rows)
    print(f"tag {TAG} | {len(done):,} already done | {total:,} to score | {workers} workers", flush=True)
    if os.path.exists(out) and os.path.getsize(out):                      # repair a half-written last line from a killed run
        with open(out, "rb+") as f:
            f.seek(-1, 2)
            if f.read(1) != b"\n": f.write(b"\n")
    n = n_rej = n_bad = 0; recent = collections.deque(maxlen=200); t0 = time.time(); tin = tout = 0
    with cf.ThreadPoolExecutor(workers) as ex, open(out, "a") as fo:
        futs = {}
        it = iter(rows)
        for r in it:                                                      # bounded queue: keep about 4 requests per worker in flight
            futs[ex.submit(judge, r)] = r["video_id"]
            if len(futs) >= workers * 4: break
        while futs:
            finished, _ = cf.wait(list(futs), return_when=cf.FIRST_COMPLETED)
            for fu in finished:
                vid = futs.pop(fu); res = fu.result()
                if res.get("fatal"): sys.exit("stopping: " + res["reason"])
                if res.get("transient"):
                    recent.append(0); n_bad += 1
                    if len(recent) == recent.maxlen and sum(recent) < 0.5 * recent.maxlen: sys.exit("stopping: more than half of the last 200 requests failed; run again later")
                else:
                    recent.append(1); n += 1; tin += res["tok_in"]; tout += res["tok_out"]
                    if str(res.get("reason", "")).startswith("rejected"): n_rej += 1
                    fo.write(json.dumps(dict(video_id=vid, tag=TAG, **{k: v for k, v in res.items() if k not in ("fatal", "transient")})) + "\n")
                    if n % 100 == 0: fo.flush()
                    if n % 1000 == 0:
                        rate = n / (time.time() - t0) * 60
                        print(f"{len(done) + n:,} / {len(done) + total:,} | {rate:,.0f} videos/min | about {(total - n) / rate / 60:.1f} h left | rejected {n_rej} | failed {n_bad} | cost so far ${(tin * 0.10 + tout * 0.50) / 1e6:.2f}", flush=True)
                nxt = next(it, None)
                if nxt is not None: futs[ex.submit(judge, nxt)] = nxt["video_id"]
    el = time.time() - t0
    print(f"finished: {n:,} scored in {el / 60:.1f} min ({n / max(el, 1) * 60:,.0f}/min) | rejected {n_rej} | failed requests {n_bad} | tokens {tin:,} in / {tout:,} out | about ${(tin * 0.10 + tout * 0.50) / 1e6:.2f}")
    if n_bad: print("some requests failed; run the same command again to retry them")

main()
