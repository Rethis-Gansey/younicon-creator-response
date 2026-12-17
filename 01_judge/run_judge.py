"""Run a judge over a CSV of videos. Resumable: results are cached per (model, prompt hash, video_id).
Usage: python run_judge.py --data test_final.csv --out out.jsonl --provider anthropic --model claude-haiku-5-5
Providers: anthropic | openai (any OpenAI-compatible API via --base-url, e.g. Gemini, DeepSeek) | mock | keyword
Keys: ANTHROPIC_API_KEY / OPENAI_API_KEY (or --key-env NAME)."""
import argparse, json, os, re, time, random, concurrent.futures as cf
import pandas as pd
import prompt as P

def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0)); p = float(d["p_conspiracy"]); assert 0 <= p <= 1
        return dict(p=p, label=int(d.get("label", p >= .5)), reason=str(d.get("reason", ""))[:300], ok=True)
    except Exception:
        return dict(p=None, label=None, reason=text[:300], ok=False)

def call_anthropic(a, user):
    import anthropic
    c = anthropic.Anthropic(api_key=os.environ[a.key_env or "ANTHROPIC_API_KEY"])
    r = c.messages.create(model=a.model, max_tokens=150, temperature=0, system=P.SYSTEM,
                          messages=[{"role": "user", "content": user}])
    return r.content[0].text, r.usage.input_tokens, r.usage.output_tokens

def call_openai(a, user):
    from openai import OpenAI
    c = OpenAI(api_key=os.environ[a.key_env or "OPENAI_API_KEY"], base_url=a.base_url)
    r = c.chat.completions.create(model=a.model, max_completion_tokens=150,
        messages=[{"role": "system", "content": P.SYSTEM}, {"role": "user", "content": user}])
    return r.choices[0].message.content, r.usage.prompt_tokens, r.usage.completion_tokens

def call_mock(a, user):  # offline test: noisy keyword-ish guess, no API
    random.seed(hash(user) % 10**6); p = min(1, max(0, .25 + .5 * ("ufo" in user or "illuminati" in user) + random.gauss(0, .15)))
    return json.dumps(dict(p_conspiracy=p, label=int(p >= .5), reason="mock")), len(user) // 4, 30

CALL = dict(anthropic=call_anthropic, openai=call_openai, mock=call_mock)

def one(a, row):
    user = P.build(row)
    for k in range(5):
        try:
            text, ti, to = CALL[a.provider](a, user); r = parse(text); r.update(tok_in=ti, tok_out=to); return r
        except Exception as e:
            time.sleep(2 ** k + random.random())
    return dict(p=None, label=None, reason="api_error", ok=False, tok_in=0, tok_out=0)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k, d in dict(data=None, out=None, provider="anthropic", model="", base_url=None, key_env=None).items(): ap.add_argument("--" + k.replace("_", "-"), default=d)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    df = pd.read_csv(a.data); df = df.head(a.limit) if a.limit else df
    tag = f"{a.provider}:{a.model}:{P.prompt_hash()}"
    done = {}
    if os.path.exists(a.out):
        for l in open(a.out):
            d = json.loads(l)
            if d["tag"] == tag and d["ok"]: done[d["video_id"]] = d
    todo = [r for _, r in df.iterrows() if r["video_id"] not in done]
    print(f"{len(done)} cached, {len(todo)} to run, tag={tag}")
    with open(a.out, "a") as f, cf.ThreadPoolExecutor(a.workers) as ex:
        for r, res in zip(todo, ex.map(lambda r: one(a, r), todo)):
            f.write(json.dumps(dict(video_id=r["video_id"], tag=tag, **res)) + "\n"); f.flush()
