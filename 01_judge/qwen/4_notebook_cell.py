# STAGE 4: paste this cell into the YouNICon notebook AFTER section 6 (it replaces _model_call).
# Run the notebook ON the cluster (e.g. Jupyter OnDemand), so it can reach the GPU node.
# Also set in section 1:  MOCK = False,  WORKERS = 32  (a local server handles many requests at once).
import json, urllib.request, pathlib, random

VLLM_BASE = pathlib.Path("/path/to/endpoint.txt").read_text().strip()   # EDIT: full path to endpoint.txt
# The server registers the model under its folder path when run offline, so ask it for the real id
SERVED_ID = json.loads(urllib.request.urlopen(f"{VLLM_BASE}/models", timeout=30).read())["data"][0]["id"]
LOCAL_MODEL = "Qwen/Qwen3-8B"   # readable label used for the result files

def _model_call(user):
    if MOCK:
        rnd = random.Random(hash(user) % 10**6)
        p = min(1, max(0, .25 + .5 * ("ufo" in user or "illuminati" in user) + rnd.gauss(0, .15)))
        return json.dumps(dict(p_conspiracy=p, label=int(p >= .5), reason="mock")), len(user) // 4, 30
    body = {"model": SERVED_ID, "max_tokens": 150, "temperature": 0.0,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"{VLLM_BASE}/chat/completions", json.dumps(body).encode(),
                                 {"content-type": "application/json", "authorization": "Bearer none"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"]["content"], d["usage"]["prompt_tokens"], d["usage"]["completion_tokens"]

# Results are tagged with MODEL in the cache file, so set this too, or Qwen and Claude runs will mix:
MODEL = LOCAL_MODEL
print("local Qwen client ready:", VLLM_BASE, "| served id:", SERVED_ID)
