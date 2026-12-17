# STAGE 3: smoke test. Run on the cluster (login node or a notebook) once stage 2's log
# says the server is up:   python 3_test_endpoint.py
# Uses only the standard library.
import json, urllib.request, pathlib, time

base = pathlib.Path("endpoint.txt").read_text().strip()      # e.g. http://della-gXXnY:8000/v1
MODEL = json.loads(urllib.request.urlopen(f"{base}/models", timeout=30).read())["data"][0]["id"]

def chat(user, system="Answer only with JSON."):
    body = {"model": MODEL, "max_tokens": 120, "temperature": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "chat_template_kwargs": {"enable_thinking": False}}   # Qwen3: skip long reasoning
    req = urllib.request.Request(f"{base}/chat/completions", json.dumps(body).encode(),
                                 {"content-type": "application/json", "authorization": "Bearer none"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())

t = time.time()
out = chat('Is "the moon landing was staged by nasa" a conspiracy claim? Reply {"label":0 or 1}')
print(out["choices"][0]["message"]["content"])
print("usage:", out["usage"], "| seconds:", round(time.time() - t, 2))
