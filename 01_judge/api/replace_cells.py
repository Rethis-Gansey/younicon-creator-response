# ======== CELL R1: test-set evaluation for the replacement judge (replaces section 9; no API calls) ========
# The 400 test videos were scored together with the full run. This cell freezes the settings and evaluates them ONCE.
FULL_FILE = OUT_DIR / f"full_results{SUFFIX}.jsonl"; TEST_FILE = OUT_DIR / f"test_results{SUFFIX}.jsonl"; FREEZE = OUT_DIR / f"frozen_config{SUFFIX}.json"
assert SUFFIX == "_gpt-6-luna" and SCORE_MODE == "verbalized" and PROMPT_HASH == "69e0d4efc3", "set BACKEND='azure' and SCORE_MODE='verbalized' in the config cell and rerun sections 1, 2, 4 and 5"
assert CAL is not None and LOW_T is not None and HIGH_T is not None, "run 8b and 8c on the gpt-6-luna dev scores and set LOW_T, HIGH_T first"
assert not TEST_FILE.exists(), "Test set already evaluated for this judge. Re-doing it after tuning makes the estimate optimistic."
tag_ = f"{MODEL}:{PROMPT_HASH}"; test_ids = set(test.video_id.astype(str)); keep_ = []
with open(FULL_FILE) as f:
    for line in f:
        try: r_ = json.loads(line)
        except Exception: continue
        if r_.get("tag") == tag_ and str(r_.get("video_id")) in test_ids: keep_.append(line if line.endswith("\n") else line + "\n")
print(f"{len(keep_)} result lines for the {len(test)} test videos")
FREEZE.write_text(json.dumps(dict(model=MODEL, prompt_hash=PROMPT_HASH, temperature=TEMPERATURE, low=LOW_T, high=HIGH_T, seed=SEED, calibration=CAL, score_mode=SCORE_MODE), indent=2))
TEST_FILE.write_text("".join(keep_))
res_test = load_results(TEST_FILE)
print(f"scored test videos: {len(res_test)} of {len(test)} (the rest were rejected or failed)")
m_test = evaluate(test, res_test, thr=0.5, ref_prev=REF_PREV)

# ======== CELL R2: load the full run, check completeness, and compare with the Qwen flags ========
res_dev = load_results(OUT_DIR / f"dev_results{SUFFIX}.jsonl")
res_full = load_results(FULL_FILE)
print(f"gpt-6-luna scores: {len(res_full):,} videos | flagged at {HIGH_T}: {(res_full.p >= HIGH_T).mean():.3%} | between {LOW_T} and {HIGH_T}: {res_full.p.between(LOW_T, HIGH_T).mean():.1%}")
try:   # agreement with the Qwen flags (a diagnostic, not a result)
    qf = json.load(open(OUT_DIR / "frozen_config.json")); qs, qi = qf["calibration"]
    qr = load_results(OUT_DIR / "full_results.jsonl", tag=f"Qwen/Qwen3-8B:{qf['prompt_hash']}")
    qr = qr.assign(pq=1 / (1 + np.exp(-(qs * _logit(qr.p_raw) + qi))))[["video_id", "pq"]]
    both = res_full[["video_id", "p"]].merge(qr, on="video_id"); a_, b_ = both.p >= HIGH_T, both.pq >= 0.6
    po = (a_ == b_).mean(); pe = a_.mean() * b_.mean() + (1 - a_.mean()) * (1 - b_.mean())
    print(f"{len(both):,} videos scored by both | flagged by gpt {a_.mean():.3%}, by Qwen {b_.mean():.3%} | both {(a_ & b_).mean():.3%} | agreement {po:.3f} | Cohen kappa {(po - pe) / (1 - pe):.3f}")
except Exception as ex: print("Qwen comparison skipped:", ex)
