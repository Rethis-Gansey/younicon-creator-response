# YouNICon LLM judge harness
1. Edit RUBRIC in prompt.py to match the YouNICon codebook (current text is a DRAFT).
2. Smoke test (no API): python run_judge.py --data test_final.csv --out mock.jsonl --provider mock --model m
3. Real run: export ANTHROPIC_API_KEY=...; python run_judge.py --data test_final.csv --out haiku.jsonl --provider anthropic --model claude-haiku-5-5
   OpenAI-compatible (OpenAI, Gemini, DeepSeek): --provider openai --model NAME --base-url URL --key-env VAR
4. Score: python evaluate.py --data test_final.csv --pred haiku.jsonl
5. Baseline: python keyword_baseline.py test_final.csv Keywords_List.csv kw.jsonl; python evaluate.py --data test_final.csv --pred kw.jsonl
Runs are resumable and cached per (provider, model, prompt hash). Change the prompt and the hash changes, so old results are not reused.
Judge input: title, tags, Video_Description_200, transcript_200 (not combined200, whose construction is unknown).
