# Early engagement and later conspiracy uploads on YouTube (YouNICon)

Gansey, T. and Nyaiwet, E. Does unusually high early engagement on a channel's first observed conspiracy video predict more conspiracy uploads afterward? Results are associations, not causal effects.

## Layout
- `01_judge/`: the LLM judge. `prompt.py`, `run_judge.py`, `evaluate.py` (harness, see `README_harness.md`); `qwen/` (Qwen3-8B on a Slurm cluster); `api/` (gpt-6-luna scoring through an Azure OpenAI endpoint).
- `02_notebooks/`: `YouNICon_LLM_classification.ipynb` (judge validation and calibration) and `YouNICon_creator_response_analysis.ipynb` (descriptive views analysis, creator-response design, balancing weights, MC-SIMEX, robustness, panel). Outputs are cleared.
- `data/`: where the data goes (empty in git; see `data/README.md`).
- `03_paper/`: LaTeX project (`main.tex`, `tables/`, `figures/`, `references.bib`).
- `04_report/`: short report (tex and pdf).

## Data (not included)
Use the YouNICon corpus (Liaw et al., ICWSM 2023; Zenodo) and the human labels. Put the files in `data/` (see `data/README.md`), or set `YOUNICON_DATA` to another folder. Scores written by the judge scripts go in `data/llm_runs/`, which is not tracked.

## API keys
Never stored in files. Set the key in your shell session, for example `read -s AZURE_OPENAI_API_KEY; export AZURE_OPENAI_API_KEY`.

## Order of work
1. Run the judge on the labeled sample (`01_judge`), then calibrate in `YouNICon_LLM_classification.ipynb`.
2. Score the full corpus (`01_judge/qwen/run_full.py`, or `01_judge/api/score_api_file.py`).
3. Run `YouNICon_creator_response_analysis.ipynb`; it writes tables (`.tex`) and figures.
4. Copy the exported tables and figures into `03_paper/`.
