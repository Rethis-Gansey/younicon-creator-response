# Data (not tracked by git)

Everything in this folder except this README is ignored by `.gitignore`. Put the files here, or point to another folder with `export YOUNICON_DATA=/path/to/folder` before starting Jupyter (the analysis notebook reads this setting; default `../data`).

## Source files
| File | What it is | Where it comes from |
|---|---|---|
| `all_videos.csv` | One row per video: `video_id, Channel_ID, Title, Video_Description, Tags, transcript, Published_date, Views, Likes, Dislikes, NumComments, Duration` (596,967 videos, 1,607 channels with valid ID, date and views) | YouNICon (Liaw et al., ICWSM 2023; Zenodo) |
| `conspiracy_label.csv` | Human labels (3,161 videos; majority label conspiracy or other) | YouNICon |
| `train_final.csv`, `val_final.csv`, `test_final.csv` | Splits of the labeled videos (`test_final.csv`: random test set, 400 videos) | YouNICon, or made in the judge notebook |

## Files made by the code (in `llm_runs/`)
| File | Made by |
|---|---|
| `labeled_with_text.pkl`, `dev_ids.csv`, `test_ids.csv` | `02_notebooks/YouNICon_LLM_classification.ipynb` |
| `dev_results*.jsonl`, `test_results*.jsonl`, `full_results*.jsonl` | judge scripts in `01_judge/` (suffix `_gpt-6-luna` for the second judge) |
| `frozen_config*.json` | calibration and thresholds, from the judge notebook |
| `videos_all.csv.gz` | `01_judge/api/export_for_api.py --all` (input for gpt-6-luna scoring) |
| `creator_response*/` | outputs of the analysis notebook (tables, figures, analysis datasets) |

The analysis notebook loads the scores from `llm_runs/`, so run the judge steps first (see the main README).
