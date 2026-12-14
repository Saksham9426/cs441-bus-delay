# CS 441 Final Project: Predicting CUMTD Bus Delays

Saksham Aggarwal and Miraya Jain, CS 441 Applied Machine Learning, Fall 2026, UIUC.

We predict how late a CUMTD bus will reach a campus stop 15, 30 and 45 minutes ahead of its scheduled arrival.

## Data collection
`mtd_logger.py` polls MTD's developer API and saves the raw responses:
- every 30 s: positions of all buses (`getvehicles`)
- every 60 s: MTD's expected departures at 7 campus stops (`getdeparturesbystop`, 60-minute preview)
- every 15 min: current weather in Champaign (Open-Meteo)
- once a day: MTD's GTFS schedule

It runs on GitHub Actions (`.github/workflows/logger.yml`) in ~6-hour chunks, and each chunk commits its data to `data/YYYY-MM-DD/`. Run `python check_data.py` to see how many records have been logged per day.

Data was collected from Dec 1 to Dec 10, 2026. The raw logs are in `data/` (one folder per day).

## Modeling pipeline
Requires Python 3.10+ with `pandas pyarrow numpy scikit-learn lightgbm matplotlib`. Run from the repo root, in order:

| Step | Script | Output |
|---|---|---|
| 1 | `python pipeline/load_logs.py` | flat tables of bus positions, MTD departure predictions and weather (`pipeline/tables/`) |
| 2 | `python pipeline/detect_arrivals.py` | the actual arrival time of each bus at each logged stop, from GPS (our labels) |
| 3 | `python pipeline/build_features.py` | one example per arrival and horizon (15/30/45 min), using only data logged before the prediction time |
| 4 | `python pipeline/train_eval.py` | tunes LightGBM on Dec 7, retrains on Dec 1 to 7, tests once on Dec 8 to 9 |
| 5 | `python pipeline/analysis.py` | breakdowns, bootstrap tests and plots in `results/` |

Splits: train Dec 1 to 6, validation Dec 7, test Dec 8 to 9 (by service day).

## Main result (test days, Dec 8 to 9, 13,740 predictions)
| Method | MAE (min) | RMSE (min) | Within 2 min |
|---|---|---|---|
| Timetable (assume on time) | 3.20 | 4.41 | 43.7% |
| MTD live estimate | 2.82 | 3.87 | 48.0% |
| Historical average lookup | 2.06 | 2.88 | 61.2% |
| Linear regression (baseline) | 2.04 | 2.83 | 61.2% |
| LightGBM (proposed) | **1.82** | **2.65** | **67.7%** |

Full tables are in `results/test_results.csv`, `results/analysis.txt` and the other files in `results/`.
