# Project details

## What it does
Predicts whether a retail customer will buy nothing in the next 90 days (`Churn` = 1), compares six classifiers and serves the chosen one in a Flask app.

## Components
| Path | Role |
|---|---|
| `scr/churn_data.py` | Builds `data/churn/train.csv` and `test.csv` from raw transactions |
| `scr/train.py` | Tunes and compares models, checks overfitting, saves `models/churn_model.joblib` (tested, used by the app) and `churn_model_final.joblib` (same settings, retrained on June + September, no test score) |
| `scr/app.py`, `scr/templates/` | Flask form and JSON API (`/`, `/predict`, `/customers/<id>`) |
| `scr/preprocessing.py`, `scr/utils.py` | Original course pipeline: cleaning, selection, imputation, PCA, SMOTE |
| `notebooks/` | Exploration and plots; imports the code above |
| `tests/` | Data, leakage and API tests |
| `models/results/churn_comparison.json` | Current scores |

## Run and test
See `README.md`. Tests: `python -m pytest`.

## Key decisions
- Features stop at a cutoff date and churn is measured after it. The test set is a later date, as in real use.
- Many customers appear in both sets, at different dates. The scores describe the same shop later in time, not a new shop.
- Models are tuned and chosen by 5-fold cross-validation on the training set. Among models within one standard error of the best, the one with the smallest train/validation gap is chosen.
- No SMOTE for the new models: the classes are already close to balanced.
- `Age`, `SatisfactionScore` and `SupportTicketsCount` are not used: they are undated and carry no signal (AUC about 0.5).
- The original pipeline drops the columns that reveal `Churn` and splits before anything is fitted on the answers.

## Known limits
- Weak on customers with little history: test AUC is 0.59 for the 559 customers not in the training set and 0.57 for one-order customers, against 0.73 for customers with two or more orders.
- One year of data. Churn is lower in autumn than in summer, so the model overestimates churn in September.
- `app.py` uses Flask's development server on localhost, for demos only.
- `models/results/model_evaluation_2026-04-29_*.json` and `data/processed/retail_customers_selected_features.csv` come from the old leaking version. Do not use them.
