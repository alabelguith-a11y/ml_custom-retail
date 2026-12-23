# Customer Behavioral Analysis for Retail E-commerce

## Overview
Predicts which customers of a gift e-commerce shop will **not buy again in the next 90 days** (churn), compares six classifiers, and serves the chosen one in a Flask app.

![The app: every customer placed by predicted risk](reports/app.png)

## Run
Windows: use `venv\Scripts\activate`. All commands run from the repo root.
```
python -m venv venv && . venv/bin/activate
pip install -r requirements.txt
python scr/app.py            # open http://127.0.0.1:5000
```
Rebuild everything:
```
python scr/churn_data.py     # datasets (downloads the 23 MB source once)
python scr/train.py          # compare models, save the best (about 15 s)
python scr/preprocessing.py  # original course pipeline: PCA, SMOTE, exports
python -m pytest
```

## Data
The original file defines `Churn` as exactly `Recency > 90`, so a model trained on it only reads the answer back.
The models here use the source transactions of the same 4,372 customers ([UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail), CC BY 4.0):

| Set | Features use purchases before | Churn measured over | Customers | Churn |
|---|---|---|---|---|
| Train | 12 June 2011 | the next 90 days | 2,811 | 52.0% |
| Test | 10 September 2011 | the next 90 days | 3,370 | 43.1% |

## Results
Scores and checks: `models/results/churn_comparison.json`. AUC: 0.5 is guessing, 1.0 is perfect.

![Model comparison](reports/model_comparison.png)

## API
The answer also gives `similar_customers_left`: the share of September customers in the same fifth of scores who really left.
```
curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" \
  -d '{"recency_days":10,"tenure_days":200,"orders":6,"revenue":1500.5,"items":900,"unique_products":60,"cancelled_orders":0,"orders_last_90d":3}'
```

---
**Author:** Ala Belguith  
**Academic Year:** 2025-2026  
**Project:** Machine Learning Workshop — GI