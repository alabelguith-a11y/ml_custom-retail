"""Churn prediction app: a web form at / and a JSON API at /predict."""

import json
import math

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from churn_data import FEATURES, OUT_DIR, ROOT

app = Flask(__name__)
app.json.sort_keys = False
model = joblib.load(ROOT / 'models/churn_model.joblib')
results = json.loads((ROOT / 'models/results/churn_comparison.json').read_text())
customers = pd.read_csv(OUT_DIR / 'test.csv', index_col='CustomerID')

# Evidence shown with each prediction: how many September customers with a similar score really left.
_scores = model.predict_proba(customers[FEATURES])[:, 1]
band_edges = np.quantile(_scores, [0.2, 0.4, 0.6, 0.8])
band_left = customers['Churn'].groupby(np.digitize(_scores, band_edges)).mean()


def validate(data) -> tuple[dict, list[str]]:
    if not isinstance(data, dict):
        return {}, ['Send a JSON object with: ' + ', '.join(FEATURES)]
    values, errors = {}, []
    for name in FEATURES:
        raw = data.get(name)
        try:
            value = math.nan if isinstance(raw, bool) else float(raw)
        except (TypeError, ValueError, OverflowError):
            value = math.nan
        if not math.isfinite(value) or not 0 <= value <= 1e9:
            errors.append(f'{name} must be a number between 0 and 1,000,000,000')
        elif name != 'revenue' and value != int(value):
            errors.append(f'{name} must be a whole number')
        values[name] = value
    if not errors:
        if values['orders'] < 1:
            errors.append('orders must be at least 1')
        if values['recency_days'] > values['tenure_days']:
            errors.append('recency_days cannot be larger than tenure_days')
        if values['orders'] == 1 and values['recency_days'] != values['tenure_days']:
            errors.append('with one order, recency_days and tenure_days must be equal')
        if values['orders_last_90d'] > values['orders']:
            errors.append('orders_last_90d cannot be larger than orders')
    return values, errors


@app.get('/')
def home():
    return render_template('index.html', results=results,
                           average=customers['Churn'].mean(),
                           bands=band_edges.round(4).tolist(),
                           crowd=list(zip(customers.index.tolist(), _scores.round(4).tolist(),
                                          customers['Churn'].tolist())))


@app.get('/customers/<int:customer_id>')
def customer(customer_id):
    """A real September customer, with what they actually did next."""
    if customer_id not in customers.index:
        return jsonify(errors=[f'No customer {customer_id} in the September data']), 404
    row = customers.loc[customer_id]
    return jsonify(features={f: row[f].item() for f in FEATURES}, actually_churned=bool(row['Churn']))


@app.post('/predict')
def predict():
    values, errors = validate(request.get_json(silent=True))
    if errors:
        return jsonify(errors=errors), 400
    p = float(model.predict_proba(pd.DataFrame([values], columns=FEATURES))[0, 1])
    return jsonify(churn_probability=round(p, 4), churn=p >= 0.5, model=results['chosen'],
                   similar_customers_left=round(float(band_left[np.digitize(p, band_edges)]), 4))


@app.errorhandler(HTTPException)
def http_error(e):
    return jsonify(errors=[e.description]), e.code


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000)
