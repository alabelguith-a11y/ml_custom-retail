import pytest

from app import app, customers
from churn_data import FEATURES

GOOD = dict(recency_days=10, tenure_days=200, orders=6, revenue=1500.5, items=900,
            unique_products=60, cancelled_orders=0, orders_last_90d=3)


@pytest.fixture
def client():
    return app.test_client()


def test_home_page(client):
    page = client.get('/')
    assert page.status_code == 200
    assert all(f'[{i}, ' in page.text for i in customers.index)   # every customer is in the plot


def test_active_customer_scores_lower_than_inactive(client):
    lost = dict(recency_days=200, tenure_days=200, orders=1, revenue=20, items=5,
                unique_products=2, cancelled_orders=0, orders_last_90d=0)
    low, high = (client.post('/predict', json=x).get_json() for x in (GOOD, lost))
    assert low['churn_probability'] < 0.5 < high['churn_probability']
    assert (low['churn'], high['churn']) == (False, True)
    assert low['similar_customers_left'] < 0.43 < high['similar_customers_left']


def test_a_recent_buyer_is_not_riskier_than_an_old_one(client):
    for orders in (2, 4, 10):
        recent, old = (client.post('/predict', json=GOOD | dict(
            orders=orders, recency_days=days, orders_last_90d=n)).get_json()['churn_probability']
            for days, n in [(1, 1), (180, 0)])
        assert recent < old


@pytest.mark.parametrize('change', [
    {'revenue': None}, {'revenue': 'abc'}, {'revenue': -1}, {'revenue': 'nan'}, {'revenue': 'inf'},
    {'revenue': True}, {'orders': 0}, {'orders': 1.5}, {'recency_days': 300}, {'orders_last_90d': 7},
    {'orders': 1, 'orders_last_90d': 1}])
def test_bad_values_are_refused(client, change):
    r = client.post('/predict', json=GOOD | change)
    assert r.status_code == 400 and r.get_json()['errors']


@pytest.mark.parametrize('body', ['', '[]', '{}', 'not json'])
def test_bad_bodies_are_refused(client, body):
    r = client.post('/predict', data=body, content_type='application/json')
    assert r.status_code == 400 and r.get_json()['errors']


def test_customer_lookup_feeds_predict(client):
    r = client.get(f'/customers/{customers.index[0]}').get_json()
    assert list(r['features']) == FEATURES
    assert client.post('/predict', json=r['features']).status_code == 200
    assert client.get('/customers/1').status_code == 404
