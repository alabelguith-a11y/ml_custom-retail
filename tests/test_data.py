import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from churn_data import FEATURES, OUT_DIR, ROOT, snapshot
from preprocessing import RetailPreprocessor
from utils import parse_registration_date


def test_the_three_date_formats():
    got = parse_registration_date(pd.Series(['2010-10-04', '12/09/2009', '04/09/10', 'bad']))
    assert got[:3].dt.strftime('%Y-%m-%d').tolist() == ['2010-10-04', '2009-12-09', '2010-09-04']
    assert pd.isna(got[3])


def tx(*rows):
    df = pd.DataFrame(rows, columns=['CustomerID', 'InvoiceNo', 'InvoiceDate', 'Quantity', 'UnitPrice'])
    return df.assign(InvoiceDate=pd.to_datetime(df['InvoiceDate']), StockCode='A',
                     amount=df['Quantity'] * df['UnitPrice'], cancelled=df['InvoiceNo'].str.startswith('C'))


def test_snapshot_uses_past_for_features_and_future_for_churn():
    cutoff = pd.Timestamp('2011-06-01')
    past = [(1, 'a', '2011-05-22', 2, 5.0), (1, 'b', '2011-01-01', 1, 5.0),
            (1, 'C1', '2011-05-25', -1, 5.0), (2, 'c', '2011-05-01', 1, 3.0), (4, 'd', '2011-05-01', 1, 3.0)]
    future = [(1, 'e', '2011-06-01', 1, 99.0),        # on the cutoff: already the future
              (2, 'f', '2011-08-30', 1, 99.0),        # exactly 90 days later: too late
              (4, 'C2', '2011-06-05', -1, 3.0),       # a cancellation is not a purchase
              (3, 'g', '2011-06-02', 1, 99.0)]        # first purchase after the cutoff
    got = snapshot(tx(*past, *future), cutoff)
    assert got.index.tolist() == [1, 2, 4]
    assert got['Churn'].tolist() == [0, 1, 1]
    assert got.loc[1, FEATURES].tolist() == [10, 151, 2, 15, 3, 1, 1, 1]
    pd.testing.assert_frame_equal(got[FEATURES], snapshot(tx(*past), cutoff)[FEATURES])


@pytest.mark.parametrize('name', ['train', 'test'])
def test_no_column_gives_the_answer_away(name):
    df = pd.read_csv(OUT_DIR / f'{name}.csv')
    for c in FEATURES:
        auc = roc_auc_score(df['Churn'], df[c])
        assert max(auc, 1 - auc) < 0.85, c


def test_original_pipeline_is_leak_free(tmp_path):
    p = RetailPreprocessor(ROOT / 'data/raw/retail_customers_COMPLETE_CATEGORICAL.csv',
                           tmp_path / 'out', tmp_path / 'models')
    p.run_pipeline()
    assert len(list((tmp_path / 'out').glob('*.csv'))) == 12
    assert not p.X_train_scaled.isna().any().any() and not p.X_test_scaled.isna().any().any()
    for c in p.X_test_scaled:
        auc = roc_auc_score(p.y_test, p.X_test_scaled[c])
        assert max(auc, 1 - auc) < 0.85, c
