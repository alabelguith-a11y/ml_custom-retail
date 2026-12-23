"""
Build the churn datasets from raw transactions.

Features use only purchases BEFORE a cutoff date. Churn = no purchase in the
90 days AFTER it. The answer can therefore never be read from the features.

Source: Online Retail, UCI Machine Learning Repository (CC BY 4.0).
"""

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_ZIP = ROOT / 'data/raw/online_retail.zip'
URL = 'https://archive.ics.uci.edu/static/public/352/online+retail.zip'
OUT_DIR = ROOT / 'data/churn'

HORIZON = pd.Timedelta(days=90)
TEST_CUTOFF = pd.Timestamp('2011-09-10')   # last date with 90 full days after it
TRAIN_CUTOFF = TEST_CUTOFF - HORIZON       # training answers end before the test starts

FEATURES = ['recency_days', 'tenure_days', 'orders', 'revenue', 'items',
            'unique_products', 'cancelled_orders', 'orders_last_90d']


def load_transactions() -> pd.DataFrame:
    if not RAW_ZIP.exists():
        partial = RAW_ZIP.with_suffix('.part')
        urllib.request.urlretrieve(URL, partial)
        partial.rename(RAW_ZIP)
    with zipfile.ZipFile(RAW_ZIP) as z:
        tx = pd.read_excel(io.BytesIO(z.read('Online Retail.xlsx')), engine='calamine')
    tx = tx.dropna(subset=['CustomerID'])
    return tx.assign(CustomerID=tx['CustomerID'].astype(int),
                     amount=tx['Quantity'] * tx['UnitPrice'],
                     cancelled=tx['InvoiceNo'].astype(str).str.startswith('C'))


def snapshot(tx: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """One row per customer who bought before `cutoff`: FEATURES + Churn."""
    bought = tx[~tx['cancelled'] & (tx['Quantity'] > 0) & (tx['UnitPrice'] > 0)]
    past = bought[bought['InvoiceDate'] < cutoff]
    recent = past[past['InvoiceDate'] >= cutoff - HORIZON]
    future = bought[bought['InvoiceDate'].between(cutoff, cutoff + HORIZON, inclusive='left')]
    cancels = tx[tx['cancelled'] & (tx['InvoiceDate'] < cutoff)]

    g = past.groupby('CustomerID')
    df = pd.DataFrame({
        'recency_days': (cutoff - g['InvoiceDate'].max()).dt.days,
        'tenure_days': (cutoff - g['InvoiceDate'].min()).dt.days,
        'orders': g['InvoiceNo'].nunique(),
        'revenue': g['amount'].sum().round(2),
        'items': g['Quantity'].sum(),
        'unique_products': g['StockCode'].nunique(),
    })
    for name, part in [('cancelled_orders', cancels), ('orders_last_90d', recent)]:
        counts = part.groupby('CustomerID')['InvoiceNo'].nunique()
        df[name] = counts.reindex(df.index, fill_value=0)
    df['Churn'] = (~df.index.isin(future['CustomerID'])).astype(int)
    return df


def main() -> None:
    tx = load_transactions()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, cutoff in [('train', TRAIN_CUTOFF), ('test', TEST_CUTOFF)]:
        df = snapshot(tx, cutoff)
        df.to_csv(OUT_DIR / f'{name}.csv')
        print(f'{name}: cutoff {cutoff.date()}, {len(df)} customers, churn {df["Churn"].mean():.1%}')


if __name__ == '__main__':
    main()
