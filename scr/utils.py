"""
Utility functions for retail customer preprocessing pipeline.
"""

import numpy as np
import pandas as pd


def ip_is_private(ip_str: str) -> int:
    """
    Check if an IP address is private (RFC-1918).
    
    Private ranges:
    - 10.0.0.0 — 10.255.255.255
    - 172.16.0.0 — 172.31.255.255
    - 192.168.0.0 — 192.168.255.255
    
    Args:
        ip_str: IP address string (e.g., "192.168.1.1")
    
    Returns:
        1 if private, 0 if public, -1 if invalid
    """
    if not isinstance(ip_str, str):
        return -1
    
    parts = ip_str.strip().split('.')
    if len(parts) != 4:
        return -1
    
    try:
        a, b = int(parts[0]), int(parts[1])
    except ValueError:
        return -1
    
    # Check RFC-1918 ranges
    if a == 10:
        return 1
    if a == 172 and 16 <= b <= 31:
        return 1
    if a == 192 and b == 168:
        return 1
    
    return 0


def ip_first_octet(ip_str: str) -> float:
    """
    Extract first octet from IP address.
    
    Args:
        ip_str: IP address string
    
    Returns:
        First octet as integer, or NaN if invalid
    """
    if not isinstance(ip_str, str):
        return np.nan
    
    try:
        return int(ip_str.strip().split('.')[0])
    except (ValueError, IndexError):
        return np.nan


def parse_registration_date(dates: pd.Series) -> pd.Series:
    """Parse the three formats mixed in the raw file: ISO, US (4-digit year), UK (2-digit year)."""
    parsed = pd.Series(pd.NaT, index=dates.index, dtype='datetime64[ns]')
    for fmt in ('%Y-%m-%d', '%m/%d/%Y', '%d/%m/%y'):
        parsed = parsed.fillna(pd.to_datetime(dates, format=fmt, errors='coerce'))
    return parsed


def get_high_correlation_pairs(corr_matrix: pd.DataFrame, threshold: float = 0.85) -> list:
    """
    Extract pairs of highly correlated features.
    
    Args:
        corr_matrix: Correlation matrix
        threshold: Correlation threshold (default: 0.85)
    
    Returns:
        List of tuples (feature_a, feature_b, correlation)
    """
    corr_abs = corr_matrix.abs()
    upper_tri = corr_abs.where(
        np.triu(np.ones_like(corr_abs, dtype=bool), k=1)
    )
    
    high_corr_pairs = [
        (col, row, upper_tri.at[row, col])
        for col in upper_tri.columns
        for row in upper_tri.index
        if upper_tri.at[row, col] > threshold
    ]
    
    high_corr_pairs.sort(key=lambda x: x[2], reverse=True)
    
    return high_corr_pairs


def create_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create 6 derived features.
    
    Args:
        df: Input DataFrame with raw features
    
    Returns:
        DataFrame with new engineered features added
    """
    df = df.copy()
    
    # Ratios built on Recency or tenure are left out: they give the answer away.
    df['AvgBasketValue'] = df['MonetaryTotal'] / df['Frequency'].replace(0, np.nan)
    df['CancelPerFreq'] = df['CancelledTransactions'] / (df['Frequency'] + 1)
    df['MaxOrderShare'] = df['MonetaryMax'] / (df['MonetaryTotal'].abs() + 1)
    df['ProdBreadthPerTrans'] = df['UniqueProducts'] / (df['Frequency'] + 1)
    df['HighCancelFlag'] = (
        (df['CancelledTransactions'] / (df['TotalTransactions'] + 1)) > 0.10
    ).astype(int)
    df['RegYearsActive'] = 2011 - df['RegYear']
    
    return df
