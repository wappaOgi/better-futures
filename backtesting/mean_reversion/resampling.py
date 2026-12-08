"""Resampling nižeg TF-a na viši (npr. 5m → 1h) za HTF indikatore u strategiji."""
from __future__ import annotations

import pandas as pd
from backtesting.lib import OHLCV_AGG, resample_apply

RULE_1H = "1h"
RULE_4H = "4h"


def ohlcv_resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    agg = {c: OHLCV_AGG[c] for c in df.columns if c in OHLCV_AGG}
    if "Close" not in agg:
        raise ValueError("DataFrame mora imati Open/High/Low/Close")
    return df.resample(rule, label="right").agg(agg).dropna()


def resample_apply_htf(rule: str, func, series, *args, **kwargs):
    """Indikator na `rule` svijećama, forward-fill natrag na bazni TF."""
    return resample_apply(rule, func, series, *args, **kwargs)


def resample_apply_htf_ohlc(rule: str, func, df: pd.DataFrame, *args, **kwargs):
    return resample_apply(rule, func, df, *args, **kwargs)