"""Pozicijske serije (0/1) za Backtesting.py — ista logika kao indicators_backtest."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_BACKTEST_MOD = None


def _load_backtest_module():
    global _BACKTEST_MOD
    if _BACKTEST_MOD is not None:
        return _BACKTEST_MOD
    path = Path(__file__).with_name("indicators_backtest.py")
    argv_bak = sys.argv[:]
    try:
        sys.argv = ["indicators_backtest.py"]
        spec = importlib.util.spec_from_file_location("indicators_backtest_sig", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _BACKTEST_MOD = mod
        return mod
    finally:
        sys.argv = argv_bak


def ensure_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Backtesting.py očekuje Open, High, Low, Close, Volume."""
    out = df.copy()
    for col in ("Open", "High", "Low", "Close"):
        if col not in out.columns:
            raise ValueError(f"Nedostaje stupac {col}")
    if "Volume" not in out.columns:
        out["Volume"] = 1.0
    return out.dropna(subset=["Open", "High", "Low", "Close"])


def position_series(df: pd.DataFrame, family: str, strategy_name: str) -> pd.Series:
    mod = _load_backtest_module()
    df = ensure_ohlcv(df)
    for fam, name, pos in mod.signals(df):
        if fam == family and name == strategy_name:
            return pos.reindex(df.index).fillna(0.0).astype(float)
    raise KeyError(f"Nepoznat signal: {family} / {strategy_name}")


def list_strategy_keys() -> list[tuple[str, str]]:
    """Jedan prolaz signals() na sintetičkom DF da enumeriramo (family, name)."""
    mod = _load_backtest_module()
    idx = pd.date_range("2020-01-01", periods=500, freq="D")
    fake = pd.DataFrame(
        {
            "Open": np.linspace(100, 120, len(idx)),
            "High": np.linspace(101, 121, len(idx)),
            "Low": np.linspace(99, 119, len(idx)),
            "Close": np.linspace(100, 120, len(idx)),
            "Volume": 1.0,
        },
        index=idx,
    )
    return [(fam, name) for fam, name, _ in mod.signals(fake)]


# Predlošci iz dnevnog CSV testa + po jedan reprezentant po obitelji
INDICATOR_CATALOG: list[tuple[str, str]] = [
    ("RSI mean-reversion", "RSI(14) buy<30 exit>70"),
    ("RSI mean-reversion", "RSI(14) buy<20 exit>70"),
    ("RSI mean-reversion", "RSI(10) buy<20 exit>50"),
    ("Donchian breakout", "Donchian 100/50"),
    ("Donchian breakout", "Donchian 50/25"),
    ("Bollinger MR", "BB(30,2.5) mean-rev"),
    ("Bollinger breakout", "BB(50,2.5) breakout"),
    ("SMA crossover", "SMA 20/100"),
    ("EMA crossover", "EMA 30/50"),
    ("Stochastic MR", "Stoch(5) buy<10 exit>70"),
    ("MACD", "MACD(12,26,9)"),
    ("RSI crossover", "RSI brzi 9 iznad sporog 21"),
    ("RSI trend", "RSI(14) > 50"),
    ("Cijena > SMA", "Close > SMA 50"),
    ("Momentum (ROC)", "ROC 63d > 0"),
]

DEFAULT_ETF_TICKERS = [
    "SPY", "QQQ", "IWM", "EFA", "EEM",
    "TLT", "IEF", "LQD", "GLD",
    "XLE", "XLF", "XLK", "XLV", "XLU",
]