"""Pokretanje MeanReversion iz CSV (1h) — optimize IS + test OOS."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_MR_DIR = Path(__file__).resolve().parent
if str(_MR_DIR) not in sys.path:
    sys.path.insert(0, str(_MR_DIR))

import pandas as pd
from backtesting import Backtest

from strategy import MeanReversion

DEFAULT_CSV = _MR_DIR / "data" / "NEAR_5m.csv"
DEFAULT_SYMBOL = "NEAR/USDC:USDC"
BASE_TIMEFRAME = "5m"

OPTIMIZE_GRID = dict(
    bb_period=[15, 20],
    bb_stds=[1.5, 2.0],
    htf_rsi_threshold=[50, 55],
    htf_adx_threshold=[25, 30],
    adx_threshold=[20, 25],
    atr_mult=[3.0, 3.5, 4.0, 4.5, 5.0],
)

PARAM_NAMES = (
    "bb_period",
    "bb_stds",
    "htf_rsi_threshold",
    "htf_adx_threshold",
    "adx_threshold",
    "atr_mult",
)


def default_strategy_params() -> dict:
    return {n: getattr(MeanReversion, n) for n in PARAM_NAMES}


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.lower()
    unit = "ms" if pd.api.types.is_numeric_dtype(df["date"]) else None
    df["date"] = pd.to_datetime(df["date"], unit=unit)
    df = df.set_index("date").sort_index()
    out = df.rename(
        columns={
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        }
    )
    if "Volume" not in out.columns:
        out["Volume"] = 0.0
    return out[["Open", "High", "Low", "Close", "Volume"]]


def main() -> None:
    """CLI bez HTML — koristi run.py za izvještaj."""
    from run import main as run_main

    run_main()


if __name__ == "__main__":
    main()