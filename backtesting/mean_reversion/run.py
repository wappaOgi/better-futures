"""Pokretanje backtesta + HTML."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_MR_DIR = Path(__file__).resolve().parent
if str(_MR_DIR) not in sys.path:
    sys.path.insert(0, str(_MR_DIR))

import pandas as pd
from backtesting import Backtest

from report_html import write_full_report, write_report
from strategy import MeanReversion

from data_loader import ensure_ohlcv_csv
from main import (  # noqa: E402
    BASE_TIMEFRAME,
    DEFAULT_CSV,
    DEFAULT_SYMBOL,
    OPTIMIZE_GRID,
    PARAM_NAMES,
    default_strategy_params,
    load_data,
)

DEFAULT_HTML = _MR_DIR / "data" / "report.html"


def run_defaults(
    csv_path: Path,
    *,
    cash: float = 100_000,
    commission: float = 0.0005,
):
    """Cijela serija, početni parametri iz strategy.py, trade_start=None."""
    data = load_data(csv_path)
    params = default_strategy_params()
    settings = dict(cash=cash, commission=commission, finalize_trades=True)
    stats = Backtest(data, MeanReversion, **settings).run(**params, trade_start=None)
    return dict(
        csv_path=csv_path,
        params=params,
        stats=stats,
        range_start=data.index[0],
        range_end=data.index[-1],
    )


def run_single_split(
    csv_path: Path,
    *,
    cash: float = 100_000,
    commission: float = 0.0005,
    is_months: int = 12,
    oos_months: int = 4,
):
    data = load_data(csv_path)
    end = data.index[-1]
    is_start = end - pd.DateOffset(months=is_months)
    oos_start = end - pd.DateOffset(months=oos_months)
    settings = dict(cash=cash, commission=commission, finalize_trades=True)

    bt_is = Backtest(data[data.index < oos_start], MeanReversion, **settings)
    stats_is = bt_is.optimize(
        **OPTIMIZE_GRID,
        trade_start=[is_start],
        maximize=lambda s: s["Return [%]"] if s["# Trades"] >= 10 else -1e9,
    )
    params = {n: getattr(stats_is._strategy, n) for n in PARAM_NAMES}
    stats_is = bt_is.run(**params, trade_start=is_start)
    stats_oos = Backtest(data, MeanReversion, **settings).run(**params, trade_start=oos_start)

    return dict(
        csv_path=csv_path,
        params=params,
        is_start=is_start,
        oos_start=oos_start,
        stats_is=stats_is,
        stats_oos=stats_oos,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Mean reversion — run + HTML")
    p.add_argument("csv", nargs="?", type=Path, default=DEFAULT_CSV)
    p.add_argument("--optimize", action="store_true", help="12 mj. IS optimize + 4 mj. OOS")
    p.add_argument("--html", type=Path, nargs="?", const=None, default=None)
    p.add_argument("--cash", type=float, default=100_000)
    p.add_argument("--commission", type=float, default=0.0005)
    p.add_argument("--is-months", type=int, default=12)
    p.add_argument("--oos-months", type=int, default=4)
    p.add_argument("--refresh", action="store_true", help="ponovo povuci 5m s HL")
    args = p.parse_args()

    if args.csv.resolve() == DEFAULT_CSV.resolve():
        ensure_ohlcv_csv(DEFAULT_SYMBOL, BASE_TIMEFRAME, path=args.csv, refresh=args.refresh)
    elif not args.csv.is_file():
        raise SystemExit(f"Nema datoteke: {args.csv}")

    if args.optimize:
        out = run_single_split(
            args.csv,
            cash=args.cash,
            commission=args.commission,
            is_months=args.is_months,
            oos_months=args.oos_months,
        )
        print("NAJBOLJI PARAMETRI:", out["params"])
        print(f"(IS od {out['is_start']}, OOS od {out['oos_start']})\n")
        print("IN-SAMPLE\n", out["stats_is"])
        print("\nOUT-OF-SAMPLE\n", out["stats_oos"])
        html_path = args.html or DEFAULT_HTML
        written = write_report(
            html_path,
            csv_path=out["csv_path"],
            params=out["params"],
            is_start=out["is_start"],
            oos_start=out["oos_start"],
            stats_is=out["stats_is"],
            stats_oos=out["stats_oos"],
        )
        print(f"\nHTML → {written.resolve()}")
        return

    out = run_defaults(args.csv, cash=args.cash, commission=args.commission)
    print("POČETNI PARAMETRI:", out["params"])
    print(f"(baza {BASE_TIMEFRAME}, HTF 1h · signali od prvog bara · {out['range_start']} → {out['range_end']})\n")
    print(out["stats"])
    html_path = args.html or DEFAULT_HTML
    written = write_full_report(
        html_path,
        csv_path=out["csv_path"],
        params=out["params"],
        stats=out["stats"],
        range_start=out["range_start"],
        range_end=out["range_end"],
    )
    print(f"\nHTML → {written.resolve()}")


if __name__ == "__main__":
    main()