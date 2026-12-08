"""Backtest + HTML za BTC, ETH, SOL, NEAR (5m, Hyperliquid)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_MR_DIR = Path(__file__).resolve().parent
if str(_MR_DIR) not in sys.path:
    sys.path.insert(0, str(_MR_DIR))

from data_loader import BATCH_SYMBOLS, DATA_DIR, coin_key, ensure_ohlcv_csv
from main import BASE_TIMEFRAME
from report_html import write_batch_index, write_full_report
from run import run_defaults

REPORTS_DIR = DATA_DIR / "reports"
INDEX_HTML = REPORTS_DIR / "index.html"


def run_batch(*, refresh: bool = False, cash: float = 100_000, commission: float = 0.0005) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    index_rows: list[dict] = []

    import time

    for i, symbol in enumerate(BATCH_SYMBOLS):
        if i and refresh:
            time.sleep(3.0)
        coin = coin_key(symbol)
        csv_path = ensure_ohlcv_csv(symbol, BASE_TIMEFRAME, refresh=refresh)
        print(f"\n=== {coin} ({symbol}) ===", flush=True)
        out = run_defaults(csv_path, cash=cash, commission=commission)
        stats = out["stats"]
        report_name = f"{coin}.html"
        write_full_report(
            REPORTS_DIR / report_name,
            csv_path=out["csv_path"],
            params=out["params"],
            stats=stats,
            range_start=out["range_start"],
            range_end=out["range_end"],
        )
        ret = float(stats.get("Return [%]", 0) or 0)
        sharpe = float(stats.get("Sharpe Ratio", 0) or 0)
        trades = int(stats.get("# Trades", 0) or 0)
        print(f"  Return {ret:+.2f}%  Sharpe {sharpe:.3f}  Trades {trades}", flush=True)
        index_rows.append(
            dict(
                coin=coin,
                symbol=symbol,
                return_pct=ret,
                sharpe=sharpe,
                trades=trades,
                report_href=report_name,
            )
        )

    write_batch_index(INDEX_HTML, index_rows)
    return INDEX_HTML


def main() -> None:
    p = argparse.ArgumentParser(description="Batch report: BTC ETH SOL NEAR")
    p.add_argument("--refresh", action="store_true", help="ponovo povuci sve 5m s HL")
    p.add_argument("--cash", type=float, default=100_000)
    p.add_argument("--commission", type=float, default=0.0005)
    args = p.parse_args()
    index = run_batch(refresh=args.refresh, cash=args.cash, commission=args.commission)
    print(f"\nIndeks → {index.resolve()}")


if __name__ == "__main__":
    main()