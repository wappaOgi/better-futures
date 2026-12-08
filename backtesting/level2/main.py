"""CLI: Hyperliquid L2 — REST snapshot ili live WebSocket + JSON snimanje.

  python3 backtesting/level2/main.py snapshot BTC/USDC:USDC
  python3 backtesting/level2/main.py stream BTC/USDC:USDC ETH/USDC:USDC
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from level2_feed import DEFAULT_SYMBOLS, append_snapshot, data_path, get_manager


def cmd_snapshot(symbol: str) -> None:
    import ccxt

    ex = ccxt.hyperliquid()
    ob = ex.fetch_order_book(symbol, limit=20)
    print("bids[:5]:", ob["bids"][:5])
    print("asks[:5]:", ob["asks"][:5])
    append_snapshot(symbol, ob)
    print("spremljeno →", data_path(symbol))


def cmd_stream(symbols: list[str]) -> None:
    mgr = get_manager()
    mgr.start(symbols)
    print(f"L2 stream: {symbols}  (Ctrl+C za stop)")
    try:
        while mgr.running:
            mgr.get_feed()
            import time

            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nstop…")
    finally:
        mgr.stop()


def main() -> None:
    p = argparse.ArgumentParser(description="Hyperliquid L2 recorder")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("snapshot", help="jedan REST order book + append JSONL")
    ps.add_argument("symbol", nargs="?", default=DEFAULT_SYMBOLS[0])

    pst = sub.add_parser("stream", help="ccxt.pro watch_order_book + JSONL")
    pst.add_argument("symbols", nargs="*", default=DEFAULT_SYMBOLS[:2])

    args = p.parse_args()
    if args.cmd == "snapshot":
        cmd_snapshot(args.symbol)
    else:
        cmd_stream(args.symbols)


if __name__ == "__main__":
    main()