"""Hyperliquid OHLCV → CSV (5m / 1h)."""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"


def _timeframe_ms(timeframe: str) -> int:
    import ccxt

    return int(float(ccxt.Exchange.parse_timeframe(timeframe)) * 1000)


def _merge_rows(rows: list[list[float]]) -> list[list[float]]:
    by_ts = {int(r[0]): r for r in rows if r}
    return [by_ts[k] for k in sorted(by_ts)]


def fetch_hyperliquid_ohlcv(
    symbol: str,
    timeframe: str = "5m",
    *,
    start_ms: int | None = None,
    chunk_bars: int = 400,
) -> pd.DataFrame:
    import ccxt

    ex = ccxt.hyperliquid({"enableRateLimit": True})
    tf_ms = _timeframe_ms(timeframe)
    end_ms = int(time.time() * 1000)
    if start_ms is None:
        start_ms = ex.parse8601("2023-01-01T00:00:00Z")
    start_ms = int(start_ms)
    bars: list[list[float]] = []
    cur = start_ms
    while cur < end_ms:
        window_end = min(cur + chunk_bars * tf_ms, end_ms)
        for attempt in range(5):
            try:
                chunk = ex.fetch_ohlcv(
                    symbol,
                    timeframe,
                    since=cur,
                    params={"until": window_end},
                )
                break
            except Exception as exc:
                msg = str(exc)
                is_429 = "429" in msg or "Too Many Requests" in msg
                wait = min(45.0, (2.0 if is_429 else 0.5) * (2**attempt))
                print(f"[HL] {symbol} {timeframe} retry {attempt + 1}: {exc}", flush=True)
                time.sleep(wait)
        else:
            chunk = []
        if chunk:
            filtered = [r for r in chunk if cur <= int(r[0]) <= window_end]
            bars = _merge_rows(bars + filtered)
        cur = window_end + tf_ms
        pause = max(1.2, (ex.rateLimit or 0) / 1000.0)
        time.sleep(pause)

    if not bars:
        raise RuntimeError(f"Nema OHLCV za {symbol} {timeframe}")

    idx = pd.to_datetime([int(r[0]) for r in bars], unit="ms", utc=True)
    df = pd.DataFrame(
        {
            "Open": [float(r[1]) for r in bars],
            "High": [float(r[2]) for r in bars],
            "Low": [float(r[3]) for r in bars],
            "Close": [float(r[4]) for r in bars],
            "Volume": [float(r[5]) if len(r) > 5 else 0.0 for r in bars],
        },
        index=idx,
    )
    return df[~df.index.duplicated(keep="last")].sort_index()


def save_ohlcv_csv(df: pd.DataFrame, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.rename(
        columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )
    out = out.reset_index()
    out = out.rename(columns={out.columns[0]: "date"})
    out.to_csv(path, index=False)
    return path


def coin_key(symbol: str) -> str:
    base = symbol.split("/")[0].strip()
    return base.replace(":", "_")


def csv_path_for(symbol: str, timeframe: str = "5m") -> Path:
    return DATA_DIR / f"{coin_key(symbol)}_{timeframe}.csv"


def ensure_ohlcv_csv(
    symbol: str,
    timeframe: str = "5m",
    *,
    path: Path | None = None,
    refresh: bool = False,
) -> Path:
    path = Path(path or csv_path_for(symbol, timeframe))
    if path.is_file() and not refresh:
        return path
    print(f"Povlačim {symbol} {timeframe} s Hyperliquida…", flush=True)
    df = fetch_hyperliquid_ohlcv(symbol, timeframe)
    save_ohlcv_csv(df, path)
    print(f"Spremljeno {len(df)} barova → {path}", flush=True)
    return path


# Hyperliquid USDC perp — zadani set za batch report
BATCH_SYMBOLS = [
    "BTC/USDC:USDC",
    "ETH/USDC:USDC",
    "SOL/USDC:USDC",
    "NEAR/USDC:USDC",
]


def ensure_near_5m_csv(path: Path | None = None, symbol: str = "NEAR/USDC:USDC", *, refresh: bool = False) -> Path:
    return ensure_ohlcv_csv(symbol, "5m", path=path, refresh=refresh)