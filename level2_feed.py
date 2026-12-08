"""Hyperliquid L2 (ccxt / ccxt.pro): live stream, JSON snimanje, ECharts depth opcije."""
from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent / "backtesting" / "level2" / "data"

DEFAULT_SYMBOLS = [
    "BTC/USDC:USDC",
    "ETH/USDC:USDC",
    "SOL/USDC:USDC",
    "ARB/USDC:USDC",
    "DOGE/USDC:USDC",
]

SYMBOL_OPTS = [{"label": s.replace("/USDC:USDC", ""), "value": s} for s in DEFAULT_SYMBOLS]

_DEPTH_LEVELS = 40
_MARKETS_TTL_SEC = 3600.0
_manager: "Level2Manager | None" = None
_replay: "ReplayRecorder | None" = None
_markets_cache: tuple[float, list[dict[str, str]]] | None = None
_candle_cache: dict[tuple[str, str], tuple[float, list[list[float]]]] = {}
_CANDLE_TTL_SEC = 25.0
_CANDLE_BARS = 60
_CANDLE_TF = "1m"


def symbol_file_key(symbol: str) -> str:
    return re.sub(r"[^\w]+", "_", symbol.strip()).strip("_")


def data_path(symbol: str) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR / f"{symbol_file_key(symbol)}.jsonl"


def append_snapshot(symbol: str, ob: dict[str, Any]) -> None:
    bids = ob.get("bids") or []
    asks = ob.get("asks") or []
    if not bids and not asks:
        return
    row = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "symbol": symbol,
        "bids": bids[:_DEPTH_LEVELS],
        "asks": asks[:_DEPTH_LEVELS],
        "nonce": ob.get("nonce"),
        "datetime": ob.get("datetime"),
    }
    path = data_path(symbol)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, separators=(",", ":")) + "\n")


def _fmt_px(x: float) -> str:
    if x >= 1000:
        return f"{x:,.2f}"
    if x >= 1:
        return f"{x:.4f}"
    return f"{x:.6f}"


def price_centered_depth(
    bids: list[list[float]],
    asks: list[list[float]],
    levels: int = _DEPTH_LEVELS,
) -> dict[str, Any]:
    """Dubina: x=cijena (mid u sredini), y=kumulativna veličina — Robinhood / L2 stil."""
    bids = (bids or [])[:levels]
    asks = (asks or [])[:levels]
    if not bids or not asks:
        return {}

    best_bid_p, best_bid_sz = float(bids[0][0]), float(bids[0][1])
    best_ask_p, best_ask_sz = float(asks[0][0]), float(asks[0][1])
    mid = (best_bid_p + best_ask_p) / 2.0
    spread = best_ask_p - best_bid_p

    bid_pts: list[list[float]] = []
    cum = 0.0
    for price, size in reversed(bids):
        cum += float(size)
        bid_pts.append([float(price), cum])

    ask_pts: list[list[float]] = []
    cum = 0.0
    for price, size in asks:
        cum += float(size)
        ask_pts.append([float(price), cum])

    bid_min = bid_pts[0][0]
    ask_max = ask_pts[-1][0]
    half_w = max(mid - bid_min, ask_max - mid, spread * 6, mid * 2e-4)
    half_w *= 1.12
    xmin, xmax = mid - half_w, mid + half_w

    return {
        "bid_pts": bid_pts,
        "ask_pts": ask_pts,
        "mid": mid,
        "xmin": xmin,
        "xmax": xmax,
        "best_bid_p": best_bid_p,
        "best_ask_p": best_ask_p,
        "best_bid_sz": best_bid_sz,
        "best_ask_sz": best_ask_sz,
        "bid_cum": bid_pts[-1][1],
        "ask_cum": ask_pts[0][1],
        "spread": spread,
    }


def echarts_depth_option(
    symbol: str,
    bids: list[list[float]],
    asks: list[list[float]],
    *,
    ts: str | None = None,
) -> dict[str, Any]:
    short = symbol.replace("/USDC:USDC", "")
    meta = price_centered_depth(bids, asks)
    if not meta:
        return {
            "backgroundColor": "#0b0d0e",
            "title": {"text": f"{short} · nema knjige", "left": "center", "textStyle": {"color": "#808191"}},
        }

    mid = meta["mid"]
    ts_suffix = f"  · {ts[-8:]}" if ts and len(ts) > 8 else (f"  · {ts}" if ts else "")
    fp = _fmt_px

    return {
        "backgroundColor": "#0b0d0e",
        "animation": False,
        "title": {
            "text": f"{short}{ts_suffix}",
            "left": "center",
            "top": 2,
            "textStyle": {"color": "#6d6f7a", "fontSize": 11, "fontWeight": 400},
        },
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "cross", "lineStyle": {"color": "#3d4048", "type": "dashed"}},
            "backgroundColor": "rgba(20,22,26,0.96)",
            "borderColor": "#2a2d31",
            "textStyle": {"color": "#e8e9ec", "fontSize": 11},
        },
        "grid": {"left": 12, "right": 12, "top": 72, "bottom": 36, "containLabel": True},
        "graphic": [
            {
                "type": "text",
                "left": "4%",
                "top": 28,
                "style": {
                    "text": f"{fp(meta['best_bid_p'])}\n× {meta['best_bid_sz']:,.4g}",
                    "fill": "#c5ff4a",
                    "fontSize": 15,
                    "fontWeight": 700,
                    "lineHeight": 20,
                },
            },
            {
                "type": "text",
                "right": "4%",
                "top": 28,
                "style": {
                    "text": f"{fp(meta['best_ask_p'])}\n{meta['best_ask_sz']:,.4g} ×",
                    "fill": "#ff5c5c",
                    "fontSize": 15,
                    "fontWeight": 700,
                    "lineHeight": 20,
                    "align": "right",
                },
            },
            {
                "type": "text",
                "left": "center",
                "top": 44,
                "style": {
                    "text": f"Mid {fp(mid)}",
                    "fill": "#e8e9ec",
                    "fontSize": 13,
                    "fontWeight": 600,
                },
            },
            {
                "type": "text",
                "left": "center",
                "top": 58,
                "style": {
                    "text": f"spread {fp(meta['spread'])}",
                    "fill": "#808191",
                    "fontSize": 10,
                },
            },
        ],
        "xAxis": {
            "type": "value",
            "min": meta["xmin"],
            "max": meta["xmax"],
            "axisLine": {"show": False},
            "axisTick": {"show": False},
            "splitLine": {"show": False},
            "axisLabel": {"color": "#808191", "fontSize": 10},
        },
        "yAxis": {
            "type": "value",
            "name": "Size",
            "nameTextStyle": {"color": "#5a5c66", "fontSize": 10},
            "axisLine": {"show": False},
            "axisTick": {"show": False},
            "splitLine": {"lineStyle": {"color": "#1a1c1f", "type": "dashed"}},
            "axisLabel": {"color": "#5a5c66", "fontSize": 9},
        },
        "series": [
            {
                "name": "Bids",
                "type": "line",
                "step": "end",
                "symbol": "none",
                "lineStyle": {"width": 2, "color": "#9ae635"},
                "areaStyle": {
                    "color": {
                        "type": "linear",
                        "x": 1,
                        "y": 0,
                        "x2": 0,
                        "y2": 0,
                        "colorStops": [
                            {"offset": 0, "color": "rgba(197,255,74,0.45)"},
                            {"offset": 1, "color": "rgba(197,255,74,0.04)"},
                        ],
                    }
                },
                "data": meta["bid_pts"],
                "markLine": {
                    "symbol": "none",
                    "silent": True,
                    "lineStyle": {"color": "#e8e9ec", "type": "solid", "width": 1, "opacity": 0.35},
                    "data": [{"xAxis": mid}],
                    "label": {"show": False},
                },
                "markPoint": {
                    "symbol": "circle",
                    "symbolSize": 10,
                    "itemStyle": {"color": "#c5ff4a", "borderColor": "#0b0d0e", "borderWidth": 2},
                    "label": {
                        "show": True,
                        "position": "insideBottom",
                        "distance": 8,
                        "color": "#c5ff4a",
                        "fontSize": 10,
                        "formatter": "Bid",
                    },
                    "data": [{"coord": [meta["best_bid_p"], meta["bid_cum"]]}],
                },
            },
            {
                "name": "Asks",
                "type": "line",
                "step": "start",
                "symbol": "none",
                "lineStyle": {"width": 2, "color": "#ff6b6b"},
                "areaStyle": {
                    "color": {
                        "type": "linear",
                        "x": 0,
                        "y": 0,
                        "x2": 1,
                        "y2": 0,
                        "colorStops": [
                            {"offset": 0, "color": "rgba(255,92,92,0.45)"},
                            {"offset": 1, "color": "rgba(255,92,92,0.04)"},
                        ],
                    }
                },
                "data": meta["ask_pts"],
                "markPoint": {
                    "symbol": "circle",
                    "symbolSize": 10,
                    "itemStyle": {"color": "#ff5c5c", "borderColor": "#0b0d0e", "borderWidth": 2},
                    "label": {
                        "show": True,
                        "position": "insideBottom",
                        "distance": 8,
                        "color": "#ff5c5c",
                        "fontSize": 10,
                        "formatter": "Ask",
                    },
                    "data": [{"coord": [meta["best_ask_p"], meta["ask_cum"]]}],
                },
            },
        ],
    }


def _ts_to_ms(ts: str) -> int | None:
    try:
        return int(datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp() * 1000)
    except (TypeError, ValueError):
        return None


def fetch_candles_last_hour(symbol: str, *, end_ms: int | None = None) -> list[list[float]]:
    """Zadnjih 60×1m svijećnjaka (1 sat). end_ms = završetak prozora (replay)."""
    bucket = str(end_ms // 60_000) if end_ms is not None else "live"
    key = (symbol, bucket)
    now = time.time()
    cached = _candle_cache.get(key)
    if cached and now - cached[0] < _CANDLE_TTL_SEC:
        return cached[1]

    import ccxt

    ex = ccxt.hyperliquid()
    try:
        if end_ms is not None:
            since = end_ms - _CANDLE_BARS * 60_000
            rows = ex.fetch_ohlcv(symbol, _CANDLE_TF, since=since, limit=_CANDLE_BARS)
            rows = [r for r in rows if r[0] <= end_ms][-_CANDLE_BARS:]
        else:
            rows = ex.fetch_ohlcv(symbol, _CANDLE_TF, limit=_CANDLE_BARS)
    except Exception as exc:
        print(f"[L2] ohlcv {symbol}: {exc}", flush=True)
        rows = []

    _candle_cache[key] = (now, rows)
    return rows


def echarts_candle_option(symbol: str, ohlcv: list[list[float]]) -> dict[str, Any]:
    short = symbol.replace("/USDC:USDC", "")
    if not ohlcv:
        return {
            "backgroundColor": "#0b0d0e",
            "title": {
                "text": f"{short} · 1h 1m — nema podataka",
                "left": "center",
                "textStyle": {"color": "#808191", "fontSize": 11},
            },
        }

    labels: list[str] = []
    series_data: list[list[float]] = []
    for row in ohlcv:
        t_ms, o, h, lo, c = row[0], float(row[1]), float(row[2]), float(row[3]), float(row[4])
        dt = datetime.fromtimestamp(t_ms / 1000, tz=timezone.utc)
        labels.append(dt.strftime("%H:%M"))
        series_data.append([o, c, lo, h])

    return {
        "backgroundColor": "#0b0d0e",
        "title": {
            "text": f"{short} · zadnjih 1h (1m)",
            "left": "center",
            "textStyle": {"color": "#808191", "fontSize": 11, "fontWeight": 400},
        },
        "animation": False,
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "cross"},
            "backgroundColor": "rgba(20,22,26,0.95)",
            "borderColor": "#2a2d31",
            "textStyle": {"color": "#e8e9ec", "fontSize": 11},
        },
        "grid": {"left": 44, "right": 16, "top": 36, "bottom": 24},
        "xAxis": {
            "type": "category",
            "data": labels,
            "boundaryGap": True,
            "axisLine": {"lineStyle": {"color": "#2a2d31"}},
            "axisLabel": {"color": "#808191", "fontSize": 9, "interval": 9},
            "splitLine": {"show": False},
        },
        "yAxis": {
            "scale": True,
            "axisLine": {"lineStyle": {"color": "#2a2d31"}},
            "splitLine": {"lineStyle": {"color": "#1e2124"}},
            "axisLabel": {"color": "#808191", "fontSize": 9},
        },
        "series": [
            {
                "name": short,
                "type": "candlestick",
                "data": series_data,
                "itemStyle": {
                    "color": "#c5ff4a",
                    "color0": "#ff5c5c",
                    "borderColor": "#c5ff4a",
                    "borderColor0": "#ff5c5c",
                },
            }
        ],
    }


def attach_candles_to_feed(feed: dict[str, Any]) -> dict[str, Any]:
    coins = feed.get("coins") or {}
    if not coins:
        return feed
    enriched: dict[str, Any] = {}
    for sym, snap in coins.items():
        snap = dict(snap)
        end_ms = _ts_to_ms(snap.get("ts") or "") if feed.get("mode") == "replay" else None
        ohlcv = fetch_candles_last_hour(sym, end_ms=end_ms)
        snap["candles_chart"] = echarts_candle_option(sym, ohlcv)
        enriched[sym] = snap
    out = dict(feed)
    out["coins"] = enriched
    return out


def snapshot_for_ui(
    symbol: str,
    ob: dict[str, Any],
    *,
    ts: str | None = None,
) -> dict[str, Any]:
    bids = ob.get("bids") or []
    asks = ob.get("asks") or []
    ts = ts or datetime.now(timezone.utc).isoformat()
    meta = price_centered_depth(bids, asks)
    return {
        "symbol": symbol,
        "ts": ts,
        "bids_top": bids[:5],
        "asks_top": asks[:5],
        "chart": echarts_depth_option(symbol, bids, asks, ts=ts),
        "best_bid": bids[0] if bids else None,
        "best_ask": asks[0] if asks else None,
        "mid": meta.get("mid") if meta else None,
        "book_rows": _book_table_rows(bids, asks, n=8),
    }


def _book_table_rows(
    bids: list[list[float]],
    asks: list[list[float]],
    *,
    n: int = 8,
) -> list[dict[str, float]]:
    rows = []
    for i in range(n):
        row: dict[str, float] = {}
        if i < len(bids):
            row["bid_p"], row["bid_sz"] = float(bids[i][0]), float(bids[i][1])
        if i < len(asks):
            row["ask_p"], row["ask_sz"] = float(asks[i][0]), float(asks[i][1])
        rows.append(row)
    return rows


def row_to_ui_snap(row: dict[str, Any]) -> dict[str, Any]:
    symbol = row.get("symbol") or "?"
    ob = {"bids": row.get("bids") or [], "asks": row.get("asks") or []}
    return snapshot_for_ui(symbol, ob, ts=row.get("ts"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def list_recordings() -> list[dict[str, str]]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    opts: list[dict[str, str]] = []
    for path in sorted(DATA_DIR.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            n = sum(1 for _ in path.open(encoding="utf-8"))
        except OSError:
            n = 0
        label = f"{path.stem.replace('_', '/')} · {n} snap."
        opts.append({"label": label, "value": path.name})
    return opts


def hyperliquid_perp_options(*, force: bool = False) -> list[dict[str, str]]:
    """Svi Hyperliquid USDC perp parovi (ccxt load_markets), cache 1h."""
    global _markets_cache
    now = time.time()
    if not force and _markets_cache and now - _markets_cache[0] < _MARKETS_TTL_SEC:
        return _markets_cache[1]

    import ccxt

    ex = ccxt.hyperliquid()
    markets = ex.load_markets()
    seen: set[str] = set()
    opts: list[dict[str, str]] = []
    for sym in sorted(markets):
        m = markets[sym]
        if not (m.get("swap") or m.get("linear")):
            continue
        if "USDC" not in sym:
            continue
        if sym in seen:
            continue
        seen.add(sym)
        short = sym.replace("/USDC:USDC", "").replace("/USDC", "")
        opts.append({"label": short, "value": sym})
    _markets_cache = (now, opts)
    return opts


class ReplayRecorder:
    """Učitana JSONL snimka u memoriji — bez live streama."""

    def __init__(self) -> None:
        self._rows: list[dict[str, Any]] = []
        self._filename: str | None = None

    @property
    def loaded(self) -> bool:
        return bool(self._rows)

    @property
    def total(self) -> int:
        return len(self._rows)

    def load_file(self, filename: str) -> dict[str, Any]:
        path = DATA_DIR / filename
        if not path.is_file():
            raise FileNotFoundError(f"Nema snimke: {path}")
        self._rows = load_jsonl(path)
        self._filename = filename
        if not self._rows:
            raise ValueError("JSONL je prazan")
        sym = self._rows[0].get("symbol") or filename
        return {"file": filename, "symbol": sym, "total": len(self._rows)}

    def feed_at(self, index: int) -> dict[str, Any]:
        if not self._rows:
            return {"running": False, "mode": "replay", "coins": {}, "index": 0, "total": 0}
        i = max(0, min(int(index), len(self._rows) - 1))
        row = self._rows[i]
        sym = row.get("symbol") or "?"
        snap = row_to_ui_snap(row)
        print(f"[L2 replay] {sym}  #{i + 1}/{len(self._rows)}  ts={snap.get('ts')}", flush=True)
        feed = {
            "running": False,
            "mode": "replay",
            "index": i,
            "total": len(self._rows),
            "file": self._filename,
            "coins": {sym: snap},
        }
        return attach_candles_to_feed(feed)


class Level2Manager:
    """Jedan asyncio loop u pozadinskom threadu — watch_order_book po simbolu."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._symbols: list[str] = []
        self._latest: dict[str, dict[str, Any]] = {}
        self._running = False
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_ev: threading.Event = threading.Event()
        self._last_console: dict[str, tuple] = {}

    @property
    def running(self) -> bool:
        return self._running

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": self._running,
                "symbols": list(self._symbols),
                "updates": {s: self._latest.get(s, {}).get("ts") for s in self._symbols},
            }

    def get_feed(self) -> dict[str, Any]:
        with self._lock:
            out = {}
            for sym in self._symbols:
                snap = self._latest.get(sym)
                if snap:
                    out[sym] = snap
            running = self._running
        return attach_candles_to_feed({"running": running, "coins": out})

    def start(self, symbols: list[str]) -> None:
        symbols = [s for s in dict.fromkeys(symbols) if s]
        if not symbols:
            raise ValueError("Odaberi barem jedan simbol")
        self.stop()
        self._stop_ev.clear()
        with self._lock:
            self._symbols = symbols
            self._latest = {}
        self._running = True
        self._thread = threading.Thread(target=self._thread_main, args=(symbols,), daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        self._stop_ev.set()
        loop = self._loop
        if loop and loop.is_running():
            loop.call_soon_threadsafe(lambda: None)
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=12)
        self._thread = None
        self._loop = None

    def _set_latest(self, symbol: str, payload: dict[str, Any]) -> None:
        with self._lock:
            self._latest[symbol] = payload

    def _on_order_book(self, symbol: str, ob: dict[str, Any]) -> None:
        append_snapshot(symbol, ob)
        ui = snapshot_for_ui(symbol, ob)
        self._set_latest(symbol, ui)
        key = (ui.get("best_bid"), ui.get("best_ask"))
        if self._last_console.get(symbol) != key:
            self._last_console[symbol] = key
            bb, ba = ui.get("best_bid"), ui.get("best_ask")
            print(f"[L2] {symbol}  bid={bb}  ask={ba}  ts={ui['ts']}", flush=True)

    def _thread_main(self, symbols: list[str]) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._async_main(symbols))
        except Exception as exc:
            print(f"[L2] stream error: {exc}", flush=True)
        finally:
            try:
                pending = asyncio.all_tasks(loop)
                for t in pending:
                    t.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            except Exception:
                pass
            loop.close()
            self._running = False

    async def _async_main(self, symbols: list[str]) -> None:
        import ccxt.pro as ccxtpro

        ex = ccxtpro.hyperliquid()
        try:
            # Početni REST snapshot prije WS
            for sym in symbols:
                if self._stop_ev.is_set():
                    return
                try:
                    ob = await ex.fetch_order_book(sym, limit=_DEPTH_LEVELS)
                    self._on_order_book(sym, ob)
                except Exception as exc:
                    print(f"[L2] fetch {sym}: {exc}", flush=True)

            async def watch_one(symbol: str) -> None:
                while not self._stop_ev.is_set():
                    try:
                        ob = await ex.watch_order_book(symbol, limit=_DEPTH_LEVELS)
                        self._on_order_book(symbol, ob)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        print(f"[L2] watch {symbol}: {exc}", flush=True)
                        await asyncio.sleep(1)

            tasks = [asyncio.create_task(watch_one(s)) for s in symbols]
            try:
                await asyncio.gather(*tasks)
            finally:
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            await ex.close()


def get_manager() -> Level2Manager:
    global _manager
    if _manager is None:
        _manager = Level2Manager()
    return _manager


def get_replay() -> ReplayRecorder:
    global _replay
    if _replay is None:
        _replay = ReplayRecorder()
    return _replay