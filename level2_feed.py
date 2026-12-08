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
_CANDLE_TF = "5m"
_CANDLE_MS = 5 * 60 * 1000
_CANDLE_REFRESH_SEC = 45.0
_OFI_WINDOW_SEC = 10.0
_day_ohlc_cache: dict[str, dict[str, Any]] = {}
# Hyperliquid perp (referentno): taker 0,045 % po strani; ulaz+izlaz taker = 2×0,045 % = 0,09 %
HYPERLIQUID_TAKER_FEE_PCT = 0.045
HYPERLIQUID_MAKER_FEE_PCT = 0.0225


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

    # Kumulativa od inside prema dubljini: na best bid/ask = samo top size,
    # dalje od mida raste (bid lijevo niže cijene, ask desno više).
    total_bid = sum(float(s) for _, s in bids)
    cum = total_bid
    bid_pts: list[list[float]] = []
    for price, size in reversed(bids):
        bid_pts.append([float(price), cum])
        cum -= float(size)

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
        "bid_cum": best_bid_sz,
        "ask_cum": best_ask_sz,
        "spread": spread,
    }


def ofi_best_level_event(
    prev_bid_p: float,
    prev_bid_q: float,
    prev_ask_p: float,
    prev_ask_q: float,
    bid_p: float,
    bid_q: float,
    ask_p: float,
    ask_q: float,
) -> float:
    """Δ kupaca − Δ prodavača na best bid/ask (Cont et al., best quote)."""
    if bid_p > prev_bid_p:
        d_bid = bid_q
    elif bid_p == prev_bid_p:
        d_bid = bid_q - prev_bid_q
    else:
        d_bid = -prev_bid_q

    if ask_p < prev_ask_p:
        d_ask = ask_q
    elif ask_p == prev_ask_p:
        d_ask = ask_q - prev_ask_q
    else:
        d_ask = -prev_ask_q

    return d_bid - d_ask


def _ofi_metrics_from_events(events: list[tuple[float, float]]) -> dict[str, float]:
    """events: [(e, avg_top_size), ...]"""
    if not events:
        return {"ofi": 0.0, "ofi_norm": 0.0, "ofi_n": 0.0}
    ofi = sum(e for e, _ in events)
    avg_q = sum(q for _, q in events) / len(events)
    return {
        "ofi": ofi,
        "ofi_norm": (ofi / avg_q) if avg_q > 0 else 0.0,
        "ofi_n": float(len(events)),
    }


def echarts_depth_option(
    symbol: str,
    bids: list[list[float]],
    asks: list[list[float]],
    *,
    ts: str | None = None,
    ofi: float | None = None,
    ofi_norm: float | None = None,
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
        ]
        + (
            [
                {
                    "type": "text",
                    "right": "4%",
                    "bottom": 4,
                    "style": {
                        "text": f"OFI₁₀ₛ {ofi:,.4g}  norm {ofi_norm:+.3f}",
                        "fill": "#ffc857" if ofi_norm and ofi_norm > 0 else "#7eb8ff",
                        "fontSize": 10,
                        "fontWeight": 600,
                        "align": "right",
                    },
                }
            ]
            if ofi is not None and ofi_norm is not None
            else []
        ),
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


def _utc_midnight_ms(when_ms: int | None = None) -> int:
    ms = int(when_ms if when_ms is not None else time.time() * 1000)
    dt = datetime.fromtimestamp(ms / 1000, tz=timezone.utc)
    mid = dt.replace(hour=0, minute=0, second=0, microsecond=0)
    return int(mid.timestamp() * 1000)


def _utc_day_key(when_ms: int | None = None) -> str:
    ms = int(when_ms if when_ms is not None else time.time() * 1000)
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


def _merge_ohlcv_rows(rows: list[list[float]]) -> list[list[float]]:
    by_ts: dict[int, list[float]] = {}
    for row in rows:
        if not row:
            continue
        by_ts[int(row[0])] = row
    return [by_ts[k] for k in sorted(by_ts)]


def fetch_ohlcv_since_midnight_utc(
    symbol: str,
    *,
    replay_end_ms: int | None = None,
) -> list[list[float]]:
    """5m svijećnjaci od 00:00 UTC; cache raste i ne skraćuje prozor."""
    live = replay_end_ms is None
    end_ms = int(replay_end_ms if replay_end_ms is not None else time.time() * 1000)
    day = _utc_day_key(end_ms)
    midnight = _utc_midnight_ms(end_ms)
    cache = _day_ohlc_cache.setdefault(
        symbol, {"day": None, "bars": [], "last_fetch": 0.0, "replay_bucket": None, "tf": None}
    )
    if cache.get("tf") != _CANDLE_TF:
        cache["bars"] = []
        cache["tf"] = _CANDLE_TF

    replay_bucket = None if live else end_ms // _CANDLE_MS
    if cache["bars"] and cache.get("day") == day:
        if live and time.time() - float(cache.get("last_fetch") or 0) < _CANDLE_REFRESH_SEC:
            return list(cache["bars"])
        if not live and cache.get("replay_bucket") == replay_bucket:
            return list(cache["bars"])

    import ccxt

    if cache.get("day") != day:
        cache["bars"] = []
    bars: list[list[float]] = list(cache["bars"])
    since = midnight if not bars else int(bars[-1][0]) + _CANDLE_MS
    if since > end_ms:
        cache["last_fetch"] = time.time()
        cache["day"] = day
        cache["replay_bucket"] = replay_bucket
        return bars

    try:
        ex = ccxt.hyperliquid()
        while since <= end_ms:
            chunk = ex.fetch_ohlcv(symbol, _CANDLE_TF, since=since, limit=500)
            if not chunk:
                break
            bars = _merge_ohlcv_rows(bars + chunk)
            since = int(chunk[-1][0]) + _CANDLE_MS
            if len(chunk) < 500:
                break
        bars = [r for r in bars if int(r[0]) >= midnight and int(r[0]) <= end_ms]
    except Exception as exc:
        print(f"[L2] ohlcv {symbol}: {exc}", flush=True)
        if not bars:
            bars = list(cache["bars"])

    cache["bars"] = bars
    cache["day"] = day
    cache["replay_bucket"] = replay_bucket
    cache["last_fetch"] = time.time()
    return list(bars)


def vwap_from_midnight(ohlcv: list[list[float]]) -> list[float | None]:
    """Kumulativni VWAP od prvog bara (00:00 UTC danas) — tipična cijena × volumen."""
    cum_pv = 0.0
    cum_v = 0.0
    out: list[float | None] = []
    for row in ohlcv:
        if len(row) < 6:
            out.append(None)
            continue
        h, lo, c, v = float(row[2]), float(row[3]), float(row[4]), float(row[5])
        tp = (h + lo + c) / 3.0
        cum_pv += tp * v
        cum_v += v
        out.append(cum_pv / cum_v if cum_v > 0 else None)
    return out


def echarts_candle_option(
    symbol: str,
    ohlcv: list[list[float]],
    *,
    vwap: list[float | None] | None = None,
) -> dict[str, Any]:
    short = symbol.replace("/USDC:USDC", "")
    if not ohlcv:
        return {
            "backgroundColor": "#0b0d0e",
            "title": {
                "text": f"{short} · 5m od 00:00 UTC — nema podataka",
                "left": "center",
                "textStyle": {"color": "#808191", "fontSize": 11},
            },
        }

    labels: list[str] = []
    series_data: list[list[float]] = []
    for row in ohlcv:
        t_ms, o, h, lo, c = row[0], float(row[1]), float(row[2]), float(row[3]), float(row[4])
        dt = datetime.fromtimestamp(t_ms / 1000, tz=timezone.utc)
        labels.append(dt.strftime("%d %H:%M"))
        series_data.append([o, c, lo, h])

    vwap_vals = vwap if vwap is not None else vwap_from_midnight(ohlcv)
    vwap_data: list[float | None] = list(vwap_vals)
    n = len(labels)
    label_step = max(1, n // 8)

    series: list[dict[str, Any]] = [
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
        },
        {
            "name": "VWAP 00:00 UTC",
            "type": "line",
            "data": vwap_data,
            "symbol": "none",
            "lineStyle": {"width": 1.5, "color": "#4fc3f7"},
            "smooth": False,
            "connectNulls": True,
            "z": 3,
        },
    ]

    return {
        "backgroundColor": "#0b0d0e",
        "title": {
            "text": f"{short} · 5m od 00:00 UTC · VWAP",
            "left": "center",
            "textStyle": {"color": "#808191", "fontSize": 11, "fontWeight": 400},
        },
        "animation": False,
        "legend": {
            "data": ["VWAP 00:00 UTC"],
            "top": 18,
            "textStyle": {"color": "#808191", "fontSize": 9},
        },
        "tooltip": {
            "trigger": "axis",
            "triggerOn": "mousemove|click",
            "axisPointer": {"type": "cross", "snap": True},
            "alwaysShowContent": False,
            "hideDelay": 600000,
            "showDelay": 0,
            "enterable": True,
            "confine": True,
            "backgroundColor": "rgba(20,22,26,0.95)",
            "borderColor": "#2a2d31",
            "textStyle": {"color": "#e8e9ec", "fontSize": 11},
        },
        "grid": {"left": 44, "right": 16, "top": 40, "bottom": 28},
        "xAxis": {
            "type": "category",
            "data": labels,
            "boundaryGap": True,
            "axisLine": {"lineStyle": {"color": "#2a2d31"}},
            "axisLabel": {"color": "#808191", "fontSize": 9, "interval": label_step - 1},
            "splitLine": {"show": False},
        },
        "yAxis": {
            "scale": True,
            "axisLine": {"lineStyle": {"color": "#2a2d31"}},
            "splitLine": {"lineStyle": {"color": "#1e2124"}},
            "axisLabel": {"color": "#808191", "fontSize": 9},
        },
        "series": series,
    }


def _last_vwap(vwap_line: list[float | None]) -> float | None:
    for v in reversed(vwap_line):
        if v is not None:
            return float(v)
    return None


def trade_context_for_mid(mid: float | None, vwap_line: list[float | None]) -> dict[str, Any]:
    """Udaljenost mida od dnevnog VWAP-a vs taker + taker (2× fee)."""
    vwap = _last_vwap(vwap_line)
    if mid is None or vwap is None or vwap <= 0:
        return {
            "ok": False,
            "taker_fee_pct": HYPERLIQUID_TAKER_FEE_PCT,
            "taker_x2_pct": HYPERLIQUID_TAKER_FEE_PCT * 2,
        }

    dist_pct = (float(mid) - vwap) / vwap * 100.0
    rt = HYPERLIQUID_TAKER_FEE_PCT * 2  # 0,09 % ukupno ulaz + izlaz kao taker
    if float(mid) < vwap:
        edge_pct = (vwap - float(mid)) / float(mid) * 100.0
        side = "long"
    elif float(mid) > vwap:
        edge_pct = (float(mid) - vwap) / float(mid) * 100.0
        side = "short"
    else:
        edge_pct = 0.0
        side = "flat"

    return {
        "ok": True,
        "vwap": vwap,
        "mid": float(mid),
        "dist_vwap_pct": dist_pct,
        "edge_to_vwap_pct": edge_pct,
        "side": side,
        "taker_fee_pct": HYPERLIQUID_TAKER_FEE_PCT,
        "maker_fee_pct": HYPERLIQUID_MAKER_FEE_PCT,
        "taker_x2_pct": rt,
        "covers_fees": edge_pct >= rt and side != "flat",
        "net_edge_pct": edge_pct - rt if side != "flat" else -rt,
    }


def attach_candles_to_feed(feed: dict[str, Any]) -> dict[str, Any]:
    coins = feed.get("coins") or {}
    if not coins:
        return feed
    enriched: dict[str, Any] = {}
    for sym, snap in coins.items():
        snap = dict(snap)
        replay_end = None
        if feed.get("mode") == "replay":
            replay_end = _ts_to_ms(snap.get("ts") or "")
        ohlcv = fetch_ohlcv_since_midnight_utc(sym, replay_end_ms=replay_end)
        vwap_line = vwap_from_midnight(ohlcv)
        snap["candles_chart"] = echarts_candle_option(sym, ohlcv, vwap=vwap_line)
        snap["trade_ctx"] = trade_context_for_mid(snap.get("mid"), vwap_line)
        enriched[sym] = snap
    out = dict(feed)
    out["coins"] = enriched
    return out


def _ofi_from_book_rows(prev: dict[str, Any], curr: dict[str, Any]) -> tuple[float, float]:
    pb, pa = (prev.get("bids") or [None])[0], (prev.get("asks") or [None])[0]
    cb, ca = (curr.get("bids") or [None])[0], (curr.get("asks") or [None])[0]
    if not pb or not pa or not cb or not ca:
        return 0.0, 0.0
    e = ofi_best_level_event(
        float(pb[0]), float(pb[1]), float(pa[0]), float(pa[1]),
        float(cb[0]), float(cb[1]), float(ca[0]), float(ca[1]),
    )
    avg_q = (float(cb[1]) + float(ca[1])) / 2.0
    return e, avg_q


def ofi_metrics_replay_rows(rows: list[dict[str, Any]], index: int) -> dict[str, float]:
    if index < 1 or not rows:
        return {"ofi": 0.0, "ofi_norm": 0.0, "ofi_n": 0.0}
    t_end = _ts_to_ms(rows[index].get("ts") or "") or 0
    if not t_end:
        return {"ofi": 0.0, "ofi_norm": 0.0, "ofi_n": 0.0}
    cutoff = t_end - int(_OFI_WINDOW_SEC * 1000)
    events: list[tuple[float, float]] = []
    for j in range(1, index + 1):
        t_j = _ts_to_ms(rows[j].get("ts") or "") or 0
        if t_j < cutoff:
            continue
        e, avg_q = _ofi_from_book_rows(rows[j - 1], rows[j])
        events.append((e, avg_q))
    return _ofi_metrics_from_events(events)


def snapshot_for_ui(
    symbol: str,
    ob: dict[str, Any],
    *,
    ts: str | None = None,
    ofi_metrics: dict[str, float] | None = None,
) -> dict[str, Any]:
    bids = ob.get("bids") or []
    asks = ob.get("asks") or []
    ts = ts or datetime.now(timezone.utc).isoformat()
    meta = price_centered_depth(bids, asks)
    om = ofi_metrics or {}
    return {
        "symbol": symbol,
        "ts": ts,
        "bids_top": bids[:5],
        "asks_top": asks[:5],
        "chart": echarts_depth_option(
            symbol,
            bids,
            asks,
            ts=ts,
            ofi=om.get("ofi"),
            ofi_norm=om.get("ofi_norm"),
        ),
        "best_bid": bids[0] if bids else None,
        "best_ask": asks[0] if asks else None,
        "mid": meta.get("mid") if meta else None,
        "book_rows": _book_table_rows(bids, asks, n=8),
        "ofi": om.get("ofi", 0.0),
        "ofi_norm": om.get("ofi_norm", 0.0),
        "ofi_n": om.get("ofi_n", 0.0),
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
        om = ofi_metrics_replay_rows(self._rows, i)
        snap = snapshot_for_ui(
            sym,
            {"bids": row.get("bids") or [], "asks": row.get("asks") or []},
            ts=row.get("ts"),
            ofi_metrics=om,
        )
        print(
            f"[L2 replay] {sym}  #{i + 1}/{len(self._rows)}  "
            f"OFI={om.get('ofi', 0):.4g} norm={om.get('ofi_norm', 0):+.3f}  ts={snap.get('ts')}",
            flush=True,
        )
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
        self._ofi_prev: dict[str, tuple[float, float, float, float]] = {}
        self._ofi_log: dict[str, list[tuple[float, float, float]]] = {}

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
        self._ofi_prev = {}
        self._ofi_log = {s: [] for s in symbols}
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

    def _update_ofi(self, symbol: str, bids: list, asks: list) -> dict[str, float]:
        if not bids or not asks:
            return {"ofi": 0.0, "ofi_norm": 0.0, "ofi_n": 0.0}
        bp, bq = float(bids[0][0]), float(bids[0][1])
        ap, aq = float(asks[0][0]), float(asks[0][1])
        now = time.time()
        prev = self._ofi_prev.get(symbol)
        log = self._ofi_log.setdefault(symbol, [])
        if prev is not None:
            e = ofi_best_level_event(prev[0], prev[1], prev[2], prev[3], bp, bq, ap, aq)
            log.append((now, e, (bq + aq) / 2.0))
        self._ofi_prev[symbol] = (bp, bq, ap, aq)
        cutoff = now - _OFI_WINDOW_SEC
        self._ofi_log[symbol] = [row for row in log if row[0] >= cutoff]
        events = [(e, q) for t, e, q in self._ofi_log[symbol]]
        return _ofi_metrics_from_events(events)

    def _on_order_book(self, symbol: str, ob: dict[str, Any]) -> None:
        append_snapshot(symbol, ob)
        bids, asks = ob.get("bids") or [], ob.get("asks") or []
        om = self._update_ofi(symbol, bids, asks)
        ui = snapshot_for_ui(symbol, ob, ofi_metrics=om)
        self._set_latest(symbol, ui)
        key = (ui.get("best_bid"), ui.get("best_ask"), ui.get("ofi_norm"))
        if self._last_console.get(symbol) != key:
            self._last_console[symbol] = key
            bb, ba = ui.get("best_bid"), ui.get("best_ask")
            print(
                f"[L2] {symbol}  bid={bb}  ask={ba}  "
                f"OFI10s={ui.get('ofi'):.4g} norm={ui.get('ofi_norm'):+.3f}  ts={ui['ts']}",
                flush=True,
            )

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