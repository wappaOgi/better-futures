#!/usr/bin/env python3
"""Paper VwapReversion — BTC 5m (Hyperliquid).

Pokreni i ostavi da radi (Ctrl+C za stop):

    python3 backtesting/mean_reversion/live/bot.py

Svakih 5 min: povuci zatvorenu svijeću, paper $1000, osvježi live/data/plot_24h.html.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import talib

_LIVE_DIR = Path(__file__).resolve().parent
_MR_DIR = _LIVE_DIR.parent
_REPO = _MR_DIR.parent.parent
if str(_MR_DIR) not in sys.path:
    sys.path.insert(0, str(_MR_DIR))

from data_loader import fetch_hyperliquid_ohlcv  # noqa: E402

DATA_DIR = _LIVE_DIR / "data"
BARS_CSV = DATA_DIR / "BTC_5m_live.csv"
STATE_JSON = DATA_DIR / "paper_state.json"
TRADES_JSONL = DATA_DIR / "paper_trades.jsonl"
EQUITY_JSONL = DATA_DIR / "paper_equity.jsonl"
PLOT_HTML = DATA_DIR / "plot_24h.html"

SYMBOL = "BTC/USDC:USDC"
TIMEFRAME = "5m"
INITIAL_CASH = 1_000.0
COMMISSION = 0.00045
ALLOCATION = 0.99
PLOT_HISTORY_HOURS = 72
POLL_SECONDS = 300

# Isti setup kao VwapReversion u mean_rev-vwap.py (BTC test)
PARAMS = dict(
    vwap_extension_atr=3.5,
    sl_atr=0.5,
    min_bars=12,
    adx_period=14,
    adx_max=25.0,
)


def _load_mr_vwap_module():
    path = _MR_DIR / "mean_rev-vwap.py"
    spec = importlib.util.spec_from_file_location("mean_rev_vwap", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(mod)
    return mod


def daily_vwap_series(df: pd.DataFrame) -> pd.Series:
    day = df.index.date
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    vol = df["Volume"].fillna(0)
    cum_v = vol.groupby(day).cumsum()
    return (tp * vol).groupby(day).cumsum() / cum_v.replace(0, float("nan"))


def ohlcv_to_bt_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.rename(
        columns=dict(open="Open", high="High", low="Low", close="Close", volume="Volume")
    )
    for c in ("Open", "High", "Low", "Close", "Volume"):
        if c not in out.columns:
            raise ValueError(f"Nedostaje {c}")
    return out[["Open", "High", "Low", "Close", "Volume"]].astype(float)


def load_bars_csv() -> pd.DataFrame:
    if not BARS_CSV.is_file():
        return pd.DataFrame()
    df = pd.read_csv(BARS_CSV)
    df.columns = df.columns.str.lower()
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.set_index("date").sort_index()
    return df.rename(
        columns=dict(open="Open", high="High", low="Low", close="Close", volume="Volume")
    )


def save_bars_csv(df: pd.DataFrame) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = df.reset_index().rename(
        columns=dict(Open="open", High="high", Low="low", Close="close", Volume="volume")
    )
    out = out.rename(columns={out.columns[0]: "date"})
    out.to_csv(BARS_CSV, index=False)


def bootstrap_bars(*, hours: int = PLOT_HISTORY_HOURS) -> pd.DataFrame:
    import ccxt

    ex = ccxt.hyperliquid({"enableRateLimit": True})
    start_ms = int((datetime.now(timezone.utc).timestamp() - hours * 3600) * 1000)
    raw = fetch_hyperliquid_ohlcv(SYMBOL, TIMEFRAME, start_ms=start_ms)
    raw.index = pd.DatetimeIndex(raw.index, tz="UTC")
    return raw


def fetch_new_closed_bars(existing: pd.DataFrame) -> pd.DataFrame:
    import ccxt

    ex = ccxt.hyperliquid({"enableRateLimit": True})
    since = None
    if not existing.empty:
        since = int(existing.index[-1].timestamp() * 1000) + 1
    else:
        since = int((datetime.now(timezone.utc).timestamp() - PLOT_HISTORY_HOURS * 3600) * 1000)
    rows = []
    for attempt in range(5):
        try:
            rows = ex.fetch_ohlcv(SYMBOL, TIMEFRAME, since=since, limit=500)
            break
        except Exception as exc:
            if "429" in str(exc) and attempt < 4:
                time.sleep(min(45.0, 2.0 * (2**attempt)))
                continue
            raise
    if not rows:
        return existing
    idx = pd.to_datetime([r[0] for r in rows], unit="ms", utc=True)
    fresh = pd.DataFrame(
        {
            "Open": [float(r[1]) for r in rows],
            "High": [float(r[2]) for r in rows],
            "Low": [float(r[3]) for r in rows],
            "Close": [float(r[4]) for r in rows],
            "Volume": [float(r[5]) if len(r) > 5 else 0.0 for r in rows],
        },
        index=idx,
    )
    merged = pd.concat([existing, fresh])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    # samo zatvorene svijeće (bez forming bara)
    now = pd.Timestamp.now(tz="UTC")
    tf = pd.Timedelta(minutes=5)
    merged = merged[merged.index + tf <= now]
    return merged


@dataclass
class Position:
    side: str  # long | short
    size: float
    entry_price: float
    sl: float
    entry_time: str
    entry_bar: str


@dataclass
class PaperState:
    cash: float = INITIAL_CASH
    side: int = 0
    extreme: float | None = None
    day: str | None = None
    bars: int = 0
    position: Position | None = None
    trade_count: int = 0
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    last_bar: str | None = None

def mark_equity(state: PaperState, mark: float) -> float:
    if not state.position:
        return state.cash
    p = state.position
    if p.side == "long":
        return state.cash + p.size * mark
    return state.cash + p.size * (p.entry_price - mark)


def load_state() -> PaperState:
    if not STATE_JSON.is_file():
        return PaperState()
    data = json.loads(STATE_JSON.read_text())
    pos = data.pop("position", None)
    st = PaperState(**data)
    if pos:
        st.position = Position(**pos)
    return st


def save_state(state: PaperState) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    d = asdict(state)
    d["position"] = asdict(state.position) if state.position else None
    STATE_JSON.write_text(json.dumps(d, indent=2), encoding="utf-8")


def append_jsonl(path: Path, row: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=str) + "\n")


def reset_setup(state: PaperState) -> None:
    state.side = 0
    state.extreme = None


def close_position(state: PaperState, price: float, ts: pd.Timestamp, reason: str) -> None:
    if not state.position:
        return
    p = state.position
    exit_fee = p.size * price * COMMISSION
    entry_fee = p.size * p.entry_price * COMMISSION
    if p.side == "long":
        state.cash += p.size * price - exit_fee
        pnl = p.size * (price - p.entry_price) - entry_fee - exit_fee
    else:
        state.cash -= p.size * price + exit_fee
        pnl = p.size * (p.entry_price - price) - entry_fee - exit_fee
    trade = dict(
        side=p.side,
        entry_time=p.entry_time,
        exit_time=ts.isoformat(),
        entry_price=p.entry_price,
        exit_price=price,
        size=p.size,
        pnl_usd=pnl,
        reason=reason,
    )
    append_jsonl(TRADES_JSONL, trade)
    state.position = None
    state.trade_count += 1


def open_position(
    state: PaperState,
    side: str,
    price: float,
    sl: float,
    ts: pd.Timestamp,
) -> None:
    eq = mark_equity(state, price)
    notional = eq * ALLOCATION
    size = notional / price
    fee = notional * COMMISSION
    if side == "long":
        state.cash -= notional + fee
    else:
        state.cash += notional - fee
    state.position = Position(
        side=side,
        size=size,
        entry_price=price,
        sl=sl,
        entry_time=ts.isoformat(),
        entry_bar=ts.isoformat(),
    )


def process_bar(state: PaperState, df: pd.DataFrame, i: int) -> None:
    """Jedna 5m svijeća — ista logika kao VwapReversion.next()."""
    row = df.iloc[i]
    ts = df.index[i]
    o, h, l, c = float(row.Open), float(row.High), float(row.Low), float(row.Close)
    vwap = float(df["vwap"].iloc[i])
    atr = float(df["atr"].iloc[i])
    adx = float(df["adx"].iloc[i])
    if any(math.isnan(x) for x in (vwap, atr, adx)) or atr <= 0:
        return

    day = str(ts.date())
    if state.day != day:
        state.day, state.bars = day, 0
        reset_setup(state)
    state.bars += 1

    if state.position:
        p = state.position
        if p.side == "long":
            if l <= p.sl:
                close_position(state, p.sl, ts, "sl")
                return
            if c >= vwap:
                close_position(state, c, ts, "vwap")
        else:
            if h >= p.sl:
                close_position(state, p.sl, ts, "sl")
                return
            if c <= vwap:
                close_position(state, c, ts, "vwap")
        return

    if state.bars <= PARAMS["min_bars"]:
        return

    in_trend = adx >= PARAMS["adx_max"]
    if in_trend:
        reset_setup(state)
        return

    ext = PARAMS["vwap_extension_atr"] * atr
    if (state.side == 1 and h >= vwap) or (state.side == -1 and l <= vwap):
        reset_setup(state)

    if state.side == 0 and not in_trend:
        if l < vwap - ext:
            state.side, state.extreme = 1, l
        elif h > vwap + ext:
            state.side, state.extreme = -1, h

    if state.side == 1 and not in_trend:
        state.extreme = min(state.extreme, l)
        if c > o and c < vwap:
            sl = state.extreme - PARAMS["sl_atr"] * atr
            if sl > 0:
                open_position(state, "long", c, sl, ts)
            reset_setup(state)
    elif state.side == -1 and not in_trend:
        state.extreme = max(state.extreme, h)
        if c < o and c > vwap:
            sl = state.extreme + PARAMS["sl_atr"] * atr
            open_position(state, "short", c, sl, ts)
            reset_setup(state)


def attach_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["vwap"] = daily_vwap_series(out)
    h, l, c = out["High"].values, out["Low"].values, out["Close"].values
    out["atr"] = talib.ATR(h, l, c, 14)
    out["adx"] = talib.ADX(h, l, c, PARAMS["adx_period"])
    return out


def replay_from_bar(state: PaperState, df: pd.DataFrame, start_idx: int) -> None:
    for i in range(start_idx, len(df)):
        process_bar(state, df, i)


def update_paper(state: PaperState, df: pd.DataFrame) -> None:
    if df.empty:
        return
    df = attach_indicators(df)
    if state.last_bar is None:
        # Povijest samo za graf/indikatore; paper kreće od zadnje zatvorene svijeće
        state.last_bar = df.index[-1].isoformat()
    else:
        ts = pd.Timestamp(state.last_bar)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        idx = int(df.index.searchsorted(ts, side="right"))
        if idx < len(df):
            replay_from_bar(state, df, idx)
        state.last_bar = df.index[-1].isoformat()
    eq = mark_equity(state, float(df["Close"].iloc[-1]))
    append_jsonl(
        EQUITY_JSONL,
        dict(
            time=df.index[-1].isoformat(),
            equity=eq,
            cash=state.cash,
            close=float(df["Close"].iloc[-1]),
            trade_count=state.trade_count,
        ),
    )


def paper_stats(state: PaperState, mark: float) -> dict:
    eq = mark_equity(state, mark)
    ret_pct = (eq / INITIAL_CASH - 1.0) * 100.0
    return dict(equity=eq, return_pct=ret_pct, trades=state.trade_count)


def regenerate_plot(df: pd.DataFrame, state: PaperState) -> None:
    mr = _load_mr_vwap_module()
    if len(df) < PARAMS["min_bars"] + 20:
        return
    end = df.index[-1]
    start = end - pd.Timedelta(hours=PLOT_HISTORY_HOURS)
    window = df[df.index >= start].copy()
    bt_df = ohlcv_to_bt_df(window)
    from backtesting.lib import FractionalBacktest

    bt = FractionalBacktest(
        bt_df,
        mr.VwapReversion,
        cash=INITIAL_CASH,
        commission=COMMISSION,
        finalize_trades=True,
    )
    stats = bt.run(**PARAMS, trade_start=None)
    PLOT_HTML.parent.mkdir(parents=True, exist_ok=True)
    bt.plot(
        results=stats,
        filename=str(PLOT_HTML.resolve()),
        open_browser=False,
        plot_trades=True,
        plot_volume=False,
        superimpose=True,
        reverse_indicators=False,
    )
    ps = paper_stats(state, float(df["Close"].iloc[-1]))
    banner_extra = (
        f'<div style="margin-top:6px;color:#9cf;">'
        f'<strong>PAPER</strong> ${ps["equity"]:.2f} · Return {ps["return_pct"]:+.2f}% · '
        f'Trades {ps["trades"]} · zadnjih {PLOT_HISTORY_HOURS}h na grafu</div>'
        f'<div style="margin-top:4px;font-size:12px;color:#888;">'
        f'data: {BARS_CSV.name} · trades: {TRADES_JSONL.name} · equity: {EQUITY_JSONL.name}</div>'
    )
    mr.prepend_plot_params_banner(
        PLOT_HTML,
        params=PARAMS,
        csv_path=BARS_CSV,
        stats=stats,
        commission=COMMISSION,
    )
    html = PLOT_HTML.read_text(encoding="utf-8")
    needle = 'id="vwap-strategy-params"'
    if needle in html:
        close = html.index("</div>", html.index(needle))
        html = html[:close] + banner_extra + html[close:]
    PLOT_HTML.write_text(html, encoding="utf-8")


def tick() -> None:
    state = load_state()
    bars = load_bars_csv()
    if bars.empty:
        print("Prvi sync: povlačim povijest…", flush=True)
        bars = bootstrap_bars()
    else:
        bars = fetch_new_closed_bars(bars)
    if bars.empty:
        print("Nema barova.", flush=True)
        return
    save_bars_csv(bars)
    update_paper(state, bars)
    save_state(state)
    regenerate_plot(bars, state)
    ps = paper_stats(state, float(bars["Close"].iloc[-1]))
    print(
        f"{bars.index[-1]}  close={bars['Close'].iloc[-1]:.2f}  "
        f"paper=${ps['equity']:.2f} ({ps['return_pct']:+.2f}%)  trades={ps['trades']}",
        flush=True,
    )
    print(f"Plot → {PLOT_HTML.resolve()}", flush=True)


def seconds_to_next_5m(close_buffer_sec: int = 15) -> float:
    now = datetime.now(timezone.utc)
    m = now.minute
    s = now.second
    wait_min = (5 - (m % 5)) % 5
    if wait_min == 0 and s < close_buffer_sec:
        wait_min = 0
    elif wait_min == 0:
        wait_min = 5
    return wait_min * 60 - s + close_buffer_sec


def main() -> None:
    print(f"Vwap paper bot · {SYMBOL} · ${INITIAL_CASH:.0f} · Ctrl+C stop", flush=True)
    print(f"Graf: {PLOT_HTML.resolve()}", flush=True)
    while True:
        try:
            tick()
        except KeyboardInterrupt:
            print("\nStop.", flush=True)
            break
        except Exception as exc:
            print(f"Greška ticka: {exc}", flush=True)
        wait = max(30.0, seconds_to_next_5m())
        while wait > 0:
            time.sleep(min(5.0, wait))
            wait -= 5.0


if __name__ == "__main__":
    main()