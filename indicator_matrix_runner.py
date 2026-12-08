"""Masovni Backtesting.py run: indikator × ETF × (5min, dnevno)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import new_class

import numpy as np
import pandas as pd
import yfinance as yf
from backtesting.lib import FractionalBacktest

from backtest_engine import CHART_BG, CHART_GRID, GREEN, RED, _apply_chart_extras, _add_candles
from data import load_5m, resample

_ENGINE = None
_BASE_STRATEGY = None


def _load_signal_engine():
    global _ENGINE
    if _ENGINE is None:
        path = Path(__file__).parent / "backtesting" / "indicators" / "signal_engine.py"
        spec = importlib.util.spec_from_file_location("signal_engine", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _ENGINE = mod
    return _ENGINE


def _load_base_strategy_class():
    global _BASE_STRATEGY
    if _BASE_STRATEGY is not None:
        return _BASE_STRATEGY
    path = Path(__file__).parent / "backtesting" / "strategies" / "indicator_signal.py"
    spec = importlib.util.spec_from_file_location("indicator_signal", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _BASE_STRATEGY = mod.IndicatorSignalStrategy
    return _BASE_STRATEGY


def load_market_df(ticker: str, timeframe: str, days_5m: int = 60) -> pd.DataFrame:
    eng = _load_signal_engine()
    if timeframe == "5min":
        df = load_5m(ticker, max(5, min(int(days_5m), 60)))
        return eng.ensure_ohlcv(df)
    if timeframe == "1d":
        raw = yf.download(
            ticker,
            start="2005-01-01",
            auto_adjust=True,
            progress=False,
            multi_level_index=False,
        )
        if raw is None or raw.empty:
            raise ValueError(f"Nema dnevnih podataka za {ticker}")
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        if "Open" not in raw.columns:
            raw["Open"] = raw["Close"].shift(1)
        df = raw[["Open", "High", "Low", "Close", "Volume"]].dropna()
        return eng.ensure_ohlcv(df)
    raise ValueError(f"Nepoznat timeframe: {timeframe}")


def make_strategy_cls(family: str, strategy_name: str, max_hold_bars: int) -> type:
    Base = _load_base_strategy_class()
    label = f"{family} — {strategy_name}"

    def exec_body(ns):
        ns["family"] = family
        ns["strategy_name"] = strategy_name
        ns["max_hold_bars"] = max_hold_bars
        ns["label"] = label

    cname = f"Ind_{hash((family, strategy_name, max_hold_bars)) & 0xFFFFFF}"
    return new_class(cname, (Base,), exec_body=exec_body)


def run_single(
    ticker: str,
    timeframe: str,
    family: str,
    strategy_name: str,
    cash: float = 10_000,
    commission: float = 0.0002,
    days_5m: int = 60,
):
    hold = 6 if timeframe == "5min" else 5
    df = load_market_df(ticker, timeframe, days_5m)
    S = make_strategy_cls(family, strategy_name, hold)
    min_bars = max(getattr(S, "min_bars", 120), hold + 5)
    if len(df) < min_bars:
        raise ValueError(f"Premalo barova ({len(df)} < {min_bars})")
    bt = FractionalBacktest(
        df,
        S,
        cash=float(cash),
        commission=float(commission),
        trade_on_close=True,
        exclusive_orders=True,
        finalize_trades=True,
    )
    stats = bt.run()
    return stats, df, S


def run_matrix(
    tickers: list[str] | None = None,
    catalog: list[tuple[str, str]] | None = None,
    timeframes: tuple[str, ...] = ("5min", "1d"),
    cash: float = 10_000,
    days_5m: int = 60,
) -> pd.DataFrame:
    eng = _load_signal_engine()
    tickers = tickers or eng.DEFAULT_ETF_TICKERS
    catalog = catalog or eng.INDICATOR_CATALOG
    rows: list[dict] = []

    for timeframe in timeframes:
        hold = 6 if timeframe == "5min" else 5
        for ticker in tickers:
            try:
                df = load_market_df(ticker, timeframe, days_5m)
            except Exception as exc:
                for family, name in catalog:
                    rows.append({
                        "ticker": ticker,
                        "timeframe": timeframe,
                        "obitelj": family,
                        "strategija": name,
                        "win_rate_pct": np.nan,
                        "return_pct": np.nan,
                        "trades": 0,
                        "sharpe": np.nan,
                        "greska": str(exc),
                    })
                continue

            for family, name in catalog:
                err = ""
                try:
                    S = make_strategy_cls(family, name, hold)
                    if len(df) < getattr(S, "min_bars", 120):
                        raise ValueError("premalo barova")
                    bt = FractionalBacktest(
                        df, S, cash=float(cash), commission=0.0002,
                        trade_on_close=True, exclusive_orders=True, finalize_trades=True,
                    )
                    stats = bt.run()
                    wr = float(stats.get("Win Rate [%]", np.nan))
                    ret = float(stats.get("Return [%]", np.nan))
                    trades = int(stats.get("# Trades", 0))
                    sharpe = float(stats.get("Sharpe Ratio", np.nan))
                except Exception as exc:
                    wr, ret, trades, sharpe = np.nan, np.nan, 0, np.nan
                    err = str(exc)

                rows.append({
                    "ticker": ticker,
                    "timeframe": timeframe,
                    "obitelj": family,
                    "strategija": name,
                    "win_rate_pct": wr,
                    "return_pct": ret,
                    "trades": trades,
                    "sharpe": sharpe,
                    "greska": err,
                })

    return pd.DataFrame(rows)


def catalog_for_ui() -> tuple[list[tuple[str, str]], list[str]]:
    eng = _load_signal_engine()
    return eng.INDICATOR_CATALOG, eng.DEFAULT_ETF_TICKERS


def matrix_label(row) -> str:
    s = row["strategija"]
    return s if len(s) < 42 else row["obitelj"][:18] + "…"


def heatmap_figure(matrix: pd.DataFrame):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    if matrix.empty:
        return go.Figure().add_annotation(text="Nema podataka")

    specs = []
    tfs = [t for t in ("5min", "1d") if t in matrix["timeframe"].unique()]
    if not tfs:
        tfs = sorted(matrix["timeframe"].unique())

    fig = make_subplots(
        rows=len(tfs), cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=[f"Točnost trgovina (%) — {tf}" for tf in tfs],
    )

    for ri, tf in enumerate(tfs, start=1):
        sub = matrix[matrix["timeframe"] == tf].copy()
        sub["label"] = sub.apply(matrix_label, axis=1)
        pivot = sub.pivot_table(
            index="label", columns="ticker", values="win_rate_pct", aggfunc="mean",
        )
        z = pivot.to_numpy(dtype=float)
        fig.add_trace(
            go.Heatmap(
                z=z,
                x=pivot.columns.tolist(),
                y=pivot.index.tolist(),
                colorscale="RdYlGn",
                zmid=50,
                zmin=0,
                zmax=100,
                colorbar=dict(title="Win %", len=0.45 / len(tfs), y=1 - (ri - 0.5) / len(tfs)),
                hovertemplate="ETF=%{x}<br>Strategija=%{y}<br>Win %%=%{z:.1f}<extra></extra>",
            ),
            row=ri, col=1,
        )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=CHART_BG,
        plot_bgcolor=CHART_BG,
        height=max(420, 320 * len(tfs)),
        margin=dict(l=120, r=40, t=60, b=40),
    )
    return fig


def summary_bars_figure(matrix: pd.DataFrame):
    import plotly.graph_objects as go

    ok = matrix[matrix["trades"] > 0].copy()
    if ok.empty:
        return go.Figure().add_annotation(text="Nema trgovina")

    ok["indikator"] = ok["obitelj"]
    agg = (
        ok.groupby(["timeframe", "indikator"], as_index=False)
        .agg(win_rate_pct=("win_rate_pct", "mean"), return_pct=("return_pct", "mean"), trades=("trades", "sum"))
        .sort_values(["timeframe", "win_rate_pct"], ascending=[True, False])
    )

    fig = go.Figure()
    for tf in agg["timeframe"].unique():
        g = agg[agg["timeframe"] == tf]
        fig.add_trace(
            go.Bar(
                name=tf,
                x=g["indikator"],
                y=g["win_rate_pct"],
                text=[f"{v:.1f}%" for v in g["win_rate_pct"]],
                textposition="outside",
            )
        )
    fig.update_layout(
        barmode="group",
        template="plotly_dark",
        paper_bgcolor=CHART_BG,
        plot_bgcolor=CHART_BG,
        title="Prosječna točnost trgovina po obitelji (svi ETF-ovi)",
        yaxis=dict(title="Win rate %", gridcolor=CHART_GRID),
        xaxis=dict(tickangle=-35),
        height=420,
        legend=dict(orientation="h"),
    )
    return fig


def detail_equity_figure(stats, df, strategy_cls) -> "go.Figure":
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    eq = stats.get("_equity_curve")
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04,
        row_heights=[0.78, 0.22],
        specs=[[{"secondary_y": True}], [{}]],
    )
    _add_candles(fig, df, row=1)
    if eq is not None and len(eq):
        fig.add_trace(
            go.Scatter(
                x=eq.index, y=eq["Equity"], name="Equity",
                line=dict(color=GREEN, width=2),
            ),
            row=1, col=1, secondary_y=True,
        )
    fig.add_trace(
        go.Bar(
            x=df.index, y=df["Volume"], name="Volume",
            marker_color=np.where(df["Close"] >= df["Open"], GREEN, RED),
            opacity=0.5,
        ),
        row=2, col=1,
    )
    title = getattr(strategy_cls, "label", "Indikator")
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=CHART_BG,
        plot_bgcolor=CHART_BG,
        title=title,
        xaxis_rangeslider_visible=False,
        height=520,
    )
    _apply_chart_extras(fig, df, stats, ny_dim=False)
    return fig