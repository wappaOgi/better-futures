"""UI: Dash + Plotly. Pokretanje: python ui.py  ->  http://127.0.0.1:8050"""
from datetime import time as dt_time

import pandas as pd
import plotly.graph_objects as go
from dash import ALL, Dash, Input, MATCH, Output, State, clientside_callback, ctx, dcc, html, no_update

from bank import load as load_bank, recalc, risk_eur, save as save_bank, update_settings
from atr import PERIOD as ATR_PERIOD, last as last_atr, series as atr_series, suggest_sl
from data import DEFAULT_TICKER, load_5m, resample
from symbols import FAVORITE_TICKERS, ticker_options
from backtest_engine import discover_strategies, equity_figure, run_backtest, stats_cards
from indicator_matrix_runner import (
    detail_equity_figure,
    heatmap_figure,
    run_matrix,
    run_single,
    summary_bars_figure,
)

STRATEGY_OPTS = discover_strategies()
from sessions import LABELS as SESSION_LABELS, STYLE as SESSION_STYLE, compute_session_vwap, overlays as session_overlays
from timelines import overlays as timeline_overlays
from trades import (
    FILE as TRADES_FILE,
    add_trade, chart_overlays, delete_trade, for_ticker, get as get_trade, load as load_trades,
    make_draft_manual, resolve_all, save as save_trades, seed_test_trades, sort_by_opened,
    trade_ticker, update_trade,
)
from trend import analyze, trend_overlays
from zones import get_zones
from screener import ScreenerConfig, parse_symbols, run_screener, SCREENER_DEFAULT_SYMBOLS
from market_movers import (
    all_symbols_in_history,
    fetch_and_persist,
    save_comment,
    symbol_history,
    trading_day_key,
)
from level2_feed import (
    DEFAULT_SYMBOLS,
    SYMBOL_OPTS,
    get_manager,
    get_replay,
    hyperliquid_perp_options,
    list_recordings,
    symbol_file_key,
)
from fundamentals import analyze_fundamentals, fetch_ticker_news
from algo.hurst import MIN_SERIES as HURST_MIN_BARS, analyze_ohlc
from indicators import (
    BB_PERIOD,
    BB_STD,
    bollinger,
    ema,
    hammer_bb_circle_shapes,
    hammers_at_bollinger,
    sma,
    volume_profile,
)

GREEN, RED, AMBER = "#c5ff4a", "#ff5c5c", "#ffc857"
CHART_BG, CHART_GRID = "#0b0d0e", "#2a2d31"
SESSION_VWAP_KEYS = {
    "vwap_asia": "asia",
    "vwap_london": "london",
    "vwap_ny": "ny",
}
SWING_N = {"5min": 6, "1h": 3, "4h": 2}
X_TICKS = [
    dict(dtickrange=[None, 600_000], value="%H:%M"),
    dict(dtickrange=[600_000, 3_600_000], value="%H:%M"),
    dict(dtickrange=[3_600_000, 86_400_000], value="%d.%m. %H:%M"),
    dict(dtickrange=[86_400_000, 604_800_000], value="%d.%m."),
    dict(dtickrange=[604_800_000, None], value="%d.%m.%Y"),
]
MODAL_HIDE = "modal-backdrop is-hidden"
MODAL_SHOW = "modal-backdrop"
def build_market(ticker: str, days: int) -> dict:
    df5 = load_5m(ticker, days)
    data = {"5min": df5, "1h": resample(df5, "1h"), "4h": resample(df5, "4h")}
    h1 = data["1h"].index
    gaps_1h = pd.date_range(h1[0], h1[-1], freq="1h").difference(h1).tolist() if len(h1) > 1 else []
    h4 = data["4h"].index
    gaps_4h = pd.date_range(h4[0], h4[-1], freq="4h").difference(h4).tolist() if len(h4) > 1 else []
    return {
        "ticker": ticker,
        "days": days,
        "df5": df5,
        "data": data,
        "zones": get_zones(df5),
        "trend": {tf: analyze(df5, tf, n=SWING_N[tf]) for tf in data},
        "atr": {tf: last_atr(data[tf], ATR_PERIOD) for tf in data},
        "gaps": gaps_1h,
        "gaps_4h": gaps_4h,
    }


MARKET = None
TRADES = load_trades()
BANK = recalc(TRADES) if TRADES else load_bank()


def empty_fig(msg: str = "Odaberi ticker i klikni Učitaj") -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=CHART_BG, plot_bgcolor=CHART_BG,
        margin=dict(l=8, r=72, t=40, b=62),
        title=dict(text=msg, font=dict(size=14, color="#808191"), x=0.5, xanchor="center"),
        xaxis=dict(visible=False), yaxis=dict(visible=False),
    )
    return fig


def rgba(color: str, a: float) -> str:
    c = color.lstrip("#")
    return f"rgba({int(c[0:2], 16)},{int(c[2:4], 16)},{int(c[4:6], 16)},{a:.2f})"


def build_fig(market, tf, layers, store, trades):
    df = market["data"][tf]
    df5 = market["df5"]
    zones = market["zones"]
    trend = market["trend"]
    gaps = market["gaps_4h"] if tf == "4h" else market["gaps"]
    gap_ms = 14_400_000 if tf == "4h" else 3_600_000
    view_days = market["days"]
    x = df.index
    x_end = x[-1]
    fig = go.Figure(go.Candlestick(
        x=x, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        increasing_line_color=GREEN, decreasing_line_color=RED, showlegend=False))

    active = set(layers or [])
    close = df["Close"]
    hammer_shapes = []
    if "bb" in active:
        bb = bollinger(close, BB_PERIOD, BB_STD)
        fig.add_trace(go.Scatter(
            x=x, y=bb["bb_upper"], mode="lines",
            line=dict(color="rgba(186,104,200,0.9)", width=1),
            hovertemplate=f"BB upper: %{{y:.2f}}<extra></extra>", showlegend=False,
        ))
        fig.add_trace(go.Scatter(
            x=x, y=bb["bb_lower"], mode="lines",
            line=dict(color="rgba(186,104,200,0.9)", width=1),
            fill="tonexty", fillcolor="rgba(186,104,200,0.08)",
            hovertemplate=f"BB lower: %{{y:.2f}}<extra></extra>", showlegend=False,
        ))
        fig.add_trace(go.Scatter(
            x=x, y=bb["bb_mid"], mode="lines",
            line=dict(color="rgba(186,104,200,0.45)", width=1, dash="dot"),
            hovertemplate=f"BB mid: %{{y:.2f}}<extra></extra>", showlegend=False,
        ))
        hammer_hits = hammers_at_bollinger(df, bb)
        if len(hammer_hits):
            if len(x) >= 2:
                bar_half_ms = pd.Series(x).diff().dropna().median().total_seconds() * 500
            else:
                bar_half_ms = 150_000
            hammer_shapes = hammer_bb_circle_shapes(df, hammer_hits, bar_half_ms)
    if "sma50" in active:
        fig.add_trace(go.Scatter(
            x=x, y=sma(close, 50), mode="lines",
            line=dict(color=AMBER, width=1.5),
            hovertemplate="SMA50: %{y:.2f}<extra></extra>", showlegend=False,
        ))
    if "ema10" in active:
        fig.add_trace(go.Scatter(
            x=x, y=ema(close, 10), mode="lines",
            line=dict(color="#42a5f5", width=1.5),
            hovertemplate="EMA10: %{y:.2f}<extra></extra>", showlegend=False,
        ))
    if "ema20" in active:
        fig.add_trace(go.Scatter(
            x=x, y=ema(close, 20), mode="lines",
            line=dict(color="#ff9800", width=1.5),
            hovertemplate="EMA20: %{y:.2f}<extra></extra>", showlegend=False,
        ))

    vp_shapes = []
    if "vp" in active:
        prof = volume_profile(df)
        if prof is not None:
            peak = float(prof["total"].max())
            prices = prof["price"].to_numpy()
            step = float(prices[1] - prices[0]) if len(prices) > 1 else max(peak, 1.0)
            sell = prof["sell"].to_numpy()
            buy = prof["buy"].to_numpy()
            total = prof["total"].to_numpy()
            hover = list(zip(prices.tolist(), buy.tolist(), sell.tolist(), total.tolist()))
            bar_w = step * 0.92
            fig.add_trace(go.Bar(
                x=-sell, y=prices, orientation="h",
                xaxis="x2", yaxis="y", width=bar_w,
                marker=dict(color="rgba(230,179,37,0.88)", line=dict(width=0)),
                customdata=hover,
                hovertemplate=(
                    "Cijena %{customdata[0]:.2f}<br>Sell %{customdata[2]:.0f}"
                    "<br>Ukupno %{customdata[3]:.0f}<extra></extra>"
                ),
                showlegend=False, name="VP sell",
            ))
            fig.add_trace(go.Bar(
                x=-buy, y=prices, orientation="h", base=-sell,
                xaxis="x2", yaxis="y", width=bar_w,
                marker=dict(color="rgba(47,111,237,0.88)", line=dict(width=0)),
                customdata=hover,
                hovertemplate=(
                    "Cijena %{customdata[0]:.2f}<br>Buy %{customdata[1]:.0f}"
                    "<br>Sell %{customdata[2]:.0f}<br>Ukupno %{customdata[3]:.0f}<extra></extra>"
                ),
                showlegend=False, name="VP buy",
            ))
            poc = float(prof.loc[prof["poc"], "price"].iloc[0])
            vp_shapes.append(dict(
                type="line", xref="paper", yref="y", x0=0, x1=1,
                y0=poc, y1=poc, layer="above",
                line=dict(color="rgba(230,179,37,0.7)", width=1, dash="dot"),
            ))
            layout_vp = dict(
                overlaying="x", anchor="y", side="top",
                range=[-peak / 0.34, 0],
                showgrid=False, showticklabels=False, ticks="",
                showline=False, zeroline=False, fixedrange=True,
            )
        else:
            layout_vp = None
    else:
        layout_vp = None

    for key, sid in SESSION_VWAP_KEYS.items():
        if key not in active:
            continue
        vwap = compute_session_vwap(df, sid)
        vv = vwap.dropna()
        if vv.empty:
            continue
        col = SESSION_STYLE[sid][0]
        fig.add_trace(go.Scatter(
            x=vv.index, y=vv.values, mode="lines",
            line=dict(color=col, width=1.8),
            name=f"VWAP {SESSION_LABELS[sid]}",
            hovertemplate=f"VWAP {SESSION_LABELS[sid]}: %{{y:.2f}}<extra></extra>",
            showlegend=False,
        ))

    if "zones" in active:
        for z in zones.itertuples():
            col = {"support": GREEN, "resistance": RED}.get(z.kind, AMBER)
            x0 = z.start
            fig.add_trace(go.Scatter(
                x=[x0, x_end, x_end, x0, x0], y=[z.low, z.low, z.high, z.high, z.low],
                mode="lines", line=dict(color=rgba(col, 0.8), width=1),
                fill="toself", fillcolor=rgba(col, min(0.12 + 0.04 * z.touches, 0.45)),
                hoveron="fills", hoverinfo="text", showlegend=False,
                text=f"{z.kind} {z.low:.2f} - {z.high:.2f} ({z.touches} dodira)"))

    trend_shapes, trend_ann = [], []
    if "swings" in active:
        sw_full = trend[tf]["swings"]
        sw = sw_full.dropna(subset=["label"])
        for kind, pos, sym in (("H", "top center", "triangle-down"), ("L", "bottom center", "triangle-up")):
            s = sw[sw["kind"] == kind]
            cols = [GREEN if lb in ("HH", "HL") else RED if lb in ("LH", "LL") else "#808191" for lb in s["label"]]
            fig.add_trace(go.Scatter(
                x=s.index, y=s["price"], mode="markers+text", text=s["label"],
                textposition=pos, textfont=dict(color=cols, size=11),
                marker=dict(symbol=sym, size=6, color=cols), hoverinfo="skip", showlegend=False))
        trend_shapes, trend_ann = trend_overlays(sw_full, x_end)

    last = df.iloc[-1]
    last_close = float(last["Close"])
    last_col = GREEN if last_close >= last["Open"] else RED
    price_line = dict(
        type="line", xref="paper", yref="y", x0=0, x1=1,
        y0=last_close, y1=last_close, layer="above", name="lastprice",
        line=dict(color=last_col, width=1, dash="dot"),
    )
    price_ann = dict(
        x=1.0, y=last_close, xref="paper", yref="y", xanchor="left",
        text=f"  {last_close:.2f}  ", showarrow=False, name="lastprice",
        bgcolor=last_col, bordercolor=last_col, font=dict(color="#fff", size=11),
    )

    tl_shapes, tl_ann = timeline_overlays(df5.index[0], df5.index[-1])
    sess_shapes, sess_ann = [], []
    if "sessions" in active:
        sess_shapes, sess_ann = session_overlays(df5.index[0], df5.index[-1])

    trade_shapes, trade_ann = [], []
    if "trades" in active:
        chart_trades = for_ticker(trades or [], market["ticker"])
        for t in chart_trades:
            sh, an = chart_overlays(t, x_end)
            trade_shapes.extend(sh)
            trade_ann.extend(an)

    atr_s = atr_series(df, ATR_PERIOD).dropna().tail(ATR_PERIOD)
    if len(atr_s) >= 2:
        fig.add_trace(go.Scatter(
            x=atr_s.index, y=atr_s.values, mode="lines",
            line=dict(color="#ba68c8", width=1.5), name="atr",
            yaxis="y2", hovertemplate="ATR: %{y:.2f} pts<extra></extra>", showlegend=False,
        ))

    x_start = df5.index[-1] - pd.Timedelta(days=view_days)
    yaxis = dict(side="right", fixedrange=False, gridcolor=CHART_GRID,
                 tickformat=".2f", showexponent="none")
    layout_extra = {}
    if layout_vp is not None:
        layout_extra["xaxis2"] = layout_vp
        layout_extra["barmode"] = "overlay"
    if len(atr_s) >= 2:
        yaxis["domain"] = [0.22, 1.0]
        layout_extra["yaxis2"] = dict(
            title=dict(text=f"ATR({ATR_PERIOD})", font=dict(size=10, color="#ba68c8")),
            domain=[0.08, 0.18], anchor="x", overlaying=None, side="right",
            showgrid=True, gridcolor=CHART_GRID, tickformat=".1f", fixedrange=True,
            zeroline=False,
        )
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=CHART_BG, plot_bgcolor=CHART_BG,
        margin=dict(l=8, r=72, t=8, b=62), dragmode="pan", uirevision="keep",
        xaxis=dict(type="date", rangeslider_visible=False,
                   range=[x_start, df5.index[-1] + pd.Timedelta(hours=2)],
                   tickformatstops=X_TICKS, rangebreaks=[dict(values=gaps, dvalue=gap_ms)],
                   gridcolor=CHART_GRID),
        yaxis=yaxis,
        **layout_extra,
        newshape=dict(line=dict(color="#ffeb3b", width=2)),
        shapes=tl_shapes + sess_shapes + trend_shapes + trade_shapes + hammer_shapes + vp_shapes + [price_line] + store.get("shapes", []),
        annotations=tl_ann + sess_ann + trend_ann + trade_ann + [price_ann] + store.get("annotations", []),
    )
    return fig


HURST_TONE = {
    "MOMENTUM": "text-warning",
    "NEUTRAL": "text-muted",
    "MEAN_REV": "text-positive",
}


def hurst_placeholder(msg: str = "—", cls: str = "text-muted"):
    return html.Div(className="hurst-toolbar", children=[
        html.Span("Hurst", className="hurst-toolbar__title"),
        html.Span(msg, className=cls),
    ])


def hurst_figure(series, trend=None) -> go.Figure:
    valid = series.dropna() if series is not None else pd.Series(dtype=float)
    fig = go.Figure()
    if valid.empty:
        return empty_fig("Nema Hurst serije")
    fig.add_trace(go.Scatter(
        x=valid.index, y=valid.values, mode="lines",
        line=dict(color="#42a5f5", width=2),
        name="Hurst", hovertemplate="H = %{y:.3f}<extra></extra>",
    ))
    if trend is not None:
        t = trend.reindex(valid.index).dropna()
        if not t.empty:
            fig.add_trace(go.Scatter(
                x=t.index, y=t.values, mode="lines",
                line=dict(color=RED, width=1.5, dash="dash"),
                name="Trend", hoverinfo="skip",
            ))
    fig.add_hline(y=0.5, line=dict(color="#808191", width=1, dash="dot"))
    fig.add_hrect(y0=0, y1=0.45, fillcolor="rgba(197,255,74,0.08)", line_width=0)
    fig.add_hrect(y0=0.55, y1=1, fillcolor="rgba(255,200,87,0.10)", line_width=0)
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=28, r=4, t=2, b=16), height=56, showlegend=False,
        yaxis=dict(range=[0, 1], gridcolor=CHART_GRID, tickfont=dict(size=10),
                   zeroline=False, fixedrange=True),
        xaxis=dict(gridcolor=CHART_GRID, tickfont=dict(size=10), showgrid=False,
                   tickformat="%d.%m. %H:%M", fixedrange=True),
    )
    return fig


def hurst_widget(summary: dict | None, series=None, trend=None):
    if not summary:
        return hurst_placeholder()
    tone = HURST_TONE.get(summary.get("code"), "text-muted")
    tip = f"{summary['label']} · {summary['strategy']}"
    return html.Div(
        className="hurst-toolbar",
        title=tip,
        children=[
            html.Span("Hurst", className="hurst-toolbar__title"),
            html.Span(f"{summary['hurst']:.3f}", className=f"hurst-toolbar__value {tone}"),
            html.Span(summary["code"], className=f"badge {tone}"),
            html.Span(f"w{summary['window']}", className="badge text-muted"),
            *([html.Span(summary["tf"], className="badge text-muted")] if summary.get("tf") else []),
            dcc.Graph(
                figure=hurst_figure(series, trend),
                config={"displayModeBar": False, "responsive": True},
                className="hurst-toolbar__spark",
            ),
        ],
    )


def trend_badges(trend, atr_map=None, tf="5min"):
    out = []
    for tframe, r in trend.items():
        arrow = {"UP": "▲", "DOWN": "▼", "RANGE": "◆"}[r["trend"]]
        cls = {"UP": "text-positive", "DOWN": "text-negative", "RANGE": "text-warning"}[r["trend"]]
        txt = f"{tframe}: {arrow} {r['trend']}"
        if r["invalidation"] is not None:
            txt += f" · invalidacija {r['invalidation']:.2f}" + (" (probijena)" if r["broken"] else "")
        out.append(html.Span(txt, className=f"badge {cls}"))
    if atr_map:
        v = atr_map.get(tf)
        if v is not None:
            out.append(html.Span(f"ATR({ATR_PERIOD}): {v:.1f} pts", className="badge text-info"))
    return out


def bank_panel(bank):
    r = risk_eur(bank)
    pnl = bank["balance_eur"] - bank["initial_eur"]
    sign = "+" if pnl >= 0 else ""
    pnl_cls = "text-positive" if pnl >= 0 else "text-negative"
    return html.Div([
        html.Span(f"Banka: {bank['balance_eur']:.2f} € ", className=pnl_cls),
        html.Span(f"({sign}{pnl:.2f} €) · ", className="text-muted"),
        html.Span(f"risk {bank['risk_pct']}% = {r:.2f} € · margina {bank['margin']}x", className="text-muted"),
    ])


def _ticker_label(ticker: str) -> str:
    return (ticker or DEFAULT_TICKER).split("=")[0]


def trades_table(trades):
    if not trades:
        return html.P("Nema trejdova.", className="empty-state")
    header = html.Tr([html.Th(c) for c in
                      ["Datum", "Ticker", "ID", "Test", "Dir", "Entry", "SL pts", "TP pts", "Status", "PnL pts", "PnL €", ""]])
    rows = []
    for t in sort_by_opened(trades):
        st = t.get("status", "open")
        st_cls = "text-positive" if st == "win" else "text-negative" if st == "loss" else "text-neutral"
        pnl_pts = t.get("pnl_points")
        pnl_e = t.get("pnl_eur")
        tid = t["id"]
        rows.append(html.Tr([
            html.Td(t["opened_at"][:16], className="cell-nowrap"),
            html.Td(_ticker_label(trade_ticker(t)), className="cell-nowrap"),
            html.Td(tid), html.Td("✓" if t.get("test") else ""),
            html.Td(t["direction"]), html.Td(f"{t['entry_price']:.2f}"),
            html.Td(f"{abs(t['sl_points']):.0f}"), html.Td(f"{abs(t['tp_points']):.0f}"),
            html.Td(st, className=st_cls),
            html.Td(f"{pnl_pts:.0f}" if pnl_pts is not None else "—"),
            html.Td(f"{pnl_e:.2f}" if pnl_e is not None else "—", className=st_cls),
            html.Td([
                html.Button("Uredi", id={"type": "edit-trade", "index": tid}, n_clicks=0,
                            className="btn btn--secondary btn--sm"),
                html.Button("Obriši", id={"type": "delete-trade", "index": tid}, n_clicks=0,
                            className="btn btn--danger btn--sm"),
            ], className="cell-nowrap"),
        ]))
    return html.Table([html.Thead(header), html.Tbody(rows)], className="data-table")


def _fmt_num(v, fmt=".2f", empty="—"):
    if v is None:
        return empty
    try:
        return format(float(v), fmt)
    except (TypeError, ValueError):
        return empty


def screener_table(rows):
    if not rows:
        return html.P("Nema rezultata.", className="empty-state")
    header = html.Tr([html.Th(c) for c in [
        "#", "Ticker", "Score", "Pass", "Gap %", "MCap", "ADR %", "ADV", "RVOL PM",
        "PM vol", "PM $", "Spread %", "Katalizator", "Base", "Napomena",
    ]])
    body = []
    for i, r in enumerate(rows, 1):
        passed = r.get("passed")
        pass_cls = "text-positive" if passed else "text-muted"
        pass_txt = "✓" if passed else "—"
        mcap = r.get("market_cap")
        mcap_s = _fmt_num(mcap / 1e9, ".2f") + "B" if mcap else "—"
        cat = r.get("catalyst") or "—"
        if r.get("catalyst_headline"):
            cat = html.Span([cat, html.Br(), html.Small(r["catalyst_headline"][:80], className="text-muted")])
        note = r.get("fail_reason") or r.get("error") or ""
        body.append(html.Tr([
            html.Td(str(i)),
            html.Td(r.get("symbol", "?"), className="cell-nowrap"),
            html.Td(_fmt_num(r.get("score"), ".1f")),
            html.Td(pass_txt, className=pass_cls),
            html.Td(_fmt_num(r.get("gap_pct"), ".1f")),
            html.Td(mcap_s),
            html.Td(_fmt_num(r.get("adr_pct"), ".1f")),
            html.Td(_fmt_num(r.get("adv"), ",.0f")),
            html.Td(_fmt_num(r.get("rvol_pm"), ".2f")),
            html.Td(_fmt_num(r.get("premarket_volume"), ",.0f")),
            html.Td(_fmt_num(r.get("premarket_dollar_volume"), ",.0f")),
            html.Td(_fmt_num(r.get("spread_pct"), ".2f")),
            html.Td(cat),
            html.Td("✓" if r.get("consolidating") else "—"),
            html.Td(note, className="text-muted"),
        ]))
    return html.Table([html.Thead(header), html.Tbody(body)], className="data-table")


def movers_side_table(rows, title: str, pct_class: str, side: str, expanded: dict | None = None):
    if not rows:
        return html.Div([
            html.H4(title, className="card__title", style={"fontSize": "14px", "marginTop": "8px"}),
            html.P("Nema podataka.", className="empty-state"),
        ])
    header = html.Tr([html.Th(c) for c in ["", "#", "Symbol", "Naziv", "Cijena", "Promjena %", "Volumen", "Komentar", ""]])
    body = []
    exp = expanded or {}
    for i, r in enumerate(rows, 1):
        sym = r.get("symbol") or "?"
        is_open = exp.get("symbol") == sym and exp.get("side") == side
        pct = r.get("regularMarketChangePercent")
        pct_s = _fmt_num(pct, "+.2f") + "%" if pct is not None else "—"
        row_style = {"background": "rgba(197, 255, 74, 0.08)"} if is_open else {}
        body.append(html.Tr([
            html.Td(html.Button(
                "▼" if is_open else "▶",
                id={"type": "mov-expand", "symbol": sym, "side": side},
                n_clicks=0,
                className="btn btn--ghost btn--sm",
                title="Vijesti i fundamenti",
            )),
            html.Td(str(i)),
            html.Td(sym, className="cell-nowrap"),
            html.Td((r.get("shortName") or "—")[:36]),
            html.Td(_fmt_num(r.get("regularMarketPrice"), ".2f")),
            html.Td(pct_s, className=pct_class),
            html.Td(_fmt_num(r.get("regularMarketVolume"), ",.0f")),
            html.Td(dcc.Input(
                id={"type": "mov-comment", "symbol": sym, "side": side},
                type="text",
                value=r.get("comment") or "",
                placeholder="Bilješka…",
                className="input",
                style={"width": "100%", "minWidth": "120px"},
            )),
            html.Td(html.Button(
                "Spremi",
                id={"type": "mov-save-comment", "symbol": sym, "side": side},
                n_clicks=0,
                className="btn btn--secondary btn--sm",
            ), className="cell-nowrap"),
        ], style=row_style))
    return html.Div([
        html.H4(title, className="card__title", style={"fontSize": "14px", "marginTop": "8px"}),
        html.Table([html.Thead(header), html.Tbody(body)], className="data-table"),
    ])


def movers_panels(gainers, losers, expanded: dict | None = None):
    return html.Div(className="card--scroll", children=[
        html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "16px"}, children=[
            movers_side_table(gainers, "Top gainers (25)", "text-positive", "gainer", expanded),
            movers_side_table(losers, "Top losers (25)", "text-negative", "loser", expanded),
        ]),
    ])


def _mini_table(rows: list[list[str]]) -> html.Table | html.P:
    if not rows:
        return html.P("Nema podataka.", className="text-muted", style={"fontSize": "12px"})
    head = html.Tr([html.Th(c) for c in rows[0]])
    body = [html.Tr([html.Td(c) for c in row]) for row in rows[1:]]
    return html.Table([html.Thead(head), html.Tbody(body)], className="data-table", style={"fontSize": "11px"})


def render_mover_detail(symbol: str) -> html.Div:
    sym = (symbol or "").strip().upper()
    if not sym:
        return html.Div()
    try:
        news = fetch_ticker_news(sym, count=10)
        fund = analyze_fundamentals(sym)
    except Exception as e:
        return html.Div(className="card", style={"marginTop": "12px"}, children=[
            html.H4(f"{sym} — detalj", style={"fontSize": "14px"}),
            html.P(str(e), className="text-negative"),
        ])

    news_block = []
    if not news:
        news_block.append(html.P("Nema vijesti (Yahoo).", className="text-muted"))
    else:
        for item in news:
            title = item.get("title") or "—"
            link = item.get("link")
            pub = item.get("publisher") or ""
            line = html.Li([
                html.A(title, href=link, target="_blank") if link else title,
                html.Span(f" · {pub}" if pub else "", className="text-muted", style={"fontSize": "12px"}),
            ])
            news_block.append(line)

    metrics = fund.get("metrics") or {}
    metric_rows = [[k, v if v is not None else "—"] for k, v in metrics.items()]

    tables = []
    for key in ("income", "balance_sheet", "cashflow", "earnings_history", "eps_estimates", "eps_revisions", "revenue_estimates", "insider"):
        block = fund.get(key) or {}
        tables.append(html.Div([
            html.H5(block.get("title", key), style={"fontSize": "13px", "margin": "12px 0 6px"}),
            _mini_table(block.get("rows") or []),
        ]))

    return html.Div(className="card", style={"marginTop": "12px"}, children=[
        html.H4(f"{sym} — vijesti i fundamenti", style={"fontSize": "15px"}),
        html.P("Podaci se učitavaju uživo; ne spremaju se u JSON.", className="text-muted", style={"fontSize": "12px"}),
        html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "20px"}, children=[
            html.Div([
                html.H5("Vijesti", style={"fontSize": "13px"}),
                html.Ul(news_block, style={"paddingLeft": "18px", "fontSize": "13px"}),
            ]),
            html.Div([
                html.H5("Ključne metrike", style={"fontSize": "13px"}),
                html.Table(
                    [html.Tbody([html.Tr([html.Td(k), html.Td(str(v) if v is not None else "—")]) for k, v in metric_rows])],
                    className="data-table",
                    style={"fontSize": "12px"},
                ),
            ]),
        ]),
        html.Div(tables),
    ])


def symbol_history_table(rows):
    if not rows:
        return html.P("Nema spremljene povijesti za ovaj simbol.", className="empty-state")
    header = html.Tr([html.Th(c) for c in ["Datum", "Lista", "Promjena %", "Cijena", "Komentar"]])
    body = []
    for r in rows:
        pct = r.get("change_pct")
        cls = "text-positive" if pct is not None and pct >= 0 else "text-negative"
        pct_s = _fmt_num(pct, "+.2f") + "%" if pct is not None else "—"
        body.append(html.Tr([
            html.Td(r.get("date", "—"), className="cell-nowrap"),
            html.Td(r.get("side", "—")),
            html.Td(pct_s, className=cls),
            html.Td(_fmt_num(r.get("price"), ".2f")),
            html.Td((r.get("comment") or "—")[:80]),
        ]))
    return html.Table([html.Thead(header), html.Tbody(body)], className="data-table")


def _movers_symbol_options(extra: list[str] | None = None):
    syms = set(all_symbols_in_history())
    if extra:
        syms.update(s for s in extra if s)
    return [{"label": s, "value": s} for s in sorted(syms)]


def edit_trade_modal():
    return html.Div(id="edit-modal", className=MODAL_HIDE, children=[
        html.Div(className="modal-card", children=[
            html.H3("Uredi trejd", className="modal-card__title"),
            html.Div(id="edit-trade-label", className="modal-card__subtitle"),
            html.Div(className="field-row", children=[
                html.Label("Entry", className="field-label"),
                dcc.Input(id="edit-entry", type="number", className="input input--full"),
            ]),
            html.Div(className="field-row", children=[
                html.Label("Smjer", className="field-label"),
                dcc.RadioItems(
                    id="edit-direction", value="long",
                    options=[{"label": " Long", "value": "long"}, {"label": " Short", "value": "short"}],
                    labelStyle={"marginRight": "16px", "cursor": "pointer"},
                    inputStyle={"marginRight": "4px"},
                ),
            ]),
            html.Div(className="field-row", children=[
                html.Label("Stop loss (bodovi)", className="field-label"),
                dcc.Input(id="edit-sl-pts", type="number", min=1, className="input input--full"),
            ]),
            html.Div(className="field-row", children=[
                html.Label("Take profit (bodovi)", className="field-label"),
                dcc.Input(id="edit-tp-pts", type="number", min=1, className="input input--full"),
            ]),
            html.Div(id="edit-preview", className="field-preview"),
            html.Div(className="field-row", children=[
                html.Label("Iznos €", className="field-label"),
                dcc.Input(id="edit-size", type="number", className="input input--full"),
            ]),
            html.Div(className="field-row", children=[
                html.Label("Margina", className="field-label"),
                dcc.Input(id="edit-margin", type="number", min=1, className="input input--full"),
            ]),
            html.Div(className="modal-card__actions", children=[
                html.Button("Odustani", id="edit-cancel", n_clicks=0, className="btn btn--secondary"),
                html.Button("Spremi", id="edit-save", n_clicks=0, className="btn btn--primary"),
            ]),
        ]),
    ])


def trade_modal():
    return html.Div(id="trade-modal", className=MODAL_HIDE, children=[
        html.Div(className="modal-card", children=[
            html.H3("Novi trejd", className="modal-card__title"),
            html.Div(className="field-row", children=[
                html.Label("Entry (trenutna cijena)", className="field-label"),
                dcc.Input(id="modal-entry", type="number", disabled=True, className="input input--full"),
            ]),
            html.Div(className="field-row", children=[
                html.Label("Smjer", className="field-label"),
                dcc.RadioItems(
                    id="modal-direction", value="long",
                    options=[{"label": " Long", "value": "long"}, {"label": " Short", "value": "short"}],
                    labelStyle={"marginRight": "16px", "cursor": "pointer"},
                    inputStyle={"marginRight": "4px"},
                ),
            ]),
            html.Div(className="field-row", children=[
                html.Label("Stop loss (bodovi)", className="field-label"),
                dcc.Input(id="modal-sl-pts", type="number", value=30, min=1, className="input input--full"),
            ]),
            html.Div(id="modal-sl-hint", className="field-hint"),
            html.Div(className="field-row", children=[
                html.Label("Take profit (bodovi)", className="field-label"),
                dcc.Input(id="modal-tp-pts", type="number", value=60, min=1, className="input input--full"),
            ]),
            html.Div(id="modal-preview", className="field-preview"),
            html.Div(className="field-row", children=[
                html.Label("Iznos €", className="field-label"),
                dcc.Input(id="modal-size", type="number", className="input input--full"),
            ]),
            html.Div(className="field-row", children=[
                html.Label("Margina", className="field-label"),
                dcc.Input(id="modal-margin", type="number", value=1, min=1, className="input input--full"),
            ]),
            html.Div(className="modal-card__actions", children=[
                html.Button("Odustani", id="modal-cancel", n_clicks=0, className="btn btn--secondary"),
                html.Button("Spremi trejd", id="modal-save", n_clicks=0, className="btn btn--primary"),
            ]),
        ]),
    ])


CONFIG = {
    "scrollZoom": True, "displaylogo": False, "doubleClick": "reset",
    "modeBarButtonsToAdd": ["drawline", "drawopenpath", "drawrect", "drawcircle", "eraseshape"],
    "edits": {"shapePosition": True, "annotationPosition": True, "annotationText": True},
}
ITEM = {"marginRight": "12px", "display": "inline-block"}


def l2_widget_grid(symbols: list[str]):
    widgets = []
    for sym in symbols:
        sid = symbol_file_key(sym)
        widgets.append(
            html.Div(
                className="l2-widget card",
                children=[
                    html.Div(
                        className="l2-chart-wrap",
                        children=[
                            html.Div(id=f"l2-chart-{sid}", className="l2-chart-mount"),
                            html.Div(id=f"l2-trade-{sid}", className="l2-trade-panel"),
                        ],
                    ),
                    html.Div(id=f"l2-book-{sid}", className="l2-book-table"),
                    html.Div(id=f"l2-candle-{sid}", className="l2-candle-mount"),
                ],
            )
        )
    return html.Div(className="l2-grid", children=widgets) if widgets else html.Div()


app = Dash(
    __name__,
    external_scripts=["https://cdn.jsdelivr.net/npm/echarts@5.5.1/dist/echarts.min.js"],
)
app.layout = html.Div(
    className="app-shell",
    children=[
        dcc.Store(id="trades-store", data=TRADES),
        dcc.Store(id="bank-store", data=BANK),
        dcc.Store(id="market-store", data={"status": "idle"}),
        dcc.Store(id="store", data={}),
        dcc.Store(id="edit-trade-id", data=None),
        dcc.Store(id="d_fit"), dcc.Store(id="d_txt"), dcc.Store(id="d_clr"),
        dcc.Tabs(id="main-tabs", value="Graf", className="custom-tabs", children=[
            dcc.Tab(label="Graf", value="Graf", className="tab", selected_className="tab tab--selected", children=[
                html.Div(className="toolbar", children=[
                    dcc.Dropdown(
                        id="ticker",
                        value=DEFAULT_TICKER,
                        options=FAVORITE_TICKERS,
                        searchable=True,
                        clearable=False,
                        placeholder="Pretraži ticker (npr. Tesla, AAPL)…",
                        maxHeight=320,
                    ),
                    html.Div(className="toolbar__group", children=[
                        dcc.Input(id="days", type="number", value=5, min=1, max=60, className="input input--narrow"),
                        html.Label("dana", className="toolbar__label"),
                    ]),
                    html.Button("Učitaj", id="load-data", n_clicks=0, className="btn btn--primary"),
                    dcc.RadioItems(id="tf", value="5min", labelStyle=ITEM,
                                   options=[
                                       {"label": "5 min", "value": "5min"},
                                       {"label": "1 h", "value": "1h"},
                                       {"label": "4 h", "value": "4h"},
                                   ]),
                    dcc.Checklist(id="layers", value=["zones", "swings", "sessions", "trades"], labelStyle=ITEM,
                                  options=[
                                      {"label": "S/R zone (1h)", "value": "zones"},
                                      {"label": "HH/HL/LH/LL", "value": "swings"},
                                      {"label": "Sesije (x-os)", "value": "sessions"},
                                      {"label": "Trejdovi", "value": "trades"},
                                  ]),
                    html.Div(className="toolbar__group toolbar__group--indicators", children=[
                        html.Span("Indikatori", className="toolbar__label"),
                        dcc.Checklist(
                            id="indicators",
                            value=[],
                            labelStyle=ITEM,
                            options=[
                                {"label": f"BB ({BB_PERIOD})", "value": "bb"},
                                {"label": "SMA 50", "value": "sma50"},
                                {"label": "EMA 10", "value": "ema10"},
                                {"label": "EMA 20", "value": "ema20"},
                                {"label": "Volume profile", "value": "vp"},
                                {"label": "VWAP Asia", "value": "vwap_asia"},
                                {"label": "VWAP London", "value": "vwap_london"},
                                {"label": "VWAP NY", "value": "vwap_ny"},
                            ],
                        ),
                    ]),
                    html.Div(id="hurst-widget", children=hurst_placeholder("Učitaj")),
                    html.Button("Novi trejd", id="new-trade-btn", n_clicks=0, className="btn btn--primary"),
                    dcc.Input(id="txt", type="text", placeholder="tekst bilješke", className="input input--wide"),
                    html.Button("Dodaj tekst", id="add_txt", className="btn btn--secondary"),
                    html.Button("Očisti crteže", id="clear", className="btn btn--ghost"),
                    html.Div(id="bank-badge", children=bank_panel(BANK)),
                    html.Div(id="trend-badges", className="badge-row",
                             children=html.Span("—", className="text-muted")),
                ]),
                trade_modal(),
                edit_trade_modal(),
                html.Div(className="chart-wrap", children=[
                    dcc.Graph(id="chart", config=CONFIG),
                ]),
            ]),
            dcc.Tab(label="Trejdovi", value="Trejdovi", className="tab", selected_className="tab tab--selected", children=[
                html.Div(className="card", children=[
                    html.H3("Banka", className="card__title"),
                    html.Div(id="bank-tab-info", children=bank_panel(BANK)),
                    html.Div(className="card__body-row", children=[
                        html.Label("Početni €"), dcc.Input(id="bank-initial", type="number",
                                                            value=BANK["initial_eur"], className="input input--bank"),
                        html.Label("Risk %"), dcc.Input(id="bank-risk", type="number",
                                                       value=BANK["risk_pct"], className="input input--bank"),
                        html.Label("Margina"), dcc.Input(id="bank-margin", type="number",
                                                          value=BANK["margin"], className="input input--bank"),
                        html.Button("Spremi banku", id="save-bank", n_clicks=0, className="btn btn--primary"),
                    ]),
                ]),
                html.Div(className="card card--scroll", children=[
                    html.H3("Povijest trejdova", className="card__title"),
                    html.Div(id="trades-table", children=trades_table(TRADES)),
                ]),
            ]),
            dcc.Tab(label="Screener", value="Screener", className="tab", selected_className="tab tab--selected", children=[
                dcc.Store(id="scr-mov-store", data={"gainers": [], "losers": [], "day": None}),
                dcc.Store(id="scr-mov-expanded", data=None),
                dcc.Tabs(
                    id="scr-subtabs",
                    value="scr-ep",
                    className="custom-tabs",
                    children=[
                        dcc.Tab(
                            label="EP Premarket",
                            value="scr-ep",
                            className="tab",
                            selected_className="tab tab--selected",
                            children=[
                                html.Div(className="card", children=[
                                    html.H3("EP / Premarket screener", className="card__title"),
                                    html.P(
                                        "Skenira kandidate (Stage A filtri + Stage B rang). "
                                        "Intraday metrike isključivo na 1h barovima (prepost); "
                                        "dnevni barovi samo za ADR, ADV i prethodni close.",
                                        className="text-muted",
                                        style={"marginBottom": "12px", "fontSize": "13px"},
                                    ),
                                    html.Div(className="toolbar", style={"flexWrap": "wrap", "gap": "8px"}, children=[
                                        html.Div(className="toolbar__group", children=[
                                            html.Label("Scan ET", className="toolbar__label"),
                                            dcc.Dropdown(
                                                id="scr-scan-time",
                                                value="09:20",
                                                clearable=False,
                                                options=[
                                                    {"label": "08:00 ET (rano)", "value": "08:00"},
                                                    {"label": "09:20 ET (pre open)", "value": "09:20"},
                                                ],
                                                style={"width": "180px"},
                                            ),
                                        ]),
                                        html.Div(className="toolbar__group", children=[
                                            html.Label("Min gap %", className="toolbar__label"),
                                            dcc.Input(id="scr-min-gap", type="number", value=10, min=1, step=0.5,
                                                      className="input input--narrow"),
                                        ]),
                                        html.Button("Pokreni scan", id="scr-run", n_clicks=0, className="btn btn--primary"),
                                    ]),
                                    html.Div(className="field-row", children=[
                                        html.Label("Watchlist (simboli, zarez)", className="field-label"),
                                        dcc.Textarea(
                                            id="scr-symbols",
                                            value=", ".join(SCREENER_DEFAULT_SYMBOLS),
                                            style={"width": "100%", "minHeight": "72px", "fontFamily": "monospace"},
                                        ),
                                    ]),
                                    html.Div(id="scr-status", className="badge-row",
                                             children=html.Span("Postavi watchlist i klikni Pokreni scan.", className="text-muted")),
                                    html.Div(id="scr-results", className="card--scroll", children=screener_table([])),
                                ]),
                            ],
                        ),
                        dcc.Tab(
                            label="Top Gainers and Losers",
                            value="scr-movers",
                            className="tab",
                            selected_className="tab tab--selected",
                            children=[
                                html.Div(className="card", children=[
                                    html.H3("Top Gainers and Losers", className="card__title"),
                                    html.P(
                                        "25 gainers + 25 losers. U JSON se spremaju samo cijena, dnevni % i komentar. "
                                        "Klik ▶ na redu za vijesti i fundamente (uživo, bez spremanja).",
                                        className="text-muted",
                                        style={"marginBottom": "12px", "fontSize": "13px"},
                                    ),
                                    html.Div(className="toolbar", children=[
                                        html.Button(
                                            "Učitaj gainers/losers",
                                            id="scr-mov-run",
                                            n_clicks=0,
                                            className="btn btn--primary",
                                        ),
                                    ]),
                                    html.Div(id="scr-mov-status", className="badge-row", children=[
                                        html.Span("Klikni Učitaj za 50 dionica (25+25).", className="text-muted"),
                                    ]),
                                    html.Div(id="scr-mov-results", children=movers_panels([], [])),
                                    html.Div(id="scr-mov-detail"),
                                    html.Hr(style={"borderColor": "var(--color-border)", "margin": "20px 0"}),
                                    html.H4("Usporedba s prijašnjim danima", style={"fontSize": "14px"}),
                                    html.P(
                                        "Odaberi ticker koji je bio na listi — prikazuju se spremljeni dnevni % "
                                        f"iz {trading_day_key()} i ranijih snapshotova.",
                                        className="text-muted",
                                        style={"fontSize": "13px"},
                                    ),
                                    html.Div(className="toolbar", children=[
                                        dcc.Dropdown(
                                            id="scr-mov-symbol",
                                            options=_movers_symbol_options(),
                                            placeholder="Ticker…",
                                            searchable=True,
                                            clearable=True,
                                            style={"minWidth": "220px"},
                                        ),
                                    ]),
                                    html.Div(id="scr-mov-history", children=symbol_history_table([])),
                                ]),
                            ],
                        ),
                    ],
                ),
            ]),
            dcc.Tab(label="Backtest", value="Backtest", className="tab", selected_className="tab tab--selected", children=[
                html.Div(className="card", children=[
                    html.H3("Backtesting.py", className="card__title"),
                    html.Div(className="toolbar", children=[
                        dcc.Dropdown(
                            id="bt-strategy", value=STRATEGY_OPTS[0]["value"],
                            options=STRATEGY_OPTS, clearable=False,
                        ),
                        dcc.Dropdown(
                            id="bt-ticker", value=DEFAULT_TICKER, options=FAVORITE_TICKERS,
                            searchable=True, clearable=False,
                            placeholder="Ticker…", maxHeight=320,
                        ),
                        html.Div(className="toolbar__group", children=[
                            dcc.Input(id="bt-days", type="number", value=30, min=5, max=60,
                                      className="input input--narrow"),
                            html.Label("dana", className="toolbar__label"),
                        ]),
                        dcc.RadioItems(
                            id="bt-tf", value="1h", labelStyle=ITEM,
                            options=[
                                {"label": "5 min", "value": "5min"},
                                {"label": "1 h", "value": "1h"},
                                {"label": "4 h", "value": "4h"},
                                {"label": "Dnevni", "value": "1d"},
                            ],
                        ),
                        html.Div(className="toolbar__group", children=[
                            html.Label("Cash $", className="toolbar__label"),
                            dcc.Input(id="bt-cash", type="number", value=10000, min=1000,
                                      className="input input--bank"),
                        ]),
                        html.Div(className="toolbar__group", children=[
                            html.Label("Rizik %", className="toolbar__label"),
                            dcc.Input(id="bt-risk", type="number", value=1, min=0.1, max=25,
                                      step=0.1, className="input input--narrow"),
                        ]),
                        html.Button("Pokreni backtest", id="bt-run", n_clicks=0, className="btn btn--primary"),
                    ]),
                    html.Div(id="bt-stats", className="badge-row",
                             children=html.Span("Odaberi strategiju i klikni Pokreni backtest.", className="text-muted")),
                    html.Div(className="chart-wrap", children=[
                        dcc.Graph(id="bt-chart", figure=empty_fig("Backtest rezultat")),
                    ]),
                ]),
                html.Div(className="card", children=[
                    html.H3("Matrica indikatora (Backtesting.py)", className="card__title"),
                    html.P(
                        "Isti signali kao u indicators_backtest: long na 0→1, "
                        "5m drži 6 barova, dnevno 5 dana. ETF univerzum iz testa.",
                        className="text-muted",
                        style={"fontSize": "13px", "marginBottom": "8px"},
                    ),
                    html.Div(className="toolbar", children=[
                        dcc.Checklist(
                            id="bt-mx-tf",
                            options=[
                                {"label": "5 min", "value": "5min"},
                                {"label": "Dnevni", "value": "1d"},
                            ],
                            value=["5min", "1d"],
                            labelStyle=ITEM,
                            style={"display": "flex", "gap": "12px"},
                        ),
                        html.Button(
                            "Pokreni matricu (svi ETF × indikatori)",
                            id="bt-mx-run",
                            n_clicks=0,
                            className="btn btn--primary",
                        ),
                    ]),
                    html.Div(id="bt-mx-status", className="badge-row",
                             children=html.Span("Klikni za heatmap točnosti.", className="text-muted")),
                    dcc.Store(id="bt-mx-store", data=[]),
                    html.Div(className="chart-wrap", children=[
                        dcc.Graph(id="bt-mx-heatmap", figure=empty_fig("Heatmap indikator × ETF")),
                    ]),
                    html.Div(className="chart-wrap", children=[
                        dcc.Graph(id="bt-mx-bars", figure=empty_fig("Prosjek po obitelji")),
                    ]),
                    html.Div(className="toolbar", children=[
                        dcc.Dropdown(
                            id="bt-mx-detail",
                            placeholder="Detalj: odaberi kombinaciju…",
                            clearable=True,
                            style={"minWidth": "420px"},
                        ),
                    ]),
                    html.Div(className="chart-wrap", children=[
                        dcc.Graph(id="bt-mx-detail-chart", figure=empty_fig("Equity + tradeovi")),
                    ]),
                ]),
            ]),
            dcc.Tab(
                label="Level 2",
                value="Level2",
                className="tab",
                selected_className="tab tab--selected",
                children=[
                    dcc.Store(id="l2-feed-store", data={"running": False, "coins": {}}),
                    dcc.Store(id="l2-render-tick", data=0),
                    dcc.Store(id="l2-replay-meta", data={"playing": False}),
                    dcc.Interval(id="l2-interval", interval=800, n_intervals=0, disabled=True),
                    dcc.Interval(id="l2-replay-interval", interval=400, n_intervals=0, disabled=True),
                    dcc.Tabs(
                        id="l2-mode-tabs",
                        value="l2-live",
                        className="custom-tabs",
                        children=[
                            dcc.Tab(
                                label="Live",
                                value="l2-live",
                                className="tab",
                                selected_className="tab tab--selected",
                                children=[
                                    html.Div(className="card", children=[
                                        html.H3("Hyperliquid L2 (ccxt.pro)", className="card__title"),
                                        html.P(
                                            "L2 dubina + OFI₁₀ₛ (norm po prosj. top size). "
                                            "Donji graf: 5m od 00:00 UTC + VWAP istog dana.",
                                            className="text-muted",
                                            style={"marginBottom": "12px", "fontSize": "13px"},
                                        ),
                                        html.Div(
                                            className="toolbar",
                                            style={"flexWrap": "wrap", "gap": "8px"},
                                            children=[
                                                dcc.Dropdown(
                                                    id="l2-symbols",
                                                    options=SYMBOL_OPTS,
                                                    value=DEFAULT_SYMBOLS[:2],
                                                    multi=True,
                                                    searchable=True,
                                                    placeholder="Perp simboli (pretraži)…",
                                                    style={"minWidth": "360px"},
                                                ),
                                                html.Button(
                                                    "Učitaj sve perp parove",
                                                    id="l2-load-markets",
                                                    n_clicks=0,
                                                    className="btn btn--secondary",
                                                ),
                                                html.Button(
                                                    "Pokreni L2",
                                                    id="l2-start",
                                                    n_clicks=0,
                                                    className="btn btn--primary",
                                                ),
                                                html.Button(
                                                    "Zaustavi",
                                                    id="l2-stop",
                                                    n_clicks=0,
                                                    className="btn btn--danger",
                                                ),
                                            ],
                                        ),
                                        html.Div(id="l2-status", className="badge-row", children=[
                                            html.Span(
                                                "Učitaj listu perpova ili odaberi coine → Pokreni L2.",
                                                className="text-muted",
                                            ),
                                        ]),
                                    ]),
                                ],
                            ),
                            dcc.Tab(
                                label="Replay JSONL",
                                value="l2-replay",
                                className="tab",
                                selected_className="tab tab--selected",
                                children=[
                                    html.Div(className="card", children=[
                                        html.H3("Replay snimke", className="card__title"),
                                        html.P(
                                            "Pregled spremljenih L2 snapshotova bez WebSocketa. "
                                            "Koristi slider ili Play za animaciju; konzola ispisuje frame.",
                                            className="text-muted",
                                            style={"marginBottom": "12px", "fontSize": "13px"},
                                        ),
                                        html.Div(
                                            className="toolbar",
                                            style={"flexWrap": "wrap", "gap": "8px"},
                                            children=[
                                                dcc.Dropdown(
                                                    id="l2-replay-file",
                                                    options=[],
                                                    placeholder="JSONL snimka…",
                                                    clearable=True,
                                                    style={"minWidth": "360px"},
                                                ),
                                                html.Button(
                                                    "Osvježi listu",
                                                    id="l2-replay-refresh",
                                                    n_clicks=0,
                                                    className="btn btn--secondary",
                                                ),
                                                html.Button(
                                                    "Učitaj snimku",
                                                    id="l2-replay-load",
                                                    n_clicks=0,
                                                    className="btn btn--primary",
                                                ),
                                                html.Button(
                                                    "Play",
                                                    id="l2-replay-play",
                                                    n_clicks=0,
                                                    className="btn btn--secondary",
                                                ),
                                                html.Button(
                                                    "Pause",
                                                    id="l2-replay-pause",
                                                    n_clicks=0,
                                                    className="btn btn--ghost",
                                                ),
                                            ],
                                        ),
                                        dcc.Slider(
                                            id="l2-replay-slider",
                                            min=0,
                                            max=0,
                                            step=1,
                                            value=0,
                                            marks=None,
                                            tooltip={"placement": "bottom", "always_visible": True},
                                            disabled=True,
                                        ),
                                        html.Div(id="l2-replay-status", className="badge-row", children=[
                                            html.Span("Odaberi JSONL iz backtesting/level2/data/.", className="text-muted"),
                                        ]),
                                    ]),
                                ],
                            ),
                        ],
                    ),
                    html.Div(id="l2-widgets", children=html.Div()),
                ],
            ),
        ]),
    ],
)


@app.callback(
    Output("l2-interval", "disabled"),
    Output("l2-widgets", "children"),
    Output("l2-status", "children"),
    Output("l2-feed-store", "data", allow_duplicate=True),
    Output("l2-replay-interval", "disabled", allow_duplicate=True),
    Output("l2-replay-meta", "data", allow_duplicate=True),
    Input("l2-start", "n_clicks"),
    Input("l2-stop", "n_clicks"),
    State("l2-symbols", "value"),
    prevent_initial_call=True,
)
def l2_control(start_clicks, stop_clicks, symbols):
    mgr = get_manager()
    idle_replay = {"playing": False}
    if ctx.triggered_id == "l2-stop":
        mgr.stop()
        return (
            True,
            html.Div(),
            html.Span("L2 zaustavljen.", className="text-muted"),
            {"running": False, "coins": {}},
            True,
            idle_replay,
        )
    syms = [s for s in (symbols or []) if s]
    if not syms:
        return (
            True,
            no_update,
            html.Span("Odaberi barem jedan simbol.", className="text-negative"),
            no_update,
            no_update,
            no_update,
        )
    try:
        mgr.start(syms)
        st = html.Span(
            f"Live: {', '.join(s.replace('/USDC:USDC', '') for s in syms)} "
            f"→ JSONL u backtesting/level2/data/",
            className="text-positive",
        )
        return (
            False,
            l2_widget_grid(syms),
            st,
            mgr.get_feed(),
            True,
            idle_replay,
        )
    except Exception as e:
        return (
            True,
            html.Div(),
            html.Span(str(e), className="text-negative"),
            no_update,
            True,
            idle_replay,
        )


@app.callback(
    Output("l2-symbols", "options"),
    Output("l2-status", "children", allow_duplicate=True),
    Input("l2-load-markets", "n_clicks"),
    prevent_initial_call=True,
)
def l2_load_market_options(n):
    if not n:
        return no_update, no_update
    try:
        opts = hyperliquid_perp_options(force=True)
        return opts, html.Span(f"Učitano {len(opts)} Hyperliquid perp parova.", className="text-positive")
    except Exception as e:
        return no_update, html.Span(str(e), className="text-negative")


@app.callback(
    Output("l2-replay-file", "options"),
    Input("l2-replay-refresh", "n_clicks"),
    Input("l2-mode-tabs", "value"),
)
def l2_replay_list_files(_n, mode):
    if mode != "l2-replay" and ctx.triggered_id != "l2-replay-refresh":
        return no_update
    return list_recordings()


def _l2_replay_status_text(feed: dict) -> html.Span:
    sym = next(iter(feed.get("coins") or {}), "?")
    i = int(feed.get("index", 0)) + 1
    total = int(feed.get("total") or 0)
    ts = (feed.get("coins") or {}).get(sym, {}).get("ts", "")
    return html.Span(f"Replay {sym} · kadar {i}/{total} · {ts}", className="text-positive")


@app.callback(
    Output("l2-replay-slider", "max"),
    Output("l2-replay-slider", "value"),
    Output("l2-replay-slider", "disabled"),
    Output("l2-widgets", "children", allow_duplicate=True),
    Output("l2-feed-store", "data", allow_duplicate=True),
    Output("l2-replay-status", "children"),
    Output("l2-replay-meta", "data", allow_duplicate=True),
    Output("l2-interval", "disabled", allow_duplicate=True),
    Output("l2-replay-interval", "disabled", allow_duplicate=True),
    Input("l2-replay-load", "n_clicks"),
    State("l2-replay-file", "value"),
    prevent_initial_call=True,
)
def l2_replay_load(_n, filename):
    if not filename:
        return (
            no_update,
            no_update,
            no_update,
            no_update,
            no_update,
            html.Span("Odaberi JSONL datoteku.", className="text-negative"),
            no_update,
            no_update,
            no_update,
        )
    get_manager().stop()
    try:
        meta = get_replay().load_file(filename)
        total = meta["total"]
        sym = meta["symbol"]
        feed = get_replay().feed_at(0)
        return (
            max(0, total - 1),
            0,
            False,
            l2_widget_grid([sym]),
            feed,
            _l2_replay_status_text(feed),
            {"playing": False, **meta},
            True,
            True,
        )
    except Exception as e:
        return (
            no_update,
            no_update,
            True,
            no_update,
            no_update,
            html.Span(str(e), className="text-negative"),
            {"playing": False},
            no_update,
            no_update,
        )


@app.callback(
    Output("l2-feed-store", "data", allow_duplicate=True),
    Output("l2-replay-status", "children", allow_duplicate=True),
    Input("l2-replay-slider", "value"),
    State("l2-replay-meta", "data"),
    prevent_initial_call=True,
)
def l2_replay_scrub(index, meta):
    if not meta or not get_replay().loaded:
        return no_update, no_update
    feed = get_replay().feed_at(index or 0)
    return feed, _l2_replay_status_text(feed)


@app.callback(
    Output("l2-replay-interval", "disabled", allow_duplicate=True),
    Output("l2-replay-meta", "data", allow_duplicate=True),
    Output("l2-interval", "disabled", allow_duplicate=True),
    Input("l2-replay-play", "n_clicks"),
    Input("l2-replay-pause", "n_clicks"),
    State("l2-replay-meta", "data"),
    prevent_initial_call=True,
)
def l2_replay_transport(play, pause, meta):
    meta = dict(meta or {})
    if ctx.triggered_id == "l2-replay-pause":
        meta["playing"] = False
        return True, meta, no_update
    if not get_replay().loaded:
        return True, meta, no_update
    get_manager().stop()
    meta["playing"] = True
    return False, meta, True


@app.callback(
    Output("l2-replay-slider", "value", allow_duplicate=True),
    Output("l2-feed-store", "data", allow_duplicate=True),
    Output("l2-replay-status", "children", allow_duplicate=True),
    Input("l2-replay-interval", "n_intervals"),
    State("l2-replay-slider", "value"),
    State("l2-replay-slider", "max"),
    State("l2-replay-meta", "data"),
    prevent_initial_call=True,
)
def l2_replay_tick(_n, index, max_i, meta):
    if not meta or not meta.get("playing") or not get_replay().loaded:
        return no_update, no_update, no_update
    max_i = int(max_i or 0)
    next_i = int(index or 0) + 1
    if next_i > max_i:
        next_i = 0
    feed = get_replay().feed_at(next_i)
    return next_i, feed, _l2_replay_status_text(feed)


@app.callback(
    Output("l2-feed-store", "data"),
    Input("l2-interval", "n_intervals"),
    State("l2-interval", "disabled"),
    prevent_initial_call=True,
)
def l2_poll(_n, disabled):
    if disabled:
        return no_update
    return get_manager().get_feed()


@app.callback(
    Output("ticker", "options"),
    Input("ticker", "search_value"),
    State("ticker", "value"),
)
def update_ticker_options(search, selected):
    return ticker_options(search, selected)


@app.callback(
    Output("bt-ticker", "options"),
    Input("bt-ticker", "search_value"),
    State("bt-ticker", "value"),
)
def update_bt_ticker_options(search, selected):
    return ticker_options(search, selected)


@app.callback(
    Output("scr-mov-results", "children"),
    Output("scr-mov-status", "children"),
    Output("scr-mov-store", "data"),
    Output("scr-mov-symbol", "options"),
    Output("scr-mov-expanded", "data"),
    Output("scr-mov-detail", "children"),
    Input("scr-mov-run", "n_clicks"),
    prevent_initial_call=True,
)
def run_market_movers_cb(n):
    if not n:
        return (no_update,) * 6
    try:
        payload = fetch_and_persist()
        syms = [r["symbol"] for r in payload["gainers"] + payload["losers"] if r.get("symbol")]
        status = html.Span(
            f"Spremljeno {payload['total']} dionica za {payload['day']} → market_movers.json "
            "(cijena, % promjena, komentar)",
            className="text-positive",
        )
        store = {
            "day": payload["day"],
            "gainers": payload["gainers"],
            "losers": payload["losers"],
        }
        return (
            movers_panels(payload["gainers"], payload["losers"]),
            status,
            store,
            _movers_symbol_options(syms),
            None,
            html.Div(),
        )
    except Exception as e:
        return movers_panels([], []), html.Span(str(e), className="text-negative"), no_update, no_update, None, html.Div()


@app.callback(
    Output("scr-mov-expanded", "data", allow_duplicate=True),
    Output("scr-mov-detail", "children", allow_duplicate=True),
    Output("scr-mov-results", "children", allow_duplicate=True),
    Input({"type": "mov-expand", "symbol": ALL, "side": ALL}, "n_clicks"),
    State("scr-mov-expanded", "data"),
    State("scr-mov-store", "data"),
    prevent_initial_call=True,
)
def toggle_mover_detail(_clicks, expanded, store):
    if not any(_clicks):
        return (no_update,) * 3
    tid = ctx.triggered_id
    if not isinstance(tid, dict) or tid.get("type") != "mov-expand":
        return (no_update,) * 3
    key = {"symbol": tid["symbol"], "side": tid["side"]}
    store = store or {}
    gainers = store.get("gainers") or []
    losers = store.get("losers") or []
    if expanded and expanded.get("symbol") == key["symbol"] and expanded.get("side") == key["side"]:
        return None, html.Div(), movers_panels(gainers, losers, None)
    detail = render_mover_detail(key["symbol"])
    return key, detail, movers_panels(gainers, losers, key)


@app.callback(
    Output("scr-mov-status", "children", allow_duplicate=True),
    Input({"type": "mov-save-comment", "symbol": MATCH, "side": MATCH}, "n_clicks"),
    State({"type": "mov-comment", "symbol": MATCH, "side": MATCH}, "value"),
    State("scr-mov-store", "data"),
    prevent_initial_call=True,
)
def save_mover_comment_cb(n, comment, store):
    if not n:
        return no_update
    tid = ctx.triggered_id
    day = (store or {}).get("day") or trading_day_key()
    sym = tid["symbol"]
    side = tid["side"]
    save_comment(day, sym, side, comment or "")
    return html.Span(f"Komentar spremljen: {sym} ({day})", className="text-positive")


@app.callback(
    Output("scr-mov-history", "children"),
    Input("scr-mov-symbol", "value"),
)
def show_mover_symbol_history(symbol):
    if not symbol:
        return symbol_history_table([])
    return symbol_history_table(symbol_history(symbol))


@app.callback(
    Output("scr-results", "children"),
    Output("scr-status", "children"),
    Input("scr-run", "n_clicks"),
    State("scr-symbols", "value"),
    State("scr-scan-time", "value"),
    State("scr-min-gap", "value"),
    prevent_initial_call=True,
)
def run_screener_cb(n, symbols_text, scan_time, min_gap):
    if not n:
        return no_update, no_update
    symbols = parse_symbols(symbols_text)
    hh, mm = (scan_time or "09:20").split(":")
    cfg = ScreenerConfig(
        min_gap_pct=float(min_gap or 10),
        scan_time_et=dt_time(int(hh), int(mm)),
    )
    status = html.Span(f"Skeniram {len(symbols)} simbola (1h prepost)…", className="text-warning")
    try:
        rows = run_screener(symbols, cfg)
        n_pass = sum(1 for r in rows if r.get("passed"))
        status = html.Span(
            f"Gotovo: {n_pass}/{len(rows)} prošlo Stage A · scan cutoff {scan_time} ET",
            className="text-positive" if n_pass else "text-muted",
        )
        return screener_table(rows[:50]), status
    except Exception as e:
        return screener_table([]), html.Span(str(e), className="text-negative")


@app.callback(
    Output("bt-chart", "figure"),
    Output("bt-stats", "children"),
    Input("bt-run", "n_clicks"),
    State("bt-strategy", "value"),
    State("bt-ticker", "value"),
    State("bt-days", "value"),
    State("bt-tf", "value"),
    State("bt-cash", "value"),
    State("bt-risk", "value"),
    prevent_initial_call=True,
)
def run_backtest_cb(n, strategy, ticker, days, tf, cash, risk):
    if not n:
        return no_update, no_update
    try:
        stats, df, strategy_cls = run_backtest(
            strategy or STRATEGY_OPTS[0]["value"],
            ticker or DEFAULT_TICKER,
            days=max(5, min(int(days or 30), 60)),
            timeframe=tf or "1h",
            cash=float(cash or 10_000),
            risk_pct=float(risk or 1) / 100.0,
        )
        return equity_figure(stats, df, strategy_cls), stats_cards(stats)
    except Exception as e:
        return empty_fig(str(e)), html.Span(str(e), className="text-negative")


def _mx_detail_value(ticker, timeframe, family, strategy) -> str:
    return f"{ticker}|{timeframe}|{family}|{strategy}"


@app.callback(
    Output("bt-mx-store", "data"),
    Output("bt-mx-status", "children"),
    Output("bt-mx-heatmap", "figure"),
    Output("bt-mx-bars", "figure"),
    Output("bt-mx-detail", "options"),
    Input("bt-mx-run", "n_clicks"),
    State("bt-mx-tf", "value"),
    prevent_initial_call=True,
)
def run_indicator_matrix_cb(n, tfs):
    if not n:
        return (no_update,) * 5
    try:
        tf_tuple = tuple(tfs or ["5min", "1d"])
        matrix = run_matrix(timeframes=tf_tuple)
        records = matrix.astype(object).where(matrix.notnull(), None).to_dict(orient="records")
        opts = []
        for r in matrix.itertuples(index=False):
            if int(r.trades or 0) <= 0:
                continue
            opts.append({
                "label": f"{r.ticker} · {r.timeframe} · {r.obitelj} — {r.strategija}",
                "value": _mx_detail_value(r.ticker, r.timeframe, r.obitelj, r.strategija),
            })
        opts.sort(key=lambda x: x["label"])
        n_ok = matrix["trades"].fillna(0).gt(0).sum()
        status = html.Span(
            f"Gotovo: {len(matrix)} kombinacija, {n_ok} s barem jednom trgovinom.",
            className="text-positive",
        )
        return records, status, heatmap_figure(matrix), summary_bars_figure(matrix), opts
    except Exception as e:
        return [], html.Span(str(e), className="text-negative"), empty_fig(str(e)), empty_fig(""), []


@app.callback(
    Output("bt-mx-detail-chart", "figure"),
    Input("bt-mx-detail", "value"),
    prevent_initial_call=True,
)
def indicator_matrix_detail_cb(value):
    if not value:
        return empty_fig("Odaberi kombinaciju iz liste.")
    try:
        ticker, timeframe, family, strategy = value.split("|", 3)
        stats, df, scls = run_single(ticker, timeframe, family, strategy)
        return detail_equity_figure(stats, df, scls)
    except Exception as e:
        return empty_fig(str(e))


@app.callback(
    Output("market-store", "data"),
    Output("trades-store", "data"),
    Output("bank-store", "data"),
    Output("bank-badge", "children"),
    Output("bank-tab-info", "children"),
    Output("trades-table", "children"),
    Input("load-data", "n_clicks"),
    Input("ticker", "value"),
    State("days", "value"),
    prevent_initial_call=True,
)
def reload_market(_, ticker, days):
    global MARKET, TRADES, BANK
    if ctx.triggered_id == "load-data" and not _:
        return (no_update,) * 6
    ticker = ticker or DEFAULT_TICKER
    days = max(1, min(int(days or 5), 60))
    try:
        MARKET = build_market(ticker, days)
        if not TRADES_FILE.exists():
            TRADES = seed_test_trades(MARKET["df5"], ticker)
        else:
            TRADES = resolve_all(load_trades(), MARKET["df5"], ticker)
            save_trades(TRADES)
        BANK = recalc(TRADES)
        panel = bank_panel(BANK)
        meta = {"ticker": ticker, "days": days, "status": "ok", "rows": len(MARKET["df5"])}
        return meta, TRADES, BANK, panel, panel, trades_table(TRADES)
    except Exception as e:
        meta = {"ticker": ticker, "days": days, "status": "error", "msg": str(e)}
        panel = bank_panel(BANK)
        return meta, TRADES, BANK, panel, panel, trades_table(TRADES)


@app.callback(
    Output("chart", "figure"),
    Output("trend-badges", "children"),
    Input("market-store", "data"),
    Input("tf", "value"), Input("layers", "value"), Input("indicators", "value"),
    Input("trades-store", "data"),
    State("store", "data"),
)
def update_chart(meta, tf, layers, indicators, trades, store):
    if not meta or meta.get("status") == "idle" or MARKET is None:
        return empty_fig(), html.Span("—", className="text-muted")
    if meta.get("status") == "error":
        return empty_fig(meta.get("msg", "Greška")), html.Span(meta.get("msg", "Greška"), className="text-negative")
    tf = tf or "5min"
    overlay = list(layers or []) + list(indicators or [])
    return (
        build_fig(MARKET, tf, overlay, store or {}, trades or []),
        trend_badges(MARKET["trend"], MARKET.get("atr"), tf),
    )


@app.callback(
    Output("hurst-widget", "children"),
    Input("market-store", "data"),
    Input("tf", "value"),
)
def update_hurst(meta, tf):
    if not meta or meta.get("status") == "idle" or MARKET is None:
        return hurst_placeholder()
    if meta.get("status") == "error":
        return hurst_placeholder(meta.get("msg", "Greška"), "text-negative")
    tf = tf or "5min"
    used_tf = tf
    df = MARKET["data"].get(tf, MARKET["df5"])
    if df is None or len(df) <= HURST_MIN_BARS:
        used_tf = "5min"
        df = MARKET["df5"]
    try:
        summary, series, trend = analyze_ohlc(df)
        summary["tf"] = used_tf
        return hurst_widget(summary, series, trend)
    except Exception as e:
        return hurst_placeholder(str(e), "text-negative")


def _atr_suggest(tf: str) -> tuple[int, int, str]:
    if MARKET is None:
        return 30, 60, ""
    df = MARKET["data"].get(tf or "5min", MARKET["df5"])
    sl = suggest_sl(df, ATR_PERIOD)
    v = last_atr(df, ATR_PERIOD)
    hint = f"Sugestija SL: ATR({ATR_PERIOD}) = {v:.1f} pts" if v is not None else ""
    return sl, sl * 2, hint


def _modal_preview(entry, direction, sl_pts, tp_pts):
    if entry is None or sl_pts is None or tp_pts is None:
        return "—"
    entry, sl_pts, tp_pts = float(entry), abs(float(sl_pts)), abs(float(tp_pts))
    if direction == "long":
        sl, tp = entry - sl_pts, entry + tp_pts
    else:
        sl, tp = entry + sl_pts, entry - tp_pts
    return f"SL {sl:.2f} · TP {tp:.2f}"


@app.callback(
    Output("trade-modal", "className"),
    Output("modal-entry", "value"),
    Output("modal-direction", "value"),
    Output("modal-sl-pts", "value"),
    Output("modal-tp-pts", "value"),
    Output("modal-size", "value"),
    Output("modal-margin", "value"),
    Output("modal-preview", "children"),
    Output("modal-sl-hint", "children"),
    Input("new-trade-btn", "n_clicks"),
    Input("modal-cancel", "n_clicks"),
    Input("modal-save", "n_clicks"),
    Input("modal-entry", "value"),
    Input("modal-direction", "value"),
    Input("modal-sl-pts", "value"),
    Input("modal-tp-pts", "value"),
    State("bank-store", "data"),
    State("tf", "value"),
    prevent_initial_call=True,
)
def toggle_trade_modal(open_clicks, cancel_clicks, save_clicks, entry, direction, sl_pts, tp_pts, bank, tf):
    tid = ctx.triggered_id
    if tid == "modal-cancel" or tid == "modal-save":
        return MODAL_HIDE, no_update, no_update, no_update, no_update, no_update, no_update, no_update, no_update
    if tid == "new-trade-btn":
        if MARKET is None:
            return MODAL_HIDE, no_update, no_update, no_update, no_update, no_update, no_update, no_update, no_update
        bank = bank or load_bank()
        entry = float(MARKET["df5"].iloc[-1]["Close"])
        sl, tp, hint = _atr_suggest(tf)
        preview = _modal_preview(entry, "long", sl, tp)
        return MODAL_SHOW, entry, "long", sl, tp, bank["balance_eur"], bank["margin"], preview, hint
    preview = _modal_preview(entry, direction, sl_pts, tp_pts)
    return no_update, no_update, no_update, no_update, no_update, no_update, no_update, preview, no_update


@app.callback(
    Output("trades-store", "data", allow_duplicate=True),
    Output("bank-store", "data", allow_duplicate=True),
    Output("trades-table", "children", allow_duplicate=True),
    Output("bank-badge", "children", allow_duplicate=True),
    Output("bank-tab-info", "children", allow_duplicate=True),
    Input("modal-save", "n_clicks"),
    State("modal-direction", "value"),
    State("modal-sl-pts", "value"),
    State("modal-tp-pts", "value"),
    State("modal-size", "value"),
    State("modal-margin", "value"),
    prevent_initial_call=True,
)
def save_trade_modal(n, direction, sl_pts, tp_pts, size, margin):
    if MARKET is None or not n or not direction or sl_pts is None or tp_pts is None:
        return (no_update,) * 5
    sl_pts, tp_pts = abs(float(sl_pts)), abs(float(tp_pts))
    if sl_pts < 1 or tp_pts < 1:
        return (no_update,) * 5
    ticker = MARKET["ticker"]
    draft = make_draft_manual(
        MARKET["df5"], direction, sl_pts, tp_pts,
        float(size or load_bank()["balance_eur"]),
        int(margin or load_bank()["margin"]),
        ticker=ticker,
    )
    add_trade(draft, MARKET["df5"], ticker)
    return _trade_refresh(MARKET["df5"], ticker)


@app.callback(
    Output("bank-store", "data", allow_duplicate=True),
    Output("bank-badge", "children", allow_duplicate=True),
    Output("bank-tab-info", "children", allow_duplicate=True),
    Input("save-bank", "n_clicks"),
    State("bank-initial", "value"), State("bank-risk", "value"), State("bank-margin", "value"),
    State("trades-store", "data"),
    prevent_initial_call=True,
)
def save_bank_cb(n, initial, risk, margin, trades):
    if not n:
        return no_update, no_update, no_update
    bank = update_settings(initial_eur=initial, risk_pct=risk, margin=margin)
    bank = recalc(trades or [])
    panel = bank_panel(bank)
    return bank, panel, panel


def _trade_refresh(df5=None, ticker=None):
    """Učitaj trejdove iz trades.json i osvježi UI."""
    global TRADES, BANK
    TRADES = sort_by_opened(load_trades())
    if df5 is not None and TRADES and ticker:
        TRADES = sort_by_opened(resolve_all(TRADES, df5, ticker))
        save_trades(TRADES)
    BANK = recalc(TRADES)
    panel = bank_panel(BANK)
    return TRADES, BANK, trades_table(TRADES), panel, panel


@app.callback(
    Output("edit-modal", "className"),
    Output("edit-trade-id", "data"),
    Output("edit-trade-label", "children"),
    Output("edit-entry", "value"),
    Output("edit-direction", "value"),
    Output("edit-sl-pts", "value"),
    Output("edit-tp-pts", "value"),
    Output("edit-size", "value"),
    Output("edit-margin", "value"),
    Output("edit-preview", "children"),
    Input({"type": "edit-trade", "index": ALL}, "n_clicks"),
    Input("edit-cancel", "n_clicks"),
    Input("edit-save", "n_clicks"),
    Input("edit-entry", "value"),
    Input("edit-direction", "value"),
    Input("edit-sl-pts", "value"),
    Input("edit-tp-pts", "value"),
    State("trades-store", "data"),
    State("edit-trade-id", "data"),
    prevent_initial_call=True,
)
def toggle_edit_modal(_clicks, _cancel, _save, entry, direction, sl_pts, tp_pts, trades, trade_id):
    tid = ctx.triggered_id
    if tid in ("edit-cancel", "edit-save"):
        return MODAL_HIDE, None, "", no_update, no_update, no_update, no_update, no_update, no_update, no_update
    if isinstance(tid, dict) and tid.get("type") == "edit-trade":
        if not any(_clicks):
            return (no_update,) * 10
        trade_id = tid["index"]
        t = get_trade(trade_id)
        if not t:
            return (no_update,) * 10
        sl_abs, tp_abs = abs(t["sl_points"]), abs(t["tp_points"])
        preview = _modal_preview(t["entry_price"], t["direction"], sl_abs, tp_abs)
        label = f"ID {trade_id} · {t['opened_at'][:16]}"
        return (
            MODAL_SHOW, trade_id, label, t["entry_price"], t["direction"],
            sl_abs, tp_abs, t["size_eur"], t["margin"], preview,
        )
    preview = _modal_preview(entry, direction, sl_pts, tp_pts)
    return no_update, no_update, no_update, no_update, no_update, no_update, no_update, no_update, no_update, preview


@app.callback(
    Output("trades-store", "data", allow_duplicate=True),
    Output("bank-store", "data", allow_duplicate=True),
    Output("trades-table", "children", allow_duplicate=True),
    Output("bank-badge", "children", allow_duplicate=True),
    Output("bank-tab-info", "children", allow_duplicate=True),
    Input("edit-save", "n_clicks"),
    State("edit-trade-id", "data"),
    State("edit-entry", "value"),
    State("edit-direction", "value"),
    State("edit-sl-pts", "value"),
    State("edit-tp-pts", "value"),
    State("edit-size", "value"),
    State("edit-margin", "value"),
    prevent_initial_call=True,
)
def save_edit_trade(n, trade_id, entry, direction, sl_pts, tp_pts, size, margin):
    if not n or not trade_id or entry is None or not direction or sl_pts is None or tp_pts is None:
        return (no_update,) * 5
    sl_pts, tp_pts = abs(float(sl_pts)), abs(float(tp_pts))
    if sl_pts < 1 or tp_pts < 1:
        return (no_update,) * 5
    df5 = MARKET["df5"] if MARKET is not None else None
    ticker = MARKET["ticker"] if MARKET is not None else None
    update_trade(
        trade_id,
        entry_price=float(entry),
        direction=direction,
        sl_pts_abs=sl_pts,
        tp_pts_abs=tp_pts,
        size_eur=float(size or load_bank()["balance_eur"]),
        margin=int(margin or load_bank()["margin"]),
        df5=df5,
    )
    return _trade_refresh(df5, ticker)


@app.callback(
    Output("trades-store", "data", allow_duplicate=True),
    Output("bank-store", "data", allow_duplicate=True),
    Output("trades-table", "children", allow_duplicate=True),
    Output("bank-badge", "children", allow_duplicate=True),
    Output("bank-tab-info", "children", allow_duplicate=True),
    Input({"type": "delete-trade", "index": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def delete_trade_cb(clicks):
    if not any(clicks):
        return (no_update,) * 5
    tid = ctx.triggered_id
    if not isinstance(tid, dict) or tid.get("type") != "delete-trade":
        return (no_update,) * 5
    df5 = MARKET["df5"] if MARKET is not None else None
    ticker = MARKET["ticker"] if MARKET is not None else None
    delete_trade(tid["index"], df5, ticker)
    return _trade_refresh(df5, ticker)


@app.callback(
    Output("trades-store", "data", allow_duplicate=True),
    Output("bank-store", "data", allow_duplicate=True),
    Output("trades-table", "children", allow_duplicate=True),
    Output("bank-badge", "children", allow_duplicate=True),
    Output("bank-tab-info", "children", allow_duplicate=True),
    Input("main-tabs", "value"),
    prevent_initial_call=True,
)
def sync_trades_from_json(tab):
    if tab != "Trejdovi":
        return (no_update,) * 5
    df5 = MARKET["df5"] if MARKET is not None else None
    ticker = MARKET["ticker"] if MARKET is not None else None
    return _trade_refresh(df5, ticker)


clientside_callback(
    """function(feed) {
        if (!feed || !window.echarts) return window.dash_clientside.no_update;
        const coins = feed.coins || {};
        const keys = Object.keys(coins);
        for (let i = 0; i < keys.length; i++) {
            const sym = keys[i];
            const data = coins[sym];
            const sid = sym.replace(/[^\\w]+/g, '_').replace(/^_|_$/g, '');
            const mount = document.getElementById('l2-chart-' + sid);
            if (!mount || !data.chart) continue;
            let chart = mount._echartsInstance;
            if (!chart) {
                chart = echarts.init(mount, null, {renderer: 'canvas'});
                mount._echartsInstance = chart;
            }
            chart.setOption(data.chart, true);
            const cmount = document.getElementById('l2-candle-' + sid);
            if (cmount && data.candles_chart) {
                if (!cmount._l2CandleHoverBound) {
                    cmount._l2CandleHoverBound = true;
                    cmount.addEventListener('mouseenter', function() {
                        cmount._l2CandleHover = true;
                    });
                    cmount.addEventListener('mouseleave', function() {
                        cmount._l2CandleHover = false;
                        if (cmount._pendingCandles && cmount._echartsInstance) {
                            cmount._echartsInstance.setOption(cmount._pendingCandles, true);
                            cmount._pendingCandles = null;
                        }
                    });
                }
                let candle = cmount._echartsInstance;
                if (!candle) {
                    candle = echarts.init(cmount, null, {renderer: 'canvas'});
                    cmount._echartsInstance = candle;
                }
                const xs = data.candles_chart.xAxis && data.candles_chart.xAxis.data;
                const ls = xs && xs.length ? xs.length + ':' + xs[xs.length - 1] : '0';
                if (cmount._l2CandleSig !== ls) {
                    if (cmount._l2CandleHover) {
                        cmount._pendingCandles = data.candles_chart;
                    } else {
                        candle.setOption(data.candles_chart, true);
                        cmount._pendingCandles = null;
                    }
                    cmount._l2CandleSig = ls;
                }
            }
            const book = document.getElementById('l2-book-' + sid);
            if (book && data.book_rows && data.book_rows.length) {
                const fmt = (x) => x == null ? '' : (x >= 1000 ? x.toFixed(2) : x >= 1 ? x.toFixed(4) : x.toPrecision(4));
                const sz = (x) => x == null ? '' : x.toLocaleString(undefined, {maximumFractionDigits: 4});
                let h = '<table class="l2-book"><thead><tr><th>Size</th><th>Bid</th><th></th><th>Ask</th><th>Size</th></tr></thead><tbody>';
                for (let j = 0; j < data.book_rows.length; j++) {
                    const r = data.book_rows[j];
                    const hi = j === 0 ? ' class="l2-book__inside"' : '';
                    h += '<tr' + hi + '><td class="bid-sz">' + sz(r.bid_sz) + '</td><td class="bid-px">' + fmt(r.bid_p) +
                        '</td><td class="l2-book__sep"></td><td class="ask-px">' + fmt(r.ask_p) +
                        '</td><td class="ask-sz">' + sz(r.ask_sz) + '</td></tr>';
                }
                h += '</tbody></table>';
                book.innerHTML = h;
            }
            const trade = document.getElementById('l2-trade-' + sid);
            if (trade && data.trade_ctx) {
                const c = data.trade_ctx;
                const pct = (x) => (x == null || x !== x) ? '—' : x.toFixed(3).replace('.', ',') + '%';
                const px = (x) => (x == null) ? '—' : (x >= 1000 ? x.toFixed(2) : x.toFixed(4));
                if (!c.ok) {
                    trade.innerHTML = '<div class="l2-trade-panel__title">Fee / VWAP</div>' +
                        '<div>Taker ' + pct(c.taker_fee_pct) + '</div>' +
                        '<div>Taker+Taker ' + pct(c.taker_x2_pct) + '</div>' +
                        '<div class="l2-trade-panel__muted">VWAP N/A</div>';
                } else {
                    const sign = c.dist_vwap_pct >= 0 ? '+' : '';
                    const hint = c.covers_fees
                        ? '<div class="l2-trade-panel__ok">' + c.side + ' → VWAP pokriva fee</div>'
                        : '<div class="l2-trade-panel__warn">ispod taker+taker</div>';
                    trade.innerHTML =
                        '<div class="l2-trade-panel__title">Taker / VWAP</div>' +
                        '<div>Taker <b>' + pct(c.taker_fee_pct) + '</b></div>' +
                        '<div>Taker+Taker <b>' + pct(c.taker_x2_pct) + '</b></div>' +
                        '<hr class="l2-trade-panel__hr"/>' +
                        '<div>VWAP <span>' + px(c.vwap) + '</span></div>' +
                        '<div>Mid vs VWAP <b>' + sign + pct(c.dist_vwap_pct) + '</b></div>' +
                        '<div>Prostor do VWAP <b>' + pct(c.edge_to_vwap_pct) + '</b></div>' +
                        '<div>Net (edge−fee) <b>' + pct(c.net_edge_pct) + '</b></div>' +
                        hint;
                }
            }
        }
        if (keys.length && !window._l2ResizeBound) {
            window._l2ResizeBound = true;
            window.addEventListener('resize', function() {
                document.querySelectorAll('.l2-chart-mount, .l2-candle-mount').forEach(function(el) {
                    if (el._echartsInstance) el._echartsInstance.resize();
                });
            });
        }
        return Date.now();
    }""",
    Output("l2-render-tick", "data"),
    Input("l2-feed-store", "data"),
)

clientside_callback(
    """function(rd) {
        if (!rd) return window.dash_clientside.no_update;
        const keys = Object.keys(rd);
        if (!keys.some(k => k.startsWith('shapes[') || k.startsWith('annotations[')))
            return window.dash_clientside.no_update;
        const gd = document.querySelector('#chart .js-plotly-plot');
        if (!gd) return window.dash_clientside.no_update;
        const locked = ['timeline','session','trendstrip','lastprice','trade','draft','draft-sl','draft-tp'];
        const isLocked = n => locked.includes(n);
        if (gd._lockedSnap) {
            const fix = {};
            for (const k of keys) {
                const sm = k.match(/^shapes\\[(\\d+)\\]\\.(\\w+)$/);
                if (sm) {
                    const i = +sm[1], s = (gd._fullLayout.shapes || [])[i];
                    if (s && isLocked(s.name) && gd._lockedSnap.shapes[i])
                        fix[k] = gd._lockedSnap.shapes[i][sm[2]];
                }
                const am = k.match(/^annotations\\[(\\d+)\\]\\.(\\w+)$/);
                if (am) {
                    const i = +am[1], a = (gd._fullLayout.annotations || [])[i];
                    if (a && isLocked(a.name) && gd._lockedSnap.annotations[i])
                        fix[k] = gd._lockedSnap.annotations[i][am[2]];
                }
            }
            if (Object.keys(fix).length) Plotly.relayout(gd, fix);
        }
        const skip = n => !isLocked(n);
        const sh = (gd.layout.shapes || []).filter(s => skip(s.name));
        const an = (gd.layout.annotations || []).filter(a => skip(a.name));
        return JSON.parse(JSON.stringify({shapes: sh, annotations: an}));
    }""",
    Output("store", "data"), Input("chart", "relayoutData"), prevent_initial_call=True)

clientside_callback(
    """function(n, txt) {
        if (!n) return window.dash_clientside.no_update;
        const gd = document.querySelector('#chart .js-plotly-plot');
        const xa = gd._fullLayout.xaxis, ya = gd._fullLayout.yaxis;
        const ann = (gd.layout.annotations || []).slice();
        ann.push({x: xa.p2d(xa._length / 2), y: ya.p2d(ya._length / 2), text: txt || 'tekst', showarrow: false,
                  font: {color: '#ffeb3b', size: 16}, bgcolor: 'rgba(0,0,0,0.45)'});
        Plotly.relayout(gd, {annotations: ann});
        return window.dash_clientside.no_update;
    }""",
    Output("d_txt", "data"), Input("add_txt", "n_clicks"), State("txt", "value"))

clientside_callback(
    """function(n) {
        if (!n) return window.dash_clientside.no_update;
        Plotly.relayout(document.querySelector('#chart .js-plotly-plot'), {shapes: [], annotations: []});
        return window.dash_clientside.no_update;
    }""",
    Output("d_clr", "data"), Input("clear", "n_clicks"))

clientside_callback(
    """function(fig) {
        setTimeout(function() {
            const gd = document.querySelector('#chart .js-plotly-plot');
            if (!gd || !gd._fullLayout || !gd.data.length) return;
            gd._lockedSnap = {
                shapes: (gd.layout.shapes || []).map(s => JSON.parse(JSON.stringify(s))),
                annotations: (gd.layout.annotations || []).map(a => JSON.parse(JSON.stringify(a))),
            };
            const tr = gd.data[0], r = gd._fullLayout.xaxis.range;
            const t0 = new Date(r[0]).getTime(), t1 = new Date(r[1]).getTime(), span = t1 - t0;
            let lo = Infinity, hi = -Infinity;
            for (let i = 0; i < tr.x.length; i++) {
                const t = new Date(tr.x[i]).getTime();
                if (t >= t0 && t <= t1) { if (tr.low[i] < lo) lo = tr.low[i]; if (tr.high[i] > hi) hi = tr.high[i]; }
            }
            const upd = {};
            if (span <= 6 * 3600000) upd['xaxis.dtick'] = 300000;
            else if (span <= 24 * 3600000) upd['xaxis.dtick'] = 900000;
            else if (span <= 7 * 86400000) upd['xaxis.dtick'] = 3600000;
            else upd['xaxis.dtick'] = null;
            if (isFinite(lo)) {
                const pad = (hi - lo) * 0.06 || 1;
                upd['yaxis.range'] = [lo - pad, hi + pad];
            }
            if (Object.keys(upd).length) Plotly.relayout(gd, upd);
            if (!gd._wheelBound) {
                gd._wheelBound = true;
                gd.addEventListener('wheel', function(e) {
                    if (!gd._fullLayout || !gd.querySelector('.nsewdrag')) return;
                    const fl = gd._fullLayout;
                    const plot = gd.querySelector('.nsewdrag');
                    const bb = plot.getBoundingClientRect();
                    if (e.clientX < bb.left || e.clientX > bb.right || e.clientY < bb.top || e.clientY > bb.bottom) return;
                    e.preventDefault();
                    const f = Math.pow(1.08, e.deltaY > 0 ? 1 : -1);
                    const xa = fl.xaxis, ya = fl.yaxis;
                    const xp = e.clientX - bb.left, yp = bb.bottom - e.clientY;
                    const xv = xa.p2d(xa._offset + xp);
                    const yv = ya.p2d(ya._offset + yp);
                    function zr(rng, c, fac, isDate) {
                        let a = isDate ? new Date(rng[0]).getTime() : rng[0];
                        let b = isDate ? new Date(rng[1]).getTime() : rng[1];
                        let cv = isDate ? new Date(c).getTime() : c;
                        const n0 = cv - (cv - a) * fac, n1 = cv + (b - cv) * fac;
                        return isDate ? [new Date(n0), new Date(n1)] : [n0, n1];
                    }
                    const isDate = xa.type === 'date';
                    Plotly.relayout(gd, {
                        'xaxis.range': zr(xa.range, xv, f, isDate),
                        'yaxis.range': zr(ya.range, yv, f, false),
                    });
                }, {passive: false});
            }
        }, 150);
        return window.dash_clientside.no_update;
    }""",
    Output("d_fit", "data"), Input("chart", "figure"))

clientside_callback(
    """function(rd) {
        if (!rd) return window.dash_clientside.no_update;
        setTimeout(function() {
            const gd = document.querySelector('#chart .js-plotly-plot');
            if (!gd || !gd._fullLayout) return;
            const r = gd._fullLayout.xaxis.range;
            const span = new Date(r[1]).getTime() - new Date(r[0]).getTime();
            const upd = {};
            if (span <= 6 * 3600000) upd['xaxis.dtick'] = 300000;
            else if (span <= 24 * 3600000) upd['xaxis.dtick'] = 900000;
            else if (span <= 7 * 86400000) upd['xaxis.dtick'] = 3600000;
            else upd['xaxis.dtick'] = null;
            if (Object.keys(upd).length) Plotly.relayout(gd, upd);
        }, 50);
        return window.dash_clientside.no_update;
    }""",
    Output("d_fit", "data", allow_duplicate=True), Input("chart", "relayoutData"), prevent_initial_call=True)


if __name__ == "__main__":
    app.run(debug=False)
