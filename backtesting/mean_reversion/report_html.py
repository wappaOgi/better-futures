"""HTML izvještaj — jedan split ili walk-forward."""
from __future__ import annotations

import html as html_lib
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BG = "#0b0d0e"
GRID = "#2a2d31"
GREEN = "#c5ff4a"
RED = "#ff5c5c"
MUTED = "#808191"

STAT_KEYS = [
    "Return [%]",
    "Buy & Hold Return [%]",
    "Sharpe Ratio",
    "# Trades",
    "Win Rate [%]",
    "Max. Drawdown [%]",
    "Equity Final [$]",
    "Exposure Time [%]",
]


def _fmt_stat(key: str, val) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "—"
    if key == "# Trades":
        return str(int(val))
    if isinstance(val, (int, float)):
        if abs(val) >= 1e6 or key.endswith("[$]"):
            return f"{val:,.2f}"
        return f"{val:.4f}" if isinstance(val, float) else str(val)
    return html_lib.escape(str(val))


def _stats_table(title: str, stats: pd.Series) -> str:
    rows = []
    for key in STAT_KEYS:
        if key not in stats.index:
            continue
        v = stats[key]
        cls = ""
        if key == "Return [%]" and isinstance(v, (int, float)):
            cls = ' class="pos"' if float(v) >= 0 else ' class="neg"'
        rows.append(
            f"<tr><td>{html_lib.escape(key)}</td><td{cls}>{_fmt_stat(key, v)}</td></tr>"
        )
    return f"""
    <section>
      <h2>{html_lib.escape(title)}</h2>
      <table class="stats"><tbody>{"".join(rows)}</tbody></table>
    </section>
    """


def _page_shell(title: str, body: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="hr">
<head>
  <meta charset="utf-8"/>
  <title>{html_lib.escape(title)}</title>
  <style>
    body {{ font-family: system-ui, sans-serif; background: {BG}; color: #e8e9ec; margin: 24px; max-width: 1100px; }}
    h1 {{ font-size: 1.25rem; font-weight: 600; }}
    h2 {{ font-size: 1rem; color: {MUTED}; margin-top: 1.5rem; }}
    .meta {{ color: {MUTED}; font-size: 0.9rem; margin-bottom: 1rem; }}
    table.stats, table.folds {{ border-collapse: collapse; font-size: 0.85rem; width: 100%; }}
    table.stats td, table.folds th, table.folds td {{ padding: 6px 10px 6px 0; border-bottom: 1px solid #1e2124; }}
    table.stats td:first-child, table.folds th {{ color: {MUTED}; text-align: left; }}
    table.folds td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .pos {{ color: {GREEN}; }}
    .neg {{ color: {RED}; }}
    .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }}
    @media (max-width: 720px) {{ .grid {{ grid-template-columns: 1fr; }} }}
    .chart {{ margin: 1.5rem 0; }}
    details pre {{ font-size: 0.75rem; color: {MUTED}; overflow-x: auto; }}
  </style>
</head>
<body>
{body}
</body>
</html>
"""


def write_report(
    path: Path,
    *,
    csv_path: Path,
    params: dict,
    is_start,
    oos_start,
    stats_is: pd.Series,
    stats_oos: pd.Series,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    params_rows = "".join(
        f"<tr><td>{html_lib.escape(k)}</td><td>{html_lib.escape(str(v))}</td></tr>"
        for k, v in params.items()
    )

    fig = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=("In-sample equity", "Out-of-sample equity"),
        vertical_spacing=0.12,
    )
    for row, (st, color) in enumerate(((stats_is, GREEN), (stats_oos, "#4fc3f7")), start=1):
        eq = st.get("_equity_curve")
        if eq is not None and len(eq):
            fig.add_trace(
                go.Scatter(x=eq.index, y=eq["Equity"], mode="lines", line=dict(color=color, width=2)),
                row=row,
                col=1,
            )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        height=640,
        showlegend=False,
        margin=dict(l=48, r=24, t=48, b=36),
    )
    fig.update_xaxes(gridcolor=GRID)
    fig.update_yaxes(gridcolor=GRID, title_text="USD")
    chart_html = fig.to_html(full_html=False, include_plotlyjs="cdn")

    body = f"""
  <h1>MeanReversion — {html_lib.escape(csv_path.name)}</h1>
  <p class="meta">
    IS od <strong>{html_lib.escape(str(is_start))}</strong> ·
    OOS od <strong>{html_lib.escape(str(oos_start))}</strong>
  </p>
  <section>
    <h2>Parametri (optimize)</h2>
    <table class="stats"><tbody>{params_rows}</tbody></table>
  </section>
  <div class="grid">
    {_stats_table("In-sample", stats_is)}
    {_stats_table("Out-of-sample", stats_oos)}
  </div>
  <div class="chart">{chart_html}</div>
"""
    path.write_text(_page_shell(f"Mean reversion — {csv_path.name}", body), encoding="utf-8")
    return path


def write_full_report(
    path: Path,
    *,
    csv_path: Path,
    params: dict,
    stats: pd.Series,
    range_start,
    range_end,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    params_rows = "".join(
        f"<tr><td>{html_lib.escape(k)}</td><td>{html_lib.escape(str(v))}</td></tr>"
        for k, v in params.items()
    )
    fig = go.Figure()
    eq = stats.get("_equity_curve")
    if eq is not None and len(eq):
        fig.add_trace(
            go.Scatter(
                x=eq.index,
                y=eq["Equity"],
                mode="lines",
                line=dict(color=GREEN, width=2),
            )
        )
    fig.update_layout(
        title="Equity — cijela povijest",
        template="plotly_dark",
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        height=400,
        margin=dict(l=48, r=24, t=48, b=36),
        xaxis=dict(gridcolor=GRID),
        yaxis=dict(title="USD", gridcolor=GRID),
    )
    chart_html = fig.to_html(full_html=False, include_plotlyjs="cdn")
    body = f"""
  <h1>MeanReversion — {html_lib.escape(csv_path.name)}</h1>
  <p class="meta">
    Početni parametri · signali od prvog valjanog bara ·
    <strong>{html_lib.escape(str(range_start))}</strong> →
    <strong>{html_lib.escape(str(range_end))}</strong>
  </p>
  <section>
    <h2>Parametri</h2>
    <table class="stats"><tbody>{params_rows}</tbody></table>
  </section>
  {_stats_table("Rezultat", stats)}
  <div class="chart">{chart_html}</div>
"""
    path.write_text(_page_shell(f"Mean reversion — {csv_path.name}", body), encoding="utf-8")
    return path


def write_walk_forward_report(path: Path, wf: dict, *, stitched: pd.DataFrame) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    csv_path: Path = wf["csv_path"]
    folds = wf["folds"]
    summary = wf["summary"]

    rows = []
    for f in folds:
        ret_cls = "pos" if f.test_return_pct >= 0 else "neg"
        rows.append(
            f"<tr>"
            f"<td>{f.fold}</td>"
            f"<td>{html_lib.escape(str(f.test_start.date()))}</td>"
            f"<td>{html_lib.escape(str(f.test_end.date()))}</td>"
            f"<td class='num {ret_cls}'>{f.test_return_pct:.2f}%</td>"
            f"<td class='num'>{f.test_trades}</td>"
            f"<td class='num'>{f.test_sharpe:.3f}</td>"
            f"<td><details><summary>param</summary><pre>{html_lib.escape(json.dumps(f.params, indent=2, default=str))}</pre></details></td>"
            f"</tr>"
        )

    fig = go.Figure()
    if not stitched.empty:
        fig.add_trace(
            go.Scatter(
                x=stitched.index,
                y=stitched["Equity"],
                mode="lines",
                line=dict(color="#4fc3f7", width=2),
                name="OOS spojeno",
            )
        )
    fig.update_layout(
        title="Walk-forward — spojeni OOS equity",
        template="plotly_dark",
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        height=400,
        margin=dict(l=48, r=24, t=48, b=36),
        xaxis=dict(gridcolor=GRID),
        yaxis=dict(title="USD", gridcolor=GRID),
    )
    chart_html = fig.to_html(full_html=False, include_plotlyjs="cdn")

    body = f"""
  <h1>Walk-forward — {html_lib.escape(csv_path.name)}</h1>
  <p class="meta">
    {summary["folds"]} foldova · prosjek OOS return
    <strong class="{'pos' if summary['oos_return_mean_pct'] >= 0 else 'neg'}">{summary['oos_return_mean_pct']:.2f}%</strong> ·
    zbroj OOS return <strong>{summary['oos_return_sum_pct']:.2f}%</strong> ·
    pozitivni foldovi {summary['oos_positive_folds']}/{summary['folds']}
  </p>
  <section>
    <h2>Foldovi (8 mj. optimize → 2 mj. test)</h2>
    <table class="folds">
      <thead><tr>
        <th>#</th><th>Test od</th><th>Test do</th><th>OOS Return</th><th>Trades</th><th>Sharpe</th><th>Parametri</th>
      </tr></thead>
      <tbody>{"".join(rows)}</tbody>
    </table>
  </section>
  <div class="chart">{chart_html}</div>
"""
    path.write_text(_page_shell(f"Walk-forward — {csv_path.name}", body), encoding="utf-8")
    return path


def write_batch_index(path: Path, rows: list[dict]) -> Path:
    """rows: coin, symbol, return_pct, sharpe, trades, report_file"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    trs = []
    for r in rows:
        ret = float(r["return_pct"])
        cls = "pos" if ret >= 0 else "neg"
        trs.append(
            f"<tr>"
            f"<td><strong>{html_lib.escape(r['coin'])}</strong></td>"
            f"<td>{html_lib.escape(r['symbol'])}</td>"
            f"<td class='num {cls}'>{ret:.2f}%</td>"
            f"<td class='num'>{float(r['sharpe']):.3f}</td>"
            f"<td class='num'>{int(r['trades'])}</td>"
            f"<td><a href=\"{html_lib.escape(r['report_href'])}\">report</a></td>"
            f"</tr>"
        )
    body = f"""
  <h1>Mean reversion — batch (5m, HTF 1h)</h1>
  <p class="meta">Početni parametri strategije · Hyperliquid USDC perp</p>
  <table class="folds">
    <thead><tr>
      <th>Coin</th><th>Simbol</th><th>Return</th><th>Sharpe</th><th>Trades</th><th>Izvještaj</th>
    </tr></thead>
    <tbody>{"".join(trs)}</tbody>
  </table>
"""
    path.write_text(_page_shell("Mean reversion — batch", body), encoding="utf-8")
    return path