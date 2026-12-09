"""Mean reversion prema dnevnom VWAP-u (reset 0:00 UTC).

1. Setup kad cijena probije VWAP za ``vwap_extension_atr``× ATR (long ispod, short iznad).
2. Ulaz na prvoj suprotnoj svijeći (long: zelena ispod VWAP-a; short: crvena iznad).
3. SL iza ekstrema (dno/vrh) za ``sl_atr``× ATR; izlaz na povratku Close-a na VWAP.
4. ADX filter: setup/ulaz samo kad ``ADX < adx_max`` (izbjegni jak trend).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import talib
from backtesting import Backtest, Strategy

_MR_DIR = Path(__file__).resolve().parent
if str(_MR_DIR) not in sys.path:
    sys.path.insert(0, str(_MR_DIR))

from main import DEFAULT_CSV, load_data  # noqa: E402


def daily_vwap(df: pd.DataFrame):
    """VWAP koji se resetira u 00:00 UTC (index mora biti u UTC)."""
    day = df.index.date
    tp = (df.High + df.Low + df.Close) / 3
    vol = df.Volume.fillna(0)
    cum_v = vol.groupby(day).cumsum()
    return (tp * vol).groupby(day).cumsum() / cum_v.replace(0, float("nan"))


class VwapReversion(Strategy):
    # Minimalni proboj VWAP-a u ATR-ovima prije nego što se aktivira long/short setup
    vwap_extension_atr = 3.5
    sl_atr = 0.5
    min_bars = 12
    adx_period = 14
    adx_max = 25.0  # ispod = range; iznad = trend → bez novog setupa/ulaza
    trade_start = None

    def init(self):
        df = self.data.df
        h, l, c = self.data.High, self.data.Low, self.data.Close
        self.vwap = self.I(lambda: daily_vwap(df), name="VWAP")
        self.atr = self.I(talib.ATR, h, l, c, 14, plot=False)
        self.adx = self.I(
            talib.ADX,
            h,
            l,
            c,
            self.adx_period,
            name="ADX",
            overlay=False,
        )
        self.reset()
        self.day = None
        self.bars = 0

    def reset(self):
        self.side = 0
        self.extreme = None

    def next(self):
        if self.trade_start is not None and self.data.index[-1] < self.trade_start:
            return

        o, h, l, c = (
            self.data.Open[-1],
            self.data.High[-1],
            self.data.Low[-1],
            self.data.Close[-1],
        )
        vwap, atr, adx = self.vwap[-1], self.atr[-1], self.adx[-1]
        if pd.isna(vwap) or pd.isna(atr) or atr <= 0 or pd.isna(adx):
            return

        day = self.data.index[-1].date()
        if day != self.day:
            self.day, self.bars = day, 0
            self.reset()
        self.bars += 1

        if self.position:
            if (self.position.is_long and c >= vwap) or (self.position.is_short and c <= vwap):
                self.position.close()
            return

        if self.bars <= self.min_bars:
            return

        in_trend = adx >= self.adx_max
        if in_trend and not self.position:
            self.reset()
            return

        ext = self.vwap_extension_atr * atr
        if (self.side == 1 and h >= vwap) or (self.side == -1 and l <= vwap):
            self.reset()

        if self.side == 0 and not in_trend:
            if l < vwap - ext:
                self.side, self.extreme = 1, l
            elif h > vwap + ext:
                self.side, self.extreme = -1, h

        if self.side == 1 and not in_trend:
            self.extreme = min(self.extreme, l)
            if c > o and c < vwap:
                sl = self.extreme - self.sl_atr * atr
                if sl > 0:
                    self.buy(sl=sl)
                self.reset()
        elif self.side == -1 and not in_trend:
            self.extreme = max(self.extreme, h)
            if c < o and c > vwap:
                self.sell(sl=self.extreme + self.sl_atr * atr)
                self.reset()


MeanRevVwap = VwapReversion

OPTIMIZE_SL_ATR = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
OPTIMIZE_VWAP_EXTENSION_ATR = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]


def default_params() -> dict:
    return dict(
        vwap_extension_atr=VwapReversion.vwap_extension_atr,
        sl_atr=VwapReversion.sl_atr,
        min_bars=VwapReversion.min_bars,
        adx_period=VwapReversion.adx_period,
        adx_max=VwapReversion.adx_max,
    )


def prepend_plot_params_banner(
    plot_path: Path,
    *,
    params: dict,
    csv_path: Path,
    stats,
    commission: float,
) -> None:
    """Na vrh Bokeh HTML-a: aktivni parametri strategije + kratki rezultat."""
    ret = float(stats.get("Return [%]", 0) or 0)
    sharpe = float(stats.get("Sharpe Ratio", 0) or 0)
    trades = int(stats.get("# Trades", 0) or 0)
    banner = f"""<div id="vwap-strategy-params" style="font:14px/1.5 system-ui,sans-serif;padding:12px 16px;background:#1a1d23;color:#e8eaed;border-bottom:1px solid #333;">
  <strong>VwapReversion</strong> — {csv_path.name}
  <pre style="margin:8px 0 0;font:13px/1.45 ui-monospace,monospace;color:#b8c0cc;">vwap_extension_atr = {params["vwap_extension_atr"]}
sl_atr = {params["sl_atr"]}
min_bars = {params["min_bars"]}
adx_period = {params["adx_period"]}
adx_max = {params["adx_max"]}  # ispod = range; iznad = trend → bez novog setupa/ulaza
trade_start = None
commission = {commission}  # po strani</pre>
  <div style="margin-top:8px;">Return {ret:+.2f}% · Sharpe {sharpe:.3f} · Trades {trades}</div>
</div>
"""
    html = plot_path.read_text(encoding="utf-8")
    marker = 'id="vwap-strategy-params"'
    if marker in html:
        start = html.index("<div " + marker)
        end = html.index("</div>", start) + len("</div>")
        html = html[:start] + banner.strip() + html[end:]
    else:
        html = html.replace("<body>", "<body>\n" + banner, 1)
    plot_path.write_text(html, encoding="utf-8")


def run_backtest(
    csv_path: Path | None = None,
    *,
    cash: float = 100_000,
    commission: float = 0.00045,
    plot_path: Path | None = None,
    **strategy_kw,
):
    path = Path(csv_path or DEFAULT_CSV)
    data = load_data(path)
    kw = default_params()
    kw.update(strategy_kw)
    bt = Backtest(
        data,
        VwapReversion,
        cash=cash,
        commission=commission,
        finalize_trades=True,
    )
    stats = bt.run(**kw, trade_start=None)
    if plot_path is not None:
        plot_path = Path(plot_path)
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plot_file = plot_path.resolve()
        bt.plot(
            results=stats,
            filename=str(plot_file),
            open_browser=False,
            plot_trades=True,
            plot_volume=False,
            superimpose=True,
            reverse_indicators=False,
        )
        prepend_plot_params_banner(
            plot_file,
            params=kw,
            csv_path=path,
            stats=stats,
            commission=commission,
        )
    return dict(csv_path=path, stats=stats, params=kw, backtest=bt)


def run_optimize_sl_atr(
    csv_path: Path | None = None,
    *,
    cash: float = 100_000,
    commission: float = 0.00045,
    min_trades: int = 10,
    **strategy_kw,
):
    """Grid search ``sl_atr`` u OPTIMIZE_SL_ATR; ostali parametri fiksni (ili iz strategy_kw)."""
    path = Path(csv_path or DEFAULT_CSV)
    data = load_data(path)
    fixed = default_params()
    fixed.update(strategy_kw)
    settings = dict(cash=cash, commission=commission, finalize_trades=True)
    bt = Backtest(data, VwapReversion, **settings)
    stats = bt.optimize(
        sl_atr=OPTIMIZE_SL_ATR,
        vwap_extension_atr=[fixed["vwap_extension_atr"]],
        min_bars=[fixed["min_bars"]],
        adx_period=[fixed["adx_period"]],
        adx_max=[fixed["adx_max"]],
        maximize=lambda s: s["Return [%]"] if s["# Trades"] >= min_trades else -1e9,
    )
    best_sl = stats._strategy.sl_atr
    rows = []
    for sl in OPTIMIZE_SL_ATR:
        s = Backtest(data, VwapReversion, **settings).run(
            **{**fixed, "sl_atr": sl},
            trade_start=None,
        )
        rows.append(
            dict(
                sl_atr=sl,
                return_pct=float(s["Return [%]"]),
                sharpe=float(s.get("Sharpe Ratio", 0) or 0),
                trades=int(s["# Trades"]),
            )
        )
    return dict(
        csv_path=path,
        best_sl_atr=best_sl,
        stats=stats,
        grid=rows,
    )


def run_optimize_vwap_extension_atr(
    csv_path: Path | None = None,
    *,
    cash: float = 100_000,
    commission: float = 0.00045,
    min_trades: int = 10,
    **strategy_kw,
):
    """Grid ``vwap_extension_atr``; fiksni ``sl_atr`` iz strategy_kw / --sl-atr."""
    path = Path(csv_path or DEFAULT_CSV)
    data = load_data(path)
    fixed = default_params()
    fixed.update(strategy_kw)
    settings = dict(cash=cash, commission=commission, finalize_trades=True)
    bt = Backtest(data, VwapReversion, **settings)
    stats = bt.optimize(
        vwap_extension_atr=OPTIMIZE_VWAP_EXTENSION_ATR,
        sl_atr=[fixed["sl_atr"]],
        min_bars=[fixed["min_bars"]],
        adx_period=[fixed["adx_period"]],
        adx_max=[fixed["adx_max"]],
        maximize=lambda s: s["Return [%]"] if s["# Trades"] >= min_trades else -1e9,
    )
    best_ext = stats._strategy.vwap_extension_atr
    rows = []
    for ext_atr in OPTIMIZE_VWAP_EXTENSION_ATR:
        s = Backtest(data, VwapReversion, **settings).run(
            **{**fixed, "vwap_extension_atr": ext_atr},
            trade_start=None,
        )
        rows.append(
            dict(
                vwap_extension_atr=ext_atr,
                return_pct=float(s["Return [%]"]),
                sharpe=float(s.get("Sharpe Ratio", 0) or 0),
                trades=int(s["# Trades"]),
            )
        )
    return dict(
        csv_path=path,
        best_vwap_extension_atr=best_ext,
        sl_atr_used=fixed["sl_atr"],
        stats=stats,
        grid=rows,
    )


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="VWAP mean reversion (5m, UTC dnevni anchor)")
    p.add_argument("csv", nargs="?", type=Path, default=DEFAULT_CSV)
    p.add_argument(
        "--vwap-extension-atr",
        type=float,
        default=VwapReversion.vwap_extension_atr,
        dest="vwap_extension_atr",
        help="koliko ATR-a low/high mora proći ispod/iznad VWAP-a prije setupa",
    )
    p.add_argument("--sl-atr", type=float, default=VwapReversion.sl_atr, dest="sl_atr")
    p.add_argument("--min-bars", type=int, default=VwapReversion.min_bars, dest="min_bars")
    p.add_argument("--adx-max", type=float, default=VwapReversion.adx_max, dest="adx_max")
    p.add_argument("--cash", type=float, default=100_000)
    p.add_argument("--commission", type=float, default=0.00045)
    p.add_argument(
        "--plot",
        nargs="?",
        const="auto",
        metavar="HTML",
        help="interaktivni Bokeh graf (backtesting.py) s trade markerima; zadani path u data/",
    )
    p.add_argument(
        "--optimize",
        action="store_true",
        help=f"grid sl_atr {OPTIMIZE_SL_ATR} (max Return [%], min 10 tradeova)",
    )
    p.add_argument(
        "--optimize-vwap-extension",
        action="store_true",
        dest="optimize_vwap_extension",
        help=(
            f"grid vwap_extension_atr {OPTIMIZE_VWAP_EXTENSION_ATR}; "
            "fiksni sl_atr iz --sl-atr"
        ),
    )
    args = p.parse_args()
    if args.optimize_vwap_extension:
        out = run_optimize_vwap_extension_atr(
            args.csv,
            cash=args.cash,
            commission=args.commission,
            adx_max=args.adx_max,
            sl_atr=args.sl_atr,
        )
        print(f"CSV: {out['csv_path']}  (sl_atr={out['sl_atr_used']})")
        print(f"Najbolji vwap_extension_atr: {out['best_vwap_extension_atr']}")
        print(f"  Return [%]: {out['stats']['Return [%]']:.2f}")
        print(f"  Sharpe: {out['stats'].get('Sharpe Ratio', 0):.3f}")
        print(f"  # Trades: {out['stats']['# Trades']}")
        print("Grid:")
        for r in out["grid"]:
            print(
                f"  vwap_extension_atr={r['vwap_extension_atr']:.1f}  "
                f"Return {r['return_pct']:+.2f}%  Sharpe {r['sharpe']:.3f}  "
                f"Trades {r['trades']}"
            )
        return
    if args.optimize:
        out = run_optimize_sl_atr(
            args.csv,
            cash=args.cash,
            commission=args.commission,
            adx_max=args.adx_max,
        )
        print(f"CSV: {out['csv_path']}")
        print(f"Najbolji sl_atr (optimize): {out['best_sl_atr']}")
        print(f"  Return [%]: {out['stats']['Return [%]']:.2f}")
        print(f"  Sharpe: {out['stats'].get('Sharpe Ratio', 0):.3f}")
        print(f"  # Trades: {out['stats']['# Trades']}")
        print("Grid:")
        for r in out["grid"]:
            print(
                f"  sl_atr={r['sl_atr']:.1f}  Return {r['return_pct']:+.2f}%  "
                f"Sharpe {r['sharpe']:.3f}  Trades {r['trades']}"
            )
        return

    plot_path = None
    if args.plot is not None:
        if args.plot == "auto":
            coin = args.csv.stem.split("_")[0] if args.csv else "NEAR"
            plot_path = _MR_DIR / "data" / f"vwap_plot_{coin}.html"
        else:
            plot_path = Path(args.plot)
    out = run_backtest(
        args.csv,
        cash=args.cash,
        commission=args.commission,
        plot_path=plot_path,
        vwap_extension_atr=args.vwap_extension_atr,
        sl_atr=args.sl_atr,
        min_bars=args.min_bars,
        adx_max=args.adx_max,
    )
    s = out["stats"]
    print(f"CSV: {out['csv_path']}")
    print(f"Return [%]: {s['Return [%]']:.2f}")
    print(f"Sharpe: {s.get('Sharpe Ratio', 0):.3f}")
    print(f"# Trades: {s['# Trades']}")
    if plot_path is not None:
        print(f"Graf → {plot_path.resolve()}")


if __name__ == "__main__":
    main()