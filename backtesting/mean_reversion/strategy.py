"""Mean reversion: baza 5m, HTF filter RSI/ADX na 1h (resample), BB/ATR na 5m."""
from __future__ import annotations

import pandas as pd
import talib
from backtesting import Strategy

from resampling import RULE_1H, resample_apply_htf, resample_apply_htf_ohlc


def bbands(close, period, stds):
    upper, _, lower = talib.BBANDS(close, timeperiod=period, nbdevup=stds, nbdevdn=stds)
    return upper, lower


def adx_df(df: pd.DataFrame):
    return talib.ADX(df.High, df.Low, df.Close, timeperiod=14)


class MeanReversion(Strategy):
    # --- početni parametri; optimize: run.py --optimize ---
    bb_period = 20
    bb_stds = 2.0
    htf_rule = RULE_1H        # upsample baze (5m) → 1h za RSI/ADX trend
    htf_rsi_threshold = 55    # 1h RSI: long ako > prag, short ako < 100−prag
    htf_adx_threshold = 25    # minimalni 1h ADX (viši TF)
    adx_threshold = 20        # minimalni ADX na baznom TF-u (5m)
    atr_mult = 4.5
    trade_start = None

    def init(self):
        high, low, close = self.data.High, self.data.Low, self.data.Close
        rule = self.htf_rule

        # Bollinger, ADX, ATR na baznom TF-u (5m)
        self.upper, self.lower = self.I(bbands, close, self.bb_period, self.bb_stds)
        self.adx = self.I(talib.ADX, high, low, close, 14)
        self.atr = self.I(talib.ATR, high, low, close, 14)

        # RSI i ADX na 1h svijećama (iz 5m), forward-fill na 5m
        self.rsi_htf = resample_apply_htf(rule, talib.RSI, self.data.Close.s, 14)
        self.adx_htf = resample_apply_htf_ohlc(
            rule,
            adx_df,
            self.data.df[["High", "Low", "Close"]],
        )

    def next(self):
        if self.trade_start is not None and self.data.index[-1] < self.trade_start:
            return

        close = self.data.Close[-1]

        if self.position:
            if self.position.is_long and close > self.upper[-1]:
                self.position.close()
            elif self.position.is_short and close < self.lower[-1]:
                self.position.close()
            return

        trending = (
            self.adx[-1] > self.adx_threshold
            and self.adx_htf[-1] > self.htf_adx_threshold
        )
        if not trending:
            return

        if self.rsi_htf[-1] > self.htf_rsi_threshold and close < self.lower[-1]:
            sl = self.data.Low[-1] - self.atr_mult * self.atr[-1]
            if sl > 0:
                self.buy(sl=sl)

        elif self.rsi_htf[-1] < 100 - self.htf_rsi_threshold and close > self.upper[-1]:
            self.sell(sl=self.data.High[-1] + self.atr_mult * self.atr[-1])