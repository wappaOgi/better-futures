"""Long ulaz na 0→1 signalu; držanje max_hold_bars ili izlaz kad pozicija signala padne na 0."""
import importlib.util
from pathlib import Path

from backtesting import Strategy

_SIG = None


def _signal_engine():
    global _SIG
    if _SIG is not None:
        return _SIG
    path = Path(__file__).resolve().parent.parent / "indicators" / "signal_engine.py"
    spec = importlib.util.spec_from_file_location("signal_engine", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _SIG = mod
    return mod


class IndicatorSignalStrategy(Strategy):
    label = "Indicator signal"
    family = ""
    strategy_name = ""
    max_hold_bars = 5
    min_bars = 120
    trade_on_close = True

    chart_profile = "indicator"
    indicator_family = ""
    indicator_strategy = ""

    def init(self):
        df = self.data.df
        pos = _signal_engine().position_series(df, self.family, self.strategy_name)
        self._pos = pos.to_numpy(dtype=float)
        self._entry_bar = -1
        self.indicator_family = self.family
        self.indicator_strategy = self.strategy_name

    def next(self):
        i = len(self.data) - 1
        if i < 2:
            return

        prev_on = self._pos[i - 1] >= 1.0
        now_on = self._pos[i] >= 1.0
        new_entry = now_on and not prev_on

        if self.position:
            held = i - self._entry_bar if self._entry_bar >= 0 else 0
            if held >= self.max_hold_bars or (not now_on and prev_on):
                self.position.close()
                self._entry_bar = -1
            return

        if new_entry:
            self.buy()
            self._entry_bar = i


Strategy = IndicatorSignalStrategy