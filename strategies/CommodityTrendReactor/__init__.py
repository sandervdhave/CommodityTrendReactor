from jesse.strategies import Strategy
import jesse.indicators as ta
from jesse import utils
import custom_indicators as cta
import numpy as np

'''
Author: DaviddTech
https://www.youtube.com/watch?v=kSfSp0hZwto
'''

class CommodityTrendReactor(Strategy):

    @property
    def ctr(self):
        return cta.ctr(self.candles)

    @property
    def ctr_bullish(self):
        ctr = self.ctr
        return (
            ctr.trend == 1 and
            not np.isnan(ctr.trail_line) and
            self.price > ctr.trail_line
        )

    @property
    def ctr_bearish(self):
        ctr = self.ctr
        return (
            ctr.trend == -1 and
            not np.isnan(ctr.trail_line) and
            self.price < ctr.trail_line
        )

    @property
    def tdfi(self):
        return cta.tdfi(self.candles)

    @property
    def tdfi_signal(self):
        return self.tdfi.signal

    @property
    def rf(self):
        return cta.rf(self.candles)

    @property
    def adx_ma(self):
        return cta.adx_ma(self.candles)

    @property
    def adx_signal(self):
        return self.adx_ma.adx

    @property
    def adx_signal_ma(self):
        return self.adx_ma.ma

    def should_long(self):

        return (
            # not self.position
            self.ctr_bullish
            and self.rf.trend == 1
            and self.tdfi_signal > 0.05
            and self.adx_ma.trend_ok
        )
    
    def should_short(self):

        return (
            # not self.position
            self.ctr_bearish
            and self.rf.trend == -1
            and self.tdfi_signal < -0.05
            and self.adx_ma.trend_ok
        )

    def should_cancel_entry(self) -> bool:
        return False

    def go_long(self):
        entry = self.price
        stop = self.price - ta.atr(self.candles) * 2
        qty = utils.risk_to_qty(
            self.available_margin,
            5,
            entry,
            stop,
            fee_rate=self.fee_rate
        )
        self.buy = qty, entry

    def go_short(self):
        entry = self.price
        stop = self.price + ta.atr(self.candles) * 2
        qty = utils.risk_to_qty(
            self.available_margin,
            5,
            entry,
            stop,
            fee_rate=self.fee_rate
        )
        self.sell = qty, entry

    def on_open_position(self, order) -> None:
        # Set stop loss and take profit when a position is opened
        if self.is_long:
            self.stop_loss = self.position.qty, self.price - ta.atr(self.candles) * 2
            self.take_profit = self.position.qty, self.price + ta.atr(self.candles) * 2
        if self.is_short:
            self.stop_loss = self.position.qty, self.price + ta.atr(self.candles) * 2
            self.take_profit = self.position.qty, self.price - ta.atr(self.candles) * 2

    def after(self):
        ctr = self.ctr
        rf = self.rf
        tdfi_signal = self.tdfi_signal
        adx_ma_data = self.adx_ma

        if not np.isnan(ctr.trail_line):
            ctr_color = "green" if ctr.trend == 1 else "orange"
            self.add_line_to_candle_chart("CTR", ctr.trail_line, color=ctr_color)

        if not np.isnan(rf.filt):
            rf_color = "green" if rf.trend == 1 else "pink" if rf.trend == -1 else "gray"
            self.add_line_to_candle_chart("RF", rf.filt, color=rf_color)

        if not np.isnan(tdfi_signal):
            tdfi_color = "green" if tdfi_signal > 0.05 else "red" if tdfi_signal < -0.05 else "gray"
            self.add_extra_line_chart("TDFI", "TDFI", tdfi_signal, color=tdfi_color)
            self.add_horizontal_line_to_extra_chart("TDFI", "High Filter", 0.05, color="green")
            self.add_horizontal_line_to_extra_chart("TDFI", "Low Filter", -0.05, color="red")

        if not np.isnan(adx_ma_data.adx) and not np.isnan(adx_ma_data.ma):
            self.add_extra_line_chart("ADX+MA", "ADX", adx_ma_data.adx, color="red")
            self.add_extra_line_chart("ADX+MA", "ADX_MA", adx_ma_data.ma, color="yellow")