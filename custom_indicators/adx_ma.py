import numpy as np
from collections import namedtuple
from typing import Union

from jesse.helpers import slice_candles
from jesse.indicators import adx, ema, sma, wma

'''
ADX + Moving Average of ADX

Returns:
- adx: current ADX value
- ma: moving average of ADX
- trend_ok: True when adx > ma
'''

ADX_MA = namedtuple("ADX_MA", ["adx", "ma", "trend_ok"])


def adx_ma(
    candles: np.ndarray,
    adx_period: int = 14,
    ma_period: int = 75,
    ma_type: str = "sma",
    sequential: bool = False
) -> Union[ADX_MA, ADX_MA]:

    candles = slice_candles(candles, sequential)

    adx_values = adx(candles, period=adx_period, sequential=True)

    ma_type = ma_type.lower()
    if ma_type == "ema":
        ma_values = ema(adx_values, period=ma_period, sequential=True)
    elif ma_type == "wma":
        ma_values = wma(adx_values, period=ma_period, sequential=True)
    else:
        ma_values = sma(adx_values, period=ma_period, sequential=True)

    trend_ok = adx_values > ma_values

    if sequential:
        return ADX_MA(
            adx=adx_values,
            ma=ma_values,
            trend_ok=trend_ok
        )

    return ADX_MA(
        adx=adx_values[-1],
        ma=ma_values[-1],
        trend_ok=bool(trend_ok[-1])
    )