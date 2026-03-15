import numpy as np
from collections import namedtuple
from typing import Union

from jesse.helpers import slice_candles
from jesse.indicators import cci

'''
Commodity Trend Reactor [BigBeluga] - vereenvoudigde Jesse versie

Pine:
- crossover(cci, upper)   => trend bullish
- crossunder(cci, lower)  => trend bearish
- bullish trail line      => lowest(low, trail_len)
- bearish trail line      => highest(high, trail_len)
'''

CTR = namedtuple("CTR", ["trend", "trail_line", "trend_seq", "trail_seq"])


def ctr(
    candles: np.ndarray,
    cci_period: int = 25,
    upper_threshold: float = 50,
    lower_threshold: float = -50,
    trail_len: int = 20,
    sequential: bool = False
) -> Union[CTR, CTR]:

    candles = slice_candles(candles, sequential)

    cci_seq = cci(candles, period=cci_period, sequential=True)

    n = len(candles)
    trend_arr = np.zeros(n, dtype=int)
    trail_arr = np.full(n, np.nan, dtype=float)

    current_trend = 0

    for i in range(1, n):
        prev_cci = cci_seq[i - 1]
        curr_cci = cci_seq[i]

        if np.isnan(prev_cci) or np.isnan(curr_cci):
            trend_arr[i] = current_trend
            continue

        crossed_above_upper = prev_cci <= upper_threshold and curr_cci > upper_threshold
        crossed_below_lower = prev_cci >= lower_threshold and curr_cci < lower_threshold

        if crossed_above_upper:
            current_trend = 1
        elif crossed_below_lower:
            current_trend = -1

        trend_arr[i] = current_trend

        if i >= trail_len - 1:
            lows = candles[i - trail_len + 1:i + 1, 4]
            highs = candles[i - trail_len + 1:i + 1, 3]

            if current_trend == 1:
                trail_arr[i] = np.min(lows)
            elif current_trend == -1:
                trail_arr[i] = np.max(highs)

    if sequential:
        return CTR(
            trend=trend_arr,
            trail_line=trail_arr,
            trend_seq=trend_arr,
            trail_seq=trail_arr
        )

    return CTR(
        trend=int(trend_arr[-1]),
        trail_line=trail_arr[-1],
        trend_seq=trend_arr,
        trail_seq=trail_arr
    )