import numpy as np
from collections import namedtuple
from typing import Union

from jesse.helpers import slice_candles

'''
Range Filter DonovanWall
'''
RangeFilter = namedtuple("RangeFilter", ["hi_band", "lo_band", "filt", "trend"])


def _cond_ema(x: np.ndarray, cond: np.ndarray, n: int) -> np.ndarray:
    result = np.full(len(x), np.nan, dtype=float)
    alpha = 2 / (n + 1)

    ema_val = np.nan
    last_sample = np.nan

    for i in range(len(x)):
        if cond[i]:
            last_sample = x[i]
            if np.isnan(ema_val):
                ema_val = last_sample
            else:
                ema_val = (last_sample - ema_val) * alpha + ema_val

        result[i] = ema_val

    return result


def _cond_sma(x: np.ndarray, cond: np.ndarray, n: int) -> np.ndarray:
    result = np.full(len(x), np.nan, dtype=float)
    samples = []

    for i in range(len(x)):
        if cond[i]:
            samples.append(x[i])
            if len(samples) > n:
                samples.pop(0)

        if len(samples) > 0:
            result[i] = float(np.mean(samples))

    return result


def _stdev(x: np.ndarray, n: int) -> np.ndarray:
    sma_x2 = _cond_sma(np.power(x, 2), np.ones(len(x), dtype=bool), n)
    sma_x = _cond_sma(x, np.ones(len(x), dtype=bool), n)
    return np.sqrt(np.maximum(sma_x2 - np.power(sma_x, 2), 0))


def _true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    tr = np.full(len(close), np.nan, dtype=float)
    tr[0] = high[0] - low[0]

    for i in range(1, len(close)):
        tr[i] = max(
            high[i] - low[i],
            abs(high[i] - close[i - 1]),
            abs(low[i] - close[i - 1])
        )

    return tr


def _rng_size(mid: np.ndarray, high: np.ndarray, low: np.ndarray, close: np.ndarray,
              scale: str, qty: float, n: int) -> np.ndarray:
    tr = _true_range(high, low, close)
    atr = _cond_ema(tr, np.ones(len(close), dtype=bool), n)
    ac = _cond_ema(np.abs(mid - np.roll(mid, 1)), np.ones(len(close), dtype=bool), n)
    ac[0] = np.nan
    sd = _stdev(mid, n)

    if scale == "Pips":
        return np.full(len(close), qty * 0.0001, dtype=float)
    elif scale == "Points":
        return np.full(len(close), qty, dtype=float)
    elif scale == "% of Price":
        return close * qty / 100.0
    elif scale == "ATR":
        return qty * atr
    elif scale == "Average Change":
        return qty * ac
    elif scale == "Standard Deviation":
        return qty * sd
    elif scale == "Ticks":
        return np.full(len(close), qty, dtype=float)
    else:  # Absolute
        return np.full(len(close), qty, dtype=float)


def rf(
    candles: np.ndarray,
    filter_type: str = "Type 1",
    movement_source: str = "Close",
    range_qty: float = 2.618,
    range_scale: str = "Average Change",
    range_period: int = 14,
    smooth_range: bool = True,
    smoothing_period: int = 27,
    average_filter_changes: bool = False,
    average_samples: int = 2,
    sequential: bool = False
) -> Union[RangeFilter, RangeFilter]:
    """
    Jesse vertaling van DonovanWall Range Filter.
    Belangrijkste output:
    - filt
    - trend (1 bullish, -1 bearish)
    """

    candles = slice_candles(candles, sequential)

    close = candles[:, 2].astype(float)
    high = candles[:, 3].astype(float)
    low = candles[:, 4].astype(float)

    if movement_source == "Wicks":
        h_val = high
        l_val = low
    else:
        h_val = close
        l_val = close

    mid = (h_val + l_val) / 2.0

    rng_raw = _rng_size(mid, high, low, close, range_scale, range_qty, range_period)
    rng_smooth = _cond_ema(rng_raw, np.ones(len(close), dtype=bool), smoothing_period)
    r = rng_smooth if smooth_range else rng_raw

    rfilt1 = np.full(len(close), np.nan, dtype=float)
    hi_band1 = np.full(len(close), np.nan, dtype=float)
    lo_band1 = np.full(len(close), np.nan, dtype=float)

    if len(close) > 0:
        rfilt1[0] = (h_val[0] + l_val[0]) / 2.0

    for i in range(1, len(close)):
        prev = rfilt1[i - 1]
        curr = prev

        if np.isnan(prev) or np.isnan(r[i]):
            rfilt1[i] = prev
            continue

        if filter_type == "Type 1":
            if h_val[i] - r[i] > prev:
                curr = h_val[i] - r[i]
            if l_val[i] + r[i] < prev:
                curr = l_val[i] + r[i]

        elif filter_type == "Type 2":
            if r[i] != 0:
                if h_val[i] >= prev + r[i]:
                    curr = prev + np.floor(abs(h_val[i] - prev) / r[i]) * r[i]
                if l_val[i] <= prev - r[i]:
                    curr = prev - np.floor(abs(l_val[i] - prev) / r[i]) * r[i]

        rfilt1[i] = curr
        hi_band1[i] = curr + r[i]
        lo_band1[i] = curr - r[i]

    change_cond = np.full(len(close), False, dtype=bool)
    change_cond[1:] = rfilt1[1:] != rfilt1[:-1]

    rfilt2 = _cond_ema(rfilt1, change_cond, average_samples)
    hi_band2 = _cond_ema(hi_band1, change_cond, average_samples)
    lo_band2 = _cond_ema(lo_band1, change_cond, average_samples)

    filt = rfilt2 if average_filter_changes else rfilt1
    hi_band = hi_band2 if average_filter_changes else hi_band1
    lo_band = lo_band2 if average_filter_changes else lo_band1

    trend = np.full(len(close), 0, dtype=int)
    current_dir = 0

    for i in range(1, len(close)):
        if np.isnan(filt[i]) or np.isnan(filt[i - 1]):
            trend[i] = current_dir
            continue

        if filt[i] > filt[i - 1]:
            current_dir = 1
        elif filt[i] < filt[i - 1]:
            current_dir = -1

        trend[i] = current_dir

    if sequential:
        return RangeFilter(
            hi_band=hi_band,
            lo_band=lo_band,
            filt=filt,
            trend=trend
        )

    return RangeFilter(
        hi_band=hi_band[-1],
        lo_band=lo_band[-1],
        filt=filt[-1],
        trend=int(trend[-1])
    )