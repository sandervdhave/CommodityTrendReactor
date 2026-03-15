import numpy as np
from collections import namedtuple

'''
Trend Direction Force Index
'''
TDFI = namedtuple("TDFI", ["signal", "mma", "smma"])


def _ema(source: np.ndarray, length: int) -> np.ndarray:
    result = np.full_like(source, np.nan, dtype=float)
    if len(source) == 0:
        return result

    alpha = 2 / (length + 1)
    result[0] = source[0]

    for i in range(1, len(source)):
        result[i] = alpha * source[i] + (1 - alpha) * result[i - 1]

    return result


def _wma(source: np.ndarray, length: int) -> np.ndarray:
    result = np.full_like(source, np.nan, dtype=float)
    if length <= 0:
        return result

    weights = np.arange(1, length + 1)
    weight_sum = np.sum(weights)

    for i in range(length - 1, len(source)):
        window = source[i - length + 1:i + 1]
        result[i] = np.dot(window, weights) / weight_sum

    return result


def _sma(source: np.ndarray, length: int) -> np.ndarray:
    result = np.full_like(source, np.nan, dtype=float)
    for i in range(length - 1, len(source)):
        result[i] = np.mean(source[i - length + 1:i + 1])
    return result


def _swma(source: np.ndarray) -> np.ndarray:
    """
    Pine swma gebruikt vaste gewichten [1, 2, 2, 1] / 6
    """
    result = np.full_like(source, np.nan, dtype=float)
    weights = np.array([1, 2, 2, 1], dtype=float)
    weight_sum = np.sum(weights)

    for i in range(3, len(source)):
        window = source[i - 3:i + 1]
        result[i] = np.dot(window, weights) / weight_sum

    return result


def _vwma(source: np.ndarray, volume: np.ndarray, length: int) -> np.ndarray:
    result = np.full_like(source, np.nan, dtype=float)
    for i in range(length - 1, len(source)):
        s = source[i - length + 1:i + 1]
        v = volume[i - length + 1:i + 1]
        vsum = np.sum(v)
        if vsum == 0:
            result[i] = np.nan
        else:
            result[i] = np.sum(s * v) / vsum
    return result


def _tema(source: np.ndarray, length: int) -> np.ndarray:
    ema1 = _ema(source, length)
    ema2 = _ema(ema1, length)
    ema3 = _ema(ema2, length)
    return (3 * ema1) - (3 * ema2) + ema3


def _hull(source: np.ndarray, length: int) -> np.ndarray:
    half = max(int(length / 2), 1)
    sqrt_len = max(int(round(np.sqrt(length))), 1)

    wma_half = _wma(source, half)
    wma_full = _wma(source, length)
    hull_src = (2 * wma_half) - wma_full
    return _wma(hull_src, sqrt_len)


def _ma(mode: str, source: np.ndarray, length: int, volume: np.ndarray = None) -> np.ndarray:
    mode = mode.lower()

    if mode == "ema":
        return _ema(source, length)
    elif mode == "wma":
        return _wma(source, length)
    elif mode == "swma":
        return _swma(source)
    elif mode == "vwma":
        if volume is None:
            raise ValueError("volume is required for vwma")
        return _vwma(source, volume, length)
    elif mode == "hull":
        return _hull(source, length)
    elif mode == "tema":
        return _tema(source, length)
    else:
        return _sma(source, length)


def tdfi(
    candles: np.ndarray,
    lookback: int = 13,
    mma_length: int = 13,
    mma_mode: str = "ema",
    smma_length: int = 13,
    smma_mode: str = "ema",
    n_length: int = 3,
    sequential: bool = False
) -> TDFI:
    """
    Jesse/Python versie van:
    Trend Direction Force Index v2 - TDFI [wm]
    """

    close = candles[:, 2].astype(float)
    volume = candles[:, 5].astype(float)

    price = close * 1000.0

    mma = _ma(mma_mode, price, mma_length, volume)
    smma = _ma(smma_mode, mma, smma_length, volume)

    impetmma = np.full_like(close, np.nan, dtype=float)
    impetsmma = np.full_like(close, np.nan, dtype=float)

    impetmma[1:] = mma[1:] - mma[:-1]
    impetsmma[1:] = smma[1:] - smma[:-1]

    divma = np.abs(mma - smma)
    averimpet = (impetmma + impetsmma) / 2.0

    tdf = divma * np.power(averimpet, n_length)

    norm_len = lookback * n_length
    signal = np.full_like(close, np.nan, dtype=float)

    for i in range(norm_len - 1, len(close)):
        window = np.abs(tdf[i - norm_len + 1:i + 1])
        highest_abs = np.nanmax(window)

        if highest_abs == 0 or np.isnan(highest_abs):
            signal[i] = 0
        else:
            signal[i] = tdf[i] / highest_abs

    if sequential:
        return TDFI(signal=signal, mma=mma, smma=smma)

    return TDFI(signal=signal[-1], mma=mma[-1], smma=smma[-1])