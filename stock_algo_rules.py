"""Rules of the stock option algo. The same code makes the 5-year backtest (research/stock_algo_bt.py) and the live paper trades (stock_algo.py).

1 Stocks      The 5 stocks of each sector that move with their sector index most often (docs/stock_algo_stocks.json).
2 CPR match   At 09:30 the sector index AND the stock are above their monthly, weekly and daily CPR (buy CE) or below all three (buy PE).
              Only matched stocks can trade that day, and only on that side.
3 Entry       5-minute candles, first signal of the day for each stock, 09:35 to 14:30 (written for CE, PE is the mirror image):
              close above VWAP, EMA 9 above EMA 21 above VWAP, both EMAs rising and at least 0.05% apart, higher high and higher low than the candles before,
              yesterday's close above its 20-day average, price pulled back to EMA 9 within the last 3 candles after trading clear of it,
              and a strong green candle (body at least half of the candle) closing above EMA 9. Entry when that candle closes.
4 Exit        Measured on the stock: stop just beyond VWAP of the signal candle, target 3 times that distance, otherwise out at 15:15.
Arrays are [day, candle] with 75 five-minute candles a day, 0 = 09:15."""
import numpy as np
import pandas as pd

N, MATCH, FIRST, LAST, OUT = 75, 2, 3, 62, 71        # candle numbers: 09:25-09:30, first and last signal candle, the candle that ends at 15:15
RR, GAP, BUF = 3, .0005, .0002


def grid(d):
    """5-minute candles (t = naive IST start time, o h l c v) -> dict of [day, candle] arrays. Days with fewer than 60 candles are dropped, except the last day."""
    m = d.t.dt.hour * 60 + d.t.dt.minute - 555
    d = d[(m >= 0) & (m < 375)]
    day, b = d.t.dt.normalize(), (m[(m >= 0) & (m < 375)] // 5).to_numpy()
    u = pd.DatetimeIndex(sorted(day.unique()))
    i, g = u.get_indexer(day), {}
    for c in "ohlcv":
        a = np.full((len(u), N), np.nan)
        a[i, b] = d[c].to_numpy(float)
        g[c] = a
    keep = (~np.isnan(g["c"])).sum(1) >= 60
    keep[-1] = True
    g = {k: v[keep] for k, v in g.items()}
    g["day"] = u[keep]
    return g


def daily(g):
    return pd.DataFrame(dict(o=pd.DataFrame(g["o"]).bfill(axis=1).iloc[:, 0].to_numpy(), h=np.nanmax(g["h"], 1), l=np.nanmin(g["l"], 1), c=pd.DataFrame(g["c"]).ffill(axis=1).iloc[:, -1].to_numpy()), index=g["day"])


def cpr(x):
    """daily rows -> for every day the (top, bottom) of the monthly, weekly and daily CPR in force that day, made from the finished month, week and day before"""
    out = pd.DataFrame(index=x.index)
    for n, k in (("m", x.index.to_period("M")), ("w", x.index.to_period("W-SUN")), ("d", x.index)):
        g = x.groupby(k).agg(h=("h", "max"), l=("l", "min"), c=("c", "last"))
        p, b = (g.h + g.l + g.c) / 3, (g.h + g.l) / 2
        t = 2 * p - b
        out[n + "t"], out[n + "b"] = np.maximum(b, t).shift().reindex(k).to_numpy(), np.minimum(b, t).shift().reindex(k).to_numpy()
    return out


def side(price, r):
    """1 above all three CPRs, -1 below all three, otherwise 0. r = one row of cpr()"""
    top, bot = (np.max(r[["mt", "wt", "dt"]].to_numpy(float), axis=-1), np.min(r[["mb", "wb", "db"]].to_numpy(float), axis=-1))
    return np.where(np.isnan(top) | np.isnan(price), 0, np.where(price > top, 1, np.where(price < bot, -1, 0)))


def match(gs, gi):
    """side of every day of the stock on which stock and sector index match at 09:30"""
    a = pd.Series(side(gs["c"][:, MATCH], cpr(daily(gs))), gs["day"])
    b = pd.Series(side(gi["c"][:, MATCH], cpr(daily(gi))), gi["day"]).reindex(a.index).fillna(0)
    return np.where(a == b, a, 0).astype(int)


def lines(g, z):
    """prices turned over for PE (z = -1), so that every rule below reads as for CE"""
    c = pd.DataFrame(g["c"]).ffill(axis=1).to_numpy()
    f = lambda k: np.where(np.isnan(g[k]), c, g[k])
    o, h, l, v = f("o"), f("h"), f("l"), np.nan_to_num(g["v"])
    vw = np.cumsum((h + l + c) / 3 * v, 1) / np.maximum(np.cumsum(v, 1), 1)
    s = pd.Series(c.ravel())
    e = [s.ewm(span=n, adjust=False).mean().to_numpy().reshape(c.shape) * z for n in (9, 21)]
    dc = daily(g).c * z
    trend = (dc > dc.rolling(20, min_periods=15).mean()).shift(1, fill_value=False).to_numpy()
    return dict(o=o * z, h=(h if z > 0 else -l), l=(l if z > 0 else -h), c=c * z, vw=vw * z, e9=e[0], e21=e[1], trend=trend)


def is_signal(x, d, b):
    o, h, l, c, vw, e9, e21 = (x[k][d] for k in ("o", "h", "l", "c", "vw", "e9", "e21"))
    px, rng = abs(c[b]), h[b] - l[b]
    if not (x["trend"][d] and c[b] > vw[b] and e9[b] > e21[b] > vw[b] and e9[b] - e21[b] > GAP * px):
        return False
    if not (e21[b] > e21[b - 3] and e9[b] > e9[b - 1] and c[b] > e9[b] and rng > 0 and c[b] - o[b] >= .5 * rng):
        return False
    q = min(10, (b + 1) // 2)
    if not (h[b - q + 1:b + 1].max() > h[b - 2 * q + 1:b - q + 1].max() and l[b - q + 1:b + 1].min() > l[b - 2 * q + 1:b - q + 1].min()):
        return False
    a = max(0, b - 8)
    return bool((l[b - 2:b + 1] <= e9[b - 2:b + 1]).any() and (l[a:b - 1] > e9[a:b - 1]).any())


def levels(x, d, b, entry, z):
    """(stop, target) as real prices, or None when the stop is on the wrong side. entry = real price"""
    stop = x["vw"][d, b] - BUF * abs(entry)
    r = entry * z - stop
    return (stop * z, (entry * z + RR * r) * z) if r > 0 else None
