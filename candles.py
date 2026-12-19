"""Candlestick patterns with exact rules (textbook definitions: Nison, Morris, Bulkowski). The SAME code makes the live list (trend_live.py) and the 5-year test.
A pattern counts only when its LAST candle has closed; the entry is the next 5-minute candle (daily patterns: the next morning's open).
detect(o, h, l, c, v) -> {name: bool array}, True on the last candle of the pattern. Pure numpy, uses past candles only."""
from __future__ import annotations
import numpy as np, pandas as pd

# name: (text side: +1 bullish / -1 bearish, candles, trend needed before it: -1 down, +1 up, 0 any, rule in plain words)
P = {
 "Bullish engulfing": (1, 2, -1, "After a fall: a green body covers the whole red body before it."), "Bearish engulfing": (-1, 2, 1, "After a rise: a red body covers the whole green body before it."),
 "Hammer": (1, 1, -1, "After a fall: small body at the top, lower wick at least 2x the body, almost no upper wick."), "Hanging man": (-1, 1, 1, "After a rise: the same shape as a hammer."),
 "Inverted hammer": (1, 1, -1, "After a fall: small body at the bottom, upper wick at least 2x the body."), "Shooting star": (-1, 1, 1, "After a rise: small body at the bottom, upper wick at least 2x the body."),
 "Morning star": (1, 3, -1, "After a fall: long red, small candle, then green closing above the middle of the first."), "Evening star": (-1, 3, 1, "After a rise: long green, small candle, then red closing below the middle of the first."),
 "Three white soldiers": (1, 3, -1, "After a fall: three long green candles, each closing higher near its high."), "Three black crows": (-1, 3, 1, "After a rise: three long red candles, each closing lower near its low."),
 "Three line strike (green)": (1, 4, 0, "Three rising green candles, then one red that closes below the first open."), "Three line strike (red)": (-1, 4, 0, "Three falling red candles, then one green that closes above the first open."),
 "Piercing line": (1, 2, -1, "After a fall: green opens below the red close and closes above the middle of the red body."), "Dark cloud cover": (-1, 2, 1, "After a rise: red opens above the green close and closes below the middle of the green body."),
 "Bullish harami": (1, 2, -1, "After a fall: a small green body inside a long red body."), "Bearish harami": (-1, 2, 1, "After a rise: a small red body inside a long green body."),
 "Three inside up": (1, 3, -1, "Bullish harami, then a green close above the first candle's open."), "Three inside down": (-1, 3, 1, "Bearish harami, then a red close below the first candle's open."),
 "Three outside up": (1, 3, -1, "Bullish engulfing, then a higher green close."), "Three outside down": (-1, 3, 1, "Bearish engulfing, then a lower red close."),
 "Bullish marubozu": (1, 1, 0, "A long green candle with almost no wicks."), "Bearish marubozu": (-1, 1, 0, "A long red candle with almost no wicks."),
 "Tweezer bottom": (1, 2, -1, "After a fall: red then green with almost the same low."), "Tweezer top": (-1, 2, 1, "After a rise: green then red with almost the same high."),
 "Dragonfly doji": (1, 1, -1, "After a fall: open and close equal at the top, long lower wick."), "Gravestone doji": (-1, 1, 1, "After a rise: open and close equal at the bottom, long upper wick."),
 "Upside Tasuki gap": (1, 3, 1, "In a rise: green, gap up green, then red that does not close the gap."), "Downside Tasuki gap": (-1, 3, -1, "In a fall: red, gap down red, then green that does not close the gap."),
 "Bullish kicker": (1, 2, 0, "A long red candle, then a long green one that opens above the red open."), "Bearish kicker": (-1, 2, 0, "A long green candle, then a long red one that opens below the green open."),
 "Abandoned baby (bull)": (1, 3, -1, "After a fall: long red, a doji gapped below, then green gapped above the doji."), "Abandoned baby (bear)": (-1, 3, 1, "After a rise: long green, a doji gapped above, then red gapped below the doji."),
 "Matching low": (1, 2, -1, "After a fall: two red candles closing at the same price."), "Matching high": (-1, 2, 1, "After a rise: two green candles closing at the same price."),
 "Two black gapping": (-1, 2, -1, "In a fall: gap down, then two red candles with lower highs."), "Two green gapping": (1, 2, 1, "In a rise: gap up, then two green candles with higher lows."),
 "Rising three methods": (1, 5, 1, "In a rise: long green, three small candles inside it, then a green close above the first."), "Falling three methods": (-1, 5, -1, "In a fall: long red, three small candles inside it, then a red close below the first."),
}
TF = {"5m": 5, "15m": 15, "60m": 60, "1d": 1440}


def detect(o, h, l, c, v):
    n = len(c); s = lambda x, k: np.concatenate([np.full(k, np.nan), x[:-k]]) if k else x
    with np.errstate(all="ignore"):
        body, rng = np.abs(c - o), np.maximum(h - l, 1e-9); g, r = c > o, c < o; ab = pd.Series(body).rolling(10).mean().shift(1).to_numpy(); ar = pd.Series(h - l).rolling(10).mean().shift(1).to_numpy()
        long_, small, doji = body >= 1.2 * ab, body <= .5 * ab, body <= .1 * rng; top, bot = np.maximum(o, c), np.minimum(o, c); uw, lw = h - top, bot - l
        e = pd.Series(c).ewm(span=10, adjust=False).mean().to_numpy(); up, dn = (c > e) & (e > s(e, 3)), (c < e) & (e < s(e, 3)); up[:14] = dn[:14] = False
        S = lambda x, k: np.concatenate([np.zeros(k, bool), x[:-k]]) if k else x                              # bool shifted k candles back
        tr = lambda k, d: S(up if d > 0 else dn, k)                                                            # trend just before a pattern of k candles
        near = lambda a, b: np.abs(a - b) <= .05 * ar; R = {}
        for d, G_, R_, nm in ((1, g, r, 0), (-1, r, g, 1)):                                                    # d = +1 writes the bullish member of each pair, -1 its mirror
            N = lambda a, b: a if d > 0 else b; gt = lambda a, b: (a - b) * d > 0; far, near_ = (l, h) if d > 0 else (h, l); ow, nw = (lw, uw) if d > 0 else (uw, lw)      # ow: wick on the side the pattern rejects
            T = lambda k: tr(k, -d); o1, c1, o2, c2 = s(o, 1), s(c, 1), s(o, 2), s(c, 2)
            eng = S(R_, 1) & G_ & ~gt(o, c1) & gt(c, o1) & (body > s(body, 1)); R[N("Bullish engulfing", "Bearish engulfing")] = eng & T(2)
            ham = (lw >= 2 * body) & (uw <= .1 * rng) & (body >= .03 * rng) & (rng >= .8 * ar); inv = (uw >= 2 * body) & (lw <= .1 * rng) & (body >= .03 * rng) & (rng >= .8 * ar)
            R[N("Hammer", "Hanging man")] = ham & T(1); R[N("Inverted hammer", "Shooting star")] = inv & T(1)
            R[N("Morning star", "Evening star")] = S(R_ & long_, 2) & S(small, 1) & G_ & (body >= .6 * ab) & gt(c, (o2 + c2) / 2) & gt(c2, N(s(top, 1), s(bot, 1)) - d * .3 * ar) & T(3)
            sol = G_ & (body >= .8 * ab) & (nw <= .25 * rng); R[N("Three white soldiers", "Three black crows")] = sol & S(sol, 1) & S(sol, 2) & gt(c, c1) & gt(c1, c2) & gt(o, o1) & gt(c1 + d * .1 * ar, o) & gt(o1, o2) & T(3)
            R[N("Three line strike (green)", "Three line strike (red)")] = S(G_, 1) & S(G_, 2) & S(G_, 3) & gt(c1, c2) & gt(c2, s(c, 3)) & R_ & gt(o, c2) & gt(s(o, 3), c)
            R[N("Piercing line", "Dark cloud cover")] = S(R_ & long_, 1) & G_ & gt(c1, o) & gt(c, (o1 + c1) / 2) & gt(o1, c) & T(2)
            har = S(R_ & long_, 1) & G_ & (body <= .5 * s(body, 1)) & gt(o, c1) & gt(o1, c); R[N("Bullish harami", "Bearish harami")] = har & T(2)
            R[N("Three inside up", "Three inside down")] = S(har, 1) & G_ & gt(c, o2) & T(3); R[N("Three outside up", "Three outside down")] = S(eng, 1) & G_ & gt(c, c1) & T(3)
            R[N("Bullish marubozu", "Bearish marubozu")] = G_ & (body >= .9 * rng) & (body >= 1.5 * ab)
            R[N("Tweezer bottom", "Tweezer top")] = S(R_, 1) & G_ & near(far, s(far, 1)) & (rng >= .8 * ar) & (s(rng, 1) >= .8 * ar) & T(2)
            R[N("Dragonfly doji", "Gravestone doji")] = doji & (ow >= .7 * rng) & (nw <= .1 * rng) & (rng >= .8 * ar) & T(1)
            R[N("Upside Tasuki gap", "Downside Tasuki gap")] = S(G_, 2) & S(G_, 1) & gt(s(far, 1), s(near_, 2)) & R_ & gt(o, o1) & gt(c1, o) & gt(o1, c) & gt(c, c2) & tr(3, d)
            R[N("Bullish kicker", "Bearish kicker")] = S(R_ & long_, 1) & G_ & long_ & gt(o, o1)
            R[N("Abandoned baby (bull)", "Abandoned baby (bear)")] = S(R_ & long_, 2) & S(doji, 1) & gt(s(far, 2), s(near_, 1)) & G_ & gt(far, s(near_, 1)) & gt(c, (o2 + c2) / 2) & T(3)
            R[N("Matching low", "Matching high")] = S(R_ & long_, 1) & R_ & near(c, c1) & T(2)
            R[N("Two green gapping", "Two black gapping")] = S(G_, 1) & G_ & gt(s(far, 1), s(near_, 2)) & gt(far, s(far, 1)) & tr(2, d)
            in4 = lambda k: S(small, k) & ~gt(s(near_, k), s(near_, 4)) & ~gt(s(far, 4), s(far, k)); R[N("Rising three methods", "Falling three methods")] = S(G_ & long_, 4) & in4(3) & in4(2) & in4(1) & G_ & long_ & gt(c, s(c, 4)) & tr(5, d)
    return {k: np.nan_to_num(x).astype(bool) for k, x in R.items()}


def bars(d, m):
    """5-minute candles -> COMPLETE m-minute candles, with 'end' = index of the last 5-minute row inside each."""
    d = d.reset_index(drop=True); mn = (d["datetime"].dt.hour * 60 + d["datetime"].dt.minute - 555).to_numpy(); day = pd.factorize(d["datetime"].dt.date)[0]; k = day * 1000 + (mn // m if m < 1440 else 0)
    g = pd.DataFrame(dict(k=k, o=d["open"], h=d["high"], l=d["low"], c=d["close"], v=d["volume"], i=np.arange(len(d)), mn=mn, day=day)).groupby("k").agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"), v=("v", "sum"), end=("i", "last"), mn=("mn", "last"), day=("day", "last"))
    done = (g["mn"] + 5) % m == 0 if m < 1440 else g["mn"] >= 365; done |= g["mn"] >= 370                      # the last 60-minute candle of the day is 15 minutes short: complete at 15:30
    return g[done].reset_index(drop=True)


def find(d, tf):
    """All patterns of one stock on one timeframe -> list of (pattern, row in bars, entry row in d), bars, volume ratio"""
    b = bars(d, TF[tf]); x = [b[q].to_numpy(float) for q in "ohlcv"]; R = detect(*x); vr = x[4] / pd.Series(x[4]).rolling(20, min_periods=8).mean().shift(1).to_numpy(); day = b["day"].to_numpy(); out = []
    for nm, f in R.items():
        i = np.flatnonzero(f)
        if tf in ("5m", "15m"): i = i[day[i] == day[np.maximum(i - P[nm][1] + 1, 0)]]                           # short timeframes: all candles of the pattern from the same day
        out += [(nm, int(q)) for q in i]
    return out, b, vr


def stop_of(b, i, k, s, A):
    """Stop: beyond the pattern's own low (buy CE) or high (buy PE), plus 10% of a normal candle."""
    j = max(0, i - k + 1); return b["l"].iloc[j:i + 1].min() - .1 * A if s > 0 else b["h"].iloc[j:i + 1].max() + .1 * A
