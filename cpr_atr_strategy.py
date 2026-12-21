"""CPR Strategy tab: 5 strict CPR + ATR strategies, one engine for the 1-year backtest, the daily live paper test and the stock selection.

  S1 Narrow CPR breakout    S2 CPR retest (pullback)    S3 Wide CPR range fade    S4 Gap and go    S5 Weekly CPR swing (3-10 days)

Every rule is in RULES below and on docs/cpr-strategy.html. Signals use CLOSED 5-minute candles only; the entry is the OPEN of the next candle.
If one candle touches the stop and the target, the stop counts first. Intraday trades end at the 15:15 open at the latest.
Prices are the stock / index price. Option P&L is an ESTIMATE: ATM option, Rs 20,000 premium per trade, Black-Scholes from the real stock move
(20-day volatility), charges and 0.5% slippage each side included. No orders are placed.

  python cpr_atr_strategy.py --backtest [--cache cache_5y] [--days 365]   -> docs/cpr_strategy_bt.json
  python cpr_atr_strategy.py --picks                                       -> docs/cpr_strategy_picks.json (next session's stock selection, needs Dhan token)
  python cpr_atr_strategy.py --selftest                                    -> runs on made-up candles, checks the engine
  live: scanner_engine_time_filtered.py calls update() after every scan    -> docs/cpr_strategy_live.json + docs/cpr_strategy_paper.json"""
from __future__ import annotations
import argparse, json, math, sys, time
from datetime import date, datetime, timedelta
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import ndtr

OUT_BT, OUT_LIVE, OUT_PAPER, OUT_PICKS = Path("docs/cpr_strategy_bt.json"), Path("docs/cpr_strategy_live.json"), Path("docs/cpr_strategy_paper.json"), Path("docs/cpr_strategy_picks.json")
INDICES = ("NIFTY", "BANKNIFTY", "FINNIFTY")
NB, EXIT_BAR = 75, 72                     # 75 five-minute candles 09:15-15:25; bar 72 = 15:15 (intraday exit at its open)
PREMIUM, COST_PCT = 20000.0, 0.05          # Rs per trade for the option estimate; stock-move cost used for "move %"
NARROW, NARROW_S2, WIDE, NARROW_W = 0.25, 0.50, 0.75, 0.50
VOL_X, MIN_RISK = 1.5, 0.20                # signal-candle volume >= 1.5x the last 20 candles; smallest stop 0.20% of price
ALL_STRATS = {"S1": "Narrow CPR breakout", "S2": "CPR retest", "S3": "Wide CPR range fade", "S4": "Gap and go", "S5": "Weekly CPR swing"}
STRATS = {"S3": ALL_STRATS["S3"]}          # only S3 is active: S1, S2, S4, S5 lost money in the 1-year backtest (18 Dec 2025 - 18 Dec 2026) and were switched off
RULES = {
 "S1": dict(when="Today's CPR is narrow (width below 0.25%) and sits inside or above yesterday's CPR (below for PE). Gap at the open no bigger than 1 daily ATR.",
            entry="A 5-minute candle from 09:30 to 13:00 closes above TC AND above yesterday's high (PE: below BC and yesterday's low), the candle before did not, close in the top 30% of the candle, close above VWAP, volume at least 1.5x the last 20 candles, NIFTY above its VWAP (PE: below). Buy at the next candle's open.",
            stop="BC or entry - 0.5 daily ATR, whichever is closer (PE mirrored); never closer than 0.20%.",
            target="2 x the risk. No trade if R1 or R2 lies between the entry and 1x the risk (no room). Stop moves to cost at 1x the risk.",
            exit="Stop, target, or the 15:15 open. One CE and one PE trade a day at most."),
 "S2": dict(when="Ascending CPR (today's whole CPR above yesterday's; PE: descending), width below 0.50%, the day opens above TC and every candle 09:15-09:40 closes above TC (PE: below BC).",
            entry="From 09:45 to 13:00 a candle dips to TC (low within 0.1% of TC), closes back above TC, is green and closes in its top 40%; NIFTY on the same side of its VWAP. No candle may have closed below BC earlier (setup dead). Buy at the next open.",
            stop="BC - 0.25 daily ATR (PE: TC + 0.25 ATR). Skip if that risk is above 0.6 ATR.",
            target="2 x the risk; stop to cost at 1x the risk.", exit="Stop, target, or the 15:15 open. One trade per side a day."),
 "S3": dict(when="Wide CPR (width above 0.75%), gap at the open no bigger than 0.5 daily ATR, and the first hour (09:15-10:15) stays between S1 and R1.",
            entry="From 10:15 to 13:30 a candle touches R1 and closes back below it, is red, with an upper wick of at least 40% of the candle -> PE at the next open. Mirror at S1 -> CE.",
            stop="R1 + 0.3 daily ATR (CE: S1 - 0.3 ATR), at least beyond the signal candle.",
            target="The pivot. Skip if the pivot is less than 1.2x the risk away. Stop to cost at 1x the risk.", exit="Stop, target, or the 15:15 open."),
 "S4": dict(when="The day opens above yesterday's high AND above the whole CPR, gap up no bigger than 0.5 daily ATR, and the first 15 minutes stay above TC (PE: mirror below).",
            entry="From 09:30 to 11:00 the first candle that closes above the first-15-minute high, with volume at least 1.5x the last 20 candles and NIFTY above its VWAP. Buy at the next open.",
            stop="The first-15-minute low (PE: high). Skip if that is more than 0.5 daily ATR away.",
            target="Day open + 1 daily ATR (PE: minus). Skip if the target is less than 1.5x the risk away. Stop to cost at 1x the risk.",
            exit="Stop, target, a candle closing back inside the CPR (exit at the next open), or the 15:15 open."),
 "S5": dict(when="Stocks only. This week's CPR (from last week's high, low, close) is narrow (width below 0.50%) and ascending (above last week's CPR; PE: descending). Daily close above the 50-day EMA (PE: below). NIFTY close above its 20-day EMA (PE: below).",
            entry="The first daily close this week above the weekly TC (PE: below BC) with day volume at least 1.2x its 20-day average. Buy at the next day's open.",
            stop="Entry - 1.5 daily ATR or the weekly BC, whichever is closer (PE mirrored).",
            target="Entry + 2.5 daily ATR. After a 1 ATR gain the stop trails 2 ATR under the highest close.",
            exit="Stop, target, or the close of the 10th session. Only one open swing per stock."),
}
WHEN_NOT = ["No new intraday entry before 09:30 or after 13:00 (S3: 13:30); everything intraday is closed at 15:15.",
            "No trade when the open gaps more than 1 daily ATR (S3 and S4: 0.5 ATR).",
            "Stocks trade only on NIFTY's side of its VWAP (intraday) or 20-day EMA (swing).",
            "Skip RBI policy, Budget and results days of that stock, and the last hour of expiry day for option buying (not automated here: check the calendar).",
            "Stop for the day after a 2-3% capital loss or 2 losses in a row (your rule; the backtest counts every trade)."]


# ---------------------------------------------------------------- data -> day grid
def naive(d):
    d = d[[c for c in ("datetime", "open", "high", "low", "close", "volume", "is_forming") if c in d]].copy()
    if "is_forming" in d: d = d[~d["is_forming"].astype(bool)].drop(columns="is_forming")
    t = pd.to_datetime(d["datetime"])
    if t.dt.tz is not None: t = t.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    d["datetime"] = t.astype("datetime64[ns]"); return d.sort_values("datetime").drop_duplicates("datetime", keep="last").reset_index(drop=True)


def grid(df, is_index):
    """5-minute candles -> per-day arrays (days x 75) + daily bars and the day's indicators."""
    t = df["datetime"]; b = ((t.dt.hour * 60 + t.dt.minute - 555) // 5).to_numpy(); ok = (b >= 0) & (b < NB); df, b = df[ok], b[ok]
    days = pd.Index(sorted(df["datetime"].dt.normalize().unique())); di = days.get_indexer(df["datetime"].dt.normalize()); nd = len(days)
    G = {k: np.full((nd, NB), np.nan) for k in ("o", "h", "l", "c", "v")}
    for k, col in zip("ohlcv", ("open", "high", "low", "close", "volume")): G[k][di, b] = df[col].to_numpy(float)
    real = ~np.isnan(G["c"]); G["v"] = np.nan_to_num(G["v"]); G["real"] = real
    # fill missing candles with the last close (flat), so loops never meet NaN; real[] tells which candles existed
    for d in range(nd):
        if not real[d].any(): continue
        last = G["o"][d][real[d]][0]
        for k in range(NB):
            if real[d, k]: last = G["c"][d, k]
            else: G["o"][d, k] = G["h"][d, k] = G["l"][d, k] = G["c"][d, k] = last
    tp = (G["h"] + G["l"] + G["c"]) / 3
    if is_index or G["v"].sum() == 0: G["vwap"] = np.cumsum(np.where(real, tp, 0), 1) / np.maximum(np.cumsum(real, 1), 1)
    else:
        cv = np.cumsum(G["v"], 1); G["vwap"] = np.where(cv > 0, np.cumsum(tp * G["v"], 1) / np.where(cv > 0, cv, 1), tp)
    fv = G["v"][real]; avg = pd.Series(fv).rolling(20, min_periods=10).mean().shift(1).to_numpy(); A = np.full((nd, NB), np.nan); A[real] = avg; G["vavg"] = A
    D = pd.DataFrame({"o": [G["o"][d][real[d]][0] if real[d].any() else np.nan for d in range(nd)], "h": np.nanmax(np.where(real, G["h"], np.nan), 1) if nd else [],
                      "l": np.nanmin(np.where(real, G["l"], np.nan), 1) if nd else [], "c": [G["c"][d][real[d]][-1] if real[d].any() else np.nan for d in range(nd)],
                      "v": G["v"].sum(1)}, index=days)
    pc = D.c.shift(1); tr = pd.concat([D.h - D.l, (D.h - pc).abs(), (D.l - pc).abs()], axis=1).max(axis=1)
    D["atr"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=10).mean(); D["ema50"] = D.c.ewm(span=50, adjust=False, min_periods=30).mean(); D["ema20"] = D.c.ewm(span=20, adjust=False, min_periods=15).mean()
    D["vavg"] = D.v.rolling(20, min_periods=10).mean().shift(1); D["hv"] = (np.log(D.c / pc).rolling(20, min_periods=10).std() * math.sqrt(252)).clip(.12, .8)
    wk = days.to_period("W-FRI"); W = D.groupby(wk).agg(h=("h", "max"), l=("l", "min"), c=("c", "last")); G["week"] = np.asarray(wk.astype(str)); G["W"] = W; G["wkidx"] = W.index.get_indexer(wk)
    return days, G, D


def cpr(h, l, c):
    p = (h + l + c) / 3; bc = (h + l) / 2; tc = 2 * p - bc; lo, hi = min(bc, tc), max(bc, tc)
    return dict(p=p, lo=lo, hi=hi, w=(hi - lo) / p * 100, r1=2 * p - l, s1=2 * p - h, r2=p + (h - l), s2=p - (h - l))


def ctx(D, k):
    """levels for the session AFTER daily row k (uses rows <= k only)."""
    if k < 1 or not np.isfinite(D.atr.iloc[k]): return None
    r = D.iloc[k]; q = D.iloc[k - 1]; x = cpr(r.h, r.l, r.c); y = cpr(q.h, q.l, q.c)
    rel = "ascending" if x["lo"] > y["hi"] else "descending" if x["hi"] < y["lo"] else "inside" if (x["hi"] <= y["hi"] and x["lo"] >= y["lo"]) else "outside" if (x["hi"] >= y["hi"] and x["lo"] <= y["lo"]) else ("higher" if x["p"] > y["p"] else "lower")
    return dict(x, ph=r.h, pl=r.l, pc=r.c, atr=float(r.atr), prev=y, rel=rel, hv=float(r.hv) if np.isfinite(r.hv) else .25, ema20=r.ema20, ema50=r.ema50, vavg=r.vavg, v=r.v)


# ---------------------------------------------------------------- option estimate
def opt_pct(entry, exit, sessions, iv, ce, dte=15.0):
    """net % on the ATM option premium (same model as research/deep_dive.opt): 0.5% slippage each side, Rs 20 x 2 brokerage, STT, exchange, GST."""
    w = 1.0 if ce else -1.0
    def bs(s, d):
        t = max(d / 365, 1 / 8760); v = max(iv, .12) * math.sqrt(t); d1 = (math.log(s / entry) + .07 * t) / v + v / 2
        return max(w * (s * ndtr(w * d1) - entry * math.exp(-.07 * t) * ndtr(w * (d1 - v))), .05)
    x = bs(exit, max(dte - sessions * 365 / 252, .1)) * .995 / (bs(entry, dte) * 1.005); sell = PREMIUM * x; turn = PREMIUM + sell
    ch = 40 + sell * .0015 + turn * .0003553 + turn * 1e-6 + PREMIUM * .00003 + (40 + turn * .0003563) * .18
    return (x - 1) * 100 - ch / PREMIUM * 100


# ---------------------------------------------------------------- intraday follow
def follow(G, d, b, s, stop, tgt, last, back_inside=None):
    """entry at open of candle b of day d, side s (+1 CE / -1 PE). last = newest closed candle available (live) -> (status, exit bar, exit price)."""
    o, h, l, c = (G[k][d] for k in "ohlc"); e = o[b]; risk = (e - stop) * s; be = False
    for k in range(b, min(EXIT_BAR, last + 1)):
        lo, hi = (l[k], h[k]) if s > 0 else (h[k], l[k])
        if (lo - stop) * s <= 0: return ("STOP" if not be else "COST"), k, (o[k] if (o[k] - stop) * s < 0 else stop)
        if (hi - tgt) * s >= 0: return "TARGET", k, tgt
        if not be and (hi - (e + s * risk)) * s >= 0: stop = e + s * e * .0005; be = True          # 1R reached: stop to cost (+0.05% for charges)
        if back_inside is not None and (c[k] - back_inside) * s < 0:
            if k + 1 <= last: return "BACK IN CPR", k + 1, o[k + 1]
            return "EXIT NEXT OPEN", k, c[k]
    if last >= EXIT_BAR: return "15:15", EXIT_BAR, o[EXIT_BAR]
    return "OPEN", last, c[last]


def hm(b): m = 555 + 5 * b; return f"{m // 60:02d}:{m % 60:02d}"


def day_trades(sym, days, G, D, d, nifty, last=EXIT_BAR):
    """S1-S4 trades of day d. last = newest closed candle (live), EXIT_BAR in the backtest. nifty = {date: bool[75] close>vwap} or None for indices."""
    X = ctx(D, d - 1)
    if X is None or not G["real"][d].any(): return []
    o, h, l, c, v, vw, va = (G[k][d] for k in ("o", "h", "l", "c", "v", "vwap", "vavg")); real = G["real"][d]; idx = sym in INDICES
    O, A, P, lo, hi = o[0], X["atr"], X["p"], X["lo"], X["hi"]; gap = O - X["pc"]; out = []
    nu = None if idx else nifty.get(days[d])
    if not idx and nu is None: return []                                   # strict: no NIFTY candles, no stock trade
    def mk(st, b, s, stop, tgt, inside=None):
        e = o[b]
        if s > 0: stop = min(stop, e * (1 - MIN_RISK / 100))
        else: stop = max(stop, e * (1 + MIN_RISK / 100))
        status, k, px = follow(G, d, b, s, stop, tgt, last, inside)
        out.append(dict(strategy=st, symbol=sym, side="CE" if s > 0 else "PE", date=str(days[d].date()), signal=hm(b - 1), entry_time=hm(b), entry=round(e, 2), stop=round(stop, 2), target=round(tgt, 2),
                        status=status, exit_time=hm(k) if status not in ("OPEN", "EXIT NEXT OPEN") else "", exit=round(px, 2), bars=max(k - b, 1), hv=X["hv"]))
    def nf(b, s): return idx or bool(nu[b]) == (s > 0)
    def vol_ok(b): return idx or (np.isfinite(va[b]) and va[b] > 0 and v[b] >= VOL_X * va[b])
    pos = lambda b: (c[b] - l[b]) / max(h[b] - l[b], 1e-9)
    ready = lambda b: b + 1 <= last + 1 and b + 1 < EXIT_BAR and real[b]       # signal candle closed, entry candle exists or is next
    def entry_ok(b): return b + 1 <= last                                     # entry candle has opened (live: may still be forming -> NEW)

    # S1 narrow CPR breakout (switched off)
    if "S1" in STRATS and X["w"] < NARROW and abs(gap) <= A:
        for s in (1, -1):
            relok = X["rel"] in (("ascending", "inside") if s > 0 else ("descending", "inside"))
            if not relok: continue
            lvl = max(hi, X["ph"]) if s > 0 else min(lo, X["pl"])
            for b in range(3, 46):
                if not ready(b): break
                cr = (c[b] - lvl) * s > 0 and (c[b - 1] - lvl) * s <= 0
                if not (cr and (c[b] - vw[b]) * s > 0 and (pos(b) >= .7 if s > 0 else pos(b) <= .3) and vol_ok(b) and nf(b, s)): continue
                if not entry_ok(b + 1): out.append(dict(strategy="S1", symbol=sym, side="CE" if s > 0 else "PE", date=str(days[d].date()), signal=hm(b), entry_time=hm(b + 1), entry=round(c[b], 2), stop=None, target=None, status="NEW", exit_time="", exit=round(c[b], 2), bars=1, hv=X["hv"])); break
                e = o[b + 1]; stop = max(lo, e - .5 * A) if s > 0 else min(hi, e + .5 * A); stop = min(stop, e * (1 - MIN_RISK / 100)) if s > 0 else max(stop, e * (1 + MIN_RISK / 100)); r = (e - stop) * s
                if r <= 0: break
                if any(0 < (z - e) * s < r for z in ((X["r1"], X["r2"]) if s > 0 else (X["s1"], X["s2"]))): break   # no room
                mk("S1", b + 1, s, stop, e + s * 2 * r); break
    # S2 CPR retest
    for s in ((1, -1) if "S2" in STRATS else ()):
        if not (X["w"] < NARROW_S2 and X["rel"] == ("ascending" if s > 0 else "descending") and (O - (hi if s > 0 else lo)) * s > 0): continue
        edge, far = (hi, lo) if s > 0 else (lo, hi)
        if last < 5 or not all((c[k] - edge) * s > 0 for k in range(0, 6)): continue
        for b in range(6, 46):
            if not ready(b): break
            if (c[b] - far) * s < 0: break                                   # closed beyond the far side: setup dead
            touch = (l[b] <= edge * 1.001) if s > 0 else (h[b] >= edge * .999)
            if not (touch and (c[b] - edge) * s > 0 and (c[b] - o[b]) * s > 0 and (pos(b) >= .6 if s > 0 else pos(b) <= .4) and nf(b, s)): continue
            stop = far - s * .25 * A
            if not entry_ok(b + 1): out.append(dict(strategy="S2", symbol=sym, side="CE" if s > 0 else "PE", date=str(days[d].date()), signal=hm(b), entry_time=hm(b + 1), entry=round(c[b], 2), stop=round(stop, 2), target=None, status="NEW", exit_time="", exit=round(c[b], 2), bars=1, hv=X["hv"])); break
            e = o[b + 1]; r = (e - stop) * s
            if r <= 0 or r > .6 * A: break
            r = max(r, e * MIN_RISK / 100); mk("S2", b + 1, s, e - s * r, e + s * 2 * r); break
    # S3 wide CPR fade
    if X["w"] > WIDE and abs(gap) <= .5 * A and last >= 11 and h[:12][real[:12]].max() < X["r1"] and l[:12][real[:12]].min() > X["s1"]:
        for s, lvl in ((-1, X["r1"]), (1, X["s1"])):
            for b in range(12, 52):
                if not ready(b): break
                rng_ = max(h[b] - l[b], 1e-9)
                if s < 0: hit = h[b] >= lvl and c[b] < lvl and c[b] < o[b] and (h[b] - max(o[b], c[b])) / rng_ >= .4
                else: hit = l[b] <= lvl and c[b] > lvl and c[b] > o[b] and (min(o[b], c[b]) - l[b]) / rng_ >= .4
                if not hit: continue
                stop = lvl - s * .3 * A; stop = max(stop, h[b] * 1.0005) if s < 0 else min(stop, l[b] * .9995)
                if not entry_ok(b + 1): out.append(dict(strategy="S3", symbol=sym, side="CE" if s > 0 else "PE", date=str(days[d].date()), signal=hm(b), entry_time=hm(b + 1), entry=round(c[b], 2), stop=round(stop, 2), target=round(P, 2), status="NEW", exit_time="", exit=round(c[b], 2), bars=1, hv=X["hv"])); break
                e = o[b + 1]; r = (e - stop) * s
                if r <= 0 or (P - e) * s < 1.2 * r: break
                mk("S3", b + 1, s, stop, P); break
    # S4 gap and go
    for s in ((1, -1) if "S4" in STRATS else ()):
        if not (((O - X["ph"]) * s > 0) and ((O - (hi if s > 0 else lo)) * s > 0) and 0 < gap * s <= .5 * A and last >= 2): continue
        r3 = real[:3]
        if not r3.any(): continue
        orh, orl = h[:3][r3].max(), l[:3][r3].min()
        if not ((orl - hi) * s > 0 if s > 0 else (orh - lo) * s > 0): continue
        lvl, stp = (orh, orl) if s > 0 else (orl, orh)
        for b in range(3, 22):
            if not ready(b): break
            if not ((c[b] - lvl) * s > 0): continue
            if not (vol_ok(b) and nf(b, s)): break                            # the first close beyond the range must qualify
            tgt = O + s * A
            if not entry_ok(b + 1): out.append(dict(strategy="S4", symbol=sym, side="CE" if s > 0 else "PE", date=str(days[d].date()), signal=hm(b), entry_time=hm(b + 1), entry=round(c[b], 2), stop=round(stp, 2), target=round(tgt, 2), status="NEW", exit_time="", exit=round(c[b], 2), bars=1, hv=X["hv"])); break
            e = o[b + 1]; r = (e - stp) * s
            if r <= 0 or r > .5 * A or (tgt - e) * s < 1.5 * r: break
            mk("S4", b + 1, s, stp, tgt, inside=hi if s > 0 else lo); break
    return out


# ---------------------------------------------------------------- S5 weekly CPR swing (daily bars)
def swing_trades(sym, days, G, D, nifty_d, start=0):
    """all S5 trades; daily bars; signal on day d close, entry next day open. Open trades get status OPEN."""
    if sym in INDICES or "S5" not in STRATS: return []
    W, wk = G["W"], G["wkidx"]; out = []; n = len(D); d = max(start, 25); busy_until = -1
    while d < n:
        if d <= busy_until: d += 1; continue
        w = wk[d]
        if w < 2 or not np.isfinite(D.atr.iloc[d]) or not np.isfinite(D.ema50.iloc[d]): d += 1; continue
        a, b_ = W.iloc[w - 1], W.iloc[w - 2]; x, y = cpr(a.h, a.l, a.c), cpr(b_.h, b_.l, b_.c); r = D.iloc[d]; nr = nifty_d.get(days[d])
        if nr is None: d += 1; continue
        took = False
        for s in (1, -1):
            if not (x["w"] < NARROW_W and ((x["lo"] > y["hi"]) if s > 0 else (x["hi"] < y["lo"]))): continue
            lvl = x["hi"] if s > 0 else x["lo"]
            first = wk[d - 1] != w or (D.c.iloc[d - 1] - lvl) * s <= 0
            if not ((r.c - lvl) * s > 0 and first and (r.c - r.ema50) * s > 0 and nr == (s > 0) and np.isfinite(r.vavg) and r.v >= 1.2 * r.vavg): continue
            A = float(r.atr)
            if d == n - 1:                                                     # signal on the newest close: enter at the next open
                out.append(dict(strategy="S5", symbol=sym, side="CE" if s > 0 else "PE", date="next session", signal=str(days[d].date()), entry_time="09:15", entry=round(r.c, 2), stop=round(max(r.c - 1.5 * A, x["lo"]) if s > 0 else min(r.c + 1.5 * A, x["hi"]), 2), target=round(r.c + s * 2.5 * A, 2), status="NEW", exit_time="", exit=round(r.c, 2), bars=1)); break
            e = D.o.iloc[d + 1]; stop = max(e - 1.5 * A, x["lo"]) if s > 0 else min(e + 1.5 * A, x["hi"]); tgt = e + s * 2.5 * A
            if (e - stop) * s <= 0: continue
            status, k, px, best = "OPEN", n - 1, D.c.iloc[n - 1], e
            for k in range(d + 1, min(d + 11, n)):
                q = D.iloc[k]; lo_, hi_ = (q.l, q.h) if s > 0 else (q.h, q.l)
                if (lo_ - stop) * s <= 0: status, px = ("STOP" if (stop - e) * s < 0 else "TRAIL"), (q.o if (q.o - stop) * s < 0 else stop); break
                if (hi_ - tgt) * s >= 0: status, px = "TARGET", tgt; break
                best = max(best, q.c) if s > 0 else min(best, q.c)
                if (best - e) * s >= A: stop = max(stop, best - 2 * A) if s > 0 else min(stop, best + 2 * A)
                if k == d + 10: status, px = "10 DAYS", q.c; break
            else: k, px = n - 1, D.c.iloc[n - 1]
            out.append(dict(strategy="S5", symbol=sym, side="CE" if s > 0 else "PE", date=str(days[d + 1].date()), signal=str(days[d].date()), entry_time="09:15", entry=round(e, 2), stop=round(stop, 2), target=round(tgt, 2),
                            status=status, exit_time=str(days[k].date()) if status != "OPEN" else "", exit=round(px, 2), bars=max(k - d, 1), hv=float(r.hv) if np.isfinite(r.hv) else .25))
            busy_until = k; took = True; break
        d += 1
    return out


def score(t):
    """adds move % (stock, net of 0.05%) and option estimate to a finished or open trade."""
    s = 1 if t["side"] == "CE" else -1; e, x = t["entry"], t["exit"]
    t["move"] = round((x / e - 1) * 100 * s - COST_PCT, 3)
    sess = t["bars"] if t["strategy"] == "S5" else t["bars"] * 5 / 375
    t["opt"] = round(opt_pct(e, x, sess, t.get("hv", .25), s > 0, 25.0 if t["strategy"] == "S5" else 15.0), 2); t["rs"] = round(PREMIUM * t["opt"] / 100); t.pop("hv", None); return t


def nifty_maps(days, G, D):
    m = {days[d]: (G["c"][d] > G["vwap"][d]) for d in range(len(days))}
    return m, {days[d]: bool(D.c.iloc[d] > D.ema20.iloc[d]) for d in range(len(days)) if np.isfinite(D.ema20.iloc[d])}


# ---------------------------------------------------------------- stock selection
def pick_row(sym, days, G, D, k, nifty_ret5, nx_date):
    """the session after daily row k: CPR type, relationship, ATR, strength, armed strategies."""
    X = ctx(D, k)
    if X is None: return None
    r = D.iloc[k]; ret5 = (r.c / D.c.iloc[max(0, k - 5)] - 1) * 100; atrp = X["atr"] / r.c * 100; volx = r.v / r.vavg if np.isfinite(r.vavg) and r.vavg > 0 else None
    typ = "NARROW" if X["w"] < NARROW else "WIDE" if X["w"] > WIDE else "NORMAL"; bias = 1 if (r.c > X["hi"] and X["rel"] in ("ascending", "higher")) else -1 if (r.c < X["lo"] and X["rel"] in ("descending", "lower")) else 0
    armed = []
    if typ == "NARROW" and X["rel"] in ("ascending", "descending", "inside"): armed.append("S1")
    if X["w"] < NARROW_S2 and X["rel"] in ("ascending", "descending"): armed.append("S2")
    if typ == "WIDE": armed.append("S3")
    armed.append("S4")
    wd = nx_date.to_period("W-FRI"); Wf = G["W"]; wl = [i for i, p in enumerate(Wf.index) if p < wd]
    sw = None
    if sym not in INDICES and len(wl) >= 2:
        a, b_ = Wf.iloc[wl[-1]], Wf.iloc[wl[-2]]; x, y = cpr(a.h, a.l, a.c), cpr(b_.h, b_.l, b_.c)
        if x["w"] < NARROW_W and (x["lo"] > y["hi"] or x["hi"] < y["lo"]): armed.append("S5"); sw = dict(w=round(x["w"], 2), tc=round(x["hi"], 2), bc=round(x["lo"], 2), side="CE" if x["lo"] > y["hi"] else "PE")
    armed = [a for a in armed if a in STRATS]
    rs = round(ret5 - nifty_ret5, 2) if nifty_ret5 is not None else None
    sc = (2 if typ == "NARROW" else 1 if typ == "WIDE" else 0) + (1 if X["rel"] in ("ascending", "descending") else 0) + (1 if volx and volx >= 1.2 else 0) + (1 if rs is not None and abs(rs) >= 2 and np.sign(rs) == bias else 0) + (1 if "S5" in armed else 0) + (1 if bias else 0)
    return dict(symbol=sym, close=round(r.c, 2), p=round(X["p"], 2), tc=round(X["hi"], 2), bc=round(X["lo"], 2), r1=round(X["r1"], 2), s1=round(X["s1"], 2), pdh=round(X["ph"], 2), pdl=round(X["pl"], 2),
                width=round(X["w"], 3), type=typ, rel=X["rel"], atr=round(X["atr"], 2), atr_pct=round(atrp, 2), vol_x=round(volx, 2) if volx else None, rs5=rs, bias="CE" if bias > 0 else "PE" if bias < 0 else "-",
                armed=armed, weekly=sw, score=sc)


def picks_for(frames, next_date):
    """frames {sym: 5-min DataFrame up to the last finished session} -> selection for next_date."""
    built = {}
    for s, f in frames.items():
        try:
            f = naive(f); f = f[f.datetime < pd.Timestamp(next_date)]
            if len(f) > 75 * 12: built[s] = grid(f, s in INDICES)
        except Exception as x: print(f"[CPR] {s}: {x!r}")
    n5 = None
    if "NIFTY" in built: Dn = built["NIFTY"][2]; n5 = (Dn.c.iloc[-1] / Dn.c.iloc[max(0, len(Dn) - 6)] - 1) * 100
    rows = [r for s, (days, G, D) in built.items() if (r := pick_row(s, days, G, D, len(D) - 1, n5, pd.Timestamp(next_date))) and r["armed"]]
    for r in rows:
        days, G, D = built[r["symbol"]]
        if r["symbol"] not in INDICES and "NIFTY" in built:
            nm, nmd = nifty_maps(*built["NIFTY"]); sig = [t for t in swing_trades(r["symbol"], days, G, D, nmd, start=max(0, len(days) - 15)) if t["status"] == "NEW"]
            if sig: r["swing_signal"] = dict(side=sig[0]["side"], entry=sig[0]["entry"], stop=sig[0]["stop"], target=sig[0]["target"]); r["score"] += 2
    rows.sort(key=lambda r: (-r["score"], r["width"]))
    return rows, (str(built["NIFTY"][0][-1].date()) if "NIFTY" in built else "")


# ---------------------------------------------------------------- backtest
_W = {}
def _bt_one(sym):
    f = _W["path"](sym)
    if f is None or not f.exists(): return sym, None
    try:
        df = naive(pd.read_parquet(f)); days, G, D = grid(df, sym in INDICES)
        if len(days) < 40: return sym, None
        start = int(np.searchsorted(days, _W["start"])); T = []
        for d in range(max(start, 20), len(days)): T += day_trades(sym, days, G, D, d, _W["nifty"])
        T += swing_trades(sym, days, G, D, _W["nifty_d"], start=max(0, start - 1))
        T = [score(t) for t in T if t["status"] not in ("NEW",) and t["date"] >= str(_W["start"].date())]
        return sym, T
    except Exception as x:
        print(f"[CPR] {sym}: {x!r}", flush=True); return sym, None


def summarize(T, ndays):
    if not T: return dict(trades=0)
    rs = np.array([t["rs"] for t in T], float); mv = np.array([t["move"] for t in T], float); st = [t["status"] for t in T]
    by_day = pd.Series(rs).groupby([t["date"] for t in T]).sum().sort_index(); eq = by_day.cumsum(); dd = float((eq - eq.cummax()).min()) if len(eq) else 0
    gw, gl = rs[rs > 0].sum(), -rs[rs < 0].sum()
    return dict(trades=len(T), per_day=round(len(T) / max(ndays, 1), 2), win=round(float((rs > 0).mean() * 100), 1), target=round(st.count("TARGET") / len(T) * 100, 1), sl=round(st.count("STOP") / len(T) * 100, 1),
                avg_rs=round(float(rs.mean())), net_rs=round(float(rs.sum())), pf=round(float(gw / gl), 2) if gl > 0 else None, max_dd=round(dd), avg_move=round(float(mv.mean()), 3), move_win=round(float((mv > 0).mean() * 100), 1),
                avg_win=round(float(rs[rs > 0].mean())) if (rs > 0).any() else 0, avg_loss=round(float(rs[rs <= 0].mean())) if (rs <= 0).any() else 0,
                t_stat=round(float(rs.mean() / (rs.std(ddof=1) / math.sqrt(len(rs)))), 2) if len(rs) > 2 and rs.std() > 0 else None,
                green_days=round(float((by_day > 0).mean() * 100), 1) if len(by_day) else 0)


def verdict(s):
    if s.get("trades", 0) < 30: return "too few trades"
    if s["avg_rs"] > 0 and (s["t_stat"] or 0) >= 2: return "profitable, statistically solid"
    if s["avg_rs"] > 0: return "profitable but not proven (could be luck)"
    return "losing - do not trade"


def backtest(cache, ndays, inst=None):
    import multiprocessing as mp
    import scanner_engine_time_filtered as e
    inst = inst or e.load_dhan_instrument_map(e.WATCHLIST); cache = Path(cache); t0 = time.time()
    path = lambda s: (cache / f"{inst[s]['exchangeSegment']}_{inst[s]['securityId']}_5m.parquet") if s in inst else None
    nf = path("NIFTY")
    if nf is None or not nf.exists(): sys.exit("[CPR] NIFTY candles missing in the cache")
    nd_, nG, nD = grid(naive(pd.read_parquet(nf)), True); end = nd_[-1]; start = end - pd.Timedelta(days=ndays)
    nm, nmd = nifty_maps(nd_, nG, nD); _W.update(path=path, nifty=nm, nifty_d=nmd, start=start)
    with mp.Pool() as p: R = p.map(_bt_one, list(inst), chunksize=3)
    T = [t for _, x in R if x for t in x]; nsym = sum(1 for _, x in R if x is not None); sess = int(((nd_ >= start) & (nd_ <= end)).sum())
    print(f"[CPR] {len(T)} trades, {nsym} symbols, {sess} sessions, {time.time() - t0:.0f}s", flush=True)
    T.sort(key=lambda t: (t["date"], t["entry_time"]))
    S = {k: summarize([t for t in T if t["strategy"] == k], sess) for k in STRATS}; S["ALL"] = summarize(T, sess)
    for k in S: S[k]["verdict"] = verdict(S[k])
    months = sorted({t["date"][:7] for t in T}); M = {k: [round(sum(t["rs"] for t in T if t["strategy"] == k and t["date"][:7] == m)) for m in months] for k in STRATS}
    Mn = {k: [sum(1 for t in T if t["strategy"] == k and t["date"][:7] == m) for m in months] for k in STRATS}
    half = str((start + (end - start) / 2).date()); H = {k: [summarize([t for t in T if t["strategy"] == k and (t["date"] < half) == (i == 0)], sess // 2) for i in (0, 1)] for k in STRATS}
    cal = {}
    for t in T:
        c = cal.setdefault(t["date"], {"n": 0, "rs": 0, **{k: 0 for k in STRATS}}); c["n"] += 1; c["rs"] += t["rs"]; c[t["strategy"]] += t["rs"]
    syms = {}
    for t in T: syms.setdefault((t["strategy"], t["symbol"]), []).append(t["rs"])
    SY = {k: sorted([dict(symbol=s, n=len(v), net=round(sum(v)), win=round(100 * sum(x > 0 for x in v) / len(v))) for (kk, s), v in syms.items() if kk == k and len(v) >= 3], key=lambda r: -r["net"]) for k in STRATS}
    cols = "strategy symbol side date signal entry_time entry stop target status exit_time exit move opt rs".split()
    OUT_BT.write_text(json.dumps(dict(generated_ist=datetime.now().strftime("%Y-%m-%d %H:%M"), data_from=str(start.date()), data_to=str(end.date()), sessions=sess, symbols=nsym, half=half,
                                      premium=PREMIUM, summary=S, halves=H, months=months, monthly=M, monthly_n=Mn, calendar=cal, by_symbol={k: dict(best=v[:15], worst=v[-10:][::-1]) for k, v in SY.items()},
                                      cols=cols, trades=[[t[c] for c in cols] for t in T]), separators=(",", ":"), default=float))
    print(json.dumps({k: (v["trades"], v.get("win"), v.get("avg_rs"), v.get("net_rs"), v["verdict"]) for k, v in S.items()}, indent=1))


# ---------------------------------------------------------------- live (called by scanner_engine_time_filtered.py)
_HIST, _DAY = {}, [""]
def _load_hist(inst, fetch, now, syms):
    if _DAY[0] != str(now.date()): _HIST.clear(); _DAY[0] = str(now.date())
    miss = [s for s in syms if s not in _HIST and s in inst]
    if not miss: return
    from concurrent.futures import ThreadPoolExecutor
    today = pd.Timestamp(now.date()); t = time.time()
    def get(s):
        try:
            d = fetch(inst[s], days_back=85)
            if len(d): d = naive(d); _HIST[s] = d[d.datetime < today]
        except Exception: pass
    with ThreadPoolExecutor(5) as p: list(p.map(get, miss))
    print(f"[CPR] history for {len(_HIST)} symbols, {time.time() - t:.0f}s", flush=True)


def update(frames, inst, fetch, now):
    """frames {sym: newest 5-min candles of this scan}. Writes today's signals, open/finished paper trades, today's selection and the daily paper log."""
    t0 = time.time(); syms = [s for s in inst]; _load_hist(inst, fetch, now, syms); today = pd.Timestamp(now.date())
    ready = min(NB, max(0, (now.hour * 60 + now.minute - 555) // 5)) - 1      # newest CLOSED candle index
    if ready < 0: print("[CPR] market not open yet"); return
    def full(s):
        f = frames.get(s)
        if (f is None or not len(f)) and s in inst:
            try: f = fetch(inst[s], days_back=4)
            except Exception: f = None
        if f is None or not len(f): return None
        f = naive(f); f = f[f.datetime >= today]
        if not len(f) or s not in _HIST: return None
        return pd.concat([_HIST[s], f], ignore_index=True)
    nfull = full("NIFTY")
    if nfull is None: print("[CPR] no NIFTY candles today"); return
    nd_, nG, nD = grid(nfull, True)
    if nd_[-1] != today: print("[CPR] NIFTY has no candle for today yet"); return
    nm, nmd = nifty_maps(nd_, nG, nD); rows, swing, picks, bad, checked = [], [], [], [], 0
    n5 = (nD.c.iloc[-2] / nD.c.iloc[max(0, len(nD) - 7)] - 1) * 100 if len(nD) > 7 else None
    for s in syms:
        try:
            df = nfull if s == "NIFTY" else full(s)
            if df is None: continue
            days, G, D = grid(df, s in INDICES)
            if days[-1] != today or len(days) < 20: continue
            checked += 1
            last = min(ready, int(np.flatnonzero(G["real"][-1]).max()))
            for t in day_trades(s, days, G, D, len(days) - 1, nm, last=last):
                if t["status"] != "NEW": score(t)
                else: t.pop("hv", None)
                rows.append(t)
            if s not in INDICES:
                for t in swing_trades(s, days, G, D, nmd, start=max(0, len(days) - 40)):          # today's row is partial: no new signal from it (NEW dropped)
                    if t["status"] == "NEW": continue
                    if t["status"] == "OPEN" or t["exit_time"] >= str((today - pd.Timedelta(days=3)).date()): swing.append(score(t))
            p = pick_row(s, days, G, D, len(D) - 2, n5, today)
            if p and p["armed"]: picks.append(p)
        except Exception as x: bad.append(f"{s}: {x!r}")
    if bad: print("[CPR] errors:", bad[:5], len(bad))
    if checked < .4 * len(syms): print(f"[CPR] only {checked} symbols had data, keeping the last files"); return
    picks.sort(key=lambda r: (-r["score"], r["width"])); rows.sort(key=lambda t: (t["entry_time"], t["symbol"]), reverse=True)
    stamp = now.strftime("%Y-%m-%d %H:%M:%S")
    OUT_LIVE.write_text(json.dumps(dict(updated_ist=stamp, date=str(today.date()), candle=hm(ready), rows=rows, swing=swing, picks=picks[:120]), separators=(",", ":"), default=float))
    try: P = json.loads(OUT_PAPER.read_text())
    except Exception: P = {"days": {}}
    done = [t for t in rows if t["status"] not in ("NEW", "OPEN", "EXIT NEXT OPEN")]
    P["days"][str(today.date())] = dict(n=len([t for t in rows if t["status"] != "NEW"]), closed=len(done), rs=round(sum(t.get("rs", 0) for t in rows if t["status"] != "NEW")),
                                       by={k: round(sum(t.get("rs", 0) for t in rows if t["strategy"] == k and t["status"] != "NEW")) for k in STRATS}, wins=sum(1 for t in done if t["rs"] > 0), updated=stamp,
                                       trades=[[t["strategy"], t["symbol"], t["side"], t["entry_time"], t["entry"], t["status"], t["exit"], t.get("rs", 0)] for t in rows if t["status"] != "NEW"])
    keep = sorted(P["days"])[-400:]; P["days"] = {k: P["days"][k] for k in keep}; P["updated_ist"] = stamp
    OUT_PAPER.write_text(json.dumps(P, separators=(",", ":")))
    print(f"[CPR] {len(rows)} signals today, {len(swing)} swing, {len(picks)} picks, {time.time() - t0:.0f}s", flush=True)


def picks_main():
    import scanner_engine_time_filtered as e
    from concurrent.futures import ThreadPoolExecutor
    inst = e.load_dhan_instrument_map(e.WATCHLIST); now = datetime.now(e.IST); fr = {}
    def get(s):
        d = e.fetch_dhan_intraday_5m(inst[s], days_back=85, drop_unclosed_bar=True)
        if len(d): fr[s] = d
    with ThreadPoolExecutor(5) as p: list(p.map(get, list(inst)))
    nx = pd.Timestamp(now.date()) + pd.Timedelta(days=1) if now.hour * 60 + now.minute >= 930 else pd.Timestamp(now.date())
    while nx.dayofweek >= 5: nx += pd.Timedelta(days=1)
    rows, last = picks_for(fr, nx)
    if not rows and len(inst) > 50: sys.exit(f"[CPR] only {len(rows)} symbols, not publishing")
    OUT_PICKS.write_text(json.dumps(dict(generated_ist=now.strftime("%Y-%m-%d %H:%M"), for_date=str(nx.date()), from_session=last, rows=rows), separators=(",", ":"), default=float))
    print(f"[CPR] picks for {nx.date()}: {len(rows)} symbols, {sum(1 for r in rows if 'S1' in r['armed'])} narrow-CPR breakout candidates")


def write_rules():
    Path("docs/cpr_strategy_rules.json").write_text(json.dumps(dict(names=STRATS, rules={k: RULES[k] for k in STRATS}, when_not=WHEN_NOT, narrow=NARROW, wide=WIDE, premium=PREMIUM), indent=1))


# ---------------------------------------------------------------- self test on made-up candles
def selftest():
    rng = np.random.default_rng(1); rows = []; t0 = pd.Timestamp("2025-01-01")
    for sym in ("NIFTY", "AAA"):
        px = 100.0; out = []
        for d in pd.bdate_range("2025-01-01", periods=500):
            for b in range(NB):
                o = px; px = px * (1 + rng.normal(0, .0011 if b else .003)); h, l = max(o, px) * (1 + abs(rng.normal(0, .0008))), min(o, px) * (1 - abs(rng.normal(0, .0008)))
                out.append((d + pd.Timedelta(minutes=555 + 5 * b), o, h, l, px, 0 if sym == "NIFTY" else rng.integers(1000, 9000)))
        rows.append((sym, pd.DataFrame(out, columns=["datetime", "open", "high", "low", "close", "volume"])))
    data = dict(rows); nd_, nG, nD = grid(data["NIFTY"], True); nm, nmd = nifty_maps(nd_, nG, nD); days, G, D = grid(data["AAA"], False); T = []
    for d in range(20, len(days)): T += day_trades("AAA", days, G, D, d, nm)
    T += swing_trades("AAA", days, G, D, nmd); T = [score(t) for t in T]
    by = {k: sum(1 for t in T if t["strategy"] == k) for k in STRATS}; print("trades on random candles:", by, "avg Rs", round(np.mean([t["rs"] for t in T]) if T else 0))
    for t in T:
        s = 1 if t["side"] == "CE" else -1
        assert (t["entry"] - t["stop"]) * s > 0, t
        if t["status"] == "TARGET": assert abs(t["exit"] - t["target"]) < 1e-6, t
    # live view of a part-finished day must agree with the full day for trades already closed
    d = len(days) - 1; full_ = {(t["strategy"], t["side"]): t for t in day_trades("AAA", days, G, D, d, nm)}
    for last in (20, 40, 60):
        for t in day_trades("AAA", days, G, D, d, nm, last=last):
            f = full_.get((t["strategy"], t["side"]))
            if t["status"] not in ("NEW", "OPEN", "EXIT NEXT OPEN"): assert f and f["status"] == t["status"] and f["exit"] == t["exit"], (t, f)
    print("selftest passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--backtest", action="store_true"); ap.add_argument("--picks", action="store_true"); ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--cache", default="cache_5y"); ap.add_argument("--days", type=int, default=365); a = ap.parse_args(); write_rules()
    if a.selftest: selftest()
    elif a.backtest: backtest(a.cache, a.days)
    elif a.picks: picks_main()
