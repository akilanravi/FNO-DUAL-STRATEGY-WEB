"""Breakouts tab: weekly / monthly breakouts per sector + a short list of potential stocks. Pure functions, no API calls.

Weekly breakout  = price above the HIGH (bull) or below the LOW (bear) of the last completed week before the current session.
Monthly breakout = the same with the last completed calendar month.
Uses the daily candles the CPR swing scanner already holds in memory, so it adds no Dhan requests.

A WATCHLIST, not an entry signal. Replay (Mar-Dec 2026, 200 stocks, 985 top-5 picks; enter on a break of the previous day's high/low, stop 1 daily ATR,
target 1.5 ATR, max 3 days, 0.1% cost): -0.13% per trade on the stock price, 46% winners. So the page shows no stop/target here and tells the user to wait for a Strategy 2 signal."""
from __future__ import annotations
import numpy as np, pandas as pd

NEAR_PCT, PICKS = 1.0, 5                 # "about to break" distance in %, picks per side
MAX_STRETCH_ATR = 2.5                    # further than this past the broken level = too late to chase


def _wk(d): return tuple(d.isocalendar()[:2])
def _mo(d): return (d.year, d.month)
def _hl(h, l, mask): return (float(h[mask].max()), float(l[mask].min())) if mask.any() else None


def features(sym, sector, d, px, session, nxt):
    """d: COMPLETED daily candles with a 'date' column; session: date that px belongs to; nxt: next session the trigger is for."""
    if len(d) < 45: return None
    dates = list(d["date"]); h, l, c, v = (d[k].to_numpy(float) for k in ("high", "low", "close", "volume"))
    before = np.array([x < session for x in dates]); wk = [_wk(x) for x in dates]; mo = [_mo(x) for x in dates]
    pw = [w for w, b in zip(wk, before) if b and w < _wk(session)]; pm = [m for m, b in zip(mo, before) if b and m < _mo(session)]
    if not pw or not pm: return None
    W = _hl(h, l, np.array([w == pw[-1] for w in wk])); M = _hl(h, l, np.array([m == pm[-1] for m in mo]))
    NW = _hl(h, l, np.array([w == _wk(session) for w in wk])) if _wk(nxt) != _wk(session) else W      # weekly levels that count in the NEXT session
    NW = NW or W
    side = lambda p, lv: 1 if p > lv[0] else (-1 if p < lv[1] else 0)
    w, m = side(px, W), side(px, M)
    hist = c if dates[-1] < session else c[:-1]                          # closes before this session
    pc = float(hist[-1]); tr = np.maximum(h[1:] - l[1:], np.maximum(abs(h[1:] - c[:-1]), abs(l[1:] - c[:-1])))
    atr = float(pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]); e21 = float(pd.Series(c).ewm(span=21, adjust=False).mean().iloc[-1])
    vol = float(v[-1] / max(1.0, v[-21:-1].mean()))                      # last COMPLETED day's volume vs its 20-day average
    f = dict(symbol=sym, sector=sector, price=round(px, 2), chg_pct=round((px / pc - 1) * 100, 2), weekly=w, monthly=m, week_high=W[0], week_low=W[1], month_high=M[0], month_low=M[1],
             vol_x=round(vol, 2), atr=round(atr, 2), above_ema21=px > e21, new_week=bool(w and side(pc, W) != w), new_month=bool(m and side(pc, M) != m), last_high=float(h[-1]), last_low=float(l[-1]), next_week_high=NW[0], next_week_low=NW[1])
    return f


def sectors_of(fs):
    out = []
    for sec in sorted({f["sector"] for f in fs}):
        x = [f for f in fs if f["sector"] == sec]; n = len(x)
        if n < 3: continue
        r = dict(sector=sec, n=n, w_bull=sum(f["weekly"] > 0 for f in x), w_bear=sum(f["weekly"] < 0 for f in x), m_bull=sum(f["monthly"] > 0 for f in x), m_bear=sum(f["monthly"] < 0 for f in x),
                 trend_up=round(100 * sum(f["above_ema21"] for f in x) / n), chg_pct=round(float(np.median([f["chg_pct"] for f in x])), 2))
        net = (r["w_bull"] - r["w_bear"] + r["m_bull"] - r["m_bear"]) / (2 * n)          # -1 .. +1
        r["net"] = round(net * 100); r["bias"] = "BULL" if net >= .15 else ("BEAR" if net <= -.15 else "MIXED"); out.append(r)
    return sorted(out, key=lambda r: -r["net"])


def score(f, sg, bias):
    """0-100, higher = more things agree with the breakout side."""
    ok = {"Monthly breakout": 30 * (f["monthly"] == sg), "Weekly breakout": 25 * (f["weekly"] == sg), "Sector agrees": 20 * (bias == ("BULL" if sg > 0 else "BEAR")),
          "Volume up": 15 * (f["vol_x"] >= 1.5) or 8 * (f["vol_x"] >= 1.0), "Trend (EMA 21)": 10 * (f["above_ema21"] == (sg > 0))}
    return int(sum(ok.values())), [k for k, v in ok.items() if v]


def picks(fs, secs, n=PICKS):
    bias = {s["sector"]: s["bias"] for s in secs}; out = {"bull": [], "bear": []}
    for f in fs:
        sg = f["weekly"] or f["monthly"]
        if not sg or f["weekly"] == -f["monthly"] != 0: continue                     # no breakout, or week and month disagree
        lv = f["month_high" if sg > 0 else "month_low"] if f["monthly"] else f["week_high" if sg > 0 else "week_low"]
        if bias.get(f["sector"]) == ("BEAR" if sg > 0 else "BULL"): continue           # never against the sector
        if sg * (f["price"] - (f["week_high" if sg > 0 else "week_low"] if f["weekly"] else lv)) > MAX_STRETCH_ATR * f["atr"]: continue
        sc, why = score(f, sg, bias.get(f["sector"]))
        trig = f["last_high"] if sg > 0 else f["last_low"]
        out["bull" if sg > 0 else "bear"].append({**{k: f[k] for k in ("symbol", "sector", "price", "chg_pct", "vol_x", "weekly", "monthly", "new_week", "new_month")}, "side": "CE" if sg > 0 else "PE", "score": sc, "why": why,
                                                  "trigger": round(trig, 2)})
    for k in out: out[k] = sorted(out[k], key=lambda p: (-p["score"], -p["vol_x"], p["symbol"]))[:n]
    return out


def near(fs, n=8):
    """Stocks within NEAR_PCT of the weekly high / low that counts in the next session, not broken yet."""
    up = [(round((f["next_week_high"] / f["price"] - 1) * 100, 2), f["symbol"], f["sector"], f["price"], round(f["next_week_high"], 2)) for f in fs if f["price"] <= f["next_week_high"]]
    dn = [(round((1 - f["next_week_low"] / f["price"]) * 100, 2), f["symbol"], f["sector"], f["price"], round(f["next_week_low"], 2)) for f in fs if f["price"] >= f["next_week_low"]]
    pack = lambda x: [dict(away_pct=a, symbol=s, sector=q, price=p, level=lv) for a, s, q, p, lv in sorted(x) if a <= NEAR_PCT][:n]
    return {"bull": pack(up), "bear": pack(dn)}


def build(frames, prices, sector_of, now, nxt):
    """frames: {symbol: completed daily frame with 'date'}; prices: {symbol: latest price}; nxt: date of the session being prepared / traded."""
    trading = now.weekday() < 5 and now.hour * 60 + now.minute >= 9 * 60 + 15; fs = []
    for s, d in frames.items():
        if s not in sector_of or not prices.get(s) or not len(d): continue
        f = features(s, sector_of[s], d, float(prices[s]), now.date() if trading else d["date"].iloc[-1], nxt)
        if f: fs.append(f)
    secs = sectors_of(fs); tot = {k: sum(x[k] for x in secs) for k in ("n", "w_bull", "w_bear", "m_bull", "m_bear")}
    last = max((d["date"].iloc[-1] for d in frames.values() if len(d)), default=None)
    return {"session": str(now.date() if trading else last), "for_session": str(nxt), "total": tot, "sectors": secs, "picks": picks(fs, secs), "near": near(fs),
            "stocks": [{k: f[k] for k in ("symbol", "sector", "price", "chg_pct", "weekly", "monthly", "new_week", "new_month")} for f in sorted(fs, key=lambda f: -f["chg_pct"])]}
