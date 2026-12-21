"""CPR video rules (sub-tab of the CPR Strategy page): the Dhan Tamil / @cprbykgs CPR video series (11 videos) turned into exact rules.
One engine for the 1-year backtest, the live paper test and the next-session stock selection.

  Day type first (before the open, daily CPR on the 5-minute chart):
    NO TRADE ZONE  wide CPR, outside CPR, overlapping CPR (2+ days), candles stuck inside the CPR      -> no directional trade
  Breakout family  NAR narrow CPR   INS inside CPR   ASC ascending CPR (CE only)   DES descending CPR (PE only)
                   APB ascending CPR pullback to TC (CE)   DPB descending CPR pullback to BC (PE)
  Mean reversion   TRV trend reversal CPR   VIR virgin CPR   CAM Camarilla R3/S3 inside CPR   ATT CPR attract candle
  Swing (stocks)   SWM daily chart + monthly CPR   SWW hourly chart + weekly CPR

The videos give the ideas but no numbers for stop-loss, targets or widths; every number below is ours and is written in RULES.
Signals use CLOSED 5-minute candles only; the entry is the OPEN of the next candle. If one candle touches the stop and the
target, the stop counts first. Intraday trades end at the 15:15 open. Option P&L is an ESTIMATE (ATM option, Rs 20,000 premium,
Black-Scholes from the real underlying move, charges and 0.5% slippage each side). This module does NOT trade live: in the
1-year backtest (Dec 2025 - Dec 2026, 221 F&O symbols) every setup lost money, so the live CPR Strategy stays on S3 (cpr_atr_strategy.py).
What runs here: the backtest of all 12 setups, and every evening the next session's day-type board (no-trade zones, narrow/inside/
ascending/descending, virgin CPRs, Camarilla R3/S3 inside CPR). No orders are placed.

  python cpr_video_rules.py --backtest [--cache cache_5y] [--days 365]   -> docs/cpr_video_bt.json
  python cpr_video_rules.py --picks                                       -> docs/cpr_video_board.json (next session's day-type board)
  python cpr_video_rules.py --selftest"""
from __future__ import annotations
import argparse, json, math, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import ndtr

OUT_BT, OUT_PICKS, OUT_RULES = Path("docs/cpr_video_bt.json"), Path("docs/cpr_video_board.json"), Path("docs/cpr_video_rules.json")
INDICES = ("NIFTY", "BANKNIFTY", "FINNIFTY")
NB, EXIT_BAR = 75, 72                       # 75 five-minute candles 09:15-15:25; bar 72 = 15:15
FIRST_SIG, LAST_SIG = 2, 57                 # signal candles 09:25 .. 14:00
PREMIUM, COST_PCT, MIN_RISK = 20000.0, 0.05, 0.20
NARROW_X, WIDE_X, LOOKBACK = 0.65, 1.50, 10  # CPR width vs the median of the last 10 sessions' widths
BO_SL_ATR, TGT_MULT = 0.0, 1.0           # 0 = breakout candle extreme (video); >0 = level -/+ that many daily ATR
INSIDE_HOUR = 12                             # first 12 candles (1 hour) all closing inside the CPR = "candles inside CPR" day
VIRGIN_DAYS = 10
ALL_STRATS = {"NAR": "Narrow CPR breakout", "INS": "Inside CPR breakout", "ASC": "Ascending CPR breakout (CE)", "DES": "Descending CPR breakdown (PE)",
              "APB": "Ascending CPR pullback to TC (CE)", "DPB": "Descending CPR pullback to BC (PE)",
              "TRV": "Trend reversal CPR", "VIR": "Virgin CPR reversal", "CAM": "Camarilla inside CPR reversal", "ATT": "CPR attract candle",
              "SWM": "Swing: daily chart + monthly CPR", "SWW": "Swing: hourly chart + weekly CPR"}
FAMILY = {"NAR": "Breakout", "INS": "Breakout", "ASC": "Breakout", "DES": "Breakout", "APB": "Breakout", "DPB": "Breakout",
          "TRV": "Mean reversion", "VIR": "Mean reversion", "CAM": "Mean reversion", "ATT": "Mean reversion", "SWM": "Swing", "SWW": "Swing"}
SWING = ("SWM", "SWW")
ACTIVE = list(ALL_STRATS)                    # the board lists every setup a day is ready for; nothing here trades live

RULES = {
 "DAY": dict(when="Every session starts with the day type, from yesterday's high, low, close: P=(H+L+C)/3, BC=(H+L)/2, TC=2P-BC. Width = (TC-BC)/P. "
             "NARROW = width below 0.65x the median width of the last 10 sessions; WIDE = above 1.5x; else MEDIUM (the videos compare with previous days by eye). "
             "ASCENDING = today's whole CPR above yesterday's; DESCENDING = below; INSIDE = inside yesterday's; OUTSIDE = covers yesterday's on both sides.",
             entry="NO TRADE ZONE (no directional trade, option buyers stay out): WIDE, OUTSIDE, OVERLAPPING (today overlaps yesterday and yesterday overlaps the day before), "
                   "or the first hour (12 candles) all closing inside TC-BC (then only a clean breakout of R1+PDH / S1+PDL is allowed).",
             stop="Previous-day range (PDH-PDL) small vs its 10-day median = trending hint; large = range hint (expiry videos). Shown on the selection, not a filter.",
             target="", exit=""),
 "NAR": dict(when="Narrow CPR, not a no-trade day. Both sides.", entry="A 5-minute candle closes above both R1 and the previous-day high (PE: below S1 and PDL), the candle before did not. Buy at the next open.",
             stop="The breakout candle's low (PE: high), at least 0.20% away.", target="The first of R2, R3, R4 at least 1x the risk away (else 2x the risk). Stop to cost at 1x the risk.", exit="Stop, target or 15:15."),
 "INS": dict(when="Inside CPR (today's CPR inside yesterday's), not a no-trade day. Both sides.", entry="Same as NAR: close beyond R1 + PDH (PE: S1 + PDL).", stop="Breakout candle's low/high.", target="First of R2/R3/R4 >= 1x risk.", exit="Stop, target or 15:15."),
 "ASC": dict(when="Ascending CPR, not narrow/inside (those are NAR/INS), not a no-trade day. CE only.", entry="Close above R1 + PDH.", stop="Breakout candle's low.", target="First of R2/R3/R4 >= 1x risk.", exit="Stop, target or 15:15."),
 "DES": dict(when="Descending CPR. PE only.", entry="Close below S1 + PDL.", stop="Breakout candle's high.", target="First of S2/S3/S4 >= 1x risk.", exit="Stop, target or 15:15."),
 "APB": dict(when="Ascending CPR, the day opens above TC, not a no-trade day.", entry="A candle dips to TC (low within 0.1%), closes back above TC and is green (CPR acts as support). Buy at the next open.",
             stop="Below BC, at least 0.20%.", target="The first of R1 / PDH at least 1x the risk away (else 2x risk). Stop to cost at 1x.", exit="Stop, target or 15:15. Dead if a candle closes below BC first."),
 "DPB": dict(when="Descending CPR, the day opens below BC.", entry="A candle rises to BC, closes back below and is red (CPR acts as resistance).", stop="Above TC.", target="First of S1 / PDL >= 1x risk.", exit="Stop, target or 15:15."),
 "TRV": dict(when="Ascending CPR (bullish) that breaks DOWN, or descending CPR that breaks UP; not a no-trade day.",
             entry="Ascending: the first candle that closes below BC after the day traded above it -> PE. Descending: first close above TC -> CE. Next open.",
             stop="The far side of the CPR (TC for PE, BC for CE) or the signal candle's extreme, whichever is farther, at least 0.20%.", target="First of S1 / PDL / S2 (CE: R1 / PDH / R2) >= 1x risk.", exit="Stop, target or 15:15."),
 "VIR": dict(when="A virgin CPR: a CPR from the last 10 sessions that price never touched on its own day or since. Not a no-trade day.",
             entry="Price reaches the virgin zone and rejects: candle high enters the zone from below and closes back under it, red -> PE (mirror from above -> CE).",
             stop="The far side of the virgin zone or the candle's extreme, at least 0.20%.", target="Today's pivot if at least 1x the risk away, else 2x the risk.", exit="Stop, target or 15:15."),
 "CAM": dict(when="Yesterday's Camarilla R3 = C + 1.1(H-L)/4 or S3 = C - 1.1(H-L)/4 falls inside today's CPR (or within 0.1%). Camarilla S1/R1/S2/R2 are ignored.",
             entry="Price comes up into the CPR+R3/S3 zone and closes back below it red -> PE; price comes down into it and closes back above green -> CE.",
             stop="Far side of the zone or the candle's extreme, at least 0.20%.", target="PE: first of PDL / S1 >= 1x risk; CE: PDH / R1.", exit="Stop, target or 15:15."),
 "ATT": dict(when="Not a no-trade day. Price stretches far from the CPR to R1 or the previous-day high (PE) / S1 or PDL (CE).",
             entry="The candle touches R1 or PDH and closes back below it, red, upper wick at least 30% of the candle (failed breakout) -> PE. Mirror at S1/PDL -> CE.",
             stop="The candle's high (CE: low), at least 0.20%.", target="The CPR (TC for PE, BC for CE), only if at least 1.2x the risk away.", exit="Stop, target or 15:15."),
 "SWM": dict(when="Stocks. Daily chart + this month's CPR (from last month's H/L/C). Wide monthly CPR -> 25% size (P&L counted at 25%).",
             entry="Long: a green daily candle takes support at the monthly CPR (low within 0.3% of TC, close above TC) or closes above TC from below. Short: red candle rejecting BC or closing below BC.",
             stop="Exit at the close when a daily candle closes below the entry candle's low (short: above its high).", target="Previous month high or monthly R1, the first at least 1% away (short: PML / S1).", exit="Stop, target or 20 sessions."),
 "SWW": dict(when="Stocks. Hourly chart + this week's CPR (from last week's H/L/C). R2 breakouts are skipped (rare on hourly).",
             entry="Long A: green hourly candle supported at weekly TC -> target weekly R1. Long B: hourly close above weekly R1 -> target R2. Shorts mirrored at BC / S1.",
             stop="Exit at the close when an hourly candle closes below the entry candle's low (short: above its high).", target="R1 (A) or R2 (B).", exit="Stop, target or 5 sessions."),
}
WHEN_NOT = ["No trade zone days (wide, outside, overlapping CPR, candles stuck inside the CPR): no directional trade. Only option SELLERS trade these days (videos 3, 7, 8, 11).",
            "No new intraday entry before 09:30 or after 14:05; everything intraday is closed at 15:15.",
            "Never sell straddles on a narrow-CPR expiry; on expiry option buyers use deep ITM options (video 8).",
            "Monthly options: buy in the first two weeks, sell after the 15th-16th (video 6).",
            "Stop for the day after 2 losses in a row (your rule; the backtest counts every trade)."]


# ---------------------------------------------------------------- data
def naive(d):
    d = d[[c for c in ("datetime", "open", "high", "low", "close", "volume", "is_forming") if c in d]].copy()
    if "is_forming" in d: d = d[~d["is_forming"].astype(bool)].drop(columns="is_forming")
    t = pd.to_datetime(d["datetime"])
    if t.dt.tz is not None: t = t.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    d["datetime"] = t.astype("datetime64[ns]"); return d.sort_values("datetime").drop_duplicates("datetime", keep="last").reset_index(drop=True)


def grid(df, is_index):
    t = df["datetime"]; b = ((t.dt.hour * 60 + t.dt.minute - 555) // 5).to_numpy(); ok = (b >= 0) & (b < NB); df, b = df[ok], b[ok]
    days = pd.Index(sorted(df["datetime"].dt.normalize().unique())); di = days.get_indexer(df["datetime"].dt.normalize()); nd = len(days)
    G = {k: np.full((nd, NB), np.nan) for k in ("o", "h", "l", "c", "v")}
    for k, col in zip("ohlcv", ("open", "high", "low", "close", "volume")): G[k][di, b] = df[col].to_numpy(float)
    real = ~np.isnan(G["c"]); G["v"] = np.nan_to_num(G["v"]); G["real"] = real
    for d in range(nd):
        if not real[d].any(): continue
        last = G["o"][d][real[d]][0]
        for k in range(NB):
            if real[d, k]: last = G["c"][d, k]
            else: G["o"][d, k] = G["h"][d, k] = G["l"][d, k] = G["c"][d, k] = last
    D = pd.DataFrame({"o": [G["o"][d][real[d]][0] if real[d].any() else np.nan for d in range(nd)], "h": np.nanmax(np.where(real, G["h"], np.nan), 1) if nd else [],
                      "l": np.nanmin(np.where(real, G["l"], np.nan), 1) if nd else [], "c": [G["c"][d][real[d]][-1] if real[d].any() else np.nan for d in range(nd)], "v": G["v"].sum(1)}, index=days)
    pc = D.c.shift(1); tr = pd.concat([D.h - D.l, (D.h - pc).abs(), (D.l - pc).abs()], axis=1).max(axis=1)
    D["atr"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=10).mean(); D["hv"] = (np.log(D.c / pc).rolling(20, min_periods=10).std() * math.sqrt(252)).clip(.12, .8)
    wk = days.to_period("W-FRI"); G["W"] = D.groupby(wk).agg(h=("h", "max"), l=("l", "min"), c=("c", "last")); G["wkidx"] = G["W"].index.get_indexer(wk)
    mo = days.to_period("M"); G["M"] = D.groupby(mo).agg(h=("h", "max"), l=("l", "min"), c=("c", "last")); G["moidx"] = G["M"].index.get_indexer(mo)
    return days, G, D


def cpr(h, l, c):
    p = (h + l + c) / 3; bc = (h + l) / 2; tc = 2 * p - bc; lo, hi = min(bc, tc), max(bc, tc); r = h - l
    return dict(p=p, lo=lo, hi=hi, w=(hi - lo) / p * 100, r1=2 * p - l, s1=2 * p - h, r2=p + r, s2=p - r, r3=h + 2 * (p - l), s3=l - 2 * (h - p),
                r4=h + 3 * (p - l), s4=l - 3 * (h - p), cr3=c + 1.1 * r / 4, cs3=c - 1.1 * r / 4)


def overlap(a, b): return a["lo"] <= b["hi"] and b["lo"] <= a["hi"]


def ctx(D, k):
    """levels and day type for the session AFTER daily row k (rows <= k only)."""
    if k < LOOKBACK + 2 or not np.isfinite(D.atr.iloc[k]): return None
    r = D.iloc[k]; x = cpr(r.h, r.l, r.c); y = cpr(*D.iloc[k - 1][["h", "l", "c"]]); z = cpr(*D.iloc[k - 2][["h", "l", "c"]])
    ws = [cpr(*D.iloc[j][["h", "l", "c"]])["w"] for j in range(k - LOOKBACK, k)]; med = float(np.median(ws))
    typ = "NARROW" if x["w"] < NARROW_X * med else "WIDE" if x["w"] > WIDE_X * med else "MEDIUM"
    rel = ("ascending" if x["lo"] > y["hi"] else "descending" if x["hi"] < y["lo"] else "inside" if (x["hi"] <= y["hi"] and x["lo"] >= y["lo"])
           else "outside" if (x["hi"] >= y["hi"] and x["lo"] <= y["lo"]) else "overlap")
    ovl = overlap(x, y) and overlap(y, z)
    rng = (D.h - D.l) / D.c * 100; pdr = float(rng.iloc[k]); pdr_med = float(rng.iloc[k - LOOKBACK:k].median())
    nt = "WIDE CPR" if typ == "WIDE" else "OUTSIDE CPR" if rel == "outside" else "OVERLAPPING CPR" if ovl and rel not in ("ascending", "descending") else ""
    virgin = []
    for j in range(max(1, k - VIRGIN_DAYS + 1), k + 1):                     # CPR of session j (built from row j-1), untouched on day j..k
        q = D.iloc[j - 1]; v = cpr(q.h, q.l, q.c)
        if all(D.l.iloc[m] > v["hi"] or D.h.iloc[m] < v["lo"] for m in range(j, k + 1)): virgin.append((v["lo"], v["hi"], str(D.index[j].date())))
    return dict(x, ph=r.h, pl=r.l, pc=r.c, atr=float(r.atr), typ=typ, rel=rel, ovl=ovl, nt=nt, med=med, pdr=pdr, pdr_med=pdr_med, trend_hint=pdr < .8 * pdr_med,
                virgin=virgin, hv=float(r.hv) if np.isfinite(r.hv) else .25)


def tag(X):
    """breakout setup of the day (one label) + allowed sides."""
    if X["typ"] == "NARROW": return "NAR", (1, -1)
    if X["rel"] == "inside": return "INS", (1, -1)
    if X["rel"] == "ascending": return "ASC", (1,)
    if X["rel"] == "descending": return "DES", (-1,)
    return None, ()


# ---------------------------------------------------------------- option estimate
def opt_pct(entry, exit, sessions, iv, ce, dte=15.0):
    w = 1.0 if ce else -1.0
    def bs(s, d):
        t = max(d / 365, 1 / 8760); v = max(iv, .12) * math.sqrt(t); d1 = (math.log(s / entry) + .07 * t) / v + v / 2
        return max(w * (s * ndtr(w * d1) - entry * math.exp(-.07 * t) * ndtr(w * (d1 - v))), .05)
    x = bs(exit, max(dte - sessions * 365 / 252, .1)) * .995 / (bs(entry, dte) * 1.005); sell = PREMIUM * x; turn = PREMIUM + sell
    ch = 40 + sell * .0015 + turn * .0003553 + turn * 1e-6 + PREMIUM * .00003 + (40 + turn * .0003563) * .18
    return (x - 1) * 100 - ch / PREMIUM * 100


# ---------------------------------------------------------------- intraday
def follow(G, d, b, s, stop, tgt, last):
    o, h, l = (G[k][d] for k in "ohl"); e = o[b]; risk = (e - stop) * s; be = False
    for k in range(b, min(EXIT_BAR, last + 1)):
        lo, hi = (l[k], h[k]) if s > 0 else (h[k], l[k])
        if (lo - stop) * s <= 0: return ("STOP" if not be else "COST"), k, (o[k] if (o[k] - stop) * s < 0 else stop)
        if (hi - tgt) * s >= 0: return "TARGET", k, tgt
        if not be and (hi - (e + s * risk)) * s >= 0: stop = e + s * e * .0005; be = True
    if last >= EXIT_BAR: return "15:15", EXIT_BAR, o[EXIT_BAR]
    return "OPEN", last, G["c"][d][last]


def hm(b): m = 555 + 5 * b; return f"{m // 60:02d}:{m % 60:02d}"


def first_tgt(e, s, levels, risk, mult=1.0, fallback=2.0):
    for z in sorted([z for z in levels if (z - e) * s >= mult * risk], key=lambda z: (z - e) * s): return z
    return e + s * fallback * risk if fallback else None


def day_trades(sym, days, G, D, d, nifty=None, last=EXIT_BAR, use_nt=True, only=None):
    """all intraday setups of day d. one trade per setup and side. last = newest closed candle (live)."""
    X = ctx(D, d - 1)
    if X is None or not G["real"][d].any(): return []
    want = lambda k: k in (only or ALL_STRATS)
    o, h, l, c = (G[k][d] for k in "ohlc"); real = G["real"][d]; O = o[0]; lo, hi, P = X["lo"], X["hi"], X["p"]; out = []; done = set()
    inside_hr = last >= INSIDE_HOUR - 1 and all(lo <= c[k] <= hi for k in range(INSIDE_HOUR) if real[k])
    nt = X["nt"] or ("CANDLES INSIDE CPR" if inside_hr else "")
    def add(st, b, s, stop, tgt, note=""):
        """signal candle b closed -> entry at b+1 open."""
        if (st, s) in done: return
        done.add((st, s)); base = dict(strategy=st, symbol=sym, side="CE" if s > 0 else "PE", date=str(days[d].date()), signal=hm(b), entry_time=hm(b + 1), day=X["typ"] + "/" + X["rel"], note=note, hv=X["hv"])
        if b + 1 > last:                                                    # entry candle not open yet (live): announce
            out.append(dict(base, entry=round(c[b], 2), stop=round(stop, 2), target=round(tgt, 2) if tgt else None, status="NEW", exit_time="", exit=round(c[b], 2), bars=1)); return
        e = o[b + 1]; stop = min(stop, e * (1 - MIN_RISK / 100)) if s > 0 else max(stop, e * (1 + MIN_RISK / 100)); r = (e - stop) * s
        if callable(tgt): tgt = tgt(e, r)
        if tgt is None or (tgt - e) * s <= 0: return
        status, k, px = follow(G, d, b + 1, s, stop, tgt, last)
        out.append(dict(base, entry=round(e, 2), stop=round(stop, 2), target=round(tgt, 2), status=status, exit_time=hm(k) if status != "OPEN" else "", exit=round(px, 2), bars=max(k - b - 1, 1)))
    ok = lambda b: real[b] and b + 1 < EXIT_BAR
    pos = lambda b: (c[b] - l[b]) / max(h[b] - l[b], 1e-9)
    lvl_up, lvl_dn = max(X["r1"], X["ph"]), min(X["s1"], X["pl"])
    bt, sides = tag(X)
    blocked = bool(X["nt"]) and use_nt                                     # day-level no-trade zone
    for b in range(FIRST_SIG, min(LAST_SIG, last) + 1):
        if not ok(b): continue
        early_inside = use_nt and inside_hr and b >= INSIDE_HOUR - 1
        # ---- breakout: close beyond R1+PDH / S1+PDL (allowed on a candles-inside day: that IS the clean breakout)
        if bt and not blocked and want(bt):
            for s in sides:
                lvl = lvl_up if s > 0 else lvl_dn
                if (c[b] - lvl) * s > 0 and (c[b - 1] - lvl) * s <= 0:
                    add(bt, b, s, (l[b] if s > 0 else h[b]) if not BO_SL_ATR else lvl - s * BO_SL_ATR * X["atr"], lambda e, r, s=s: first_tgt(e, s, (X["r2"], X["r3"], X["r4"]) if s > 0 else (X["s2"], X["s3"], X["s4"]), r, TGT_MULT))
        if blocked or early_inside: continue
        # ---- pullback to the CPR on ascending / descending days
        if X["rel"] == "ascending" and O > hi and want("APB") and ("APB", 1) not in done and min(c[:b]) > lo:
            if l[b] <= hi * 1.001 and c[b] > hi and c[b] > o[b]: add("APB", b, 1, lo * .999, lambda e, r: first_tgt(e, 1, (X["r1"], X["ph"]), r))
        if X["rel"] == "descending" and O < lo and want("DPB") and ("DPB", -1) not in done and max(c[:b]) < hi:
            if h[b] >= lo * .999 and c[b] < lo and c[b] < o[b]: add("DPB", b, -1, hi * 1.001, lambda e, r: first_tgt(e, -1, (X["s1"], X["pl"]), r))
        # ---- trend reversal CPR
        if want("TRV"):
            if X["rel"] == "ascending" and c[b] < lo and c[b - 1] >= lo and max(h[:b + 1]) > hi:
                add("TRV", b, -1, max(hi, h[b]), lambda e, r: first_tgt(e, -1, (X["s1"], X["pl"], X["s2"]), r))
            if X["rel"] == "descending" and c[b] > hi and c[b - 1] <= hi and min(l[:b + 1]) < lo:
                add("TRV", b, 1, min(lo, l[b]), lambda e, r: first_tgt(e, 1, (X["r1"], X["ph"], X["r2"]), r))
        # ---- virgin CPR
        if want("VIR"):
            for vlo, vhi, vd in X["virgin"]:
                if O < vlo and h[b] >= vlo and c[b] < vlo and c[b] < o[b] and max(h[:b]) < vlo:
                    add("VIR", b, -1, max(vhi, h[b]), lambda e, r: first_tgt(e, -1, (P,), r), "virgin CPR of " + vd)
                if O > vhi and l[b] <= vhi and c[b] > vhi and c[b] > o[b] and min(l[:b]) > vhi:
                    add("VIR", b, 1, min(vlo, l[b]), lambda e, r: first_tgt(e, 1, (P,), r), "virgin CPR of " + vd)
        # ---- Camarilla R3/S3 inside CPR
        if want("CAM"):
            for cam in (X["cr3"], X["cs3"]):
                if not (lo * .999 <= cam <= hi * 1.001): continue
                zl, zh = min(lo, cam), max(hi, cam)
                if O < zl and h[b] >= zl and c[b] < zl and c[b] < o[b]: add("CAM", b, -1, max(zh, h[b]), lambda e, r: first_tgt(e, -1, (X["pl"], X["s1"]), r))
                if O > zh and l[b] <= zh and c[b] > zh and c[b] > o[b]: add("CAM", b, 1, min(zl, l[b]), lambda e, r: first_tgt(e, 1, (X["ph"], X["r1"]), r))
        # ---- CPR attract candle
        if want("ATT"):
            rg = max(h[b] - l[b], 1e-9); up_l = min(X["r1"], X["ph"]); dn_l = max(X["s1"], X["pl"])
            if h[b] >= up_l and c[b] < up_l and c[b] < o[b] and (h[b] - max(o[b], c[b])) / rg >= .3 and up_l > hi:
                add("ATT", b, -1, h[b] * 1.0005, lambda e, r: first_tgt(e, -1, (hi,), r, 1.2, None))
            if l[b] <= dn_l and c[b] > dn_l and c[b] > o[b] and (min(o[b], c[b]) - l[b]) / rg >= .3 and dn_l < lo:
                add("ATT", b, 1, l[b] * .9995, lambda e, r: first_tgt(e, 1, (lo,), r, 1.2, None))
    return out


# ---------------------------------------------------------------- swing (stocks)
def swing_monthly(sym, days, G, D, start=0):
    if sym in INDICES: return []
    M, mi = G["M"], G["moidx"]; out = []; n = len(D); d = max(start, 25); busy = -1
    while d < n:
        if d <= busy or mi[d] < 1: d += 1; continue
        pm = M.iloc[mi[d] - 1]; x = cpr(pm.h, pm.l, pm.c); r = D.iloc[d]; pv = D.iloc[d - 1]
        wide = False
        if mi[d] >= 2: q = M.iloc[mi[d] - 2]; wide = x["w"] > WIDE_X * cpr(q.h, q.l, q.c)["w"]
        sig = 0
        if r.c > r.o and ((r.l <= x["hi"] * 1.003 and r.c > x["hi"]) or (pv.c <= x["hi"] < r.c)): sig = 1
        elif r.c < r.o and ((r.h >= x["lo"] * .997 and r.c < x["lo"]) or (pv.c >= x["lo"] > r.c)): sig = -1
        if not sig: d += 1; continue
        s = sig; tl = [z for z in ((pm.h, x["r1"]) if s > 0 else (pm.l, x["s1"])) if (z / r.c - 1) * 100 * s >= 1]
        if not tl: d += 1; continue
        tgt = min(tl, key=lambda z: (z - r.c) * s); ref = r.l if s > 0 else r.h
        base = dict(strategy="SWM", symbol=sym, side="CE" if s > 0 else "PE", signal=str(days[d].date()), entry_time="09:15", day=("wide" if wide else "") + " monthly CPR", note="25% size" if wide else "", size=.25 if wide else 1.0, hv=float(r.hv) if np.isfinite(r.hv) else .25)
        if d == n - 1: out.append(dict(base, date="next session", entry=round(r.c, 2), stop=round(ref, 2), target=round(tgt, 2), status="NEW", exit_time="", exit=round(r.c, 2), bars=1)); break
        e = D.o.iloc[d + 1]; status, px, k = "OPEN", D.c.iloc[n - 1], n - 1
        for k in range(d + 1, min(d + 21, n)):
            q = D.iloc[k]
            if ((q.h if s > 0 else q.l) - tgt) * s >= 0: status, px = "TARGET", (q.o if (q.o - tgt) * s > 0 else tgt); break
            if (q.c - ref) * s < 0: status, px = "STOP", q.c; break
            if k == d + 20: status, px = "20 DAYS", q.c; break
        else: k = n - 1
        out.append(dict(base, date=str(days[d + 1].date()), entry=round(e, 2), stop=round(ref, 2), target=round(tgt, 2), status=status, exit_time=str(days[k].date()) if status != "OPEN" else "", exit=round(px, 2), bars=max(k - d, 1)))
        busy = k; d += 1
    return out


def hourly(G, d):
    """hourly bars of day d from the 5-minute grid: 09:15, 10:15, ... 15:15."""
    o, h, l, c = (G[k][d] for k in "ohlc"); R = []
    for a in range(0, NB, 12):
        z = slice(a, min(a + 12, NB)); R.append((o[a], h[z].max(), l[z].min(), c[min(a + 11, NB - 1)]))
    return R


def swing_weekly(sym, days, G, D, start=0, last=None):
    if sym in INDICES: return []
    W, wi = G["W"], G["wkidx"]; n = len(days); out = []; bars = []
    for d in range(max(start, 25), n):
        for j, hb in enumerate(hourly(G, d)): bars.append((d, j, *hb))
    i = 0; busy = -1
    while i < len(bars):
        d, j, o, h, l, c = bars[i]
        if i <= busy or wi[d] < 1: i += 1; continue
        if d == n - 1 and last is not None and (j + 1) * 12 - 1 > last: break   # live: hourly candle not closed yet
        pw = W.iloc[wi[d] - 1]; x = cpr(pw.h, pw.l, pw.c); pc_ = bars[i - 1][5] if i else c; sig = 0
        if c > o and l <= x["hi"] * 1.002 and c > x["hi"] and c < x["r1"]: sig, tgt, why = 1, x["r1"], "support at weekly CPR"
        elif pc_ <= x["r1"] < c and c < x["r2"]: sig, tgt, why = 1, x["r2"], "weekly R1 breakout"
        elif c < o and h >= x["lo"] * .998 and c < x["lo"] and c > x["s1"]: sig, tgt, why = -1, x["s1"], "rejected at weekly CPR"
        elif pc_ >= x["s1"] > c and c > x["s2"]: sig, tgt, why = -1, x["s2"], "weekly S1 breakdown"
        if not sig or i + 1 >= len(bars): i += 1; continue
        s = sig; ref = l if s > 0 else h; e = bars[i + 1][2]
        if (tgt - e) * s <= 0: i += 1; continue
        status, px, k = "OPEN", bars[-1][5], len(bars) - 1
        for k in range(i + 1, len(bars)):
            _, _, qo, qh, ql, qc = bars[k][:6]
            if ((qh if s > 0 else ql) - tgt) * s >= 0: status, px = "TARGET", (qo if (qo - tgt) * s > 0 else tgt); break
            if (qc - ref) * s < 0: status, px = "STOP", qc; break
            if bars[k][0] - d >= 5: status, px = "5 DAYS", qc; break
        out.append(dict(strategy="SWW", symbol=sym, side="CE" if s > 0 else "PE", date=str(days[bars[i + 1][0]].date()), signal=str(days[d].date()) + " " + hm(j * 12 + 11),
                        entry_time=hm(bars[i + 1][1] * 12), day="weekly CPR", note=why, entry=round(e, 2), stop=round(ref, 2), target=round(tgt, 2), status=status,
                        exit_time=(str(days[bars[k][0]].date()) + " " + hm(bars[k][1] * 12 + 11)) if status != "OPEN" else "", exit=round(px, 2), bars=max(bars[k][0] - d, 1), hv=float(D.hv.iloc[d]) if np.isfinite(D.hv.iloc[d]) else .25))
        busy = k; i += 1
    return out


def score(t):
    s = 1 if t["side"] == "CE" else -1; e, x = t["entry"], t["exit"]; sz = t.pop("size", 1.0)
    t["move"] = round((x / e - 1) * 100 * s - COST_PCT, 3)
    sw = t["strategy"] in SWING; sess = t["bars"] if sw else t["bars"] * 5 / 375
    t["opt"] = round(opt_pct(e, x, sess, t.get("hv", .25), s > 0, 25.0 if sw else 15.0), 2); t["rs"] = round(PREMIUM * sz * t["opt"] / 100); t.pop("hv", None); return t


# ---------------------------------------------------------------- stock selection
def pick_row(sym, days, G, D, k):
    X = ctx(D, k)
    if X is None: return None
    bt, sides = tag(X); r = D.iloc[k]; armed = []
    if not X["nt"]:
        if bt: armed.append(bt)
        if X["rel"] == "ascending": armed += ["APB", "TRV"]
        if X["rel"] == "descending": armed += ["DPB", "TRV"]
        if X["virgin"]: armed.append("VIR")
        if lo_in(X): armed.append("CAM")
        armed.append("ATT")
    armed = [a for a in armed if a in ACTIVE]
    sc = (3 if X["typ"] == "NARROW" else 0) + (2 if X["rel"] == "inside" else 0) + (1 if X["rel"] in ("ascending", "descending") else 0) + (1 if X["trend_hint"] else 0) + (1 if X["virgin"] else 0) - (5 if X["nt"] else 0)
    return dict(symbol=sym, close=round(r.c, 2), p=round(X["p"], 2), tc=round(X["hi"], 2), bc=round(X["lo"], 2), r1=round(X["r1"], 2), s1=round(X["s1"], 2), r2=round(X["r2"], 2), s2=round(X["s2"], 2),
                pdh=round(X["ph"], 2), pdl=round(X["pl"], 2), width=round(X["w"], 3), wmed=round(X["med"], 3), type=X["typ"], rel=X["rel"], no_trade=X["nt"],
                pdr=round(X["pdr"], 2), pdr_med=round(X["pdr_med"], 2), trend_hint=X["trend_hint"], virgin=[dict(lo=round(a, 2), hi=round(b, 2), day=c) for a, b, c in X["virgin"]],
                cam=dict(r3=round(X["cr3"], 2), s3=round(X["cs3"], 2)), armed=armed, bias="CE" if X["rel"] == "ascending" else "PE" if X["rel"] == "descending" else "-", score=sc)


def lo_in(X): return any(X["lo"] * .999 <= z <= X["hi"] * 1.001 for z in (X["cr3"], X["cs3"]))


def picks_for(frames, next_date):
    rows, last = [], ""
    for s, f in frames.items():
        try:
            f = naive(f); f = f[f.datetime < pd.Timestamp(next_date)]
            if len(f) < 75 * 14: continue
            days, G, D = grid(f, s in INDICES); r = pick_row(s, days, G, D, len(D) - 1)
            if r: rows.append(r); last = max(last, str(days[-1].date()))
        except Exception as x: print(f"[CPR] {s}: {x!r}")
    rows.sort(key=lambda r: (-r["score"], r["width"] / max(r["wmed"], 1e-9)))
    return rows, last


# ---------------------------------------------------------------- backtest
_W = {}
def _bt_one(sym):
    f = _W["path"](sym)
    if f is None or not f.exists(): return sym, None, None
    try:
        df = naive(pd.read_parquet(f)); days, G, D = grid(df, sym in INDICES)
        if len(days) < 40: return sym, None, None
        start = int(np.searchsorted(days, _W["start"])); T, U = [], []
        for d in range(max(start, LOOKBACK + 3), len(days)):
            T += day_trades(sym, days, G, D, d)
            U += [t for t in day_trades(sym, days, G, D, d, use_nt=False) if t["strategy"] not in SWING]
        T += swing_monthly(sym, days, G, D, start=max(0, start - 1)) + swing_weekly(sym, days, G, D, start=max(0, start - 1))
        sd = str(_W["start"].date())
        T = [score(t) for t in T if t["status"] != "NEW" and t["date"] >= sd]; U = [score(t) for t in U if t["status"] != "NEW" and t["date"] >= sd]
        nt_only = [t for t in U if not any(t["strategy"] == q["strategy"] and t["date"] == q["date"] and t["side"] == q["side"] for q in T)]
        return sym, T, nt_only
    except Exception as x:
        print(f"[CPR] {sym}: {x!r}", flush=True); return sym, None, None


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
    if inst is None:
        import scanner_engine_time_filtered as e
        inst = e.load_dhan_instrument_map(e.WATCHLIST)
    cache = Path(cache); t0 = time.time()
    path = lambda s: (cache / f"{inst[s]['exchangeSegment']}_{inst[s]['securityId']}_5m.parquet") if s in inst else None
    nf = path("NIFTY")
    if nf is None or not nf.exists(): sys.exit("[CPR] NIFTY candles missing in the cache")
    nd_, _, _ = grid(naive(pd.read_parquet(nf)), True); end = nd_[-1]; start = end - pd.Timedelta(days=ndays); _W.update(path=path, start=start)
    with mp.Pool() as p: R = p.map(_bt_one, list(inst), chunksize=3)
    T = [t for _, x, _ in R if x for t in x]; NT = [t for _, _, y in R if y for t in y]; nsym = sum(1 for _, x, _ in R if x is not None); sess = int(((nd_ >= start) & (nd_ <= end)).sum())
    print(f"[CPR] {len(T)} trades, {nsym} symbols, {sess} sessions, {time.time() - t0:.0f}s", flush=True)
    T.sort(key=lambda t: (t["date"], t["entry_time"]))
    K = list(ALL_STRATS); S = {k: summarize([t for t in T if t["strategy"] == k], sess) for k in K}
    for k in K: S[k]["verdict"] = verdict(S[k])
    half = str((start + (end - start) / 2).date()); H = {k: [summarize([t for t in T if t["strategy"] == k and (t["date"] < half) == (i == 0)], sess // 2) for i in (0, 1)] for k in K}
    # a setup goes live only if it made money in BOTH halves of the year with at least 30 trades
    active = [k for k in K if S[k].get("trades", 0) >= 30 and S[k]["avg_rs"] > 0 and H[k][0].get("avg_rs", -1) > 0 and H[k][1].get("avg_rs", -1) > 0]
    TA = [t for t in T if t["strategy"] in active]; S["ALL"] = summarize(TA, sess); S["ALL"]["verdict"] = verdict(S["ALL"]) if TA else "no setup passed"
    S["NO_TRADE_DAYS"] = summarize([t for t in NT if t["strategy"] in ("NAR", "INS", "ASC", "DES", "APB", "DPB", "TRV", "VIR", "CAM", "ATT")], sess); S["NO_TRADE_DAYS"]["verdict"] = "what the same setups did on the skipped no-trade days" if NT else ""
    months = sorted({t["date"][:7] for t in T}); M = {k: [round(sum(t["rs"] for t in T if t["strategy"] == k and t["date"][:7] == m)) for m in months] for k in K}
    Mn = {k: [sum(1 for t in T if t["strategy"] == k and t["date"][:7] == m) for m in months] for k in K}
    cal = {}
    for t in TA:
        c = cal.setdefault(t["date"], {"n": 0, "rs": 0}); c["n"] += 1; c["rs"] += t["rs"]; c[t["strategy"]] = c.get(t["strategy"], 0) + t["rs"]
    syms = {}
    for t in T: syms.setdefault((t["strategy"], t["symbol"]), []).append(t["rs"])
    SY = {k: sorted([dict(symbol=s, n=len(v), net=round(sum(v)), win=round(100 * sum(x > 0 for x in v) / len(v))) for (kk, s), v in syms.items() if kk == k and len(v) >= 3], key=lambda r: -r["net"]) for k in K}
    cols = "strategy symbol side date signal entry_time entry stop target status exit_time exit move opt rs day note".split()
    OUT_BT.write_text(json.dumps(dict(generated_ist=datetime.now().strftime("%Y-%m-%d %H:%M"), data_from=str(start.date()), data_to=str(end.date()), sessions=sess, symbols=nsym, half=half,
                                      premium=PREMIUM, names=ALL_STRATS, family=FAMILY, active=active, summary=S, halves=H, months=months, monthly=M, monthly_n=Mn, calendar=cal,
                                      by_symbol={k: dict(best=v[:15], worst=v[-10:][::-1]) for k, v in SY.items()}, sample=[[t.get(c, "") for c in cols] for t in T[-300:]], cols=cols), separators=(",", ":"), default=float))
    print(json.dumps({k: (v.get("trades"), v.get("win"), v.get("avg_rs"), v.get("net_rs"), v.get("t_stat"), v.get("verdict")) for k, v in S.items()}, indent=1))
    print("halves:", {k: (H[k][0].get("avg_rs"), H[k][1].get("avg_rs")) for k in K}); print("would pass (money in both halves, 30+ trades):", active)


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
    if not rows and len(inst) > 50: sys.exit("[CPR] no symbols, not publishing")
    OUT_PICKS.write_text(json.dumps(dict(generated_ist=now.strftime("%Y-%m-%d %H:%M"), for_date=str(nx.date()), from_session=last, rows=rows), separators=(",", ":"), default=float))
    print(f"[CPR] picks for {nx.date()}: {len(rows)} symbols, {sum(1 for r in rows if not r['no_trade'])} tradable")


def write_rules():
    OUT_RULES.write_text(json.dumps(dict(version=2, names=ALL_STRATS, family=FAMILY, rules=RULES, when_not=WHEN_NOT,
                                                                    narrow_x=NARROW_X, wide_x=WIDE_X, premium=PREMIUM), indent=1))


# ---------------------------------------------------------------- self test
def selftest():
    rng = np.random.default_rng(1); out = []; px = 100.0
    for d in pd.bdate_range("2025-01-01", periods=300):
        for b in range(NB):
            o = px; px = px * (1 + rng.normal(0, .0011 if b else .003)); h, l = max(o, px) * (1 + abs(rng.normal(0, .0008))), min(o, px) * (1 - abs(rng.normal(0, .0008)))
            out.append((d + pd.Timedelta(minutes=555 + 5 * b), o, h, l, px, rng.integers(1000, 9000)))
    days, G, D = grid(pd.DataFrame(out, columns=["datetime", "open", "high", "low", "close", "volume"]), False); T = []
    for d in range(LOOKBACK + 3, len(days)): T += day_trades("AAA", days, G, D, d)
    T += swing_monthly("AAA", days, G, D) + swing_weekly("AAA", days, G, D); T = [score(t) for t in T if t["status"] != "NEW"]
    print("trades on random candles:", {k: sum(1 for t in T if t["strategy"] == k) for k in ALL_STRATS})
    for t in T:
        s = 1 if t["side"] == "CE" else -1
        assert t["strategy"] in SWING or (t["entry"] - t["stop"]) * s > 0, t
        if t["status"] == "TARGET" and t["strategy"] not in SWING: assert abs(t["exit"] - t["target"]) < 1e-6, t
    d = len(days) - 1; full_ = {(t["strategy"], t["side"]): t for t in day_trades("AAA", days, G, D, d)}
    for last in (20, 40, 60):
        for t in day_trades("AAA", days, G, D, d, last=last):
            f = full_.get((t["strategy"], t["side"]))
            if t["status"] not in ("NEW", "OPEN"): assert f and f["status"] == t["status"] and f["exit"] == t["exit"], (t, f)
    print("selftest passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--backtest", action="store_true"); ap.add_argument("--picks", action="store_true"); ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--cache", default="cache_5y"); ap.add_argument("--days", type=int, default=365); a = ap.parse_args(); write_rules()
    if a.selftest: selftest()
    elif a.backtest: backtest(a.cache, a.days)
    elif a.picks: picks_main()
