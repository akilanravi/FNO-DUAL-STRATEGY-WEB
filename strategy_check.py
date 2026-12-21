"""Strategy check tab (Options Radar page): which strategies to use and which are not required, for an option BUYER.

Every scan it re-scores today's trades of all 11 votes (S1, S2, S3, 7 live setups, candle patterns) the way an option
buyer would feel them: the engine's own entry/exit on the stock, priced on an ATM option with Black-Scholes
(delta from the same formula), minus the real cost of crossing the bid/ask. It also checks whether more strategies
agreeing meant better results today. The verdicts (star / vote only / not required) come from the 5-year and 1-year
tests in research/RESULTS.md; one day can confirm or question them, never decide them.

Output: docs/strategy_check.json. Called by scanner_engine_time_filtered.py after trend_live.
"""
from __future__ import annotations
import json, statistics as st
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from math import erf, exp, log, sqrt
from pathlib import Path

D = Path("docs")
IV_STOCK, IV_INDEX, RATE = 0.28, 0.12, 0.065   # 21 Dec 2026 real ATM IV: MAXHEALTH 25-29%, DIVISLAB 29-30% (Kite quotes)
COST = 3.0           # % of premium for one round trip; real 21 Dec bid/ask: MAXHEALTH 1130CE 2.9%, DIVISLAB 12600PE 3.7%
INDEX = {"NIFTY", "BANKNIFTY", "FINNIFTY"}

# verdict: star = use it (has an edge over a random side in the 5-year test); vote = keep only as one of the 11 votes
# (the 70% test was built with all 11, so removing a vote would break that test); not = do not trade it on its own.
RULES = {
    "agree":    ("70%+ Strong, confirmed", "star", "8 of 11 agree + NIFTY 0.3%+ + daily trend, hold up to 3 days. Best result found in 5 years (+3.2% per option trade; 9 of 11: +7.1%). Last 12 months -0.75%, so paper trade first."),
    "ride":     ("Trend ride (S2 + NIFTY + daily trend)", "star", "Strategy 2 held up to 3 days only with NIFTY and the daily trend on its side. +0.24% per trade under strict pricing, clearly better than a random side (+4.1 points). Small, real edge."),
    "S2":       ("Strategy 2", "vote", "Alone, same day: about break-even at best (1 year -21,992 with real option decay). Useful as a vote and inside Trend ride."),
    "ema_x":    ("EMA 9/15 + RSI", "vote", "Alone: -1.12% per option trade over 5 years. Keep as a vote only."),
    "pivot_rt": ("Pivot R1/S1 retest", "vote", "Alone: -1.30% over 5 years. Keep as a vote only."),
    "orb":      ("ORB 15 min + Supertrend", "vote", "Alone: -1.23% over 5 years (PE side about +0.35%, not proven). Keep as a vote only."),
    "candle":   ("Candle patterns (top 10)", "vote", "They beat a random side, but none has a proven profit under strict pricing. Keep as a vote only."),
    "S1":       ("Strategy 1", "not", "Same entries as Strategy 2 with a tighter stop: more stop hits. 1 year -20,388; on small-gap stocks -47,875. Strategy 2 already covers it."),
    "S3":       ("Strategy 3 (SMC)", "not", "1 year -95,198, 20% of trades in profit. Worst of all."),
    "scalp":    ("Scalping (VWAP + EMA 9)", "not", "Too many trades for an option buyer: -1.26% each over 5 years, negative every year. Bid/ask eats the small moves."),
    "momentum": ("Momentum (big candle)", "not", "-0.97% each over 5 years even with all confirmations; enters after the move."),
    "orb_rt":   ("ORB retest", "not", "-1.43% each over 5 years, stop hit 60%: the retest is often the reversal."),
    "pdh_rt":   ("Yesterday high/low retest", "not", "-1.44% each over 5 years, stop hit 58%."),
}
B5_STATIC = {"agree": 3.2, "ride": 0.24, "S2": -0.9}   # research/RESULTS.md: agreement (strict, 3 days), trend ride (strict), S2 same day after 1% spread
ORDER = ["agree", "ride", "S2", "ema_x", "pivot_rt", "orb", "candle", "S1", "S3", "scalp", "momentum", "orb_rt", "pdh_rt"]
SL_WORDS = ("SL", "STOP LOSS")


def _N(x): return 0.5 * (1 + erf(x / sqrt(2)))


def last_tuesday(y, m):
    d = (datetime(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1))
    while d.weekday() != 1: d -= timedelta(days=1)
    return d.replace(hour=15, minute=30)


def expiry(sym, when):
    if sym in INDEX:                       # weekly, Tuesday
        d = when.replace(hour=15, minute=30)
        while d.weekday() != 1 or d < when: d += timedelta(days=1)
        return d
    e = last_tuesday(when.year, when.month)
    if e < when + timedelta(days=2): e = last_tuesday(when.year + (when.month == 12), when.month % 12 + 1)
    return e


def bs(S, K, when, exp_, iv, cp):
    t = max((exp_ - when).total_seconds() / 86400 / 365, 1e-6)
    d1 = (log(S / K) + (RATE + iv * iv / 2) * t) / (iv * sqrt(t)); d2 = d1 - iv * sqrt(t)
    if cp == "CE": return S * _N(d1) - K * exp(-RATE * t) * _N(d2), _N(d1)
    return K * exp(-RATE * t) * _N(-d2) - S * _N(-d1), _N(d1) - 1


def step(p, sym):
    if sym in INDEX: return 100 if sym == "BANKNIFTY" else 50
    for lim, s in ((100, 1), (250, 2.5), (500, 5), (1000, 10), (2500, 20), (5000, 50), (10000, 100), (25000, 250)):
        if p < lim: return s
    return 500


def option_trade(sym, side, day, t_in, entry, stock_pct, t_out):
    """ATM option bought at the stock entry, sold at the stock exit. Returns (strike, premium, delta, result % after cost)."""
    w_in = datetime.strptime(f"{day} {t_in}", "%Y-%m-%d %H:%M"); w_out = datetime.strptime(f"{day} {t_out or '15:25'}", "%Y-%m-%d %H:%M")
    e = expiry(sym, w_in); iv = IV_INDEX if sym in INDEX else IV_STOCK; k = step(entry, sym); K = round(entry / k) * k
    p0, dl = bs(entry, K, w_in, e, iv, side)
    x = entry * (1 + (1 if side == "CE" else -1) * stock_pct / 100)
    p1, _ = bs(x, K, max(w_out, w_in), e, iv, side)
    return K, round(p0, 2), round(dl, 2), round((p1 - p0) / p0 * 100 - COST, 1)


def stats(v):
    if not v: return None
    o = [x["opt"] for x in v]
    side = lambda s: [x["opt"] for x in v if x["side"] == s]
    return dict(n=len(v), win=round(sum(a > 0 for a in o) / len(o) * 100), sl=round(sum(x["sl"] for x in v) / len(v) * 100),
                stock=round(st.mean(x["stock"] for x in v), 2), opt=round(st.mean(o), 1), med=round(st.median(o), 1),
                ce=len(side("CE")), pe=len(side("PE")), ce_opt=round(st.mean(side("CE")), 1) if side("CE") else None,
                pe_opt=round(st.mean(side("PE")), 1) if side("PE") else None)


def build(now=None):
    L = json.loads((D / "live_setups.json").read_text()); E = json.loads((D / "data.json").read_text())
    day = E.get("date") or L.get("session")
    T, votes = defaultdict(list), defaultdict(dict)

    def add(stg, sym, side, t, entry, pct, t_out, status):
        if pct is None or not t_out: return
        K, p0, dl, o = option_trade(sym, side, day, t, entry, pct, t_out)
        T[stg].append(dict(sym=sym, side=side, t=t, stock=pct, opt=o, sl=status in SL_WORDS, K=K, prem=p0, delta=dl))

    def vote(stg, sym, side, t, px):
        d = votes[(sym, side)]
        if stg not in d or t < d[stg][0]: d[stg] = (t, px)

    if L.get("session") == day:
        for r in L["rows"]:
            sym, stg, side, t, en, _, _, status, t_out, pct = r[:10]
            add(stg, sym, side, t, en, pct, t_out, status); vote(stg, sym, side, t, en)
    for key, nm in (("strategy1", "S1"), ("strategy2", "S2")):
        for r in E[key].get("signals_recent", []):
            if r["date"] == day:
                add(nm, r["symbol"], r["side"], r["entry_time"], r["entry_px"], r.get("pnl_pct"), r.get("exit_time"), r.get("exit_reason"))
                vote(nm, r["symbol"], r["side"], r["entry_time"], r["entry_px"])
    for x in E["strategy3"].get("all_entries_1y", []):
        if x["Date"] == day:
            add("S3", x["Symbol"], x["Side"], x["Entry_Time"], x["Spot_Entry"], x["Spot_PnL_%"], x["Exit_Time"], x["Exit_Reason"])
            vote("S3", x["Symbol"], x["Side"], x["Entry_Time"], x["Spot_Entry"])
    try:
        TL = json.loads((D / "trend_live.json").read_text())
        for c in TL.get("candles", []):
            if c["date"] == day: vote("candle", c["symbol"], c["side"], c["time"], c["entry"])
    except Exception: TL = {}

    # agreement: from the moment the LAST vote arrived (when a trader could act) to the close
    close = {b["symbol"].replace("_", "-"): b["ltp"] for b in E["strategy1"]["blocks"] if b.get("ltp")}
    rows = []
    for (sym, side), d in votes.items():
        if sym not in close: continue
        t, px = max(d.values()); g = 1 if side == "CE" else -1; mv = (close[sym] - px) / px * 100 * g
        against = len(votes.get((sym, "PE" if side == "CE" else "CE"), {}))
        rows.append(dict(sym=sym, side=side, n=len(d), against=against, at=t, px=px, close=close[sym], move=round(mv, 2),
                         opt=option_trade(sym, side, day, t, px, mv, "15:25")[3], who=sorted(d)))
    buckets = []
    for lab, lo, hi in (("1 of 11", 1, 1), ("2 of 11", 2, 2), ("3-4 of 11", 3, 4), ("5-6 of 11", 5, 6), ("7 of 11", 7, 7), ("8+ of 11 (70%+)", 8, 99)):
        v = [r for r in rows if lo <= r["n"] <= hi]
        if v: buckets.append(dict(label=lab, n=len(v), right=round(sum(r["move"] > 0 for r in v) / len(v) * 100), move=round(st.mean(r["move"] for r in v), 2),
                                  opt=round(st.mean(r["opt"] for r in v), 1), win=round(sum(r["opt"] > 0 for r in v) / len(v) * 100)))

    # open multi-day trades (Trend ride, 70%+ confirmed): marked at today's close, option priced the same way
    for key, items in (("ride", [x for x in TL.get("ride", []) if x.get("date") == day]),
                       ("agree", [dict(symbol=x["symbol"], **x["trade"]) for x in TL.get("strong", []) if x.get("trade")])):
        for x in items:
            sym = x["symbol"]; px = close.get(sym)
            if not px: continue
            g = 1 if x["side"] == "CE" else -1; done = x.get("status") not in (None, "OPEN")
            mv = x["pct"] if done else round((px - x["entry"]) / x["entry"] * 100 * g, 2)
            if x["date"] == day: o = option_trade(sym, x["side"], day, x["time"], x["entry"], mv, "15:25")
            else:   # opened on an earlier day: price entry on that day, value today (decay included)
                w0 = datetime.strptime(f"{x['date']} {x['time']}", "%Y-%m-%d %H:%M"); w1 = datetime.strptime(f"{day} 15:25", "%Y-%m-%d %H:%M"); e = expiry(sym, w0)
                k = step(x["entry"], sym); K = round(x["entry"] / k) * k; p0, dl = bs(x["entry"], K, w0, e, IV_STOCK, x["side"]); p1, _ = bs(x["entry"] * (1 + g * mv / 100), K, w1, e, IV_STOCK, x["side"])
                o = (K, round(p0, 2), round(dl, 2), round((p1 - p0) / p0 * 100 - COST, 1))
            T[key].append(dict(sym=sym, side=x["side"], t=x["time"], stock=mv, opt=o[3], sl=x.get("status") == "SL", K=o[0], prem=o[1], delta=o[2]))

    try: bt = json.loads((D / "live_setups_bt.json").read_text())["results"]
    except Exception: bt = {}
    strong = [dict(sym=x["symbol"], side=x["side"], date=x["date"], n=x["n"], confirmed=bool(x.get("trade")), trade=x.get("trade")) for x in TL.get("strong", [])]
    out = dict(updated_ist=(now or datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).strftime("%Y-%m-%d %H:%M"), session=day,
               model=dict(iv_stock=IV_STOCK, iv_index=IV_INDEX, cost=COST, rule="Black-Scholes ATM option, delta from the same formula, monthly expiry for stocks, weekly for NIFTY"),
               strategies=[dict(key=k, name=RULES[k][0], verdict=RULES[k][1], why=RULES[k][2], bt5y=(bt.get(k) or {}).get("all", {}).get("opt", B5_STATIC.get(k)),
                                today=stats(T.get(k, []))) for k in ORDER],
               buckets=buckets, top=sorted(rows, key=lambda r: (-r["n"], -r["opt"]))[:15], strong=strong)
    (D / "strategy_check.json").write_text(json.dumps(out, separators=(",", ":")))
    print(f"[CHECK] {day}: " + ", ".join(f"{k} {s['today']['opt'] if s['today'] else '-'}%" for k, s in zip(ORDER, out["strategies"])))
    return out


if __name__ == "__main__":
    build()
