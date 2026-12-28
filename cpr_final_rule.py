"""CPR Final Rule (paper test only). One rule, one code path for backtest, live signals and paper trades.

Weekly CPR  : not range bound; Trending name still valid today, or price beyond weekly R1 / S1.
Daily CPR   : not range bound (Wide, Outside, Overlap, first hour inside the CPR).
Entry       : from 09:30, first 5-minute close outside the daily CPR (or beyond daily R1 / S1) where everything agrees; buy at the next open.
Filters     : EMA 9/21 on the same side, RSI(14) > 65 for CE or < 45 for PE, own SECTOR INDEX on the same side of its own daily CPR.
Stop        : 5 x ATR(14) of the 5-minute candle. Skipped when that is more than Rs 4,000 on 1 lot.
During trade: out at the next open when the sector index moves 0.3% against; stop cut to half once half the way to the target is covered.
Target      : the move worth Rs 3,000 net on 1 ATM lot, then the stop trails 0.2% behind the best price. Trades may be carried overnight.
Money rules : one trade at a time (smallest rupee risk first), one trade per stock per day, max 5 a day, stop after 2 losses in a row.
Option rupees are a model (ATM, 15 days to expiry), not real option prices.
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr

INDICES = ("NIFTY", "BANKNIFTY", "FINNIFTY")
GOAL, MAX_RISK, MAX_TRADES, MAX_LOSSES, TRAIL, SEC_OUT, FIRST, LASTC = 3000, 4000, 5, 2, .2, .3, 2, 62     # FIRST: candle 09:25-09:30; LASTC: 14:25-14:30
REAL = {"Banking": "BANKNIFTY", "Financials": "FINNIFTY", "Insurance": "FINNIFTY"}
CFG, OUT_LIVE, OUT_PAPER, OUT_BT = Path("cpr_final_config.json"), Path("docs/cpr_final_live.json"), Path("docs/cpr_final_paper.json"), Path("docs/cpr_final_bt.json")
RANGE = ("Wide", "Outside", "Overlap", "Candle inside")


def sectors():
    from cpr_swing_scanner import SECTORS
    return {k: (v.split() if isinstance(v, str) else list(v)) for k, v in SECTORS.items()}


# ------------------------------------------------------------ option model
def rupees(e, mv, sd, lot, iv, sessions, dte=15.0):
    """net rupees on 1 ATM lot after a move of mv % in our favour: 0.5% slippage each side, Rs 20 per order, STT, exchange, GST."""
    def bs(s, d):
        t = max(d / 365, 1e-6); q = iv * math.sqrt(t); a = (math.log(s / e) + .065 * t) / q + q / 2; c = s * ndtr(a) - e * math.exp(-.065 * t) * ndtr(a - q)
        return c if sd > 0 else c - s + e * math.exp(-.065 * t)
    b = bs(e, dte) * 1.005 * lot; s = max(bs(e * (1 + sd * mv / 100), max(dte - sessions * 365 / 252, .5)), 0) * .995 * lot
    return s - b - (40 + (b + s) * (.0003553 + 1e-6) * 1.18 + 7.2 + s * .0015 + b * .00003), b


def need(e, sd, lot, iv):
    """% move worth Rs 3,000 net after about 1.5 hours."""
    lo, hi = 0.0, 30.0
    if rupees(e, hi, sd, lot, iv, .25)[0] < GOAL: return None
    for _ in range(40):
        m = (lo + hi) / 2
        if rupees(e, m, sd, lot, iv, .25)[0] < GOAL: lo = m
        else: hi = m
    return hi


# ------------------------------------------------------------ levels and names
def lev(h, l, c):
    p = (h + l + c) / 3; bc = (h + l) / 2; tc = 2 * p - bc; lo, hi = min(bc, tc), max(bc, tc)
    return dict(p=p, lo=lo, hi=hi, w=(hi - lo) / p * 100, r1=2 * p - l, s1=2 * p - h, ph=h, pl=l, pc=c)


def opening(x, y, med):
    if x["w"] > 1.5 * med: return "Wide"
    if x["hi"] >= y["hi"] and x["lo"] <= y["lo"]: return "Outside"
    if x["w"] < .65 * med: return "Narrow"
    if x["hi"] <= y["hi"] and x["lo"] >= y["lo"]: return "Inside"
    return "Ascending" if x["lo"] > y["hi"] else "Descending" if x["hi"] < y["lo"] else "Overlap"


def week_state(op, x, X, W, w, B):
    """B: hourly candles (o, h, l, c, day) of the week. -> (day the name changed, new state) or (None, None)."""
    if op in RANGE: return None, None
    if len(B) >= 7 and all(x["lo"] <= b[3] <= x["hi"] for b in B[:6]): return B[5][4], "Range bound"
    lo, hi = x["lo"], x["hi"]; r = x["ph"] - x["pl"]; zs = [z for z in (x["pc"] + 1.1 * r / 4, x["pc"] - 1.1 * r / 4) if lo * .999 <= z <= hi * 1.001]
    vz = [(X[j]["lo"], X[j]["hi"]) for j in range(max(1, w - 10), w) if all(W.l.iloc[m] > X[j]["hi"] or W.h.iloc[m] < X[j]["lo"] for m in range(j, w))]
    a, b = min([lo] + zs), max([hi] + zs); u, v = min(x["r1"], x["ph"]), max(x["s1"], x["pl"]); above = below = False; pc = x["pc"]
    for o, h, l, c, day in B:
        red, grn = c < o, c > o
        s = (op == "Ascending" and above and c < lo) or (op == "Descending" and below and c > hi)
        above |= c > hi; below |= c < lo
        s = s or any((h >= p and c < p and pc < p and red) or (l <= q and c > q and pc > q and grn) for p, q in vz)
        s = s or bool(zs and ((h >= a and c < a and pc < a and red) or (l <= b and c > b and pc > b and grn)))
        s = s or (h > l and ((h >= u and pc < u and c < u and red and (h - o) / (h - l) >= .3) or (l <= v and pc > v and c > v and grn and (o - l) / (h - l) >= .3)))
        if s: return day, "Mean reversion"
        pc = c
    return None, None


def clean(d):
    """engine or cache frame -> closed 5-minute candles of the regular session, naive IST time."""
    d = d[[c for c in ("datetime", "open", "high", "low", "close", "volume", "is_forming") if c in d]].copy()
    if "is_forming" in d: d = d[~d["is_forming"].astype(bool)].drop(columns="is_forming")
    t = pd.to_datetime(d["datetime"])
    if t.dt.tz is not None: t = t.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    d["t"] = t.astype("datetime64[ns]"); m = d.t.dt.hour * 60 + d.t.dt.minute
    return d[(m >= 555) & (m < 930)].sort_values("t").drop_duplicates("t", keep="last").reset_index(drop=True)


def prep(d):
    P = dict(t=d.t.to_numpy(), **{k: d[c].to_numpy(float) for k, c in zip("ohlcv", ("open", "high", "low", "close", "volume"))}); c = P["c"]; day = d.t.dt.normalize()
    P["days"] = days = pd.DatetimeIndex(sorted(day.unique())); P["dn"] = dn = days.get_indexer(day); P["i0"] = np.searchsorted(dn, np.arange(len(days)))
    P["slot"] = ((d.t.dt.hour * 60 + d.t.dt.minute - 555) // 5).to_numpy()
    ew = lambda x, n: pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy(); wil = lambda x: pd.Series(x).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
    P["ema"] = ew(c, 9) - ew(c, 21); f = np.diff(c, prepend=c[0]); u, w = wil(np.maximum(f, 0)), wil(np.maximum(-f, 0)); P["rsi"] = 100 * u / np.maximum(u + w, 1e-12)
    pv = np.r_[c[0], c[:-1]]; P["atr"] = wil(np.maximum(P["h"] - P["l"], np.maximum(abs(P["h"] - pv), abs(P["l"] - pv))))
    P["D"] = D = d.groupby(day).agg(o=("open", "first"), h=("high", "max"), l=("low", "min"), c=("close", "last")); D["tv"] = (d.close * d.volume).groupby(day).sum()
    P["hv"] = (np.log(D.c).diff().rolling(20, min_periods=10).std() * math.sqrt(252)).clip(.12, .8).shift(1).to_numpy()
    P["X"] = [None] + [lev(r.h, r.l, r.c) for r in D.itertuples()]
    wk = days.to_period("W-SUN"); P["W"] = W = D.groupby(wk).agg(h=("h", "max"), l=("l", "min"), c=("c", "last")); P["wi"] = W.index.get_indexer(wk); P["WX"] = [None] + [lev(r.h, r.l, r.c) for r in W.itertuples()]; P["wc"] = {}
    return P


def week_info(P, w):
    if w not in P["wc"]:
        X = P["WX"]
        if w < 11: P["wc"][w] = None
        else:
            op = opening(X[w], X[w - 1], float(np.median([X[k]["w"] for k in range(w - 10, w)]))); B = []
            for k in np.flatnonzero(P["wi"] == w):
                a = P["i0"][k]; z = P["i0"][k + 1] if k + 1 < len(P["i0"]) else len(P["t"]); hr = np.minimum(P["slot"][a:z] // 12, 5)
                for q in np.unique(hr):
                    i = a + np.flatnonzero(hr == q); B.append((P["o"][i[0]], P["h"][i].max(), P["l"][i].min(), P["c"][i[-1]], k))
            P["wc"][w] = (op, *week_state(op, X[w], X, P["W"], w, B))
    return P["wc"][w]


# ------------------------------------------------------------ sector indices
def sector_indices(PP, SEC):
    CL = pd.DataFrame({s: pd.Series(p["c"], index=p["t"]) for s, p in PP.items()}).sort_index(); TV = pd.DataFrame({s: p["D"].tv for s, p in PP.items()}).rolling(20, min_periods=5).mean().shift(1); out = {}
    for k, m in SEC.items():
        if k in REAL and REAL[k] in CL: x = CL[REAL[k]].dropna()
        else:
            m = [s for s in m if s in CL]
            if len(m) < 3: continue
            r = CL[m].ffill().pct_change(fill_method=None).clip(-.2, .2); w = TV[m].reindex(r.index.normalize()).set_axis(r.index).where(r.notna()); x = 1000 * (1 + ((r * w).sum(axis=1) / w.sum(axis=1)).fillna(0)).cumprod()
        day = x.index.normalize(); g = x.groupby(day)
        D = PP[REAL[k]]["D"][["h", "l", "c"]].shift(1) if k in REAL and REAL[k] in PP else pd.DataFrame(dict(h=g.max(), l=g.min(), c=g.last())).shift(1)
        p = (D.h + D.l + D.c) / 3; bc = (D.h + D.l) / 2; tc = 2 * p - bc; hi, lo = np.maximum(bc, tc).reindex(day).to_numpy(), np.minimum(bc, tc).reindex(day).to_numpy(); v = x.to_numpy()
        out[k] = (x, pd.Series(np.where(v > hi, 1, np.where(v < lo, -1, 0)), index=x.index))
    return out


# ------------------------------------------------------------ signals and exits
def candidates(P, k, side, lot, iv=None):
    """signals of day k. side: sector side per candle of P. Each entry type gives its first signal where every rule agrees."""
    w = P["wi"][k]; wk = week_info(P, w)
    if wk is None or wk[0] in RANGE or k < 11 or not np.isfinite(P["hv"][k]): return []
    changed = wk[1] is not None and wk[1] < k
    if changed and wk[2] == "Range bound": return []
    X = P["X"]; x = X[k]; op = opening(x, X[k - 1], float(np.median([X[j]["w"] for j in range(k - 10, k)])))
    if op in RANGE: return []
    a = P["i0"][k]; z = P["i0"][k + 1] if k + 1 < len(P["i0"]) else len(P["t"]); c = P["c"][a:z]
    if z - a >= 12 and ((c[:12] >= x["lo"]) & (c[:12] <= x["hi"])).all(): return []
    W = P["WX"][w]; trend = not changed; v = iv or P["hv"][k]; out = []; j = np.arange(a, z); j = j[(P["slot"][a:z] >= FIRST) & (P["slot"][a:z] <= LASTC)]
    for name, up, dn in (("CPR breakout", x["hi"], x["lo"]), ("R1/S1 breakout", x["r1"], x["s1"])):
        for i in j:
            C = P["c"][i]; sd = 1 if C > up else -1 if C < dn else 0
            if not sd or P["ema"][i] * sd <= 0 or not (P["rsi"][i] > 65 if sd > 0 else P["rsi"][i] < 45) or not side[i] * sd > 0: continue
            if not trend and not (C > W["r1"] if sd > 0 else C < W["s1"]): continue
            new = i + 1 >= len(P["t"]); 
            if not new and P["dn"][i + 1] != k: continue
            e = C if new else P["o"][i + 1]; sl = 500 * P["atr"][i] / e; risk = -rupees(e, -sl, sd, lot, v, .3)[0]
            if risk > MAX_RISK: continue
            tg = need(e, sd, lot, v)
            if tg is None: continue
            out.append(dict(i=int(i), entry_type=name, sd=sd, e=float(e), sl=float(sl), tg=float(tg), risk=float(risk), iv=float(v), lot=lot, new=new, weekly=wk[0] if trend else "Weekly breakout", daily=op, tin=P["t"][i + 1] if not new else P["t"][i] + np.timedelta64(5, "m"))); break
    return out


def follow(P, S, q):
    """q: signal. S: sector index value per candle of P. -> status, exit time, move %, rupees, index of the exit candle."""
    i0 = q["i"] + 1; e, sd = q["e"], q["sd"]; n = len(P["t"]); stop = -q["sl"]; on = False; pk = 0.0; g = lambda x: (x / e - 1) * 100 * sd; hh, ll = (P["h"], P["l"]) if sd > 0 else (P["l"], P["h"]); s0 = S[q["i"]]
    def end(st, mv, i, open_=False): return dict(status=st, tout=P["t"][i] + np.timedelta64(0 if st == "Sector exit" else 5, "m"), move=float(mv), rs=float(rupees(e, mv, sd, q["lot"], q["iv"], (i - i0 + 1) / 75)[0]), hit=on, stop=float(stop), open=open_)
    for i in range(i0, n):
        o, h, l, c = g(P["o"][i]), g(hh[i]), g(ll[i]), g(P["c"][i])
        if i > i0 and P["dn"][i] != P["dn"][i - 1] and o <= stop: return end("Trailing stop" if on else "Stop loss", o, i)
        if l <= stop: return end("Trailing stop" if on else "Stop loss", stop, i)
        pk = max(pk, h); on = on or h >= q["tg"]
        if on:
            stop = max(stop, pk - TRAIL)
            if c <= stop: return end("Trailing stop", stop, i)
            continue
        if pk >= .5 * q["tg"]:
            stop = max(stop, -.5 * q["sl"])
            if c <= stop: return end("Stop loss", stop, i)
        if (S[i] / s0 - 1) * 100 * sd <= -SEC_OUT:
            if i + 1 < n: return end("Sector exit", g(P["o"][i + 1]), i + 1)
            return end("Exit at next open", c, i, True)
    return end("Target reached, trailing" if on else "Open", g(P["c"][-1]), n - 1, True)


def running(r): return r["open"] and r.get("status") != "Exit at next open"          # a trade that is told to exit now is free for the signal of the same moment


def choose(cands, taken=()):
    """money rules. cands: signals of one day with their result in 'r'. taken: trades already taken today (kept as they are)."""
    T = list(taken); note = ""
    for q in sorted(cands, key=lambda q: (q["tin"], q["risk"], q["sym"], q["entry_type"])):
        if len(T) >= MAX_TRADES: note = "5 trades done"; break
        done = sorted((x for x in T if not running(x["r"]) and x["r"]["tout"] <= q["tin"]), key=lambda x: x["r"]["tout"])
        if len(done) >= MAX_LOSSES and all(x["r"]["rs"] < 0 for x in done[-MAX_LOSSES:]): note = "2 losses in a row"; break
        if any(x["sym"] == q["sym"] for x in T) or any(running(x["r"]) or x["r"]["tout"] > q["tin"] for x in T): continue
        T.append(q)
    if not note:
        if len(T) >= MAX_TRADES: note = "5 trades done"
        else:
            d = sorted((x for x in T if not running(x["r"])), key=lambda x: x["r"]["tout"])
            if len(d) >= MAX_LOSSES and all(x["r"]["rs"] < 0 for x in d[-MAX_LOSSES:]): note = "2 losses in a row"
    return T, note


def row(q):
    r = q["r"]; g = lambda mv: round(q["e"] * (1 + q["sd"] * mv / 100), 2); ts = lambda x: str(pd.Timestamp(x))[:16]
    return dict(symbol=q["sym"], sector=q["sector"], side="CE" if q["sd"] > 0 else "PE", type=q["entry_type"], weekly=q["weekly"], daily=q["daily"], time=ts(q["tin"]), entry=round(q["e"], 2), stop=g(-q["sl"]), target=g(q["tg"]), target_pct=round(q["tg"], 2),
                risk=round(q["risk"]), lot=int(q["lot"]), status="New: buy at this open" if q["new"] else r["status"], open=bool(q["new"] or r["open"]), now=g(r["move"]), stop_now=g(r["stop"]), exit_time="" if q["new"] or running(r) else ts(r["tout"]), move=round(r["move"], 2), rs=round(r["rs"]), hit=bool(r["hit"]), iv=round(q["iv"], 4))


def scan_day(PP, IX, SC, day, lots, of):
    out = []
    for s, P in PP.items():
        k = P["days"].get_indexer([day])[0]
        if s in INDICES or k < 0 or of.get(s) not in IX or not lots.get(s): continue
        if s not in SC: SC[s] = tuple(x.reindex(pd.DatetimeIndex(P["t"])).ffill().to_numpy(float) for x in IX[of[s]])
        for q in candidates(P, k, SC[s][1], lots[s]):
            q.update(sym=s, sector=of[s]); q["r"] = dict(status="New", tout=q["tin"], move=0.0, rs=0.0, hit=False, stop=-q["sl"], open=True) if q["new"] else follow(P, SC[s][0], q); out.append(q)
    return out


# ------------------------------------------------------------ backtest
def stats(T):
    if not T: return dict(trades=0)
    r = np.array([t["rs"] for t in T]); D = pd.Series(r).groupby([t["time"][:10] for t in T]).sum(); e = D.cumsum(); w = r > 0
    return dict(trades=len(T), hit=round(100 * np.mean([t["hit"] for t in T]), 1), win=round(100 * w.mean(), 1), avg_win=round(r[w].mean()) if w.any() else 0, avg_loss=round(r[~w].mean()) if (~w).any() else 0, avg=round(r.mean()), net=round(r.sum()),
                days=len(D), plus=int((D > 0).sum()), worst=round(D.min()), drawdown=round((e - e.cummax().clip(lower=0)).min()))


def backtest(cache="data/cache_5m"):
    files = json.loads(Path("data/symbol_files.json").read_text()); cfg = json.loads(CFG.read_text())["lots"]; SEC = sectors(); of = {s: k for k, m in SEC.items() for s in m}; PP = {}
    for s, f in files.items():
        p = Path(cache) / f"{f}_5m.parquet"
        if p.exists(): PP[s] = prep(clean(pd.read_parquet(p)))
    lots = {s: v["lot"] * (v["price"] / PP[s]["c"][-1] if abs(v["price"] / PP[s]["c"][-1] - 1) > .5 else 1) for s, v in cfg.items() if s in PP}           # a split after the last candle: same contract value
    IX = sector_indices(PP, SEC); SC = {}; T = []; n = 0
    for day in PP["NIFTY"]["days"]:
        q = scan_day(PP, IX, SC, day, lots, of); n += len(q); T += [row(x) for x in choose(q)[0]]
    by = {m: stats([t for t in T if t["time"][:7] == m]) for m in sorted({t["time"][:7] for t in T})}; sec = {k: stats([t for t in T if t["sector"] == k]) for k in SEC}
    OUT_BT.write_text(json.dumps(dict(data_from=T[0]["time"][:10], data_to=str(PP["NIFTY"]["days"][-1].date()), signals=n, all=stats(T), months=by, sectors=sec, trades=T), separators=(",", ":"), default=float))
    print("signals", n, stats(T)); return T


# ------------------------------------------------------------ live + paper
def update(frames, inst, fetch, now):
    import cpr_atr_strategy as base
    t0 = time.time(); base._load_hist(inst, fetch, now, list(inst)); today = pd.Timestamp(now.date()); cfg = json.loads(CFG.read_text())["lots"]; SEC = sectors(); of = {s: k for k, m in SEC.items() for s in m}; PP = {}; bad = []
    for s in inst:
        try:
            f = frames.get(s)
            if s not in base._HIST: continue
            if f is None or not len(f): f = fetch(inst[s], days_back=4)
            f = clean(f); f = f[f.t >= today]
            if len(f): PP[s] = prep(pd.concat([clean(base._HIST[s]), f], ignore_index=True))
        except Exception as x: bad.append(f"{s}: {x!r}")
    if len(PP) < .4 * len(inst) or "NIFTY" not in PP: print(f"[FINAL] only {len(PP)} symbols have candles today, files kept"); return
    lots = {s: (lambda n: n if n > 1 else int(cfg.get(s, {}).get("lot") or 0))(int(float(inst[s].get("lotSize") or 0))) for s in PP}          # Dhan's lot; 1 means "not found"
    IX = sector_indices(PP, SEC); SC = {}; cands = scan_day(PP, IX, SC, today, lots, of); key = str(today.date()); stamp = now.strftime("%Y-%m-%d %H:%M:%S")
    try: J = json.loads(OUT_PAPER.read_text())
    except Exception: J = dict(started=key, trades=[])
    def again(t):
        """replay a stored open trade on the newest candles; its entry, stop, target and lot never change."""
        P = PP.get(t["symbol"])
        if P is None: return None
        at = np.flatnonzero(P["t"] == np.datetime64(pd.Timestamp(t["time"]), "ns"))
        if not len(at): return None
        i = int(at[0]) - 1; sd = 1 if t["side"] == "CE" else -1; e = float(P["o"][i + 1]) if t["status"].startswith("New") else t["entry"]
        if t["symbol"] not in SC: SC[t["symbol"]] = tuple(x.reindex(pd.DatetimeIndex(P["t"])).ffill().to_numpy(float) for x in IX[of[t["symbol"]]])
        q = dict(i=i, sd=sd, e=e, sl=(1 - t["stop"] / t["entry"]) * 100 * sd, tg=t["target_pct"], risk=t["risk"], iv=t["iv"], lot=t["lot"], new=False, sym=t["symbol"], sector=t["sector"], entry_type=t["type"], weekly=t["weekly"], daily=t["daily"], tin=P["t"][i + 1])
        q["r"] = follow(P, SC[t["symbol"]][0], q); return q
    fixed = []
    for n, t in enumerate(J["trades"]):
        if t["open"]:
            q = again(t)
            if q: J["trades"][n] = t = row(q)
        if t["time"][:10] == key: fixed.append((n, t))
    asq = lambda t: dict(sym=t["symbol"], tin=np.datetime64(pd.Timestamp(t["time"]), "ns"), r=dict(open=t["open"], status=t["status"], rs=t["rs"], tout=np.datetime64(pd.Timestamp(t["exit_time"] or "2100-01-01"), "ns")))
    seen = np.datetime64(pd.Timestamp(J.get("last_candle", "2000-01-01")), "ns")
    late = [q for q in cands if q["tin"] > seen] if fixed else cands            # a signal already passed over today is never added later
    T, note = choose(late, [asq(t) for _, t in fixed]); J["trades"] += [row(q) for q in T[len(fixed):]]
    J["last_candle"] = str(pd.Timestamp(PP["NIFTY"]["t"][-1]) + pd.Timedelta(minutes=5)); J["updated_ist"] = stamp; J["trades"] = J["trades"][-3000:]
    closed = [t for t in J["trades"] if not t["open"]]; J["all"] = stats(closed)
    sig = [row(q) for q in sorted(cands, key=lambda q: (q["tin"], -q["risk"]), reverse=True)]; mine = {(t["symbol"], t["time"]) for t in J["trades"]}
    for r in sig: r["paper"] = (r["symbol"], r["time"]) in mine
    one = {}
    for r in sig: one[(r["symbol"], r["time"])] = r if (r["symbol"], r["time"]) not in one else dict(one[(r["symbol"], r["time"])], type="CPR + R1/S1 breakout")          # both levels broken in the same candle: one line
    sig = list(one.values())
    sides = [dict(sector=k, side=int(s.iloc[-1]), chg=round((x.iloc[-1] / x[x.index < today].iloc[-1] - 1) * 100, 2) if (x.index < today).any() else 0, real=k in REAL) for k, (x, s) in IX.items()]
    OUT_LIVE.write_text(json.dumps(dict(updated_ist=stamp, date=key, candle=J["last_candle"][11:16], symbols=len(PP), note=note, signals=sig, sectors=sides), separators=(",", ":"), default=float))
    OUT_PAPER.write_text(json.dumps(J, separators=(",", ":"), default=float))
    print(f"[FINAL] {len(sig)} signals, {len(J['trades'])} paper trades, {len(bad)} errors {bad[:3]}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--backtest", action="store_true"); a.add_argument("--cache", default="data/cache_5m"); a = a.parse_args()
    if a.backtest: backtest(a.cache)
