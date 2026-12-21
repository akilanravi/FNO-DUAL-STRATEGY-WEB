"""Three live lists for the Options Radar page, made from the candles the S1/S2/S3 engine already holds (no extra Dhan calls):
 1. Trend ride: Strategy 2 signals when NIFTY has moved 0.3%+ the same way and the stock's daily trend agrees; held up to 3 sessions, stop 1 daily ATR, trail 1.5 daily ATR.
 0. 70%+ strong: stocks where at least 8 of 11 votes (S1, S2, S3, 7 live setups, any top-10 candle pattern) gave the same side today (research/agree_check.py).
 2. Candles: the 10 patterns of docs/candles_top10.json (ranking: research/strict_check.py).
Same rules as research/strict_check.py: the entry is one 5-minute candle AFTER the signal candle's next open (time to place the order).
Every trade is recomputed from candles at each scan, so nothing repaints; closed trades are kept in "history". Daily ATR and trend come from cpr_swing_scanner.py ("daily_ctx")."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np, pandas as pd
import candles as C
TOP, OUT, CTX = Path("docs/candles_top10.json"), Path("docs/trend_live.json"), Path("docs/cpr_swing_scanner.json")
NIFTY_MIN = .3
VOTES = ["S1", "S2", "S3", "orb", "orb_rt", "ema_x", "pivot_rt", "pdh_rt", "momentum", "scalp", "candle"]; NEED, NEAR = 8, 6       # 8 of 11 = 73%


# ---------------- daily side (called by cpr_swing_scanner with completed daily candles) ----------------
def daily_ctx(frames):
    """{symbol: {"d": [[date, daily ATR, trend]] of the last 6 completed days, "p": [[pattern no, date]] of the last 4}}"""
    top, out = json.loads(TOP.read_text()), {}
    for sym, d in frames.items():
        if len(d) < 45: continue
        g = d.tail(120).reset_index(drop=True); pc = g.close.shift(); tr = np.fmax(g.high - g.low, np.fmax((g.high - pc).abs(), (g.low - pc).abs())); atr = tr.ewm(alpha=1 / 14, adjust=False).mean(); tn = np.sign(g.close - g.close.ewm(span=20, adjust=False).mean())
        x = [g[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")]; R = C.detect(*x); vr = x[4] / pd.Series(x[4]).rolling(20).mean().shift(1).to_numpy(); dt = [str(z) for z in g["date"]]; n = len(g)
        rg = pd.Series(x[1] - x[2]).rolling(10).mean().shift(1).to_numpy(); pat = []
        for k, r in enumerate(top):
            if r["tf"] != "1d": continue
            for i in range(n - 4, n):
                if R[r["name"]][i] and (r["need"] != "volume" or vr[i] >= 1.5) and (r["need"] != "trend" or tn[i] * r["side"] > 0):
                    j = i - C.P[r["name"]][1] + 1; pat.append([k, dt[i], round(float(x[2][j:i + 1].min() - .1 * rg[i] if r["side"] > 0 else x[1][j:i + 1].max() + .1 * rg[i]), 2), round(float(x[3][i]), 2)])
        out[sym] = {"d": [[dt[i], round(float(atr[i]), 3), int(tn[i])] for i in range(n - 6, n)], "p": pat}
    return out


def ctx_for(c, day):
    """daily ATR and trend known before `day`"""
    z = [x for x in c["d"] if x[0] < day]; return (z[-1][1], z[-1][2]) if z else (None, 0)


# ---------------- one trade, from candles ----------------
def follow(f, j, s, mode, atr, stop=None):
    """f: dict of arrays. Entry at the open of bar j. mode 3d | hold | 2R -> dict for the page"""
    o, h, l, c, mn, day = (f[k] for k in ("o", "h", "l", "c", "m", "day")); e = o[j]; ns = 3 if mode == "3d" else 1
    if mode == "3d": sl, tp = e - s * atr, None
    else: r = min(max((e - stop) * s / e * 100, .35), 4.0); sl = e * (1 - s * r / 100); tp = e * (1 + s * 2 * r / 100) if mode == "2R" else None
    first, best, st, px, k = sl, e, "OPEN", c[-1], len(o) - 1
    for k in range(j, len(o)):
        n = day[k] - day[j]
        if n >= ns: st, px = "TIME", c[k - 1]; break
        if n == ns - 1 and mn[k] >= 915: st, px = "TIME", o[k]; break
        lo, hi = (l[k], h[k]) if s > 0 else (h[k], l[k])
        if (lo - sl) * s <= 0: st, px = ("SL" if sl == first else "TRAIL"), (o[k] if k > j and (o[k] - sl) * s < 0 else sl); break
        if tp and (hi - tp) * s >= 0: st, px = "TARGET", tp; break
        if (hi - best) * s > 0: best = hi
        if mode == "3d" and (best - s * 1.5 * atr - sl) * s > 0: sl = best - s * 1.5 * atr
    return dict(side="CE" if s > 0 else "PE", date=f["date"][j], time=f"{mn[j] // 60:02d}:{mn[j] % 60:02d}", entry=round(float(e), 2), sl=round(float(first), 2), sl_now=round(float(sl), 2), tp=tp and round(float(tp), 2), status=st, exit=f"{f['date'][k][5:]} {mn[k] // 60:02d}:{mn[k] % 60:02d}" if st != "OPEN" else "", ltp=round(float(c[-1]), 2), pct=round(float((px / e - 1) * s * 100), 2))


def arrays(d):
    dt = d["datetime"]; m = (dt.dt.hour * 60 + dt.dt.minute).to_numpy(int); days = [str(x) for x in dt.dt.date]
    return dict(o=d["open"].to_numpy(float), h=d["high"].to_numpy(float), l=d["low"].to_numpy(float), c=d["close"].to_numpy(float), m=m, day=pd.factorize(pd.Series(days))[0], date=days)


def agreement(votes, day, F, idx, frames, ctx, nifty_move, log):
    """votes: {(symbol, side): {vote: first minute}} of `day`. Returns the page rows of the day; trades of the last 3 sessions are recomputed from the kept log."""
    rows = []
    for (s, sg), v in votes.items():
        if len(v) < NEAR or s not in ctx or s not in F: continue
        t = sorted((m, k) for k, m in v.items()); atr, tn = ctx_for(ctx[s], day); mv = nifty_move(s, day, t[-1][0]); go = None
        for n in range(NEED, len(t) + 1):                                             # first moment with 70%+ votes AND NIFTY + daily trend on the same side
            m = t[n - 1][0]; x = nifty_move(s, day, m)
            if x is not None and x * sg > NIFTY_MIN and tn * sg > 0: go = (m, x); break
        rows.append(dict(symbol=s, side="CE" if sg > 0 else "PE", date=day, votes=[[k, f"{m // 60:02d}:{m % 60:02d}"] for m, k in t], n=len(t), pct=round(100 * len(t) / len(VOTES)), against=len(votes.get((s, -sg), {})), at=f"{t[NEED - 1][0] // 60:02d}:{t[NEED - 1][0] % 60:02d}" if len(t) >= NEED else None,
                         nifty=None if mv is None else round(mv, 2), nifty_ok=bool(mv is not None and mv * sg > NIFTY_MIN), trend_ok=bool(tn * sg > 0), go=go and go[0]))
    log = [x for x in log if x["date"] != day] + [x for x in rows if x["n"] >= NEED]; days = sorted({d for f in F.values() for d in (f["date"][0], f["date"][-1])})
    log = [x for x in log if x["date"] >= days[0]] if days else log
    for x in log + [r for r in rows if r["n"] < NEED]:
        x.pop("trade", None); f, c = F.get(x["symbol"]), ctx.get(x["symbol"])
        if not x["go"] or not f or not c: continue
        j, atr = idx[x["symbol"]].get((x["date"], x["go"])), ctx_for(c, x["date"])[0]; sg = 1 if x["side"] == "CE" else -1
        if j is None or not atr: continue
        if j + 1 < len(f["o"]) and f["day"][j + 1] == f["day"][j]: x["trade"] = follow(f, j + 1, sg, "3d", atr)
        elif j + 1 >= len(f["o"]): p = round(float(f["c"][-1]), 2); m = x["go"] + 5; x["trade"] = dict(side=x["side"], date=x["date"], time=f"{m // 60:02d}:{m % 60:02d}", entry=p, sl=round(p - sg * atr, 2), sl_now=round(p - sg * atr, 2), tp=None, status="OPEN", exit="", ltp=p, pct=0.0)
    return log, [r for r in rows if r["n"] < NEED]


def update(frames, s2, nifty, now, s1=(), s3=(), setups=None):
    """s1: Strategy 1 signals; s3: [(symbol, side, date, entry time)]; setups: {symbol: trades of live_setups.symbol_trades}"""
    """frames: {symbol: 5-minute candles, last row may be forming}; s2: Strategy 2 signals; nifty: prepared NIFTY frame"""
    if len(frames) < 100: print(f"[TREND] only {len(frames)} stocks, keeping the last file"); return
    top = json.loads(TOP.read_text())
    try: src = json.loads(CTX.read_text())
    except Exception as e: print(f"[TREND] {CTX} unreadable ({e!r}); daily trend skipped this scan"); src = {}   # one broken file must not stop the whole tab
    ctx = src.get("daily_ctx") or {}
    try: old_ = json.loads(OUT.read_text()); hist, log = old_["history"], old_.get("strong", [])
    except Exception: hist, log = [], []
    F, ride, cand, nxt = {s: arrays(d) for s, d in frames.items()}, [], [], []; nc = nifty.groupby("date")["close"].last(); prev = {str(a): float(b) for a, b in zip(nc.index[1:], nc.iloc[:-1])}; nt, nv = nifty["datetime"], nifty["close"].to_numpy(float)
    idx = {s: {(a, int(b)): i for i, (a, b) in enumerate(zip(f["date"], f["m"]))} for s, f in F.items()}
    for x in s2:
        s, f = x["symbol"], F.get(x["symbol"])
        if f is None or s not in ctx or x.get("qf_fail") or x["date"] not in prev: continue
        mm = int(x["entry_time"][:2]) * 60 + int(x["entry_time"][3:5]); j = idx[s].get((x["date"], mm)); sg = 1 if x["side"] == "CE" else -1; atr, tn = ctx_for(ctx[s], x["date"])
        if j is None or not atr or tn * sg <= 0: continue
        k = int(nt.searchsorted(frames[s]["datetime"].iloc[j - 1], side="right")) - 1; mv = (nv[k] / prev[x["date"]] - 1) * 100
        if mv * sg <= NIFTY_MIN: continue
        if j + 1 < len(f["o"]):
            if f["day"][j + 1] == f["day"][j]: ride.append(dict(symbol=s, why=f"NIFTY {mv:+.2f}%", **follow(f, j + 1, sg, "3d", atr)))
        else: ride.append(dict(symbol=s, why=f"NIFTY {mv:+.2f}%", side=x["side"], date=x["date"], time=f"{(mm + 5) // 60:02d}:{(mm + 5) % 60:02d}", entry=round(float(f["c"][-1]), 2), sl=round(float(f["c"][-1] - sg * atr), 2), sl_now=round(float(f["c"][-1] - sg * atr), 2), tp=None, status="OPEN", exit="", ltp=round(float(f["c"][-1]), 2), pct=0.0))
    for s, f in F.items():
        if s not in ctx: continue
        d = frames[s]; q = d.iloc[:-1] if bool(d["is_forming"].iloc[-1]) else d
        for tf in sorted({r["tf"] for r in top} - {"1d"}):
            if len(q) < 60: continue
            hits, b, vr = C.find(q, tf); rg = (b["h"] - b["l"]).rolling(10).mean().shift(1).to_numpy()
            for n, r in enumerate(top):
                if r["tf"] != tf: continue
                for nm, i in hits:
                    j = int(b["end"].iloc[i]) + 1
                    if nm != r["name"] or (r["need"] == "volume" and not vr[i] >= 1.5) or j >= len(f["o"]): continue
                    atr, tn = ctx_for(ctx[s], f["date"][j])
                    if not atr or (r["need"] == "trend" and tn * r["side"] <= 0) or f["m"][j] > 870 or (j + 1 < len(f["o"]) and f["day"][j + 1] != f["day"][j]): continue
                    z = max(0, i - C.P[nm][1] + 1); st = b["l"].iloc[z:i + 1].min() - .1 * rg[i] if r["side"] > 0 else b["h"].iloc[z:i + 1].max() + .1 * rg[i]; cand.append(dict(symbol=s, p=n, **follow(f, min(j + 1, len(f["o"]) - 1), r["side"], r["exit"], atr, st)))
        for n, day, st, close in ctx[s]["p"]:
            j = next((i for i, x in enumerate(f["date"]) if x > day), None); atr = next(x[1] for x in ctx[s]["d"] if x[0] == day); r = top[n]
            if j is None:
                if day == ctx[s]["d"][-1][0]: nxt.append(dict(symbol=s, p=n, side="CE" if r["side"] > 0 else "PE", date=day, close=close, sl=round(close - r["side"] * atr if r["exit"] == "3d" else st, 2)))
            elif f["m"][j] == 555 and j + 1 < len(f["o"]) and day in f["date"]: cand.append(dict(symbol=s, p=n, **follow(f, j + 1, r["side"], r["exit"], atr, st)))
    votes, last = {}, max((f["date"][-1] for f in F.values()), default=str(now.date())); mn = lambda t: int(t[:2]) * 60 + int(t[3:5])
    def vote(s, side, date, m, k):
        if date == last and m <= 870: z = votes.setdefault((s, 1 if side == "CE" else -1), {}); z[k] = min(m, z.get(k, 9999))
    for k, L in (("S1", s1), ("S2", s2)):
        for x in L:
            if not x.get("qf_fail"): vote(x["symbol"], x["side"], x["date"], mn(x["entry_time"]), k)
    for s, side, date, t in s3: vote(s, side, date, mn(t), "S3")
    for s, T in (setups or {}).items():
        for x in T: vote(s, x["side"], x["date"], x["t"], x["setup"])
    for x in cand: vote(x["symbol"], x["side"], x["date"], mn(x["time"]) - 5, "candle")
    def nifty_move(s, day, m):
        j = idx[s].get((day, m)); j = len(F[s]["o"]) if j is None else j
        if day not in prev or j < 1: return None
        return (nv[int(nt.searchsorted(frames[s]["datetime"].iloc[j - 1], side="right")) - 1] / prev[day] - 1) * 100
    strong, near = agreement(votes, last, F, idx, frames, ctx, nifty_move, log)
    key = lambda x: (x["k"], x["symbol"], x["p"], x["date"], x["time"]); old = {key(x): x for x in hist}
    for k, rows in (("strong", [dict(symbol=x["symbol"], **x["trade"]) for x in strong if x.get("trade")]), ("ride", ride), ("candle", cand)):
        for x in rows:
            if x["status"] != "OPEN": y = dict(k=k, symbol=x["symbol"], p=x.get("p", -1), date=x["date"], time=x["time"], side=x["side"], status=x["status"], pct=x["pct"]); old[key(y)] = y
    hist = sorted(old.values(), key=lambda x: (x["date"], x["time"]))[-1500:]; keep = lambda rows: sorted((x for x in rows if x["status"] == "OPEN" or x["date"] == last or x["exit"][:5] == last[5:]), key=lambda x: (x["date"], x["time"], x["symbol"]), reverse=True)
    OUT.write_text(json.dumps(dict(updated_ist=now.strftime("%Y-%m-%d %H:%M"), session=last, strong=strong, near=sorted(near, key=lambda x: -x["n"]), vote_names=VOTES, ride=keep(ride), candles=keep(cand), next=nxt, next_for=src.get("watchlist_for"), history=hist), separators=(",", ":"), default=float)); print(f"[TREND] strong {len(strong)} ({sum(bool(x.get('trade')) for x in strong)} confirmed), near {len(near)}, ride {len(ride)}, candles {len(cand)}, for next open {len(nxt)}")
