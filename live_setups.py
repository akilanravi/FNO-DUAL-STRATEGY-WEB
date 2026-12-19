"""Live setups: simple CE / PE entries from well known strategies, on the 5-minute candles the S1/S2/S3 engine already holds (no extra Dhan calls).
The SAME code makes the live list (docs/live_setups.json) and the 5-year backtest (research/live_setups_backtest.py -> docs/live_setups_bt.json).

A signal needs a CLOSED candle; the entry is the OPEN of the next candle. If stop and target are touched in the same candle, the stop counts.
Intraday trades are closed at 15:15. One open trade per stock and setup, max 2 per day. The rules were fixed before the backtest was run."""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np, pandas as pd

#        key        name                               kind        target R, max bars held, entry window (minutes), stop limits in % of price
SETUPS = {
 "orb":      ("ORB 15 min + Supertrend",          "Intraday", 2.0, 99, (570, 690), (.35, 1.0)),
 "orb_rt":   ("ORB breakout + Retest",            "Intraday", 2.0, 99, (575, 780), (.35, 1.0)),
 "ema_x":    ("EMA 9 / 15 cross + RSI",           "Intraday", 2.0, 99, (585, 840), (.35, 1.0)),
 "pivot_rt": ("Pivot R1 / S1 break + Retest",     "Intraday", 2.0, 99, (575, 840), (.35, 1.0)),
 "pdh_rt":   ("Yesterday high / low + Retest",    "Intraday", 2.0, 99, (575, 840), (.35, 1.0)),
 "momentum": ("Momentum (big candle + volume)",   "Intraday", 1.5, 99, (575, 840), (.35, 1.2)),
 "scalp":    ("Scalping (VWAP + EMA 9 pullback)", "Scalping", 1.0, 6,  (585, 870), (.25, .6)),
}
# What the improvement test added per setup: (confirmations, stop management). Only changes that passed research/live_setups_improve.py are listed here.
#  confirmations: v = volume >= 1.2x normal, s = Supertrend same side, r = RSI >= 55 (CE) / <= 45 (PE), p = price above (CE) / below (PE) the day's pivot point
#  stop management: own = fixed stop and target | be = Strategy 2's shield on the setup's own stop: break-even at 1R, then a 1.2 ATR trail
#                   s2 = Strategy 2's complete stop and target rules (2-bar swing stop, max 0.50%, tier target, 50% lock and trail after the target)
RULES = {"momentum": ("vsrp", "s2"), "scalp": ("vsrp", "s2")}
SWING = {"sw_brk": "Swing: 20-day breakout", "sw_pull": "Swing: EMA 20 pullback"}
SW_T, SW_DAYS = 2.0, 5
EXIT_MIN, MAX_DAY, FRESH_MIN = 915, 2, 10


# ---------------- 5-minute setups ----------------
def arrays(p):
    """p: frame from scanner_engine.prepare_symbol_df (st_dir -1 = up). Returns numpy columns used below."""
    a = {k: p[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume", "atr", "rsi", "ema9", "vwap", "adx", "st_dir", "st_val", "iv")}
    a["ema15"] = p["close"].ewm(span=15, adjust=False).mean().to_numpy(); a["vr"] = p["qf_vol_ratio"].to_numpy(float)
    dt = p["datetime"].dt; a["min"] = (dt.hour * 60 + dt.minute).to_numpy(); a["date"] = p["date"].to_numpy()
    a["forming"] = p["is_forming"].fillna(False).to_numpy(bool) if "is_forming" in p else np.zeros(len(p), bool)
    return a


def day_signals(a, i0, i1, prev):
    """Raw signals of one day (bars i0..i1-1): [(bar, setup, side, natural stop, confirmations)]. prev = (high, low, close) of the previous session."""
    o, h, l, c, atr, rsi, e9, e15, vw, adx, st, vr, mn = (a[k][i0:i1].tolist() for k in ("open", "high", "low", "close", "atr", "rsi", "ema9", "ema15", "vwap", "adx", "st_dir", "vr", "min"))
    n = i1 - i0; out = []
    if n < 4 or mn[0] != 555: return out                                             # first candle missing: no opening range
    oh, ol = max(h[:3]), min(l[:3]); P = sum(prev) / 3; lv = {"orb_rt": (oh, ol), "pivot_rt": (2 * P - prev[1], 2 * P - prev[0]), "pdh_rt": (prev[0], prev[1])}
    broke = {}; done = set()
    for i in range(3, n):
        if a["forming"][i0 + i]: break
        A = atr[i]
        if not A > 0: continue
        for s in (1, -1):
            up = lambda x, y: (x - y) * s > 0                                         # "x is beyond y" in the trade direction
            trend = st[i] == -s; body = (c[i] - o[i]) * s; rng = h[i] - l[i]; far = l[i] if s > 0 else h[i]
            # 1. opening range breakout: first close outside the 09:15-09:30 range, Supertrend agrees, volume above normal
            lev = oh if s > 0 else ol
            if ("orb", s) not in done and up(c[i], lev):
                done.add(("orb", s))
                if trend and vr[i] >= 1.2: out.append((i0 + i, "orb", s, (oh + ol) / 2))
            # 2. break and retest of a level: a close beyond it, then a candle that touches it and closes back on the right side
            for k, (H, L) in lv.items():
                lev = H if s > 0 else L; b = broke.get((k, s))
                if b is None:
                    if up(c[i], lev) and not up(c[i - 1], lev): broke[(k, s)] = [i, False]
                    continue
                if not up(c[i], lev - s * .3 * A): broke.pop((k, s)); continue         # closed clearly back inside: failed break
                if not b[1] and up(c[i], lev + s * .5 * A): b[1] = True                 # it must move away before the retest counts
                if b[1] and 2 <= i - b[0] <= 24 and (far - lev) * s <= .15 * A and up(c[i], lev) and body > 0 and trend and (rsi[i] - 50) * s > 0:
                    out.append((i0 + i, k, s, (min(far, lev) if s > 0 else max(far, lev)) - s * .25 * A)); broke[(k, s)] = [i, False]
            # 3. EMA 9 / 15 cross with RSI, VWAP and Supertrend on the same side
            if up(e9[i], e15[i]) and not up(e9[i - 1], e15[i - 1]) and (rsi[i] - 50) * s >= 5 and up(c[i], vw[i]) and trend:
                w = range(max(0, i - 4), i + 1); out.append((i0 + i, "ema_x", s, (min(l[j] for j in w) if s > 0 else max(h[j] for j in w)) - s * .1 * A))
            # 4. momentum: large candle, close near its end, volume 2x, new day high / low, ADX strong
            ext = max(h[:i]) if s > 0 else min(l[:i])
            if rng >= 1.5 * A and body >= .6 * rng and vr[i] >= 2 and up(c[i], ext) and adx[i] >= 20 and trend and up(c[i], vw[i]): out.append((i0 + i, "momentum", s, (h[i] + l[i]) / 2 - s * .25 * A))
            # 5. scalping: trend on the right side of VWAP, candle dips to EMA 9 and closes back beyond the previous candle
            if i >= 6 and trend and up(c[i], vw[i]) and up(e9[i], e15[i]) and adx[i] >= 20 and (far - e9[i]) * s <= 0 and up(c[i], e9[i]) and up(c[i], h[i - 1] if s > 0 else l[i - 1]) and body > 0:
                out.append((i0 + i, "scalp", s, far - s * .1 * A))
    conf = lambda i, s: ("v" if vr[i] >= 1.2 else "") + ("s" if st[i] == -s else "") + ("r" if (rsi[i] - 50) * s >= 5 else "") + ("p" if (c[i] - P) * s > 0 else "")
    return [(b, k, s, x, conf(b - i0, s)) for b, k, s, x in out]


def s2_stop(a, i, s, e):
    """Strategy 2's first stop for an entry at price e after signal candle i (same steps as extract_pine_s12_events)."""
    A = a["atr"][i]; sw = min(a["low"][i], a["low"][i - 1]) if s > 0 else max(a["high"][i], a["high"][i - 1]); sp = sw - s * .55 * A; d = (e - sp) * s
    if d > 0:
        d *= .75
        for lv in (a["vwap"][i], a["st_val"][i]):
            if lv == lv and (e - lv) * s > 0 and (e - lv) * s < d: d = min(d, (e - lv) * s + .15 * A)
        d = min(d, e * .005)
    else: d = .5 * A
    return e - s * d


def follow(a, j, end, s, sl, tp, maxb, mode="own"):
    """Walk the candles from entry bar j. -> (exit bar, price, reason, last stop); reason OPEN when candles run out before an exit."""
    o, h, l, c, mn, at = a["open"], a["high"], a["low"], a["close"], a["min"], a["atr"]; e = o[j]; init = max((e - sl) * s, 1e-9); first, won, peak = sl, False, e
    for k in range(j, end):
        if mn[k] >= EXIT_MIN: return k, o[k], "TIME", sl
        lo, hi = (l[k], h[k]) if s > 0 else (h[k], l[k])
        if (lo - sl) * s <= 0: return k, (o[k] if k > j and (o[k] - sl) * s < 0 else sl), ("SL" if sl == first else "TRAIL"), sl
        if not won and (hi - tp) * s >= 0:
            if mode != "s2": return k, tp, "TARGET", sl
            won, peak = True, hi; sl = e + (tp - e) * .5 if (e + (tp - e) * .5 - sl) * s > 0 else sl
        if k - j + 1 >= maxb and not a["forming"][k]: return k, c[k], "TIME", sl
        if mode == "own" or a["forming"][k]: continue
        if won: peak = max(peak, hi) if s > 0 else min(peak, hi); new = peak - s * at[k]                     # after the target: trail 1 ATR behind the best price
        elif (hi - e) * s >= init or (mode == "s2" and (hi - e) * s >= .003 * e):                           # 1R reached: at least break-even, then 1.2 ATR behind the close
            f = e * (1 + s * .0005); f = max(f, e + .05 * init) if s > 0 else min(f, e - .05 * init); new = c[k] - s * 1.2 * at[k]; new = max(new, f) if s > 0 else min(new, f)
        else: continue
        if (new - sl) * s > 0: sl = new
    last = end - 1
    return last, c[last], ("OPEN" if mn[last] < 925 else "TIME"), sl


def symbol_trades(a, only_last=False, tgt=.7, rules=None, cache=None):
    """All trades of one symbol. only_last: just the newest session (live). tgt: Strategy 2 tier target in %. cache: dict that keeps the raw signals between calls."""
    rules = RULES if rules is None else rules
    d = a["date"]; cut = np.flatnonzero(d[1:] != d[:-1]) + 1; b = [0, *cut.tolist(), len(d)]; out = []
    days = range(1, len(b) - 1)
    for q in (days[-1:] if only_last else days):
        i0, i1, p0 = b[q], b[q + 1], b[q - 1]; prev = (a["high"][p0:i0].max(), a["low"][p0:i0].min(), a["close"][i0 - 1]); busy, cnt = {}, {}
        raw = cache.get(q) if cache is not None else None
        if raw is None:
            raw = day_signals(a, i0, i1, prev)
            if cache is not None: cache[q] = raw
        for i, k, s, nat, conf in raw:
            need, mode = rules.get(k, ("", "own"))
            if any(z not in conf for z in need): continue
            _, _, R, maxb, win, (mn, mx) = SETUPS[k]; j = i + 1; t = a["min"][i] + 5                # t = the minute the entry candle opens
            if not win[0] <= t <= win[1] or busy.get(k, -1) >= i or cnt.get(k, 0) >= MAX_DAY: continue
            if j >= i1: e, j = a["close"][i], None                                                    # signal candle just closed, next one not here yet
            else: e = a["open"][j]
            if mode == "s2": sl, tp = s2_stop(a, i, s, e), e * (1 + s * tgt / 100); risk = (e - sl) * s / e * 100
            else:
                risk = (e - nat) * s / e * 100
                if risk <= 0 or risk > mx: continue
                risk = max(risk, mn); sl, tp = e * (1 - s * risk / 100), e * (1 + s * risk * R / 100)
            x, px, why, cur = follow(a, j, i1, s, sl, tp, maxb, mode) if j is not None else (i, e, "OPEN", sl)
            busy[k] = x; cnt[k] = cnt.get(k, 0) + 1
            out.append(dict(setup=k, side="CE" if s > 0 else "PE", date=str(d[i]), t=int(t), entry=float(e), sl=float(sl), sl_now=float(cur), conf=conf, tp=float(tp), risk=float(risk), exit_t=int(a["min"][x]) + 5, exit=float(px), why=why, pct=float((px / e - 1) * s * 100), iv=float(a["iv"][i])))
    return out


# ---------------- swing (daily candles) ----------------
def swing_frame(g):
    """g: completed daily candles with date, open, high, low, close, volume"""
    g = g.reset_index(drop=True).copy(); c = g["close"]; tr = pd.concat([g.high - g.low, (g.high - c.shift()).abs(), (g.low - c.shift()).abs()], axis=1).max(axis=1)
    g["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean(); g["e20"], g["e50"] = c.ewm(span=20, adjust=False).mean(), c.ewm(span=50, adjust=False).mean()
    d = c.diff(); u, v = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(), (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean(); g["rsi"] = 100 - 100 / (1 + u / v.replace(0, np.nan)); g["rsi"] = g["rsi"].fillna(50)
    wk = pd.Series([tuple(x.isocalendar()[:2]) for x in g["date"]], index=g.index); z = g.groupby(wk, sort=False).agg(h=("high", "max"), l=("low", "min"), c=("close", "last")); g["piv"] = wk.map((z.sum(axis=1) / 3).shift(1))
    hl, up, dn, st = (g.high + g.low) / 2, None, None, []                                # daily Supertrend (10, 2)
    at = tr.ewm(alpha=1 / 10, adjust=False).mean(); U, D, C, dr = (hl + 2 * at).tolist(), (hl - 2 * at).tolist(), c.tolist(), 1
    for i in range(len(g)):
        if i and not (U[i] < U[i - 1] or C[i - 1] > U[i - 1]): U[i] = U[i - 1]
        if i and not (D[i] > D[i - 1] or C[i - 1] < D[i - 1]): D[i] = D[i - 1]
        dr = -1 if dr == 1 and C[i] < D[i] else 1 if dr == -1 and C[i] > U[i] else dr; st.append(dr)
    g["st"] = st
    g["hh"], g["ll"], g["vr"] = g.high.rolling(20).max().shift(1), g.low.rolling(20).min().shift(1), g.volume / g.volume.rolling(20).mean().shift(1)
    return g


def swing_signal(g, i):
    """Signals on daily candle i (completed) for an entry at the next open: [(setup, side)]"""
    x, y, out = g[i], g[i - 1], []
    for s in (1, -1):
        up = lambda a, b: (a - b) * s > 0
        if not (up(x["close"], x["e20"]) and up(x["e20"], x["e50"])): continue
        lev, was = (x["hh"], y["hh"]) if s > 0 else (x["ll"], y["ll"])
        if up(x["close"], lev) and not up(y["close"], was) and x["vr"] >= 1.3 and (x["rsi"] - 50) * s >= 5: out.append(("sw_brk", s))
        ext = x["low"] if s > 0 else x["high"]
        if (ext - x["e20"]) * s <= 0 and up(x["close"], x["open"]) and up(x["close"], y["high"] if s > 0 else y["low"]) and up(x["e20"], g[i - 5]["e20"]): out.append(("sw_pull", s))
    conf = lambda s: ("v" if x["vr"] >= 1.2 else "") + ("s" if x["st"] == s else "") + ("r" if (x["rsi"] - 50) * s >= 5 else "") + ("p" if (x["close"] - x["piv"]) * s > 0 else "")
    return [(k, s, conf(s)) for k, s in out]


def swing_trades(g, rules=None):
    """g: list of dict rows from swing_frame. Stop 1.5 ATR, target 2R, out after SW_DAYS days at the close."""
    out, busy = [], {}; rules = RULES if rules is None else rules
    for i in range(60, len(g) - 1):
        for k, s, conf in swing_signal(g, i):
            need, mode = rules.get(k, ("", "own"))
            if busy.get(k, -1) >= i or any(z not in conf for z in need): continue
            e, r = g[i + 1]["open"], 1.5 * g[i]["atr"]; sl, tp, q = e - s * r, e + s * r * SW_T, None; first = sl
            for j in range(i + 1, min(i + 1 + SW_DAYS, len(g))):
                b = g[j]; lo, hi = (b["low"], b["high"]) if s > 0 else (b["high"], b["low"])
                if (lo - sl) * s <= 0: q = (j, b["open"] if j > i + 1 and (b["open"] - sl) * s < 0 else sl, "SL" if sl == first else "TRAIL"); break
                if (hi - tp) * s >= 0: q = (j, b["open"] if j > i + 1 and (b["open"] - tp) * s > 0 else tp, "TARGET"); break
                if mode == "be" and (hi - e) * s >= r: n = b["close"] - s * 1.2 * b["atr"]; n = max(n, e) if s > 0 else min(n, e); sl = n if (n - sl) * s > 0 else sl
            if q is None:
                if i + SW_DAYS >= len(g): continue
                q = (j, b["close"], "TIME")
            busy[k] = q[0]; out.append(dict(setup=k, side="CE" if s > 0 else "PE", date=str(g[i + 1]["date"]), entry=e, risk=r / e * 100, exit=q[1], why=q[2], pct=(q[1] / e - 1) * s * 100, days=q[0] - i))
    return out


def swing_live(frames, prices, nxt):
    """Today's swing list from completed daily candles; used by cpr_swing_scanner."""
    out = []
    for sym, d in frames.items():
        if len(d) < 70: continue
        g = swing_frame(d).tail(8).to_dict("records")
        for k, s, conf in swing_signal(g, len(g) - 1):
            if any(z not in conf for z in RULES.get(k, ("",))[0]): continue
            x = g[-1]; r = 1.5 * x["atr"]; px = float(prices.get(sym) or x["close"])
            out.append(dict(symbol=sym, setup=k, side="CE" if s > 0 else "PE", signal_date=str(x["date"]), close=round(x["close"], 2), price=round(px, 2), conf=conf, sl=round(x["close"] - s * r, 2), tp=round(x["close"] + s * r * SW_T, 2), risk=round(r / x["close"] * 100, 2)))
    return {"for_session": str(nxt), "rows": sorted(out, key=lambda r: (r["setup"], r["symbol"]))}


# ---------------- live file ----------------
def write_live(trades, ltp, now, path="docs/live_setups.json"):
    """trades: {symbol: newest-session trades}; keeps a 60-day daily score per setup for the page."""
    path = Path(path); hm = lambda t: f"{t // 60:02d}:{t % 60:02d}"
    try: hist = json.loads(path.read_text())["history"]
    except Exception: hist = {}
    last = max((t["date"] for v in trades.values() for t in v), default=str(now.date())); rows, score = [], {}
    for sym, v in trades.items():
        for t in v:
            if t["date"] != last: continue
            R = t["pct"] / t["risk"]
            rows.append([sym, t["setup"], t["side"], hm(t["t"]), round(t["entry"], 2), round(t["sl"], 2), round(t["tp"], 2), t["why"], hm(t["exit_t"]) if t["why"] != "OPEN" else "", round(t["pct"], 2), round(R, 2), round(ltp.get(sym) or t["exit"], 2), round(t["sl_now"], 2), t["conf"]])
            if t["why"] != "OPEN": q = score.setdefault(t["setup"], [0, 0, 0.0]); q[0] += 1; q[1] += R > 0; q[2] = round(q[2] + R, 2)
    if len(trades) < 100: print(f"[SETUPS] only {len(trades)} symbols, keeping the last file"); return
    if score: hist[last] = score
    rows.sort(key=lambda r: (r[3], r[0]), reverse=True)
    path.write_text(json.dumps(dict(updated_ist=now.strftime("%Y-%m-%d %H:%M"), session=last, setups={k: dict(name=v[0], kind=v[1], target=v[2]) for k, v in SETUPS.items()}, swing=SWING,
                                    cols="symbol setup side time entry sl tp status exit_time pct r ltp sl_now conf".split(), rules=RULES, rows=rows, history=dict(sorted(hist.items())[-60:])), separators=(",", ":")))
    print(f"[SETUPS] {len(rows)} signals for {last}, open {sum(r[7] == 'OPEN' for r in rows)}")
