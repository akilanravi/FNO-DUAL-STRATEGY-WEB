"""30-minute breakout page (docs/breakout.html): paper signals on the NIFTY 50 stocks, refreshed by every live scan. Places no orders.

Rule (same as the 5-year test, 30 Dec 2021 to 30 Dec 2026):
  range   high and low of 9:15 to 9:45
  signal  first 5-minute close beyond the range on that side today, then the NEXT candle must close beyond the middle of that breakout candle
  filters on that second candle: stock volume so far today >= 1.5x its 20-day average at the same time, NIFTY beyond both its day open and its average price of today, candle closed by 11:00
  entry   open of the next candle; stop 3 x ATR(14, 5-min); target 3 x the stop
  exit    stop (counted first if one candle touches both), target, or 15:15 of the 3rd session. One open trade per stock.
Every scan replays the last weeks from candles, so nothing repaints. Finished and open trades are kept in "log". Prices are the stock price, not the option premium."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np, pandas as pd

OUT, HIST_DAYS, COLS = Path("docs/breakout_live.json"), 70, ["datetime", "open", "high", "low", "close", "volume"]
SYMBOLS = """ADANIENT ADANIPORTS APOLLOHOSP ASIANPAINT AXISBANK BAJAJ-AUTO BAJFINANCE BAJAJFINSV BEL BHARTIARTL BSE CIPLA COALINDIA DRREDDY EICHERMOT ETERNAL GRASIM HCLTECH HDFCBANK HDFCLIFE HINDALCO HINDUNILVR ICICIBANK INDIGO INFY
ITC JIOFIN JSWSTEEL KOTAKBANK LT M&M MARUTI MAXHEALTH NESTLEIND NTPC ONGC POWERGRID RELIANCE SBILIFE SBIN SHRIRAMFIN SUNPHARMA TATACONSUM TMPV TATASTEEL TCS TECHM TITAN TRENT ULTRACEMCO""".split()   # NIFTY 50 from 30 Sep 2026
VOL, LASTSIG, SL_ATR, RR, SESS = 1.5, 660, 3.0, 3.0, 3
_HIST, _DAY = {}, [""]
hm = lambda m: f"{int(m) // 60:02d}:{int(m) % 60:02d}"


def clean(d):
    """closed candles 9:15 to 15:30 (naive IST) + open price of the candle still forming, if the scan has one"""
    d = d.copy(); f = d["is_forming"].astype(bool) if "is_forming" in d else pd.Series(False, index=d.index); d = d[COLS]
    if d.datetime.dt.tz is not None: d["datetime"] = d.datetime.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    d["datetime"] = d["datetime"].astype("datetime64[ns]"); nxt = d[f.values].tail(1); d = d[~f.values]
    m = d.datetime.dt.hour * 60 + d.datetime.dt.minute; d = d[(m >= 555) & (m < 930)]
    return d, ((nxt.datetime.iloc[0], float(nxt.open.iloc[0])) if len(nxt) else None)


def table(d):
    d = d.sort_values("datetime").drop_duplicates("datetime", keep="last").reset_index(drop=True)
    d["m"] = d.datetime.dt.hour * 60 + d.datetime.dt.minute; d["date"] = d.datetime.dt.strftime("%Y-%m-%d"); d["day"] = d.date.factorize()[0]; return d


def nifty_side(n):
    """+1 when NIFTY closes above its day open and today's average price, -1 when below both"""
    avg = ((n.high + n.low + n.close) / 3).groupby(n.day).expanding().mean().values; op = n.groupby("day").open.transform("first")
    return dict(zip(n.datetime, np.where((n.close > avg) & (n.close > op), 1, np.where((n.close < avg) & (n.close < op), -1, 0))))


def replay(d, side, nxt=None):
    """-> (trades, today's state) of one stock. d = table(); side = nifty_side(); nxt = (time, open) of the forming candle"""
    o, h, l, c, v = (d[k].to_numpy(float) for k in COLS[1:]); m, day, n = d.m.to_numpy(), d.day.to_numpy(), len(d); dates = d.groupby("day").date.first().tolist()
    pc = np.r_[c[0], c[:-1]]; atr = pd.Series(np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
    cv = pd.Series(np.maximum(v, 0)).groupby(day).cumsum(); P = pd.DataFrame(dict(d=day, m=m, cv=cv)).pivot(index="d", columns="m", values="cv").ffill(axis=1); A = P.rolling(20, min_periods=15).mean().shift(1)
    row = [A.columns.get_loc(x) for x in m]; base = A.to_numpy()[day, row]; vr = np.where(base > 0, cv.to_numpy() / np.where(base > 0, base, 1), np.nan)
    first = np.flatnonzero(np.r_[True, day[1:] != day[:-1]]); last = np.r_[first[1:] - 1, n - 1]; op, cl = o[first], c[last]; jump = np.r_[False, abs(op[1:] / cl[:-1] - 1) > .2]
    trades, busy, state = [], -1, None
    for q, (a, z) in enumerate(zip(first, last)):
        w = np.arange(a, z + 1); r = w[m[w] < 585]; is_last = q == len(first) - 1
        st = dict(px=c[z], at=hm(m[z] + 5), vol=None if np.isnan(vr[z]) else round(float(vr[z]), 2), chg=round((c[z] / cl[q - 1] - 1) * 100, 2) if q else 0.0, code="FORMING", side="", why="")
        if not len(r): state = st; continue
        hi, lo = h[r].max(), l[r].min(); st.update(hi=hi, lo=lo); full = m[z] + 5 >= 585
        if full: st["code"] = "INSIDE"
        ok_day = q >= 20 and not jump[max(0, q - 4):q + 1].any()
        ev = []
        for s in (1, -1):
            b = [i for i in w if m[i] >= 585 and ((c[i] > hi) if s > 0 else (c[i] < lo))]
            if b: ev.append((b[0], s))
        for i, s in sorted(ev):
            sd = "CE" if s > 0 else "PE"; mid = (h[i] + l[i]) / 2
            if i + 1 > z:
                st.update(code="CONFIRM" if m[i] + 10 <= LASTSIG else "LATE", side=sd, brk=hm(m[i]), mid=mid); continue
            j = i + 1; ns = side.get(d.datetime.iloc[j], 0); why = []
            if s * (c[j] - mid) <= 0: why.append("next candle did not hold")
            if m[j] + 5 > LASTSIG: why.append("after 11:00")
            if not (vr[j] >= VOL): why.append(f"volume {vr[j]:.1f}x" if vr[j] == vr[j] else "no volume history")
            if ns != s: why.append("NIFTY not on this side")
            if not ok_day: why.append("not enough history")
            if not why and j <= busy: why.append("a trade is still open")
            if why: st.update(code="SKIP", side=sd, brk=hm(m[i]), why=", ".join(why)); continue
            risk = SL_ATR * atr[j]; e = j + 1; t = dict(side=sd, date=dates[q], sig=hm(m[j] + 5), time=hm(m[j] + 5), atr=round(float(atr[j]), 2))
            if e > n - 1 or day[e] != q:
                if not is_last or m[j] + 5 >= 930: continue
                p = nxt[1] if nxt and nxt[0].strftime("%Y-%m-%d") == dates[q] and nxt[0].hour * 60 + nxt[0].minute == m[j] + 5 else None
                ref = p or c[j]; t.update(entry=ref, wait=p is None, stop=ref - s * risk, target=ref + s * RR * risk, status="NEW" if p is None else "OPEN", now=ref, xdate="", xtime="", exit=None, sess=1); trades.append(t); busy = n; st.update(code="TRADE", side=sd, brk=hm(m[i])); continue
            if m[e] != m[j] + 5: st.update(code="SKIP", side=sd, brk=hm(m[i]), why="no candle at the entry time"); continue
            p = o[e]; S, T = p - s * risk, p + s * RR * risk; k, res = e, None
            while True:
                if s * (o[k] - S) <= 0: res = ("STOP", o[k]); break
                if (l[k] <= S) if s > 0 else (h[k] >= S): res = ("STOP", S); break
                if (h[k] >= T) if s > 0 else (l[k] <= T): res = ("TARGET", T); break
                if day[k] - q >= SESS - 1 and (m[k] >= 910 or (k < n - 1 and day[k + 1] != day[k])): res = ("TIME", c[k]); break
                if k == n - 1: break
                k += 1
            busy = k if res else n; st.update(code="TRADE", side=sd, brk=hm(m[i]))
            t.update(entry=p, wait=False, stop=S, target=T, status=res[0] if res else "OPEN", exit=res[1] if res else None, now=res[1] if res else c[-1], xdate=dates[day[k]] if res else "", xtime=hm(m[k] + (5 if res and res[0] == "TIME" else 0)) if res else "", sess=int(min(day[k] - q + 1, SESS))); trades.append(t)
        state = st
    if state is not None: state["date"] = dates[-1]
    return trades, state


def update(frames, inst, fetch, now, path=OUT):
    t0 = time.time(); today = str(now.date())
    if _DAY[0] != today: _HIST.clear(); _DAY[0] = today
    need = ["NIFTY", *[s for s in SYMBOLS if s in inst]]; miss = [s for s in need if s not in _HIST]
    if miss:
        from concurrent.futures import ThreadPoolExecutor
        def get(s):
            x = fetch(inst[s], days_back=HIST_DAYS)
            if len(x): _HIST[s] = clean(x)[0]
        with ThreadPoolExecutor(5) as p: list(p.map(get, miss))
        print(f"[BREAKOUT] history for {len(_HIST)} of {len(need)} symbols, {time.time() - t0:.0f}s", flush=True)
    def frame(s):
        x, nx = clean(frames[s]) if s in frames and len(frames[s]) else (None, None); y = _HIST.get(s)
        return (None if y is None else table(pd.concat([y, x]) if x is not None else y)), nx
    N, _ = frame("NIFTY")
    if N is None: print("[BREAKOUT] no NIFTY candles, keeping the last file"); return
    side = nifty_side(N); ses = N.date.iloc[-1]; rows, tr, bad, r2 = [], [], [], lambda x: None if x is None else round(float(x), 2)
    for s in need[1:]:
        try:
            d, nx = frame(s)
            if d is None or len(d) < 75 * 16: bad.append(s); continue
            T, st = replay(d, side, nx)
            if st: rows.append({"s": s, **{k: (r2(v) if isinstance(v, (float, np.floating)) else v) for k, v in st.items()}})
            tr += [{"s": s, **{k: (r2(v) if isinstance(v, (float, np.floating)) else v) for k, v in t.items()}} for t in T]
        except Exception as e: bad.append(s); print(f"[BREAKOUT] {s}: {e!r}")
    if len(rows) < 25: print(f"[BREAKOUT] only {len(rows)} stocks, keeping the last file"); return
    try: old = json.loads(Path(path).read_text())
    except Exception: old = {}
    key = lambda t: (t["s"], t["date"], t["time"], t["side"]); L = {key(t): t for t in old.get("log", []) if t["status"] in ("STOP", "TARGET", "TIME")}
    seen, since = {key(t) for t in old.get("log", [])}, old.get("session", "")
    for t in tr:                                                                            # a finished trade is never rewritten; an old day never gains a new trade later
        if key(t) in seen or t["date"] >= since: L.setdefault(key(t), t)
    log = sorted(L.values(), key=lambda t: (t["date"], t["time"], t["s"]), reverse=True)
    n = N[N.date == ses]; ln = dict(px=r2(n.close.iloc[-1]), side=int(side.get(n.datetime.iloc[-1], 0)), chg=r2((n.close.iloc[-1] / N[N.date < ses].close.iloc[-1] - 1) * 100))
    J = dict(live_from=old.get("live_from", today), updated_ist=now.strftime("%Y-%m-%d %H:%M"), session=ses, candle_ist=hm(n.m.iloc[-1] + 5), nifty=ln, stocks=rows, log=log[:1500], missing=bad + [s for s in SYMBOLS if s not in inst])
    path = Path(path); tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(J, separators=(",", ":"))); tmp.replace(path)
    print(f"[BREAKOUT] {len(rows)} stocks, {sum(t['status'] in ('OPEN', 'NEW') for t in log)} open, {len(log)} in the log, {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":                                                                  # one refresh by hand (workflow breakout_refresh.yml)
    from datetime import datetime
    import scanner_engine_time_filtered as e
    update({}, e.load_dhan_instrument_map(["NIFTY", *SYMBOLS]), e.fetch_dhan_intraday_5m, datetime.now(e.IST))
