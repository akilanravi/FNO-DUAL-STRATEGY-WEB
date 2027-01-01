"""Test branch only: 5-year backtest of Strategy 2 with real Dhan premiums -> docs/nifty_algo2_bt.json, NIFTY minutes -> nifty_1m.parquet"""
import json, time
from datetime import date, timedelta
import pandas as pd
import nifty_algo2 as S, nifty_algo_prices as N, option_history as H
t0 = time.time(); P = []; a = date(2021, 12, 1); end = date(2027, 1, 1)
while a <= end:
    b = min(a + timedelta(days=60), end)
    j = H.post("/charts/intraday", dict(securityId="13", exchangeSegment="IDX_I", instrument="INDEX", interval="1", oi=False, fromDate=f"{a} 09:15:00", toDate=f"{b} 15:30:00"))
    if j and j.get("timestamp"): P.append(pd.DataFrame({k: j[k] for k in ("timestamp", "open", "high", "low", "close")}))
    else: print("no candles", a, b)
    a = b + timedelta(days=1)
d = pd.concat(P); d["t"] = pd.to_datetime(d.timestamp, unit="s", utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.floor("min"); d["m"] = d.t.dt.hour * 60 + d.t.dt.minute - 555
d = d[(d.m >= 0) & (d.m < 375)].drop_duplicates("t").sort_values("t").drop(columns="timestamp").reset_index(drop=True); d.to_parquet("nifty_1m.parquet", index=False, compression="zstd")
x = S.five(d); G = {k: v.set_index("m") for k, v in d.groupby(d.t.dt.date)}; T = []; days = sorted(G); free = {}; cnt = {}
def expiry(day):
    wd = 3 if day < date(2025, 9, 1) else 1; e = day
    while True:
        if e.weekday() == wd:
            y = e
            while y not in G and y < days[-1] and y > day: y -= timedelta(days=1)
            if y >= day and (y in G or y >= days[-1]): return str(y)
        e += timedelta(days=1)
for k in x[x.side != 0].itertuples():
    m, g, s = k.b * 5 + 5, G[k.day], int(k.side)
    if str(k.day) < "2022-01-01" or not S.FIRST <= 555 + m <= S.LAST or m not in g.index or m <= free.get(k.day, -1) or cnt.get(k.day, 0) >= S.MAX_TRADES: continue
    en = float(g.open[m]); sl = float(k.o); r = (en - sl) * s
    if r <= 0: continue
    tg, out = en + s * r, None
    for z in g.itertuples():
        if z.Index < m: continue
        if z.Index >= 360: out = (z.Index, float(z.open), 0); break
        if (z.open - sl) * s <= 0 or (z.open - tg) * s >= 0: out = (z.Index, float(z.open), 1 if (z.open - tg) * s >= 0 else -1); break
        if ((z.low if s > 0 else z.high) - sl) * s <= 0: out = (z.Index, sl, -1); break
        if ((z.high if s > 0 else z.low) - tg) * s >= 0: out = (z.Index, tg, 1); break
    if not out: print("no exit", k.day, m); continue
    free[k.day] = out[0]; cnt[k.day] = cnt.get(k.day, 0) + 1
    T.append([str(k.day), 0, s, 555 + m, 555 + out[0], round(en, 2), round(out[1], 2), out[2], int(round(en / 50) * 50) - 50 * s, expiry(k.day), None, None, ""])
print(len(T), "trades", len(days), "days", round(time.time() - t0), "s", flush=True); memo = {}
ALT = {}
def get(*k):
    if k not in memo: memo[k] = N.feed(*k)
    return memo[k]
for i, t in enumerate(sorted(T, reverse=True)):
    if len(memo) > 400: memo.clear()
    r = N.price([*t[:9]], get)
    if r is None: memo.clear(); print("no answer", t[0]); continue
    n = round((t[8] - t[5]) / 50); al = {}          # last price of every minute from 2 before the entry to the exit + 3, bought strike only
    for q in (n, n - 1, n + 1, n - 2, n + 2):
        f = get(t[0], t[2], q) or {}
        al.update({w: v[0] for w, v in f.items() if t[3] - 2 <= w <= max(t[4], t[3]) + 3 and abs(v[2] - t[8]) < 1})
    ALT[f'{t[0]} {t[3]}'] = al
    t[10:] = list(r)
    if i % 50 == 0: print(i, t, round(time.time() - t0), flush=True)
json.dump({"cols": ["day", "rule", "side", "in_min", "out_min", "nifty_in", "nifty_out", "exit", "strike", "expiry", "buy", "sell", "kind"], "first": T[0][0], "last": str(days[-1]), "days": sum(len(G[q]) >= 300 and str(q) >= "2022" for q in days), "trades": T}, open("docs/nifty_algo2_bt.json", "w"), separators=(",", ":"))
json.dump(ALT, open('alt.json', 'w'))
from collections import Counter; print(Counter(t[12] for t in T), dict(H.CALLS), round(time.time() - t0), "s")
