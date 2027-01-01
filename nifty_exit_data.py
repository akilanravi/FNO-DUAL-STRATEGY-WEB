"""Test branch only: minute premiums of every strike the NIFTY algo could have bought -> exit_test/premiums_itm.parquet"""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
import pandas as pd
import option_history as H, option_premium as P
Q = {(d, s): (set(k), st) for d, s, k, st in json.load(open("exit_test/requests.json"))}
jobs, used = [], set()
for (d, s), (k, st) in sorted(Q.items()):
    n = str(date.fromisoformat(d) + timedelta(days=1))
    for x in st:
        if (d, s, x) in used: continue
        two = (n, s) in Q and x in Q[(n, s)][1]
        used |= {(d, s, x)} | ({(n, s, x)} if two else set()); jobs.append((d, n, s, x))
print(len(jobs), "requests", flush=True)
rows, fail, dead, t0 = [], [0], [None], time.time()
def one(j):
    d, n, s, x = j
    if dead[0]: return
    try: r = H.post("/charts/rollingoption", dict(exchangeSegment="NSE_FNO", interval="1", securityId=13, instrument="OPTIDX", expiryFlag="WEEK", expiryCode=1, strike=f"ATM{x:+d}" if x else "ATM", drvOptionType="CALL" if s > 0 else "PUT", requiredData=["close", "volume", "strike"], fromDate=d, toDate=n))
    except H.TokenDead as e: dead[0] = str(e); return
    if r is None: fail[0] += 1; return
    b = (r.get("data") or {}).get("ce" if s > 0 else "pe") or {}
    for t, c, v, k in zip(*[b.get(q) or [] for q in ("timestamp", "close", "volume", "strike")]):
        y = datetime.fromtimestamp(t, P.IST); dd = str(y.date())
        if v > 0 and c > 0 and (dd, s) in Q and y.hour * 60 + y.minute >= 585: rows.append((dd, s, int(k), y.hour * 60 + y.minute - 555, float(c)))
with ThreadPoolExecutor(3) as ex:
    for i, _ in enumerate(ex.map(one, jobs)):
        if i % 500 == 0: print(i, len(rows), fail[0], dict(H.CALLS), round(time.time() - t0), flush=True)
f = pd.DataFrame(rows, columns=["d", "s", "k", "m", "c"]).drop_duplicates(["d", "s", "k", "m"]).sort_values(["d", "s", "k", "m"])
f = f.astype({"s": "int8", "k": "int32", "m": "int16", "c": "float32"}); f.to_parquet("exit_test/premiums_all.parquet", index=False, compression="zstd"); print(len(f), "minutes", f.d.nunique(), "days, no answer", fail[0], "token", dead[0], round(time.time() - t0), "s")
