"""Test branch only: real Dhan premiums for the Strategy 4 backtest trades -> s4_out.json"""
import json, time
import nifty_algo_prices as N
T = json.load(open("s4_trades.json")); memo = {}; t0 = time.time(); bad = 0
def get(*k):
    if k not in memo: memo[k] = N.feed(*k)
    return memo[k]
for rnd in range(3):
    for i, t in enumerate(sorted((t for t in T if not t[12]), reverse=True)):
        if len(memo) > 300: memo.clear()
        r = N.price(t, get)
        if r is None: bad += 1; memo.clear(); time.sleep(5); print("no answer", t[0], flush=True); continue
        t[10:] = list(r)
        if i % 30 == 0: print(rnd, i, t, round(time.time() - t0), flush=True)
json.dump(T, open("s4_out.json", "w"), separators=(",", ":"))
print("done", len(T), {k: sum(t[12] == k for t in T) for k in ("R", "N", "")}, "no answer", bad, dict(N.H.CALLS), round(time.time() - t0), "s")
