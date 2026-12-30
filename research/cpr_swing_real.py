"""CPR Swing, own 1-3 day exits, on REAL option premiums: 1 lot ATM, monthly expiry at least 7 days away; half sold at target 1, rest at the final exit.
-> docs/board/cpr_swing_real.json. The two halves are priced as half a lot each, so one trade = the average of the two exits on 1 lot."""
import sys, json, time; sys.path.insert(0, ".")
from pathlib import Path
from datetime import date, timedelta
import numpy as np, option_history as H, option_premium as P, strategy_board as B, scanner_engine_time_filtered as eng
T = json.loads(Path("research/cpr_swing_trades.json").read_text()); days = sorted(f.stem for f in B.OUT.glob("20*.json")); allx = H.expiries(days); inst = eng.load_dhan_instrument_map(eng.WATCHLIST); memo = {}; calls = [0]; t0 = time.time()
def series(s, side, X, d, k):
    key = (s, side, X, d, k)
    if key not in memo:
        code = [x for x in allx if x >= d].index(X) + 1; calls[0] += 1
        q = H.roll(inst[s], side, code, d, str(date.fromisoformat(d) + timedelta(days=1)), "ATM" if not k else f"ATM{k:+d}"); memo[key] = None if q is None else q
        for dy, v in (q or {}).items(): memo.setdefault((s, side, X, dy, k), {dy: v}) if dy != d else None
    return (memo[key] or {}).get(d, {})
def at(b, m, i):
    if m in b: return b[m][i]
    p = [x for x in b if m - 30 <= x < m]; return b[max(p)][1] if p else None
def price(s, side, X, d, m, K, step, i):
    """price of strike K on day d at minute m; the ATM series moves with the stock, so look for K among its neighbours"""
    a = series(s, side, X, d, 0); near = [x for x in a if m - 30 <= x <= m] or [x for x in a if x >= m][:1]
    if not near: return None
    k0 = a[max(near)][2]; n = int(round((K - k0) / step)); n = n if side == "CE" else n; tried = []
    for k in [n, -n, n + 1, n - 1, -n + 1, -n - 1]:
        if k in tried or abs(k) > 10: continue
        tried.append(k); b = {x: v for x, v in series(s, side, X, d, k).items() if abs(v[2] - K) < 1e-6}; p = at(b, m, i)
        if p: return p
    return None
out, miss = [], {"entry": 0, "exit": 0}
for t in T:
    s, side, d = t["s"], t["side"], t["d"]; X = next(x for x in allx if x >= str(date.fromisoformat(d) + timedelta(days=7))); a = series(s, side, X, d, 0); near = [x for x in a if t["m"] - 30 <= x <= t["m"]]
    if not near: miss["entry"] += 1; continue
    w = a[max(near)]; K = w[2]; buy = at({x: v for x, v in a.items() if v[2] == K}, t["m"], 0); up = series(s, side, X, d, 1); st = [abs(v[2] - a[x][2]) for x, v in up.items() if x in a and v[2] != a[x][2]]; step = float(np.median(st)) if st else K * .02
    lot = int(float(inst[s].get("lotSize") or 0)); f = w[3] / t["e"] if w[3] else 1; lot = round(lot / f) if abs(f - 1) > .2 else lot
    px = [price(s, side, X, q[1], q[2], K, step, 0 if q[4] else 1) for q in t["fills"]]
    if not buy or None in px: miss["exit"] += 1; continue
    sell = sum(q[0] * p for q, p in zip(t["fills"], px)); out.append(dict(s=s, side=side, date=d, time=B.HM(t["m"]), grade=t["g"], why=t["why"], entry=round(t["e"], 2), pct=round(t["pct"], 3), strike=K, lot=lot, expiry=X, buy=buy, sell=round(sell, 2), gross=round((sell - buy) * lot), net=P.net(s, lot, buy, sell) - (24 if len(px) > 1 else 0), out=t["fills"][-1][1] + " " + B.HM(t["fills"][-1][2])))
    if len(out) % 50 == 0: print(len(out), miss, calls, round(time.time() - t0), flush=True)
Path("docs/board/cpr_swing_real.json").write_text(json.dumps(dict(trades=out, missing=miss), separators=(",", ":")))
n = np.array([x["net"] for x in out], float); g = np.array([x["gross"] for x in out], float); paid = sum(x["buy"] * x["lot"] for x in out); rng = np.random.default_rng(1); bs = [rng.choice(n, len(n)).mean() for _ in range(4000)]
print("RESULT", len(out), "missing", miss, "calls", calls, "net/lot", n.mean().round(), "gross/lot", g.mean().round(), "win", (n > 0).mean().round(3), "% of premium", round(n.sum() / paid * 100, 2), "total", n.sum(), "95%", np.percentile(bs, [2.5, 97.5]).round())
eq = np.cumsum([x["net"] for x in sorted(out, key=lambda x: x["out"])]); print("RESULT max drawdown", (np.maximum.accumulate(np.maximum(eq, 0)) - eq).max(), "best 5 trades", np.sort(n)[-5:], "without them", np.sort(n)[:-5].mean().round())
def grp(name, f):
    for k in sorted({f(x) for x in out}): v = [x["net"] for x in out if f(x) == k]; pc = [x["pct"] for x in out if f(x) == k]; print("RESULT", name, k, len(v), "net/lot", round(np.mean(v)), "win", round(np.mean([a > 0 for a in v]), 2), "stock %", round(np.mean(pc), 3))
grp("month", lambda x: x["date"][:7]); grp("side", lambda x: x["side"]); grp("grade", lambda x: x["grade"]); grp("exit", lambda x: x["why"])
