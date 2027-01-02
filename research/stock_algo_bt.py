"""5-year backtest of stock_algo_rules.py on 5-minute candles -> trades.json (no option prices yet). The candles and this file's helpers are on the branch stock-algo-test, folder stock_algo_work (run it there as bt.py)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).parent; sys.path[:0] = [str(H), str(H.parent)]
import codec, stock_algo_rules as R
SEC = json.loads((H / "sectors.json").read_text()); U = json.loads((H / "universe.json").read_text()); sec = {s: k for k, v in SEC["stocks"].items() for s in v}
SPECIAL = {"2022-10-24", "2023-11-12", "2024-11-01", "2025-10-21", "2026-11-08"}
def load(n):
    d = codec.load_candles(H / "c5" / f"{n}.bin")[1]
    x = pd.DataFrame({k: d[k] for k in "ohlcv"}); x["t"] = pd.to_datetime((d["t"] + 330) * 60, unit="s")
    x = x[~x.t.dt.strftime("%Y-%m-%d").isin(SPECIAL) & (x.t.dt.weekday < 5)].reset_index(drop=True)
    return x
def adjust(x):
    """split, bonus, demerger: an overnight jump below -15% or above +25% scales all earlier prices"""
    day = x.t.dt.normalize(); first = day.ne(day.shift()); g = (x.o / x.c.shift()).where(first); bad = (g < .85) | (g > 1.25); f = g.where(bad, 1).fillna(1); adj = f[::-1].cumprod()[::-1].shift(-1).fillna(1)
    ev = [(str(day[i].date()), round(float(g[i]), 3)) for i in np.flatnonzero(bad)]
    y = x.copy()
    for c in "ohlc": y[c] = x[c] * adj
    y["adj"] = adj
    return y, ev
def simulate(x, g, d, b, z):
    """first 5-minute candle b is the signal -> (entry, exit, out candle, why)"""
    e = g["o"][d, b + 1]
    if not e > 0: return None
    lv = R.levels(x, d, b, e, z)
    if not lv: return None
    st, tg = lv[0] * z, lv[1] * z
    for j in range(b + 1, R.OUT + 1):
        if x["l"][d, j] <= st: return e, (st if j == b + 1 else min(st, x["o"][d, j])) * z, j, -1, lv
        if x["h"][d, j] >= tg: return e, tg * z, j, 1, lv
    return e, g["c_"][d, R.OUT], R.OUT, 0, lv
def main(first=R.FIRST):
    R.FIRST = first; T, MT, evs = [], [], {}; I = {n: R.grid(load(n)) for n in set(SEC["index"].values())}
    for s in U:
        y, ev = adjust(load(s)); evs[s] = ev; g = R.grid(y); g["c_"] = pd.DataFrame(g["c"]).ffill(axis=1).to_numpy(); m = R.match(g, I[SEC["index"][sec[s]]]); A = y.assign(day=y.t.dt.normalize()).groupby("day").adj.last().reindex(g["day"]).to_numpy()
        X = {z: R.lines(g, z) for z in (1, -1)}
        for d in np.flatnonzero(m):
            z = int(m[d]); day = str(g["day"][d].date()); MT.append((day, s, z))
            for b in range(R.FIRST, R.LAST + 1):
                if R.is_signal(X[z], d, b):
                    r = simulate(X[z], g, d, b, z)
                    if r: e, o, j, w, lv = r; T.append([day, s, z, 555 + 5 * (b + 1), 555 + 5 * (j + 1), *[round(float(v) / A[d], 2) for v in (e, o, lv[0], lv[1])], w, round(z * (o / e - 1) * 100, 3)])
                    break
    T.sort(key=lambda t: (t[0], t[3], t[1])); return T, MT, evs, I
if __name__ == "__main__":
    for f in (3, 12):
        T, MT, evs, I = main(f); t = pd.DataFrame(T, columns="day s z tin tout e x st tg w g".split()); t["y"] = t.day.str[:4]; print("first candle", f, len(T), "matches", len(MT))
        for z in (1, -1): print(z, t[t.z == z].groupby("y").g.agg(["size", "mean", lambda v: (v > .1).mean() * 100]).round(3).T.to_string())
        print("net", (t.g - .1).mean().round(4), "t", round((t.g - .1).mean() / t.g.std() * len(t) ** .5, 2))
        if f == 3: json.dump(dict(t=T, m=MT, first=min(x[0] for x in MT), ev={k: v for k, v in evs.items() if v}), open(H / "trades.json", "w"), separators=(",", ":"))
    print({k: v for k, v in evs.items() if v})
