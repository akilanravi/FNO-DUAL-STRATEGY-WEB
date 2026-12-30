"""One-off: past year for the strategy board. Signals: eagle-data trade log (Strategy 2 and the 7 setups), docs/data.json (Strategy 3), the Top3 and CPR rules
run again on data/cache_5m. Every trade is replayed with strategy_board's common rule.   python research/board_history.py trades_2y.parquet"""
import sys, json, collections; sys.path.insert(0, ".")
from pathlib import Path
from datetime import datetime
import numpy as np, pandas as pd
import strategy_board as B, top3_rules as R, top3_live as T3, cpr_final_rule as F
FILES = json.loads(Path("data/symbol_files.json").read_text()); START, END = "2025-12-29", "2026-12-18"; K = collections.defaultdict(dict)
raw = {s: pd.read_parquet(p) for s, f in FILES.items() if (p := Path(f"data/cache_5m/{f}_5m.parquet")).exists()}; candles = {s: B.bars_of(d) for s, d in raw.items()}
def add(day, k, s, side, t, e):
    if START <= day <= END and B.MIN(t) < B.LAST and s in candles: K[day].setdefault((k, s, side, t), round(float(e), 2))
t = pd.read_parquet(sys.argv[1]); t = t[(t.date >= START) & (t.date <= END)]
for r in t.itertuples():
    k = {"S2": "s2"}.get(r.strategy, r.strategy)
    if k in B.STRATS: add(r.date, k, r.symbol, r.side, B.HM(r.m), r.entry)
for r in json.loads(Path("docs/data.json").read_text())["strategy3"]["all_entries_1y"]: add(r["Date"], "s3", r["Symbol"], r["Side"], r["Entry_Time"], r["Spot_Entry"])
C = json.loads(Path("docs/cpr_strategy_bt.json").read_text())
for r in C["trades"]: r = dict(zip(C["cols"], r)); add(r["date"], "cpr_fade", r["symbol"], r["side"], r["entry_time"], r["entry"])
print("log", sum(map(len, K.values())), flush=True)
rules = json.loads(T3.RULES.read_text())["symbols"]; last = pd.Timestamp(END); u, G, _ = R.grid(T3.naive(raw["NIFTY"]), last); nif = R.context(u, G); bad = []
for s, info in rules.items():
    if s not in raw: continue
    try:
        u, G, real = R.grid(T3.naive(raw[s]), last); names, Z, valid, _ = R.conditions(u, G, nif, np.array(info["lim"])); ix = {n: i for i, n in enumerate(names)}
        px = {d: {b[0]: b[1] for b in v} for d, v in candles[s].items()}
        for r in info["top"]:
            sd = 1 if r["side"] == "CE" else -1; sig = np.logical_and.reduce([Z[ix[n], 0 if sd > 0 else 1] for n in r["rule"]])
            for d in range(25, len(u)):
                n = j = 0; day = str(pd.Timestamp(u[d]).date())
                while j < R.SLOTS and n < 2:
                    b = R.FIRST + j
                    if not sig[d][j] or not real[d, b - 1] or not real[d, b]: j += 1; continue
                    st, k, _p = T3.follow(G, real, d, b, sd); m = 555 + 5 * b; n += 1; j = k + 1 - R.FIRST
                    if m in px.get(day, {}): add(day, "top3", s, r["side"], B.HM(m), px[day][m])
    except Exception as x: bad.append((s, repr(x)))
print("top3", bad[:3], len(bad), flush=True)
cfg = json.loads(F.CFG.read_text())["lots"]; SEC = F.sectors(); of = {s: k for k, m in SEC.items() for s in m}; PP = {s: F.prep(F.clean(d)) for s, d in raw.items()}
lots = {s: v["lot"] * (v["price"] / PP[s]["c"][-1] if abs(v["price"] / PP[s]["c"][-1] - 1) > .5 else 1) for s, v in cfg.items() if s in PP}; IX = F.sector_indices(PP, SEC); SC = {}
for day in PP["NIFTY"]["days"]:
    for q in F.scan_day(PP, IX, SC, day, lots, of): x = F.row(q); add(x["time"][:10], "cpr_final", x["symbol"], x["side"], x["time"][11:16], x["entry"])
now = datetime.now(B.IST); off = collections.Counter()
for day, keys in sorted(K.items()):
    if len(keys) < 5: continue
    rows = B.score(keys, candles, day, now); B.save(day, rows, now)
    for r in rows:
        b = [x for x in candles[r[1]].get(day, []) if x[0] == B.MIN(r[3])]; off[r[0], bool(b) and abs(b[0][1] / r[4] - 1) < 1e-3] += 1
print({str(k): v for k, v in off.items()}); D = json.loads((B.OUT / "index.json").read_text())["days"]; print(len(D), min(D), max(D))
S = collections.defaultdict(lambda: np.zeros(5))
for d, a in D.items():
    if d <= END:
        for k, x in a.items(): S[k] += [x[0], x[1], x[2], x[3], x[6]]
for k, v in sorted(S.items(), key=lambda z: -z[1][4] / z[1][0]): print(k, v[:4].astype(int), "hit", round(v[1] / v[0], 3), "avg %", round(v[4] / v[0], 4))
