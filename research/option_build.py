"""One-off: option estimates for the past year (marked E), Order Flow, CPR Swing and 70% Strong entries since 21 Dec, real premiums for the recent days."""
import sys, json, math; sys.path.insert(0, ".")
from pathlib import Path
from datetime import datetime, date, timedelta
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
import strategy_board as B, option_premium as P, option_history as H, top3_live as T3, scanner_engine_time_filtered as eng
now = datetime.now(B.IST); inst = eng.load_dhan_instrument_map(eng.WATCHLIST); FILES = json.loads(Path("data/symbol_files.json").read_text())
with ThreadPoolExecutor(4) as p: fresh = dict(zip(inst, p.map(lambda s: eng.fetch_dhan_intraday_5m(inst[s], days_back=11), inst)))
fr = {}
for s, d in fresh.items():
    if not len(d): continue
    f = Path(f"data/cache_5m/{FILES.get(s)}_5m.parquet"); c = ["datetime", "open", "high", "low", "close", "volume"]; d = T3.naive(d)[c]
    fr[s] = pd.concat([x := T3.naive(pd.read_parquet(f))[c], d[d.datetime > x.datetime.iloc[-1]]], ignore_index=True) if f.exists() else d
print("frames", len(fr), "of", len(inst)); recent = {s: d[d.datetime >= "2026-12-14"].reset_index(drop=True) for s, d in fr.items()}
B.live(recent, now, start="2026-12-21"); extra = json.loads(Path("research/strong_21_28.json").read_text()); can = {s: B.bars_of(d) for s, d in recent.items()}
for day in ("2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-28", "2026-12-29", "2026-12-30"):
    old = B._load(f"board/{day}.json").get("rows", []); keys = B.signals(day) if day == "2026-12-30" else {k: e for k, e in B.signals(day).items() if k[0] in ("flow", "cpr_swing", "strong")}
    for d_, s, side, t, e in extra:
        if d_ == day: keys.setdefault(("strong", s, side, t), e)
    rows = B.score(keys, can, day, now, old); (B.OUT / f"{day}.json").write_text(json.dumps(dict(date=day, rows=rows), separators=(",", ":"))); print(day, len(rows))
# estimates
days = sorted(f.stem for f in B.OUT.glob("20*.json")); ex = H.expiries(days); con = P.master(); step = {}
for s, v in con.items():
    k = sorted({a for a, _ in v[0][2]}); px = float(fr[s].close.iloc[-1]) if s in fr else k[len(k) // 2]; g = [b - a for a, b in zip(k, k[1:]) if a < px * 1.1 and b > px * .9]; step[s] = (float(np.median(g)) if g else px * .02, v[0][1])
HV = {}
for s, d in fr.items(): c = d.groupby(d.datetime.dt.strftime("%Y-%m-%d")).close.last(); HV[s] = (np.log(c / c.shift(1)).rolling(20, min_periods=8).std() * math.sqrt(252) * 1.1).shift(1).bfill().clip(.16, 1.2).to_dict()
def est(s, side, day, e, x, t0, t1):
    st, lot = step[s]; k = round(e / st) * st; q = next(z for z in ex if z >= str(date.fromisoformat(day) + timedelta(days=3))); n = np.busday_count(day, q); iv = HV[s].get(day, .3); f = lambda sp, m: eng.bs_option_price(sp, k, (n + (930 - m) / 375) * 365 / 252, iv, side)
    a, b = f(e, t0), f(x, t1); return [round(k, 2), lot, round(a, 2), round(b, 2), P.net(s, lot, a, b), "E", q]
for day in days:
    J = json.loads((B.OUT / f"{day}.json").read_text())
    for r in J["rows"]:
        if r[7] in ("TARGET", "STOP", "EOD") and len(r) < 18 and day <= "2026-12-24" and r[1] in step and r[1] in HV and step[r[1]][1] > 1: r[11:] = est(r[1], r[2], day, r[4], r[9], B.MIN(r[3]), B.MIN(r[8]))
    (B.OUT / f"{day}.json").write_text(json.dumps(J, separators=(",", ":")))
E0 = {d: {tuple(r[:4]): r[11:] for r in B._load(f"board/{d}.json")["rows"]} for d in days if d >= "2026-12-21"}; B.reindex(); print("estimates done", flush=True)
H.main(45, "2026-12-21")
for day in ("2026-12-30", "2026-12-29", "2026-12-28"):
    J = B._load(f"board/{day}.json"); P.attach(day, J["rows"], 2000); (B.OUT / f"{day}.json").write_text(json.dumps(J, separators=(",", ":")))
B.reindex(); q = [(E0[d][tuple(r[:4])], r) for d in E0 for r in B._load(f"board/{d}.json")["rows"] if len(r) >= 18 and r[16] == "R" and len(E0[d][tuple(r[:4])]) == 7]
if q:
    pc = lambda v: (v[3] / v[2] - 1) * 100
    for w in ("TARGET", "STOP", "EOD"): z = [(pc(a), pc(r[11:])) for a, r in q if r[7] == w]; print("estimate vs real,", w, len(z), "avg % of premium", np.mean(z, axis=0).round(2), "medians", np.median(z, axis=0).round(2))
    print("net rupees per trade: estimate", round(np.mean([a[4] for a, _ in q])), "real", round(np.mean([r[15] for _, r in q])), "premium level", round(np.median([a[2] / r[13] for a, r in q]), 2))
for d in E0: R = B._load(f"board/{d}.json")["rows"]; print(d, len(R), {k: sum((r[16] if len(r) >= 18 else "-") == k for r in R) for k in "REN-"})
