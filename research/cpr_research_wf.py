"""Research step 5: gross vs cost, and walk-forward (pick filters on one half, score on the other) for CPR-swing alone."""
import json, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).parent; OUT = HERE / "results"
exec(open(HERE / "cpr_research_run.py").read().split("res = {\"split_date\"")[0])          # reuse df, run_portfolio, metrics, evaluate, EARLY/LATE
b = run_portfolio(df.base_ok)
print("baseline trades", len(b), "| mean gross R", round(b.R.mean(), 3), "| mean cost R", round(b.cost_R.mean(), 3), "| mean net R", round(b.netR.mean(), 3), "| median risk %", round(b.risk_pct.median(), 2))
print("gross expectancy early/late:", round(b[b.D < SPLIT].R.mean(), 3), round(b[b.D >= SPLIT].R.mean(), 3))
for cs in (0.0, 0.0002, 0.0005):
    x = b.R - 2 * cs * b.entry / b.risk; print(f"  cost/side {cs*100:.3f}% -> exp {x.mean():.3f}R  total {x.sum():.1f}R")
add = pd.read_csv(OUT / "add_filter_all.csv")
FILT = [(r.feature, r.op, r.thr) for r in add.itertuples()]
def mk(f, op, t): return (df[f] >= t) if op == ">=" else (df[f] <= t)
def greedy(train, steps=3):
    cur = df.base_ok.copy(); chosen = []
    for _ in range(steps):
        b0 = metrics(run_portfolio(cur & train)); best = None
        for (f, op, t) in FILT:
            m = cur & mk(f, op, t); tr = metrics(run_portfolio(m & train))
            if tr["n"] < 60: continue
            sc = tr["expR"] - b0["expR"] + 0.002 * (b0["dd"] - tr["dd"])
            if tr["expR"] > b0["expR"] and tr["dd"] <= b0["dd"] and (best is None or sc > best[0]): best = (sc, (f, op, t), m)
        if not best: break
        chosen.append(best[1]); cur = best[2]
    return chosen, cur
wf = {}
for nm, tr, te in (("train early -> test late", EARLY, LATE), ("train late -> test early", LATE, EARLY)):
    ch, cur = greedy(tr)
    wf[nm] = {"chosen": [f"{f} {op} {t:.3f}" for f, op, t in ch], "train": metrics(run_portfolio(cur & tr)), "test": metrics(run_portfolio(cur & te)), "test_unfiltered": metrics(run_portfolio(df.base_ok & te))}
    print(nm, json.dumps(wf[nm], default=str), flush=True)
json.dump(wf, open(OUT / "stage5_cpr_wf.json", "w"), default=str, indent=1)
