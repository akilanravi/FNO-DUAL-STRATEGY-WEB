"""How many trades a day / per stock should Strategy 1 and 2 take on the small-gap stocks? Trades spread over the whole year (the old cap "5 per stock a year" used them all in the first months).
Own simple portfolio: Rs 20,000 per trade, engine option model and charges, day stops after 2 losses in a row. Pick on the oldest 3 years, confirm on the last 2."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd, scanner_engine_time_filtered as e
D = pd.read_csv("research/results/s12_signals.csv.gz"); Q = json.loads(Path("research/option_gap_close.json").read_text())["stocks"]; end = pd.Timestamp(D.Date.max()); D = D[pd.to_datetime(D.Date) > end - pd.DateOffset(years=5)]
D["y"] = [min(4, int((end - x).days // 365)) for x in pd.to_datetime(D.Date)]; D["day"] = (pd.to_datetime(D.Date) - pd.Timestamp("2021-01-01")).dt.days; D = D.sort_values(["strat", "Date", "Entry_Time", "Exit_Time", "Symbol"]).reset_index(drop=True)
def leg(r, sp):
    e.OPT_SPREAD_PCT = sp; o = e.calc_atm_option_leg(r.Spot_Entry, r.Spot_Exit, r.Hold_Mins, r.IV, r.Side, r.Lot_Size, 1e5); return o["net_pnl"] if o.get("affordable") else np.nan
for sp in (0., .5, 1., 2.): D[f"n{sp}"] = [leg(r, sp) for r in D.itertuples(index=False)]
D = D.dropna(subset=["n1.0"]); D["gap"] = D.Symbol.map(lambda s: Q.get(s, {}).get("gap", 99))
def run(d, M, C, stop=2):
    keep, last, cur = [], {}, None
    for r in d[["Date", "Symbol", "Entry_Time", "Exit_Time", "day", "n1.0"]].itertuples():
        if r.Date != cur: cur, n, op, loss, closed = r.Date, 0, [], 0, "99"
        for x in sorted([x for x in op if x[0] <= r.Entry_Time]):
            op.remove(x); loss = loss + 1 if x[1] < 0 else 0
            if loss >= stop and closed == "99": closed = x[0]
        if r.Entry_Time >= closed or n >= M or r.day - last.get(r.Symbol, -9999) < C: continue
        keep.append(r.Index); n += 1; last[r.Symbol] = r.day; op.append((r.Exit_Time, r[6]))
    return d.loc[keep]
rng = np.random.default_rng(5); out = []
def show(nm, s, t):
    g = t.groupby("Date")["n0.5"].agg(["sum", "size"]); i = rng.integers(0, len(g), (600, len(g))); b = g["sum"].to_numpy()[i].sum(1) / g["size"].to_numpy()[i].sum(1); o, w = t[t.y >= 2], t[t.y < 2]
    r = dict(strategy=s, rule=nm, per_year=round(len(t) / 5), win=round(100 * (t["n1.0"] > 0).mean(), 1), **{f"avg{c}": round(t[f"n{c}"].mean()) for c in ("0.0", "0.5", "1.0", "2.0")}, ci05=[round(np.percentile(b, 2.5)), round(np.percentile(b, 97.5))], old05=round(o["n0.5"].mean()), new05=round(w["n0.5"].mean()), yr1=[len(t[t.y == 0]), round(t[t.y == 0]["n0.5"].sum()), round(t[t.y == 0]["n1.0"].sum())], years05=[round(t[t.y == k]["n0.5"].sum()) for k in range(5)], years1=[round(t[t.y == k]["n1.0"].sum()) for k in range(5)]); out.append(r); print(r, flush=True)
for s in (1, 2):
    d = D[D.strat == s]
    for nm, u in (("all", d), ("gap<=3", d[d.gap <= 3]), ("gap<=2", d[d.gap <= 2]), ("gap>7", d[d.gap > 7])):
        show(f"{nm}, every signal", s, u)
        for M, C in ((5, 0), (2, 0), (1, 0), (5, 14), (5, 30), (5, 70), (2, 30), (1, 30)): show(f"{nm}, {M}/day, stock rest {C}d", s, run(u, M, C))
Path("research/results/gap_rules.json").write_text(json.dumps(out, separators=(",", ":")))
