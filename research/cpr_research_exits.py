"""Research step 3: exit / stop-distance grid on the baseline CPR-swing entries, evaluated on the early and late half separately."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent; ROOT = HERE.parent; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import cpr_mix_builder as mb
from cpr_research_gen import sim
COST_SIDE = 0.0005; MAX_POS = 2
STRUCT = ["g_wk", "g_dy", "g_ema", "g_cross", "g_vwap", "g_st5", "g_trend", "g_mkt", "g_room", "g_chase", "g_stop"]
OUT = HERE / "results"

df = pd.read_parquet(HERE / "candidates.parquet")
df["gradeA"] = (df.rsi5 > 5) & (df.adx5 > 20) & (df.adx_slope > 0)
df["gradeB"] = ~df.gradeA & (((df.rsi5 > 0) & (df.adx5 > 20) & (df.adx_slope > 0)) | ((df.rsi5 > 5) & (df.adx5 > 18)))
df["base_ok"] = df[STRUCT].all(axis=1) & (df.gradeA | df.gradeB)
df = df.sort_values(["et", "sym"]).reset_index(drop=True)
SPLIT = pd.Timestamp("2026-05-11").date()
data = json.loads(mb.DATAJ.read_text()); by = {}
for k in ("strategy1", "strategy2"):
    for t in data[k]["all_entries_1y"]: by.setdefault(t["Symbol"], []).append(t)
smap = mb.symbol_files(by)


_AC = {}
def arrays(sym):
    if sym in _AC: return _AC[sym]
    _AC[sym] = _arrays(sym); return _AC[sym]


def _arrays(sym):
    d = pd.read_parquet(mb.CACHE / f"{smap[sym]}_5m.parquet").sort_values("datetime").reset_index(drop=True); L = mb.Levels(d)
    dd = d["datetime"].dt.date.to_numpy(); n = len(d); last = np.zeros(n, bool); last[:-1] = dd[1:] != dd[:-1]; last[-1] = True
    wk = {}
    for D in set(dd):
        lv = L.at(D)
        if lv: wk[D] = (lv[2], lv[3])
    return d, dict(o=d.open.to_numpy(float), h=d.high.to_numpy(float), l=d.low.to_numpy(float), c=d.close.to_numpy(float), dd=dd, last=last, wk=wk)


def resim(rows, cfg):
    """rows: baseline rows (first per signal). cfg: t1, t2, days, be, wfail, slx (stop distance multiplier), split"""
    out = []
    for sym, g in rows.groupby("sym"):
        d, A = arrays(sym); ts = d["datetime"]
        for r in g.itertuples(index=False):
            j = int(ts.searchsorted(r.et)); sd = 1 if r.dr == "CE" else -1
            risk = r.risk * cfg["slx"]; sl = r.entry - sd * risk
            R, xj, reason, sess = sim(sd, r.entry, sl, risk, j, A["o"], A["h"], A["l"], A["c"], A["dd"], A["last"], A["wk"], cfg["t1"], cfg["t2"], cfg["days"], cfg["be"], cfg["wfail"], cfg["split"])
            out.append((r.sid, sym, r.D, r.et, d["datetime"].iloc[xj], R - 2 * COST_SIDE * r.entry / risk, reason))
    return pd.DataFrame(out, columns=["sid", "sym", "D", "et", "xt", "netR", "reason"])


def portfolio(t):
    t = t.sort_values(["et", "sym"]); et, xt, sym = t["et"].to_numpy(), t["xt"].to_numpy(), t["sym"].to_numpy(); open_ = []; keep = []
    for i in range(len(t)):
        open_ = [p for p in open_ if p[0] > et[i]]
        if len(open_) >= MAX_POS or any(p[1] == sym[i] for p in open_): continue
        open_.append((xt[i], sym[i])); keep.append(i)
    return t.iloc[keep]


def metrics(t):
    if len(t) == 0: return dict(n=0, win=0, sl=0, netR=0, expR=0, pf=0, dd=0)
    t = t.sort_values("xt"); r = t["netR"].to_numpy(); cum = np.cumsum(r); dd = float((np.maximum.accumulate(np.r_[0, cum])[1:] - cum).max()); gp, gl = r[r > 0].sum(), -r[r < 0].sum()
    return dict(n=len(t), win=round(float((r > 0).mean() * 100), 1), sl=round(float(t["reason"].isin(["STOP"]).mean() * 100), 1), netR=round(float(r.sum()), 1), expR=round(float(r.mean()), 3),
                pf=round(float(gp / gl), 2) if gl > 0 else 9.99, dd=round(dd, 1))


base_rows = df[df.base_ok].drop_duplicates("sid", keep="first")
print("baseline signal rows", len(base_rows), flush=True)
GRID = []
for slx in (1.0, 1.5, 2.0):
    for (t1, t2, split) in ((1.0, 2.0, 0.5), (1.5, 3.0, 0.5), (2.0, 3.0, 0.5), (2.0, 4.0, 0.5), (3.0, 5.0, 0.5), (1.5, 1.5, 1.0), (2.0, 2.0, 1.0), (3.0, 3.0, 1.0)):
        for days in (1, 3, 5):
            for be in (False, True):
                GRID.append(dict(slx=slx, t1=t1, t2=t2, split=split, days=days, be=be, wfail=True))
GRID.append(dict(slx=1.0, t1=2.0, t2=3.0, split=0.5, days=3, be=False, wfail=False))
print("configs", len(GRID), flush=True)
rows = []
cache = {}
for q, cfg in enumerate(GRID):
    t = resim(base_rows, cfg); p = portfolio(t)
    m = {"cfg": cfg, "all": metrics(p), "early": metrics(p[p.D < SPLIT]), "late": metrics(p[p.D >= SPLIT])}; rows.append(m)
    if q % 20 == 0: print(q, cfg, m["all"], flush=True)
json.dump(rows, open(OUT / "stage3_exits.json", "w"), default=str)
flat = pd.DataFrame([{**r["cfg"], **{f"{k}_{x}": v for k in ("all", "early", "late") for x, v in r[k].items()}} for r in rows]); flat.to_csv(OUT / "stage3_exits.csv", index=False)
b = flat[(flat.slx == 1.0) & (flat.t1 == 2.0) & (flat.t2 == 3.0) & (flat.split == 0.5) & (flat.days == 3) & (~flat.be) & flat.get("wfail", True)].iloc[0]
print("BASELINE exits:", b[["all_n", "all_expR", "all_dd", "all_sl"]].to_dict())
good = flat[(flat.early_expR > b.early_expR) & (flat.late_expR > b.late_expR) & (flat.all_dd <= b.all_dd)].sort_values("all_expR", ascending=False)
print("exit configs better in BOTH halves, DD not worse:", len(good), "of", len(flat))
print(good.head(12)[["slx", "t1", "t2", "split", "days", "be", "all_n", "all_win", "all_sl", "all_netR", "all_expR", "all_dd", "early_expR", "late_expR"]].to_string(index=False))
