"""Research step 7: entry timing (close vs next-bar open), stop-loss placement, break-even / trailing, strict time windows - CPR swing.
Every config re-simulates the same logged entries (baseline = current rules). Results are in R (stop distance) net of 0.05%/side cost, early vs late half."""
import sys, json, itertools, time
from pathlib import Path
import numpy as np, pandas as pd
from numba import njit
HERE = Path(__file__).parent; ROOT = HERE.parent; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import cpr_mix_builder as mb
from cpr_swing_scanner import ema, true_range, wilder, supertrend
OUT = HERE / "results"; COST = 0.0005; MAX_POS = 2
STRUCT = ["g_wk", "g_dy", "g_ema", "g_cross", "g_vwap", "g_st5", "g_trend", "g_mkt", "g_room", "g_chase", "g_stop"]


@njit(cache=True)
def sim2(sd, entry, sl, risk, q0, o, h, l, c, day, last, wtc, wbc, atr, e21, st, t1m, t2m, split, be_r, trail, tk, act_r, max_days):
    """returns R (before cost), exit bar, reason code: 1 stop, 2 target2, 3 weekly fail, 4 max days, 5 trail exit, 6 break-even stop, 7 open"""
    n = len(c); stop = sl; rem = 1.0; got = 0.0; t1done = False; sessions = 1; cur = day[q0 - 1] if q0 > 0 else day[q0]
    mfe = 0.0; ext = entry; active = False
    for q in range(q0, n):
        if day[q] != cur: sessions += 1; cur = day[q]
        gap = (o[q] <= stop) if sd == 1 else (o[q] >= stop)
        hit = gap or ((l[q] <= stop) if sd == 1 else (h[q] >= stop))
        if hit:
            px = o[q] if gap else stop; got += rem * (px - entry) * sd / risk
            return got, q, (6 if (stop == entry or (t1done and abs(stop - entry) < 1e-9)) else 1)
        if t1m > 0 and not t1done and ((h[q] >= entry + sd * t1m * risk) if sd == 1 else (l[q] <= entry + sd * t1m * risk)):
            got += split * t1m; rem -= split; t1done = True
        if t1done and t2m > 0 and ((h[q] >= entry + sd * t2m * risk) if sd == 1 else (l[q] <= entry + sd * t2m * risk)):
            got += rem * t2m; return got, q, 2
        fav = ((h[q] - entry) if sd == 1 else (entry - l[q])) / risk
        if fav > mfe: mfe = fav
        ext = max(ext, h[q]) if sd == 1 else min(ext, l[q])
        if be_r > 0 and mfe >= be_r:
            stop = max(stop, entry) if sd == 1 else min(stop, entry)
        if trail > 0 and mfe >= act_r: active = True
        wf = (c[q] < wtc[q]) if sd == 1 else (c[q] > wbc[q])
        if wtc[q] == wtc[q] and wf:
            got += rem * (c[q] - entry) * sd / risk; return got, q, 3
        if active:
            if trail == 1 and atr[q] == atr[q]:
                nt = ext - sd * tk * atr[q]
                stop = max(stop, nt) if sd == 1 else min(stop, nt)
            elif trail == 2 and ((c[q] < e21[q]) if sd == 1 else (c[q] > e21[q])):
                got += rem * (c[q] - entry) * sd / risk; return got, q, 5
            elif trail == 3 and st[q] == -sd:
                got += rem * (c[q] - entry) * sd / risk; return got, q, 5
        if last[q] and sessions >= max_days:
            got += rem * (c[q] - entry) * sd / risk; return got, q, 4
    got += rem * (c[n - 1] - entry) * sd / risk; return got, n - 1, 7


df = pd.read_parquet(HERE / "candidates.parquet")
df["gradeA"] = (df.rsi5 > 5) & (df.adx5 > 20) & (df.adx_slope > 0)
df["gradeB"] = ~df.gradeA & (((df.rsi5 > 0) & (df.adx5 > 20) & (df.adx_slope > 0)) | ((df.rsi5 > 5) & (df.adx5 > 18)))
base = df[df[STRUCT].all(axis=1) & (df.gradeA | df.gradeB)].sort_values(["et", "sym"]).drop_duplicates("sid", keep="first").reset_index(drop=True)
SPLIT = pd.Timestamp("2026-05-11").date()
data = json.loads(mb.DATAJ.read_text()); by = {}
for k in ("strategy1", "strategy2"):
    for t in data[k]["all_entries_1y"]: by.setdefault(t["Symbol"], []).append(t)
smap = mb.symbol_files(by); _AC = {}


def arrays(sym):
    if sym in _AC: return _AC[sym]
    d = pd.read_parquet(mb.CACHE / f"{smap[sym]}_5m.parquet").sort_values("datetime").reset_index(drop=True); L = mb.Levels(d)
    dd = d["datetime"].dt.date.to_numpy(); n = len(d); uniq = {x: i for i, x in enumerate(sorted(set(dd)))}; day = np.array([uniq[x] for x in dd], dtype=np.int64)
    last = np.zeros(n, np.bool_); last[:-1] = day[1:] != day[:-1]; last[-1] = True
    wt = np.full(n, np.nan); wb = np.full(n, np.nan); lv_by = {}
    for x in uniq:
        lv = L.at(x); lv_by[x] = lv
    for i in range(n):
        lv = lv_by[dd[i]]
        if lv: wt[i], wb[i] = lv[2], lv[3]
    A = dict(o=d.open.to_numpy(float), h=d.high.to_numpy(float), l=d.low.to_numpy(float), c=d.close.to_numpy(float), day=day, last=last, wtc=wt, wbc=wb,
             atr=wilder(true_range(d), 14).to_numpy(), e21=ema(d["close"], 21).to_numpy(), st=supertrend(d).to_numpy().astype(np.float64), ts=d["datetime"], dd=dd, lv=lv_by)
    _AC[sym] = A; return A


def prepare():
    """per base row: index of signal bar j and a few stop reference prices (bar arrays are loaded once)"""
    out = []
    for sym, g in base.groupby("sym"):
        A = arrays(sym)
        for r in g.itertuples():
            j = int(A["ts"].searchsorted(r.et)); sd = 1 if r.dr == "CE" else -1
            out.append((r.Index, sym, j, sd, r.entry, r.entry - sd * r.risk, r.risk, r.D, r.et, A["atr"][j]))
    return out


P = prepare()
print("base rows", len(base), flush=True)


def run(cfg):
    """cfg: entry ('close'|'open'), stop ('swing'|'swing+atr'|'atr1.5'|'atr2'|'floor1atr'|'level'), exit settings. Returns portfolio metrics."""
    res = []
    for (idx, sym, j, sd, entry, sl0, risk0, D, et, atr_j) in P:
        A = arrays(sym); n = len(A["c"])
        if cfg["entry"] == "open":
            if j + 1 >= n or A["day"][j + 1] != A["day"][j]: continue
            entry = A["o"][j + 1]; q0 = j + 1; et2 = A["ts"].iloc[j + 1]
            if (entry - base.at[idx, "entry"]) * sd > risk0: continue                  # price ran >1R before the next bar opened: do not chase
        else: q0 = j + 1; et2 = et
        st = cfg["stop"]
        if st == "swing": sl = sl0
        elif st == "swing+atr": sl = sl0 - sd * 0.25 * atr_j
        elif st == "atr1.5": sl = entry - sd * 1.5 * atr_j
        elif st == "atr2": sl = entry - sd * 2.0 * atr_j
        elif st == "floor1atr": sl = sl0 if abs(entry - sl0) >= atr_j else entry - sd * atr_j
        elif st in ("level0", "level25", "level50", "levelwk"):
            lv = A["lv"][A["dd"][j]]; buf = {"level0": 0.0, "level25": 0.25, "level50": 0.5, "levelwk": 0.1}[st]
            lvls = [lv[0] if sd == 1 else lv[1]] + ([lv[2] if sd == 1 else lv[3]] if st == "levelwk" and lv else []) if lv else []
            alt = [x - sd * buf * atr_j for x in lvls]
            sl = (min([sl0] + alt) if sd == 1 else max([sl0] + alt))
        elif st == "level":                                           # beyond the CPR level that was broken (daily TC/BC), if that is farther than the swing stop
            lv = A["lv"][A["dd"][j]]; lvl = (lv[0] if sd == 1 else lv[1]) if lv else None
            alt = (lvl - sd * 0.1 * atr_j) if lvl else sl0
            sl = min(sl0, alt) if sd == 1 else max(sl0, alt)
        else: raise ValueError(st)
        risk = abs(entry - sl)
        if risk <= 0 or risk / entry >= 0.03 or (sd * (entry - sl)) <= 0: continue
        R, xq, rc = sim2(sd, entry, sl, risk, q0, A["o"], A["h"], A["l"], A["c"], A["day"], A["last"], A["wtc"], A["wbc"], A["atr"], A["e21"], A["st"],
                         cfg["t1"], cfg["t2"], cfg["split"], cfg["be"], cfg["trail"], cfg["tk"], cfg["act"], cfg["days"])
        res.append((et2, A["ts"].iloc[xq], sym, D, R - 2 * COST * entry / risk, rc, int(et2.hour * 60 + et2.minute)))
    t = pd.DataFrame(res, columns=["et", "xt", "sym", "D", "netR", "rc", "mins"])
    return t


def portfolio(t, mins_lo=0, mins_hi=9999):
    t = t[(t.mins >= mins_lo) & (t.mins <= mins_hi)].sort_values(["et", "sym"]); et, xt, sym = t["et"].to_numpy(), t["xt"].to_numpy(), t["sym"].to_numpy(); open_ = []; keep = []
    for i in range(len(t)):
        open_ = [p for p in open_ if p[0] > et[i]]
        if len(open_) >= MAX_POS or any(p[1] == sym[i] for p in open_): continue
        open_.append((xt[i], sym[i])); keep.append(i)
    return t.iloc[keep]


def metrics(t):
    if len(t) == 0: return dict(n=0, win=0, sl=0, netR=0, expR=0, pf=0, dd=0)
    t = t.sort_values("xt"); r = t["netR"].to_numpy(); cum = np.cumsum(r); dd = float((np.maximum.accumulate(np.r_[0, cum])[1:] - cum).max()); gp, gl = r[r > 0].sum(), -r[r < 0].sum()
    return dict(n=len(t), win=round(float((r > 0).mean() * 100), 1), sl=round(float(t["rc"].isin([1]).mean() * 100), 1), netR=round(float(r.sum()), 1), expR=round(float(r.mean()), 3),
                pf=round(float(gp / gl), 2) if gl > 0 else 9.99, dd=round(dd, 1))


def summarize(cfg, **kw):
    t = run(cfg); p = portfolio(t, **kw)
    return {"cfg": cfg, "all": metrics(p), "early": metrics(p[p.D < SPLIT]), "late": metrics(p[p.D >= SPLIT])}, t


def cfg(entry="close", stop="swing", t1=2.0, t2=3.0, split=0.5, be=0.0, trail=0, tk=2.0, act=1.0, days=3):
    return dict(entry=entry, stop=stop, t1=t1, t2=t2, split=split, be=be, trail=trail, tk=tk, act=act, days=days)


if __name__ == "__main__":
    t0 = time.time(); rows = []
    def go(tag, c, **kw):
        m, _ = summarize(c, **kw); m["tag"] = tag; rows.append(m); a = m["all"]
        print(f"{tag:46s} n={a['n']:4d} win={a['win']:5.1f}% SL={a['sl']:5.1f}% netR={a['netR']:7.1f} exp={a['expR']:6.3f} PF={a['pf']:4.2f} DD={a['dd']:6.1f} | early {m['early']['expR']:6.3f}/{m['early']['dd']:5.1f} late {m['late']['expR']:6.3f}/{m['late']['dd']:5.1f}  [{time.time() - t0:.0f}s]", flush=True)
    go("BASELINE close-entry, swing stop", cfg())
    go("STRICT: next-bar-open entry", cfg(entry="open"))
    for st in ("swing+atr", "atr1.5", "atr2", "floor1atr", "level"):
        for en in ("close", "open"): go(f"stop={st} entry={en}", cfg(entry=en, stop=st))
    exits = {"fixed 2R/3R": dict(), "BE at 1R": dict(be=1.0), "BE at 1.5R": dict(be=1.5), "T1 1R half + BE": dict(t1=1.0, t2=2.0, be=1.0),
             "1R half, runner ATR trail 2x": dict(t1=1.0, t2=0, trail=1, tk=2.0, act=1.0), "2R half, runner ATR trail 2x": dict(t1=2.0, t2=0, trail=1, tk=2.0, act=1.0),
             "2R half, runner ATR trail 3x": dict(t1=2.0, t2=0, trail=1, tk=3.0, act=1.0), "all ATR trail 2x from 1R (no targets)": dict(t1=0, t2=0, trail=1, tk=2.0, act=1.0),
             "all ATR trail 3x from 1.5R": dict(t1=0, t2=0, trail=1, tk=3.0, act=1.5), "runner EMA21 close-exit after 1R": dict(t1=2.0, t2=0, trail=2, act=1.0),
             "all EMA21 exit after 1R": dict(t1=0, t2=0, trail=2, act=1.0), "all 5m Supertrend exit after 1R": dict(t1=0, t2=0, trail=3, act=1.0), "runner Supertrend exit after 1R": dict(t1=2.0, t2=0, trail=3, act=1.0),
             "BE 1R + 1 day max": dict(be=1.0, days=1), "BE 1R + 2 day max": dict(be=1.0, days=2)}
    for nm, kw in exits.items():
        for st in ("swing", "atr1.5"):
            go(f"exit[{nm}] stop={st} entry=open", cfg(entry="open", stop=st, **kw))
    json.dump(rows, open(OUT / "stage7_stops.json", "w"), default=str)
