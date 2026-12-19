"""5-year test of 38 candlestick patterns (candles.py) on 4 timeframes, 2 volume versions and 3 exits. -> docs/candles_bt.json, research/results/candles.json
Side and exit are chosen on the OLDEST 3 years, then checked on the LATEST 2. PLACEBO = the same stock and moment with a random side, so it shows what luck and the option model give.
Exits: 2R = stop at the pattern, target 2x the risk, out at 15:15 | hold = same stop, out at 15:15 | carry = stop at the pattern, trail 2 daily ATR, up to 5 days (option from close-to-close volatility)."""
import argparse, json, multiprocessing as mp, sys, time
from datetime import datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import scanner_engine_time_filtered as e, candles as C, deep_dive as dd
NAMES, TFS, EXITS = list(C.P), list(C.TF), ("2R", "hold", "carry"); G = dd.G

def one(sym):
    f = dd.path(sym)
    if sym in dd.ls_idx or not f.exists(): return None
    d = pd.read_parquet(f)
    if len(d) < 75 * 60: return None
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close")); mn = (d["datetime"].dt.hour * 60 + d["datetime"].dt.minute).to_numpy().astype(np.int64); dates = d["datetime"].dt.date; dc = pd.factorize(dates)[0].astype(np.int64)
    pc = np.r_[np.nan, c[:-1]]; atr = pd.Series(np.fmax(h - l, np.fmax(abs(h - pc), abs(l - pc)))).ewm(alpha=1 / 14, adjust=False).mean().to_numpy(); iv5 = (pd.Series(np.log(c / pc)).rolling(75).std() * np.sqrt(75 * 252)).fillna(.24).clip(.14, .75).to_numpy()
    g = d.groupby(dates).agg(h=("high", "max"), l=("low", "min"), c=("close", "last")); p = g.c.shift(1); tr = pd.concat([g.h - g.l, (g.h - p).abs(), (g.l - p).abs()], axis=1).max(axis=1); D = tr.ewm(alpha=1 / 14, adjust=False).mean().shift(1).to_numpy(); hv = (np.log(g.c / p).rolling(20).std() * np.sqrt(252)).shift(1).clip(.14, .9).to_numpy()
    ds = np.array([int(str(x).replace("-", "")) for x in g.index]); O = []; z = np.zeros(len(o))
    for t, tf in enumerate(TFS):
        F, b, vr = C.find(d, tf); rg = (b["h"] - b["l"]).rolling(10).mean().shift(1).to_numpy(); bl, bh, en = b["l"].to_numpy(), b["h"].to_numpy(), b["end"].to_numpy()
        for nm, i in F:
            j = int(en[i]) + 1
            if j >= len(o) or dc[j] < 25 or (tf != "1d" and tf != "60m" and dc[j] != dc[j - 1]): continue
            if mn[j] > 870 or (mn[j] < 570 and tf == "5m"): continue                                            # no new entry after 14:30
            k = C.P[nm][1]; a = max(0, i - k + 1); O.append((NAMES.index(nm), t, j, vr[i] >= 1.5, bl[a:i + 1].min() - .1 * rg[i], bh[a:i + 1].max() + .1 * rg[i]))
    if not O: return None
    R = np.array(O, float); R = R[np.isfinite(R).all(1)]; N, T, J = (R[:, q].astype(np.int64) for q in range(3)); E, q = o[J], dc[J]; V = np.empty((len(J), 2, 3), np.float32); W = np.empty((len(J), 2, 3), np.float32); SLH = np.zeros((len(J), 2, 3), np.int8)
    for sd, s in enumerate((1, -1)):
        S = np.full(len(J), s, np.int64); cap = np.where(T == 3, 4.0, 1.5); risk = np.clip((E - np.where(s > 0, R[:, 4], R[:, 5])) * s / E * 100, .35, cap); SL = E * (1 - s * risk / 100)
        for x, (tk, tz, ns) in enumerate(((4, 2., 1), (0, 0., 1), (5, 2., 5))):
            px, xb, w = dd.sim(o, h, l, c, atr, np.zeros(len(o), np.int64), z, mn, dc, J, S, SL, D[q], tk, tz, ns); V[:, sd, x] = dd.opt(E, px, np.maximum(xb - J, 1) * 5 / 375, iv5[J - 1] if ns == 1 else hv[q], s > 0); W[:, sd, x] = (px / E - 1) * 100 * s; SLH[:, sd, x] = w == 1
    return dict(n=N.astype(np.int8), t=T.astype(np.int8), v=R[:, 3].astype(bool), d=ds[q].astype(np.int32), V=V, W=W, S=SLH)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", default="cache_5y"); ap.add_argument("--inst"); ap = ap.parse_args(); t0 = time.time(); rng = np.random.default_rng(5)
    inst = json.loads(Path(ap.inst).read_text()) if ap.inst else e.load_dhan_instrument_map(e.WATCHLIST); G.update(inst=inst, cache=Path(ap.cache))
    with mp.Pool() as p: L = [x for x in p.imap_unordered(one, list(inst), chunksize=2) if x]
    T = {k: np.concatenate([x[k] for x in L]) for k in L[0]}; print(len(T["n"]), "patterns from", len(L), "stocks", round(time.time() - t0), "s", flush=True); end = pd.Timestamp(str(T["d"].max())); keep = T["d"] > int((end - pd.Timedelta(days=1825)).strftime("%Y%m%d")); T = {k: v[keep] for k, v in T.items()}
    D, di = np.unique(T["d"], return_inverse=True); nd = len(D); yr = np.array([4 - min(4, (end - pd.Timestamp(str(x))).days // 365) for x in D]); OLD, NEW = np.flatnonzero(yr < 3), np.flatnonzero(yr >= 3); R = []; B = rng.integers(0, len(NEW), (800, len(NEW)))
    for n, nm in enumerate(NAMES):
        for t, tf in enumerate(TFS):
            for vol in (0, 1):
                m = (T["n"] == n) & (T["t"] == t) & (T["v"] | (vol == 0)); k = int(m.sum())
                if k < 150: continue
                z = di[m]; cnt = np.bincount(z, minlength=nd).astype(float)
                if cnt[OLD].sum() < 80 or cnt[NEW].sum() < 50: continue
                for x, ex in enumerate(EXITS):
                    sm = [np.bincount(z, T["V"][m][:, s, x], nd) for s in (0, 1)]; ao = [a[OLD].sum() / cnt[OLD].sum() for a in sm]; s = int(ao[1] > ao[0]); a = sm[s]; pl = (sm[0] + sm[1]) / 2      # random side = the average of CE and PE
                    f = lambda v, i: float(v[i].sum() / max(cnt[i].sum(), 1)); bt = lambda v: (v[NEW][B].sum(1) / np.maximum(cnt[NEW][B].sum(1), 1)); lvl, edge = bt(a), bt(a - pl); w = T["W"][m][:, s, x]; vv = T["V"][m][:, s, x]
                    R.append(dict(name=nm, tf=tf, vol=vol, exit=ex, side=1 - 2 * s, book=(1 - 2 * s) == C.P[nm][0], n=k, per_day=round(k / nd, 1), days=int((cnt > 0).sum()), win=round(float((vv > 0).mean() * 100), 1), right=round(float((w > 0).mean() * 100), 1), sl=round(float(T["S"][m][:, s, x].mean() * 100), 1), stock=round(float(w.mean()), 3), opt=round(f(a, slice(None)), 2),
                                  placebo=round(f(pl, slice(None)), 2), old=round(f(a, OLD), 2), new=round(f(a, NEW), 2), new_ci=[round(float(np.percentile(lvl, q)), 2) for q in (2.5, 97.5)], edge_old=round(f(a - pl, OLD), 2), edge_new=round(f(a - pl, NEW), 2), edge_ci=[round(float(np.percentile(edge, q)), 2) for q in (2.5, 97.5)], p=round(float((edge <= 0).mean()), 4), years=[round(f(a, np.flatnonzero(yr == y)), 2) if cnt[yr == y].sum() >= 20 else None for y in range(5)]))
    X = pd.DataFrame(R); print(len(X), "versions tested"); pd.set_option("display.width", 250, "display.max_rows", 400, "display.max_columns", 40)
    q = X[X.edge_old > 0]; print("edge over random side stays positive in the new years: %d of %d (luck = about half); with 95%% confidence: %d (luck = about %.0f)" % ((q.edge_new > 0).sum(), len(q), (q.edge_ci.str[0] > 0).sum(), .025 * len(q))); print("profit after costs in old AND new years: %d; new-year 95%% range above zero: %d" % (((X.old > 0) & (X.new > 0)).sum(), (X.new_ci.str[0] > 0).sum()))
    print("\nby timeframe and exit\n", X.groupby(["tf", "exit"])[["opt", "placebo", "stock", "right"]].mean().round(3).to_string())
    X["score"] = X[["edge_old", "edge_new"]].min(axis=1) * np.where(X.exit == "carry", 1, 1) ; X["both"] = X[["old", "new"]].min(axis=1); cols = "name tf vol exit side book n per_day days win right sl stock opt placebo old new new_ci edge_old edge_new edge_ci years".split()
    print("\nBook direction, best version per pattern on 5 years\n", X.sort_values("opt", ascending=False).groupby("name").head(1)[cols].to_string(index=False)); print("\nTOP by the weaker of the two periods\n", X.sort_values("both", ascending=False).head(40)[cols].to_string(index=False)); print("\nsame-day exits only\n", X[X.exit != "carry"].sort_values("both", ascending=False).head(25)[cols].to_string(index=False))
    Path("research/results").mkdir(parents=True, exist_ok=True); js = lambda r: json.loads(pd.DataFrame(r).to_json(orient="records")); Path("research/results/candles.json").write_text(json.dumps(dict(data_to=str(end.date()), rows=js(X.drop(columns=["score", "both"]))), separators=(",", ":"))); print("DONE", round(time.time() - t0), "s")

if __name__ == "__main__": main()
