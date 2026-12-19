"""Does it help when many strategies agree on one stock and side on the same day? 11 votes: S1, S2, S3, the 7 live setups, and any of the top 10 candlestick patterns.
For every level N: the trade starts when the Nth different strategy gives the same side that day (entry one 5-minute candle later). STRICT pricing as in strict_check.py. -> research/results/agree.json"""
import argparse, json, multiprocessing as mp, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import scanner_engine_time_filtered as e, live_setups as ls, candles as C, deep_dive as dd, strict_check as sc
G = dd.G; V = [*dd.STR, "candle"]; TOP = json.loads((Path(__file__).resolve().parent.parent / "docs/candles_top10.json").read_text()); EX = [("same day, 3 ATR stop, close 15:15", 0, 0., 1), ("3 days, stop 1 / trail 1.5 ATR", 5, 1.5, 3)]

def one(sym):
    f = dd.path(sym)
    if sym in dd.ls_idx or not f.exists(): return None
    d = pd.read_parquet(f)
    if len(d) < 75 * 60: return None
    p = e.prepare_symbol_df(d); p = pd.merge_asof(p, G["nifty"], on="datetime", direction="backward"); a = ls.arrays(p); tgt = e.get_symbol_tier_info(sym)[1]; key = {(str(x), int(m)): i for i, (x, m) in enumerate(zip(p["date"], a["min"]))}; R = []
    for s in (1, 2, 3):
        for t in e.extract_events_for_strategy(sym, p, 1, s)[0]: R.append((key.get((t["Date"], int(t["Entry_Time"][:2]) * 60 + int(t["Entry_Time"][3:5]))), s - 1, 1 if t["Side"] == "CE" else -1))
    for t in ls.symbol_trades(a, tgt=tgt): R.append((key.get((t["date"], t["t"])), V.index(t["setup"]), 1 if t["side"] == "CE" else -1))
    dc = pd.factorize(p["date"])[0].astype(np.int64); g = p.groupby("date").agg(h=("high", "max"), l=("low", "min"), c=("close", "last")); pc = g.c.shift(1); tr = pd.concat([g.h - g.l, (g.h - pc).abs(), (g.l - pc).abs()], axis=1).max(axis=1); D = tr.ewm(alpha=1 / 14, adjust=False).mean().shift(1).to_numpy(); lr = np.log(g.c / pc); tn = np.sign(g.c - g.c.ewm(span=20, adjust=False).mean()).shift(1).to_numpy()
    for tf in ("60m", "1d"):
        F, b, vr = C.find(d, tf); en = b["end"].to_numpy()
        for nm, i in F:
            r = next((x for x in TOP if x["name"] == nm and x["tf"] == tf), None); j = int(en[i]) + 1
            if r and j < len(d) and (r["need"] != "volume" or vr[i] >= 1.5) and (r["need"] != "trend" or tn[dc[j]] * r["side"] > 0): R.append((j, len(V) - 1, r["side"]))
    R = sorted(x for x in R if x[0]); seen, E = {}, []
    for j, v, s in R:
        z = seen.setdefault((dc[j], s), set())
        if v in z: continue
        z.add(v); opp = len(seen.get((dc[j], -s), ())); E.append((j, s, len(z), opp, sum(1 << q for q in z)))
    E = np.array(E, np.int64); J = E[:, 0]; ok = (J + 1 < len(d)) & (dc[J] >= 25); E, J = E[ok], J[ok]; ok = (dc[J + 1] == dc[J]) & (a["min"][J] <= 870); E, J = E[ok], J[ok]
    i, q, S, Je = J - 1, dc[J], E[:, 1], J + 1; P = a["open"][Je]; h20, h5 = (lr.rolling(20).std() * np.sqrt(252)).shift(1).to_numpy(), (np.sqrt((lr ** 2).rolling(5).mean()) * np.sqrt(252)).shift(1).to_numpy(); iv = 1.1 * np.clip(np.fmax(np.fmax(h20[q], h5[q]), a["iv"][i]), .16, 1.2); O = np.empty((len(J), 2, 2), np.float32); M = np.empty((len(J), 2), np.float32)
    for x, (_, tk, tz, ns) in enumerate(EX):
        for z, sd in enumerate((S, -S)):
            SL = P - sd * (3 * a["atr"][i] if ns == 1 else D[q]); px, xb, _w = dd.sim(a["open"], a["high"], a["low"], a["close"], a["atr"], a["st_dir"].astype(np.int64), a["ema15"], a["min"].astype(np.int64), dc, Je, sd, SL, D[q], tk, tz, ns); O[:, x, z] = sc.price(P, px, np.maximum(xb - Je, 1) * 5 / 375, iv, sd > 0, 25, 0., 2.0)
            if z == 0: M[:, x] = (px / P - 1) * 100 * sd
    ds = np.array([int(str(x).replace("-", "")) for x in g.index]); nm = p["n_move"].to_numpy(float)[i] * S
    return dict(d=ds[q].astype(np.int32), n=E[:, 2].astype(np.int8), opp=E[:, 3].astype(np.int8), s=S.astype(np.int8), m=a["min"][J].astype(np.int16), tr=(tn[q] * S).astype(np.float32), nm=nm.astype(np.float32), O=O, M=M)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", default="cache_5y"); ap.add_argument("--inst"); ap = ap.parse_args(); inst = json.loads(Path(ap.inst).read_text()) if ap.inst else e.load_dhan_instrument_map(e.WATCHLIST); G.update(inst=inst, cache=Path(ap.cache), ix={s: i for i, s in enumerate(inst)})
    n = e.prepare_symbol_df(pd.read_parquet(G["cache"] / "IDX_I_13_5m.parquet")); n["nifty_bull"] = (n["st_dir"].shift(1) == -1) & (n["close"].shift(1) > n["ema20"].shift(1)); n["nifty_bear"] = (n["st_dir"].shift(1) == 1) & (n["close"].shift(1) < n["ema20"].shift(1)); nd = n.groupby("date")["close"].last(); n["n_move"] = (n["close"] / n["date"].map(nd.shift(1)) - 1) * 100; G["nifty"] = n[["datetime", "nifty_bull", "nifty_bear", "n_move"]]
    with mp.Pool() as p: L = [x for x in p.imap_unordered(one, list(inst), chunksize=2) if x]
    T = {k: np.concatenate([x[k] for x in L]) for k in L[0]}; end = pd.Timestamp(str(T["d"].max())); kp = T["d"] > int((end - pd.Timedelta(days=1825)).strftime("%Y%m%d")); T = {k: v[kp] for k, v in T.items()}; D, di = np.unique(T["d"], return_inverse=True); nD = len(D); yr = np.array([4 - min(4, (end - pd.Timestamp(str(x))).days // 365) for x in D]); NEW = np.flatnonzero(yr >= 3); OLD = np.flatnonzero(yr < 3); rng = np.random.default_rng(2); out = []
    FL = {"any": np.ones(len(T["d"]), bool), "nobody against": T["opp"] == 0, "nifty + trend": (T["nm"] > .3) & (T["tr"] > 0)}
    for fn, f in FL.items():
        for k in range(1, len(V) + 1):
            m = f & (T["n"] == k); c = np.bincount(di[m], minlength=nD).astype(float)
            if m.sum() < 30: print(fn, k, "only", int(m.sum())); out.append(dict(f=fn, n=k, count=int(m.sum()))); continue
            for x, ex in enumerate(EX):
                v = T["O"][m][:, x]; a, r = np.bincount(di[m], v[:, 0], nD), np.bincount(di[m], v.mean(1), nD); A = np.arange(nD); q = lambda y, i: round(float(y[i].sum() / max(c[i].sum(), 1)), 2)
                def ci(y, i): B = i[rng.integers(0, len(i), (600, len(i)))]; return [round(float(np.percentile(y[B].sum(1) / np.maximum(c[B].sum(1), 1), h)), 2) for h in (2.5, 97.5)]
                row = dict(f=fn, n=k, pct=round(k / len(V) * 100), exit=ex[0], count=int(m.sum()), per_day=round(float(m.sum() / nD), 2), days=int((c > 0).sum()), med_time=int(np.median(T["m"][m])), win=round(float((v[:, 0] > 0).mean() * 100), 1), right=round(float((T["M"][m][:, x] > 0).mean() * 100), 1), stock=round(float(T["M"][m][:, x].mean()), 3), avg=q(a, A), ci=ci(a, A), rand=q(r, A), old=q(a, OLD), new=q(a, NEW), edge_new=q(a - r, NEW), edge_ci=ci(a - r, NEW)); out.append(row); print(*row.values())
    Path("research/results/agree.json").write_text(json.dumps(dict(data_to=str(end.date()), votes=V, rows=out), separators=(",", ":"))); print("DONE")

if __name__ == "__main__": main()
