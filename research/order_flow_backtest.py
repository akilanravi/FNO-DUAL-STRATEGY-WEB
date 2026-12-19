"""Does the order-flow score pick winners? Snapshots at 10:30, 12:00, 13:30 and 14:25 on every day of 5 years; stocks ranked per side like the page. STRICT pricing, entry 5 minutes after the snapshot. -> research/results/order_flow.json"""
import argparse, faulthandler, json, multiprocessing as mp, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import scanner_engine_time_filtered as e, deep_dive as dd, strict_check as sc, order_flow as of
G = dd.G; TIMES = (625, 715, 805, 860); EX = [("same day, 3 ATR stop", 0, 0., 1), ("3 days, trail", 5, 1.5, 3)]

def one(sym):
    f = dd.path(sym)
    if sym in dd.ls_idx or not f.exists(): return None
    faulthandler.dump_traceback_later(60, repeat=True); d = pd.read_parquet(f, use_threads=False)
    if len(d) < 75 * 60: return None
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")); bad = (v < 0) | (h < l) | ~np.isfinite(o + h + l + c + v)
    if bad.any(): print("BAD", sym, int(bad.sum()), "negative volume", int((v < 0).sum()), "high<low", int((h < l).sum()), "lowest volume", v.min(), str(d["datetime"][bad].iloc[0]), str(d["datetime"][bad].iloc[-1]), flush=True)
    v = np.maximum(v, 0); m = (d["datetime"].dt.hour * 60 + d["datetime"].dt.minute).to_numpy(np.int64); dates = d["datetime"].dt.date; dc = pd.factorize(dates)[0].astype(np.int64); st = np.r_[0, np.flatnonzero(dc[1:] != dc[:-1]) + 1]
    p = np.r_[np.nan, c[:-1]]; atr = pd.Series(np.fmax(h - l, np.fmax(abs(h - p), abs(l - p)))).ewm(alpha=1 / 14, adjust=False).mean().to_numpy(); iv5 = (pd.Series(np.log(c / p)).rolling(75).std() * np.sqrt(75 * 252)).fillna(.24).to_numpy(); g = d.groupby(dates).agg(h=("high", "max"), l=("low", "min"), c=("close", "last")); pc = g.c.shift(1); tr = pd.concat([g.h - g.l, (g.h - pc).abs(), (g.l - pc).abs()], axis=1).max(axis=1); D = tr.ewm(alpha=1 / 14, adjust=False).mean().shift(1).to_numpy(); lr = np.log(g.c / pc); h20, h5 = (lr.rolling(20).std() * np.sqrt(252)).shift(1).to_numpy(), (np.sqrt((lr ** 2).rolling(5).mean()) * np.sqrt(252)).shift(1).to_numpy(); tn = np.sign(g.c - g.c.ewm(span=20, adjust=False).mean()).shift(1).to_numpy()
    nf = pd.merge_asof(d[["datetime"]], G["nifty"], on="datetime", direction="backward")["n_move"].to_numpy(float); R, I = [], []; prof = np.zeros((of.BINS, 2)); ix = np.flatnonzero(np.isin(m, TIMES) & (dc >= 25))
    for i in ix:
        if i + 2 >= len(d) or dc[i + 2] != dc[i]: continue
        R.append(of.snap(o, h, l, c, v, st[dc[i]], i, c[st[dc[i]] - 1], prof)); I.append(i)
    if not I: return None
    R, i = np.array(R), np.array(I); q = dc[i]; S = np.where(R[:, 8] > 0, 1, -1).astype(np.int64); J = i + 2; E = o[J]; iv = 1.1 * np.clip(np.fmax(np.fmax(h20[q], h5[q]), iv5[i]), .16, 1.2); O, M = np.empty((len(i), 2, 2), np.float32), np.empty((len(i), 2), np.float32); z0 = np.zeros(len(d), np.int64)
    for x, (_, tk, tz, ns) in enumerate(EX):
        for z, sd in enumerate((S, -S)):
            SL = E - sd * (3 * atr[i] if ns == 1 else D[q]); px, xb, _w = dd.sim(o, h, l, c, atr, z0, atr, m, dc, J, sd, SL, D[q], tk, tz, ns); O[:, x, z] = sc.price(E, px, np.maximum(xb - J, 1) * 5 / 375, iv, sd > 0, 25, 0., 2.0)
            if z == 0: M[:, x] = (px / E - 1) * 100 * sd
    ds = np.array([int(str(x).replace("-", "")) for x in g.index])
    return pd.DataFrame(dict(d=ds[q], t=m[i], side=S, lean=R[:, 7].astype(int), stat=R[:, 11].astype(int), imp=R[:, 12], dist=R[:, 14], score=R[:, 15], nm=nf[i] * S, tr=tn[q] * S, same=O[:, 0, 0], same_r=O[:, 0].mean(1), ride=O[:, 1, 0], ride_r=O[:, 1].mean(1), ms=M[:, 0], mr=M[:, 1]))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", default="cache_5y"); ap.add_argument("--inst"); ap = ap.parse_args(); t0 = time.time(); inst = json.loads(Path(ap.inst).read_text()) if ap.inst else e.load_dhan_instrument_map(e.WATCHLIST); G.update(inst=inst, cache=Path(ap.cache)); n = pd.read_parquet(G["cache"] / "IDX_I_13_5m.parquet"); dd_ = n["datetime"].dt.date; nd = n.groupby(dd_)["close"].last(); n["n_move"] = (n["close"] / dd_.map(nd.shift(1)) - 1) * 100; G["nifty"] = n[["datetime", "n_move"]]
    with mp.Pool() as p:
        L_ = []
        for x in p.imap_unordered(one, list(inst), chunksize=2):
            if x is not None: L_.append(x)
            if len(L_) % 25 == 0: print(len(L_), "stocks", round(time.time() - t0), "s", flush=True)
    T = pd.concat(L_, ignore_index=True)
    end = pd.Timestamp(str(T.d.max())); T = T[T.d > int((end - pd.Timedelta(days=1825)).strftime("%Y%m%d"))].reset_index(drop=True); D, di = np.unique(T.d, return_inverse=True); nD = len(D); yr = np.array([4 - min(4, (end - pd.Timestamp(str(x))).days // 365) for x in D]); NEW, OLD = np.flatnonzero(yr >= 3), np.flatnonzero(yr < 3); rng = np.random.default_rng(4); BA = rng.integers(0, nD, (500, nD)); BN = NEW[rng.integers(0, len(NEW), (500, len(NEW)))]; T["rank"] = T.groupby(["d", "t", "side"])["score"].rank(ascending=False, method="first"); cf = (T.nm > .3) & (T.tr > 0); print(len(T), "snapshots", round(time.time() - t0), "s")
    sets = {"all snapshots": T.lean >= 0, "4 of 4 checks": T.lean == 4, "4/4 + untested zone": (T.lean == 4) & (T.stat == 1), "4/4 + zone held": (T.lean == 4) & (T.stat == 2), "4/4, no zone": (T.lean == 4) & (T.stat == 0), "4/4, at the zone (0.3%)": (T.lean == 4) & (T.stat > 0) & (T.dist <= .3), "score 60-74": T.score.between(60, 74.99), "score 75-84": T.score.between(75, 84.99), "score 85+": T.score >= 85, "top 20 per side": T["rank"] <= 20, "top 3 per side": T["rank"] <= 3}; sets.update({k + " + NIFTY + trend": s & cf for k, s in list(sets.items())}); sets.update({f"top 3 at {(t + 5) // 60}:{(t + 5) % 60:02d}": (T["rank"] <= 3) & (T.t == t) for t in TIMES}); out = []
    for k, s in sets.items():
        m = s.to_numpy(); c = np.bincount(di[m], minlength=nD).astype(float)
        if m.sum() < 100: continue
        for ex in ("same", "ride"):
            a, r = (np.bincount(di[m], T[x].to_numpy(float)[m], nD) for x in (ex, ex + "_r")); q = lambda y, i: round(float(y[i].sum() / max(c[i].sum(), 1)), 2); ci = lambda y, B: [round(float(np.percentile(y[B].sum(1) / np.maximum(c[B].sum(1), 1), h)), 2) for h in (2.5, 97.5)]; A = np.arange(nD); w = T[ex].to_numpy()[m]; mm = T["ms" if ex == "same" else "mr"].to_numpy()[m]
            out.append(dict(set=k, exit=ex, n=int(m.sum()), days=int((c > 0).sum()), win=round(float((w > 0).mean() * 100), 1), right=round(float((mm > 0).mean() * 100), 1), stock=round(float(mm.mean()), 3), avg=q(a, A), ci=ci(a, BA), rand=q(r, A), old=q(a, OLD), new=q(a, NEW), edge_old=q(a - r, OLD), edge_new=q(a - r, NEW), edge_ci=ci(a - r, BN)))
    X = pd.DataFrame(out); pd.set_option("display.width", 220, "display.max_rows", 200, "display.max_columns", 30); print(X.sort_values(["exit", "avg"], ascending=False).to_string(index=False)); Path("research/results").mkdir(parents=True, exist_ok=True); Path("research/results/order_flow.json").write_text(json.dumps(dict(data_to=str(end.date()), rows=out), separators=(",", ":"))); print("DONE", round(time.time() - t0), "s")

if __name__ == "__main__": main()
