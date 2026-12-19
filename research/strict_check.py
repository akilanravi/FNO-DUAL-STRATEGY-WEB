"""Hard test of the two things that looked good: (1) riding the trend 3-5 days, (2) candlestick patterns.
STRICT pricing: entry 5 minutes late, IV = 1.1 x the highest of (20-day, 5-day, today's intraday) volatility, 2% bid/ask, charges. 15-day ATM, 25-day ATM and 25-day ITM options.
PLACEBO = same stock and time with CE and PE averaged (random side). Old = first 3 years (choice), new = last 2 (check). -> research/results/strict.json"""
import argparse, json, multiprocessing as mp, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from scipy.special import ndtr
import scanner_engine_time_filtered as e, live_setups as ls, candles as C, deep_dive as dd
G = dd.G; CN = [(n, t) for t in ("60m", "1d") for n in C.P]; SRC = [*dd.STR, *[f"{n}|{t}" for n, t in CN]]
EX = [("2R same day", 4, 2., 1, 0), ("hold same day", 0, 0., 1, 0), ("3 days, stop 1 / trail 1.5 ATR", 5, 1.5, 3, 1.), ("5 days, stop 1.5 / trail 2 ATR", 5, 2., 5, 1.5)]; OP = [("ATM 15d", 15, 0.), ("ATM 25d", 25, 0.), ("ITM 25d", 25, 3.)]

def price(E, X, sess, iv, ce, dte, itm, spread):
    w = np.where(ce, 1., -1.); K = E * (1 - w * itm / 100)
    def bs(s, d): t = np.maximum(d / 365, 1 / 8760); v = iv * np.sqrt(t); d1 = (np.log(s / K) + .07 * t) / v + v / 2; return np.maximum(w * (s * ndtr(w * d1) - K * np.exp(-.07 * t) * ndtr(w * (d1 - v))), .05)
    x = bs(X, np.maximum(dte - sess * 365 / 252, .1)) * (1 - spread / 200) / (bs(E, np.full_like(E, dte)) * (1 + spread / 200)); sell = 20000 * x; t = 20000 + sell
    return (x - 1) * 100 - (40 + sell * .001 + t * .0003513 + .6 + (40 + t * .0003513) * .18) / 200

def one(sym):
    f = dd.path(sym)
    if sym in dd.ls_idx or not f.exists(): return None
    d = pd.read_parquet(f)
    if len(d) < 75 * 60: return None
    p = e.prepare_symbol_df(d); p = pd.merge_asof(p, G["nifty"], on="datetime", direction="backward"); a = ls.arrays(p); tgt = e.get_symbol_tier_info(sym)[1]; lot = int(G["inst"][sym].get("lotSize", 1)); key = {(str(x), int(m)): i for i, (x, m) in enumerate(zip(p["date"], a["min"]))}; R = []
    for s in (1, 2, 3):
        for t in e.extract_events_for_strategy(sym, p, lot, s)[0]:
            j = key.get((t["Date"], int(t["Entry_Time"][:2]) * 60 + int(t["Entry_Time"][3:5])));
            if j: R.append((s - 1, j, 1 if t["Side"] == "CE" else -1, np.nan, np.nan, 0))
    for t in ls.symbol_trades(a, tgt=tgt):
        j = key.get((t["date"], t["t"]))
        if j: R.append((SRC.index(t["setup"]), j, 1 if t["side"] == "CE" else -1, np.nan, np.nan, 0))
    for tf in ("60m", "1d"):
        F, b, vr = C.find(d, tf); rg = (b["h"] - b["l"]).rolling(10).mean().shift(1).to_numpy(); bl, bh, en = b["l"].to_numpy(), b["h"].to_numpy(), b["end"].to_numpy()
        for nm, i in F:
            j = int(en[i]) + 1; q = max(0, i - C.P[nm][1] + 1)
            if j < len(d) and a["min"][j] <= 870: R.append((SRC.index(f"{nm}|{tf}"), j, C.P[nm][0], bl[q:i + 1].min() - .1 * rg[i], bh[q:i + 1].max() + .1 * rg[i], vr[i] >= 1.5))
    R = np.array(R, float); dc = pd.factorize(p["date"])[0].astype(np.int64); g = p.groupby("date").agg(h=("high", "max"), l=("low", "min"), c=("close", "last")); pc = g.c.shift(1); tr = pd.concat([g.h - g.l, (g.h - pc).abs(), (g.l - pc).abs()], axis=1).max(axis=1); D = tr.ewm(alpha=1 / 14, adjust=False).mean().shift(1).to_numpy(); lr = np.log(g.c / pc)
    h20, h5 = (lr.rolling(20).std() * np.sqrt(252)).shift(1).to_numpy(), (np.sqrt((lr ** 2).rolling(5).mean()) * np.sqrt(252)).shift(1).to_numpy(); trend = np.sign(g.c - g.c.ewm(span=20, adjust=False).mean()).shift(1).to_numpy(); J = R[:, 1].astype(np.int64); ok = (J + 1 < len(d)); ok &= dc[np.minimum(J + 1, len(d) - 1)] == dc[J]; ok &= dc[J] >= 25; R, J = R[ok], J[ok]
    i, q, S = J - 1, dc[J], R[:, 2].astype(np.int64); Je = J + 1; E = a["open"][Je]; dh, dl = p.groupby("date")["high"].cummax().to_numpy()[i], p.groupby("date")["low"].cummin().to_numpy()[i]; used = np.where(dc[i] == q, (dh - dl) / D[q], 0); nm = p["n_move"].to_numpy(float)[i] * S
    iv = 1.1 * np.clip(np.fmax(np.fmax(h20[q], h5[q]), a["iv"][i]), .16, 1.2); O, M = np.empty((len(J), len(EX), len(OP), 2), np.float32), np.empty((len(J), len(EX)), np.float32)
    for x, (_, tk, tz, ns, st) in enumerate(EX):
        for z, sd in enumerate((S, -S)):
            if st: SL = E - sd * st * D[q]
            else:
                lo, hi = np.where(np.isnan(R[:, 3]), E - 3 * a["atr"][i], R[:, 3]), np.where(np.isnan(R[:, 4]), E + 3 * a["atr"][i], R[:, 4]); r = np.clip((E - np.where(sd > 0, lo, hi)) * sd / E * 100, .35, 4.); SL = E * (1 - sd * r / 100)
            px, xb, _w = dd.sim(a["open"], a["high"], a["low"], a["close"], a["atr"], a["st_dir"].astype(np.int64), a["ema15"], a["min"].astype(np.int64), dc, Je, sd, SL, D[q], tk, tz, ns)
            for k, (_, dte, itm) in enumerate(OP): O[:, x, k, z] = price(E, px, np.maximum(xb - Je, 1) * 5 / 375, iv, sd > 0, dte, itm, 2.0)
            if z == 0: M[:, x] = (px / E - 1) * 100 * sd
    ds = np.array([int(str(x).replace("-", "")) for x in g.index]); return dict(s=R[:, 0].astype(np.int16), side=S.astype(np.int8), vol=R[:, 5].astype(bool), d=ds[q].astype(np.int32), m=a["min"][J].astype(np.int16), sym=np.full(len(J), G["ix"][sym], np.int16), used=used.astype(np.float32), nm=nm.astype(np.float32), tr=(trend[q] * S).astype(np.float32), atr=(D[q] / E * 100).astype(np.float32), O=O, M=M)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", default="cache_5y"); ap.add_argument("--inst"); ap = ap.parse_args(); t0 = time.time(); inst = json.loads(Path(ap.inst).read_text()) if ap.inst else e.load_dhan_instrument_map(e.WATCHLIST); G.update(inst=inst, cache=Path(ap.cache), ix={s: i for i, s in enumerate(inst)}); names = list(inst)
    n = e.prepare_symbol_df(pd.read_parquet(G["cache"] / "IDX_I_13_5m.parquet")); n["nifty_bull"] = (n["st_dir"].shift(1) == -1) & (n["close"].shift(1) > n["ema20"].shift(1)); n["nifty_bear"] = (n["st_dir"].shift(1) == 1) & (n["close"].shift(1) < n["ema20"].shift(1)); nd = n.groupby("date")["close"].last(); n["n_move"] = (n["close"] / n["date"].map(nd.shift(1)) - 1) * 100; G["nifty"] = n[["datetime", "nifty_bull", "nifty_bear", "n_move"]]
    with mp.Pool() as p: L = [x for x in p.imap_unordered(one, names, chunksize=2) if x]
    T = {k: np.concatenate([x[k] for x in L]) for k in L[0]}; del L; end = pd.Timestamp(str(T["d"].max())); kp = T["d"] > int((end - pd.Timedelta(days=1825)).strftime("%Y%m%d")); T = {k: v[kp] for k, v in T.items()}; D, di = np.unique(T["d"], return_inverse=True); nD = len(D); yr = np.array([4 - min(4, (end - pd.Timestamp(str(x))).days // 365) for x in D]); OLD, NEW = np.flatnonzero(yr < 3), np.flatnonzero(yr >= 3); rng = np.random.default_rng(3); BB = rng.integers(0, len(NEW), (600, len(NEW))); BA = rng.integers(0, nD, (600, nD)); print(len(T["s"]), "entries", round(time.time() - t0), "s", flush=True)
    FL = {"all": np.ones(len(T["s"]), bool), "trend": T["tr"] > 0, "nifty with it": T["nm"] > .3, "big day": T["used"] >= .8, "nifty + trend": (T["nm"] > .3) & (T["tr"] > 0), "volume": T["vol"]}; rows = []
    for s, nm in enumerate(SRC):
        b = T["s"] == s
        for fn, f in FL.items():
            if (fn == "volume") != ("|" in nm and fn == "volume") or (fn in ("big day", "nifty with it", "nifty + trend") and "|" in nm): continue
            m = b & f
            if m.sum() < 200: continue
            z = di[m]; c = np.bincount(z, minlength=nD).astype(float)
            if c[OLD].sum() < 100 or c[NEW].sum() < 60: continue
            for x, ex in enumerate(EX):
                if "|" not in nm and x < 2: continue
                for k, op in enumerate(OP):
                    v = T["O"][m][:, x, k]; a = np.bincount(z, v[:, 0], nD); r = np.bincount(z, v.mean(1), nD); q = lambda y, i: float(y[i].sum() / max(c[i].sum(), 1)); bs = lambda y, B, ix: y[ix][B].sum(1) / np.maximum(c[ix][B].sum(1), 1); al = np.arange(nD); pc = lambda y: [round(float(np.percentile(y, h)), 2) for h in (2.5, 97.5)]
                    rows.append(dict(src=nm, f=fn, exit=ex[0], opt=op[0], n=int(m.sum()), per_day=round(m.sum() / nD, 1), days=int((c > 0).sum()), win=round(float((v[:, 0] > 0).mean() * 100), 1), right=round(float((T["M"][m][:, x] > 0).mean() * 100), 1), stock=round(float(T["M"][m][:, x].mean()), 3), avg=round(q(a, al), 2), ci=pc(bs(a, BA, al)), rand=round(q(r, al), 2), old=round(q(a, OLD), 2), new=round(q(a, NEW), 2), new_ci=pc(bs(a, BB, NEW)), edge_old=round(q(a - r, OLD), 2), edge_new=round(q(a - r, NEW), 2), edge_ci=pc(bs(a - r, BB, NEW)), years=[round(q(a, np.flatnonzero(yr == y)), 1) if c[yr == y].sum() >= 15 else None for y in range(5)]))
    X = pd.DataFrame(rows); X["both"] = X[["old", "new"]].min(axis=1); pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_rows", 500, "display.max_colwidth", 60); E_, K_ = X[~X.src.str.contains("|", regex=False)], X[X.src.str.contains("|", regex=False)]; cols = [c for c in X if c != "both"]
    print(len(X), "versions; old>0 and new>0:", int(((X.old > 0) & (X.new > 0)).sum()), "; edge old>0 & new edge 95% >0:", int(((X.edge_old > 0) & (X.edge_ci.str[0] > 0)).sum()), "(luck about", round(.025 * (X.edge_old > 0).sum()), ")")
    print("\nSTRATEGIES carried for days, strict, best option per row\n", E_.sort_values("avg", ascending=False).drop_duplicates(["src", "f", "exit"]).sort_values("both", ascending=False)[cols].head(40).to_string(index=False)); print("\nplain (no filter)\n", E_[(E_.f == "all")].sort_values(["src", "exit", "opt"])[cols].to_string(index=False)); print("\nCANDLES strict\n", K_.sort_values("both", ascending=False).drop_duplicates(["src", "f", "exit"])[cols].head(70).to_string(index=False))
    js = lambda r: json.loads(r.to_json(orient="records")); Path("research/results").mkdir(parents=True, exist_ok=True); Path("research/results/strict.json").write_text(json.dumps(dict(data_to=str(end.date()), rows=js(X.drop(columns="both"))), separators=(",", ":"))); print("DONE", round(time.time() - t0), "s")

if __name__ == "__main__": main()
