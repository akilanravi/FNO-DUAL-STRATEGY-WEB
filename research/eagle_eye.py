"""Eagle eye: every trade of every strategy with its full context, then a search for loopholes.
Trades: S1, S2, S3, 7 live setups, plus STRONG (first moment 8 of 11 votes agree). Same-day result = the strategy's own exit, page option model. Ride = entry 5 minutes later, hold up to 3 sessions, STRICT pricing.
Every rule found on the oldest 3 years is checked on the latest 2. Output: research/results/eagle.json; the 2-year trade file is force-pushed to the branch eagle-data."""
import argparse, json, math, multiprocessing as mp, os, subprocess, sys, tempfile, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import scanner_engine_time_filtered as e, live_setups as ls, deep_dive as dd, strict_check as sc, candles as C
from cpr_swing_scanner import SECTOR_OF
G = dd.G; NM = [*dd.STR, "STRONG"]; TOP = json.loads((Path(__file__).resolve().parent.parent / "docs/candles_top10.json").read_text())
COL = "strat j x side exit why".split()

def one(sym):
    f = dd.path(sym)
    if sym in dd.ls_idx or not f.exists(): return None
    d = pd.read_parquet(f)
    if len(d) < 75 * 60: return None
    p = e.prepare_symbol_df(d); p = pd.merge_asof(p, G["nifty"], on="datetime", direction="backward").merge(G["br"], on="datetime", how="left"); a = ls.arrays(p); lot = int(G["inst"][sym].get("lotSize", 1)); tgt = e.get_symbol_tier_info(sym)[1]; key = {(str(x), int(m)): i for i, (x, m) in enumerate(zip(p["date"], a["min"]))}; R, votes = [], []; hm = lambda z: int(z[:2]) * 60 + int(z[3:5])
    for s in (1, 2, 3):
        for t in e.extract_events_for_strategy(sym, p, lot, s)[0]:
            j, x = key.get((t["Date"], hm(t["Entry_Time"]))), key.get((t["Date"], hm(t["Exit_Time"])))
            if j and x is not None: R.append((s - 1, j, x, 1 if t["Side"] == "CE" else -1, t["Spot_Exit"], t["Exit_Reason"]))
    for t in ls.symbol_trades(a, tgt=tgt):
        j, x = key.get((t["date"], t["t"])), key.get((t["date"], t["exit_t"] - 5))
        if j and x is not None: R.append((NM.index(t["setup"]), j, x, 1 if t["side"] == "CE" else -1, t["exit"], t["why"]))
    dc = pd.factorize(p["date"])[0].astype(np.int64); g = p.groupby("date").agg(o=("open", "first"), h=("high", "max"), l=("low", "min"), c=("close", "last"), n=("close", "size"), v=("volume", "sum")); pc = g.c.shift(1); tr = pd.concat([g.h - g.l, (g.h - pc).abs(), (g.l - pc).abs()], axis=1).max(axis=1); D = tr.ewm(alpha=1 / 14, adjust=False).mean().shift(1).to_numpy(); lr = np.log(g.c / pc); tn = np.sign(g.c - g.c.ewm(span=20, adjust=False).mean()).shift(1).to_numpy()
    votes = [(r[1], r[0], r[3]) for r in R]
    for tf in ("60m", "1d"):
        F, b, vr = C.find(d, tf); en = b["end"].to_numpy()
        for nm, i in F:
            r = next((x for x in TOP if x["name"] == nm and x["tf"] == tf), None); j = int(en[i]) + 1
            if r and j < len(d) and (r["need"] != "volume" or vr[i] >= 1.5) and (r["need"] != "trend" or tn[dc[j]] * r["side"] > 0): votes.append((j, 99, r["side"]))
    seen, hist = {}, {}; endd = np.r_[np.flatnonzero(dc[1:] != dc[:-1]), len(dc) - 1]
    for j, v, s in sorted(votes):
        z = seen.setdefault((dc[j], s), {}); z.setdefault(v, j)
        if len(z) == 8 and z[v] == j and (dc[j], s) not in hist and a["min"][j] <= 870: hist[(dc[j], s)] = j; x = int(endd[dc[j]]); R.append((len(NM) - 1, j, x, s, a["close"][x], "TIME"))
    J = np.array([r[1] for r in R]); ok = (J + 1 < len(d)) & (dc[J] >= 25); R = [r for r, o in zip(R, ok) if o]; J = J[ok]; K, X, S = (np.array([r[q] for r in R], np.int64) for q in (0, 2, 3)); XP = np.array([r[4] for r in R], float); q, i = dc[J], J - 1
    ag = [sum(1 for v, jj in seen.get((dq, s), {}).items() if jj <= j) for j, dq, s in zip(J, q, S)]; op = [sum(1 for v, jj in seen.get((dq, -s), {}).items() if jj <= j) for j, dq, s in zip(J, q, S)]
    O = a["open"][J]; hold = np.maximum(X - J, 1) * 5; same = dd.opt(O, XP, hold / 375, a["iv"][i], S > 0); up, dn, tb = dd.reach(a["high"], a["low"], a["min"].astype(np.int64), dc, a["open"], J, S)
    h20, h5 = (lr.rolling(20).std() * np.sqrt(252)).shift(1).to_numpy(), (np.sqrt((lr ** 2).rolling(5).mean()) * np.sqrt(252)).shift(1).to_numpy(); iv = 1.1 * np.clip(np.fmax(np.fmax(h20[q], h5[q]), a["iv"][i]), .16, 1.2); Je = np.minimum(J + 1, len(d) - 1); inday = dc[Je] == q; E = a["open"][Je]; SL = E - S * D[q]
    z3 = dd.sim(a["open"], a["high"], a["low"], a["close"], a["atr"], a["st_dir"].astype(np.int64), a["ema15"], a["min"].astype(np.int64), dc, Je, S, SL, D[q], 5, 1.5, 3); ride = sc.price(E, z3[0], np.maximum(z3[1] - Je, 1) * 5 / 375, iv, S > 0, 25, 0., 2.0); ride[~inday] = np.nan; rm = (z3[0] / E - 1) * 100 * S; rm[~inday] = np.nan
    cost1 = sc_px(O, iv) * lot; gp = (g.o / pc - 1).to_numpy() * 100; worst = np.where(z3[2] == 1, (z3[0] - SL) * S / E * 100, 0.)
    fr = pd.DataFrame(dict(strat=K, date=np.array([str(x) for x in g.index])[q], symbol=sym, side=np.where(S > 0, "CE", "PE"), m=a["min"][J], xm=a["min"][X], entry=O.round(2), exit=XP.round(2), why=[str(r[5]) for r in R], stock=((XP / O - 1) * 100 * S).round(3), opt=same.round(2), best=up.round(2), worst=dn.round(2), best_min=tb, ride=ride.round(2), ride_stock=rm.round(2), agree=ag, against=op, nifty=(p["n_move"].to_numpy(float)[i] * S).round(2), trend=tn[q] * S, breadth=((p["breadth"].to_numpy(float)[i] - 50) * S).round(0), gap=(gp[q] * S).round(2), vol_x=a["vr"][i].round(2), atr=(D[q] / O * 100).round(2), slip=((E / O - 1) * 100 * S).round(3), lot_cost=cost1.round(0), gapstop=worst.round(3)))
    aud = dict(sym=sym, bars_bad=int((g.n.iloc[:-1] < 70).sum()), days=len(g), jumps=[(str(g.index[k]), round(float(gp[k]), 1)) for k in np.flatnonzero(np.abs(gp) >= 15)], zero=int((d["volume"] == 0).sum()), badbar=int(((d.high < d[["open", "close"]].max(axis=1)) | (d.low > d[["open", "close"]].min(axis=1))).sum()), dup=int(d["datetime"].duplicated().sum()), lot=lot, lot_cost=float(cost1[-1]) if len(cost1) else None)
    return fr, aud
def sc_px(s, iv): t = 25 / 365; v = iv * np.sqrt(t); from scipy.special import ndtr; d1 = .07 * t / v + v / 2; return s * (ndtr(d1) - math.exp(-.07 * t) * ndtr(d1 - v))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", default="cache_5y"); ap.add_argument("--inst"); ap.add_argument("--ctx", default="research/results/context.json"); ap.add_argument("--no-push", action="store_true"); ap = ap.parse_args(); t0 = time.time(); rng = np.random.default_rng(9)
    inst = json.loads(Path(ap.inst).read_text()) if ap.inst else e.load_dhan_instrument_map(e.WATCHLIST); G.update(inst=inst, cache=Path(ap.cache), ix={s: i for i, s in enumerate(inst)}); ctx = json.loads(Path(ap.ctx).read_text())
    n = e.prepare_symbol_df(pd.read_parquet(G["cache"] / "IDX_I_13_5m.parquet")); n["nifty_bull"] = (n["st_dir"].shift(1) == -1) & (n["close"].shift(1) > n["ema20"].shift(1)); n["nifty_bear"] = (n["st_dir"].shift(1) == 1) & (n["close"].shift(1) < n["ema20"].shift(1)); ng = n.groupby("date").agg(o=("open", "first"), h=("high", "max"), l=("low", "min"), c=("close", "last"), iv=("iv", "median")); n["n_move"] = (n["close"] / n["date"].map(ng.c.shift(1)) - 1) * 100; G["nifty"] = n[["datetime", "nifty_bull", "nifty_bear", "n_move"]]
    with mp.Pool() as p: br = pd.concat([x for x in p.imap_unordered(dd.breadth, list(inst)) if x is not None]).groupby("datetime")[["up", "n"]].sum(); G["br"] = (br.up / br.n * 100).rename("breadth").reset_index()
    with mp.Pool() as p: L = [x for x in p.imap_unordered(one, list(inst), chunksize=2) if x]
    T = pd.concat([x[0] for x in L], ignore_index=True); aud = [x[1] for x in L]; T["strategy"] = np.array(NM)[T.strat]; end = pd.Timestamp(T.date.max()); T = T[T.date > str((end - pd.Timedelta(days=1825)).date())]; T["yr"] = (4 - ((end - pd.to_datetime(T.date)).dt.days // 365).clip(upper=4)).astype(int); T["new"] = T.yr >= 3; dt = pd.to_datetime(T.date); print(len(T), "trades", round(time.time() - t0), "s", flush=True)
    # ---- context
    T["sector"] = T.symbol.map(SECTOR_OF).fillna("Other"); T["weekday"] = dt.dt.day_name().str[:3]; days = sorted(T.date.unique()); S_ = {k: pd.Series(v).sort_index() for k, v in ctx["daily"].items()}; prior = lambda s, d, strict=True: s[s.index < d]
    cal = pd.DataFrame(index=days); ng.index = [str(x) for x in ng.index]; cal["nifty_chg"] = ((ng.c / ng.c.shift(1) - 1) * 100).reindex(days); cal["nifty_gap"] = ((ng.o / ng.c.shift(1) - 1) * 100).reindex(days); cal["nifty_range"] = ((ng.h - ng.l) / ng.c.shift(1) * 100).reindex(days); cal["nifty_prev_range"] = ((ng.h - ng.l) / ng.c.shift(1) * 100).shift(1).reindex(days)
    def last(s, f=lambda x: x): s2 = f(s).dropna(); ix = np.searchsorted(s2.index.to_numpy(), np.array(days), side="left") - 1; return np.where(ix >= 0, s2.to_numpy()[np.maximum(ix, 0)], np.nan)
    pch = lambda x: (x / x.shift(1) - 1) * 100; cal["vix"] = last(S_["vix"]); cal["vix_chg"] = last(S_["vix"], pch)
    for k in ("spx", "crude", "usdinr"): cal[k] = last(S_[k], pch)                    # last close BEFORE the Indian session (US closes 02:30 IST)
    d_ = pd.to_datetime(pd.Series(days)); nexp = []
    for x in d_:
        for add in (0, 1):
            m = (x + pd.offsets.MonthEnd(0) if add == 0 else x + pd.offsets.MonthEnd(1)); wd = 1 if m >= pd.Timestamp("2025-09-01") else 3; ex = m - pd.Timedelta(days=(m.weekday() - wd) % 7)      # last Tuesday since Sep 2025, last Thursday before
            if ex >= x: nexp.append((ex - x).days); break
        else: nexp.append(30)
    cal["dte"] = nexp; T = T.merge(cal, left_on="date", right_index=True, how="left"); rd = {(s, d): 0 for s, v in ctx["results"].items() for d, _ in v}; dix = {d: i for i, d in enumerate(days)}
    nxt = {};
    for (s, d) in rd:
        i = int(np.searchsorted(days, d, side="right"))
        if i < len(days): nxt[(s, days[i])] = 1
    k2 = list(zip(T.symbol, T.date)); T["result"] = ["result day" if x in rd else "day after result" if x in nxt else "normal" for x in k2]
    sg = np.where(T.side == "CE", 1, -1); B = {}
    cut = lambda s, b, l: pd.cut(s, b, labels=l).astype(str)
    T["f_time"] = cut(T.m, [0, 584, 614, 659, 719, 779, 839, 999], ["09:15-09:44", "09:45-10:14", "10:15-10:59", "11:00-11:59", "12:00-12:59", "13:00-13:59", "14:00+"]); T["f_vix"] = cut(T.vix, [0, 12, 14, 17, 21, 99], ["under 12", "12-14", "14-17", "17-21", "over 21"]); T["f_vixchg"] = cut(T.vix_chg, [-99, -4, 4, 99], ["VIX fell 4%+", "VIX steady", "VIX rose 4%+"]); T["f_spx"] = cut(T.spx * sg, [-99, -.7, .7, 99], ["US against", "US flat", "US with trade"]); T["f_crude"] = cut(T.crude.abs(), [-1, 2.5, 99], ["crude calm", "crude moved 2.5%+"]); T["f_gap"] = cut(T.gap, [-99, -1, -.3, .3, 1, 99], ["gap 1%+ against", "gap against", "no gap", "gap with", "gap 1%+ with"]); T["f_expiry"] = cut(T.dte, [-1, 0, 3, 7, 99], ["expiry day", "1-3 days before", "4-7 days before", "earlier"])
    T["f_nifty"] = cut(T.nifty, [-99, -.3, .3, .8, 99], ["NIFTY against", "NIFTY flat", "NIFTY with 0.3%+", "NIFTY with 0.8%+"]); T["f_trend"] = np.where(T.trend > 0, "daily trend with", "daily trend against"); T["f_breadth"] = cut(T.breadth, [-99, -10, 10, 25, 99], ["market against", "market mixed", "market with", "market strongly with"]); T["f_agree"] = cut(T.agree, [0, 1, 3, 5, 7, 99], ["1 vote", "2-3 votes", "4-5 votes", "6-7 votes", "8+ votes"]); T["f_atr"] = cut(T.atr, [0, 1.8, 2.5, 3.5, 99], ["calm stock", "normal stock", "fast stock", "very fast stock"]); T["f_vol"] = cut(T.vol_x.fillna(1), [-1, 1, 2, 4, 1e9], ["volume under 1x", "volume 1-2x", "volume 2-4x", "volume 4x+"]); T["f_nprev"] = cut(T.nifty_prev_range, [0, .7, 1.2, 99], ["quiet day before", "normal day before", "wild day before"]); T["f_month"] = dt.dt.strftime("%b").to_numpy()
    F = {"weekday": "weekday", "time": "f_time", "month": "f_month", "India VIX": "f_vix", "VIX change": "f_vixchg", "US market overnight": "f_spx", "crude": "f_crude", "stock gap": "f_gap", "company result": "result", "expiry": "f_expiry", "NIFTY now": "f_nifty", "daily trend": "f_trend", "market breadth": "f_breadth", "votes": "f_agree", "stock speed": "f_atr", "volume": "f_vol", "day before": "f_nprev", "sector": "sector", "side": "side"}
    di = T.date.map(dix).to_numpy(); nD = len(days); newd = np.array([T.yr.to_numpy()[0]] * 0); yo = np.array([4 - min(4, (end - pd.Timestamp(d)).days // 365) for d in days]); OLD, NEW = np.flatnonzero(yo < 3), np.flatnonzero(yo >= 3); BN = NEW[rng.integers(0, len(NEW), (400, len(NEW)))]; BO = OLD[rng.integers(0, len(OLD), (400, len(OLD)))]
    def cmpr(m, base, v):
        ok = np.isfinite(v); a, c = np.bincount(di[m & ok], v[m & ok], nD), np.bincount(di[m & ok], minlength=nD); a0, c0 = np.bincount(di[base & ok], v[base & ok], nD), np.bincount(di[base & ok], minlength=nD); f = lambda i: a[i].sum() / max(c[i].sum(), 1); f0 = lambda i: a0[i].sum() / max(c0[i].sum(), 1); df = lambda B_: a[B_].sum(1) / np.maximum(c[B_].sum(1), 1) - a0[B_].sum(1) / np.maximum(c0[B_].sum(1), 1); r = lambda x: [round(float(np.percentile(x, q)), 2) for q in (2.5, 97.5)]
        return dict(n_new=int(c[NEW].sum()), days_new=int((c[NEW] > 0).sum()), old=round(float(f(OLD)), 2), new=round(float(f(NEW)), 2), lvl=r(a[BN].sum(1) / np.maximum(c[BN].sum(1), 1)), d_old=round(float(f(OLD) - f0(OLD)), 2), d_new=round(float(f(NEW) - f0(NEW)), 2), ci_old=r(df(BO)), ci_new=r(df(BN)))
    out = {"data_to": str(end.date()), "days_new": len(NEW), "factors": [], "audit": {}}; st = T.strat.to_numpy()
    for lab, v in (("same day", T.opt.to_numpy(float)), ("ride 3 days", T.ride.to_numpy(float))):
        for nm in ["ALL", *NM]:
            base = st < len(NM) - 1 if nm == "ALL" else st == NM.index(nm)
            for fn, col in F.items():
                x = T[col].to_numpy()
                for lv in pd.unique(x[base]):
                    m = base & (x == lv)
                    if lv == "nan" or m.sum() < 200 or (m & T.new.to_numpy()).sum() < 80: continue
                    r = cmpr(m, base, v); r.update(outcome=lab, strategy=nm, factor=fn, level=str(lv), holds=bool(r["ci_old"][0] > 0 and r["ci_new"][0] > 0), bad=bool(r["ci_old"][1] < 0 and r["ci_new"][1] < 0)); out["factors"].append(r)
    X = pd.DataFrame(out["factors"]); pd.set_option("display.width", 230, "display.max_rows", 400, "display.max_columns", 30); c_ = "outcome strategy factor level n_new days_new old new lvl d_old d_new ci_new".split()
    print(len(X), "checks; better in both periods:", int(X.holds.sum()), "worse in both:", int(X.bad.sum()), "(luck about", round(len(X) * .025 ** 2 * 1, 1), "each)"); print("\nALL strategies, every factor\n", X[X.strategy == "ALL"].sort_values(["outcome", "factor", "new"])[c_ + ["holds", "bad"]].to_string(index=False)); print("\nPer strategy, confirmed GOOD\n", X[X.holds & (X.strategy != "ALL")].sort_values("new", ascending=False)[c_].head(60).to_string(index=False)); print("\nconfirmed BAD\n", X[X.bad & (X.strategy != "ALL")].sort_values("new")[c_].head(40).to_string(index=False))
    # ---- does a stock keep suiting a strategy?
    per = []
    for lab, col in (("same day", "opt"), ("ride 3 days", "ride")):
        for nm in NM[:-1]:
            z = T[T.strategy == nm]; a = z[~z.new].groupby("symbol")[col].agg(["mean", "count"]); c = z[z.new].groupby("symbol")[col].agg(["mean", "count"]); k = a.join(c, lsuffix="_o", rsuffix="_n").dropna(); k = k[(k.count_o >= 30) & (k.count_n >= 15)]
            if len(k) < 30: continue
            q = k["mean_o"].rank(pct=True); rc = k["mean_o"].corr(k["mean_n"], method="spearman"); w = lambda s: round(float((s["mean_n"] * s["count_n"]).sum() / s["count_n"].sum()), 2); per.append(dict(outcome=lab, strategy=nm, stocks=len(k), rank_corr=round(float(rc), 2), best20_old=w(k[q > .8]), worst20_old=w(k[q <= .2]), all=w(k)))
    out["persistence"] = per; print("\nDo the best stocks of the first 3 years stay the best? (result in the last 2 years)\n", pd.DataFrame(per).to_string(index=False)); z = T[T.strat < len(NM) - 1]; sp = []
    for a, c in ((0, 1), (1, 2), (2, 3), (3, 4)):
        A = z[z.yr == a].groupby(["strategy", "symbol"]).ride.agg(["mean", "count"]); Cc = z[z.yr == c].groupby(["strategy", "symbol"]).ride.agg(["mean", "count"]); k = A.join(Cc, lsuffix="_a", rsuffix="_c").dropna(); k = k[(k.count_a >= 15) & (k.count_c >= 15)]; q = k.mean_a.rank(pct=True); sp.append(dict(year=a + 1, next=c + 1, pairs=len(k), corr=round(float(k.mean_a.corr(k.mean_c, method="spearman")), 2), best10=round(float(k[q > .9].mean_c.mean()), 2), all=round(float(k.mean_c.mean()), 2)))
    out["pairs"] = sp; print("\nstock x strategy pairs, year to next year (ride)\n", pd.DataFrame(sp).to_string(index=False))
    # ---- loophole audit
    N2 = T[T.new & (T.strat < len(NM) - 1)]; A = out["audit"]; A["trades"] = len(N2)
    for nm in NM:
        z = T[T.new & (T.strategy == nm)]; o = z.opt.sort_values(ascending=False).to_numpy(); r = z.ride.dropna().sort_values(ascending=False).to_numpy()
        if len(r) > 100: A.setdefault("concentration", {})[nm] = dict(n=len(z), avg=round(float(o.mean()), 2), without_top1=round(float(o[max(1, len(o) // 100):].mean()), 2), median=round(float(np.median(o)), 2), ride=round(float(r.mean()), 2), ride_without_top1=round(float(r[max(1, len(r) // 100):].mean()), 2), ride_median=round(float(np.median(r)), 2), slip=round(float(z.slip.mean()), 3), gapstop=round(float(z.gapstop[z.gapstop < 0].mean()), 2) if (z.gapstop < 0).any() else 0, gapstop_share=round(float((z.gapstop < -.05).mean() * 100), 1))
    z = N2.groupby(["date", "m", "side"]).agg(n=("opt", "size"), opt=("opt", "mean"), ride=("ride", "mean")).reset_index(); z["b"] = pd.cut(z.n, [0, 3, 10, 25, 60, 9999], labels=["1-3", "4-10", "11-25", "26-60", "60+"]).astype(str); w = z.groupby("b").apply(lambda g: pd.Series(dict(moments=len(g), trades=int(g.n.sum()), opt=round(float((g.opt * g.n).sum() / g.n.sum()), 2), ride=round(float((g.ride * g.n).sum() / g.n.sum()), 2)))); A["crowd"] = w.to_dict("index"); ds = N2.groupby("date").agg(ce=("side", lambda s: (s == "CE").mean()), n=("opt", "size"), opt=("opt", "mean"), best=("opt", "max")); A["one_sided_days"] = round(float(((ds.ce > .7) | (ds.ce < .3)).mean() * 100), 1)
    lc = pd.Series({x["sym"]: x["lot_cost"] for x in aud if x["lot_cost"]}); A["lot_cost"] = dict(median=round(float(lc.median())), over20k=int((lc > 20000).sum()), over30k=int((lc > 30000).sum()), stocks=len(lc), cheapest=lc.sort_values().round().head(15).to_dict(), dearest=lc.sort_values(ascending=False).round().head(10).to_dict()); A["data"] = dict(short_days=int(sum(x["bars_bad"] for x in aud)), all_days=int(sum(x["days"] for x in aud)), bad_bars=int(sum(x["badbar"] for x in aud)), dups=int(sum(x["dup"] for x in aud)), jumps=sorted([(x["sym"], *j) for x in aud for j in x["jumps"]], key=lambda j: j[1])[-60:], worst_short=sorted([(x["sym"], x["bars_bad"]) for x in aud], key=lambda j: -j[1])[:8])
    vx = cal.vix.to_numpy(); ni = ng.iv.reindex(days).to_numpy() * 100; nr = ((np.log(ng.c / ng.c.shift(1)).rolling(20).std() * np.sqrt(252) * 100)).shift(1).reindex(days).to_numpy(); A["iv_check"] = dict(vix=round(float(np.nanmedian(vx[NEW])), 1), model_intraday=round(float(np.nanmedian(ni[NEW])), 1), hv20=round(float(np.nanmedian(nr[NEW])), 1), ratio=round(float(np.nanmedian(vx[NEW] / ni[NEW])), 2), ratio_hv=round(float(np.nanmedian(vx[NEW] / nr[NEW])), 2)); rr = N2.groupby(["date", "symbol", "side"]).size(); A["repeat"] = dict(stock_days=len(rr), trades=int(rr.sum()), over5=int((rr >= 5).sum()))
    print("\nAUDIT\n", json.dumps(A, indent=1)); bd = cal.iloc[NEW].copy(); dd_ = N2.groupby("date").agg(opt=("opt", "mean"), ride=("ride", "mean"), n=("opt", "size"), ce=("side", lambda s: round((s == "CE").mean() * 100))); bd = bd.join(dd_); bd["spx_next"] = bd.spx; big = bd.reindex(bd.nifty_chg.abs().sort_values(ascending=False).index).head(25); print("\nBIGGEST NIFTY DAYS\n", big.round(2).to_string()); out["big_days"] = json.loads(big.round(2).reset_index().to_json(orient="records"))
    cl = lambda x: x.item() if hasattr(x, "item") else str(x); Path("research/results").mkdir(parents=True, exist_ok=True); Path("research/results/eagle.json").write_text(json.dumps(out, separators=(",", ":"), default=cl)); Path("eagle_out").mkdir(exist_ok=True); keep = "date weekday symbol sector strategy side m xm entry exit why stock opt best worst best_min ride ride_stock agree against nifty trend breadth gap vol_x atr vix spx dte result nifty_chg".split(); T[T.new][keep].sort_values(["date", "m", "symbol"]).to_parquet("eagle_out/trades_2y.parquet", index=False); cal.iloc[NEW].round(3).to_csv("eagle_out/days.csv"); print("DONE", round(time.time() - t0), "s")
    if not ap.no_push:
        git = lambda *a, **k: subprocess.run(["git", *a], check=True, capture_output=True, text=True, **k).stdout.strip()
        with tempfile.TemporaryDirectory() as d: env = {**os.environ, "GIT_INDEX_FILE": f"{d}/i", **{f"GIT_{w}_{k}": v for w in ("AUTHOR", "COMMITTER") for k, v in (("NAME", "github-actions[bot]"), ("EMAIL", "41898282+github-actions[bot]@users.noreply.github.com"))}}; git("--work-tree=eagle_out", "add", "-A", "-f", ".", env=env); c = git("commit-tree", git("write-tree", env=env), "-m", "2-year trade file", env=env); git("push", "-f", "origin", f"{c}:refs/heads/eagle-data")

if __name__ == "__main__": main()
