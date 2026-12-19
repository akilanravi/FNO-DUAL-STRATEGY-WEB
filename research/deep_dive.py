"""Deep dive over 5 years for S1, S2, S3 and the live setups (same option model as the page: 15 DTE, market-time decay, 1% bid/ask, charges).
 A day-wise result per strategy            B how far price went for / against each trade until 15:15 (winners and losers)
 C which strategies win on the same day    D which indicators were different BEFORE losing trades (single filters + one model with all indicators)
 E stops and trend-riding exits (25 versions, intraday and carried for days), each with a PLACEBO: the same entry with a random side
Everything is chosen on the oldest 3 years and checked on the latest 2. -> research/results/deep_dive.json, docs/day_report.json
python research/deep_dive.py --cache cache_5y [--inst file.json]"""
import argparse, json, multiprocessing as mp, sys, time
from datetime import datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from numba import njit
from scipy.special import ndtr
import scanner_engine_time_filtered as e, backtest_multi_year as b, live_setups as ls
STR = ["S1", "S2", "S3", *ls.SETUPS]; G = {}
# exits: (name, stop unit, stop size, trail kind, trail size, sessions). units: 0 = S2 stop, 1 = x 5-min ATR, 2 = x daily ATR. trail: 0 none, 1 ATR behind best price after 1R, 2 Supertrend flip, 3 close across EMA 15 after 1R, 4 target in R, 5 daily ATR behind best price
EX = [(f"{sn}, {tn}", su, sz, tk, tz, 1) for sn, su, sz in (("S2 stop", 0, 0), ("3 ATR stop", 1, 3), ("6 ATR stop", 1, 6)) for tn, tk, tz in (("hold to 15:15", 0, 0), ("trail 3 ATR", 1, 3), ("trail 6 ATR", 1, 6), ("exit on Supertrend flip", 2, 0), ("exit on EMA 15", 3, 0), ("target 3R", 4, 3))]
EX += [(f"{z} daily ATR stop, trail {t} daily ATR, {n} days", 2, z, 5, t, n) for z, t, n in ((.5, 1., 3), (1., 1.5, 3), (1., 2., 5), (1.5, 2., 5), (1., 2., 10), (1.5, 3., 10))]


def opt(entry, exit, sess, iv, ce, dte=15.0):
    """net % on premium, vectorised copy of calc_atm_option_leg (ATM strike, Rs 20,000)"""
    entry, exit, sess, iv = (np.asarray(x, float) for x in (entry, exit, sess, iv)); w = np.where(ce, 1., -1.)
    def bs(s, d): t = np.maximum(d / 365, 1 / 8760); v = np.maximum(iv, .12) * np.sqrt(t); d1 = (np.log(s / entry) + .07 * t) / v + v / 2; return np.maximum(w * (s * ndtr(w * d1) - entry * np.exp(-.07 * t) * ndtr(w * (d1 - v))), .05)
    x = bs(exit, np.maximum(dte - sess * 365 / 252, .1)) * .995 / (bs(entry, np.full_like(entry, dte)) * 1.005); sell = 20000 * x
    turn = 20000 + sell; ch = 40 + sell * .001 + turn * .0003503 + turn * 1e-6 + .6 + (40 + turn * .0003513) * .18
    return (x - 1) * 100 - ch / 200


@njit(cache=False)
def sim(o, h, l, c, atr, st, e15, mn, day, J, S, SL, D, tk, tz, ns):
    """one exit version for all entries -> exit price, exit bar, stopped"""
    m = len(J); px = np.empty(m); xb = np.empty(m, np.int64); why = np.zeros(m, np.int8); n = len(o)
    for q in range(m):
        j, s, sl = J[q], S[q], SL[q]; en = o[j]; r = max((en - sl) * s, 1e-9); best = en; first = sl; done = False; k = j
        while k < n and day[k] - day[j] < ns:
            if day[k] - day[j] == ns - 1 and mn[k] >= 915: px[q] = o[k]; xb[q] = k; done = True; break
            lo = l[k] if s > 0 else h[k]; hi = h[k] if s > 0 else l[k]
            if (lo - sl) * s <= 0:
                px[q] = o[k] if k > j and (o[k] - sl) * s < 0 else sl; xb[q] = k; why[q] = 1 if sl == first else 2; done = True; break
            if tk == 4 and (hi - en) * s >= tz * r: px[q] = en + s * tz * r; xb[q] = k; why[q] = 3; done = True; break
            if (hi - best) * s > 0: best = hi
            if tk == 1 and (best - en) * s >= r:
                t = best - s * tz * atr[k]
                if (t - sl) * s > 0: sl = t
            elif tk == 5:
                t = best - s * tz * D[q]
                if (t - sl) * s > 0: sl = t
            elif (tk == 2 and st[k] == s) or (tk == 3 and (best - en) * s >= r and (c[k] - e15[k]) * s < 0):
                if k + 1 < n and day[k + 1] == day[k]: px[q] = o[k + 1]; xb[q] = k + 1
                else: px[q] = c[k]; xb[q] = k
                why[q] = 2; done = True; break
            k += 1
        if not done: k = min(k, n) - 1; px[q] = c[k]; xb[q] = k
    return px, xb, why


@njit(cache=False)
def reach(h, l, mn, day, o, J, S):
    """best and worst % until 15:15 of the entry day, and minutes to the best price"""
    m = len(J); up = np.zeros(m); dn = np.zeros(m); tb = np.zeros(m)
    for q in range(m):
        j, s, k = J[q], S[q], J[q]
        while k < len(h) and day[k] == day[j] and mn[k] < 915:
            f = ((h[k] if s > 0 else l[k]) / o[j] - 1) * s * 100; a = ((l[k] if s > 0 else h[k]) / o[j] - 1) * s * 100
            if f > up[q]: up[q] = f; tb[q] = (k - j + 1) * 5
            if a < dn[q]: dn[q] = a
            k += 1
    return up, dn, tb


def path(sym): i = G["inst"][sym]; return G["cache"] / f"{i['exchangeSegment']}_{i['securityId']}_5m.parquet"
def breadth(sym):
    f = path(sym)
    if not f.exists() or sym in ls_idx: return None
    d = pd.read_parquet(f); dt = d["datetime"].dt.date; v = ((d.high + d.low + d.close) / 3 * d.volume).groupby(dt).cumsum() / d.volume.groupby(dt).cumsum().replace(0, np.nan)
    return pd.DataFrame({"datetime": d["datetime"], "up": (d["close"] > v).astype(np.int16), "n": np.int16(1)})
ls_idx = ("NIFTY", "BANKNIFTY", "FINNIFTY")

FEATS = ("rsi_side adx di_side chop vol_x vwap_dist ema_gap st_age htf_trend nifty_move nifty_trend breadth stock_move rel_strength gap_side day_range_used daily_trend prev_day_side daily_atr cpr_width prev_vol minute iv candle_body").split()
def one(sym):
    f = path(sym)
    if sym in ls_idx or not f.exists(): return None
    d = pd.read_parquet(f)
    if len(d) < 75 * 60: return None
    p = e.prepare_symbol_df(d); p = pd.merge_asof(p, G["nifty"], on="datetime", direction="backward").merge(G["br"], on="datetime", how="left"); a = ls.arrays(p); info = G["inst"][sym]; tgt = e.get_symbol_tier_info(sym)[1]
    key = {(str(x), int(m)): i for i, (x, m) in enumerate(zip(p["date"], a["min"]))}; R = []
    for s in (1, 2, 3):
        for t in e.extract_events_for_strategy(sym, p, int(info.get("lotSize", 1)), s)[0]:
            hm = lambda z: int(z[:2]) * 60 + int(z[3:5]); j, x = key.get((t["Date"], hm(t["Entry_Time"]))), key.get((t["Date"], hm(t["Exit_Time"])))
            if j and x is not None: R.append((s - 1, j, x, 1 if t["Side"] == "CE" else -1, t["Spot_Exit"], t["Exit_Reason"] == "STOP LOSS"))
    for t in ls.symbol_trades(a, tgt=tgt):
        j, x = key.get((t["date"], t["t"])), key.get((t["date"], t["exit_t"] - 5))
        if j and x is not None: R.append((STR.index(t["setup"]), j, x, 1 if t["side"] == "CE" else -1, t["exit"], t["why"] == "SL"))
    if not R: return None
    R = np.array(R, float); R = R[np.argsort(R[:, 1], kind="stable")]; K, J, X, S = (R[:, i].astype(np.int64) for i in range(4)); dc = pd.factorize(p["date"])[0].astype(np.int64)
    g = p.groupby("date").agg(o=("open", "first"), h=("high", "max"), l=("low", "min"), c=("close", "last")); pc = g.c.shift(1); tr = pd.concat([g.h - g.l, (g.h - pc).abs(), (g.l - pc).abs()], axis=1).max(axis=1); D = tr.ewm(alpha=1 / 14, adjust=False).mean().shift(1).to_numpy()
    hv = (np.log(g.c / pc).rolling(20).std() * np.sqrt(252)).shift(1).clip(.14, .9).to_numpy(); tr20 = np.sign(g.c - g.c.ewm(span=20, adjust=False).mean()).shift(1).to_numpy(); pdm = (g.c / pc - 1).shift(1).to_numpy() * 100; PC, OP = pc.to_numpy(), g.o.to_numpy()
    ok = (dc[J] >= 25) & (J >= 1); K, J, X, S, R = K[ok], J[ok], X[ok], S[ok], R[ok]; i, q, sg = J - 1, dc[J], S.astype(float); A, C, O = a["atr"][i], a["close"][i], a["open"][J]
    v = lambda n: p[n].to_numpy(float)[i]; dh = p.groupby("date")["high"].cummax().to_numpy()[i]; dl = p.groupby("date")["low"].cummin().to_numpy()[i]; same = dc[i] == dc[J]
    F = np.column_stack([(a["rsi"][i] - 50) * sg, a["adx"][i], (v("di_plus") - v("di_minus")) * sg, v("chop"), np.minimum(a["vr"][i], 10), (C - a["vwap"][i]) * sg / A, (a["ema9"][i] - a["ema15"][i]) * sg / A, np.minimum(v("bars_since_flip"), 100), -v("conf_st_dir") * sg, v("n_move") * sg, -v("n_st") * sg,
        (v("breadth") - 50) * sg, (C / PC[q] - 1) * 100 * sg, ((C / PC[q] - 1) * 100 - v("n_move")) * sg, (OP[q] / PC[q] - 1) * 100 * sg, np.where(same, (dh - dl) / D[q], 0), tr20[q] * sg, pdm[q] * sg, D[q] / PC[q] * 100, (v("cpr_top") - v("cpr_bot")) / C * 100, v("qf_prev_vol_ratio"), a["min"][J], a["iv"][i], (C - a["open"][i]) * sg / A]).astype(np.float32)
    iv, ce = a["iv"][i], S > 0; base = opt(O, R[:, 4], np.maximum(X - J, 1) * 5 / 375, iv, ce); up, dn, tb = reach(a["high"], a["low"], a["min"], dc, a["open"], J, S)
    rs = np.random.default_rng(abs(hash(sym)) % 2**32 if False else sum(map(ord, sym))).choice(np.array([-1, 1]), len(J)); E = np.empty((len(J), len(EX), 2), np.float32); stp = np.empty((len(J), len(EX)), np.int8)
    for n, (_, su, sz, tk, tz, ns) in enumerate(EX):
        for z, s in enumerate((S, rs)):
            if su == 0: SL = np.array([ls.s2_stop(a, ii, int(ss), oo) for ii, ss, oo in zip(i, s, O)]) if n == 0 else G_sl[z]
            else: SL = O - s * sz * (A if su == 1 else D[q])
            if su == 0 and n == 0: G_sl[z] = SL
            px, xb, w = sim(a["open"], a["high"], a["low"], a["close"], a["atr"], a["st_dir"], a["ema15"], a["min"], dc, J, s.astype(np.int64), SL, D[q], tk, float(tz), ns)
            vol = iv if ns == 1 else hv[q]                                              # carried trades: close-to-close volatility, so overnight gaps are paid for in the premium
            E[:, n, z] = opt(O, px, np.maximum(xb - J, 1) * 5 / 375, vol, s > 0)
            if z == 0: stp[:, n] = w
    ds = np.array([int(str(x).replace("-", "")) for x in g.index])[q]
    return dict(k=K.astype(np.int8), d=ds.astype(np.int32), s=S.astype(np.int8), base=base.astype(np.float32), sl=R[:, 5].astype(np.int8), up=up.astype(np.float32), dn=dn.astype(np.float32), tb=tb.astype(np.float32), hold=((X - J) * 5).astype(np.float32), mv=((R[:, 4] / O - 1) * 100 * sg).astype(np.float32), F=F, E=E, stp=stp, sym=np.full(len(J), G["ix"][sym], np.int16))
G_sl = {}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", default="cache_5y"); ap.add_argument("--inst"); ap = ap.parse_args(); t0 = time.time(); rng = np.random.default_rng(11)
    inst = json.loads(Path(ap.inst).read_text()) if ap.inst else e.load_dhan_instrument_map(e.WATCHLIST); G.update(inst=inst, cache=Path(ap.cache), ix={s: i for i, s in enumerate(inst)})
    n = e.prepare_symbol_df(pd.read_parquet(G["cache"] / "IDX_I_13_5m.parquet")); n["nifty_bull"] = (n["st_dir"].shift(1) == -1) & (n["close"].shift(1) > n["ema20"].shift(1)); n["nifty_bear"] = (n["st_dir"].shift(1) == 1) & (n["close"].shift(1) < n["ema20"].shift(1))
    nd = n.groupby("date")["close"].last(); n["n_move"] = (n["close"] / n["date"].map(nd.shift(1)) - 1) * 100; n["n_st"] = n["st_dir"]; G["nifty"] = n[["datetime", "nifty_bull", "nifty_bear", "n_move", "n_st"]]
    with mp.Pool() as p: br = pd.concat([x for x in p.imap_unordered(breadth, list(inst)) if x is not None]).groupby("datetime")[["up", "n"]].sum(); G["br"] = (br.up / br.n * 100).rename("breadth").reset_index(); print("breadth", time.time() - t0, flush=True)
    with mp.Pool() as p: L = [x for x in p.imap_unordered(one, list(inst), chunksize=2) if x is not None]
    T = {k: np.concatenate([x[k] for x in L]) for k in L[0]}; del L; print(len(T["k"]), "trades", time.time() - t0, flush=True)
    end = pd.Timestamp(str(T["d"].max())); keep = T["d"] > int((end - pd.Timedelta(days=1825)).strftime("%Y%m%d")); T = {k: v[keep] for k, v in T.items()}; D, di = np.unique(T["d"], return_inverse=True); nd_ = len(D)
    yr = np.array([4 - min(4, (end - pd.Timestamp(str(d))).days // 365) for d in D]); tyr = yr[di]; OLD, NEW = np.flatnonzero(yr < 3), np.flatnonzero(yr >= 3); old = tyr < 3
    def day(v, m): return np.bincount(di[m], v[m], nd_), np.bincount(di[m], minlength=nd_).astype(float)
    def ci(f, ix, B=400): r = [f(ix[rng.integers(0, len(ix), len(ix))]) for _ in range(B)]; return [round(float(np.nanpercentile(r, z)), 2) for z in (2.5, 97.5)]
    def cmp_(v1, m1, v0, m0, ix): a, na = day(v1, m1); c, nc = day(v0, m0); f = lambda z: a[z].sum() / max(na[z].sum(), 1) - c[z].sum() / max(nc[z].sum(), 1); return round(float(f(ix)), 2), ci(f, ix)
    def lev(v, m, ix): a, na = day(v, m); f = lambda z: a[z].sum() / max(na[z].sum(), 1); return round(float(f(ix)), 2), ci(f, ix)
    out = {"data_to": str(end.date()), "days": nd_, "strategies": {}}; names = {"S1": "Strategy 1", "S2": "Strategy 2", "S3": "Strategy 3", **{k: v[0] for k, v in ls.SETUPS.items()}}; B = T["base"]; dm = {}
    for k, nm in enumerate(STR):
        m = T["k"] == k
        if m.sum() < 300: continue
        a, c = day(B, m); avg = np.where(c > 0, a / np.maximum(c, 1), np.nan); dm[nm] = avg; w, u, dn, tb = B[m] > 0, T["up"][m], T["dn"][m], T["tb"][m]; q = lambda x: [round(float(np.percentile(x, z)), 2) for z in (25, 50, 75)]
        r = dict(name=names[nm], n=int(m.sum()), avg=round(float(B[m].mean()), 2), win=round(float(w.mean() * 100), 1), sl=round(float(T["sl"][m].mean() * 100), 1), days=int((c > 0).sum()), green_days=round(float(np.nanmean(avg[c > 0] > 0) * 100), 1),
                 won=dict(up=q(u[w]), dn=q(dn[w]), mins=q(tb[w]), got=q(T["mv"][m][w]), opt=round(float(B[m][w].mean()), 2)), lost=dict(up=q(u[~w]), dn=q(dn[~w]), mins=q(tb[~w]), got=q(T["mv"][m][~w]), opt=round(float(B[m][~w].mean()), 2)),
                 stopped_then_right=round(float((u[T["sl"][m] == 1] >= 1).mean() * 100), 1), lost_up_half=round(float((u[~w] >= .5).mean() * 100), 1))
        # E exits
        rows = []
        for n_, x in enumerate(EX):
            v, pl = T["E"][:, n_, 0], T["E"][:, n_, 1]; y = [round(float(v[m & (tyr == g)].mean()), 2) if (m & (tyr == g)).sum() > 30 else None for g in range(5)]; w_ = v[m] > 0
            rows.append(dict(exit=x[0], opt=round(float(v[m].mean()), 2), placebo=round(float(pl[m].mean()), 2), win=round(float(w_.mean() * 100), 1), avg_win=round(float(v[m][w_].mean()), 1), avg_loss=round(float(v[m][~w_].mean()), 1), stop=round(float((T["stp"][m, n_] == 1).mean() * 100), 1), old=cmp_(v, m, B, m, OLD), new=cmp_(v, m, B, m, NEW), edge_new=cmp_(v, m, pl, m, NEW), level_new=lev(v, m, NEW), years=y))
        for grp, f in (("intraday", lambda z: "days" not in z["exit"]), ("carry", lambda z: "days" in z["exit"])):
            z = [x for x in rows if f(x)]; best = max(z, key=lambda x: x["old"][0]); r["best_" + grp] = dict(best, confirmed=bool(best["old"][1][0] > 0 and best["new"][1][0] > 0), profit=bool(best["level_new"][1][0] > 0))
        r["exits"] = rows; out["strategies"][nm] = r
        print(f"\n== {nm} n={r['n']} avg={r['avg']} win={r['win']} sl={r['sl']} green days={r['green_days']}%\n  won  up {r['won']['up']} dn {r['won']['dn']} mins {r['won']['mins']} kept {r['won']['got']}\n  lost up {r['lost']['up']} dn {r['lost']['dn']} mins {r['lost']['mins']} | stopped, later +1%: {r['stopped_then_right']}% | lost but was +0.5%: {r['lost_up_half']}%")
        for x in rows: print("   %-50s opt %+.2f placebo %+.2f win %4.1f avgW %+5.1f avgL %+5.1f stop %4.1f | vs now old %s new %s | vs placebo new %s | %s" % (x["exit"], x["opt"], x["placebo"], x["win"], x["avg_win"], x["avg_loss"], x["stop"], x["old"], x["new"], x["edge_new"], x["years"]))
    # C same day
    M = pd.DataFrame(dm); cor = M.corr().round(2); out["same_day_corr"] = cor.to_dict(); g = M > 0; out["green_together"] = {a: {c: round(float(g[c][(M[a] <= 0) & M[c].notna()].mean() * 100), 1) for c in M if c != a} for a in M}      # when a loses, how often does c win?
    print("\nSame-day correlation\n", cor.to_string(), "\nWhen row loses, column wins %\n", pd.DataFrame(out["green_together"]).T.to_string()); combos = []
    from itertools import combinations
    for r_ in (1, 2, 3):
        for cs in combinations(M.columns, r_):
            v = M[list(cs)].mean(axis=1).fillna(0).to_numpy(); s = lambda ix: (round(float(v[ix].mean()), 2), round(float(v[ix].mean() / v[ix].std()), 3)); eq = np.cumsum(v); combos.append(dict(set=cs, old=s(OLD), new=s(NEW), green=round(float((v > 0).mean() * 100), 1), dd=round(float((np.maximum.accumulate(eq) - eq).max()), 0)))
    combos.sort(key=lambda x: -x["old"][1]); out["combos"] = combos[:15]; print("\nBest combos by the oldest 3 years (avg % per day, risk-adjusted)"); [print("  ", c) for c in combos[:12]]
    idx = np.array([(np.nan if x not in nd.index else (nd / nd.shift(1) - 1)[x] * 100) for x in (pd.Timestamp(str(d)).date() for d in D)]); typ = np.where(np.abs(idx) >= 1, "big move (1%+)", np.where(np.abs(idx) >= .4, "normal", "quiet (under 0.4%)"))
    out["day_type"] = {t: {"days": int((typ == t).sum()), **{c: round(float(np.nanmean(M[c][typ == t])), 2) for c in M}} for t in np.unique(typ)}; wd = np.array([pd.Timestamp(str(d)).day_name()[:3] for d in D]); out["weekday"] = {t: {c: round(float(np.nanmean(M[c][wd == t])), 2) for c in M} for t in ("Mon", "Tue", "Wed", "Thu", "Fri")}; print("\nday type", json.dumps(out["day_type"]), "\nweekday", json.dumps(out["weekday"]))
    # D filters, on the present exit and on the best exits
    from sklearn.ensemble import HistGradientBoostingRegressor
    out["filters"], out["model"] = {}, {}
    for nm in dm:
        k = STR.index(nm); m = T["k"] == k; st = out["strategies"][nm]; res = {}
        for lab, v in (("now", B), ("intraday", T["E"][:, [x[0] for x in EX].index(st["best_intraday"]["exit"]), 0]), ("carry", T["E"][:, [x[0] for x in EX].index(st["best_carry"]["exit"]), 0])):
            rows = []
            for fi, fn in enumerate(FEATS):
                x = T["F"][:, fi]; z = x[m & old & np.isfinite(x)]
                if len(z) < 300 or np.ptp(z) == 0: continue
                for pc in (20, 40, 60, 80):
                    th = float(np.percentile(z, pc))
                    for op in (1, -1):
                        kp = m & ((x - th) * op > 0); no, nn = (kp & old).sum(), (kp & ~old).sum()
                        if no < .15 * (m & old).sum() or nn < 200 or no == (m & old).sum(): continue
                        rows.append((float(v[kp & old].mean() - v[m & old].mean()), fn, ">" if op > 0 else "<", th, kp))
            rows.sort(key=lambda z: -z[0]); tab, seen = [], set()
            for g_, fn, op, th, kp in rows:
                if fn in seen: continue
                seen.add(fn); o_, n__ = cmp_(v, kp, v, m, OLD), cmp_(v, kp, v, m, NEW); tab.append(dict(rule=f"{fn} {op} {th:.2f}", kept=round(float(kp.sum() / m.sum() * 100)), old=o_, new=n__, level_new=lev(v, kp, NEW), confirmed=bool(o_[1][0] > 0 and n__[1][0] > 0)))
                if len(tab) == 6: break
            mdl = HistGradientBoostingRegressor(max_iter=150, learning_rate=.04, max_leaf_nodes=15, min_samples_leaf=max(200, int(m.sum() * .01)), l2_regularization=5, random_state=1); X = T["F"]; y = np.clip(v, -60, 100); mdl.fit(X[m & old], y[m & old]); pr = np.full(len(v), -1e9); pr[m] = mdl.predict(X[m]); md = []
            for top in (30, 10, 3):
                th = np.percentile(pr[m & old], 100 - top); kp = m & (pr >= th); kn = kp & ~old
                if kn.sum() < 50: continue
                md.append(dict(top=top, n=int(kn.sum()), days=int(len(np.unique(T["d"][kn]))), level_new=lev(v, kp, NEW), win=round(float((v[kn] > 0).mean() * 100), 1)))
            res[lab] = dict(filters=tab, model=md)
        out["filters"][nm] = res; print(f"\n-- {nm}"); [print(f"  [{lab}]", *(f"\n     {x['rule']:28s} kept {x['kept']}% old {x['old']} new {x['new']} level {x['level_new']} {'CONFIRMED' if x['confirmed'] else ''}" for x in r_["filters"]), "\n     ALL INDICATORS MODEL on new years:", *(f"\n        best {x['top']}%: n={x['n']} days={x['days']} win={x['win']} avg={x['level_new']}" for x in r_["model"])) for lab, r_ in res.items()]
    Path("research/results").mkdir(parents=True, exist_ok=True); cl = lambda x: x.item() if hasattr(x, "item") else str(x); Path("research/results/deep_dive.json").write_text(json.dumps(out, separators=(",", ":"), default=cl))
    # page file: last 250 days, per strategy [trades, win %, avg option %]
    lines = []
    for x in range(nd_ - 1, max(-1, nd_ - 251), -1):
        r = {}; z = di == x
        for nm in dm:
            y = B[z & (T["k"] == STR.index(nm))]
            if len(y): r[nm] = [len(y), round(float((y > 0).mean() * 100)), round(float(y.mean()), 1)]
        lines.append([str(pd.Timestamp(str(D[x])).date()), None if np.isnan(idx[x]) else round(float(idx[x]), 2), r])
    slim = {k: {a: v[a] for a in ("name", "n", "avg", "win", "sl", "green_days", "won", "lost", "stopped_then_right", "lost_up_half", "best_intraday", "best_carry")} for k, v in out["strategies"].items()}
    Path("docs/day_report.json").write_text(json.dumps(dict(generated=datetime.now(e.IST).strftime("%Y-%m-%d"), data_to=out["data_to"], strategies=slim, days=lines, day_type=out["day_type"], weekday=out["weekday"], corr=out["same_day_corr"], lose_win=out["green_together"]), separators=(",", ":"), default=cl))
    print("DONE", round(time.time() - t0), "s")

if __name__ == "__main__": main()
