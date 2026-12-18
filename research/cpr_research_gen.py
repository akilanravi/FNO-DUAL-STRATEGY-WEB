"""Research step 1: log every CPR-swing candidate (entry bar) with its gate results, indicator features and a simulated outcome.

Rows are kept when at most ONE structural gate fails, so later steps can (a) ablate any gate, (b) add any extra indicator filter, without re-scanning.
Result per row is in R-multiples (risk = entry to stop), so every test is independent of position sizing.
Output: research/candidates.parquet
"""
import sys, bisect, time, json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cpr_mix_builder as mb
import cpr_swing_backtest as bt
from cpr_swing_scanner import SECTOR_OF, ema, rsi, adx, supertrend, true_range, wilder

CACHE = mb.CACHE; TOL = 0.0015
STRUCT = ["g_wk", "g_dy", "g_ema", "g_cross", "g_vwap", "g_st5", "g_trend", "g_mkt", "g_room", "g_chase", "g_stop"]


def sim(side, entry, sl, risk, j, o, h, l, c, dd, day_last, wk_by_day, t1m=2.0, t2m=3.0, max_days=3, be=False, wfail=True, split=0.5):
    """returns (R multiple before costs, exit index, reason, sessions)"""
    ce = side == 1; t1, t2 = entry + side * t1m * risk, entry + side * t2m * risk; n = len(c)
    rem = 1.0; got = 0.0; t1done = False; sessions = 1; cur = dd[j]; stop = sl
    for q in range(j + 1, n):
        if dd[q] != cur: sessions += 1; cur = dd[q]
        gap = (o[q] <= stop) if ce else (o[q] >= stop)
        if gap or ((l[q] <= stop) if ce else (h[q] >= stop)):
            px = o[q] if gap else stop; got += rem * (px - entry) * side / risk
            return got, q, ("T1+BE" if (t1done and be) else "T1+STOP" if t1done else "STOP"), sessions
        if not t1done and ((h[q] >= t1) if ce else (l[q] <= t1)):
            got += split * t1m; rem -= split; t1done = True
            if be: stop = entry
        if t1done and ((h[q] >= t2) if ce else (l[q] <= t2)):
            got += rem * t2m; return got, q, "T1+T2", sessions
        if wfail:
            w = wk_by_day.get(cur)
            if w is not None and ((c[q] < w[0]) if ce else (c[q] > w[1])):
                got += rem * (c[q] - entry) * side / risk; return got, q, "WEEKLY FAIL", sessions
        if day_last[q] and sessions >= max_days:
            got += rem * (c[q] - entry) * side / risk; return got, q, "MAX DAYS", sessions
    got += rem * (c[n - 1] - entry) * side / risk; return got, n - 1, "OPEN", sessions


def stock_rows(sym, stem, mkt, nifty):
    df = pd.read_parquet(CACHE / f"{stem}_5m.parquet").sort_values("datetime").reset_index(drop=True)
    L = mb.Levels(df); dg = bt.daily_frame(df); dates = list(dg.index); dpos = {d: i for i, d in enumerate(dates)}
    dc = dg["close"]; e21d, e50d = ema(dc, 21).to_numpy(), ema(dc, 50).to_numpy(); dgr = dg.reset_index(drop=True)
    stdd = supertrend(dgr).to_numpy(); rsid = rsi(dc).to_numpy(); adxd = adx(dgr).to_numpy(); atrd = wilder(true_range(dgr), 14).to_numpy()
    dop, dhi, dlo, dcl, dvol = (dg[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    mk = [(d.year, d.month) for d in dates]; mg = dg.assign(k=mk).groupby("k").agg(high=("high", "max"), low=("low", "min"), close=("close", "last")); mkeys = list(mg.index)
    mlev = {mkeys[i + 1]: bt.levels_list(mg["high"].iloc[i], mg["low"].iloc[i], mg["close"].iloc[i]) for i in range(1, len(mkeys) - 1)}
    o, h, l, c, v = (df[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")); n = len(df)
    ts = df["datetime"]; dd = ts.dt.date.to_numpy(); mins = (ts.dt.hour * 60 + ts.dt.minute).to_numpy()
    e9, e21 = ema(df["close"], 9).to_numpy(), ema(df["close"], 21).to_numpy(); r5 = rsi(df["close"]).to_numpy(); a5 = adx(df).to_numpy(); s5 = supertrend(df).to_numpy()
    atr5 = wilder(true_range(df), 14).to_numpy(); vma = pd.Series(v).rolling(20, min_periods=5).mean().shift(1).to_numpy()
    tp = (df["high"] + df["low"] + df["close"]) / 3; vw = ((tp * df["volume"]).groupby(dd).cumsum() / df["volume"].groupby(dd).cumsum().replace(0, np.nan)).to_numpy()
    nx = nifty["close"].reindex(ts).ffill().to_numpy(); npc = pd.Series(dd).map(nifty["prev"]).to_numpy(float)            # nifty close now, nifty previous-day close
    bounds = {}
    for j in range(n):
        b = bounds.get(dd[j]); bounds[dd[j]] = [j, j + 1] if b is None else [b[0], j + 1]
    day_last = np.zeros(n, bool)
    for d, (s, e) in bounds.items(): day_last[e - 1] = True
    wk_by_day = {}
    for D in bounds:
        lv = L.at(D)
        if lv: wk_by_day[D] = (lv[2], lv[3])                       # weekly TC / BC for the failure exit
    rows = []; sid = 0
    for D in sorted(bounds):
        i = dpos.get(D)
        if i is None or i < 61: continue
        lv = L.at(D); m_ = mlev.get((D.year, D.month)); mb_ = mkt.get(D)
        if lv is None or m_ is None or mb_ is None: continue
        dtc, dbc, wtc, wbc = lv; j0 = bisect.bisect_left(L.wk, mb.wkey(D)) - 1; wlev = bt.levels_list(L.wH[j0], L.wL[j0], L.wC[j0])
        pc = dcl[i - 1]; prev_pivot = (dhi[i - 2] + dlo[i - 2] + dcl[i - 2]) / 3; pivot = (dhi[i - 1] + dlo[i - 1] + dcl[i - 1]) / 3
        trend = {"CE": pc > e21d[i - 1] > e50d[i - 1] and stdd[i - 1] > 0, "PE": pc < e21d[i - 1] < e50d[i - 1] and stdd[i - 1] < 0}
        dfeat = dict(rsi_d=rsid[i - 1], adx_d=adxd[i - 1], atr_d_pct=atrd[i - 1] / pc * 100, dcpr_w=(dtc - dbc) / pc * 100, wcpr_w=(wtc - wbc) / pc * 100,
                     pivot_chg=(pivot - prev_pivot) / pc * 100, prev_ret=(dcl[i - 1] / dcl[i - 2] - 1) * 100, prev_loc=(dcl[i - 1] - dlo[i - 1]) / max(dhi[i - 1] - dlo[i - 1], 1e-9),
                     e21_slope=(e21d[i - 1] / e21d[i - 6] - 1) * 100, dist_e21=(pc / e21d[i - 1] - 1) * 100, dist_e50=(pc / e50d[i - 1] - 1) * 100,
                     prev_vol_ratio=dvol[i - 1] / max(np.mean(dvol[max(0, i - 21):i - 1]), 1), gap=(o[bounds[D][0]] / pc - 1) * 100, dow=D.weekday())
        s, e = bounds[D]; state = {"CE": {}, "PE": {}}; sigs = []
        for j in range(s + 1, e):
            for dr in ("CE", "PE"):
                ce = dr == "CE"
                for nm, lvl in (("Daily", dtc if ce else dbc), ("Weekly", wtc if ce else wbc)):
                    st = state[dr].get(nm); cross = (c[j - 1] <= lvl < c[j]) if ce else (c[j - 1] >= lvl > c[j])
                    if st and st["s"] == "AW" and j > st["b"]:
                        touch = (l[j] <= lvl * (1 + TOL) and c[j] >= lvl) if ce else (h[j] >= lvl * (1 - TOL) and c[j] <= lvl)
                        failed = (c[j] < lvl * (1 - TOL)) if ce else (c[j] > lvl * (1 + TOL))
                        if touch: st["s"], st["r"] = "RT", j
                        elif failed: st["s"] = "FAIL"
                    elif st and st["s"] == "RT" and j > st["r"]:
                        if (c[j] > o[j] and c[j] > h[st["r"]]) if ce else (c[j] < o[j] and c[j] < l[st["r"]]):
                            sigs.append({"dr": dr, "k": j, "r": st["r"], "lvl": lvl, "name": f"{nm}", "type": "retest", "id": sid}); sid += 1; st["s"] = "DONE"
                        elif (c[j] < lvl) if ce else (c[j] > lvl): st["s"], st["r"] = "AW", None
                    if cross: state[dr][nm] = {"s": "AW", "b": j, "r": None}
                if j >= 1 and ((l[j - 1] <= e9[j - 1]) if ce else (h[j - 1] >= e9[j - 1])) and ((c[j] > o[j] and c[j] > h[j - 1] and c[j] > e9[j]) if ce else (c[j] < o[j] and c[j] < l[j - 1] and c[j] < e9[j])):
                    sigs.append({"dr": dr, "k": j, "r": j - 1, "lvl": None, "name": "EMA9", "type": "continuation", "id": sid}); sid += 1
            for sg in sigs:
                if sg.get("done") or j < sg["k"] or j > sg["k"] + 3: continue
                dr, k = sg["dr"], sg["k"]; ce = dr == "CE"; sd = 1 if ce else -1
                if sg["lvl"] is not None and j > k and ((c[j] < sg["lvl"]) if ce else (c[j] > sg["lvl"])): sg["done"] = True; continue
                if mins[k] < 9 * 60 + 40 or mins[j] > 15 * 60 + 5: continue
                px = c[j]
                g = {"g_wk": (px > wtc) if ce else (px < wbc), "g_dy": (px > dtc) if ce else (px < dbc), "g_ema": (px > e9[j] and px > e21[j]) if ce else (px < e9[j] and px < e21[j]),
                     "g_cross": (e9[j] > e21[j]) if ce else (e9[j] < e21[j]), "g_vwap": (px > vw[j]) if ce else (px < vw[j]), "g_st5": (s5[j] > 0) if ce else (s5[j] < 0),
                     "g_trend": bool(trend[dr]), "g_mkt": not ((mb_ == "BEARISH" and ce) or (mb_ == "BULLISH" and not ce))}
                sl = (min(l[sg["r"]:k + 1]) - c[k] * 0.0005) if ce else (max(h[sg["r"]:k + 1]) + c[k] * 0.0005); risk = abs(px - sl); risk_k = abs(c[k] - sl)
                g["g_chase"] = (px - c[k]) * sd <= risk_k; g["g_stop"] = risk > 0 and risk / px < 0.03
                lv_ = [x for x in (wlev + m_) if ((x > px) if ce else (x < px))]
                room = abs(min(lv_, key=lambda x: abs(x - px)) - px) if lv_ else 1e9; g["g_room"] = room >= risk if risk > 0 else False
                if sum(not v_ for v_ in g.values()) > 1 or risk <= 0: continue
                if not (r5[j] > 40 if ce else r5[j] < 60) or a5[j] < 12: continue                      # far outside any sensible RSI / ADX band: skip to keep the table small
                R, xj, reason, sess = sim(sd, px, sl, risk, j, o, h, l, c, dd, day_last, wk_by_day)
                a2 = a5[j - 2]; nr = (nx[j] / npc[j] - 1) * 100 if npc[j] == npc[j] and nx[j] == nx[j] else 0.0
                rows.append({"sym": sym, "dr": dr, "sid": f"{sym}-{sg['id']}", "setup": sg["name"], "stype": sg["type"], "D": D, "et": ts.iloc[j], "xt": ts.iloc[xj], "mins": int(mins[j]), "late": j - k,
                             "entry": px, "risk": risk, "risk_pct": risk / px * 100, "R": R, "reason": reason, "sess": sess, **g, "rsi5": sd * (r5[j] - 50), "adx5": a5[j], "adx_slope": a5[j] - a2,
                             "vwap_dist": sd * (px - vw[j]) / atr5[j], "ema_gap": sd * (e9[j] - e21[j]) / px * 100, "vol_ratio": v[j] / vma[j] if vma[j] and vma[j] == vma[j] else 1.0,
                             "range_x": (h[j] - l[j]) / atr5[j], "room_r": min(room / risk, 20.0), "day_ret": sd * (px / pc - 1) * 100, "rs_nifty": sd * ((px / pc - 1) * 100 - nr),
                             "nifty_ret": sd * nr, "mkt_bias": {"BULLISH": 1, "BEARISH": -1}.get(mb_, 0) * sd, "d_rsi": sd * (dfeat["rsi_d"] - 50), "d_adx": dfeat["adx_d"], "atr_d_pct": dfeat["atr_d_pct"],
                             "dcpr_w": dfeat["dcpr_w"], "wcpr_w": dfeat["wcpr_w"], "pivot_chg": sd * dfeat["pivot_chg"], "prev_ret": sd * dfeat["prev_ret"], "prev_loc": dfeat["prev_loc"] if ce else 1 - dfeat["prev_loc"],
                             "e21_slope": sd * dfeat["e21_slope"], "dist_e21": sd * dfeat["dist_e21"], "dist_e50": sd * dfeat["dist_e50"], "prev_vol_ratio": dfeat["prev_vol_ratio"], "gap": sd * dfeat["gap"],
                             "dow": dfeat["dow"], "lvl_weekly": int(sg["name"] == "Weekly")})
                if all(g.values()): pass
    return rows


def main():
    t0 = time.time(); data = json.loads(mb.DATAJ.read_text()); by = {}
    for k in ("strategy1", "strategy2"):
        for t in data[k]["all_entries_1y"]: by.setdefault(t["Symbol"], []).append(t)
    smap = mb.symbol_files(by); mkt = bt.market_bias(smap)
    nd = pd.read_parquet(CACHE / "IDX_I_13_5m.parquet").sort_values("datetime"); nd["d"] = nd["datetime"].dt.date
    nclose = nd.set_index("datetime")["close"]; prev = nd.groupby("d")["close"].last().shift(1)
    nifty = {"close": nclose, "prev": prev}
    allr = []
    for q, sym in enumerate(sorted(SECTOR_OF)):
        stem = smap.get(sym)
        if not stem or not (CACHE / f"{stem}_5m.parquet").exists(): continue
        allr += stock_rows(sym, stem, mkt, nifty)
        if q % 40 == 0: print(q, len(allr), f"{time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(allr); df.to_parquet(Path(__file__).parent / "candidates.parquet"); print("rows", len(df), "stocks", df.sym.nunique(), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
