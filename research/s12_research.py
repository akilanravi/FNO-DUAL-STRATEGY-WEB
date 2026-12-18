"""Research step 4: can an extra indicator filter improve Strategy 1 / Strategy 2 (profit up, stop-loss rate down, drawdown down)?
Features are measured on the last COMPLETED 5-minute bar before each real S1/S2 paper trade (no look-ahead). Filters only drop trades (engine caps are not replayed)."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent; ROOT = HERE.parent; sys.path.insert(0, str(ROOT))
import cpr_mix_builder as mb, cpr_swing_backtest as bt
from cpr_swing_scanner import ema, rsi, adx, supertrend, true_range, wilder
OUT = HERE / "results"
data = json.loads(mb.DATAJ.read_text()); by = {}
for k in ("strategy1", "strategy2"):
    for t in data[k]["all_entries_1y"]: by.setdefault(t["Symbol"], []).append(t)
smap = mb.symbol_files(by)
nd = pd.read_parquet(mb.CACHE / "IDX_I_13_5m.parquet").sort_values("datetime"); nd["d"] = nd["datetime"].dt.date
nclose = nd.set_index("datetime")["close"]; nprev = nd.groupby("d")["close"].last().shift(1)


def feats(sym):
    df = pd.read_parquet(mb.CACHE / f"{smap[sym]}_5m.parquet").sort_values("datetime").reset_index(drop=True)
    L = mb.Levels(df); dg = bt.daily_frame(df); dates = list(dg.index); dpos = {d: i for i, d in enumerate(dates)}; dgr = dg.reset_index(drop=True); dc = dg["close"]
    e21d, e50d = ema(dc, 21).to_numpy(), ema(dc, 50).to_numpy(); rsid = rsi(dc).to_numpy(); adxd = adx(dgr).to_numpy(); atrd = wilder(true_range(dgr), 14).to_numpy()
    dhi, dlo, dcl, dvol = (dg[k].to_numpy(float) for k in ("high", "low", "close", "volume"))
    o, h, l, c, v = (df[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")); ts = df["datetime"]; dd = ts.dt.date.to_numpy(); mins = (ts.dt.hour * 60 + ts.dt.minute).to_numpy()
    e9, e21 = ema(df["close"], 9).to_numpy(), ema(df["close"], 21).to_numpy(); r5 = rsi(df["close"]).to_numpy(); a5 = adx(df).to_numpy(); s5 = supertrend(df).to_numpy()
    atr5 = wilder(true_range(df), 14).to_numpy(); vma = pd.Series(v).rolling(20, min_periods=5).mean().shift(1).to_numpy()
    tp = (df["high"] + df["low"] + df["close"]) / 3; vw = ((tp * df["volume"]).groupby(dd).cumsum() / df["volume"].groupby(dd).cumsum().replace(0, np.nan)).to_numpy()
    nx = nclose.reindex(ts).ffill().to_numpy(); npc = pd.Series(dd).map(nprev).to_numpy(float)
    first = {}
    for j in range(len(df)): first.setdefault(dd[j], j)
    out = []
    for t in by[sym]:
        D = pd.Timestamp(t["Date"]).date(); i = dpos.get(D)
        if i is None or i < 22: continue
        j0 = int(ts.dt.strftime("%Y-%m-%d %H:%M").searchsorted(f"{t['Date']} {t['Entry_Time']}"))
        if j0 >= len(df) or abs(o[j0] - t["Spot_Entry"]) > 0.02 * t["Spot_Entry"]: continue
        j = j0 - 1
        if j < first[D] or j < 3: continue                                  # need a completed bar of the same day
        lv = L.at(D); sd = 1 if t["Side"] == "CE" else -1; pc = dcl[i - 1]; px = c[j]
        dtc, dbc, wtc, wbc = lv if lv else (np.nan,) * 4
        aligned = (px > dtc and px > wtc) if sd == 1 else (px < dbc and px < wbc)
        nr = (nx[j] / npc[j] - 1) * 100 if npc[j] == npc[j] and nx[j] == nx[j] else 0.0
        out.append({"Trade_ID": t["Trade_ID"], "Date": D, "sym": sym, "key": f"{t['Date']} {t['Entry_Time']}", "net": t["Net_PnL_Rs"], "sl": t["Exit_Reason"] == "STOP LOSS", "side": sd, "tier": int(t["Tier"][5]),
                    "flip": int(t["Setup"] == "FLIP EMA9"), "aligned": int(bool(aligned)) if lv else -1, "rsi5": sd * (r5[j] - 50), "adx5": a5[j], "adx_slope": a5[j] - a5[j - 2], "vwap_dist": sd * (px - vw[j]) / atr5[j],
                    "ema_gap": sd * (e9[j] - e21[j]) / px * 100, "vol_ratio": v[j] / vma[j] if vma[j] == vma[j] and vma[j] else 1.0, "range_x": (h[j] - l[j]) / atr5[j], "st5": int(sd * s5[j] > 0),
                    "day_ret": sd * (px / pc - 1) * 100, "rs_nifty": sd * ((px / pc - 1) * 100 - nr), "nifty_ret": sd * nr, "d_rsi": sd * (rsid[i - 1] - 50), "d_adx": adxd[i - 1], "atr_d_pct": atrd[i - 1] / pc * 100,
                    "dcpr_w": (dtc - dbc) / pc * 100 if lv else np.nan, "wcpr_w": (wtc - wbc) / pc * 100 if lv else np.nan, "prev_ret": sd * (dcl[i - 1] / dcl[i - 2] - 1) * 100,
                    "prev_loc": ((dcl[i - 1] - dlo[i - 1]) / max(dhi[i - 1] - dlo[i - 1], 1e-9)) if sd == 1 else 1 - (dcl[i - 1] - dlo[i - 1]) / max(dhi[i - 1] - dlo[i - 1], 1e-9),
                    "dist_e21": sd * (pc / e21d[i - 1] - 1) * 100, "dist_e50": sd * (pc / e50d[i - 1] - 1) * 100, "e_stack": int(sd * (pc - e21d[i - 1]) > 0 and sd * (e21d[i - 1] - e50d[i - 1]) > 0),
                    "prev_vol_ratio": dvol[i - 1] / max(np.mean(dvol[max(0, i - 21):i - 1]), 1), "gap": sd * (o[first[D]] / pc - 1) * 100, "mins": int(mins[j0]), "dow": D.weekday(),
                    "dist_dtc": sd * (px - (dtc if sd == 1 else dbc)) / px * 100 if lv else np.nan})
    return out


rows = {k: [] for k in ("strategy1", "strategy2")}
tid = {k: {t["Trade_ID"] for t in data[k]["all_entries_1y"]} for k in rows}
for q, sym in enumerate(sorted(by)):
    if sym not in smap: continue
    for r in feats(sym):
        for k in rows:
            if r["Trade_ID"] in tid[k]: rows[k].append(r)
FE = ["rsi5", "adx5", "adx_slope", "vwap_dist", "ema_gap", "vol_ratio", "range_x", "day_ret", "rs_nifty", "nifty_ret", "d_rsi", "d_adx", "atr_d_pct", "dcpr_w", "wcpr_w", "prev_ret", "prev_loc", "dist_e21", "dist_e50",
      "prev_vol_ratio", "gap", "mins", "dist_dtc", "tier"]
BIN = ["aligned", "st5", "e_stack", "flip", "side"]


def met(t):
    if len(t) == 0: return dict(n=0, win=0, sl=0, net=0, per=0, dd=0)
    t = t.sort_values("key"); r = t["net"].to_numpy(); cum = np.cumsum(r); dd = float((np.maximum.accumulate(np.r_[0, cum])[1:] - cum).max())
    return dict(n=len(t), win=round(float((r > 0).mean() * 100), 1), sl=round(float(t["sl"].mean() * 100), 1), net=round(float(r.sum())), per=round(float(r.mean())), dd=round(dd))


report = {}
rng = np.random.default_rng(11)
for sname, rs in rows.items():
    d = pd.DataFrame(rs).sort_values("key").reset_index(drop=True); split = d["Date"].sort_values().iloc[len(d) // 2]; E, Lt = d["Date"] < split, d["Date"] >= split
    ev = lambda m: {"all": met(d[m]), "early": met(d[m & E]), "late": met(d[m & Lt])}
    base = ev(pd.Series(True, index=d.index)); print(f"\n=== {sname}  trades {len(d)}  split {split}  BASE all {base['all']}  early {base['early']['per']}/trade  late {base['late']['per']}/trade", flush=True)

    def ok(m):
        a, b = m["all"], base["all"]
        return a["n"] >= 150 and m["early"]["n"] >= 60 and m["late"]["n"] >= 60 and m["early"]["per"] > base["early"]["per"] and m["late"]["per"] > base["late"]["per"] and a["dd"] <= b["dd"] * 1.0 and a["sl"] <= b["sl"] + 0.3 and a["net"] >= b["net"] * 0.85

    tests = []
    def add(tag, mask):
        m = ev(mask); tests.append({"filter": tag, "ok": bool(ok(m)), **{f"{p}_{k}": v for p, mm in m.items() for k, v in mm.items()}})
    for f in FE:
        vals = d[f].dropna().to_numpy()
        for q in sorted(set(np.round(np.quantile(vals, [0.2, 0.4, 0.6, 0.8]), 4))):
            add(f"{f} >= {q}", (d[f] >= q)); add(f"{f} <= {q}", (d[f] <= q))
    for f in BIN:
        for val in sorted(d[f].unique()): add(f"{f} == {val}", d[f] == val)
    add("dow != Mon", d.dow != 0); add("dow != Fri", d.dow != 4)
    T = pd.DataFrame(tests); T.to_csv(OUT / f"s12_{sname}_filters.csv", index=False)
    # noise: shuffle each feature across trades, repeat the same pass/fail rule
    chance = []
    for rep in range(5):
        cnt = 0
        for f in FE[:12]:
            sh = rng.permutation(d[f].to_numpy()); vals = sh[~np.isnan(sh)]
            for q in np.quantile(vals, [0.2, 0.4, 0.6, 0.8]):
                for op in (0, 1): cnt += bool(ok(ev(pd.Series((sh >= q) if op == 0 else (sh <= q), index=d.index))))
        chance.append(cnt)
    print(f"tried {len(T)} filters, passed both-halves rule: {int(T.ok.sum())} | pure-noise passes per 96 tests: {chance}")
    top = T[T.ok].sort_values("all_net", ascending=False).head(12)
    print(top[["filter", "all_n", "all_win", "all_sl", "all_net", "all_per", "all_dd", "early_per", "late_per"]].to_string(index=False))
    # walk-forward combos: pick the best 3 on the EARLY half only (greedy, must also cut DD), then score on the LATE half; and the reverse
    def greedy(train, steps=3):
        cur = pd.Series(True, index=d.index); chosen = []
        for _ in range(steps):
            best = None
            for r in T.itertuples():
                m = cur & eval_mask(r.filter); tr = met(d[m & train]); b = met(d[cur & train])
                if tr["n"] < 60: continue
                score = tr["per"] - b["per"] + 0.02 * (b["dd"] - tr["dd"])
                if tr["per"] > b["per"] and tr["dd"] <= b["dd"] and (best is None or score > best[0]): best = (score, r.filter, m)
            if not best: break
            chosen.append(best[1]); cur = best[2]
        return chosen, cur
    def eval_mask(s):
        f, op, v = s.split(" "); v = float(v)
        if f == "dow" : return d.dow != (0 if v is None else 0) if "Mon" in s else d.dow != 4
        return (d[f] >= v) if op == ">=" else ((d[f] <= v) if op == "<=" else (d[f] == v))
    T2 = T[~T["filter"].str.startswith("dow")]; T_all = T; T = T2
    wf = {}
    for nm, tr, te in (("train early -> test late", E, Lt), ("train late -> test early", Lt, E)):
        ch, cur = greedy(tr); wf[nm] = {"chosen": ch, "train": met(d[cur & tr]), "test": met(d[cur & te]), "test_base": met(d[te])}
        print(f"WALK-FORWARD {nm}: chosen {ch}\n   train {wf[nm]['train']}\n   TEST  {wf[nm]['test']}   vs unfiltered test {wf[nm]['test_base']}")
    report[sname] = {"base": base, "tried": len(T_all), "passed": int(T_all.ok.sum()), "noise_passes": chance, "top": top.to_dict("records"), "walk_forward": wf}
json.dump(report, open(OUT / "stage4_s12.json", "w"), default=str, indent=1)
