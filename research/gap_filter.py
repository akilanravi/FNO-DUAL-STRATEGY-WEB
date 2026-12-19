"""Strategy 1 and 2 only on stocks whose option bid/ask gap is small (research/option_gap_close.json). Same rules, caps and option model as the page. -> research/results/gap_filter.json
The list is today's list used on the past: past bid/ask quotes do not exist. --apply writes the adopted version to the page files (used by backtest_multi_year.py --page)."""
import argparse, json, multiprocessing as mp, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
import scanner_engine_time_filtered as e, backtest_multi_year as b

def raws(cache, inst):
    nf = e.prepare_symbol_df(pd.read_parquet(cache / "IDX_I_13_5m.parquet", use_threads=False)); end = nf["datetime"].max().date()
    nf["nifty_bull"] = (nf["st_dir"].shift(1) == -1) & (nf["close"].shift(1) > nf["ema20"].shift(1)); nf["nifty_bear"] = (nf["st_dir"].shift(1) == 1) & (nf["close"].shift(1) < nf["ema20"].shift(1))
    b.G.update(inst=inst, cache=cache, nifty=nf[["datetime", "nifty_bull", "nifty_bear"]].sort_values("datetime").reset_index(drop=True)); raw = {1: [], 2: []}
    with mp.Pool() as p:
        for s, r, f in p.imap_unordered(b.signals, list(inst), chunksize=4):
            for k in raw: raw[k] += r[k]
    return raw, end

def apply_page(raw, end):
    """Rebuild the 1-year S1 / S2 view (docs/data.json and the CSV files) with the small-gap stocks only."""
    import option_gap; day = str(end + b.timedelta(days=1)); G = option_gap.load(); ok = G.allowed(day); G.write(day); J = json.loads(e.WEB_DATA_JSON.read_text())
    for s, f in ((1, e.CSV_S1_FILE), (2, e.CSV_S2_FILE)):
        ev = [x for x in raw[s] if str(b.back(end, 1)) < x["Date"] <= str(end) and x["Symbol"] in ok]; t, _, risk = e.apply_strategy_daily_risk(ev, {}, f"Strategy_{s}", day); df = e.merge_and_save_csv(t, f, overwrite_mode=True)
        N = J[f"strategy{s}"]; old = N["paper"]["net_pnl"], N["paper"]["total_trades"]; N["paper"] = e.build_strategy_summary(df, risk); N["all_entries_1y"] = df.to_dict(orient="records"); ap = {(str(x["Date"]), x["Symbol"], x["Entry_Time"]) for x in t}
        for g in N.get("signals_recent", []):
            g["gap_ok"] = G.ok(g["symbol"], g["date"]); g["paper"] = (g["date"], g["symbol"], g["entry_time"]) in ap; g["skipped_by"] = [] if g["paper"] else ["option bid/ask gap too wide"] if not g["gap_ok"] else (list(g.get("qf_fail") or []) or ["daily trade limit / loss rule / capital"])
        print(f"APPLIED S{s}: {len(ok)} stocks, trades {old[1]} -> {N['paper']['total_trades']}, net {old[0]} -> {N['paper']['net_pnl']}, win {N['paper']['win_rate']}%")
    e.WEB_DATA_JSON.write_text(json.dumps(J, separators=(",", ":")), encoding="utf-8")

def main():
    a = argparse.ArgumentParser(); a.add_argument("--cache", default="cache_5y"); a.add_argument("--inst"); a.add_argument("--apply", action="store_true"); a.add_argument("--dump", action="store_true"); a = a.parse_args(); cache = Path(a.cache)
    inst = json.loads(Path(a.inst).read_text()) if a.inst else e.load_dhan_instrument_map(e.WATCHLIST); raw, end = raws(cache, inst)
    if a.apply: apply_page(raw, end); return
    if a.dump: pd.concat([pd.DataFrame(v).assign(strat=k) for k, v in raw.items()])[["strat", "Date", "Symbol", "Side", "Entry_Time", "Exit_Time", "Spot_Entry", "Spot_Exit", "Hold_Mins", "IV", "Lot_Size", "Exit_Reason"]].to_csv("research/results/s12_signals.csv.gz", index=False); print("DUMPED", {k: len(v) for k, v in raw.items()}); return
    Q = json.loads(Path("research/option_gap_close.json").read_text())["stocks"]; Q = {k: v for k, v in Q.items() if k in inst}
    by = lambda f: sorted(Q, key=f); gap, oi = by(lambda s: Q[s]["gap"]), by(lambda s: -Q[s]["oi_cr"]); U = {"all stocks": set(inst), **{f"gap <= {t}%": {s for s in Q if Q[s]["gap"] <= t} for t in (2, 3, 4, 5, 7)}, "gap > 7%": {s for s in Q if Q[s]["gap"] > 7}, "top 50 by OI value": set(oi[:50]), "top 100 by OI value": set(oi[:100]), "gap <= 5% and top 100 OI": {s for s in Q if Q[s]["gap"] <= 5} & set(oi[:100])}
    yr = lambda d: next(k for k in range(99) if d > str(b.back(end, k + 1))); out = []; rng = np.random.default_rng(1)
    for s in (1, 2):
        ev = [x for x in raw[s] if str(b.back(end, 5)) < x["Date"] <= str(end)]
        for u, m in U.items():
            for cap in (5, 10**6) if u in ("all stocks", "gap <= 3%", "gap <= 5%") else (5,):
                r = dict(strategy=s, universe=u, stocks=len(m), cap_per_stock=cap if cap == 5 else None); X = [x for x in ev if x["Symbol"] in m]
                for sp in (0, .5, 1., 2.):
                    e.OPT_SPREAD_PCT = sp; e.MAX_TRADES_PER_SYM_1Y = cap; tot = 0; ys = []
                    for k in range(5):                                          # every year on its own, start 1 lakh (like the 1-year view)
                        t, _, _ = e.apply_strategy_daily_risk([x for x in X if yr(x["Date"]) == k], {}, f"Strategy_{s}", str(b.back(end, k)), year_of=yr); n = [z["Net_PnL_Rs"] for z in t]; ys.append((len(n), round(sum(n)), round(100 * np.mean(np.array(n) > 0), 1) if n else 0)); 
                        if sp == 1. and k == 0: r["win_1y"] = ys[0][2]
                    r[f"n{sp}"] = [y[0] for y in ys]; r[f"net{sp}"] = [y[1] for y in ys]
                # every signal, no caps: cost-free result per trade, so the choice of stocks is judged apart from the caps
                out.append(r); print(f"S{s} {u:26s} {len(m):4d} cap {r['cap_per_stock']} trades {r['n1.0']} | net 0%: {sum(r['net0'])} {r['net0']} | 0.5%: {sum(r['net0.5'])} {r['net0.5']} | 1%: {sum(r['net1.0'])} {r['net1.0']} | 2%: {sum(r['net2.0'])} {r['net2.0']}", flush=True)
        e.OPT_SPREAD_PCT = 0.; d = {}
        for x in ev:
            o = e.calc_atm_option_leg(x["Spot_Entry"], x["Spot_Exit"], x["Hold_Mins"], x["IV"], x["Side"], x["Lot_Size"], 1e5)
            if o.get("affordable"): d.setdefault(x["Symbol"], []).append((x["Date"], o["gross_pnl"] / o["buy_val"] * 100))
        for u, m in U.items():
            z = pd.DataFrame([y for q in m if q in d for y in d[q]], columns=["d", "g"]); g = z.groupby("d").g.agg(["sum", "size"]); i = rng.integers(0, len(g), (800, len(g))); bs = g["sum"].to_numpy()[i].sum(1) / g["size"].to_numpy()[i].sum(1); w = z[z.d > str(b.back(end, 2))].g
            print(f"   S{s} every signal before costs, {u:26s}: n {len(z)}, {z.g.mean():+.2f}% per trade, range {np.percentile(bs, 2.5):+.2f} to {np.percentile(bs, 97.5):+.2f}, last 2 years {w.mean():+.2f}%", flush=True); out.append(dict(strategy=s, universe=u, every_signal=dict(n=len(z), gross=round(z.g.mean(), 3), lo=round(float(np.percentile(bs, 2.5)), 3), hi=round(float(np.percentile(bs, 97.5)), 3), last2=round(w.mean(), 3))))
    Path("research/results/gap_filter.json").write_text(json.dumps(dict(data_to=str(end), rows=out), separators=(",", ":"))); print("DONE")

if __name__ == "__main__": main()
