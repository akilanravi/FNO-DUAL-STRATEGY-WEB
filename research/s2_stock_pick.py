"""One row per Strategy 2 signal with what was known BEFORE the entry, to test which stock-selection rules help.  ->  research/results/s2_signals.csv.gz
python research/s2_stock_pick.py --cache cache_5y [--inst file.json]"""
import argparse, bisect, json, multiprocessing as mp, sys
from datetime import date
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
import scanner_engine_time_filtered as e, backtest_multi_year as b, cpr_mix_builder as mb
from cpr_swing_scanner import SECTOR_OF

def day_table(sym):
    i = b.G["inst"][sym]; f = b.G["cache"] / f"{i['exchangeSegment']}_{i['securityId']}_5m.parquet"
    if not f.exists(): return sym, None, None
    d = pd.read_parquet(f); g = d.groupby(d["datetime"].dt.date).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), volume=("volume", "sum")); c = g["close"]
    tr = pd.concat([g.high - g.low, (g.high - c.shift()).abs(), (g.low - c.shift()).abs()], axis=1).max(axis=1); t = pd.DataFrame(index=g.index)
    wk = pd.Series([mb.wkey(x) for x in g.index], g.index); mo = pd.Series([x.year * 100 + x.month for x in g.index], g.index)
    for n, k in (("w", wk), ("m", mo)):
        z = g.groupby(k).agg(H=("high", "max"), L=("low", "min")).shift(1); t[n + "H"] = k.map(z.H); t[n + "L"] = k.map(z.L)
    t["pc"] = c.shift(1); t["open"] = g.open; t["atr_pct"] = (tr.ewm(alpha=1 / 14, adjust=False).mean() / c * 100).shift(1); t["r5"] = (c / c.shift(5) - 1).shift(1) * 100; t["r20"] = (c / c.shift(20) - 1).shift(1) * 100
    t["e21"] = c.ewm(span=21, adjust=False).mean().shift(1); t["turn_cr"] = (c * g.volume).rolling(20).mean().shift(1) / 1e7
    return sym, t, mb.Levels(d[["datetime", "high", "low", "close"]])

def main():
    a = argparse.ArgumentParser(); a.add_argument("--cache", default="cache_5y"); a.add_argument("--inst"); a = a.parse_args(); cache = Path(a.cache)
    inst = json.loads(Path(a.inst).read_text()) if a.inst else e.load_dhan_instrument_map(e.WATCHLIST)
    nf = e.prepare_symbol_df(pd.read_parquet(cache / "IDX_I_13_5m.parquet")); nf["nifty_bull"] = (nf["st_dir"].shift(1) == -1) & (nf["close"].shift(1) > nf["ema20"].shift(1)); nf["nifty_bear"] = (nf["st_dir"].shift(1) == 1) & (nf["close"].shift(1) < nf["ema20"].shift(1))
    b.G.update(inst=inst, cache=cache, nifty=nf[["datetime", "nifty_bull", "nifty_bear"]].sort_values("datetime").reset_index(drop=True))
    with mp.Pool() as p: T = {s: (t, l) for s, t, l in p.imap_unordered(day_table, list(inst)) if t is not None}; ev = [x for _, r, _ in p.imap_unordered(b.signals, list(inst), chunksize=4) for x in r[2]]
    up = {}                                             # share of the sector's stocks above their 21-day EMA (previous close)
    for s, (t, _) in T.items(): up.setdefault(SECTOR_OF.get(s, "-"), []).append((t.pc > t.e21).where(t.e21.notna()).astype(float))
    br = {k: pd.concat(v, axis=1).mean(axis=1) for k, v in up.items()}; n5 = T["NIFTY"][0].r5; rows = []
    for x in ev:
        s, D = x["Symbol"], date.fromisoformat(x["Date"]); t, lv = T[s]; q = t.loc[D]; sg = 1 if x["Side"] == "CE" else -1; px = x["Spot_Entry"]; z = lv.at(D)
        side = lambda H, L: np.nan if H != H else (1 if px > H else -1 if px < L else 0) * sg
        o = e.calc_atm_option_leg(px, x["Spot_Exit"], x["Hold_Mins"], x["IV"], x["Side"], x["Lot_Size"], 1e9)
        rows.append([x["Date"], s, SECTOR_OF.get(s, "-"), x["Side"], x["Setup"], x["Entry_Time"], x["Exit_Time"], x["Exit_Reason"], x["Spot_PnL_%"], o["net_pct"], o["net_pnl"], side(q.wH, q.wL), side(q.mH, q.mL), None if z is None else int(mb.cpr_side(z, px) == x["Side"]),
                     round(br[SECTOR_OF.get(s, "-")].get(D, np.nan), 2), round(q.atr_pct, 2), round(sg * (q.r5 - n5.get(D, np.nan)), 2), round(sg * q.r20, 2), round(sg * (q.open / q.pc - 1) * 100, 2), round(q.turn_cr, 0), round(x["IV"], 3)])
    r = pd.DataFrame(rows, columns="date symbol sector side setup entry exit reason spot_pct opt_pct net wk mo cpr sect_up atr_pct rs5 mom20 gap turn_cr iv".split()).sort_values(["date", "entry", "symbol"])
    out = Path("research/results/s2_signals.csv.gz"); r.to_csv(out, index=False); print(len(r), "signals ->", out)

if __name__ == "__main__": main()
