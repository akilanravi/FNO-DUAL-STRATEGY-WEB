"""5-year backtest of live_setups.py on the cached candles -> docs/live_setups_bt.json + research/results/live_setups.csv.gz
Option result = modelled ATM premium (Black-Scholes, 15 days to expiry) after charges and SPREAD % for buy + sell. No real option prices exist for these years.
Time decay runs on MARKET time (one session = 1/252 year). The engine's calc_atm_option_leg uses clock time (3 market hours = 3/24 day), while its IV is
measured on market hours only: that charges about 1/5 of the decay and shows +2 to +3% per trade even on random prices. Here random prices give about minus the costs.
python research/live_setups_backtest.py --cache cache_5y [--inst file.json]"""
import argparse, json, multiprocessing as mp, sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
import scanner_engine_time_filtered as e, backtest_multi_year as b, cpr_swing_backtest as cb, live_setups as ls
SPREAD, DTE = 1.0, 15.0

def opt_pct(entry, exit, sessions, iv, side, dte=DTE):
    """net % on the premium for a Rs 20,000 ATM option trade held for `sessions` market sessions"""
    p0, p1 = e.bs_option_price(entry, entry, dte, iv, side), e.bs_option_price(exit, entry, max(dte - sessions * 365 / 252, .05), iv, side); x = p1 / p0
    return (x - 1) * 100 - e.calc_indian_option_charges(20000, 20000 * x)["total_charges"] / 200 - SPREAD

def one(sym):
    i = b.G["inst"][sym]; f = b.G["cache"] / f"{i['exchangeSegment']}_{i['securityId']}_5m.parquet"
    if not f.exists(): return sym, []
    d = pd.read_parquet(f)
    if len(d) < 400: return sym, []
    T = ls.symbol_trades(ls.arrays(e.prepare_symbol_df(d)))
    for t in T: t["opt"] = opt_pct(t["entry"], t["exit"], max(5, t["exit_t"] - t["t"]) / 375, t["iv"], t["side"])
    g = d.assign(date=d["datetime"].dt.date).groupby("date", as_index=False).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), volume=("volume", "sum"))
    c = np.log(g["close"] / g["close"].shift()).rolling(20).std() * np.sqrt(252); iv = dict(zip(map(str, g["date"]), c.shift(1).fillna(.28).clip(.14, .75)))
    for t in ls.swing_trades(ls.swing_frame(g).to_dict("records")):                     # 20 days to expiry at entry, like a monthly stock option
        t["opt"] = opt_pct(t["entry"], t["exit"], t["days"], iv[t["date"]], t["side"], 20); t["t"] = 555; T.append(t)
    return sym, [(sym, t["setup"], t["side"], t["date"], t["t"], t["why"], round(t["risk"], 3), round(t["pct"], 3), round(t["opt"], 2)) for t in T]

def stats(x, end):
    if not len(x): return None
    yr = [(pd.Timestamp(end) - pd.Timestamp(d)).days // 365 for d in x["date"].unique()]; y = x["date"].map(dict(zip(x["date"].unique(), yr))); r = x["pct"] / x["risk"]
    by = [round(float(x.loc[y == k, "opt"].mean()), 2) if (y == k).sum() >= 30 else None for k in range(4, -1, -1)]
    dm = x.groupby("date")["opt"].agg(["sum", "count"]); rng = np.random.default_rng(1); A = dm.to_numpy(float); bs = [A[q][:, 0].sum() / A[q][:, 1].sum() for q in (rng.integers(0, len(A), len(A)) for _ in range(400))]
    return dict(n=int(len(x)), per_day=round(len(x) / max(1, x["date"].nunique()), 1), win=round(float((x["pct"] > 0).mean() * 100), 1), sl=round(float((x["why"] == "SL").mean() * 100), 1), tp=round(float((x["why"] == "TARGET").mean() * 100), 1),
                stock=round(float(x["pct"].mean()), 3), r=round(float(r.mean()), 3), opt=round(float(x["opt"].mean()), 2), ci=[round(float(np.percentile(bs, q)), 2) for q in (2.5, 97.5)], years=by)

def main():
    a = argparse.ArgumentParser(); a.add_argument("--cache", default="cache_5y"); a.add_argument("--inst"); a = a.parse_args(); cache = Path(a.cache)
    inst = json.loads(Path(a.inst).read_text()) if a.inst else e.load_dhan_instrument_map(e.WATCHLIST); inst = {s: i for s, i in inst.items() if s not in ("NIFTY", "BANKNIFTY", "FINNIFTY")}
    b.G.update(inst=inst, cache=cache); rows = []
    with mp.Pool() as p:
        for n, (s, r) in enumerate(p.imap_unordered(one, list(inst), chunksize=2), 1):
            rows += r
            if n % 40 == 0: print(n, len(rows), flush=True)
    x = pd.DataFrame(rows, columns="symbol setup side date t why risk pct opt".split()).sort_values(["date", "t", "symbol"]).reset_index(drop=True); end = x["date"].max(); x = x[x["date"] > str((pd.Timestamp(end) - pd.Timedelta(days=1825)).date())]
    smap = {s: f"{i['exchangeSegment']}_{i['securityId']}" for s, i in inst.items() if (cache / f"{i['exchangeSegment']}_{i['securityId']}_5m.parquet").exists()}; gd = b.good_days(smap, cache)
    x["good"] = [gd.get((s, d)) == q for s, d, q in zip(x["symbol"], x["date"], x["side"])]
    seen, agree = defaultdict(set), []                                                  # another intraday setup gave the same side earlier that day
    for s, k, q, d, t in zip(x["symbol"], x["setup"], x["side"], x["date"], x["t"]):
        z = seen[(s, q, d)]; agree.append(len(z - {k}) >= 1 and k not in ls.SWING)
        if k not in ls.SWING: z.add(k)
    x["agree"] = agree; out = {}
    for k in [*ls.SETUPS, *ls.SWING]:
        z = x[x["setup"] == k]; out[k] = dict(all=stats(z, end), good=stats(z[z["good"]], end), agree=stats(z[z["agree"]], end), ce=stats(z[z["side"] == "CE"], end), pe=stats(z[z["side"] == "PE"], end)); print(k); [print("   ", n, v) for n, v in out[k].items()]
    Path("docs/live_setups_bt.json").write_text(json.dumps(dict(generated=datetime.now(e.IST).strftime("%Y-%m-%d"), data_to=str(end), stocks=int(x["symbol"].nunique()), spread=SPREAD, results=out), separators=(",", ":")))
    print(len(x), "trades")

if __name__ == "__main__": main()
