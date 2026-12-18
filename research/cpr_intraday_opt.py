import sys, json; sys.path.insert(0, ".")
import numpy as np, pandas as pd
import cpr_swing_backtest as bt, research.cpr_option_replay as o
sf = json.load(open("data/symbol_files.json")); cache = {}
def ivs_for(tr):
    out = []
    for t in tr.itertuples():
        if t.Symbol not in cache:
            df = pd.read_parquet(f"data/cache_5m/{sf[t.Symbol]}_5m.parquet"); ts = pd.to_datetime(df.datetime); ts = ts.dt.tz_localize(None) if ts.dt.tz is not None else ts
            cache[t.Symbol] = (ts, (np.log(df.close).diff().rolling(75).std() * np.sqrt(75 * 252)).clip(.14, .75))
        ts, iv = cache[t.Symbol]; i = ts.searchsorted(pd.Timestamp(f"{t.Date} {t.Entry_Time}")) - 1
        out.append(float(iv.iloc[i]) if i > 0 and iv.iloc[i] == iv.iloc[i] else .3)
    return np.array(out)
for name, kw in {"swing 1-3d": dict(INTRADAY_EXIT_MIN=None, ENTRY_LAST_MIN=905, T1R=2, T2R=3),
                 "intraday entry<=15:05 2R/3R": dict(INTRADAY_EXIT_MIN=915, ENTRY_LAST_MIN=905, T1R=2, T2R=3),
                 "intraday entry<=14:00 2R/3R": dict(INTRADAY_EXIT_MIN=915, ENTRY_LAST_MIN=840, T1R=2, T2R=3),
                 "intraday entry<=11:30 1R/2R": dict(INTRADAY_EXIT_MIN=915, ENTRY_LAST_MIN=690, T1R=1, T2R=2)}.items():
    for k, v in kw.items(): setattr(bt, k, v)
    _, clean = bt.build(False); tr = pd.DataFrame(clean); iv = ivs_for(tr)
    for dn, d in (("ATM", .5), ("ITM.65", .65)):
        r = o.run(tr, iv, delta=d); r["half"] = np.where(tr.Date.values < "2026-07-15", "e", "l")
        s = o.stats(r); print(f"{name:30s} {dn:7s} n={s['n']} win={s['win']}% net=Rs{s['net']:>9,} PF={s['pf']} DD={s['dd']:,} early={r[r.half=='e'].net.sum():>9,.0f} late={r[r.half=='l'].net.sum():>9,.0f}", flush=True)
