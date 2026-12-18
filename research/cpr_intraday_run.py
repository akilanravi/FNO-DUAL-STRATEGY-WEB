import sys, json; sys.path.insert(0, ".")
import cpr_swing_backtest as bt
def go(name, **kw):
    for k, v in kw.items(): setattr(bt, k, v)
    node, clean = bt.build(False); st = node["stats"]; p = node["paper"]
    import pandas as pd
    d = pd.DataFrame(clean); h = d.Date < "2026-07-15"
    print(f"{name:34s} n={len(d):4d} win={(d['Net_PnL_Rs']>0).mean()*100:4.1f}% net=Rs{d['Net_PnL_Rs'].sum():>9,.0f} early=Rs{d.loc[h,'Net_PnL_Rs'].sum():>8,.0f} late=Rs{d.loc[~h,'Net_PnL_Rs'].sum():>8,.0f} DD={p.get('max_dd', p.get('max_drawdown'))}", flush=True)
    return d
go("SWING 1-3 day (current)", INTRADAY_EXIT_MIN=None, ENTRY_LAST_MIN=905, T1R=2, T2R=3)
go("INTRADAY exit 15:15, entry<=15:05", INTRADAY_EXIT_MIN=915, ENTRY_LAST_MIN=905)
go("INTRADAY exit 15:15, entry<=14:00", INTRADAY_EXIT_MIN=915, ENTRY_LAST_MIN=840)
go("INTRADAY 15:15, entry<=14:00, 1R/2R", INTRADAY_EXIT_MIN=915, ENTRY_LAST_MIN=840, T1R=1, T2R=2)
go("INTRADAY 15:15, entry<=14:00, 1R/1.5R", INTRADAY_EXIT_MIN=915, ENTRY_LAST_MIN=840, T1R=1, T2R=1.5)
go("INTRADAY 15:15, entry<=11:30, 1R/2R", INTRADAY_EXIT_MIN=915, ENTRY_LAST_MIN=690, T1R=1, T2R=2)
