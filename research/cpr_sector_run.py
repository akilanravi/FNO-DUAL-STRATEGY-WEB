import sys; sys.path.insert(0, ".")
import pandas as pd, cpr_swing_backtest as bt
def go(name, mkt, sect):
    bt.MKT_MODE, bt.SECT_MODE = mkt, sect; node, clean = bt.build(False); d = pd.DataFrame(clean)
    if d.empty: print(name, "no trades"); return
    h = d.Date < "2026-07-15"; eq = d.Net_PnL_Rs.cumsum()
    print(f"{name:42s} n={len(d):4d} win={(d.Net_PnL_Rs>0).mean()*100:4.1f}% net=Rs{d.Net_PnL_Rs.sum():>8,.0f} early={d.loc[h,'Net_PnL_Rs'].sum():>7,.0f} late={d.loc[~h,'Net_PnL_Rs'].sum():>7,.0f} DD={(eq.cummax()-eq).max():>7,.0f} CE/PE={(d.Side=='CE').sum()}/{(d.Side=='PE').sum()} signals={sum(v['n'] for v in node['daily_signals'].values())}", flush=True)
go("A  index filter only (current)", "index", "off")
go("B  no filter at all", "off", "off")
go("C  sector strict only (CE in CE-sector, PE in PE-sector)", "off", "strict")
go("D  sector block-opposite only", "off", "block")
go("E  index + sector strict", "index", "strict")
go("F  index + sector block-opposite", "index", "block")
