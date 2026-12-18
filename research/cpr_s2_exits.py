"""CPR Swing signals managed with Strategy 2's stop / target / BE / trail / EOD rules (research, no live change)."""
import sys, json; sys.path.insert(0, "."); sys.path.insert(0, "research")
import numpy as np, pandas as pd
import cpr_swing_backtest as bt
import scanner_engine_time_filtered as eng
_atr = {}
def atr14(h, l, c):
    k = (len(c), float(c[0]), float(c[-1]), float(c[len(c)//2]))
    if k not in _atr:
        pc = np.r_[c[0], c[:-1]]; tr = np.maximum(h-l, np.maximum(abs(h-pc), abs(l-pc)))
        _atr[k] = pd.Series(tr).ewm(alpha=1/14, adjust=False).mean().to_numpy()
    return _atr[k]
CFG = dict(sl_mult=.55, tighten=.75, max_sl=.50, be_lock=.05, rr_be=1., rr_lock=.05, trail_mul=1.2, act=.30, post_mul=1., post_lock=.5, tier=True, tgt_fixed=None)
def s2_sim(sym, dr, grade, sg, j, entry, sl_old, risk_old, o, h, l, c, dd, mins, day_last, L, ts):
    ce = dr == "CE"; s = 1 if ce else -1; n = len(c); a = atr14(h, l, c); ep = float(entry); ap = a[j]
    buf = ap*CFG["sl_mult"]
    sp = (min(l[j], l[j-1]) - buf) if ce else (max(h[j], h[j-1]) + buf)
    sp = ep - (ep-sp)*CFG["tighten"] if ce else ep + (sp-ep)*CFG["tighten"]
    cap = ep*(1-CFG["max_sl"]/100) if ce else ep*(1+CFG["max_sl"]/100)
    if (ce and cap > sp) or ((not ce) and cap < sp): sp = cap
    if (ce and sp >= ep) or ((not ce) and sp <= ep): sp = ep - s*ap*.3
    tgt = CFG["tgt_fixed"] or eng.get_symbol_tier_info(sym)[1]; tp = ep*(1+s*tgt/100); init = max(abs(ep-sp), .05)
    sl = sp; tp_reached = False; peak = ep; reason = None; exit_px = None; xi = None
    for q in range(j+1, n):
        if dd[q] != dd[j+1] : exit_px, xi, reason = c[q-1], q-1, "EOD SQUARE-OFF"; break
        hi, lo = (h[q], l[q]) if ce else (-l[q], -h[q])          # normalise to long
        slv, tpv, opv = (sl, tp, o[q]) if ce else (-sl, -tp, -o[q])
        tp_hit = (not tp_reached) and hi >= tpv; sl_hit = lo <= slv
        if tp_hit and not sl_hit:
            tp_reached = True; peak = h[q] if ce else l[q]
            lock = ep + s*(tp-ep)*CFG["post_lock"]
            if (ce and lock > sl) or ((not ce) and lock < sl): sl = lock
        elif sl_hit:
            exit_px = min(o[q], sl) if ce else max(o[q], sl); xi = q
            reason = "POST-TGT TRAIL EXIT" if tp_reached else "STOP LOSS/BE/TRAIL"; break
        elif mins[q] >= 915 or day_last[q]: exit_px, xi, reason = c[q], q, "EOD SQUARE-OFF"; break
        if tp_reached:
            peak = max(peak, h[q]) if ce else min(peak, l[q]); pt = peak - s*a[q]*CFG["post_mul"]
            if (ce and pt > sl) or ((not ce) and pt < sl): sl = pt
        else:
            ext = h[q] if ce else l[q]
            if (ext-ep)*s/init >= CFG["rr_be"]:
                floor = max(ep+s*init*CFG["rr_lock"], ep*(1+s*CFG["be_lock"]/100)) if ce else min(ep+s*init*CFG["rr_lock"], ep*(1+s*CFG["be_lock"]/100))
                tl = max(c[q]-a[q]*CFG["trail_mul"], floor) if ce else min(c[q]+a[q]*CFG["trail_mul"], floor)
                if (ce and tl > sl) or ((not ce) and tl < sl): sl = tl
            if (ext-ep)*s/ep*100 >= CFG["act"]:
                lk = ep*(1+s*CFG["be_lock"]/100); nt = max(c[q]-a[q]*CFG["trail_mul"], lk) if ce else min(c[q]+a[q]*CFG["trail_mul"], lk)
                if (ce and nt > sl) or ((not ce) and nt < sl): sl = nt
    if exit_px is None: xi = n-1; exit_px = c[n-1]; reason = "OPEN (marked at last bar)"
    ps = (exit_px-ep)*s
    return {"sym": sym, "dr": dr, "grade": grade, "setup": sg["name"], "stype": sg["type"], "ei": j+1, "xi": xi, "entry": ep, "avg_exit": float(exit_px), "risk": float(init), "sl": float(sp),
            "per_share": float(ps), "reason": reason, "et": ts.iloc[j+1], "xt": ts.iloc[xi]}
def go(name, last=855, **cfg):
    CFG.update(cfg); bt.simulate = s2_sim; bt.ENTRY_LAST_MIN = last
    node, clean = bt.build(False); d = pd.DataFrame(clean); h = d.Date < "2026-07-15"; r = d["Exit_Reason"].value_counts().to_dict()
    eq = d.Net_PnL_Rs.cumsum(); dd = (eq.cummax()-eq).max()
    print(f"{name:40s} n={len(d):4d} win={(d.Net_PnL_Rs>0).mean()*100:4.1f}% net=Rs{d.Net_PnL_Rs.sum():>8,.0f} early={d.loc[h,'Net_PnL_Rs'].sum():>7,.0f} late={d.loc[~h,'Net_PnL_Rs'].sum():>7,.0f} DD=Rs{dd:,.0f} {r}", flush=True)
    return d
if __name__ == "__main__":
    base = dict(CFG)
    go("S2 exits, entry<=14:15 (as S2)"); CFG.update(base)
    go("S2 exits, entry<=11:30", last=690); CFG.update(base)
    go("S2 exits, no tier (0.70% tgt)", tgt_fixed=.7); CFG.update(base)
    go("S2 exits, entry<=15:05", last=905); CFG.update(base)
