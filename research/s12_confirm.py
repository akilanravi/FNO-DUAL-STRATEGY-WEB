"""Research step 6: pre-registered check of the few filters that recurred in BOTH S1 and S2 - bootstrap by day, kept vs removed trades."""
import json, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).parent
src = open(HERE / "s12_research.py").read().split('FE = ["rsi5"')[0]; exec(src)
FILTERS = {"A vol_ratio>=0.5": lambda d: d.vol_ratio >= 0.5, "B CPR aligned": lambda d: d.aligned == 1, "D no entry before 09:30": lambda d: d.mins >= 570, "E prev-day volume <=1.17x avg": lambda d: d.prev_vol_ratio <= 1.17,
           "A+D": lambda d: (d.vol_ratio >= 0.5) & (d.mins >= 570), "A+E": lambda d: (d.vol_ratio >= 0.5) & (d.prev_vol_ratio <= 1.17), "A+D+E": lambda d: (d.vol_ratio >= 0.5) & (d.mins >= 570) & (d.prev_vol_ratio <= 1.17),
           "A+B": lambda d: (d.vol_ratio >= 0.5) & (d.aligned == 1)}
def met(t):
    t = t.sort_values("key"); r = t["net"].to_numpy(); cum = np.cumsum(r); dd = float((np.maximum.accumulate(np.r_[0, cum])[1:] - cum).max())
    return dict(n=len(t), win=round(float((r > 0).mean() * 100), 1), sl=round(float(t["sl"].mean() * 100), 1), net=round(float(r.sum())), per=round(float(r.mean())), dd=round(dd))
rng = np.random.default_rng(3); out = {}
for sname, rs in rows.items():
    d = pd.DataFrame(rs).sort_values("key").reset_index(drop=True); days = d["Date"].unique(); idx = {x: np.where(d["Date"].to_numpy() == x)[0] for x in days}
    base = met(d); out[sname] = {"base": base}; print(f"\n=== {sname} base {base}")
    for nm, fn in FILTERS.items():
        keep = fn(d).fillna(False).to_numpy(); kd = met(d[keep]); diffs = []
        for _ in range(2000):
            pick = rng.choice(len(days), len(days)); ii = np.concatenate([idx[days[p]] for p in pick]); k = keep[ii]; net = d["net"].to_numpy()[ii]
            if k.sum() > 20 and (~k).sum() > 20: diffs.append(net[k].mean() - net[~k].mean())
        diffs = np.array(diffs); lo, hi = np.percentile(diffs, [5, 95]); p = float((diffs > 0).mean())
        h1, h2 = d["Date"] < d["Date"].sort_values().iloc[len(d) // 2], d["Date"] >= d["Date"].sort_values().iloc[len(d) // 2]
        out[sname][nm] = {"kept": kd, "kept_vs_removed_per_trade_diff": round(float(diffs.mean())), "ci90": [round(float(lo)), round(float(hi))], "p_better": round(p, 3),
                          "early_kept_per": met(d[keep & h1])["per"], "late_kept_per": met(d[keep & h2])["per"], "early_all_per": met(d[h1])["per"], "late_all_per": met(d[h2])["per"]}
        print(f"{nm:30s} kept n={kd['n']:4d} win={kd['win']}% SL={kd['sl']}% net={kd['net']:>8,} per={kd['per']:>5} DD={kd['dd']:>6,} | kept-removed Rs/trade {diffs.mean():6.0f} CI90 [{lo:6.0f},{hi:6.0f}] P(better)={p:.2f} | halves kept {out[sname][nm]['early_kept_per']}/{out[sname][nm]['late_kept_per']} vs all {out[sname][nm]['early_all_per']}/{out[sname][nm]['late_all_per']}")
json.dump(out, open(HERE / "results" / "stage6_confirm.json", "w"), default=str, indent=1)
