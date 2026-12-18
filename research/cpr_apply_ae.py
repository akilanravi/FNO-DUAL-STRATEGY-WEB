import json, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).parent
exec(open(HERE / "cpr_research_run.py").read().split("res = {\"split_date\"")[0])
b = evaluate(df.base_ok); print(line("BASELINE", b))
tests = {"A vol_ratio>=0.5": df.vol_ratio >= 0.5, "E prev-day vol<=1.17": df.prev_vol_ratio <= 1.17, "A+E": (df.vol_ratio >= 0.5) & (df.prev_vol_ratio <= 1.17),
         "A+E + gradeA": (df.vol_ratio >= 0.5) & (df.prev_vol_ratio <= 1.17) & df.gradeA, "A+E + no-RSI-grade": None}
for k, m in tests.items():
    if m is None: continue
    print(line(k, evaluate(df.base_ok & m)))
a = pd.read_csv(HERE / "results" / "add_filter_all.csv"); print(a[a.feature.isin(["risk_pct", "vol_ratio", "prev_vol_ratio"])][["feature", "op", "thr", "all_n", "all_expR", "all_dd", "early_expR", "late_expR", "ok"]].to_string(index=False))
