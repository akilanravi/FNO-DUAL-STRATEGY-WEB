"""Builds docs/top3_strategies.json from the 5-year study. usage: python research/top3_build.py RESULT_FOLDER (reverse-entry-results of dhan-cpr-5y-research)"""
import json, sys
from pathlib import Path
import pandas as pd

src = Path(sys.argv[1]); s = pd.read_csv(src / "top3_each_symbol.csv"); lim = pd.read_csv(src / "live_limits.csv").set_index("symbol"); out = {}
for sym, g in s.sort_values(["symbol", "rank"]).groupby("symbol"):
    a = lim.loc[sym]; seg = "IDX_I" if a.file.startswith("IDX_I") else "NSE_EQ"; sid = a.file[len(seg) + 1:].split("_")[0]
    out[sym] = dict(inst=dict(securityId=sid, exchangeSegment=seg, instrument="INDEX" if seg == "IDX_I" else "EQUITY"), lim=[round(float(a[k]), 6) for k in ("narrow_cpr", "wide_cpr", "low_vol", "high_vol")],
                    top=[dict(rank=int(r["rank"]), side=r["side"], rule=r["strategy"].split(" + "), verdict=r["verdict"], n=int(r["test trades"]), win=round(r["test win %"], 1) if r["test trades"] else 0, net=round(r["test net % per trade"], 3) if r["test trades"] else 0,
                              win0=round(r["search win %"], 1), net0=round(r["search net % per trade"], 3)) for _, r in g.iterrows()])
n = s["test trades"]; ok = n > 0; win = (s["test win %"] * n)[ok].sum() / n.sum(); net = (s["test net % per trade"] * n)[ok].sum() / n.sum(); m = s["search trades"]; win0 = (s["search win %"] * m).sum() / m.sum(); held = int((s.verdict == "held up").sum())
about = [f"Not proven: use for paper trading only. On the last year of data, which the search never saw, these strategies won {win:.0f}% of {int(n.sum()):,} trades and lost {-net:.2f}% per trade after cost.",
         f"When they were found they won {win0:.0f}%. The same search on shuffled days, where no real pattern exists, gave almost the same numbers. {held} of {len(s)} strategies held up on new data, about what luck alone gives.",
         "Entry 9:30 am to 1:00 pm at the next candle's open. Target 0.7%, stop 0.4%, closed at 15:15. Prices are the stock or index price, not the option premium."]
order = sorted(out, key=lambda k: (out[k]["inst"]["instrument"] != "INDEX", k)); Path("docs/top3_strategies.json").write_text(json.dumps(dict(about=about, symbols={k: out[k] for k in order}), separators=(",", ":")))
print(len(out), "instruments", *about, sep="\n")
