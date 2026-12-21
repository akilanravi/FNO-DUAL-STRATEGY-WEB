"""Daily OHLCV (09:15-15:30, from 5-minute candles) for every symbol in the 5-year cache -> daily_5y.csv.gz (artifact for swing research)."""
import json, sys
from pathlib import Path
import pandas as pd
C = Path(sys.argv[1] if len(sys.argv) > 1 else "cache_5y"); M = json.loads(Path("data/symbol_files.json").read_text()); out = []
for s, f in M.items():
    p = C / f"{f}_5m.parquet"
    if not p.exists(): continue
    d = pd.read_parquet(p, use_threads=False); t = d["datetime"]; d["day"] = t.dt.date
    g = d.groupby("day").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), volume=("volume", "sum")).reset_index()
    g.insert(0, "symbol", s); out.append(g)
X = pd.concat(out); X.to_csv("daily_5y.csv.gz", index=False); print(len(M), "symbols", X["symbol"].nunique(), "found", len(X), "rows", X["day"].min(), X["day"].max())
