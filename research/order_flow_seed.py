"""Writes docs/order_flow.json for the last cached session from the 5-year candle cache (no Dhan login needed). The live scan replaces it."""
import argparse, sys
from datetime import datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd, scanner_engine_time_filtered as e, order_flow
from cpr_swing_scanner import SECTOR_OF
ap = argparse.ArgumentParser(); ap.add_argument("--cache", default="cache_5y"); C = Path(ap.parse_args().cache); F = {}
for s, i in e.load_dhan_instrument_map(e.WATCHLIST).items():
    if s in ("NIFTY", "BANKNIFTY", "FINNIFTY"): continue
    f = C / f"{i['exchangeSegment']}_{i['securityId']}_5m.parquet"
    if f.exists(): d = pd.read_parquet(f, use_threads=False).tail(75 * 6).reset_index(drop=True); d["is_forming"] = False; F[s] = d
order_flow.write_live(F, SECTOR_OF, max(d["datetime"].iloc[-1] for d in F.values()) + pd.Timedelta(minutes=5))
