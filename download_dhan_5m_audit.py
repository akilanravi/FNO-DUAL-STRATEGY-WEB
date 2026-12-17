import io
import os
import time
import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytz
import requests

DHAN_CLIENT_ID = os.environ.get("DHAN_CLIENT_ID", "").strip()
DHAN_ACCESS_TOKEN = os.environ.get("DHAN_ACCESS_TOKEN", "").strip()
DHAN_BASE_URL = "https://api.dhan.co/v2"
IST = pytz.timezone("Asia/Kolkata")

OUT_DIR = Path("dhan_5m_audit")
PARQUET_DIR = OUT_DIR / "parquet"
PARQUET_DIR.mkdir(parents=True, exist_ok=True)

# Default index & sample F&O instruments; pass --symbols or update before running
DEFAULT_INSTRUMENTS = [
    {"symbol": "NIFTY", "securityId": "13", "exchangeSegment": "IDX_I", "instrument": "INDEX"},
    {"symbol": "BANKNIFTY", "securityId": "25", "exchangeSegment": "IDX_I", "instrument": "INDEX"},
    {"symbol": "FINNIFTY", "securityId": "27", "exchangeSegment": "IDX_I", "instrument": "INDEX"},
]


def dhan_headers() -> dict:
    return {
        "Content-Type": "application/json",
        "access-token": DHAN_ACCESS_TOKEN,
        "client-id": DHAN_CLIENT_ID,
    }


def parse_5m_candles(payload_json: dict) -> pd.DataFrame:
    ts = payload_json.get("timestamp", [])
    if not ts:
        return pd.DataFrame()
    dt_ist = pd.to_datetime(ts, unit="s", utc=True).tz_convert(IST)
    df = pd.DataFrame({
        "datetime": dt_ist,
        "time_ist": dt_ist.dt.strftime("%Y-%m-%d %H:%M"),
        "hhmm": dt_ist.dt.strftime("%H:%M"),
        "open": np.array(payload_json["open"], dtype=float),
        "high": np.array(payload_json["high"], dtype=float),
        "low": np.array(payload_json["low"], dtype=float),
        "close": np.array(payload_json["close"], dtype=float),
        "volume": np.array(payload_json.get("volume", [0] * len(ts)), dtype=float),
    })
    df = df.dropna(subset=["open", "high", "low", "close"]).sort_values("datetime").reset_index(drop=True)
    mins = df["datetime"].dt.hour * 60 + df["datetime"].dt.minute
    return df[(mins >= 9 * 60 + 15) & (mins <= 15 * 60 + 29)].reset_index(drop=True)


def fetch_5m_chunked(inst: dict, days_back: int = 10, chunk_days: int = 85) -> pd.DataFrame:
    now_ist = datetime.now(IST)
    start_dt = now_ist - timedelta(days=days_back)
    end_limit = now_ist + timedelta(days=1)

    parquet_path = PARQUET_DIR / f"{inst['symbol']}_{inst['exchangeSegment']}_{inst['securityId']}_5m.parquet"
    frames = []
    if parquet_path.exists():
        try:
            cached = pd.read_parquet(parquet_path)
            if not cached.empty and "datetime" in cached.columns:
                cached["datetime"] = pd.to_datetime(cached["datetime"])
                if cached["datetime"].dt.tz is None:
                    cached["datetime"] = cached["datetime"].dt.tz_localize(IST)
                else:
                    cached["datetime"] = cached["datetime"].dt.tz_convert(IST)
                frames.append(cached)
                start_dt = max(start_dt, cached["datetime"].max() - timedelta(days=2))
        except Exception:
            pass

    cur = start_dt
    while cur < end_limit:
        nxt = min(cur + timedelta(days=chunk_days), end_limit)
        body = {
            "securityId": str(inst["securityId"]),
            "exchangeSegment": inst["exchangeSegment"],
            "instrument": inst["instrument"],
            "interval": "5",
            "oi": False,
            "fromDate": cur.strftime("%Y-%m-%d"),
            "toDate": nxt.strftime("%Y-%m-%d"),
        }
        for attempt in range(4):
            resp = requests.post(f"{DHAN_BASE_URL}/charts/intraday", headers=dhan_headers(), json=body, timeout=25)
            if resp.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            if resp.status_code == 200:
                chunk_df = parse_5m_candles(resp.json())
                if not chunk_df.empty:
                    frames.append(chunk_df)
            else:
                print(f"[WARN] {inst['symbol']} HTTP {resp.status_code}: {resp.text[:200]}")
            break
        time.sleep(0.25)
        cur = nxt

    if not frames:
        return pd.DataFrame()

    full = pd.concat(frames, ignore_index=True)
    full = full.drop_duplicates(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)
    cutoff = now_ist - timedelta(days=days_back)
    full = full[full["datetime"] >= cutoff].reset_index(drop=True)
    full.to_parquet(parquet_path, index=False)
    return full


def add_audit_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date_str"] = out["datetime"].dt.strftime("%Y-%m-%d")
    out["ema9"] = out["close"].ewm(span=9, adjust=False).mean()
    out["ema20"] = out["close"].ewm(span=20, adjust=False).mean()

    prev_c = out["close"].shift(1)
    tr = pd.concat([out["high"] - out["low"], (out["high"] - prev_c).abs(), (out["low"] - prev_c).abs()], axis=1).max(axis=1)
    out["atr14"] = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()

    delta = out["close"].diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    loss = (-delta).clip(lower=0.0).ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    out["rsi14"] = 100.0 - (100.0 / (1.0 + (gain / loss.replace(0, np.nan))))

    has_vol = out["volume"].sum() > 0
    if has_vol:
        hlc3 = (out["high"] + out["low"] + out["close"]) / 3.0
        out["vwap"] = (hlc3 * out["volume"]).groupby(out["date_str"]).cumsum() / out["volume"].groupby(out["date_str"]).cumsum().replace(0, np.nan)
        out["vol_sma20"] = out["volume"].rolling(20).mean()
    else:
        out["vwap"] = np.nan
        out["vol_sma20"] = np.nan
    return out


def dump_session_candles(sym: str, df_ind: pd.DataFrame, target_date: str, start_hhmm: str = "09:15", end_hhmm: str = "10:30") -> None:
    sub = df_ind[(df_ind["date_str"] == target_date) & (df_ind["hhmm"] >= start_hhmm) & (df_ind["hhmm"] <= end_hhmm)]
    if sub.empty:
        print(f"[INFO] No 5m bars for {sym} on {target_date} in {start_hhmm}-{end_hhmm}")
        return
    csv_out = OUT_DIR / f"{sym}_{target_date}_{start_hhmm.replace(':', '')}_{end_hhmm.replace(':', '')}.csv"
    cols = ["time_ist", "hhmm", "open", "high", "low", "close", "volume", "vol_sma20", "vwap", "ema9", "ema20", "atr14", "rsi14"]
    sub[cols].to_csv(csv_out, index=False)
    print(f"\n=== {sym} | {target_date} ({start_hhmm}–{end_hhmm} IST) -> saved {csv_out} ===")
    print(sub[cols].round(2).to_string(index=False))


def main():
    if not DHAN_CLIENT_ID or not DHAN_ACCESS_TOKEN:
        raise RuntimeError("Set DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN environment variables first.")

    days_back = int(os.environ.get("AUDIT_DAYS_BACK", "10"))
    audit_date = os.environ.get("AUDIT_DATE", datetime.now(IST).strftime("%Y-%m-%d"))

    for inst in DEFAULT_INSTRUMENTS:
        df_5m = fetch_5m_chunked(inst, days_back=days_back)
        if df_5m.empty:
            print(f"[WARN] Empty 5m data for {inst['symbol']}")
            continue
        df_ind = add_audit_indicators(df_5m)
        dump_session_candles(inst["symbol"], df_ind, target_date=audit_date, start_hhmm="09:15", end_hhmm="10:30")


if __name__ == "__main__":
    main()
