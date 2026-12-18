from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pytz
import requests

DHAN_CLIENT_ID = os.environ.get("DHAN_CLIENT_ID", "").strip()
DHAN_ACCESS_TOKEN = os.environ.get("DHAN_ACCESS_TOKEN", "").strip()
DHAN_BASE_URL = "https://api.dhan.co/v2"
IST = pytz.timezone("Asia/Kolkata")


def dhan_headers() -> dict:
    return {
        "Content-Type": "application/json",
        "access-token": DHAN_ACCESS_TOKEN,
        "client-id": DHAN_CLIENT_ID,
    }


def parse_dhan_candles(payload_json: dict) -> pd.DataFrame:
    ts = payload_json.get("timestamp", [])
    if not ts:
        return pd.DataFrame()
    dt_ist = pd.to_datetime(ts, unit="s", utc=True).tz_convert(IST)
    df = pd.DataFrame({
        "datetime": dt_ist,
        "open": np.array(payload_json["open"], dtype=float),
        "high": np.array(payload_json["high"], dtype=float),
        "low": np.array(payload_json["low"], dtype=float),
        "close": np.array(payload_json["close"], dtype=float),
        "volume": np.array(payload_json.get("volume", [0] * len(ts)), dtype=float),
    })
    return df.dropna(subset=["open", "high", "low", "close"]).sort_values("datetime").reset_index(drop=True)


def fetch_dhan_5m(inst: dict, days_back: int = 15) -> pd.DataFrame:
    now_ist = datetime.now(IST)
    start_dt = now_ist - timedelta(days=days_back)
    body = {
        "securityId": str(inst["securityId"]),
        "exchangeSegment": inst["exchangeSegment"],
        "instrument": inst["instrument"],
        "interval": "5",
        "oi": False,
        "fromDate": start_dt.strftime("%Y-%m-%d"),
        "toDate": (now_ist + timedelta(days=1)).strftime("%Y-%m-%d"),
    }
    for attempt in range(4):
        resp = requests.post(f"{DHAN_BASE_URL}/charts/intraday", headers=dhan_headers(), json=body, timeout=25)
        if resp.status_code == 429:
            time.sleep(1.5 * (attempt + 1))
            continue
        if resp.status_code == 200:
            df = parse_dhan_candles(resp.json())
            if df.empty:
                return df
            mins = df["datetime"].dt.hour * 60 + df["datetime"].dt.minute
            return df[(mins >= 9 * 60 + 15) & (mins <= 15 * 60 + 29)].reset_index(drop=True)
        break
    return pd.DataFrame()


def fetch_dhan_daily(inst: dict, days_back: int = 240) -> pd.DataFrame:
    now_ist = datetime.now(IST)
    start_dt = now_ist - timedelta(days=days_back)
    body = {
        "securityId": str(inst["securityId"]),
        "exchangeSegment": inst["exchangeSegment"],
        "instrument": inst["instrument"],
        "expiryCode": 0,
        "fromDate": start_dt.strftime("%Y-%m-%d"),
        "toDate": now_ist.strftime("%Y-%m-%d"),
    }
    resp = requests.post(f"{DHAN_BASE_URL}/charts/historical", headers=dhan_headers(), json=body, timeout=25)
    if resp.status_code != 200:
        return pd.DataFrame()
    return parse_dhan_candles(resp.json())


def daily_to_weekly(daily_df: pd.DataFrame) -> pd.DataFrame:
    d = daily_df.copy()
    d["datetime"] = pd.to_datetime(d["datetime"])
    d = d.set_index("datetime").sort_index()
    w = d.resample("W-FRI").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }).dropna(subset=["open", "high", "low", "close"])
    return w.reset_index()
