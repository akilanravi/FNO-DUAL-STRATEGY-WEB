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

Direction = Literal["CE", "PE", "NEUTRAL"]
Status = Literal["Strong", "Watch", "Reject"]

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
        "open": np.array(payload_json.get("open", []), dtype=float),
        "high": np.array(payload_json.get("high", []), dtype=float),
        "low": np.array(payload_json.get("low", []), dtype=float),
        "close": np.array(payload_json.get("close", []), dtype=float),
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
        try:
            resp = requests.post(
                f"{DHAN_BASE_URL}/charts/intraday",
                headers=dhan_headers(),
                json=body,
                timeout=25,
            )
        except Exception as exc:
            print(f"[WARN] {inst['symbol']} 5m request error: {exc}")
            return pd.DataFrame()

        if resp.status_code == 429:
            time.sleep(1.5 * (attempt + 1))
            continue
        if resp.status_code == 200:
            df = parse_dhan_candles(resp.json())
            if df.empty:
                return df
            mins = df["datetime"].dt.hour * 60 + df["datetime"].dt.minute
            return df[(mins >= 9 * 60 + 15) & (mins <= 15 * 60 + 29)].reset_index(drop=True)
        print(f"[WARN] {inst['symbol']} 5m HTTP {resp.status_code}: {resp.text[:200]}")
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
    try:
        resp = requests.post(
            f"{DHAN_BASE_URL}/charts/historical",
            headers=dhan_headers(),
            json=body,
            timeout=25,
        )
    except Exception as exc:
        print(f"[WARN] {inst['symbol']} daily request error: {exc}")
        return pd.DataFrame()

    if resp.status_code != 200:
        print(f"[WARN] {inst['symbol']} daily HTTP {resp.status_code}: {resp.text[:200]}")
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


@dataclass
class CPRLevels:
    pivot: float
    tc: float
    bc: float
    width_pct: float

    @property
    def is_narrow(self) -> bool:
        return self.width_pct <= 0.35

    @property
    def is_wide(self) -> bool:
        return self.width_pct >= 0.85


def compute_cpr(high: float, low: float, close: float) -> CPRLevels:
    pivot = (high + low + close) / 3.0
    bc = (high + low) / 2.0
    tc = (pivot - bc) + pivot
    top = max(tc, bc)
    bot = min(tc, bc)
    width_pct = ((top - bot) / max(close, 1e-9)) * 100.0
    return CPRLevels(pivot=round(pivot, 2), tc=round(top, 2), bc=round(bot, 2), width_pct=round(width_pct, 3))


def ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False).mean()


def rsi(series: pd.Series, length: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(length).mean()
    loss = (-delta.clip(upper=0)).rolling(length).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def adx(df: pd.DataFrame, length: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    plus_dm = high.diff().clip(lower=0)
    minus_dm = (-low.diff()).clip(lower=0)
    plus_dm[plus_dm < minus_dm] = 0
    minus_dm[minus_dm <= plus_dm] = 0

    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(length).mean()
    plus_di = 100.0 * (plus_dm.rolling(length).mean() / atr.replace(0, np.nan))
    minus_di = 100.0 * (minus_dm.rolling(length).mean() / atr.replace(0, np.nan))
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.rolling(length).mean()


@dataclass
class CandidateResult:
    symbol: str
    sector: str
    direction: Direction
    score: int
    status: Status
    hard_reject_reasons: list[str]
    weekly_cpr: dict
    daily_cpr: dict
    entry_5m_ready: bool
    spot: float
    suggested_sl: float
    target_1_2r: float
    target_1_3r: float
    max_hold_days: int = 3
    breakdown: dict[str, int] | None = None


def score_stock(
    symbol: str,
    sector: str,
    daily_df: pd.DataFrame,
    weekly_df: pd.DataFrame,
    m5_df: pd.DataFrame,
    sector_bull: bool,
    sector_bear: bool,
    rel_strength_ok: bool,
    h1_aligned: bool,
    option_liquid: bool,
    event_risk: bool,
) -> CandidateResult:
    d_last = daily_df.iloc[-1]
    d_prev = daily_df.iloc[-2] if len(daily_df) >= 2 else d_last
    w_prev = weekly_df.iloc[-2] if len(weekly_df) >= 2 else weekly_df.iloc[-1]

    w_cpr = compute_cpr(float(w_prev["high"]), float(w_prev["low"]), float(w_prev["close"]))
    d_cpr = compute_cpr(float(d_prev["high"]), float(d_prev["low"]), float(d_prev["close"]))

    d_ema21 = float(ema(daily_df["close"], 21).iloc[-1])
    d_ema50 = float(ema(daily_df["close"], 50).iloc[-1])
    d_rsi_val = rsi(daily_df["close"], 14).iloc[-1]
    d_rsi = float(d_rsi_val) if pd.notna(d_rsi_val) else 50.0
    d_adx_s = adx(daily_df, 14)
    d_adx_rising = bool(
        len(d_adx_s) >= 2
        and pd.notna(d_adx_s.iloc[-1])
        and pd.notna(d_adx_s.iloc[-2])
        and d_adx_s.iloc[-1] > d_adx_s.iloc[-2]
        and d_adx_s.iloc[-1] >= 20
    )

    spot = float(d_last["close"])
    bull_bias = (spot > w_cpr.tc) and (spot > d_cpr.tc) and (d_ema21 > d_ema50)
    bear_bias = (spot < w_cpr.bc) and (spot < d_cpr.bc) and (d_ema21 < d_ema50)

    direction: Direction = "CE" if bull_bias else ("PE" if bear_bias else "NEUTRAL")

    rejects: list[str] = []
    if direction == "NEUTRAL":
        rejects.append("Weekly/Daily trend or CPR conflict")
    if d_cpr.is_wide and (d_cpr.bc <= spot <= d_cpr.tc):
        rejects.append("Trapped inside wide Daily CPR")
    if not option_liquid:
        rejects.append("Poor F&O option liquidity")
    if event_risk:
        rejects.append("Upcoming results/event risk")

    pts_wcpr = 15 if (direction == "CE" and spot > w_cpr.tc) or (direction == "PE" and spot < w_cpr.bc) else 0
    pts_dcpr = 15 if (direction == "CE" and spot > d_cpr.tc) or (direction == "PE" and spot < d_cpr.bc) else 0
    pts_dema = 10 if (direction == "CE" and spot > d_ema21 > d_ema50) or (direction == "PE" and spot < d_ema21 < d_ema50) else 0
    pts_rsi_adx = 10 if d_adx_rising and ((direction == "CE" and 55 <= d_rsi <= 75) or (direction == "PE" and 25 <= d_rsi <= 45)) else 0
    pts_sector = 10 if (direction == "CE" and sector_bull) or (direction == "PE" and sector_bear) else 0
    pts_rs = 10 if rel_strength_ok else 0

    vol_avg = daily_df["volume"].rolling(20).mean().iloc[-1]
    pts_vol = 10 if (pd.notna(vol_avg) and vol_avg > 0 and d_last["volume"] >= 1.2 * vol_avg) else 0
    pts_h1 = 10 if h1_aligned else 0
    pts_liq = 10 if option_liquid else 0

    breakdown = {
        "weekly_cpr": pts_wcpr,
        "daily_cpr": pts_dcpr,
        "daily_ema": pts_dema,
        "daily_rsi_adx": pts_rsi_adx,
        "sector": pts_sector,
        "relative_strength": pts_rs,
        "volume": pts_vol,
        "h1_structure": pts_h1,
        "option_liquidity": pts_liq,
    }
    total_score = sum(breakdown.values())

    m5_ema9 = float(ema(m5_df["close"], 9).iloc[-1])
    m5_ema21 = float(ema(m5_df["close"], 21).iloc[-1])
    tp_m5 = (m5_df["high"] + m5_df["low"] + m5_df["close"]) / 3.0
    vol_cum = m5_df["volume"].cumsum().replace(0, np.nan)
    vwap_m5 = (tp_m5 * m5_df["volume"]).cumsum() / vol_cum
    m5_last = m5_df.iloc[-1]
    vwap_val = float(vwap_m5.iloc[-1]) if pd.notna(vwap_m5.iloc[-1]) else spot

    atr_d_val = (daily_df["high"] - daily_df["low"]).rolling(14).mean().iloc[-1]
    sl_dist = max(spot * 0.015, float(atr_d_val) if pd.notna(atr_d_val) else spot * 0.015)

    if direction == "CE":
        entry_5m_ready = bool(m5_last["close"] > m5_ema9 > m5_ema21 and m5_last["close"] > vwap_val)
        sl = round(spot - sl_dist, 2)
        t1 = round(spot + 2 * sl_dist, 2)
        t2 = round(spot + 3 * sl_dist, 2)
    elif direction == "PE":
        entry_5m_ready = bool(m5_last["close"] < m5_ema9 < m5_ema21 and m5_last["close"] < vwap_val)
        sl = round(spot + sl_dist, 2)
        t1 = round(spot - 2 * sl_dist, 2)
        t2 = round(spot - 3 * sl_dist, 2)
    else:
        entry_5m_ready = False
        sl = t1 = t2 = round(spot, 2)

    if rejects or total_score < 70:
        status: Status = "Reject"
    elif total_score >= 80:
        status = "Strong"
    else:
        status = "Watch"

    return CandidateResult(
        symbol=symbol,
        sector=sector,
        direction=direction,
        score=total_score,
        status=status,
        hard_reject_reasons=rejects,
        weekly_cpr=asdict(w_cpr),
        daily_cpr=asdict(d_cpr),
        entry_5m_ready=entry_5m_ready,
        spot=round(spot, 2),
        suggested_sl=sl,
        target_1_2r=t1,
        target_1_3r=t2,
        breakdown=breakdown,
    )


def _synthetic_series(seed: int, base: float, drift: float, n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(drift, 0.012, size=n)
    closes = base * np.cumprod(1 + rets)
    highs = closes * (1 + rng.uniform(0.003, 0.015, size=n))
    lows = closes * (1 - rng.uniform(0.003, 0.015, size=n))
    opens = np.roll(closes, 1)
    opens[0] = base
    vols = rng.integers(800_000, 3_500_000, size=n)
    return pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="intraday")
    parser.add_argument("--out", default="data/cpr_swing_scanner.json")
    args = parser.parse_args()

    # Add more NSE F&O instruments here with valid Dhan securityId values
    instruments = [
        {"symbol": "RELIANCE", "sector": "Energy", "securityId": "2885", "exchangeSegment": "NSE_EQ", "instrument": "EQUITY"},
        {"symbol": "ICICIBANK", "sector": "Banking", "securityId": "4963", "exchangeSegment": "NSE_EQ", "instrument": "EQUITY"},
        {"symbol": "INFY", "sector": "IT", "securityId": "1594", "exchangeSegment": "NSE_EQ", "instrument": "EQUITY"},
    ]

    use_dhan = bool(DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN)
    data_source = "dhan_live" if use_dhan else "synthetic_fallback"
    results = []

    for idx, inst in enumerate(instruments):
        d_df = fetch_dhan_daily(inst) if use_dhan else pd.DataFrame()
        m5_df = fetch_dhan_5m(inst) if use_dhan else pd.DataFrame()

        if d_df.empty or len(d_df) < 55 or m5_df.empty:
            data_source = "synthetic_fallback"
            d_df = _synthetic_series(100 + idx, 1000.0 + idx * 250, 0.0015 if idx != 2 else -0.0015, 90)
            w_df = _synthetic_series(200 + idx, 1000.0 + idx * 250, 0.0025 if idx != 2 else -0.0025, 20)
            m5_df = _synthetic_series(300 + idx, 1000.0 + idx * 250, 0.0004 if idx != 2 else -0.0004, 75)
        else:
            w_df = daily_to_weekly(d_df)

        time.sleep(0.3)
        res = score_stock(
            symbol=inst["symbol"],
            sector=inst["sector"],
            daily_df=d_df,
            weekly_df=w_df,
            m5_df=m5_df,
            sector_bull=(idx != 2),
            sector_bear=(idx == 2),
            rel_strength_ok=True,
            h1_aligned=True,
            option_liquid=True,
            event_risk=False,
        )
        results.append(asdict(res))

    results.sort(key=lambda r: r["score"], reverse=True)
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "data_source": data_source,
        "holding_window_days": "1-3",
        "max_positions": "ALL",
        "candidates": results,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} ({len(results)} candidates, source={data_source})")


if __name__ == "__main__":
    main()
