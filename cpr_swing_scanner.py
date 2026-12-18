from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

Direction = Literal["CE", "PE", "NEUTRAL"]
Status = Literal["Strong", "Watch", "Reject"]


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
    return CPRLevels(pivot=pivot, tc=top, bc=bot, width_pct=width_pct)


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
    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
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
    d_prev = daily_df.iloc[-2]
    w_prev = weekly_df.iloc[-2]

    w_cpr = compute_cpr(w_prev["high"], w_prev["low"], w_prev["close"])
    d_cpr = compute_cpr(d_prev["high"], d_prev["low"], d_prev["close"])

    d_ema21 = ema(daily_df["close"], 21).iloc[-1]
    d_ema50 = ema(daily_df["close"], 50).iloc[-1]
    d_rsi = rsi(daily_df["close"], 14).iloc[-1]
    d_adx_s = adx(daily_df, 14)
    d_adx_rising = bool(d_adx_s.iloc[-1] > d_adx_s.iloc[-2] and d_adx_s.iloc[-1] >= 20)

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

    # 100-point scoring model from the CPR Swing strategy
    pts_wcpr = 15 if (direction == "CE" and spot > w_cpr.tc) or (direction == "PE" and spot < w_cpr.bc) else 0
    pts_dcpr = 15 if (direction == "CE" and spot > d_cpr.tc) or (direction == "PE" and spot < d_cpr.bc) else 0
    pts_dema = 10 if (direction == "CE" and spot > d_ema21 > d_ema50) or (direction == "PE" and spot < d_ema21 < d_ema50) else 0
    pts_rsi_adx = 10 if d_adx_rising and ((direction == "CE" and 55 <= d_rsi <= 75) or (direction == "PE" and 25 <= d_rsi <= 45)) else 0
    pts_sector = 10 if (direction == "CE" and sector_bull) or (direction == "PE" and sector_bear) else 0
    pts_rs = 10 if rel_strength_ok else 0

    vol_avg = daily_df["volume"].rolling(20).mean().iloc[-1]
    pts_vol = 10 if (vol_avg > 0 and d_last["volume"] >= 1.2 * vol_avg) else 0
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

    # 5m confirmation check (EMA 9/21 + VWAP + close)
    m5_ema9 = ema(m5_df["close"], 9).iloc[-1]
    m5_ema21 = ema(m5_df["close"], 21).iloc[-1]
    tp_m5 = (m5_df["high"] + m5_df["low"] + m5_df["close"]) / 3.0
    vwap_m5 = (tp_m5 * m5_df["volume"]).cumsum() / m5_df["volume"].cumsum().replace(0, np.nan)
    m5_last = m5_df.iloc[-1]

    if direction == "CE":
        entry_5m_ready = bool(m5_last["close"] > m5_ema9 > m5_ema21 and m5_last["close"] > vwap_m5.iloc[-1])
        sl_dist = max(spot * 0.015, float((daily_df["high"] - daily_df["low"]).rolling(14).mean().iloc[-1]))
        sl = round(spot - sl_dist, 2)
        t1 = round(spot + 2 * sl_dist, 2)
        t2 = round(spot + 3 * sl_dist, 2)
    elif direction == "PE":
        entry_5m_ready = bool(m5_last["close"] < m5_ema9 < m5_ema21 and m5_last["close"] < vwap_m5.iloc[-1])
        sl_dist = max(spot * 0.015, float((daily_df["high"] - daily_df["low"]).rolling(14).mean().iloc[-1]))
        sl = round(spot + sl_dist, 2)
        t1 = round(spot - 2 * sl_dist, 2)
        t2 = round(spot - 3 * sl_dist, 2)
    else:
        entry_5m_ready = False
        sl = t1 = t2 = spot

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

    # Replace with Dhan/broker historical loader when DHAN_ACCESS_TOKEN is wired
    universe = [
        ("RELIANCE", "Energy", 101, 1320.0, 0.0022, True, False, True, True, True, False),
        ("ICICIBANK", "Banking", 202, 1285.0, 0.0019, True, False, True, True, True, False),
        ("INFY", "IT", 303, 1840.0, -0.0020, False, True, True, True, True, False),
        ("TATAMOTORS", "Auto", 404, 965.0, 0.0005, True, False, False, False, True, False),
        ("SBIN", "Banking", 505, 845.0, 0.0011, True, False, True, False, False, True),
    ]

    results = []
    for sym, sec, seed, px, drift, sb, sbear, rs, h1, liq, ev in universe:
        d_df = _synthetic_series(seed, px, drift, 90)
        w_df = _synthetic_series(seed + 10, px, drift * 2.5, 20)
        m5_df = _synthetic_series(seed + 20, px, drift * 0.25, 75)
        res = score_stock(sym, sec, d_df, w_df, m5_df, sb, sbear, rs, h1, liq, ev)
        results.append(asdict(res))

    results.sort(key=lambda r: r["score"], reverse=True)
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "holding_window_days": "1-3",
        "max_positions": 2,
        "candidates": results,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
