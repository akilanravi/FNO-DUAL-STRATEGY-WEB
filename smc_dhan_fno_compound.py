import io
import json
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from dhanhq import DhanContext, dhanhq

# ==============================================================================
# CAPITAL & COMPOUNDING SETTINGS (₹1,00,000 START)
# ==============================================================================
INITIAL_CAPITAL = float(os.getenv("SMC_INITIAL_CAPITAL", "100000"))
RISK_PER_TRADE_PCT = float(os.getenv("SMC_RISK_PCT", "1.0"))  # 1% of current equity
MAX_RISK_PER_TRADE_RS = 5000.0
SLIPPAGE_PCT = float(os.getenv("SMC_SLIPPAGE_PCT", "0.05"))  # Realistic friction per side

# ==============================================================================
# UNIVERSE & SCAN SETTINGS
# ==============================================================================
RUN_MODE = os.getenv("SMC_RUN_MODE", "LIVE").upper()  # "LIVE" or "BACKTEST_1Y"
TIMEFRAME = int(os.getenv("SMC_TIMEFRAME", "5"))       # 1, 5, 15, 25, 60
CHUNK_DAYS = 25
MAX_FNO_STOCKS = int(os.getenv("SMC_MAX_FNO_STOCKS", "210"))
API_SLEEP_SEC = float(os.getenv("SMC_API_SLEEP", "0.45"))

PIVOT_L = 3
PIVOT_R = 3
ATR_LEN = 14
MIN_FVG_ATR = 0.25
MAX_OB_ATR = 2.0
SL_BUFFER_ATR = 0.15
MAX_ZONE_AGE = 30
RR_TARGET = 2.5
ENTRY_VARIANT = os.getenv("SMC_ENTRY_VARIANT", "EDGE").upper()  # EDGE | MID | CONFIRM

INDEX_SEEDS = [
    {"symbol": "NIFTY", "security_id": "13", "exchange_segment": "IDX_I", "instrument_type": "INDEX"},
    {"symbol": "BANKNIFTY", "security_id": "25", "exchange_segment": "IDX_I", "instrument_type": "INDEX"},
    {"symbol": "FINNIFTY", "security_id": "27", "exchange_segment": "IDX_I", "instrument_type": "INDEX"},
    {"symbol": "MIDCPNIFTY", "security_id": "442", "exchange_segment": "IDX_I", "instrument_type": "INDEX"},
]

SCRIP_MASTER_URL = "https://images.dhan.co/api-data/api-scrip-master.csv"
OUTPUT_PATH = Path("data/smc_signals.json")
DHAN_CLIENT_ID = os.getenv("DHAN_CLIENT_ID", "")
DHAN_ACCESS_TOKEN = os.getenv("DHAN_ACCESS_TOKEN", "")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")


@dataclass
class TradeRecord:
    symbol: str
    zone_type: str
    direction: str
    entry_price: float
    sl: float
    tp: float
    qty: int
    risk_rs: float
    pnl_rs: float
    capital_after: float
    entry_time: str
    exit_time: str
    outcome: str  # WIN | LOSS | OPEN
    r_multiple: float
    sweep_confirmed: bool


@dataclass
class ArmedSignal:
    symbol: str
    zone_type: str
    direction: str
    top: float
    bottom: float
    mid: float
    entry_ref: float
    sl: float
    tp: float
    suggested_qty: int
    risk_rs: float
    created_time: str
    sweep_confirmed: bool


def load_all_fno_instruments() -> List[Dict[str, str]]:
    """Loads indices + NSE equity scrips tagged for F&O from Dhan's master CSV."""
    instruments: List[Dict[str, str]] = list(INDEX_SEEDS)
    try:
        resp = requests.get(SCRIP_MASTER_URL, timeout=25)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text), low_memory=False)

        nse_eq = df[
            (df.get("SEM_EXM_EXCH_ID") == "NSE")
            & (df.get("SEM_INSTRUMENT_NAME").isin(["EQUITY", "EQ"]))
        ].copy()

        # Filter F&O eligible rows when column exists
        fno_col = next((c for c in ["SEM_FNO_FLAG", "FNO_FLAG", "MTF_LEVERAGE"] if c in nse_eq.columns), None)
        if fno_col == "SEM_FNO_FLAG" or fno_col == "FNO_FLAG":
            nse_eq = nse_eq[nse_eq[fno_col].astype(str).str.upper().isin(["Y", "YES", "TRUE", "1"])]

        symbol_col = "SEM_TRADING_SYMBOL" if "SEM_TRADING_SYMBOL" in nse_eq.columns else "SM_SYMBOL_NAME"
        for _, row in nse_eq.head(MAX_FNO_STOCKS).iterrows():
            instruments.append({
                "symbol": str(row[symbol_col]).strip(),
                "security_id": str(row["SEM_SMST_SECURITY_ID"]).strip(),
                "exchange_segment": "NSE_EQ",
                "instrument_type": "EQUITY",
            })
    except Exception as exc:
        print(f"Warning: Could not fetch full F&O master list ({exc}). Using index seeds + core sample.")
        instruments.extend([
            {"symbol": "RELIANCE", "security_id": "2885", "exchange_segment": "NSE_EQ", "instrument_type": "EQUITY"},
            {"symbol": "HDFCBANK", "security_id": "1333", "exchange_segment": "NSE_EQ", "instrument_type": "EQUITY"},
            {"symbol": "ICICIBANK", "security_id": "4963", "exchange_segment": "NSE_EQ", "instrument_type": "EQUITY"},
            {"symbol": "INFY", "security_id": "1594", "exchange_segment": "NSE_EQ", "instrument_type": "EQUITY"},
        ])
    return instruments


def get_dhan_client() -> dhanhq:
    if not DHAN_CLIENT_ID or not DHAN_ACCESS_TOKEN:
        raise ValueError("Missing DHAN_CLIENT_ID or DHAN_ACCESS_TOKEN.")
    return dhanhq(DhanContext(DHAN_CLIENT_ID, DHAN_ACCESS_TOKEN))


def fetch_dhan_candles(dhan: dhanhq, inst: Dict[str, str], days: int, interval: int) -> pd.DataFrame:
    end_dt = datetime.now()
    start_dt = end_dt - timedelta(days=days)
    cur = start_dt
    chunks: List[pd.DataFrame] = []

    while cur < end_dt:
        nxt = min(cur + timedelta(days=CHUNK_DAYS), end_dt)
        try:
            resp = dhan.intraday_minute_data(
                security_id=inst["security_id"],
                exchange_segment=inst["exchange_segment"],
                instrument_type=inst["instrument_type"],
                from_date=cur.strftime("%Y-%m-%d"),
                to_date=nxt.strftime("%Y-%m-%d"),
                interval=interval,
            )
            data = resp.get("data", {}) if isinstance(resp, dict) else {}
            if data and data.get("timestamp"):
                chunks.append(pd.DataFrame({
                    "Open": data["open"],
                    "High": data["high"],
                    "Low": data["low"],
                    "Close": data["close"],
                    "Volume": data.get("volume", [0] * len(data["timestamp"])),
                    "Timestamp": data["timestamp"],
                }))
        except Exception as exc:
            print(f"[{inst['symbol']}] {cur.date()}..{nxt.date()} error: {exc}")
        cur = nxt + timedelta(days=1)
        time.sleep(API_SLEEP_SEC)

    if not chunks:
        return pd.DataFrame()

    df = pd.concat(chunks, ignore_index=True)
    df["Datetime"] = pd.to_datetime(df["Timestamp"], unit="s", utc=True).dt.tz_convert("Asia/Kolkata")
    return df.drop_duplicates(subset=["Timestamp"]).sort_values("Datetime").set_index("Datetime")[
        ["Open", "High", "Low", "Close", "Volume"]
    ]


def compute_atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    prev_c = df["Close"].shift(1)
    tr = pd.concat(
        [(df["High"] - df["Low"]), (df["High"] - prev_c).abs(), (df["Low"] - prev_c).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(length).mean()


def detect_fvg(df: pd.DataFrame, i: int, direction: str, atr: float) -> Optional[Tuple[float, float]]:
    if i < 2 or atr <= 0:
        return None
    if direction == "LONG" and df["Low"].iloc[i] > df["High"].iloc[i - 2]:
        gap = float(df["Low"].iloc[i] - df["High"].iloc[i - 2])
        if gap >= MIN_FVG_ATR * atr:
            return float(df["Low"].iloc[i]), float(df["High"].iloc[i - 2])
    if direction == "SHORT" and df["High"].iloc[i] < df["Low"].iloc[i - 2]:
        gap = float(df["Low"].iloc[i - 2] - df["High"].iloc[i])
        if gap >= MIN_FVG_ATR * atr:
            return float(df["Low"].iloc[i - 2]), float(df["High"].iloc[i])
    return None


def detect_ob(df: pd.DataFrame, i: int, direction: str, atr: float, lookback: int = 10) -> Optional[Tuple[float, float]]:
    if i < lookback + 1 or atr <= 0:
        return None
    for b in range(i - 1, max(i - lookback - 1, -1), -1):
        o, c = float(df["Open"].iloc[b]), float(df["Close"].iloc[b])
        h, l = float(df["High"].iloc[b]), float(df["Low"].iloc[b])
        if (h - l) <= 0 or (h - l) > MAX_OB_ATR * atr:
            continue
        if direction == "LONG" and c < o:
            return h, l
        if direction == "SHORT" and c > o:
            return h, l
    return None


def extract_raw_events(symbol: str, df: pd.DataFrame) -> Tuple[List[dict], List[dict]]:
    """Extracts chronological trade events and currently armed setups from a symbol's OHLCV."""
    if df.empty or len(df) < max(60, ATR_LEN + PIVOT_L + PIVOT_R + 5):
        return [], []

    df = df.copy()
    df["ATR"] = compute_atr(df, ATR_LEN)

    last_sh = last_sl = prev_sh = prev_sl = None
    armed: List[dict] = []
    raw_trades: List[dict] = []
    open_pos: Optional[dict] = None

    for i in range(PIVOT_L + PIVOT_R, len(df)):
        p = i - PIVOT_R
        if df["High"].iloc[p] == df["High"].iloc[p - PIVOT_L : p + PIVOT_R + 1].max():
            prev_sh, last_sh = last_sh, float(df["High"].iloc[p])
        if df["Low"].iloc[p] == df["Low"].iloc[p - PIVOT_L : p + PIVOT_R + 1].min():
            prev_sl, last_sl = last_sl, float(df["Low"].iloc[p])

        o, h, l, c = float(df["Open"].iloc[i]), float(df["High"].iloc[i]), float(df["Low"].iloc[i]), float(df["Close"].iloc[i])
        atr = float(df["ATR"].iloc[i]) if not np.isnan(df["ATR"].iloc[i]) else 0.0
        ts = df.index[i].isoformat()

        if open_pos is not None:
            if open_pos["direction"] == "LONG":
                if l <= open_pos["sl"]:
                    open_pos.update({"outcome": "LOSS", "r_multiple": -1.0, "exit_time": ts})
                    raw_trades.append(open_pos)
                    open_pos = None
                elif h >= open_pos["tp"]:
                    open_pos.update({"outcome": "WIN", "r_multiple": RR_TARGET, "exit_time": ts})
                    raw_trades.append(open_pos)
                    open_pos = None
            else:
                if h >= open_pos["sl"]:
                    open_pos.update({"outcome": "LOSS", "r_multiple": -1.0, "exit_time": ts})
                    raw_trades.append(open_pos)
                    open_pos = None
                elif l <= open_pos["tp"]:
                    open_pos.update({"outcome": "WIN", "r_multiple": RR_TARGET, "exit_time": ts})
                    raw_trades.append(open_pos)
                    open_pos = None
            continue

        kept: List[dict] = []
        for z in armed:
            if (i - z["created_idx"]) > MAX_ZONE_AGE:
                continue
            if z["direction"] == "LONG" and c < z["bottom"]:
                continue
            if z["direction"] == "SHORT" and c > z["top"]:
                continue

            hit = False
            fill = z["top"] if z["direction"] == "LONG" else z["bottom"]
            if ENTRY_VARIANT == "MID":
                fill = z["mid"]
                hit = (z["direction"] == "LONG" and l <= z["mid"]) or (z["direction"] == "SHORT" and h >= z["mid"])
            elif ENTRY_VARIANT == "CONFIRM":
                if z["direction"] == "LONG" and l <= z["top"] and c > z["top"] and c > o:
                    hit, fill = True, c
                elif z["direction"] == "SHORT" and h >= z["bottom"] and c < z["bottom"] and c < o:
                    hit, fill = True, c
            else:
                hit = (z["direction"] == "LONG" and l <= z["top"]) or (z["direction"] == "SHORT" and h >= z["bottom"])

            if hit and open_pos is None:
                slip = fill * (SLIPPAGE_PCT / 100.0)
                adj_entry = fill + slip if z["direction"] == "LONG" else fill - slip
                sl_dist = abs(adj_entry - z["sl"])
                if sl_dist > 0:
                    tp_price = adj_entry + RR_TARGET * sl_dist if z["direction"] == "LONG" else adj_entry - RR_TARGET * sl_dist
                    open_pos = {
                        "symbol": symbol,
                        "zone_type": z["zone_type"],
                        "direction": z["direction"],
                        "entry_price": round(adj_entry, 2),
                        "sl": z["sl"],
                        "tp": round(tp_price, 2),
                        "sl_dist": sl_dist,
                        "entry_time": ts,
                        "exit_time": ts,
                        "outcome": "OPEN",
                        "r_multiple": 0.0,
                        "sweep_confirmed": z["sweep_confirmed"],
                    }
                continue

            kept.append(z)
        armed = kept

        if last_sh is None or last_sl is None or atr <= 0:
            continue

        if c > last_sh and float(df["Close"].iloc[i - 1]) <= last_sh:
            sweep = prev_sl is not None and float(df["Low"].iloc[max(0, i - 15) : i].min()) < prev_sl
            bounds = detect_fvg(df, i, "LONG", atr) or detect_ob(df, i, "LONG", atr)
            if bounds:
                top, bottom = bounds
                sl = round(bottom - SL_BUFFER_ATR * atr, 2)
                mid = round((top + bottom) / 2.0, 2)
                armed.append({
                    "symbol": symbol,
                    "zone_type": "FVG" if detect_fvg(df, i, "LONG", atr) else "OB",
                    "direction": "LONG",
                    "top": round(top, 2),
                    "bottom": round(bottom, 2),
                    "mid": mid,
                    "sl": sl,
                    "created_idx": i,
                    "created_time": ts,
                    "sweep_confirmed": sweep,
                })
        elif c < last_sl and float(df["Close"].iloc[i - 1]) >= last_sl:
            sweep = prev_sh is not None and float(df["High"].iloc[max(0, i - 15) : i].max()) > prev_sh
            bounds = detect_fvg(df, i, "SHORT", atr) or detect_ob(df, i, "SHORT", atr)
            if bounds:
                top, bottom = bounds
                sl = round(top + SL_BUFFER_ATR * atr, 2)
                mid = round((top + bottom) / 2.0, 2)
                armed.append({
                    "symbol": symbol,
                    "zone_type": "FVG" if detect_fvg(df, i, "SHORT", atr) else "OB",
                    "direction": "SHORT",
                    "top": round(top, 2),
                    "bottom": round(bottom, 2),
                    "mid": mid,
                    "sl": sl,
                    "created_idx": i,
                    "created_time": ts,
                    "sweep_confirmed": sweep,
                })

    return armed, raw_trades


def apply_compounding(raw_trades: List[dict], start_capital: float) -> Tuple[List[TradeRecord], float, float]:
    """Chronologically compounds capital from ₹1,00,000 using % risk per trade."""
    capital = start_capital
    peak = start_capital
    max_dd_pct = 0.0
    records: List[TradeRecord] = []

    ordered = sorted(raw_trades, key=lambda x: x["entry_time"])
    for t in ordered:
        risk_budget = min(capital * (RISK_PER_TRADE_PCT / 100.0), MAX_RISK_PER_TRADE_RS)
        risk_budget = max(risk_budget, 0.0)
        sl_dist = max(t.get("sl_dist", 0.01), 0.01)
        qty = max(1, int(risk_budget / sl_dist)) if risk_budget > 0 else 1
        actual_risk = round(qty * sl_dist, 2)

        pnl_rs = round(actual_risk * t["r_multiple"], 2) if t["outcome"] in ("WIN", "LOSS") else 0.0
        capital = round(max(0.0, capital + pnl_rs), 2)
        peak = max(peak, capital)
        if peak > 0:
            max_dd_pct = max(max_dd_pct, ((peak - capital) / peak) * 100.0)

        records.append(TradeRecord(
            symbol=t["symbol"],
            zone_type=t["zone_type"],
            direction=t["direction"],
            entry_price=t["entry_price"],
            sl=t["sl"],
            tp=t["tp"],
            qty=qty,
            risk_rs=actual_risk,
            pnl_rs=pnl_rs,
            capital_after=capital,
            entry_time=t["entry_time"],
            exit_time=t["exit_time"],
            outcome=t["outcome"],
            r_multiple=t["r_multiple"],
            sweep_confirmed=t["sweep_confirmed"],
        ))

    return records, capital, round(max_dd_pct, 2)


def send_telegram(msg: str) -> None:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID, "text": msg, "parse_mode": "HTML"},
            timeout=10,
        )
    except Exception as exc:
        print(f"Telegram error: {exc}")


def main() -> None:
    dhan = get_dhan_client()
    universe = load_all_fno_instruments()
    days = 365 if RUN_MODE == "BACKTEST_1Y" else 10

    all_armed: List[ArmedSignal] = []
    all_raw_trades: List[dict] = []

    print(f"Running DhanHQ SMC in {RUN_MODE} mode across {len(universe)} F&O/Index instruments ({days}d, {TIMEFRAME}m)...")
    for inst in universe:
        df = fetch_dhan_candles(dhan, inst, days=days, interval=TIMEFRAME)
        armed, raw = extract_raw_events(inst["symbol"], df)
        all_raw_trades.extend(raw)
        for z in armed:
            entry_ref = z["mid"] if ENTRY_VARIANT == "MID" else (z["top"] if z["direction"] == "LONG" else z["bottom"])
            risk_budget = min(INITIAL_CAPITAL * (RISK_PER_TRADE_PCT / 100.0), MAX_RISK_PER_TRADE_RS)
            sl_dist = max(abs(entry_ref - z["sl"]), 0.01)
            all_armed.append(ArmedSignal(
                symbol=z["symbol"],
                zone_type=z["zone_type"],
                direction=z["direction"],
                top=z["top"],
                bottom=z["bottom"],
                mid=z["mid"],
                entry_ref=round(entry_ref, 2),
                sl=z["sl"],
                tp=z["tp"] if "tp" in z else round(entry_ref + RR_TARGET * sl_dist if z["direction"] == "LONG" else entry_ref - RR_TARGET * sl_dist, 2),
                suggested_qty=max(1, int(risk_budget / sl_dist)),
                risk_rs=round(risk_budget, 2),
                created_time=z["created_time"],
                sweep_confirmed=z["sweep_confirmed"],
            ))

    compounded_trades, final_capital, max_dd_pct = apply_compounding(all_raw_trades, INITIAL_CAPITAL)
    closed = [t for t in compounded_trades if t.outcome in ("WIN", "LOSS")]
    wins = sum(1 for t in closed if t.outcome == "WIN")
    win_rate = round((wins / len(closed)) * 100, 1) if closed else 0.0
    net_r = round(sum(t.r_multiple for t in closed), 2)

    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "run_mode": RUN_MODE,
        "capital": {
            "initial": INITIAL_CAPITAL,
            "final": final_capital,
            "net_pnl_rs": round(final_capital - INITIAL_CAPITAL, 2),
            "return_pct": round(((final_capital - INITIAL_CAPITAL) / INITIAL_CAPITAL) * 100, 2) if INITIAL_CAPITAL > 0 else 0.0,
            "max_drawdown_pct": max_dd_pct,
            "risk_per_trade_pct": RISK_PER_TRADE_PCT,
        },
        "stats": {
            "instruments_scanned": len(universe),
            "closed_trades": len(closed),
            "wins": wins,
            "losses": len(closed) - wins,
            "win_rate": win_rate,
            "net_r": net_r,
            "armed_count": len(all_armed),
        },
        "armed_zones": [asdict(a) for a in sorted(all_armed, key=lambda x: x.created_time, reverse=True)][:100],
        "trades": [asdict(t) for t in reversed(compounded_trades)][:200],
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Done. Start: ₹{INITIAL_CAPITAL} -> End: ₹{final_capital} | Trades: {len(closed)} | Win%: {win_rate}%")

    if all_armed and RUN_MODE == "LIVE":
        top_lines = [f"<b>DhanHQ F&O SMC Live ({TIMEFRAME}m)</b> | Cap: ₹{final_capital:,.0f}"]
        for s in all_armed[:5]:
            top_lines.append(
                f"• <b>{s.symbol}</b> {s.direction} {s.zone_type} | Qty: {s.suggested_qty} | SL: {s.sl} | TP: {s.tp}"
            )
        send_telegram("\n".join(top_lines))


if __name__ == "__main__":
    main()
