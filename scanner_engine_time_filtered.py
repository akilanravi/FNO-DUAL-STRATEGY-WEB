import os
import io
import json
import shutil
import subprocess
import math
import time
import threading
import pytz
import requests
import numpy as np
import pandas as pd
from scipy.stats import norm
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import s2_alerts

# ==========================================
# 1. CONFIGURATION & SECRETS
# ==========================================
DHAN_CLIENT_ID     = os.environ.get("DHAN_CLIENT_ID", "").strip()
DHAN_ACCESS_TOKEN  = os.environ.get("DHAN_ACCESS_TOKEN", "").strip()
TG_BOT_TOKEN       = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID         = os.environ.get("TG_CHAT_ID", "").strip()
RUN_MODE           = os.environ.get("RUN_MODE", "backtest1y").strip().lower()
TG_ALERT_MODE      = os.environ.get("TG_ALERT_MODE", "all").strip().lower()     # "s2_strong" = only strong Strategy 2 entries, "all" = S1/S2/S3 entries + exits
BACKTEST_DAYS      = int(os.environ.get("BACKTEST_DAYS", "365").strip() or "365")

STRATEGY_COMBOS = {"S1": [1], "S2": [2], "S3": [3]}          # the S1+S2 / S2+S3 / S3+S1 / S1+S2+S3 combo tabs were removed on 2026-12-19

DHAN_BASE_URL      = "https://api.dhan.co/v2"
SCRIP_MASTER_URL   = "https://images.dhan.co/api-data/api-scrip-master.csv"

IST                = pytz.timezone("Asia/Kolkata")
DATA_DIR           = Path("data")
DOCS_DIR           = Path("docs")
CACHE_DIR          = DATA_DIR / "cache_5m"
DATA_DIR.mkdir(exist_ok=True)
DOCS_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)

CSV_S1_FILE        = DATA_DIR / "strategy1_unlimited_trades.csv"
CSV_S2_FILE        = DATA_DIR / "strategy2_unlimited_trades.csv"
CSV_S3_FILE        = DATA_DIR / "strategy3_unlimited_trades.csv"
CSV_COMBOS_FILE    = DATA_DIR / "strategy_combos_backtest.csv"
STATE_JSON_FILE    = DATA_DIR / "engine_state.json"
WEB_DATA_JSON      = DOCS_DIR / "data.json"

STRATEGY_CAPITAL_CAP       = 100000.0
CAPITAL_PER_TRADE          = 20000.0
MAX_DAILY_TRADES_PER_STRAT = 5
MAX_CONSECUTIVE_LOSSES     = 2
MAX_TRADES_PER_SYM_DAY     = 3
LAST_ENTRY_HOUR            = 14
LAST_ENTRY_MIN             = 15
EOD_HOUR, EOD_MIN          = 15, 15


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)).strip() or default)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)).strip() or default)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


MAX_TRADES_PER_SYM_1Y = _env_int("MAX_TRADES_PER_SYM_1Y", 5)

MIN_START_MINS_ALL = 5
S1_START_MINS      = _env_int("S1_START_MINS", 5)
S2_START_MINS      = _env_int("S2_START_MINS", 5)
S3_START_MINS      = _env_int("S3_START_MINS", 16)


def first_entry_bar_label(start_mins: int) -> str:
    m = 9 * 60 + 15 + max(MIN_START_MINS_ALL, start_mins)
    m = ((m + 4) // 5) * 5
    return f"{m // 60:02d}:{m % 60:02d}"


EARLY_OPEN_ENTRY     = _env_bool("LIVE_EARLY_OPEN_ENTRY", True)
LIVE_SCAN_OFFSET_SEC = _env_int("LIVE_SCAN_OFFSET_SEC", 3)
LIVE_LOOP_MAX_MIN    = _env_int("LIVE_LOOP_MAX_MIN", 0)

# Improved Shared Parameters (Filters ON by default)
ST_PERIOD          = 10
ST_FACTOR          = 2.0
EMA9_LEN           = 9
EMA20_LEN          = 20
C1_MIN_ATR         = 0.8
C1_BODY_RATIO      = 0.55
TOUCH_TOL          = 0.15

USE_FLIP_EMA9      = True
FLIP_MIN_BARS      = 1
FLIP_MAX_BARS      = 6
FLIP_TOUCH_TOL     = 0.15
FLIP_USE_CHOP      = False

USE_CHOP_IDX       = _env_bool("USE_CHOP_IDX", True)
CHOP_LEN           = _env_int("CHOP_LEN", 14)
CHOP_MAX           = _env_float("CHOP_MAX", 50.0)
USE_ST_COOL        = _env_bool("USE_ST_COOL", True)
ST_MIN_BARS        = _env_int("ST_MIN_BARS", 6)
USE_HTF            = _env_bool("USE_HTF", True)
USE_CPR_WIDTH      = _env_bool("USE_CPR_WIDTH", True)
MAX_CPR_PCT        = _env_float("MAX_CPR_PCT", 0.35)
MIN_VWAP_DIST      = _env_float("MIN_VWAP_DIST", 0.12)
USE_ADX            = _env_bool("USE_ADX", True)
ADX_LEN            = _env_int("ADX_LEN", 14)
ADX_MIN            = _env_float("ADX_MIN", 22.0)
ADX_RISING         = _env_bool("ADX_RISING", True)
ADX_RISE_BARS      = _env_int("ADX_RISE_BARS", 1)
USE_VOL            = _env_bool("USE_VOL", True)
VOL_MULT           = _env_float("VOL_MULT", 1.1)
USE_CPR            = _env_bool("USE_CPR", True)

# Quality filters from the 2026-12-18 one-year backtests (research/RESULTS.md). They only drop signals; set QUALITY_FILTERS=false to switch them all off.
QF_ON                = _env_bool("QUALITY_FILTERS", True)
QF_VOL_MIN           = _env_float("QF_VOL_MIN", 0.5)              # S1 + S2: signal bar volume >= 0.5 x its previous-20-bar average
QF_S2_MIN_ENTRY_MINS = _env_int("QF_S2_MIN_ENTRY_MINS", 570)      # S2: entry bar must start at or after 09:30 (570 minutes)
QF_S2_PREV_VOL_MAX   = _env_float("QF_S2_PREV_VOL_MAX", 1.17)     # S2: previous day's volume <= 1.17 x the average of the 20 days before it

SWING_LEN          = 5
FVG_MIN_ATR        = 0.35
PD_LOOKBACK        = 100
BOX_EXTEND         = 35
SMC_USE_PD         = False

S1_SL_MULT         = _env_float("S1_SL_MULT", 0.35)
S1_BE_LOCK_PCT     = _env_float("S1_BE_LOCK_PCT", 0.05)
S1_MAX_SL_PCT      = _env_float("S1_MAX_SL_PCT", 0.45)

S2_RSI_LEN         = 14
S2_RSI_BULL        = 55.0
S2_RSI_BEAR        = 45.0
S2_SL_MULT         = _env_float("S2_SL_MULT", 0.55)
S2_BE_LOCK_PCT     = _env_float("S2_BE_LOCK_PCT", 0.05)
S2_MAX_SL_PCT      = _env_float("S2_MAX_SL_PCT", 0.50)

S3_USE_FVG         = True
S3_USE_OB          = True
S3_OWN_OB          = True
S3_MIN_SCORE       = 2
S3_SWEEP_BARS      = 5
S3_REQ_ADX         = False
S3_USE_CHOP        = False
S3_USE_CPR         = False
S3_SL_MULT         = _env_float("S3_SL_MULT", 0.30)
S3_BE_LOCK_PCT     = _env_float("S3_BE_LOCK_PCT", 0.05)
S3_MAX_SL_PCT      = _env_float("S3_MAX_SL_PCT", 0.45)

USE_SL_TIGHTENER   = _env_bool("USE_SL_TIGHTENER", True)
SL_TIGHTEN_FACTOR  = _env_float("SL_TIGHTEN_FACTOR", 0.75)
USE_VWAP_SL_CAP    = _env_bool("USE_VWAP_SL_CAP", True)
USE_ST_SL_CAP      = _env_bool("USE_ST_SL_CAP", True)

BLOCKED_ENTRY_TIMES = {
    1: {
        "09:45", "09:50", "10:00", "10:15", "10:25", "10:30", "10:35",
        "10:40", "10:50", "10:55", "11:00", "11:10", "11:15", "11:30",
        "11:35", "11:55", "12:20", "12:30", "14:10",
    },
    2: {
        "09:45", "10:05", "10:15", "10:30", "10:40", "10:55", "11:00",
        "11:10", "11:25", "11:35", "11:55", "12:00", "12:10", "12:20",
        "12:25", "12:30", "12:40", "12:50", "12:55", "13:10", "13:35",
        "13:45", "14:05", "14:10",
    },
    3: {
        "09:35", "09:40", "09:45", "09:50", "10:00", "10:15",
    },
}

USE_ENTRY_TIME_BLOCKLIST = _env_bool("USE_ENTRY_TIME_BLOCKLIST", True)

for _sid, _env_key in [(1, "EXTRA_BLOCKED_S1"), (2, "EXTRA_BLOCKED_S2"), (3, "EXTRA_BLOCKED_S3")]:
    _extra = os.environ.get(_env_key, "").strip()
    if _extra:
        BLOCKED_ENTRY_TIMES[_sid].update({t.strip()[:5] for t in _extra.split(",") if t.strip()})

TRAIL_AFTER_TGT    = True
POST_TGT_LOCK_FRAC = 0.50
POST_TGT_MUL       = 1.0
PRE_TGT_TRAIL      = True
ATR_TRAIL_MUL      = 1.2
TRAIL_ACT_PCT      = 0.30
USE_RR_BREAKEVEN   = _env_bool("USE_RR_BREAKEVEN", True)
RR_BE_TRIGGER      = _env_float("RR_BE_TRIGGER", 1.0)
RR_BE_LOCK_FRAC    = _env_float("RR_BE_LOCK_FRAC", 0.05)

INDEX_SECURITY_IDS = {
    "NIFTY":     {"securityId": "13", "exchangeSegment": "IDX_I", "instrument": "INDEX", "lotSize": 75, "is_mcx": False},
    "BANKNIFTY": {"securityId": "25", "exchangeSegment": "IDX_I", "instrument": "INDEX", "lotSize": 30, "is_mcx": False},
    "FINNIFTY":  {"securityId": "27", "exchangeSegment": "IDX_I", "instrument": "INDEX", "lotSize": 65, "is_mcx": False},
}

TIER_1_SYMS = {
    "NIFTY", "BANKNIFTY", "FINNIFTY", "NIFTY1!", "BANKNIFTY1!",
    "HDFCBANK", "ICICIBANK", "KOTAKBANK", "INFY", "HCLTECH",
    "WIPRO", "ITC", "HINDUNILVR", "BHARTIARTL", "LT",
    "ASIANPAINT", "NTPC", "POWERGRID", "IOC", "NESTLEIND",
    "BRITANNIA", "CIPLA", "DRREDDY", "GRASIM", "MARICO",
    "COLPAL", "DABUR", "SBILIFE", "ICICIGI", "TATACONSUM",
    "TORNTPHARM", "ULTRACEMCO", "PETRONET", "GOLDBEES", "GOLD", "GOLDM"
}

TIER_2_SYMS = {
    "RELIANCE", "TCS", "SBIN", "M&M", "M_M", "MARUTI",
    "BAJAJ-AUTO", "BAJAJ_AUTO", "BAJAJFINSV", "TITAN", "TECHM", "JSWSTEEL",
    "TATAPOWER", "BEL", "GAIL", "ONGC", "BPCL", "OIL",
    "IGL", "MGL", "GSPL", "CASTROLIND", "COALINDIA",
    "LUPIN", "DIVISLAB", "INDUSINDBK", "HEROMOTOCO", "TVSMOTOR",
    "UPL", "ZYDUSLIFE", "SUNPHARMA", "ABB", "ALKEM",
    "ASHOKLEY", "CUMMINSIND", "DMART", "HAVELLS", "HDFCAMC",
    "HDFCLIFE", "HINDZINC", "ICICILIFE", "INDHOTEL", "IRFC",
    "LICI", "LTM", "MUTHOOTFIN", "NHPC", "OFSS",
    "PAGEIND", "PIDILITIND", "SHREECEM", "SOLARINDS", "360ONE",
    "COROMANDEL", "CHAMBLFERT", "SRF"
}

TIER_4_SYMS = {
    "ANGELONE", "MCX", "BSE", "MAZDOCK", "COCHINSHIP",
    "BDL", "RVNL", "KPITTECH", "TATAELXSI", "KAYNES",
    "POLICYBZR", "PAYTM", "JSWENERGY", "RBLBANK", "IDFCFIRSTB",
    "APLAPOLLO", "BANKINDIA", "BHARATFORG", "CGPOWER", "DATAPATTNS",
    "DELHIVERY", "FORTIS", "GLENMARK", "GMRAIRPORT", "HINDPETRO",
    "IDEA", "INDIANB", "INOXWIND", "KEI", "KFINTECH",
    "LODHA", "MAHABANK", "MAXHEALTH", "MPHASIS", "NBCC",
    "PIIND", "PNBHOUSING", "SUZLON", "TIINDIA", "YESBANK",
    "HINDCOPPER", "NATIONALUM", "NMDC", "VEDL", "JINDALSTEL",
    "HINDALCO", "TATASTEEL", "SAIL", "WELCORP", "RATNAMANI",
    "MRPL", "CHENNPETRO", "BALRAMCHIN", "EIDPARRY", "RENUKA",
    "TRIVENI", "DEEPAKNTR", "TATACHEM", "NAVINFLUOR",
    "SILVER", "SILVERM", "CRUDEOIL", "NATURALGAS", "NATGAS", "COPPER"
}

WATCHLIST = [
    "NIFTY", "BANKNIFTY", "FINNIFTY", "RECLTD", "BANDHANBNK", "BANKBARODA", "CANBK", "MCX", "HAL", "TMPV",
    "UNIONBANK", "MOTHERSON", "PAYTM", "PFC", "JIOFIN", "TITAN", "ANGELONE", "RELIANCE", "UPL", "POLICYBZR",
    "INDUSINDBK", "BAJAJ-AUTO", "VBL", "JINDALSTEL", "TATAPOWER", "HDFCAMC", "SWIGGY", "M&M", "BIOCON", "PREMIERENE",
    "HEROMOTOCO", "SRF", "BHARTIARTL", "APOLLOHOSP", "LTF", "CDSL", "SBIN", "SONACOMS", "360ONE", "ABB",
    "ABCAPITAL", "ACUTAAS", "ADANIENSOL", "ADANIENT", "ADANIGREEN", "ADANIPORTS", "ADANIPOWER", "ALKEM", "AMBER", "AMBUJACEM",
    "ANANDRATHI", "APARINDS", "APLAPOLLO", "ASHOKLEY", "ASIANPAINT", "ASTRAL", "ATHERENERG", "AUBANK", "AUROPHARMA", "AXISBANK",
    "BAJAJFINSV", "BAJFINANCE", "BANKINDIA", "BDL", "BEL", "BHARATFORG", "BHEL", "BLUESTARCO", "BOSCHLTD", "BPCL",
    "BRITANNIA", "BSE", "CAMS", "CGPOWER", "CHOLAFIN", "CIPLA", "COALINDIA", "COCHINSHIP", "COFORGE", "COLPAL",
    "CONCOR", "COROMANDEL", "CROMPTON", "CUB", "CUMMINSIND", "DABUR", "DATAPATTNS", "DELHIVERY", "DIVISLAB", "DIXON",
    "DLF", "DMART", "DRREDDY", "EICHERMOT", "ENRIN", "ETERNAL", "FEDERALBNK", "FORCEMOT", "FORTIS", "GAIL",
    "GLENMARK", "GMRAIRPORT", "GODFRYPHLP", "GODREJCP", "GODREJPROP", "GRASIM", "GVT&D", "HAVELLS", "HCLTECH", "HDFCBANK",
    "HDFCLIFE", "HINDALCO", "HINDPETRO", "HINDUNILVR", "HINDZINC", "HYUNDAI", "ICICIBANK", "ICICIGI", "ICICILIFE", "IDEA",
    "IDFCFIRSTB", "INDHOTEL", "INDIANB", "INDIGO", "INDUSTOWER", "INFY", "INOXWIND", "IOC", "IRFC", "ITC",
    "JSWENERGY", "JSWSTEEL", "JUBLFOOD", "KALYANKJIL", "KARURVYSYA", "KAYNES", "KEI", "KFINTECH", "KOTAKBANK", "KPITTECH",
    "LAURUSLABS", "LICHSGFIN", "LICI", "LODHA", "LT", "LTM", "LUPIN", "MAHABANK", "MANAPPURAM", "MANKIND",
    "MARICO", "MARUTI", "MAXHEALTH", "MAZDOCK", "MFSL", "MOTILALOFS", "MPHASIS", "MUTHOOTFIN", "NAM-INDIA", "NATIONALUM",
    "NAUKRI", "NAVINFLUOR", "NBCC", "NESTLEIND", "NHPC", "NMDC", "NTPC", "NYKAA", "OBEROIRLTY", "OFSS",
    "OIL", "ONGC", "PAGEIND", "PATANJALI", "PERSISTENT", "PETRONET", "PGEL", "PHOENIXLTD", "PIDILITIND", "PIIND",
    "PNB", "PNBHOUSING", "POLYCAB", "POWERGRID", "POWERINDIA", "PRESTIGE", "RADICO", "RBLBANK", "RVNL", "SAGILITY",
    "SAIL", "SBICARD", "SBILIFE", "SHREECEM", "SHRIRAMFIN", "SIEMENS", "SOLARINDS", "SUNPHARMA", "SUPREMEIND", "SUZLON",
    "SYRMA", "TATACONSUM", "TATAELXSI", "TATASTEEL", "TCS", "TECHM", "TIINDIA", "TORNTPHARM", "TRENT", "TVSMOTOR",
    "UJJIVANSFB", "ULTRACEMCO", "UNITDSPR", "UNOMINDA", "VEDL", "VMM", "VOLTAS", "WAAREEENER", "WIPRO", "YESBANK",
    "ZYDUSLIFE",
]


def get_symbol_tier_info(sym: str) -> tuple:
    t = sym.upper().strip()
    if t in TIER_1_SYMS or "GOLD" in t:
        return "Tier 1 (0.45%)", 0.45
    elif t in TIER_2_SYMS:
        return "Tier 2 (0.55%)", 0.55
    elif t in TIER_4_SYMS or any(k in t for k in ("SILVER", "CRUDE", "NATURALGAS", "NATGAS", "COPPER")):
        return "Tier 4 (0.85%)", 0.85
    else:
        return "Tier 3 (0.70%)", 0.70


def dhan_headers() -> dict:
    return {
        "Content-Type": "application/json",
        "access-token": DHAN_ACCESS_TOKEN,
        "client-id": DHAN_CLIENT_ID,
    }


def load_dhan_instrument_map(nse_symbols: list) -> dict:
    inst_map = {}
    for idx_sym, info in INDEX_SECURITY_IDS.items():
        if idx_sym in nse_symbols:
            inst_map[idx_sym] = info.copy()

    eq_lookup = {}
    lot_lookup = {}
    try:
        r_eq = requests.get(f"{DHAN_BASE_URL}/instrument/NSE_EQ", headers=dhan_headers(), timeout=25)
        r_fno = requests.get(f"{DHAN_BASE_URL}/instrument/NSE_FNO", headers=dhan_headers(), timeout=25)
        if r_eq.status_code == 200 and len(r_eq.text) > 500:
            df_eq = pd.read_csv(io.StringIO(r_eq.text), low_memory=False)
            df_eq.columns = [c.strip() for c in df_eq.columns]
            sym_col = "UNDERLYING_SYMBOL" if "UNDERLYING_SYMBOL" in df_eq.columns else ("SEM_TRADING_SYMBOL" if "SEM_TRADING_SYMBOL" in df_eq.columns else "SYMBOL_NAME")
            id_col  = "SECURITY_ID" if "SECURITY_ID" in df_eq.columns else "SEM_SMST_SECURITY_ID"
            ser_col = "SERIES" if "SERIES" in df_eq.columns else ("SEM_SERIES" if "SEM_SERIES" in df_eq.columns else None)
            if ser_col:
                df_eq = df_eq[df_eq[ser_col].astype(str).str.strip().str.upper().isin(["EQ", "NAN", ""])]
            for _, row in df_eq.iterrows():
                raw_s = str(row.get(sym_col, "")).strip().upper()
                clean_s = raw_s[:-3] if raw_s.endswith("-EQ") else raw_s
                sec_id = str(row.get(id_col, "")).strip().split(".")[0]
                if clean_s and sec_id and clean_s not in eq_lookup:
                    eq_lookup[clean_s] = sec_id

        if r_fno.status_code == 200 and len(r_fno.text) > 500:
            df_fno = pd.read_csv(io.StringIO(r_fno.text), low_memory=False)
            df_fno.columns = [c.strip() for c in df_fno.columns]
            u_col = "UNDERLYING_SYMBOL" if "UNDERLYING_SYMBOL" in df_fno.columns else "SEM_CUSTOM_SYMBOL"
            l_col = "LOT_SIZE" if "LOT_SIZE" in df_fno.columns else "SEM_LOT_SIZE"
            if u_col in df_fno.columns and l_col in df_fno.columns:
                df_fno = df_fno.copy()
                df_fno["_ROOT"] = df_fno[u_col].astype(str).str.split().str[0].str.strip().str.upper()
                lot_lookup = df_fno.groupby("_ROOT")[l_col].first().to_dict()
    except Exception:
        pass

    if len(eq_lookup) < 100:
        try:
            resp = requests.get(SCRIP_MASTER_URL, timeout=30)
            resp.raise_for_status()
            df_m = pd.read_csv(io.StringIO(resp.text), low_memory=False)
            df_m.columns = [c.strip() for c in df_m.columns]
            eq_df = df_m[
                (df_m["SEM_EXM_EXCH_ID"].astype(str).str.strip().str.upper() == "NSE")
                & (df_m["SEM_SEGMENT"].astype(str).str.strip().str.upper() == "E")
                & (df_m["SEM_INSTRUMENT_NAME"].astype(str).str.strip().str.upper() == "EQUITY")
            ].copy()
            eq_df["_is_eq"] = eq_df["SEM_SERIES"].astype(str).str.strip().str.upper() == "EQ"
            eq_df = eq_df.sort_values("_is_eq", ascending=False)
            for _, row in eq_df.iterrows():
                raw_s = str(row["SEM_TRADING_SYMBOL"]).strip().upper()
                clean_s = raw_s[:-3] if raw_s.endswith("-EQ") else raw_s
                sec_id = str(row["SEM_SMST_SECURITY_ID"]).strip().split(".")[0]
                if clean_s and sec_id and clean_s not in eq_lookup:
                    eq_lookup[clean_s] = sec_id

            opt_df = df_m[
                (df_m["SEM_EXM_EXCH_ID"].astype(str).str.strip().str.upper() == "NSE")
                & (df_m["SEM_SEGMENT"].astype(str).str.strip().str.upper() == "D")
                & (df_m["SEM_INSTRUMENT_NAME"].astype(str).str.strip().str.upper() == "OPTSTK")
            ]
            if not opt_df.empty and "SEM_CUSTOM_SYMBOL" in opt_df.columns:
                opt_df = opt_df.copy()
                opt_df["ROOT_SYM"] = opt_df["SEM_CUSTOM_SYMBOL"].astype(str).str.split().str[0].str.strip().str.upper()
                lot_lookup.update(opt_df.groupby("ROOT_SYM")["SEM_LOT_SIZE"].first().to_dict())
        except Exception as e:
            print(f"[WARN] Scrip master error: {e}")

    for sym in nse_symbols:
        if sym in inst_map:
            continue
        s_up = sym.upper().strip()
        sec_id = eq_lookup.get(s_up)
        if sec_id:
            inst_map[sym] = {
                "securityId": sec_id,
                "exchangeSegment": "NSE_EQ",
                "instrument": "EQUITY",
                "lotSize": int(float(lot_lookup.get(s_up, 1) or 1)),
                "is_mcx": False,
            }
    return inst_map


def _parse_intraday_response(data: dict) -> pd.DataFrame:
    ts = data.get("timestamp", [])
    if not ts:
        return pd.DataFrame()
    dt_series = pd.to_datetime(ts, unit="s", utc=True).tz_convert(IST)
    df = pd.DataFrame({
        "datetime": dt_series,
        "open": np.array(data["open"], dtype=float),
        "high": np.array(data["high"], dtype=float),
        "low": np.array(data["low"], dtype=float),
        "close": np.array(data["close"], dtype=float),
        "volume": np.maximum(np.array(data.get("volume", [0] * len(ts)), dtype=float), 0),      # Dhan sometimes sends a negative volume (overflow)
    })
    df = df.dropna(subset=["open", "high", "low", "close"]).sort_values("datetime").reset_index(drop=True)
    mins = df["datetime"].dt.hour * 60 + df["datetime"].dt.minute
    return df[(mins >= 9 * 60 + 15) & (mins <= 15 * 60 + 29)].reset_index(drop=True)


_DHAN_GATE, _DHAN_NEXT, FETCH_STATS = threading.Lock(), [0.0], {"http429": 0, "failed": 0}
def _dhan_wait(gap: float = 0.24, pause: float = 0.0):
    """One queue for all worker threads: about 4 candle requests per second. After a 429 every thread waits, not only the one that was refused."""
    with _DHAN_GATE:
        now_m = time.time()
        if pause: _DHAN_NEXT[0] = max(_DHAN_NEXT[0], now_m + pause); return
        slot = max(now_m, _DHAN_NEXT[0]); _DHAN_NEXT[0] = slot + gap
    if slot > now_m: time.sleep(slot - now_m)


def fetch_dhan_intraday_5m(inst_info: dict, days_back: int = 5, drop_unclosed_bar: bool = True) -> pd.DataFrame:
    now_ist = datetime.now(IST)
    from_dt = (now_ist - timedelta(days=days_back)).strftime("%Y-%m-%d")
    to_dt   = (now_ist + timedelta(days=1)).strftime("%Y-%m-%d")
    payload = {
        "securityId": str(inst_info["securityId"]),
        "exchangeSegment": inst_info["exchangeSegment"],
        "instrument": inst_info["instrument"],
        "interval": "5",
        "oi": False,
        "fromDate": from_dt,
        "toDate": to_dt,
    }
    try:
        r = None
        for attempt in range(8):
            _dhan_wait()
            try:
                r = requests.post(f"{DHAN_BASE_URL}/charts/intraday", headers=dhan_headers(), json=payload, timeout=20)
            except requests.RequestException:
                continue
            if r.status_code == 429:
                FETCH_STATS["http429"] += 1
                _dhan_wait(pause=min(1.0 + 0.5 * attempt, 3.0))
                continue
            break
        if r is None or r.status_code != 200:
            FETCH_STATS["failed"] += 1
            return pd.DataFrame()
        df = _parse_intraday_response(r.json())
        df["is_forming"] = False
        if drop_unclosed_bar and not df.empty:
            last_bar_end = df["datetime"].iloc[-1] + timedelta(minutes=5)
            if now_ist < last_bar_end:
                if EARLY_OPEN_ENTRY:
                    li = df.index[-1]
                    o  = float(df.at[li, "open"])
                    df.loc[li, ["high", "low", "close"]] = o
                    df.loc[li, "volume"] = 0.0
                    df.loc[li, "is_forming"] = True
                else:
                    df = df.iloc[:-1].reset_index(drop=True)
        return df
    except Exception:
        return pd.DataFrame()


def fetch_dhan_intraday_chunked(inst_info: dict, total_days: int = 365, chunk_days: int = 85) -> pd.DataFrame:
    cache_file = CACHE_DIR / f"{inst_info['exchangeSegment']}_{inst_info['securityId']}_5m.parquet"
    now_ist = datetime.now(IST)
    start_dt = now_ist - timedelta(days=total_days)

    df_cached = pd.DataFrame()
    if cache_file.exists():
        try:
            df_cached = pd.read_parquet(cache_file)
            if not df_cached.empty and "datetime" in df_cached.columns:
                df_cached["datetime"] = pd.to_datetime(df_cached["datetime"])
                if df_cached["datetime"].dt.tz is None:
                    df_cached["datetime"] = df_cached["datetime"].dt.tz_localize(IST)
                else:
                    df_cached["datetime"] = df_cached["datetime"].dt.tz_convert(IST)
                last_cached = df_cached["datetime"].max()
                if (now_ist - last_cached).total_seconds() < 86400 * total_days:
                    start_dt = max(start_dt, last_cached - timedelta(days=2))
        except Exception:
            df_cached = pd.DataFrame()

    frames = [df_cached] if not df_cached.empty else []
    cur_start = start_dt
    end_limit = now_ist + timedelta(days=1)

    while cur_start < end_limit:
        cur_end = min(cur_start + timedelta(days=chunk_days), end_limit)
        payload = {
            "securityId": str(inst_info["securityId"]),
            "exchangeSegment": inst_info["exchangeSegment"],
            "instrument": inst_info["instrument"],
            "interval": "5",
            "oi": False,
            "fromDate": cur_start.strftime("%Y-%m-%d"),
            "toDate": cur_end.strftime("%Y-%m-%d"),
        }
        try:
            r = None
            for attempt in range(4):
                r = requests.post(f"{DHAN_BASE_URL}/charts/intraday", headers=dhan_headers(), json=payload, timeout=25)
                if r.status_code == 429:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                break
            if r is not None and r.status_code == 200:
                chunk_df = _parse_intraday_response(r.json())
                if not chunk_df.empty:
                    frames.append(chunk_df)
        except Exception:
            pass

        time.sleep(0.25)
        cur_start = cur_end

    if not frames:
        return pd.DataFrame()

    full_df = pd.concat(frames, ignore_index=True)
    full_df = full_df.dropna(subset=["open", "high", "low", "close"])
    full_df = full_df.drop_duplicates(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)

    cutoff_dt = now_ist - timedelta(days=total_days)
    full_df = full_df[full_df["datetime"] >= cutoff_dt].reset_index(drop=True)

    try:
        full_df.to_parquet(cache_file, index=False)
    except Exception:
        pass

    return full_df


def bs_option_price(spot: float, strike: float, dte_days: float, iv: float, side: str, r: float = 0.07) -> float:
    T = max(dte_days / 365.0, 1.0 / (365.0 * 24.0))
    sigma = max(iv, 0.12)
    d1 = (math.log(spot / strike) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if side == "CE":
        price = spot * norm.cdf(d1) - strike * math.exp(-r * T) * norm.cdf(d2)
    else:
        price = strike * math.exp(-r * T) * norm.cdf(-d2) - spot * norm.cdf(-d1)
    return max(price, 0.50)


def get_strike_for_delta(spot: float, dte_days: float, iv: float, side: str, target_delta: float = 0.50) -> float:
    T = max(dte_days / 365.0, 1.0 / (365.0 * 24.0))
    sigma = max(iv, 0.12)
    r = 0.07
    d1 = norm.ppf(target_delta) if side == "CE" else norm.ppf(1.0 - target_delta)
    strike = spot * math.exp(-d1 * sigma * math.sqrt(T) + (r + 0.5 * sigma ** 2) * T)
    step = max(1.0, round(spot * 0.005))
    return round(strike / step) * step


def calc_indian_option_charges(buy_val: float, sell_val: float) -> dict:
    brokerage = 40.0
    turnover  = buy_val + sell_val
    stt       = round(sell_val * 0.0015, 2)          # 0.15% since 1 April 2026
    exch_txn  = round(turnover * 0.0003553, 2)
    sebi_fee  = round(turnover * 0.000001, 2)
    stamp     = round(buy_val * 0.00003, 2)
    gst       = round((brokerage + exch_txn + sebi_fee) * 0.18, 2)
    total_tax_brok = round(brokerage + stt + exch_txn + sebi_fee + stamp + gst, 2)
    return {"brokerage": brokerage, "taxes": round(total_tax_brok - brokerage, 2), "total_charges": total_tax_brok}


# Option price model (corrected 2026-12-19, see research/RESULTS.md "Option model warning"):
#  - time decay runs on MARKET time: one 375-minute session = 1/252 year, the same clock the IV is measured on (clock time charged only about 1/5 of it)
#  - 15 days to expiry = a typical monthly stock option
#  - buy at the ask, sell at the bid: OPT_SPREAD_PCT of the premium for buy + sell together
OPT_DTE        = _env_float("OPT_DTE", 15.0)
OPT_SPREAD_PCT = _env_float("OPT_SPREAD_PCT", 1.0)
USE_SMALL_GAP  = _env_bool("USE_SMALL_GAP", True)          # Strategy 1 and 2: small option bid/ask gap stocks only (option_gap.py), at most SMALL_GAP_MAX_DAY trades a day each
SMALL_GAP_MAX_DAY = _env_int("SMALL_GAP_MAX_DAY", 2)


def calc_atm_option_leg(
    spot_entry: float,
    spot_exit: float,
    hold_mins: float,
    iv: float,
    side: str,
    lot_size: int,
    available_strat_cap: float = STRATEGY_CAPITAL_CAP,
) -> dict:
    dte_entry = OPT_DTE
    dte_exit  = max(dte_entry - (hold_mins / 375.0) * (365.0 / 252.0), 0.1)
    lot       = max(1, int(lot_size))
    strike    = get_strike_for_delta(spot_entry, dte_entry, iv, side, 0.50)
    opt_ent   = round(bs_option_price(spot_entry, strike, dte_entry, iv, side) * (1 + OPT_SPREAD_PCT / 200.0), 2)
    opt_ext   = round(bs_option_price(spot_exit,  strike, dte_exit,  iv, side) * (1 - OPT_SPREAD_PCT / 200.0), 2)

    usable_cap   = max(0.0, float(available_strat_cap))
    slot_budget  = min(CAPITAL_PER_TRADE, usable_cap)
    cost_per_lot = max(opt_ent * lot, 0.01)

    if usable_cap < cost_per_lot:
        return {"affordable": False}

    num_lots = max(1, int(slot_budget // cost_per_lot))
    while (num_lots * cost_per_lot) > usable_cap and num_lots > 1:
        num_lots -= 1

    qty       = num_lots * lot
    buy_val   = round(qty * opt_ent, 2)
    sell_val  = round(qty * opt_ext, 2)
    gross_pnl = round(sell_val - buy_val, 2)
    charges   = calc_indian_option_charges(buy_val, sell_val)
    net_pnl   = round(gross_pnl - charges["total_charges"], 2)
    net_pct   = round((net_pnl / max(buy_val, 1.0)) * 100.0, 2)
    return {
        "affordable": True,
        "strike": strike,
        "opt_entry": opt_ent,
        "opt_exit": opt_ext,
        "qty": qty,
        "buy_val": buy_val,
        "gross_pnl": gross_pnl,
        "brokerage": charges["brokerage"],
        "taxes": charges["taxes"],
        "total_cost": charges["total_charges"],
        "net_pnl": net_pnl,
        "net_pct": net_pct,
    }


def wilder_rma(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()


def calc_supertrend(high: pd.Series, low: pd.Series, close: pd.Series, period: int, factor: float):
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr = wilder_rma(tr, period)
    hl2 = (high + low) / 2.0
    upper_band = (hl2 + factor * atr).to_numpy().copy()
    lower_band = (hl2 - factor * atr).to_numpy().copy()
    close_arr  = close.to_numpy()
    atr_arr    = atr.to_numpy()
    n = len(close)
    st_val = np.full(n, np.nan)
    st_dir = np.ones(n, dtype=int)
    for i in range(1, n):
        if np.isnan(atr_arr[i]):
            continue
        if np.isnan(atr_arr[i - 1]):
            st_dir[i] = -1
            st_val[i] = lower_band[i]
            continue
        if not (lower_band[i] > lower_band[i - 1] or close_arr[i - 1] < lower_band[i - 1]):
            lower_band[i] = lower_band[i - 1]
        if not (upper_band[i] < upper_band[i - 1] or close_arr[i - 1] > upper_band[i - 1]):
            upper_band[i] = upper_band[i - 1]
        if st_dir[i - 1] == -1:
            if close_arr[i] < lower_band[i]:
                st_dir[i], st_val[i] = 1, upper_band[i]
            else:
                st_dir[i], st_val[i] = -1, lower_band[i]
        else:
            if close_arr[i] > upper_band[i]:
                st_dir[i], st_val[i] = -1, lower_band[i]
            else:
                st_dir[i], st_val[i] = 1, upper_band[i]
    return st_val, st_dir


def calc_adx(high: pd.Series, low: pd.Series, close: pd.Series, length: int):
    prev_high, prev_low, prev_close = high.shift(1), low.shift(1), close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    up_move, down_move = high - prev_high, prev_low - low
    plus_dm  = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=high.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=high.index)
    tr_rma   = wilder_rma(tr, length)
    di_plus  = 100.0 * wilder_rma(plus_dm, length) / tr_rma.replace(0, np.nan)
    di_minus = 100.0 * wilder_rma(minus_dm, length) / tr_rma.replace(0, np.nan)
    dx       = 100.0 * (di_plus - di_minus).abs() / (di_plus + di_minus).replace(0, np.nan)
    adx      = wilder_rma(dx, length)
    return di_plus, di_minus, adx


def calc_rsi(close: pd.Series, length: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = wilder_rma(gain, length)
    avg_loss = wilder_rma(loss, length)
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def prepare_symbol_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().sort_values("datetime").reset_index(drop=True)
    df["date"] = df["datetime"].dt.date

    daily = df.groupby("date").agg(d_high=("high", "max"), d_low=("low", "min"), d_close=("close", "last")).reset_index()
    daily["prev_h"] = daily["d_high"].shift(1)
    daily["prev_l"] = daily["d_low"].shift(1)
    daily["prev_c"] = daily["d_close"].shift(1)
    daily["pivot"]  = (daily["prev_h"] + daily["prev_l"] + daily["prev_c"]) / 3.0
    daily["bc"]     = (daily["prev_h"] + daily["prev_l"]) / 2.0
    daily["tc"]     = (daily["pivot"] - daily["bc"]) + daily["pivot"]
    daily["cpr_top"] = daily[["tc", "bc"]].max(axis=1)
    daily["cpr_bot"] = daily[["tc", "bc"]].min(axis=1)
    df = df.merge(daily[["date", "cpr_top", "cpr_bot"]], on="date", how="left")

    # weekly CPR (previous completed ISO week; the first, partial week of the data is not used)
    _iso = pd.to_datetime(df["date"]).dt.isocalendar(); _wk = (_iso["year"].astype(int) * 100 + _iso["week"].astype(int))
    _w = df.assign(_wk=_wk).groupby("_wk").agg(h=("high", "max"), l=("low", "min"), c=("close", "last")).sort_index()
    _piv = (_w["h"] + _w["l"] + _w["c"]) / 3.0; _bc = (_w["h"] + _w["l"]) / 2.0; _tc = 2 * _piv - _bc
    _top, _bot = pd.concat([_tc, _bc], axis=1).max(axis=1), pd.concat([_tc, _bc], axis=1).min(axis=1)
    _keys = list(_w.index); _wt, _wb = {}, {}
    for _i in range(2, len(_keys)):
        _wt[_keys[_i]], _wb[_keys[_i]] = float(_top.iloc[_i - 1]), float(_bot.iloc[_i - 1])
    df["wk_top"], df["wk_bot"] = _wk.map(_wt), _wk.map(_wb)

    prev_close = df["close"].shift(1)
    tr1 = pd.concat([df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()], axis=1).max(axis=1)
    df["atr1"]  = tr1
    df["atr"]   = wilder_rma(tr1, 14)
    df["di_plus"], df["di_minus"], df["adx"] = calc_adx(df["high"], df["low"], df["close"], ADX_LEN)
    df["rsi"]   = calc_rsi(df["close"], S2_RSI_LEN)
    df["ema9"]  = df["close"].ewm(span=EMA9_LEN, adjust=False).mean()
    df["ema20"] = df["close"].ewm(span=EMA20_LEN, adjust=False).mean()
    df["st_val"], df["st_dir"] = calc_supertrend(df["high"], df["low"], df["close"], ST_PERIOD, ST_FACTOR)

    log_ret = np.log(df["close"] / df["close"].shift(1))
    df["iv"] = (log_ret.rolling(75).std() * np.sqrt(75 * 252)).fillna(0.24).clip(0.14, 0.75)

    has_vol = df["volume"].sum() > 0
    df["has_vol"] = has_vol

    # quality-filter inputs (no look-ahead: bar volume vs the 20 bars BEFORE it, previous COMPLETED day vs the 20 days before that)
    vma_prev = df["volume"].rolling(20, min_periods=5).mean().shift(1)
    df["qf_vol_ratio"] = df["volume"] / vma_prev.where(vma_prev > 0)
    _dv = df.groupby("date")["volume"].sum(); _dd, _vv = list(_dv.index), _dv.to_numpy(float); _pr = {}
    for _k, _d in enumerate(_dd):
        _base = _vv[max(0, _k - 21):_k - 1] if _k >= 6 else []
        _pr[_d] = float(_vv[_k - 1] / max(np.mean(_base), 1.0)) if len(_base) else np.nan
    df["qf_prev_vol_ratio"] = df["date"].map(_pr)
    if has_vol:
        df["vol_sma"] = df["volume"].rolling(20).mean()
        hlc3 = (df["high"] + df["low"] + df["close"]) / 3.0
        df["vwap"] = (hlc3 * df["volume"]).groupby(df["date"]).cumsum() / df["volume"].groupby(df["date"]).cumsum().replace(0, np.nan)
    else:
        df["vol_sma"] = np.nan
        hlc3 = (df["high"] + df["low"] + df["close"]) / 3.0
        df["vwap"] = hlc3.groupby(df["date"]).expanding().mean().reset_index(level=0, drop=True)

    atr_sum = df["atr1"].rolling(CHOP_LEN).sum()
    hl_span = (df["high"].rolling(CHOP_LEN).max() - df["low"].rolling(CHOP_LEN).min()).clip(lower=0.0001)
    df["chop"] = 100.0 * np.log10(atr_sum / hl_span) / np.log10(CHOP_LEN)

    st_flip = df["st_dir"].diff().fillna(0) != 0
    df["bars_since_flip"] = df.groupby(st_flip.cumsum()).cumcount()

    df["pd_eq"] = (df["high"].rolling(PD_LOOKBACK).max() + df["low"].rolling(PD_LOOKBACK).min()) / 2.0

    df_15 = (
        df.set_index("datetime")
        .resample("15min", origin="start_day", offset="15min")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
    )
    if len(df_15) >= 20:
        _, htf_st_dir = calc_supertrend(df_15["high"], df_15["low"], df_15["close"], ST_PERIOD, ST_FACTOR)
        df_15["conf_st_dir"] = pd.Series(htf_st_dir, index=df_15.index).shift(1)
        df_15["conf_ema"]    = df_15["close"].ewm(span=EMA20_LEN, adjust=False).mean().shift(1)
        df_15["conf_close"]  = df_15["close"].shift(1)
        df = pd.merge_asof(df, df_15[["conf_st_dir", "conf_ema", "conf_close"]].reset_index(), on="datetime", direction="backward")
    else:
        df["conf_st_dir"], df["conf_ema"], df["conf_close"] = np.nan, np.nan, np.nan

    return df


def _apply_1to1_rr_be(long_: bool, entry_px: float, init_risk: float, extreme_px: float, cur_close: float, atr_val: float, sl_px: float, be_offset_pct: float, is_trailing: bool):
    if init_risk <= 0:
        return sl_px, is_trailing
    if long_:
        cur_rr = (extreme_px - entry_px) / init_risk
        if USE_RR_BREAKEVEN and cur_rr >= RR_BE_TRIGGER:
            is_trailing = True
            rr_be_lvl = entry_px + (init_risk * RR_BE_LOCK_FRAC)
            pct_be_lvl = entry_px * (1.0 + be_offset_pct / 100.0)
            be_floor = max(rr_be_lvl, pct_be_lvl)
            trail_lvl = max(cur_close - (atr_val * ATR_TRAIL_MUL), be_floor)
            if trail_lvl > sl_px:
                sl_px = trail_lvl
    else:
        cur_rr = (entry_px - extreme_px) / init_risk
        if USE_RR_BREAKEVEN and cur_rr >= RR_BE_TRIGGER:
            is_trailing = True
            rr_be_lvl = entry_px - (init_risk * RR_BE_LOCK_FRAC)
            pct_be_lvl = entry_px * (1.0 - be_offset_pct / 100.0)
            be_ceil = min(rr_be_lvl, pct_be_lvl)
            trail_lvl = min(cur_close + (atr_val * ATR_TRAIL_MUL), be_ceil)
            if trail_lvl < sl_px:
                sl_px = trail_lvl
    return sl_px, is_trailing


def extract_symbol_raw_events(sym: str, df_prep: pd.DataFrame, lot_size: int, strat_id: int) -> tuple:
    tier_name, tgt_pct = get_symbol_tier_info(sym)
    n = len(df_prep)
    if n < 30:
        return [], {
            "symbol": sym, "tier": tier_name, "ltp": 0.0, "status": "IDLE",
            "side": "-", "setup": "-", "entry_px": None, "sl_px": None, "tp_px": None,
            "signal_time": "-", "entry_time": "-", "live_pnl_pct": 0.0
        }

    sess_start_mins = 9 * 60 + 15
    eff_last_hr     = LAST_ENTRY_HOUR
    eff_last_mn     = LAST_ENTRY_MIN

    highs   = df_prep["high"].to_numpy()
    lows    = df_prep["low"].to_numpy()
    opens   = df_prep["open"].to_numpy()
    closes  = df_prep["close"].to_numpy()
    vols    = df_prep["volume"].to_numpy()
    atrs    = df_prep["atr"].to_numpy()
    st_v    = df_prep["st_val"].to_numpy()
    st_d    = df_prep["st_dir"].to_numpy()
    adxs    = df_prep["adx"].to_numpy()
    rsis    = df_prep["rsi"].to_numpy()
    ema9s   = df_prep["ema9"].to_numpy()
    ema20s  = df_prep["ema20"].to_numpy()
    n_bull  = df_prep["nifty_bull"].fillna(False).to_numpy()
    n_bear  = df_prep["nifty_bear"].fillna(False).to_numpy()
    dip     = df_prep["di_plus"].to_numpy()
    dim     = df_prep["di_minus"].to_numpy()
    vwaps   = df_prep["vwap"].to_numpy()
    chops   = df_prep["chop"].to_numpy()
    bsf     = df_prep["bars_since_flip"].to_numpy()
    vsma    = df_prep["vol_sma"].to_numpy()
    cpr_t   = df_prep["cpr_top"].to_numpy()
    cpr_b   = df_prep["cpr_bot"].to_numpy()
    pd_eq   = df_prep["pd_eq"].to_numpy()
    htf_d   = df_prep["conf_st_dir"].to_numpy()
    htf_e   = df_prep["conf_ema"].to_numpy()
    htf_c   = df_prep["conf_close"].to_numpy()
    ivs     = df_prep["iv"].to_numpy()
    dts     = df_prep["datetime"].tolist()
    dates   = df_prep["date"].tolist()
    has_vol = bool(df_prep["has_vol"].iloc[0])
    forming_last = bool(df_prep["is_forming"].iloc[-1]) if "is_forming" in df_prep.columns else False

    last_sh, sh_broken = np.nan, False
    last_sl, sl_broken = np.nan, False
    last_ssl_sweep_bar = -999
    last_bsl_sweep_bar = -999

    bull_ob_top, bull_ob_bot, bull_ob_bar, bull_ob_exp, bull_ob_used = np.nan, np.nan, -1, -1, True
    bear_ob_top, bear_ob_bot, bear_ob_bar, bear_ob_exp, bear_ob_used = np.nan, np.nan, -1, -1, True

    bull_fvg_top, bull_fvg_bot, bull_fvg_bar, bull_fvg_exp, bull_fvg_used = np.nan, np.nan, -1, -1, True
    bear_fvg_top, bear_fvg_bot, bear_fvg_bar, bear_fvg_exp, bear_fvg_used = np.nan, np.nan, -1, -1, True

    flip_bar_up, flip_up_used = -999, False
    flip_bar_dn, flip_dn_used = -999, False

    is_choppy_mkt_arr  = np.ones(n, dtype=bool)
    is_choppy_flip_arr = np.ones(n, dtype=bool)

    trade_state = 0
    entry_px, sl_px, tp_px, init_risk = np.nan, np.nan, np.nan, np.nan
    tp_reached, is_trailing, peak_px = False, False, np.nan
    entry_dt, entry_iv, entry_setup, entry_side = None, 0.24, "", ""
    entry_bar_idx = -1
    entry_at_open = False
    sym_daily_trades = 0
    cur_day = None

    raw_trades = []
    last_day_signal = None
    pending_smc = None

    for i in range(25, n):
        dt = dts[i]
        d  = dates[i]
        if cur_day != d:
            trade_state = 0
            sym_daily_trades = 0
            cur_day = d
            last_day_signal = None

        if not np.isnan(atrs[i]) and not np.isnan(cpr_t[i]) and not np.isnan(chops[i]):
            cpr_w_pct  = ((cpr_t[i] - cpr_b[i]) / closes[i]) * 100.0
            vwap_d_pct = (abs(closes[i] - vwaps[i]) / closes[i]) * 100.0
            chop_ok = (not USE_CHOP_IDX) or (chops[i] < CHOP_MAX)
            cool_ok = (not USE_ST_COOL) or (bsf[i] >= ST_MIN_BARS)
            cprw_ok = (not USE_CPR_WIDTH) or (cpr_w_pct <= MAX_CPR_PCT)
            vwpd_ok = vwap_d_pct >= MIN_VWAP_DIST
            is_choppy_no_cool    = not (chop_ok and cprw_ok and vwpd_ok)
            is_choppy_mkt_arr[i] = is_choppy_no_cool or (not cool_ok)
            is_choppy_flip_arr[i] = not (cprw_ok and vwpd_ok and ((not FLIP_USE_CHOP) or chop_ok))
        else:
            is_choppy_no_cool = True
            is_choppy_mkt_arr[i] = True
            is_choppy_flip_arr[i] = True

        piv_idx = i - SWING_LEN
        if piv_idx >= SWING_LEN:
            win_h = highs[piv_idx - SWING_LEN : piv_idx + SWING_LEN + 1]
            win_l = lows[piv_idx - SWING_LEN : piv_idx + SWING_LEN + 1]
            if highs[piv_idx] == np.max(win_h):
                last_sh, sh_broken = highs[piv_idx], False
            if lows[piv_idx] == np.min(win_l):
                last_sl, sl_broken = lows[piv_idx], False

        ssl_sweep = (not np.isnan(last_sl)) and (not sl_broken) and (lows[i] < last_sl) and (closes[i] > last_sl)
        bsl_sweep = (not np.isnan(last_sh)) and (not sh_broken) and (highs[i] > last_sh) and (closes[i] < last_sh)
        if ssl_sweep:
            last_ssl_sweep_bar = i
        if bsl_sweep:
            last_bsl_sweep_bar = i

        if not bull_ob_used and not np.isnan(bull_ob_bot) and closes[i] < bull_ob_bot:
            bull_ob_used = True
        if not bear_ob_used and not np.isnan(bear_ob_top) and closes[i] > bear_ob_top:
            bear_ob_used = True

        if not np.isnan(last_sh) and not sh_broken and closes[i] > last_sh and closes[i - 1] <= last_sh:
            sh_broken = True
            for k in range(1, 11):
                if i - k >= 0 and closes[i - k] < opens[i - k]:
                    bull_ob_top, bull_ob_bot, bull_ob_bar, bull_ob_exp, bull_ob_used = highs[i - k], lows[i - k], i, i + BOX_EXTEND, False
                    break

        if not np.isnan(last_sl) and not sl_broken and closes[i] < last_sl and closes[i - 1] >= last_sl:
            sl_broken = True
            for k in range(1, 11):
                if i - k >= 0 and closes[i - k] > opens[i - k]:
                    bear_ob_top, bear_ob_bot, bear_ob_bar, bear_ob_exp, bear_ob_used = highs[i - k], lows[i - k], i, i + BOX_EXTEND, False
                    break

        if not bull_fvg_used and not np.isnan(bull_fvg_bot) and closes[i] < bull_fvg_bot:
            bull_fvg_used = True
        if not bear_fvg_used and not np.isnan(bear_fvg_top) and closes[i] > bear_fvg_top:
            bear_fvg_used = True

        if not np.isnan(atrs[i]):
            if (lows[i] > highs[i - 2]) and ((lows[i] - highs[i - 2]) >= (atrs[i] * FVG_MIN_ATR)):
                bull_fvg_top, bull_fvg_bot, bull_fvg_bar, bull_fvg_exp, bull_fvg_used = lows[i], highs[i - 2], i, i + BOX_EXTEND, False
            if (highs[i] < lows[i - 2]) and ((lows[i - 2] - highs[i]) >= (atrs[i] * FVG_MIN_ATR)):
                bear_fvg_top, bear_fvg_bot, bear_fvg_bar, bear_fvg_exp, bear_fvg_used = lows[i - 2], highs[i], i, i + BOX_EXTEND, False

        if st_d[i] == -1 and st_d[i - 1] == 1:
            flip_bar_up, flip_up_used = i, False
        if st_d[i] == 1 and st_d[i - 1] == -1:
            flip_bar_dn, flip_dn_used = i, False

        hr, mn = dt.hour, dt.minute
        mins_day       = hr * 60 + mn
        mins_from_open = mins_day - sess_start_mins
        base_time_ok   = (hr < eff_last_hr) or (hr == eff_last_hr and mn <= eff_last_mn)
        is_eod_bar     = (hr == EOD_HOUR and mn >= EOD_MIN) or (hr > EOD_HOUR)

        if strat_id == 1:
            in_entry_time = base_time_ok and (mins_from_open >= max(MIN_START_MINS_ALL, S1_START_MINS))
        elif strat_id == 2:
            in_entry_time = base_time_ok and (mins_from_open >= max(MIN_START_MINS_ALL, S2_START_MINS))
        else:
            in_entry_time = base_time_ok and (mins_from_open >= max(MIN_START_MINS_ALL, S3_START_MINS))

        hhmm_str = dt.strftime("%H:%M")
        entry_time_allowed = not (USE_ENTRY_TIME_BLOCKLIST and (hhmm_str in BLOCKED_ENTRY_TIMES.get(strat_id, set())))

        if pending_smc is not None:
            ps, pending_smc = pending_smc, None
            if ps["bar"] == i - 1 and ps["day"] == d and trade_state == 0 and not is_eod_bar:
                ep = float(opens[i])
                if ps["side"] == "CE":
                    sp, tp_px = min(ps["sp"], ep - 0.05), ep * (1.0 + tgt_pct / 100.0)
                    init_risk = max(ep - sp, 0.05)
                    trade_state = 1
                else:
                    sp, tp_px = max(ps["sp"], ep + 0.05), ep * (1.0 - tgt_pct / 100.0)
                    init_risk = max(sp - ep, 0.05)
                    trade_state = -1
                entry_side, entry_setup, entry_px, sl_px = ps["side"], ps["setup"], ep, sp
                tp_reached, is_trailing, peak_px = False, False, ep
                entry_dt, entry_iv, entry_bar_idx, entry_at_open = dt, float(ivs[i - 1]), i, True
                last_day_signal = {
                    "side": ps["side"], "setup": entry_setup, "entry_px": round(entry_px, 2),
                    "sl_px": round(sl_px, 2), "tp_px": round(tp_px, 2), "entry_time": dt.strftime("%H:%M")
                }

        if trade_state == 0 and in_entry_time and entry_time_allowed and sym_daily_trades < MAX_TRADES_PER_SYM_DAY and not is_eod_bar:
            if not np.isnan(atrs[i - 1]) and not np.isnan(cpr_t[i]) and not np.isnan(st_v[i - 1]) and not np.isnan(adxs[i - 1]):
                htf_bull = (not USE_HTF) or ((not np.isnan(htf_d[i])) and (htf_d[i] == -1) and (htf_c[i] > htf_e[i]))
                htf_bear = (not USE_HTF) or ((not np.isnan(htf_d[i])) and (htf_d[i] == 1)  and (htf_c[i] < htf_e[i]))

                vol_ok   = (not USE_VOL) or (not has_vol) or ((not np.isnan(vsma[i - 2])) and (vols[i - 2] >= vsma[i - 2] * VOL_MULT))
                adx_base = (adxs[i - 1] >= ADX_MIN) and ((not ADX_RISING) or (adxs[i - 1] > adxs[i - 1 - ADX_RISE_BARS]))
                adx_ce   = (not USE_ADX) or (adx_base and (dip[i - 1] > dim[i - 1]))
                adx_pe   = (not USE_ADX) or (adx_base and (dim[i - 1] > dip[i - 1]))

                cpr_ce   = (not USE_CPR) or (closes[i - 1] > cpr_t[i])
                cpr_pe   = (not USE_CPR) or (closes[i - 1] < cpr_b[i])
                vwap_ce  = closes[i - 1] > vwaps[i - 1]
                vwap_pe  = closes[i - 1] < vwaps[i - 1]

                c1_rng  = highs[i - 2] - lows[i - 2]
                c1_body = abs(closes[i - 2] - opens[i - 2])
                imp_ce  = (closes[i - 2] > opens[i - 2]) and (c1_body >= atrs[i - 2] * C1_MIN_ATR) and (c1_body >= c1_rng * C1_BODY_RATIO) and vol_ok
                imp_pe  = (closes[i - 2] < opens[i - 2]) and (c1_body >= atrs[i - 2] * C1_MIN_ATR) and (c1_body >= c1_rng * C1_BODY_RATIO) and vol_ok

                c2_ema9_ce = (lows[i - 1] <= ema9s[i - 1] + atrs[i - 1] * TOUCH_TOL) and (closes[i - 1] > ema9s[i - 1]) and (closes[i - 1] > opens[i - 1]) and (lows[i - 1] >= lows[i - 2])
                c2_ema9_pe = (highs[i - 1] >= ema9s[i - 1] - atrs[i - 1] * TOUCH_TOL) and (closes[i - 1] < ema9s[i - 1]) and (closes[i - 1] < opens[i - 1]) and (highs[i - 1] <= highs[i - 2])

                core_ret_ce = imp_ce and c2_ema9_ce and (st_d[i - 1] == -1) and cpr_ce and vwap_ce and adx_ce
                core_ret_pe = imp_pe and c2_ema9_pe and (st_d[i - 1] == 1)  and cpr_pe and vwap_pe and adx_pe

                age_up   = (i - 1) - flip_bar_up
                age_dn   = (i - 1) - flip_bar_dn
                adx_d_ce = (not USE_ADX) or (dip[i - 1] > dim[i - 1])
                adx_d_pe = (not USE_ADX) or (dim[i - 1] > dip[i - 1])

                core_flp_ce = USE_FLIP_EMA9 and (not flip_up_used) and (FLIP_MIN_BARS <= age_up <= FLIP_MAX_BARS) and (st_d[i - 1] == -1) and (lows[i - 1] <= ema9s[i - 1] + atrs[i - 1] * FLIP_TOUCH_TOL) and (closes[i - 1] > ema9s[i - 1]) and (closes[i - 1] > opens[i - 1]) and cpr_ce and vwap_ce and adx_d_ce
                core_flp_pe = USE_FLIP_EMA9 and (not flip_dn_used) and (FLIP_MIN_BARS <= age_dn <= FLIP_MAX_BARS) and (st_d[i - 1] == 1)  and (highs[i - 1] >= ema9s[i - 1] - atrs[i - 1] * FLIP_TOUCH_TOL) and (closes[i - 1] < ema9s[i - 1]) and (closes[i - 1] < opens[i - 1]) and cpr_pe and vwap_pe and adx_d_pe

                valid_bull_ob  = (not bull_ob_used)  and (not np.isnan(bull_ob_top))  and (i > bull_ob_bar)  and (i <= bull_ob_exp)
                valid_bear_ob  = (not bear_ob_used)  and (not np.isnan(bear_ob_top))  and (i > bear_ob_bar)  and (i <= bear_ob_exp)
                valid_bull_fvg = (not bull_fvg_used) and (not np.isnan(bull_fvg_top)) and (i > bull_fvg_bar) and (i <= bull_fvg_exp)
                valid_bear_fvg = (not bear_fvg_used) and (not np.isnan(bear_fvg_top)) and (i > bear_fvg_bar) and (i <= bear_fvg_exp)

                pd_pass_ce = (not SMC_USE_PD) or np.isnan(pd_eq[i]) or (closes[i] <= pd_eq[i])
                pd_pass_pe = (not SMC_USE_PD) or np.isnan(pd_eq[i]) or (closes[i] >= pd_eq[i])

                trig_ce = False
                trig_pe = False
                setup_tag = ""

                if strat_id == 1:
                    s1_ob_ce = (not S3_OWN_OB) and valid_bull_ob and (lows[i] <= bull_ob_top) and (closes[i] > bull_ob_bot) and (closes[i] > opens[i]) and pd_pass_ce and (st_d[i] == -1) and (closes[i] > vwaps[i]) and adx_ce and cpr_ce
                    s1_ob_pe = (not S3_OWN_OB) and valid_bear_ob and (highs[i] >= bear_ob_bot) and (closes[i] < bear_ob_top) and (closes[i] < opens[i]) and pd_pass_pe and (st_d[i] == 1)  and (closes[i] < vwaps[i]) and adx_pe and cpr_pe

                    s1_base_ce = (core_ret_ce or s1_ob_ce) and (not is_choppy_mkt_arr[i - 1]) and htf_bull
                    s1_base_pe = (core_ret_pe or s1_ob_pe) and (not is_choppy_mkt_arr[i - 1]) and htf_bear
                    s1_flip_ce = core_flp_ce and (not is_choppy_flip_arr[i - 1]) and htf_bull
                    s1_flip_pe = core_flp_pe and (not is_choppy_flip_arr[i - 1]) and htf_bear

                    if s1_base_ce or s1_flip_ce:
                        trig_ce = True
                        setup_tag = ("EMA9 RET" if core_ret_ce else "SMC OB") if s1_base_ce else "FLIP EMA9"
                    elif s1_base_pe or s1_flip_pe:
                        trig_pe = True
                        setup_tag = ("EMA9 RET" if core_ret_pe else "SMC OB") if s1_base_pe else "FLIP EMA9"

                elif strat_id == 2:
                    ema20_ce = (closes[i - 1] > ema20s[i - 1]) and (ema20s[i - 1] > ema20s[i - 2])
                    ema20_pe = (closes[i - 1] < ema20s[i - 1]) and (ema20s[i - 1] < ema20s[i - 2])
                    rsi_ce   = (not np.isnan(rsis[i - 1])) and (rsis[i - 1] >= S2_RSI_BULL)
                    rsi_pe   = (not np.isnan(rsis[i - 1])) and (rsis[i - 1] <= S2_RSI_BEAR)
                    shd_ce   = ema20_ce and rsi_ce and bool(n_bull[i])
                    shd_pe   = ema20_pe and rsi_pe and bool(n_bear[i])

                    s2_ob_ce = (not S3_OWN_OB) and valid_bull_ob and (lows[i] <= bull_ob_top) and (closes[i] > bull_ob_bot) and (closes[i] > opens[i]) and pd_pass_ce and (st_d[i] == -1) and (closes[i] > vwaps[i]) and adx_ce and cpr_ce
                    s2_ob_pe = (not S3_OWN_OB) and valid_bear_ob and (highs[i] >= bear_ob_bot) and (closes[i] < bear_ob_top) and (closes[i] < opens[i]) and pd_pass_pe and (st_d[i] == 1)  and (closes[i] < vwaps[i]) and adx_pe and cpr_pe

                    s2_base_ce = (core_ret_ce or s2_ob_ce) and shd_ce and (not is_choppy_mkt_arr[i - 1]) and htf_bull
                    s2_base_pe = (core_ret_pe or s2_ob_pe) and shd_pe and (not is_choppy_mkt_arr[i - 1]) and htf_bear
                    s2_flip_ce = core_flp_ce and shd_ce and (not is_choppy_flip_arr[i - 1]) and htf_bull
                    s2_flip_pe = core_flp_pe and shd_pe and (not is_choppy_flip_arr[i - 1]) and htf_bear

                    if s2_base_ce or s2_flip_ce:
                        trig_ce = True
                        setup_tag = ("EMA9 RET" if core_ret_ce else "SMC OB") if s2_base_ce else "FLIP EMA9"
                    elif s2_base_pe or s2_flip_pe:
                        trig_pe = True
                        setup_tag = ("EMA9 RET" if core_ret_pe else "SMC OB") if s2_base_pe else "FLIP EMA9"

                elif strat_id == 3:
                    s3_adx_ce  = (not S3_REQ_ADX) or adx_ce
                    s3_adx_pe  = (not S3_REQ_ADX) or adx_pe
                    s3_chop_ce = (not S3_USE_CHOP) or ((not is_choppy_no_cool) and htf_bull)
                    s3_chop_pe = (not S3_USE_CHOP) or ((not is_choppy_no_cool) and htf_bear)
                    s3_cpr_ce  = (not S3_USE_CPR) or (closes[i] > cpr_t[i])
                    s3_cpr_pe  = (not S3_USE_CPR) or (closes[i] < cpr_b[i])

                    s3_fvg_ce = S3_USE_FVG and valid_bull_fvg and (lows[i] <= bull_fvg_top) and (closes[i] > bull_fvg_bot) and (closes[i] > opens[i])
                    s3_fvg_pe = S3_USE_FVG and valid_bear_fvg and (highs[i] >= bear_fvg_bot) and (closes[i] < bear_fvg_top) and (closes[i] < opens[i])
                    s3_ob_ce  = S3_USE_OB  and valid_bull_ob  and (lows[i] <= bull_ob_top)  and (closes[i] > bull_ob_bot)  and (closes[i] > opens[i])
                    s3_ob_pe  = S3_USE_OB  and valid_bear_ob  and (highs[i] >= bear_ob_bot)  and (closes[i] < bear_ob_top)  and (closes[i] < opens[i])

                    s3_vol_c  = (not has_vol) or ((not np.isnan(vsma[i])) and (vols[i - 1] < vsma[i - 1] * 1.1) and (vols[i] >= vsma[i] * 1.15))
                    s3_rsi_ce = (not np.isnan(rsis[i - 1])) and (rsis[i - 1] <= 52.0) and (rsis[i] > rsis[i - 1])
                    s3_rsi_pe = (not np.isnan(rsis[i - 1])) and (rsis[i - 1] >= 48.0) and (rsis[i] < rsis[i - 1])
                    s3_dyn    = (abs(closes[i] - vwaps[i]) <= atrs[i] * 1.5) or (abs(closes[i] - ema20s[i]) <= atrs[i] * 1.0)
                    s3_swp_ce = (i - last_ssl_sweep_bar) <= S3_SWEEP_BARS
                    s3_swp_pe = (i - last_bsl_sweep_bar) <= S3_SWEEP_BARS

                    sc_ce = int(s3_vol_c) + int(s3_rsi_ce) + int(s3_dyn) + int(s3_swp_ce)
                    sc_pe = int(s3_vol_c) + int(s3_rsi_pe) + int(s3_dyn) + int(s3_swp_pe)

                    if (st_d[i] == -1) and (closes[i] > vwaps[i]) and s3_cpr_ce and pd_pass_ce and s3_adx_ce and s3_chop_ce and (sc_ce >= S3_MIN_SCORE) and (s3_ob_ce or s3_fvg_ce):
                        trig_ce = True
                        setup_tag = f"SMC OB {sc_ce}/4" if s3_ob_ce else f"SMC FVG {sc_ce}/4"
                    elif (st_d[i] == 1) and (closes[i] < vwaps[i]) and s3_cpr_pe and pd_pass_pe and s3_adx_pe and s3_chop_pe and (sc_pe >= S3_MIN_SCORE) and (s3_ob_pe or s3_fvg_pe):
                        trig_pe = True
                        setup_tag = f"SMC OB {sc_pe}/4" if s3_ob_pe else f"SMC FVG {sc_pe}/4"

                if forming_last and i == n - 1 and (trig_ce or trig_pe) and (setup_tag.startswith("SMC OB") or setup_tag.startswith("SMC FVG")):
                    trig_ce = False
                    trig_pe = False

                if trig_ce:
                    is_smc_close = setup_tag.startswith("SMC OB") or setup_tag.startswith("SMC FVG")
                    ep      = float(closes[i]) if is_smc_close else float(opens[i])
                    atr_ref = float(atrs[i])   if is_smc_close else float(atrs[i - 1])
                    sl_mult   = S1_SL_MULT if strat_id == 1 else (S2_SL_MULT if strat_id == 2 else S3_SL_MULT)
                    max_sl_pc = S1_MAX_SL_PCT if strat_id == 1 else (S2_MAX_SL_PCT if strat_id == 2 else S3_MAX_SL_PCT)
                    buf       = atr_ref * sl_mult

                    if setup_tag.startswith("SMC FVG"):
                        sp = float(bull_fvg_bot) - buf
                        bull_fvg_used = True
                    elif setup_tag.startswith("SMC OB"):
                        sp = float(bull_ob_bot) - buf
                        bull_ob_used = True
                    else:
                        sp = min(float(lows[i - 1]), float(lows[i - 2])) - buf
                        if setup_tag == "FLIP EMA9":
                            flip_up_used = True

                    if USE_SL_TIGHTENER and sp < ep:
                        raw_risk = ep - sp
                        tight_sp = ep - (raw_risk * SL_TIGHTEN_FACTOR)
                        if USE_VWAP_SL_CAP and (not np.isnan(vwaps[i])) and (vwaps[i] < ep) and (vwaps[i] > tight_sp):
                            tight_sp = max(tight_sp, float(vwaps[i]) - (atr_ref * 0.15))
                        if USE_ST_SL_CAP and (not np.isnan(st_v[i])) and (st_v[i] < ep) and (st_v[i] > tight_sp):
                            tight_sp = max(tight_sp, float(st_v[i]) - (atr_ref * 0.15))
                        if tight_sp < ep:
                            sp = tight_sp

                    if max_sl_pc > 0:
                        cap_sp = ep * (1.0 - max_sl_pc / 100.0)
                        if cap_sp > sp and cap_sp < ep:
                            sp = cap_sp

                    if sp >= ep:
                        sp = ep - (atr_ref * min(0.50, max(0.20, sl_mult)))

                    trade_state   = 1
                    entry_side    = "CE"
                    entry_setup   = setup_tag
                    entry_px      = ep
                    sl_px         = sp
                    tp_px         = ep * (1.0 + tgt_pct / 100.0)
                    init_risk     = max(ep - sp, 0.05)
                    tp_reached    = False
                    is_trailing   = False
                    peak_px       = ep
                    entry_dt      = dt
                    entry_iv      = float(ivs[i - 1])
                    entry_bar_idx = i
                    entry_at_open = not is_smc_close
                    sym_daily_trades += 1
                    last_day_signal = {
                        "side": "CE",
                        "setup": entry_setup,
                        "entry_px": round(entry_px, 2),
                        "sl_px": round(sl_px, 2),
                        "tp_px": round(tp_px, 2),
                        "entry_time": entry_dt.strftime("%H:%M"),
                    }
                    if is_smc_close and S3_NEXT_CANDLE_ENTRY:
                        pending_smc = {"side": "CE", "setup": setup_tag, "sp": float(sp), "bar": i, "day": d}
                        trade_state = 0
                        entry_px, sl_px, tp_px, init_risk = np.nan, np.nan, np.nan, np.nan
                        last_day_signal = None

                elif trig_pe:
                    is_smc_close = setup_tag.startswith("SMC OB") or setup_tag.startswith("SMC FVG")
                    ep      = float(closes[i]) if is_smc_close else float(opens[i])
                    atr_ref = float(atrs[i])   if is_smc_close else float(atrs[i - 1])
                    sl_mult   = S1_SL_MULT if strat_id == 1 else (S2_SL_MULT if strat_id == 2 else S3_SL_MULT)
                    max_sl_pc = S1_MAX_SL_PCT if strat_id == 1 else (S2_MAX_SL_PCT if strat_id == 2 else S3_MAX_SL_PCT)
                    buf       = atr_ref * sl_mult

                    if setup_tag.startswith("SMC FVG"):
                        sp = float(bear_fvg_top) + buf
                        bear_fvg_used = True
                    elif setup_tag.startswith("SMC OB"):
                        sp = float(bear_ob_top) + buf
                        bear_ob_used = True
                    else:
                        sp = max(float(highs[i - 1]), float(highs[i - 2])) + buf
                        if setup_tag == "FLIP EMA9":
                            flip_dn_used = True

                    if USE_SL_TIGHTENER and sp > ep:
                        raw_risk = sp - ep
                        tight_sp = ep + (raw_risk * SL_TIGHTEN_FACTOR)
                        if USE_VWAP_SL_CAP and (not np.isnan(vwaps[i])) and (vwaps[i] > ep) and (vwaps[i] < tight_sp):
                            tight_sp = min(tight_sp, float(vwaps[i]) + (atr_ref * 0.15))
                        if USE_ST_SL_CAP and (not np.isnan(st_v[i])) and (st_v[i] > ep) and (st_v[i] < tight_sp):
                            tight_sp = min(tight_sp, float(st_v[i]) + (atr_ref * 0.15))
                        if tight_sp > ep:
                            sp = tight_sp

                    if max_sl_pc > 0:
                        cap_sp = ep * (1.0 + max_sl_pc / 100.0)
                        if cap_sp < sp and cap_sp > ep:
                            sp = cap_sp

                    if sp <= ep:
                        sp = ep + (atr_ref * min(0.50, max(0.20, sl_mult)))

                    trade_state   = -1
                    entry_side    = "PE"
                    entry_setup   = setup_tag
                    entry_px      = ep
                    sl_px         = sp
                    tp_px         = ep * (1.0 - tgt_pct / 100.0)
                    init_risk     = max(sp - ep, 0.05)
                    tp_reached    = False
                    is_trailing   = False
                    peak_px       = ep
                    entry_dt      = dt
                    entry_iv      = float(ivs[i - 1])
                    entry_bar_idx = i
                    entry_at_open = not is_smc_close
                    sym_daily_trades += 1
                    last_day_signal = {
                        "side": "PE",
                        "setup": entry_setup,
                        "entry_px": round(entry_px, 2),
                        "sl_px": round(sl_px, 2),
                        "tp_px": round(tp_px, 2),
                        "entry_time": entry_dt.strftime("%H:%M"),
                    }
                    if is_smc_close and S3_NEXT_CANDLE_ENTRY:
                        pending_smc = {"side": "PE", "setup": setup_tag, "sp": float(sp), "bar": i, "day": d}
                        trade_state = 0
                        entry_px, sl_px, tp_px, init_risk = np.nan, np.nan, np.nan, np.nan
                        last_day_signal = None

        exit_window = (i > entry_bar_idx) or entry_at_open
        be_offset   = S1_BE_LOCK_PCT if strat_id == 1 else (S2_BE_LOCK_PCT if strat_id == 2 else S3_BE_LOCK_PCT)

        if trade_state == 1 and exit_window:
            tp_hit   = (not tp_reached) and (highs[i] >= tp_px)
            sl_hit   = lows[i] <= sl_px
            tp_first = tp_hit and (not sl_hit)
            exit_px, exit_reason = np.nan, ""

            if tp_first:
                if TRAIL_AFTER_TGT:
                    tp_reached  = True
                    is_trailing = True
                    peak_px     = float(highs[i])
                    lock_lvl    = entry_px + (tp_px - entry_px) * POST_TGT_LOCK_FRAC
                    if lock_lvl > sl_px:
                        sl_px = lock_lvl
                else:
                    exit_px, exit_reason = tp_px, "TARGET HIT"
            elif sl_hit:
                exit_px = min(float(opens[i]), sl_px)
                exit_reason = "POST-TGT TRAIL EXIT" if tp_reached else ("1:1 RR BE / TRAIL EXIT" if is_trailing else "STOP LOSS")
            elif is_eod_bar:
                exit_px, exit_reason = float(closes[i]), "EOD SQUARE-OFF"

            if not np.isnan(exit_px):
                hold_mins = max((dt - entry_dt).total_seconds() / 60.0, 5.0)
                raw_trades.append({
                    "Trade_ID": f"S{strat_id}_{d}_{sym}_{entry_dt.strftime('%H%M')}",
                    "Strategy": f"Strategy_{strat_id}",
                    "Date": str(d),
                    "Symbol": sym,
                    "Tier": tier_name,
                    "Lot_Size": int(max(1, lot_size)),
                    "Setup": entry_setup,
                    "Side": "CE",
                    "Entry_Time": entry_dt.strftime("%H:%M"),
                    "Exit_Time": dt.strftime("%H:%M"),
                    "Hold_Mins": hold_mins,
                    "IV": entry_iv,
                    "Spot_Entry": round(entry_px, 2),
                    "Spot_Exit": round(exit_px, 2),
                    "Spot_PnL_%": round(((exit_px - entry_px) / entry_px) * 100.0, 3),
                    "Exit_Reason": exit_reason,
                })
                trade_state = 0
            else:
                if tp_reached:
                    peak_px = max(peak_px, float(highs[i]))
                    p_trail = peak_px - (float(atrs[i]) * POST_TGT_MUL)
                    if p_trail > sl_px:
                        sl_px = p_trail
                else:
                    sl_px, is_trailing = _apply_1to1_rr_be(
                        long_=True, entry_px=entry_px, init_risk=init_risk,
                        extreme_px=float(highs[i]), cur_close=float(closes[i]),
                        atr_val=float(atrs[i]), sl_px=sl_px,
                        be_offset_pct=be_offset, is_trailing=is_trailing,
                    )
                    if PRE_TGT_TRAIL:
                        gain_pct = ((float(highs[i]) - entry_px) / entry_px) * 100.0
                        if gain_pct >= TRAIL_ACT_PCT:
                            is_trailing = True
                            lock_sl   = entry_px * (1.0 + be_offset / 100.0)
                            new_trail = max(float(closes[i]) - (float(atrs[i]) * ATR_TRAIL_MUL), lock_sl)
                            if new_trail > sl_px:
                                sl_px = new_trail

        elif trade_state == -1 and exit_window:
            tp_hit   = (not tp_reached) and (lows[i] <= tp_px)
            sl_hit   = highs[i] >= sl_px
            tp_first = tp_hit and (not sl_hit)
            exit_px, exit_reason = np.nan, ""

            if tp_first:
                if TRAIL_AFTER_TGT:
                    tp_reached  = True
                    is_trailing = True
                    peak_px     = float(lows[i])
                    lock_lvl    = entry_px - (entry_px - tp_px) * POST_TGT_LOCK_FRAC
                    if lock_lvl < sl_px:
                        sl_px = lock_lvl
                else:
                    exit_px, exit_reason = tp_px, "TARGET HIT"
            elif sl_hit:
                exit_px = max(float(opens[i]), sl_px)
                exit_reason = "POST-TGT TRAIL EXIT" if tp_reached else ("1:1 RR BE / TRAIL EXIT" if is_trailing else "STOP LOSS")
            elif is_eod_bar:
                exit_px, exit_reason = float(closes[i]), "EOD SQUARE-OFF"

            if not np.isnan(exit_px):
                hold_mins = max((dt - entry_dt).total_seconds() / 60.0, 5.0)
                raw_trades.append({
                    "Trade_ID": f"S{strat_id}_{d}_{sym}_{entry_dt.strftime('%H%M')}",
                    "Strategy": f"Strategy_{strat_id}",
                    "Date": str(d),
                    "Symbol": sym,
                    "Tier": tier_name,
                    "Lot_Size": int(max(1, lot_size)),
                    "Setup": entry_setup,
                    "Side": "PE",
                    "Entry_Time": entry_dt.strftime("%H:%M"),
                    "Exit_Time": dt.strftime("%H:%M"),
                    "Hold_Mins": hold_mins,
                    "IV": entry_iv,
                    "Spot_Entry": round(entry_px, 2),
                    "Spot_Exit": round(exit_px, 2),
                    "Spot_PnL_%": round(((entry_px - exit_px) / entry_px) * 100.0, 3),
                    "Exit_Reason": exit_reason,
                })
                trade_state = 0
            else:
                if tp_reached:
                    peak_px = min(peak_px, float(lows[i]))
                    p_trail = peak_px + (float(atrs[i]) * POST_TGT_MUL)
                    if p_trail < sl_px:
                        sl_px = p_trail
                else:
                    sl_px, is_trailing = _apply_1to1_rr_be(
                        long_=False, entry_px=entry_px, init_risk=init_risk,
                        extreme_px=float(lows[i]), cur_close=float(closes[i]),
                        atr_val=float(atrs[i]), sl_px=sl_px,
                        be_offset_pct=be_offset, is_trailing=is_trailing,
                    )
                    if PRE_TGT_TRAIL:
                        gain_pct = ((entry_px - float(lows[i])) / entry_px) * 100.0
                        if gain_pct >= TRAIL_ACT_PCT:
                            is_trailing = True
                            lock_sl   = entry_px * (1.0 - be_offset / 100.0)
                            new_trail = min(float(closes[i]) + (float(atrs[i]) * ATR_TRAIL_MUL), lock_sl)
                            if new_trail < sl_px:
                                sl_px = new_trail

    today_ist_date = datetime.now(IST).date()
    last_ltp = round(float(closes[-1]), 2)
    last_dt_date = dates[-1]
    is_today_bar = (last_dt_date == today_ist_date)

    if trade_state == 1 and is_today_bar:
        live_pct = round(((last_ltp - entry_px) / entry_px) * 100.0, 2)
        block = {
            "symbol": sym, "tier": tier_name, "ltp": last_ltp, "status": "ACTIVE_CE",
            "side": "CE", "setup": entry_setup, "entry_px": round(entry_px, 2),
            "sl_px": round(sl_px, 2), "tp_px": round(tp_px, 2),
            "entry_time": entry_dt.strftime("%H:%M"), "live_pnl_pct": live_pct
        }
    elif trade_state == -1 and is_today_bar:
        live_pct = round(((entry_px - last_ltp) / entry_px) * 100.0, 2)
        block = {
            "symbol": sym, "tier": tier_name, "ltp": last_ltp, "status": "ACTIVE_PE",
            "side": "PE", "setup": entry_setup, "entry_px": round(entry_px, 2),
            "sl_px": round(sl_px, 2), "tp_px": round(tp_px, 2),
            "entry_time": entry_dt.strftime("%H:%M"), "live_pnl_pct": live_pct
        }
    elif last_day_signal is not None and is_today_bar:
        block = {
            "symbol": sym, "tier": tier_name, "ltp": last_ltp, "status": "CLOSED_TODAY",
            "side": last_day_signal["side"], "setup": last_day_signal["setup"],
            "entry_px": last_day_signal["entry_px"], "sl_px": last_day_signal["sl_px"],
            "tp_px": last_day_signal["tp_px"], "entry_time": last_day_signal["entry_time"],
            "live_pnl_pct": 0.0
        }
    else:
        block = {
            "symbol": sym, "tier": tier_name, "ltp": last_ltp, "status": "IDLE",
            "side": "-", "setup": "-", "entry_px": None, "sl_px": None,
            "tp_px": None, "entry_time": "-", "live_pnl_pct": 0.0
        }

    return raw_trades, block


S12_SIGNAL_MODEL     = os.environ.get("S12_SIGNAL_MODEL", "pine").strip().lower()
S3_NEXT_CANDLE_ENTRY = _env_bool("S3_NEXT_CANDLE_ENTRY", True)


def _pcfg(name: str, default):
    v = os.environ.get("PINE_" + name)
    if v is None or str(v).strip() == "":
        return default
    v = str(v).strip()
    if isinstance(default, bool):
        return v.lower() in ("1", "true", "yes", "on")
    return type(default)(v)


PINE_LAST_ENTRY_HHMM = _pcfg("LAST_ENTRY_HHMM", 1415)
PINE_EOD_HHMM        = _pcfg("EOD_HHMM", 1515)
PINE_MAX_SIG_DAY     = _pcfg("MAX_SIG_DAY", 5)
PINE_USE_BLOCKLIST   = _pcfg("USE_BLOCKLIST", False)
PINE_BLOCKED = {
    1: {t.strip() for t in "09:45,09:50,10:00,10:15,10:25,10:30,10:35,10:40,10:50,10:55,11:00,11:10,11:15,11:30,11:35,11:55,12:20,12:30,14:10".split(",")},
    2: {t.strip() for t in "09:45,10:05,10:15,10:30,10:40,10:55,11:00,11:10,11:25,11:35,11:55,12:00,12:10,12:20,12:25,12:30,12:40,12:50,12:55,13:10,13:35,13:45,14:05,14:10".split(",")},
}
PINE_C1_MIN_ATR   = _pcfg("C1_MIN_ATR", 0.80)
PINE_C1_BODY      = _pcfg("C1_BODY_RATIO", 0.55)
PINE_TOUCH_TOL    = _pcfg("TOUCH_TOL", 0.15)
PINE_USE_FLIP     = _pcfg("USE_FLIP", True)
PINE_FLIP_MIN     = _pcfg("FLIP_MIN_BARS", 1)
PINE_FLIP_MAX     = _pcfg("FLIP_MAX_BARS", 6)
PINE_FLIP_TOL     = _pcfg("FLIP_TOUCH_TOL", 0.15)
PINE_FLIP_CHOP    = _pcfg("FLIP_USE_CHOP", False)
PINE_USE_CHOP     = _pcfg("USE_CHOP_IDX", USE_CHOP_IDX)
PINE_CHOP_MAX     = _pcfg("CHOP_MAX", CHOP_MAX)
PINE_USE_COOL     = _pcfg("USE_ST_COOL", USE_ST_COOL)
PINE_COOL_BARS    = _pcfg("ST_MIN_BARS", ST_MIN_BARS)
PINE_USE_HTF      = _pcfg("USE_HTF", USE_HTF)
PINE_USE_CPRW     = _pcfg("USE_CPR_WIDTH", USE_CPR_WIDTH)
PINE_MAX_CPRW     = _pcfg("MAX_CPR_PCT", MAX_CPR_PCT)
PINE_MIN_VWD      = _pcfg("MIN_VWAP_DIST", MIN_VWAP_DIST)
PINE_USE_ADX      = _pcfg("USE_ADX", USE_ADX)
PINE_ADX_MIN      = _pcfg("ADX_MIN", ADX_MIN)
PINE_ADX_RISING   = _pcfg("ADX_RISING", ADX_RISING)
PINE_USE_VOL      = _pcfg("USE_VOL", USE_VOL)
PINE_VOL_MULT     = _pcfg("VOL_MULT", VOL_MULT)
PINE_USE_CPR      = _pcfg("USE_CPR", USE_CPR)
PINE_RSI_BULL     = _pcfg("RSI_BULL", 55.0)
PINE_RSI_BEAR     = _pcfg("RSI_BEAR", 45.0)
PINE_USE_NIFTY_S2 = _pcfg("USE_NIFTY_S2", True)


def extract_pine_s12_events(sym: str, df_prep: pd.DataFrame, lot_size: int, strat_id: int, restricted: bool = True, collect: bool = False) -> tuple:
    tier_name, tgt_pct = get_symbol_tier_info(sym)
    n = len(df_prep)
    idle = {
        "symbol": sym, "tier": tier_name, "ltp": 0.0, "status": "IDLE", "side": "-", "setup": "-",
        "entry_px": None, "sl_px": None, "tp_px": None, "signal_time": "-", "entry_time": "-", "live_pnl_pct": 0.0
    }
    if n < 30:
        return [], idle

    highs, lows = df_prep["high"].to_numpy(), df_prep["low"].to_numpy()
    opens, closes = df_prep["open"].to_numpy(), df_prep["close"].to_numpy()
    vols = df_prep["volume"].to_numpy()
    atrs, st_v, st_d = df_prep["atr"].to_numpy(), df_prep["st_val"].to_numpy(), df_prep["st_dir"].to_numpy()
    adxs, dip, dim = df_prep["adx"].to_numpy(), df_prep["di_plus"].to_numpy(), df_prep["di_minus"].to_numpy()
    rsis, ema9s, ema20s = df_prep["rsi"].to_numpy(), df_prep["ema9"].to_numpy(), df_prep["ema20"].to_numpy()
    vwaps, chops, bsf = df_prep["vwap"].to_numpy(), df_prep["chop"].to_numpy(), df_prep["bars_since_flip"].to_numpy()
    vsma = df_prep["vol_sma"].to_numpy()
    qf_vr, qf_pv = df_prep["qf_vol_ratio"].to_numpy(float), df_prep["qf_prev_vol_ratio"].to_numpy(float)
    cpr_t, cpr_b = df_prep["cpr_top"].to_numpy(), df_prep["cpr_bot"].to_numpy()
    htf_d, htf_e, htf_c = df_prep["conf_st_dir"].to_numpy(), df_prep["conf_ema"].to_numpy(), df_prep["conf_close"].to_numpy()
    n_bull, n_bear = df_prep["nifty_bull"].fillna(False).to_numpy(), df_prep["nifty_bear"].fillna(False).to_numpy()
    ivs = df_prep["iv"].to_numpy()
    dts, dates = df_prep["datetime"].tolist(), df_prep["date"].tolist()

    is_s1     = (strat_id == 1)
    max_sig_day = PINE_MAX_SIG_DAY if restricted else 999          # restricted=False: every signal the strategy rules produce, no cap, no filters
    wkt, wkb  = df_prep["wk_top"].to_numpy(float), df_prep["wk_bot"].to_numpy(float)
    sig_log, cur_sig, pend_qf, entry_qf = [], None, [], []

    def _new_sig(side):
        ref = float(closes[i - 1]); ct, cb, wt_, wb_ = cpr_t[i], cpr_b[i], wkt[i], wkb[i]
        ok = None if any(np.isnan(x) for x in (ct, cb, wt_, wb_)) else bool((ref > ct and ref > wt_) if side == "CE" else (ref < cb and ref < wb_))
        return {"date": str(dates[i]), "symbol": sym, "tier": tier_name, "side": side, "setup": entry_setup, "signal_time": dts[i - 1].strftime("%H:%M"), "entry_time": hm_str,
                "entry_px": round(entry_px, 2), "sl_px": round(sl_px, 2), "tp_px": round(tp_px, 2), "qf_fail": list(entry_qf), "cpr_ok": ok, "status": "OPEN"}

    sl_mult   = S1_SL_MULT if is_s1 else S2_SL_MULT
    max_sl_pc = S1_MAX_SL_PCT if is_s1 else S2_MAX_SL_PCT
    be_offset = S1_BE_LOCK_PCT if is_s1 else S2_BE_LOCK_PCT
    blocked   = PINE_BLOCKED[strat_id]

    flip_bar_up, flip_bar_dn = -999, -999
    flip_up_used = flip_dn_used = False

    trade_state = 0
    entry_px = sl_px = tp_px = peak_px = init_risk = np.nan
    tp_reached = is_trailing = False
    entry_dt, entry_iv, entry_setup = None, 0.24, ""
    day_cnt, cur_day = 0, None
    pend_ce = pend_pe = False
    pend_flip_ce = pend_flip_pe = False
    raw_trades, last_day_signal = [], None

    for i in range(25, n):
        dt, d = dts[i], dates[i]
        if cur_day != d:
            cur_day, day_cnt, last_day_signal = d, 0, None
            trade_state = 0
            pend_ce = pend_pe = False

        hhmm      = dt.hour * 100 + dt.minute
        mins_open = dt.hour * 60 + dt.minute - (9 * 60 + 15)
        is_eod    = hhmm >= PINE_EOD_HHMM
        hm_str    = dt.strftime("%H:%M")

        if st_d[i] < 0 and st_d[i - 1] >= 0:
            flip_bar_up, flip_up_used = i, False
        if st_d[i] > 0 and st_d[i - 1] <= 0:
            flip_bar_dn, flip_dn_used = i, False

        a = atrs[i]
        sig_ce = sig_pe = False
        flp_ce = flp_pe = False
        qf_fail = []
        if not (np.isnan(a) or np.isnan(ema9s[i]) or np.isnan(vwaps[i]) or np.isnan(st_d[i])):
            rng   = max(highs[i] - lows[i], 0.01)
            body  = abs(closes[i] - opens[i])
            vol_ok = (not PINE_USE_VOL) or np.isnan(vsma[i]) or vols[i] == 0 or vols[i] >= vsma[i] * PINE_VOL_MULT
            adx_base = (adxs[i] >= PINE_ADX_MIN) and ((not PINE_ADX_RISING) or adxs[i] > adxs[i - 1])
            adx_ce = (not PINE_USE_ADX) or (adx_base and dip[i] > dim[i])
            adx_pe = (not PINE_USE_ADX) or (adx_base and dim[i] > dip[i])
            cpr_ce = (not PINE_USE_CPR) or (closes[i] > cpr_t[i])
            cpr_pe = (not PINE_USE_CPR) or (closes[i] < cpr_b[i])
            vwap_ce, vwap_pe = closes[i] > vwaps[i], closes[i] < vwaps[i]

            imp_ce = closes[i] > opens[i] and body >= a * PINE_C1_MIN_ATR and body >= rng * PINE_C1_BODY and vol_ok
            imp_pe = closes[i] < opens[i] and body >= a * PINE_C1_MIN_ATR and body >= rng * PINE_C1_BODY and vol_ok
            ret_ce = imp_ce and lows[i]  <= ema9s[i] + a * PINE_TOUCH_TOL and closes[i] > ema9s[i] and st_d[i] < 0 and cpr_ce and vwap_ce and adx_ce
            ret_pe = imp_pe and highs[i] >= ema9s[i] - a * PINE_TOUCH_TOL and closes[i] < ema9s[i] and st_d[i] > 0 and cpr_pe and vwap_pe and adx_pe

            age_up, age_dn = i - flip_bar_up, i - flip_bar_dn
            flp_ce = (PINE_USE_FLIP and not flip_up_used and PINE_FLIP_MIN <= age_up <= PINE_FLIP_MAX and st_d[i] < 0
                      and lows[i] <= ema9s[i] + a * PINE_FLIP_TOL and closes[i] > ema9s[i] and closes[i] > opens[i]
                      and cpr_ce and vwap_ce and ((not PINE_USE_ADX) or dip[i] > dim[i]))
            flp_pe = (PINE_USE_FLIP and not flip_dn_used and PINE_FLIP_MIN <= age_dn <= PINE_FLIP_MAX and st_d[i] > 0
                      and highs[i] >= ema9s[i] - a * PINE_FLIP_TOL and closes[i] < ema9s[i] and closes[i] < opens[i]
                      and cpr_pe and vwap_pe and ((not PINE_USE_ADX) or dim[i] > dip[i]))

            cpr_w   = (cpr_t[i] - cpr_b[i]) / max(closes[i], 0.01) * 100.0 if not np.isnan(cpr_t[i]) else np.nan
            vwap_d  = abs(closes[i] - vwaps[i]) / max(closes[i], 0.01) * 100.0
            chop_ok = (not PINE_USE_CHOP) or (not np.isnan(chops[i]) and chops[i] < PINE_CHOP_MAX)
            cool_ok = (not PINE_USE_COOL) or (bsf[i] >= PINE_COOL_BARS)
            cprw_ok = (not PINE_USE_CPRW) or (not np.isnan(cpr_w) and cpr_w <= PINE_MAX_CPRW)
            vwpd_ok = vwap_d >= PINE_MIN_VWD
            chop_mkt = not (chop_ok and cool_ok and cprw_ok and vwpd_ok)
            chop_flp = not (cprw_ok and vwpd_ok and ((not PINE_FLIP_CHOP) or chop_ok))

            htf_bull = (not PINE_USE_HTF) or np.isnan(htf_c[i]) or (htf_d[i] < 0 and htf_c[i] > htf_e[i])
            htf_bear = (not PINE_USE_HTF) or np.isnan(htf_c[i]) or (htf_d[i] > 0 and htf_c[i] < htf_e[i])

            time_ok = (hhmm <= PINE_LAST_ENTRY_HHMM) and (not is_eod) and (mins_open >= 5)                       and not (restricted and PINE_USE_BLOCKLIST and hm_str in blocked)

            if PINE_USE_BLOCKLIST and hm_str in blocked:
                qf_fail.append(f"entry-time blocklist ({hm_str})")
            if QF_ON:
                qv = qf_vr[i]
                if QF_VOL_MIN > 0 and vols[i] > 0 and not np.isnan(qv) and qv < QF_VOL_MIN:
                    qf_fail.append(f"volume {qv:.2f}x < {QF_VOL_MIN}x avg")
                if not is_s1:
                    if (dt.hour * 60 + dt.minute + 5) < QF_S2_MIN_ENTRY_MINS:        # entry bar = next bar
                        qf_fail.append("entry before 09:30")
                    pv = qf_pv[i]
                    if QF_S2_PREV_VOL_MAX > 0 and not np.isnan(pv) and pv > QF_S2_PREV_VOL_MAX:
                        qf_fail.append(f"prev-day volume {pv:.2f}x > {QF_S2_PREV_VOL_MAX}x")
                if restricted and any(not f.startswith("entry-time blocklist") for f in qf_fail):
                    time_ok = False

            shd_ce = shd_pe = True
            if not is_s1:
                shd_ce = closes[i] > ema20s[i] and ema20s[i] > ema20s[i - 1] and (not np.isnan(rsis[i])) and rsis[i] >= PINE_RSI_BULL and ((not PINE_USE_NIFTY_S2) or bool(n_bull[i]))
                shd_pe = closes[i] < ema20s[i] and ema20s[i] < ema20s[i - 1] and (not np.isnan(rsis[i])) and rsis[i] <= PINE_RSI_BEAR and ((not PINE_USE_NIFTY_S2) or bool(n_bear[i]))

            base_ce = (ret_ce and not chop_mkt) or (flp_ce and not chop_flp)
            base_pe = (ret_pe and not chop_mkt) or (flp_pe and not chop_flp)
            sig_ce = time_ok and htf_bull and shd_ce and base_ce
            sig_pe = time_ok and htf_bear and shd_pe and base_pe

        trig_ce = pend_ce and trade_state == 0 and day_cnt < max_sig_day and not is_eod
        trig_pe = pend_pe and trade_state == 0 and day_cnt < max_sig_day and not is_eod and not trig_ce
        atr_p, vw_p, st_p = atrs[i - 1], vwaps[i - 1], st_v[i - 1]

        if trig_ce and not np.isnan(atr_p):
            ep = float(opens[i])
            sp = float(min(lows[i - 1], lows[i - 2])) - atr_p * sl_mult
            if USE_SL_TIGHTENER and sp < ep:
                tight = ep - (ep - sp) * SL_TIGHTEN_FACTOR
                if USE_VWAP_SL_CAP and (not np.isnan(vw_p)) and vw_p < ep and vw_p > tight:
                    tight = max(tight, vw_p - atr_p * 0.15)
                if USE_ST_SL_CAP and (not np.isnan(st_p)) and st_p < ep and st_p > tight:
                    tight = max(tight, st_p - atr_p * 0.15)
                if tight < ep:
                    sp = tight
            if max_sl_pc > 0:
                cap = ep * (1.0 - max_sl_pc / 100.0)
                if cap > sp and cap < ep:
                    sp = cap
            if sp >= ep:
                sp = ep - atr_p * min(0.50, max(0.20, sl_mult))
            trade_state, entry_px, sl_px = 1, ep, sp
            init_risk = max(ep - sp, 0.05)
            tp_px, tp_reached, is_trailing, peak_px = ep * (1.0 + tgt_pct / 100.0), False, False, ep
            entry_dt, entry_iv = dt, float(ivs[i - 1])
            entry_setup = "FLIP EMA9" if pend_flip_ce else "EMA9 RET"
            if pend_flip_ce:
                flip_up_used = True
            day_cnt += 1
            entry_qf = list(pend_qf)
            if collect:
                cur_sig = _new_sig("CE"); sig_log.append(cur_sig)
            last_day_signal = {
                "side": "CE", "setup": entry_setup, "entry_px": round(entry_px, 2),
                "sl_px": round(sl_px, 2), "tp_px": round(tp_px, 2), "entry_time": hm_str
            }

        elif trig_pe and not np.isnan(atr_p):
            ep = float(opens[i])
            sp = float(max(highs[i - 1], highs[i - 2])) + atr_p * sl_mult
            if USE_SL_TIGHTENER and sp > ep:
                tight = ep + (sp - ep) * SL_TIGHTEN_FACTOR
                if USE_VWAP_SL_CAP and (not np.isnan(vw_p)) and vw_p > ep and vw_p < tight:
                    tight = min(tight, vw_p + atr_p * 0.15)
                if USE_ST_SL_CAP and (not np.isnan(st_p)) and st_p > ep and st_p < tight:
                    tight = min(tight, st_p + atr_p * 0.15)
                if tight > ep:
                    sp = tight
            if max_sl_pc > 0:
                cap = ep * (1.0 + max_sl_pc / 100.0)
                if cap < sp and cap > ep:
                    sp = cap
            if sp <= ep:
                sp = ep + atr_p * min(0.50, max(0.20, sl_mult))
            trade_state, entry_px, sl_px = -1, ep, sp
            init_risk = max(sp - ep, 0.05)
            tp_px, tp_reached, is_trailing, peak_px = ep * (1.0 - tgt_pct / 100.0), False, False, ep
            entry_dt, entry_iv = dt, float(ivs[i - 1])
            entry_setup = "FLIP EMA9" if pend_flip_pe else "EMA9 RET"
            if pend_flip_pe:
                flip_dn_used = True
            day_cnt += 1
            entry_qf = list(pend_qf)
            if collect:
                cur_sig = _new_sig("PE"); sig_log.append(cur_sig)
            last_day_signal = {
                "side": "PE", "setup": entry_setup, "entry_px": round(entry_px, 2),
                "sl_px": round(sl_px, 2), "tp_px": round(tp_px, 2), "entry_time": hm_str
            }

        if trade_state != 0:
            long_ = trade_state == 1
            if long_:
                tp_hit, sl_hit = (not tp_reached) and highs[i] >= tp_px, lows[i] <= sl_px
            else:
                tp_hit, sl_hit = (not tp_reached) and lows[i] <= tp_px, highs[i] >= sl_px
            exit_px, exit_reason = np.nan, ""
            if tp_hit and not sl_hit:
                if TRAIL_AFTER_TGT:
                    tp_reached, is_trailing = True, True
                    peak_px = float(highs[i] if long_ else lows[i])
                    lock = entry_px + (tp_px - entry_px) * POST_TGT_LOCK_FRAC if long_ else entry_px - (entry_px - tp_px) * POST_TGT_LOCK_FRAC
                    if (long_ and lock > sl_px) or ((not long_) and lock < sl_px):
                        sl_px = lock
                else:
                    exit_px, exit_reason = tp_px, "TARGET HIT"
            elif sl_hit:
                exit_px = min(float(opens[i]), sl_px) if long_ else max(float(opens[i]), sl_px)
                exit_reason = "POST-TGT TRAIL EXIT" if tp_reached else ("1:1 RR BE / TRAIL EXIT" if is_trailing else "STOP LOSS")
            elif is_eod:
                exit_px, exit_reason = float(closes[i]), "EOD SQUARE-OFF"

            if not np.isnan(exit_px):
                pnl = ((exit_px - entry_px) if long_ else (entry_px - exit_px)) / entry_px * 100.0
                raw_trades.append({
                    "Trade_ID": f"S{strat_id}_{d}_{sym}_{entry_dt.strftime('%H%M')}", "Strategy": f"Strategy_{strat_id}",
                    "Date": str(d), "Symbol": sym, "Tier": tier_name, "Lot_Size": int(max(1, lot_size)),
                    "Setup": entry_setup, "Side": "CE" if long_ else "PE",
                    "Entry_Time": entry_dt.strftime("%H:%M"), "Exit_Time": dt.strftime("%H:%M"),
                    "Hold_Mins": max((dt - entry_dt).total_seconds() / 60.0, 5.0), "IV": entry_iv,
                    "Spot_Entry": round(entry_px, 2), "Spot_Exit": round(exit_px, 2),
                    "Spot_PnL_%": round(pnl, 3), "Exit_Reason": exit_reason})
                trade_state = 0
                if cur_sig is not None:
                    cur_sig.update({"status": "CLOSED", "exit_time": dt.strftime("%H:%M"), "exit_px": round(exit_px, 2), "exit_reason": exit_reason, "pnl_pct": round(pnl, 3)}); cur_sig = None
            elif tp_reached:
                if long_:
                    peak_px = max(peak_px, float(highs[i]))
                    pt = peak_px - float(atrs[i]) * POST_TGT_MUL
                    if pt > sl_px:
                        sl_px = pt
                else:
                    peak_px = min(peak_px, float(lows[i]))
                    pt = peak_px + float(atrs[i]) * POST_TGT_MUL
                    if pt < sl_px:
                        sl_px = pt
            else:
                sl_px, is_trailing = _apply_1to1_rr_be(
                    long_=long_, entry_px=entry_px, init_risk=init_risk,
                    extreme_px=float(highs[i] if long_ else lows[i]), cur_close=float(closes[i]),
                    atr_val=float(atrs[i]), sl_px=sl_px,
                    be_offset_pct=be_offset, is_trailing=is_trailing,
                )
                if PRE_TGT_TRAIL:
                    gain = ((highs[i] - entry_px) if long_ else (entry_px - lows[i])) / entry_px * 100.0
                    if gain >= TRAIL_ACT_PCT:
                        is_trailing = True
                        if long_:
                            nt = max(float(closes[i]) - float(atrs[i]) * ATR_TRAIL_MUL, entry_px * (1.0 + be_offset / 100.0))
                            if nt > sl_px:
                                sl_px = nt
                        else:
                            nt = min(float(closes[i]) + float(atrs[i]) * ATR_TRAIL_MUL, entry_px * (1.0 - be_offset / 100.0))
                            if nt < sl_px:
                                sl_px = nt

        pend_ce, pend_pe = sig_ce, sig_pe
        pend_flip_ce, pend_flip_pe = flp_ce, flp_pe
        pend_qf = qf_fail

    today_ist_date = datetime.now(IST).date()
    last_ltp = round(float(closes[-1]), 2)
    is_today_bar = (dates[-1] == today_ist_date)
    if trade_state != 0 and is_today_bar:
        long_ = trade_state == 1
        live = ((last_ltp - entry_px) if long_ else (entry_px - last_ltp)) / entry_px * 100.0
        block = {
            "symbol": sym, "tier": tier_name, "ltp": last_ltp, "status": "ACTIVE_CE" if long_ else "ACTIVE_PE",
            "side": "CE" if long_ else "PE", "setup": entry_setup, "entry_px": round(entry_px, 2),
            "sl_px": round(sl_px, 2), "tp_px": round(tp_px, 2), "entry_time": entry_dt.strftime("%H:%M"),
            "live_pnl_pct": round(live, 2)
        }
    elif last_day_signal is not None and is_today_bar:
        block = {
            "symbol": sym, "tier": tier_name, "ltp": last_ltp, "status": "CLOSED_TODAY",
            "side": last_day_signal["side"], "setup": last_day_signal["setup"], "entry_px": last_day_signal["entry_px"],
            "sl_px": last_day_signal["sl_px"], "tp_px": last_day_signal["tp_px"], "entry_time": last_day_signal["entry_time"],
            "live_pnl_pct": 0.0
        }
    else:
        block = dict(idle, ltp=last_ltp)
    if collect:
        if cur_sig is not None and trade_state != 0:
            cur_sig["pnl_pct"] = round(((last_ltp - entry_px) if trade_state == 1 else (entry_px - last_ltp)) / entry_px * 100.0, 2); cur_sig["ltp"] = last_ltp
        block["_sigs"] = sig_log
    return raw_trades, block


def extract_events_for_strategy(sym: str, df_prep: pd.DataFrame, lot_size: int, strat_id: int) -> tuple:
    if strat_id in (1, 2) and S12_SIGNAL_MODEL == "pine":
        return extract_pine_s12_events(sym, df_prep, lot_size, strat_id)
    return extract_symbol_raw_events(sym, df_prep, lot_size, strat_id)


def gather_all_signals(blocks_by: dict, trades_all: list, gaps=None) -> list:
    """Every S1/S2 signal of the last sessions (no quality filters, no daily cap), newest first, flagged with what the paper strategy did with it."""
    approved = {(str(t.get("Date")), t.get("Symbol"), t.get("Entry_Time")) for t in (trades_all or [])}
    out = []
    for sym, blk in (blocks_by or {}).items():
        for sg in blk.get("_sigs", []) or []:
            sg = dict(sg); sg["paper"] = (sg["date"], sym, sg["entry_time"]) in approved
            if gaps is not None: sg["gap_ok"] = gaps.ok(sym, sg["date"])
            sg["skipped_by"] = [] if sg["paper"] else ["option bid/ask gap too wide"] if sg.get("gap_ok") is False else (list(sg.get("qf_fail") or []) or ["daily trade limit / loss rule / capital"])
            out.append(sg)
    out.sort(key=lambda x: (x["date"], x["entry_time"], x["symbol"]), reverse=True)
    return out


def apply_strategy_daily_risk(raw_trades: list, blocks_map: dict, label_id: str, today_str: str, year_of=None, max_day=None, max_sym_year=None) -> tuple:      # year_of(date_str): backtest_multi_year.py counts the per-stock limit per year
    if max_day is None: max_day = SMALL_GAP_MAX_DAY if USE_SMALL_GAP and label_id in ("Strategy_1", "Strategy_2") else MAX_DAILY_TRADES_PER_STRAT
    if max_sym_year is None: max_sym_year = 10 ** 6 if USE_SMALL_GAP and label_id in ("Strategy_1", "Strategy_2") else MAX_TRADES_PER_SYM_1Y      # 5 a year would be used up in the first months on 15 stocks
    empty_meta = {
        "capital_cap": STRATEGY_CAPITAL_CAP,
        "day_start_capital": STRATEGY_CAPITAL_CAP,
        "day_end_capital": STRATEGY_CAPITAL_CAP,
        "available_capital": STRATEGY_CAPITAL_CAP,
        "trades_today": 0,
        "max_trades": max_day,
        "consecutive_losses": 0,
        "day_closed": False,
        "close_reason": "",
        "day_caps_by_date": {},
    }
    if not raw_trades:
        cleaned_blocks = {
            sym: {
                **blk,
                "status": "IDLE",
                "side": "-",
                "setup": "-",
                "entry_px": None,
                "sl_px": None,
                "tp_px": None,
                "entry_time": "-",
                "live_pnl_pct": 0.0,
            }
            for sym, blk in blocks_map.items()
        } if blocks_map else {}
        return [], cleaned_blocks, empty_meta

    sorted_events = sorted(raw_trades, key=lambda r: (r["Date"], r["Entry_Time"], r["Exit_Time"], r["Symbol"]))
    events_by_date = {}
    for ev in sorted_events:
        events_by_date.setdefault(ev["Date"], []).append(ev)

    all_dates = sorted(events_by_date.keys())
    all_dates_with_today = sorted(set(all_dates + [today_str])) if today_str not in all_dates else all_dates

    approved_trades = []
    day_pools = {}
    today_approved_by_sym = {}
    sym_1y_counts = {}
    running_capital = STRATEGY_CAPITAL_CAP

    for d_str in all_dates_with_today:
        day_start_cap = max(0.0, round(float(running_capital), 2))
        pool = {
            "start_cap": day_start_cap,
            "avail_cap": day_start_cap,
            "day_net_pnl": 0.0,
            "trades_cnt": 0,
            "consec_losses": 0,
            "closed": False,
            "closed_at_time": "99:99",
            "reason": "",
            "open_positions": [],
        }
        day_pools[d_str] = pool

        for ev in events_by_date.get(d_str, []):
            ent_t = ev["Entry_Time"]
            sym_key = ev["Symbol"] if year_of is None else (ev["Symbol"], year_of(d_str))

            still_open = []
            for ex_t, rel_cap, rel_pnl in pool["open_positions"]:
                if ex_t <= ent_t:
                    pool["avail_cap"] = max(0.0, pool["avail_cap"] + rel_cap + rel_pnl)
                    if rel_pnl < 0:
                        pool["consec_losses"] += 1
                        if pool["consec_losses"] >= MAX_CONSECUTIVE_LOSSES and not pool["closed"]:
                            pool["closed"] = True
                            pool["closed_at_time"] = ex_t
                            pool["reason"] = f"Day closed at {ex_t} after {pool['consec_losses']} consecutive losses"
                    elif rel_pnl > 0:
                        pool["consec_losses"] = 0
                else:
                    still_open.append((ex_t, rel_cap, rel_pnl))
            pool["open_positions"] = still_open

            if pool["closed"] and ent_t >= pool["closed_at_time"]:
                continue
            if pool["trades_cnt"] >= max_day:
                pool["closed"] = True
                pool["reason"] = f"Max {max_day} trades/day reached"
                continue
            if sym_1y_counts.get(sym_key, 0) >= max_sym_year:
                continue

            opt_leg = calc_atm_option_leg(
                spot_entry=ev["Spot_Entry"],
                spot_exit=ev["Spot_Exit"],
                hold_mins=ev["Hold_Mins"],
                iv=ev["IV"],
                side=ev["Side"],
                lot_size=ev["Lot_Size"],
                available_strat_cap=pool["avail_cap"],
            )
            if not opt_leg.get("affordable"):
                continue

            cap_used = opt_leg["buy_val"]
            net_pnl = opt_leg["net_pnl"]

            pool["avail_cap"] = max(0.0, pool["avail_cap"] - cap_used)
            pool["day_net_pnl"] = round(pool["day_net_pnl"] + net_pnl, 2)
            pool["trades_cnt"] += 1
            sym_1y_counts[sym_key] = sym_1y_counts.get(sym_key, 0) + 1
            pool["open_positions"].append((ev["Exit_Time"], cap_used, net_pnl))

            if pool["trades_cnt"] >= max_day and not pool["closed"]:
                pool["closed"] = True
                pool["closed_at_time"] = ent_t
                pool["reason"] = f"Completed max {max_day} trades/day"

            trade_rec = {
                "Trade_ID": f"{label_id}_{ev['Trade_ID']}",
                "Strategy": label_id,
                "Date": ev["Date"],
                "Symbol": ev["Symbol"],
                "Tier": ev["Tier"],
                "Setup": ev["Setup"],
                "Side": ev["Side"],
                "Entry_Time": ev["Entry_Time"],
                "Exit_Time": ev["Exit_Time"],
                "Spot_Entry": ev["Spot_Entry"],
                "Spot_Exit": ev["Spot_Exit"],
                "Spot_PnL_%": ev["Spot_PnL_%"],
                "Exit_Reason": ev["Exit_Reason"],
                "Strike_ATM": opt_leg["strike"],
                "Opt_Entry": opt_leg["opt_entry"],
                "Opt_Exit": opt_leg["opt_exit"],
                "Qty": opt_leg["qty"],
                "Capital_Used": cap_used,
                "Gross_PnL_Rs": opt_leg["gross_pnl"],
                "Total_Cost_Rs": opt_leg["total_cost"],
                "Net_PnL_Rs": net_pnl,
                "Net_ROI_%": opt_leg["net_pct"],
            }
            approved_trades.append(trade_rec)
            if d_str == today_str:
                today_approved_by_sym[ev["Symbol"]] = trade_rec

        for ex_t, rel_cap, rel_pnl in sorted(pool["open_positions"], key=lambda x: x[0]):
            pool["avail_cap"] = max(0.0, pool["avail_cap"] + rel_cap + rel_pnl)
            if rel_pnl < 0:
                pool["consec_losses"] += 1
                if pool["consec_losses"] >= MAX_CONSECUTIVE_LOSSES and not pool["closed"]:
                    pool["closed"] = True
                    pool["closed_at_time"] = ex_t
                    pool["reason"] = f"Day closed at {ex_t} after {pool['consec_losses']} consecutive losses"
            elif rel_pnl > 0:
                pool["consec_losses"] = 0
        pool["open_positions"] = []

        day_end_cap = max(0.0, round(day_start_cap + pool["day_net_pnl"], 2))
        pool["end_cap"] = day_end_cap
        running_capital = day_end_cap

    day_caps_by_date = {
        d_k: {
            "day_start_capital": p_v["start_cap"],
            "day_end_capital": p_v["end_cap"],
            "day_net_pnl": p_v["day_net_pnl"],
        }
        for d_k, p_v in day_pools.items()
    }

    today_meta = empty_meta.copy()
    today_meta["day_caps_by_date"] = day_caps_by_date
    if today_str in day_pools:
        p = day_pools[today_str]
        today_meta = {
            "capital_cap": p["start_cap"],
            "day_start_capital": p["start_cap"],
            "day_end_capital": p["end_cap"],
            "available_capital": round(p["avail_cap"], 2),
            "trades_today": p["trades_cnt"],
            "max_trades": max_day,
            "consecutive_losses": p["consec_losses"],
            "day_closed": p["closed"],
            "close_reason": p["reason"],
            "day_caps_by_date": day_caps_by_date,
        }

    updated_blocks = {}
    if blocks_map:
        for sym, blk in blocks_map.items():
            b_copy = blk.copy()
            if sym in today_approved_by_sym:
                tr = today_approved_by_sym[sym]
                b_copy["status"] = "CLOSED_TODAY"
                b_copy["side"] = tr["Side"]
                b_copy["setup"] = tr["Setup"]
                b_copy["entry_px"] = tr["Spot_Entry"]
                b_copy["entry_time"] = tr["Entry_Time"]
                b_copy["live_pnl_pct"] = 0.0
            elif (
                b_copy.get("status") in ("ACTIVE_CE", "ACTIVE_PE")
                and not today_meta["day_closed"]
                and today_meta["trades_today"] < max_day
            ):
                pass
            else:
                b_copy["status"] = "IDLE"
                b_copy["side"] = "-"
                b_copy["setup"] = "-"
                b_copy["entry_px"] = None
                b_copy["sl_px"] = None
                b_copy["tp_px"] = None
                b_copy["entry_time"] = "-"
                b_copy["live_pnl_pct"] = 0.0
            updated_blocks[sym] = b_copy

    return approved_trades, updated_blocks, today_meta


def merge_and_save_csv(new_trades: list, csv_path: Path, overwrite_mode: bool = False) -> pd.DataFrame:
    cols = [
        "Trade_ID", "Strategy", "Date", "Symbol", "Tier", "Setup", "Side",
        "Entry_Time", "Exit_Time", "Spot_Entry", "Spot_Exit", "Spot_PnL_%",
        "Exit_Reason", "Strike_ATM", "Opt_Entry", "Opt_Exit", "Qty",
        "Capital_Used", "Gross_PnL_Rs", "Total_Cost_Rs", "Net_PnL_Rs", "Net_ROI_%"
    ]
    df_existing = pd.DataFrame(columns=cols) if overwrite_mode else (pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame(columns=cols))
    df_new = pd.DataFrame(new_trades, columns=cols) if new_trades else pd.DataFrame(columns=cols)

    combined = pd.concat([df_existing, df_new], ignore_index=True)
    if not combined.empty:
        combined = combined.drop_duplicates(subset=["Trade_ID"], keep="last")
        combined = combined.sort_values(["Date", "Entry_Time", "Symbol"], ascending=[False, False, True]).reset_index(drop=True)
    combined.to_csv(csv_path, index=False)
    shutil.copyfile(csv_path, DOCS_DIR / csv_path.name)
    return combined


def build_strategy_summary(df: pd.DataFrame, risk_meta: dict) -> dict:
    day_caps_map = risk_meta.get("day_caps_by_date", {}) if risk_meta else {}
    if df.empty:
        return {
            "total_trades": 0, "wins": 0, "losses": 0, "win_rate": 0.0,
            "gross_pnl": 0.0, "total_charges": 0.0, "net_pnl": 0.0,
            "risk_status": risk_meta,
            "daily_calendar": {}, "recent_trades": []
        }

    total_trades = int(len(df))
    wins = int((df["Net_PnL_Rs"] > 0).sum())
    losses = total_trades - wins
    win_rate = round((wins / total_trades) * 100.0, 2)
    gross_pnl = round(float(df["Gross_PnL_Rs"].sum()), 2)
    total_charges = round(float(df["Total_Cost_Rs"].sum()), 2)
    net_pnl = round(float(df["Net_PnL_Rs"].sum()), 2)

    cal_map = {}
    for dt_str, grp in df.groupby("Date"):
        d_str = str(dt_str)
        d_wins = int((grp["Net_PnL_Rs"] > 0).sum())
        d_net = round(float(grp["Net_PnL_Rs"].sum()), 2)
        cap_info = day_caps_map.get(d_str, {})
        cal_map[d_str] = {
            "date": d_str,
            "trades": int(len(grp)),
            "wins": d_wins,
            "losses": int(len(grp) - d_wins),
            "day_start_capital": cap_info.get("day_start_capital", STRATEGY_CAPITAL_CAP),
            "day_end_capital": cap_info.get("day_end_capital", round(STRATEGY_CAPITAL_CAP + d_net, 2)),
            "net_pnl": d_net,
            "gross_pnl": round(float(grp["Gross_PnL_Rs"].sum()), 2),
            "charges": round(float(grp["Total_Cost_Rs"].sum()), 2),
            "items": grp.head(100).to_dict(orient="records"),
        }

    return {
        "total_trades": total_trades,
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
        "gross_pnl": gross_pnl,
        "total_charges": total_charges,
        "net_pnl": net_pnl,
        "risk_status": risk_meta,
        "daily_calendar": cal_map,
        "recent_trades": df.head(300).to_dict(orient="records"),
    }


_STATE_LOCK = threading.Lock()


def load_engine_state(today_str: str) -> dict:
    if STATE_JSON_FILE.exists():
        try:
            d = json.loads(STATE_JSON_FILE.read_text(encoding="utf-8"))
            if d.get("date") == today_str:
                d.setdefault("sent_keys", [])
                return d
        except Exception:
            pass
    return {"date": today_str, "sent_keys": []}


def save_engine_state(state: dict):
    STATE_JSON_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def send_telegram(msg: str) -> bool:
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        print("[TELEGRAM] not sent: TG_BOT_TOKEN / TG_CHAT_ID secret is missing")
        return False
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage",
            json={"chat_id": TG_CHAT_ID, "text": msg, "parse_mode": "HTML"},
            timeout=10,
        )
        if r.status_code != 200:
            print(f"[TELEGRAM] failed HTTP {r.status_code}: {r.text[:200]}")
        return r.status_code == 200
    except Exception as e:
        print(f"[TELEGRAM] failed: {type(e).__name__}")          # the exception text can contain the bot token
        return False


def main():
    now_ist = datetime.now(IST)
    print(f"[{now_ist.strftime('%Y-%m-%d %H:%M:%S IST')}] Running Tri-Strategy + Combos Engine (Mode={RUN_MODE}, start gates aligned to Pine)...")

    if not DHAN_ACCESS_TOKEN or not DHAN_CLIENT_ID:
        print("[ERROR] Missing DHAN_CLIENT_ID or DHAN_ACCESS_TOKEN!")
        return

    inst_map = load_dhan_instrument_map(WATCHLIST)

    if RUN_MODE == "test":
        df_n = fetch_dhan_intraday_5m(inst_map["NIFTY"], days_back=5)
        send_telegram(f"Tri-Strategy + Combos Engine TEST OK | Mapped: {len(inst_map)}/221 | NIFTY Closed Bars: {len(df_n)}")
        return

    def git_push_updates(msg: str):
        try:
            subprocess.run(["git", "config", "user.name", "github-actions[bot]"], check=False)
            subprocess.run(["git", "config", "user.email", "github-actions[bot]@users.noreply.github.com"], check=False)
            subprocess.run(["git", "add", "data/", "docs/"], check=False)
            diff = subprocess.run(["git", "diff", "--staged", "--quiet"])
            if diff.returncode != 0:
                subprocess.run(["git", "commit", "-m", msg], check=False)
                subprocess.run(["git", "pull", "--rebase", "origin", "main"], check=False)
                subprocess.run(["git", "push"], check=False)
                print(f"[GIT] Pushed update: {msg}")
        except Exception as ge:
            print(f"[GIT WARN] {ge}")

    top3_frames = {}                                                  # newest candles of the scan, for top3_live.py
    def top3_update():
        """Top 3 Strategy tab. Runs after the S1/S2 push, so it never delays those signals; any error stays here."""
        try:                                                          # 30-minute breakout page (breakout_live.py): paper signals on the NIFTY 50 stocks; first, because it is quick and its entries are time critical
            import breakout_live
            breakout_live.update(top3_frames, inst_map, fetch_dhan_intraday_5m, datetime.now(IST))
            git_push_updates(f"chore: 30-min breakout {datetime.now(IST).strftime('%H:%M IST')} [skip ci]")
        except Exception as e2:
            print(f"[WARN] 30-minute breakout page not updated: {e2!r}")
        try:
            import top3_live
            top3_live.update(top3_frames, inst_map, fetch_dhan_intraday_5m, datetime.now(IST))
            git_push_updates(f"chore: top 3 matches {datetime.now(IST).strftime('%H:%M IST')} [skip ci]")
        except Exception as e3:
            print(f"[WARN] top 3 tab not updated: {e3!r}")
        try:                                                          # CPR Strategy tab (cpr_atr_strategy.py): live signals, paper trades, today's selection
            import cpr_atr_strategy
            cpr_atr_strategy.update(top3_frames, inst_map, fetch_dhan_intraday_5m, datetime.now(IST))
            git_push_updates(f"chore: CPR strategy live {datetime.now(IST).strftime('%H:%M IST')} [skip ci]")
        except Exception as e4:
            print(f"[WARN] CPR strategy tab not updated: {e4!r}")
        try:                                                          # CPR Final Rule tab (cpr_final_rule.py): live signals + paper trades, no real orders
            import cpr_final_rule
            cpr_final_rule.update(top3_frames, inst_map, fetch_dhan_intraday_5m, datetime.now(IST))
            git_push_updates(f"chore: CPR final rule {datetime.now(IST).strftime('%H:%M IST')} [skip ci]")
        except Exception as e5:
            print(f"[WARN] CPR final rule tab not updated: {e5!r}")
        try:                                                          # new home page (strategy_board.py): every strategy scored with one common rule; must run last, it reads the files above
            import strategy_board
            strategy_board.update(top3_frames, datetime.now(IST))
            git_push_updates(f"chore: strategy board {datetime.now(IST).strftime('%H:%M IST')} [skip ci]")
        except Exception as e6:
            print(f"[WARN] strategy board not updated: {e6!r}")

    def execute_scan_cycle(days_back: int, send_live_alerts: bool = False, overwrite_csv: bool = False, use_chunked_1y: bool = False):
        cycle_now = datetime.now(IST)
        cycle_today = cycle_now.strftime("%Y-%m-%d")
        engine_state = load_engine_state(cycle_today)
        sent_set = set(engine_state.get("sent_keys", []))
        print(f"[{cycle_now.strftime('%H:%M:%S IST')}] Starting 221-symbol scan (days_back={days_back}, chunked_1y={use_chunked_1y}, entries from bar-open gates)...")

        nifty_reg = pd.DataFrame()
        if "NIFTY" in inst_map:
            try:
                test_payload = {
                    "securityId": "13",
                    "exchangeSegment": "IDX_I",
                    "instrument": "INDEX",
                    "interval": "5",
                    "oi": False,
                    "fromDate": (cycle_now - timedelta(days=5)).strftime("%Y-%m-%d"),
                    "toDate": (cycle_now + timedelta(days=1)).strftime("%Y-%m-%d"),
                }
                r_chk = requests.post(f"{DHAN_BASE_URL}/charts/intraday", headers=dhan_headers(), json=test_payload, timeout=15)
                if r_chk.status_code != 200:
                    print(f"[FATAL DHAN API ERROR] HTTP {r_chk.status_code}: {r_chk.text[:300]}")
                    send_telegram(f"DhanHQ API Error (HTTP {r_chk.status_code}) — renew DHAN_ACCESS_TOKEN in GitHub Secrets.")
                    return
            except Exception as chk_e:
                print(f"[FATAL DHAN CONNECTION ERROR] {chk_e}")
                return

            df_n = fetch_dhan_intraday_chunked(inst_map["NIFTY"], total_days=days_back) if use_chunked_1y else fetch_dhan_intraday_5m(inst_map["NIFTY"], days_back=days_back, drop_unclosed_bar=True)
            print(f"[PREFLIGHT OK] Mapped {len(inst_map)}/221 symbols | NIFTY 5m bars fetched: {len(df_n)}")
            if not df_n.empty:
                df_n = prepare_symbol_df(df_n)
                df_n["nifty_bull"] = (df_n["st_dir"].shift(1) == -1) & (df_n["close"].shift(1) > df_n["ema20"].shift(1))
                df_n["nifty_bear"] = (df_n["st_dir"].shift(1) == 1)  & (df_n["close"].shift(1) < df_n["ema20"].shift(1))
                nifty_reg = df_n[["datetime", "nifty_bull", "nifty_bear"]].sort_values("datetime").reset_index(drop=True)

        raw_by_strat = {1: [], 2: [], 3: []}
        top3_frames.clear()
        light_frames = {}
        setups_today, setups_ltp = {}, {}                             # live_setups.py: filled by _process_symbol, live scans only
        blocks_by_strat = {1: {}, 2: {}, 3: {}}

        def _process_symbol(item):
            sym, info = item
            df_raw = fetch_dhan_intraday_chunked(info, total_days=days_back) if use_chunked_1y else fetch_dhan_intraday_5m(info, days_back=days_back, drop_unclosed_bar=True)
            idle_b = {"symbol": sym, "tier": get_symbol_tier_info(sym)[0], "ltp": 0.0, "status": "IDLE", "side": "-", "setup": "-", "entry_px": None, "sl_px": None, "tp_px": None, "entry_time": "-", "live_pnl_pct": 0.0}
            if df_raw.empty or len(df_raw) < 35:
                return sym, [], idle_b, [], idle_b, [], idle_b

            if not use_chunked_1y: top3_frames[sym] = df_raw
            df_prep = prepare_symbol_df(df_raw)
            if not nifty_reg.empty and sym != "NIFTY":
                df_prep = pd.merge_asof(df_prep, nifty_reg, on="datetime", direction="backward")
            else:
                df_prep["nifty_bull"] = True
                df_prep["nifty_bear"] = True

            if not use_chunked_1y and sym not in ("NIFTY", "BANKNIFTY", "FINNIFTY"):
                light_frames[sym] = df_raw[["datetime", "open", "high", "low", "close", "volume", "is_forming"]]
                try:
                    import live_setups
                    setups_today[sym] = live_setups.symbol_trades(live_setups.arrays(df_prep), only_last=True, tgt=get_symbol_tier_info(sym)[1]); setups_ltp[sym] = float(df_prep["close"].iloc[-1])
                except Exception as le:
                    print(f"[WARN] live setups {sym}: {le!r}")
            lot_sz = int(info.get("lotSize", 1))
            r1, b1 = extract_events_for_strategy(sym, df_prep, lot_sz, strat_id=1)
            r2, b2 = extract_events_for_strategy(sym, df_prep, lot_sz, strat_id=2)
            r3, b3 = extract_events_for_strategy(sym, df_prep, lot_sz, strat_id=3)
            if S12_SIGNAL_MODEL == "pine":                           # every S1/S2 signal of the last sessions, no filters / caps (for the "all signals" tables)
                tail = df_prep.tail(520).reset_index(drop=True); keep_dates = {str(x) for x in tail["date"].unique()[1:]}      # first date in the tail is partial
                for sid_, bb in ((1, b1), (2, b2)):
                    try:
                        _u = extract_pine_s12_events(sym, tail, lot_sz, sid_, restricted=False, collect=True)[1].get("_sigs", [])
                        _r = extract_pine_s12_events(sym, tail, lot_sz, sid_, restricted=True, collect=True)[1].get("_sigs", [])     # a restricted-only trade can exist when an earlier unfiltered trade still occupied the symbol
                        _seen = {(x["date"], x["entry_time"]) for x in _u}
                        bb["_sigs"] = [x for x in _u + [y for y in _r if (y["date"], y["entry_time"]) not in _seen] if x["date"] in keep_dates]
                    except Exception as e:
                        print(f"[WARN] all-signals {sym} S{sid_}: {e!r}"); bb["_sigs"] = []
            return sym, r1, b1, r2, b2, r3, b3

        workers = 3 if use_chunked_1y else 5
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_process_symbol, kv) for kv in inst_map.items()]
            done = 0
            for fut in as_completed(futures):
                done += 1
                sym, r1, b1, r2, b2, r3, b3 = fut.result()
                raw_by_strat[1].extend(r1)
                raw_by_strat[2].extend(r2)
                raw_by_strat[3].extend(r3)
                blocks_by_strat[1][sym] = b1
                blocks_by_strat[2][sym] = b2
                blocks_by_strat[3][sym] = b3
                if done % 40 == 0 or done == len(inst_map):
                    print(f"[PROGRESS] Processed {done}/{len(inst_map)} symbols...")

        print(f"[DATA] {sum(1 for b in blocks_by_strat[2].values() if b.get('ltp'))}/{len(inst_map)} stocks loaded, scan took {(datetime.now(IST) - cycle_now).total_seconds():.0f}s, {FETCH_STATS}", flush=True)
        FETCH_STATS.update(http429=0, failed=0)
        gaps = None
        if USE_SMALL_GAP:                                             # Strategy 1 and 2: only stocks with a small option bid/ask gap
            import option_gap
            gaps = option_gap.load()
            for sid_ in (1, 2):
                raw_by_strat[sid_] = [x for x in raw_by_strat[sid_] if gaps.ok(x["Symbol"], x["Date"])]
                for s_, b_ in blocks_by_strat[sid_].items():
                    if not gaps.ok(s_, cycle_today) and str(b_.get("status", "")).startswith("ACTIVE"): b_.update(status="IDLE", side="-", setup="-", entry_px=None, sl_px=None, tp_px=None, entry_time="-", live_pnl_pct=0.0)
            gaps.write(cycle_today); print(f"[GAP] {len(gaps.allowed(cycle_today))} small-gap stocks today, source: {gaps.table(cycle_today)[1]}")
        s1_trades_all, s1_blocks_map, s1_risk = apply_strategy_daily_risk(raw_by_strat[1], blocks_by_strat[1], "Strategy_1", cycle_today)
        s2_trades_all, s2_blocks_map, s2_risk = apply_strategy_daily_risk(raw_by_strat[2], blocks_by_strat[2], "Strategy_2", cycle_today)
        s3_trades_all, s3_blocks_map, s3_risk = apply_strategy_daily_risk(raw_by_strat[3], blocks_by_strat[3], "Strategy_3", cycle_today)

        if setups_today:
            try:
                import live_setups
                live_setups.write_live(setups_today, setups_ltp, datetime.now(IST))
            except Exception as le:
                print(f"[WARN] live setups not saved: {le!r}")

        s1_signals = gather_all_signals(blocks_by_strat[1], s1_trades_all, gaps)
        s2_signals = gather_all_signals(blocks_by_strat[2], s2_trades_all, gaps)
        if light_frames:
            try:
                import trend_live
                s3_votes = [(x["Symbol"], x["Side"], x["Date"], x["Entry_Time"]) for x in raw_by_strat[3]] + [(s_, b_["side"], cycle_today, b_["entry_time"]) for s_, b_ in blocks_by_strat[3].items() if str(b_.get("status", "")).startswith("ACTIVE") and ":" in str(b_.get("entry_time"))]
                trend_live.update(light_frames, s2_signals, df_n, datetime.now(IST), s1=s1_signals, s3=s3_votes, setups=setups_today)
            except Exception as te:
                print(f"[WARN] trend ride / candles not saved: {te!r}")
            try:
                import strategy_check
                strategy_check.build(datetime.now(IST))
            except Exception as ce:
                print(f"[WARN] strategy check not saved: {ce!r}")
            try:
                import order_flow
                from cpr_swing_scanner import SECTOR_OF
                order_flow.write_live({s_: d_ for s_, d_ in light_frames.items() if s_ not in ("NIFTY", "BANKNIFTY", "FINNIFTY")}, SECTOR_OF, datetime.now(IST), oi=order_flow.futures_oi(DHAN_BASE_URL, {**dhan_headers(), "client-id": DHAN_CLIENT_ID}, datetime.now(IST)))
            except Exception as oe:
                print(f"[WARN] order flow not saved: {oe!r}")

        combo_results = {}
        all_combo_trades = []
        for combo_key, s_ids in STRATEGY_COMBOS.items():
            if len(s_ids) < 2:
                continue
            merged_raw = []
            for sid in s_ids:
                for ev in raw_by_strat[sid]:
                    ev_copy = ev.copy()
                    ev_copy["Source_Strategy"] = f"Strategy_{sid}"
                    ev_copy["Setup"] = f"S{sid}:{ev['Setup']}"
                    merged_raw.append(ev_copy)
            c_trades, _, c_risk = apply_strategy_daily_risk(merged_raw, {}, combo_key, cycle_today)
            c_df = pd.DataFrame(c_trades)
            combo_results[combo_key] = {
                "strategies": s_ids,
                "label": "+".join(f"S{sid}" for sid in s_ids),
                "summary": build_strategy_summary(c_df, c_risk),
            }
            all_combo_trades.extend(c_trades)

        if send_live_alerts and TG_ALERT_MODE == "s2_strong":
            def _history(sym_, days_):
                d_ = fetch_dhan_intraday_5m(inst_map[sym_], days_back=days_, drop_unclosed_bar=True)
                return d_ if d_.empty else prepare_symbol_df(d_)
            s2_alerts.send_strong_s2(s2_signals, datetime.now(IST), sent_set, _history, send_telegram, QF_S2_PREV_VOL_MAX if QF_ON else 0.0)
        elif send_live_alerts:
            for s_lbl, b_map, t_list, r_meta in [
                ("Strategy 1", s1_blocks_map, s1_trades_all, s1_risk),
                ("Strategy 2 (Anti-SL)", s2_blocks_map, s2_trades_all, s2_risk),
                ("Strategy 3 (SMC)", s3_blocks_map, s3_trades_all, s3_risk),
            ]:
                for sym, blk in b_map.items():
                    if blk["status"] in ("ACTIVE_CE", "ACTIVE_PE"):
                        e_key = f"ENTRY_{cycle_today}_{s_lbl}_{sym}_{blk['side']}_{blk['entry_time']}"
                        with _STATE_LOCK:
                            is_new_entry = e_key not in sent_set
                            if is_new_entry:
                                sent_set.add(e_key)
                        if is_new_entry:
                            send_telegram("\n".join([
                                f"<b>BUY {blk['side']} SIGNAL — {sym}</b> [{s_lbl}]",
                                f"<b>Setup:</b> {blk['setup']} | <b>Bar Time:</b> {blk['entry_time']} IST",
                                f"<b>Spot Entry:</b> INR {blk['entry_px']} | <b>LTP:</b> INR {blk['ltp']}",
                                f"<b>SL:</b> INR {blk['sl_px']} | <b>Target:</b> INR {blk['tp_px']}",
                                f"<b>Sync:</b> {cycle_now.strftime('%H:%M:%S IST')} | <b>Trades:</b> {r_meta['trades_today']}/{r_meta['max_trades']}",
                            ]))

                for tr in t_list:
                    if tr["Date"] == cycle_today:
                        x_key = f"EXIT_{tr['Trade_ID']}_{tr['Exit_Time']}"
                        with _STATE_LOCK:
                            is_new_exit = x_key not in sent_set
                            if is_new_exit:
                                sent_set.add(x_key)
                        if is_new_exit:
                            x_icon = "WIN" if tr["Net_PnL_Rs"] > 0 else "LOSS"
                            send_telegram("\n".join([
                                f"{x_icon} <b>PAPER EXIT — {tr['Symbol']} {tr['Side']}</b> [{s_lbl} • {tr['Setup']}]",
                                f"<b>Time:</b> {tr['Entry_Time']} -> {tr['Exit_Time']} IST ({tr['Exit_Reason']})",
                                f"<b>ATM {tr['Strike_ATM']}:</b> INR {tr['Opt_Entry']} -> INR {tr['Opt_Exit']} (Qty: {tr['Qty']})",
                                f"<b>Net P&L:</b> INR {tr['Net_PnL_Rs']:+,.2f} ({tr['Net_ROI_%']:+.1f}%)",
                            ]))

                if r_meta["day_closed"]:
                    c_key = f"DAY_CLOSED_{cycle_today}_{s_lbl}_{r_meta['close_reason']}"
                    with _STATE_LOCK:
                        is_new_close = c_key not in sent_set
                        if is_new_close:
                            sent_set.add(c_key)
                    if is_new_close:
                        send_telegram(
                            f"<b>{s_lbl} DAY CLOSED</b> ({cycle_today}) — {r_meta['close_reason']} "
                            f"[Trades: {r_meta['trades_today']}/{r_meta['max_trades']}, Consec Losses: {r_meta['consecutive_losses']}]"
                        )

        engine_state["sent_keys"] = sorted(list(sent_set))
        save_engine_state(engine_state)

        s1_blocks_ordered = [s1_blocks_map.get(s, {"symbol": s, "tier": get_symbol_tier_info(s)[0], "ltp": 0.0, "status": "IDLE", "side": "-", "setup": "-", "entry_px": None, "sl_px": None, "tp_px": None, "entry_time": "-", "live_pnl_pct": 0.0}) for s in WATCHLIST]
        s2_blocks_ordered = [s2_blocks_map.get(s, {"symbol": s, "tier": get_symbol_tier_info(s)[0], "ltp": 0.0, "status": "IDLE", "side": "-", "setup": "-", "entry_px": None, "sl_px": None, "tp_px": None, "entry_time": "-", "live_pnl_pct": 0.0}) for s in WATCHLIST]
        for _b in s1_blocks_ordered + s2_blocks_ordered:
            _b.pop("_sigs", None)
        s3_blocks_ordered = [s3_blocks_map.get(s, {"symbol": s, "tier": get_symbol_tier_info(s)[0], "ltp": 0.0, "status": "IDLE", "side": "-", "setup": "-", "entry_px": None, "sl_px": None, "tp_px": None, "entry_time": "-", "live_pnl_pct": 0.0}) for s in WATCHLIST]

        df_s1_full = merge_and_save_csv(s1_trades_all, CSV_S1_FILE, overwrite_mode=overwrite_csv)
        df_s2_full = merge_and_save_csv(s2_trades_all, CSV_S2_FILE, overwrite_mode=overwrite_csv)
        df_s3_full = merge_and_save_csv(s3_trades_all, CSV_S3_FILE, overwrite_mode=overwrite_csv)
        merge_and_save_csv(all_combo_trades, CSV_COMBOS_FILE, overwrite_mode=overwrite_csv)

        mode_label = f"1Y Backtest ({days_back}d, bar-open IST)" if use_chunked_1y else f"{days_back}d Scan (bar-open IST)"
        web_payload = {
            "updated_ist": cycle_now.strftime("%Y-%m-%d %H:%M:%S IST"),
            "date": cycle_today,
            "mode": mode_label,
            "total_symbols": len(WATCHLIST),
            "risk_config": {
                "capital_per_strategy": STRATEGY_CAPITAL_CAP,
                "max_daily_trades_per_strategy": MAX_DAILY_TRADES_PER_STRAT,
                "max_consecutive_losses": MAX_CONSECUTIVE_LOSSES,
                "max_trades_per_symbol_day": MAX_TRADES_PER_SYM_DAY,
                "max_trades_per_symbol_1y": MAX_TRADES_PER_SYM_1Y,
                "min_start_mins_all": MIN_START_MINS_ALL,
                "first_entry_bar_ist": {"S1": first_entry_bar_label(S1_START_MINS), "S2": first_entry_bar_label(S2_START_MINS), "S3": first_entry_bar_label(S3_START_MINS)},
                "entry_time_blocklist_enabled": USE_ENTRY_TIME_BLOCKLIST,
            },
            "strategy1": {
                "name": f"Strategy 1 — Classic Trend-Day v2 ({first_entry_bar_label(S1_START_MINS)}+ IST, 9 EMA Retest + FLIP EMA9, 0.5x ATR SL)",
                "blocks": s1_blocks_ordered,
                "signals_recent": s1_signals,
                "paper": build_strategy_summary(df_s1_full, s1_risk),
                "all_entries_1y": df_s1_full.to_dict(orient="records"),
                "csv_url": "strategy1_unlimited_trades.csv",
            },
            "strategy2": {
                "name": f"Strategy 2 — Anti-SL Shielded v2 ({first_entry_bar_label(S2_START_MINS)}+ IST, RSI + 20EMA + NIFTY + BE Lock, 1.0x ATR SL)",
                "blocks": s2_blocks_ordered,
                "signals_recent": s2_signals,
                "paper": build_strategy_summary(df_s2_full, s2_risk),
                "all_entries_1y": df_s2_full.to_dict(orient="records"),
                "csv_url": "strategy2_unlimited_trades.csv",
            },
            "strategy3": {
                "name": f"Strategy 3 — SMC Retracement ({first_entry_bar_label(S3_START_MINS)}+ IST, FVG + Order Block Pullback + 2/4 Confluence)",
                "blocks": s3_blocks_ordered,
                "paper": build_strategy_summary(df_s3_full, s3_risk),
                "all_entries_1y": df_s3_full.to_dict(orient="records"),
                "csv_url": "strategy3_unlimited_trades.csv",
            },
            "combinations": combo_results,
        }
        WEB_DATA_JSON.write_text(json.dumps(web_payload, separators=(",", ":")), encoding="utf-8")      # compact: about half the size, so the page opens faster on a phone
        print(f"[DONE] Saved {WEB_DATA_JSON} ({mode_label}) | S1: {len(df_s1_full)} | S2: {len(df_s2_full)} | S3: {len(df_s3_full)} | Combos: {list(combo_results.keys())}")

    if RUN_MODE == "backtest1y":
        execute_scan_cycle(days_back=BACKTEST_DAYS, send_live_alerts=False, overwrite_csv=True, use_chunked_1y=True)
        git_push_updates(f"chore: publish {BACKTEST_DAYS}-day backtest (start gates aligned to Pine, S1/S2/S3 & combos) [skip ci]")
        return

    if RUN_MODE == "seed60d":
        execute_scan_cycle(days_back=60, send_live_alerts=False, overwrite_csv=True, use_chunked_1y=False)
        git_push_updates("chore: seed clean 60-day S1/S2/S3 & combo history [skip ci]")
        return

    if RUN_MODE == "live":
        execute_scan_cycle(days_back=5, send_live_alerts=True, overwrite_csv=False, use_chunked_1y=False)
        git_push_updates("chore: single live S1/S2/S3 scan update [skip ci]")
        top3_update()
        return

    print("[LIVE_DAY] Starting continuous market-hours loop until 15:20 IST...")
    loop_started = time.time()
    while True:
        cur_ist = datetime.now(IST)
        mins_now = cur_ist.hour * 60 + cur_ist.minute
        if LIVE_LOOP_MAX_MIN > 0 and (time.time() - loop_started) > LIVE_LOOP_MAX_MIN * 60:
            print(f"[{cur_ist.strftime('%H:%M:%S IST')}] LIVE_LOOP_MAX_MIN reached. Final sync & exit (next job continues).")
            execute_scan_cycle(days_back=5, send_live_alerts=True, overwrite_csv=False, use_chunked_1y=False)
            git_push_updates(f"chore: live loop handover {cur_ist.strftime('%H:%M IST')} [skip ci]")
            top3_update()
            break
        if mins_now > (15 * 60 + 20):
            print(f"[{cur_ist.strftime('%H:%M:%S IST')}] Market closed (>15:20 IST). Final sync & exit.")
            execute_scan_cycle(days_back=5, send_live_alerts=True, overwrite_csv=False, use_chunked_1y=False)
            git_push_updates("chore: final EOD tri-strategy update [skip ci]")
            top3_update()
            break

        if mins_now >= (9 * 60 + 15):
            execute_scan_cycle(days_back=5, send_live_alerts=True, overwrite_csv=False, use_chunked_1y=False)
            git_push_updates(f"chore: live 5m scan {cur_ist.strftime('%H:%M IST')} [skip ci]")
            top3_update()
        else:
            print(f"[{cur_ist.strftime('%H:%M:%S IST')}] Waiting for market open (09:15 IST)...")

        now_sec = datetime.now(IST)
        sec_to_next_5m = 300 - ((now_sec.minute % 5) * 60 + now_sec.second) + LIVE_SCAN_OFFSET_SEC
        time.sleep(max(5, sec_to_next_5m))


if __name__ == "__main__":
    main()
