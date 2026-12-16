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

# ==========================================
# 1. CONFIGURATION & SECRETS
# ==========================================
DHAN_CLIENT_ID     = os.environ.get("DHAN_CLIENT_ID", "").strip()
DHAN_ACCESS_TOKEN  = os.environ.get("DHAN_ACCESS_TOKEN", "").strip()
TG_BOT_TOKEN       = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID         = os.environ.get("TG_CHAT_ID", "").strip()
RUN_MODE           = os.environ.get("RUN_MODE", "live_day").strip().lower()

DHAN_BASE_URL      = "https://api.dhan.co/v2"
SCRIP_MASTER_URL   = "https://images.dhan.co/api-data/api-scrip-master.csv"

IST                = pytz.timezone("Asia/Kolkata")
DATA_DIR           = Path("data")
DOCS_DIR           = Path("docs")
DATA_DIR.mkdir(exist_ok=True)
DOCS_DIR.mkdir(exist_ok=True)

CSV_S1_FILE        = DATA_DIR / "strategy1_unlimited_trades.csv"
CSV_S2_FILE        = DATA_DIR / "strategy2_unlimited_trades.csv"
CSV_S3_FILE        = DATA_DIR / "strategy3_unlimited_trades.csv"
STATE_JSON_FILE    = DATA_DIR / "engine_state.json"
WEB_DATA_JSON      = DOCS_DIR / "data.json"

CAPITAL_PER_TRADE      = 20000.0
MAX_TRADES_PER_SYM_DAY = 6
LAST_ENTRY_HOUR        = 15
LAST_ENTRY_MIN         = 0
EOD_HOUR, EOD_MIN      = 15, 15

# Exact gemini-code-1797403973666.txt Parameters
USE_STRAT1         = True
USE_STRAT2         = True
USE_STRAT3         = True
ENTRY_MODE         = "Both (Retest OR SMC OB)"
NO_ENTRY_MINS      = 0
USE_MID_BLOCK      = False
MID_START_HM       = (11, 45)
MID_END_HM         = (13, 15)

S1_ALLOW_REV       = True
S1_ALLOW_5M50      = True
S1_ALLOW_ST_RET    = True
S1_WICK_TOL_FRAC   = 0.05
S1_ST_TOUCH_ATR    = 0.25
S1_MIN_BODY_ATR    = 0.50
S1_USE_EMA21       = True
S1_USE_VWAP        = True
S1_RESPECT_S2_SHD  = True

S2_START_MINS      = 25
S2_USE_RSI         = True
S2_RSI_LEN         = 14
S2_RSI_BULL        = 55.0
S2_RSI_BEAR        = 45.0
S2_USE_NIFTY       = True
S2_SL_MULT         = 1.0
S2_BE_LOCK_PCT     = 0.05

S3_USE_FVG         = True
S3_USE_OB          = True
S3_OWN_OB          = False
S3_MIN_SCORE       = 1
S3_SWEEP_BARS      = 8
S3_USE_RSI_DIV     = False
S3_DIV_LOOKBACK    = 12
S3_USE_VWAP_BAND   = False
S3_VWAP_BAND_MULT  = 1.5
S3_REQ_ADX         = False
S3_USE_CHOP        = False
S3_USE_CPR         = False
S3_SL_MULT         = 0.5

ST_PERIOD          = 10
ST_FACTOR          = 2.0
EMA9_LEN           = 9
EMA21_LEN          = 21
EMA20_LEN          = 20
C1_MIN_ATR         = 0.6
C1_BODY_RATIO      = 0.45
TOUCH_TOL          = 0.20

USE_FLIP_EMA9      = True
FLIP_MIN_BARS      = 1
FLIP_MAX_BARS      = 8
FLIP_TOUCH_TOL     = 0.20
FLIP_USE_CHOP      = False

USE_CHOP_IDX       = False
CHOP_LEN           = 14
CHOP_MAX           = 55.0
USE_ST_COOL        = False
ST_MIN_BARS        = 4
USE_HTF            = False
USE_CPR_WIDTH      = False
MAX_CPR_PCT        = 0.50
MIN_VWAP_DIST      = 0.0
USE_VWAP_X         = False
VWAP_WIN           = 24
VWAP_MAX_X         = 3
USE_ORB            = False
OR_MINS            = 15

USE_ADX            = False
ADX_LEN            = 14
ADX_MIN            = 20.0
ADX_RISING         = False
ADX_RISE_BARS      = 1
USE_VOL            = False
VOL_MULT           = 1.1
USE_CPR            = False

USE_QUALITY_SCORE  = True
MIN_QUALITY_SCORE  = 3
QUALITY_ADX_MIN    = 16.0
QUALITY_VOL_MULT   = 1.05
QUALITY_BODY_RATIO = 0.40
QUALITY_ATR_MIN    = 0.05
QUALITY_ATR_MAX    = 1.50

SWING_LEN          = 5
FVG_MIN_ATR        = 0.30
PD_LOOKBACK        = 100
BOX_EXTEND         = 35
SMC_USE_PD         = False

ATR_SL_MULT        = 0.5
USE_MAX_STOP_ATR   = True
MAX_STOP_ATR       = 2.5
TRAIL_AFTER_TGT    = True
POST_TGT_LOCK_FRAC = 0.50
POST_TGT_MUL       = 1.0
PRE_TGT_TRAIL      = True
ATR_TRAIL_MUL      = 1.2
TRAIL_ACT_PCT      = 0.25
BE_LOCK_S1         = False
BE_LOCK_PCT_S1     = 0.05

# ==========================================
# 2. SYMBOLS & TIER MAPPER
# ==========================================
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
    if t in TIER_2_SYMS:
        return "Tier 2 (0.55%)", 0.55
    if t in TIER_4_SYMS or any(k in t for k in ("SILVER", "CRUDE", "NATURALGAS", "NATGAS", "COPPER")):
        return "Tier 4 (0.85%)", 0.85
    return "Tier 3 (0.70%)", 0.70


# ==========================================
# 3. DHANHQ DATA & INSTRUMENT LOADER
# ==========================================
def dhan_headers() -> dict:
    return {
        "Content-Type": "application/json",
        "access-token": DHAN_ACCESS_TOKEN,
        "client-id": DHAN_CLIENT_ID,
    }


def load_dhan_instrument_map(nse_symbols: list) -> dict:
    inst_map = {k: v.copy() for k, v in INDEX_SECURITY_IDS.items() if k in nse_symbols}
    eq_lookup, lot_lookup = {}, {}
    try:
        r_eq = requests.get(f"{DHAN_BASE_URL}/instrument/NSE_EQ", headers=dhan_headers(), timeout=25)
        r_fno = requests.get(f"{DHAN_BASE_URL}/instrument/NSE_FNO", headers=dhan_headers(), timeout=25)
        if r_eq.status_code == 200 and len(r_eq.text) > 500:
            df_eq = pd.read_csv(io.StringIO(r_eq.text), low_memory=False)
            df_eq.columns = [c.strip() for c in df_eq.columns]
            sym_col = "UNDERLYING_SYMBOL" if "UNDERLYING_SYMBOL" in df_eq.columns else "SEM_TRADING_SYMBOL"
            id_col = "SECURITY_ID" if "SECURITY_ID" in df_eq.columns else "SEM_SMST_SECURITY_ID"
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
            for _, row in eq_df.iterrows():
                raw_s = str(row["SEM_TRADING_SYMBOL"]).strip().upper()
                clean_s = raw_s[:-3] if raw_s.endswith("-EQ") else raw_s
                sec_id = str(row["SEM_SMST_SECURITY_ID"]).strip().split(".")[0]
                if clean_s and sec_id and clean_s not in eq_lookup:
                    eq_lookup[clean_s] = sec_id
        except Exception as e:
            print(f"[WARN] Scrip master error: {e}")

    for sym in nse_symbols:
        if sym in inst_map:
            continue
        sec_id = eq_lookup.get(sym.upper().strip())
        if sec_id:
            inst_map[sym] = {
                "securityId": sec_id,
                "exchangeSegment": "NSE_EQ",
                "instrument": "EQUITY",
                "lotSize": int(float(lot_lookup.get(sym.upper().strip(), 1) or 1)),
                "is_mcx": False,
            }
    return inst_map


def fetch_dhan_intraday_5m(inst_info: dict, days_back: int = 5, drop_unclosed_bar: bool = True) -> pd.DataFrame:
    now_ist = datetime.now(IST)
    payload = {
        "securityId": str(inst_info["securityId"]),
        "exchangeSegment": inst_info["exchangeSegment"],
        "instrument": inst_info["instrument"],
        "interval": "5",
        "oi": False,
        "fromDate": (now_ist - timedelta(days=days_back)).strftime("%Y-%m-%d"),
        "toDate": (now_ist + timedelta(days=1)).strftime("%Y-%m-%d"),
    }
    try:
        r = None
        for attempt in range(4):
            r = requests.post(f"{DHAN_BASE_URL}/charts/intraday", headers=dhan_headers(), json=payload, timeout=20)
            if r.status_code == 429:
                time.sleep(1.2 * (attempt + 1))
                continue
            break
        if r is None or r.status_code != 200:
            return pd.DataFrame()
        data = r.json()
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
            "volume": np.array(data.get("volume", [0] * len(ts)), dtype=float),
        }).dropna(subset=["open", "high", "low", "close"]).sort_values("datetime").reset_index(drop=True)
        mins = df["datetime"].dt.hour * 60 + df["datetime"].dt.minute
        df = df[(mins >= 9 * 60 + 15) & (mins <= 15 * 60 + 29)].reset_index(drop=True)
        if drop_unclosed_bar and not df.empty and now_ist < (df["datetime"].iloc[-1] + timedelta(minutes=5)):
            df = df.iloc[:-1].reset_index(drop=True)
        return df
    except Exception:
        return pd.DataFrame()


# ==========================================
# 4. OPTION PRICING & CHARGES
# ==========================================
def bs_option_price(spot: float, strike: float, dte_days: float, iv: float, side: str, r: float = 0.07) -> float:
    T = max(dte_days / 365.0, 1.0 / (365.0 * 24.0))
    sigma = max(iv, 0.12)
    d1 = (math.log(spot / strike) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if side == "CE":
        return max(spot * norm.cdf(d1) - strike * math.exp(-r * T) * norm.cdf(d2), 0.50)
    return max(strike * math.exp(-r * T) * norm.cdf(-d2) - spot * norm.cdf(-d1), 0.50)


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
    turnover = buy_val + sell_val
    stt = round(sell_val * 0.001, 2)
    exch_txn = round(turnover * 0.0003503, 2)
    sebi_fee = round(turnover * 0.000001, 2)
    stamp = round(buy_val * 0.00003, 2)
    gst = round((brokerage + exch_txn + sebi_fee) * 0.18, 2)
    total = round(brokerage + stt + exch_txn + sebi_fee + stamp + gst, 2)
    return {"brokerage": brokerage, "taxes": round(total - brokerage, 2), "total_charges": total}


def calc_atm_option_leg(spot_entry: float, spot_exit: float, hold_mins: float, iv: float, side: str, lot_size: int) -> dict:
    dte_entry = 4.5
    dte_exit = max(dte_entry - (hold_mins / (60.0 * 24.0)), 0.1)
    lot = max(1, int(lot_size))
    strike = get_strike_for_delta(spot_entry, dte_entry, iv, side, 0.50)
    opt_ent = round(bs_option_price(spot_entry, strike, dte_entry, iv, side), 2)
    opt_ext = round(bs_option_price(spot_exit, strike, dte_exit, iv, side), 2)
    qty = max(1, int(round(CAPITAL_PER_TRADE / max(opt_ent * lot, 1.0)))) * lot
    buy_val = round(qty * opt_ent, 2)
    sell_val = round(qty * opt_ext, 2)
    gross_pnl = round(sell_val - buy_val, 2)
    charges = calc_indian_option_charges(buy_val, sell_val)
    net_pnl = round(gross_pnl - charges["total_charges"], 2)
    return {
        "strike": strike, "opt_entry": opt_ent, "opt_exit": opt_ext, "qty": qty,
        "buy_val": buy_val, "gross_pnl": gross_pnl, "total_cost": charges["total_charges"],
        "net_pnl": net_pnl, "net_pct": round((net_pnl / max(buy_val, 1.0)) * 100.0, 2),
    }


# ==========================================
# 5. INDICATORS & EXACT MASTER v2.1 ENGINE
# ==========================================
def wilder_rma(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()


def calc_supertrend(high: pd.Series, low: pd.Series, close: pd.Series, period: int, factor: float):
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr = wilder_rma(tr, period)
    hl2 = (high + low) / 2.0
    upper = (hl2 + factor * atr).to_numpy().copy()
    lower = (hl2 - factor * atr).to_numpy().copy()
    c_arr = close.to_numpy()
    a_arr = atr.to_numpy()
    n = len(close)
    st_val = np.full(n, np.nan)
    st_dir = np.ones(n, dtype=int)
    for i in range(1, n):
        if np.isnan(a_arr[i]):
            continue
        if np.isnan(a_arr[i - 1]):
            st_dir[i], st_val[i] = -1, lower[i]
            continue
        if not (lower[i] > lower[i - 1] or c_arr[i - 1] < lower[i - 1]):
            lower[i] = lower[i - 1]
        if not (upper[i] < upper[i - 1] or c_arr[i - 1] > upper[i - 1]):
            upper[i] = upper[i - 1]
        if st_dir[i - 1] == -1:
            st_dir[i], st_val[i] = (1, upper[i]) if c_arr[i] < lower[i] else (-1, lower[i])
        else:
            st_dir[i], st_val[i] = (-1, lower[i]) if c_arr[i] > upper[i] else (1, upper[i])
    return st_val, st_dir


def calc_adx(high: pd.Series, low: pd.Series, close: pd.Series, length: int):
    prev_h, prev_l, prev_c = high.shift(1), low.shift(1), close.shift(1)
    tr = pd.concat([high - low, (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
    up, dn = high - prev_h, prev_l - low
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=high.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=high.index)
    tr_rma = wilder_rma(tr, length)
    dip = 100.0 * wilder_rma(pdm, length) / tr_rma.replace(0, np.nan)
    dim = 100.0 * wilder_rma(mdm, length) / tr_rma.replace(0, np.nan)
    dx = 100.0 * (dip - dim).abs() / (dip + dim).replace(0, np.nan)
    return dip, dim, wilder_rma(dx, length)


def calc_rsi(close: pd.Series, length: int = 14) -> pd.Series:
    delta = close.diff()
    rs = wilder_rma(delta.clip(lower=0.0), length) / wilder_rma((-delta).clip(lower=0.0), length).replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def prepare_symbol_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().sort_values("datetime").reset_index(drop=True)
    df["date"] = df["datetime"].dt.date

    daily = df.groupby("date").agg(d_high=("high", "max"), d_low=("low", "min"), d_close=("close", "last")).reset_index()
    daily["prev_h"] = daily["d_high"].shift(1)
    daily["prev_l"] = daily["d_low"].shift(1)
    daily["prev_c"] = daily["d_close"].shift(1)
    daily["pivot"] = (daily["prev_h"] + daily["prev_l"] + daily["prev_c"]) / 3.0
    daily["bc"] = (daily["prev_h"] + daily["prev_l"]) / 2.0
    daily["tc"] = (daily["pivot"] - daily["bc"]) + daily["pivot"]
    daily["cpr_top"] = daily[["tc", "bc"]].max(axis=1)
    daily["cpr_bot"] = daily[["tc", "bc"]].min(axis=1)
    df = df.merge(daily[["date", "cpr_top", "cpr_bot"]], on="date", how="left")

    prev_c = df["close"].shift(1)
    tr1 = pd.concat([df["high"] - df["low"], (df["high"] - prev_c).abs(), (df["low"] - prev_c).abs()], axis=1).max(axis=1)
    df["atr1"] = tr1
    df["atr"] = wilder_rma(tr1, 14)
    df["di_plus"], df["di_minus"], df["adx"] = calc_adx(df["high"], df["low"], df["close"], ADX_LEN)
    df["rsi"] = calc_rsi(df["close"], S2_RSI_LEN)
    df["ema9"] = df["close"].ewm(span=EMA9_LEN, adjust=False).mean()
    df["ema21"] = df["close"].ewm(span=EMA21_LEN, adjust=False).mean()
    df["ema20"] = df["close"].ewm(span=EMA20_LEN, adjust=False).mean()
    df["st_val"], df["st_dir"] = calc_supertrend(df["high"], df["low"], df["close"], ST_PERIOD, ST_FACTOR)

    log_ret = np.log(df["close"] / df["close"].shift(1))
    df["iv"] = (log_ret.rolling(75).std() * np.sqrt(75 * 252)).fillna(0.24).clip(0.14, 0.75)

    has_vol = df["volume"].sum() > 0
    df["has_vol"] = has_vol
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
        _, htf_dir = calc_supertrend(df_15["high"], df_15["low"], df_15["close"], ST_PERIOD, ST_FACTOR)
        df_15["conf_st_dir"] = pd.Series(htf_dir, index=df_15.index).shift(1)
        df_15["conf_ema"] = df_15["close"].ewm(span=EMA20_LEN, adjust=False).mean().shift(1)
        df_15["conf_close"] = df_15["close"].shift(1)
        df = pd.merge_asof(df, df_15[["conf_st_dir", "conf_ema", "conf_close"]].reset_index(), on="datetime", direction="backward")
    else:
        df["conf_st_dir"], df["conf_ema"], df["conf_close"] = np.nan, np.nan, np.nan
    return df


def simulate_exact_master_on_symbol(sym: str, df_prep: pd.DataFrame, lot_size: int) -> tuple:
    tier_name, tgt_pct = get_symbol_tier_info(sym)
    n = len(df_prep)
    idle = {
        "symbol": sym, "tier": tier_name, "ltp": 0.0, "status": "IDLE",
        "side": "-", "setup": "-", "strategy": "-", "q_score": 0,
        "entry_px": None, "sl_px": None, "tp_px": None, "entry_time": "-", "live_pnl_pct": 0.0,
    }
    if n < 30:
        return [], idle

    highs, lows, opens, closes = df_prep["high"].to_numpy(), df_prep["low"].to_numpy(), df_prep["open"].to_numpy(), df_prep["close"].to_numpy()
    vols, atrs = df_prep["volume"].to_numpy(), df_prep["atr"].to_numpy()
    st_v, st_d = df_prep["st_val"].to_numpy(), df_prep["st_dir"].to_numpy()
    adxs, dip, dim = df_prep["adx"].to_numpy(), df_prep["di_plus"].to_numpy(), df_prep["di_minus"].to_numpy()
    rsis = df_prep["rsi"].to_numpy()
    ema9, ema21, ema20 = df_prep["ema9"].to_numpy(), df_prep["ema21"].to_numpy(), df_prep["ema20"].to_numpy()
    vwaps, vsma = df_prep["vwap"].to_numpy(), df_prep["vol_sma"].to_numpy()
    cpr_t, cpr_b = df_prep["cpr_top"].to_numpy(), df_prep["cpr_bot"].to_numpy()
    pd_eq = df_prep["pd_eq"].to_numpy()
    htf_d, htf_e, htf_c = df_prep["conf_st_dir"].to_numpy(), df_prep["conf_ema"].to_numpy(), df_prep["conf_close"].to_numpy()
    n_bull, n_bear = df_prep["nifty_bull"].fillna(True).to_numpy(), df_prep["nifty_bear"].fillna(True).to_numpy()
    chops, bsf = df_prep["chop"].to_numpy(), df_prep["bars_since_flip"].to_numpy()
    ivs, dts, dates = df_prep["iv"].to_numpy(), df_prep["datetime"].tolist(), df_prep["date"].tolist()
    has_vol = bool(df_prep["has_vol"].iloc[0])

    # Session VWAP StdDev
    vwap_std = np.zeros(n)
    cur_d = None
    v_sum = v_sum2 = v_vol = 0.0
    for i in range(n):
        if dates[i] != cur_d:
            cur_d = dates[i]
            v_sum = v_sum2 = v_vol = 0.0
        hlc3 = (highs[i] + lows[i] + closes[i]) / 3.0
        wv = float(vols[i]) if (has_vol and not np.isnan(vols[i]) and vols[i] > 0) else 1.0
        v_sum += hlc3 * wv
        v_sum2 += hlc3 * hlc3 * wv
        v_vol += wv
        mean = v_sum / v_vol if v_vol > 0 else vwaps[i]
        vwap_std[i] = math.sqrt(max((v_sum2 / v_vol if v_vol > 0 else 0.0) - mean * mean, 0.0))

    last_sh = last_sl = np.nan
    sh_brk = sl_brk = False
    last_ssl = last_bsl = -999
    smc_trend = 0
    bull_ob = (np.nan, np.nan, -1, -1, True)
    bear_ob = (np.nan, np.nan, -1, -1, True)
    bull_fvg = (np.nan, np.nan, -1, -1, True)
    bear_fvg = (np.nan, np.nan, -1, -1, True)
    flip_up = (-999, False)
    flip_dn = (-999, False)

    trade_state = active_strat = 0
    entry_px = sl_px = tp_px = np.nan
    tp_reached = is_trailing = False
    peak_px = np.nan
    entry_dt = None
    entry_iv = 0.24
    entry_setup = ""
    entry_q = 0
    entry_bar = -1
    entry_at_open = True
    daily_trades = 0
    cur_day = None
    f5m_h = f5m_l = np.nan
    completed_trades = []
    last_day_signal = None

    for i in range(25, n):
        dt, d = dts[i], dates[i]
        if cur_day != d:
            cur_day = d
            trade_state = active_strat = daily_trades = 0
            f5m_h = f5m_l = np.nan
            last_day_signal = None

        mins_open = (dt.hour * 60 + dt.minute) - (9 * 60 + 15)
        if 0 <= mins_open < 5:
            f5m_h = highs[i] if math.isnan(f5m_h) else max(f5m_h, highs[i])
            f5m_l = lows[i] if math.isnan(f5m_l) else min(f5m_l, lows[i])
        f5m_mid = (f5m_h + f5m_l) * 0.5 if (not math.isnan(f5m_h) and not math.isnan(f5m_l)) else np.nan

        piv = i - SWING_LEN
        if piv >= SWING_LEN:
            if highs[piv] == np.max(highs[piv - SWING_LEN : piv + SWING_LEN + 1]):
                last_sh, sh_brk = highs[piv], False
            if lows[piv] == np.min(lows[piv - SWING_LEN : piv + SWING_LEN + 1]):
                last_sl, sl_brk = lows[piv], False

        if not math.isnan(last_sl) and not sl_brk and lows[i] < last_sl and closes[i] > last_sl:
            last_ssl = i
        if not math.isnan(last_sh) and not sh_brk and highs[i] > last_sh and closes[i] < last_sh:
            last_bsl = i

        if not bull_ob[4] and not math.isnan(bull_ob[1]) and closes[i] < bull_ob[1]:
            bull_ob = (*bull_ob[:4], True)
        if not bear_ob[4] and not math.isnan(bear_ob[0]) and closes[i] > bear_ob[0]:
            bear_ob = (*bear_ob[:4], True)

        if not math.isnan(last_sh) and not sh_brk and closes[i] > last_sh and closes[i - 1] <= last_sh:
            sh_brk, smc_trend = True, 1
            for k in range(1, 11):
                if i - k >= 0 and closes[i - k] < opens[i - k]:
                    bull_ob = (highs[i - k], lows[i - k], i, i + BOX_EXTEND, False)
                    break
        if not math.isnan(last_sl) and not sl_brk and closes[i] < last_sl and closes[i - 1] >= last_sl:
            sl_brk, smc_trend = True, -1
            for k in range(1, 11):
                if i - k >= 0 and closes[i - k] > opens[i - k]:
                    bear_ob = (highs[i - k], lows[i - k], i, i + BOX_EXTEND, False)
                    break

        if not bull_fvg[4] and not math.isnan(bull_fvg[1]) and closes[i] < bull_fvg[1]:
            bull_fvg = (*bull_fvg[:4], True)
        if not bear_fvg[4] and not math.isnan(bear_fvg[0]) and closes[i] > bear_fvg[0]:
            bear_fvg = (*bear_fvg[:4], True)

        if not math.isnan(atrs[i]):
            if lows[i] > highs[i - 2] and (lows[i] - highs[i - 2]) >= atrs[i] * FVG_MIN_ATR:
                bull_fvg = (lows[i], highs[i - 2], i, i + BOX_EXTEND, False)
            if highs[i] < lows[i - 2] and (lows[i - 2] - highs[i]) >= atrs[i] * FVG_MIN_ATR:
                bear_fvg = (lows[i - 2], highs[i], i, i + BOX_EXTEND, False)

        if st_d[i] == -1 and st_d[i - 1] == 1:
            flip_up = (i, False)
        if st_d[i] == 1 and st_d[i - 1] == -1:
            flip_dn = (i, False)

        time_base = (dt.hour < LAST_ENTRY_HOUR) or (dt.hour == LAST_ENTRY_HOUR and dt.minute <= LAST_ENTRY_MIN)
        is_eod = dt.hour > EOD_HOUR or (dt.hour == EOD_HOUR and dt.minute >= EOD_MIN)
        can_more = MAX_TRADES_PER_SYM_DAY == 0 or daily_trades < MAX_TRADES_PER_SYM_DAY

        if trade_state == 0 and time_base and can_more and not is_eod and not math.isnan(atrs[i - 1]):
            chop_ok = (not USE_CHOP_IDX) or (math.isnan(chops[i - 1]) or chops[i - 1] < CHOP_MAX)
            cool_ok = (not USE_ST_COOL) or (bsf[i - 1] >= ST_MIN_BARS)
            cprw_ok = (not USE_CPR_WIDTH) or (math.isnan(cpr_t[i]) or ((cpr_t[i] - cpr_b[i]) / closes[i - 1] * 100.0) <= MAX_CPR_PCT)
            vwpd_ok = (abs(closes[i - 1] - vwaps[i - 1]) / closes[i - 1] * 100.0) >= MIN_VWAP_DIST
            is_chop_mkt = not (chop_ok and cprw_ok and vwpd_ok and cool_ok)
            is_chop_flp = not (cprw_ok and vwpd_ok and (not FLIP_USE_CHOP or chop_ok))

            htf_bull = (not USE_HTF) or (not math.isnan(htf_d[i]) and htf_d[i] == -1 and htf_c[i] > htf_e[i])
            htf_bear = (not USE_HTF) or (not math.isnan(htf_d[i]) and htf_d[i] == 1 and htf_c[i] < htf_e[i])

            q_rng = max(highs[i - 1] - lows[i - 1], 1e-6)
            q_atr_pct = (atrs[i - 1] / closes[i - 1] * 100.0) if closes[i - 1] else 0.0
            q_ce = (
                int(adxs[i - 1] >= QUALITY_ADX_MIN and dip[i - 1] > dim[i - 1])
                + int(not has_vol or math.isnan(vsma[i - 1]) or vols[i - 1] >= vsma[i - 1] * QUALITY_VOL_MULT)
                + int(closes[i - 1] > opens[i - 1] and abs(closes[i - 1] - opens[i - 1]) / q_rng >= QUALITY_BODY_RATIO)
                + int(not math.isnan(htf_d[i]) and htf_d[i] == -1 and htf_c[i] > htf_e[i])
                + int(QUALITY_ATR_MIN <= q_atr_pct <= QUALITY_ATR_MAX)
            )
            q_pe = (
                int(adxs[i - 1] >= QUALITY_ADX_MIN and dim[i - 1] > dip[i - 1])
                + int(not has_vol or math.isnan(vsma[i - 1]) or vols[i - 1] >= vsma[i - 1] * QUALITY_VOL_MULT)
                + int(closes[i - 1] < opens[i - 1] and abs(closes[i - 1] - opens[i - 1]) / q_rng >= QUALITY_BODY_RATIO)
                + int(not math.isnan(htf_d[i]) and htf_d[i] == 1 and htf_c[i] < htf_e[i])
                + int(QUALITY_ATR_MIN <= q_atr_pct <= QUALITY_ATR_MAX)
            )
            q_ok_ce = (not USE_QUALITY_SCORE) or (q_ce >= MIN_QUALITY_SCORE)
            q_ok_pe = (not USE_QUALITY_SCORE) or (q_pe >= MIN_QUALITY_SCORE)

            adx_base = (adxs[i - 1] >= ADX_MIN) and (not ADX_RISING or adxs[i - 1] > adxs[i - 1 - ADX_RISE_BARS])
            adx_ce = (not USE_ADX) or (adx_base and dip[i - 1] > dim[i - 1])
            adx_pe = (not USE_ADX) or (adx_base and dim[i - 1] > dip[i - 1])
            cpr_ce = (not USE_CPR) or (math.isnan(cpr_t[i]) or closes[i - 1] > cpr_t[i])
            cpr_pe = (not USE_CPR) or (math.isnan(cpr_b[i]) or closes[i - 1] < cpr_b[i])

            shd_ce = (closes[i - 1] > ema20[i - 1] and ema20[i - 1] > ema20[i - 2]) and (not S2_USE_RSI or rsis[i - 1] >= S2_RSI_BULL) and (not S2_USE_NIFTY or bool(n_bull[i]))
            shd_pe = (closes[i - 1] < ema20[i - 1] and ema20[i - 1] < ema20[i - 2]) and (not S2_USE_RSI or rsis[i - 1] <= S2_RSI_BEAR) and (not S2_USE_NIFTY or bool(n_bear[i]))

            # S1
            c1_rng = max(highs[i - 1] - lows[i - 1], 1e-6)
            c1_bdy = abs(closes[i - 1] - opens[i - 1])
            s1_vw_ce = (not S1_USE_VWAP or closes[i - 1] > vwaps[i - 1]) and (not S1_USE_EMA21 or (ema9[i - 1] > ema21[i - 1] and closes[i - 1] > ema9[i - 1]))
            s1_vw_pe = (not S1_USE_VWAP or closes[i - 1] < vwaps[i - 1]) and (not S1_USE_EMA21 or (ema9[i - 1] < ema21[i - 1] and closes[i - 1] < ema9[i - 1]))
            s1_sh_ce = (not (USE_STRAT2 and S1_RESPECT_S2_SHD)) or shd_ce
            s1_sh_pe = (not (USE_STRAT2 and S1_RESPECT_S2_SHD)) or shd_pe
            s1_rev_ce = S1_ALLOW_REV and st_d[i - 1] == -1 and st_d[i - 2] == 1 and closes[i - 1] > opens[i - 1] and c1_bdy >= atrs[i - 1] * S1_MIN_BODY_ATR
            s1_rev_pe = S1_ALLOW_REV and st_d[i - 1] == 1 and st_d[i - 2] == -1 and closes[i - 1] < opens[i - 1] and c1_bdy >= atrs[i - 1] * S1_MIN_BODY_ATR
            s1_5m_ce = S1_ALLOW_5M50 and st_d[i - 1] == -1 and not math.isnan(f5m_mid) and lows[i - 1] >= f5m_mid and (min(opens[i - 1], closes[i - 1]) - lows[i - 1]) <= c1_rng * S1_WICK_TOL_FRAC and closes[i - 1] > opens[i - 1]
            s1_5m_pe = S1_ALLOW_5M50 and st_d[i - 1] == 1 and not math.isnan(f5m_mid) and highs[i - 1] <= f5m_mid and (highs[i - 1] - max(opens[i - 1], closes[i - 1])) <= c1_rng * S1_WICK_TOL_FRAC and closes[i - 1] < opens[i - 1]
            s1_st_ce = S1_ALLOW_ST_RET and st_d[i - 1] == -1 and lows[i - 2] <= st_v[i - 2] + atrs[i - 2] * S1_ST_TOUCH_ATR and closes[i - 1] > st_v[i - 1] and closes[i - 1] > opens[i - 1] and c1_bdy >= atrs[i - 1] * S1_MIN_BODY_ATR
            s1_st_pe = S1_ALLOW_ST_RET and st_d[i - 1] == 1 and highs[i - 2] >= st_v[i - 2] - atrs[i - 2] * S1_ST_TOUCH_ATR and closes[i - 1] < st_v[i - 1] and closes[i - 1] < opens[i - 1] and c1_bdy >= atrs[i - 1] * S1_MIN_BODY_ATR
            s1_ce = USE_STRAT1 and mins_open >= max(10, NO_ENTRY_MINS) and s1_vw_ce and s1_sh_ce and cpr_ce and adx_ce and not is_chop_mkt and htf_bull and q_ok_ce and (s1_rev_ce or s1_5m_ce or s1_st_ce)
            s1_pe = USE_STRAT1 and mins_open >= max(10, NO_ENTRY_MINS) and s1_vw_pe and s1_sh_pe and cpr_pe and adx_pe and not is_chop_mkt and htf_bear and q_ok_pe and (s1_rev_pe or s1_5m_pe or s1_st_pe)

            # S2
            vol_ok = (not USE_VOL) or (not has_vol) or (not math.isnan(vsma[i - 2]) and vols[i - 2] >= vsma[i - 2] * VOL_MULT)
            c1_imp_ce = closes[i - 2] > opens[i - 2] and abs(closes[i - 2] - opens[i - 2]) >= atrs[i - 2] * C1_MIN_ATR and abs(closes[i - 2] - opens[i - 2]) >= (highs[i - 2] - lows[i - 2]) * C1_BODY_RATIO and vol_ok
            c1_imp_pe = closes[i - 2] < opens[i - 2] and abs(closes[i - 2] - opens[i - 2]) >= atrs[i - 2] * C1_MIN_ATR and abs(closes[i - 2] - opens[i - 2]) >= (highs[i - 2] - lows[i - 2]) * C1_BODY_RATIO and vol_ok
            ret_ce = c1_imp_ce and lows[i - 1] <= ema9[i - 1] + atrs[i - 1] * TOUCH_TOL and closes[i - 1] > ema9[i - 1] and closes[i - 1] > opens[i - 1] and lows[i - 1] >= lows[i - 2] and st_d[i - 1] == -1 and cpr_ce and closes[i - 1] > vwaps[i - 1] and adx_ce
            ret_pe = c1_imp_pe and highs[i - 1] >= ema9[i - 1] - atrs[i - 1] * TOUCH_TOL and closes[i - 1] < ema9[i - 1] and closes[i - 1] < opens[i - 1] and highs[i - 1] <= highs[i - 2] and st_d[i - 1] == 1 and cpr_pe and closes[i - 1] < vwaps[i - 1] and adx_pe
            v_ob_ce = not bull_ob[4] and not math.isnan(bull_ob[0]) and bull_ob[2] < i <= bull_ob[3]
            v_ob_pe = not bear_ob[4] and not math.isnan(bear_ob[1]) and bear_ob[2] < i <= bear_ob[3]
            ob_s12_ce = (not (USE_STRAT3 and S3_OWN_OB)) and v_ob_ce and lows[i] <= bull_ob[0] and closes[i] > bull_ob[1] and closes[i] > opens[i] and st_d[i] == -1 and closes[i] > vwaps[i] and adx_ce and cpr_ce
            ob_s12_pe = (not (USE_STRAT3 and S3_OWN_OB)) and v_ob_pe and highs[i] >= bear_ob[1] and closes[i] < bear_ob[0] and closes[i] < opens[i] and st_d[i] == 1 and closes[i] < vwaps[i] and adx_pe and cpr_pe
            age_u, age_d = (i - 1) - flip_up[0], (i - 1) - flip_dn[0]
            flp_ce = USE_FLIP_EMA9 and not flip_up[1] and FLIP_MIN_BARS <= age_u <= FLIP_MAX_BARS and st_d[i - 1] == -1 and lows[i - 1] <= ema9[i - 1] + atrs[i - 1] * FLIP_TOUCH_TOL and closes[i - 1] > ema9[i - 1] and closes[i - 1] > opens[i - 1] and cpr_ce and closes[i - 1] > vwaps[i - 1]
            flp_pe = USE_FLIP_EMA9 and not flip_dn[1] and FLIP_MIN_BARS <= age_d <= FLIP_MAX_BARS and st_d[i - 1] == 1 and highs[i - 1] >= ema9[i - 1] - atrs[i - 1] * FLIP_TOUCH_TOL and closes[i - 1] < ema9[i - 1] and closes[i - 1] < opens[i - 1] and cpr_pe and closes[i - 1] < vwaps[i - 1]
            s2_raw_ce = ret_ce or ob_s12_ce
            s2_raw_pe = ret_pe or ob_s12_pe
            s2_ce = USE_STRAT2 and mins_open >= max(S2_START_MINS, NO_ENTRY_MINS) and shd_ce and htf_bull and q_ok_ce and ((s2_raw_ce and not is_chop_mkt) or (flp_ce and not is_chop_flp))
            s2_pe = USE_STRAT2 and mins_open >= max(S2_START_MINS, NO_ENTRY_MINS) and shd_pe and htf_bear and q_ok_pe and ((s2_raw_pe and not is_chop_mkt) or (flp_pe and not is_chop_flp))

            # S3
            v_fvg_ce = not bull_fvg[4] and not math.isnan(bull_fvg[0]) and bull_fvg[2] < i <= bull_fvg[3]
            v_fvg_pe = not bear_fvg[4] and not math.isnan(bear_fvg[1]) and bear_fvg[2] < i <= bear_fvg[3]
            fvg_ce = S3_USE_FVG and v_fvg_ce and lows[i] <= bull_fvg[0] and closes[i] > bull_fvg[1] and closes[i] > opens[i]
            fvg_pe = S3_USE_FVG and v_fvg_pe and highs[i] >= bear_fvg[1] and closes[i] < bear_fvg[0] and closes[i] < opens[i]
            ob_ce = S3_USE_OB and v_ob_ce and lows[i] <= bull_ob[0] and closes[i] > bull_ob[1] and closes[i] > opens[i]
            ob_pe = S3_USE_OB and v_ob_pe and highs[i] >= bear_ob[1] and closes[i] < bear_ob[0] and closes[i] < opens[i]
            sc_ce = int(not has_vol or math.isnan(vsma[i]) or (vols[i - 1] < vsma[i - 1] * 1.1 and vols[i] >= vsma[i] * 1.15)) + int(rsis[i - 1] <= 52.0 and rsis[i] > rsis[i - 1]) + int(abs(closes[i] - vwaps[i]) <= atrs[i] * 1.5 or abs(closes[i] - ema20[i]) <= atrs[i] * 1.0) + int((i - last_ssl) <= S3_SWEEP_BARS)
            sc_pe = int(not has_vol or math.isnan(vsma[i]) or (vols[i - 1] < vsma[i - 1] * 1.1 and vols[i] >= vsma[i] * 1.15)) + int(rsis[i - 1] >= 48.0 and rsis[i] < rsis[i - 1]) + int(abs(closes[i] - vwaps[i]) <= atrs[i] * 1.5 or abs(closes[i] - ema20[i]) <= atrs[i] * 1.0) + int((i - last_bsl) <= S3_SWEEP_BARS)
            s3_ce = USE_STRAT3 and mins_open >= max(5, NO_ENTRY_MINS) and st_d[i] == -1 and closes[i] > vwaps[i] and sc_ce >= S3_MIN_SCORE and (ob_ce or fvg_ce)
            s3_pe = USE_STRAT3 and mins_open >= max(5, NO_ENTRY_MINS) and st_d[i] == 1 and closes[i] < vwaps[i] and sc_pe >= S3_MIN_SCORE and (ob_pe or fvg_pe)

            # Priority: S2 > S1 > S3
            pick_ce = 2 if s2_ce else (1 if s1_ce else (3 if s3_ce else 0))
            pick_pe = 2 if s2_pe else (1 if s1_pe else (3 if s3_pe else 0))

            if pick_ce > 0:
                tag = ("FLIP EMA9" if (flp_ce and not s2_raw_ce) else ("SMC OB" if ob_s12_ce and not ret_ce else "EMA9 RET")) if pick_ce == 2 else ("ST REV" if s1_rev_ce else ("5M 50%" if s1_5m_ce else "ST RETEST")) if pick_ce == 1 else (f"SMC OB {sc_ce}/4" if ob_ce else f"SMC FVG {sc_ce}/4")
                is_smc = tag.startswith("SMC OB") or tag.startswith("SMC FVG")
                ep = float(closes[i] if is_smc else opens[i])
                atr_ref = float(atrs[i] if is_smc else atrs[i - 1])
                buf = atr_ref * (S2_SL_MULT if pick_ce == 2 else (S3_SL_MULT if pick_ce == 3 else ATR_SL_MULT))
                sp = (float(bull_fvg[1]) - buf) if tag.startswith("SMC FVG") else ((float(bull_ob[1]) - buf) if tag.startswith("SMC OB") else (min(float(lows[i - 1]), float(lows[i - 2])) - buf))
                if sp >= ep:
                    sp = ep - atr_ref * 0.75
                if not USE_MAX_STOP_ATR or (ep - sp) <= atr_ref * MAX_STOP_ATR:
                    trade_state, active_strat = 1, pick_ce
                    entry_px, sl_px, tp_px = ep, sp, ep * (1.0 + tgt_pct / 100.0)
                    tp_reached = is_trailing = False
                    peak_px, entry_dt, entry_iv = ep, dt, float(ivs[i - 1])
                    entry_setup, entry_q, entry_bar, entry_at_open = tag, q_ce, i, not is_smc
                    daily_trades += 1
                    if tag == "FLIP EMA9":
                        flip_up = (flip_up[0], True)
                    last_day_signal = {"side": "CE", "setup": tag, "strategy": f"S{pick_ce}", "q_score": q_ce, "entry_px": round(ep, 2), "sl_px": round(sp, 2), "tp_px": round(tp_px, 2), "entry_time": dt.strftime("%H:%M")}
            elif pick_pe > 0:
                tag = ("FLIP EMA9" if (flp_pe and not s2_raw_pe) else ("SMC OB" if ob_s12_pe and not ret_pe else "EMA9 RET")) if pick_pe == 2 else ("ST REV" if s1_rev_pe else ("5M 50%" if s1_5m_pe else "ST RETEST")) if pick_pe == 1 else (f"SMC OB {sc_pe}/4" if ob_pe else f"SMC FVG {sc_pe}/4")
                is_smc = tag.startswith("SMC OB") or tag.startswith("SMC FVG")
                ep = float(closes[i] if is_smc else opens[i])
                atr_ref = float(atrs[i] if is_smc else atrs[i - 1])
                buf = atr_ref * (S2_SL_MULT if pick_pe == 2 else (S3_SL_MULT if pick_pe == 3 else ATR_SL_MULT))
                sp = (float(bear_fvg[0]) + buf) if tag.startswith("SMC FVG") else ((float(bear_ob[0]) + buf) if tag.startswith("SMC OB") else (max(float(highs[i - 1]), float(highs[i - 2])) + buf))
                if sp <= ep:
                    sp = ep + atr_ref * 0.75
                if not USE_MAX_STOP_ATR or (sp - ep) <= atr_ref * MAX_STOP_ATR:
                    trade_state, active_strat = -1, pick_pe
                    entry_px, sl_px, tp_px = ep, sp, ep * (1.0 - tgt_pct / 100.0)
                    tp_reached = is_trailing = False
                    peak_px, entry_dt, entry_iv = ep, dt, float(ivs[i - 1])
                    entry_setup, entry_q, entry_bar, entry_at_open = tag, q_pe, i, not is_smc
                    daily_trades += 1
                    if tag == "FLIP EMA9":
                        flip_dn = (flip_dn[0], True)
                    last_day_signal = {"side": "PE", "setup": tag, "strategy": f"S{pick_pe}", "q_score": q_pe, "entry_px": round(ep, 2), "sl_px": round(sp, 2), "tp_px": round(tp_px, 2), "entry_time": dt.strftime("%H:%M")}

        if trade_state == 1 and (i > entry_bar or entry_at_open):
            tp_hit = (not tp_reached) and (highs[i] >= tp_px)
            sl_hit = lows[i] <= sl_px
            ex_px, ex_r = np.nan, ""
            if tp_hit and not sl_hit:
                if TRAIL_AFTER_TGT:
                    tp_reached = is_trailing = True
                    peak_px = float(highs[i])
                    sl_px = max(sl_px, entry_px + (tp_px - entry_px) * POST_TGT_LOCK_FRAC)
                else:
                    ex_px, ex_r = tp_px, "TARGET HIT"
            elif sl_hit:
                ex_px, ex_r = min(float(opens[i]), sl_px), ("POST-TGT TRAIL EXIT" if tp_reached else ("ATR TRAIL EXIT" if is_trailing else "STOP LOSS"))
            elif is_eod:
                ex_px, ex_r = float(closes[i]), "EOD SQUARE-OFF"
            if not math.isnan(ex_px):
                leg = calc_atm_option_leg(entry_px, ex_px, max((dt - entry_dt).total_seconds() / 60.0, 5.0), entry_iv, "CE", lot_size)
                completed_trades.append({"Trade_ID": f"M{active_strat}_{d}_{sym}_{entry_dt.strftime('%H%M')}", "Strategy": f"Strategy_{active_strat}", "Date": str(d), "Symbol": sym, "Tier": tier_name, "Setup": entry_setup, "Side": "CE", "Entry_Time": entry_dt.strftime("%H:%M"), "Exit_Time": dt.strftime("%H:%M"), "Spot_Entry": round(entry_px, 2), "Spot_Exit": round(ex_px, 2), "Spot_PnL_%": round(((ex_px - entry_px) / entry_px) * 100.0, 3), "Exit_Reason": ex_r, "Strike_ATM": leg["strike"], "Opt_Entry": leg["opt_entry"], "Opt_Exit": leg["opt_exit"], "Qty": leg["qty"], "Capital_Used": leg["buy_val"], "Gross_PnL_Rs": leg["gross_pnl"], "Total_Cost_Rs": leg["total_cost"], "Net_PnL_Rs": leg["net_pnl"], "Net_ROI_%": leg["net_pct"]})
                trade_state = active_strat = 0
            elif tp_reached:
                peak_px = max(peak_px, float(highs[i]))
                sl_px = max(sl_px, peak_px - float(atrs[i]) * POST_TGT_MUL)
            elif PRE_TGT_TRAIL and ((float(highs[i]) - entry_px) / entry_px) * 100.0 >= TRAIL_ACT_PCT:
                is_trailing = True
                be_on = (active_strat == 2) or BE_LOCK_S1
                be_off = S2_BE_LOCK_PCT if active_strat == 2 else BE_LOCK_PCT_S1
                lock = entry_px * (1.0 + be_off / 100.0) if be_on else sl_px
                sl_px = max(sl_px, max(float(closes[i]) - float(atrs[i]) * ATR_TRAIL_MUL, lock))

        elif trade_state == -1 and (i > entry_bar or entry_at_open):
            tp_hit = (not tp_reached) and (lows[i] <= tp_px)
            sl_hit = highs[i] >= sl_px
            ex_px, ex_r = np.nan, ""
            if tp_hit and not sl_hit:
                if TRAIL_AFTER_TGT:
                    tp_reached = is_trailing = True
                    peak_px = float(lows[i])
                    sl_px = min(sl_px, entry_px - (entry_px - tp_px) * POST_TGT_LOCK_FRAC)
                else:
                    ex_px, ex_r = tp_px, "TARGET HIT"
            elif sl_hit:
                ex_px, ex_r = max(float(opens[i]), sl_px), ("POST-TGT TRAIL EXIT" if tp_reached else ("ATR TRAIL EXIT" if is_trailing else "STOP LOSS"))
            elif is_eod:
                ex_px, ex_r = float(closes[i]), "EOD SQUARE-OFF"
            if not math.isnan(ex_px):
                leg = calc_atm_option_leg(entry_px, ex_px, max((dt - entry_dt).total_seconds() / 60.0, 5.0), entry_iv, "PE", lot_size)
                completed_trades.append({"Trade_ID": f"M{active_strat}_{d}_{sym}_{entry_dt.strftime('%H%M')}", "Strategy": f"Strategy_{active_strat}", "Date": str(d), "Symbol": sym, "Tier": tier_name, "Setup": entry_setup, "Side": "PE", "Entry_Time": entry_dt.strftime("%H:%M"), "Exit_Time": dt.strftime("%H:%M"), "Spot_Entry": round(entry_px, 2), "Spot_Exit": round(ex_px, 2), "Spot_PnL_%": round(((entry_px - ex_px) / entry_px) * 100.0, 3), "Exit_Reason": ex_r, "Strike_ATM": leg["strike"], "Opt_Entry": leg["opt_entry"], "Opt_Exit": leg["opt_exit"], "Qty": leg["qty"], "Capital_Used": leg["buy_val"], "Gross_PnL_Rs": leg["gross_pnl"], "Total_Cost_Rs": leg["total_cost"], "Net_PnL_Rs": leg["net_pnl"], "Net_ROI_%": leg["net_pct"]})
                trade_state = active_strat = 0
            elif tp_reached:
                peak_px = min(peak_px, float(lows[i]))
                sl_px = min(sl_px, peak_px + float(atrs[i]) * POST_TGT_MUL)
            elif PRE_TGT_TRAIL and ((entry_px - float(lows[i])) / entry_px) * 100.0 >= TRAIL_ACT_PCT:
                is_trailing = True
                be_on = (active_strat == 2) or BE_LOCK_S1
                be_off = S2_BE_LOCK_PCT if active_strat == 2 else BE_LOCK_PCT_S1
                lock = entry_px * (1.0 - be_off / 100.0) if be_on else sl_px
                sl_px = min(sl_px, min(float(closes[i]) + float(atrs[i]) * ATR_TRAIL_MUL, lock))

    today_d = datetime.now(IST).date()
    ltp = round(float(closes[-1]), 2)
    if dates[-1] == today_d and trade_state != 0:
        side = "CE" if trade_state == 1 else "PE"
        live_pct = round(((ltp - entry_px) / entry_px) * 100.0, 2) if trade_state == 1 else round(((entry_px - ltp) / entry_px) * 100.0, 2)
        blk = {**idle, "ltp": ltp, "status": f"ACTIVE_{side}", "side": side, "setup": entry_setup, "strategy": f"S{active_strat}", "q_score": entry_q, "entry_px": round(entry_px, 2), "sl_px": round(sl_px, 2), "tp_px": round(tp_px, 2), "entry_time": entry_dt.strftime("%H:%M"), "live_pnl_pct": live_pct}
    elif dates[-1] == today_d and last_day_signal:
        blk = {**idle, "ltp": ltp, "status": "CLOSED_TODAY", **last_day_signal}
    else:
        blk = {**idle, "ltp": ltp}
    return completed_trades, blk


def merge_and_save_csv(new_trades: list, csv_path: Path, overwrite_mode: bool = False) -> pd.DataFrame:
    cols = ["Trade_ID", "Strategy", "Date", "Symbol", "Tier", "Setup", "Side", "Entry_Time", "Exit_Time", "Spot_Entry", "Spot_Exit", "Spot_PnL_%", "Exit_Reason", "Strike_ATM", "Opt_Entry", "Opt_Exit", "Qty", "Capital_Used", "Gross_PnL_Rs", "Total_Cost_Rs", "Net_PnL_Rs", "Net_ROI_%"]
    df_existing = pd.DataFrame(columns=cols) if overwrite_mode else (pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame(columns=cols))
    df_new = pd.DataFrame(new_trades, columns=cols) if new_trades else pd.DataFrame(columns=cols)
    combined = pd.concat([df_existing, df_new], ignore_index=True)
    if not combined.empty:
        combined = combined.drop_duplicates(subset=["Trade_ID"], keep="last").sort_values(["Date", "Entry_Time", "Symbol"], ascending=[False, False, True]).reset_index(drop=True)
    combined.to_csv(csv_path, index=False)
    shutil.copyfile(csv_path, DOCS_DIR / csv_path.name)
    return combined


def build_strategy_summary(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"total_trades": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "gross_pnl": 0.0, "total_charges": 0.0, "net_pnl": 0.0, "daily_calendar": {}, "recent_trades": []}
    total = int(len(df))
    wins = int((df["Net_PnL_Rs"] > 0).sum())
    cal_map = {}
    for dt_str, grp in df.groupby("Date"):
        dw = int((grp["Net_PnL_Rs"] > 0).sum())
        cal_map[str(dt_str)] = {"date": str(dt_str), "trades": int(len(grp)), "wins": dw, "losses": int(len(grp) - dw), "net_pnl": round(float(grp["Net_PnL_Rs"].sum()), 2), "gross_pnl": round(float(grp["Gross_PnL_Rs"].sum()), 2), "charges": round(float(grp["Total_Cost_Rs"].sum()), 2), "items": grp.head(100).to_dict(orient="records")}
    return {"total_trades": total, "wins": wins, "losses": total - wins, "win_rate": round((wins / total) * 100.0, 2), "gross_pnl": round(float(df["Gross_PnL_Rs"].sum()), 2), "total_charges": round(float(df["Total_Cost_Rs"].sum()), 2), "net_pnl": round(float(df["Net_PnL_Rs"].sum()), 2), "daily_calendar": cal_map, "recent_trades": df.head(300).to_dict(orient="records")}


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


def send_telegram(msg: str):
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        return
    try:
        requests.post(f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage", json={"chat_id": TG_CHAT_ID, "text": msg, "parse_mode": "HTML"}, timeout=10)
    except Exception:
        pass


def main():
    now_ist = datetime.now(IST)
    print(f"[{now_ist.strftime('%Y-%m-%d %H:%M:%S IST')}] Running Exact Master v2.1 GitHub Engine (Mode={RUN_MODE})...")
    if not DHAN_ACCESS_TOKEN or not DHAN_CLIENT_ID:
        print("[ERROR] Missing DHAN_CLIENT_ID or DHAN_ACCESS_TOKEN!")
        return

    inst_map = load_dhan_instrument_map(WATCHLIST)

    def git_push_updates(msg: str):
        try:
            subprocess.run(["git", "config", "user.name", "github-actions[bot]"], check=False)
            subprocess.run(["git", "config", "user.email", "github-actions[bot]@users.noreply.github.com"], check=False)
            subprocess.run(["git", "add", "data/", "docs/"], check=False)
            if subprocess.run(["git", "diff", "--staged", "--quiet"]).returncode != 0:
                subprocess.run(["git", "commit", "-m", msg], check=False)
                subprocess.run(["git", "pull", "--rebase", "origin", "main"], check=False)
                subprocess.run(["git", "push"], check=False)
        except Exception as ge:
            print(f"[GIT WARN] {ge}")

    def execute_scan_cycle(days_back: int, send_live_alerts: bool = False, overwrite_csv: bool = False):
        cycle_now = datetime.now(IST)
        cycle_today = cycle_now.strftime("%Y-%m-%d")
        engine_state = load_engine_state(cycle_today)
        sent_set = set(engine_state.get("sent_keys", []))

        nifty_reg = pd.DataFrame()
        if "NIFTY" in inst_map:
            r_chk = requests.post(f"{DHAN_BASE_URL}/charts/intraday", headers=dhan_headers(), json={"securityId": "13", "exchangeSegment": "IDX_I", "instrument": "INDEX", "interval": "5", "oi": False, "fromDate": (cycle_now - timedelta(days=5)).strftime("%Y-%m-%d"), "toDate": (cycle_now + timedelta(days=1)).strftime("%Y-%m-%d")}, timeout=15)
            if r_chk.status_code != 200:
                print(f"[FATAL DHAN API ERROR] HTTP {r_chk.status_code}: {r_chk.text[:300]}")
                return
            df_n = fetch_dhan_intraday_5m(inst_map["NIFTY"], days_back=days_back, drop_unclosed_bar=True)
            if not df_n.empty:
                df_n = prepare_symbol_df(df_n)
                df_n["nifty_bull"] = (df_n["st_dir"].shift(1) == -1) & (df_n["close"].shift(1) > df_n["ema20"].shift(1))
                df_n["nifty_bear"] = (df_n["st_dir"].shift(1) == 1) & (df_n["close"].shift(1) < df_n["ema20"].shift(1))
                nifty_reg = df_n[["datetime", "nifty_bull", "nifty_bear"]].sort_values("datetime").reset_index(drop=True)

        trades_by_strat = {"Strategy_1": [], "Strategy_2": [], "Strategy_3": []}
        blocks_by_strat = {"Strategy_1": {}, "Strategy_2": {}, "Strategy_3": {}}

        def _process_symbol(item):
            sym, info = item
            time.sleep(0.15)
            df_raw = fetch_dhan_intraday_5m(info, days_back=days_back, drop_unclosed_bar=True)
            idle = {"symbol": sym, "tier": get_symbol_tier_info(sym)[0], "ltp": 0.0, "status": "IDLE", "side": "-", "setup": "-", "strategy": "-", "q_score": 0, "entry_px": None, "sl_px": None, "tp_px": None, "entry_time": "-", "live_pnl_pct": 0.0}
            if df_raw.empty or len(df_raw) < 35:
                return sym, [], idle
            df_prep = prepare_symbol_df(df_raw)
            if not nifty_reg.empty and sym != "NIFTY":
                df_prep = pd.merge_asof(df_prep, nifty_reg, on="datetime", direction="backward")
            else:
                df_prep["nifty_bull"] = True
                df_prep["nifty_bear"] = True
            tr, blk = simulate_exact_master_on_symbol(sym, df_prep, int(info.get("lotSize", 1)))

            if send_live_alerts and blk["status"] in ("ACTIVE_CE", "ACTIVE_PE"):
                key = f"ENTRY_{cycle_today}_{blk['strategy']}_{sym}_{blk['side']}_{blk['entry_time']}"
                with _STATE_LOCK:
                    is_new = key not in sent_set
                    if is_new:
                        sent_set.add(key)
                if is_new:
                    send_telegram(f"<b>BUY {blk['side']} — {sym}</b> [{blk['strategy']} | {blk['setup']} Q:{blk['q_score']}/5] @{blk['entry_px']} SL:{blk['sl_px']} TP:{blk['tp_px']}")
            return sym, tr, blk

        with ThreadPoolExecutor(max_workers=5) as pool:
            for fut in as_completed([pool.submit(_process_symbol, kv) for kv in inst_map.items()]):
                sym, tr, blk = fut.result()
                for t in tr:
                    trades_by_strat.setdefault(t["Strategy"], []).append(t)
                for s_key in ("Strategy_1", "Strategy_2", "Strategy_3"):
                    s_tag = "S" + s_key[-1]
                    if blk.get("strategy") == s_tag:
                        blocks_by_strat[s_key][sym] = blk
                    else:
                        blocks_by_strat[s_key].setdefault(sym, {"symbol": sym, "tier": get_symbol_tier_info(sym)[0], "ltp": blk.get("ltp", 0.0), "status": "IDLE", "side": "-", "setup": "-", "strategy": "-", "q_score": 0, "entry_px": None, "sl_px": None, "tp_px": None, "entry_time": "-", "live_pnl_pct": 0.0})

        engine_state["sent_keys"] = sorted(list(sent_set))
        save_engine_state(engine_state)

        df_s1 = merge_and_save_csv(trades_by_strat["Strategy_1"], CSV_S1_FILE, overwrite_mode=overwrite_csv)
        df_s2 = merge_and_save_csv(trades_by_strat["Strategy_2"], CSV_S2_FILE, overwrite_mode=overwrite_csv)
        df_s3 = merge_and_save_csv(trades_by_strat["Strategy_3"], CSV_S3_FILE, overwrite_mode=overwrite_csv)

        def _ord(mp):
            return [mp.get(s, {"symbol": s, "tier": get_symbol_tier_info(s)[0], "ltp": 0.0, "status": "IDLE", "side": "-", "setup": "-", "strategy": "-", "q_score": 0, "entry_px": None, "sl_px": None, "tp_px": None, "entry_time": "-", "live_pnl_pct": 0.0}) for s in WATCHLIST]

        payload = {
            "updated_ist": cycle_now.strftime("%Y-%m-%d %H:%M:%S IST"),
            "date": cycle_today,
            "total_symbols": len(WATCHLIST),
            "strategy1": {"name": "Strategy 1 — Exact Master v2.1 (S2>S1>S3)", "blocks": _ord(blocks_by_strat["Strategy_1"]), "paper": build_strategy_summary(df_s1), "csv_url": "strategy1_unlimited_trades.csv"},
            "strategy2": {"name": "Strategy 2 — Anti-SL Shielded v2 (Priority 1)", "blocks": _ord(blocks_by_strat["Strategy_2"]), "paper": build_strategy_summary(df_s2), "csv_url": "strategy2_unlimited_trades.csv"},
            "strategy3": {"name": "Strategy 3 — SMC Retracement FVG/OB (Priority 3)", "blocks": _ord(blocks_by_strat["Strategy_3"]), "paper": build_strategy_summary(df_s3), "csv_url": "strategy3_unlimited_trades.csv"},
        }
        WEB_DATA_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if RUN_MODE == "seed60d":
        execute_scan_cycle(days_back=60, send_live_alerts=False, overwrite_csv=True)
        git_push_updates("chore: seed exact Master v2.1 60d history [skip ci]")
        return
    if RUN_MODE == "live":
        execute_scan_cycle(days_back=5, send_live_alerts=True, overwrite_csv=False)
        git_push_updates("chore: exact Master v2.1 scan update [skip ci]")
        return

    while True:
        cur_ist = datetime.now(IST)
        mins_now = cur_ist.hour * 60 + cur_ist.minute
        if mins_now > (15 * 60 + 20):
            execute_scan_cycle(days_back=5, send_live_alerts=True, overwrite_csv=False)
            git_push_updates("chore: EOD exact Master v2.1 sync [skip ci]")
            break
        if mins_now >= (9 * 60 + 15):
            execute_scan_cycle(days_back=5, send_live_alerts=True, overwrite_csv=False)
            git_push_updates(f"chore: live 5m scan {cur_ist.strftime('%H:%M IST')} [skip ci]")
        sec_to_next_5m = 300 - ((datetime.now(IST).minute % 5) * 60 + datetime.now(IST).second) + 2
        time.sleep(max(5, sec_to_next_5m))


if __name__ == "__main__":
    main()
