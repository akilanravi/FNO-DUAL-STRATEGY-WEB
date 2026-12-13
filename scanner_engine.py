import os
import io
import json
import shutil
import subprocess
import math
import time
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
RUN_MODE           = os.environ.get("RUN_MODE", "live_day").strip().lower()  # "live_day", "live", "seed60d", "test"

DHAN_BASE_URL      = "https://api.dhan.co/v2"
SCRIP_MASTER_URL   = "https://images.dhan.co/api-data/api-scrip-master.csv"

IST                = pytz.timezone("Asia/Kolkata")
DATA_DIR           = Path("data")
DOCS_DIR           = Path("docs")
DATA_DIR.mkdir(exist_ok=True)
DOCS_DIR.mkdir(exist_ok=True)

CSV_S1_FILE        = DATA_DIR / "strategy1_unlimited_trades.csv"
CSV_S2_FILE        = DATA_DIR / "strategy2_unlimited_trades.csv"
STATE_JSON_FILE    = DATA_DIR / "engine_state.json"
WEB_DATA_JSON      = DOCS_DIR / "data.json"

CAPITAL_PER_TRADE  = 20000.0   # Rs 20,000 per option slot (UNLIMITED concurrent/daily trades)
MAX_TRADES_PER_SYM_DAY = 2     # Max 2 signals per symbol per day (matches Pine maxDailyTrd = 2)
LAST_ENTRY_HOUR    = 14
LAST_ENTRY_MIN     = 15
EOD_HOUR, EOD_MIN  = 15, 15

# Shared Core Strategy Parameters
ST_PERIOD          = 10
ST_FACTOR          = 2.0
C1_MIN_ATR         = 0.8
C1_BODY_RATIO      = 0.55
USE_CHOP_IDX       = True
CHOP_LEN           = 14
CHOP_MAX           = 50.0
USE_ST_COOL        = True
ST_MIN_BARS        = 6
USE_HTF            = True
USE_CPR_WIDTH      = True
MAX_CPR_PCT        = 0.35
MIN_VWAP_DIST      = 0.12
USE_ADX            = True
ADX_LEN            = 14
ADX_MIN            = 22.0
ADX_RISING         = True
USE_VOL            = True
VOL_MULT           = 1.1
USE_CPR            = True
USE_FLIP_50        = True
FLIP_MIN_BARS      = 1
FLIP_MAX_BARS      = 6
FLIP_TOUCH_TOL     = 0.15
SWING_LEN          = 5
BOX_EXTEND         = 35

# Post-Target Trailing Parameters
TRAIL_AFTER_TGT    = True
POST_TGT_LOCK_FRAC = 0.50
POST_TGT_MUL       = 1.0
PRE_TGT_TRAIL      = True
ATR_TRAIL_MUL      = 1.2
TRAIL_ACT_PCT      = 0.30

# ==========================================
# 2. ALL 221 F&O SYMBOLS & TIER TARGETS
# ==========================================
INDEX_SECURITY_IDS = {
    "NIFTY":     {"securityId": "13", "exchangeSegment": "IDX_I", "instrument": "INDEX", "lotSize": 75},
    "BANKNIFTY": {"securityId": "25", "exchangeSegment": "IDX_I", "instrument": "INDEX", "lotSize": 30},
    "FINNIFTY":  {"securityId": "27", "exchangeSegment": "IDX_I", "instrument": "INDEX", "lotSize": 65},
}

TIER_1_SYMS = {
    "NIFTY", "BANKNIFTY", "FINNIFTY",
    "HDFCBANK", "ICICIBANK", "KOTAKBANK", "INFY", "HCLTECH",
    "WIPRO", "ITC", "HINDUNILVR", "BHARTIARTL", "LT",
    "ASIANPAINT", "NTPC", "POWERGRID", "IOC", "NESTLEIND",
    "BRITANNIA", "CIPLA", "DRREDDY", "GRASIM", "MARICO",
    "COLPAL", "DABUR", "SBILIFE", "ICICIGI", "TATACONSUM",
    "TORNTPHARM", "ULTRACEMCO", "PETRONET"
}

TIER_2_SYMS = {
    "RELIANCE", "TCS", "SBIN", "M&M", "MARUTI",
    "BAJAJ-AUTO", "BAJAJFINSV", "TITAN", "TECHM", "JSWSTEEL",
    "TATAPOWER", "BEL", "GAIL", "ONGC", "BPCL",
    "LUPIN", "DIVISLAB", "INDUSINDBK", "HEROMOTOCO", "TVSMOTOR",
    "UPL", "ZYDUSLIFE", "SUNPHARMA", "ABB", "ALKEM",
    "ASHOKLEY", "CUMMINSIND", "DMART", "HAVELLS", "HDFCAMC",
    "HDFCLIFE", "HINDZINC", "ICICILIFE", "INDHOTEL", "IRFC",
    "LICI", "LTM", "MUTHOOTFIN", "NHPC", "OFSS",
    "PAGEIND", "PIDILITIND", "SHREECEM", "SOLARINDS", "360ONE"
}

TIER_4_SYMS = {
    "ANGELONE", "MCX", "BSE", "MAZDOCK", "COCHINSHIP",
    "BDL", "RVNL", "KPITTECH", "TATAELXSI", "KAYNES",
    "POLICYBZR", "PAYTM", "JSWENERGY", "RBLBANK", "IDFCFIRSTB",
    "APLAPOLLO", "BANKINDIA", "BHARATFORG", "CGPOWER", "DATAPATTNS",
    "DELHIVERY", "FORTIS", "GLENMARK", "GMRAIRPORT", "HINDPETRO",
    "IDEA", "INDIANB", "INOXWIND", "KEI", "KFINTECH",
    "LODHA", "MAHABANK", "MAXHEALTH", "MPHASIS", "NBCC",
    "PIIND", "PNBHOUSING", "SUZLON", "TIINDIA", "YESBANK"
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
    if t in TIER_1_SYMS:
        return "Tier 1 (0.45%)", 0.45
    elif t in TIER_2_SYMS:
        return "Tier 2 (0.55%)", 0.55
    elif t in TIER_4_SYMS:
        return "Tier 4 (0.85%)", 0.85
    else:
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


def load_dhan_instrument_map(symbols: list) -> dict:
    inst_map = {}
    for idx_sym, info in INDEX_SECURITY_IDS.items():
        if idx_sym in symbols:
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
            print(f"[WARN] Scrip master fallback error: {e}")

    for sym in symbols:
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
            }
    return inst_map


def fetch_dhan_intraday_5m(inst_info: dict, days_back: int = 5) -> pd.DataFrame:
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
        })
        return df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    except Exception:
        return pd.DataFrame()


# ==========================================
# 4. OPTION PRICING & INDIAN BROKERAGE
# ==========================================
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
    stt       = round(sell_val * 0.001, 2)
    exch_txn  = round(turnover * 0.0003503, 2)
    sebi_fee  = round(turnover * 0.000001, 2)
    stamp     = round(buy_val * 0.00003, 2)
    gst       = round((brokerage + exch_txn + sebi_fee) * 0.18, 2)
    total_tax_brok = round(brokerage + stt + exch_txn + sebi_fee + stamp + gst, 2)
    return {"brokerage": brokerage, "taxes": round(total_tax_brok - brokerage, 2), "total_charges": total_tax_brok}


def calc_atm_option_leg(spot_entry: float, spot_exit: float, hold_mins: float, iv: float, side: str, lot_size: int) -> dict:
    dte_entry = 4.5
    dte_exit  = max(dte_entry - (hold_mins / (60.0 * 24.0)), 0.1)
    lot       = max(1, int(lot_size))
    strike    = get_strike_for_delta(spot_entry, dte_entry, iv, side, 0.50)
    opt_ent   = round(bs_option_price(spot_entry, strike, dte_entry, iv, side), 2)
    opt_ext   = round(bs_option_price(spot_exit,  strike, dte_exit,  iv, side), 2)
    num_lots  = max(1, int(round(CAPITAL_PER_TRADE / max(opt_ent * lot, 1.0))))
    qty       = num_lots * lot
    buy_val   = round(qty * opt_ent, 2)
    sell_val  = round(qty * opt_ext, 2)
    gross_pnl = round(sell_val - buy_val, 2)
    charges   = calc_indian_option_charges(buy_val, sell_val)
    net_pnl   = round(gross_pnl - charges["total_charges"], 2)
    net_pct   = round((net_pnl / max(buy_val, 1.0)) * 100.0, 2)
    return {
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


# ==========================================
# 5. INDICATORS & DUAL-STRATEGY ENGINE
# ==========================================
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

    prev_close = df["close"].shift(1)
    tr1 = pd.concat([df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()], axis=1).max(axis=1)
    df["atr1"] = tr1
    df["atr"]  = wilder_rma(tr1, 14)
    df["di_plus"], df["di_minus"], df["adx"] = calc_adx(df["high"], df["low"], df["close"], ADX_LEN)
    df["rsi"]   = calc_rsi(df["close"], 14)
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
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

    df_15 = (
        df.set_index("datetime")
        .resample("15min", origin="start_day", offset="15min")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
    )
    if len(df_15) >= 20:
        _, htf_st_dir = calc_supertrend(df_15["high"], df_15["low"], df_15["close"], ST_PERIOD, ST_FACTOR)
        df_15["conf_st_dir"] = pd.Series(htf_st_dir, index=df_15.index).shift(1)
        df_15["conf_ema"]    = df_15["close"].ewm(span=20, adjust=False).mean().shift(1)
        df_15["conf_close"]  = df_15["close"].shift(1)
        df = pd.merge_asof(df, df_15[["conf_st_dir", "conf_ema", "conf_close"]].reset_index(), on="datetime", direction="backward")
    else:
        df["conf_st_dir"], df["conf_ema"], df["conf_close"] = np.nan, np.nan, np.nan

    return df


def simulate_strategy_on_symbol(sym: str, df_prep: pd.DataFrame, lot_size: int, strat_id: int) -> tuple:
    """
    Runs either Strategy 1 or Strategy 2 on df_prep:
      - Strategy 1 (strat_id=1): Classic Trend-Day v2 (09:25 IST start, 0.50x ATR SL, no RSI/EMA20/NIFTY cap)
      - Strategy 2 (strat_id=2): Anti-SL Shielded v2 (09:40 IST start, 0.75x ATR SL + next-bar exit, RSI 55-72/28-45, 20 EMA slope + 2.0x ATR cap, NIFTY regime, BE Lock)
    Returns:
      (closed_trades_list, live_block_status_dict)
    """
    tier_name, tgt_pct = get_symbol_tier_info(sym)
    n = len(df_prep)
    if n < 30:
        return [], {
            "symbol": sym, "tier": tier_name, "ltp": 0.0, "status": "IDLE",
            "side": "-", "setup": "-", "entry_px": None, "sl_px": None, "tp_px": None, "entry_time": "-"
        }

    first_min_day = 565 if strat_id == 1 else 580   # 09:25 vs 09:40 IST
    atr_sl_mult   = 0.50 if strat_id == 1 else 0.75
    use_shields   = (strat_id == 2)
    use_be_lock   = (strat_id == 2)
    next_bar_only = (strat_id == 2)

    highs  = df_prep["high"].to_numpy()
    lows   = df_prep["low"].to_numpy()
    opens  = df_prep["open"].to_numpy()
    closes = df_prep["close"].to_numpy()
    vols   = df_prep["volume"].to_numpy()
    atrs   = df_prep["atr"].to_numpy()
    st_v   = df_prep["st_val"].to_numpy()
    st_d   = df_prep["st_dir"].to_numpy()
    adxs   = df_prep["adx"].to_numpy()
    rsis   = df_prep["rsi"].to_numpy()
    ema20s = df_prep["ema20"].to_numpy()
    n_bull = df_prep["nifty_bull"].fillna(True).to_numpy()
    n_bear = df_prep["nifty_bear"].fillna(True).to_numpy()
    dip    = df_prep["di_plus"].to_numpy()
    dim    = df_prep["di_minus"].to_numpy()
    vwaps  = df_prep["vwap"].to_numpy()
    chops  = df_prep["chop"].to_numpy()
    bsf    = df_prep["bars_since_flip"].to_numpy()
    vsma   = df_prep["vol_sma"].to_numpy()
    cpr_t  = df_prep["cpr_top"].to_numpy()
    cpr_b  = df_prep["cpr_bot"].to_numpy()
    htf_d  = df_prep["conf_st_dir"].to_numpy()
    htf_e  = df_prep["conf_ema"].to_numpy()
    htf_c  = df_prep["conf_close"].to_numpy()
    ivs    = df_prep["iv"].to_numpy()
    dts    = df_prep["datetime"].tolist()
    dates  = df_prep["date"].tolist()
    has_vol = bool(df_prep["has_vol"].iloc[0])

    last_sh, sh_broken = np.nan, False
    last_sl, sl_broken = np.nan, False
    bull_ob_top, bull_ob_bot, bull_ob_exp, bull_ob_used = np.nan, np.nan, -1, True
    bear_ob_top, bear_ob_bot, bear_ob_exp, bear_ob_used = np.nan, np.nan, -1, True

    flip_mid_up, flip_bar_up, flip_up_broke, flip_up_used = np.nan, -1, False, False
    flip_mid_dn, flip_bar_dn, flip_dn_broke, flip_dn_used = np.nan, -1, False, False

    trade_state = 0
    entry_px, sl_px, tp_px = np.nan, np.nan, np.nan
    tp_reached, is_trailing, peak_px = False, False, np.nan
    entry_dt, entry_iv, entry_setup, entry_side = None, 0.24, "", ""
    entry_bar_idx = -1
    entry_at_open = False
    daily_trades = 0
    cur_day = None

    completed_trades = []
    last_day_signal = None

    for i in range(25, n):
        dt = dts[i]
        d  = dates[i]
        if cur_day != d:
            trade_state = 0
            daily_trades = 0
            cur_day = d
            last_day_signal = None

        piv_idx = i - SWING_LEN
        if piv_idx >= SWING_LEN:
            win_h = highs[piv_idx - SWING_LEN : piv_idx + SWING_LEN + 1]
            win_l = lows[piv_idx - SWING_LEN : piv_idx + SWING_LEN + 1]
            if highs[piv_idx] == np.max(win_h):
                last_sh, sh_broken = highs[piv_idx], False
            if lows[piv_idx] == np.min(win_l):
                last_sl, sl_broken = lows[piv_idx], False

        if not bull_ob_used and not np.isnan(bull_ob_bot) and closes[i] < bull_ob_bot:
            bull_ob_used = True
        if not bear_ob_used and not np.isnan(bear_ob_top) and closes[i] > bear_ob_top:
            bear_ob_used = True

        if not np.isnan(last_sh) and not sh_broken and closes[i] > last_sh and closes[i - 1] <= last_sh:
            sh_broken = True
            for k in range(1, 11):
                if i - k >= 0 and closes[i - k] < opens[i - k]:
                    bull_ob_top, bull_ob_bot, bull_ob_exp, bull_ob_used = highs[i - k], lows[i - k], i + BOX_EXTEND, False
                    break

        if not np.isnan(last_sl) and not sl_broken and closes[i] < last_sl and closes[i - 1] >= last_sl:
            sl_broken = True
            for k in range(1, 11):
                if i - k >= 0 and closes[i - k] > opens[i - k]:
                    bear_ob_top, bear_ob_bot, bear_ob_exp, bear_ob_used = highs[i - k], lows[i - k], i + BOX_EXTEND, False
                    break

        if st_d[i] == -1 and st_d[i - 1] == 1:
            flip_mid_up, flip_bar_up, flip_up_broke, flip_up_used = (highs[i] + lows[i]) / 2.0, i, False, False
        elif not np.isnan(flip_mid_up) and closes[i] < flip_mid_up:
            flip_up_broke = True

        if st_d[i] == 1 and st_d[i - 1] == -1:
            flip_mid_dn, flip_bar_dn, flip_dn_broke, flip_dn_used = (highs[i] + lows[i]) / 2.0, i, False, False
        elif not np.isnan(flip_mid_dn) and closes[i] > flip_mid_dn:
            flip_dn_broke = True

        hr, mn = dt.hour, dt.minute
        mins_day = hr * 60 + mn
        in_entry_time = (first_min_day <= mins_day <= (LAST_ENTRY_HOUR * 60 + LAST_ENTRY_MIN))
        is_eod_bar    = (hr == EOD_HOUR and mn >= EOD_MIN) or (hr > EOD_HOUR)

        # A. CHECK ENTRIES
        if trade_state == 0 and in_entry_time and daily_trades < MAX_TRADES_PER_SYM_DAY and not is_eod_bar:
            if not np.isnan(atrs[i - 1]) and not np.isnan(cpr_t[i - 1]) and not np.isnan(st_v[i - 1]):
                cpr_w_pct  = ((cpr_t[i - 1] - cpr_b[i - 1]) / closes[i - 1]) * 100.0
                vwap_d_pct = (abs(closes[i - 1] - vwaps[i - 1]) / closes[i - 1]) * 100.0

                chop_ok = chops[i - 1] < CHOP_MAX
                cool_ok = bsf[i - 1] >= ST_MIN_BARS
                cprw_ok = cpr_w_pct <= MAX_CPR_PCT
                vwpd_ok = vwap_d_pct >= MIN_VWAP_DIST

                is_choppy_mkt  = not (chop_ok and cool_ok and cprw_ok and vwpd_ok)
                is_choppy_flip = not (cprw_ok and vwpd_ok)

                htf_bull = (np.isnan(htf_d[i - 1])) or ((htf_d[i - 1] == -1) and (htf_c[i - 1] > htf_e[i - 1]))
                htf_bear = (np.isnan(htf_d[i - 1])) or ((htf_d[i - 1] == 1)  and (htf_c[i - 1] < htf_e[i - 1]))

                vol_ok   = (not has_vol) or (np.isnan(vsma[i - 2])) or (vols[i - 2] >= vsma[i - 2] * VOL_MULT)
                adx_base = (adxs[i - 1] >= ADX_MIN) and (adxs[i - 1] > adxs[i - 2])
                adx_ce   = adx_base and (dip[i - 1] > dim[i - 1])
                adx_pe   = adx_base and (dim[i - 1] > dip[i - 1])

                cpr_ce   = closes[i - 1] > cpr_t[i - 1]
                cpr_pe   = closes[i - 1] < cpr_b[i - 1]
                vwap_ce  = closes[i - 1] > vwaps[i - 1]
                vwap_pe  = closes[i - 1] < vwaps[i - 1]

                if use_shields:
                    rsi_ce = (not np.isnan(rsis[i - 1])) and (55.0 <= rsis[i - 1] <= 72.0)
                    rsi_pe = (not np.isnan(rsis[i - 1])) and (28.0 <= rsis[i - 1] <= 45.0)
                    ema_ce = (not np.isnan(ema20s[i - 1])) and (closes[i - 1] > ema20s[i - 1]) and (ema20s[i - 1] > ema20s[i - 2]) and ((closes[i - 1] - ema20s[i - 1]) <= atrs[i - 1] * 2.0)
                    ema_pe = (not np.isnan(ema20s[i - 1])) and (closes[i - 1] < ema20s[i - 1]) and (ema20s[i - 1] < ema20s[i - 2]) and ((ema20s[i - 1] - closes[i - 1]) <= atrs[i - 1] * 2.0)
                    shield_ce = rsi_ce and ema_ce and bool(n_bull[i - 1])
                    shield_pe = rsi_pe and ema_pe and bool(n_bear[i - 1])
                else:
                    shield_ce = True
                    shield_pe = True

                # 1. RETEST
                c1_rng  = highs[i - 2] - lows[i - 2]
                c1_body = abs(closes[i - 2] - opens[i - 2])
                c1_mid  = (highs[i - 2] + lows[i - 2]) / 2.0
                imp_ce  = (closes[i - 2] > opens[i - 2]) and (closes[i - 2] > st_v[i - 2]) and (c1_body >= atrs[i - 2] * C1_MIN_ATR) and (c1_body >= c1_rng * C1_BODY_RATIO) and vol_ok
                imp_pe  = (closes[i - 2] < opens[i - 2]) and (closes[i - 2] < st_v[i - 2]) and (c1_body >= atrs[i - 2] * C1_MIN_ATR) and (c1_body >= c1_rng * C1_BODY_RATIO) and vol_ok

                ret_ce  = imp_ce and (closes[i - 1] >= c1_mid) and (lows[i - 1] >= lows[i - 2]) and (st_d[i - 1] == -1) and cpr_ce and vwap_ce and adx_ce and (not is_choppy_mkt) and htf_bull and shield_ce
                ret_pe  = imp_pe and (closes[i - 1] <= c1_mid) and (highs[i - 1] <= highs[i - 2]) and (st_d[i - 1] == 1)  and cpr_pe and vwap_pe and adx_pe and (not is_choppy_mkt) and htf_bear and shield_pe

                # 2. SMC OB
                ob_ce   = (not bull_ob_used) and (not np.isnan(bull_ob_top)) and (i <= bull_ob_exp) and (lows[i] <= bull_ob_top) and (closes[i] > bull_ob_bot) and (closes[i] > opens[i]) and (st_d[i] == -1) and (closes[i] > vwaps[i]) and adx_ce and cpr_ce and (not is_choppy_mkt) and htf_bull and shield_ce
                ob_pe   = (not bear_ob_used) and (not np.isnan(bear_ob_top)) and (i <= bear_ob_exp) and (highs[i] >= bear_ob_bot) and (closes[i] < bear_ob_top) and (closes[i] < opens[i]) and (st_d[i] == 1)  and (closes[i] < vwaps[i]) and adx_pe and cpr_pe and (not is_choppy_mkt) and htf_bear and shield_pe

                # 3. FLIP50
                age_up  = (i - 1) - flip_bar_up
                age_dn  = (i - 1) - flip_bar_dn
                flp_ce  = (not flip_up_used) and (not flip_up_broke) and (FLIP_MIN_BARS <= age_up <= FLIP_MAX_BARS) and (st_d[i - 1] == -1) and (lows[i - 1] <= flip_mid_up + atrs[i - 1] * FLIP_TOUCH_TOL) and (closes[i - 1] > flip_mid_up) and (closes[i - 1] > opens[i - 1]) and cpr_ce and vwap_ce and (dip[i - 1] > dim[i - 1]) and (not is_choppy_flip) and htf_bull and shield_ce
                flp_pe  = (not flip_dn_used) and (not flip_dn_broke) and (FLIP_MIN_BARS <= age_dn <= FLIP_MAX_BARS) and (st_d[i - 1] == 1)  and (highs[i - 1] >= flip_mid_dn - atrs[i - 1] * FLIP_TOUCH_TOL) and (closes[i - 1] < flip_mid_dn) and (closes[i - 1] < opens[i - 1]) and cpr_pe and vwap_pe and (dim[i - 1] > dip[i - 1]) and (not is_choppy_flip) and htf_bear and shield_pe

                if ret_ce or ob_ce or flp_ce:
                    is_ob = (not ret_ce) and ob_ce
                    trade_state   = 1
                    entry_side    = "CE"
                    entry_setup   = "RETEST" if ret_ce else ("SMC OB" if is_ob else "FLIP50")
                    entry_px      = float(closes[i]) if is_ob else float(opens[i])
                    atr_ref       = float(atrs[i]) if is_ob else float(atrs[i - 1])
                    buf           = atr_ref * atr_sl_mult
                    if is_ob:
                        bull_ob_used  = True
                        sl_px         = float(bull_ob_bot) - buf
                        entry_at_open = False
                    else:
                        if entry_setup == "FLIP50":
                            flip_up_used = True
                        sl_px         = min(float(lows[i - 1]), float(lows[i - 2])) - buf
                        entry_at_open = (not next_bar_only)
                    max_sl_cap = atr_ref * (1.75 if strat_id == 2 else 1.50)
                    if sl_px >= entry_px or (entry_px - sl_px) > max_sl_cap:
                        sl_px = entry_px - (atr_ref * 1.2)
                    tp_px         = entry_px * (1.0 + tgt_pct / 100.0)
                    tp_reached    = False
                    is_trailing   = False
                    peak_px       = entry_px
                    entry_dt      = dt
                    entry_iv      = float(ivs[i - 1])
                    entry_bar_idx = i
                    daily_trades += 1
                    last_day_signal = {"side": "CE", "setup": entry_setup, "entry_px": round(entry_px, 2), "sl_px": round(sl_px, 2), "tp_px": round(tp_px, 2), "entry_time": dt.strftime("%H:%M")}

                elif ret_pe or ob_pe or flp_pe:
                    is_ob = (not ret_pe) and ob_pe
                    trade_state   = -1
                    entry_side    = "PE"
                    entry_setup   = "RETEST" if ret_pe else ("SMC OB" if is_ob else "FLIP50")
                    entry_px      = float(closes[i]) if is_ob else float(opens[i])
                    atr_ref       = float(atrs[i]) if is_ob else float(atrs[i - 1])
                    buf           = atr_ref * atr_sl_mult
                    if is_ob:
                        bear_ob_used  = True
                        sl_px         = float(bear_ob_top) + buf
                        entry_at_open = False
                    else:
                        if entry_setup == "FLIP50":
                            flip_dn_used = True
                        sl_px         = max(float(highs[i - 1]), float(highs[i - 2])) + buf
                        entry_at_open = (not next_bar_only)
                    max_sl_cap = atr_ref * (1.75 if strat_id == 2 else 1.50)
                    if sl_px <= entry_px or (sl_px - entry_px) > max_sl_cap:
                        sl_px = entry_px + (atr_ref * 1.2)
                    tp_px         = entry_px * (1.0 - tgt_pct / 100.0)
                    tp_reached    = False
                    is_trailing   = False
                    peak_px       = entry_px
                    entry_dt      = dt
                    entry_iv      = float(ivs[i - 1])
                    entry_bar_idx = i
                    daily_trades += 1
                    last_day_signal = {"side": "PE", "setup": entry_setup, "entry_px": round(entry_px, 2), "sl_px": round(sl_px, 2), "tp_px": round(tp_px, 2), "entry_time": dt.strftime("%H:%M")}

        # B. CHECK EXITS
        exit_window = (i > entry_bar_idx) or entry_at_open
        if trade_state == 1 and exit_window:
            tp_hit = (not tp_reached) and (highs[i] >= tp_px)
            sl_hit = lows[i] <= sl_px
            exit_px, exit_reason = np.nan, ""

            if tp_hit and not sl_hit:
                tp_reached  = True
                is_trailing = True
                peak_px     = float(highs[i])
                lock_lvl    = entry_px + (tp_px - entry_px) * POST_TGT_LOCK_FRAC
                sl_px       = max(sl_px, lock_lvl)
            elif sl_hit:
                exit_px = float(opens[i]) if opens[i] < sl_px else sl_px
                if tp_reached and exit_px < entry_px:
                    exit_px = entry_px + (tp_px - entry_px) * POST_TGT_LOCK_FRAC
                exit_reason = "POST-TGT TRAIL EXIT" if tp_reached else ("ATR TRAIL EXIT" if is_trailing else "STOP LOSS")
            elif is_eod_bar:
                exit_px, exit_reason = float(closes[i]), "EOD SQUARE-OFF"

            if not np.isnan(exit_px):
                hold_mins = max((dt - entry_dt).total_seconds() / 60.0, 5.0)
                opt_leg = calc_atm_option_leg(entry_px, exit_px, hold_mins, entry_iv, "CE", lot_size)
                completed_trades.append({
                    "Trade_ID": f"S{strat_id}_{d}_{sym}_{entry_dt.strftime('%H%M')}",
                    "Strategy": f"Strategy_{strat_id}",
                    "Date": str(d),
                    "Symbol": sym,
                    "Tier": tier_name,
                    "Setup": entry_setup,
                    "Side": "CE",
                    "Entry_Time": entry_dt.strftime("%H:%M"),
                    "Exit_Time": dt.strftime("%H:%M"),
                    "Spot_Entry": round(entry_px, 2),
                    "Spot_Exit": round(exit_px, 2),
                    "Spot_PnL_%": round(((exit_px - entry_px) / entry_px) * 100.0, 3),
                    "Exit_Reason": exit_reason,
                    "Strike_ATM": opt_leg["strike"],
                    "Opt_Entry": opt_leg["opt_entry"],
                    "Opt_Exit": opt_leg["opt_exit"],
                    "Qty": opt_leg["qty"],
                    "Capital_Used": opt_leg["buy_val"],
                    "Gross_PnL_Rs": opt_leg["gross_pnl"],
                    "Total_Cost_Rs": opt_leg["total_cost"],
                    "Net_PnL_Rs": opt_leg["net_pnl"],
                    "Net_ROI_%": opt_leg["net_pct"],
                })
                trade_state = 0
            else:
                if tp_reached:
                    peak_px = max(peak_px, float(highs[i]))
                    sl_px = max(sl_px, peak_px - float(atrs[i]) * POST_TGT_MUL)
                elif PRE_TGT_TRAIL:
                    gain_pct = ((float(highs[i]) - entry_px) / entry_px) * 100.0
                    if gain_pct >= TRAIL_ACT_PCT:
                        is_trailing = True
                        if use_be_lock:
                            sl_px = max(sl_px, entry_px * 1.0005)
                        sl_px = max(sl_px, float(closes[i]) - float(atrs[i]) * ATR_TRAIL_MUL)

        elif trade_state == -1 and exit_window:
            tp_hit = (not tp_reached) and (lows[i] <= tp_px)
            sl_hit = highs[i] >= sl_px
            exit_px, exit_reason = np.nan, ""

            if tp_hit and not sl_hit:
                tp_reached  = True
                is_trailing = True
                peak_px     = float(lows[i])
                lock_lvl    = entry_px - (entry_px - tp_px) * POST_TGT_LOCK_FRAC
                sl_px       = min(sl_px, lock_lvl)
            elif sl_hit:
                exit_px = float(opens[i]) if opens[i] > sl_px else sl_px
                if tp_reached and exit_px > entry_px:
                    exit_px = entry_px - (entry_px - tp_px) * POST_TGT_LOCK_FRAC
                exit_reason = "POST-TGT TRAIL EXIT" if tp_reached else ("ATR TRAIL EXIT" if is_trailing else "STOP LOSS")
            elif is_eod_bar:
                exit_px, exit_reason = float(closes[i]), "EOD SQUARE-OFF"

            if not np.isnan(exit_px):
                hold_mins = max((dt - entry_dt).total_seconds() / 60.0, 5.0)
                opt_leg = calc_atm_option_leg(entry_px, exit_px, hold_mins, entry_iv, "PE", lot_size)
                completed_trades.append({
                    "Trade_ID": f"S{strat_id}_{d}_{sym}_{entry_dt.strftime('%H%M')}",
                    "Strategy": f"Strategy_{strat_id}",
                    "Date": str(d),
                    "Symbol": sym,
                    "Tier": tier_name,
                    "Setup": entry_setup,
                    "Side": "PE",
                    "Entry_Time": entry_dt.strftime("%H:%M"),
                    "Exit_Time": dt.strftime("%H:%M"),
                    "Spot_Entry": round(entry_px, 2),
                    "Spot_Exit": round(exit_px, 2),
                    "Spot_PnL_%": round(((entry_px - exit_px) / entry_px) * 100.0, 3),
                    "Exit_Reason": exit_reason,
                    "Strike_ATM": opt_leg["strike"],
                    "Opt_Entry": opt_leg["opt_entry"],
                    "Opt_Exit": opt_leg["opt_exit"],
                    "Qty": opt_leg["qty"],
                    "Capital_Used": opt_leg["buy_val"],
                    "Gross_PnL_Rs": opt_leg["gross_pnl"],
                    "Total_Cost_Rs": opt_leg["total_cost"],
                    "Net_PnL_Rs": opt_leg["net_pnl"],
                    "Net_ROI_%": opt_leg["net_pct"],
                })
                trade_state = 0
            else:
                if tp_reached:
                    peak_px = min(peak_px, float(lows[i]))
                    sl_px = min(sl_px, peak_px + float(atrs[i]) * POST_TGT_MUL)
                elif PRE_TGT_TRAIL:
                    gain_pct = ((entry_px - float(lows[i])) / entry_px) * 100.0
                    if gain_pct >= TRAIL_ACT_PCT:
                        is_trailing = True
                        if use_be_lock:
                            sl_px = min(sl_px, entry_px * 0.9995)
                        sl_px = min(sl_px, float(closes[i]) + float(atrs[i]) * ATR_TRAIL_MUL)

    # Build Live Block Status for Tab 1 / Tab 2 Wall
    last_ltp = round(float(closes[-1]), 2)
    last_dt_date = dates[-1]
    latest_date_in_feed = max(dates)
    is_today_bar = (last_dt_date == latest_date_in_feed)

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

    return completed_trades, block


# ==========================================
# 6. CSV MERGE & WEB DASHBOARD JSON BUILDER
# ==========================================
def merge_and_save_csv(new_trades: list, csv_path: Path) -> pd.DataFrame:
    cols = [
        "Trade_ID", "Strategy", "Date", "Symbol", "Tier", "Setup", "Side",
        "Entry_Time", "Exit_Time", "Spot_Entry", "Spot_Exit", "Spot_PnL_%",
        "Exit_Reason", "Strike_ATM", "Opt_Entry", "Opt_Exit", "Qty",
        "Capital_Used", "Gross_PnL_Rs", "Total_Cost_Rs", "Net_PnL_Rs", "Net_ROI_%"
    ]
    df_existing = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame(columns=cols)
    df_new = pd.DataFrame(new_trades, columns=cols) if new_trades else pd.DataFrame(columns=cols)

    combined = pd.concat([df_existing, df_new], ignore_index=True)
    if not combined.empty:
        combined = combined.drop_duplicates(subset=["Trade_ID"], keep="last")
        combined = combined.sort_values(["Date", "Entry_Time", "Symbol"], ascending=[False, False, True]).reset_index(drop=True)
    combined.to_csv(csv_path, index=False)
    shutil.copyfile(csv_path, DOCS_DIR / csv_path.name)
    return combined


def build_strategy_summary(df: pd.DataFrame) -> dict:
    if df.empty:
        return {
            "total_trades": 0, "wins": 0, "losses": 0, "win_rate": 0.0,
            "gross_pnl": 0.0, "total_charges": 0.0, "net_pnl": 0.0,
            "daily_calendar": {}, "recent_trades": []
        }

    total_trades = int(len(df))
    wins = int((df["Net_PnL_Rs"] > 0).sum())
    losses = total_trades - wins
    win_rate = round((wins / total_trades) * 100.0, 2)
    gross_pnl = round(float(df["Gross_PnL_Rs"].sum()), 2)
    total_charges = round(float(df["Total_Cost_Rs"].sum()), 2)
    net_pnl = round(float(df["Net_PnL_Rs"].sum()), 2)

    # Calendar map: "YYYY-MM-DD" -> {trades, wins, net_pnl, gross_pnl, charges, trade_list}
    cal_map = {}
    for dt_str, grp in df.groupby("Date"):
        d_wins = int((grp["Net_PnL_Rs"] > 0).sum())
        cal_map[str(dt_str)] = {
            "date": str(dt_str),
            "trades": int(len(grp)),
            "wins": d_wins,
            "losses": int(len(grp) - d_wins),
            "net_pnl": round(float(grp["Net_PnL_Rs"].sum()), 2),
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
        "daily_calendar": cal_map,
        "recent_trades": df.head(300).to_dict(orient="records"),
    }


import threading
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
        requests.post(
            f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage",
            json={"chat_id": TG_CHAT_ID, "text": msg, "parse_mode": "HTML"},
            timeout=10,
        )
    except Exception:
        pass


# ==========================================
# 7. MAIN ENTRYPOINT
# ==========================================
def main():
    now_ist = datetime.now(IST)
    today_str = now_ist.strftime("%Y-%m-%d")
    print(f"[{now_ist.strftime('%Y-%m-%d %H:%M:%S IST')}] Running Dual-Strategy Web Engine (Mode={RUN_MODE})...")

    if not DHAN_ACCESS_TOKEN or not DHAN_CLIENT_ID:
        print("[ERROR] Missing DHAN_CLIENT_ID or DHAN_ACCESS_TOKEN!")
        return

    inst_map = load_dhan_instrument_map(WATCHLIST)

    if RUN_MODE == "test":
        df_n = fetch_dhan_intraday_5m(inst_map["NIFTY"], days_back=5)
        send_telegram(f"🧪 Dual-Strategy Web Engine TEST OK | Mapped: {len(inst_map)}/221 | NIFTY Bars: {len(df_n)}")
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

    def execute_scan_cycle(days_back: int, send_live_alerts: bool = False):
        cycle_now = datetime.now(IST)
        cycle_today = cycle_now.strftime("%Y-%m-%d")
        engine_state = load_engine_state(cycle_today)
        sent_set = set(engine_state.get("sent_keys", []))
        print(f"[{cycle_now.strftime('%H:%M:%S IST')}] Starting 221-symbol scan (days_back={days_back}, alerts={send_live_alerts})...")

        # Build NIFTY 50 regime dataframe for Strategy 2
        nifty_reg = pd.DataFrame()
        if "NIFTY" in inst_map:
            df_n = fetch_dhan_intraday_5m(inst_map["NIFTY"], days_back=days_back)
            if not df_n.empty:
                df_n = prepare_symbol_df(df_n)
                df_n["nifty_bull"] = (df_n["close"] > df_n["vwap"]) | (df_n["st_dir"] == -1)
                df_n["nifty_bear"] = (df_n["close"] < df_n["vwap"]) | (df_n["st_dir"] == 1)
                nifty_reg = df_n[["datetime", "nifty_bull", "nifty_bear"]].sort_values("datetime").reset_index(drop=True)

        s1_trades_all, s2_trades_all = [], []
        s1_blocks_map, s2_blocks_map = {}, {}

        def _process_symbol(item):
            sym, info = item
            time.sleep(0.15)
            df_raw = fetch_dhan_intraday_5m(info, days_back=days_back)
            if df_raw.empty or len(df_raw) < 35:
                idle_b = {"symbol": sym, "tier": get_symbol_tier_info(sym)[0], "ltp": 0.0, "status": "IDLE", "side": "-", "setup": "-", "entry_px": None, "sl_px": None, "tp_px": None, "entry_time": "-", "live_pnl_pct": 0.0}
                return sym, [], idle_b, [], idle_b

            df_prep = prepare_symbol_df(df_raw)
            if not nifty_reg.empty and sym != "NIFTY":
                df_prep = pd.merge_asof(df_prep, nifty_reg, on="datetime", direction="backward")
            else:
                df_prep["nifty_bull"] = True
                df_prep["nifty_bear"] = True

            lot_sz = int(info.get("lotSize", 1))
            t1, b1 = simulate_strategy_on_symbol(sym, df_prep, lot_sz, strat_id=1)
            t2, b2 = simulate_strategy_on_symbol(sym, df_prep, lot_sz, strat_id=2)

            if send_live_alerts:
                # 1. Instant BUY CE / BUY PE Entry Alerts (fired immediately without waiting for other symbols)
                for s_lbl, blk in [("Strategy 1", b1), ("Strategy 2 (Anti-SL)", b2)]:
                    if blk["status"] in ("ACTIVE_CE", "ACTIVE_PE"):
                        e_key = f"ENTRY_{cycle_today}_{s_lbl}_{sym}_{blk['side']}_{blk['entry_time']}"
                        with _STATE_LOCK:
                            is_new_entry = e_key not in sent_set
                            if is_new_entry:
                                sent_set.add(e_key)
                        if is_new_entry:
                            emoji = "🟢" if blk["side"] == "CE" else "🔴"
                            send_telegram("\n".join([
                                f"{emoji} <b>BUY {blk['side']} SIGNAL — {sym}</b> [{s_lbl}]",
                                f"📌 <b>Setup:</b> {blk['setup']} | <b>Time:</b> {blk['entry_time']} IST",
                                f"🎯 <b>Spot Entry:</b> ₹{blk['entry_px']} | <b>LTP:</b> ₹{blk['ltp']}",
                                f"🛑 <b>SL:</b> ₹{blk['sl_px']} | 🎯 <b>Target:</b> ₹{blk['tp_px']}",
                                f"📊 <b>Tier:</b> {blk['tier']} | <b>Lot Size:</b> {lot_sz}",
                            ]))

                # 2. Instant Paper Trade Exit Alerts for today's closed trades
                for s_lbl, tr_list in [("Strategy 1", t1), ("Strategy 2 (Anti-SL)", t2)]:
                    for tr in tr_list:
                        if tr["Date"] == cycle_today:
                            x_key = f"EXIT_{tr['Trade_ID']}_{tr['Exit_Time']}"
                            with _STATE_LOCK:
                                is_new_exit = x_key not in sent_set
                                if is_new_exit:
                                    sent_set.add(x_key)
                            if is_new_exit:
                                x_icon = "✅" if tr["Net_PnL_Rs"] > 0 else "❌"
                                send_telegram("\n".join([
                                    f"{x_icon} <b>PAPER EXIT — {sym} {tr['Side']}</b> [{s_lbl} • {tr['Setup']}]",
                                    f"⏱ <b>Time:</b> {tr['Entry_Time']} → {tr['Exit_Time']} ({tr['Exit_Reason']})",
                                    f"💵 <b>ATM {tr['Strike_ATM']}:</b> ₹{tr['Opt_Entry']} → ₹{tr['Opt_Exit']} (Qty: {tr['Qty']})",
                                    f"💰 <b>Net P&L:</b> ₹{tr['Net_PnL_Rs']:+,.2f} ({tr['Net_ROI_%']:+.1f}%)",
                                ]))

            return sym, t1, b1, t2, b2

        with ThreadPoolExecutor(max_workers=5) as pool:
            futures = [pool.submit(_process_symbol, kv) for kv in inst_map.items()]
            done = 0
            for fut in as_completed(futures):
                done += 1
                sym, t1, b1, t2, b2 = fut.result()
                s1_trades_all.extend(t1)
                s2_trades_all.extend(t2)
                s1_blocks_map[sym] = b1
                s2_blocks_map[sym] = b2
                if done % 40 == 0 or done == len(inst_map):
                    print(f"[PROGRESS] Processed {done}/{len(inst_map)} symbols...")

        engine_state["sent_keys"] = sorted(list(sent_set))
        save_engine_state(engine_state)

        # Preserve exact 221-symbol grid order
        s1_blocks_ordered = [s1_blocks_map.get(s, {"symbol": s, "tier": get_symbol_tier_info(s)[0], "ltp": 0.0, "status": "IDLE", "side": "-", "setup": "-", "entry_px": None, "sl_px": None, "tp_px": None, "entry_time": "-", "live_pnl_pct": 0.0}) for s in WATCHLIST]
        s2_blocks_ordered = [s2_blocks_map.get(s, {"symbol": s, "tier": get_symbol_tier_info(s)[0], "ltp": 0.0, "status": "IDLE", "side": "-", "setup": "-", "entry_px": None, "sl_px": None, "tp_px": None, "entry_time": "-", "live_pnl_pct": 0.0}) for s in WATCHLIST]

        # Merge into permanent unlimited paper-trading CSVs
        df_s1_full = merge_and_save_csv(s1_trades_all, CSV_S1_FILE)
        df_s2_full = merge_and_save_csv(s2_trades_all, CSV_S2_FILE)

        # Export docs/data.json consumed by GitHub Pages auto-refreshing UI
        web_payload = {
            "updated_ist": now_ist.strftime("%Y-%m-%d %H:%M:%S IST"),
            "date": today_str,
            "total_symbols": len(WATCHLIST),
            "strategy1": {
                "name": "Strategy 1 — Classic Trend-Day v2 (09:25 IST, 0.5x ATR SL)",
                "blocks": s1_blocks_ordered,
                "paper": build_strategy_summary(df_s1_full),
                "csv_url": "strategy1_unlimited_trades.csv",
            },
            "strategy2": {
                "name": "Strategy 2 — Anti-SL Shielded v2 (09:40 IST, RSI + 20EMA + NIFTY + BE Lock)",
                "blocks": s2_blocks_ordered,
                "paper": build_strategy_summary(df_s2_full),
                "csv_url": "strategy2_unlimited_trades.csv",
            },
        }
        WEB_DATA_JSON.write_text(json.dumps(web_payload, indent=2), encoding="utf-8")
        print(f"[DONE] Saved {WEB_DATA_JSON} | S1 Total Trades: {len(df_s1_full)} | S2 Total Trades: {len(df_s2_full)}")

    if RUN_MODE == "seed60d":
        execute_scan_cycle(days_back=60, send_live_alerts=False)
        git_push_updates("chore: seed 60-day dual-strategy history & CSVs [skip ci]")
        return

    if RUN_MODE == "live":
        execute_scan_cycle(days_back=5, send_live_alerts=True)
        git_push_updates("chore: single live dual-strategy scan update [skip ci]")
        return

    # RUN_MODE == "live_day": Continuous 5-minute loop from morning until 15:20 IST
    print("[LIVE_DAY] Starting continuous market-hours loop until 15:20 IST...")
    while True:
        cur_ist = datetime.now(IST)
        mins_now = cur_ist.hour * 60 + cur_ist.minute
        if mins_now > (15 * 60 + 20):
            print(f"[{cur_ist.strftime('%H:%M:%S IST')}] Market closed (>15:20 IST). Final sync & exit.")
            execute_scan_cycle(days_back=5, send_live_alerts=True)
            git_push_updates("chore: final EOD dual-strategy update [skip ci]")
            break

        if mins_now >= (9 * 60 + 15):
            execute_scan_cycle(days_back=5, send_live_alerts=True)
            git_push_updates(f"chore: live 5m scan {cur_ist.strftime('%H:%M IST')} [skip ci]")
        else:
            print(f"[{cur_ist.strftime('%H:%M:%S IST')}] Waiting for market open (09:15 IST)...")

        # Sleep until next 5-minute boundary + 8 seconds buffer for Dhan candle close
        now_sec = datetime.now(IST)
        sec_to_next_5m = 300 - ((now_sec.minute % 5) * 60 + now_sec.second) + 2
        time.sleep(max(5, sec_to_next_5m))


if __name__ == "__main__":
    main()
