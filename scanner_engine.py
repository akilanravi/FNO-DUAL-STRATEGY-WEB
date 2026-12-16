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
CSV_S3_FILE        = DATA_DIR / "strategy3_unlimited_trades.csv"
STATE_JSON_FILE    = DATA_DIR / "engine_state.json"
WEB_DATA_JSON      = DOCS_DIR / "data.json"

CAPITAL_PER_TRADE      = 20000.0   # Rs 20,000 per option slot
MAX_TRADES_PER_SYM_DAY = 6         # Pine maxDailyTrd
LAST_ENTRY_HOUR        = 15
LAST_ENTRY_MIN         = 0
EOD_HOUR, EOD_MIN      = 15, 15
LIVE_DAYS_BACK         = 30        # history loaded so indicators / SMC zones settle like on the chart
SEED_DAYS_BACK         = 89        # Dhan intraday limit is 90 days
SEED_KEEP_DAYS         = 60

# Pine default inputs (change here if you change them on the chart)
ST_PERIOD, ST_FACTOR = 10, 2.0
S1_WICK_TOL          = 0.05
S1_ST_TOUCH_ATR      = 0.25
S1_MIN_BODY_ATR      = 0.50
S1_SL_MULT           = 0.5
S2_START_MINS        = 25
S2_RSI_LEN           = 14
S2_RSI_BULL          = 55.0
S2_RSI_BEAR          = 45.0
S2_SL_MULT           = 1.0
S2_BE_LOCK_PCT       = 0.05
C1_MIN_ATR           = 0.6
C1_BODY_RATIO        = 0.45
TOUCH_TOL            = 0.20
FLIP_MIN_BARS        = 1
FLIP_MAX_BARS        = 8
FLIP_TOUCH_TOL       = 0.20
SWING_LEN            = 5
FVG_MIN_ATR          = 0.30
BOX_EXTEND           = 35
S3_MIN_SCORE         = 1
S3_SWEEP_BARS        = 8
S3_SL_MULT           = 0.5
MIN_QUALITY_SCORE    = 3
QUALITY_ADX_MIN      = 16.0
QUALITY_VOL_MULT     = 1.05
QUALITY_BODY_RATIO   = 0.40
QUALITY_ATR_MIN_PCT  = 0.05
QUALITY_ATR_MAX_PCT  = 1.50
MAX_STOP_ATR         = 2.5
POST_TGT_LOCK_FRAC   = 0.50
POST_TGT_MUL         = 1.0
ATR_TRAIL_MUL        = 1.2
TRAIL_ACT_PCT        = 0.25

# ==========================================
# 2. ALL 221 F&O SYMBOLS + TIER MAPPER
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
    elif t in TIER_2_SYMS:
        return "Tier 2 (0.55%)", 0.55
    elif t in TIER_4_SYMS or any(k in t for k in ("SILVER", "CRUDE", "NATURALGAS", "NATGAS", "COPPER")):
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


def fetch_dhan_intraday_5m(inst_info: dict, days_back: int = LIVE_DAYS_BACK) -> pd.DataFrame:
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
        df = df.dropna(subset=["open", "high", "low", "close"]).sort_values("datetime").reset_index(drop=True)

        # Keep strictly inside NSE session hours (09:15 to 15:29 IST)
        mins = df["datetime"].dt.hour * 60 + df["datetime"].dt.minute
        df = df[(mins >= 9 * 60 + 15) & (mins <= 15 * 60 + 29)].reset_index(drop=True)

        # Mark the still-forming candle: only open-price entries may use it, never exits or SMC entries
        df["forming"] = df["datetime"] + timedelta(minutes=5) > now_ist

        return df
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
# 5. INDICATORS & SIGNAL ENGINE
#    Line-by-line port of "Master Strategy v2.1 (S1/S2/S3 + SMC)" Pine script, DEFAULT inputs.
# ==========================================
def pine_rma(series: pd.Series, length: int) -> pd.Series:
    """ta.rma: seeded with the SMA of the first `length` values."""
    x = series.to_numpy(dtype=float)
    out = np.full(len(x), np.nan)
    start = next((i for i, v in enumerate(x) if not np.isnan(v)), None)
    if start is None or len(x) - start < length:
        return pd.Series(out, index=series.index)
    prev = x[start:start + length].mean()
    out[start + length - 1] = prev
    for i in range(start + length, len(x)):
        prev = prev + (x[i] - prev) / length
        out[i] = prev
    return pd.Series(out, index=series.index)


def pine_ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False).mean()


def true_range(high, low, close) -> pd.Series:
    pc = close.shift(1)
    return pd.concat([high - low, (high - pc).abs(), (low - pc).abs()], axis=1).max(axis=1)


def calc_supertrend(high, low, close, period: int, factor: float):
    """ta.supertrend: direction -1 = bullish, 1 = bearish."""
    atr = pine_rma(true_range(high, low, close), period).to_numpy()
    hl2 = ((high + low) / 2.0).to_numpy()
    c = close.to_numpy()
    n = len(c)
    st_val, st_dir = np.full(n, np.nan), np.ones(n, dtype=int)
    prev_up, prev_lo, prev_st = 0.0, 0.0, np.nan
    for i in range(n):
        up, lo = hl2[i] + factor * atr[i], hl2[i] - factor * atr[i]
        pc = c[i - 1] if i else np.nan
        p_up = 0.0 if np.isnan(prev_up) else prev_up
        p_lo = 0.0 if np.isnan(prev_lo) else prev_lo
        lo = lo if (lo > p_lo or pc < p_lo) else p_lo
        up = up if (up < p_up or pc > p_up) else p_up
        if i == 0 or np.isnan(atr[i - 1]):
            d = 1
        elif prev_st == prev_up:
            d = -1 if c[i] > up else 1
        else:
            d = 1 if c[i] < lo else -1
        st = lo if d == -1 else up
        st_dir[i], st_val[i] = d, st
        prev_up, prev_lo, prev_st = up, lo, st
    return st_val, st_dir


def calc_dmi(high, low, close, length: int):
    up, down = high.diff(), -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=high.index).where(up.notna())
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=high.index).where(down.notna())
    tr = true_range(high, low, close)
    tr.iloc[0] = np.nan
    trur = pine_rma(tr, length).replace(0, np.nan)
    plus = (100.0 * pine_rma(plus_dm, length) / trur).ffill()
    minus = (100.0 * pine_rma(minus_dm, length) / trur).ffill()
    total = (plus + minus).replace(0, 1.0)
    adx = 100.0 * pine_rma((plus - minus).abs() / total, length)
    return plus, minus, adx


def calc_rsi(close: pd.Series, length: int) -> pd.Series:
    delta = close.diff()
    up = pine_rma(delta.clip(lower=0.0), length)
    down = pine_rma((-delta).clip(lower=0.0), length)
    rsi = 100.0 - 100.0 / (1.0 + up / down.replace(0, np.nan))
    return rsi.mask(down == 0, 100.0)


def prepare_symbol_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().sort_values("datetime").reset_index(drop=True)
    if "forming" not in df.columns:
        df["forming"] = False
    df["date"] = df["datetime"].dt.date
    h, l, c = df["high"], df["low"], df["close"]

    df["atr"] = pine_rma(true_range(h, l, c), 14)
    df["ema9"], df["ema20"], df["ema21"] = pine_ema(c, 9), pine_ema(c, 20), pine_ema(c, 21)
    df["rsi"] = calc_rsi(c, S2_RSI_LEN)
    df["di_plus"], df["di_minus"], df["adx"] = calc_dmi(h, l, c, 14)
    df["st_val"], df["st_dir"] = calc_supertrend(h, l, c, ST_PERIOD, ST_FACTOR)
    df["vol_sma"] = df["volume"].rolling(20).mean()

    hlc3 = (h + l + c) / 3.0
    cum_v = df["volume"].groupby(df["date"]).cumsum()
    vwap = (hlc3 * df["volume"]).groupby(df["date"]).cumsum() / cum_v.replace(0, np.nan)
    if df["volume"].sum() <= 0:
        # Dhan sends no volume for indices: use the session average price instead
        vwap = hlc3.groupby(df["date"]).cumsum() / (df.groupby("date").cumcount() + 1)
    df["vwap"] = vwap

    log_ret = np.log(c / c.shift(1))
    df["iv"] = (log_ret.rolling(75).std() * np.sqrt(75 * 252)).fillna(0.24).clip(0.14, 0.75)

    # 15-minute values of the last COMPLETED 15m candle
    mins = df["datetime"].dt.hour * 60 + df["datetime"].dt.minute
    bucket = df["datetime"] - pd.to_timedelta((mins - 555) % 15, unit="min")
    m15 = df.groupby(bucket).agg(high=("high", "max"), low=("low", "min"), close=("close", "last"))
    _, d15 = calc_supertrend(m15["high"], m15["low"], m15["close"], ST_PERIOD, ST_FACTOR)
    conf = pd.DataFrame({
        "htf_dir": pd.Series(d15, index=m15.index).shift(1),
        "htf_ema": pine_ema(m15["close"], 20).shift(1),
        "htf_close": m15["close"].shift(1),
    })
    for col in conf.columns:
        df[col] = bucket.map(conf[col])
    return df


def nifty_trend_frame(df_n: pd.DataFrame) -> pd.DataFrame:
    """f_nifty_align(): 1 bullish, -1 bearish, 0 neither (from the previous 5m candle)."""
    d, c, e = df_n["st_dir"].shift(1), df_n["close"].shift(1), df_n["ema20"].shift(1)
    trend = np.where((d == -1) & (c > e), 1, np.where((d == 1) & (c < e), -1, 0))
    return pd.DataFrame({"datetime": df_n["datetime"], "nifty_trend": trend})


def is_mcx_like(sym: str) -> bool:
    # Same text test as Pine's isMCX. Note: it is also true for HINDZINC and HINDCOPPER.
    return any(k in sym.upper() for k in ("GOLD", "SILVER", "CRUDE", "NATURALGAS", "NATGAS", "COPPER", "ZINC", "ALUMIN", "LEAD"))


def simulate_master_strategy(sym: str, df: pd.DataFrame, lot_size: int):
    """One shared position, priority S2 > S1 > S3, exactly like the chart.
    Returns (closed_trades, entry_signals, open_position_or_None)."""
    tier_name, tgt_pct = get_symbol_tier_info(sym)
    mcx = is_mcx_like(sym)
    n = len(df)
    if n < 40:
        return [], [], None

    col = lambda k: df[k].to_numpy()
    o, h, l, c, vol = col("open"), col("high"), col("low"), col("close"), col("volume")
    atr, ema9, ema20, ema21 = col("atr"), col("ema9"), col("ema20"), col("ema21")
    rsi, dip, dim, adx = col("rsi"), col("di_plus"), col("di_minus"), col("adx")
    st, sd, vwap, vsma, ivs = col("st_val"), col("st_dir"), col("vwap"), col("vol_sma"), col("iv")
    htf_d, htf_e, htf_c = col("htf_dir"), col("htf_ema"), col("htf_close")
    nifty = df["nifty_trend"].to_numpy(dtype=float) if "nifty_trend" in df.columns else np.full(n, np.nan)
    forming = col("forming")
    dts, dates = df["datetime"].tolist(), df["date"].tolist()

    last_sh = last_sl = np.nan
    sh_broken = sl_broken = False
    ssl_bar = bsl_bar = -10**9
    ob_bull = {"top": np.nan, "bot": np.nan, "bar": 0, "exp": 0, "used": True}
    ob_bear, fvg_bull, fvg_bear = dict(ob_bull), dict(ob_bull), dict(ob_bull)
    flip_up = flip_dn = None
    flip_up_used = flip_dn_used = False
    f5_high = f5_low = np.nan
    f5_mid = np.full(n, np.nan)

    pos = None
    daily_trades, cur_day = 0, None
    trades, signals = [], []

    def zone(top, bot, i):
        return {"top": top, "bot": bot, "bar": i, "exp": i + BOX_EXTEND, "used": False}

    def alive(z, i):
        return (not z["used"]) and (not np.isnan(z["top"])) and z["bar"] < i <= z["exp"]

    def body_ratio(i):
        return abs(c[i] - o[i]) / max(h[i] - l[i], 0.05)

    for i in range(n):
        dt = dts[i]
        new_day = dates[i] != cur_day
        if new_day:
            cur_day, daily_trades = dates[i], 0
            f5_high = f5_low = np.nan
        mins_day = dt.hour * 60 + dt.minute
        from_open = mins_day - (540 if mcx else 555)
        if 0 <= from_open < 5:
            f5_high, f5_low = h[i], l[i]
        f5_mid[i] = (f5_high + f5_low) * 0.5

        # ---------- SMC: pivots, sweeps, order blocks, FVG ----------
        if i >= 2 * SWING_LEN:
            p = i - SWING_LEN
            if h[p] >= h[p - SWING_LEN:p].max() and h[p] > h[p + 1:i + 1].max():
                last_sh, sh_broken = h[p], False
            if l[p] <= l[p - SWING_LEN:p].min() and l[p] < l[p + 1:i + 1].min():
                last_sl, sl_broken = l[p], False
        if (not sl_broken) and l[i] < last_sl < c[i]:
            ssl_bar = i
        if (not sh_broken) and h[i] > last_sh > c[i]:
            bsl_bar = i

        if not ob_bull["used"] and c[i] < ob_bull["bot"]:
            ob_bull["used"] = True
        if not ob_bear["used"] and c[i] > ob_bear["top"]:
            ob_bear["used"] = True
        if i and (not sh_broken) and c[i] > last_sh and c[i - 1] <= last_sh:
            sh_broken = True
            for k in range(1, min(11, i + 1)):
                if c[i - k] < o[i - k]:
                    ob_bull = zone(h[i - k], l[i - k], i)
                    break
        if i and (not sl_broken) and c[i] < last_sl and c[i - 1] >= last_sl:
            sl_broken = True
            for k in range(1, min(11, i + 1)):
                if c[i - k] > o[i - k]:
                    ob_bear = zone(h[i - k], l[i - k], i)
                    break

        if not fvg_bull["used"] and c[i] < fvg_bull["bot"]:
            fvg_bull["used"] = True
        if not fvg_bear["used"] and c[i] > fvg_bear["top"]:
            fvg_bear["used"] = True
        if i >= 2 and l[i] > h[i - 2] and (l[i] - h[i - 2]) >= atr[i] * FVG_MIN_ATR:
            fvg_bull = zone(l[i], h[i - 2], i)
        if i >= 2 and h[i] < l[i - 2] and (l[i - 2] - h[i]) >= atr[i] * FVG_MIN_ATR:
            fvg_bear = zone(l[i - 2], h[i], i)

        if i and sd[i] == -1 and sd[i - 1] == 1:
            flip_up, flip_up_used = i, False
        if i and sd[i] == 1 and sd[i - 1] == -1:
            flip_dn, flip_dn_used = i, False

        if i < 30:
            continue

        # ---------- Time gates ----------
        eod_bar = (not mcx) and dt.hour == 15 and dt.minute >= 15
        last_h, last_m = (22, 45) if mcx else (LAST_ENTRY_HOUR, LAST_ENTRY_MIN)
        base_time = dt.hour < last_h or (dt.hour == last_h and dt.minute <= last_m)

        # ---------- Entries ----------
        if pos is None and (MAX_TRADES_PER_SYM_DAY == 0 or daily_trades < MAX_TRADES_PER_SYM_DAY) and not eod_bar and base_time:
            a, b = i - 1, i - 2
            t = nifty[i]
            nifty_ce = mcx or np.isnan(t) or t == 1
            nifty_pe = mcx or np.isnan(t) or t == -1
            shield_ce = c[a] > ema20[a] > ema20[b] and rsi[a] >= S2_RSI_BULL and nifty_ce
            shield_pe = c[a] < ema20[a] < ema20[b] and rsi[a] <= S2_RSI_BEAR and nifty_pe
            htf_up = htf_d[i] == -1 and htf_c[i] > htf_e[i]
            htf_dn = htf_d[i] == 1 and htf_c[i] < htf_e[i]
            vwap_ok = not np.isnan(vwap[a])       # isChoppyMarket[1] is only true without VWAP at default settings

            has_vol_q = vol[b] > 0                # Pine: hasVolume = nz(volume[2]) > 0

            def score(x, up, htf_ok):
                adx_ok = adx[x] >= QUALITY_ADX_MIN and (dip[x] > dim[x] if up else dim[x] > dip[x])
                v_ok = (not has_vol_q) or vol[x] >= vsma[x] * QUALITY_VOL_MULT
                candle = (c[x] > o[x] if up else c[x] < o[x]) and body_ratio(x) >= QUALITY_BODY_RATIO
                atr_pct = atr[x] / c[x] * 100.0
                atr_ok = QUALITY_ATR_MIN_PCT <= atr_pct <= QUALITY_ATR_MAX_PCT
                return int(adx_ok) + int(v_ok) + int(candle) + int(htf_ok) + int(atr_ok)

            q_ce, q_pe = score(a, True, htf_up), score(a, False, htf_dn)
            pass_ce, pass_pe = q_ce >= MIN_QUALITY_SCORE, q_pe >= MIN_QUALITY_SCORE

            # --- Strategy 1 ---
            rng1 = max(h[a] - l[a], 0.05)
            body1 = abs(c[a] - o[a])
            green, red = c[a] > o[a], c[a] < o[a]
            strong = body1 >= atr[a] * S1_MIN_BODY_ATR
            rev_ce = sd[a] == -1 and sd[b] == 1 and green and strong
            rev_pe = sd[a] == 1 and sd[b] == -1 and red and strong
            half_ce = sd[a] == -1 and l[a] >= f5_mid[a] and (min(o[a], c[a]) - l[a]) <= rng1 * S1_WICK_TOL and green
            half_pe = sd[a] == 1 and h[a] <= f5_mid[a] and (h[a] - max(o[a], c[a])) <= rng1 * S1_WICK_TOL and red
            ret_ce = sd[a] == -1 and l[b] <= st[b] + atr[b] * S1_ST_TOUCH_ATR and c[a] > st[a] and green and strong
            ret_pe = sd[a] == 1 and h[b] >= st[b] - atr[b] * S1_ST_TOUCH_ATR and c[a] < st[a] and red and strong
            align_ce = c[a] > vwap[a] and ema9[a] > ema21[a] and c[a] > ema9[a]
            align_pe = c[a] < vwap[a] and ema9[a] < ema21[a] and c[a] < ema9[a]
            s1_ce = from_open >= 10 and align_ce and shield_ce and vwap_ok and pass_ce and (rev_ce or half_ce or ret_ce)
            s1_pe = from_open >= 10 and align_pe and shield_pe and vwap_ok and pass_pe and (rev_pe or half_pe or ret_pe)

            # --- Strategy 2 ---
            rng2 = h[b] - l[b]
            body2 = abs(c[b] - o[b])
            impulse = body2 >= atr[b] * C1_MIN_ATR and body2 >= rng2 * C1_BODY_RATIO
            core_ce = (impulse and c[b] > o[b] and l[a] <= ema9[a] + atr[a] * TOUCH_TOL and c[a] > ema9[a] and green
                       and l[a] >= l[b] and sd[a] == -1 and c[a] > vwap[a])
            core_pe = (impulse and c[b] < o[b] and h[a] >= ema9[a] - atr[a] * TOUCH_TOL and c[a] < ema9[a] and red
                       and h[a] <= h[b] and sd[a] == 1 and c[a] < vwap[a])
            ob_ce_live = alive(ob_bull, i) and l[i] <= ob_bull["top"] and c[i] > ob_bull["bot"] and c[i] > o[i]
            ob_pe_live = alive(ob_bear, i) and h[i] >= ob_bear["bot"] and c[i] < ob_bear["top"] and c[i] < o[i]
            smc_ce = ob_ce_live and sd[i] == -1 and c[i] > vwap[i]
            smc_pe = ob_pe_live and sd[i] == 1 and c[i] < vwap[i]

            age_up = None if flip_up is None else a - flip_up
            age_dn = None if flip_dn is None else a - flip_dn
            flip_ce = (not flip_up_used and age_up is not None and FLIP_MIN_BARS <= age_up <= FLIP_MAX_BARS and sd[a] == -1
                       and l[a] <= ema9[a] + atr[a] * FLIP_TOUCH_TOL and c[a] > ema9[a] and green and c[a] > vwap[a])
            flip_pe = (not flip_dn_used and age_dn is not None and FLIP_MIN_BARS <= age_dn <= FLIP_MAX_BARS and sd[a] == 1
                       and h[a] >= ema9[a] - atr[a] * FLIP_TOUCH_TOL and c[a] < ema9[a] and red and c[a] < vwap[a])

            common_ce = shield_ce and vwap_ok and pass_ce
            common_pe = shield_pe and vwap_ok and pass_pe
            base_ce, base_pe = (core_ce or smc_ce) and common_ce, (core_pe or smc_pe) and common_pe
            flp_ce, flp_pe = flip_ce and common_ce, flip_pe and common_pe
            s2_ce = from_open >= S2_START_MINS and (base_ce or flp_ce)
            s2_pe = from_open >= S2_START_MINS and (base_pe or flp_pe)

            # --- Strategy 3 (current candle) ---
            fvg_ce = alive(fvg_bull, i) and l[i] <= fvg_bull["top"] and c[i] > fvg_bull["bot"] and c[i] > o[i]
            fvg_pe = alive(fvg_bear, i) and h[i] >= fvg_bear["bot"] and c[i] < fvg_bear["top"] and c[i] < o[i]
            vol_conf = (not has_vol_q) or (vol[a] < vsma[a] * 1.1 and vol[i] >= vsma[i] * 1.15)
            near = abs(c[i] - vwap[i]) <= atr[i] * 1.5 or abs(c[i] - ema20[i]) <= atr[i] * 1.0
            sc_ce = int(vol_conf) + int(rsi[a] <= 52.0 and rsi[i] > rsi[a]) + int(near) + int(i - ssl_bar <= S3_SWEEP_BARS)
            sc_pe = int(vol_conf) + int(rsi[a] >= 48.0 and rsi[i] < rsi[a]) + int(near) + int(i - bsl_bar <= S3_SWEEP_BARS)
            q_now_ce, q_now_pe = score(i, True, htf_up), score(i, False, htf_dn)
            s3_ce = (from_open >= 5 and sd[i] == -1 and c[i] > vwap[i] and sc_ce >= S3_MIN_SCORE
                     and q_now_ce >= MIN_QUALITY_SCORE and (ob_ce_live or fvg_ce))
            s3_pe = (from_open >= 5 and sd[i] == 1 and c[i] < vwap[i] and sc_pe >= S3_MIN_SCORE
                     and q_now_pe >= MIN_QUALITY_SCORE and (ob_pe_live or fvg_pe))

            # --- Merge S2 > S1 > S3, then open ---
            def pick(side):
                up = side == 1
                if (s2_ce if up else s2_pe):
                    base, core = (base_ce, core_ce) if up else (base_pe, core_pe)
                    if not base:
                        return 2, "FLIP EMA9", q_ce if up else q_pe
                    return 2, "EMA9 RET" if core else "SMC OB", q_ce if up else q_pe
                if (s1_ce if up else s1_pe):
                    rev, half = (rev_ce, half_ce) if up else (rev_pe, half_pe)
                    return 1, "ST REV" if rev else "5M 50%" if half else "ST RETEST", q_ce if up else q_pe
                if (s3_ce if up else s3_pe):
                    ob_hit = ob_ce_live if up else ob_pe_live
                    score_n = sc_ce if up else sc_pe
                    return 3, f"SMC {'OB' if ob_hit else 'FVG'} {score_n}/4", q_now_ce if up else q_now_pe
                return None

            for side in (1, -1):
                if pos is not None:
                    break
                found = pick(side)
                if not found:
                    continue
                strat, tag, q = found
                smc = tag.startswith("SMC")
                if smc and forming[i]:        # SMC entries wait for candle close
                    continue
                ep = float(c[i] if smc else o[i])
                atr_ref = float(atr[i] if smc else atr[a])
                buf = atr_ref * (S2_SL_MULT if strat == 2 else S3_SL_MULT if strat == 3 else S1_SL_MULT)
                if tag.startswith("SMC FVG"):
                    anchor = fvg_bull["bot"] if side == 1 else fvg_bear["top"]
                elif tag.startswith("SMC OB"):
                    anchor = ob_bull["bot"] if side == 1 else ob_bear["top"]
                else:
                    anchor = min(l[a], l[b]) if side == 1 else max(h[a], h[b])
                sp = float(anchor) - side * buf
                if (side == 1 and sp >= ep) or (side == -1 and sp <= ep):
                    sp = ep - side * atr_ref * 0.75
                if side * (ep - sp) > atr_ref * MAX_STOP_ATR:
                    continue

                if tag.startswith("SMC OB"):
                    (ob_bull if side == 1 else ob_bear)["used"] = True
                if tag.startswith("SMC FVG"):
                    (fvg_bull if side == 1 else fvg_bear)["used"] = True
                if tag == "FLIP EMA9":
                    if side == 1:
                        flip_up_used = True
                    else:
                        flip_dn_used = True
                daily_trades += 1
                pos = {
                    "side": side, "strat": strat, "setup": tag, "quality": q, "entry": ep, "sl": sp,
                    "tp": ep * (1.0 + side * tgt_pct / 100.0), "peak": np.nan, "tp_done": False,
                    "trailing": False, "dt": dt, "date": dates[i], "iv": float(ivs[a]),
                    "bar": i, "at_open": not smc,
                }
                signals.append({k: pos[k] for k in ("side", "strat", "setup", "entry", "sl", "tp", "dt", "date")})

        # ---------- Exits (closed candles only) ----------
        if pos is None or forming[i] or not (i > pos["bar"] or pos["at_open"]):
            continue
        side, long = pos["side"], pos["side"] == 1
        tp_hit = (not pos["tp_done"]) and (h[i] >= pos["tp"] if long else l[i] <= pos["tp"])
        sl_hit = l[i] <= pos["sl"] if long else h[i] >= pos["sl"]
        tighter = max if long else min
        exit_px, reason = None, ""

        if tp_hit and not sl_hit:
            pos["tp_done"] = pos["trailing"] = True
            pos["peak"] = h[i] if long else l[i]
            pos["sl"] = tighter(pos["sl"], pos["entry"] + (pos["tp"] - pos["entry"]) * POST_TGT_LOCK_FRAC)
        elif sl_hit:
            exit_px = min(o[i], pos["sl"]) if long else max(o[i], pos["sl"])
            reason = "POST-TGT TRAIL EXIT" if pos["tp_done"] else "ATR TRAIL EXIT" if pos["trailing"] else "STOP LOSS"
        elif eod_bar:
            exit_px, reason = c[i], "EOD SQUARE-OFF"

        if exit_px is None:
            if pos["tp_done"]:
                ext = h[i] if long else l[i]
                pos["peak"] = ext if np.isnan(pos["peak"]) else tighter(pos["peak"], ext)
                pos["sl"] = tighter(pos["sl"], pos["peak"] - side * atr[i] * POST_TGT_MUL)
            else:
                gain = side * ((h[i] if long else l[i]) - pos["entry"]) / pos["entry"] * 100.0
                if gain >= TRAIL_ACT_PCT:
                    pos["trailing"] = True
                    lock = pos["entry"] * (1.0 + side * S2_BE_LOCK_PCT / 100.0) if pos["strat"] == 2 else pos["sl"]
                    trail = c[i] - side * atr[i] * ATR_TRAIL_MUL
                    new_sl = max(trail, lock) if long else min(trail, lock)
                    pos["sl"] = tighter(pos["sl"], new_sl)
            continue

        entry, exit_px = pos["entry"], float(exit_px)
        side_txt = "CE" if long else "PE"
        hold = max((dt - pos["dt"]).total_seconds() / 60.0, 5.0)
        leg = calc_atm_option_leg(entry, exit_px, hold, pos["iv"], side_txt, lot_size)
        hhmm = pos["dt"].strftime("%H%M")
        trades.append({
            "Trade_ID": f"S{pos['strat']}_{pos['date']}_{sym}_{hhmm}",
            "Strategy": f"Strategy_{pos['strat']}", "Date": str(pos["date"]), "Symbol": sym, "Tier": tier_name,
            "Setup": pos["setup"], "Side": side_txt,
            "Entry_Time": pos["dt"].strftime("%H:%M"), "Exit_Time": dt.strftime("%H:%M"),
            "Spot_Entry": round(entry, 2), "Spot_Exit": round(exit_px, 2),
            "Spot_PnL_%": round(side * (exit_px - entry) / entry * 100.0, 3), "Exit_Reason": reason,
            "Strike_ATM": leg["strike"], "Opt_Entry": leg["opt_entry"], "Opt_Exit": leg["opt_exit"],
            "Qty": leg["qty"], "Capital_Used": leg["buy_val"], "Gross_PnL_Rs": leg["gross_pnl"],
            "Total_Cost_Rs": leg["total_cost"], "Net_PnL_Rs": leg["net_pnl"], "Net_ROI_%": leg["net_pct"],
        })
        pos = None

    return trades, signals, pos


def build_block(sym: str, strat: int, df: pd.DataFrame, signals: list, pos) -> dict:
    block = idle_block(sym)
    if df is None or df.empty:
        return block
    ltp = round(float(df["close"].iloc[-1]), 2)
    block["ltp"] = ltp
    today = datetime.now(IST).date()
    if df["date"].iloc[-1] != today:
        return block
    if pos is not None and pos["strat"] == strat:
        side = "CE" if pos["side"] == 1 else "PE"
        item, status = pos, f"ACTIVE_{side}"
        block["live_pnl_pct"] = round(pos["side"] * (ltp - pos["entry"]) / pos["entry"] * 100.0, 2)
    else:
        mine = [s for s in signals if s["strat"] == strat and s["date"] == today]
        if not mine:
            return block
        item, status = mine[-1], "CLOSED_TODAY"
        side = "CE" if item["side"] == 1 else "PE"
    block.update({
        "status": status, "side": side, "setup": item["setup"], "entry_px": round(item["entry"], 2),
        "sl_px": round(item["sl"], 2), "tp_px": round(item["tp"], 2), "entry_time": item["dt"].strftime("%H:%M"),
    })
    return block


def idle_block(sym: str) -> dict:
    return {"symbol": sym, "tier": get_symbol_tier_info(sym)[0], "ltp": 0.0, "status": "IDLE", "side": "-",
            "setup": "-", "entry_px": None, "sl_px": None, "tp_px": None, "entry_time": "-", "live_pnl_pct": 0.0}


# ==========================================
# 6. CSV MERGE & WEB DASHBOARD JSON BUILDER
# ==========================================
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
    print(f"[{now_ist.strftime('%Y-%m-%d %H:%M:%S IST')}] Running Tri-Strategy (S1/S2/S3) Web Engine (Mode={RUN_MODE})...")

    if not DHAN_ACCESS_TOKEN or not DHAN_CLIENT_ID:
        print("[ERROR] Missing DHAN_CLIENT_ID or DHAN_ACCESS_TOKEN!")
        return

    inst_map = load_dhan_instrument_map(WATCHLIST)

    if RUN_MODE == "test":
        df_n = fetch_dhan_intraday_5m(inst_map["NIFTY"], days_back=5)
        send_telegram(f"Tri-Strategy (S1/S2/S3) Engine TEST OK | Mapped: {len(inst_map)}/221 | NIFTY Closed Bars: {len(df_n)}")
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

    def execute_scan_cycle(days_back: int, send_live_alerts: bool = False, overwrite_csv: bool = False):
        cycle_now = datetime.now(IST)
        keep_from = (cycle_now - timedelta(days=SEED_KEEP_DAYS if overwrite_csv else 5)).date()
        cycle_today = cycle_now.strftime("%Y-%m-%d")
        engine_state = load_engine_state(cycle_today)
        sent_set = set(engine_state.get("sent_keys", []))
        print(f"[{cycle_now.strftime('%H:%M:%S IST')}] Starting 221-symbol scan (days_back={days_back}, alerts={send_live_alerts})...")

        # Preflight check on NIFTY so an expired DHAN_ACCESS_TOKEN (401) is logged clearly instead of silently returning 0 trades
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
                    print("[ACTION REQUIRED] Your DHAN_ACCESS_TOKEN has likely expired (Dhan tokens expire every 24h). Generate a new token in DhanHQ Web -> My Profile -> DhanHQ Trading APIs and update GitHub Secret DHAN_ACCESS_TOKEN.")
                    send_telegram(f"DhanHQ API Error (HTTP {r_chk.status_code}) — renew DHAN_ACCESS_TOKEN in GitHub Secrets.")
                    return
            except Exception as chk_e:
                print(f"[FATAL DHAN CONNECTION ERROR] {chk_e}")
                return

            df_n = fetch_dhan_intraday_5m(inst_map["NIFTY"], days_back=days_back)
            print(f"[PREFLIGHT OK] Mapped {len(inst_map)}/221 symbols | NIFTY 5m bars fetched: {len(df_n)}")
            if not df_n.empty:
                nifty_reg = nifty_trend_frame(prepare_symbol_df(df_n))

        s1_trades_all, s2_trades_all, s3_trades_all = [], [], []
        s1_blocks_map, s2_blocks_map, s3_blocks_map = {}, {}, {}

        def _process_symbol(item):
            sym, info = item
            time.sleep(0.15)
            df_raw = fetch_dhan_intraday_5m(info, days_back=days_back)
            if df_raw.empty or len(df_raw) < 40:
                return sym, [], idle_block(sym), [], idle_block(sym), [], idle_block(sym)

            df_prep = prepare_symbol_df(df_raw)
            if not nifty_reg.empty:
                df_prep = pd.merge_asof(df_prep, nifty_reg, on="datetime", direction="backward")

            lot_sz = int(info.get("lotSize", 1))
            trades, signals, pos = simulate_master_strategy(sym, df_prep, lot_sz)
            trades = [t for t in trades if t["Date"] >= str(keep_from)]

            if send_live_alerts:
                for sg in signals:
                    if str(sg["date"]) != cycle_today:
                        continue
                    side = "CE" if sg["side"] == 1 else "PE"
                    hhmm = sg["dt"].strftime("%H:%M")
                    e_key = f"ENTRY_{cycle_today}_S{sg['strat']}_{sym}_{side}_{hhmm}"
                    with _STATE_LOCK:
                        is_new = e_key not in sent_set
                        sent_set.add(e_key)
                    if is_new:
                        send_telegram("\n".join([
                            f"{'GREEN' if side == 'CE' else 'RED'} <b>BUY {side} SIGNAL — {sym}</b> [S{sg['strat']}]",
                            f"<b>Setup:</b> {sg['setup']} | <b>Candle:</b> {hhmm} IST",
                            f"<b>Spot Entry:</b> INR {sg['entry']:.2f}",
                            f"<b>SL:</b> INR {sg['sl']:.2f} | <b>Target:</b> INR {sg['tp']:.2f}",
                            f"<b>Lot Size:</b> {lot_sz}",
                        ]))
                for tr in trades:
                    if tr["Date"] != cycle_today:
                        continue
                    x_key = f"EXIT_{tr['Trade_ID']}_{tr['Exit_Time']}"
                    with _STATE_LOCK:
                        is_new = x_key not in sent_set
                        sent_set.add(x_key)
                    if is_new:
                        x_icon = "WIN" if tr["Net_PnL_Rs"] > 0 else "LOSS"
                        send_telegram("\n".join([
                            f"{x_icon} <b>PAPER EXIT — {sym} {tr['Side']}</b> [{tr['Strategy']} • {tr['Setup']}]",
                            f"<b>Time:</b> {tr['Entry_Time']} -> {tr['Exit_Time']} ({tr['Exit_Reason']})",
                            f"<b>ATM {tr['Strike_ATM']}:</b> INR {tr['Opt_Entry']} -> INR {tr['Opt_Exit']} (Qty: {tr['Qty']})",
                            f"<b>Net P&L:</b> INR {tr['Net_PnL_Rs']:+,.2f} ({tr['Net_ROI_%']:+.1f}%)",
                        ]))

            out = [sym]
            for k in (1, 2, 3):
                out += [[t for t in trades if t["Strategy"] == f"Strategy_{k}"], build_block(sym, k, df_prep, signals, pos)]
            return tuple(out)

        with ThreadPoolExecutor(max_workers=5) as pool:
            futures = [pool.submit(_process_symbol, kv) for kv in inst_map.items()]
            done = 0
            for fut in as_completed(futures):
                done += 1
                sym, t1, b1, t2, b2, t3, b3 = fut.result()
                s1_trades_all.extend(t1)
                s2_trades_all.extend(t2)
                s3_trades_all.extend(t3)
                s1_blocks_map[sym] = b1
                s2_blocks_map[sym] = b2
                s3_blocks_map[sym] = b3
                if done % 40 == 0 or done == len(inst_map):
                    print(f"[PROGRESS] Processed {done}/{len(inst_map)} symbols...")

        engine_state["sent_keys"] = sorted(list(sent_set))
        save_engine_state(engine_state)

        s1_blocks_ordered = [s1_blocks_map.get(s, {"symbol": s, "tier": get_symbol_tier_info(s)[0], "ltp": 0.0, "status": "IDLE", "side": "-", "setup": "-", "entry_px": None, "sl_px": None, "tp_px": None, "entry_time": "-", "live_pnl_pct": 0.0}) for s in WATCHLIST]
        s2_blocks_ordered = [s2_blocks_map.get(s, {"symbol": s, "tier": get_symbol_tier_info(s)[0], "ltp": 0.0, "status": "IDLE", "side": "-", "setup": "-", "entry_px": None, "sl_px": None, "tp_px": None, "entry_time": "-", "live_pnl_pct": 0.0}) for s in WATCHLIST]
        s3_blocks_ordered = [s3_blocks_map.get(s, {"symbol": s, "tier": get_symbol_tier_info(s)[0], "ltp": 0.0, "status": "IDLE", "side": "-", "setup": "-", "entry_px": None, "sl_px": None, "tp_px": None, "entry_time": "-", "live_pnl_pct": 0.0}) for s in WATCHLIST]

        df_s1_full = merge_and_save_csv(s1_trades_all, CSV_S1_FILE, overwrite_mode=overwrite_csv)
        df_s2_full = merge_and_save_csv(s2_trades_all, CSV_S2_FILE, overwrite_mode=overwrite_csv)
        df_s3_full = merge_and_save_csv(s3_trades_all, CSV_S3_FILE, overwrite_mode=overwrite_csv)

        web_payload = {
            "updated_ist": cycle_now.strftime("%Y-%m-%d %H:%M:%S IST"),
            "date": cycle_today,
            "total_symbols": len(WATCHLIST),
            "strategy1": {
                "name": "Strategy 1 — ST Reversal / 5m 50% / ST Retest (chart label S1)",
                "blocks": s1_blocks_ordered,
                "paper": build_strategy_summary(df_s1_full),
                "csv_url": "strategy1_unlimited_trades.csv",
            },
            "strategy2": {
                "name": "Strategy 2 — 9 EMA Retest / Flip / SMC OB, Shielded (chart label S2)",
                "blocks": s2_blocks_ordered,
                "paper": build_strategy_summary(df_s2_full),
                "csv_url": "strategy2_unlimited_trades.csv",
            },
            "strategy3": {
                "name": "Strategy 3 — SMC FVG / Order Block Retracement (chart label S3)",
                "blocks": s3_blocks_ordered,
                "paper": build_strategy_summary(df_s3_full),
                "csv_url": "strategy3_unlimited_trades.csv",
            },
        }
        WEB_DATA_JSON.write_text(json.dumps(web_payload, indent=2), encoding="utf-8")
        print(f"[DONE] Saved {WEB_DATA_JSON} | S1: {len(df_s1_full)} | S2: {len(df_s2_full)} | S3: {len(df_s3_full)}")

    if RUN_MODE == "seed60d":
        execute_scan_cycle(days_back=SEED_DAYS_BACK, send_live_alerts=False, overwrite_csv=True)
        git_push_updates("chore: seed clean 60-day S1/S2/S3 history & CSVs [skip ci]")
        return

    if RUN_MODE == "live":
        execute_scan_cycle(days_back=LIVE_DAYS_BACK, send_live_alerts=True, overwrite_csv=False)
        git_push_updates("chore: single live S1/S2/S3 scan update [skip ci]")
        return

    print("[LIVE_DAY] Starting continuous market-hours loop until 15:20 IST...")
    while True:
        cur_ist = datetime.now(IST)
        mins_now = cur_ist.hour * 60 + cur_ist.minute
        if mins_now > (15 * 60 + 20):
            print(f"[{cur_ist.strftime('%H:%M:%S IST')}] Market closed (>15:20 IST). Final sync & exit.")
            execute_scan_cycle(days_back=LIVE_DAYS_BACK, send_live_alerts=True, overwrite_csv=False)
            git_push_updates("chore: final EOD tri-strategy update [skip ci]")
            break

        if mins_now >= (9 * 60 + 15):
            execute_scan_cycle(days_back=LIVE_DAYS_BACK, send_live_alerts=True, overwrite_csv=False)
            git_push_updates(f"chore: live 5m scan {cur_ist.strftime('%H:%M IST')} [skip ci]")
        else:
            print(f"[{cur_ist.strftime('%H:%M:%S IST')}] Waiting for market open (09:15 IST)...")

        now_sec = datetime.now(IST)
        sec_to_next_5m = 300 - ((now_sec.minute % 5) * 60 + now_sec.second) + 10
        time.sleep(max(5, sec_to_next_5m))


if __name__ == "__main__":
    main()
