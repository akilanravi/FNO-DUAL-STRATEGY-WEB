import asyncio
import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

import scanner_engine as eng

try:
    from dhanhq import DhanContext, MarketFeed
except Exception:
    DhanContext = None
    MarketFeed = None

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
DOCS_DATA = DOCS_DIR / "data.json"

# ==========================================
# EXACT MASTER SCRIPT v2.1 CONFIG (NO DIVERSION)
# ==========================================
MASTER_CFG = {
    "useStrat1": True,
    "useStrat2": True,
    "useStrat3": True,
    "entryMode": "Both (Retest OR SMC OB)",
    "maxDailyTrd": 6,
    "lastEntryHr": 15,
    "lastEntryMn": 0,
    "noEntryMins": 0,
    "useMidBlock": False,
    "s1AllowRev": True,
    "s1Allow5m50": True,
    "s1AllowStRet": True,
    "s1WickTolFrac": 0.05,
    "s1StTouchAtr": 0.25,
    "s1MinBodyAtr": 0.50,
    "s1UseEma21": True,
    "s1UseVwap": True,
    "s1RespectS2Shield": True,
    "s2StartMins": 25,
    "s2UseRsi": True,
    "s2RsiLen": 14,
    "s2RsiBull": 55.0,
    "s2RsiBear": 45.0,
    "s2UseNifty": True,
    "s2SlMult": 1.0,
    "s2BeLockPct": 0.05,
    "s3UseFVG": True,
    "s3UseOB": True,
    "s3OwnOB": False,
    "s3MinScore": 1,
    "s3SweepBars": 8,
    "s3UseRsiDiv": False,
    "s3DivLookback": 12,
    "s3UseVwapBand": False,
    "s3VwapBandMult": 1.5,
    "s3ReqADX": False,
    "s3UseChop": False,
    "s3UseCPR": False,
    "s3SlMult": 0.5,
    "stPeriod": 10,
    "stFactor": 2.0,
    "ema9Len": 9,
    "ema21Len": 21,
    "emaLen": 20,
    "c1MinAtr": 0.6,
    "c1BodyRatio": 0.45,
    "touchTol": 0.20,
    "useFlipEma9": True,
    "flipMinBars": 1,
    "flipMaxBars": 8,
    "flipTouchTol": 0.20,
    "flipUseChop": False,
    "useQualityScore": True,
    "minQualityScore": 3,
    "qualityAdxMin": 16.0,
    "qualityVolMult": 1.05,
    "qualityBodyRatio": 0.40,
    "qualityAtrMinPct": 0.05,
    "qualityAtrMaxPct": 1.50,
    "swingLen": 5,
    "fvgMinAtr": 0.30,
    "pdLookback": 100,
    "boxExtend": 35,
    "smcUsePD": False,
    "atrSlMult": 0.5,
    "useMaxStopAtr": True,
    "maxStopAtr": 2.5,
    "trailActPct": 0.25,
    "atrTrailMul": 1.2,
    "trailAfterTgt": True,
    "postTgtLockFrac": 0.5,
    "postTgtMul": 1.0,
    "showBox5": False,
    "b5OnlyGreen": False,
}

BOX5_SYMS = [
    "SYRMA", "ATGL", "TORNTPOWER", "NAVINFLUOR", "PERSISTENT", "DEEPAKNTR", "ABFRL", "LALPATHLAB", "SYNGENE", "IPCALAB",
    "OBEROIRLTY", "PEL", "PVRINOX", "RAMCOCEM", "SAIL", "TATACHEM", "TATACOMM", "TVSMOTOR", "UBL", "VEDL",
    "VOLTAS", "ZEEL", "AARTIIND", "ABBOTINDIA", "ACC", "ALKYLAMINE", "AMARAJABAT", "APOLLOTYRE", "ATUL", "BALKRISIND",
    "BALRAMCHIN", "BATAINDIA", "BERGEPAINT", "BHARATFORG", "BIOCON", "BOSCHLTD", "BRITANNIA", "CANFINHOME",
]

app = FastAPI(title="Master v2.1 Exact Dhan Mirror")

LOOP: Optional[asyncio.AbstractEventLoop] = None
SUBSCRIBERS: List[asyncio.Queue] = []
LOCK = threading.Lock()
STOP_FEED = threading.Event()
FEED_THREAD: Optional[threading.Thread] = None
SCAN_THREAD: Optional[threading.Thread] = None

LIVE_STATE: Dict[str, Any] = {
    "connected": False,
    "last_error": "",
    "last_tick_ist": "",
    "ltp_by_sec_id": {},
    "sec_to_sym": {},
    "signals": {"S1": [], "S2": [], "S3": []},
    "box5": [],
    "payload": None,
}


class TokenUpload(BaseModel):
    client_id: str
    access_token: str
    run_scan_now: bool = True
    days_back: int = 5
    show_box5: bool = False


def _broadcast(event: Dict[str, Any]) -> None:
    if LOOP is None or LOOP.is_closed():
        return
    msg = f"data: {json.dumps(event)}\n\n"

    def _push() -> None:
        for q in list(SUBSCRIBERS):
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:
                pass

    LOOP.call_soon_threadsafe(_push)


def _eval_master_exact(sym: str, df_prep: pd.DataFrame, lot_size: int) -> tuple:
    """Exact Master Strategy v2.1 (S2 > S1 > S3) without Box 5/5."""
    cfg = MASTER_CFG
    _, tgt_pct = eng.get_symbol_tier_info(sym)
    n = len(df_prep)
    idle = {
        "symbol": sym, "tier": eng.get_symbol_tier_info(sym)[0], "ltp": 0.0,
        "status": "IDLE", "side": "-", "setup": "-", "strategy": "-",
        "entry_px": None, "sl_px": None, "tp_px": None, "entry_time": "-", "q_score": 0,
    }
    if n < 30:
        return [], idle

    highs = df_prep["high"].to_numpy()
    lows = df_prep["low"].to_numpy()
    opens = df_prep["open"].to_numpy()
    closes = df_prep["close"].to_numpy()
    vols = df_prep["volume"].to_numpy()
    atrs = df_prep["atr"].to_numpy()
    st_v = df_prep["st_val"].to_numpy()
    st_d = df_prep["st_dir"].to_numpy()
    adxs = df_prep["adx"].to_numpy()
    rsis = df_prep["rsi"].to_numpy()
    ema9 = df_prep["ema9"].to_numpy()
    ema21 = df_prep["close"].ewm(span=cfg["ema21Len"], adjust=False).mean().to_numpy()
    ema20 = df_prep["ema20"].to_numpy()
    vwaps = df_prep["vwap"].to_numpy()
    vsma = df_prep["vol_sma"].to_numpy()
    cpr_t = df_prep["cpr_top"].to_numpy()
    cpr_b = df_prep["cpr_bot"].to_numpy()
    pd_eq = df_prep["pd_eq"].to_numpy()
    htf_d = df_prep["conf_st_dir"].to_numpy()
    htf_e = df_prep["conf_ema"].to_numpy()
    htf_c = df_prep["conf_close"].to_numpy()
    n_bull = df_prep["nifty_bull"].fillna(True).to_numpy()
    n_bear = df_prep["nifty_bear"].fillna(True).to_numpy()
    ivs = df_prep["iv"].to_numpy()
    dts = df_prep["datetime"].tolist()
    dates = df_prep["date"].tolist()
    has_vol = bool(df_prep["has_vol"].iloc[0])

    # VWAP session StdDev (Section 7)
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
    last_ssl_bar = last_bsl_bar = -999
    bull_ob = (np.nan, np.nan, -1, -1, True)
    bear_ob = (np.nan, np.nan, -1, -1, True)
    bull_fvg = (np.nan, np.nan, -1, -1, True)
    bear_fvg = (np.nan, np.nan, -1, -1, True)
    flip_up = (-999, False)
    flip_dn = (-999, False)

    trade_state = 0
    active_strat = 0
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
    trades = []
    last_sig = None

    sw = cfg["swingLen"]
    for i in range(25, n):
        dt, d = dts[i], dates[i]
        if cur_day != d:
            cur_day = d
            trade_state = 0
            daily_trades = 0
            f5m_h = f5m_l = np.nan
            last_sig = None

        mins_open = (dt.hour * 60 + dt.minute) - (9 * 60 + 15)
        if 0 <= mins_open < 5:
            f5m_h = highs[i] if math.isnan(f5m_h) else max(f5m_h, highs[i])
            f5m_l = lows[i] if math.isnan(f5m_l) else min(f5m_l, lows[i])
        f5m_mid = (f5m_h + f5m_l) * 0.5 if (not math.isnan(f5m_h) and not math.isnan(f5m_l)) else np.nan

        piv = i - sw
        if piv >= sw:
            if highs[piv] == np.max(highs[piv - sw : piv + sw + 1]):
                last_sh, sh_brk = highs[piv], False
            if lows[piv] == np.min(lows[piv - sw : piv + sw + 1]):
                last_sl, sl_brk = lows[piv], False

        if not math.isnan(last_sl) and not sl_brk and lows[i] < last_sl and closes[i] > last_sl:
            last_ssl_bar = i
        if not math.isnan(last_sh) and not sh_brk and highs[i] > last_sh and closes[i] < last_sh:
            last_bsl_bar = i

        if not bull_ob[4] and not math.isnan(bull_ob[1]) and closes[i] < bull_ob[1]:
            bull_ob = (bull_ob[0], bull_ob[1], bull_ob[2], bull_ob[3], True)
        if not bear_ob[4] and not math.isnan(bear_ob[0]) and closes[i] > bear_ob[0]:
            bear_ob = (bear_ob[0], bear_ob[1], bear_ob[2], bear_ob[3], True)

        if not math.isnan(last_sh) and not sh_brk and closes[i] > last_sh and closes[i - 1] <= last_sh:
            sh_brk = True
            for k in range(1, 11):
                if i - k >= 0 and closes[i - k] < opens[i - k]:
                    bull_ob = (highs[i - k], lows[i - k], i, i + cfg["boxExtend"], False)
                    break
        if not math.isnan(last_sl) and not sl_brk and closes[i] < last_sl and closes[i - 1] >= last_sl:
            sl_brk = True
            for k in range(1, 11):
                if i - k >= 0 and closes[i - k] > opens[i - k]:
                    bear_ob = (highs[i - k], lows[i - k], i, i + cfg["boxExtend"], False)
                    break

        if not bull_fvg[4] and not math.isnan(bull_fvg[1]) and closes[i] < bull_fvg[1]:
            bull_fvg = (bull_fvg[0], bull_fvg[1], bull_fvg[2], bull_fvg[3], True)
        if not bear_fvg[4] and not math.isnan(bear_fvg[0]) and closes[i] > bear_fvg[0]:
            bear_fvg = (bear_fvg[0], bear_fvg[1], bear_fvg[2], bear_fvg[3], True)

        if not math.isnan(atrs[i]):
            if lows[i] > highs[i - 2] and (lows[i] - highs[i - 2]) >= atrs[i] * cfg["fvgMinAtr"]:
                bull_fvg = (lows[i], highs[i - 2], i, i + cfg["boxExtend"], False)
            if highs[i] < lows[i - 2] and (lows[i - 2] - highs[i]) >= atrs[i] * cfg["fvgMinAtr"]:
                bear_fvg = (lows[i - 2], highs[i], i, i + cfg["boxExtend"], False)

        if st_d[i] == -1 and st_d[i - 1] == 1:
            flip_up = (i, False)
        if st_d[i] == 1 and st_d[i - 1] == -1:
            flip_dn = (i, False)

        time_base = (dt.hour < cfg["lastEntryHr"]) or (dt.hour == cfg["lastEntryHr"] and dt.minute <= cfg["lastEntryMn"])
        is_eod = dt.hour > 15 or (dt.hour == 15 and dt.minute >= 15)
        can_more = cfg["maxDailyTrd"] == 0 or daily_trades < cfg["maxDailyTrd"]

        if trade_state == 0 and time_base and can_more and not is_eod and not math.isnan(atrs[i - 1]):
            q_rng = max(highs[i - 1] - lows[i - 1], 1e-6)
            q_atr_pct = (atrs[i - 1] / closes[i - 1] * 100.0) if closes[i - 1] else 0.0
            q_ce = (
                int(adxs[i - 1] >= cfg["qualityAdxMin"] and df_prep["di_plus"].iloc[i - 1] > df_prep["di_minus"].iloc[i - 1])
                + int(not has_vol or math.isnan(vsma[i - 1]) or vols[i - 1] >= vsma[i - 1] * cfg["qualityVolMult"])
                + int(closes[i - 1] > opens[i - 1] and abs(closes[i - 1] - opens[i - 1]) / q_rng >= cfg["qualityBodyRatio"])
                + int(not math.isnan(htf_d[i]) and htf_d[i] == -1 and htf_c[i] > htf_e[i])
                + int(cfg["qualityAtrMinPct"] <= q_atr_pct <= cfg["qualityAtrMaxPct"])
            )
            q_pe = (
                int(adxs[i - 1] >= cfg["qualityAdxMin"] and df_prep["di_minus"].iloc[i - 1] > df_prep["di_plus"].iloc[i - 1])
                + int(not has_vol or math.isnan(vsma[i - 1]) or vols[i - 1] >= vsma[i - 1] * cfg["qualityVolMult"])
                + int(closes[i - 1] < opens[i - 1] and abs(closes[i - 1] - opens[i - 1]) / q_rng >= cfg["qualityBodyRatio"])
                + int(not math.isnan(htf_d[i]) and htf_d[i] == 1 and htf_c[i] < htf_e[i])
                + int(cfg["qualityAtrMinPct"] <= q_atr_pct <= cfg["qualityAtrMaxPct"])
            )
            q_ok_ce = (not cfg["useQualityScore"]) or (q_ce >= cfg["minQualityScore"])
            q_ok_pe = (not cfg["useQualityScore"]) or (q_pe >= cfg["minQualityScore"])

            shd_ce = (closes[i - 1] > ema20[i - 1] and ema20[i - 1] > ema20[i - 2]) and (not cfg["s2UseRsi"] or rsis[i - 1] >= cfg["s2RsiBull"]) and (not cfg["s2UseNifty"] or bool(n_bull[i]))
            shd_pe = (closes[i - 1] < ema20[i - 1] and ema20[i - 1] < ema20[i - 2]) and (not cfg["s2UseRsi"] or rsis[i - 1] <= cfg["s2RsiBear"]) and (not cfg["s2UseNifty"] or bool(n_bear[i]))

            # S1 exact rules
            c1_rng = max(highs[i - 1] - lows[i - 1], 1e-6)
            c1_bdy = abs(closes[i - 1] - opens[i - 1])
            s1_vwap_ce = (not cfg["s1UseVwap"] or closes[i - 1] > vwaps[i - 1]) and (not cfg["s1UseEma21"] or (ema9[i - 1] > ema21[i - 1] and closes[i - 1] > ema9[i - 1]))
            s1_vwap_pe = (not cfg["s1UseVwap"] or closes[i - 1] < vwaps[i - 1]) and (not cfg["s1UseEma21"] or (ema9[i - 1] < ema21[i - 1] and closes[i - 1] < ema9[i - 1]))
            s1_shd_ce = (not (cfg["useStrat2"] and cfg["s1RespectS2Shield"])) or shd_ce
            s1_shd_pe = (not (cfg["useStrat2"] and cfg["s1RespectS2Shield"])) or shd_pe
            s1_rev_ce = cfg["s1AllowRev"] and st_d[i - 1] == -1 and st_d[i - 2] == 1 and closes[i - 1] > opens[i - 1] and c1_bdy >= atrs[i - 1] * cfg["s1MinBodyAtr"]
            s1_rev_pe = cfg["s1AllowRev"] and st_d[i - 1] == 1 and st_d[i - 2] == -1 and closes[i - 1] < opens[i - 1] and c1_bdy >= atrs[i - 1] * cfg["s1MinBodyAtr"]
            s1_5m_ce = cfg["s1Allow5m50"] and st_d[i - 1] == -1 and not math.isnan(f5m_mid) and lows[i - 1] >= f5m_mid and (min(opens[i - 1], closes[i - 1]) - lows[i - 1]) <= c1_rng * cfg["s1WickTolFrac"] and closes[i - 1] > opens[i - 1]
            s1_5m_pe = cfg["s1Allow5m50"] and st_d[i - 1] == 1 and not math.isnan(f5m_mid) and highs[i - 1] <= f5m_mid and (highs[i - 1] - max(opens[i - 1], closes[i - 1])) <= c1_rng * cfg["s1WickTolFrac"] and closes[i - 1] < opens[i - 1]
            s1_st_ce = cfg["s1AllowStRet"] and st_d[i - 1] == -1 and lows[i - 2] <= st_v[i - 2] + atrs[i - 2] * cfg["s1StTouchAtr"] and closes[i - 1] > st_v[i - 1] and closes[i - 1] > opens[i - 1] and c1_bdy >= atrs[i - 1] * cfg["s1MinBodyAtr"]
            s1_st_pe = cfg["s1AllowStRet"] and st_d[i - 1] == 1 and highs[i - 2] >= st_v[i - 2] - atrs[i - 2] * cfg["s1StTouchAtr"] and closes[i - 1] < st_v[i - 1] and closes[i - 1] < opens[i - 1] and c1_bdy >= atrs[i - 1] * cfg["s1MinBodyAtr"]
            s1_ce = cfg["useStrat1"] and mins_open >= max(10, cfg["noEntryMins"]) and s1_vwap_ce and s1_shd_ce and q_ok_ce and (s1_rev_ce or s1_5m_ce or s1_st_ce)
            s1_pe = cfg["useStrat1"] and mins_open >= max(10, cfg["noEntryMins"]) and s1_vwap_pe and s1_shd_pe and q_ok_pe and (s1_rev_pe or s1_5m_pe or s1_st_pe)

            # S2 exact rules
            c1_imp_ce = closes[i - 2] > opens[i - 2] and abs(closes[i - 2] - opens[i - 2]) >= atrs[i - 2] * cfg["c1MinAtr"] and abs(closes[i - 2] - opens[i - 2]) >= (highs[i - 2] - lows[i - 2]) * cfg["c1BodyRatio"]
            c1_imp_pe = closes[i - 2] < opens[i - 2] and abs(closes[i - 2] - opens[i - 2]) >= atrs[i - 2] * cfg["c1MinAtr"] and abs(closes[i - 2] - opens[i - 2]) >= (highs[i - 2] - lows[i - 2]) * cfg["c1BodyRatio"]
            ret_ce = c1_imp_ce and lows[i - 1] <= ema9[i - 1] + atrs[i - 1] * cfg["touchTol"] and closes[i - 1] > ema9[i - 1] and closes[i - 1] > opens[i - 1] and lows[i - 1] >= lows[i - 2] and st_d[i - 1] == -1 and closes[i - 1] > vwaps[i - 1]
            ret_pe = c1_imp_pe and highs[i - 1] >= ema9[i - 1] - atrs[i - 1] * cfg["touchTol"] and closes[i - 1] < ema9[i - 1] and closes[i - 1] < opens[i - 1] and highs[i - 1] <= highs[i - 2] and st_d[i - 1] == 1 and closes[i - 1] < vwaps[i - 1]
            age_u, age_d = (i - 1) - flip_up[0], (i - 1) - flip_dn[0]
            flp_ce = cfg["useFlipEma9"] and not flip_up[1] and cfg["flipMinBars"] <= age_u <= cfg["flipMaxBars"] and st_d[i - 1] == -1 and lows[i - 1] <= ema9[i - 1] + atrs[i - 1] * cfg["flipTouchTol"] and closes[i - 1] > ema9[i - 1] and closes[i - 1] > opens[i - 1] and closes[i - 1] > vwaps[i - 1]
            flp_pe = cfg["useFlipEma9"] and not flip_dn[1] and cfg["flipMinBars"] <= age_d <= cfg["flipMaxBars"] and st_d[i - 1] == 1 and highs[i - 1] >= ema9[i - 1] - atrs[i - 1] * cfg["flipTouchTol"] and closes[i - 1] < ema9[i - 1] and closes[i - 1] < opens[i - 1] and closes[i - 1] < vwaps[i - 1]
            s2_ce = cfg["useStrat2"] and mins_open >= max(cfg["s2StartMins"], cfg["noEntryMins"]) and shd_ce and q_ok_ce and (ret_ce or flp_ce)
            s2_pe = cfg["useStrat2"] and mins_open >= max(cfg["s2StartMins"], cfg["noEntryMins"]) and shd_pe and q_ok_pe and (ret_pe or flp_pe)

            # S3 exact rules
            v_ob_ce = not bull_ob[4] and not math.isnan(bull_ob[0]) and bull_ob[2] < i <= bull_ob[3]
            v_ob_pe = not bear_ob[4] and not math.isnan(bear_ob[1]) and bear_ob[2] < i <= bear_ob[3]
            v_fvg_ce = not bull_fvg[4] and not math.isnan(bull_fvg[0]) and bull_fvg[2] < i <= bull_fvg[3]
            v_fvg_pe = not bear_fvg[4] and not math.isnan(bear_fvg[1]) and bear_fvg[2] < i <= bear_fvg[3]
            fvg_ce = cfg["s3UseFVG"] and v_fvg_ce and lows[i] <= bull_fvg[0] and closes[i] > bull_fvg[1] and closes[i] > opens[i]
            fvg_pe = cfg["s3UseFVG"] and v_fvg_pe and highs[i] >= bear_fvg[1] and closes[i] < bear_fvg[0] and closes[i] < opens[i]
            ob_ce = cfg["s3UseOB"] and v_ob_ce and lows[i] <= bull_ob[0] and closes[i] > bull_ob[1] and closes[i] > opens[i]
            ob_pe = cfg["s3UseOB"] and v_ob_pe and highs[i] >= bear_ob[1] and closes[i] < bear_ob[0] and closes[i] < opens[i]
            sc_ce = int(not has_vol or (vols[i - 1] < vsma[i - 1] * 1.1 and vols[i] >= vsma[i] * 1.15)) + int(rsis[i - 1] <= 52.0 and rsis[i] > rsis[i - 1]) + int(abs(closes[i] - vwaps[i]) <= atrs[i] * 1.5 or abs(closes[i] - ema20[i]) <= atrs[i] * 1.0) + int((i - last_ssl_bar) <= cfg["s3SweepBars"])
            sc_pe = int(not has_vol or (vols[i - 1] < vsma[i - 1] * 1.1 and vols[i] >= vsma[i] * 1.15)) + int(rsis[i - 1] >= 48.0 and rsis[i] < rsis[i - 1]) + int(abs(closes[i] - vwaps[i]) <= atrs[i] * 1.5 or abs(closes[i] - ema20[i]) <= atrs[i] * 1.0) + int((i - last_bsl_bar) <= cfg["s3SweepBars"])
            vw_ok_ce = not cfg["s3UseVwapBand"] or (closes[i] > vwaps[i] and closes[i] <= vwaps[i] + vwap_std[i] * cfg["s3VwapBandMult"])
            vw_ok_pe = not cfg["s3UseVwapBand"] or (closes[i] < vwaps[i] and closes[i] >= vwaps[i] - vwap_std[i] * cfg["s3VwapBandMult"])
            s3_ce = cfg["useStrat3"] and mins_open >= max(5, cfg["noEntryMins"]) and st_d[i] == -1 and closes[i] > vwaps[i] and vw_ok_ce and sc_ce >= cfg["s3MinScore"] and (ob_ce or fvg_ce)
            s3_pe = cfg["useStrat3"] and mins_open >= max(5, cfg["noEntryMins"]) and st_d[i] == 1 and closes[i] < vwaps[i] and vw_ok_pe and sc_pe >= cfg["s3MinScore"] and (ob_pe or fvg_pe)

            # Priority: S2 > S1 > S3 (exact Section 10)
            pick_ce = 2 if s2_ce else (1 if s1_ce else (3 if s3_ce else 0))
            pick_pe = 2 if s2_pe else (1 if s1_pe else (3 if s3_pe else 0))

            if pick_ce > 0:
                tag = ("FLIP EMA9" if flp_ce else "EMA9 RET") if pick_ce == 2 else ("ST REV" if s1_rev_ce else ("5M 50%" if s1_5m_ce else "ST RETEST")) if pick_ce == 1 else (f"SMC OB {sc_ce}/4" if ob_ce else f"SMC FVG {sc_ce}/4")
                is_smc = tag.startswith("SMC OB") or tag.startswith("SMC FVG")
                ep = float(closes[i] if is_smc else opens[i])
                buf = float(atrs[i] if is_smc else atrs[i - 1]) * (cfg["s2SlMult"] if pick_ce == 2 else (cfg["s3SlMult"] if pick_ce == 3 else cfg["atrSlMult"]))
                sp = (float(bull_fvg[1]) - buf) if tag.startswith("SMC FVG") else ((float(bull_ob[1]) - buf) if tag.startswith("SMC OB") else (min(float(lows[i - 1]), float(lows[i - 2])) - buf))
                if sp >= ep:
                    sp = ep - float(atrs[i - 1]) * 0.75
                if not cfg["useMaxStopAtr"] or (ep - sp) <= float(atrs[i - 1]) * cfg["maxStopAtr"]:
                    trade_state, active_strat = 1, pick_ce
                    entry_px, sl_px, tp_px = ep, sp, ep * (1.0 + tgt_pct / 100.0)
                    tp_reached = is_trailing = False
                    peak_px, entry_dt, entry_iv = ep, dt, float(ivs[i - 1])
                    entry_setup, entry_q, entry_bar, entry_at_open = tag, q_ce, i, not is_smc
                    daily_trades += 1
                    if tag == "FLIP EMA9":
                        flip_up = (flip_up[0], True)
                    last_sig = {"side": "CE", "setup": tag, "strategy": f"S{pick_ce}", "entry_px": round(ep, 2), "sl_px": round(sp, 2), "tp_px": round(tp_px, 2), "entry_time": dt.strftime("%H:%M"), "q_score": q_ce}
            elif pick_pe > 0:
                tag = ("FLIP EMA9" if flp_pe else "EMA9 RET") if pick_pe == 2 else ("ST REV" if s1_rev_pe else ("5M 50%" if s1_5m_pe else "ST RETEST")) if pick_pe == 1 else (f"SMC OB {sc_pe}/4" if ob_pe else f"SMC FVG {sc_pe}/4")
                is_smc = tag.startswith("SMC OB") or tag.startswith("SMC FVG")
                ep = float(closes[i] if is_smc else opens[i])
                buf = float(atrs[i] if is_smc else atrs[i - 1]) * (cfg["s2SlMult"] if pick_pe == 2 else (cfg["s3SlMult"] if pick_pe == 3 else cfg["atrSlMult"]))
                sp = (float(bear_fvg[0]) + buf) if tag.startswith("SMC FVG") else ((float(bear_ob[0]) + buf) if tag.startswith("SMC OB") else (max(float(highs[i - 1]), float(highs[i - 2])) + buf))
                if sp <= ep:
                    sp = ep + float(atrs[i - 1]) * 0.75
                if not cfg["useMaxStopAtr"] or (sp - ep) <= float(atrs[i - 1]) * cfg["maxStopAtr"]:
                    trade_state, active_strat = -1, pick_pe
                    entry_px, sl_px, tp_px = ep, sp, ep * (1.0 - tgt_pct / 100.0)
                    tp_reached = is_trailing = False
                    peak_px, entry_dt, entry_iv = ep, dt, float(ivs[i - 1])
                    entry_setup, entry_q, entry_bar, entry_at_open = tag, q_pe, i, not is_smc
                    daily_trades += 1
                    if tag == "FLIP EMA9":
                        flip_dn = (flip_dn[0], True)
                    last_sig = {"side": "PE", "setup": tag, "strategy": f"S{pick_pe}", "entry_px": round(ep, 2), "sl_px": round(sp, 2), "tp_px": round(tp_px, 2), "entry_time": dt.strftime("%H:%M"), "q_score": q_pe}

        # Exit & trailing (same-bar conservative SL-first)
        if trade_state == 1 and (i > entry_bar or entry_at_open):
            tp_hit = not tp_reached and highs[i] >= tp_px
            sl_hit = lows[i] <= sl_px
            ex_px = np.nan
            ex_r = ""
            if tp_hit and not sl_hit:
                tp_reached = is_trailing = True
                peak_px = float(highs[i])
                sl_px = max(sl_px, entry_px + (tp_px - entry_px) * cfg["postTgtLockFrac"])
            elif sl_hit:
                ex_px, ex_r = min(float(opens[i]), sl_px), ("POST-TGT TRAIL" if tp_reached else "SL")
            elif dt.hour > 15 or (dt.hour == 15 and dt.minute >= 15):
                ex_px, ex_r = float(closes[i]), "EOD"
            if not math.isnan(ex_px):
                leg = eng.calc_atm_option_leg(entry_px, ex_px, max((dt - entry_dt).total_seconds() / 60.0, 5.0), entry_iv, "CE", lot_size)
                trades.append({"Trade_ID": f"M{active_strat}_{d}_{sym}_{entry_dt.strftime('%H%M')}", "Strategy": f"Strategy_{active_strat}", "Date": str(d), "Symbol": sym, "Tier": eng.get_symbol_tier_info(sym)[0], "Setup": entry_setup, "Side": "CE", "Entry_Time": entry_dt.strftime("%H:%M"), "Exit_Time": dt.strftime("%H:%M"), "Spot_Entry": round(entry_px, 2), "Spot_Exit": round(ex_px, 2), "Spot_PnL_%": round(((ex_px - entry_px) / entry_px) * 100.0, 3), "Exit_Reason": ex_r, "Strike_ATM": leg["strike"], "Opt_Entry": leg["opt_entry"], "Opt_Exit": leg["opt_exit"], "Qty": leg["qty"], "Capital_Used": leg["buy_val"], "Gross_PnL_Rs": leg["gross_pnl"], "Total_Cost_Rs": leg["total_cost"], "Net_PnL_Rs": leg["net_pnl"], "Net_ROI_%": leg["net_pct"]})
                trade_state = 0
            elif tp_reached:
                peak_px = max(peak_px, float(highs[i]))
                sl_px = max(sl_px, peak_px - float(atrs[i]) * cfg["postTgtMul"])
            elif ((float(highs[i]) - entry_px) / entry_px) * 100.0 >= cfg["trailActPct"]:
                is_trailing = True
                lock = entry_px * (1.0 + (cfg["s2BeLockPct"] if active_strat == 2 else 0.05) / 100.0) if active_strat == 2 else sl_px
                sl_px = max(sl_px, max(float(closes[i]) - float(atrs[i]) * cfg["atrTrailMul"], lock))

        elif trade_state == -1 and (i > entry_bar or entry_at_open):
            tp_hit = not tp_reached and lows[i] <= tp_px
            sl_hit = highs[i] >= sl_px
            ex_px = np.nan
            ex_r = ""
            if tp_hit and not sl_hit:
                tp_reached = is_trailing = True
                peak_px = float(lows[i])
                sl_px = min(sl_px, entry_px - (entry_px - tp_px) * cfg["postTgtLockFrac"])
            elif sl_hit:
                ex_px, ex_r = max(float(opens[i]), sl_px), ("POST-TGT TRAIL" if tp_reached else "SL")
            elif dt.hour > 15 or (dt.hour == 15 and dt.minute >= 15):
                ex_px, ex_r = float(closes[i]), "EOD"
            if not math.isnan(ex_px):
                leg = eng.calc_atm_option_leg(entry_px, ex_px, max((dt - entry_dt).total_seconds() / 60.0, 5.0), entry_iv, "PE", lot_size)
                trades.append({"Trade_ID": f"M{active_strat}_{d}_{sym}_{entry_dt.strftime('%H%M')}", "Strategy": f"Strategy_{active_strat}", "Date": str(d), "Symbol": sym, "Tier": eng.get_symbol_tier_info(sym)[0], "Setup": entry_setup, "Side": "PE", "Entry_Time": entry_dt.strftime("%H:%M"), "Exit_Time": dt.strftime("%H:%M"), "Spot_Entry": round(entry_px, 2), "Spot_Exit": round(ex_px, 2), "Spot_PnL_%": round(((entry_px - ex_px) / entry_px) * 100.0, 3), "Exit_Reason": ex_r, "Strike_ATM": leg["strike"], "Opt_Entry": leg["opt_entry"], "Opt_Exit": leg["opt_exit"], "Qty": leg["qty"], "Capital_Used": leg["buy_val"], "Gross_PnL_Rs": leg["gross_pnl"], "Total_Cost_Rs": leg["total_cost"], "Net_PnL_Rs": leg["net_pnl"], "Net_ROI_%": leg["net_pct"]})
                trade_state = 0
            elif tp_reached:
                peak_px = min(peak_px, float(lows[i]))
                sl_px = min(sl_px, peak_px + float(atrs[i]) * cfg["postTgtMul"])
            elif ((entry_px - float(lows[i])) / entry_px) * 100.0 >= cfg["trailActPct"]:
                is_trailing = True
                lock = entry_px * (1.0 - (cfg["s2BeLockPct"] if active_strat == 2 else 0.05) / 100.0) if active_strat == 2 else sl_px
                sl_px = min(sl_px, min(float(closes[i]) + float(atrs[i]) * cfg["atrTrailMul"], lock))

    today_d = eng.datetime.now(eng.IST).date()
    ltp = round(float(closes[-1]), 2)
    is_today = dates[-1] == today_d
    if trade_state != 0 and is_today:
        side = "CE" if trade_state == 1 else "PE"
        blk = {"symbol": sym, "tier": eng.get_symbol_tier_info(sym)[0], "ltp": ltp, "status": f"ACTIVE_{side}", "side": side, "setup": entry_setup, "strategy": f"S{active_strat}", "entry_px": round(entry_px, 2), "sl_px": round(sl_px, 2), "tp_px": round(tp_px, 2), "entry_time": entry_dt.strftime("%H:%M"), "q_score": entry_q}
    elif last_sig and is_today:
        blk = {"symbol": sym, "tier": eng.get_symbol_tier_info(sym)[0], "ltp": ltp, "status": "CLOSED_TODAY", **last_sig}
    else:
        blk = {**idle, "ltp": ltp}
    return trades, blk


def _run_exact_scan(days_back: int = 5) -> None:
    if not eng.DHAN_CLIENT_ID or not eng.DHAN_ACCESS_TOKEN:
        return
    try:
        inst_map = eng.load_dhan_instrument_map(eng.WATCHLIST)
        sec_to_sym = {str(v["securityId"]): k for k, v in inst_map.items() if v.get("securityId")}
        with LOCK:
            LIVE_STATE["sec_to_sym"] = sec_to_sym

        nifty_reg = pd.DataFrame()
        if "NIFTY" in inst_map:
            df_n = eng.fetch_dhan_intraday_5m(inst_map["NIFTY"], days_back=days_back, drop_unclosed_bar=True)
            if not df_n.empty:
                df_n = eng.prepare_symbol_df(df_n)
                df_n["nifty_bull"] = (df_n["st_dir"].shift(1) == -1) & (df_n["close"].shift(1) > df_n["ema20"].shift(1))
                df_n["nifty_bear"] = (df_n["st_dir"].shift(1) == 1) & (df_n["close"].shift(1) < df_n["ema20"].shift(1))
                nifty_reg = df_n[["datetime", "nifty_bull", "nifty_bear"]].sort_values("datetime").reset_index(drop=True)

        blocks_by_strat = {"S1": {}, "S2": {}, "S3": {}}
        trades_by_strat = {"S1": [], "S2": [], "S3": []}

        def _work(item):
            sym, info = item
            time.sleep(0.12)
            df_raw = eng.fetch_dhan_intraday_5m(info, days_back=days_back, drop_unclosed_bar=True)
            if df_raw.empty or len(df_raw) < 35:
                return sym, []
            df_prep = eng.prepare_symbol_df(df_raw)
            if not nifty_reg.empty and sym != "NIFTY":
                df_prep = pd.merge_asof(df_prep, nifty_reg, on="datetime", direction="backward")
            else:
                df_prep["nifty_bull"] = True
                df_prep["nifty_bear"] = True
            tr, blk = _eval_master_exact(sym, df_prep, int(info.get("lotSize", 1)))
            return sym, tr, blk

        with ThreadPoolExecutor(max_workers=5) as pool:
            futs = [pool.submit(_work, kv) for kv in inst_map.items()]
            for fut in as_completed(futs):
                res = fut.result()
                if len(res) == 2:
                    continue
                sym, tr, blk = res
                s_key = blk.get("strategy", "S1")
                if s_key not in blocks_by_strat:
                    s_key = "S1"
                blocks_by_strat[s_key][sym] = blk
                trades_by_strat[s_key].extend(tr)

        box5_rows = []
        if MASTER_CFG["showBox5"]:
            for s in BOX5_SYMS:
                b = blocks_by_strat["S2"].get(s) or blocks_by_strat["S1"].get(s) or blocks_by_strat["S3"].get(s) or {}
                st = 1 if b.get("status") == "ACTIVE_CE" else (-1 if b.get("status") == "ACTIVE_PE" else 0)
                if not MASTER_CFG["b5OnlyGreen"] or st == 1:
                    box5_rows.append({"symbol": s, "state": st})

        now_ist = eng.datetime.now(eng.IST)
        payload = {
            "updated_ist": now_ist.strftime("%Y-%m-%d %H:%M:%S IST"),
            "box5_enabled": MASTER_CFG["showBox5"],
            "box5": box5_rows,
            "strategy1": {"name": "S1 — ST Rev / 5m 50% / ST Retest (Exact Master v2.1)", "blocks": [blocks_by_strat["S1"].get(s, {"symbol": s, "status": "IDLE", "ltp": 0.0}) for s in eng.WATCHLIST], "trades": trades_by_strat["S1"][:300]},
            "strategy2": {"name": "S2 — Anti-SL Shielded v2 (Priority 1)", "blocks": [blocks_by_strat["S2"].get(s, {"symbol": s, "status": "IDLE", "ltp": 0.0}) for s in eng.WATCHLIST], "trades": trades_by_strat["S2"][:300]},
            "strategy3": {"name": "S3 — SMC Retracement FVG/OB (Priority 3)", "blocks": [blocks_by_strat["S3"].get(s, {"symbol": s, "status": "IDLE", "ltp": 0.0}) for s in eng.WATCHLIST], "trades": trades_by_strat["S3"][:300]},
        }
        with LOCK:
            LIVE_STATE["payload"] = payload
            LIVE_STATE["box5"] = box5_rows
        _broadcast({"type": "SCAN_DONE", "updated_ist": payload["updated_ist"]})
    except Exception as exc:
        with LOCK:
            LIVE_STATE["last_error"] = str(exc)
        _broadcast({"type": "STATUS", "connected": LIVE_STATE["connected"], "error": str(exc)})


def _feed_loop(client_id: str, access_token: str) -> None:
    if DhanContext is None or MarketFeed is None:
        return
    inst_map = eng.load_dhan_instrument_map(eng.WATCHLIST)
    sec_to_sym = {str(v["securityId"]): k for k, v in inst_map.items() if v.get("securityId")}
    subs = [(MarketFeed.IDX if v.get("exchangeSegment") == "IDX_I" else MarketFeed.NSE, str(v["securityId"]), MarketFeed.Ticker) for v in inst_map.values() if v.get("securityId")][:95]
    with LOCK:
        LIVE_STATE["sec_to_sym"] = sec_to_sym
    while not STOP_FEED.is_set():
        feed = None
        try:
            feed = MarketFeed(DhanContext(client_id, access_token), subs, "v2")
            with LOCK:
                LIVE_STATE["connected"] = True
                LIVE_STATE["last_error"] = ""
            _broadcast({"type": "STATUS", "connected": True, "error": ""})
            while not STOP_FEED.is_set():
                feed.run_forever()
                pkt = feed.get_data()
                if not pkt:
                    time.sleep(0.05)
                    continue
                sid = str(pkt.get("security_id") or pkt.get("securityId") or "")
                ltp = pkt.get("LTP") if pkt.get("LTP") is not None else pkt.get("ltp")
                if sid and ltp is not None:
                    ts = eng.datetime.now(eng.IST).strftime("%H:%M:%S IST")
                    with LOCK:
                        LIVE_STATE["ltp_by_sec_id"][sid] = float(ltp)
                        LIVE_STATE["last_tick_ist"] = ts
                        p = LIVE_STATE.get("payload")
                        if p:
                            sym = sec_to_sym.get(sid)
                            for sk in ("strategy1", "strategy2", "strategy3"):
                                for b in p.get(sk, {}).get("blocks", []):
                                    if b.get("symbol") == sym:
                                        b["ltp"] = round(float(ltp), 2)
                    _broadcast({"type": "TICK", "symbol": sec_to_sym.get(sid, sid), "ltp": float(ltp), "ist": ts})
        except Exception as exc:
            with LOCK:
                LIVE_STATE["connected"] = False
                LIVE_STATE["last_error"] = str(exc)
            _broadcast({"type": "STATUS", "connected": False, "error": str(exc)})
            time.sleep(4)
        finally:
            if feed and hasattr(feed, "disconnect"):
                try:
                    feed.disconnect()
                except Exception:
                    pass


@app.on_event("startup")
async def _startup() -> None:
    global LOOP
    LOOP = asyncio.get_running_loop()


@app.post("/api/dhan/token")
async def upload_token(body: TokenUpload) -> Dict[str, Any]:
    global FEED_THREAD, SCAN_THREAD
    cid, tok = body.client_id.strip(), body.access_token.strip()
    if not cid or not tok:
        raise HTTPException(status_code=400, detail="client_id and access_token required")
    eng.DHAN_CLIENT_ID = cid
    eng.DHAN_ACCESS_TOKEN = tok
    MASTER_CFG["showBox5"] = bool(body.show_box5)

    STOP_FEED.set()
    if FEED_THREAD and FEED_THREAD.is_alive():
        FEED_THREAD.join(timeout=2.0)
    STOP_FEED.clear()

    FEED_THREAD = threading.Thread(target=_feed_loop, args=(cid, tok), daemon=True)
    FEED_THREAD.start()
    if body.run_scan_now:
        SCAN_THREAD = threading.Thread(target=_run_exact_scan, args=(body.days_back,), daemon=True)
        SCAN_THREAD.start()
    return {"status": "ok", "show_box5": MASTER_CFG["showBox5"]}


@app.get("/api/state")
def get_state():
    with LOCK:
        return JSONResponse({
            "connected": LIVE_STATE["connected"],
            "last_error": LIVE_STATE["last_error"],
            "last_tick_ist": LIVE_STATE["last_tick_ist"],
            "payload": LIVE_STATE["payload"],
        })


@app.get("/api/stream")
async def stream():
    q: asyncio.Queue = asyncio.Queue(maxsize=500)
    SUBSCRIBERS.append(q)
    async def gen():
        try:
            with LOCK:
                yield f"data: {json.dumps({'type': 'STATUS', 'connected': LIVE_STATE['connected'], 'error': LIVE_STATE['last_error'], 'ist': LIVE_STATE['last_tick_ist']})}\n\n"
            while True:
                yield await q.get()
        finally:
            if q in SUBSCRIBERS:
                SUBSCRIBERS.remove(q)
    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/", response_class=HTMLResponse)
def ui() -> str:
    return """<!doctype html>
<html><head><meta charset="utf-8"><title>Master v2.1 — Exact 3 Strategies (Dhan Sync)</title>
<style>
body{background:#0b0f17;color:#e2e8f0;font-family:system-ui;margin:0;padding:14px}
.bar{display:flex;gap:8px;flex-wrap:wrap;align-items:center;background:#131a26;padding:10px;border-radius:8px;border:1px solid #233044;margin-bottom:12px}
input,button{background:#0b0f17;color:#e2e8f0;border:1px solid #2b3b54;border-radius:6px;padding:7px 10px;font-size:13px}
button.active{background:#2563eb;border-color:#3b82f6}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px}
.card{background:#131a26;border:1px solid #233044;border-radius:7px;padding:8px;font-size:12px}
.ACTIVE_CE{border-color:#10b981;background:rgba(16,185,129,.18)}
.ACTIVE_PE{border-color:#ef4444;background:rgba(239,68,68,.18)}
</style></head><body>
<div class="bar">
  <input id="cid" placeholder="Dhan Client ID" style="width:160px">
  <input id="tok" type="password" placeholder="Dhan Access Token" style="width:300px">
  <label style="font-size:12px"><input id="b5" type="checkbox"> Box 5/5 (Off by default)</label>
  <button onclick="upload()">Upload & Sync Exact Master v2.1</button>
  <span id="st" style="font-size:12px;color:#94a3b8">Disconnected</span>
</div>
<div class="bar">
  <button id="t-strategy1" class="active" onclick="tab('strategy1')">Page 1: Strategy 1</button>
  <button id="t-strategy2" onclick="tab('strategy2')">Page 2: Strategy 2</button>
  <button id="t-strategy3" onclick="tab('strategy3')">Page 3: Strategy 3</button>
</div>
<div id="grid" class="grid"></div>
<script>
let cur='strategy1', PAYLOAD=null;
function tab(k){cur=k;['strategy1','strategy2','strategy3'].forEach(x=>document.getElementById('t-'+x).classList.toggle('active',x===k));render();}
function render(){
  const blocks=(PAYLOAD&&PAYLOAD[cur]&&PAYLOAD[cur].blocks)||[];
  document.getElementById('grid').innerHTML=blocks.map(b=>`<div class="card ${b.status||''}"><strong>${b.symbol}</strong> <span style="float:right">${b.status||'IDLE'}</span><div>LTP: ₹${b.ltp||0}</div><div>${b.setup&&b.setup!=='-'?b.setup+' @ '+b.entry_px:''}</div></div>`).join('');
}
async function poll(){const r=await fetch('/api/state');const j=await r.json();if(j.payload){PAYLOAD=j.payload;render();}document.getElementById('st').textContent=(j.connected?'LIVE ':'OFF ')+(j.last_tick_ist||j.last_error||'');}
async function upload(){await fetch('/api/dhan/token',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({client_id:cid.value.trim(),access_token:tok.value.trim(),run_scan_now:true,days_back:5,show_box5:b5.checked})});poll();}
const es=new EventSource('/api/stream');es.onmessage=e=>{const m=JSON.parse(e.data);if(m.type==='SCAN_DONE'||m.type==='TICK')poll();};
poll();setInterval(poll,15000);
</script></body></html>"""
