"""CPR Swing Scanner (F&O, 1-3 day) - follows CPR_Swing_Trading_Strategy.pdf.
Stage 1 market (daily) -> Stage 2 stock score /100 (weekly+daily CPR) -> Stage 3 1h structure + 5m 10-point checklist
-> Stage 4 entry/SL/1:2-1:3 targets + exit rules (max 2 positions, max 3 days). Underlying-based; not advice."""
from __future__ import annotations
import argparse, io, json, os, subprocess, threading, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np, pandas as pd, pytz, requests

IST = pytz.timezone("Asia/Kolkata")
BASE = "https://api.dhan.co/v2"
CID, TOK = os.environ.get("DHAN_CLIENT_ID", "").strip(), os.environ.get("DHAN_ACCESS_TOKEN", "").strip()
HDR = {"Content-Type": "application/json", "access-token": TOK, "client-id": CID}
_RL, _LAST = threading.Lock(), [0.0]
STATS = {"calls": 0, "fail": 0, "http429": 0}
DAILY, OPT = {}, {}           # in-process caches: daily candles (refetched once per day) and option-chain picks
def throttle(gap=0.27):       # Dhan data API allows ~5 req/s; stay below it for ALL threads (this was the cause of empty scans)
    with _RL:
        w = _LAST[0] + gap - time.time()
        if w > 0: time.sleep(w)
        _LAST[0] = time.time()
ENTRY_LAST_BAR = (15, 5)
MAX_POS, MAX_DAYS, SHORTLIST, ENTRY_FROM = 2, 3, 12, (9, 45)   # PDF: 2 positions, 3 days, avoid first 30 min
INDICES = {"NIFTY": "13", "BANKNIFTY": "25", "FINNIFTY": "27"}
SECTORS = {
 "Banking": "HDFCBANK ICICIBANK KOTAKBANK AXISBANK SBIN INDUSINDBK BANKBARODA PNB CANBK FEDERALBNK IDFCFIRSTB AUBANK BANDHANBNK RBLBANK INDIANB BANKINDIA UNIONBANK MAHABANK CUB KARURVYSYA YESBANK UJJIVANSFB",
 "Financials": "BAJFINANCE BAJAJFINSV SHRIRAMFIN CHOLAFIN MUTHOOTFIN MANAPPURAM LICHSGFIN PNBHOUSING RECLTD PFC IRFC JIOFIN LTF ABCAPITAL SBICARD HDFCAMC 360ONE ANGELONE BSE CDSL CAMS KFINTECH MOTILALOFS NAM-INDIA ANANDRATHI",
 "Insurance": "SBILIFE HDFCLIFE ICICIGI ICICILIFE LICI MFSL",
 "IT": "TCS INFY HCLTECH WIPRO TECHM LTM PERSISTENT COFORGE MPHASIS KPITTECH TATAELXSI OFSS SAGILITY NAUKRI",
 "Auto": "MARUTI M&M BAJAJ-AUTO HEROMOTOCO EICHERMOT TVSMOTOR ASHOKLEY BOSCHLTD MOTHERSON BHARATFORG UNOMINDA SONACOMS TMPV FORCEMOT HYUNDAI",
 "Pharma": "SUNPHARMA CIPLA DRREDDY DIVISLAB LUPIN AUROPHARMA ZYDUSLIFE TORNTPHARM ALKEM BIOCON GLENMARK LAURUSLABS MANKIND APOLLOHOSP MAXHEALTH FORTIS",
 "FMCG": "ITC HINDUNILVR NESTLEIND BRITANNIA DABUR MARICO COLPAL GODREJCP TATACONSUM PATANJALI RADICO VBL UNITDSPR",
 "Metals": "TATASTEEL JSWSTEEL HINDALCO VEDL JINDALSTEL SAIL NMDC NATIONALUM HINDZINC HINDCOPPER APLAPOLLO WELCORP",
 "Energy": "RELIANCE ONGC IOC BPCL HINDPETRO GAIL OIL PETRONET COALINDIA NTPC POWERGRID TATAPOWER NHPC JSWENERGY ADANIPOWER ADANIGREEN ADANIENSOL ENRIN WAAREEENER PREMIERENE INOXWIND SUZLON",
 "Infra/Capital goods": "LT SIEMENS ABB BHEL BEL HAL BDL MAZDOCK COCHINSHIP CGPOWER POLYCAB KEI HAVELLS CUMMINSIND RVNL NBCC CONCOR ADANIPORTS GMRAIRPORT INDIGO DLF LODHA GODREJPROP OBEROIRLTY PRESTIGE PHOENIXLTD POWERINDIA GVT&D TIINDIA SUPREMEIND ASTRAL",
 "Cement/Materials": "ULTRACEMCO GRASIM AMBUJACEM SHREECEM ASIANPAINT PIDILITIND UPL PIIND SRF NAVINFLUOR COROMANDEL DEEPAKNTR",
 "Consumer": "TITAN TRENT DMART ETERNAL SWIGGY NYKAA JUBLFOOD KALYANKJIL PAGEIND INDHOTEL DIXON VOLTAS BLUESTARCO CROMPTON AMBER",
}
SECTOR_OF = {s: k for k, v in SECTORS.items() for s in v.split()}
UNIVERSE = sorted(SECTOR_OF)
ROOM_ATR = float(os.environ.get("ROOM_ATR", "0.25"))      # min room (in daily ATR) to the next MAJOR weekly/monthly level
MAXPTS = {"weekly_cpr": 15, "daily_cpr": 15, "daily_ema": 10, "daily_rsi_adx": 10, "sector": 10, "relative_strength": 10, "volume": 10, "h1_structure": 10, "option_liquidity": 10}


# ---------------- indicators ----------------
def ema(s, n): return s.ewm(span=n, adjust=False).mean()
def wilder(s, n): return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
def rsi(c, n=14):
    d = c.diff(); return 100 - 100 / (1 + wilder(d.clip(lower=0), n) / wilder(-d.clip(upper=0), n).replace(0, np.nan))
def true_range(df):
    pc = df["close"].shift(1); return pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
def adx(df, n=14):
    up, dn = df["high"].diff(), -df["low"].diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index); mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    atr = wilder(true_range(df), n); pdi, mdi = 100 * wilder(pdm, n) / atr, 100 * wilder(mdm, n) / atr
    return wilder(100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan), n)
def supertrend(df, n=10, mult=3.0):
    atr = wilder(true_range(df), n).to_numpy(); hl2 = ((df["high"] + df["low"]) / 2).to_numpy(); c = df["close"].to_numpy()
    ub, lb = hl2 + mult * atr, hl2 - mult * atr; d = np.ones(len(c)); fu, fl = ub.copy(), lb.copy()
    first = int(np.argmax(~np.isnan(atr))) if (~np.isnan(atr)).any() else len(c)       # bands start at the first bar that has an ATR (a NaN seed froze the trend at +1 forever)
    for i in range(first + 1, len(c)):
        fu[i] = ub[i] if (ub[i] < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb[i] if (lb[i] > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
        d[i] = 1 if c[i] > fu[i - 1] else (-1 if c[i] < fl[i - 1] else d[i - 1])
    return pd.Series(d, index=df.index)
def cpr(h, l, c):
    p, bc = (h + l + c) / 3, (h + l) / 2; tc = 2 * p - bc; hi, lo = max(tc, bc), min(tc, bc)
    return {"pivot": round(float(p), 2), "tc": round(float(hi), 2), "bc": round(float(lo), 2), "width_pct": round(float((hi - lo) / c * 100), 3),
            "r1": round(float(2 * p - l), 2), "s1": round(float(2 * p - h), 2), "high": round(float(h), 2), "low": round(float(l), 2)}
def wide(c): return c["width_pct"] >= 0.85
def bias(px, c): return 1 if px > c["tc"] else (-1 if px < c["bc"] else 0)


# ---------------- data providers ----------------
class Dhan:
    name = "dhan_live"
    def __init__(self): self.now = datetime.now(IST)
    def _post(self, path, body):
        for a in range(6):
            throttle(); STATS["calls"] += 1
            try: r = requests.post(f"{BASE}{path}", headers=HDR, json=body, timeout=25)
            except Exception as e: print("[WARN]", path, e); time.sleep(1); continue
            if r.status_code == 429: STATS["http429"] += 1; time.sleep(1.5 * (a + 1)); continue
            if r.status_code == 200: return r.json()
            print(f"[WARN] {path} {r.status_code} {r.text[:120]}"); break
        STATS["fail"] += 1; return None
    def candles(self, inst, kind):
        days = 400 if kind == "D" else (40 if kind == "60" else 8)
        body = {"securityId": inst["id"], "exchangeSegment": inst["seg"], "instrument": inst["ins"], "fromDate": (self.now - timedelta(days=days)).strftime("%Y-%m-%d"),
                "toDate": (self.now + timedelta(days=1)).strftime("%Y-%m-%d")}
        body.update({"expiryCode": 0} if kind == "D" else {"interval": kind, "oi": False})
        j = self._post("/charts/historical" if kind == "D" else "/charts/intraday", body)
        if not j or not j.get("timestamp"): return pd.DataFrame()
        df = pd.DataFrame({"datetime": pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert(IST), **{k: np.array(j[k], float) for k in ("open", "high", "low", "close")},
                           "volume": np.array(j.get("volume", [0] * len(j["timestamp"])), float)}).dropna().sort_values("datetime").reset_index(drop=True)
        if kind != "D":   # closed candles only: never act on a bar that is still forming
            df = df[df["datetime"] + timedelta(minutes=int(kind)) <= self.now].reset_index(drop=True)
        return df
    def ltp(self, insts):
        out = {}
        for seg in {i["seg"] for i in insts}:
            j = self._post("/marketfeed/ltp", {seg: [int(i["id"]) for i in insts if i["seg"] == seg]}) or {}
            for k, v in (j.get("data", {}).get(seg, {}) or {}).items(): out[(seg, str(k))] = v.get("last_price")
        return out
    def option_liquidity(self, inst, direction, px, risk=None):
        try:
            body = {"UnderlyingScrip": int(inst["id"]), "UnderlyingSeg": inst["seg"]}
            ex = requests.post(f"{BASE}/optionchain/expirylist", headers=HDR, json=body, timeout=20).json().get("data", [])
            ex = [e for e in ex if (datetime.strptime(e, "%Y-%m-%d").date() - self.now.date()).days >= 5]   # enough time to expiry for a 1-3 day hold
            if not ex: return {"ok": False, "why": "No option expiry with >=5 days left"}
            time.sleep(3.2)
            oc = requests.post(f"{BASE}/optionchain", headers=HDR, json={**body, "Expiry": ex[0]}, timeout=20).json().get("data", {}).get("oc", {})
            side, rows = ("ce" if direction == "CE" else "pe"), []
            for k, v in oc.items():
                q = v.get(side) or {}; bid, ask = q.get("top_bid_price") or 0, q.get("top_ask_price") or 0
                if bid and ask:
                    g = q.get("greeks") or {}
                    rows.append(dict(strike=float(k), bid=bid, ask=ask, mid=(bid + ask) / 2, ltp=q.get("last_price"), oi=q.get("oi") or 0, vol=q.get("volume") or 0,
                                     delta=abs(g.get("delta") or 0), theta=g.get("theta"), iv=q.get("implied_volatility")))
            if not rows: return {"ok": False, "why": "No two-sided option quotes"}
            return pick_option(rows, px, direction == "CE", risk, ex[0], (datetime.strptime(ex[0], "%Y-%m-%d").date() - self.now.date()).days)
        except Exception as e: return {"ok": False, "why": f"Option chain unavailable: {e}"}

class Cache(Dhan):   # offline replay from data/cache_5m parquet files (testing / --source cache)
    name = "cache_replay"
    def __init__(self, folder, now): self.folder, self.now = Path(folder), now
    def candles(self, inst, kind):
        f = self.folder / f"{inst['seg']}_{inst['id']}_5m.parquet"
        if not f.exists(): return pd.DataFrame()
        d = pd.read_parquet(f); d = d[d["datetime"] + timedelta(minutes=5) <= self.now]
        if kind == "5": return d.reset_index(drop=True)
        g = d.set_index("datetime").resample("1D" if kind == "D" else "60min", **({} if kind == "D" else {"offset": "15min"}))
        o = g.agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna(subset=["open"]).reset_index()
        return o if kind == "D" else o[o["datetime"] + timedelta(minutes=60) <= self.now].reset_index(drop=True)
    def ltp(self, insts):
        out = {}
        for i in insts:
            d = self.candles(i, "5")
            if len(d): out[(i["seg"], i["id"])] = float(d["close"].iloc[-1])
        return out
    def option_liquidity(self, inst, direction, px, risk=None): return {"ok": True, "why": "cache replay: option chain not available (assumed pass)"}

def load_universe():
    inst = {s: {"sym": s, "id": i, "seg": "IDX_I", "ins": "INDEX"} for s, i in INDICES.items()}
    m = pd.read_csv(io.StringIO(requests.get("https://images.dhan.co/api-data/api-scrip-master.csv", timeout=60).text), low_memory=False)
    m = m[(m["SEM_EXM_EXCH_ID"] == "NSE") & (m["SEM_SEGMENT"] == "E") & (m["SEM_INSTRUMENT_NAME"] == "EQUITY")]
    m = m.assign(eq=(m["SEM_SERIES"].astype(str).str.strip() == "EQ")).sort_values("eq", ascending=False)
    ids = {}
    for _, r in m.iterrows(): ids.setdefault(str(r["SEM_TRADING_SYMBOL"]).strip().upper(), str(r["SEM_SMST_SECURITY_ID"]).split(".")[0])
    for s in UNIVERSE:
        if s in ids: inst[s] = {"sym": s, "id": ids[s], "seg": "NSE_EQ", "ins": "EQUITY"}
    return inst


# ---------------- frame preparation ----------------
def week_key(x): return x["date"].map(lambda t: "%d-%02d" % t.isocalendar()[:2])
def month_key(x): return x["date"].map(lambda t: "%d-%02d" % (t.year, t.month))
def completed_daily(d, now):
    d = d.copy(); d["date"] = d["datetime"].dt.date
    return d[d["date"] <= now.date()] if now.hour * 60 + now.minute >= 15 * 60 + 35 else d[d["date"] < now.date()]
def period_cpr(d, key, now, skip_current):
    g = d.assign(k=key(d)).groupby("k").agg(high=("high", "max"), low=("low", "min"), close=("close", "last")).sort_index()
    cur = key(pd.DataFrame({"date": [now.date()]})).iloc[0]
    if skip_current and cur in g.index: g = g.drop(cur)
    return [cpr(r.high, r.low, r.close) for r in g.tail(2).itertuples()]

def daily_features(sym, d_all, px, now):
    d = completed_daily(d_all, now)
    if len(d) < 60: return None
    wk_open = now.weekday() < 4 or (now.weekday() == 4 and now.hour * 60 + now.minute < 15 * 60 + 35)   # current week still in progress
    wk, mo = period_cpr(d, week_key, now, wk_open), period_cpr(d, month_key, now, True)
    if len(wk) < 2 or not mo: return None
    r1, r2 = d.iloc[-1], d.iloc[-2]; c = d["close"]; a = adx(d); st = supertrend(d)
    return dict(sym=sym, px=px, wk=wk[-1], wk_prev=wk[-2], dcpr=cpr(r1.high, r1.low, r1.close), last_d_cpr=cpr(r2.high, r2.low, r2.close), mo=mo[-1],
                e21=float(ema(c, 21).iloc[-1]), e50=float(ema(c, 50).iloc[-1]), rsi=float(rsi(c).iloc[-1]), adx=float(a.iloc[-1]), adx_up=bool(a.iloc[-1] > a.iloc[-2]),
                st=int(st.iloc[-1]), last_close=float(c.iloc[-1]), ret10=float(px / c.iloc[-11] - 1), ret5=float(px / c.iloc[-6] - 1),
                vol_ok=bool(d["volume"].iloc[-1] >= d["volume"].tail(20).mean()), atr=float(wilder(true_range(d), 14).iloc[-1]))

# ---------------- Stage 1: market ----------------
def stage1(f):
    px, d = f["px"], f["dcpr"]; side = lambda up, dn: 1 if up else (-1 if dn else 0); tr = side(px > f["e21"], px < f["e21"])
    checks = [("Daily CPR (above TC / below BC)", side(px > d["tc"], px < d["bc"])), ("EMA 21", tr), ("EMA 50", side(px > f["e50"], px < f["e50"])),
              ("RSI 14 (>55 / <45)", side(f["rsi"] > 55, f["rsi"] < 45)), ("ADX 14 (>20 and rising)", tr if (f["adx"] > 20 and f["adx_up"]) else 0), ("Supertrend (10,3)", f["st"])]
    bull, bear = sum(v == 1 for _, v in checks), sum(v == -1 for _, v in checks)
    return {"price": round(f["px"], 2), "bias": "BULLISH" if bull >= 4 and bull > bear else ("BEARISH" if bear >= 4 and bear > bull else "NEUTRAL"), "bull": bull, "bear": bear, "cpr": d,
            "cpr_type": "narrow" if d["width_pct"] <= 0.35 else ("wide" if wide(d) else "normal"), "inside_cpr": bool(d["bc"] <= px <= d["tc"]), "checks": [{"label": k, "v": v} for k, v in checks]}

# ---------------- Stage 2: stock score ----------------
def lean(f):
    w, d = bias(f["px"], f["wk"]), bias(f["px"], f["dcpr"])
    if w and d and w == d: return ("CE" if w > 0 else "PE"), None
    return ("CE" if (w or d or (1 if f["e21"] > f["e50"] else -1)) > 0 else "PE"), ("Weekly and Daily CPR conflict" if (w and d) else "Price inside Weekly/Daily CPR - wait")

def stage2_prelim(f, sect_bias, nifty_ret10):
    dr, why = lean(f); ce = dr == "CE"; px = f["px"]; sg = 1 if ce else -1
    w_shift = f["wk"]["pivot"] > f["wk_prev"]["pivot"] if ce else f["wk"]["pivot"] < f["wk_prev"]["pivot"]
    brk = px > f["wk"]["tc"] if ce else px < f["wk"]["bc"]
    dc_now = px > f["dcpr"]["tc"] if ce else px < f["dcpr"]["bc"]
    dc_close = f["last_close"] > f["last_d_cpr"]["tc"] if ce else f["last_close"] < f["last_d_cpr"]["bc"]      # daily CLOSE confirmation (not just an intraday poke)
    full = px > f["e21"] > f["e50"] if ce else px < f["e21"] < f["e50"]; half = px > f["e21"] if ce else px < f["e21"]
    bd = {"weekly_cpr": 10 * bool(brk) + 5 * bool(w_shift), "daily_cpr": 8 * bool(dc_now) + 7 * bool(dc_close), "daily_ema": 10 if full else (5 if half else 0),
          "daily_rsi_adx": 5 * bool(f["rsi"] > 55 if ce else f["rsi"] < 45) + 5 * bool(f["adx"] > 20 and f["adx_up"]), "sector": 10 * bool(sect_bias == dr),
          "relative_strength": 10 * bool((f["ret10"] - nifty_ret10) * sg > 0), "volume": 10 * bool(f["vol_ok"]), "h1_structure": 0, "option_liquidity": 0}
    return dr, why, {k: int(v) for k, v in bd.items()}

def h1_score(h1, dr):
    if len(h1) < 40: return 0, {}
    ce = dr == "CE"; r, a = float(rsi(h1["close"]).iloc[-1]), adx(h1); hl = h1.tail(24)
    hi = [hl["high"].iloc[i:i + 6].max() for i in (0, 6, 12, 18)]; lo = [hl["low"].iloc[i:i + 6].min() for i in (0, 6, 12, 18)]
    struct = bool((hi[-1] > hi[0] and lo[-1] > lo[0] and lo[-1] >= lo[-2]) if ce else (hi[-1] < hi[0] and lo[-1] < lo[0] and hi[-1] <= hi[-2]))   # HH/HL or LH/LL
    rs_ok = bool(55 <= r <= 70 if ce else 30 <= r <= 45)
    ad_ok = bool(a.iloc[-1] > 20 and a.iloc[-1] > a.iloc[-2])
    v_ok = bool(h1["volume"].iloc[-1] >= h1["volume"].tail(20).mean())
    st_dir = int(supertrend(h1).iloc[-1])
    st_ok = bool(st_dir == (1 if ce else -1))
    # Keep the 1-hour confirmation score at 10 points; require trend alignment to contribute.
    score = 3 * struct + 2 * rs_ok + 2 * ad_ok + 1 * v_ok + 2 * st_ok
    return score, {"structure": struct, "rsi": round(r, 1), "adx": round(float(a.iloc[-1]), 1),
                   "volume": v_ok, "supertrend": st_dir, "supertrend_aligned": st_ok}

# ---------------- Stage 3: 5-minute 10-point checklist ----------------
def m5_setup(m5, f, dr, now=None):
    """
    Evaluate only completed 5-minute candles from the current trading session.
    A historical breakout/retest must never remain a live signal on later sessions.
    Dhan timestamps are candle START times; provider filters out bars that have not closed.
    """
    if m5 is None or m5.empty:
        return None
    m = m5.copy().sort_values("datetime").drop_duplicates("datetime").reset_index(drop=True)
    if len(m) < 40:
        return None
    session_date = now.date() if now is not None else m["datetime"].iloc[-1].date()
    ce = dr == "CE"
    s = 1 if ce else -1
    m["e9"], m["e21"], m["rsi"], m["adx"], m["st"] = ema(m["close"], 9), ema(m["close"], 21), rsi(m["close"]), adx(m), supertrend(m)
    m["atr5"] = wilder(true_range(m), 14)
    day = m["datetime"].dt.date
    tp = (m["high"] + m["low"] + m["close"]) / 3
    m["vwap"] = (tp * m["volume"]).groupby(day).cumsum() / m["volume"].groupby(day).cumsum().replace(0, np.nan)
    # Indicators use the full recent history; pattern detection is restricted to today's completed bars.
    m = m[m["datetime"].dt.date == session_date].reset_index(drop=True)
    if len(m) < 3:
        return {
            "checklist": [], "passed": 0, "setup": "WAITING FOR TODAY'S 5M BARS",
            "setup_type": None, "level": None, "level_name": None,
            "price5m": round(float(m["close"].iloc[-1]), 2) if len(m) else None,
            "bar_time": m["datetime"].iloc[-1].strftime("%Y-%m-%d %H:%M") if len(m) else None,
            "ready": False, "fresh": False,
            "note": "Waiting for completed 5-minute candles in today's session."
        }
    L = m.iloc[-1]
    px = float(L["close"])
    n = len(m)

    trend = (f["last_close"] > f["e21"] > f["e50"] and f["st"] > 0) if ce else (f["last_close"] < f["e21"] < f["e50"] and f["st"] < 0)
    cond = [
        px > f["wk"]["tc"] if ce else px < f["wk"]["bc"],
        trend,
        px > f["dcpr"]["tc"] if ce else px < f["dcpr"]["bc"],
        (px > L["e9"] and px > L["e21"]) if ce else (px < L["e9"] and px < L["e21"]),
        (L["e9"] > L["e21"]) if ce else (L["e9"] < L["e21"]),
        (px > L["vwap"]) if ce else (px < L["vwap"]),
        (L["rsi"] > 55) if ce else (L["rsi"] < 45),
        bool(L["adx"] > 20 and L["adx"] > m["adx"].iloc[-3]),
        (L["st"] > 0) if ce else (L["st"] < 0),
    ]
    labels = [
        "Price beyond Weekly TC/BC", "Daily trend aligned (EMA21/50 + Supertrend)",
        "Price beyond Daily TC/BC", "Price vs EMA 9 and EMA 21", "EMA 9 vs EMA 21",
        "Price vs session VWAP", "RSI above 55 / below 45", "ADX above 20 and rising",
        "5m Supertrend (10,3) aligned", "Fresh breakout + retest (or continuation) confirmed"
    ]

    o, h, l, c = (m[k].to_numpy() for k in ("open", "high", "low", "close"))
    tol = 0.0015
    best = {"state": "NO SETUP", "k": None, "r": None}
    # Search only today's session bars. Pick the most recent valid breakout per level.
    for name, lv in (
        ("Daily " + ("TC" if ce else "BC"), f["dcpr"]["tc" if ce else "bc"]),
        ("Weekly " + ("TC" if ce else "BC"), f["wk"]["tc" if ce else "bc"])
    ):
        breakout_indices = [
            i for i in range(1, n)
            if ((c[i - 1] <= lv < c[i]) if ce else (c[i - 1] >= lv > c[i]))
        ]
        if not breakout_indices:
            continue
        b = breakout_indices[-1]
        state, retest_i, confirm_i = "AWAITING RETEST", None, None
        for i in range(b + 1, n):
            if retest_i is None:
                retest = ((l[i] <= lv * (1 + tol)) and c[i] >= lv) if ce else ((h[i] >= lv * (1 - tol)) and c[i] <= lv)
                failed = (c[i] < lv * (1 - tol)) if ce else (c[i] > lv * (1 + tol))
                if retest:
                    retest_i, state = i, "AWAITING CONFIRMATION CANDLE"
                elif failed:
                    state = "BREAKOUT FAILED"
                    break
            else:
                confirm = ((c[i] > o[i] and c[i] > h[retest_i]) if ce else (c[i] < o[i] and c[i] < l[retest_i]))
                invalid = (c[i] < lv) if ce else (c[i] > lv)
                if confirm:
                    confirm_i, state = i, "CONFIRMED"
                    break
                if invalid:
                    retest_i, state = None, "AWAITING RETEST"

        if confirm_i is not None:
            candidate = {"state": state, "k": confirm_i, "r": retest_i, "level": round(float(lv), 2),
                         "level_name": name, "type": "breakout+retest"}
        else:
            candidate = {"state": state, "k": None, "r": retest_i, "level": round(float(lv), 2),
                         "level_name": name, "type": "breakout+retest"}
        priority = {"CONFIRMED": 4, "AWAITING CONFIRMATION CANDLE": 3, "AWAITING RETEST": 2, "BREAKOUT FAILED": 1}
        if priority.get(candidate["state"], 0) > priority.get(best["state"], 0):
            best = candidate

    # Continuation entry: today's EMA9 pullback followed by a completed directional close.
    if best["state"] != "CONFIRMED":
        for k in range(n - 1, max(1, n - 4), -1):
            pb = (l[k - 1] <= m["e9"].iloc[k - 1]) if ce else (h[k - 1] >= m["e9"].iloc[k - 1])
            cf = (c[k] > o[k] and c[k] > h[k - 1] and c[k] > m["e9"].iloc[k]) if ce else (c[k] < o[k] and c[k] < l[k - 1] and c[k] < m["e9"].iloc[k])
            if pb and cf:
                best = {"state": "CONFIRMED", "k": k, "r": k - 1, "level": None,
                        "level_name": "EMA9 pullback", "type": "continuation"}
                break

    k = best.get("k")
    fresh = False
    note = None
    entry_data = {}
    if best["state"] == "CONFIRMED" and k is not None:
        age_bars = n - 1 - k
        kt = m["datetime"].iloc[k]
        # A live alert stays actionable for 3 completed 5m bars (15 min) - enough time for scan + page refresh + your decision.
        fresh = age_bars <= 3
        r_ = best["r"] if best.get("r") is not None else max(0, k - 1)
        ent = float(c[k])
        sl = (float(l[r_:k + 1].min()) - ent * 0.0005) if ce else (float(h[r_:k + 1].max()) + ent * 0.0005)
        stop_basis = "retest swing"
        # v3.3 stop: also stay beyond the DAILY CPR level that was broken (0.1 x 5m ATR buffer) - take the farther of the two. One-year replay: stop-outs 67.9% -> 51.8%, drawdown 250R -> 53R.
        _lvl, _a5 = f["dcpr"]["tc" if ce else "bc"], float(m["atr5"].iloc[-1])      # ATR of the latest completed candle, as in the replay
        if _a5 == _a5:
            _alt = _lvl - s * 0.1 * _a5
            if (ce and _alt < sl) or ((not ce) and _alt > sl): sl, stop_basis = _alt, "daily CPR level"
        risk = abs(ent - sl)
        # Invalidate if a later completed candle closes back through the breakout level.
        lv = best.get("level")
        invalidated = bool(lv is not None and any((c[j] < lv) if ce else (c[j] > lv) for j in range(k + 1, n)))
        # Avoid chasing: price has already run 1R (one full stop distance) from the confirmation close.
        extended = bool((px - ent) * s > risk)
        after_open = (kt.hour, kt.minute) >= (ENTRY_FROM[0], ENTRY_FROM[1] - 5)  # candle starts 09:40, closes 09:45
        too_late = (kt.hour, kt.minute) > ENTRY_LAST_BAR                         # signal candle must START at or before 15:05 (closes 15:10)
        if invalidated:
            best["state"] = "INVALIDATED - BACK THROUGH LEVEL"
            note = "Setup invalidated: a later completed 5-minute candle closed back through the breakout level."
            fresh = False
        elif not fresh:
            best["state"] = "EXPIRED - DO NOT CHASE"
            note = f"Confirmation is {age_bars} completed 5-minute bars old. Live alerts expire after 3 bars (15 min); wait for a new setup."
        elif extended:
            best["state"] = "EXPIRED - PRICE EXTENDED"
            note = "Price has already moved 1R from the confirmation close. Do not chase."
            fresh = False
        elif too_late:
            best["state"] = "IGNORED - TOO LATE"
            note = "Confirmation candle started after 15:05 IST. No new entries in the last 20 minutes."
            fresh = False
        elif not after_open:
            best["state"] = "IGNORED - OPENING VOLATILITY"
            note = "Confirmation candle closed before 09:45 IST. Opening 30-minute signals are ignored."
            fresh = False
        elif risk / ent >= 0.03:
            best["state"] = "REJECTED - WIDE STOP"
            note = "Underlying stop distance is 3% or more. Skip this setup."
            fresh = False
        entry_data = {
            "entry": round(ent, 2), "sl": round(sl, 2), "risk": round(risk, 2),
            "risk_pct": round(risk / ent * 100, 2) if ent else 0,
            "t1": round(ent + s * 2 * risk, 2), "t2": round(ent + s * 3 * risk, 2),
            "confirm_time": kt.strftime("%d %b %H:%M"), "age_bars": age_bars,
            "fresh": bool(fresh), "signal_level": lv, "ready": False, "stop_basis": stop_basis,
            "entry_rule": "Enter at the OPEN of the next 5-minute candle after the confirmation candle closes; skip if that open is already 1R beyond the confirmation close."
        }

    confirmation_valid = best["state"] == "CONFIRMED" and fresh
    cond.append(confirmation_valid)
    miss = [i for i, x in enumerate(cond) if not x]
    soft = {6: bool(L["rsi"] > 50) if ce else bool(L["rsi"] < 50), 7: bool(L["adx"] > 18)}      # relaxed RSI (>50/<50) and ADX (>18) for a grade-B entry
    grade = "A" if not miss else ("B" if (confirmation_valid and len(miss) == 1 and miss[0] in soft and soft[miss[0]]) else None)
    if grade == "B": note = f"Grade B (9/10): {'RSI' if miss[0] == 6 else 'ADX'} is slightly below the PDF threshold. Use HALF the normal risk."
    elif confirmation_valid and grade is None:
        note = f"Fresh price pattern, but only {sum(bool(x) for x in cond)}/10 checks pass. Wait for full alignment; no entry."
    out = {
        "checklist": [{"label": a, "ok": bool(b)} for a, b in zip(labels, cond)],
        "passed": int(sum(bool(x) for x in cond)), "setup": best["state"],
        "setup_type": best.get("type"), "level": best.get("level"),
        "level_name": best.get("level_name"), "price5m": round(px, 2),
        "bar_time": L["datetime"].strftime("%Y-%m-%d %H:%M"),
        "ready": False, "fresh": bool(fresh), "note": note
    }
    out.update(entry_data)
    out["grade"] = grade; out["size_hint"] = {"A": "full planned risk", "B": "half planned risk"}.get(grade)
    out["ready"] = bool(best["state"] == "CONFIRMED" and fresh and grade in ("A", "B") and (entry_data.get("risk_pct", 100) < 3))
    return out

def next_level(f, dr, major=False):      # nearest opposing CPR level; major=True ignores the daily CPR (room check uses weekly/monthly only)
    ce = dr == "CE"; px = f["px"]; lv = []
    for nm, c in (("Daily", f["dcpr"]), ("Weekly", f["wk"]), ("Prev-month", f["mo"])):
        if major and nm == "Daily": continue
        lv += [(f"{nm} {k.upper()}", c[k]) for k in ("tc", "bc", "pivot", "r1" if ce else "s1", "high" if ce else "low") if not (major and k == "pivot")]
    lv = sorted([x for x in lv if (x[1] > px if ce else x[1] < px)], key=lambda x: abs(x[1] - px)); return lv[0] if lv else (None, None)


# ---------------- option premium selection ----------------
def pick_option(rows, px, ce, risk, expiry, dte):
    """ATM + nearest 4 ITM strikes -> liquid ones -> delta closest to 0.65. Premium SL/targets are delta-based ESTIMATES (no gamma/theta/IV)."""
    for r in rows: r["spread_pct"] = (r["ask"] - r["bid"]) / r["mid"] * 100; r["oiv"] = r["oi"] * r["mid"]
    itm = sorted([r for r in rows if (r["strike"] <= px if ce else r["strike"] >= px)], key=lambda r: abs(r["strike"] - px))[:4]
    cand = itm + [min(rows, key=lambda r: abs(r["strike"] - px))]
    pool = [r for r in cand if r["spread_pct"] <= 2.5 and r["oiv"] >= 2_000_000 and r["vol"] >= 100]
    if not pool: return {"ok": False, "why": "No ATM/ITM strike with spread<=2.5%, OI value>=Rs20L and volume>=100", "best_spread": round(min(r["spread_pct"] for r in cand), 2)}
    k = min(pool, key=lambda r: (abs(r["delta"] - 0.65) if r["delta"] else 0.3, r["spread_pct"])); ask, d = k["ask"], (k["delta"] or 0.6)
    o = {"ok": True, "expiry": expiry, "dte": dte, "strike": k["strike"], "moneyness": "ITM" if (k["strike"] < px if ce else k["strike"] > px) else "ATM", "premium": round(ask, 2), "bid": round(k["bid"], 2),
         "ask": round(ask, 2), "ltp": k["ltp"], "delta": round(k["delta"], 2) if k["delta"] else None, "theta": k["theta"], "iv": k["iv"], "spread_pct": round(k["spread_pct"], 2), "oi": k["oi"],
         "volume": k["vol"], "oi_value_lakh": round(k["oiv"] / 1e5, 1)}
    if risk:
        sl = max(ask - d * risk - (ask - k["bid"]), 0.05)
        o.update(prem_sl=round(sl, 2), prem_t1=round(ask + d * 2 * risk, 2), prem_t2=round(ask + d * 3 * risk, 2), prem_risk_pct=round((ask - sl) / ask * 100, 1))
    tp = abs(k["theta"]) / k["mid"] * 100 if k["theta"] else None
    chk = [("tight spread (<=1%)", k["spread_pct"] <= 1.0), ("delta 0.55-0.75", 0.55 <= d <= 0.75), ("theta <=3% of premium/day", tp is not None and tp <= 3), (">=7 days to expiry", dte >= 7),
           ("OI value >= Rs50L", k["oiv"] >= 5_000_000), ("premium risk <= 35%", bool(risk) and o["prem_risk_pct"] <= 35)]
    n = sum(bool(v) for _, v in chk); o.update(rating="GOOD" if n >= 5 else ("OK" if n >= 3 else "AVOID"), rating_checks=[{"label": a, "ok": bool(b)} for a, b in chk])
    return o

# ---------------- session helpers / day log ----------------
def session_state(now):
    m = now.hour * 60 + now.minute
    return "weekend" if now.weekday() > 4 else ("pre_open" if m < 9 * 60 + 15 else ("open" if m <= 15 * 60 + 30 else "post_close"))
def target_session(now, state):
    d = now.date()
    if state in ("pre_open", "open"): return d
    d += timedelta(days=1)
    while d.weekday() > 4: d += timedelta(days=1)
    return d            # next weekday; exchange holidays are not known to the scanner
def with_today(prov, inst, d, now):
    if d["datetime"].dt.date.max() >= now.date(): return d
    m = prov.candles(inst, "5"); m = m[m["datetime"].dt.date == now.date()] if len(m) else m
    if m.empty: return d
    return pd.concat([d, pd.DataFrame([{"datetime": m["datetime"].iloc[0].normalize(), "open": m["open"].iloc[0], "high": m["high"].max(), "low": m["low"].min(), "close": m["close"].iloc[-1], "volume": m["volume"].sum()}])], ignore_index=True)
LOGF = Path("data/cpr_swing_day_log.json")
def update_log(out, now, state, tgt):
    log = json.loads(LOGF.read_text()) if LOGF.exists() else {"days": {}}; days = log["days"]; today, tg = now.strftime("%Y-%m-%d"), tgt.strftime("%Y-%m-%d")
    blank = lambda: {"signals": [], "watchlist": [], "summary": {}}
    wl = [{k: w[k] for k in ("symbol", "direction", "score", "status", "trigger", "prev_close")} for w in out["watchlist"][:15]]
    dd = days.setdefault(tg, blank())
    if state != "open" or not dd["watchlist"]: dd["watchlist"] = wl                 # during the session keep the morning list
    if state in ("open", "post_close"):
        td = days.setdefault(today, blank()); seen = {(x["symbol"], x["direction"], x["confirm_time"]) for x in td["signals"]}
        if state == "open":
            for r in out["candidates"]:
                m = r["m5"]
                if m and m.get("ready") and r["status"] != "Reject" and (r["symbol"], r["direction"], m["confirm_time"]) not in seen:
                    o = r["option"]; td["signals"].append({"time": now.strftime("%H:%M"), "symbol": r["symbol"], "direction": r["direction"], "grade": m.get("grade"), "score": r["score"], "status": r["status"],
                        "entry": m["entry"], "sl": m["sl"], "t1": m["t1"], "t2": m["t2"], "confirm_time": m["confirm_time"], "slot": r.get("slot"),
                        "option": {k: o.get(k) for k in ("expiry", "strike", "moneyness", "premium", "bid", "ask", "delta", "theta", "iv", "spread_pct", "oi", "volume", "rating", "prem_sl", "prem_t1", "prem_t2", "prem_risk_pct")} if o.get("ok") else None})
            # every confirmation candle seen today among the deep-checked stocks - tradable or not - so the Daily report can count them morning to evening
            cf = td.setdefault("confs", []); ck = {(x["symbol"], x["direction"], x["confirm_time"]): x for x in cf}; tag = now.strftime("%d %b")
            for r in out["candidates"]:
                m = r["m5"]
                if not (m and m.get("confirm_time") and str(m["confirm_time"]).startswith(tag)): continue
                key = (r["symbol"], r["direction"], m["confirm_time"]); tradable = bool(m.get("ready") and r["status"] != "Reject")
                why = "" if tradable else (r["hard_rejects"][0] if r.get("hard_rejects") else (m.get("note") or m.get("setup") or ""))[:140]
                if key in ck: ck[key]["tradable"] = ck[key]["tradable"] or tradable; ck[key]["state"] = m.get("setup"); ck[key]["why"] = "" if ck[key]["tradable"] else why; continue
                cf.append({"time": now.strftime("%H:%M"), "symbol": r["symbol"], "direction": r["direction"], "confirm_time": m["confirm_time"], "grade": m.get("grade"), "passed": m.get("passed"),
                           "state": m.get("setup"), "tradable": tradable, "why": why, "score": r["score"]})
        cl = [p for p in out["positions"]["closed"] if str(p.get("closed", "")).startswith(today)]
        td["summary"] = {"market": out["market"]["bias"], "scanned": out["scanned"], "signals": len(td["signals"]), "grade_a": sum(x["grade"] == "A" for x in td["signals"]), "grade_b": sum(x["grade"] == "B" for x in td["signals"]),
                         "open_positions": len(out["positions"]["open"]), "confirmations": len(td.get("confs", [])), "tradable": sum(bool(x["tradable"]) for x in td.get("confs", [])), "closed_today": len(cl), "closed_pnl_pct": round(sum(p.get("pnl_pct", 0) for p in cl), 2), "updated": now.strftime("%H:%M"), "state": state}
    for k in sorted(days)[:-20]: days.pop(k)
    LOGF.parent.mkdir(exist_ok=True); LOGF.write_text(json.dumps(log, default=str)); return {k: days[k] for k in sorted(days)[-12:]}

# ---------------- scan ----------------
def build(prov, uni, now, pos, state="open"):
    ex = ThreadPoolExecutor(max_workers=4); live = prov.name == "dhan_live"
    def daily(i):                       # daily candles change once a day -> fetched once, then served from memory in the live loop
        key = (now.date(), now.hour * 60 + now.minute >= 15 * 60 + 35); hit = DAILY.get(i["sym"])
        if hit and hit[0] == key: return i["sym"], hit[1]
        d = prov.candles(i, "D")
        if len(d) and live and key[1]: d = with_today(prov, i, d, now)      # after close: make sure TODAY's bar exists (builds it from 5m if the daily API lags)
        if len(d): DAILY[i["sym"]] = (key, d)
        return i["sym"], d
    lt = prov.ltp(list(uni.values())); fd = {}
    for sym, d in ex.map(daily, uni.values()):
        i = uni[sym]; px = lt.get((i["seg"], i["id"])) or (float(d["close"].iloc[-1]) if len(d) else None)
        f = daily_features(sym, d, float(px), now) if px and len(d) else None
        if f: fd[sym] = f
    market = {s: stage1(fd[s]) for s in INDICES if s in fd}; nb = [m["bias"] for m in market.values()]
    mkt = "BULLISH" if nb.count("BULLISH") >= 2 else ("BEARISH" if nb.count("BEARISH") >= 2 else "NEUTRAL")
    nret = fd["NIFTY"]["ret10"] if "NIFTY" in fd else 0.0; nr5 = fd["NIFTY"]["ret5"] if "NIFTY" in fd else 0.0; sect = {}
    for sec, syms in SECTORS.items():                       # sector strength = breadth of its F&O stocks (no sector-index feed needed)
        m = [fd[s] for s in syms.split() if s in fd]
        if len(m) < 3: continue
        up = float(np.mean([x["px"] > x["e21"] for x in m])); rel = float(np.mean([x["ret5"] for x in m])) - nr5
        sect[sec] = {"breadth_pct": round(up * 100), "rel5d_pct": round(rel * 100, 2), "n": len(m), "bias": "CE" if up >= .6 and rel > 0 else ("PE" if up <= .4 and rel < 0 else "NEUTRAL")}
    pre = sorted(((sum(bd.values()), s, dr, why, bd) for s in fd if s not in INDICES for dr, why, bd in [stage2_prelim(fd[s], sect.get(SECTOR_OF.get(s, ""), {}).get("bias"), nret)]), key=lambda x: (-x[0], x[1]))
    held = {x["symbol"] for x in pos["open"]}; short = [p for p in pre if p[0] >= 45][:SHORTLIST]; short += [p for p in pre if p[1] in held and p not in short]
    events = json.loads(Path("data/events.json").read_text()) if Path("data/events.json").exists() else {}    # {"SYMBOL": "YYYY-MM-DD"} results/events you maintain
    wl = []      # pre-market watchlist: previous completed day's close vs TODAY's CPR (built from yesterday's H/L/C) + weekly CPR, no 5m confirmation needed
    for s, f in fd.items():
        if s in INDICES: continue
        g = {**f, "px": f["last_close"]}; dr, why, bd = stage2_prelim(g, sect.get(SECTOR_OF.get(s, ""), {}).get("bias"), nret); ce = dr == "CE"
        sc = round(sum(bd.values()) / 80 * 100); rej = [why] if why else []        # 80 = max without 1-hour and option-liquidity points
        if wide(g["dcpr"]) and g["dcpr"]["bc"] <= g["px"] <= g["dcpr"]["tc"]: rej.append("Trapped inside wide Daily CPR")
        if wide(g["wk"]) and g["wk"]["bc"] <= g["px"] <= g["wk"]["tc"]: rej.append("Trapped inside wide Weekly CPR")
        mn, mp = next_level(g, dr, True); nn, npz = next_level(g, dr)
        if mp is not None and abs(mp - g["px"]) < ROOM_ATR * g["atr"]: rej.append(f"No room: {mn} {mp:.2f} is within {ROOM_ATR} daily ATR")
        ev = events.get(s)
        if ev and 0 <= (datetime.strptime(ev, "%Y-%m-%d").date() - now.date()).days <= 4: rej.append(f"Event/results on {ev}")
        if rej: continue
        wl.append({"symbol": s, "sector": SECTOR_OF.get(s, "Other"), "direction": dr, "score": sc, "status": "Strong" if sc >= 80 else ("Watch" if sc >= 70 else "Low"), "prev_close": round(g["px"], 2),
                   "trigger": g["dcpr"]["tc" if ce else "bc"], "weekly_level": g["wk"]["tc" if ce else "bc"], "daily_cpr": g["dcpr"], "weekly_cpr": g["wk"], "cpr_type": "narrow" if g["dcpr"]["width_pct"] <= 0.35 else ("wide" if wide(g["dcpr"]) else "normal"),
                   "next_level": {"name": nn, "price": npz}, "breakdown": {k: v for k, v in bd.items() if k not in ("h1_structure", "option_liquidity")}})
    wl = sorted([w for w in wl if w["status"] != "Low"], key=lambda w: -w["score"])[:40]
    def opt_for(s, dr, px, risk, ready):
        hit = OPT.get((s, dr))
        if hit and time.time() - hit[0] < (120 if ready else 1800): return hit[1]
        r = prov.option_liquidity(uni[s], dr, px, risk); OPT[(s, dr)] = (time.time(), r); return r
    def deep(p):
        return p, prov.candles(uni[p[1]], "60"), prov.candles(uni[p[1]], "5")
    res = []
    for (sc, s, dr, why, bd), h1, m5 in ex.map(deep, short):
        f = fd[s]; px = float(m5["close"].iloc[-1]) if len(m5) else f["px"]; f = {**f, "px": px}
        pts, h1i = h1_score(h1, dr); bd["h1_structure"] = int(pts); m5s = m5_setup(m5, f, dr, now=now) if len(m5) else None
        liq = opt_for(s, dr, px, (m5s or {}).get("risk"), bool(m5s and m5s.get("ready"))) if (state == "open" and sc + pts >= 55 and not why) else {"ok": False, "unchecked": True, "why": "Option chain is checked only during market hours" if state != "open" else "Option liquidity not checked (failed score/direction gate)"}
        bd["option_liquidity"] = 10 if liq.get("ok") else 0; total = int(sum(bd.values())); rej = [why] if why else []
        _sb = sect.get(SECTOR_OF.get(s, ""), {})       # v3.4: the SECTOR decides the side (CE only if the sector is not bearish, PE only if it is not bullish); the 3 indices are information only
        if _sb.get("bias") == ("PE" if dr == "CE" else "CE"): rej.append(f"Sector against {dr}: {SECTOR_OF.get(s)} is {'bearish' if dr == 'CE' else 'bullish'} ({_sb.get('breadth_pct')}% of its stocks above the 21-day average, {_sb.get('rel5d_pct')}% vs NIFTY over 5 days)")
        if wide(f["dcpr"]) and f["dcpr"]["bc"] <= px <= f["dcpr"]["tc"]: rej.append("Trapped inside wide Daily CPR")
        if wide(f["wk"]) and f["wk"]["bc"] <= px <= f["wk"]["tc"]: rej.append("Trapped inside wide Weekly CPR")
        ln, lp = next_level(f, dr); mn, mp = next_level(f, dr, True)
        need = m5s["risk"] if (m5s and m5s.get("risk")) else ROOM_ATR * f["atr"]       # with a setup: room must cover at least 1R (the stop distance)
        if mp is not None and abs(mp - px) < need: rej.append(f"No room: {mn} {mp:.2f} is only {abs(mp - px):.2f} away (need {need:.2f})")
        if not liq.get("ok") and not liq.get("unchecked"): rej.append(liq.get("why") or "Poor option liquidity")
        ev = events.get(s)
        if ev and 0 <= (datetime.strptime(ev, "%Y-%m-%d").date() - now.date()).days <= 4: rej.append(f"Event/results on {ev}")
        res.append({"symbol": s, "sector": SECTOR_OF.get(s, "Other"), "direction": dr, "score": total, "status": "Reject" if (rej or total < 70) else ("Strong" if total >= 80 else "Watch"),
                    "hard_rejects": rej, "price": round(px, 2), "breakdown": {k: {"pts": v, "max": MAXPTS[k]} for k, v in bd.items()}, "weekly_cpr": f["wk"], "daily_cpr": f["dcpr"],
                    "monthly_cpr": f["mo"], "daily": {"ema21": round(f["e21"], 2), "ema50": round(f["e50"], 2), "rsi": round(f["rsi"], 1), "adx": round(f["adx"], 1), "adx_rising": f["adx_up"],
                    "supertrend": f["st"], "atr": round(f["atr"], 2)}, "h1": h1i, "m5": m5s, "option": liq, "next_level": {"name": ln, "price": lp}})
    lv = {r["symbol"]: r for r in res}
    for w in wl:
        r = lv.get(w["symbol"]); m5s = r and r["m5"]; w["live_state"] = "Waiting for today's 5m bars" if (m5s and (m5s.get("bar_time") or "")[:10] != now.strftime("%Y-%m-%d")) else ((m5s["setup"] + (" - READY" if m5s["ready"] else "")) if m5s else "not deep-checked"); w["live_price"] = r["price"] if r else None
    res.sort(key=lambda r: ({"Strong": 0, "Watch": 1, "Reject": 2}[r["status"]], -r["score"]))
    pos = manage(pos, res, fd, prov, uni, now); slots = MAX_POS - len(pos["open"]); held = {x["symbol"] for x in pos["open"]}
    for r in res:
        m5s = r["m5"]
        if m5s and m5s["ready"] and r["status"] != "Reject" and r["symbol"] not in held:
            r["slot"] = "OPEN" if slots > 0 else "QUEUE"
            if state == "open" and slots > 0 and now.hour * 60 + now.minute < 15 * 60 + 10:
                pos["open"].append({"symbol": r["symbol"], "direction": r["direction"], "entry": m5s["entry"], "sl": m5s["sl"], "t1": m5s["t1"], "t2": m5s["t2"], "score": r["score"],
                                    "opened": now.strftime("%Y-%m-%d %H:%M"), "grade": m5s.get("grade"), "alerts": [], "price": r["price"], "pnl_pct": 0.0, "days": 1}); slots -= 1
    try:                                                    # Breakouts tab (docs/index.html): same daily candles, no extra API calls; must never stop the swing scan
        import breakout_scanner
        bo = breakout_scanner.build({s: completed_daily(DAILY[s][1], now) for s in fd if s not in INDICES}, {s: f["px"] for s, f in fd.items()}, SECTOR_OF, now, target_session(now, state))
    except Exception as e: print("[breakouts] skipped:", repr(e)); bo = None
    try:                                                              # daily swing setups for the Options Radar tab (same daily candles, no extra requests)
        import live_setups
        sw = live_setups.swing_live({s: completed_daily(DAILY[s][1], now) for s in fd if s not in INDICES}, {s: f["px"] for s, f in fd.items()}, target_session(now, state))
    except Exception as e: print("[swing setups] skipped:", repr(e)); sw = None
    try:
        import trend_live
        dctx = trend_live.daily_ctx({s: completed_daily(DAILY[s][1], now) for s in fd if s not in INDICES})
    except Exception as e: print("[daily ctx] skipped:", repr(e)); dctx = None
    try:                                                              # "Tomorrow" tab: support and resistance from monthly, weekly and daily CPR
        import levels
        tg_ = target_session(now, state); levels.build({s: completed_daily(DAILY[s][1], now) for s in fd}, SECTOR_OF, now, tg_.date() if hasattr(tg_, "date") else tg_, wl)
    except Exception as e: print("[levels] skipped:", repr(e))
    return {"daily_ctx": dctx, "swing_setups": sw, "breakouts": bo, "market": {"bias": mkt, "indices": market}, "sectors": sect, "universe": len(uni) - len(INDICES), "scanned": len(fd) - len(market), "shortlist": len(short), "candidates": res, "watchlist": wl, "positions": pos}

def manage(pos, res, fd, prov, uni, now):          # Stage 4 exits from the PDF table
    by = {r["symbol"]: r for r in res}; keep = []
    for p in pos["open"]:
        r, f = by.get(p["symbol"]), fd.get(p["symbol"]); ce = p["direction"] == "CE"; s = 1 if ce else -1
        if not r or not f: keep.append(p); continue
        m5 = prov.candles(uni[p["symbol"]], "5"); m5 = m5[m5["datetime"] > pd.Timestamp(p["opened"]).tz_localize(IST) - timedelta(minutes=1)] if len(m5) else m5
        px = r["price"]; days = int(m5["datetime"].dt.date.nunique()) if len(m5) else 1; al, st = [], None
        bar_close = float(m5["close"].iloc[-1]) if len(m5) else px                    # exits are judged on COMPLETED 5-minute candles only, never on a live tick
        session_over = now.hour * 60 + now.minute >= 15 * 60 + 25
        if len(m5) and ((m5["low"].min() <= p["sl"]) if ce else (m5["high"].max() >= p["sl"])): st = "Stop-loss hit"
        elif days > MAX_DAYS or (days == MAX_DAYS and session_over): st = f"Maximum {MAX_DAYS} trading days completed"
        elif (bar_close < f["wk"]["tc"]) if ce else (bar_close > f["wk"]["bc"]): st = "Weekly CPR structure failed (5m close)"
        if (px >= p["t1"]) if ce else (px <= p["t1"]): al.append("1:2 RR reached - consider booking profit")
        if (px >= p["t2"]) if ce else (px <= p["t2"]): al.append("1:3 RR reached")
        nl = r["next_level"]
        if nl["price"] and abs(nl["price"] - px) < 0.25 * f["atr"]: al.append(f"Near {nl['name']} - book partial")
        if r["h1"].get("supertrend") == (-1 if ce else 1): al.append("Opposite 1-hour Supertrend - review exit")
        if now.hour * 60 + now.minute >= 15 * 60 + 10 and f["dcpr"]["bc"] <= px <= f["dcpr"]["tc"]: al.append("Daily close back inside CPR - review/exit")
        if st == "Stop-loss hit": px = p["sl"]          # book the loss at the stop, not at the latest close
        p.update(price=px, pnl_pct=round((px - p["entry"]) / p["entry"] * 100 * s, 2), days=days, alerts=al)
        if st: p.update(exit_reason=st, closed=now.strftime("%Y-%m-%d %H:%M")); pos["closed"].append(p)
        else: keep.append(p)
    pos["open"], pos["closed"] = keep, pos["closed"][-60:]; return pos


PUBLISH_FILES = ["data/cpr_swing_scanner.json", "data/cpr_swing_positions.json", "data/cpr_swing_day_log.json", "docs/cpr_swing_scanner.json",
                 "docs/cpr_mix.json", "docs/mix_s1_cpr_trades.csv", "docs/mix_s2_cpr_trades.csv", "docs/cpr_alone_trades.csv", "data/cpr_alone_1y.json", "data/symbol_files.json", "docs/board/levels.json"]


def refresh_mix(run):
    """Rebuild the S1+CPR / S2+CPR / CPR-alone paper tabs from the latest docs/data.json (the S1/S2 engine commits it every 5 minutes)."""
    try:
        import cpr_mix_builder; cpr_mix_builder.build(verbose=False)
    except Exception as e: print("[mix] skipped:", repr(e))


def _clean(files):
    """Never commit a broken file: a git conflict marker or bad JSON is replaced by the last committed copy.
    (2026-12-21 12:37 IST: an autostash conflict wrote '<<<<<<< Updated upstream' into 4 files; the CPR swing page and the
    70%+ Strong tab then stopped updating for the rest of the day.)"""
    for f in files:
        p = Path(f)
        if not p.exists(): continue
        t = p.read_text(errors="ignore"); bad = "<<<<<<< " in t or "\n>>>>>>> " in t
        if not bad and f.endswith(".json"):
            try: json.loads(t)
            except Exception: bad = True
        if bad:
            print("[GIT] broken file restored from last commit:", f)
            subprocess.run(["git", "checkout", "HEAD", "--", f], check=False)


def publish():
    run = lambda *a: subprocess.run(list(a), check=False).returncode
    run("git", "config", "user.name", "github-actions[bot]"); run("git", "config", "user.email", "41898282+github-actions[bot]@users.noreply.github.com")
    own = PUBLISH_FILES[:4] + ["docs/board/levels.json"]     # every tracked file the scan itself writes: one left out makes "git pull --rebase" refuse, and the scan is lost
    _clean(own); run("git", "add", "-f", *own)
    if run("git", "diff", "--staged", "--quiet"): run("git", "commit", "-m", "chore(cpr-swing): live update")
    # commit first, then pull: no autostash, so no conflict markers. In a rebase "-X theirs" keeps OUR fresh scan.
    if run("git", "pull", "--rebase", "-X", "theirs") != 0: run("git", "rebase", "--abort"); run("git", "reset", "--hard", "origin/main"); return
    refresh_mix(run); _clean(PUBLISH_FILES); run("git", "add", "-f", *PUBLISH_FILES)
    if run("git", "diff", "--staged", "--quiet"): run("git", "commit", "-m", "chore(cpr-swing): mix update")
    for _ in range(3):
        if run("git", "push") == 0: break
        if run("git", "pull", "--rebase", "-X", "theirs") != 0: run("git", "rebase", "--abort")
        time.sleep(3)

def run_once(a):
    if a.source == "dhan":
        if not (CID and TOK): raise SystemExit("DHAN_CLIENT_ID / DHAN_ACCESS_TOKEN missing - refusing to publish placeholder data")
        now = datetime.now(IST); prov, uni = Dhan(), load_universe()
    else: now = IST.localize(datetime.strptime(a.asof, "%Y-%m-%d %H:%M")); prov, uni = Cache(a.cache, now), json.loads(Path(a.universe).read_text())
    state = session_state(now); tgt = target_session(now, state); STATS.update(calls=0, fail=0, http429=0)
    pf = Path("data/cpr_swing_positions.json"); pos = json.loads(pf.read_text()) if pf.exists() else {"open": [], "closed": []}
    out = build(prov, uni, now, pos, state)
    out.update(generated_at_utc=datetime.now(timezone.utc).isoformat(), generated_at_ist=datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S"), asof_ist=now.strftime("%Y-%m-%d %H:%M"),
               mode=a.mode, data_source=prov.name, holding_window_days="1-3", max_positions=MAX_POS, state=state, watchlist_for=tgt.strftime("%Y-%m-%d"), diagnostics=dict(STATS))
    dst = [Path(a.out), Path("docs/cpr_swing_scanner.json")]
    if out["scanned"] < max(10, 0.4 * out["universe"]):          # bad scan (API trouble): keep the last good file, never publish an empty page
        old = next((json.loads(f.read_text()) for f in dst if f.exists()), None)
        err = {"at": out["generated_at_ist"], "scanned": out["scanned"], "universe": out["universe"], **STATS}
        print("[ERR] scan incomplete:", err)
        if old and old.get("scanned", 0) >= 10: old["last_error"] = err; [f.write_text(json.dumps(old, default=str)) for f in dst if f.parent.exists()]; return old
        out["last_error"] = err
    else: out["history"] = update_log(out, now, state, tgt)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path("docs").mkdir(exist_ok=True)
    for f in dst: f.write_text(json.dumps(out, default=str))
    pf.write_text(json.dumps(out["positions"], indent=1, default=str))
    print(f"[{out['generated_at_ist']}] {state} scanned={out['scanned']}/{out['universe']} shortlist={out['shortlist']} market={out['market']['bias']} open={len(out['positions']['open'])} api={STATS}"); return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="live"); ap.add_argument("--out", default="data/cpr_swing_scanner.json")
    ap.add_argument("--loop", action="store_true", help="re-scan after every 5-min bar close; after 15:35 IST builds the next-day watchlist, then exits ~16:05"); ap.add_argument("--max-min", type=int, default=215)
    ap.add_argument("--source", default="dhan", choices=["dhan", "cache"]); ap.add_argument("--cache", default="data/cache_5m"); ap.add_argument("--universe"); ap.add_argument("--asof")
    a = ap.parse_args()
    if not a.loop: run_once(a); return
    end = time.time() + a.max_min * 60
    while time.time() < end:
        n = datetime.now(IST); mins = n.hour * 60 + n.minute
        if n.weekday() > 4 or mins > 16 * 60 + 5: print("Market closed - exiting"); break
        if mins >= 8 * 60 + 40:
            try: run_once(a); publish()
            except SystemExit: raise
            except Exception as e: print("[ERR]", e)
        step = 5 if mins < 15 * 60 + 35 else 10                              # after the close: a few end-of-day refreshes only
        nxt = (n + timedelta(minutes=step - n.minute % step)).replace(second=8, microsecond=0)
        time.sleep(max(20, (nxt - datetime.now(IST)).total_seconds()))

if __name__ == "__main__": main()
