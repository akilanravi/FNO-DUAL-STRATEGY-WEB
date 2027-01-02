"""NIFTY 50 option-buying algo. PAPER ONLY: this file contains no order-placing code.

1 Day check   No trade if yesterday's India VIX closed below 11.25, or below 11.75 when weekly and daily CPR are both ascending.
2 Three candles (first choice)  Three 15-minute candles of one colour today, close on the same side of daily CPR, ADX(14) below 20.
                                Green = CE, red = PE. Entry 10:00 to 14:30.
3 EMA cross (second choice)     EMA 9 crosses EMA 21 on 5 minutes. Up = CE, down = PE. Entry 10:30 to 14:30,
                                only until a three-candle signal has come that day, and only when ADX(14) on 5 minutes is 25 or more.
4 Exit        On NIFTY: first stop 0.25%. After 0.3% in favour the stop trails 3 x ATR(14) of 5-minute candles behind the best price.
              It only moves in favour. Otherwise out at 15:15. One trade at a time. Strike 50 points in the money, nearest weekly expiry.

Paper trades 1 lot (65), 5 lots until 1 January 2027, at the real Dhan bid and ask: bought at the ask, sold at the bid.
Started by scripts/timetable.py at 09:40 IST (workflow nifty_algo.yml). The state is docs/nifty_algo_live.json, which is also what the page shows,
so a new job continues the day, including an open trade. Backtest trades: docs/nifty_algo_bt.json (real Dhan premiums).
  python nifty_algo.py            today's paper trading, no git
  python nifty_algo.py --push     the same, and publishes docs/nifty_algo_live.json
  python nifty_algo.py --check    connection test only"""
import csv, json, os, subprocess, sys, threading, time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

LOTS = 1
EMA_ADX = 25                                # an EMA cross counts only with this 5-minute ADX(14) or more
ITM = 50                                    # points in the money: CE strike = ATM - 50, PE strike = ATM + 50
SL, TRIGGER, ATR_X = 0.25, 0.30, 3.0         # percent of NIFTY from the entry price; trail distance in ATRs
VIX_MIN, VIX_MIN_ASC = 11.25, 11.75
LOT = 65                                    # check the contract when NSE changes it
FIRST, FIRST_EMA, LAST, SQUARE_OFF = "10:00", "10:30", "14:30", "15:15"
POLL = 5                                    # seconds; Dhan allows one option-chain call every 3 seconds
API = "https://api.dhan.co/v2/"
IST = timezone(timedelta(hours=5, minutes=30))
LIVE = Path(__file__).resolve().parent / "docs" / "nifty_algo_live.json"
PUSH = "--push" in sys.argv


class AccessError(RuntimeError):
    pass


def now():
    return datetime.now(IST).replace(tzinfo=None)


def hm():
    return f"{now():%H:%M}"


def sleep(s):
    time.sleep(s)


def log(*a):
    print(f"{now():%H:%M:%S}", *a, flush=True)


def post(path, body):
    """Returns the JSON answer, or None if this try failed. A bad token stops the program."""
    h = {"access-token": os.environ.get("DHAN_ACCESS_TOKEN", "").strip(), "client-id": os.environ.get("DHAN_CLIENT_ID", "").strip()}
    if not all(h.values()):
        raise AccessError("Set DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN first.")
    for k in range(5):                      # the scanners of this repo share Dhan's request limit
        try:
            r = requests.post(API + path, json=body, headers=h, timeout=10)
        except requests.RequestException as e:
            log("network problem:", type(e).__name__)
            return None
        if r.status_code != 429 and "DH-904" not in r.text:
            break
        time.sleep(.7 + .5 * k)
    if r.status_code in (401, 403) or (r.status_code != 200 and any(c in r.text for c in ("DH-901", "DH-902", '"807"', '"808"', '"809"', "oken"))):
        raise AccessError(f"Dhan refused the token (HTTP {r.status_code}). Update DHAN_ACCESS_TOKEN in GitHub secrets, or check the Data API plan.")
    if r.status_code != 200:
        log(f"Dhan answered HTTP {r.status_code} for {path}")
        return None
    return r.json()


# ---------- market data ----------
def candles():
    """Finished 1-minute NIFTY candles, last 25 days."""
    t = now()
    j = post("charts/intraday", {"securityId": "13", "exchangeSegment": "IDX_I", "instrument": "INDEX", "interval": "1", "oi": False,
                                 "fromDate": f"{t - timedelta(days=25):%Y-%m-%d} 09:15:00", "toDate": f"{t:%Y-%m-%d} 15:30:00"})
    if not j or not j.get("timestamp"):
        return None
    d = pd.DataFrame({k: j[k] for k in ("open", "high", "low", "close")})
    d["t"] = pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert("Asia/Kolkata").tz_localize(None).floor("min")
    d["m"] = d.t.dt.hour * 60 + d.t.dt.minute - 555
    d = d[(d.m >= 0) & (d.m < 375) & (d.t < t.replace(second=0, microsecond=0))]
    return d.drop_duplicates("t").sort_values("t").reset_index(drop=True)


def expiry():
    j = post("optionchain/expirylist", {"UnderlyingScrip": 13, "UnderlyingSeg": "IDX_I"})
    e = sorted(x for x in (j or {}).get("data", []) if x >= f"{now():%Y-%m-%d}")
    return e[0] if e else None


def chain(exp):
    """(spot, {(strike, 'CE'|'PE'): (bid, ask, security id)}) or None."""
    j = post("optionchain", {"UnderlyingScrip": 13, "UnderlyingSeg": "IDX_I", "Expiry": exp})
    d = (j or {}).get("data") or {}
    if not d.get("oc") or not d.get("last_price"):
        return None
    q = {}
    for k, legs in d["oc"].items():
        for side in ("ce", "pe"):
            x = legs.get(side) or {}
            b, a = float(x.get("top_bid_price") or 0), float(x.get("top_ask_price") or 0)
            if b > 0 and a > 0:
                q[(int(float(k)), side.upper())] = (b, a, x.get("security_id"))
    return float(d["last_price"]), q


def quote(pos):
    """(NIFTY, bid) of the open trade in one call, or None."""
    sid = pos.get("sid")
    if sid:
        d = (post("marketfeed/quote", {"IDX_I": [13], "NSE_FNO": [int(sid)]}) or {}).get("data") or {}
        spot = ((d.get("IDX_I") or {}).get("13") or {}).get("last_price")
        buy = (((d.get("NSE_FNO") or {}).get(str(sid)) or {}).get("depth") or {}).get("buy") or []
        if spot and buy and float(buy[0].get("price") or 0) > 0:
            return float(spot), float(buy[0]["price"])
    c = chain(pos["exp"])
    q = c and c[1].get((pos["strike"], pos["side"]))
    return (c[0], q[0]) if q else None


def vix_id():
    """India VIX id from Dhan's own index list; 21 if the list cannot be read. The value is checked later."""
    h = {"access-token": os.environ.get("DHAN_ACCESS_TOKEN", "").strip(), "client-id": os.environ.get("DHAN_CLIENT_ID", "").strip()}
    try:
        r = requests.get(API + "instrument/IDX_I", headers=h, timeout=20)
        rows = list(csv.DictReader(r.text.splitlines())) if r.status_code == 200 else []
    except requests.RequestException:
        rows = []
    for x in rows:
        if any(str(v).strip().upper() in ("INDIA VIX", "INDIAVIX") for v in x.values()):
            for k, v in x.items():
                if k and k.upper().replace("_", "").endswith("SECURITYID") and str(v).strip().isdigit():
                    return str(v).strip()
    return "21"


def daily(sec):
    """Finished daily candles before today, last 45 days."""
    t = now()
    j = post("charts/historical", {"securityId": sec, "exchangeSegment": "IDX_I", "instrument": "INDEX", "expiryCode": 0, "oi": False,
                                   "fromDate": f"{t - timedelta(days=45):%Y-%m-%d}", "toDate": f"{t + timedelta(days=1):%Y-%m-%d}"})
    if not j or not j.get("timestamp"):
        return None
    d = pd.DataFrame({k: j[k] for k in ("open", "high", "low", "close")})
    d["day"] = pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert("Asia/Kolkata").date
    return d[d.day < t.date()].drop_duplicates("day").sort_values("day").reset_index(drop=True)


def cpr(h, l, c):
    p, b = (h + l + c) / 3, (h + l) / 2
    return max(b, 2 * p - b), min(b, 2 * p - b)


def place(new, old):
    if new[0] > old[0] and new[1] > old[1]:
        return "ascending"
    if new[0] < old[0] and new[1] < old[1]:
        return "descending"
    return "inside" if new[0] <= old[0] and new[1] >= old[1] else "outside"


def day_check(vix=None):
    """(may we trade today, facts), or None if the data could not be read."""
    d, c = daily("13"), candles()
    if d is None or c is None or len(d) < 15:
        return None
    n = c.groupby(c.t.dt.date).size()                      # leave out short sessions such as Muhurat trading
    d = d[~d.day.isin([x for x in n.index if n[x] < 300])]
    v = d.iloc[-1], d.iloc[-2]
    day = place(cpr(v[0].high, v[0].low, v[0].close), cpr(v[1].high, v[1].low, v[1].close))
    monday = lambda x: x - timedelta(days=x.weekday())
    w = d.assign(w=d.day.map(monday)).groupby("w").agg(h=("high", "max"), l=("low", "min"), c=("close", "last"))
    w = w[w.index < monday(now().date())].tail(2)
    week = place(cpr(*w.iloc[1]), cpr(*w.iloc[0]))
    if vix is None:
        x = daily(vix_id())
        if x is None or x.empty or x.day.iloc[-1] < d.day.iloc[-1]:
            return None
        vix = float(x.close.iloc[-1])
    if not 5 < vix < 100:                                  # not a VIX value: wrong id or wrong input
        return None
    ok = not (vix < VIX_MIN or (week == day == "ascending" and vix < VIX_MIN_ASC))
    return ok, {"vix": round(vix, 2), "weekly_cpr": week, "daily_cpr": day, "best_day": vix >= 14, "last_day": str(d.day.iloc[-1])}


# ---------- signal (same maths as the five-year study) ----------
def signal(d):
    """Side and facts for the last CLOSED 15-minute candle. side is 'CE', 'PE' or None."""
    d = d.assign(day=d.t.dt.date, b=d.m // 15)
    n = d.groupby("day").size()
    today = d.day.iloc[-1]
    d = d[d.day.isin([x for x in n.index if n[x] >= 300 or x == today])]
    old = d[d.day < today]
    if old.empty:
        return None, {"why": "no earlier day"}
    p = old[old.day == old.day.iloc[-1]]
    hi, lo, cl = p.high.max(), p.low.min(), p.close.iloc[-1]
    pivot, bc = (hi + lo + cl) / 3, (hi + lo) / 2
    top, bot = max(bc, 2 * pivot - bc), min(bc, 2 * pivot - bc)
    x = d.groupby(["day", "b"]).agg(o=("open", "first"), h=("high", "max"), l=("low", "min"), c=("close", "last"), last=("m", "max")).reset_index()
    if x["last"].iloc[-1] % 15 != 14:                      # candle still forming
        x = x.iloc[:-1]
    pc, rma = x.c.shift(1), lambda s: s.ewm(alpha=1 / 14, adjust=False).mean()
    tr = pd.concat([x.h - x.l, (x.h - pc).abs(), (x.l - pc).abs()], axis=1).max(axis=1)
    up, dn = x.h.diff(), -x.l.diff()
    a = rma(tr)
    pdi, ndi = rma(up.where((up > dn) & (up > 0), 0.0)) / a, rma(dn.where((dn > up) & (dn > 0), 0.0)) / a
    adx = float(rma((100 * (pdi - ndi).abs() / (pdi + ndi)).fillna(0)).iloc[-1])
    k = x[x.day == today]
    f = {"adx": round(adx, 1), "cpr_top": round(float(top), 1), "cpr_bottom": round(float(bot), 1)}
    if len(k) < 3:
        return None, {**f, "why": "fewer than 3 candles today"}
    z, c = k.tail(3), float(k.c.iloc[-1])
    f["close"], f["candle_end"] = c, int(k["last"].iloc[-1]) + 1
    side = "CE" if (z.c > z.o).all() else "PE" if (z.c < z.o).all() else None
    if side is None:
        return None, {**f, "why": "colours are mixed"}
    if (side == "CE" and c <= top) or (side == "PE" and c >= bot):
        return None, {**f, "why": "wrong side of CPR"}
    if adx >= 20:
        return None, {**f, "why": "ADX is 20 or more"}
    return side, f


def ema_cross(d):
    """'CE' or 'PE' if EMA 9 crossed EMA 21 on the last CLOSED 5-minute candle."""
    n = d.groupby(d.t.dt.date).size()
    d = d[d.t.dt.date.isin([x for x in n.index if n[x] >= 300 or x == d.t.iloc[-1].date()])]
    x = d.assign(day=d.t.dt.date, b=d.m // 5).groupby(["day", "b"]).agg(c=("close", "last"), last=("m", "max"))
    if x["last"].iloc[-1] % 5 != 4:
        x = x.iloc[:-1]
    g = x.c.ewm(span=9, adjust=False).mean() - x.c.ewm(span=21, adjust=False).mean()
    a, b = g.iloc[-2], g.iloc[-1]
    return "CE" if b > 0 and a <= 0 else "PE" if b < 0 and a >= 0 else None


def adx5(d):
    """ADX(14) of the closed 5-minute candles."""
    n = d.groupby(d.t.dt.date).size()
    d = d[d.t.dt.date.isin([x for x in n.index if n[x] >= 300 or x == d.t.iloc[-1].date()])]
    x = d.assign(day=d.t.dt.date, b=d.m // 5).groupby(["day", "b"]).agg(h=("high", "max"), l=("low", "min"), c=("close", "last"), last=("m", "max"))
    if x["last"].iloc[-1] % 5 != 4:
        x = x.iloc[:-1]
    pc, rma = x.c.shift(1), lambda s: s.ewm(alpha=1 / 14, adjust=False).mean()
    a = rma(pd.concat([x.h - x.l, (x.h - pc).abs(), (x.l - pc).abs()], axis=1).max(axis=1))
    up, dn = x.h.diff(), -x.l.diff()
    pdi, ndi = rma(up.where((up > dn) & (up > 0), 0.0)) / a, rma(dn.where((dn > up) & (dn > 0), 0.0)) / a
    return float(rma((100 * (pdi - ndi).abs() / (pdi + ndi)).fillna(0)).iloc[-1])


def atr5(d):
    """ATR(14) of the closed 5-minute candles."""
    n = d.groupby(d.t.dt.date).size()
    d = d[d.t.dt.date.isin([x for x in n.index if n[x] >= 300 or x == d.t.iloc[-1].date()])]
    x = d.assign(day=d.t.dt.date, b=d.m // 5).groupby(["day", "b"]).agg(h=("high", "max"), l=("low", "min"), c=("close", "last"), last=("m", "max"))
    if x["last"].iloc[-1] % 5 != 4:
        x = x.iloc[:-1]
    pc = x.c.shift(1)
    tr = pd.concat([x.h - x.l, (x.h - pc).abs(), (x.l - pc).abs()], axis=1).max(axis=1)
    return float(tr.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])


# ---------- money ----------
def charges(buy, sell, qty):
    """Rates checked December 2026. Compare with a real contract note."""
    b, s = buy * qty, sell * qty
    exch, sebi = (b + s) * 0.0003553, (b + s) * 1e-6
    return 40 + exch + sebi + s * 0.0015 + b * 0.00003 + 0.18 * (40 + exch + sebi)


def net(pos, bid):
    return (bid - pos["buy"]) * pos["qty"] - charges(pos["buy"], bid, pos["qty"])


# ---------- state, which is also the page's data ----------
_new, _lock, _done, _state = [None], threading.Condition(), [False], [None]


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, timeout=120)


def publisher():
    """Own thread: a slow push never delays a stop. Only the newest state is pushed."""
    while True:
        with _lock:
            while _new[0] is None and not _done[0]:
                _lock.wait()
            text, _new[0] = _new[0], None
            if text is None:
                return
        for k in range(6):
            try:
                git("fetch", "-q", "--depth=1", "origin", "main")
                git("reset", "-q", "--hard", "FETCH_HEAD")
                LIVE.write_text(text)
                git("add", str(LIVE))
                if git("diff", "--staged", "--quiet").returncode == 0:
                    break
                git("commit", "-q", "-m", "chore: NIFTY algo paper trade [skip ci]")
                if git("push", "-q", "origin", "HEAD:main").returncode == 0:
                    break
            except (subprocess.TimeoutExpired, OSError) as e:
                print("push:", type(e).__name__, flush=True)
            time.sleep(4 + 4 * k)


def save(s, publish=True):
    _state[0], s["updated_ist"] = s, f"{now():%Y-%m-%d %H:%M}"
    text = json.dumps(s, separators=(",", ":"))
    if PUSH:
        if publish:
            with _lock:
                _new[0] = text
                _lock.notify()
    else:
        LIVE.write_text(text)


def load():
    day = f"{now():%Y-%m-%d}"
    s = json.loads(LIVE.read_text()) if LIVE.exists() else {"trades": [], "days": []}
    if s.get("day") == day:
        log("continuing today's saved state")
        return s
    if s.get("pos"):
        log("WARNING: the paper trade from", s["day"], "was never closed. It is left out of the results.")
        s["days"].append({"day": s["day"], "n": sum(t["day"] == s["day"] for t in s["trades"]), "net": round(s["done"], 2), "note": "A trade was not closed, because the job stopped"})
    return {"day": day, "seen": "", "ended": False, "check": None, "three": False, "done": 0.0, "pos": None, "msg": "Waiting for the day check", "lots": LOTS, "trades": s["trades"], "days": s["days"]}


def close(s, bid, spot, why):
    p = s["pos"]
    r = net(p, bid)
    s["done"], s["pos"] = s["done"] + r, None
    s["trades"].append({"day": s["day"], "rule": p["rule"], "side": p["side"], "strike": p["strike"], "exp": p["exp"], "in": p["time"], "nifty_in": p["spot"], "buy": p["buy"],
                        "out": f"{now():%H:%M:%S}", "nifty_out": spot, "sell": bid, "qty": p["qty"], "charges": round(charges(p["buy"], bid, p["qty"]), 2), "net": round(r, 2), "why": why})
    s["msg"] = "Waiting for the next signal"
    log(f"SOLD {p['strike']} {p['side']} at {bid}. Net {r:+.0f}. Day {s['done']:+.0f}. {why}")
    save(s)


def manage(s):
    """Price the open trade, move the stop, close it when a rule says so."""
    p = s["pos"]
    c = quote(p)
    if not c:
        return log("no option price this time; trying again")
    spot, bid = c
    up = 1 if p["side"] == "CE" else -1
    p.update(now=bid, nifty=spot, net=round(net(p, bid), 2), at=f"{now():%H:%M}")
    # the best price counts from the next minute on, as in the backtest
    if p["min"] != p["at"]:
        p["min"], p["best"] = p["at"], p["peak"]
    if p["atr"] and (p["best"] - p["spot"]) * up >= p["spot"] * TRIGGER / 100:
        t = p["best"] - up * ATR_X * p["atr"]
        if (t - p["stop"]) * up > 0:
            p["stop"] = round(t, 2)
            if not p["locked"]:
                p["locked"] = True
                log(f"NIFTY was {TRIGGER}% in favour. ATR trail is on, stop {p['stop']}")
                save(s)
    if f"{now():%H:%M}" >= SQUARE_OFF:
        return close(s, bid, spot, "15:15 exit")
    if (spot - p["stop"]) * up <= 0:
        return close(s, bid, spot, "ATR trail" if (p["stop"] - p["spot"]) * up >= 0 else "NIFTY stop")
    p["peak"] = max(p["peak"], spot) if up > 0 else min(p["peak"], spot)


def new_atr(s, slot):
    """Once per closed 5-minute candle while a trade is open. Keeps the old value when Dhan has no new candle yet."""
    d = candles()
    if d is not None and len(d) and d.t.iloc[-1].date() == now().date() and d.m.iloc[-1] >= int(slot) - 1:
        s["pos"]["atr"], s["pos"]["slot"] = round(atr5(d[(d.t.dt.date < now().date()) | (d.m < int(slot))]), 2), slot


def enter(s, side, rule, facts):
    exp = c = None
    for _ in range(5):                      # one lost reply must not cost the trade
        exp = exp or expiry()
        c = chain(exp) if exp else None
        if c:
            break
        sleep(4)
    if not c:
        log("signal found, but no option price after 5 tries. Skipped.")
        return
    spot, q = c
    strike = int(round(spot / 50) * 50) + (-ITM if side == "CE" else ITM)
    if (strike, side) not in q:
        log(f"signal found, but {strike} {side} has no bid and ask. Skipped.")
        return
    bid, ask, sid = q[(strike, side)]
    if ask - bid > max(0.30, ask * 0.01):
        s["msg"] = f"The {hm()} signal was skipped, because the bid/ask gap was too wide ({bid} / {ask})"
        log(s["msg"])
        return
    s["pos"] = {"side": side, "strike": strike, "exp": exp, "sid": sid, "buy": ask, "qty": LOTS * LOT, "rule": rule, "spot": spot, "locked": False, "time": f"{now():%H:%M:%S}", "now": bid, "nifty": spot,
                "stop": round(spot * (1 - SL / 100 if side == "CE" else 1 + SL / 100), 2), "best": spot, "peak": spot, "min": f"{now():%H:%M}", "atr": round(facts.pop("atr"), 2), "slot": s["seen"]}
    s["pos"]["net"], s["pos"]["at"] = round(net(s["pos"], bid), 2), f"{now():%H:%M}"
    s["msg"] = "Trade is open"
    log(f"PAPER BUY {strike} {side} {exp} at {ask}, qty {LOTS * LOT}. {rule}. NIFTY {spot}, {facts}")
    save(s)


def catch_up(s):
    """Started late: find out if a three-candle signal has already come today."""
    t, d = now(), candles()
    if d is None:
        return False
    for slot in range(45, min((t.hour * 60 + t.minute - 555) // 15 * 15, 315), 15):
        s["three"] = s["three"] or bool(signal(d[(d.t.dt.date < t.date()) | (d.m < slot)])[0])
    s["seen"] = "0"
    log("started late. Three-candle signal already seen today:", s["three"])
    return True


def run(vix=None):
    s = _state[0] = load()
    log("PAPER MODE")
    if s["msg"].startswith("Dhan refused"):
        s["msg"] = "Trade is open" if s["pos"] else "Waiting for the next signal" if s["check"] else "Waiting for the day check"
    if s["ended"]:
        return log("today is already finished")
    while s["check"] is None:
        r = day_check(vix)
        if r:
            s["check"] = {"ok": r[0], **r[1]}
            s["msg"] = "Waiting for the first signal" if r[0] else "No trade today"
            save(s)
        elif f"{now():%H:%M}" >= LAST:
            s["msg"] = "India VIX or CPR could not be read, so no trades today"
            save(s)
            return log(s["msg"])
        else:
            log("VIX or CPR not read yet, no trades until it is.")
            sleep(60)
    log("DAY CHECK:", "TRADE ALLOWED" if s["check"]["ok"] else "NO TRADE TODAY", s["check"])
    while s["check"]["ok"] and not s["seen"] and "10:02" <= f"{now():%H:%M}" < LAST and not catch_up(s):
        sleep(20)
    last_try, opened = None, bool(s["seen"])
    while True:
        t = now()
        hm = f"{t:%H:%M}"
        if not opened and hm >= "09:45" and s["check"]["ok"]:
            d = candles()
            if d is not None and len(d):
                opened = d.t.iloc[-1].date() == t.date()
                if not opened:
                    s["msg"] = "Market closed today"
                    break
        slot5 = f"{(t.hour * 60 + t.minute - 555) // 5 * 5}"
        if s["pos"]:
            if s["pos"]["slot"] != slot5 and s["pos"].get("try") != f"{hm}{t.second // 20}":
                s["pos"]["try"] = f"{hm}{t.second // 20}"
                new_atr(s, slot5)
            manage(s)
        open_ = bool(s["pos"])
        finished = not s["check"]["ok"] or hm >= SQUARE_OFF
        if not open_ and finished:
            break
        if hm >= "15:29":
            log("WARNING: could not price the open trade before the close.")
            s["msg"] = "The last trade could not be priced before the close, so it is left out"
            break
        m = t.hour * 60 + t.minute - 555
        slot = f"{(m // 5) * 5}"
        # look once per closed 5-minute candle; allow 2 minutes for Dhan to publish its last minute
        due = m % 5 < 2 and slot != s["seen"] and not finished and FIRST <= hm <= LAST
        if due and (int(slot) % 15 == 0 or (hm >= FIRST_EMA and not s["three"])):
            if open_:
                sleep(1)
            d = candles()
            if d is not None and len(d) and d.t.iloc[-1].date() == t.date() and d.m.iloc[-1] >= int(slot) - 1:
                d = d[(d.t.dt.date < t.date()) | (d.m < int(slot))]
                s["seen"], side, rule, f = slot, None, "three candles", {}
                if int(slot) % 15 == 0:
                    side, f = signal(d)
                    s["three"] = s["three"] or bool(side)
                if not side and not s["three"] and hm >= FIRST_EMA:
                    side, rule = ema_cross(d), "EMA cross"
                    if side:
                        f["adx5"] = round(adx5(d), 1)
                        if f["adx5"] < EMA_ADX:
                            log("candle", hm, f"{side} EMA cross skipped, 5-minute ADX is {f['adx5']}")
                            side = None
                if side or int(slot) % 15 == 0:
                    log("candle", hm, f"{side} {rule}" if side else "no trade", f)
                if side and not s["pos"]:
                    enter(s, side, rule, {**f, "atr": atr5(d)})
                save(s, publish=int(slot) % 15 == 0)
            elif t.second > 30 and last_try != slot + str(m):
                last_try = slot + str(m)
                log("waiting for the last minute of the candle")
        sleep(POLL)
    s["ended"], s["pos"] = True, None
    if s["msg"].startswith(("Waiting", "The ")) and "left out" not in s["msg"]:
        s["msg"] = "Finished for today"
    if s["msg"] != "Market closed today":
        n = sum(t["day"] == s["day"] for t in s["trades"])
        s["days"].append({"day": s["day"], "n": n, "net": round(s["done"], 2), "vix": s["check"]["vix"], "note": "" if s["check"]["ok"] else "No trade day"})
        log(f"day result {s['done']:+.0f} from {n} trades")
    save(s)


def check(vix=None):
    log("day check:", day_check(vix) or "FAILED: could not read VIX or daily candles")
    d, e = candles(), expiry()
    if d is None or not e:
        return log("CHECK FAILED: no candles or no expiry list")
    log("candles:", len(d), "last", d.t.iloc[-1], "close", d.close.iloc[-1])
    side, f = signal(d)
    log("latest signal:", side or "none", f)
    sleep(3)
    c = chain(e)
    k = int(round(c[0] / 50) * 50) if c else 0
    log("expiry", e, "ATM", k, "CE bid/ask", c[1].get((k, "CE")) if c else None, "PE bid/ask", c[1].get((k, "PE")) if c else None)
    log("CHECK OK" if c and (k, "CE") in c[1] else "No bid/ask now. That is normal when the market is closed.")


def main():
    given = float(sys.argv[sys.argv.index("--vix") + 1]) if "--vix" in sys.argv[:-1] else None
    if "--check" in sys.argv:
        return check(given)
    if now().weekday() > 4 or f"{now():%H:%M}" >= SQUARE_OFF:
        return log("market is closed, nothing to do")
    w = threading.Thread(target=publisher)
    if PUSH:
        w.start()
    try:
        run(given)
    except AccessError:
        if _state[0]:                       # the next job continues from here
            _state[0]["msg"] = "Dhan refused the token. Update DHAN_ACCESS_TOKEN in GitHub secrets"
            save(_state[0])
        raise
    finally:
        if PUSH:
            with _lock:
                _done[0] = True
                _lock.notify()
            w.join()


if __name__ == "__main__":
    try:
        main()
    except AccessError as e:
        print("STOPPED:", e, flush=True)
        sys.exit(75)                        # the workflow starts a new job, which reads the updated secret
