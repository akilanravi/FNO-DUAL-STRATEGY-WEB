"""NIFTY 50 option-buying algo, Strategy 3 (3-minute Supertrend flip). PAPER ONLY: this file contains no order-placing code.

1 Day     Only on days when Strategy 1 may not trade: its VIX and CPR check (nifty_algo.day_check) says no. On all other days this stays off.
2 Signal  On a closed 3-minute candle: Supertrend(10,3) flips while ADX(14) is below 20. Up = CE, down = PE.
3 Entry   09:48 to 14:45, one trade at a time, at most 3 a day, and no new trade once Strategy 2 has traded that day.
4 Exit    On NIFTY from the entry price: target 0.20%, stop 0.10%, otherwise out at 15:10.
1 lot, strike 50 points in the money, nearest weekly expiry, bought at the real Dhan ask and sold at the bid.

Not proven: it was the best of 1,708 tested versions, and random CE/PE choices did as well in 77% of repeats.
Started by scripts/timetable.py at 09:35 IST (workflow nifty_algo3.yml). State: docs/nifty_algo3_live.json. Backtest: docs/nifty_algo3_bt.json.
  python nifty_algo3.py [--push | --check]"""
import json, os, subprocess, sys, threading

import numpy as np
import pandas as pd

import nifty_algo as A
import nifty_algo2 as B

A.LIVE = A.LIVE.with_name("nifty_algo3_live.json")
A.LOTS, A.SQUARE_OFF = 1, "15:10"
TARGET, STOP, ADX_MAX, MAX_TRADES = 0.20, 0.10, 20, 3      # percent of NIFTY
FIRST, LAST = 33, 330                                       # entry times, minutes after 09:15


def three(d):
    """Closed 3-minute candles with ADX(14), Supertrend(10,3) direction and side (1 CE, -1 PE, 0 none)."""
    day = d.t.dt.date
    n = d.groupby(day).size()
    d = d[day.isin([x for x in n.index if n[x] >= 300 or x == day.iloc[-1]])]
    x = d.assign(day=d.t.dt.date, b=d.m // 3).groupby(["day", "b"]).agg(h=("high", "max"), l=("low", "min"), c=("close", "last"), last=("m", "max")).reset_index()
    if x["last"].iloc[-1] % 3 != 2:
        x = x.iloc[:-1].copy()
    rma = lambda s, k=14: s.ewm(alpha=1 / k, adjust=False).mean()
    pc = x.c.shift(1)
    tr = pd.concat([x.h - x.l, (x.h - pc).abs(), (x.l - pc).abs()], axis=1).max(axis=1)
    up, dn, a = x.h.diff(), -x.l.diff(), rma(tr)
    p, q = rma(up.where((up > dn) & (up > 0), 0.0)) / a, rma(dn.where((dn > up) & (dn > 0), 0.0)) / a
    x["adx"] = rma((100 * (p - q).abs() / (p + q)).fillna(0))
    w, h, l, c, st = rma(tr, 10).values, x.h.values, x.l.values, x.c.values, np.ones(len(x))
    hi, lo = (h + l) / 2 + 3 * w, (h + l) / 2 - 3 * w
    for i in range(1, len(x)):
        if not (hi[i] < hi[i - 1] or c[i - 1] > hi[i - 1]):
            hi[i] = hi[i - 1]
        if not (lo[i] > lo[i - 1] or c[i - 1] < lo[i - 1]):
            lo[i] = lo[i - 1]
        st[i] = (-1 if c[i] < lo[i] else 1) if st[i - 1] > 0 else (1 if c[i] > hi[i] else -1)
    x["st"] = st
    flip = (x.st != x.st.shift(1)) & (x.day == x.day.shift(1)) & (x.adx < ADX_MAX)
    x["side"] = np.where(flip, x.st, 0).astype(int)
    return x


def signal(d):
    k = three(d).iloc[-1]
    return {1: "CE", -1: "PE"}.get(int(k.side)), {"supertrend": "up" if k.st > 0 else "down", "adx": round(float(k.adx), 1), "close": float(k.c)}


def levels(spot, up):
    return spot * (1 - up * STOP / 100), spot * (1 + up * TARGET / 100)


def strategy2_traded():
    """True when Strategy 2 has opened a trade today. None when its state could not be read."""
    try:
        r = subprocess.run(["gh", "api", "-H", "Accept: application/vnd.github.raw+json", f"repos/{os.environ['GITHUB_REPOSITORY']}/contents/docs/nifty_algo2_live.json?ref=main"], capture_output=True, text=True, timeout=20)
        j = json.loads(r.stdout)
        return j.get("day") == f"{A.now():%Y-%m-%d}" and j.get("n", 0) > 0
    except (KeyError, ValueError, OSError, subprocess.TimeoutExpired):
        return None


def run(vix=None):
    s = A._state[0] = A.load()
    s.setdefault("n", 0)
    s["three"] = None                        # Strategy 1 only
    A.log("PAPER MODE, Strategy 3")
    if s["ended"]:
        return A.log("today is already finished")
    while s["check"] is None:
        r = A.day_check(vix)
        if r:
            s["check"] = {"ok": r[0], **r[1]}
        elif A.hm() >= "14:30":
            s["msg"], s["ended"] = "India VIX or CPR could not be read, so no trades today", True
            A.save(s)
            return A.log(s["msg"])
        else:
            A.log("VIX or CPR not read yet")
            A.sleep(60)
    A.log("DAY CHECK:", s["check"])
    if s["check"]["ok"]:
        s["msg"], s["ended"] = "Off today, because VIX and CPR allow Strategy 1", True
        A.save(s)
        return A.log(s["msg"])
    s["msg"] = "Trade is open" if s["pos"] else "On today. Waiting for the next signal" if s["n"] else "On today. Waiting for the first signal"
    A.save(s)
    last_try, opened, last_save, other = None, bool(s["seen"]), None, False
    while True:
        t = A.now()
        m, hm = t.hour * 60 + t.minute - 555, A.hm()
        slot = str(m // 3 * 3)
        if s["pos"]:
            s["seen"] = slot                 # a signal that comes while a trade is open is not used
            B.manage(s)
            if not s["pos"]:
                s["msg"] = "On today. Waiting for the next signal"
        if not s["pos"] and (hm >= A.SQUARE_OFF or s["n"] >= MAX_TRADES or other):
            break
        if hm >= "15:29":
            A.log("WARNING: could not price the open trade before the close.")
            s["msg"] = "The last trade could not be priced before the close, so it is left out"
            break
        if not s["pos"] and m % 3 < 2 and slot != s["seen"] and FIRST <= int(slot) <= LAST:
            d = A.candles()
            if d is not None and len(d) and d.t.iloc[-1].date() == t.date() and d.m.iloc[-1] >= int(slot) - 1:
                opened, s["seen"] = True, slot
                side, f = signal(d[(d.t.dt.date < t.date()) | (d.m < int(slot))])
                if side or int(slot) % 15 == 0:
                    A.log("candle", hm, side or "no trade", f)
                if side:
                    other = bool(strategy2_traded())
                    if other:
                        s["msg"] = "Finished for today, because Strategy 2 has traded"
                        continue
                    B.enter(s, side, f, "Supertrend flip", levels)
            elif t.second > 30 and last_try != slot + str(m):
                last_try = slot + str(m)
                A.log("waiting for the last minute of the candle")
        if not opened and hm >= "09:45":
            d = A.candles()
            if d is not None and len(d):
                opened = d.t.iloc[-1].date() == t.date()
                if not opened:
                    s["msg"] = "Market closed today"
                    break
        if t.minute % 15 == 0 and last_save != hm:
            last_save = hm
            A.save(s)
        A.sleep(A.POLL)
    s["ended"], s["pos"] = True, None
    if s["msg"].startswith("On today"):
        s["msg"] = "Finished for today"
    if s["msg"] != "Market closed today":
        n = sum(x["day"] == s["day"] for x in s["trades"])
        s["days"].append({"day": s["day"], "n": n, "net": round(s["done"], 2), "note": "" if n or s["msg"] == "Finished for today" else s["msg"]})
        A.log(f"day result {s['done']:+.0f} from {n} trades")
    A.save(s)


def check():
    A.log("day check:", A.day_check() or "FAILED: could not read VIX or daily candles")
    d, e = A.candles(), A.expiry()
    if d is None or not e:
        return A.log("CHECK FAILED: no candles or no expiry list")
    A.log("candles:", len(d), "last", d.t.iloc[-1], "latest", signal(d))
    A.log("Strategy 2 traded today:", strategy2_traded())
    A.log("CHECK OK")


def main():
    if "--check" in sys.argv:
        return check()
    if A.now().weekday() > 4 or A.hm() >= A.SQUARE_OFF:
        return A.log("market is closed, nothing to do")
    w = threading.Thread(target=A.publisher)
    if A.PUSH:
        w.start()
    try:
        run()
    except A.AccessError:
        if A._state[0]:                      # the next job continues from here
            A._state[0]["msg"] = "Dhan refused the token. Update DHAN_ACCESS_TOKEN in GitHub secrets"
            A.save(A._state[0])
        raise
    finally:
        if A.PUSH:
            with A._lock:
                A._done[0] = True
                A._lock.notify()
            w.join()


if __name__ == "__main__":
    try:
        main()
    except A.AccessError as e:
        print("STOPPED:", e, flush=True)
        sys.exit(75)                         # the workflow starts a new job, which reads the updated secret
