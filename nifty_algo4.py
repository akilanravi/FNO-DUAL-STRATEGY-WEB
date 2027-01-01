"""NIFTY 50 option-buying algo, Strategy 4 (Supertrend reversal + R1/S1 + RSI). PAPER ONLY: this file contains no order-placing code.

1 Reversal   On a closed 3-minute candle Supertrend(10,3) changes direction.
2 Confirm    The next 3-minute candle closes in the same direction and beyond the reversal candle's high (CE) or low (PE).
             CE: close above R1 and RSI(14) above 60. PE: close below S1 and RSI(14) below 40. Supertrend(3,1) points the same way.
             R1 and S1 are the classic daily pivots from the day before.
3 Entry      At once after that candle closes, 09:21 to 15:00. One trade at a time.
4 Exit       When Supertrend(3,1) has changed direction on a closed 3-minute candle, otherwise out at 15:15. No fixed stop or target.
1 lot, strike 50 points in the money, nearest weekly expiry, bought at the real Dhan ask and sold at the bid.

It trades on its own, whatever Strategies 1 to 3 do. What would happen if the first trade of a day kept the others off is worked out on the page.
Not proven: it was the best of 72 tested versions, and 10 of its 231 trades made nearly all the points.
Started by scripts/timetable.py at 09:12 IST (workflow nifty_algo4.yml). State: docs/nifty_algo4_live.json. Backtest: docs/nifty_algo4_bt.json.
  python nifty_algo4.py [--push | --check]"""
import sys, threading

import numpy as np
import pandas as pd

import nifty_algo as A
import nifty_algo2 as B

A.LIVE = A.LIVE.with_name("nifty_algo4_live.json")
A.LOTS = 1
RSI_CE, RSI_PE = 60, 40
FIRST, LAST = 6, 345                        # entry times, minutes after 09:15
RULE = "Supertrend + R1/S1"


def supertrend(h, l, c, tr, n, mult):
    """Direction of every candle: 1 up, -1 down."""
    w = tr.ewm(alpha=1 / n, adjust=False).mean().values
    hi, lo, st = (h + l) / 2 + mult * w, (h + l) / 2 - mult * w, np.ones(len(c), int)
    for i in range(1, len(c)):
        if not (hi[i] < hi[i - 1] or c[i - 1] > hi[i - 1]):
            hi[i] = hi[i - 1]
        if not (lo[i] > lo[i - 1] or c[i - 1] < lo[i - 1]):
            lo[i] = lo[i - 1]
        st[i] = (-1 if c[i] < lo[i] else 1) if st[i - 1] > 0 else (1 if c[i] > hi[i] else -1)
    return st


def three(d):
    """Closed 3-minute candles with both Supertrends, RSI(14), R1, S1 and side (1 CE, -1 PE, 0 none)."""
    day = d.t.dt.date
    n = d.groupby(day).size()
    d = d[day.isin([x for x in n.index if n[x] >= 300 or x == day.iloc[-1]])]
    d = d.assign(day=d.t.dt.date)
    x = d.assign(b=d.m // 3).groupby(["day", "b"]).agg(o=("open", "first"), h=("high", "max"), l=("low", "min"), c=("close", "last"), last=("m", "max")).reset_index()
    if x["last"].iloc[-1] % 3 != 2:
        x = x.iloc[:-1].copy()
    pc = x.c.shift(1)
    tr = pd.concat([x.h - x.l, (x.h - pc).abs(), (x.l - pc).abs()], axis=1).max(axis=1)
    x["slow"] = supertrend(x.h.values, x.l.values, x.c.values, tr, 10, 3)
    x["fast"] = supertrend(x.h.values, x.l.values, x.c.values, tr, 3, 1)
    rma, k = lambda s: s.ewm(alpha=1 / 14, adjust=False).mean(), x.c.diff()
    up, dn = rma(k.clip(lower=0)), rma(-k.clip(upper=0))
    x["rsi"] = 100 * up / (up + dn)
    g = d.groupby("day").agg(h=("high", "max"), l=("low", "min"), c=("close", "last")).shift(1)
    p = (g.h + g.l + g.c) / 3
    x["r1"], x["s1"] = x.day.map(2 * p - g.l), x.day.map(2 * p - g.h)
    same = x.day == x.day.shift(1)                          # the reversal candle must be of the same day
    flip = (x.slow.shift(1) != x.slow.shift(2)) & (x.slow == x.slow.shift(1)) & (x.fast == x.slow) & same
    ce = flip & (x.slow > 0) & (x.c > x.o) & (x.c > x.h.shift(1)) & (x.c > x.r1) & (x.rsi > RSI_CE)
    pe = flip & (x.slow < 0) & (x.c < x.o) & (x.c < x.l.shift(1)) & (x.c < x.s1) & (x.rsi < RSI_PE)
    x["side"] = ce.astype(int) - pe.astype(int)
    return x


def facts(k):
    return {"close": float(k.c), "rsi": round(float(k.rsi), 1), "r1": round(float(k.r1), 1), "s1": round(float(k.s1), 1), "supertrend_10_3": "up" if k.slow > 0 else "down", "supertrend_3_1": "up" if k.fast > 0 else "down"}


def signal(d):
    k = three(d).iloc[-1]
    return {1: "CE", -1: "PE"}.get(int(k.side)), facts(k)


def levels(spot, up):
    return spot * (1 - up * .5), spot * (1 + up * .5)       # far away: this strategy has no fixed stop or target


def closed(d, t, slot):
    """Candles up to the slot's start, or None when Dhan has not published its last minute yet."""
    if d is None or not len(d) or d.t.iloc[-1].date() != t.date() or d.m.iloc[-1] < int(slot) - 1:
        return None
    return d[(d.t.dt.date < t.date()) | (d.m < int(slot))]


def manage(s, slot, t):
    """Price the open trade; sell when Supertrend(3,1) has turned or at 15:15."""
    p = s["pos"]
    up = 1 if p["side"] == "CE" else -1
    if p["slot"] != slot and not p["turned"] and p.get("try") != f"{A.hm()}{t.second // 15}":
        p["try"] = f"{A.hm()}{t.second // 15}"
        d = closed(A.candles(), t, slot)
        if d is not None:
            p["slot"], p["turned"] = slot, int(three(d).fast.iloc[-1]) != up
    c = A.quote(p)
    if not c:
        return A.log("no option price this time; trying again")
    spot, bid = c
    p.update(now=bid, nifty=spot, net=round(A.net(p, bid), 2), at=A.hm())
    if p["turned"]:
        A.close(s, bid, spot, "Supertrend 3,1")
    elif A.hm() >= A.SQUARE_OFF:
        A.close(s, bid, spot, "15:15 exit")


def run():
    s = A._state[0] = A.load()
    s.setdefault("n", 0)
    s["three"] = s["check"] = None                          # Strategy 1 only
    A.log("PAPER MODE, Strategy 4")
    if s["ended"]:
        return A.log("today is already finished")
    if s["msg"].startswith(("Dhan refused", "Waiting for the day")):
        s["msg"] = "Trade is open" if s["pos"] else "Waiting for the next signal" if s["n"] else "Waiting for the first signal"
    A.save(s)
    last_try, opened, last_save = None, bool(s["seen"]), None
    while True:
        t = A.now()
        m, hm = t.hour * 60 + t.minute - 555, A.hm()
        slot = str(m // 3 * 3)
        if s["pos"]:
            s["seen"] = slot                                # a signal that comes while a trade is open is not used
            manage(s, slot, t)
        if not s["pos"] and (hm >= A.SQUARE_OFF or m > LAST + 2):
            break
        if hm >= "15:29":
            A.log("WARNING: could not price the open trade before the close.")
            s["msg"] = "The last trade could not be priced before the close, so it is left out"
            break
        if not s["pos"] and m % 3 < 2 and slot != s["seen"] and FIRST <= int(slot) <= LAST:
            d = closed(A.candles(), t, slot)
            if d is not None:
                opened, s["seen"] = True, slot
                side, f = signal(d)
                if side or int(slot) % 15 == 0:
                    A.log("candle", hm, side or "no trade", f)
                if side:
                    B.enter(s, side, f, RULE, levels)
                    if s["pos"]:                            # the page shows no stop and no target for this strategy
                        s["pos"].update(stop=None, target=None, slot=slot, turned=False)
                        A.save(s)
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
    if s["msg"].startswith("Waiting"):
        s["msg"] = "Finished for today"
    if s["msg"] != "Market closed today":
        n = sum(x["day"] == s["day"] for x in s["trades"])
        s["days"].append({"day": s["day"], "n": n, "net": round(s["done"], 2), "note": "" if n or s["msg"].startswith("Finished") else s["msg"]})
        A.log(f"day result {s['done']:+.0f} from {n} trades")
    A.save(s)


def check():
    d, e = A.candles(), A.expiry()
    if d is None or not e:
        return A.log("CHECK FAILED: no candles or no expiry list")
    A.log("candles:", len(d), "last", d.t.iloc[-1], "latest", signal(d))
    x = three(d)
    for k in x[x.side != 0].itertuples():
        A.log("signal", k.day, f"{(558 + k.b * 3) // 60:02d}:{(558 + k.b * 3) % 60:02d}", "CE" if k.side > 0 else "PE", facts(k))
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
