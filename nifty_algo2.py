"""NIFTY 50 option-buying algo, Strategy 2 (3 x ATR candle + EMA 200). PAPER ONLY: this file contains no order-placing code.

1 Signal  On a closed 5-minute candle: high minus low is more than 3 x ATR(14). Green candle closing above EMA 200 = CE, red candle closing below it = PE.
2 Entry   At once after that candle closes, 09:20 to 15:10. One trade at a time, at most 2 a day.
3 Exit    On NIFTY: stop = the signal candle's open. Target = the same distance the other way (1:1). Otherwise out at 15:15.
Strike 50 points in the money, nearest weekly expiry, 5 lots, bought at the real Dhan ask and sold at the bid, the same as Strategy 1 (nifty_algo.py),
whose connection, prices, charges and saving are used here. There is no VIX or CPR day check.

Started by scripts/timetable.py at 09:10 IST (workflow nifty_algo2.yml). State, which the page also shows: docs/nifty_algo2_live.json.
Backtest trades: docs/nifty_algo2_bt.json (real Dhan premiums).
  python nifty_algo2.py [--push | --check]"""
import sys, threading

import pandas as pd

import nifty_algo as A

A.LIVE = A.LIVE.with_name("nifty_algo2_live.json")
RANGE_X, EMA_N, MAX_TRADES = 3.0, 200, 2
FIRST, LAST = 9 * 60 + 20, 15 * 60 + 10      # entry times, minutes of the clock


def five(d):
    """Closed 5-minute candles with ATR(14) and EMA 200. Short sessions such as Muhurat trading are left out, except today."""
    day = d.t.dt.date
    n = d.groupby(day).size()
    d = d[day.isin([x for x in n.index if n[x] >= 300 or x == day.iloc[-1]])]
    x = d.assign(day=d.t.dt.date, b=d.m // 5).groupby(["day", "b"]).agg(o=("open", "first"), h=("high", "max"), l=("low", "min"), c=("close", "last"), last=("m", "max")).reset_index()
    if x["last"].iloc[-1] % 5 != 4:
        x = x.iloc[:-1].copy()
    pc = x.c.shift(1)
    x["atr"] = pd.concat([x.h - x.l, (x.h - pc).abs(), (x.l - pc).abs()], axis=1).max(axis=1).ewm(alpha=1 / 14, adjust=False).mean()
    x["ema"] = x.c.ewm(span=EMA_N, adjust=False).mean()
    big = x.h - x.l > RANGE_X * x.atr
    x["side"] = (big & (x.c > x.ema) & (x.c > x.o)).astype(int) - (big & (x.c < x.ema) & (x.c < x.o)).astype(int)
    return x


def signal(d):
    """Side and facts for the last closed 5-minute candle. side is 'CE', 'PE' or None."""
    k = five(d).iloc[-1]
    return {1: "CE", -1: "PE"}.get(int(k.side)), {"range": round(float(k.h - k.l), 1), "atr": round(float(k.atr), 1), "ema": round(float(k.ema), 1), "close": float(k.c), "open": float(k.o)}


def enter(s, side, f, rule="3x ATR candle", levels=None):
    """levels(spot, up) gives (stop, target); without it the stop is the signal candle's open and the target is 1:1."""
    exp = c = None
    for _ in range(5):                       # one lost reply must not cost the trade
        exp = exp or A.expiry()
        c = A.chain(exp) if exp else None
        if c:
            break
        A.sleep(4)
    if not c:
        s["msg"] = f"The {A.hm()} signal was skipped, because Dhan gave no option price"
        return A.log(s["msg"])
    spot, q = c
    up = 1 if side == "CE" else -1
    strike = int(round(spot / 50) * 50) - up * A.ITM
    stop, target = levels(spot, up) if levels else (f["open"], 2 * spot - f["open"])
    if (spot - stop) * up <= 0:
        s["msg"] = f"The {A.hm()} signal was skipped, because NIFTY was already past the stop"
        return A.log(s["msg"])
    if (strike, side) not in q:
        s["msg"] = f"The {A.hm()} signal was skipped, because {strike} {side} had no bid and ask"
        return A.log(s["msg"])
    bid, ask, sid = q[(strike, side)]
    if ask - bid > max(0.30, ask * 0.01):
        s["msg"] = f"The {A.hm()} signal was skipped, because the bid/ask gap was too wide ({bid} / {ask})"
        return A.log(s["msg"])
    t = f"{A.now():%H:%M:%S}"
    p = {"side": side, "strike": strike, "exp": exp, "sid": sid, "buy": ask, "qty": A.LOTS * A.LOT, "rule": rule, "spot": spot, "time": t, "now": bid, "nifty": spot,
         "stop": round(stop, 2), "target": round(target, 2), "at": t[:5]}
    p["net"] = round(A.net(p, bid), 2)
    s["pos"], s["n"], s["msg"] = p, s["n"] + 1, "Trade is open"
    A.log(f"PAPER BUY {strike} {side} {exp} at {ask}, qty {p['qty']}. NIFTY {spot}, stop {p['stop']}, target {p['target']}, {f}")
    A.save(s)


def manage(s):
    p = s["pos"]
    c = A.quote(p)
    if not c:
        return A.log("no option price this time; trying again")
    spot, bid = c
    up = 1 if p["side"] == "CE" else -1
    p.update(now=bid, nifty=spot, net=round(A.net(p, bid), 2), at=A.hm())
    if (spot - p["stop"]) * up <= 0:
        A.close(s, bid, spot, "NIFTY stop")
    elif (spot - p["target"]) * up >= 0:
        A.close(s, bid, spot, "Target")
    elif A.hm() >= A.SQUARE_OFF:
        A.close(s, bid, spot, f"{A.SQUARE_OFF} exit")


def run():
    s = A._state[0] = A.load()
    s.setdefault("n", 0)
    s["three"] = s["check"] = None           # Strategy 1 only
    A.log("PAPER MODE, Strategy 2")
    if s["ended"]:
        return A.log("today is already finished")
    if s["msg"].startswith(("Dhan refused", "Waiting for the day")):
        s["msg"] = "Trade is open" if s["pos"] else "Waiting for the next signal" if s["n"] else "Waiting for the first signal"
    A.save(s)
    last_try, opened, last_save = None, bool(s["seen"]), None
    while True:
        t = A.now()
        clock, hm = t.hour * 60 + t.minute, A.hm()
        if s["pos"]:
            manage(s)
        finished = hm >= A.SQUARE_OFF or s["n"] >= MAX_TRADES
        if not s["pos"] and finished:
            break
        if hm >= "15:29":
            A.log("WARNING: could not price the open trade before the close.")
            s["msg"] = "The last trade could not be priced before the close, so it is left out"
            break
        m = clock - 555
        slot = str(m // 5 * 5)
        # once per closed candle; allow 2 minutes for Dhan to publish its last minute
        if not s["pos"] and m % 5 < 2 and slot != s["seen"] and FIRST <= clock - m % 5 <= LAST:
            d = A.candles()
            if d is not None and len(d) and d.t.iloc[-1].date() == t.date() and d.m.iloc[-1] >= int(slot) - 1:
                opened, s["seen"] = True, slot
                side, f = signal(d[(d.t.dt.date < t.date()) | (d.m < int(slot))])
                if side or int(slot) % 15 == 0:
                    A.log("candle", hm, side or "no trade", f)
                if side:
                    enter(s, side, f)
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
    x = five(d)
    A.log("candles:", len(d), "last", d.t.iloc[-1], "latest", signal(d))
    for k in x[x.side != 0].itertuples():
        A.log("signal", k.day, f"{(555 + k.b * 5 + 5) // 60:02d}:{(555 + k.b * 5 + 5) % 60:02d}", "CE" if k.side > 0 else "PE", "open", k.o, "close", k.c, "range", round(k.h - k.l, 1), "ATR", round(k.atr, 1))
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
