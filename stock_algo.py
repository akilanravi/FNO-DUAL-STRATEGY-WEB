"""Stock option algo. PAPER ONLY: this file contains no order-placing code.

Live board  Every sector index with its change today and its monthly, weekly and daily CPR, and the 5 stocks of each sector.
09:30       CPR match: only stocks on the same side of all three CPRs as their sector index may trade today (rules: stock_algo_rules.py).
09:35       From here every closed 5-minute candle of the matched stocks is checked for the EMA 9/21 + VWAP pullback entry. Last entry 14:30.
Paper trade 1 lot, strike nearest to the stock price, nearest monthly expiry at least 3 days away. Bought at the live ask, sold at the live bid.
Exit        On the stock price: stop beyond VWAP, target 3 times the stop distance, otherwise 15:15. One trade per stock per day.

Started by scripts/timetable.py at 09:11 IST (workflow stock_algo.yml). The state is stock_algo_live.json: the newest copy is on the branch stock-algo-live (about every minute),
docs/stock_algo_live.json on main is updated about every 15 minutes, after trades and at the end of the day. A new job continues the day from there.
  python stock_algo.py [--push | --check]"""
import json, os, shutil, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import nifty_algo as A
import option_premium as P
import stock_algo_rules as R

ROOT = Path(__file__).resolve().parent
LIVE, LIST = ROOT / "docs" / "stock_algo_live.json", ROOT / "docs" / "stock_algo_stocks.json"
BRANCH, REPO, PUSH = "stock-algo-live", os.environ.get("GITHUB_REPOSITORY", ""), "--push" in sys.argv
MAX_GAP = .05                               # no entry when the bid/ask gap is more than 5% of the ask
SQUARE_OFF, POLL = "15:15", 6
NAME = {1: "CE", -1: "PE"}


# ---------- saving ----------
_box, _cv, _main_at = {"text": None, "main": False, "done": False}, threading.Condition(), [0.0]


def sh(*a, cwd=None):
    return subprocess.run(["git", *a], capture_output=True, text=True, timeout=120, cwd=cwd)


def to_branch(text):
    """one commit only, replaced every time, so the repository does not grow"""
    d = Path("/tmp/sa_live")
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir()
    (d / LIVE.name).write_text(text)
    for a in (("init", "-q", "-b", BRANCH), ("add", "-A"), ("-c", "user.name=github-actions[bot]", "-c", "user.email=41898282+github-actions[bot]@users.noreply.github.com", "commit", "-qm", "live [skip ci]"),
              ("push", "-qf", f"https://x-access-token:{os.environ.get('GH_TOKEN', '')}@github.com/{REPO}", f"HEAD:{BRANCH}")):
        r = sh(*a, cwd=d)
        if r.returncode:
            return False
    return True


def to_main(text):
    for k in range(6):
        sh("fetch", "-q", "--depth=1", "origin", "main")
        sh("reset", "-q", "--hard", "FETCH_HEAD")
        LIVE.write_text(text)
        sh("add", str(LIVE))
        if sh("diff", "--staged", "--quiet").returncode == 0:
            return
        sh("commit", "-q", "-m", "chore: stock option algo paper trade [skip ci]")
        if sh("push", "-q", "origin", "HEAD:main").returncode == 0:
            return
        time.sleep(4 + 4 * k)
    print("could not save on main", flush=True)


def publisher():
    while True:
        with _cv:
            while _box["text"] is None and not _box["done"]:
                _cv.wait()
            text, main, _box["text"], _box["main"] = _box["text"], _box["main"], None, False
            if text is None:
                return
        try:
            if not to_branch(text):
                print("live copy not saved this time", flush=True)
            if main:
                to_main(text)
        except (subprocess.TimeoutExpired, OSError) as e:
            print("push:", type(e).__name__, flush=True)


def save(s, main=False):
    s["updated_ist"] = f"{A.now():%Y-%m-%d %H:%M:%S}"
    text = json.dumps(s, separators=(",", ":"))
    if not PUSH:
        return LIVE.write_text(text)
    main = main or time.time() - _main_at[0] > 900
    if main:
        _main_at[0] = time.time()
    with _cv:
        _box["text"], _box["main"] = text, _box["main"] or main
        _cv.notify()


def load():
    day, L = f"{A.now():%Y-%m-%d}", []
    if LIVE.exists():
        L.append(json.loads(LIVE.read_text()))
    if REPO:
        try:
            r = requests.get(f"https://api.github.com/repos/{REPO}/contents/{LIVE.name}?ref={BRANCH}", headers={"Accept": "application/vnd.github.raw+json", "Authorization": f"Bearer {os.environ.get('GH_TOKEN', '')}"}, timeout=20)
            if r.status_code == 200:
                L.append(r.json())
        except (requests.RequestException, ValueError):
            pass
    s = max(L, key=lambda x: x.get("updated_ist") or "", default={})
    if s.get("day") == day:
        A.log("continuing today's saved state")
        return s
    if s.get("pos"):
        A.log("WARNING: paper trades of", s["day"], "were never closed. They are left out.")
    return {"day": day, "msg": "Getting candles for the CPR levels", "matched": None, "seen": 0, "ended": False, "sectors": [], "stocks": {}, "pos": [], "skipped": [], "trades": s.get("trades", []), "days": s.get("days", [])}


# ---------- Dhan ----------
def frame(j, step):
    if not j or not j.get("timestamp"):
        return None
    d = pd.DataFrame({k[0]: j[k] for k in ("open", "high", "low", "close", "volume")})
    t = pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert("Asia/Kolkata").tz_localize(None).floor("min")
    d["t"] = t
    m = d.t.dt.hour * 60 + d.t.dt.minute
    return d[(m >= 555) & (m < 930)].drop_duplicates("t").sort_values("t").reset_index(drop=True)


def intraday(x, step, frm, to):
    return frame(A.post("charts/intraday", {"securityId": str(x["id"]), "exchangeSegment": x["seg"], "instrument": x["inst"], "interval": str(step), "oi": False, "fromDate": f"{frm:%Y-%m-%d} 09:15:00", "toDate": f"{to:%Y-%m-%d} 15:30:00"}), step)


def history(x):
    """finished 5-minute candles of the days before today, last 85 days; None when Dhan did not answer"""
    t = A.now()
    for k in range(4):
        d = intraday(x, 5, t - timedelta(days=85), t)
        if d is not None and len(d):
            d = d[(d.t.dt.date < t.date()) & (d.t.dt.weekday < 5)].reset_index(drop=True)
            n = d.groupby(d.t.dt.date).t.transform("size")
            return d[n >= 60].reset_index(drop=True)                 # leaves out Muhurat and other short sessions
        time.sleep(1 + k)
    return None


def today(x, slot):
    """today's closed 5-minute candles before `slot` (minutes after 09:15), or None when the last minute is not there yet"""
    t = A.now()
    d = intraday(x, 1, t, t)
    if d is None or not len(d):
        return None
    d = d[d.t.dt.date == t.date()]
    m = d.t.dt.hour * 60 + d.t.dt.minute - 555
    if not len(d) or m.iloc[-1] < slot - 1:
        return None
    d, m = d[m < slot], m[m < slot]
    g = d.assign(b=m // 5).groupby("b").agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"), v=("v", "sum"))
    g["t"] = pd.Timestamp(t.date()) + pd.to_timedelta(555 + g.index * 5, unit="m")
    return g.reset_index(drop=True)


def quotes(L, legs=()):
    """{security id as text: quote}; one request for everything"""
    b = {}
    for x in L:
        b.setdefault(x["seg"], []).append(int(x["id"]))
    if legs:
        b["NSE_FNO"] = [int(i) for i in legs]
    d = (A.post("marketfeed/quote", b) or {}).get("data") or {}
    return {(seg, str(i)): q for seg, v in d.items() for i, q in (v or {}).items()}


def best(q):
    dp = (q or {}).get("depth") or {}
    f = lambda k: float(((dp.get(k) or [{}])[0] or {}).get("price") or 0)
    return f("buy"), f("sell")


# ---------- the day ----------
def levels_today(hist):
    """CPR in force today (on a weekend: on Monday), yesterday's close and the change of that day in %"""
    x = R.daily(R.grid(hist))
    d = pd.Timestamp(A.now().date())
    d += pd.Timedelta(days=max(0, 7 - d.weekday()) if d.weekday() > 4 else 0)
    x.loc[d] = np.nan
    r = R.cpr(x).loc[d]
    return {k: round(float(v), 2) for k, v in r.items()}, float(x.c.iloc[-2]), round(float(x.c.iloc[-2] / x.c.iloc[-3] - 1) * 100, 2)


def side(p, c):
    return int(R.side(np.array(p or np.nan, float), pd.Series(c))) if c else 0


def board(s, W, q):
    """writes prices, change and CPR side of every index and stock into the state"""
    def fill(o, x):
        z = q.get((x["seg"], str(x["id"]))) or {}
        p = float(z.get("last_price") or 0)
        if p:
            pc = p - float(z.get("net_change") or 0) if z.get("net_change") else float((z.get("ohlc") or {}).get("close") or 0) or x["pc"]
            if abs(pc / x["pc"] - 1) > .03:                          # not yesterday's close
                pc = x["pc"]
            o["p"], o["chg"] = p, round((p / pc - 1) * 100, 2)
        o["now"] = side(o.get("p"), x["cpr"])
    for o in s["sectors"]:
        fill(o, W[o["i"]])
    for n, o in s["stocks"].items():
        fill(o, W[n])


def prepare(s, J):
    """history, CPR levels; returns {name: {id, seg, inst, hist, cpr, pc}}"""
    W = {n: dict(x) for n, x in {**J["indices"], **J["stocks"]}.items()}
    with ThreadPoolExecutor(3) as pool:
        for n, h in zip(W, pool.map(history, W.values())):
            if h is None or not len(h):
                A.log("no candles for", n)
                continue
            W[n]["hist"] = h
            W[n]["cpr"], W[n]["pc"], W[n]["last_chg"] = levels_today(h)
    W = {n: x for n, x in W.items() if "cpr" in x}
    old = {**{o["i"]: o for o in s["sectors"]}, **s["stocks"]}
    keep = lambda n: {k: v for k, v in old.get(n, {}).items() if k in ("at930", "p", "chg")}
    s["sectors"] = [{"n": k, "i": i, "cpr": W[i]["cpr"], "pc": W[i]["pc"], "now": 0, **keep(i)} for k, i in J["sector_index"].items() if i in W]
    s["stocks"] = {n: {"sec": x["sec"], "cpr": W[n]["cpr"], "pc": W[n]["pc"], "now": 0, **keep(n)} for n, x in J["stocks"].items() if n in W}
    A.log("levels ready:", len(s["sectors"]), "sectors,", len(s["stocks"]), "stocks")
    return W


def do_match(s, W):
    """09:30: the close of the 09:25 candle against the three CPRs, sector index and stock. Needs every index; stocks without a candle are left out."""
    names = [o["i"] for o in s["sectors"]] + list(s["stocks"])
    get = lambda n: today(W[n], 15)
    with ThreadPoolExecutor(3) as pool:
        T = dict(zip(names, pool.map(get, names)))
    late = A.now().hour * 60 + A.now().minute >= 574
    if any(T[n] is None for n in names) and not late:
        return False
    at = {n: side(float(T[n].c.iloc[-1]), W[n]["cpr"]) if T[n] is not None else 0 for n in names}
    sec = {}
    for o in s["sectors"]:
        o["at930"] = sec[o["n"]] = at[o["i"]]
    s["matched"] = {}
    for n, o in s["stocks"].items():
        o["at930"] = at[n]
        if at[n] and at[n] == sec.get(o["sec"]):
            s["matched"][n] = at[n]
    A.log("CPR MATCH", {NAME[k]: [n for n, v in s["matched"].items() if v == k] for k in (1, -1)})
    return True


def enter(s, W, n, z, x, d, b):
    day = s["day"]
    skip = lambda why: (s["skipped"].append({"t": A.hm(), "s": n, "side": NAME[z], "why": why}), A.log("skipped", n, NAME[z], why))
    for _ in range(4):
        q = quotes([W[n]])
        spot = float((q.get((W[n]["seg"], str(W[n]["id"]))) or {}).get("last_price") or 0)
        c = spot and P.contract(n, NAME[z], spot, day)
        if not c:
            A.sleep(2)
            continue
        A.sleep(1.1)
        exp, lot, strike, sid = c
        bid, ask = best(quotes([W[n]], [sid]).get(("NSE_FNO", str(sid))))
        if ask > 0:
            break
        A.sleep(1.1)
    else:
        return skip("no live option price")
    lv = R.levels(x, d, b, spot, z)
    if not lv:
        return skip("price had already crossed VWAP")
    if bid <= 0 or ask - bid > MAX_GAP * ask:
        return skip(f"bid/ask gap too wide ({bid} / {ask})")
    p = {"s": n, "sec": s["stocks"][n]["sec"], "side": NAME[z], "strike": strike, "exp": exp, "sid": str(sid), "qty": lot, "in": f"{A.now():%H:%M:%S}", "buy": ask, "spot": spot, "stop": round(lv[0], 2), "target": round(lv[1], 2), "now": bid, "px": spot}
    p["net"] = round(A.net(p, bid), 2)
    s["pos"].append(p)
    A.log(f"PAPER BUY {n} {strike:g} {NAME[z]} {exp} at {ask}, lot {lot}, stock {spot}, stop {p['stop']}, target {p['target']}")
    save(s, True)


def close(s, p, bid, why):
    s["pos"].remove(p)
    net = round(A.net(p, bid), 2)
    s["trades"].append({"day": s["day"], **{k: p[k] for k in ("s", "sec", "side", "strike", "exp", "qty", "in", "buy", "spot", "stop", "target")}, "out": f"{A.now():%H:%M:%S}", "sell": bid, "spot_out": p["px"], "charges": round(A.charges(p["buy"], bid, p["qty"]), 2), "net": net, "why": why})
    A.log(f"SOLD {p['s']} {p['strike']:g} {p['side']} at {bid}. Net {net:+.0f}. {why}")
    save(s, True)


def manage(s, W, q):
    hm = A.hm()
    for p in list(s["pos"]):
        z = 1 if p["side"] == "CE" else -1
        spot = float((q.get((W[p["s"]]["seg"], str(W[p["s"]]["id"]))) or {}).get("last_price") or 0)
        o = q.get(("NSE_FNO", p["sid"])) or {}
        bid = best(o)[0]
        if spot:
            p["px"] = spot
        if bid > 0:
            p["now"], p["net"] = bid, round(A.net(p, bid), 2)
        if not p.get("why") and spot:                                # once the level is reached the trade is closed, even if the bid comes later
            p["why"] = "Stop" if (spot - p["stop"]) * z <= 0 else "Target" if (spot - p["target"]) * z >= 0 else "15:15 exit" if hm >= SQUARE_OFF else None
        if p.get("why") and bid > 0:
            close(s, p, bid, p["why"])
        elif p.get("why") and hm >= "15:28" and float(o.get("last_price") or 0) > 0:
            close(s, p, float(o["last_price"]), p["why"] + ", last traded price")


def scan(s, W, slot, left):
    """checks the closed candle before `slot` of every matched stock in `left`; returns the stocks whose candle is not there yet"""
    todo = [n for n in left if n in W]
    with ThreadPoolExecutor(3) as pool:
        T = dict(zip(todo, pool.map(lambda n: today(W[n], slot), todo)))
    for n in todo:
        if T[n] is None:
            continue
        g, z, b = R.grid(pd.concat([W[n]["hist"], T[n]], ignore_index=True)), s["matched"][n], slot // 5 - 1
        x, d = R.lines(g, z), len(g["day"]) - 1
        if g["day"][d].date() == A.now().date() and R.is_signal(x, d, b):
            enter(s, W, n, z, x, d, b)
    return [n for n in todo if T[n] is None]


def status(s):
    m, n, t = s["matched"], len(s["pos"]), sum(x["day"] == s["day"] for x in s["trades"])
    if m is None:
        return "Waiting for the CPR match at 9:30"
    if not m:
        return "No stock matches its sector on all three CPRs today"
    return f"{len(m)} stocks matched, {n} open, {t} closed"


def run():
    s, J = load(), json.loads(LIST.read_text())
    A.log("PAPER MODE, stock option algo")
    if s["ended"]:
        return A.log("today is already finished")
    _state[0] = s
    save(s)
    W = prepare(s, J)
    L, used = [W[n] for n in W], {x["s"] for x in s["trades"] + s["pos"] if x.get("day", s["day"]) == s["day"]}
    last_save, left, cur, opened, tries = 0, [], s["seen"], s["matched"] is not None, 0
    s["msg"] = status(s)
    save(s, True)
    while True:
        t = A.now()
        m, hm = t.hour * 60 + t.minute - 555, A.hm()
        q = quotes(L, [p["sid"] for p in s["pos"]])
        if q:
            board(s, W, q)
            manage(s, W, q)
        if not opened and m >= 15 and s["matched"] is None and time.time() - tries > 15:
            tries = time.time()
            opened = do_match(s, W)
            if not s["matched"] and opened and m >= 20 and all(not o.get("at930") for o in s["sectors"]):
                n = today(W["NIFTY"], 15) if "NIFTY" in W else None
                if n is None:
                    s["msg"] = "Market closed today"
                    break
            if opened:
                s["msg"] = status(s)
                save(s, True)
        slot = m // 5 * 5
        if s["matched"] and (R.FIRST + 1) * 5 <= slot <= (R.LAST + 1) * 5 and slot != cur:
            cur, left = slot, [n for n in s["matched"] if n not in used]
        if left and m < cur + 3:                                     # a signal older than 3 minutes is not used
            left = scan(s, W, cur, left)
            used |= {p["s"] for p in s["pos"]} | {x["s"] for x in s["skipped"]}
            s["seen"] = cur
        elif left:
            A.log("no candle in time for", left)
            left = []
        if hm >= SQUARE_OFF and not s["pos"]:
            break
        if hm >= "15:30":
            A.log("WARNING: not closed before the end of trading:", [p["s"] for p in s["pos"]])
            break
        if time.time() - last_save > 55:
            last_save, s["msg"] = time.time(), status(s)
            save(s)
        A.sleep(POLL)
    L_ = [x for x in s["trades"] if x["day"] == s["day"]]
    bad = [p["s"] for p in s["pos"]]
    s.update(ended=True, pos=[])
    if s["msg"] != "Market closed today":
        k = s["matched"] or {}
        s["days"].append({"day": s["day"], "ce": [n for n, v in k.items() if v > 0], "pe": [n for n, v in k.items() if v < 0], "n": len(L_), "net": round(sum(x["net"] for x in L_), 2), "skipped": s["skipped"], "note": ("No closing price for " + ", ".join(bad)) if bad else ""})
        s["msg"] = f"Finished for today: {len(L_)} trades"
        A.log("day result", s["days"][-1]["net"], "from", len(L_), "trades")
    save(s, True)


_state = [None]


def check():
    """connection test with the newest finished day; also fills the board so that the page has levels before the first live day"""
    J = json.loads(LIST.read_text())
    s = load()
    W = prepare(s, J)
    q = quotes([W[n] for n in W])
    A.log("quotes:", len(q), "sample", str(q.get(("IDX_I", str(W["NIFTYIT"]["id"]))))[:400], str(q.get(("NSE_EQ", str(W["INFY"]["id"]))))[:300])
    board(s, W, q)
    if A.now().weekday() > 4:                # closed: show the last session's change
        for n, o in [(o["i"], o) for o in s["sectors"]] + list(s["stocks"].items()):
            o["p"], o["chg"] = W[n]["pc"], W[n]["last_chg"]
            o["now"] = side(o["p"], o["cpr"])
    for o in s["sectors"]:
        A.log(f"{o['n']:<20} {o['i']:<22} {o.get('p')} {o.get('chg')}% side {o['now']} {o['cpr']}")
    n = "RELIANCE"
    g = R.grid(W[n]["hist"])
    hits = [(str(g["day"][d].date()), b, NAME[z]) for z in (1, -1) for x in [R.lines(g, z)] for d in range(25, len(g["day"])) for b in range(R.FIRST, R.LAST + 1) if R.is_signal(x, d, b)]
    A.log(n, "signals in the last weeks, without the CPR match:", hits[-6:])
    c = P.contract("RELIANCE", "CE", W[n]["pc"], f"{A.now():%Y-%m-%d}")
    time.sleep(1.1)
    A.log("contract", c, "bid and ask", best(quotes([W[n]], [c[3]]).get(("NSE_FNO", str(c[3])))) if c else None)
    s.update(day="", msg="Paper trading starts on Monday, 4 January 2027", matched=None, seen=0, ended=False)
    if not s["trades"]:
        save(s, True)
    A.log("CHECK OK")


def main():
    if "--check" not in sys.argv and (A.now().weekday() > 4 or A.hm() >= SQUARE_OFF):
        return A.log("market is closed, nothing to do")
    w = threading.Thread(target=publisher)
    if PUSH:
        w.start()
    try:
        check() if "--check" in sys.argv else run()
    except A.AccessError:
        if _state[0]:
            _state[0]["msg"] = "Dhan refused the token. Update DHAN_ACCESS_TOKEN in GitHub secrets"
            save(_state[0], True)
        raise
    finally:
        if PUSH:
            with _cv:
                _box["done"] = True
                _cv.notify()
            w.join()


if __name__ == "__main__":
    try:
        main()
    except A.AccessError as e:
        print("STOPPED:", e, flush=True)
        sys.exit(75)                        # the workflow starts a new job, which reads the updated secret
