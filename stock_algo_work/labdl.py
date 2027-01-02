"""Downloads 1 year of market data from Dhan for the backtest page. Data only: this program never places an order.

python download.py --data ../data --minutes 320 [--only NIFTY,RELIANCE] [--force] [--push]

Order of work (every run continues where the last one stopped):
 1. 1-minute candles of every F&O stock, index and sector index   (3m / 5m / 15m are built from these in the page)
 2. real option prices of the indices : ATM and the strikes around it, CE and PE, 1 minute
 3. real option prices of every F&O stock : ATM first, then one strike each side
Newest month first. Dhan limits found in practice: 2 dates per 1-minute option request, and a block after about 9,000 requests."""
import argparse
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from calendar import monthrange
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests

import codec

HERE = Path(__file__).parent
API = os.environ.get("DHAN_API", "https://api.dhan.co/v2/charts/")
MASTER = os.environ.get("DHAN_MASTER", "https://images.dhan.co/api-data/api-scrip-master.csv")
IST = timezone(timedelta(hours=5, minutes=30))
CFG = json.loads((HERE / "config.json").read_text())
SEC = json.loads((HERE / "sectors.json").read_text())
SECTOR_OF = {s: k for k, v in SEC["stocks"].items() for s in v}
# our name -> names Dhan may use for it in its instrument list (compared without spaces and signs)
INDICES = {
    "NIFTY": ["NIFTY", "NIFTY 50"], "BANKNIFTY": ["BANKNIFTY", "NIFTY BANK"], "FINNIFTY": ["FINNIFTY", "NIFTY FIN SERVICE", "NIFTY FINANCIAL SERVICES"],
    "MIDCPNIFTY": ["MIDCPNIFTY", "NIFTY MID SELECT", "NIFTY MIDCAP SELECT"], "SENSEX": ["SENSEX", "BSE SENSEX"], "INDIAVIX": ["INDIA VIX", "INDIAVIX"],
    "NIFTYNXT50": ["NIFTYNXT50", "NIFTY NEXT 50", "NIFTYNEXT50", "NIFTY JUNIOR"], "NIFTYMIDCAP100": ["NIFTY MIDCAP 100", "NIFTY MID100 FREE", "NIFTY FREE MIDCAP 100"],
    "NIFTYIT": ["NIFTY IT", "NIFTYIT"], "NIFTYAUTO": ["NIFTY AUTO"], "NIFTYPHARMA": ["NIFTY PHARMA"], "NIFTYFMCG": ["NIFTY FMCG"], "NIFTYMETAL": ["NIFTY METAL"],
    "NIFTYENERGY": ["NIFTY ENERGY"], "NIFTYINFRA": ["NIFTY INFRA", "NIFTY INFRASTRUCTURE"], "NIFTYREALTY": ["NIFTY REALTY"], "NIFTYMEDIA": ["NIFTY MEDIA"],
    "NIFTYPSUBANK": ["NIFTY PSU BANK"], "NIFTYPVTBANK": ["NIFTY PVT BANK", "NIFTY PRIVATE BANK", "NIFTYPVTBANK"], "NIFTYHEALTHCARE": ["NIFTY HEALTHCARE", "NIFTY HEALTHCARE INDEX", "NIFTY HEALTH"],
    "NIFTYOILGAS": ["NIFTY OIL AND GAS", "NIFTY OIL & GAS", "NIFTY OIL GAS", "NIFTYOILANDGAS"], "NIFTYCONSUMERDURABLES": ["NIFTY CONSR DURBL", "NIFTY CONSUMER DURABLES", "NIFTYCONSRDURBL"],
    "NIFTYCOMMODITIES": ["NIFTY COMMODITIES"], "NIFTYCPSE": ["NIFTY CPSE"], "NIFTYPSE": ["NIFTY PSE"], "NIFTYSERVICES": ["NIFTY SERV SECTOR", "NIFTY SERVICES SECTOR"],
}
KNOWN = {"NIFTY": "13", "BANKNIFTY": "25", "FINNIFTY": "27", "MIDCPNIFTY": "442", "SENSEX": "51"}   # ids from Dhan's documents, used when a name is not found
WEEKLY = {"NIFTY", "SENSEX"}
OPT_FIELDS = ["open", "high", "low", "close", "iv", "volume", "strike", "oi"]


class TokenDead(Exception): pass
class Blocked(Exception): pass
class OutOfTime(Exception): pass


class Dhan:
    """Sends requests at a steady speed from several threads; slows down and waits when Dhan refuses."""

    def __init__(self, stop_at, rate):
        token = os.environ.get("DHAN_ACCESS_TOKEN", "").strip()
        if not token: raise SystemExit("DHAN_ACCESS_TOKEN is missing. Add it in the repository: Settings > Secrets and variables > Actions.")
        self.head = {"access-token": token, "client-id": os.environ.get("DHAN_CLIENT_ID", "").strip(), "Content-Type": "application/json"}
        self.gap, self.next, self.lock, self.stop_at, self.count, self.blocked = 1 / rate, 0.0, threading.Lock(), stop_at, 0, None
        self.pause = float(os.environ.get("DHAN_PAUSE", 600))

    def post(self, path, body):
        errors = 0
        while True:
            with self.lock:
                now = time.monotonic()
                at = max(now, self.next)
                if at > self.stop_at: raise OutOfTime()
                self.next = at + self.gap
            time.sleep(at - now)
            try:
                r = requests.post(API + path, json=body, headers=self.head, timeout=90)
            except requests.RequestException as e:
                errors += 1
                if errors > 8: raise Blocked(f"network: {type(e).__name__}")
                time.sleep(min(60, 2 ** errors)); continue
            self.count += 1
            if r.status_code == 200:
                self.blocked = None
                return r.json()
            if r.status_code == 429 or "DH-904" in r.text:
                with self.lock:
                    now = time.monotonic(); self.blocked = self.blocked or now
                    wait = min(5, self.pause) if now - self.blocked < 30 else self.pause
                    self.next = max(self.next, now + wait)
                if wait > 5: print(f"{datetime.now(IST):%H:%M} Dhan's request limit reached, next try in {wait / 60:.0f} minutes", flush=True)
                continue
            if "DH-907" in r.text or "DH-905" in r.text and "data" in r.text.lower(): return {}       # no data for these dates
            if r.status_code in (401, 403) or "DH-901" in r.text or "DH-902" in r.text or "oken" in r.text: raise TokenDead(f"HTTP {r.status_code} {r.text[:200]}")
            errors += 1
            if errors > (1 if r.status_code == 400 else 5): raise Blocked(f"HTTP {r.status_code} {r.text[:200]}")
            time.sleep(min(30, 2 ** errors))


plain = lambda s: re.sub(r"[^A-Z0-9]", "", str(s).upper())
ist = lambda ts: datetime.fromtimestamp(ts, IST)


def universe(text):
    """-> ({name: {id, seg, inst, type, lot, ...}}, listed expiries {name: [dates]})"""
    rows = list(csv.DictReader(io.StringIO(text)))
    rows = [{(k or "").strip(): (v or "").strip() for k, v in r.items()} for r in rows]
    eq, idx, lots, exp = {}, {}, {}, {}
    today = str(datetime.now(IST).date())
    for r in rows:
        ex, kind, sid, sym = r.get("SEM_EXM_EXCH_ID"), r.get("SEM_INSTRUMENT_NAME"), r.get("SEM_SMST_SECURITY_ID"), r.get("SEM_TRADING_SYMBOL", "")
        if kind == "EQUITY" and ex == "NSE" and r.get("SEM_SERIES", "EQ") in ("EQ", "BE", ""): eq.setdefault(sym, sid)
        elif kind == "INDEX":
            for n in (sym, r.get("SEM_CUSTOM_SYMBOL"), r.get("SM_SYMBOL_NAME")):
                if n: idx.setdefault(plain(n), sid)
        elif kind in ("FUTSTK", "OPTSTK", "OPTIDX") and ex in ("NSE", "BSE"):
            m = re.match(r"^(.*?)-[A-Za-z]{3}\d{4}-", sym)
            x = r.get("SEM_EXPIRY_DATE", "")[:10]
            if not m or x < today: continue
            n = m[1]
            if "TEST" in n or (ex == "BSE") != (n in ("SENSEX", "BANKEX", "SENSEX50")): continue          # stock options of NSE only: BSE lists the same names with other expiry days
            exp.setdefault(n, set()).add(x)
            old = lots.get(n)
            if old is None or x < old[0]: lots[n] = (x, int(float(r.get("SEM_LOT_UNITS") or 0)), kind)
    out = {}
    for n, names in INDICES.items():
        sid = next((idx[plain(a)] for a in names if plain(a) in idx), KNOWN.get(n))
        if not sid: print(f"Index not found in Dhan's list, skipped: {n}", flush=True); continue
        out[n] = dict(id=sid, seg="IDX_I", inst="INDEX", type="index" if n in KNOWN or n in ("INDIAVIX", "NIFTYNXT50", "NIFTYMIDCAP100") else "sector", lot=lots.get(n, (0, 0))[1])
    for n, (x, lot, kind) in sorted(lots.items()):
        if kind != "OPTIDX" and n in eq: out[n] = dict(id=eq[n], seg="NSE_EQ", inst="EQUITY", type="stock", lot=lot)
    return out, {k: sorted(v) for k, v in exp.items()}


def columns(block, names):
    """Dhan answer -> our columns, sorted by time, market hours only"""
    ts = block.get("timestamp") or []
    n = len(ts)
    if not n: return None
    d = {"t": np.asarray(ts, dtype=np.int64) // 60}
    for ours, theirs in names.items():
        v = block.get(theirs) or []
        if len(v) != n:
            if ours in "vqi": v = [0] * n
            else: raise ValueError(f"Dhan sent {len(v)} values of {theirs} for {n} candles")
        d[ours] = np.nan_to_num(np.asarray([0 if x is None else x for x in v], dtype=np.float64))
    m = (d["t"] + 330) % 1440
    ok = (m >= 555) & (m < 930) & (d["l"] > 0)
    d = {k: v[ok] for k, v in d.items()}
    _, first = np.unique(d["t"], return_index=True)
    return {k: v[first] for k, v in d.items()}


def merge(a, b):
    """b wins where both have the same minute"""
    if a is None or not len(a["t"]): return b
    if b is None or not len(b["t"]): return a
    keep = ~np.isin(a["t"], b["t"])
    x = {k: np.concatenate([a[k][keep], b[k]]) for k in b}
    o = np.argsort(x["t"], kind="stable")
    return {k: v[o] for k, v in x.items()}


day_of = lambda t: (t + 330) // 1440
iso = lambda d: str(date(1970, 1, 1) + timedelta(days=int(d)))


def candles(api, name, u, root, start, today):
    path, old, a = root / "c" / f"{name}.bin", None, start
    if path.exists():
        h, d = codec.load_candles(path)
        if h.get("base") == 1 and h.get("from", "9999") <= str(start + timedelta(days=10)) and len(d["t"]):
            old, a = d, date.fromisoformat(iso(day_of(d["t"][-1])))           # only the missing days, the last one again
    got, first = None, a
    while a <= today:
        b = min(a + timedelta(days=60), today + timedelta(days=1))
        j = api.post("intraday", dict(securityId=u["id"], exchangeSegment=u["seg"], instrument=u["inst"], interval="1", oi=False, fromDate=f"{a} 09:15:00", toDate=f"{b} 15:30:00"))
        got = merge(got, columns(j, dict(o="open", h="high", l="low", c="close", v="volume")))
        a = b + timedelta(days=1)
    d = merge(old, got)
    if d is None or not len(d["t"]): return 0
    k = day_of(d["t"]); lo = (k >= (start - date(1970, 1, 1)).days) & (k <= (today - date(1970, 1, 1)).days)      # never a half-finished day
    d = {k: v[lo] for k, v in d.items()}
    frm = str(start) if old is None else min(h["from"], str(first))
    codec.save_candles(path, d, base=1, **{"from": frm})
    return len(d["t"])


def expiry_lists(days, listed):
    """Every weekly / monthly expiry of the year. Past ones from the exchange rule and the real trading days, coming ones from Dhan's list.
    NSE: Thursday until August 2025, Tuesday since. BSE: Tuesday until August 2025, Thursday since. A holiday moves it to the trading day before."""
    have, last = set(days), days[-1]
    def back(d):
        while str(d) <= last and str(d) not in have and str(d) > days[0]: d -= timedelta(days=1)
        return str(d)
    def rule(wd_old, wd_new, monthly):
        out, d, end = set(), date.fromisoformat(days[0]), date.fromisoformat(last) + timedelta(days=70)
        while d <= end:
            wd = wd_new if d >= date(2025, 9, 1) else wd_old
            if d.weekday() == wd and (not monthly or d.day > monthrange(d.year, d.month)[1] - 7): out.add(back(d))
            d += timedelta(days=1)
        return out
    def real(calc, name):
        l = listed.get(name) or []
        return sorted({x for x in calc if not l or x < l[0]} | set(l)) if l else sorted(calc)
    months = lambda l: sorted({max(x for x in l if x[:7] == m) for m in {x[:7] for x in l}})
    stock = next((listed[s] for s in ("RELIANCE", "SBIN", "INFY") if s in listed), [])
    return {"NIFTY": real(rule(3, 1, False), "NIFTY"), "SENSEX": real(rule(1, 3, False), "SENSEX"), "MONTH": real(rule(3, 1, True), "") if not stock else sorted({x for x in rule(3, 1, True) if x < stock[0]} | set(months(stock)))}


GOT, SPAN = [False], 2                                     # Dhan refuses more than 2 dates in one option request, for every candle size (checked 1 Jan 2027)


def roll(api, sid, seg, inst, flag, step, side, a, b):
    j = api.post("rollingoption", dict(exchangeSegment=seg, interval="1", securityId=int(sid), instrument=inst, expiryFlag=flag, expiryCode=1, strike=step,
                                       drvOptionType="CALL" if side == "CE" else "PUT", requiredData=OPT_FIELDS, fromDate=a, toDate=b))
    d = columns((j.get("data") or {}).get(side.lower()) or {}, dict(o="open", h="high", l="low", c="close", v="volume", q="oi", i="iv", k="strike"))
    if d is None or not len(d["t"]): return None
    day = day_of(d["t"]); lo, hi = ((date.fromisoformat(x) - date(1970, 1, 1)).days for x in (a, b))
    d = {k: v[(day >= lo) & (day <= hi)] for k, v in d.items()}
    # the feed follows the ATM strike: when the strike changes, the open/high/low of that minute can still belong to the old strike, so only the last price is kept
    if len(d["t"]):
        new = np.concatenate([[False], (d["k"][1:] != d["k"][:-1])])
        for c in "ohl": d[c][new] = d["c"][new]
        d["h"] = np.maximum.reduce([d["o"], d["h"], d["l"], d["c"]]); d["l"] = np.minimum.reduce([d["o"], d["h"], d["l"], d["c"]])
    return d


def windows(days, span):
    """groups of missing dates, each inside `span` calendar days"""
    out = []
    for d in days:
        if out and (date.fromisoformat(d) - date.fromisoformat(out[-1][0])).days < span: out[-1].append(d)
        else: out.append([d])
    return out


def option_month(api, pool, name, u, root, month, days, steps, span):
    path = root / "o" / name / f"{month}.bin"
    have = codec.load_options(path) if path.exists() else {}
    flag = "WEEK" if name in WEEKLY else "MONTH"
    seg = "BSE_FNO" if name == "SENSEX" else "NSE_FNO"
    inst = "OPTSTK" if u["type"] == "stock" else "OPTIDX"
    jobs = []
    for s in steps:
        for side in ("CE", "PE"):
            step = "ATM" if not s else f"ATM{s:+d}"
            done = have.get(f"{step}|{side}", (None, set()))[1]
            jobs += [(step, side, w) for w in windows([d for d in days if d not in done], span)]
    if not jobs: return 0
    def one(j):
        try: return j, roll(api, u["id"], seg, inst, flag, j[0], j[1], j[2][0], j[2][-1]), None
        except (OutOfTime, Blocked, TokenDead, ValueError) as e: return j, None, e
    err, empty, recent = None, [], str(datetime.now(IST).date() - timedelta(days=4))
    for (step, side, w), d, e in pool.map(one, jobs):
        if e: err = e if err is None or isinstance(e, TokenDead) else err; continue
        k = f"{step}|{side}"
        old, done = have.get(k, (None, set()))
        got = {iso(x) for x in np.unique(day_of(d["t"]))} if d else set()
        have[k] = (merge(old, d) or {c: np.array([]) for c in codec.OPTION}, done | got)
        if len(got) < len(w): empty.append((k, [x for x in w if x not in got and x < recent]))
        GOT[0] = GOT[0] or bool(got)
    for k, w in empty:                                     # an old day without prices is final once Dhan has answered other requests properly in this run
        if GOT[0]: have[k] = (have[k][0], have[k][1] | set(w))
    codec.save_options(path, have)
    if err: raise err
    return len(jobs)


AVG = {k: "AVG_" + re.sub("[^A-Z]+", "_", k.upper()).strip("_") for k in SEC["stocks"]}


def averages(root):
    """One line per sector from the real candles of its F&O stocks, every stock with the same weight: yesterday's level x average of (price / yesterday's close).
    Used where the official sector index is not downloaded. High and low are averages of the stocks' highs and lows, so they are approximate."""
    for sec, names in SEC["stocks"].items():
        L = [(h.get("base", 5), d) for h, d in (codec.load_candles(root / "c" / f"{n}.bin") for n in names if (root / "c" / f"{n}.bin").exists()) if len(d["t"])]
        if not L: continue
        fine = [x for x in L if x[0] == 1]; base = 1 if len(fine) >= .7 * len(L) else 5; L = [d for b, d in L if b == base]
        if len(L) < 2: continue
        T = np.unique(np.concatenate([d["t"] for d in L])); D = day_of(T); S = {k: np.zeros(len(T)) for k in "ohlcv"}; N = np.zeros(len(T))
        for d in L:
            day = day_of(d["t"]); u, first = np.unique(day, return_index=True)
            if len(u) < 2: continue
            prev = np.concatenate([[np.nan], d["c"][first[1:] - 1]]); j = np.minimum(np.searchsorted(u, D), len(u) - 1); pc = np.where(u[j] == D, prev[j], np.nan); ok = pc > 0                # only days on which the stock traded
            at = np.searchsorted(d["t"], T, side="right") - 1; real = (at >= 0) & (d["t"][at] == T); last = d["c"][np.maximum(at, 0)]     # a missing candle keeps the last price (yesterday's close before the first trade)
            for k in "ohlc": S[k][ok] += np.where(real, d[k][at], last)[ok] / pc[ok]
            S["v"][ok] += np.where(real, d["v"][at] * d["c"][at] / 1e5, 0)[ok]; N[ok] += 1
        ok = N >= max(2, .5 * len(L)); T, D, N = T[ok], D[ok], N[ok]
        if not len(T): continue
        x = {k: S[k][ok] / N for k in "ohlc"}; level = 1000.0
        for d in np.unique(D):
            m = D == d
            for k in "ohlc": x[k][m] *= level
            level = x["c"][m][-1]
        codec.save_candles(root / "c" / f"{AVG[sec]}.bin", dict(t=T, **x, v=S["v"][ok]), base=base, **{"from": iso(D[0])})


def manifest(root, uni, listed):
    old = json.loads((root / "manifest.json").read_text()) if (root / "manifest.json").exists() else {}
    was = {s["s"]: s for s in old.get("symbols", [])}
    out, days = [], []
    for f in sorted((root / "c").glob("*.bin")):
        n = f.stem; h, d = codec.load_candles(f); u = uni.get(n) or was.get(n) or {}
        if not len(d["t"]): continue
        ds = [iso(x) for x in np.unique(day_of(d["t"]))]
        if n == "NIFTY": days = ds
        s = dict(s=n, type="sector" if n.startswith("AVG_") else u.get("type") or ("stock" if n not in INDICES else "index"), sector=SECTOR_OF.get(n, "Other"), lot=u.get("lot") or 0, base=h.get("base", 5), **{"from": ds[0]}, to=ds[-1], days=len(ds), n=len(d["t"]))
        if s["type"] != "stock": s["sector"] = "Index" if s["type"] == "index" else "Sector index"
        o = {}
        for p in sorted((root / "o" / n).glob("*.bin")):
            x = codec.load_options(p); o[p.stem] = {k: len(v[1]) for k, v in x.items() if len(v[0]["t"])}
        o = {m: v for m, v in o.items() if v}
        if o: s["opt"] = {"months": sorted(o), "flag": "WEEK" if n in WEEKLY else "MONTH", "series": sorted({k for v in o.values() for k in v}), "days": sum(v.get("ATM|CE", 0) for v in o.values())}
        out.append(s)
    m = dict(v=1, updated=f"{datetime.now(IST):%Y-%m-%d %H:%M} IST", symbols=out, sectorIndex={k: SEC["index"][k] if (root / "c" / f"{SEC['index'].get(k)}.bin").exists() else v for k, v in AVG.items() if (root / "c" / f"{SEC['index'].get(k)}.bin").exists() or (root / "c" / f"{v}.bin").exists()}, expiry=expiry_lists(days, listed) if days else {}, size_mb=round(size(root), 1))
    (root / "manifest.json").write_text(json.dumps(m, separators=(",", ":")))
    return m


size = lambda root: sum(f.stat().st_size for f in root.rglob("*") if f.is_file() and ".git" not in f.parts) / 1e6


def push(root):
    """The data branch always holds one commit only, so the repository does not grow every night."""
    g = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True)
    g("checkout", "--orphan", "fresh"); g("add", "-A"); g("commit", "-qm", f"data {datetime.now(IST):%Y-%m-%d %H:%M}"); g("branch", "-D", "data"); g("branch", "-m", "data")
    for k in range(4):
        r = g("push", "-f", "origin", "data")
        if r.returncode == 0: print(f"Saved to the data branch ({size(root):.0f} MB)", flush=True); return
        time.sleep(10 * (k + 1))
    print("Could not save:", r.stderr[-300:], flush=True); sys.exit(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="../data"); p.add_argument("--minutes", type=float, default=320); p.add_argument("--only", default="")
    p.add_argument("--force", action="store_true", help="also run in market hours"); p.add_argument("--push", action="store_true"); p.add_argument("--no-options", action="store_true")
    a = p.parse_args()
    root = Path(a.data); (root / "c").mkdir(parents=True, exist_ok=True)
    now = datetime.now(IST)
    if not a.force:                                       # your live scanners need the same Dhan limit from 8:25 to 15:45
        if now.weekday() < 5 and 505 <= now.hour * 60 + now.minute < 945: print("Market hours: nothing downloaded, so your live scanners keep the full Dhan limit. Tick 'force' to run anyway."); return
        stop = now.replace(hour=8, minute=25, second=0)
        while stop <= now or stop.weekday() > 4: stop += timedelta(days=1)
        a.minutes = min(a.minutes, (stop - now).total_seconds() / 60)
    begun = time.monotonic(); api = Dhan(begun + a.minutes * 60, CFG["requests_per_second"]); saved = [begun]
    r = requests.get(MASTER, timeout=120); r.raise_for_status()
    uni, listed = universe(r.text)
    only = {x.strip().upper() for x in a.only.split(",") if x.strip()}
    todo = {k: v for k, v in uni.items() if not only or k in only or k == "NIFTY"}
    print(f"{sum(v['type'] == 'stock' for v in uni.values())} F&O stocks, {sum(v['type'] != 'stock' for v in uni.values())} indices", flush=True)
    today = now.date() if now.hour * 60 + now.minute >= 945 else now.date() - timedelta(days=1)
    start = today - timedelta(days=CFG["days_back"]); why = "everything is complete"; bad = {}

    def checkpoint(force=False):
        if force or time.monotonic() - saved[0] > CFG["checkpoint_minutes"] * 60:
            manifest(root, uni, listed); saved[0] = time.monotonic()
            if a.push: push(root)

    try:
        with ThreadPoolExecutor(6) as pool:
            def one(x):
                try: return x[0], candles(api, *x, root, start, today), None
                except (OutOfTime, Blocked, TokenDead, ValueError) as e: return x[0], 0, e
            for k, n, e in pool.map(one, todo.items()):
                if isinstance(e, (TokenDead, OutOfTime)): raise e
                if e: bad[k] = str(e)
                elif not n: bad[k] = "no candles"
            print(f"Candles ready: {len(todo) - len(bad)} of {len(todo)} symbols, {api.count} requests, {(time.monotonic() - begun) / 60:.0f} min", flush=True)
            for f in (root / "c").glob("*.bin"):                     # names that left F&O
                if f.stem not in uni and not f.stem.startswith("AVG_"): f.unlink(); shutil.rmtree(root / "o" / f.stem, ignore_errors=True); print("No longer in F&O, removed:", f.stem, flush=True)
            averages(root); checkpoint(True)
            if a.no_options: return
            days = [iso(x) for x in np.unique(day_of(codec.load_candles(root / "c" / "NIFTY.bin")[1]["t"])) if iso(x) <= str(today)]
            span = SPAN
            months = sorted({d[:7] for d in days}, reverse=True)
            # near strikes first, so that something useful is there early
            order = lambda n: [0] + [x for k in range(1, n + 1) for x in (k, -k)]
            own = {}                                   # a symbol is asked only for days on which it traded
            for n in todo:
                if (root / "c" / f"{n}.bin").exists(): own[n] = {iso(x) for x in np.unique(day_of(codec.load_candles(root / "c" / f"{n}.bin")[1]["t"]))}
            idx = [n for n in CFG["index_options"] if n in own]
            stk = [n for n, u in todo.items() if n in own and u["type"] == "stock" and (CFG["stock_options"] == "ALL" or n in CFG["stock_options"])]
            plan = [(n, m, order(CFG["index_steps"])) for m in months for n in idx] + [(n, m, [0]) for m in months for n in stk]
            if CFG["stock_steps"]: plan += [(n, m, order(CFG["stock_steps"])) for m in months for n in stk]
            for i, (n, m, steps) in enumerate(plan):
                if size(root) > CFG["size_limit_mb"]: why = f"the size limit of {CFG['size_limit_mb']} MB is reached (GitHub Pages allows 1 GB)"; break
                try: done = option_month(api, pool, n, todo[n], root, m, [d for d in days if d[:7] == m and d in own[n]], steps, span)
                except (Blocked, ValueError) as e: bad[f"{n} options {m}"] = str(e); continue
                if done: print(f"{i + 1}/{len(plan)} {n} {m}: {done} requests, total {api.count}, {(time.monotonic() - begun) / 60:.0f} min", flush=True)
                checkpoint()
    except TokenDead as e:
        why = f"the Dhan token is not valid (or the data plan is not active). Put today's token in the DHAN_ACCESS_TOKEN secret and run again. Dhan said: {e}"
    except OutOfTime:
        why = "the time for this run is over. The next run continues from here."
    finally:
        if (root / "c" / "NIFTY.bin").exists(): checkpoint(True)
        for k, v in list(bad.items())[:40]: print("Problem:", k, "-", v)
        print(f"Stopped: {why}  Requests: {api.count}. Size: {size(root):.0f} MB", flush=True)
    if why.startswith("the Dhan token"): sys.exit(1)


if __name__ == "__main__":
    main()
