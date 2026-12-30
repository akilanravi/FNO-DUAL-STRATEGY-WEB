"""Real option prices for the finished trades of the strategy board, newest day first.
Contract still listed  -> its own 1-minute candles (option_premium.attach).
Contract expired       -> Dhan's expired-options feed, 1-minute, at most 2 days per request. That feed follows the ATM strike, so its OPEN can belong to the strike before:
                          only LAST prices of minutes with trades are used, and only of the strike that was bought (the feeds of ATM and its neighbours are put together per strike).
python option_history.py --minutes 300 [--from 2025-12-29] [--to 2026-12-26] [--only cpr_swing] [--push]
python option_history.py --audit 2026-12-28      prices the same trades with both sources and prints the difference; writes nothing"""
import argparse, json, subprocess, threading, time
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path
import requests
import strategy_board as B, option_premium as P

_L = threading.Lock(); _T = [0.0]; CALLS = Counter(); UP = {}; STOCK = {}; LOCKS = {}
GAP, THREADS = [.3], 3          # seconds between requests: slower after every refusal, slowly faster again


class TokenDead(Exception): pass


def post(path, body):
    import scanner_engine_time_filtered as eng
    for k in range(10):
        with _L: w = max(_T[0] - time.time(), 0); _T[0] = max(_T[0], time.time()) + GAP[0]
        time.sleep(w)
        try: r = requests.post(f"{eng.DHAN_BASE_URL}{path}", headers={**eng.dhan_headers(), "client-id": eng.DHAN_CLIENT_ID}, json=body, timeout=30)
        except requests.RequestException: CALLS["net"] += 1; time.sleep(2); continue
        CALLS[r.status_code] += 1
        if r.status_code == 200:
            GAP[0] = max(.27, GAP[0] * .998); return r.json()
        if r.status_code == 429 or "DH-904" in r.text:
            with _L: GAP[0] = min(1.5, GAP[0] * 1.08); _T[0] = max(_T[0], time.time() + 1 + k)
            continue
        if r.status_code in (401, 403) or "DH-901" in r.text or "Token" in r.text: raise TokenDead(r.text[:200])
        if "DH-907" in r.text: return {}                                  # Dhan has no data for this request
        CALLS[r.text[:90]] += 1; time.sleep(1)
    return None


def expiries(days):
    """monthly stock-option expiries: last Tuesday since September 2025, last Thursday before; the trading day before it when that is a holiday"""
    out = []; have = set(days); a, z = date.fromisoformat(days[0]), date.fromisoformat(days[-1]) + timedelta(days=62); y, m = a.year, a.month
    while date(y, m, 1) <= z:
        n = date(y + m // 12, m % 12 + 1, 1) - timedelta(days=1); wd = 1 if (y, m) >= (2025, 9) else 3; n -= timedelta(days=(n.weekday() - wd) % 7)
        while days[0] < str(n) < days[-1] and str(n) not in have: n -= timedelta(days=1)
        out.append({"2027-01-26": "2027-01-25"}.get(str(n), str(n))); y, m = y + m // 12, m % 12 + 1
    return out


def roll(inst, side, code, a, b, strike):
    """-> {day: {minute: (last price, volume, strike, spot)}} or None when Dhan did not answer"""
    j = post("/charts/rollingoption", dict(exchangeSegment="NSE_FNO", interval="1", securityId=int(inst["securityId"]), instrument="OPTIDX" if inst["instrument"] == "INDEX" else "OPTSTK", expiryFlag="MONTH", expiryCode=code, strike=strike,
                                           drvOptionType="CALL" if side == "CE" else "PUT", requiredData=["close", "volume", "strike", "spot"], fromDate=a, toDate=b))
    if j is None: return None
    d = (j.get("data") or {}).get("ce" if side == "CE" else "pe") or {}; out = {}
    for t, c, v, k, s in zip(*[d.get(x) or [] for x in ("timestamp", "close", "volume", "strike", "spot")]): x = datetime.fromtimestamp(t, P.IST); out.setdefault(str(x.date()), {})[x.hour * 60 + x.minute] = (float(c), float(v), float(k), float(s))
    return out


def needed(r, f):
    """the minutes that must be known for a fill to be final"""
    t, i, o, h = B.MIN(r[3]), f[1], f[3], f[4]; return set(range(t, (i if i is not None else t + 4) + 1)) | set(range(h, (o if o is not None else (929 if r[7] == "EOD" else h + 10)) + 1))


def stock(s, inst, a, b):
    """{day: {minute: (high, low, close)}}, fetched 60 days at a time and kept"""
    with LOCKS.setdefault(s, threading.Lock()):
        c = STOCK.get(s)
        if not c or a < c[0]:
            z = str(date.fromisoformat(b) - timedelta(days=60)); j = post("/charts/intraday", dict(securityId=str(inst["securityId"]), exchangeSegment=inst["exchangeSegment"], instrument=inst["instrument"], interval="1", oi=False, fromDate=z, toDate=str(date.fromisoformat(b) + timedelta(days=1))))
            if j is None: return None
            c = STOCK[s] = (z, {k: j.get(k) or [] for k in ("timestamp", "high", "low", "close")}, {})
        for d in (a, b):
            if d not in c[2]:
                T = c[1]["timestamp"]; q0 = datetime.fromisoformat(d).replace(tzinfo=P.IST).timestamp(); x, y = bisect_left(T, q0), bisect_left(T, q0 + 86400); c[2][d] = P.minutes({k: v[x:y] for k, v in c[1].items()}).get(d, {})
        return {d: c[2][d] for d in (a, b)}


def group(job):
    """all trades of one stock and side in a 2-day window -> [(row, option fields)] or None when Dhan did not answer"""
    s, side, L, inst, code, a, b, exp = job; M, A, out, miss = {}, {}, [], L
    lot0 = next((x[1] for x in P.master().get(s, [])), 0) or int(float(inst.get("lotSize") or 0))
    def fetch(st):
        q = roll(inst, side, code, a, b, st)
        if q is None: return False
        for dy, v in q.items():
            if st == "ATM": A.setdefault(dy, {}).update(v)
            for m, w in v.items():
                M.setdefault((dy, w[2]), {})[m] = w[:2]
                if st != "ATM" and m in A.get(dy, {}) and w[2] != A[dy][m][2]: UP[side] = (w[2] > A[dy][m][2]) == (st == "ATM+1")          # does +1 mean the higher strike?
        return True
    S = stock(s, inst, a, b if len({x[0] for x in L}) > 1 or b in {x[0] for x in L} else a)
    if S is None or not fetch("ATM"): return None
    done = {"ATM"}
    while True:
        left, want = [], Counter()
        for dy, r in miss:
            at = A.get(dy, {}); t = B.MIN(r[3]); near = next((m for m in range(t, t - 6, -1) if m in at), None) or next((m for m in range(t, t + 5) if m in at), None)
            if near is None: out.append((r, [None, 0, None, None, 0, "N" if at else "X", exp, 0, "", ""])); continue          # X: Dhan has no prices of this option
            k = at[near][2]; f = P.fill(M[(dy, k)], r, S.get(dy)); sp = at[near][3] / r[4] if at[near][3] else 1; lot = round(lot0 / sp) if abs(sp - 1) > .2 else lot0          # the stock was split later: same contract value
            gap = needed(r, f) - set(M[(dy, k)]); up = [m for m in gap if m in at and at[m][2] < k]; dn = [m for m in gap if m in at and at[m][2] > k]
            if gap and (up or dn) and len(done) < 4: left.append((dy, r)); want["ATM+1" if bool(up) == UP.get(side, True) else "ATM-1"] += 1; continue
            out.append((r, P.priced(s, k, lot, f, exp)))
        if not left: return out
        nxt = [w for w, _ in want.most_common() if w not in done] or [w for w in ("ATM+1", "ATM-1") if w not in done]
        if not nxt: done.update(("x", "y")); miss = left; continue
        if not fetch(nxt[0]): return None
        done.add(nxt[0]); miss = left


def push(days):
    """saves the finished days on main; the totals are rebuilt after the pull, so nothing written meanwhile gets lost"""
    def g(*a):
        r = subprocess.run(["git", *a], capture_output=True, text=True)
        if r.returncode and a[0] not in ("diff",): print("[GIT]", a[0], (r.stderr or r.stdout)[-300:].strip(), flush=True)
        return r.returncode == 0
    keep = {d: (B.OUT / f"{d}.json").read_text() for d in days}
    for _ in range(6):
        if g("fetch", "-q", "origin", "main") and g("reset", "-q", "--hard", "origin/main"):
            for d, x in keep.items(): (B.OUT / f"{d}.json").write_text(x)
            B.reindex(); g("add", "docs/board")
            if g("diff", "--cached", "--quiet"): return
            g("commit", "-qm", "chore: real option prices for past days [skip ci]")
            if g("push", "origin", "HEAD:main"): print(f"[GIT] saved {len(keep)} days", flush=True); return
        time.sleep(10)
    print("[GIT] could not save", flush=True)


def extras():
    """trades that were missing on days of the past year (research/board_5y.py) join their day once"""
    f = Path("research/board_extra.json"); out = []
    if not f.exists(): return out
    for d, X in json.loads(f.read_text()).items():
        p = B.OUT / f"{d}.json"; R = json.loads(p.read_text())["rows"]; have = {tuple(r[:4]) for r in R}; new = [r for r in X if tuple(r[:4]) not in have]
        if new: p.write_text(json.dumps(dict(date=d, rows=sorted(R + new, key=lambda r: (r[3], r[1], r[0]), reverse=True)), separators=(",", ":"))); out.append(d)
    return out


def main(minutes, since=None, to=None, only=None, do_push=False, audit=None):
    import scanner_engine_time_filtered as eng
    now = datetime.now(P.IST); stop = now.replace(hour=8, minute=25, second=0)          # never while the live scanners need Dhan
    if now.weekday() < 5 and 505 <= now.hour * 60 + now.minute < 945 and not audit: print("[HIST] market hours: not started"); return
    stop = next(x for x in (stop + timedelta(days=k) for k in range(5)) if x > now and x.weekday() < 5); minutes = min(minutes, (stop - now).total_seconds() / 60)
    t0 = tp = time.time(); inst = eng.load_dhan_instrument_map(eng.WATCHLIST); days = sorted(f.stem for f in B.OUT.glob("20*.json")); ex = expiries(days); today = str(datetime.now(P.IST).date()); con = P.master(); n = Counter(); dead = ""
    buy = lambda d: next(x for x in ex if x >= str(date.fromisoformat(d) + timedelta(days=3))); code = lambda d: [x for x in ex if x >= d].index(buy(d)) + 1
    listed = {v[0][0] for v in con.values()}; first = min(listed) if listed else "9999"
    rd = lambda d: json.loads((B.OUT / f"{d}.json").read_text())["rows"]; wr = lambda d, R: (B.OUT / f"{d}.json").write_text(json.dumps(dict(date=d, rows=R), separators=(",", ":")))
    need = lambda r: r[7] in ("TARGET", "STOP", "EOD") and len(r) < 21 and (not only or r[0] == only); todo = [d for d in reversed(days) if (not since or d >= since) and (not to or d <= to) and d <= today]
    if audit: return check(audit, inst, buy(audit), code(audit), rd(audit))
    used = set(); ch = set(extras()); print("[HIST] days with added trades", len(ch), flush=True)
    for d in todo:
        if do_push and time.time() - tp > 900 and ch: push(sorted(ch)); ch = set(); tp = time.time()
        if d in used: continue
        if time.time() - t0 > minutes * 60: break
        if buy(d) >= first:                                            # the contract is still listed
            R = rd(d)
            if any(need(r) for r in R):
                try: post("/marketfeed/ltp", {"IDX_I": [13]})              # is the token alive?
                except TokenDead as x: dead = str(x); break
                P.attach(d, R, 9999); wr(d, R); ch.add(d); n["direct"] += sum(len(r) >= 21 for r in R)
            used.add(d); continue
        prev = str(date.fromisoformat(d) - timedelta(days=1)); pair = [prev, d] if prev in days and prev in todo and code(prev) == code(d) and buy(prev) == buy(d) else [d]; used |= set(pair); F = {x: rd(x) for x in pair}; G = {}
        for x in pair:
            for r in F[x]:
                if need(r) and r[1] in inst: G.setdefault((r[1], r[2]), []).append((x, r))
        if not G: continue
        a = pair[0]; b = pair[-1] if len(pair) == 2 else str(date.fromisoformat(a) + timedelta(days=1))
        try:
          with ThreadPoolExecutor(THREADS) as ex_: res = list(ex_.map(group, [(s, side, L, inst[s], code(a), a, b, buy(a)) for (s, side), L in G.items()]))
        except TokenDead as x: dead = str(x); break                      # nothing of this pair is saved
        for z in res:
            if z is None: n["no answer"] += 1; continue
            for r, f in z: r[11:] = f; n[f[5]] += 1
        for x in pair: wr(x, F[x]); ch.add(x)
        print(f"[HIST] {pair} real {sum(len(r) >= 21 and r[16] == 'R' for x in pair for r in F[x])} no trade {sum(len(r) >= 21 and r[16] == 'N' for x in pair for r in F[x])} of {sum(map(len, F.values()))}, {dict(CALLS)}, gap {GAP[0]:.2f}, {time.time() - t0:.0f}s", flush=True)
    print("[HIST] done", dict(n), dict(CALLS), "oldest", min(used) if used else "-", flush=True)
    if do_push and ch: push(sorted(ch))
    if not do_push: B.reindex()
    if dead: raise SystemExit("[HIST] STOPPED: the Dhan token is not valid any more. Renew DHAN_ACCESS_TOKEN and start again; finished days are kept. " + dead)


def check(day, inst, exp, code, rows):
    """the same trades priced from the real contract and from the expired-options feed"""
    import copy, statistics as S
    rows = [r[:11] for r in rows if r[7] in ("TARGET", "STOP", "EOD") and r[1] in inst]; A, Z = copy.deepcopy(rows), {}; P.attach(day, A, 9999); G = {}
    for r in rows: G.setdefault((r[1], r[2]), []).append((day, r))
    with ThreadPoolExecutor(THREADS) as ex_:
        for z in ex_.map(group, [(s, side, L, inst[s], code, day, str(date.fromisoformat(day) + timedelta(days=1)), exp) for (s, side), L in G.items()]):
            for r, f in z or []: Z[tuple(r[:4])] = f
    n = Counter(); db, ds, dn, big, ta, tz = [], [], [], [], 0, 0
    for r in A:
        f = Z.get(tuple(r[:4])); k = (r[16] if len(r) >= 21 else "-", f[5] if f else "-"); n[k] += 1
        if k != ("R", "R"): continue
        if r[11] != f[0]: n["other strike"] += 1; continue
        db.append(abs(f[2] / r[13] - 1) * 100); ds.append(abs(f[3] / r[14] - 1) * 100); dn.append(f[4] - r[15]); ta += r[15]; tz += f[4]
        if abs(f[4] - r[15]) > 1500: big.append((r[1], r[2], r[3], r[13:16], r[19:21], f[2:5], f[8:10]))
    q = lambda v, p: round(sorted(v)[int(len(v) * p)], 2); print("[AUDIT]", day, "real contract / feed:", dict(n)); print("[AUDIT] buy diff % median, 90%, max", q(db, .5), q(db, .9), max(db), "| sell", q(ds, .5), q(ds, .9), max(ds), "| net per lot: contract", round(ta / len(dn), 1), "feed", round(tz / len(dn), 1), "mean diff", round(S.mean(dn), 1), "same to the rupee", sum(abs(x) < 1 for x in dn), "of", len(dn)); print("[AUDIT] biggest", big[:12], len(big), dict(CALLS))


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--minutes", type=float, default=150); a.add_argument("--from", dest="since"); a.add_argument("--to"); a.add_argument("--only"); a.add_argument("--push", action="store_true"); a.add_argument("--audit"); a = a.parse_args(); main(a.minutes, a.since, a.to, a.only, a.push, a.audit)
