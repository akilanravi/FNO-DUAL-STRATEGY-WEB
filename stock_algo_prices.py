"""Real option premiums for the backtest trades of the stock option algo (docs/stock_algo_bt.json), newest first. Method: option_history.py (real traded prices only, nothing guessed).
Every run continues where the last one stopped.   python stock_algo_prices.py --minutes 300 [--push] [--force]
Trade row: day, stock, side, in_min, out_min, entry, exit, stop, target, why (1 target, -1 stop, 0 15:15), stock move %, then strike, lot, buy, sell, net rupees, kind, expiry, usual spread cost, buy time, sell time"""
import argparse, json, subprocess, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path
import option_history as O, option_premium as P

F = Path(__file__).resolve().parent / "docs" / "stock_algo_bt.json"
HM = lambda m: f"{m // 60:02d}:{m % 60:02d}"
row = lambda t: ["sa", t[1], "CE" if t[2] > 0 else "PE", HM(t[3]), t[5], t[8], t[7], {1: "TARGET", -1: "STOP", 0: "EOD"}[t[9]], HM(t[4] - 5 if t[9] else 915), t[6], t[10]]


def group(job):
    """option_history.group, but it also follows the bought strike when the stock moved 2 or 3 strikes away (big winners and losers would be missing otherwise)"""
    s, side, L, inst, code, a, b, exp = job; M, A, out = {}, {}, []
    lot0 = next((x[1] for x in P.master().get(s, [])), 0) or int(float(inst.get("lotSize") or 0))
    def fetch(k):
        q = O.roll(inst, side, code, a, b, "ATM" if not k else f"ATM{k:+d}")
        if q is None: return False
        for dy, v in q.items():
            if not k: A.setdefault(dy, {}).update(v)
            for m, w in v.items():
                M.setdefault((dy, w[2]), {}).setdefault(m, w[:2])
                if k and m in A.get(dy, {}) and w[2] != A[dy][m][2]: O.UP[side] = (w[2] > A[dy][m][2]) == (k > 0)          # does + mean the higher strike?
        return True
    S = O.stock(s, inst, a, b if any(x[0] == b for x in L) else a)
    if S is None or not fetch(0): return None
    done, miss = {0}, L
    while miss:
        left, want = [], Counter()
        for dy, r in miss:
            at = A.get(dy, {}); t = P.MIN(r[3]); near = next((m for m in range(t, t - 6, -1) if m in at), None) or next((m for m in range(t, t + 5) if m in at), None)
            if near is None: out.append((r, [None, 0, None, None, 0, "N" if at else "X", exp, 0, "", ""])); continue
            k = at[near][2]; f = P.fill(M[(dy, k)], r, S.get(dy)); sp = at[near][3] / r[4] if at[near][3] else 1; lot = round(lot0 / sp) if abs(sp - 1) > .2 else lot0
            gap = O.needed(r, f) - set(M[(dy, k)]); hi = [m for m in gap if m in at and at[m][2] < k]; lo = [m for m in gap if m in at and at[m][2] > k]; sign = 1 if bool(hi) == O.UP.get(side, True) else -1; nx = next((j * sign for j in (1, 2, 3) if j * sign not in done), None)
            if (hi or lo) and nx: left.append((dy, r)); want[nx] += 1; continue
            out.append((r, P.priced(s, k, lot, f, exp)))
        if left and not fetch(want.most_common(1)[0][0]): return None
        done.add(want.most_common(1)[0][0]) if left else None; miss = left
    return out


def save(B, push):
    text = json.dumps(B, separators=(",", ":")); F.write_text(text)
    if not push: return
    g = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True)
    for k in range(6):
        g("fetch", "-q", "--depth=1", "origin", "main"); g("reset", "-q", "--hard", "FETCH_HEAD"); F.write_text(text); g("add", str(F))
        if g("diff", "--cached", "--quiet").returncode == 0: return
        g("commit", "-qm", "chore: stock option algo, real option prices [skip ci]")
        if g("push", "-q", "origin", "HEAD:main").returncode == 0: return print("[SA] saved", flush=True)
        time.sleep(6 * (k + 1))
    print("[SA] could not save", flush=True)


def main(minutes, push, force):
    import scanner_engine_time_filtered as eng
    now = datetime.now(P.IST)
    if now.weekday() < 5 and 505 <= now.hour * 60 + now.minute < 945 and not force: return print("[SA] market hours: not started")
    stop = next(x for x in (now.replace(hour=8, minute=25, second=0) + timedelta(days=k) for k in range(5)) if x > now and x.weekday() < 5); minutes = min(minutes, (stop - now).total_seconds() / 60)
    B = json.loads(F.read_text()); T = B["trades"]; days = B["days"]; ex = O.expiries(days); inst = eng.load_dhan_instrument_map(sorted({t[1] for t in T})); con = P.master(); listed = min(v[0][0] for v in con.values()); t0 = tp = time.time(); n = Counter(); dead = ""
    buy = lambda d: next(x for x in ex if x >= str(date.fromisoformat(d) + timedelta(days=3))); code = lambda d: [x for x in ex if x >= d].index(buy(d)) + 1
    todo = {}
    for i, t in enumerate(T):
        if len(t) < 21: todo.setdefault(t[0], []).append(i)
    used = set(); print("[SA] to price", sum(map(len, todo.values())), "of", len(T), "missing ids", sorted({t[1] for t in T} - set(inst)), flush=True)
    for d in sorted(todo, reverse=True):
        if d in used: continue
        if time.time() - t0 > minutes * 60: break
        if time.time() - tp > 900: B["priced"] = f"{datetime.now(P.IST):%Y-%m-%d %H:%M}"; save(B, push); tp = time.time()
        if buy(d) >= listed:                                            # the contract can still be traded: its own candles
            R = [row(T[i]) for i in todo[d]]
            try: O.post("/marketfeed/ltp", {"IDX_I": [13]})
            except O.TokenDead as x: dead = str(x); break
            P.attach(d, R, 9999); used.add(d)
            for i, r in zip(todo[d], R):
                if len(r) >= 21: T[i][11:] = r[11:21]; n[r[16]] += 1
            continue
        k = days.index(d); prev = days[k - 1] if k else ""; pair = [prev, d] if prev in todo and prev not in used and prev == str(date.fromisoformat(d) - timedelta(days=1)) and code(prev) == code(d) and buy(prev) == buy(d) else [d]; used |= set(pair); G = {}
        for x in pair:
            for i in todo[x]:
                if T[i][1] in inst: G.setdefault((T[i][1], "CE" if T[i][2] > 0 else "PE"), []).append((x, row(T[i]), i))
        a = pair[0]; b = pair[-1] if len(pair) == 2 else str(date.fromisoformat(a) + timedelta(days=1)); J = [(s, side, [(x, r) for x, r, _ in L], inst[s], code(a), a, b, buy(a)) for (s, side), L in G.items()]; key = {id(r): i for L in G.values() for _, r, i in L}
        try:
            with ThreadPoolExecutor(O.THREADS) as pool: res = list(pool.map(group, J))
        except O.TokenDead as x: dead = str(x); break
        for z in res:
            if z is None: n["no answer"] += 1; continue
            for r, f in z: T[key[id(r)]][11:] = f; n[f[5]] += 1
        if len(used) % 20 < 2: print(f"[SA] {d} {dict(n)} {dict(O.CALLS)} {time.time() - t0:.0f}s", flush=True)
    B["priced"] = f"{datetime.now(P.IST):%Y-%m-%d %H:%M}"; save(B, push); print("[SA] done", dict(n), "left", sum(len(t) < 21 for t in T), flush=True)
    if dead: raise SystemExit("[SA] STOPPED: the Dhan token is not valid any more. Renew DHAN_ACCESS_TOKEN and start again; priced trades are kept. " + dead)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--minutes", type=float, default=300); a.add_argument("--push", action="store_true"); a.add_argument("--force", action="store_true"); a = a.parse_args(); main(a.minutes, a.push, a.force)
