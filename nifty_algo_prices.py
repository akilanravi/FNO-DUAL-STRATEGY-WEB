"""Real Dhan premiums for the NIFTY algo backtest (docs/nifty_algo_bt.json), newest day first. Finished trades are kept, so it can run again and again.
Dhan's expired-options feed follows the ATM strike, so the bought strike is put together from the neighbouring feeds. Only last prices of minutes with trades count:
  buy  = first minute with a trade from the entry minute, at most 3 minutes later
  sell = the minute NIFTY hit the stop or lock (or 15:15), or the first minute with a trade in the 10 minutes after it; never the entry minute itself
  python nifty_algo_prices.py --minutes 60 [--push]"""
import argparse, json, subprocess, time
from datetime import date, datetime, timedelta
from pathlib import Path
import option_history as H, option_premium as P

OUT = Path("docs/nifty_algo_bt.json")
BUY, SELL, KIND = 12, 13, 14


def feed(day, side, step):
    """{minute: (price, volume, strike)} of ATM + step x 50 points for the nearest weekly expiry; None when Dhan did not answer"""
    j = H.post("/charts/rollingoption", dict(exchangeSegment="NSE_FNO", interval="1", securityId=13, instrument="OPTIDX", expiryFlag="WEEK", expiryCode=1, strike=f"ATM{step:+d}" if step else "ATM",
                                             drvOptionType="CALL" if side > 0 else "PUT", requiredData=["close", "volume", "strike", "spot"], fromDate=day, toDate=str(date.fromisoformat(day) + timedelta(days=1))))
    if j is None: return None
    d = (j.get("data") or {}).get("ce" if side > 0 else "pe") or {}; out = {}
    for t, c, v, k in zip(*[d.get(x) or [] for x in ("timestamp", "close", "volume", "strike")]):
        x = datetime.fromtimestamp(t, P.IST)
        if str(x.date()) == day and v > 0 and c > 0: out[x.hour * 60 + x.minute] = (float(c), float(v), float(k))
    return out


def price(t, get):
    """-> (buy, sell, kind) or None when Dhan did not answer. kind R real, N no trade in those minutes"""
    day, _, side, a, z, na, nz, _, k = t[:9]; found = []
    for spot, lo, hi in ((na, a, a + 3), (nz, max(z, a + 1), min(max(z, a + 1) + 10, 929))):
        n = round((k - spot) / 50); seen = {}
        for step in (n, n - 1, n + 1, n - 2, n + 2):
            if abs(step) > 10: continue
            f = get(day, side, step)
            if f is None: return None
            seen.update({m: f[m][0] for m in range(lo, hi + 1) if m in f and abs(f[m][2] - k) < 1})
            if lo in seen: break
        found.append(seen[min(seen)] if seen else None)
    if None in found: return None, None, "N"
    return found[0], found[1], "R"


def push(txt):
    g = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, timeout=300)
    for k in range(6):
        g("fetch", "-q", "--depth=1", "origin", "main"); g("reset", "-q", "--hard", "FETCH_HEAD"); OUT.write_text(txt); g("add", str(OUT))
        if g("diff", "--staged", "--quiet").returncode == 0: return
        g("commit", "-q", "-m", "chore: real premiums for the NIFTY algo backtest [skip ci]")
        if g("push", "-q", "origin", "HEAD:main").returncode == 0: return
        time.sleep(5 + 5 * k)
    raise SystemExit("could not push the prices")


def main(minutes, do_push):
    J = json.loads(OUT.read_text()); T = J["trades"]; today = str(datetime.now(P.IST).date()); end = time.time() + minutes * 60; n = err = 0; last = time.time(); memo = {}; bad = ""
    def get(*k):
        if k not in memo: memo[k] = feed(*k)
        return memo[k]
    def store():
        J["prices_ist"] = datetime.now(P.IST).strftime("%Y-%m-%d %H:%M"); txt = json.dumps(J, separators=(",", ":")); OUT.write_text(txt)
        if do_push: push(txt)
    try:
        # the feed has expired contracts only, so a trade waits until its expiry is over
        for t in sorted((t for t in T if not t[KIND] and t[9] < today), key=lambda t: t[0], reverse=True):
            if time.time() > end or err > 25: break
            if len(memo) > 400: memo.clear()
            r = price(t, get)
            if r is None: err += 1; memo.clear(); continue
            t[BUY:] = list(r); n += 1
            if time.time() - last > 600: store(); last = time.time()
    except H.TokenDead as e: bad = str(e)
    if n: store()
    R = [t for t in T if t[KIND] == "R"]; k = {x: sum(t[KIND] == x for t in T) for x in "RN"}
    print(f"[NIFTY] {n} trades priced now; real {k['R']}, no trade {k['N']}, waiting {sum(not t[KIND] for t in T)}; no answer {err}; {dict(H.CALLS)}")
    if R:
        # right contract? on expiry day at 15:15 the premium must be close to the option's true value
        v = [t[SELL] - max((t[6] - t[8]) * t[2], 0) for t in R if t[0] == t[9] and t[4] == 915]
        if v: print(f"[NIFTY] expiry day 15:15 price minus true value: average {sum(v) / len(v):+.2f} over {len(v)} trades")
        q = sorted(t[BUY] / t[10] for t in R); w = sorted(t[SELL] - t[BUY] - t[11] + t[10] for t in R)
        print(f"[NIFTY] real buy / estimate: 10% {q[len(q) // 10]:.2f}, median {q[len(q) // 2]:.2f}, 90% {q[len(q) * 9 // 10]:.2f}; points per trade: real {sum(t[SELL] - t[BUY] for t in R) / len(R):+.2f}, estimate {sum(t[11] - t[10] for t in R) / len(R):+.2f}")
    if bad: raise SystemExit("STOPPED: the Dhan token is not valid any more. Renew DHAN_ACCESS_TOKEN and start again; priced trades are kept.")


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--minutes", type=float, default=60); a.add_argument("--push", action="store_true"); a = a.parse_args(); main(a.minutes, a.push)
