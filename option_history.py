"""Replaces estimated option prices on the strategy board with REAL ones, newest day first (Dhan expired-options data: at most 2 days per request, so a year takes many evenings).
python option_history.py --minutes 150 [--from 2026-12-21]"""
import argparse, json, time
from datetime import date, datetime, timedelta
import strategy_board as B, option_premium as P


def expiries(days):
    """monthly stock-option expiries: last Tuesday, or the trading day before it when that is a holiday"""
    out = []; a, z = date.fromisoformat(days[0]), date.fromisoformat(days[-1]) + timedelta(days=62); y, m = a.year, a.month
    while date(y, m, 1) <= z:
        n = date(y + m // 12, m % 12 + 1, 1) - timedelta(days=1); n -= timedelta(days=(n.weekday() - 1) % 7)
        while days[0] < str(n) < days[-1] and str(n) not in days: n -= timedelta(days=1)
        out.append({"2027-01-26": "2027-01-25"}.get(str(n), str(n))); y, m = y + m // 12, m % 12 + 1
    return out


def roll(inst, side, code, a, b, strike):
    """-> {day: {minute: (open, close, strike, spot)}} or None when Dhan refuses"""
    j = P._post("/charts/rollingoption", dict(exchangeSegment="NSE_FNO", interval="5", securityId=int(inst["securityId"]), instrument="OPTIDX" if inst["instrument"] == "INDEX" else "OPTSTK", expiryFlag="MONTH", expiryCode=code, strike=strike,
                                              drvOptionType="CALL" if side == "CE" else "PUT", requiredData=["open", "close", "strike", "spot"], fromDate=a, toDate=b))
    if j is None: return None
    d = (j.get("data") or {}).get("ce" if side == "CE" else "pe") or {}; out = {}
    for t, o, c, k, s in zip(*[d.get(x) or [] for x in ("timestamp", "open", "close", "strike", "spot")]): x = datetime.fromtimestamp(t, P.IST); out.setdefault(str(x.date()), {})[(x.hour * 60 + x.minute) // 5 * 5] = (float(o), float(c), float(k), float(s))
    return out


def main(minutes, since=None, only=None):
    import scanner_engine_time_filtered as eng
    t0 = time.time(); inst = eng.load_dhan_instrument_map(eng.WATCHLIST); days = sorted(f.stem for f in B.OUT.glob("20*.json")); ex = expiries(days); todo = [d for d in reversed(days) if not since or d >= since]; done = real = calls = 0; used = set()
    exp = lambda d: next(i for i, x in enumerate([x for x in ex if x >= d]) if [x for x in ex if x >= d][i] >= str(date.fromisoformat(d) + timedelta(days=3)))
    for d in todo:
        if d in used: continue
        prev = str(date.fromisoformat(d) - timedelta(days=1)); pair = [prev, d] if prev in days and prev in todo and exp(prev) == exp(d) else [d]; used |= set(pair)
        F = {x: json.loads((B.OUT / f"{x}.json").read_text())["rows"] for x in pair}; G = {}
        for x in pair:
            for r in F[x]:
                if r[7] in ("TARGET", "STOP", "EOD") and (len(r) < 18 or r[16] in "E") and r[1] in inst and (not only or r[0] == only): G.setdefault((r[1], r[2]), []).append((x, r))
        if not G: continue
        a = pair[0]; b = pair[-1] if len(pair) == 2 else str(date.fromisoformat(a) + timedelta(days=1)); full = True; x_ = [x for x in ex if x >= a][exp(a)]
        for (s, side), L in sorted(G.items(), key=lambda z: -len(z[1])):
            if time.time() - t0 > minutes * 60: full = False; break
            M = {}; miss = L
            for strike in ("ATM", "ATM+1", "ATM-1"):
                q = roll(inst[s], side, exp(a) + 1, a, b, strike); calls += 1
                if q is None: break
                for dy, v in q.items():
                    if strike == "ATM": M.setdefault((dy, "atm"), {}).update(v)
                    for m, w in v.items(): M.setdefault((dy, w[2]), {})[m] = w[:2]
                left = []
                for dy, r in miss:
                    at = M.get((dy, "atm"), {}); near = [m for m in at if B.MIN(r[3]) - 30 <= m <= B.MIN(r[3])]
                    if not near: continue
                    w = at[max(near)]; k = w[2]; p, o = P.prices(M.get((dy, k), {}), r)
                    if p and o and (strike == "ATM-1" or B.MIN(r[8]) // 5 * 5 in M[(dy, k)]):
                        f = w[3] / r[4] if w[3] else 1; lot = r[12] if len(r) >= 18 and r[12] else int(float(inst[s].get("lotSize") or 0)); lot = round(lot / f) if abs(f - 1) > .2 else lot          # the stock was split later: same contract value
                        if lot > 1: r[11:] = [k, lot, p, o, P.net(s, lot, p, o), "R", x_]; real += 1; continue
                    left.append((dy, r))
                miss = left
                if not miss: break
        for x in pair: (B.OUT / f"{x}.json").write_text(json.dumps(dict(date=x, rows=F[x]), separators=(",", ":")))
        done += len(pair); print(f"[HIST] {pair}: {sum(len(r) >= 18 and r[16] == 'R' for x in pair for r in F[x])} of {sum(map(len, F.values()))} real, {calls} requests, {time.time() - t0:.0f}s", flush=True)
        if not full: break
    B.reindex(); print(f"[HIST] {done} days, {real} trades got real prices, {calls} requests")


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--minutes", type=float, default=150); a.add_argument("--from", dest="since"); a.add_argument("--only", help="one strategy id, e.g. cpr_swing"); a = a.parse_args(); main(a.minutes, a.since, a.only)
