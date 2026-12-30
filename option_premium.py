"""Option side of the strategy board: 1 lot of the ATM option for every trade, at REAL traded prices from Dhan.

Contract: strike nearest to the stock's entry price; nearest monthly expiry that is at least 3 days away.
Entry premium = open of the option's 5-minute candle at the entry time (or its last trade before that); exit premium = close of the candle in which the stock
reached target or stop, or the 15:15 open. Net = after brokerage, taxes and the stock's usual bid/ask gap.
A board row gets 7 more fields: strike, lot, premium in, premium out (now, while open), net rupees, kind, expiry.   kind: R real, L real and still open, E estimated, N no option price"""
from __future__ import annotations
import io, time
from datetime import date, datetime, timedelta, timezone
import pandas as pd, requests

IST = timezone(timedelta(hours=5, minutes=30)); _M = {"day": None, "con": {}}; _G = {}
MIN = lambda t: int(t[:2]) * 60 + int(t[3:5])


def master():
    """{stock: [(expiry, lot, {(strike, side): security id})]} from Dhan's instrument list, once a day."""
    today = str(date.today())
    if _M["day"] == today: return _M["con"]
    import scanner_engine_time_filtered as eng
    m = pd.read_csv(io.StringIO(requests.get(eng.SCRIP_MASTER_URL, timeout=90).text), low_memory=False); m.columns = [c.strip() for c in m.columns]
    o = m[(m.SEM_EXM_EXCH_ID == "NSE") & m.SEM_INSTRUMENT_NAME.isin(["OPTSTK", "OPTIDX"])].copy(); o["sym"] = o.SEM_TRADING_SYMBOL.astype(str).str.extract(r"^(.*?)-[A-Za-z]{3}\d{4}-", expand=False); o["exp"] = o.SEM_EXPIRY_DATE.astype(str).str[:10]
    o = o[o.sym.notna()]; month = o[o.SEM_INSTRUMENT_NAME == "OPTSTK"].exp.unique(); o = o[o.exp.isin(month)]; con = {}      # indices: monthly contracts too
    for (s, x), g in o.groupby(["sym", "exp"]): con.setdefault(s, []).append((x, int(float(g.SEM_LOT_UNITS.iloc[0])), {(float(k), t): str(i) for k, t, i in zip(g.SEM_STRIKE_PRICE, g.SEM_OPTION_TYPE, g.SEM_SMST_SECURITY_ID)}))
    for v in con.values(): v.sort()
    if len(con) > 100: _M.update(day=today, con=con)
    return con


def contract(sym, side, spot, day):
    """-> (expiry, lot, strike, security id) or None"""
    need = str(date.fromisoformat(day) + timedelta(days=3))
    for x, lot, ids in master().get(sym, []):
        if x < need: continue
        k = min((a for a, t in ids if t == side), key=lambda a: abs(a - spot), default=None); return None if k is None else (x, lot, k, ids[(k, side)])


def gap(sym):
    """usual bid/ask gap of the ATM option in % of the premium (measured by options_radar.py)"""
    if not _G:
        try:
            import option_gap; _G.update(option_gap.load().table(str(date.today()))[0])
        except Exception as e: print(f"[OPT] gap table missing: {e!r}")
        _G.setdefault("", 1.5)
    return min(_G.get(sym, 1.5), 6.0)


def net(sym, lot, a, b):
    """rupees for 1 lot bought at a and sold at b, after charges and the bid/ask gap"""
    import scanner_engine_time_filtered as eng
    return round((b - a) * lot - eng.calc_indian_option_charges(a * lot, b * lot)["total_charges"] - gap(sym) / 100 * (a + b) / 2 * lot)


def _post(path, body):
    import scanner_engine_time_filtered as eng
    for k in range(5):
        eng._dhan_wait()
        try: r = requests.post(f"{eng.DHAN_BASE_URL}{path}", headers={**eng.dhan_headers(), "client-id": eng.DHAN_CLIENT_ID}, json=body, timeout=20)
        except requests.RequestException: continue
        if r.status_code == 200: return r.json()
        if r.status_code == 429: eng._dhan_wait(pause=2.0 + 2 * k); continue
        return None


def candles(sid, day):
    """-> {minute: (open, close)} of one contract on one day; Dhan stamps the first trade of a candle, so times are floored to 5 minutes"""
    j = _post("/charts/intraday", dict(securityId=sid, exchangeSegment="NSE_FNO", instrument="OPTSTK", interval="5", oi=False, fromDate=day, toDate=str(date.fromisoformat(day) + timedelta(days=1)))) or {}; out = {}
    for t, o, c in zip(j.get("timestamp") or [], j.get("open") or [], j.get("close") or []):
        d = datetime.fromtimestamp(t, IST); m = (d.hour * 60 + d.minute) // 5 * 5
        if str(d.date()) == day: out[m] = (out.get(m, (float(o),))[0], float(c))
    return out


def prices(b, r):
    """(premium in, premium out) of a finished board row from candles {minute: (open, close)}; None where there was no trade within 30 minutes"""
    def last(m, i):          # price of minute m, else the last close before it
        if m in b: return b[m][i]
        p = [x for x in b if m - 30 <= x < m]; return b[max(p)][1] if p else None
    return last(MIN(r[3]), 0), (last(MIN(r[8]), 0 if r[7] == "EOD" else 1) if r[8] else None)


def attach(day, rows, budget=70):
    """Adds or finishes the option fields of a day's rows; at most `budget` candle requests per call, the rest follow at the next scan."""
    todo = [r for r in rows if r[7] != "NODATA" and (len(r) < 18 or r[16] == "L")]
    if not todo: return rows
    memo, used = {}, 0
    for r in sorted(todo, key=lambda r: (r[7] == "OPEN", r[3])):
        c = contract(r[1], r[2], r[4], day)
        if c is None: r[11:] = [None, 0, None, None, 0, "N", ""]; continue
        x, lot, k, sid = c
        if r[7] == "OPEN" and len(r) >= 18 and r[13]: continue              # entry already priced; the live price comes below
        if sid not in memo:
            if used >= budget: continue
            memo[sid] = candles(sid, day); used += 1
        a, b = prices(memo[sid], r)
        if r[7] == "OPEN":
            if a: r[11:] = [k, lot, a, max(memo[sid].items())[1][1], 0, "L", x]
        elif a and b: r[11:] = [k, lot, a, b, net(r[1], lot, a, b), "R", x]
        elif memo[sid] is not None: r[11:] = [k, lot, None, None, 0, "N", x]
    live = {contract(r[1], r[2], r[4], day)[3]: 0 for r in rows if len(r) >= 18 and r[16] == "L"}
    if live:
        q = ((_post("/marketfeed/ltp", {"NSE_FNO": [int(s) for s in list(live)[:900]]}) or {}).get("data") or {}).get("NSE_FNO") or {}
        for r in rows:
            if len(r) >= 18 and r[16] == "L":
                p = (q.get(contract(r[1], r[2], r[4], day)[3]) or {}).get("last_price")
                if p: r[14] = float(p)
                r[15] = net(r[1], r[12], r[13], r[14])
    print(f"[OPT] {day}: {len(todo)} rows to price, {used} requests, {sum(len(r) >= 18 for r in rows)} of {len(rows)} done", flush=True); return rows


def atm(px, now):
    """docs/board/atm.json: ATM strike, lot, CE and PE premium of every stock and index. px: {stock: price now}
    Of the 5 strikes nearest to the price it takes the nearest one whose CE and PE prices agree with each other (put-call parity within 1.5%);
    a strike that nobody trades keeps an old price and would show a wrong premium."""
    import json
    from pathlib import Path
    need = str(now.date() + timedelta(days=3)); C = {}; q = {}
    for s, p in px.items():
        m = next((x for x in master().get(s, []) if x[0] >= need), None)
        if m and p: C[s] = (m, sorted((k for k, t in m[2] if t == "CE" and (k, "PE") in m[2]), key=lambda k: abs(k - p))[:5])
    ids = [int(m[2][(k, t)]) for m, K in C.values() for k in K for t in ("CE", "PE")]
    for i in range(0, len(ids), 900): time.sleep(1.1 if i else 0); q.update(((_post("/marketfeed/ltp", {"NSE_FNO": ids[i:i + 900]}) or {}).get("data") or {}).get("NSE_FNO") or {})
    f = lambda i: float((q.get(str(i)) or {}).get("last_price") or 0) or None; rows = {}
    for s, (m, K) in C.items():
        z = [(k, f(m[2][(k, "CE")]), f(m[2][(k, "PE")])) for k in K]; good = [x for x in z if x[1] and x[2] and abs(x[1] - x[2] - (px[s] - x[0])) <= .015 * px[s]]; x = (good or [(K[0], None, None)])[0]; rows[s] = [x[0], m[1], x[1], x[0], x[2], m[0]]
    if sum(r[2] is not None for r in rows.values()) < 50: print("[OPT] ATM prices not updated"); return
    Path("docs/board/atm.json").write_text(json.dumps(dict(updated_ist=now.strftime("%Y-%m-%d %H:%M"), cols="ce_strike lot ce pe_strike pe expiry".split(), rows=rows), separators=(",", ":"))); print(f"[OPT] ATM prices of {len(rows)} stocks, no fair price for {[s for s, r in rows.items() if r[2] is None]}", flush=True)
