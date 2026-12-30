"""Option side of the strategy board: 1 lot of the ATM option for every trade, at REAL traded prices from Dhan.

Contract: strike nearest to the stock's entry price; nearest monthly expiry that is at least 3 days away.
Prices come from 1-minute candles and only minutes with real trades (volume > 0) count:
  buy  = last traded price of the first minute with a trade, from the entry time up to 5 minutes later
  sell = last traded price of the minute in which the stock reached target or stop (taken from the stock's 1-minute candles), or of the first minute with a trade up to 10 minutes later;
         at 15:15 the first trade from 15:15 to 15:29
  the stock reached target or stop before anyone traded the option = no price
  no trade in those minutes = no price ("N"); nothing is guessed.
Net = (sell - buy) x lot - charges(). The bid/ask spread is NOT in net; its usual cost is kept beside it, so the page can switch it on.
A board row gets 10 more fields: strike, lot, buy, sell (now, while open), net rupees, kind, expiry, usual spread cost, buy minute, sell minute.   kind: R real, L real and still open, N no real price, E old estimate (never counted)"""
from __future__ import annotations
import io, time
from datetime import date, datetime, timedelta, timezone
import pandas as pd, requests

IST = timezone(timedelta(hours=5, minutes=30)); _M = {"day": None, "con": {}}; _G = {}; _I = {}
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


def charges(buy, sell):
    """Zerodha / Dhan charges in rupees for one option bought for `buy` and sold for `sell` (premium x quantity), rates of zerodha.com/charges since 1 April 2026"""
    brokerage, stt, exch, sebi, stamp = 40.0, .0015 * sell, .0003553 * (buy + sell), 1e-6 * (buy + sell), 3e-5 * buy
    return brokerage + stt + exch + sebi + stamp + .18 * (brokerage + exch + sebi)


def money(sym, lot, a, b):
    """-> (net rupees after charges, usual bid/ask spread cost)"""
    return round((b - a) * lot - charges(a * lot, b * lot), 2), round(gap(sym) / 100 * (a + b) / 2 * lot, 2)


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
    """-> {minute: (last price, volume)} of one contract on one day, 1-minute candles; None when Dhan did not answer"""
    j = _post("/charts/intraday", dict(securityId=sid, exchangeSegment="NSE_FNO", instrument="OPTSTK", interval="1", oi=False, fromDate=day, toDate=str(date.fromisoformat(day) + timedelta(days=1))))
    if j is None: return None
    out = {}
    for t, c, v in zip(j.get("timestamp") or [], j.get("close") or [], j.get("volume") or []):
        d = datetime.fromtimestamp(t, IST)
        if str(d.date()) == day: out[d.hour * 60 + d.minute] = (float(c), float(v))
    return out


def stock_minutes(inst, a, b):
    """1-minute candles of the stock or index from day a to day b (at most 90 days) -> {day: {minute: (high, low, close)}}; None when Dhan did not answer"""
    j = _post("/charts/intraday", dict(securityId=str(inst["securityId"]), exchangeSegment=inst["exchangeSegment"], instrument=inst["instrument"], interval="1", oi=False, fromDate=a, toDate=str(date.fromisoformat(b) + timedelta(days=1))))
    return None if j is None else minutes(j)


def minutes(j):
    out = {}
    for t, h, l, c in zip(*[j.get(k) or [] for k in ("timestamp", "high", "low", "close")]):
        d = datetime.fromtimestamp(t, IST); out.setdefault(str(d.date()), {})[d.hour * 60 + d.minute] = (float(h), float(l), float(c))
    return out


def hit(S, r):
    """the minute in which the stock reached the target or stop of a board row; the last minute of that 5-minute candle when the 1-minute candles do not show it"""
    x = MIN(r[8]); up = (r[2] == "CE") == (r[7] == "TARGET"); lv = r[5] if r[7] == "TARGET" else r[6]; e = next((S[m][2] for m in range(MIN(r[3]), x + 5) if m in S), None)
    if e is None: return x + 4
    q = r[4] / e if abs(r[4] / e - 1) > .2 else 1                          # split since then
    return next((m for m in range(x, x + 5) if m in S and (S[m][0] * q >= lv - .011 if up else S[m][1] * q <= lv + .011)), x + 4)


def fill(b, r, S=None):
    """-> (buy, buy minute, sell, sell minute, minute of the exit) of a board row from {minute: (last price, volume)} and the stock's minutes; a side without a real trade is None"""
    ok = lambda m: m in b and b[m][1] > 0 and b[m][0] > 0; t = MIN(r[3]); i = next((m for m in range(t, t + 5) if ok(m)), None)
    if r[7] not in ("TARGET", "STOP", "EOD") or not r[8]: return (b[i][0] if i is not None else None), i, None, None, None
    h = 915 if r[7] == "EOD" else hit(S or {}, r)
    if i is None or i > h: return None, i, None, None, h
    o = next((m for m in range(max(h, i + 1), 930 if r[7] == "EOD" else h + 11) if ok(m)), None)
    return b[i][0], i, (b[o][0] if o else None), o, h


HM = lambda m: f"{m // 60:02d}:{m % 60:02d}"


def priced(sym, k, lot, f, x):
    """the 10 option fields of a finished row"""
    a, i, b, o = f[:4]
    if not a or not b: return [k, lot, None, None, 0, "N", x, 0, "", ""]
    n, g = money(sym, lot, a, b); return [k, lot, a, b, n, "R", x, g, HM(i), HM(o)]


def attach(day, rows, budget=70):
    """Adds or finishes the option fields of a day's rows; at most `budget` candle requests per call, the rest follow at the next scan."""
    now = datetime.now(IST); nm = now.hour * 60 + now.minute if str(now.date()) == day else 9999
    ready = lambda r: nm >= (MIN(r[3]) + 5 if r[7] == "OPEN" else 930 if r[7] == "EOD" else MIN(r[8]) + 5)
    todo = [r for r in rows if r[7] != "NODATA" and (len(r) < 21 or r[16] == "L")]; memo, used, ST = {}, 0, {}
    import scanner_engine_time_filtered as eng
    if not _I: _I.update(eng.load_dhan_instrument_map(eng.WATCHLIST))
    for r in sorted(todo, key=lambda r: (r[7] == "OPEN", r[3])):
        c = contract(r[1], r[2], r[4], day)
        if c is None: r[11:] = [None, 0, None, None, 0, "N", "", 0, "", ""]; continue
        x, lot, k, sid = c
        if r[7] == "OPEN" and len(r) >= 21 and r[13]: continue              # entry already priced; the live price comes below
        if sid not in memo:
            if used >= budget: continue
            memo[sid] = candles(sid, day); used += 1
        if memo[sid] is None: continue                                      # no answer: try again at the next scan
        if r[7] in ("TARGET", "STOP") and r[1] not in ST:
            if used >= budget: continue
            ST[r[1]] = stock_minutes(_I[r[1]], day, day) if r[1] in _I else {}; used += 1
        if ST.get(r[1], {}) is None: continue
        f = fill(memo[sid], r, ST.get(r[1], {}).get(day))
        if r[7] == "OPEN":
            if f[0]: r[11:] = [k, lot, f[0], f[0], 0, "L", x, 0, HM(f[1]), ""]
        elif (f[0] and f[2]) or (ready(r) and nm >= (MIN(r[8]) + 15)): r[11:] = priced(r[1], k, lot, f, x)
    live = {contract(r[1], r[2], r[4], day)[3]: 0 for r in rows if len(r) >= 21 and r[16] == "L"}
    if live:
        q = ((_post("/marketfeed/ltp", {"NSE_FNO": [int(s) for s in list(live)[:900]]}) or {}).get("data") or {}).get("NSE_FNO") or {}
        for r in rows:
            if len(r) >= 21 and r[16] == "L":
                p = (q.get(contract(r[1], r[2], r[4], day)[3]) or {}).get("last_price")
                if p: r[14] = float(p)
                r[15], r[18] = money(r[1], r[12], r[13], r[14])
    print(f"[OPT] {day}: {len(todo)} rows to price, {used} requests, {sum(len(r) >= 21 for r in rows)} of {len(rows)} done", flush=True); return rows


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
