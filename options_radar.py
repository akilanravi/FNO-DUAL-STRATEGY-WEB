"""Options Strategy Radar: reads the live Dhan option chain, works out the market view (bullish / bearish / neutral / volatile)
and ranks 12 option strategies with real strikes, premiums, breakevens, max loss, POP and greeks. A guide, not an entry signal; not backtested.

Output (folder radar_out/, force-pushed as ONE commit to the branch "radar-data", so main gets no extra commits and Pages does not rebuild):
  radar.json   one row per symbol (screener)      s/<SYMBOL>.json   full detail per symbol
  log/<date>.json   the recorded views of each day       track.json        score of those views against the market
The page docs/options-radar.html reads both from raw.githubusercontent.com.

Rate limits: option chain calls are spaced CHAIN_GAP s apart, and a loop cycle starts 90 s after the 5-minute bar, when the CPR swing
scanner (same Dhan account) has finished its own option chain calls."""
from __future__ import annotations
import argparse, io, json, math, os, re, subprocess, tempfile, time
from datetime import datetime, timedelta
from pathlib import Path
import pytz, requests

IST = pytz.timezone("Asia/Kolkata")
BASE = "https://api.dhan.co/v2"
HDR = {"Content-Type": "application/json", "access-token": os.environ.get("DHAN_ACCESS_TOKEN", "").strip(), "client-id": os.environ.get("DHAN_CLIENT_ID", "").strip()}
INDICES = {"NIFTY": "13", "BANKNIFTY": "25", "FINNIFTY": "27", "MIDCPNIFTY": "442", "SENSEX": "51"}
OUT, BRANCH = Path("radar_out"), "radar-data"
CHAIN_GAP = float(os.environ.get("RADAR_CHAIN_GAP", "3.5"))
STOCK_MIN_DTE = 5            # stock options are physically settled: move to the next month in expiry week
R = 0.065
STATS = {"calls": 0, "fail": 0, "http429": 0}
_last = {"chain": 0.0, "data": 0.0}


# ---------------- Dhan ----------------
def post(path, body, kind="data"):
    for a in range(4):
        w = max(_last[kind] + (CHAIN_GAP if kind == "chain" else 1.3), max(_last.values()) + 1.3) - time.time()      # never two calls of any kind within 1.3 s
        if w > 0: time.sleep(w)
        _last[kind] = time.time(); STATS["calls"] += 1
        try: r = requests.post(BASE + path, headers=HDR, json=body, timeout=25)
        except requests.RequestException as e: print("[WARN]", path, type(e).__name__); time.sleep(2); continue
        if r.status_code == 200: return r.json()
        if r.status_code == 429: STATS["http429"] += 1; print("[429]", path); time.sleep(8 * (a + 1)); continue
        print(f"[WARN] {path} {r.status_code} {r.text[:160]}"); break
    STATS["fail"] += 1; return None


def load_universe(text, today):
    """Every NSE stock that has options, plus the indices, with the lot size of the nearest live contract."""
    import pandas as pd
    m = pd.read_csv(io.StringIO(text), low_memory=False)
    o = m[m["SEM_INSTRUMENT_NAME"].isin(["OPTSTK", "OPTIDX"])].copy()
    o["sym"] = o["SEM_TRADING_SYMBOL"].astype(str).str.extract(r"^(.*?)-[A-Za-z]{3}\d{4}-", expand=False)
    o["exp"] = pd.to_datetime(o["SEM_EXPIRY_DATE"], errors="coerce").dt.date
    o = o[o["sym"].notna() & o["exp"].notna()]; o = o[o["exp"] >= today].sort_values("exp")
    lots = {s: int(float(x)) for s, x in o.groupby("sym")["SEM_LOT_UNITS"].first().items()}
    e = m[(m["SEM_EXM_EXCH_ID"] == "NSE") & (m["SEM_SEGMENT"] == "E") & (m["SEM_INSTRUMENT_NAME"] == "EQUITY") & (m["SEM_SERIES"].astype(str).str.strip() == "EQ")]
    ids = {str(a).strip().upper(): str(b).split(".")[0] for a, b in zip(e["SEM_TRADING_SYMBOL"], e["SEM_SMST_SECURITY_ID"])}
    stk = set(o[(o["SEM_INSTRUMENT_NAME"] == "OPTSTK") & (o["SEM_EXM_EXCH_ID"] == "NSE")]["sym"])
    u = {s: dict(sym=s, id=i, seg="IDX_I", ins="INDEX", lot=lots.get(s)) for s, i in INDICES.items()}
    for s in sorted(stk):
        if s in ids and s not in u: u[s] = dict(sym=s, id=ids[s], seg="NSE_EQ", ins="EQUITY", lot=lots[s])
    return u


def closes_of(inst, now):
    """Daily closes of COMPLETED sessions: [(date, close)]."""
    j = post("/charts/historical", {"securityId": inst["id"], "exchangeSegment": inst["seg"], "instrument": inst["ins"], "expiryCode": 0,
                                    "fromDate": (now - timedelta(days=200)).strftime("%Y-%m-%d"), "toDate": (now + timedelta(days=1)).strftime("%Y-%m-%d")}) or {}
    out = [(datetime.fromtimestamp(t, IST).date(), float(c)) for t, c in zip(j.get("timestamp") or [], j.get("close") or []) if c]
    done = now.hour * 60 + now.minute >= 15 * 60 + 35
    return [x for x in out if x[0] < now.date() or (done and x[0] == now.date())]


def expiries_of(inst):
    j = post("/optionchain/expirylist", {"UnderlyingScrip": int(inst["id"]), "UnderlyingSeg": inst["seg"]}, "chain") or {}
    return sorted(j.get("data") or [])


def chain_of(inst, expiry):
    """-> spot, {strike: {"CE": quote, "PE": quote}}"""
    j = post("/optionchain", {"UnderlyingScrip": int(inst["id"]), "UnderlyingSeg": inst["seg"], "Expiry": expiry}, "chain") or {}
    d = j.get("data") or {}; grid = {}
    for k, v in (d.get("oc") or {}).items():
        row = {}
        for side in ("ce", "pe"):
            q = v.get(side) or {}; f = lambda n: float(q.get(n) or 0)
            row[side.upper()] = dict(bid=f("top_bid_price"), ask=f("top_ask_price"), ltp=f("last_price"), prev=f("previous_close_price"), oi=f("oi"), poi=f("previous_oi"), vol=f("volume"), iv=f("implied_volatility"))
        grid[float(k)] = row
    return float(d.get("last_price") or 0), grid


# ---------------- maths ----------------
def ncdf(x): return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def ema(v, n):
    if len(v) < n: return None
    e = sum(v[:n]) / n
    for x in v[n:]: e += (x - e) * 2 / (n + 1)
    return e


def rsi(v, n=14):
    if len(v) <= n: return None
    d = [b - a for a, b in zip(v, v[1:])]
    up, dn = sum(max(x, 0) for x in d[:n]) / n, sum(max(-x, 0) for x in d[:n]) / n
    for x in d[n:]: up, dn = (up * (n - 1) + max(x, 0)) / n, (dn * (n - 1) + max(-x, 0)) / n
    return 100.0 if dn == 0 else 100 - 100 / (1 + up / dn)


def hist_vol(v, n=20):
    if len(v) <= n: return None
    r = [math.log(b / a) for a, b in zip(v[-n - 1:], v[-n:])]; m = sum(r) / n
    return math.sqrt(sum((x - m) ** 2 for x in r) / (n - 1) * 252) * 100


def bs(s, k, t, iv, ce):
    """price, delta, gamma, theta/day, vega per 1% IV"""
    sd = iv / 100 * math.sqrt(t); d1 = (math.log(s / k) + (R + (iv / 100) ** 2 / 2) * t) / sd; d2 = d1 - sd
    pdf, dk = math.exp(-d1 * d1 / 2) / math.sqrt(2 * math.pi), k * math.exp(-R * t); w = 1 if ce else -1
    return (w * (s * ncdf(w * d1) - dk * ncdf(w * d2)), ncdf(d1) - (0 if ce else 1), pdf / (s * sd),
            (-s * pdf * iv / 100 / (2 * math.sqrt(t)) - w * R * dk * ncdf(w * d2)) / 365, s * pdf * math.sqrt(t) / 100)


def implied(s, k, t, px, ce):
    if px <= max((s - k) if ce else (k - s), 0): return 0.0
    lo, hi = 1.0, 300.0
    for _ in range(50):
        m = (lo + hi) / 2
        if bs(s, k, t, m, ce)[0] < px: lo = m
        else: hi = m
    return m if 1.5 < m < 295 else 0.0


def mid(q): return (q["bid"] + q["ask"]) / 2 if q["bid"] and q["ask"] else q["ltp"]


def payoff(legs, s):
    """P&L per share at expiry. Leg types: CE, PE, EQ (shares bought at strike)."""
    t = 0.0
    for l in legs:
        v = s if l["type"] == "EQ" else max(s - l["strike"], 0) if l["type"] == "CE" else max(l["strike"] - s, 0)
        t += (1 if l["action"] == "BUY" else -1) * (v - l["price"])
    return t


def evaluate(legs, spot, sigma):
    """Exact max profit / loss and breakevens from the straight-line payoff; POP = lognormal chance (no drift) of ending in profit."""
    ks = sorted({l["strike"] for l in legs if l["type"] != "EQ"}); far = ks[-1] * 2 + spot
    slope = payoff(legs, far + 1) - payoff(legs, far); xs = [0.0] + ks + [far]; ys = [payoff(legs, x) for x in xs]
    be = []
    for (a, ya), (b, yb) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if ya * yb < 0: be.append(a + (b - a) * ya / (ya - yb))
    cdf = lambda x: 0.0 if x <= 0 else ncdf((math.log(x / spot) + sigma * sigma / 2) / sigma)
    cuts = [0.0] + be + [None]; pop = 0.0
    for a, b in zip(cuts, cuts[1:]):
        if payoff(legs, (a + b) / 2 if b else a + spot) > 0: pop += (1.0 if b is None else cdf(b)) - cdf(a)
    return dict(max_profit=None if slope > 1e-6 else round(max(ys), 2), max_loss=None if slope < -1e-6 else round(-min(ys), 2), breakevens=[round(x, 2) for x in be], pop=round(100 * pop))


def buildup(q):
    d = q["oi"] - q["poi"]
    if not q["poi"] or abs(d) < 0.03 * q["poi"] or not q["prev"]: return ""
    up = q["ltp"] >= q["prev"]
    return ("LB" if up else "SB") if d > 0 else ("SC" if up else "LU")


# ---------------- market view ----------------
def market_view(spot, hist, pcr, sup, res, iv, hv, term_iv, dte, pcr_base=None):
    sc, why = 0.0, []
    def add(p, txt): nonlocal sc; sc += p; why.append({"t": txt, "p": p})
    t = {}
    if len(hist) >= 51:
        c = hist + [spot] if abs(hist[-1] / spot - 1) > 1e-6 else hist            # after the close the last daily candle IS the spot
        prev = c[-2]; e20, e50, r, chg = ema(c, 20), ema(c, 50), rsi(c), (spot / prev - 1) * 100
        t = dict(ema20=round(e20, 2), ema50=round(e50, 2), rsi=round(r, 1), chg_pct=round(chg, 2))
        if spot > e20 > e50: add(2, "Price above 20 and 50 EMA: uptrend")
        elif spot < e20 < e50: add(-2, "Price below 20 and 50 EMA: downtrend")
        else: add(1 if spot > e50 else -1, f"Price {'above' if spot > e50 else 'below'} 50 EMA, but the averages are mixed")
        if r >= 70: add(-.5, f"RSI {r:.0f}: overbought, do not chase")
        elif r >= 55: add(.5, f"RSI {r:.0f}: positive momentum")
        elif r <= 30: add(.5, f"RSI {r:.0f}: oversold, fresh shorts are risky")
        elif r <= 45: add(-.5, f"RSI {r:.0f}: weak momentum")
        # size of today's move against the stock's own normal day
        day = (hv or 16) / math.sqrt(252); z = chg / day
        if abs(z) >= .5: add(math.copysign(1.5 if abs(z) >= 1.25 else 1, z), f"Last session {chg:+.2f}% (normal day is about {day:.1f}%)")
    if pcr is not None and pcr_base:             # stocks: PCR is normally about 0.5, so compare with the median of all F&O stocks
        q = pcr / pcr_base; p = 1.5 if q >= 1.7 else .75 if q >= 1.3 else -1.5 if q <= .5 else -.75 if q <= .7 else 0
        if p: add(p, f"PCR {pcr} is {'high' if p > 0 else 'low'} (normal for stocks is about {pcr_base:.2f}): {'put' if p > 0 else 'call'} writers are stronger")
    elif pcr is not None:
        if pcr >= 1.3: add(1.5, f"PCR {pcr}: heavy put writing (support)")
        elif pcr >= 1.1: add(.75, f"PCR {pcr}: mildly bullish")
        elif pcr <= .6: add(-1.5, f"PCR {pcr}: heavy call writing (resistance)")
        elif pcr <= .8: add(-.75, f"PCR {pcr}: mildly bearish")
    if res > sup:
        pos = (spot - sup) / (res - sup)
        if .85 < pos <= 1.0: add(-1, f"Very near the call wall {res:g}")
        elif 0 <= pos < .15: add(1, f"Very near the put wall {sup:g}")
    ratio = iv / hv if iv and hv else None; reg = "normal"
    if ratio: reg = "rich" if ratio >= 1.25 else ("cheap" if ratio <= .95 else "normal")
    if ratio: why.append({"t": f"Option IV {iv:.1f}% vs actual 20-day movement {hv:.1f}%: premium is {reg}", "p": 0})
    event = dte <= 1
    if dte <= 1: why.append({"t": f"{dte} day(s) to expiry: premium can jump or vanish fast", "p": 0})
    if term_iv and iv > term_iv * 1.12 and dte <= 10: event = True; why.append({"t": f"This expiry IV {iv:.1f}% is above the monthly {term_iv:.1f}%: an event is priced in", "p": 0})
    if sc >= 1.75: v = "bullish"
    elif sc <= -1.75: v = "bearish"
    elif reg == "cheap": v = "volatile"
    else: v = "neutral"
    return dict(view=v, score=round(sc, 2), strength=round(min(abs(sc) / 5, 1) * 100), regime=reg, iv_hv=round(ratio, 2) if ratio else None, event=event, why=why, **t)


# ---------------- strategies ----------------
NAMES = {"bull_call": ("Bull Call Spread", "bullish", "Rise expected. The sold call makes it cheaper and limits the loss."), "long_call": ("Long Call", "bullish", "Only for a fast, strong rise. Time decay works against it."),
         "covered_call": ("Covered Call", "bullish", "For shares you already hold: earn premium, upside is capped."), "bear_put": ("Bear Put Spread", "bearish", "Fall expected. The sold put makes it cheaper and limits the loss."),
         "bear_call": ("Bear Call Spread", "bearish", "Earns if price stays below the sold call. Loss is limited."), "protective_put": ("Protective Put", "bearish", "Insurance for shares you already hold."),
         "iron_condor": ("Iron Condor", "neutral", "Earns if price stays between the two sold strikes. Loss is limited."), "iron_fly": ("Iron Butterfly", "neutral", "Earns most if price stays near ATM. Loss is limited."),
         "short_strangle": ("Short Strangle", "neutral", "Big credit, but the loss has NO limit."), "short_straddle": ("Short Straddle", "neutral", "Biggest credit, but the loss has NO limit."),
         "long_straddle": ("Long Straddle", "volatile", "Earns on a big move either way. Best when IV is low."), "long_strangle": ("Long Strangle", "volatile", "Cheaper than a straddle, needs a bigger move.")}
RANK = {"recommended": 0, "viable": 1, "caution": 2, "avoid": 3}


def fit(key, grp, v, reg):
    if key in ("short_straddle", "short_strangle"):
        if v != "neutral": return "avoid", "Unlimited loss and the view is not neutral"
        return "caution", "Unlimited loss: use Iron Condor / Butterfly instead"
    if grp == v:
        if key in ("covered_call", "protective_put"): return "viable", "Only if you hold the shares"
        if key == "long_call" and reg == "rich": return "caution", "Premium is expensive: prefer the spread"
        if grp == "neutral" and reg == "cheap": return "caution", "Premium is too low to sell"
        return "recommended", f"Fits the {v} view"
    if {grp, v} == {"bullish", "bearish"}: return ("viable", "Insurance for shares you hold") if key == "protective_put" else ("avoid", "Against the current view")
    if grp == "neutral": return ("avoid", "A big move is possible") if v == "volatile" else (("viable", "Backup if the move stalls") if reg == "rich" else ("caution", "Needs a sideways market"))
    if grp == "volatile": return ("viable", "Premium is cheap") if reg == "cheap" else ("caution", "Needs a big move to cover the premium")
    return "caution", "No clear direction yet"


def strategies(spot, grid, t, atm_iv, v, reg):
    ks = sorted(grid); ai = min(range(len(ks)), key=lambda i: abs(ks[i] - spot)); atm = ks[ai]
    sigma = atm_iv / 100 * math.sqrt(t); em = spot * sigma                              # one standard deviation to expiry
    near = lambda x, pool: min(pool, key=lambda k: abs(k - x)) if pool else None
    up, dn = [k for k in ks if k > atm], [k for k in ks if k < atm]
    width = max(.6 * em, .0075 * spot)                                                   # spread width grows with volatility and time
    cs, ps = near(atm + width, up), near(atm - width, dn)                                # far leg of the directional spreads
    ce1, pe1 = near(spot + .8 * em, up), near(spot - .8 * em, dn)                        # sold strikes about 0.8 sigma away
    ce2 = near(ce1 + .4 * em, [k for k in up if k > ce1]) if ce1 else None; pe2 = near(pe1 - .4 * em, [k for k in dn if k < pe1]) if pe1 else None
    eq = ("BUY", "EQ", spot); B, S = "BUY", "SELL"
    plan = {"bull_call": [(B, "CE", atm), (S, "CE", cs)], "long_call": [(B, "CE", atm)], "covered_call": [eq, (S, "CE", ce1)], "bear_put": [(B, "PE", atm), (S, "PE", ps)], "bear_call": [(S, "CE", ce1), (B, "CE", ce2)],
            "protective_put": [eq, (B, "PE", pe1)], "iron_condor": [(B, "PE", pe2), (S, "PE", pe1), (S, "CE", ce1), (B, "CE", ce2)], "iron_fly": [(B, "PE", ps), (S, "PE", atm), (S, "CE", atm), (B, "CE", cs)],
            "short_strangle": [(S, "PE", pe1), (S, "CE", ce1)], "short_straddle": [(S, "PE", atm), (S, "CE", atm)], "long_straddle": [(B, "PE", atm), (B, "CE", atm)], "long_strangle": [(B, "PE", pe1), (B, "CE", ce1)]}
    out = []
    for key, spec in plan.items():
        if any(k is None for _, _, k in spec): continue
        legs, g, wide, stale = [], [0.0] * 4, False, False
        for act, typ, k in spec:
            w = 1 if act == B else -1
            if typ == "EQ": legs.append(dict(action=act, type=typ, strike=round(spot, 2), price=round(spot, 2))); g[0] += 1; continue
            q = grid[k][typ]; px = q["ask"] if act == B else q["bid"]
            if not px: px, stale = q["ltp"], True
            if q["bid"] and q["ask"] and (q["ask"] - q["bid"]) / mid(q) > .05 and q["ask"] - q["bid"] > .25: wide = True
            iv = q["iv"] or implied(spot, k, t, mid(q), typ == "CE") or atm_iv
            legs.append(dict(action=act, type=typ, strike=k, price=round(px, 2), oi=int(q["oi"]), iv=round(iv, 1)))
            for i, x in enumerate(bs(spot, k, t, iv, typ == "CE")[1:]): g[i] += w * x
        if any(l["price"] <= 0 for l in legs): continue
        r = evaluate(legs, spot, sigma)
        if (r["max_profit"] is not None and r["max_profit"] <= 0) or (r["max_loss"] is not None and r["max_loss"] <= 0): continue      # old / crossed quotes: not a real price
        name, grp, why = NAMES[key]; f, note = fit(key, grp, v, reg)
        if wide and f in ("recommended", "viable"): f, note = "caution", "Wide bid/ask spread: hard to fill at this price"
        net = sum((1 if l["action"] == S else -1) * l["price"] for l in legs if l["type"] != "EQ")
        out.append(dict(key=key, name=name, group=grp, why=why, fit=f, note=note, legs=legs, net=round(net, 2), stale=stale, wide=wide,
                        greeks=dict(delta=round(g[0], 3), gamma=round(g[1], 5), theta=round(g[2], 3), vega=round(g[3], 3)), **r))
    prefer = {"bullish": "bull_call", "bearish": "bear_call" if reg == "rich" else "bear_put", "neutral": "iron_condor", "volatile": "long_straddle"}[v]
    return sorted(out, key=lambda s: (RANK[s["fit"]], s["key"] != prefer, s["group"] != v))


def analyze(inst, expiry, spot, grid, hist, term_iv, now, pcr_base=None):
    """One symbol + expiry -> dict for the page, or None when the chain is unusable."""
    ks = sorted(k for k in grid if mid(grid[k]["CE"]) > 0 and mid(grid[k]["PE"]) > 0)
    if spot <= 0 or len(ks) < 5: return None
    ed = datetime.strptime(expiry, "%Y-%m-%d").date(); dte = (ed - now.date()).days
    t = max((IST.localize(datetime(ed.year, ed.month, ed.day, 15, 30)) - now).total_seconds() / 86400, .1) / 365
    atm = min(ks, key=lambda k: abs(k - spot)); a = grid[atm]
    ivs = [x for x in (a[s]["iv"] or implied(spot, atm, t, mid(a[s]), s == "CE") for s in ("CE", "PE")) if x]
    if not ivs: return None
    iv = sum(ivs) / len(ivs); hv = hist_vol(hist)
    oi = {s: sum(r[s]["oi"] for r in grid.values()) for s in ("CE", "PE")}; pcr = round(oi["PE"] / oi["CE"], 2) if oi["CE"] else None
    band = [k for k in ks if abs(k / spot - 1) <= max(.06, 2.5 * iv / 100 * math.sqrt(t))]                  # ignore old OI parked far away
    puts = sorted((k for k in band if k <= spot), key=lambda k: -grid[k]["PE"]["oi"])[:2]; calls = sorted((k for k in band if k >= spot), key=lambda k: -grid[k]["CE"]["oi"])[:2]
    sup, res = (puts or [ks[0]])[0], (calls or [ks[-1]])[0]
    m = market_view(spot, hist, pcr, sup, res, iv, hv, term_iv, dte, pcr_base)
    i = ks.index(atm); view = ks[max(0, i - 8): i + 9]
    strad = mid(a["CE"]) + mid(a["PE"])
    return dict(expiry=expiry, dte=dte, spot=round(spot, 2), atm=atm, atm_iv=round(iv, 1), hv20=round(hv, 1) if hv else None, term_iv=round(term_iv, 1) if term_iv else None, pcr=pcr, supports=puts, resistances=calls,
                straddle=round(strad, 2), em_pct=round(strad / spot * 100, 2), **m, strategies=strategies(spot, {k: grid[k] for k in ks}, t, iv, m["view"], m["regime"]),
                oi=[[k, int(grid[k]["CE"]["oi"]), int(grid[k]["PE"]["oi"]), buildup(grid[k]["CE"]), buildup(grid[k]["PE"])] for k in view],
                prices=[[k, round(mid(grid[k]["CE"]), 2), round(mid(grid[k]["PE"]), 2)] for k in ks if abs(k / spot - 1) <= .15])


def atm_iv_of(spot, grid):
    if not grid or not spot: return None
    k = min(grid, key=lambda k: abs(k - spot)); x = [grid[k][s]["iv"] for s in ("CE", "PE") if grid[k][s]["iv"]]
    return sum(x) / len(x) if x else None


# ---------------- track record ----------------
# radar_out/log/<date>.json = the first view of the day per symbol (09:30-12:00 IST) + the recommended strategy at real bid/ask prices.
# It is never changed afterwards; only "marks" are added: the last scan of the same session (0), the next session (1) and the third session after (3).
LOG, HORIZONS = OUT / "log", (0, 1, 3)
QUIET = .67          # a normal (bell curve) move is smaller than 0.67 sigma half of the time, so 50% is the luck level for neutral / volatile


def close_value(top, got):
    """P&L per share when the recorded trade is closed now: sell at bid, buy back at ask. None when a live quote is missing."""
    grid = next((g for e, _, g in got if e == top["expiry"]), None); t = 0.0
    for l in top["legs"]:
        q = grid and grid.get(l["strike"], {}).get(l["type"])
        if not q or not q["ask"] or (l["action"] == "BUY" and not q["bid"]): return None
        t += (q["bid"] - l["price"]) if l["action"] == "BUY" else (l["price"] - q["ask"])
    return round(t, 2)


def track(sym, index, a, got, now, logs):
    """logs: {date: rows}, sorted by date, today included. Adds today's record (once) and refreshes the marks of the open days."""
    today, mins, days = str(now.date()), now.hour * 60 + now.minute, sorted(logs)
    if sym not in logs[today] and 9 * 60 + 30 <= mins <= 12 * 60:
        t = next((x for x in a["strategies"] if x["fit"] == "recommended" and not x["stale"] and x["max_loss"]), None)
        logs[today][sym] = dict(at=now.strftime("%H:%M"), index=index, spot=a["spot"], view=a["view"], strength=a["strength"], iv=a["atm_iv"], marks={},
                                top=t and dict(name=t["name"], expiry=a["expiry"], max_loss=t["max_loss"], legs=[{k: l[k] for k in ("action", "type", "strike", "price")} for l in t["legs"]]))
    for d in days[-max(HORIZONS) - 1:]:
        h, x = len(days) - 1 - days.index(d), logs[d].get(sym)
        if h not in HORIZONS or not x or (h == 0 and x["at"] == now.strftime("%H:%M")): continue
        m = x["marks"].setdefault(str(h), {}); m.update(spot=a["spot"], at=now.strftime("%Y-%m-%d %H:%M"))
        v = close_value(x["top"], got) if x["top"] else None
        if v is not None: m["pnl"] = v


def scoreboard(logs):
    mean = lambda v: round(sum(v) / len(v), 2) if v else None; out = {"days": len([d for d in logs if logs[d]]), "first": min(logs, default=None), "h": {}}
    for h in HORIZONS:
        views, trades, daily = {}, {}, []
        for d in sorted(logs):
            R = [(x, (x["marks"][str(h)]["spot"] / x["spot"] - 1) * 100, x["marks"][str(h)].get("pnl")) for x in logs[d].values() if str(h) in x["marks"]]
            if not R: continue
            mv = sorted(m for _, m, _ in R); med = mv[len(mv) // 2]; day = dict(date=d, n=0, right=0, trades=0, won=0, ret=0.0, market=round(med, 2))
            for x, m, pnl in R:
                sg = {"bullish": 1, "bearish": -1}.get(x["view"]); z = abs(m) / (x["iv"] / math.sqrt(252) * math.sqrt(max(h, .7)))      # same day = part of a session
                ok = m * sg > 0 if sg else (z < QUIET) == (x["view"] == "neutral")
                for k in [x["view"]] + (["strong"] if sg and x["strength"] >= 50 else []):
                    v = views.setdefault(k, dict(n=0, right=0, move=[], edge=[])); v["n"] += 1; v["right"] += ok
                    if sg: v["move"].append(m * sg); v["edge"].append((m - med) * sg)
                if sg: day["n"] += 1; day["right"] += ok
                if pnl is not None:
                    ret = pnl / x["top"]["max_loss"] * 100; t = trades.setdefault(x["top"]["name"], []); t.append(ret); day["trades"] += 1; day["won"] += pnl > 0; day["ret"] += ret
            day["ret"] = round(day["ret"] / day["trades"], 1) if day["trades"] else None; daily.append(day)
        al = [x for t in trades.values() for x in t]; row = lambda n, t: dict(name=n, n=len(t), won=sum(x > 0 for x in t), avg=mean(t))
        out["h"][str(h)] = dict(days=len(daily), views={k: dict(n=v["n"], right=v["right"], move=mean(v["move"]), edge=mean(v["edge"])) for k, v in views.items()},
                                all=row("All", al), trades=sorted((row(n, t) for n, t in trades.items()), key=lambda t: -t["n"]), daily=daily[-30:][::-1])
    return out


# ---------------- run / publish ----------------
slug = lambda s: re.sub(r"[^A-Z0-9]", "_", s)


class Radar:
    loop = False            # the track record is written by the scheduled market-hours loop only, never by a manual scan
    def __init__(self):
        self.uni, self.hist, self.exp, self.day = {}, {}, {}, None
        f = OUT / "radar.json"
        try: self.rows = {r["symbol"]: r for r in json.loads(f.read_text())["rows"]}
        except Exception: self.rows = {}
        self.logs, self.live = {f.stem: json.loads(f.read_text()) for f in sorted(LOG.glob("*.json"))}, False

    def new_day(self, now):
        if self.day == now.date(): return
        u = load_universe(requests.get("https://images.dhan.co/api-data/api-scrip-master.csv", timeout=90).text, now.date())
        self.uni, self.hist, self.exp, self.day = u, {}, {}, now.date(); print(f"universe: {len(u)} symbols")
        self.hkey = f"{now.date()}|{now.hour * 60 + now.minute >= 15 * 60 + 35}"                                     # daily closes are fetched once a day; job 2 reuses job 1's
        try: j = json.loads((OUT / "hist.json").read_text()); self.hist = j["hist"] if j["key"] == self.hkey else {}
        except Exception: pass
        self.rows = {s: r for s, r in self.rows.items() if s in u}

    def closes(self, inst, now):
        s = inst["sym"]
        if not self.hist.get(s): self.hist[s] = [c for _, c in closes_of(inst, now)]
        return self.hist[s]

    def warm_up(self):
        """Before the open: load the daily closes of every symbol, so market hours are used for option chains only."""
        self.new_day(datetime.now(IST))
        for i in self.uni.values():
            n = datetime.now(IST)
            if n.hour * 60 + n.minute >= 9 * 60 + 16: break
            self.closes(i, n)

    def expiries(self, inst, now):
        key = inst["sym"] if inst["ins"] == "INDEX" else "_STOCKS"                        # all stock options share the same monthly expiries
        if not self.exp.get(key): self.exp[key] = expiries_of(inst)
        left = lambda e: (datetime.strptime(e, "%Y-%m-%d").date() - now.date()).days
        closed = now.hour * 60 + now.minute > 15 * 60 + 30
        ex = [e for e in self.exp[key] if left(e) >= (1 if closed else 0)]
        if inst["ins"] != "INDEX": return [e for e in ex if left(e) >= STOCK_MIN_DTE][:1]
        month = next((b for b in (max(e for e in ex if e[:7] == m) for m in sorted({e[:7] for e in ex})) if left(b) >= 6), None)
        return sorted(set(ex[:2] + ([month] if month else [])))

    def scan(self, inst, now):
        ex = self.expiries(inst, now)
        if not ex: return False
        s = inst["sym"]
        if not self.closes(inst, now): return False                                                  # no trend data: keep the previous result instead of guessing
        x = sorted(r["pcr"] for r in self.rows.values() if not r["index"] and r["pcr"]); base = None if inst["ins"] == "INDEX" else (x[len(x) // 2] if len(x) >= 10 else .55)
        got = [(e, *chain_of(inst, e)) for e in ex]; term = atm_iv_of(*got[-1][1:]) if len(got) > 1 else None
        res = [r for e, sp, g in got if (r := analyze(inst, e, sp, g, self.hist[s], term if e != ex[-1] else None, now, base))]
        if not res: return False
        if s == "NIFTY": self.live = self.live or abs(res[0]["spot"] / self.hist[s][-1] - 1) > 1e-6              # price equals the last close = exchange holiday: record nothing
        if self.loop and self.live: self.logs.setdefault(str(now.date()), {}); track(s, inst["ins"] == "INDEX", res[0], got, now, self.logs)
        at = datetime.now(IST).strftime("%Y-%m-%d %H:%M"); a = res[0]; top = next((x for x in a["strategies"] if x["fit"] == "recommended"), None)
        (OUT / "s").mkdir(parents=True, exist_ok=True)
        (OUT / "s" / f"{slug(s)}.json").write_text(json.dumps(dict(symbol=s, lot=inst["lot"], index=inst["ins"] == "INDEX", at=at, expiries=res), separators=(",", ":")))
        self.rows[s] = dict(symbol=s, file=slug(s), index=inst["ins"] == "INDEX", at=at, spot=a["spot"], chg_pct=a.get("chg_pct"), view=a["view"], score=a["score"], strength=a["strength"], regime=a["regime"], iv=a["atm_iv"], pcr=a["pcr"],
                            em_pct=a["em_pct"], dte=a["dte"], event=a["event"], sup=(a["supports"] or [None])[0], res=(a["resistances"] or [None])[0], top=top and dict(name=top["name"], legs=" / ".join(f"{l['action']} {l['strike']:g} {l['type']}" for l in top["legs"])))
        return True

    def cycle(self, budget, push=True):
        """Indices first, then the stocks that were refreshed longest ago, until the time budget is used."""
        now = datetime.now(IST); self.new_day(now); t0, n, bad = time.time(), 0, []
        stocks = sorted((s for s in self.uni if s not in INDICES), key=lambda s: self.rows.get(s, {}).get("at", ""))
        for s in list(INDICES) + stocks:
            if time.time() - t0 > budget: break
            try: ok = self.scan(self.uni[s], datetime.now(IST))
            except Exception as e: ok = False; print("[ERR]", s, repr(e))
            n += ok; bad += [] if ok else [s]
            if n == 0 and len(bad) >= 6: raise SystemExit(f"Dhan option chain is not answering: {STATS}")          # keep the last good data online
        at = datetime.now(IST); OUT.mkdir(exist_ok=True)
        (OUT / "radar.json").write_text(json.dumps(dict(generated_at_ist=at.strftime("%Y-%m-%d %H:%M:%S"), universe=len(self.uni), refreshed=n, failed=bad, rows=sorted(self.rows.values(), key=lambda r: (not r["index"], -r["strength"]))), separators=(",", ":")))
        if self.loop and self.live:
            LOG.mkdir(exist_ok=True)
            for d in sorted(self.logs)[-max(HORIZONS) - 1:]: (LOG / f"{d}.json").write_text(json.dumps(self.logs[d], separators=(",", ":")))
        (OUT / "track.json").write_text(json.dumps(scoreboard(self.logs), separators=(",", ":")))
        (OUT / "hist.json").write_text(json.dumps({"key": self.hkey, "hist": {s: h for s, h in self.hist.items() if h}}, separators=(",", ":")))
        print(f"[{at:%H:%M:%S}] refreshed={n} failed={len(bad)} {bad[:8]} total={len(self.rows)}/{len(self.uni)} api={STATS}", flush=True)
        if push: publish()


def git(*a, **k): return subprocess.run(["git", *a], check=True, capture_output=True, text=True, **k).stdout.strip()


def restore():
    """Load the published data. The track record lives there, so an existing branch that cannot be read stops the run instead of being overwritten."""
    for a in range(4):
        try:
            if not git("ls-remote", "origin", f"refs/heads/{BRANCH}"): print("no earlier radar data, starting fresh"); return
            git("fetch", "--depth", "1", "origin", BRANCH); OUT.mkdir(exist_ok=True)
            tar = subprocess.run(["git", "archive", "FETCH_HEAD"], check=True, capture_output=True).stdout
            subprocess.run(["tar", "x", "-C", str(OUT)], input=tar, check=True); return
        except subprocess.CalledProcessError as e: print("[WARN] restore:", (e.stderr or b"")[-200:]); time.sleep(10)
    raise SystemExit("Could not read the radar-data branch: stopping, so the track record is not lost")


def publish():
    """Replace the data branch with one commit made from radar_out/ (own index file: the checkout itself is not touched)."""
    with tempfile.TemporaryDirectory() as d:
        env = {**os.environ, "GIT_INDEX_FILE": f"{d}/idx", **{f"GIT_{w}_{k}": v for w in ("AUTHOR", "COMMITTER") for k, v in (("NAME", "github-actions[bot]"), ("EMAIL", "41898282+github-actions[bot]@users.noreply.github.com"))}}
        for a in range(3):
            try:
                git(f"--work-tree={OUT}", "add", "-A", "-f", ".", env=env)
                c = git("commit-tree", git("write-tree", env=env), "-m", "options radar data", env=env)
                git("push", "-f", "origin", f"{c}:refs/heads/{BRANCH}"); return
            except subprocess.CalledProcessError as e: print("[WARN] publish:", (e.stderr or "")[-300:]); time.sleep(5)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--loop", action="store_true"); ap.add_argument("--max-min", type=int, default=225); ap.add_argument("--budget-min", type=float, default=25); ap.add_argument("--no-push", action="store_true"); a = ap.parse_args()
    if not (HDR["access-token"] and HDR["client-id"]): raise SystemExit("DHAN_CLIENT_ID / DHAN_ACCESS_TOKEN missing")
    restore(); rd = Radar()
    if not a.loop: rd.cycle(a.budget_min * 60, not a.no_push); return
    end = time.time() + a.max_min * 60; rd.loop = True
    while time.time() < end:
        n = datetime.now(IST); mins = n.hour * 60 + n.minute
        if n.weekday() > 4 or mins > 15 * 60 + 40: print("Market closed - exiting"); break
        if mins >= 9 * 60 + 16:
            try: rd.cycle(185, not a.no_push)
            except SystemExit as e: print("[ERR]", e)
            except Exception as e: print("[ERR]", repr(e))
        else:
            try: rd.warm_up()
            except Exception as e: print("[ERR] warm up:", repr(e))
        n = datetime.now(IST); slot = n.replace(second=0, microsecond=0) - timedelta(minutes=n.minute % 5) + timedelta(seconds=90)
        while slot <= n: slot += timedelta(minutes=5)
        time.sleep((slot - n).total_seconds())


if __name__ == "__main__": main()
