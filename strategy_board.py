"""Strategy board: the data behind docs/index.html (one box per strategy, one line per selected stock).

Reads the signals every live module has already written, replays each one on 5-minute candles with ONE common rule and saves
  docs/board/<date>.json   every trade of that day
  docs/board/index.json    totals per day and strategy
Common rule: entry = open of the entry candle, target 0.7%, stop 0.4% (a candle that touches both counts as a stop), out at 15:15.
Prices are the stock or index price, before charges, not the option premium. Places no orders.

Not on the board, because they repeat another strategy: Strategy 1 (96% of Strategy 2's trades are also in it) and Trend ride (a filter on Strategy 2)."""
from __future__ import annotations
import argparse, json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import pandas as pd

DOCS, OUT, TP, SL, LAST = Path("docs"), Path("docs/board"), 0.7, 0.4, 915
IST = timezone(timedelta(hours=5, minutes=30))
# id: (name, what it does)
STRATS = {
    "s2": ("Strategy 2", "9 EMA retest or flip, with volume, NIFTY and previous-day filters"),
    "top3": ("Top3", "The 3 best-tested rules of each stock, 9:30 to 1:00"),
    "orb_rt": ("ORB breakout + retest", "Breaks the 15-minute opening range, then retests it"),
    "orb": ("ORB 15 min", "Breaks the 15-minute opening range, with Supertrend"),
    "momentum": ("Momentum", "Big candle, 2x volume, new day high or low"),
    "ema_x": ("EMA 9/15 cross", "EMA 9 crosses EMA 15, with RSI and VWAP"),
    "pivot_rt": ("Pivot R1/S1 retest", "Breaks pivot R1 or S1, then retests it"),
    "pdh_rt": ("Yesterday high/low retest", "Breaks yesterday's high or low, then retests it"),
    "scalp": ("Scalping", "Pullback to EMA 9 on the trend side of VWAP"),
    "candle": ("Candle patterns", "The top 10 tested candle patterns"),
    "s3": ("Strategy 3 (SMC)", "Fair value gap or order block; paper trades only"),
    "cpr_final": ("CPR Final", "Weekly and daily CPR, with the stock's sector index"),
    "cpr_fade": ("CPR range fade", "Fades the edge of a wide CPR"),
    "cpr_swing": ("CPR Swing", "Weekly and daily CPR agree, then a 5-minute breakout and retest"),
    "flow": ("Order Flow", "Flow checks agree and price is back at the zone"),
    "strong": ("70% Strong", "8 or more of the 11 votes give the same side"),
}
MIN = lambda t: int(t[:2]) * 60 + int(t[3:5])
HM = lambda m: f"{m // 60:02d}:{m % 60:02d}"


def _load(name):
    try: return json.loads((DOCS / name).read_text(encoding="utf-8"))
    except Exception: return {}


def signals(day):
    """-> {(strategy, stock, side, entry time): entry price} of one day from the live files; the same entry is counted once per strategy."""
    out = {}
    def add(k, s, side, t, e):
        if side in ("CE", "PE") and e and ":" in str(t) and MIN(str(t)) < LAST: out.setdefault((k, s, side, str(t)[:5]), round(float(e), 2))
    D = _load("data.json")
    for r in D.get("strategy2", {}).get("signals_recent", []):
        if r["date"] == day: add("s2", r["symbol"], r["side"], r["entry_time"], r["entry_px"])
    for r in D.get("strategy3", {}).get("all_entries_1y", []):
        if r["Date"] == day: add("s3", r["Symbol"], r["Side"], r["Entry_Time"], r["Spot_Entry"])
    L = _load("live_setups.json")
    if L.get("session") == day:
        for r in L["rows"]: add(r[1], r[0], r[2], r[3], r[4])
    T = _load("top3_live.json")
    if T.get("date") == day:
        for r in T["rows"]: add("top3", r[0], r[2], r[3], r[5])
    for r in _load("trend_live.json").get("candles", []):
        if r["date"] == day: add("candle", r["symbol"], r["side"], r["time"], r["entry"])
    for r in _load("cpr_final_live.json").get("signals", []):
        if r["time"][:10] == day: add("cpr_final", r["symbol"], r["side"], r["time"][11:16], r["entry"])
    for r in _load("cpr_swing_scanner.json").get("history", {}).get(day, {}).get("signals", []): add("cpr_swing", r["symbol"], r["direction"], r["time"][:4] + ("0" if r["time"][4] < "5" else "5"), r["entry"])
    for r in _load("board/live.json").get("signals", []):
        if r["date"] == day and r["k"] in ("flow", "strong"): add(r["k"], r["s"], r["side"], r["time"], r["entry"])
    C = _load("cpr_strategy_live.json")
    if C.get("date") == day:
        for r in C["rows"]: add("cpr_fade", r["symbol"], r["side"], r["entry_time"], r["entry"])
    return {k: v for k, v in out.items() if k[0] in STRATS}


def bars_of(df):
    """candles of one stock -> {date: [(minute, open, high, low, close)]}"""
    if df is None or not len(df): return {}
    d = df[~df["is_forming"].astype(bool)] if "is_forming" in df else df
    t = d["datetime"]; t = t.dt.tz_convert("Asia/Kolkata") if t.dt.tz is not None else t; out = {}
    for a, m, *p in zip(t.dt.strftime("%Y-%m-%d"), t.dt.hour * 60 + t.dt.minute, d["open"], d["high"], d["low"], d["close"]): out.setdefault(a, []).append((int(m), *map(float, p)))
    return out


def replay(bars, side, t, e, over):
    """-> (result, exit time, exit price). OPEN while the day still runs; None when there is no candle to judge from."""
    s = 1 if side == "CE" else -1; tp, sl = e * (1 + s * TP / 100), e * (1 - s * SL / 100); last = None
    for m, o, h, l, c in bars:
        if m < MIN(t): continue
        if m >= LAST: return "EOD", "15:15", o
        lo, hi = (l, h) if s > 0 else (h, l); last = c
        if (lo - sl) * s <= 0: return "STOP", HM(m), o if m > MIN(t) and (o - sl) * s < 0 else sl      # opened beyond the stop: out at that open
        if (hi - tp) * s >= 0: return "TARGET", HM(m), tp
    if last is None: return ("OPEN", "", e) if not over else None
    return ("EOD", "15:15", last) if over else ("OPEN", "", last)


def score(keys, candles, day, now, old=()):
    """-> rows [strategy, stock, side, entry time, entry, target, stop, result, exit time, exit price, move %]; a finished result never changes."""
    was = {tuple(r[:4]): r for r in old}; done = {tuple(r[:4]): r for r in old if r[7] in ("TARGET", "STOP", "EOD")}; over = day < now.strftime("%Y-%m-%d") or now.hour * 60 + now.minute >= 930; rows = []
    for k, e in {**{tuple(r[:4]): r[4] for r in old}, **keys}.items():          # a signal once shown stays on the board
        if k in done and abs(done[k][4] / e - 1) < 2e-4: rows.append(done[k]); continue
        z = 1 if k[2] == "CE" else -1; b = candles.get(k[1], {}).get(day, []); r = replay(b, k[2], k[3], e, over) if b else None
        res, tx, px = r or ("NODATA", "", e)
        if not b and k in was and was[k][7] == "OPEN": rows.append(was[k]); continue          # no fresh candles in this scan
        ext = was[k][11:] if k in was and len(was[k]) >= 21 and was[k][16] == "L" else []          # the option bought at entry stays the same
        rows.append([*k, e, round(e * (1 + z * TP / 100), 2), round(e * (1 - z * SL / 100), 2), res, tx, round(px, 2), round((px / e - 1) * 100 * z, 3), *ext])
    return sorted(rows, key=lambda r: (r[3], r[1], r[0]), reverse=True)


TOT = "trades target stop eod open nodata move ce_trades ce_move opt_trades opt_gross opt_net opt_paid opt_ce_net opt_wins opt_none opt_spread opt_ce_spread".split()          # order of the numbers kept per day and strategy in index.json


def totals(rows):
    a = {}
    for r in rows:
        x = a.setdefault(r[0], [0, 0, 0, 0, 0, 0, 0.0, 0, 0.0, 0, 0.0, 0, 0.0, 0, 0, 0, 0.0, 0.0]); x[0] += 1; x[{"TARGET": 1, "STOP": 2, "EOD": 3, "OPEN": 4}.get(r[7], 5)] += 1; x[6] += r[10]
        if r[2] == "CE": x[7] += 1; x[8] += r[10]
        if len(r) >= 21 and r[13] and r[14] and r[16] in "RL": x[9] += 1; x[10] += (r[14] - r[13]) * r[12]; x[11] += r[15]; x[12] += r[13] * r[12]; x[13] += r[15] * (r[2] == "CE"); x[14] += r[15] > 0; x[16] += r[18]; x[17] += r[18] * (r[2] == "CE")
        elif len(r) >= 21 and r[16] in "NX": x[15] += 1
    return {k: [*x[:6], round(x[6], 3), x[7], round(x[8], 3), x[9], round(x[10]), round(x[11]), round(x[12]), round(x[13]), x[14], x[15], round(x[16]), round(x[17])] for k, x in a.items()}


def write_index(days, now):
    (OUT / "index.json").write_text(json.dumps(dict(updated_ist=now.strftime("%Y-%m-%d %H:%M"), target=TP, stop=SL, cols=TOT,
        strategies=[dict(id=k, name=v[0], rule=v[1]) for k, v in STRATS.items()], days=dict(sorted(days.items()))), separators=(",", ":")))


def save(day, rows, now):
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"{day}.json").write_text(json.dumps(dict(date=day, rows=rows), separators=(",", ":")))
    write_index({**_load("board/index.json").get("days", {}), day: totals(rows)}, now)


def reindex():
    """Rebuild index.json from the day files."""
    write_index({f.stem: totals(json.loads(f.read_text())["rows"]) for f in sorted(OUT.glob("20*.json"))}, datetime.now(IST))


def own_result(sig, bars, days, over):
    """Result with the signal's own stop and target: same day for Order Flow, up to 3 trading days for CPR Swing. -> [status, when, price]"""
    s = 1 if sig["side"] == "CE" else -1; ds = [d for d in days if d >= sig["date"]][:3 if sig["k"] == "cpr_swing" else 1]; last = None
    for d in ds:
        for m, o, h, l, c in bars.get(d, []):
            if d == sig["date"] and m < MIN(sig["time"]): continue
            if sig["k"] != "cpr_swing" and m >= LAST: return ["15:15 exit", "15:15", o]
            lo, hi = (l, h) if s > 0 else (h, l); at = ("" if d == sig["date"] else d[8:] + " Dec " if d[5:7] == "12" else d[5:] + " ") + HM(m); last = (at, c)
            if (lo - sig["stop"]) * s <= 0: return ["Stop loss", at, sig["stop"]]
            if sig["target"] and (hi - sig["target"]) * s >= 0: return ["Target", at, sig["target"]]
    if last is None: return ["New", "", sig["entry"]]
    full = len(ds) == (3 if sig["k"] == "cpr_swing" else 1) and (ds[-1] < days[-1] or over); return ["Time exit" if full else "Open", last[0] if full else "", last[1]]


def live(frames, now, start=None):
    """docs/board/live.json: Order Flow entries and stocks to wait for, plus every CPR Swing and Order Flow signal of the last 15 days with its own stop, target and result."""
    import flow_entry as fe
    today = now.strftime("%Y-%m-%d"); J = _load("board/live.json"); sig = {(r["k"], r["date"], r["s"], r["side"], r["time"]): r for r in J.get("signals", [])}; wait = []; B = {}; days = set()
    for s, d in frames.items():
        if d is None or not len(d): continue
        B[s] = bars_of(d); days |= set(B[s])
        if s in ("NIFTY", "BANKNIFTY", "FINNIFTY"): continue
        a, m, day = fe.split(d); op = {(x, b[0]): b[1] for x, v in bars_of(d.assign(is_forming=False)).items() for b in v}          # opens, the candle that just started included
        for dd in ([x for x in sorted(set(day)) if x >= start] if start else [today]):
            have = {r["side"] for k, r in sig.items() if k[0] == "flow" and k[1] == dd and k[2] == s}; E, last = fe.day_entries(a, m, day, dd, 0 if start else now.hour * 60 + now.minute - 25)
            for side, t, x, i in E:
                if side in have: continue
                e = op.get((dd, t)); have.add(side); sig[("flow", dd, s, side, HM(t))] = dict(k="flow", date=dd, s=s, side=side, time=HM(t), entry=round(e or x["px"], 2), stop=x["stop"], target=x["target"], score=x["score"], zone=x["zone"], sure=e is not None)
            for r in sig.values():
                if r["k"] == "flow" and r["date"] == dd and r["s"] == s and not r.get("sure", True) and op.get((dd, MIN(r["time"]))): r["entry"], r["sure"] = round(op[(dd, MIN(r["time"]))], 2), True
            if dd == today and last and last["state"] == "WAIT" and last["side"] not in have: wait.append(dict(s=s, **{k: last[k] for k in ("side", "score", "px", "edge", "zone", "stop", "target", "rr", "away", "why")}))
    for dd, h in _load("cpr_swing_scanner.json").get("history", {}).items():
        for r in h.get("signals", []): sig.setdefault(("cpr_swing", dd, r["symbol"], r["direction"], r["time"]), dict(k="cpr_swing", date=dd, s=r["symbol"], side=r["direction"], time=r["time"], entry=r["entry"], stop=r["sl"], target=r["t1"], score=r["score"], opt=r.get("option") and [r["option"].get("strike"), r["option"].get("premium"), r["option"].get("expiry")]))
    for r in _load("trend_live.json").get("strong", []):                          # entry = the candle in which the 8th vote came
        if not r.get("at") or r["n"] < 8: continue
        e = {b[0]: b[1] for b in B.get(r["symbol"], {}).get(r["date"], [])}.get(MIN(r["at"])); z = 1 if r["side"] == "CE" else -1; key = ("strong", r["date"], r["symbol"], r["side"], r["at"])
        if e and key not in sig: sig[key] = dict(k="strong", date=r["date"], s=r["symbol"], side=r["side"], time=r["at"], entry=round(e, 2), stop=round(e * (1 - z * SL / 100), 2), target=round(e * (1 + z * TP / 100), 2), score=r["pct"])
    days = sorted(days); cut = (now - timedelta(days=15)).strftime("%Y-%m-%d"); over = now.hour * 60 + now.minute >= 930 or (days and days[-1] < today)
    for r in sig.values():
        if (r.get("res") or ["Open"])[0] in ("Open", "New") and r["s"] in B and r["date"] in B[r["s"]]: r["res"] = own_result(r, B[r["s"]], days, over)
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "live.json").write_text(json.dumps(dict(updated_ist=now.strftime("%Y-%m-%d %H:%M"), session=today, wait=sorted(wait, key=lambda x: (x["away"] > .5, -x["score"])), signals=sorted((r for r in sig.values() if r["date"] >= cut), key=lambda r: (r["date"], r["time"]), reverse=True)), separators=(",", ":")))
    print(f"[BOARD] order flow: {sum(r['k'] == 'flow' and r['date'] == today for r in sig.values())} entries today, {len(wait)} waiting", flush=True)


def signal_options():
    """live.json: the ATM option bought at each signal, taken from the priced day files"""
    J = _load("board/live.json"); D = {}
    for r in J.get("signals", []):
        if r["date"] not in D: D[r["date"]] = {tuple(x[:4]): x for x in _load(f"board/{r['date']}.json").get("rows", [])}
        x = D[r["date"]].get((r["k"], r["s"], r["side"], r["time"][:4] + ("0" if r["time"][4] < "5" else "5")))
        if x and len(x) >= 21 and x[13]: r["atm"] = [x[11], x[12], x[13], x[16]]
        else: r.pop("atm", None)
    if J: (OUT / "live.json").write_text(json.dumps(J, separators=(",", ":")))


def update(frames, now, budget=70):
    """Called by the live engine after every scan; frames = {stock: newest candles}. Also finishes earlier days that still have open trades."""
    today = now.strftime("%Y-%m-%d"); candles = {}
    try: live(frames, now)
    except Exception as x: print(f"[BOARD] order flow entries not updated: {x!r}")
    try:
        import option_premium; option_premium.atm({s: float(d["close"].iloc[-1]) for s, d in frames.items() if d is not None and len(d)}, now)
    except Exception as x: print(f"[BOARD] ATM prices not updated: {x!r}")
    try:                                                                  # green and red blocks of today's watchlist
        import levels; levels.track({s: bars_of(d) for s, d in frames.items()}, now)
    except Exception as x: print(f"[BOARD] live levels not updated: {x!r}")
    want = [today] + [d for d, a in _load("board/index.json").get("days", {}).items() if d != today and (any(x[4] + x[5] for x in a.values()) or d >= (now - timedelta(days=4)).strftime("%Y-%m-%d"))]
    for day in want:
        old = _load(f"board/{day}.json").get("rows", []); keys = signals(day)
        if not old and not keys: continue
        for s in {k[1] for k in keys} | {r[1] for r in old}:
            if s not in candles: candles[s] = bars_of(frames.get(s))
        rows = score(keys, candles, day, now, old)
        try: import option_premium; option_premium.attach(day, rows, budget)
        except Exception as x: print(f"[BOARD] option prices not updated: {x!r}")
        save(day, rows, now); print(f"[BOARD] {day}: {len(rows)} trades, {sum(r[7] == 'NODATA' for r in rows)} without candles", flush=True)
    signal_options()


def backfill(days_back):
    """One-off: fetch candles from Dhan and finish every stored day."""
    import scanner_engine_time_filtered as eng
    inst = eng.load_dhan_instrument_map(eng.WATCHLIST); now = datetime.now(IST); need = {k[1] for k in signals(now.strftime("%Y-%m-%d"))}
    for f in OUT.glob("20*.json"): need |= {r[1] for r in json.loads(f.read_text())["rows"] if r[7] in ("OPEN", "NODATA")}
    fr = {s: eng.fetch_dhan_intraday_5m(inst[s], days_back=days_back) for s in sorted(need) if s in inst}; print("fetched", sum(len(f) > 0 for f in fr.values()), "of", len(need), "missing", sorted(s for s in need if s not in inst or not len(fr[s])))
    update(fr, now)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--backfill", type=int, default=0); a.add_argument("--reindex", action="store_true"); a = a.parse_args()
    if a.reindex: reindex()
    if a.backfill: backfill(a.backfill)
