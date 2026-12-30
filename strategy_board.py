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
# id: (name, what it does, 2-year test of the site's own version with its own exits: trades, average stock move %)
STRATS = {
    "s2": ("Strategy 2", "9 EMA retest or flip, with volume, NIFTY and previous-day filters", (10052, .024)),
    "top3": ("Top3", "The 3 best-tested rules of each stock, 9:30 to 1:00", None),
    "orb_rt": ("ORB breakout + retest", "Breaks the 15-minute opening range, then retests it", (42419, .019)),
    "orb": ("ORB 15 min", "Breaks the 15-minute opening range, with Supertrend", (21026, .022)),
    "momentum": ("Momentum", "Big candle, 2x volume, new day high or low", (29022, .022)),
    "ema_x": ("EMA 9/15 cross", "EMA 9 crosses EMA 15, with RSI and VWAP", (51387, .034)),
    "pivot_rt": ("Pivot R1/S1 retest", "Breaks pivot R1 or S1, then retests it", (23736, .017)),
    "pdh_rt": ("Yesterday high/low retest", "Breaks yesterday's high or low, then retests it", (23401, .016)),
    "scalp": ("Scalping", "Pullback to EMA 9 on the trend side of VWAP", (61156, .013)),
    "candle": ("Candle patterns", "The top 10 tested candle patterns", None),
    "s3": ("Strategy 3 (SMC)", "Fair value gap or order block; paper trades only", None),
    "cpr_final": ("CPR Final", "Weekly and daily CPR, with the stock's sector index", None),
    "cpr_fade": ("CPR range fade", "Fades the edge of a wide CPR", None),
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
    done = {tuple(r[:4]): r for r in old if r[7] in ("TARGET", "STOP", "EOD")}; over = day < now.strftime("%Y-%m-%d") or now.hour * 60 + now.minute >= 930; rows = []
    for k, e in {**{tuple(r[:4]): r[4] for r in old}, **keys}.items():          # a signal once shown stays on the board
        if k in done and abs(done[k][4] / e - 1) < 2e-4: rows.append(done[k]); continue
        z = 1 if k[2] == "CE" else -1; b = candles.get(k[1], {}).get(day, []); r = replay(b, k[2], k[3], e, over) if b else None
        res, tx, px = r or ("NODATA", "", e)
        rows.append([*k, e, round(e * (1 + z * TP / 100), 2), round(e * (1 - z * SL / 100), 2), res, tx, round(px, 2), round((px / e - 1) * 100 * z, 3)])
    return sorted(rows, key=lambda r: (r[3], r[1], r[0]), reverse=True)


def save(day, rows, now):
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"{day}.json").write_text(json.dumps(dict(date=day, rows=rows), separators=(",", ":")))
    I = _load("board/index.json"); days = I.get("days", {}); a = {}
    for r in rows:
        x = a.setdefault(r[0], dict(n=0, t=0, s=0, e=0, o=0, x=0, pl=0.0, ce=0, cepl=0.0)); x["n"] += 1; x[{"TARGET": "t", "STOP": "s", "EOD": "e", "OPEN": "o"}.get(r[7], "x")] += 1; x["pl"] += r[10]
        if r[2] == "CE": x["ce"] += 1; x["cepl"] += r[10]
    for x in a.values(): x["pl"], x["cepl"] = round(x["pl"], 3), round(x["cepl"], 3)
    days[day] = a
    (OUT / "index.json").write_text(json.dumps(dict(updated_ist=now.strftime("%Y-%m-%d %H:%M"), target=TP, stop=SL,
        strategies=[dict(id=k, name=v[0], rule=v[1], test=v[2] and dict(n=v[2][0], avg=v[2][1])) for k, v in STRATS.items()], days=dict(sorted(days.items()))), separators=(",", ":")))


def update(frames, now):
    """Called by the live engine after every scan; frames = {stock: newest candles}. Also finishes earlier days that still have open trades."""
    today = now.strftime("%Y-%m-%d"); candles = {}
    want = [today] + [d for d, a in _load("board/index.json").get("days", {}).items() if d != today and any(x["o"] + x["x"] for x in a.values())]
    for day in want:
        old = _load(f"board/{day}.json").get("rows", []); keys = signals(day)
        if not old and not keys: continue
        for s in {k[1] for k in keys} | {r[1] for r in old}:
            if s not in candles: candles[s] = bars_of(frames.get(s))
        rows = score(keys, candles, day, now, old); save(day, rows, now); print(f"[BOARD] {day}: {len(rows)} trades, {sum(r[7] == 'NODATA' for r in rows)} without candles", flush=True)


def backfill(days_back):
    """One-off: fetch candles from Dhan and finish every stored day."""
    import scanner_engine_time_filtered as eng
    inst = eng.load_dhan_instrument_map(eng.WATCHLIST); now = datetime.now(IST); need = {k[1] for k in signals(now.strftime("%Y-%m-%d"))}
    for f in OUT.glob("20*.json"): need |= {r[1] for r in json.loads(f.read_text())["rows"]}
    fr = {s: eng.fetch_dhan_intraday_5m(inst[s], days_back=days_back) for s in sorted(need) if s in inst}; print("fetched", sum(len(f) > 0 for f in fr.values()), "of", len(need), "missing", sorted(s for s in need if s not in inst or not len(fr[s])))
    update(fr, now)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--backfill", type=int, default=0); a = a.parse_args()
    if a.backfill: backfill(a.backfill)
