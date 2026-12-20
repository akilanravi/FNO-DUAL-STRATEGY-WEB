"""Top 3 Strategy tab: checks the 3 tested rules of every stock and index after each closed 5-minute candle.

docs/top3_strategies.json  the rules with their test results (built from the 5-year study)
docs/top3_live.json        today's matches with time stamps (written here)

Entry = open of the candle after the signal candle, 9:30 to 1:00 pm. Target 0.7%, stop 0.4% (stop first if one candle touches both), out at 15:15.
One open trade per rule, at most 2 a day: the same as in the test. Prices are the stock or index price, not the option premium. Places no orders."""
from __future__ import annotations
import json, time
from datetime import timedelta
from pathlib import Path
import numpy as np, pandas as pd
import top3_rules as R

RULES, LIVE, TP, SL, HIST_DAYS = Path("docs/top3_strategies.json"), Path("docs/top3_live.json"), 0.7, 0.4, 50
_HIST, _DAY, COLS = {}, [""], ["datetime", "open", "high", "low", "close", "volume"]


def naive(d):
    d = d[COLS + (["is_forming"] if "is_forming" in d else [])].copy()
    if d.datetime.dt.tz is not None: d["datetime"] = d.datetime.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    d["datetime"] = d["datetime"].astype("datetime64[ns]"); return d


def load_history(rules, inst, fetch, now):
    """About 30 earlier sessions per symbol, once a day (EMA 200, 14-day ATR and 20-day volume need them)."""
    if _DAY[0] != str(now.date()): _HIST.clear(); _DAY[0] = str(now.date())
    miss = [s for s in {"NIFTY": 1, **rules} if s not in _HIST]
    if miss: from concurrent.futures import ThreadPoolExecutor
    if miss:
        def get(s):
            d = fetch(inst.get(s) or rules[s]["inst"], days_back=HIST_DAYS)
            if len(d): d = naive(d); _HIST[s] = d[d.datetime < pd.Timestamp(now.date())][COLS]
        t = time.time()
        with ThreadPoolExecutor(5) as p: list(p.map(get, miss))
        print(f"[TOP3] history for {len(_HIST)} symbols, {time.time() - t:.0f}s", flush=True)


def follow(G, real, d, b, s):
    """-> (status, exit candle, exit price) of an entry at the open of candle b; OPEN while neither level is touched."""
    o, h, l, c = (G[k][d] for k in ("open", "high", "low", "close")); p = o[b]; stop, tgt = p * (1 - s * SL / 100), p * (1 + s * TP / 100); last = b
    for k in range(b, R.LASTBAR + 1):
        if not real[d, k]: continue
        last = k; lo, hi = (l[k], h[k]) if s > 0 else (h[k], l[k])
        if (lo - stop) * s <= 0: return "STOP", k, o[k] if (o[k] - stop) * s < 0 else stop
        if (hi - tgt) * s >= 0: return "TARGET", k, tgt
    return ("CLOSED", R.LASTBAR, c[R.LASTBAR]) if real[d, R.LASTBAR + 1:].any() else ("OPEN", last, c[last])


def matches(df, info, nif, today, n_ready):
    """Today's matches of one symbol. n_ready = number of 5-minute candles of today that have closed."""
    u, G, real = R.grid(df, today)
    if len(u) < 17 or u[-1] != today: return None
    names, Z, valid, _ = R.conditions(u, G, nif, np.array(info["lim"])); ix = {n: i for i, n in enumerate(names)}; d = len(u) - 1; out = []
    for r in info["top"]:
        s = 1 if r["side"] == "CE" else -1; sig = np.logical_and.reduce([Z[ix[n], 0 if s > 0 else 1, d] for n in r["rule"]]); n = j = 0
        while j < R.SLOTS and n < 2:
            b = R.FIRST + j
            if b > n_ready: break                                     # signal candle b-1 has not closed yet
            if not sig[j] or not real[d, b - 1]: j += 1; continue
            if not real[d, b]:
                if b < n_ready: j += 1; continue                      # no candle at the entry time: no trade, as in the test
                out.append((r["rank"], r["side"], b, float(G["close"][d, b - 1]), "NEW", None, None)); break
            st, k, px = follow(G, real, d, b, s); out.append((r["rank"], r["side"], b, float(G["open"][d, b]), st, k, float(px))); n += 1
            if st == "OPEN": break
            j = k + 1 - R.FIRST
    real_close = G["close"][d][real[d]]; return out, float(real_close[-1]) if len(real_close) else None


def update(frames, inst, fetch, now):
    """frames: {symbol: newest candles of this scan}. Called after the S1/S2 results are published, so it never delays them."""
    rules = json.loads(RULES.read_text())["symbols"]; t0 = time.time(); load_history(rules, inst, fetch, now); today = pd.Timestamp(now.date()); hm = lambda b: f"{(555 + 5 * b) // 60:02d}:{(555 + 5 * b) % 60:02d}"
    def frame(s):
        f = frames.get(s)
        if f is None or not len(f): f = fetch(inst.get(s) or rules[s]["inst"], days_back=4)
        if not len(f) or s not in _HIST: return None
        f = naive(f); f = f[f.datetime >= today]; return pd.concat([_HIST[s], f[COLS]], ignore_index=True) if len(f) else None
    ready = min(75, max(0, (now.hour * 60 + now.minute - 555) // 5)); nf = frame("NIFTY")
    if nf is None: print("[TOP3] no NIFTY candles for today, nothing to check"); return
    u, G, _ = R.grid(nf, today); nif = R.context(u, G)
    try: old = json.loads(LIVE.read_text()); seen = {(r[0], r[1], r[3]): r[4] for r in old["rows"]} if old.get("date") == str(today.date()) else {}
    except Exception: seen = {}
    rows, checked, bad = [], 0, []
    for s, info in rules.items():
        try:
            df = nf if s == "NIFTY" else frame(s); m = None if df is None else matches(df, info, nif, today, ready)
            if m is None: continue
            checked += 1; stamp = now.strftime("%H:%M:%S")
            for rank, side, b, e, st, k, px in m[0]:
                z = 1 if side == "CE" else -1; done = st in ("TARGET", "STOP", "CLOSED"); now_px = px if done else m[1]
                rows.append([s, rank, side, hm(b), seen.get((s, rank, hm(b)), stamp), round(e, 2), round(e * (1 + z * TP / 100), 2), round(e * (1 - z * SL / 100), 2), st, hm(k) if done else "", round(now_px, 2), round((now_px / e - 1) * 100 * z, 2)])
        except Exception as x: bad.append(f"{s}: {x!r}")
    if bad: print("[TOP3] errors:", bad[:5], len(bad))
    if checked < .5 * len(rules): print(f"[TOP3] only {checked} of {len(rules)} symbols had data, keeping the last file"); return
    rows.sort(key=lambda r: (r[3], r[4], r[0]), reverse=True)
    LIVE.write_text(json.dumps(dict(updated_ist=now.strftime("%Y-%m-%d %H:%M:%S"), date=str(today.date()), checked=checked, cols="symbol rank side entry_time seen_at entry target stop status exit_time price pct".split(), rows=rows), separators=(",", ":")))
    print(f"[TOP3] {len(rows)} matches today, {checked} symbols, {time.time() - t0:.0f}s", flush=True)
