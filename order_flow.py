"""Order flow page: every F&O stock's path from the previous close, four flow checks, and order-block zones, all ESTIMATED from 5-minute candles (no tick or order-book data).
 buy share  = part of each candle's volume counted as buying, by where the candle closed inside its range
 POC / value area = price with the most volume today / the band holding about 70% of it
 order block = last opposite candle before a strong move (2x a usual candle or more) that broke the last 10 candles' high or low; zone = its open to its far end
 checks: price vs VWAP, price vs POC, buy share of the day, buy share of the last hour
The same snap() is used live and in research/order_flow_backtest.py."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
try: from numba import njit
except ImportError:
    def njit(*a, **k): return a[0] if a and callable(a[0]) else (lambda f: f)
OUT = Path("docs/order_flow.json"); BINS = 24; LOOK = 225


@njit(cache=False)
def snap(o, h, l, c, v, i0, i, pc, prof):
    """State at the close of candle i; i0 = first candle of the day; pc = previous close. Fills prof (BINS x 2: buy, sell).
    -> [vwap, poc, va_low, va_high, buy %, buy % last hour, delta (value), lean, side, zone_lo, zone_hi, status(0 none 1 untested 2 held), impulse, formed bar, distance %, score]"""
    r = np.zeros(16); hi = h[i0:i + 1].max(); lo = l[i0:i + 1].min(); w = max(hi - lo, 1e-9) / BINS; pv = vv = b = b1 = v1 = dl = 0.0; prof[:] = 0
    for k in range(i0, i + 1):
        rg = max(h[k] - l[k], 1e-9); s = (c[k] - l[k]) / rg if h[k] > l[k] else .5; t = (h[k] + l[k] + c[k]) / 3; pv += t * v[k]; vv += v[k]; b += s * v[k]; dl += (2 * s - 1) * v[k] * t
        if k > i - 12: b1 += s * v[k]; v1 += v[k]
        a = min(int((l[k] - lo) / w), BINS - 1); z = min(int((h[k] - lo) / w), BINS - 1); part = v[k] / (z - a + 1)
        for q in range(a, z + 1): prof[q, 0] += part * s; prof[q, 1] += part * (1 - s)
    if vv <= 0: return r
    tot = prof[:, 0] + prof[:, 1]; p = int(np.argmax(tot)); x = y = p; s = tot[p]
    while s < .7 * tot.sum() and (x > 0 or y < BINS - 1):
        dn = tot[x - 1] if x > 0 else -1.0; up = tot[y + 1] if y < BINS - 1 else -1.0
        if y < BINS - 1 and (x == 0 or up >= dn): y += 1; s += up
        else: x -= 1; s += dn
    px = c[i]; vw = pv / vv; poc = lo + (p + .5) * w; bs = b / vv * 100; bh = b1 / max(v1, 1e-9) * 100
    up = int(px > vw) + int(px > poc) + int(bs > 50.5) + int(bh > 50.5); dn = int(px < vw) + int(px < poc) + int(bs < 49.5) + int(bh < 49.5); sd = 1 if up > dn else (-1 if dn > up else (1 if px >= pc else -1)); lean = up if sd > 0 else dn
    st = max(12, i - LOOK); best = 0.0; avg = 0.0
    for k in range(st - 12, st): avg += (h[k] - l[k]) / 12
    zl = zh = imp = dist = 0.0; stat = 0; fb = -1; cur = avg
    # newest valid zone first
    for k in range(i - 1, st, -1):
        if (c[k] - o[k]) * sd >= 0: continue                                          # needs a candle against the move
        m = 0.0
        for q in range(max(1, k - 20), k): m += h[q] - l[q]
        m /= max(1, k - max(1, k - 20)); e = min(k + 3, i); mv = 0.0; je = -1
        for q in range(k + 1, e + 1):
            g = (c[q] - c[k]) * sd
            if g > mv: mv = g; je = q
        if m <= 0 or je < 0 or mv < 2 * m or (c[k + 1] - o[k + 1]) * sd <= 0: continue
        lev = h[max(0, k - 10):k + 1].max() if sd > 0 else l[max(0, k - 10):k + 1].min()
        if (c[je] - lev) * sd <= 0: continue
        a, z = (l[k], o[k]) if sd > 0 else (o[k], h[k]); ok = True; touched = False
        for q in range(je + 1, i + 1):
            if (c[q] - (a if sd > 0 else z)) * sd < 0: ok = False; break               # closed through the zone: broken
            if (l[q] <= z) if sd > 0 else (h[q] >= a): touched = True
        if not ok or (px - (z if sd > 0 else a)) * sd < -1e-9 * px: continue
        zl, zh, imp, fb, stat = a, z, mv / m, k, (2 if touched else 1); dist = abs(px - (z if sd > 0 else a)) / px * 100; break
    mvd = (px / pc - 1) * 100 * sd; sc = 12.5 * lean
    if stat: sc += (14 if stat == 1 else 10) + min(imp, 4.0) / 4 * 12 + max(0.0, 1 - dist / 1.5) * 12
    sc += min(max(mvd, 0.0), 3.0) / 3 * 12
    r[0] = vw; r[1] = poc; r[2] = lo + x * w; r[3] = lo + (y + 1) * w; r[4] = bs; r[5] = bh; r[6] = dl; r[7] = lean; r[8] = sd; r[9] = zl; r[10] = zh; r[11] = stat; r[12] = imp; r[13] = fb; r[14] = dist; r[15] = sc
    return r


_FUT = {}
def futures_oi(base, headers, now):
    """{symbol: open interest of the near + next month stock futures} from ONE Dhan quote call; {} when anything fails."""
    import io, pandas as pd, requests
    try:
        day = now.date()
        if _FUT.get("day") != day:
            m = pd.read_csv(io.StringIO(requests.get("https://images.dhan.co/api-data/api-scrip-master.csv", timeout=90).text), low_memory=False); m = m[(m["SEM_INSTRUMENT_NAME"] == "FUTSTK") & (m["SEM_EXM_EXCH_ID"] == "NSE")].copy()
            m["sym"] = m["SEM_TRADING_SYMBOL"].astype(str).str.extract(r"^(.*?)-[A-Za-z]{3}\d{4}-", expand=False); m["exp"] = pd.to_datetime(m["SEM_EXPIRY_DATE"], errors="coerce").dt.date; m = m[m["sym"].notna() & (m["exp"] >= day)].sort_values("exp").groupby("sym").head(2)
            _FUT.update(day=day, ids={str(i).split(".")[0]: s for i, s in zip(m["SEM_SMST_SECURITY_ID"], m["sym"])})
        for _ in range(3):
            r = requests.post(f"{base}/marketfeed/quote", headers=headers, json={"NSE_FNO": [int(i) for i in _FUT["ids"]]}, timeout=25)
            if r.status_code == 200: break
            import time; time.sleep(2)
        out = {}
        for i, q in ((r.json().get("data") or {}).get("NSE_FNO") or {}).items():
            if q.get("oi"): s = _FUT["ids"][str(i)]; out[s] = out.get(s, 0) + int(q["oi"])
        print(f"[FLOW] futures OI for {len(out)} stocks"); return out
    except Exception as e: print("[FLOW] futures OI skipped:", repr(e)); return {}


def write_live(frames, sector_of, now, path=OUT, oi=None):
    if len(frames) < 100: print(f"[FLOW] only {len(frames)} stocks, keeping the last file"); return
    try: old = json.loads(Path(path).read_text())
    except Exception: old = {}
    S, last = [], max(str(d["datetime"].iloc[-1].date()) for d in frames.values())
    for sym, d in frames.items():
        q = d.iloc[:-1] if bool(d["is_forming"].iloc[-1]) else d; day = q["datetime"].dt.date.astype(str).to_numpy()
        if len(q) < 60 or day[-1] != last: continue
        o, h, l, c, v = (q[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")); v = np.maximum(v, 0); i0 = int(np.argmax(day == last)); i = len(q) - 1
        if i0 < 20 or v[i0:].sum() <= 0: continue
        prof = np.zeros((BINS, 2)); pc = c[i0 - 1]; r = snap(o, h, l, c, v, i0, i, pc, prof); t = q["datetime"]; S.append((sym, pc, o, h, l, c, v, i0, i, r, prof, t))
    if len(S) < 100: print(f"[FLOW] only {len(S)} usable"); return
    prev_oi = old.get("oi") if old.get("session", last) < last else old.get("prev_oi"); prev_oi = prev_oi or {}; oi = oi or (old.get("oi") if old.get("session") == last else {}) or {}
    S.sort(key=lambda x: -x[9][15]); top = {x[0] for sd in (1, -1) for x in [y for y in S if y[9][8] == sd][:20]}; rows, f = [], lambda z, n=2: round(float(z), n)
    for sym, pc, o, h, l, c, v, i0, i, r, prof, t in S:
        pth = (c[i0:i + 1] / pc - 1) * 100; z = dict(s=sym, sec=sector_of.get(sym, "Other"), px=f(c[i]), chg=f(pth[-1]), side="CE" if r[8] > 0 else "PE", score=int(round(r[15])), lean=int(r[7]), vwap=f(r[0]), poc=f(r[1]), va=[f(r[2]), f(r[3])], buy=f(r[4], 1), buyh=f(r[5], 1), delta=f(r[6] / 1e7, 1), path=[f(x) for x in pth[2::3]])
        if r[11]: k = int(r[13]); z["zone"] = [f(r[9]), f(r[10]), int(r[11]), f(r[12], 1), f(r[14]), t.iloc[k].strftime("%d %b %H:%M")]
        hp, lp = h[:i0][-75:].max(), l[:i0][-75:].min(); P = (hp + lp + pc) / 3; lv = [hp, lp, 2 * P - lp, 2 * P - hp, P + hp - lp, P - hp + lp, h[i0:i + 1].max(), l[i0:i + 1].min()]; px = c[i]      # yesterday's high / low, pivot R1 S1 R2 S2, today's high / low
        z["res"] = [f(x) for x in sorted(x for x in lv if x > px * 1.001)[:2]]; z["sup"] = [f(x) for x in sorted((x for x in lv if x < px * .999), reverse=True)[:2]]
        if r[11]:
            sg = r[8]; stop = r[9] if sg > 0 else r[10]; tg = [x for x in (z["res"] if sg > 0 else z["sup"]) if abs(x - px) > .5 * abs(px - stop)]
            if tg and (px - stop) * sg > 0: z["rr"] = [f(stop), tg[0], f(abs(tg[0] - px) / abs(px - stop), 1)]
        if prev_oi.get(sym) and oi.get(sym): d_ = (oi[sym] / prev_oi[sym] - 1) * 100; z["oi"] = [f(d_, 1), ("Long build-up" if d_ > 0 else "Short covering") if pth[-1] >= 0 else ("Short build-up" if d_ > 0 else "Long unwinding")]
        if sym in top: z["bars"] = [[f(o[k]), f(h[k]), f(l[k]), f(c[k]), int(v[k])] for k in range(i0, i + 1)]; z["prof"] = [[int(a), int(b)] for a, b in prof]; z["rng"] = [f(l[i0:i + 1].min()), f(h[i0:i + 1].max())]
        rows.append(z)
    path = Path(path); path.write_text(json.dumps(dict(updated_ist=now.strftime("%Y-%m-%d %H:%M"), session=last, oi=oi, prev_oi=prev_oi, stocks=rows), separators=(",", ":"))); print(f"[FLOW] {len(rows)} stocks, up {sum(x['chg'] > 0 for x in rows)}, file {path.stat().st_size // 1024} KB")
