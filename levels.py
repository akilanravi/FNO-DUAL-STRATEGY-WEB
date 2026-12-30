"""Support and resistance for the next session: monthly, weekly and daily CPR of every F&O stock and index -> docs/board/levels.json ("Tomorrow" tab).

Each CPR uses the last COMPLETED month, week and day before the session. Levels closer than 0.2% are joined into one zone; a zone named by two or three time frames is stronger.
Side: CE when the price is above the monthly, weekly and daily CPR, PE when below all three, otherwise "Mixed". Called by cpr_swing_scanner.py on the daily candles it already has."""
import json
from pathlib import Path

OUT = Path("docs/board/levels.json"); JOIN = .2


def cpr(h, l, c):
    p, b = (h + l + c) / 3, (h + l) / 2; t = 2 * p - b; hi, lo = max(t, b), min(t, b); r = lambda x: round(float(x), 2)
    return dict(tc=r(hi), p=r(p), bc=r(lo), r1=r(2 * p - l), r2=r(p + h - l), s1=r(2 * p - h), s2=r(p - h + l), h=r(h), l=r(l), w=round(float((hi - lo) / c * 100), 2))


NAME = {"tc": "CPR top", "bc": "CPR bottom", "r1": "R1", "r2": "R2", "s1": "S1", "s2": "S2", "h": "high", "l": "low"}


def zones(px, L):
    """-> (supports, resistances) nearest first: [low, high, label, number of time frames]"""
    pts = sorted((v[k], f"{t} {NAME[k]}", t) for t, v in L.items() for k in NAME); z = []
    for x, n, t in pts:
        if z and (x / z[-1][1] - 1) * 100 <= JOIN and (z[-1][1] < px) == (x < px): z[-1][1] = x; z[-1][2].append(n); z[-1][3].add(t)
        else: z.append([x, x, [n], {t}])
    f = lambda a: [[q[0], q[1], ", ".join(q[2]), len(q[3])] for q in a]
    return f([q for q in reversed(z) if q[1] < px][:3]), f([q for q in z if q[0] >= px][:3])


def build(daily, sector_of, now, target, wl=()):
    """daily: {stock: completed daily candles with date, high, low, close}; target: date of the session the levels are for"""
    swing = {(w["symbol"], w["direction"]): w["score"] for w in wl}; rows = []
    for s, d in daily.items():
        d = d[d["date"] < target]
        if len(d) < 25: continue
        ym = [(x.year, x.month) for x in d["date"]]; wk = [tuple(x.isocalendar()[:2]) for x in d["date"]]; cm, cw = (target.year, target.month), tuple(target.isocalendar()[:2])
        pm = max((x for x in ym if x < cm), default=None); pw = max((x for x in wk if x < cw), default=None)
        if not pm or not pw: continue
        H = lambda m: cpr(d["high"][m].max(), d["low"][m].min(), d["close"][m].iloc[-1]); M, W = H([x == pm for x in ym]), H([x == pw for x in wk]); a, b = d.iloc[-1], d.iloc[-2]; D, Y = cpr(a.high, a.low, a.close), cpr(b.high, b.low, b.close)
        px = float(a.close); side = [1 if px > v["tc"] else -1 if px < v["bc"] else 0 for v in (M, W, D)]; n = sum(side); sg = 1 if n > 0 else -1; al = abs(n) == 3; sup, res = zones(px, dict(Monthly=M, Weekly=W, Daily=D))
        shift = 1 if D["bc"] > Y["tc"] else -1 if D["tc"] < Y["bc"] else 0; nar = D["w"] <= .25; ahead = res if sg > 0 else sup; room = abs((ahead[0][0] if sg > 0 else ahead[0][1]) / px - 1) * 100 if ahead else 9.0; sd = "CE" if sg > 0 else "PE"
        sw = swing.get((s, sd)); score = 40 * al + 15 * (shift == sg) + 20 * nar + 10 * (W["w"] <= .5) + min(room, 1.5) * 6 + (6 if sw else 0)
        rows.append(dict(s=s, sec=sector_of.get(s, "Index"), px=round(px, 2), side=sd if al else "Mixed", tf=side, type="Narrow" if nar else "Wide" if D["w"] >= .75 else "Normal", shift=shift, room=round(room, 2), score=round(score), swing=sw, sup=sup, res=res, m=M, w=W, d=D))
    if len(rows) < 50: print(f"[LEVELS] only {len(rows)} stocks, keeping the last file"); return
    rows.sort(key=lambda r: -r["score"]); OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(updated_ist=now.strftime("%Y-%m-%d %H:%M"), session=str(target), rows=rows), separators=(",", ":"))); print(f"[LEVELS] {len(rows)} stocks for {target}", flush=True)


LIVE = Path("docs/board/levels_live.json")


def track(bars, now):
    """Live state of today's watchlist levels from 5-minute candles -> docs/board/levels_live.json. bars: {stock: {date: [(minute, open, high, low, close)]}}
    CE (green): a candle closed above resistance 1.   PE (red): a candle closed below support 1.   TOUCH: price reached the level, no close beyond it yet.
    FAILED: after the break a candle closed back beyond the level on the other side. Row: [state, side, level, time, price now, best move % since the break]"""
    J = json.loads(OUT.read_text()); day = now.strftime("%Y-%m-%d")
    if J["session"] != day: return
    hm = lambda m: f"{m // 60:02d}:{m % 60:02d}"; rows = {}
    for r in J["rows"]:
        b = bars.get(r["s"], {}).get(day)
        if not b: continue
        st = ["", "", None, "", b[-1][4], 0.0]; up = r["res"][0] if r["res"] else None; dn = r["sup"][0] if r["sup"] else None
        for m, o, h, l, c in b:
            if st[0] in ("", "TOUCH", "FAILED"):
                if up and c > up[1]: st[:4] = ["ON", "CE", up[1], hm(m + 5)]; st[5] = 0.0
                elif dn and c < dn[0]: st[:4] = ["ON", "PE", dn[0], hm(m + 5)]; st[5] = 0.0
                elif st[0] != "FAILED" and up and h >= up[0]: st[:4] = ["TOUCH", "CE", up[0], hm(m)]
                elif st[0] != "FAILED" and dn and l <= dn[1]: st[:4] = ["TOUCH", "PE", dn[1], hm(m)]
            elif st[0] == "ON":
                s = 1 if st[1] == "CE" else -1; back = (dn[0] if dn else up[0] * .99) if s > 0 else (up[1] if up else dn[1] * 1.01); st[5] = max(st[5], round(((h if s > 0 else l) / st[2] - 1) * 100 * s, 2))
                if (c - back) * s < 0: st[0], st[3] = "FAILED", hm(m + 5)
        rows[r["s"]] = st
    LIVE.write_text(json.dumps(dict(updated_ist=now.strftime("%Y-%m-%d %H:%M"), session=day, rows=rows), separators=(",", ":"))); print(f"[LEVELS] live: {sum(x[0] == 'ON' for x in rows.values())} on, {sum(x[0] == 'TOUCH' for x in rows.values())} at a level", flush=True)
