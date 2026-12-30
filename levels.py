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
