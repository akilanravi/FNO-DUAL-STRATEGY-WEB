"""Order Flow entries: the page only had a score, this gives it one clear entry rule. Same code live and in the 1-year replay.

ENTER when, at the close of a 5-minute candle: all 4 flow checks agree, the score is 85 or more, price is within 0.5% of a valid zone,
and the first target is at least as far as the stop behind the zone. Entry = open of the next candle, 9:30 to 14:30, once a day per stock and side.
WAIT when the checks and the score agree but the price is away from the zone, or the target is too near."""
from __future__ import annotations
import numpy as np, order_flow as of

MIN_SCORE, WAIT_SCORE, MIN_LEAN, NEAR, FIRST, LAST = 85, 75, 4, .5, 570, 870


def look(o, h, l, c, v, i0, i, prof):
    """State at the close of candle i -> None or dict(state READY / WAIT, side, score, zone, stop, target, rr, why)"""
    r = of.snap(o, h, l, c, v, i0, i, c[i0 - 1], prof)
    if r[15] < WAIT_SCORE or r[7] < MIN_LEAN or not r[11]: return None
    s = 1 if r[8] > 0 else -1; px, pc = c[i], c[i0 - 1]; hp, lp = h[max(0, i0 - 75):i0].max(), l[max(0, i0 - 75):i0].min(); P = (hp + lp + pc) / 3
    lv = [hp, lp, 2 * P - lp, 2 * P - hp, P + hp - lp, P - hp + lp, h[i0:i + 1].max(), l[i0:i + 1].min()]; stop = r[9] if s > 0 else r[10]; risk = abs(px - stop)
    if (px - stop) * s <= 0: return None
    tg = sorted((x for x in lv if (x - px) * s > max(.001 * px, .5 * risk)), key=lambda x: abs(x - px)); near = r[14] <= NEAR; edge = r[10] if s > 0 else r[9]
    rr = abs(tg[0] - px) / max(risk, 1e-9) if tg else 0.0; ok = near and rr >= 1 and r[15] >= MIN_SCORE
    return dict(state="READY" if ok else "WAIT", side="CE" if s > 0 else "PE", score=int(round(r[15])), lean=int(r[7]), zone=[round(float(r[9]), 2), round(float(r[10]), 2)], stop=round(float(stop), 2), target=round(float(tg[0]), 2) if tg else None, rr=round(float(rr), 1), px=round(float(px), 2),
                edge=round(float(edge), 2), away=round(float(r[14]), 2), why="" if ok else ("Price is away from the zone" if not near else "Target is closer than the stop" if rr < 1 else "Score is below 85"))


def split(d):
    """frame -> arrays of its closed candles, minute, day text"""
    q = d[~d["is_forming"].astype(bool)] if "is_forming" in d else d; t = q["datetime"]; t = t.dt.tz_convert("Asia/Kolkata") if t.dt.tz is not None else t
    a = [q[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")]; a[4] = np.maximum(a[4], 0); return a, (t.dt.hour * 60 + t.dt.minute).to_numpy(), t.dt.strftime("%Y-%m-%d").to_numpy()


def day_entries(a, m, day, d, start=0):
    """All entries of day d from candle minute `start` on -> [(side, entry minute, signal dict, index of the signal candle)] and the state at the last candle"""
    ix = np.flatnonzero(day == d); out, seen, prof, last = [], set(), np.zeros((of.BINS, 2)), None
    if not len(ix) or ix[0] < 40: return out, None
    for i in ix:
        if m[i] < max(FIRST - 5, start) or m[i] + 5 > 915: continue
        last = look(*a, ix[0], i, prof)
        if last and last["state"] == "READY" and last["side"] not in seen and m[i] + 5 <= LAST: seen.add(last["side"]); out.append((last["side"], int(m[i]) + 5, last, i))
    return out, last
