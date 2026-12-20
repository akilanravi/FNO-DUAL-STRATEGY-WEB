"""Indicator conditions of the Top 3 tab. The code of ind() and conditions() is copied unchanged from the backtest
(dhan-cpr-5y-research, branch cpr-history-study, reverse_entry_study.py), so a live match means the same thing as a tested one.
Everything is known at the close of the candle BEFORE the entry candle."""
from __future__ import annotations
import numpy as np, pandas as pd

BARS, FIRST, SLOTS, LASTBAR = 75, 3, 43, 71     # 9:15 grid; entry candles 9:30 to 13:00; last candle held is 15:10-15:15


def grid(d, today):
    """d: candles with naive IST datetime. Days with fewer than 70 candles are dropped, except today. Splits are adjusted backwards."""
    m = d.datetime.dt.hour * 60 + d.datetime.dt.minute - 555; ok = (m >= 0) & (m < 375) & (m % 5 == 0); d, m = d[ok], m[ok]; day = d.datetime.dt.normalize()
    keep = ((day.map(day.value_counts()) >= 70) | (day == today)).to_numpy(); d, b, day = d[keep], (m[keep] // 5).to_numpy(), day[keep]; u, i = np.unique(day.to_numpy(), return_inverse=True)
    G = {k: np.full((len(u), BARS), np.nan) for k in ("open", "high", "low", "close", "volume")}
    for k in G: G[k][i, b] = d[k].to_numpy(float)
    real = ~np.isnan(G["open"]); c = pd.DataFrame(G["close"]).ffill(axis=1).bfill(axis=1).to_numpy()
    for k in ("open", "high", "low", "close"): G[k] = np.where(real, G[k], c)
    G["volume"] = np.nan_to_num(G["volume"])
    if len(u) > 1:
        r = np.r_[1, G["open"][1:, 0] / G["close"][:-1, -1]]; r = np.where((r < .82) | (r > 1.22), r, 1.); f = np.r_[np.cumprod(r[::-1])[::-1][1:], 1.][:, None]
        for k in ("open", "high", "low", "close"): G[k] = G[k] * f
        G["volume"] = G["volume"] / f
    return pd.DatetimeIndex(u), G, real


def context(u, G):
    c = G["close"]; tp = (G["high"] + G["low"] + c) / 3; vw = np.cumsum(tp, 1) / np.arange(1, BARS + 1); pc = np.r_[np.nan, c[:-1, -1]][:, None]
    e = pd.Series(c.ravel()); t = (e.ewm(span=9, adjust=False).mean() - e.ewm(span=21, adjust=False).mean()).to_numpy().reshape(c.shape)
    return {"day": u, "mv": 100 * (c / G["open"][:, :1] - 1), "chg": 100 * (c / pc - 1), "vw": c - vw, "tr": t}


def rma(x, n): return x.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def st_dir(h, l, c, atr, mult):
    n = len(c); out = np.zeros(n); up = dn = np.nan; d = 1.
    for i in range(n):
        if np.isnan(atr[i]): continue
        m = (h[i] + l[i]) / 2; u = m + mult * atr[i]; v = m - mult * atr[i]
        if not np.isnan(up):
            if not (u < up or c[i - 1] > up): u = up
            if not (v > dn or c[i - 1] < dn): v = dn
            if d > 0 and c[i] < v: d = -1.
            elif d < 0 and c[i] > u: d = 1.
        up, dn = u, v; out[i] = d
    return out


def ind(o, h, l, c):
    C, H, L = pd.Series(c), pd.Series(h), pd.Series(l); pc = C.shift(); tr = pd.concat([H - L, (H - pc).abs(), (L - pc).abs()], axis=1).max(axis=1)
    q = {f"e{n}": C.ewm(span=n, adjust=False).mean().to_numpy() for n in (9, 21, 50, 200)}; a10, a14 = rma(tr, 10), rma(tr, 14); q["atr"] = a14.to_numpy(); q["st"] = st_dir(h, l, c, a10.to_numpy(), 3.)
    d = C.diff(); q["rsi"] = (100 - 100 / (1 + rma(d.clip(lower=0), 14) / rma(-d.clip(upper=0), 14))).to_numpy()
    u, w = H.diff(), -L.diff(); p = 100 * rma(u.where((u > w) & (u > 0), 0.), 14) / a14; m = 100 * rma(w.where((w > u) & (w > 0), 0.), 14) / a14; q["di"] = (p - m).to_numpy(); q["adx"] = rma(100 * (p - m).abs() / (p + m), 14).to_numpy()
    mac = C.ewm(span=12, adjust=False).mean() - C.ewm(span=26, adjust=False).mean(); q["hist"] = (mac - mac.ewm(span=9, adjust=False).mean()).to_numpy()
    s, sd = C.rolling(20).mean(), C.rolling(20).std(ddof=0); q["bbz"] = ((C - s) / sd).to_numpy(); bw = 4 * sd / s; q["sq"] = (bw / bw.rolling(150).median()).to_numpy()
    return q


def conditions(u, G, nif, lim):
    """(names, array cond x side x day x slot, continuous features). Side 0 = CE (up), side 1 = PE (down): every direction is mirrored."""
    o, h, l, c, v = (G[k] for k in ("open", "high", "low", "close", "volume")); nd = len(u); f = lambda x: x.reshape(nd, BARS)
    q = {k: f(x) for k, x in ind(*(x.ravel() for x in (o, h, l, c))).items()}; sl = slice(FIRST - 1, FIRST - 1 + SLOTS); S = lambda x: x[:, sl]
    k15 = np.arange(BARS) // 3; o15, h15, l15, c15 = o[:, ::3], np.maximum.reduceat(h, np.arange(0, BARS, 3), 1), np.minimum.reduceat(l, np.arange(0, BARS, 3), 1), c[:, 2::3]
    q15 = ind(*(x.ravel() for x in (o15, h15, l15, c15))); done = (np.arange(nd)[:, None] * 25 + (np.arange(BARS)[None] + 1) // 3 - 1).clip(0)      # last COMPLETED 15-minute candle
    tr15, st15 = (q15["e9"] - q15["e21"])[done], q15["st"][done]
    tp = (h + l + c) / 3; w = v if (v.sum(1) > 0).mean() > .5 else np.ones_like(v); cw = np.cumsum(w, 1); vw = np.where(cw > 0, np.cumsum(tp * w, 1) / np.where(cw > 0, cw, 1), np.cumsum(tp, 1) / np.arange(1, BARS + 1))
    H, L, C = h.max(1), l.min(1), c[:, -1]; sh = lambda x: np.r_[np.nan, x[:-1]]; pH, pL, pC = sh(H), sh(L), sh(C); P = (pH + pL + pC) / 3; B = (pH + pL) / 2; T = 2 * P - B; top, bot = np.maximum(B, T), np.minimum(B, T)
    tr = np.fmax(H - L, np.fmax(abs(H - pC), abs(L - pC))); atrD = sh(pd.Series(tr).rolling(14).mean().to_numpy()); wid = 100 * (top - bot) / P; wq = lim[:2]; ap = 100 * atrD / pC; aq = lim[2:]
    up, dn = bot > sh(top), top < sh(bot); D = lambda x: np.repeat(x[:, None], SLOTS, 1); hh, ll = np.maximum.accumulate(h, 1), np.minimum.accumulate(l, 1)
    orh, orl = h[:, :3].max(1), l[:, :3].min(1); mv = S(100 * (c / o[:, :1] - 1)); gap = 100 * (o[:, 0] / pC - 1); rng = S(hh - ll) / D(atrD); a5 = S(100 * q["atr"] / c); pr = 100 * (pC / sh(pC) - 1)
    rv = S(np.where(v.sum() > 0, v / np.maximum(pd.DataFrame(v).rolling(20, min_periods=10).mean().shift().to_numpy(), 1e-9), np.nan)); j = pd.Index(nif["day"]).get_indexer(u); N = {k: np.where((j >= 0)[:, None], nif[k][j], np.nan)[:, sl] for k in ("mv", "chg", "vw", "tr")}
    cc, oo, e9, e21 = S(c), S(o), S(q["e9"]), S(q["e21"]); slot = np.repeat(np.arange(SLOTS)[None], nd, 0); flat = lambda x, n: f(pd.Series(x.ravel()).shift(n).to_numpy())
    stf = S(sum((q["st"] != flat(q["st"], k)) & True for k in (1, 2, 3)) > 0); dif = q["e9"] - q["e21"]; crs = S(sum(np.sign(dif) != np.sign(flat(dif, k)) for k in (1, 2, 3)) > 0); body = S((c - o) / np.maximum(h - l, 1e-9)); run = S(np.sign(c - o) + np.sign(flat(c - o, 1)) + np.sign(flat(c - o, 2)))
    hi, lo, hp = S(h), S(l), S(flat(q["hist"], 1)); rsi, adx, di, hist, bbz, sq, st = (S(q[k]) for k in ("rsi", "adx", "di", "hist", "bbz", "sq", "st")); rs = 100 * (cc / D(pC) - 1) - N["chg"]; out = []
    with np.errstate(invalid="ignore"):
        for s in (1, -1):
            r = rsi if s > 0 else 100 - rsi; far = (cc - S(vw)) / cc * 100 * s; Z = {}
            Z["Price beyond EMA 9"] = (cc - e9) * s > 0; Z["EMA 9/21 in trade direction"] = (e9 - e21) * s > 0; Z["EMA 9/21 crossed in last 3 candles"] = crs & ((e9 - e21) * s > 0)
            Z["Price beyond EMA 50"] = (cc - S(q["e50"])) * s > 0; Z["Price beyond EMA 200"] = (cc - S(q["e200"])) * s > 0; Z["Price on wrong side of EMA 200"] = (cc - S(q["e200"])) * s < 0
            Z["Supertrend 10,3 in trade direction"] = st * s > 0; Z["Supertrend 10,3 against trade"] = st * s < 0; Z["Supertrend flipped in last 3 candles"] = stf & (st * s > 0); Z["15-min Supertrend in trade direction"] = S(st15) * s > 0; Z["15-min EMA 9/21 in trade direction"] = S(tr15) * s > 0
            Z["Price beyond VWAP"] = far > 0; Z["Price on wrong side of VWAP"] = far < 0; Z["More than 0.5% beyond VWAP"] = far > .5; Z["More than 0.5% on wrong side of VWAP"] = far < -.5
            Z["RSI strong (CE >60, PE <40)"] = r > 60; Z["RSI extreme (CE >70, PE <30)"] = r > 70; Z["RSI middle 45-55"] = abs(r - 50) < 5; Z["RSI reversal zone (CE <35, PE >65)"] = r < 35
            Z["ADX above 25"] = adx > 25; Z["ADX above 35"] = adx > 35; Z["ADX below 20"] = adx < 20; Z["DI in trade direction"] = di * s > 0; Z["MACD histogram in direction and growing"] = (hist * s > 0) & ((hist - hp) * s > 0)
            Z["Close outside Bollinger band, trade direction"] = bbz * s > 2; Z["Close outside opposite Bollinger band"] = bbz * s < -2; Z["Bollinger squeeze"] = sq < .7
            edge = top if s > 0 else bot; back = bot if s > 0 else top; Z["Price beyond CPR"] = (cc - D(edge)) * s > 0; Z["Price inside CPR"] = (cc <= D(top)) & (cc >= D(bot)); Z["Price on wrong side of CPR"] = (cc - D(back)) * s < 0
            Z["Narrow CPR"] = D(wid < wq[0]); Z["Wide CPR"] = D(wid > wq[1]); Z["CPR shifted in trade direction"] = D(up if s > 0 else dn); Z["CPR shifted against trade"] = D(dn if s > 0 else up)
            Z["Beyond previous day high/low"] = (cc - D(pH if s > 0 else pL)) * s > 0; Z["Beyond 15-min opening range"] = (cc - D(orh if s > 0 else orl)) * s > 0; Z["Inside opening range"] = (cc < D(orh)) & (cc > D(orl))
            Z["Moved over 0.5% from open in direction"] = mv * s > .5; Z["Moved over 1% from open in direction"] = mv * s > 1; Z["Moved over 0.5% from open against"] = mv * s < -.5; Z["Moved over 1% from open against"] = mv * s < -1
            Z["Gap over 0.3% in direction"] = D(gap * s > .3); Z["Gap over 0.3% against"] = D(gap * s < -.3); Z["Volume over 1.5x normal for that time"] = rv > 1.5; Z["Volume over 3x normal for that time"] = rv > 3
            Z["5-min ATR above 0.25%"] = a5 > .25; Z["5-min ATR above 0.40%"] = a5 > .40; Z["High daily volatility (top third)"] = D(ap > aq[1]); Z["Low daily volatility (bottom third)"] = D(ap < aq[0])
            Z["Strong candle in direction"] = body * s > .6; Z["Three candles in direction"] = run * s == 3; Z["Pullback to EMA 21 and bounce"] = (((lo if s > 0 else hi) - e21) * s <= 0) & ((cc - e21) * s > 0) & ((cc - oo) * s > 0) & ((e9 - e21) * s > 0)
            Z["Day range used under 50% of ATR"] = rng < .5; Z["Day range used over 80% of ATR"] = rng > .8; Z["Previous day moved over 1% in direction"] = D(pr * s > 1); Z["Previous day moved over 1% against"] = D(pr * s < -1)
            Z["NIFTY beyond its average price"] = N["vw"] * s > 0; Z["NIFTY over 0.3% from open in direction"] = N["mv"] * s > .3; Z["NIFTY EMA 9/21 in direction"] = N["tr"] * s > 0; Z["Stronger than NIFTY by 1% in direction"] = rs * s > 1
            Z["Entry 9:30-10:10"] = slot < 9; Z["Entry 10:15-11:25"] = (slot >= 9) & (slot < 24); Z["Entry 11:30-1:00"] = slot >= 24; out.append(Z)
    valid = ~np.isnan(D(atrD)) & ~np.isnan(S(q["atr"])) & (np.arange(nd)[:, None] >= 15); X = np.stack([(cc - e9) / cc, (e9 - e21) / cc, (cc - S(q["e200"])) / cc, (cc - S(vw)) / cc, rsi, adx, di, hist / cc, bbz, sq, (cc - D(P)) / cc, D(wid), mv, D(gap), rv, a5, D(ap), body, run, rng, D(pr), N["mv"], N["vw"] / 1e4, rs, slot, (cc - D(pH)) / cc, (cc - D(pL)) / cc, st, S(st15)], -1).astype("float32")
    return list(out[0]), np.stack([np.stack(list(Z.values())) & valid for Z in out], 1), valid, X
