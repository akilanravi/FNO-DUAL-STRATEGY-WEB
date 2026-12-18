"""CPR Swing alone: paper replay over the cached 5-minute data (data/cache_5m), same trade-record format as the S1/S2 tabs.

Rules replayed (from cpr_swing_scanner.py / the PDF):
  * weekly + daily CPR beyond-level breakout -> retest -> confirmation candle, or EMA9 pullback continuation (5m, same session)
  * 10-point 5m checklist (weekly/daily CPR, daily EMA21/50 + Supertrend trend, EMA9/21, VWAP, RSI, ADX, 5m Supertrend); Grade A = all, Grade B = RSI>50 or ADX>18 relaxed (half risk)
  * candle must close at/after 09:45, no entries after 15:10, signal valid 3 bars, no chasing (> 1R), stop < 3%, >= 1R of room to the next weekly/monthly level
  * market filter: no CE when 2+ of NIFTY/BANKNIFTY/FINNIFTY are bearish on the previous close (no PE when 2+ bullish)
  * stop = retest swing -/+ 0.05%, T1 = 2R (half), T2 = 3R (half), exit on weekly-CPR failure, max 3 sessions, max 2 open positions
NOT replayed (no history exists for them): 1-hour structure score, sector strength, relative strength, volume, option-chain liquidity, the 70-point
score gate, event dates. Option premium P&L is not modelled: this is UNDERLYING (spot) P&L, risk 0.5% of equity per trade (0.25% for grade B),
cost 0.05% per side (commission + slippage). Needs 60 daily candles of warm-up, so it starts ~3 months after the cache starts.
"""
from __future__ import annotations
import bisect, hashlib, json, time
from datetime import date as Date
from pathlib import Path
import numpy as np
import pandas as pd

import cpr_mix_builder as mb
from cpr_swing_scanner import SECTOR_OF, ema, rsi, adx, supertrend, wilder, true_range

ROOT = mb.ROOT; CACHE = mb.CACHE
CODE_VERSION = "bt-4-sector-side"
OUT = ROOT / "data" / "cpr_alone_1y.json"
INTRADAY_EXIT_MIN, ENTRY_LAST_MIN, T1R, T2R = None, 15 * 60 + 5, 2, 3   # research knobs; None = normal 1-3 day swing
CAP0, RISK_A, RISK_B, COST_SIDE, MAX_POS, MAX_DAYS, TOL = 100000.0, 0.005, 0.0025, 0.0005, 2, 3, 0.0015
INDEX_FILES = {"NIFTY": "IDX_I_13", "BANKNIFTY": "IDX_I_25", "FINNIFTY": "IDX_I_27"}


def levels_list(h, l, c):
    p = (h + l + c) / 3; bc = (h + l) / 2; tc = 2 * p - bc
    return [max(tc, bc), min(tc, bc), 2 * p - l, 2 * p - h, h, l]          # tc, bc, r1, s1, high, low


def daily_frame(df):
    day = df["datetime"].dt.date
    g = df.groupby(day).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), volume=("volume", "sum")).sort_index()
    return g


def market_bias(smap):
    """per-date market bias from the 3 indices, using the PREVIOUS completed daily candle (what the scanner sees before the open)."""
    per = {}
    for name, stem in INDEX_FILES.items():
        p = CACHE / f"{stem}_5m.parquet"
        if not p.exists(): continue
        g = daily_frame(pd.read_parquet(p)); c = g["close"]
        e21, e50, r, a, st = ema(c, 21), ema(c, 50), rsi(c), adx(g.reset_index(drop=True)), supertrend(g.reset_index(drop=True))
        a = pd.Series(a.to_numpy(), index=g.index); st = pd.Series(st.to_numpy(), index=g.index)
        dates = list(g.index)
        for i in range(61, len(dates)):                       # decision for dates[i] uses candle i-1
            j = i - 1; px = c.iloc[j]; tc, bc = mb.cpr_zone(g["high"].iloc[j], g["low"].iloc[j], g["close"].iloc[j])
            side = lambda up, dn: 1 if up else (-1 if dn else 0); tr = side(px > e21.iloc[j], px < e21.iloc[j])
            chk = [side(px > tc, px < bc), tr, side(px > e50.iloc[j], px < e50.iloc[j]), side(r.iloc[j] > 55, r.iloc[j] < 45),
                   tr if (a.iloc[j] > 20 and a.iloc[j] > a.iloc[j - 1]) else 0, int(st.iloc[j])]
            bull, bear = sum(x == 1 for x in chk), sum(x == -1 for x in chk)
            per.setdefault(dates[i], []).append(1 if bull >= 4 and bull > bear else (-1 if bear >= 4 and bear > bull else 0))
    return {d: ("BULLISH" if v.count(1) >= 2 else "BEARISH" if v.count(-1) >= 2 else "NEUTRAL") for d, v in per.items()}


MKT_MODE, SECT_MODE, SECT = "off", "block", {}     # MKT_MODE: index|off ; SECT_MODE: off|strict (sector bias must equal the trade side)|block (only block the opposite side)


def sector_bias(smap):
    """per-date sector bias from the sector's own F&O stocks (same rule as the live scanner): CE if >=60% of stocks are above their daily EMA21 and the sector's 5-day return beats NIFTY,
    PE if <=40% are above and it lags NIFTY, else NEUTRAL. The decision for date D uses the previous completed daily candle."""
    from cpr_swing_scanner import SECTORS
    px, r5 = {}, {}
    def frame(stem):
        g = daily_frame(pd.read_parquet(CACHE / f"{stem}_5m.parquet")); c = g["close"]; return c, ema(c, 21), c / c.shift(5) - 1
    nc = None
    p = CACHE / f"{INDEX_FILES['NIFTY']}_5m.parquet"
    if p.exists(): _, _, nr = frame(INDEX_FILES["NIFTY"]); nr5 = nr
    else: nr5 = None
    up, rr = {}, {}
    for sym, sec in SECTOR_OF.items():
        stem = smap.get(sym)
        if not stem or not (CACHE / f"{stem}_5m.parquet").exists(): continue
        c, e21, r5_ = frame(stem)
        up.setdefault(sec, {})[sym] = (c > e21).astype(float); rr.setdefault(sec, {})[sym] = r5_
    out = {}
    for sec in up:
        if len(up[sec]) < 3: continue
        U = pd.DataFrame(up[sec]).mean(axis=1); R = pd.DataFrame(rr[sec]).mean(axis=1)
        if nr5 is not None: R = R - nr5.reindex(R.index)
        idx = list(U.index)
        for i in range(1, len(idx)):
            u, rel = U.iloc[i - 1], R.iloc[i - 1]
            if u != u or rel != rel: continue
            out.setdefault(idx[i], {})[sec] = "CE" if (u >= .6 and rel > 0) else ("PE" if (u <= .4 and rel < 0) else "NEUTRAL")
    return out


def symbol_entries(sym, stem, mkt):
    """Walk one stock's year of 5m bars; return independent trades (entry + simulated exit) before portfolio limits."""
    df = pd.read_parquet(CACHE / f"{stem}_5m.parquet"); df = df.sort_values("datetime").reset_index(drop=True)
    L = mb.Levels(df); dg = daily_frame(df); dates = list(dg.index); dpos = {d: i for i, d in enumerate(dates)}
    dc = dg["close"]; e21d, e50d = ema(dc, 21).to_numpy(), ema(dc, 50).to_numpy(); stdd = supertrend(dg.reset_index(drop=True)).to_numpy()
    # monthly zones keyed by month being traded
    mk = [(d.year, d.month) for d in dates]; mg = dg.assign(k=mk).groupby("k").agg(high=("high", "max"), low=("low", "min"), close=("close", "last")); mkeys = list(mg.index)
    mlev = {mkeys[i + 1]: levels_list(mg["high"].iloc[i], mg["low"].iloc[i], mg["close"].iloc[i]) for i in range(1, len(mkeys) - 1)}   # month 0 is partial -> unusable
    wk = {}
    o, h, l, c, v = (df[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")); n = len(df)
    ts = df["datetime"]; dd = ts.dt.date.to_numpy(); mins = (ts.dt.hour * 60 + ts.dt.minute).to_numpy()
    e9, e21 = ema(df["close"], 9).to_numpy(), ema(df["close"], 21).to_numpy(); r5 = rsi(df["close"]).to_numpy(); a5 = adx(df).to_numpy(); s5 = supertrend(df).to_numpy(); atr5 = wilder(true_range(df), 14).to_numpy()
    tp = (df["high"] + df["low"] + df["close"]) / 3; vw = ((tp * df["volume"]).groupby(dd).cumsum() / df["volume"].groupby(dd).cumsum().replace(0, np.nan)).to_numpy()
    bounds = {}
    for j in range(n):
        d = dd[j]; b = bounds.get(d)
        bounds[d] = [j, j + 1] if b is None else [b[0], j + 1]
    day_last = np.zeros(n, bool)
    for d, (s, e) in bounds.items(): day_last[e - 1] = True
    out = []
    order = sorted(bounds)
    for di, D in enumerate(order):
        i = dpos.get(D)
        if i is None or i < 61: continue
        lv = L.at(D)
        if lv is None: continue
        dtc, dbc, wtc, wbc = lv; m_ = mlev.get((D.year, D.month))
        if m_ is None: continue
        j0 = L.wk and bisect.bisect_left(L.wk, mb.wkey(D)) - 1; wlev = levels_list(L.wH[j0], L.wL[j0], L.wC[j0])
        pc, ce21, ce50, cst = dc.iloc[i - 1], e21d[i - 1], e50d[i - 1], stdd[i - 1]
        trend = {"CE": pc > ce21 > ce50 and cst > 0, "PE": pc < ce21 < ce50 and cst < 0}
        mb_ = mkt.get(D)
        if mb_ is None: continue
        s, e = bounds[D]; state = {"CE": {}, "PE": {}}; sigs = []
        for j in range(s + 1, e):
            for dr in ("CE", "PE"):
                ce = dr == "CE"; sg = 1 if ce else -1
                for nm, lvl in (("Daily", dtc if ce else dbc), ("Weekly", wtc if ce else wbc)):
                    st = state[dr].get(nm); cross = (c[j - 1] <= lvl < c[j]) if ce else (c[j - 1] >= lvl > c[j])
                    if st and st["s"] == "AW" and j > st["b"]:
                        touch = (l[j] <= lvl * (1 + TOL) and c[j] >= lvl) if ce else (h[j] >= lvl * (1 - TOL) and c[j] <= lvl)
                        failed = (c[j] < lvl * (1 - TOL)) if ce else (c[j] > lvl * (1 + TOL))
                        if touch: st["s"], st["r"] = "RT", j
                        elif failed: st["s"] = "FAIL"
                    elif st and st["s"] == "RT" and j > st["r"]:
                        if (c[j] > o[j] and c[j] > h[st["r"]]) if ce else (c[j] < o[j] and c[j] < l[st["r"]]):
                            sigs.append({"dr": dr, "k": j, "r": st["r"], "lvl": lvl, "name": f"{nm} {'TC' if ce else 'BC'}", "type": "retest"}); st["s"] = "DONE"
                        elif (c[j] < lvl) if ce else (c[j] > lvl): st["s"], st["r"] = "AW", None
                    if cross: state[dr][nm] = {"s": "AW", "b": j, "r": None}
                if j >= 1 and ((l[j - 1] <= e9[j - 1]) if ce else (h[j - 1] >= e9[j - 1])) and ((c[j] > o[j] and c[j] > h[j - 1] and c[j] > e9[j]) if ce else (c[j] < o[j] and c[j] < l[j - 1] and c[j] < e9[j])):
                    sigs.append({"dr": dr, "k": j, "r": j - 1, "lvl": None, "name": "EMA9 pullback", "type": "continuation"})
            # evaluate live signals (valid 3 bars after the confirmation candle)
            for sg_ in sigs:
                if sg_.get("done") or j < sg_["k"] or j > sg_["k"] + 3: continue
                dr, k = sg_["dr"], sg_["k"]; ce = dr == "CE"; s_ = 1 if ce else -1
                if sg_["lvl"] is not None and j > k and ((c[j] < sg_["lvl"]) if ce else (c[j] > sg_["lvl"])): sg_["done"] = True; continue
                if mins[k] < 9 * 60 + 40 or mins[j] > ENTRY_LAST_MIN: continue
                if MKT_MODE == "index" and ((mb_ == "BEARISH" and ce) or (mb_ == "BULLISH" and not ce)): continue
                if SECT_MODE != "off":
                    sb_ = SECT.get(D, {}).get(SECTOR_OF.get(sym))
                    if sb_ is None or (SECT_MODE == "strict" and sb_ != dr) or (SECT_MODE == "block" and sb_ == ("PE" if ce else "CE")): continue
                px = c[j]
                if not (trend[dr]): continue
                core = [(px > wtc) if ce else (px < wbc), (px > dtc) if ce else (px < dbc), (px > e9[j] and px > e21[j]) if ce else (px < e9[j] and px < e21[j]), (e9[j] > e21[j]) if ce else (e9[j] < e21[j]),
                        (px > vw[j]) if ce else (px < vw[j]), (s5[j] > 0) if ce else (s5[j] < 0)]
                if not all(core): continue
                rs_a = (r5[j] > 55) if ce else (r5[j] < 45); ad_a = a5[j] > 20 and a5[j] > a5[j - 2]
                if rs_a and ad_a: grade = "A"
                elif (not rs_a and ((r5[j] > 50) if ce else (r5[j] < 50)) and ad_a) or (rs_a and not ad_a and a5[j] > 18): grade = "B"
                else: continue
                # strict entry = OPEN of the next 5-minute candle (never the signal candle's close); stop = farther of the retest swing and the broken daily CPR level - 0.1 x ATR
                if j + 1 >= e or dd[j + 1] != D: continue
                ex = o[j + 1]
                sl = (min(l[sg_["r"]:k + 1]) - c[k] * 0.0005) if ce else (max(h[sg_["r"]:k + 1]) + c[k] * 0.0005)
                alt = (dtc if ce else dbc) - s_ * 0.1 * atr5[j]
                sl = min(sl, alt) if ce else max(sl, alt)
                risk = abs(ex - sl)
                if (ex - sl) * s_ <= 0 or risk / ex >= 0.03: continue
                if (ex - c[k]) * s_ > abs(c[k] - sl): sg_["done"] = True; continue          # already ran 1R: do not chase
                lvls = [x for x in (wlev + m_) if ((x > ex) if ce else (x < ex))]
                if lvls and abs(min(lvls, key=lambda x: abs(x - ex)) - ex) < risk: continue        # no room to the next weekly/monthly level
                sg_["done"] = True
                out.append(simulate(sym, dr, grade, sg_, j, ex, sl, risk, o, h, l, c, dd, mins, day_last, L, ts))
    return out


def simulate(sym, dr, grade, sg, j, entry, sl, risk, o, h, l, c, dd, mins, day_last, L, ts):
    ce = dr == "CE"; s = 1 if ce else -1; t1, t2 = entry + s * T1R * risk, entry + s * T2R * risk; n = len(c)
    fills = []; rem = 1.0; t1done = False; sessions = 1; cur = dd[j]; exit_j = None; reason = None
    for q in range(j + 1, n):
        if dd[q] != cur: sessions += 1; cur = dd[q]
        gap_sl = (o[q] <= sl) if ce else (o[q] >= sl)
        if gap_sl or ((l[q] <= sl) if ce else (h[q] >= sl)):
            fills.append((rem, o[q] if gap_sl else sl)); rem = 0; exit_j = q; reason = "STOP LOSS" if not t1done else "T1 + STOP"; break
        if not t1done and ((h[q] >= t1) if ce else (l[q] <= t1)): fills.append((0.5, t1)); rem -= 0.5; t1done = True
        if t1done and ((h[q] >= t2) if ce else (l[q] <= t2)): fills.append((rem, t2)); rem = 0; exit_j = q; reason = "T1 + T2"; break
        if INTRADAY_EXIT_MIN is not None and (mins[q] >= INTRADAY_EXIT_MIN or day_last[q]):
            fills.append((rem, c[q])); exit_j = q; reason = "INTRADAY EXIT" if not t1done else "T1 + INTRADAY EXIT"; rem = 0; break
        lv = L.at(cur); wfail = lv is not None and ((c[q] < lv[2]) if ce else (c[q] > lv[3]))
        if wfail: fills.append((rem, c[q])); exit_j = q; reason = "WEEKLY CPR FAIL" if not t1done else "T1 + WEEKLY FAIL"; rem = 0; break
        if day_last[q] and sessions >= MAX_DAYS: fills.append((rem, c[q])); exit_j = q; reason = "MAX 3 DAYS" if not t1done else "T1 + MAX 3 DAYS"; rem = 0; break
    if exit_j is None: exit_j = n - 1; fills.append((rem, c[n - 1])); reason = "OPEN (marked at last bar)"
    avg_exit = sum(f * p for f, p in fills) / sum(f for f, _ in fills); per_share = sum(f * (p - entry) * s for f, p in fills)
    return {"sym": sym, "dr": dr, "grade": grade, "setup": sg["name"], "stype": sg["type"], "ei": j + 1, "xi": exit_j, "entry": float(entry), "avg_exit": float(avg_exit), "risk": float(risk), "sl": float(sl),
            "per_share": float(per_share), "reason": reason, "et": ts.iloc[j + 1], "xt": ts.iloc[exit_j]}


def portfolio(trades):
    trades = sorted(trades, key=lambda t: (t["et"], t["sym"])); eq = CAP0; open_ = []; rows = []; closed_pnl = []
    for t in trades:
        for p in [p for p in open_ if p["xt"] <= t["et"]]: eq += p["net"]; open_.remove(p)
        if len(open_) >= MAX_POS or any(p["sym"] == t["sym"] for p in open_): continue
        amt = eq * (RISK_A if t["grade"] == "A" else RISK_B); qty = int(min(amt // t["risk"], (eq * 0.5) // t["entry"]))
        if qty < 1: continue
        used = qty * t["entry"]; gross = qty * t["per_share"]; cost = used * COST_SIDE + qty * t["avg_exit"] * COST_SIDE; net = gross - cost
        t = {**t, "qty": qty, "used": used, "gross": gross, "cost": cost, "net": net}; open_.append(t)
        same = t["et"].date() == t["xt"].date()
        rows.append({"Trade_ID": f'CPR_Swing_{t["et"]:%Y-%m-%d}_{t["sym"]}_{t["et"]:%H%M}', "Strategy": "CPR_Swing", "Date": f'{t["et"]:%Y-%m-%d}', "Symbol": t["sym"], "Tier": "-",
                     "Setup": f'{t["setup"]} ({t["grade"]})', "Side": t["dr"], "Entry_Time": f'{t["et"]:%H:%M}', "Exit_Time": f'{t["xt"]:%H:%M}' if same else f'{t["xt"]:%m-%d %H:%M}',
                     "Spot_Entry": round(t["entry"], 2), "Spot_Exit": round(t["avg_exit"], 2), "Spot_PnL_%": round(t["per_share"] / t["entry"] * 100, 3), "Exit_Reason": t["reason"],
                     "Strike_ATM": "spot", "Opt_Entry": 0, "Opt_Exit": 0, "Qty": qty, "Capital_Used": round(used, 2), "Gross_PnL_Rs": round(gross, 2), "Total_Cost_Rs": round(cost, 2),
                     "Net_PnL_Rs": round(net, 2), "Net_ROI_%": round(net / used * 100, 2), "_exit_date": f'{t["xt"]:%Y-%m-%d}', "_exit_ts": f'{t["xt"]:%Y-%m-%d %H:%M}'})
    return rows


def build(verbose=True):
    t0 = time.time(); data = json.loads(mb.DATAJ.read_text()); by = {}
    for k in ("strategy1", "strategy2"):
        for t in data[k]["all_entries_1y"]: by.setdefault(t["Symbol"], []).append(t)
    smap = mb.symbol_files(by); mkt = market_bias(smap); global SECT; SECT = sector_bias(smap) if SECT_MODE != "off" else {}; allt = []; used = 0
    for sym in sorted(SECTOR_OF):
        stem = smap.get(sym)
        if not stem or not (CACHE / f"{stem}_5m.parquet").exists(): continue
        used += 1; allt += symbol_entries(sym, stem, mkt)
    rows = portfolio(allt); today = data.get("date")
    daily = {}                                  # every independent signal per day (before the 2-position limit), by confirmation-entry time
    BK = (("09:45-10:30", 585, 630), ("10:30-12:00", 630, 720), ("12:00-13:30", 720, 810), ("13:30-15:10", 810, 910))
    seen_d = set()                              # count each stock+side once per day (its first confirmed entry)
    for t in sorted(allt, key=lambda r: r["et"]):
        e = t["et"]; k_ = (f"{e:%Y-%m-%d}", t["sym"], t["dr"])
        if k_ in seen_d: continue
        seen_d.add(k_); m = e.hour * 60 + e.minute; x = daily.setdefault(f"{e:%Y-%m-%d}", {"n": 0, "ce": 0, "pe": 0, "a": 0, "b": 0, "bk": [0, 0, 0, 0], "times": []})
        x["n"] += 1; x["ce" if t["dr"] == "CE" else "pe"] += 1; x["a" if t["grade"] == "A" else "b"] += 1
        for i, (_, lo, hi) in enumerate(BK):
            if lo <= m < hi: x["bk"][i] += 1
        x["times"].append([f"{e:%H:%M}", t["sym"], t["dr"], t["grade"]])
    for x in daily.values(): x["times"].sort()
    for r in rows: r["_k"] = r["_exit_date"]
    paper = paper_from_exit(rows, today)
    clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    if verbose: print(f"[bt] {used} stocks, {len(allt)} independent signals -> {len(rows)} trades after the 2-position limit in {time.time() - t0:.0f}s | net Rs {paper['net_pnl']:,.0f}")
    first = min((r["Date"] for r in rows), default=None)
    return {"name": "CPR Swing (1-3 day) - rule replay on cached 5m data, spot P&L, Rs 1,00,000 capital, 0.5% risk per trade", "paper": paper, "csv_url": "cpr_alone_trades.csv", "first_trade": first,
            "stats": mb.stats(clean), "daily_signals": daily, "buckets": [b[0] for b in BK], "notes": "No history for: 1-hour score, sector, option liquidity, score gate, events. Underlying P&L (no option premium model). Needs 60 daily candles warm-up."}, clean


def paper_from_exit(rows, today):
    """like mb.paper_from but a trade is booked on the day it CLOSES (swing trades span days)."""
    ts = sorted(rows, key=lambda t: (t["_exit_ts"], t["Trade_ID"])); byday = {}
    for t in ts: byday.setdefault(t["_k"], []).append(t)
    cal, eq = {}, CAP0
    for d, rs in byday.items():
        net = sum(r["Net_PnL_Rs"] for r in rs); w = sum(r["Net_PnL_Rs"] > 0 for r in rs)
        items = [{k: v for k, v in r.items() if not k.startswith("_")} for r in sorted(rs, key=lambda r: r["_exit_ts"], reverse=True)]
        cal[d] = {"date": d, "trades": len(rs), "wins": int(w), "losses": len(rs) - int(w), "day_start_capital": round(eq, 2), "day_end_capital": round(eq + net, 2), "net_pnl": round(net, 2),
                  "gross_pnl": round(sum(r["Gross_PnL_Rs"] for r in rs), 2), "charges": round(sum(r["Total_Cost_Rs"] for r in rs), 2), "items": items}
        eq += net
    n = len(ts); wins = sum(t["Net_PnL_Rs"] > 0 for t in ts)
    rec = [{k: v for k, v in t.items() if not k.startswith("_")} for t in sorted(ts, key=lambda t: t["_exit_ts"], reverse=True)[:300]]
    return {"total_trades": n, "wins": int(wins), "losses": n - int(wins), "win_rate": round(wins / n * 100, 1) if n else 0.0, "gross_pnl": round(sum(t["Gross_PnL_Rs"] for t in ts), 2),
            "total_charges": round(sum(t["Total_Cost_Rs"] for t in ts), 2), "net_pnl": round(sum(t["Net_PnL_Rs"] for t in ts), 2),
            "risk_status": {"capital_cap": round(eq, 2), "day_start_capital": round(eq, 2), "day_end_capital": round(eq, 2), "available_capital": round(eq, 2), "trades_today": 0, "max_trades": 99,
                            "consecutive_losses": 0, "day_closed": False, "close_reason": "", "day_caps_by_date": {}}, "daily_calendar": cal, "recent_trades": rec}


def get_or_build(verbose=True):
    sig = hashlib.md5((CODE_VERSION + str((CACHE / "NSE_EQ_2885_5m.parquet").stat().st_size if (CACHE / "NSE_EQ_2885_5m.parquet").exists() else 0)).encode()).hexdigest()[:10]   # content-based: a fresh checkout must not force a rebuild
    if OUT.exists():
        try:
            c = json.loads(OUT.read_text())
            if c.get("sig") == sig: return c["node"]
        except Exception: pass
    node, clean = build(verbose); mb.write_csv(ROOT / "docs" / "cpr_alone_trades.csv", clean)
    OUT.write_text(json.dumps({"sig": sig, "node": node}, default=str, separators=(",", ":"))); return node


if __name__ == "__main__":
    import sys
    n, clean = build(True)
    print(json.dumps({k: n[k] for k in ("first_trade", "stats")}))
