"""2 / 3 / 4 / 5-year backtests for the range buttons on docs/index.html  ->  docs/bt/<key>_<N>y.json + docs/bt/index.json

Same engine, rules, charges and capital logic as the 1-year view (scanner_engine_time_filtered.py): every range starts with Rs 1,00,000, each day's
profit or loss carries into the next day's capital, max 5 trades a day of about Rs 20,000 each (about Rs 1 lakh used per day), day closed after 2 losses in a row.
The "max 5 trades per stock" limit is per YEAR (years are counted back from the last candle), so it does not use up the whole allowance in the first year.

Limits: today's F&O list is used for all years (stocks that left F&O are missing), today's lot sizes, option prices are MODELLED (Black-Scholes), no bid/ask spread.
Run: python backtest_multi_year.py [--cache DIR] [--no-fetch]      (needs DHAN_CLIENT_ID / DHAN_ACCESS_TOKEN unless --no-fetch)"""
from __future__ import annotations
import argparse, json, multiprocessing as mp, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path
import numpy as np, pandas as pd, requests
import scanner_engine_time_filtered as e
import cpr_mix_builder as mb, cpr_swing_backtest as cb
from breakout_scanner import GOOD_ATR, GOOD_SECT

YEARS, OUT = (2, 3, 4, 5), Path("docs/bt")
COLS = ["Date", "Symbol", "Setup", "Side", "Entry_Time", "Exit_Time", "Spot_Entry", "Spot_Exit", "Exit_Reason", "Strike_ATM", "Qty", "Net_PnL_Rs", "Net_ROI_%"]
_LK, _NEXT, AUTH = threading.Lock(), [0.0], threading.Event()


def back(d, n):
    try: return d.replace(year=d.year - n)
    except ValueError: return d.replace(year=d.year - n, day=28)


# ---------------- data ----------------
def request(body):
    """candles for one window, or None when Dhan did not answer properly (counted as a gap, never silently dropped)."""
    for a in range(7):
        if AUTH.is_set(): return None
        with _LK:
            w = _NEXT[0] - time.monotonic(); _NEXT[0] = max(time.monotonic(), _NEXT[0]) + 0.27
        if w > 0: time.sleep(w)
        try: r = requests.post(f"{e.DHAN_BASE_URL}/charts/intraday", headers=e.dhan_headers(), json=body, timeout=40)
        except requests.RequestException: time.sleep(2 * (a + 1)); continue
        if r.status_code in (401, 403): AUTH.set(); print(f"[FATAL] Dhan HTTP {r.status_code}: token expired or no data permission"); return None
        if r.status_code == 429 or r.status_code >= 500: time.sleep(2 * (a + 1)); continue
        if r.status_code == 200: return e._parse_intraday_response(r.json())
        return pd.DataFrame()                                            # 400 = no data for this window (stock not listed yet)
    return None


def fetch(sym, info, folder, days):
    f = folder / f"{info['exchangeSegment']}_{info['securityId']}_5m.parquet"; now = datetime.now(e.IST); start = (now - timedelta(days=days)).date(); old = None; gaps = []
    if f.exists():
        old = pd.read_parquet(f); start = max(start, old["datetime"].max().date() - timedelta(days=3))
    end, parts, cur = now.date() + timedelta(days=1), [] if old is None else [old], start
    while cur < end and not AUTH.is_set():
        nx = min(cur + timedelta(days=85), end)
        df = request({"securityId": str(info["securityId"]), "exchangeSegment": info["exchangeSegment"], "instrument": info["instrument"], "interval": "5", "oi": False, "fromDate": str(cur), "toDate": str(nx)})
        if df is None: gaps.append(f"{cur}..{nx}")
        elif len(df): parts.append(df)
        cur = nx
    if gaps: return sym, 0, gaps                                         # keep the old file: next run retries this stock from scratch / from its last good candle
    if not parts: return sym, 0, []
    d = pd.concat(parts, ignore_index=True).drop_duplicates("datetime", keep="last").sort_values("datetime").reset_index(drop=True); d = real_days(d); d.to_parquet(f, index=False)
    return sym, len(d), []


# ---------------- signals (once per stock over the full history) ----------------
BUDGET = {"2025-02-01", "2026-02-01"}                                    # the only real full weekend sessions; all other Saturday / Sunday candles are exchange mock tests
def real_days(d):                                                        # also: Dhan sends a few negative volumes (4-byte overflow, e.g. IDEA) -> 0
    d = d.assign(volume=d["volume"].clip(lower=0)); t = d["datetime"]; return d[(t.dt.dayofweek < 5) | t.dt.strftime("%Y-%m-%d").isin(BUDGET)].reset_index(drop=True)


G = {}
def signals(sym):
    info = G["inst"][sym]; f = G["cache"] / f"{info['exchangeSegment']}_{info['securityId']}_5m.parquet"
    if not f.exists(): return sym, {1: [], 2: [], 3: []}, None
    d = pd.read_parquet(f)
    if len(d) < 35: return sym, {1: [], 2: [], 3: []}, None
    first = str(d["datetime"].min().date()); p = e.prepare_symbol_df(d)
    if sym != "NIFTY": p = pd.merge_asof(p, G["nifty"], on="datetime", direction="backward")
    else: p["nifty_bull"] = p["nifty_bear"] = True
    return sym, {s: e.extract_events_for_strategy(sym, p, int(info.get("lotSize", 1)), s)[0] for s in (1, 2, 3)}, first


def cpr_signals(sym): return cb.symbol_entries(sym, G["smap"][sym], G["mkt"])


def good_days(smap, cache):
    """{(symbol, date): "CE"|"PE"} where the good-stock rule (breakout_scanner.good) holds, using only candles completed before that date."""
    up, atr = {}, {}
    for s in cb.SECTOR_OF:
        if s not in smap: continue
        g = cb.daily_frame(pd.read_parquet(cache / f"{smap[s]}_5m.parquet")); c = g["close"]; e21 = c.ewm(span=21, adjust=False).mean()
        tr = pd.concat([g.high - g.low, (g.high - c.shift()).abs(), (g.low - c.shift()).abs()], axis=1).max(axis=1)
        up[s] = (c > e21).astype(float).shift(1); atr[s] = (tr.ewm(alpha=1 / 14, adjust=False).mean() / c * 100).shift(1)
    out = {}
    for sec in set(cb.SECTOR_OF.values()):
        m = [s for s in up if cb.SECTOR_OF[s] == sec]
        if len(m) < 3: continue
        br = pd.concat([up[s] for s in m], axis=1).mean(axis=1) * 100
        for s in m:
            b = br.reindex(atr[s].index); ok = atr[s] < GOOD_ATR
            for d in atr[s].index[ok & (b >= GOOD_SECT)]: out[(s, str(d))] = "CE"
            for d in atr[s].index[ok & (b <= 100 - GOOD_SECT)]: out[(s, str(d))] = "PE"
    return out


# ---------------- output ----------------
def yearly(rows, end, n):
    """one line per year, newest first: is the result steady, or does it come from one good year?"""
    out = []
    for k in range(n):
        hi, lo = back(end, k), back(end, k + 1); x = [r for r in rows if str(lo) < r["Date"] <= str(hi)]
        if not x: continue
        out.append({"from": str(lo + timedelta(days=1)), "to": str(hi), **mb.stats(x), "sl_rate": round(100 * sum(r["Exit_Reason"] == "STOP LOSS" for r in x) / len(x), 1)})
    return out


def write(key, n, rows, paper, end):
    rows = sorted(rows, key=lambda r: (r["Date"], r["Entry_Time"], r["Symbol"]), reverse=True); cal = {}
    for d, c in paper["daily_calendar"].items(): cal[d] = [c["trades"], c["wins"], c["net_pnl"], c["day_start_capital"], c["day_end_capital"]]
    st = mb.stats(rows)
    doc = {"key": key, "years": n, "from": str(back(end, n) + timedelta(days=1)), "to": str(end), "first_trade": rows[-1]["Date"] if rows else None, "stats": st,
           "gross": paper["gross_pnl"], "charges": paper["total_charges"], "net": paper["net_pnl"], "wins": paper["wins"], "losses": paper["losses"], "by_year": yearly(rows, end, n), "cal": cal,
           "cols": COLS, "rows": [[r[c] for c in COLS] for r in rows]}
    (OUT / f"{key.replace(':', '_')}_{n}y.json").write_text(json.dumps(doc, separators=(",", ":"), default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    return {k: doc[k] for k in ("stats", "from", "to", "first_trade", "by_year")}


def main():
    a = argparse.ArgumentParser(); a.add_argument("--cache", default="cache_5y"); a.add_argument("--no-fetch", action="store_true"); a.add_argument("--page", action="store_true", help="also rebuild the 1-year S1 / S2 view in docs/data.json"); a.add_argument("--inst"); a.add_argument("--years", default=",".join(map(str, YEARS))); a = a.parse_args()
    t0 = time.time(); cache = Path(a.cache); cache.mkdir(exist_ok=True); years = [int(x) for x in a.years.split(",")]; gaps = {}
    inst = json.loads(Path(a.inst).read_text()) if a.inst else e.load_dhan_instrument_map(e.WATCHLIST)
    if not a.no_fetch:
        with ThreadPoolExecutor(4) as ex:
            for i, (s, n, g) in enumerate(ex.map(lambda kv: fetch(kv[0], kv[1], cache, 365 * max(years) + 60), inst.items()), 1):
                if g: gaps[s] = g
                if i % 20 == 0: print(f"[DATA] {i}/{len(inst)} stocks, {len(gaps)} with gaps, {time.time() - t0:.0f}s", flush=True)
        if AUTH.is_set(): raise SystemExit("Dhan rejected the token: renew DHAN_ACCESS_TOKEN in GitHub secrets. Nothing was published.")
        if len(gaps) > 0.05 * len(inst): raise SystemExit(f"{len(gaps)} stocks have missing candles: run again (finished stocks are cached). Nothing was published.")
    nf = e.prepare_symbol_df(pd.read_parquet(cache / "IDX_I_13_5m.parquet")); end = nf["datetime"].max().date()
    nf["nifty_bull"] = (nf["st_dir"].shift(1) == -1) & (nf["close"].shift(1) > nf["ema20"].shift(1)); nf["nifty_bear"] = (nf["st_dir"].shift(1) == 1) & (nf["close"].shift(1) < nf["ema20"].shift(1))
    G.update(inst=inst, cache=cache, nifty=nf[["datetime", "nifty_bull", "nifty_bear"]].sort_values("datetime").reset_index(drop=True))
    raw, first = {1: [], 2: [], 3: []}, {}
    with mp.Pool() as pool:
        for s, r, f in pool.imap_unordered(signals, list(inst), chunksize=4):
            if f: first[s] = f
            for k in r: raw[k] += r[k]
    print(f"[SIGNALS] {len(first)} stocks, " + ", ".join(f"S{k}={len(v)}" for k, v in raw.items()) + f", {time.time() - t0:.0f}s", flush=True)
    if a.page:
        import sys; sys.path.insert(0, "research"); import gap_filter; gap_filter.apply_page(raw, end)
    # CPR swing alone + CPR levels for the S1/S2 + CPR tabs, on the long history
    mb.CACHE = cb.CACHE = cache; smap = {s: f"{i['exchangeSegment']}_{i['securityId']}" for s, i in inst.items() if s in first}
    levels = {s: mb.Levels(pd.read_parquet(cache / f"{f}_5m.parquet", columns=["datetime", "high", "low", "close"])) for s, f in smap.items()}
    cb.SECT = cb.sector_bias(smap); G.update(smap=smap, mkt=cb.market_bias(smap))
    with mp.Pool() as pool: swing = [t for x in pool.imap_unordered(cpr_signals, [s for s in sorted(cb.SECTOR_OF) if s in smap], chunksize=4) for t in x]
    print(f"[CPR] {len(swing)} signals, {time.time() - t0:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True); index = {"generated_ist": datetime.now(e.IST).strftime("%Y-%m-%d %H:%M"), "data_to": str(end), "stocks": len(first), "stocks_full_history": 0, "years": years, "gaps": sorted(gaps), "results": {}}; gd = good_days(smap, cache)
    index["stocks_full_history"] = sum(f <= str(back(end, max(years)) + timedelta(days=15)) for f in first.values())
    yr = lambda d: next(k for k in range(99) if d > str(back(end, k + 1)))                                   # 0 = latest year
    sets = {"strategy1": [1], "strategy2": [2], "strategy3": [3], **{f"combo:{k}": v for k, v in e.STRATEGY_COMBOS.items() if len(v) > 1}}
    import option_gap; tight = option_gap.load().allowed(str(end + timedelta(days=1)))      # S1 / S2: today's small-gap stocks (past quotes do not exist)
    for n in sorted({1, *years}):
        lo = str(back(end, n)); ev = [x for x in raw[2] if lo < x["Date"] <= str(end) and gd.get((x["Symbol"], x["Date"])) == x["Side"]]
        tr, _, risk = e.apply_strategy_daily_risk(ev, {}, "S2_Good", str(end), year_of=yr); index["results"][f"s2_good|{n}"] = write("s2_good", n, tr, e.build_strategy_summary(pd.DataFrame(tr), risk), end)
        if n not in years: continue                                      # the other tabs use data.json for the last year
        for key, ids in sets.items():
            ev = [x if len(ids) == 1 else {**x, "Setup": f"S{s}:{x['Setup']}"} for s in ids for x in raw[s] if lo < x["Date"] <= str(end) and (s == 3 or not e.USE_SMALL_GAP or x["Symbol"] in tight)]
            label = f"Strategy_{ids[0]}" if len(ids) == 1 else key[6:]
            tr, _, risk = e.apply_strategy_daily_risk(ev, {}, label, str(end), year_of=yr); df = pd.DataFrame(tr); paper = e.build_strategy_summary(df, risk)
            index["results"][f"{key}|{n}"] = write(key, n, tr, paper, end)
            if key in ("strategy1", "strategy2"):
                kept = [t for t in tr if t["Symbol"] in levels and mb.cpr_side(levels[t["Symbol"]].at(date.fromisoformat(t["Date"])), t["Spot_Entry"]) == t["Side"]]
                k2 = "mix_s" + key[-1]; index["results"][f"{k2}|{n}"] = write(k2, n, kept, mb.paper_from(kept, str(end)), end)
        rows = cb.portfolio([t for t in swing if str(t["et"].date()) > lo])
        for r in rows: r["_k"] = r["_exit_date"]
        paper = cb.paper_from_exit(rows, str(end)); index["results"][f"cpr_alone|{n}"] = write("cpr_alone", n, [{k: v for k, v in r.items() if k[0] != "_"} for r in rows], paper, end)
    (OUT / "index.json").write_text(json.dumps(index, separators=(",", ":")))
    for k, v in index["results"].items(): print(f"{k:22s} {v['stats']}")
    print(f"[DONE] {time.time() - t0:.0f}s, gaps: {index['gaps']}")


if __name__ == "__main__": main()
