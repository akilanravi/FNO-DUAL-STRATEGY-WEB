"""Builds docs/cpr_mix.json: the 1-year paper-trade records for the mixed tabs.

  mix_s1 = Strategy 1 trades that the CPR swing bias approved
  mix_s2 = Strategy 2 trades that the CPR swing bias approved
  cpr_alone = CPR swing rules replayed on the cached 5-minute data (see cpr_swing_backtest.py), if available

"CPR approved" (same rule the swing scanner uses for direction): at the trade's entry price, price is beyond BOTH the
weekly CPR and the daily CPR in the trade's direction (CE: above both TCs, PE: below both BCs). Daily CPR = previous
completed day, weekly CPR = previous completed week. Every approved trade keeps the original option P&L that the S1/S2 paper
engine recorded, so S1 vs S1+CPR is a like-for-like comparison. Trades are filtered AFTER the fact: the engine's daily caps
(max 5 trades, 2 losses in a row) were applied to the unfiltered sequence.

Also writes today's CPR levels for every stock ("levels_today") so the page can filter the LIVE S1/S2 signals the same way.
Runs standalone (python cpr_mix_builder.py) or is called from cpr_swing_scanner.py after each scan.
"""
from __future__ import annotations
import bisect, collections, json, sys, time
from datetime import date as Date, datetime
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data" / "cache_5m"
MAPF = ROOT / "data" / "symbol_files.json"
DATAJ = ROOT / "docs" / "data.json"
OUTJ = ROOT / "docs" / "cpr_mix.json"
START_CAPITAL = 100000.0
_LV = {"sig": None, "lv": {}}          # in-process cache so the live loop does not re-read 221 parquet files every 5 minutes


def cpr_zone(h, l, c):
    p = (h + l + c) / 3.0; bc = (h + l) / 2.0; tc = 2.0 * p - bc
    return max(tc, bc), min(tc, bc)


def wkey(d: Date) -> int:
    y, w, _ = d.isocalendar(); return y * 100 + w


class Levels:
    """Daily + weekly CPR zones for any date, built from the 5m cache."""
    def __init__(self, df: pd.DataFrame):
        day = df["datetime"].dt.date
        g = df.groupby(day).agg(high=("high", "max"), low=("low", "min"), close=("close", "last")).sort_index()
        self.dates = list(g.index); self.H, self.L, self.C = g["high"].to_numpy(), g["low"].to_numpy(), g["close"].to_numpy()
        keys = [wkey(d) for d in self.dates]; wg = g.assign(k=keys).groupby("k").agg(high=("high", "max"), low=("low", "min"), close=("close", "last"))
        self.wk, self.wH, self.wL, self.wC = list(wg.index), wg["high"].to_numpy(), wg["low"].to_numpy(), wg["close"].to_numpy()
        self.last_date = self.dates[-1]

    def at(self, d: Date):
        i = bisect.bisect_left(self.dates, d) - 1                       # last completed day before d
        j = bisect.bisect_left(self.wk, wkey(d)) - 1                    # last completed week before d's week
        if i < 0 or j < 1:                                              # week 0 is the partial first week of the cache: unusable
            return None
        dtc, dbc = cpr_zone(self.H[i], self.L[i], self.C[i]); wtc, wbc = cpr_zone(self.wH[j], self.wL[j], self.wC[j])
        return dtc, dbc, wtc, wbc


def cpr_side(lv, px):
    if lv is None: return None
    dtc, dbc, wtc, wbc = lv
    return "CE" if (px > dtc and px > wtc) else ("PE" if (px < dbc and px < wbc) else "-")


def symbol_files(trades_by_symbol: dict) -> dict:
    """symbol -> cache file stem. Cached in data/symbol_files.json; new symbols are matched by entry price against the cache bars."""
    m = json.loads(MAPF.read_text()) if MAPF.exists() else {}
    need = [s for s in trades_by_symbol if s not in m or not (CACHE / f"{m[s]}_5m.parquet").exists()]
    if not need: return m
    frames = {}
    for f in sorted(CACHE.glob("*_5m.parquet")):
        df = pd.read_parquet(f, columns=["datetime", "open"]); df["k"] = df["datetime"].dt.strftime("%Y-%m-%d %H:%M"); frames[f.name[:-11]] = df.set_index("k")["open"]
    for sym in need:
        ts = trades_by_symbol[sym]; ts = ts[::max(1, len(ts) // 10)][:10]; best = []
        for fid, s in frames.items():
            errs = [abs(s[k] / t["Spot_Entry"] - 1) for t in ts for k in [f'{t["Date"]} {t["Entry_Time"]}'] if k in s.index]
            if len(errs) >= max(1, len(ts) // 2): best.append((float(np.median(errs)), fid))
        best.sort()
        if best and best[0][0] < 0.0006 and (len(best) == 1 or best[1][0] > 2 * best[0][0] + 1e-6): m[sym] = best[0][1]
        else: print("[mix] no unique cache file for", sym)
    MAPF.write_text(json.dumps(m, indent=0, sort_keys=True)); return m


def levels_for_all(smap: dict) -> dict:
    sig = tuple(sorted((CACHE / f"{v}_5m.parquet").stat().st_mtime_ns for v in smap.values()))
    if _LV["sig"] == sig: return _LV["lv"]
    lv = {}
    for sym, fid in smap.items():
        p = CACHE / f"{fid}_5m.parquet"
        if p.exists(): lv[sym] = Levels(pd.read_parquet(p, columns=["datetime", "high", "low", "close"]))
    _LV["sig"], _LV["lv"] = sig, lv; return lv


def paper_from(trades: list, today: str) -> dict:
    """Same shape as strategyN.paper in docs/data.json (what the page's KPIs, calendar and trades table read)."""
    ts = sorted(trades, key=lambda t: (t["Date"], t["Entry_Time"], t["Trade_ID"]))
    byday = collections.OrderedDict()
    for t in ts: byday.setdefault(t["Date"], []).append(t)
    cal, eq = {}, START_CAPITAL
    for d, rows in byday.items():
        net = sum(r["Net_PnL_Rs"] for r in rows); w = sum(r["Net_PnL_Rs"] > 0 for r in rows)
        cal[d] = {"date": d, "trades": len(rows), "wins": int(w), "losses": len(rows) - int(w), "day_start_capital": round(eq, 2), "day_end_capital": round(eq + net, 2),
                  "net_pnl": round(net, 2), "gross_pnl": round(sum(r["Gross_PnL_Rs"] for r in rows), 2), "charges": round(sum(r["Total_Cost_Rs"] for r in rows), 2),
                  "items": sorted(rows, key=lambda r: (r["Entry_Time"], r["Trade_ID"]), reverse=True)}
        eq += net
    n = len(ts); wins = sum(t["Net_PnL_Rs"] > 0 for t in ts); last = ts[-1]["Date"] if ts else today
    today_rows = byday.get(today, [])
    day_start = cal[today]["day_start_capital"] if today in cal else round(eq, 2)
    return {"total_trades": n, "wins": int(wins), "losses": n - int(wins), "win_rate": round(wins / n * 100, 1) if n else 0.0,
            "gross_pnl": round(sum(t["Gross_PnL_Rs"] for t in ts), 2), "total_charges": round(sum(t["Total_Cost_Rs"] for t in ts), 2), "net_pnl": round(sum(t["Net_PnL_Rs"] for t in ts), 2),
            "risk_status": {"capital_cap": round(eq, 2), "day_start_capital": day_start, "day_end_capital": round(eq, 2), "available_capital": round(eq, 2), "trades_today": len(today_rows),
                            "max_trades": 5, "consecutive_losses": 0, "day_closed": False, "close_reason": "", "day_caps_by_date": {}},
            "daily_calendar": cal, "recent_trades": sorted(ts, key=lambda t: (t["Date"], t["Entry_Time"], t["Trade_ID"]), reverse=True)[:300]}


def stats(rows):
    n = len(rows)
    if not n: return {"trades": 0, "win_rate": 0, "net": 0, "per_trade": 0, "max_dd": 0}
    ordered = sorted(rows, key=lambda t: (t["Date"], t["Entry_Time"])); cum = np.cumsum([t["Net_PnL_Rs"] for t in ordered]); net = float(cum[-1])
    return {"trades": n, "win_rate": round(sum(t["Net_PnL_Rs"] > 0 for t in rows) / n * 100, 1), "net": round(net), "per_trade": round(net / n), "max_dd": round(float((np.maximum.accumulate(cum) - cum).max()))}


def write_csv(path: Path, rows: list):
    cols = ["Trade_ID", "Strategy", "Date", "Symbol", "Tier", "Setup", "Side", "Entry_Time", "Exit_Time", "Spot_Entry", "Spot_Exit", "Spot_PnL_%", "Exit_Reason", "Strike_ATM", "Opt_Entry", "Opt_Exit", "Qty",
            "Capital_Used", "Gross_PnL_Rs", "Total_Cost_Rs", "Net_PnL_Rs", "Net_ROI_%"]
    pd.DataFrame(rows).reindex(columns=cols).to_csv(path, index=False)


def build(verbose=True) -> dict:
    t0 = time.time(); data = json.loads(DATAJ.read_text()); today = data.get("date") or datetime.now().strftime("%Y-%m-%d")
    src = {"mix_s1": ("strategy1", "S1 + CPR"), "mix_s2": ("strategy2", "S2 + CPR")}
    by = collections.defaultdict(list)
    for k, _ in src.values():
        for t in data[k]["all_entries_1y"]: by[t["Symbol"]].append(t)
    smap = symbol_files(by); lvs = levels_for_all(smap)
    out = {"generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "session_date": today, "rule": "weekly CPR and daily CPR both agree with the trade side at entry price"}
    for key, (sk, label) in src.items():
        node = data[sk]; kept, skipped, unavail = [], [], []
        for t in node["all_entries_1y"]:
            lv = lvs[t["Symbol"]].at(Date.fromisoformat(t["Date"])) if t["Symbol"] in lvs else None
            s = cpr_side(lv, t["Spot_Entry"])
            (unavail if s is None else kept if s == t["Side"] else skipped).append(t)
        csv_name = f"{key}_cpr_trades.csv"; write_csv(ROOT / "docs" / csv_name, kept)
        out[key] = {"name": f"{label} - {node['name'].split(' (')[0].split(' — ')[-1]} trades that the weekly + daily CPR bias approved (paper, 1 year)", "paper": paper_from(kept, today), "csv_url": csv_name,
                    "compare": {"source_name": sk, "all": stats(node["all_entries_1y"]), "aligned": stats(kept), "skipped": stats(skipped), "unavailable": len(unavail)}}
    lt = {}                                  # today's CPR zones for every stock -> the page filters the LIVE S1/S2 signals with these
    sd = Date.fromisoformat(today)
    for sym, L in lvs.items():
        v = L.at(sd)
        if v: lt[sym] = [round(x, 2) for x in v]
    out["levels_today"] = {"date": today, "cache_last_day": max((L.last_date for L in lvs.values()), default=None).isoformat() if lvs else None, "levels": lt}
    try:
        import cpr_swing_backtest as bt
        r = bt.get_or_build(verbose=verbose)
        if r: out["cpr_alone"] = r
    except ImportError: pass
    except Exception as e: print("[mix] CPR-alone backtest failed:", repr(e))
    OUTJ.write_text(json.dumps(out, default=str, separators=(",", ":")))
    if verbose: print(f"[mix] wrote {OUTJ.name} in {time.time() - t0:.1f}s | " + " | ".join(f"{k}: {out[k]['paper']['total_trades']} trades net {out[k]['paper']['net_pnl']:,.0f}" for k in src))
    return out


if __name__ == "__main__":
    build()
