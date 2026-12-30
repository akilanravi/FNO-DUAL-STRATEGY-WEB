"""5 years of trades for the strategy board, from every strategy's own code on the cached 5-minute candles. Writes docs/board/<date>.json (stock side only; option_history.py adds the option prices).
  Strategy 2, the 7 setups, 70% Strong, candle patterns : research/eagle_eye.py (the code behind the past year)
  Top3, CPR Final : their live rule files        CPR range fade : cpr_atr_strategy.day_trades        Order Flow : flow_entry.day_entries
  CPR Swing, Strategy 3 : the trades of docs/bt (after their own position and capital limits)
Days that are already on the board keep their trades; only strategies that are missing on such a day are added.
python research/board_5y.py --cache cache_5y [--check]"""
import argparse, collections, json, multiprocessing as mp, sys, time
from datetime import datetime, timedelta
from pathlib import Path
sys.path.insert(0, "."); sys.path.insert(0, "research")
import numpy as np, pandas as pd
import scanner_engine_time_filtered as e, live_setups as ls, deep_dive as dd, eagle_eye as ee, candles as C
import strategy_board as B, top3_rules as R, top3_live as T3, cpr_final_rule as F, cpr_atr_strategy as CA, flow_entry as fe
G = dd.G; START = END = ""; TOP = ee.TOP


def eagle(sym):
    """the trade part of eagle_eye.one: S2, setups, STRONG, plus the entries of the 10 candle patterns"""
    f = dd.path(sym); out = []
    if sym in dd.ls_idx or not f.exists(): return sym, out
    d = pd.read_parquet(f)
    if len(d) < 75 * 60: return sym, out
    p = e.prepare_symbol_df(d); p = pd.merge_asof(p, G["nifty"], on="datetime", direction="backward").merge(G["br"], on="datetime", how="left"); a = ls.arrays(p); lot = int(G["inst"][sym].get("lotSize", 1)); tgt = e.get_symbol_tier_info(sym)[1]
    D = p["date"].astype(str).to_numpy(); m = a["min"]; o = a["open"]; key = {(x, int(y)): i for i, (x, y) in enumerate(zip(D, m))}; hm = lambda z: int(z[:2]) * 60 + int(z[3:5]); votes = []
    for s in (1, 2, 3):
        for t in e.extract_events_for_strategy(sym, p, lot, s)[0]:
            j = key.get((t["Date"], hm(t["Entry_Time"])))
            if j:
                votes.append((j, s - 1, 1 if t["Side"] == "CE" else -1))
                if s == 2: out.append(("s2", D[j], t["Side"], int(m[j]), float(o[j])))
    for t in ls.symbol_trades(a, tgt=tgt):
        j = key.get((t["date"], t["t"]))
        if j: votes.append((j, ee.NM.index(t["setup"]), 1 if t["side"] == "CE" else -1)); out.append((t["setup"], D[j], t["side"], int(m[j]), float(o[j])))
    dc = pd.factorize(p["date"])[0].astype(np.int64); dl = p.groupby("date").close.last(); tn = np.sign(dl - dl.ewm(span=20, adjust=False).mean()).shift(1).to_numpy()
    for tf in ("60m", "1d"):
        Fd, b, vr = C.find(d, tf); en = b["end"].to_numpy()
        for nm, i in Fd:
            r = next((x for x in TOP if x["name"] == nm and x["tf"] == tf), None); j = int(en[i]) + 1
            if r and j < len(d) and (r["need"] != "volume" or vr[i] >= 1.5) and (r["need"] != "trend" or TREND(tn, dc, j) * r["side"] > 0): votes.append((j, 99, r["side"])); out += [("candle", D[j], "CE" if r["side"] > 0 else "PE", int(m[j + 1]), float(o[j + 1]))] if j + 1 < len(d) and D[j + 1] == D[j] else []          # like the live list: one candle after the pattern
    seen, hist = {}, set()
    for j, v, s in sorted(votes):
        z = seen.setdefault((dc[j], s), {}); z.setdefault(v, j)
        if len(z) == 8 and z[v] == j and (dc[j], s) not in hist and m[j] <= 870: hist.add((dc[j], s)); out.append(("strong", D[j], "CE" if s > 0 else "PE", int(m[j]), float(o[j])))
    return sym, out
def TREND(tn, dc, j): v = tn[dc[j]]; return 0 if v != v else v


def flow(sym):
    f = dd.path(sym); out = []
    if sym in dd.ls_idx or not f.exists(): return sym, out
    a, m, day = fe.split(pd.read_parquet(f))
    for d in sorted(set(day)):
        if START <= d <= END:
            for side, t, x, i in fe.day_entries(a, m, day, d)[0]:
                if i + 1 < len(m) and day[i + 1] == d: out.append(("flow", d, side, int(t), float(a[0][i + 1])))
    return sym, out


def fade(sym):
    f = dd.path(sym); out = []
    if not f.exists(): return sym, out
    days, g, D = CA.grid(CA.naive(pd.read_parquet(f)), sym in CA.INDICES)
    for d in range(20, len(days)):
        if str(pd.Timestamp(days[d]).date()) >= START:
            try: T = CA.day_trades(sym, days, g, D, d, W["nm"])
            except ValueError: continue                                   # a special session without the first hour
            out += [(t["strategy"], t["date"], t["side"], t["entry_time"], t["entry"]) for t in T if t["status"] != "NEW"]
    return sym, out
W = {}


def top3(sym):
    info = W["rules"].get(sym); f = dd.path(sym); out = []
    if not info or not f.exists(): return sym, out
    d = pd.read_parquet(f); u, g, real = R.grid(T3.naive(d), W["last"]); names, Z, valid, _ = R.conditions(u, g, W["nif"], np.array(info["lim"])); ix = {n: i for i, n in enumerate(names)}; px = {k: {b[0]: b[1] for b in v} for k, v in B.bars_of(d).items() if k >= START}
    for r in info["top"]:
        sd = 1 if r["side"] == "CE" else -1; sig = np.logical_and.reduce([Z[ix[n], 0 if sd > 0 else 1] for n in r["rule"]])
        for x in range(25, len(u)):
            n = j = 0; day = str(pd.Timestamp(u[x]).date())
            if day < START: continue
            while j < R.SLOTS and n < 2:
                b = R.FIRST + j
                if not sig[x][j] or not real[x, b - 1] or not real[x, b]: j += 1; continue
                st, k, _ = T3.follow(g, real, x, b, sd); q = 555 + 5 * b; n += 1; j = k + 1 - R.FIRST
                if q in px.get(day, {}): out.append(("top3", day, r["side"], q, px[day][q]))
    return sym, out


def main():
    global START, END
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", default="cache_5y"); ap.add_argument("--check", action="store_true"); ap = ap.parse_args(); t0 = time.time(); say = lambda *x: print(f"[5Y {time.time() - t0:.0f}s]", *x, flush=True)
    M = json.loads(Path("data/symbol_files.json").read_text()); inst = e.load_dhan_instrument_map(e.WATCHLIST); G.update(inst=inst, cache=Path(ap.cache), ix={s: i for i, s in enumerate(inst)})
    n = e.prepare_symbol_df(pd.read_parquet(G["cache"] / "IDX_I_13_5m.parquet")); n["nifty_bull"] = (n["st_dir"].shift(1) == -1) & (n["close"].shift(1) > n["ema20"].shift(1)); n["nifty_bear"] = (n["st_dir"].shift(1) == 1) & (n["close"].shift(1) < n["ema20"].shift(1)); nc = n.groupby("date")["close"].last()
    n["n_move"] = (n["close"] / n["date"].map(nc.shift(1)) - 1) * 100; n["n_st"] = n["st_dir"]; G["nifty"] = n[["datetime", "nifty_bull", "nifty_bear", "n_move", "n_st"]]; END = str(n["date"].astype(str).max()); START = str((pd.Timestamp(END) - pd.Timedelta(days=1826)).date()); say("candles", n["date"].min(), END, "from", START, len(inst), "symbols")
    with mp.Pool() as p: br = pd.concat([x for x in p.imap_unordered(dd.breadth, list(inst)) if x is not None]).groupby("datetime")[["up", "n"]].sum(); G["br"] = (br.up / br.n * 100).rename("breadth").reset_index()
    nd, ng, nD = CA.grid(CA.naive(pd.read_parquet(dd.path("NIFTY"))), True); W["nm"], _ = CA.nifty_maps(nd, ng, nD); W["rules"] = json.loads(T3.RULES.read_text())["symbols"]; W["last"] = pd.Timestamp(END); u, g, _ = R.grid(T3.naive(pd.read_parquet(dd.path("NIFTY"))), W["last"]); W["nif"] = R.context(u, g)
    K = collections.defaultdict(dict); cnt = collections.Counter(); bad = []
    def add(k, s, day, side, t, x):
        t = t if isinstance(t, int) else B.MIN(t)
        if k in B.STRATS and START <= day <= END and 555 <= t < B.LAST: K[day].setdefault((k, s, side, B.HM(t)), round(float(x), 2)); cnt[k, day[:4]] += 1
    for name, fn in (("setups", eagle), ("flow", flow), ("fade", fade), ("top3", top3)):
        with mp.Pool() as p:
            for s, out in p.imap_unordered(SAFE(fn), list(inst), chunksize=1):
                if out is None: bad.append((name, s)); continue
                for k, day, side, t, x in out: add("cpr_fade" if name == "fade" and k == "S3" else "" if name == "fade" else k, s, day, side, t, x)
        say(name, "bad", [b for b in bad if b[0] == name][:5])
    raw = {s: pd.read_parquet(dd.path(s)) for s in inst if dd.path(s).exists()}
    cfg = json.loads(F.CFG.read_text())["lots"]; SEC = F.sectors(); of = {s: k for k, m in SEC.items() for s in m}; PP = {s: F.prep(F.clean(d)) for s, d in raw.items()}; lots = {s: v["lot"] * (v["price"] / PP[s]["c"][-1] if abs(v["price"] / PP[s]["c"][-1] - 1) > .5 else 1) for s, v in cfg.items() if s in PP}; IX = F.sector_indices(PP, SEC); SC = {}
    for day in PP["NIFTY"]["days"]:
        if START <= str(day)[:10] <= END:
            for q in F.scan_day(PP, IX, SC, day, lots, of): x = F.row(q); add("cpr_final", x["symbol"], x["time"][:10], x["side"], x["time"][11:16], x["entry"])
    say("cpr final")
    for f, k in [("docs/bt/cpr_alone_5y.json", "cpr_swing")] + [(f"docs/bt/strategy3_{y}y.json", "s3") for y in (5, 4, 3, 2)]:
        J = json.loads(Path(f).read_text())
        for r in J["rows"]: r = dict(zip(J["cols"], r)); add(k, r["Symbol"], r["Date"], r["Side"], r["Entry_Time"], r["Spot_Entry"])
    # ---- replay with the common rule
    candles = {s: B.bars_of(d) for s, d in raw.items()}; now = datetime.now(B.IST); same = collections.Counter(); new = off = 0; EX = {}
    for day, keys in sorted(K.items()):
        f = B.OUT / f"{day}.json"; old = json.loads(f.read_text())["rows"] if f.exists() else []; have = {r[0] for r in old}; ok = {}
        for k, x in keys.items():
            b = next((z for z in candles.get(k[1], {}).get(day, []) if z[0] == B.MIN(k[3])), None)
            if b is None: off += 1; continue
            if abs(b[1] / x - 1) > .002: off += 1; continue                  # the entry price must be the open of the entry candle
            ok[k] = x
        if old:
            a = {tuple(r[:4]) for r in old}
            for k in STR: same[k, "both"] += sum(x[0] == k and x in a for x in ok); same[k, "only new"] += sum(x[0] == k and x not in a for x in ok); same[k, "only board"] += sum(x[0] == k and x not in ok for x in a)
            ok = {k: v for k, v in ok.items() if k[0] not in have and day < "2026-12-21"}
        if ap.check or (not ok and old): continue
        if old: EX[day] = [r for r in B.score(ok, candles, day, now)]; new += len(EX[day]); continue          # added by option_history.py, which owns the days that already have option prices
        rows = B.score(ok, candles, day, now, old); new += len(rows) - len(old); f.write_text(json.dumps(dict(date=day, rows=rows), separators=(",", ":")))
    say("days", len(K), "new trades", new, "entry price not the candle open, left out", off, "failed", bad[:20], len(bad)); print("[5Y] against the trades already on the board:", {k: dict((w, same[k, w]) for w in ("both", "only new", "only board")) for k in STR})
    print("[5Y] per year", {k: {y: cnt[k, y] for y in sorted({z[1] for z in cnt})} for k in STR})
    if not ap.check: Path("research/board_extra.json").write_text(json.dumps(EX, separators=(",", ":"))); print("[5Y] added to days on the board", sum(map(len, EX.values())), "candle check", sorted(k[1:] for k in K.get("2026-12-24", {}) if k[0] == "candle"))
STR = list(B.STRATS)


class SAFE:
    def __init__(self, f): self.f = f
    def __call__(self, s):
        try: return self.f(s)
        except Exception as x: print("[5Y] failed", self.f.__name__, s, repr(x)[:200], flush=True); return s, None


if __name__ == "__main__": main()
