"""Do confirmations (volume, Supertrend, RSI, pivot point) and Strategy 2's stop-loss shield improve the live setups?  -> research/results/live_setups_improve.json
Choose on the OLDEST 3 years, confirm on the LATEST 2: a change is adopted only when, against the plain setup, the average option result per trade is better
with a 95% range above zero in BOTH periods. Days (not trades) are resampled, because stocks move together.
With --publish the adopted version of every setup goes to docs/live_setups_bt.json (same numbers the page shows).
python research/live_setups_improve.py --cache cache_5y [--inst file.json] [--publish]"""
import argparse, json, math, multiprocessing as mp, sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import scanner_engine_time_filtered as e, live_setups as ls
from live_setups_backtest import SPREAD, DTE
VARS = [("", "own"), ("v", "own"), ("s", "own"), ("r", "own"), ("p", "own"), ("vsrp", "own"), ("", "be"), ("", "s2"), ("vsrp", "be"), ("vsrp", "s2")]
G = {}

def bs(s, k, d, iv, ce):
    t = max(d / 365, 1 / 8760); v = max(iv, .12) * math.sqrt(t); d1 = (math.log(s / k) + .07 * t) / v + v / 2; N = lambda x: .5 * (1 + math.erf(x / math.sqrt(2))); w = 1 if ce else -1
    return max(w * (s * N(w * d1) - k * math.exp(-.07 * t) * N(w * (d1 - v))), .05)
def opt(t, sess, iv, dte):
    ce = t["side"] == "CE"; x = bs(t["exit"], t["entry"], max(dte - sess * 365 / 252, .05), iv, ce) / bs(t["entry"], t["entry"], dte, iv, ce)
    return (x - 1) * 100 - e.calc_indian_option_charges(20000, 20000 * x)["total_charges"] / 200 - SPREAD

def one(sym):
    i = G["inst"][sym]; f = G["cache"] / f"{i['exchangeSegment']}_{i['securityId']}_5m.parquet"
    if not f.exists(): return {}
    d = pd.read_parquet(f)
    if len(d) < 400: return {}
    a = ls.arrays(e.prepare_symbol_df(d)); cache, out = {}, defaultdict(lambda: np.zeros(7)); tgt = e.get_symbol_tier_info(sym)[1]
    g = d.assign(date=d["datetime"].dt.date).groupby("date", as_index=False).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), volume=("volume", "sum"))
    hv = (np.log(g["close"] / g["close"].shift()).rolling(20).std() * np.sqrt(252)).shift(1).fillna(.28).clip(.14, .75); iv = dict(zip(map(str, g["date"]), hv)); sw = ls.swing_frame(g).to_dict("records")
    for q, v in enumerate(VARS):
        T = ls.symbol_trades(a, tgt=tgt, rules=dict.fromkeys(ls.SETUPS, v), cache=cache)
        for t in T: t["o"] = opt(t, max(5, t["exit_t"] - t["t"]) / 375, t["iv"], DTE)
        if v[1] != "s2":
            z = ls.swing_trades(sw, dict.fromkeys(ls.SWING, v))
            for t in z: t["o"] = opt(t, t["days"], iv[t["date"]], 20)
            T += z
        for t in T: out[(q, t["setup"], t["date"])] += (1, t["o"], t["pct"] > 0, t["why"] == "SL", t["why"] == "TARGET", t["pct"], t["pct"] / t["risk"])
    return dict(out)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", default="cache_5y"); ap.add_argument("--inst"); ap.add_argument("--publish", action="store_true"); ap = ap.parse_args()
    inst = json.loads(Path(ap.inst).read_text()) if ap.inst else e.load_dhan_instrument_map(e.WATCHLIST); inst = {s: i for s, i in inst.items() if s not in ("NIFTY", "BANKNIFTY", "FINNIFTY")}
    G.update(inst=inst, cache=Path(ap.cache)); A = defaultdict(lambda: np.zeros(7)); used = 0
    with mp.Pool() as p:
        for n, r in enumerate(p.imap_unordered(one, list(inst), chunksize=2), 1):
            used += bool(r)
            for k, x in r.items(): A[k] += x
            if n % 40 == 0: print(n, flush=True)
    end = max(k[2] for k in A); D = sorted({k[2] for k in A if (pd.Timestamp(end) - pd.Timestamp(k[2])).days < 1825}); yr = np.array([4 - (pd.Timestamp(end) - pd.Timestamp(d)).days // 365 for d in D]); ix = {d: i for i, d in enumerate(D)}
    M = defaultdict(lambda: np.zeros((len(D), 7)))
    for (q, k, d), x in A.items():
        if d in ix: M[(q, k)][ix[d]] = x
    rng = np.random.default_rng(7); old, new = np.flatnonzero(yr < 3), np.flatnonzero(yr >= 3); R, pub = {}, {}
    def mean(m, i=slice(None)): z = m[i]; return z[:, 1].sum() / max(z[:, 0].sum(), 1)
    def rnge(f, i): b = [f(i[rng.integers(0, len(i), len(i))]) for _ in range(500)]; return [round(float(np.percentile(b, q)), 2) for q in (2.5, 97.5)]
    for k in [*ls.SETUPS, *ls.SWING]:
        base, rows = M[(0, k)], []
        for q, v in enumerate(VARS):
            m = M[(q, k)]; n = m[:, 0].sum()
            if n < (200 if q else 1): continue
            f = lambda i: mean(m, i) - mean(base, i); s = m.sum(0)
            rows.append(dict(need=v[0], exit=v[1], n=int(n), win=round(s[2] / n * 100, 1), sl=round(s[3] / n * 100, 1), tp=round(s[4] / n * 100, 1), stock=round(s[5] / n, 3), r=round(s[6] / n, 3), opt=round(mean(m), 2), ci=rnge(lambda i: mean(m, i), np.arange(len(D))),
                             years=[round(mean(m, yr == y), 2).item() if m[yr == y, 0].sum() >= 30 else None for y in range(5)], old=round(f(old), 2), old_ci=rnge(f, old) if q else [0, 0], new=round(f(new), 2), new_ci=rnge(f, new) if q else [0, 0]))
        cand = [r for r in rows[1:] if r["old_ci"][0] > 0]; best = max(cand, key=lambda r: r["old"], default=None); ok = bool(best and best["new_ci"][0] > 0)
        R[k] = dict(variants=rows, picked=best and (best["need"], best["exit"]), confirmed=ok); pub[k] = dict(all={z: w for z, w in (best if ok else rows[0]).items() if z[:3] not in ("old", "new")}, plain=rows[0]["opt"])
        print("\n" + k, "PICKED", best and (best["need"], best["exit"]), "CONFIRMED" if ok else "not confirmed")
        for r in rows: print("  %-5s %-4s n=%6d win=%4.1f sl=%4.1f stock=%+.3f opt=%+.2f %s | better than plain: old %+.2f %s new %+.2f %s | %s" % (r["need"] or "-", r["exit"], r["n"], r["win"], r["sl"], r["stock"], r["opt"], r["ci"], r["old"], r["old_ci"], r["new"], r["new_ci"], r["years"]))
    adopt = {k: list(v["picked"]) for k, v in R.items() if v["confirmed"]}; print("\nRULES =", json.dumps(adopt))
    Path("research/results").mkdir(parents=True, exist_ok=True); Path("research/results/live_setups_improve.json").write_text(json.dumps(dict(data_to=end, stocks=used, setups=R), separators=(",", ":")))
    if ap.publish: Path("docs/live_setups_bt.json").write_text(json.dumps(dict(generated=datetime.now(e.IST).strftime("%Y-%m-%d"), data_to=end, stocks=used, spread=SPREAD, rules=adopt, results=pub), separators=(",", ":")))

if __name__ == "__main__": main()
