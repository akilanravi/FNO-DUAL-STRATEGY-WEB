"""CPR Swing alone, re-priced on MODELLED option premium (Black-Scholes, realised-vol IV, real monthly expiry).
No historical option premiums exist, so this is a model, not market data. Run from repo root."""
import json, math, sys, datetime as dt
import numpy as np, pandas as pd
from scipy.stats import norm
R_F = 0.07
SPREAD = 0.01          # 1% of premium paid on each side (stock options are wide)
def bs(S, K, T, iv, ce):
    T = max(T, 1/(365*24)); s = max(iv, .12)
    d1 = (math.log(S/K)+(R_F+.5*s*s)*T)/(s*math.sqrt(T)); d2 = d1-s*math.sqrt(T)
    p = S*norm.cdf(d1)-K*math.exp(-R_F*T)*norm.cdf(d2) if ce else K*math.exp(-R_F*T)*norm.cdf(-d2)-S*norm.cdf(-d1)
    return max(p, .05)
def strike_for_delta(S, T, iv, ce, delta):
    s = max(iv, .12); T = max(T, 1/(365*24))
    d1 = norm.ppf(delta) if ce else norm.ppf(1-delta)
    K = S*math.exp(-d1*s*math.sqrt(T)+(R_F+.5*s*s)*T); step = max(1.0, round(S*.005))
    return round(K/step)*step
def expiry_after(d):                    # monthly stock expiry = last Tuesday; roll if <=3 days left
    def last_tue(y, m):
        x = dt.date(y+(m==12), m % 12+1, 1)-dt.timedelta(days=1)
        while x.weekday() != 1: x -= dt.timedelta(days=1)
        return x
    e = last_tue(d.year, d.month)
    if (e-d).days <= 3: e = last_tue(d.year+(d.month==12), d.month % 12+1)
    return e
def charges(buy, sell):
    tot = buy+sell; b = 40.0
    return b+sell*.001+tot*.0003503+tot*1e-6+buy*3e-5+(b+tot*.0003503)*.18
def run(trades, ivs, delta=.5, iv_mult=1.0, iv_fixed=None, budget=20000.0, spread=SPREAD, lot=None):
    rows = []
    for t, iv in zip(trades.itertuples(), ivs):
        ce = t.Side == "CE"; d0 = dt.date.fromisoformat(t.Date)
        ex = str(t.Exit_Time); ed = d0
        if " " in ex: md, hm = ex.split(); ed = dt.date(d0.year, int(md[:2]), int(md[3:5])) ; ex = hm
        eh = int(ex[:2])*60+int(ex[3:5]); nh = int(t.Entry_Time[:2])*60+int(t.Entry_Time[3:5])
        iv_ = iv_fixed if iv_fixed else iv*iv_mult
        exp = expiry_after(d0); T0 = ((exp-d0).days+(1-(nh-555)/375))/365.0   # fraction of session left
        T1 = max(((exp-ed).days+(1-(eh-555)/375))/365.0, 1/(365*24))
        K = strike_for_delta(t.Spot_Entry, T0, iv_, ce, delta)
        p0 = bs(t.Spot_Entry, K, T0, iv_, ce)*(1+spread); p1 = bs(t.Spot_Exit, K, T1, iv_, ce)*(1-spread)
        qty = max(1, int(budget//p0)) if lot is None else lot*max(1, int(budget//(p0*lot)))
        buy, sell = qty*p0, qty*p1
        rows.append(dict(sym=t.Symbol, date=t.Date, side=t.Side, grade=t.Setup[-2], p0=p0, p1=p1, ret=(p1/p0-1)*100,
                         net=sell-buy-charges(buy, sell), buy=buy, spot=t._12 if hasattr(t, "_12") else np.nan))
    return pd.DataFrame(rows)
def stats(r):
    n = len(r); w = (r.net > 0).mean()*100; gp = r.net[r.net > 0].sum(); gl = -r.net[r.net < 0].sum()
    eq = r.net.cumsum(); dd = (eq.cummax()-eq).max()
    return dict(n=n, win=round(w, 1), net=round(r.net.sum()), pf=round(gp/gl, 2) if gl else 0, dd=round(dd), avg_ret=round(r.ret.mean(), 2))
if __name__ == "__main__":
    tr = pd.read_csv("docs/cpr_alone_trades.csv"); sf = json.load(open("data/symbol_files.json"))
    ivs = []; cache = {}
    for t in tr.itertuples():
        f = sf.get(t.Symbol)
        if f not in cache:
            p = f"data/cache_5m/{f}_5m.parquet"
            try: df = pd.read_parquet(p)
            except Exception: df = None
            cache[f] = df
        df = cache[f]
        if df is None: ivs.append(.30); continue
        dtc = "datetime" if "datetime" in df.columns else df.columns[0]
        ts = pd.to_datetime(df[dtc]); ts = ts.dt.tz_localize(None) if ts.dt.tz is not None else ts
        lr = np.log(df["close"]).diff(); iv = (lr.rolling(75).std()*np.sqrt(75*252)).clip(.14, .75)
        et = pd.Timestamp(f"{t.Date} {t.Entry_Time}"); i = ts.searchsorted(et)-1
        ivs.append(float(iv.iloc[i]) if i > 0 and iv.iloc[i] == iv.iloc[i] else .30)
    ivs = np.array(ivs); out = {}
    tr = tr.reset_index(drop=True)
    for name, kw in {"ATM d.50 IV=realised": dict(), "ITM d.65": dict(delta=.65), "ITM d.75": dict(delta=.75),
                     "ATM IV x0.8": dict(iv_mult=.8), "ATM IV x1.2": dict(iv_mult=1.2), "ATM no spread": dict(spread=0)}.items():
        r = run(tr, ivs, **kw); out[name] = stats(r); print(name, out[name])
    json.dump(out, open("research/results/stage10_option_replay.json", "w"), indent=1)
