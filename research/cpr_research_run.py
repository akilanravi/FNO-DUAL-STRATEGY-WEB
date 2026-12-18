"""Research step 2: ablation (remove a rule), addition (add an indicator filter), and out-of-sample confirmation on the logged CPR-swing candidates."""
import json, itertools, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent; OUT = HERE / "results"; OUT.mkdir(exist_ok=True)
COST_SIDE = 0.0005; MAX_POS = 2
STRUCT = ["g_wk", "g_dy", "g_ema", "g_cross", "g_vwap", "g_st5", "g_trend", "g_mkt", "g_room", "g_chase", "g_stop"]
NAMES = {"g_wk": "Weekly CPR side", "g_dy": "Daily CPR side", "g_ema": "Price beyond EMA9 & EMA21", "g_cross": "EMA9 vs EMA21 order", "g_vwap": "VWAP side", "g_st5": "5m Supertrend",
         "g_trend": "Daily trend (EMA21/50 + Supertrend)", "g_mkt": "Market filter (NIFTY/BANKNIFTY/FINNIFTY)", "g_room": "Room to next weekly/monthly level >= 1R", "g_chase": "Don't chase (>1R)", "g_stop": "Stop < 3%"}

df = pd.read_parquet(HERE / "candidates.parquet")
df["cost_R"] = 2 * COST_SIDE * df["entry"] / df["risk"]; df["netR"] = df["R"] - df["cost_R"]
df["gradeA"] = (df.rsi5 > 5) & (df.adx5 > 20) & (df.adx_slope > 0)
df["gradeB"] = ~df.gradeA & (((df.rsi5 > 0) & (df.adx5 > 20) & (df.adx_slope > 0)) | ((df.rsi5 > 5) & (df.adx5 > 18)))
df["base_ok"] = df[STRUCT].all(axis=1) & (df.gradeA | df.gradeB)
df = df.sort_values(["et", "sym"]).reset_index(drop=True)


def run_portfolio(mask):
    d = df[mask].drop_duplicates("sid", keep="first")
    et, xt, sym = d["et"].to_numpy(), d["xt"].to_numpy(), d["sym"].to_numpy(); open_ = []; keep = []
    for i in range(len(d)):
        open_ = [p for p in open_ if p[0] > et[i]]
        if len(open_) >= MAX_POS or any(p[1] == sym[i] for p in open_): continue
        open_.append((xt[i], sym[i])); keep.append(i)
    return d.iloc[keep]


def metrics(t):
    if len(t) == 0: return dict(n=0, win=0, sl=0, netR=0, expR=0, pf=0, dd=0, rs=0)
    t = t.sort_values("xt"); r = t["netR"].to_numpy(); cum = np.cumsum(r); dd = float((np.maximum.accumulate(np.r_[0, cum])[1:] - cum).max())
    gp, gl = r[r > 0].sum(), -r[r < 0].sum()
    return dict(n=len(t), win=round(float((r > 0).mean() * 100), 1), sl=round(float((t["reason"] == "STOP").mean() * 100), 1), netR=round(float(r.sum()), 1), expR=round(float(r.mean()), 3),
                pf=round(float(gp / gl), 2) if gl > 0 else 9.99, dd=round(dd, 1), rs=round(float(r.sum() / dd), 2) if dd > 0 else 99)


SPLIT = df.loc[df.base_ok, "D"].sort_values().iloc[len(df[df.base_ok].drop_duplicates("sid")) // 2]
EARLY, LATE = df["D"] < SPLIT, df["D"] >= SPLIT


def evaluate(mask):
    return {"all": metrics(run_portfolio(mask)), "early": metrics(run_portfolio(mask & EARLY)), "late": metrics(run_portfolio(mask & LATE))}


def line(tag, m):
    a = m["all"]; return f"{tag:52s} n={a['n']:4d} win={a['win']:5.1f}% SL={a['sl']:5.1f}% netR={a['netR']:7.1f} exp={a['expR']:6.3f} PF={a['pf']:4.2f} DD={a['dd']:5.1f}R | early exp={m['early']['expR']:6.3f} DD={m['early']['dd']:5.1f} | late exp={m['late']['expR']:6.3f} DD={m['late']['dd']:5.1f}"


res = {"split_date": str(SPLIT)}
print("split", SPLIT, "| rows", len(df))
base = evaluate(df.base_ok); res["baseline"] = base; print(line("BASELINE (current rules)", base))

# ---- 1. remove one rule (ablation)
rel = {}
for g in STRUCT:
    others = [x for x in STRUCT if x != g]; m = df[others].all(axis=1) & (df.gradeA | df.gradeB)
    rel[g] = evaluate(m); print(line(f"REMOVE {NAMES[g]}", rel[g]))
res["remove_rule"] = {NAMES[g]: v for g, v in rel.items()}
for nm, m in {"REMOVE RSI/ADX grade (any strength)": df[STRUCT].all(axis=1), "GRADE A ONLY": df[STRUCT].all(axis=1) & df.gradeA, "GRADE B ONLY": df[STRUCT].all(axis=1) & df.gradeB,
              "REMOVE ADX only (RSI grade kept)": df[STRUCT].all(axis=1) & (df.rsi5 > 5), "REMOVE RSI only (ADX grade kept)": df[STRUCT].all(axis=1) & (df.adx5 > 20) & (df.adx_slope > 0)}.items():
    res.setdefault("remove_rule", {})[nm] = evaluate(m); print(line(nm, res["remove_rule"][nm]))

# ---- 2. add one indicator filter on top of the current rules
FEATS = ["rsi5", "adx5", "adx_slope", "vwap_dist", "ema_gap", "vol_ratio", "range_x", "room_r", "day_ret", "rs_nifty", "nifty_ret", "mkt_bias", "d_rsi", "d_adx", "atr_d_pct", "dcpr_w", "wcpr_w",
         "pivot_chg", "prev_ret", "prev_loc", "e21_slope", "dist_e21", "dist_e50", "prev_vol_ratio", "gap", "risk_pct", "mins", "late", "lvl_weekly"]
basedf = df[df.base_ok]; sel = []
def verdict(m, b):
    e, l = m["early"], m["late"]; be, bl = b["early"], b["late"]
    return (m["all"]["n"] >= 60 and e["n"] >= 25 and l["n"] >= 25 and e["expR"] > be["expR"] and l["expR"] > bl["expR"] and m["all"]["dd"] <= b["all"]["dd"] * 1.05 and m["all"]["sl"] <= b["all"]["sl"] + 0.5)
for f in FEATS:
    vals = basedf[f].to_numpy(); qs = sorted(set(np.round(np.quantile(vals, [0.2, 0.4, 0.6, 0.8]), 4)))
    if f in ("lvl_weekly", "mkt_bias", "late"): qs = sorted(set(np.round(np.quantile(vals, [0.5]), 4))) if f != "late" else [0.5, 1.5]
    for q in qs:
        for op in (">=", "<="):
            mask = df.base_ok & ((df[f] >= q) if op == ">=" else (df[f] <= q)); m = evaluate(mask); ok = verdict(m, base)
            sel.append({"feature": f, "op": op, "thr": float(q), "ok": bool(ok), **{f"{p}_{k}": v for p, mm in m.items() for k, v in mm.items()}})
add = pd.DataFrame(sel); add.to_csv(OUT / "add_filter_all.csv", index=False)
print("\nADD-ONE FILTER: tried", len(add), "| improved BOTH halves and DD/SL not worse:", int(add.ok.sum()))
top = add[add.ok].sort_values("all_expR", ascending=False).head(15)
print(top[["feature", "op", "thr", "all_n", "all_win", "all_sl", "all_netR", "all_expR", "all_dd", "early_expR", "late_expR"]].to_string(index=False))
res["add_filter_top"] = top.to_dict("records"); res["add_filter_tried"] = len(add); res["add_filter_ok"] = int(add.ok.sum())

# ---- 3. chance check: how many of the tried filters would "pass" if the feature had no information (shuffle the feature within the baseline rows)
rng = np.random.default_rng(7); chance = []
for rep in range(6):
    perm = df.copy(); idx = np.where(df.base_ok)[0]
    cnt = 0
    for f in FEATS[:12]:
        sh = df[f].to_numpy().copy(); sh[idx] = rng.permutation(sh[idx]); vals = sh[idx]
        for q in np.quantile(vals, [0.2, 0.4, 0.6, 0.8]):
            for op in (">=", "<="):
                mask = df.base_ok & pd.Series((sh >= q) if op == ">=" else (sh <= q), index=df.index); cnt += bool(verdict(evaluate(mask), base))
    chance.append(cnt)
res["chance_pass_per_96_tests"] = chance; print("\nPURE-NOISE check: filters passing the same test per 96 shuffled-feature tests:", chance)
json.dump(res, open(OUT / "stage2.json", "w"), default=str, indent=1)
