import sys, json, time; sys.argv = ["x"]
import cpr_research_stops as S
rows = []; t0 = time.time()
def go(tag, c, **kw):
    m, _ = S.summarize(c, **kw); m["tag"] = tag; rows.append(m); a = m["all"]
    print(f"{tag:58s} n={a['n']:4d} win={a['win']:5.1f}% SL={a['sl']:5.1f}% netR={a['netR']:7.1f} exp={a['expR']:6.3f} PF={a['pf']:4.2f} DD={a['dd']:6.1f} | early {m['early']['expR']:6.3f}/{m['early']['n']:3d} late {m['late']['expR']:6.3f}/{m['late']['n']:3d}", flush=True)
for st in ("level0", "level", "level25", "level50", "levelwk"):
    for en in ("open",): go(f"stop={st} entry={en}", S.cfg(entry=en, stop=st))
for (t1, t2, sp) in ((1.5, 3.0, 0.5), (2.0, 4.0, 0.5), (1.0, 2.0, 0.5), (3.0, 3.0, 1.0), (2.0, 2.0, 1.0), (1.5, 1.5, 1.0), (1.0, 1.0, 1.0)):
    go(f"level25 open  T1={t1}R T2={t2}R split={sp}", S.cfg(entry="open", stop="level25", t1=t1, t2=t2, split=sp))
for be in (1.0, 1.5, 2.0): go(f"level25 open BE@{be}R", S.cfg(entry="open", stop="level25", be=be))
for d in (1, 2, 5): go(f"level25 open max {d} day(s)", S.cfg(entry="open", stop="level25", days=d))
for (lo, hi, nm) in ((585, 690, "09:45-11:30"), (585, 780, "09:45-13:00"), (585, 870, "09:45-14:30"), (690, 870, "11:30-14:30"), (585, 630, "09:45-10:30"), (630, 780, "10:30-13:00"), (780, 870, "13:00-14:30")):
    go(f"level25 open entries only {nm}", S.cfg(entry="open", stop="level25"), mins_lo=lo, mins_hi=hi)
json.dump(rows, open(S.OUT / "stage8_level.json", "w"), default=str)
