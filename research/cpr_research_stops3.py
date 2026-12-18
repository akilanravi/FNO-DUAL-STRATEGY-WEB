import sys, json; sys.argv = ["x"]
import cpr_research_stops as S
rows = []
def go(tag, c, **kw):
    m, t = S.summarize(c, **kw); m["tag"] = tag; rows.append(m); a = m["all"]
    print(f"{tag:56s} n={a['n']:4d} win={a['win']:5.1f}% SL={a['sl']:5.1f}% netR={a['netR']:7.1f} exp={a['expR']:6.3f} PF={a['pf']:4.2f} DD={a['dd']:6.1f} | early {m['early']['expR']:6.3f}/{m['early']['n']:3d} late {m['late']['expR']:6.3f}/{m['late']['n']:3d}", flush=True)
W = ((585, 870, "09:45-14:30 (no 14:30+)"), (630, 780, "10:30-13:00"), (600, 780, "10:00-13:00"), (630, 810, "10:30-13:30"), (645, 780, "10:45-13:00"), (630, 750, "10:30-12:30"), (660, 780, "11:00-13:00"), (600, 840, "10:00-14:00"))
for st in ("level", "level25"):
    for (lo, hi, nm) in W: go(f"{st} open  window {nm}", S.cfg(entry="open", stop=st), mins_lo=lo, mins_hi=hi)
for (lo, hi, nm) in ((630, 780, "10:30-13:00"),):
    go(f"swing(old stop) open window {nm}", S.cfg(entry="open", stop="swing"), mins_lo=lo, mins_hi=hi)
    go(f"swing(old stop) close-entry window {nm}", S.cfg(entry="close", stop="swing"), mins_lo=lo, mins_hi=hi)
    go(f"level open window {nm} T 2R/4R", S.cfg(entry="open", stop="level", t2=4.0), mins_lo=lo, mins_hi=hi)
    go(f"level open window {nm} BE@1.5R", S.cfg(entry="open", stop="level", be=1.5), mins_lo=lo, mins_hi=hi)
    go(f"level open window {nm} 2 days", S.cfg(entry="open", stop="level", days=2), mins_lo=lo, mins_hi=hi)
json.dump(rows, open(S.OUT / "stage9_window.json", "w"), default=str)
