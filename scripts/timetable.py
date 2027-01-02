"""Starts every scheduled workflow at its IST time (GitHub's own schedule runs 1 to 7 hours late).
One job waits for the next time in SLOTS, starts that workflow by dispatch (instant), and hands over to a new job before GitHub's 6 hour limit.
Safe to run twice: a time is skipped when that workflow already started at or after it.
To change a time, edit SLOTS only.   python scripts/timetable.py --list | --selftest | (no argument = run)"""
import json, os, subprocess, sys, time
from datetime import datetime, timedelta, timezone

IST = timezone(timedelta(hours=5, minutes=30))
WK, SAT, SUN, ALL = (0, 1, 2, 3, 4), (5,), (6,), tuple(range(7))
RUN_MIN = 330          # hand over after this many minutes
# days, IST time, workflow, inputs, how many minutes late it may still start
SLOTS = [
    (WK, "08:30", "market_starter.yml", {}, 30),                                     # waits for 08:40, then starts the 4 live workflows
    *[(WK, f"{h:02d}:32", "smc_fno_compound.yml", {"mode": "LIVE", "timeframe": "5", "entry_variant": "EDGE"}, 15) for h in range(9, 16)],
    (WK, "09:10", "nifty_algo2.yml", {"mode": "live"}, 240),                         # Strategy 2; first entry 09:20, ends 15:15, token needed by 09:15
    (WK, "09:11", "stock_algo.yml", {"mode": "live"}, 240),                          # stock option algo; CPR match 09:30, first entry 09:35, ends 15:15
    (WK, "09:12", "nifty_algo4.yml", {"mode": "live"}, 240),                         # Strategy 4; first entry 09:21, ends 15:15
    (WK, "09:35", "nifty_algo3.yml", {"mode": "live"}, 240),                         # Strategy 3; only on days without Strategy 1, first entry 09:48, ends 15:10
    (WK, "09:40", "nifty_algo.yml", {"mode": "live"}, 200),                          # NIFTY algo paper trade; first entry 10:00, ends 15:15
    (WK, "15:50", "live_feed_and_1y_calendar.yaml", {"run_mode": "live_day"}, 240),  # after 15:30 this makes the day's final page update
    (WK, "16:20", "cpr_strategy.yml", {"mode": "picks"}, 240),                       # stock selection for the next session
    (WK, "16:30", "option_history.yml", {"minutes": "320"}, 240),
    (ALL, "22:15", "option_history.yml", {"minutes": "320"}, 120),
    (ALL, "22:25", "stock_algo.yml", {"mode": "prices"}, 120),                       # real past option prices for the Stock algo backtest; ends at once when all are loaded
    (SAT + SUN, "10:05", "stock_algo.yml", {"mode": "prices"}, 120),
    (ALL, "03:50", "option_history.yml", {"minutes": "270"}, 120),                   # ends by 08:25 by itself on weekdays
    (SAT, "08:00", "backtest_multi_year.yml", {}, 240),                              # needs Friday's Dhan token, so it must not be late
    (SAT, "10:30", "cpr_strategy.yml", {"mode": "backtest"}, 240),
    (SAT + SUN, "09:45", "option_history.yml", {"minutes": "320"}, 120),
    (SAT + SUN, "15:45", "option_history.yml", {"minutes": "320"}, 120),
    (SAT, "17:30", "deep_dive.yml", {}, 240),
    (SAT, "19:30", "eagle_eye.yml", {}, 240),
    (SUN, "23:30", "smc_fno_compound.yml", {"mode": "BACKTEST_1Y", "timeframe": "5", "entry_variant": "EDGE"}, 120),
]


def times(a, b):
    """every (time, workflow, inputs, grace) with a < time <= b"""
    out, d = [], a.date()
    while d <= b.date():
        for days, hm, wf, inp, grace in SLOTS:
            t = datetime.fromisoformat(f"{d}T{hm}:00").replace(tzinfo=IST)
            if d.weekday() in days and a < t <= b: out.append((t, wf, inp, grace))
        d += timedelta(days=1)
    return sorted(out, key=lambda x: (x[0], x[1]))


def due(now):
    """times that have come and may still start; only the latest one per workflow"""
    last = {}
    for s in times(now - timedelta(minutes=240), now):
        if now - s[0] <= timedelta(minutes=s[3]): last[s[1]] = s
    return sorted(last.values(), key=lambda x: x[0])


def decide(slot, runs):
    """runs: newest runs of this workflow -> 'start', 'done' or 'busy'"""
    t = slot[0]
    mine = [r for r in runs if r["event"] != "push" and r["conclusion"] != "cancelled"]
    if any(datetime.fromisoformat(r["created_at"].replace("Z", "+00:00")) >= t - timedelta(minutes=3) for r in mine): return "done"
    return "busy" if any(r["status"] != "completed" for r in runs) else "start"


def gh(*a):
    r = subprocess.run(["gh", *a], capture_output=True, text=True, timeout=90)
    if r.returncode: raise RuntimeError(r.stderr.strip()[:200])
    return r.stdout


def start(wf, inp):
    gh("workflow", "run", wf, "--repo", os.environ["REPO"], "--ref", os.environ["REF"], *[x for k, v in inp.items() for x in ("-f", f"{k}={v}")])


def main():
    t0, done = time.time(), set()
    say = lambda s: print(f"[{datetime.now(IST):%a %H:%M:%S}] {s}", flush=True)
    while time.time() - t0 < RUN_MIN * 60:
        now = datetime.now(IST)
        for s in due(now):
            key = (s[0], s[1])
            if key in done: continue
            try:
                runs = json.loads(gh("api", f"repos/{os.environ['REPO']}/actions/workflows/{s[1]}/runs?per_page=30"))["workflow_runs"]
                what = decide(s, runs)
                if what == "busy": continue                      # an earlier copy is still running: look again in a minute
                if what == "start": start(s[1], s[2])
                done.add(key); say(f"{s[0]:%H:%M} {s[1]}: {'started' if what == 'start' else 'already started'}")
            except Exception as e: say(f"{s[1]}: {e!r}, trying again")
        time.sleep(61 - datetime.now(IST).second)
    for k in range(8):
        try: start("timetable.yml", {}); say("handed over to the next job"); return
        except Exception as e: say(f"hand-over: {e!r}, trying again"); time.sleep(60)
    sys.exit("could not hand over; the backup schedule restarts the timetable")


def selftest():
    at = lambda s: datetime.fromisoformat(s).replace(tzinfo=IST)
    run = lambda s, status="completed", c="success", e="workflow_dispatch": {"created_at": at(s).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "status": status, "conclusion": c, "event": e}
    names = lambda s: [(f"{x[0]:%H:%M}", x[1]) for x in due(at(s))]
    assert ("09:32", "smc_fno_compound.yml") in names("2026-12-31T09:32:01")
    assert not any(w == "smc_fno_compound.yml" for _, w in names("2026-12-31T09:48:00"))            # too late to be useful
    assert names("2027-01-02T08:00:05") == [("08:00", "backtest_multi_year.yml")]                      # Saturday, no live jobs
    assert not any(w in ("market_starter.yml", "live_feed_and_1y_calendar.yaml") for x in times(at("2027-01-02T00:00:00"), at("2027-01-03T23:59:00")) for w in x[1:2])
    s = [x for x in due(at("2026-12-31T16:20:30")) if x[1] == "cpr_strategy.yml"][0]
    assert decide(s, []) == "start" and decide(s, [run("2026-12-30T23:36:00")]) == "start"
    assert decide(s, [run("2026-12-31T16:20:10", "queued", None)]) == "done"
    assert decide(s, [run("2026-12-31T16:10:00", "in_progress", None)]) == "busy"
    assert decide(s, [run("2026-12-31T16:21:00", c="cancelled")]) == "start" and decide(s, [run("2026-12-31T16:21:00", e="push")]) == "start"
    for *_, wf, inp, g in SLOTS:
        y = open(f".github/workflows/{wf}").read(); assert "workflow_dispatch" in y and all(f"      {k}:" in y for k in inp), wf
    print("selftest ok")


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--selftest" in a: selftest()
    elif "--list" in a:
        n = datetime.now(IST)
        for t, wf, inp, _ in times(n, n + timedelta(days=7)): print(f"{t:%a %d %b %H:%M}  {wf}  {inp or ''}")
    else: main()
