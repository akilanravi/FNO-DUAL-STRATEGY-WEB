"""Stocks whose ATM option bid/ask gap is small: Strategy 1 and 2 trade only these.

Source 1: gap.json on branch radar-data. options_radar.py measures every stock about every 12 minutes between 09:30 and 15:15 IST.
Source 2: research/option_gap_close.json, the closing quotes of 2026-12-18 (market closed, so every gap looks wider), until there is a first measured day.
A day uses only EARLIER days, so the list never changes while the market is open. The cut-offs are in research/RESULTS.md."""
import json, statistics
from pathlib import Path

URL = "https://raw.githubusercontent.com/akilanravi/FNO-DUAL-STRATEGY-WEB/radar-data/gap.json"
SEED = Path(__file__).resolve().parent / "research" / "option_gap_close.json"; OUT = Path("docs/option_gap.json")
SEED_MAX, LIVE_MAX, KEEP, DAYS, MIN_STOCKS, MIN_SAMPLES = 3.0, 1.0, 40, 5, 150, 3


def gap_pct(q):
    """Bid/ask gap in % of the middle price; None when one side is missing."""
    b, a = q.get("bid") or 0, q.get("ask") or 0
    return round((a - b) / (a + b) * 200, 2) if b > 0 and a >= b else None


def record(store, day, sym, grid, spot):
    """Radar: add one measurement (mean of the CE and PE gap at the strike nearest to the price)."""
    k = min(grid, key=lambda x: abs(x - spot), default=None); g = [gap_pct(grid[k][t]) for t in ("CE", "PE")] if k else []
    if len(g) == 2 and None not in g: store.setdefault("days", {}).setdefault(day, {}).setdefault(sym, []).append(round(sum(g) / 2, 2))


def shrink(store, day):
    """Earlier days keep only the median per stock; the last 10 days are kept."""
    D = store.get("days", {})
    store["days"] = {d: {s: v if d == day or not isinstance(v, list) else round(statistics.median(v), 2) for s, v in x.items() if not isinstance(v, list) or d == day or len(v) >= MIN_SAMPLES} for d, x in sorted(D.items())[-10:]}
    return store


class Gaps:
    def __init__(self, live=None):
        self.seed = {s: x["gap"] for s, x in json.loads(SEED.read_text())["stocks"].items()}; self.days = {}; self.memo = {}
        for d, x in (shrink(live or {}, "").get("days") or {}).items():
            if len(x) >= MIN_STOCKS: self.days[d] = x                        # a day with a broken or short radar run is not used

    def table(self, day):
        """-> {symbol: gap}, "live" | "close" """
        use = [d for d in sorted(self.days) if d < day][-DAYS:]
        if not use: return self.seed, "close"
        return {s: round(statistics.median([self.days[d][s] for d in use if s in self.days[d]]), 2) for s in {s for d in use for s in self.days[d]}}, "live"

    def allowed(self, day):
        if day not in self.memo:
            t, src = self.table(day); r = sorted((g, s) for s, g in t.items() if g <= (LIVE_MAX if src == "live" else SEED_MAX)); self.memo[day] = {s for _, s in (r[:KEEP] if src == "live" else r)}
        return self.memo[day]

    def ok(self, sym, day): return sym in self.allowed(str(day))

    def write(self, day, path=OUT):
        t, src = self.table(day); a = self.allowed(day)
        path.write_text(json.dumps(dict(day=day, source=src, limit=LIVE_MAX if src == "live" else SEED_MAX, stocks=sorted(([s, t[s]] for s in a), key=lambda x: x[1])), separators=(",", ":")))


def load():
    import requests
    try:
        r = requests.get(URL, timeout=8)
        if r.status_code == 200: return Gaps(r.json())
        print("[GAP] no measured gaps yet, HTTP", r.status_code)
    except Exception as e: print("[GAP] measured gaps not read:", repr(e))
    return Gaps()
