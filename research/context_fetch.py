"""Market context that was known from outside the candles: India VIX, S&P 500, crude, USD/INR (Yahoo, daily) and company result dates. -> research/results/context.json"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import yfinance as yf, pandas as pd
from cpr_swing_scanner import SECTOR_OF
out = {"daily": {}, "results": {}, "failed": []}
for n, s in (("vix", "^INDIAVIX"), ("spx", "^GSPC"), ("crude", "CL=F"), ("usdinr", "INR=X"), ("nifty", "^NSEI")):
    try: d = yf.Ticker(s).history(period="6y", interval="1d", auto_adjust=False)["Close"].dropna(); out["daily"][n] = {str(k.date()): round(float(v), 4) for k, v in d.items()}; print(n, len(d), d.index[-1].date())
    except Exception as e: print("FAILED", n, repr(e))
Y = {"TMPV": "TMPV", "M&M": "M&M", "LTM": "LTIM"}
for i, s in enumerate(sorted(SECTOR_OF)):
    try:
        x = yf.Ticker(Y.get(s, s) + ".NS").get_earnings_dates(limit=28); r = sorted({(str(k.date()), k.hour * 60 + k.minute) for k in x.index}) if x is not None else []
        if r: out["results"][s] = r
        else: out["failed"].append(s)
    except Exception as e:
        out["failed"].append(s)
        if i < 3: print(s, repr(e)[:200])
    time.sleep(.4)
print(len(out["results"]), "stocks with result dates, failed", len(out["failed"]), out["failed"][:10]); print({k: v[-6:] for k, v in list(out["results"].items())[:4]})
Path("research/results/context.json").write_text(json.dumps(out, separators=(",", ":")))
