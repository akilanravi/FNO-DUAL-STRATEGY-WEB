"""Research only: packs 5-minute candles of the sector indices (Dhan) and of the 73 CPR stocks (Actions cache) on the test branch."""
import json, sys, time, glob, os
from datetime import date, timedelta
from pathlib import Path
import numpy as np, pandas as pd, requests
H = Path(__file__).parent; sys.path.insert(0, str(H)); os.chdir(H)
import codec, labdl as L
out = H / "c5"; out.mkdir(exist_ok=True); SEC = json.loads((H / "sectors.json").read_text()); U = json.loads((H / "universe.json").read_text())
def save(n, t, o, h, l, c, v):
    codec.save_candles(out / f"{n}.bin", dict(t=np.asarray(t, np.int64), o=o, h=h, l=l, c=c, v=np.nan_to_num(v)), base=5)
root = H.parent / "cache_5y"; F = [f for f in glob.glob(str(root / "**" / "*"), recursive=True) if os.path.isfile(f)]; print(len(F), F[:5], flush=True)
M = json.loads((H.parent / "data" / "symbol_files.json").read_text()); miss = []
for s in (U if len(list(out.glob("*.bin"))) < 70 else []):
    k = M.get(s, "-"); m = [f for f in F if os.path.basename(f).startswith(k + "_") or os.path.basename(f).split(".")[0] in (s, k)]
    if not m: miss.append(s); continue
    d = pd.read_parquet(m[0]) if m[0].endswith("parquet") else pd.read_pickle(m[0])
    if s == U[0]: print(m[0], d.shape, d.dtypes.to_dict(), d.head(2).to_string(), d.tail(2).to_string(), flush=True)
    q = "datetime" if "datetime" in d else d.columns[0]; t = pd.to_datetime(d[q]); t = t.dt.tz_localize("Asia/Kolkata") if t.dt.tz is None else t; t = (t.dt.tz_convert("UTC").dt.tz_localize(None) - pd.Timestamp(0)) // pd.Timedelta(minutes=1)
    save(s, t, *[d[x].to_numpy(float) for x in ("open", "high", "low", "close", "volume")])
print("stocks missing in cache:", miss, flush=True)
api = L.Dhan(time.monotonic() + 3000, 3); uni, listed = L.universe(requests.get(L.MASTER, timeout=120).text)
json.dump({k: v for k, v in uni.items() if k in U or v["inst"] == "INDEX"}, open(H / "ids.json", "w"))
today = date.today()
try:
  for n in sorted(set(SEC["index"].values())) + ["NIFTY", "BANKNIFTY"] + miss:
      u = uni.get(n)
      if (out / f"{n}.bin").exists(): continue
      if not u: print("no id", n); continue
      got, a = None, date(2021, 11, 1)
      while a <= today:
          b = min(a + timedelta(days=85), today + timedelta(days=1))
          j = api.post("intraday", dict(securityId=u["id"], exchangeSegment=u["seg"], instrument=u["inst"], interval="5", oi=False, fromDate=f"{a} 09:15:00", toDate=f"{b} 15:30:00"))
          got = L.merge(got, L.columns(j, dict(o="open", h="high", l="low", c="close", v="volume"))); a = b + timedelta(days=1)
      if got is None: print("empty", n); continue
      save(n, *[got[k] for k in "tohlcv"]); print(n, len(got["t"]), L.iso(L.day_of(got["t"][0])), flush=True)

except L.TokenDead as e: print("TOKEN DEAD", e); sys.exit(3)
