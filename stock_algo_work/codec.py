"""Small binary format shared by the downloader (here) and the web page (site/js/core.js).

file  = gzip( uint32 header length | header JSON | blocks )
block = one or more columns of n values; every value is stored as a small int32 difference, split in 4 byte planes.
Candle file : header {"n": N, "cols": "tohlcv"}                       -> one block
Option file : header {"series": [{"k": "ATM+1|CE", "n": N, "days": [...]}], "cols": "tohlcvqik"} -> one block per series
t = minutes since 1970 (UTC), prices x100, q = open interest, i = IV% x100, k = strike x100"""
import gzip
import json
import struct

import numpy as np

CANDLE, OPTION = "tohlcv", "tohlcvqik"
PRICES = {"o", "h", "l", "c", "i", "k"}


def _planes(a):
    a = np.clip(np.asarray(a, dtype=np.int64), -2**31, 2**31 - 1).astype("<i4")
    return a.view(np.uint8).reshape(-1, 4).T.tobytes()


def _unplanes(b, n):
    return np.frombuffer(b, np.uint8).reshape(4, n).T.copy().view("<i4").reshape(-1).astype(np.int64)


def _ints(d, c):
    x = np.nan_to_num(np.asarray(d[c], dtype=np.float64))
    return np.rint(x * 100 if c in PRICES else x).astype(np.int64)


def _pack(d, cols):
    n = len(d["t"])
    if not n:
        return b""
    x = {c: _ints(d, c) for c in cols}
    prev = np.concatenate([[0], x["c"][:-1]])
    top, low = np.maximum(x["o"], x["c"]), np.minimum(x["o"], x["c"])
    out = []
    for c in cols:
        if c == "o": v = x["o"] - prev
        elif c == "c": v = x["c"] - x["o"]
        elif c == "h": v = x["h"] - top
        elif c == "l": v = low - x["l"]
        elif c == "v": v = x["v"]
        else: v = np.diff(x[c], prepend=0)
        out.append(_planes(v))
    return b"".join(out)


def _unpack(b, n, cols):
    r = {c: _unplanes(b[i * 4 * n:(i + 1) * 4 * n], n) for i, c in enumerate(cols)}
    c = np.cumsum(r["o"] + r["c"])
    o = c - r["c"]
    x = {"c": c, "o": o, "h": np.maximum(o, c) + r["h"], "l": np.minimum(o, c) - r["l"], "v": r["v"]}
    for k in cols:
        if k not in x: x[k] = np.cumsum(r[k])
    return {k: (x[k] / 100 if k in PRICES else x[k]) for k in cols}


def _write(path, head, body):
    h = json.dumps(head, separators=(",", ":")).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(struct.pack("<I", len(h)) + h + body, 9, mtime=0))
    tmp.replace(path)


def _read(path):
    b = gzip.decompress(path.read_bytes())
    n = struct.unpack("<I", b[:4])[0]
    return json.loads(b[4:4 + n]), b[4 + n:]


def save_candles(path, d, **extra):
    _write(path, {"n": len(d["t"]), "cols": CANDLE, **extra}, _pack(d, CANDLE))


def load_candles(path):
    h, b = _read(path)
    return h, _unpack(b, h["n"], h["cols"]) if h["n"] else {c: np.array([]) for c in CANDLE}


def save_options(path, series):
    """series: {"ATM|CE": (columns, [finished days])}"""
    head, body = [], []
    for k in sorted(series):
        d, days = series[k]
        head.append({"k": k, "n": len(d["t"]), "days": sorted(days)})
        body.append(_pack(d, OPTION))
    _write(path, {"series": head, "cols": OPTION}, b"".join(body))


def load_options(path):
    h, b = _read(path)
    out, p = {}, 0
    for s in h["series"]:
        size = 4 * s["n"] * len(h["cols"])
        out[s["k"]] = (_unpack(b[p:p + size], s["n"], h["cols"]) if s["n"] else {c: np.array([]) for c in OPTION}, set(s["days"]))
        p += size
    return out
