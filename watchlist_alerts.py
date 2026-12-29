"""Near-instant Telegram alerts when a stock crosses a level in watchlist_levels.json. Prices: Dhan /marketfeed/quote.
Alerts only, never places orders. The levels work only on the "date" in the file, so old levels can never fire.
Modes: live (loop until 15:30 IST) | test (one Telegram message with the current prices).
Exit code 75 = Dhan refused the token; the workflow then starts a new run, which reads the updated secret."""
import argparse, io, json, os, sys, time
from datetime import datetime
from pathlib import Path
import pandas as pd, pytz, requests

IST = pytz.timezone("Asia/Kolkata")
BASE = "https://api.dhan.co/v2"
POLL_SEC = 5                       # Dhan allows 1 quote request per second for the whole account; other workflows use it too
HDR = {"Content-Type": "application/json", "access-token": os.environ.get("DHAN_ACCESS_TOKEN", "").strip(), "client-id": os.environ.get("DHAN_CLIENT_ID", "").strip()}


class AuthError(Exception): pass


def send(text):
    tok, chat = os.environ.get("TG_BOT_TOKEN", "").strip(), os.environ.get("TG_CHAT_ID", "").strip()
    if not tok or not chat: print("[TELEGRAM] secrets missing"); return False
    try:
        r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage", json={"chat_id": chat, "text": text}, timeout=10)
        print(f"[TELEGRAM] HTTP {r.status_code}"); return r.status_code == 200
    except Exception as e: print("[TELEGRAM] failed:", type(e).__name__); return False       # exception text can contain the token


def add_ids(levels, expiry, m):
    """Fill eq_id / opt_id from the Dhan scrip master; stop when a stock is missing, warn when an option is."""
    m = m[m["SEM_EXM_EXCH_ID"] == "NSE"]
    eq = m[(m["SEM_SEGMENT"] == "E") & (m["SEM_SERIES"] == "EQ")]
    op = m[(m["SEM_INSTRUMENT_NAME"] == "OPTSTK") & (m["SEM_EXPIRY_DATE"].astype(str).str[:10] == expiry)]
    for x in levels:
        x["eq_id"] = str(int(eq[eq["SEM_TRADING_SYMBOL"] == x["symbol"]]["SEM_SMST_SECURITY_ID"].iloc[0]))
        o = op[op["SEM_TRADING_SYMBOL"].astype(str).str.startswith(x["symbol"] + "-") & (op["SEM_STRIKE_PRICE"].astype(float) == x["strike"]) & (op["SEM_OPTION_TYPE"] == x["side"])]
        x["opt_id"] = str(int(o["SEM_SMST_SECURITY_ID"].iloc[0])) if len(o) else None
        if not len(o): print("[WARN] option not found:", x["symbol"], x["strike"], x["side"])


def quotes(levels):
    body = {"NSE_EQ": sorted({int(x["eq_id"]) for x in levels}), "NSE_FNO": sorted({int(x["opt_id"]) for x in levels if x["opt_id"]})}
    r = requests.post(f"{BASE}/marketfeed/quote", headers=HDR, json={k: v for k, v in body.items() if v}, timeout=10)
    if r.status_code in (401, 403) or (r.status_code != 200 and any(c in r.text for c in ("DH-901", "DH-906", '"807"', '"808"', '"809"', "oken"))): raise AuthError(r.text[:150])
    if r.status_code != 200: raise RuntimeError(f"HTTP {r.status_code} {r.text[:120]}")
    d = r.json().get("data") or {}
    return {str(k): v for seg in d.values() for k, v in seg.items()}


def traded_today(q, now):
    """Before a stock's first trade Dhan still shows yesterday's high/low; those must not raise an alert."""
    try: t = datetime.strptime(q["last_trade_time"], "%d/%m/%Y %H:%M:%S")
    except (KeyError, TypeError, ValueError): return False
    return t.date() == now.date() and (t.hour, t.minute) >= (9, 15)


def crossed(x, q):
    """None, or 'now' (price is past the level) or 'back' (day high/low passed it, price has returned)."""
    px, o = q["last_price"], q.get("ohlc") or {}
    if x["side"] == "CE":
        return "now" if px > x["level"] else ("back" if (o.get("high") or 0) > x["level"] else None)
    return "now" if px < x["level"] else ("back" if 0 < (o.get("low") or 0) < x["level"] else None)


def option_text(x, allq, expiry):
    q = allq.get(x["opt_id"] or "")
    exp = datetime.strptime(expiry, "%Y-%m-%d").strftime("%d %b")
    if not q: return f"{x['strike']} {x['side']} {exp}: price not available"
    dep = q.get("depth") or {}
    bid, ask = [((dep.get(k) or [{}])[0]).get("price") or 0 for k in ("buy", "sell")]
    gap = f" | bid {bid} / ask {ask} (gap {100 * (ask - bid) / ((ask + bid) / 2):.1f}%)" if bid and ask else ""
    return f"{x['strike']} {x['side']} {exp}: Rs {q['last_price']}{gap}"


def message(x, how, allq, expiry, now):
    q, word = allq[x["eq_id"]], "above" if x["side"] == "CE" else "below"
    opened = (q.get("ohlc") or {}).get("open") or 0
    gap_open = opened > x["level"] if x["side"] == "CE" else 0 < opened < x["level"]
    out = [f"{'🟢' if x['side'] == 'CE' else '🔴'} {x['symbol']} {word} {x['level']} - {x['side']} watch", f"Price: {q['last_price']} at {now:%H:%M:%S}"]
    if how == "back": out.append("⚠️ It touched the level but has already gone back.")
    if gap_open: out.append(f"⚠️ It opened past the level ({opened}). Do not chase a gap.")
    if x.get("next"): out.append(f"Next level: {x['next']}")
    return "\n".join(out + [option_text(x, allq, expiry), "Level alert, not a buy call. Wait for a 5-min candle close."])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="live"); ap.add_argument("--max-min", type=float, default=345); ap.add_argument("--warned", default="false")
    a = ap.parse_args(); t0, now = time.time(), datetime.now(IST)
    cfg = json.loads(Path(__file__).with_name("watchlist_levels.json").read_text()); levels, expiry = cfg["levels"], cfg["expiry"]
    if a.mode == "live" and cfg["date"] != f"{now:%Y-%m-%d}": print("Levels are for", cfg["date"], "- nothing to watch today"); return 0
    end = now.replace(hour=15, minute=30, second=0, microsecond=0)
    if a.mode == "live" and now >= end: print("Market closed"); return 0
    add_ids(levels, expiry, pd.read_csv(io.StringIO(requests.get("https://images.dhan.co/api-data/api-scrip-master.csv", timeout=90).text), low_memory=False))
    if a.mode == "test":
        q = quotes(levels)
        for x in levels: print(x["symbol"], x["side"], q.get(x["eq_id"], {}).get("last_price"), q.get(x["eq_id"], {}).get("last_trade_time"), q.get(x["eq_id"], {}).get("ohlc"), "|", option_text(x, q, expiry))
        lines = [f"{x['symbol']} {q[x['eq_id']]['last_price']} | alert {'above' if x['side'] == 'CE' else 'below'} {x['level']} | {option_text(x, q, expiry).split(' | ')[0]}" for x in levels]
        return 0 if send(f"✅ TEST - watchlist alerts for {cfg['date']}\n" + "\n".join(lines)) else 1
    done, fails, told, first = set(), 0, False, True
    while time.time() - t0 < a.max_min * 60 and (now := datetime.now(IST)) < end:
        try:
            q = quotes(levels); fails = 0
            if first and (now.hour, now.minute) < (9, 15): send(f"✅ Watchlist alerts are on for today: {len(levels)} levels, Dhan prices every {POLL_SEC} seconds.")
            late = []
            if (now.hour, now.minute) >= (9, 15):
                for n, x in enumerate(levels):
                    s = q.get(x["eq_id"])
                    if n in done or not s or not traded_today(s, now): continue
                    how = crossed(x, s)
                    if not how: continue
                    if first and (now.hour, now.minute) >= (9, 20): late.append(f"{x['symbol']} {x['side']} {x['level']} (now {s['last_price']})"); done.add(n)
                    elif send(message(x, how, q, expiry, now)): done.add(n); print("[ALERT]", x["symbol"], x["side"], how)
                if late: send("Watcher restarted. Levels already broken earlier today:\n" + "\n".join(late))
            first = False
        except AuthError as e:
            print("[AUTH]", e)
            if a.warned != "true": send("⚠️ Watchlist alerts are NOT running: Dhan refused the access token. Update DHAN_ACCESS_TOKEN in GitHub secrets. The watcher retries by itself every 3 minutes.")
            return 75
        except Exception as e:
            fails += 1; print("[WARN]", type(e).__name__, str(e)[:150])
            if fails >= 20 and not told: told = send("⚠️ Watchlist alerts: Dhan prices have not been available for over a minute. Still retrying.")
            time.sleep(min(2 * fails, 10))
        wait_open = (now.replace(hour=9, minute=15, second=0, microsecond=0) - now).total_seconds()
        time.sleep(min(wait_open, 60) if wait_open > POLL_SEC else POLL_SEC)
    return 0


if __name__ == "__main__": sys.exit(main())
