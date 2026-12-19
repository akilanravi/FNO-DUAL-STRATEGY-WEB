"""Telegram alerts for STRONG Strategy 2 signals only (5-minute candles).

STRONG = the Strategy 2 rules + every quality filter from research/RESULTS.md:
  signal-bar volume >= 0.5x average, no entry before 09:30, previous-day volume <= 1.17x its 20-day average.

The live scan loads only 5 calendar days, which is too short for the previous-day volume filter (it needs 20 earlier
sessions), so that filter never ran live. Here each candidate gets its own 45-day history and is checked before sending.
The paper-trading daily cap / 2-loss rule does NOT silence these alerts.
"""
import html
import os
from datetime import timedelta

import numpy as np

HISTORY_DAYS = int(os.environ.get("S2_ALERT_HISTORY_DAYS", "45") or 45)
MAX_AGE_MIN  = float(os.environ.get("S2_ALERT_MAX_AGE_MIN", "10") or 10)          # never send an old entry (late job start / restart)
NEED_CPR     = os.environ.get("S2_ALERT_NEED_CPR", "false").strip().lower() in ("1", "true", "yes", "on")


def signal_key(sg: dict) -> str:
    return f"S2STRONG_{sg['date']}_{sg['symbol']}_{sg['side']}_{sg['entry_time']}"


def fresh_candidates(signals: list, now_ist, sent: set) -> list:
    """Today's open, recent signals that pass the filters the live scan can check and were not sent before (oldest first)."""
    today, out = now_ist.strftime("%Y-%m-%d"), []
    for sg in signals:
        if sg["date"] != today or sg.get("qf_fail") or sg.get("gap_ok") is False or sg.get("status") != "OPEN" or signal_key(sg) in sent:
            continue
        hh, mm = map(int, sg["entry_time"].split(":"))
        age = now_ist - now_ist.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if timedelta(0) <= age <= timedelta(minutes=MAX_AGE_MIN):
            out.append(sg)
    return sorted(out, key=lambda s: (s["entry_time"], s["symbol"]))


def check_history(sg: dict, df) -> tuple:
    """(previous-day volume ratio or None, CPR aligned True/False/None) from a long-history prepared frame."""
    day = df[df["date"].astype(str) == sg["date"]]
    bar = day[day["datetime"].dt.strftime("%H:%M") == sg["signal_time"]]
    if bar.empty:
        return None, None
    b = bar.iloc[-1]
    ratio = float(b["qf_prev_vol_ratio"])
    lv = [float(b[c]) for c in ("cpr_top", "cpr_bot", "wk_top", "wk_bot")]
    cpr = None
    if not any(np.isnan(lv)):
        c = float(b["close"])
        cpr = bool(c > lv[0] and c > lv[2]) if sg["side"] == "CE" else bool(c < lv[1] and c < lv[3])
    return (None if np.isnan(ratio) else ratio), cpr


def build_message(sg: dict, ratio, cpr, now_ist) -> str:
    icon = "\U0001F7E2" if sg["side"] == "CE" else "\U0001F534"
    risk, reward = abs(sg["entry_px"] - sg["sl_px"]), abs(sg["tp_px"] - sg["entry_px"])
    return "\n".join([
        f"{icon} <b>S2 STRONG: BUY {sg['side']} - {html.escape(sg['symbol'])}</b>",
        f"Setup: {html.escape(sg['setup'])} | Entry candle: {sg['entry_time']} IST",
        f"Spot entry: {sg['entry_px']} | SL: {sg['sl_px']} | Target: {sg['tp_px']} (1:{reward / max(risk, 0.01):.1f})",
        f"Volume filters: {'PASS' if ratio is not None else 'prev-day volume not checked'} | CPR: {'aligned' if cpr else 'not aligned' if cpr is False else 'n/a'}",
        f"Sent: {now_ist.strftime('%H:%M:%S')} IST",
    ])


def send_strong_s2(signals: list, now_ist, sent: set, load_history, send, prev_vol_max: float) -> int:
    """load_history(symbol, days) -> prepared frame (or empty); send(text) -> True when Telegram accepted it."""
    n = 0
    for sg in fresh_candidates(signals, now_ist, sent):
        key = signal_key(sg)
        try:
            df = load_history(sg["symbol"], HISTORY_DAYS)
            ratio, cpr = check_history(sg, df) if df is not None and not df.empty else (None, None)
        except Exception as e:
            print(f"[S2 ALERT WARN] {sg['symbol']} history: {e!r}")
            ratio, cpr = None, None
        if ratio is not None and prev_vol_max > 0 and ratio > prev_vol_max:
            print(f"[S2 ALERT] {sg['symbol']} {sg['entry_time']} dropped: prev-day volume {ratio:.2f}x")
            sent.add(key)
            continue
        if NEED_CPR and cpr is not True:
            sent.add(key)
            continue
        if send(build_message(sg, ratio, cpr, now_ist)):
            sent.add(key)                      # only after Telegram accepted it, so a failed send is retried next cycle
            n += 1
    print(f"[S2 ALERT] sent {n}")
    return n
