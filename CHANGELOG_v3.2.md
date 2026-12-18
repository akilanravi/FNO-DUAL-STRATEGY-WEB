# v3.2 (built on your v3.1 FIXED)

- Empty page fix: one shared rate limiter (<= ~3.5 requests/s, Dhan limit is ~5/s), retry with backoff, daily candles cached in memory (203 stocks fetched once per day, not every 5 minutes), today's daily bar rebuilt from 5m after close, and a failed/partial scan never overwrites the last good file (banner shows the error).
- Session states: pre-open / open / closed / weekend. After 15:35 (and on weekends) the watchlist is for the NEXT trading day (next weekday - exchange holidays are not known), built from today's high/low/close and the weekly CPR.
- data/cpr_swing_day_log.json: per day watchlist, confirmed entries (with option snapshot), and summary. Dashboard has a date selector.
- Entries less tight: alerts valid 3 bars (was 1), "do not chase" = price already ran 1R (was 1.5 x 5m ATR), Grade B (9/10, only RSI >50/<50 or ADX >18 short) at half risk.
- Option premium selection: ATM + nearest 4 ITM strikes, liquid only, delta closest to 0.65, GOOD/OK/AVOID rating, delta-based estimated premium SL/T1/T2. Chain is read only during market hours and cached (30 min, 2 min when a signal is ready).
- Old page: new "CPR Swing (1-3D)" tab in docs/index.html; S1/S2 live-feed badges on each stock (no Strategy 3).
