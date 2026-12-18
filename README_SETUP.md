# CPR Swing Scanner v3 (matches CPR_Swing_Trading_Strategy.pdf, live)

Copy into your repo (same paths): `cpr_swing_scanner.py`, `.github/workflows/cpr-swing-scanner.yml`, `docs/cpr-swing-dashboard.html`, `data/events.json`.

1. Secrets `DHAN_CLIENT_ID` and `DHAN_ACCESS_TOKEN` must be set (Settings > Secrets and variables > Actions). Without them the scanner stops instead of publishing fake data.
2. Actions > "CPR Swing Scanner (1-3D F&O) - Live" > Run workflow (mode `once`) to test. On weekdays it starts itself at 08:40 and 12:30 IST and re-scans after every 5-minute bar until 15:35 IST.
3. Open `https://akilanravi.github.io/FNO-DUAL-STRATEGY-WEB/cpr-swing-dashboard.html` (page auto-refreshes every 30 s, shows a red banner if data is stale).
4. Results / events: put `{"SYMBOL": "YYYY-MM-DD"}` in `data/events.json`; those stocks are rejected within 4 days of the date.

Offline replay test: `python cpr_swing_scanner.py --source cache --universe universe.json --asof "2026-12-17 11:15"`.
