# CPR Swing Scanner v3.2

Copy these files into the repo (same paths): cpr_swing_scanner.py, requirements.txt, .github/workflows/cpr-swing-scanner.yml, docs/cpr-swing-dashboard.html, docs/index.html, data/events.json.
docs/index.html is your old page plus ONE new tab ("CPR Swing (1-3D)") - if you changed index.html after your last upload, apply only the 4 marked edits instead (see CHANGELOG).

1. Secrets DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN must exist (Settings > Secrets > Actions).
2. Actions > "CPR Swing Scanner (1-3D F&O) - Live" > Run workflow (mode once). Check the log line: scanned=203/203 and api={... fail: 0}.
3. Weekdays it starts itself 08:40 and 12:30 IST, scans after every 5-minute bar, builds the next-day watchlist after 15:35 and stops ~16:05.
4. Open docs/index.html > CPR Swing tab (or cpr-swing-dashboard.html directly).
5. Results/event dates: data/events.json as {"SYMBOL": "YYYY-MM-DD"}.
