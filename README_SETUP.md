# CPR Swing Scanner Bundle v2 (All Signals + Live Pages JSON)

Copy these files into the matching paths in your `FNO-DUAL-STRATEGY-WEB` repo:

1. `cpr_swing_scanner.py` -> repo root (`cpr_swing_scanner.py`)
2. `.github/workflows/cpr-swing-scanner.yml` -> `.github/workflows/cpr-swing-scanner.yml`
3. `docs/cpr-swing-dashboard.html` -> `docs/cpr-swing-dashboard.html`

What was fixed in v2:
- Removed the hardcoded `Max Positions: 2` label; now displays all generated signals (`Showing: N Signals`).
- Workflow now copies `data/cpr_swing_scanner.json` into `docs/cpr_swing_scanner.json` so GitHub Pages can serve it directly.
- Dashboard fetches `./cpr_swing_scanner.json` from the same `docs/` folder (no more `404` / `embedded-fallback`).
- Keeps clean imports at the top of `cpr_swing_scanner.py` with no duplicate functions.

After pushing to `main`:
1. Confirm `DHAN_CLIENT_ID` and `DHAN_ACCESS_TOKEN` are set in **Settings -> Secrets and variables -> Actions**.
2. Go to **Actions -> CPR Swing Scanner (1-3D F&O) -> Run workflow**.
3. Hard-refresh `https://akilanravi.github.io/FNO-DUAL-STRATEGY-WEB/cpr-swing-dashboard.html` and check that `Source: dhan_live` appears.
