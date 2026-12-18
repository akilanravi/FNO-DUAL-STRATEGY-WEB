# CPR Swing Scanner v3.1 — freshness fix

Standalone GitHub Actions + GitHub Pages scanner for NSE F&O underlying stocks.
Strategy flow: Weekly CPR → Daily CPR → completed 1-hour trend confirmation → completed 5-minute entry setup.
Holding horizon: 1–3 trading days. Manual trading only; this project does not place orders.

## Files to copy
Copy these paths into your target repository, preserving the folder structure:
- `cpr_swing_scanner.py`
- `requirements.txt`
- `.github/workflows/cpr-swing-scanner.yml`
- `docs/cpr-swing-dashboard.html`
- `data/events.json`

The workflow also expects the target repository to have GitHub Pages enabled from the `main` branch `/docs` folder (or adjust the Pages source to your repo's setup).

## Setup
1. In GitHub, open **Settings → Secrets and variables → Actions**.
2. Add `DHAN_CLIENT_ID` and `DHAN_ACCESS_TOKEN` as Actions secrets.
3. Enable GitHub Actions and GitHub Pages.
4. Run **Actions → CPR Swing Scanner (1-3D F&O) - Live → Run workflow**, selecting `once` for a first test.
5. Open your Pages URL ending in `/cpr-swing-dashboard.html`.

Never commit Dhan credentials into source files, workflow YAML, or JSON.

## Confirmation-candle fix in v3.1
- 5-minute pattern detection is restricted to the current IST trading session. A yesterday's or older breakout/retest cannot remain displayed as today's signal.
- Indicator calculations still use recent historical 5-minute candles for stable EMA/RSI/ADX/Supertrend values.
- A setup expires after more than one completed 5-minute candle since confirmation. Expired setups display `EXPIRED - DO NOT CHASE`, do not show an entry/SL/target as actionable, and cannot become READY.
- A setup is invalidated if a later completed candle closes back through its breakout level.
- A fresh setup is rejected if price has already extended more than 1.5 recent 5-minute ATR from the confirmation close.
- 5-minute candles are filtered to completed bars by the Dhan data provider. Dhan candle timestamps represent candle start time; the candle is considered complete only after its interval ends.
- The 1-hour score now includes Supertrend alignment (10-point score: structure 3, RSI 2, ADX 2, volume 1, Supertrend 2).

## Results / event filter
Add known earnings or event dates to `data/events.json` as:
```json
{"SYMBOL": "YYYY-MM-DD"}
```
The scanner rejects symbols within its configured event window.

## Important limitations
- The scanner ranks underlying shares and computes underlying-price entries/stops/targets. It does not backtest historical option premiums or guarantee option fills.
- Option-chain liquidity is a snapshot and may change rapidly.
- Verify the latest candle timestamp, contract expiry, spread, lot size, and risk before placing any manual order.
- Start with a small scan universe / paper trading. API limits and GitHub Actions runtime constraints apply.
