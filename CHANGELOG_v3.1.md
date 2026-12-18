# v3.1 changes

- Expire stale 5-minute confirmations instead of leaving them labelled `CONFIRMED`.
- Search breakout/retest patterns only within the current IST trading session.
- Keep historical candles for indicator warm-up, without using prior-day patterns as today's entries.
- Invalidate setups when a later completed candle closes back through the breakout level.
- Add a 1.5 x 5-minute ATR extension guard to prevent chasing.
- Only display actionable entry/SL/targets when the setup is fresh and all 10 checks pass.
- Add clearer card messaging for expired, invalidated, and incomplete setups.
- Include 1-hour Supertrend alignment in the 10-point 1-hour confirmation score.
- Add a requirements.txt so a clean GitHub Actions environment can install dependencies.
