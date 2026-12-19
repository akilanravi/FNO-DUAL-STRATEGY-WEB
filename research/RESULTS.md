# Indicator add / remove backtests - results (2026-12-18)

Data: your `data/cache_5m` 5-minute history (221 stocks + NIFTY/BANKNIFTY/FINNIFTY), 2025-12-18 to 2026-12-17, and the S1/S2 paper trades in `docs/data.json`.
Not advice. Everything below is a historical replay with no look-ahead, but it is one year of one market.

## 1. CPR Swing alone (371,440 logged candidates, 200 stocks, 2026-03 to 2026-12)
Rules replayed: weekly+daily CPR breakout, retest, confirmation, 10-point 5m checklist, 3-bar validity, room >= 1R, max 2 positions, SL beyond retest swing, T1 2R / T2 3R half each, max 3 days.
Results are in R (1R = the stop distance), costs 0.05% per side.

| | Trades | Win | SL hit | Net R | Expectancy | Max drawdown |
|---|---|---|---|---|---|---|
| Current rules (Grade A + B) | 912 | 34.2% | 59.3% | -168 | -0.184R | 173R |
| Grade A only | 746 | 35.0% | 58.0% | -127 | -0.171R | 148R |
| Drop the RSI condition (keep ADX) | 756 | 35.8% | 56.7% | -104 | -0.138R | 124R |
| Best exit set found (SL x1.0, T1 3R/T2 3R, 5 days) | 896 | 28.3% | 65.0% | -120 | -0.134R | 127R |

- **Remove one rule at a time** (11 rules + RSI/ADX grades): every rule that I removed made the result worse in drawdown or expectancy, except "EMA9 above EMA21 order" (-0.168R), "Stop < 3%" (no change) and RSI (-0.138R). None of them turns the strategy positive. So the rules are not the problem; they are doing their job.
- **Add one indicator on top** (29 indicators, 216 thresholds): 19 improved both halves of the year without worse drawdown or SL rate. Shuffling the indicator values gives about 3 per 96 tests (roughly 7 per 216), so most of those 19 are chance. Best ones: day return so far >= 2.7% (-0.07R), 5m candle range >= 1.2 ATR, daily ADX <= 34, EMA9-EMA21 gap. All still negative.
- **Stops and targets** (145 combinations: stop 1x/1.5x/2x, T1/T2, 1/3/5 days, break-even on/off): 42 beat the current exits in both halves. The best is still -0.134R. No exit set makes it profitable.
- **Walk-forward** (pick up to 3 filters on one half, score on the other): they looked great on the training half (+0.44R, +0.29R) and lost money on the test half (-0.27R, -0.62R). That is overfitting, so I did not adopt any of them.
- **Why it loses:** before costs the strategy makes +0.07R per trade. Costs eat 0.26R per trade because the median stop is only 0.44% of price, so 0.1% round trip cost is a big share of 1R. At 0.02% per side it is -0.03R; at zero cost it is +0.07R (first half -0.12R, second half +0.12R). Option premiums cost differently, which I cannot model.

**Verdict for CPR alone:** do not trade it live as it is, and no indicator I tried fixes it. Keep it as a watchlist / confirmation tool, which is how the page uses it.

## 2. Strategy 1 and Strategy 2: does an extra indicator help?
Measured on the last completed 5-minute bar before each real paper trade (S1 921 trades, S2 941; the first ~3 weeks lack daily history). Filters only drop trades. The engine's daily caps are not replayed. S1 and S2 take mostly the same stocks on the same days, so their results are not independent confirmation of each other.

200 filters per strategy were tried. 20 (S1) and 14 (S2) passed "better in both halves, drawdown not worse, SL rate not worse". Shuffled indicators pass about 5 per 96 tests (about 10 per 202), so S2's list is mostly chance and S1's only slightly above chance. I then tested a short list that showed up in BOTH strategies, with a day-by-day bootstrap on kept-vs-removed trades:

| Filter (applied to the trade bar) | S1 trades / net / SL / max DD | S2 trades / net / SL / max DD |
|---|---|---|
| None (current) | 921 / Rs 3,08,920 / 45.6% / Rs 62,670 | 941 / Rs 3,59,735 / 44.0% / Rs 80,770 |
| A: bar volume >= 0.5x its 20-bar average | 718 / 3,23,600 / 43.7% / 44,477 | 734 / 3,87,318 / 41.8% / 56,401 |
| A + D: also no entry before 09:30 | **614 / 3,22,602 / 42.7% / 39,017** | 677 / 3,99,816 / 41.1% / 59,199 |
| A + D + E: also previous-day volume <= 1.17x average | 505 / 2,85,833 / 42.4% / 44,203 | **556 / 4,02,432 / 40.5% / 46,708** |
| B: CPR aligned (the S1 + CPR tab) | 570 / 3,05,119 / 44.7% / 42,586 | 583 / 1,58,293 / 44.1% / 75,280 |
| A + B | 457 / 2,93,800 / 42.2% / 31,871 | 470 / 1,71,437 / 41.7% / 63,778 |

- **A (volume) helps both**: more profit, lower SL rate, lower drawdown; P(better) 0.97 for S1 and 0.98 for S2; better in both halves of the year for both.
- **E (previous-day volume)** helps S2 clearly (P 1.00) and S1 a little (P 0.94, CI touches zero).
- **D (09:30)** is weaker (CI includes zero) but adds to A in both.
- **B (CPR aligned)** helps S1 (P 0.99), hurts S2 (P 0.22). That matches the S1 + CPR / S2 + CPR tabs.
- **Walk-forward combos** (3 filters picked on half the year): in all four runs the test half had a higher profit per trade and lower drawdown than the unfiltered test half, but total profit fell because the combos kept only about 15% of trades and the chosen filters differed between folds. So I only trust the simple, repeated ones above, not the specific combos.

**Verdict for S1 / S2:** add A (volume) to both. Add D to S1 and D + E to S2 if you want fewer stop-outs and a smaller drawdown. For S1, CPR alignment (B) is also worth keeping; do not use it on S2.
These filters were chosen after looking at this year's data, so expect smaller gains going forward than shown. Paper trade them for 3-4 weeks (the page can show them as new tabs) before using real money.

## Files
`cpr_research_gen.py` (candidate log), `cpr_research_run.py` (remove rule / add filter), `cpr_research_exits.py` (stops and targets), `cpr_research_wf.py` (walk-forward), `s12_research.py` and `s12_confirm.py` (S1/S2), `results/` (all tables and logs). `candidates.parquet` is not committed (large; recreate with `python3 research/cpr_research_gen.py`).

## Stop / entry / trailing / timing (CPR Swing, net of 0.05%/side cost, early/late split 2026-05-11)
- Baseline (close entry, swing stop): n=912, -0.182R, 64.6% stops, DD 172.9R. Strict next-bar-open entry is worse: -0.237R.
- Level stop (farther of retest swing and broken daily TC/BC -/+ 0.1xATR5, open entry): n=419, -0.102R, 51.8% stops, DD 53.0R; better in both halves (early -0.162, late -0.087). ADOPTED.
- Break-even, T1-to-1R, ATR trailing, EMA21/Supertrend exits, shorter/longer holds: all worse or no better. NOT adopted.
- 10:30-13:00 window gave +0.034R but neighbouring windows flip negative -> treated as noise, NOT adopted.
- CPR Swing alone is still negative after costs: use as watchlist/confirmation, not a stand-alone live strategy. In-sample, not option-premium tested.

## CPR Swing alone re-priced on MODELLED option premium (research/cpr_option_replay.py)
No historical option premiums exist, so premium = Black-Scholes, realised-vol IV (engine formula), real monthly expiry (last Tuesday, rolled if <=3 days), 1% spread each side, engine's Indian charges, Rs 20,000 per trade. 458 strict-entry trades, Mar-Dec 2026.
- ATM (delta .50): -Rs 2.69L, win 30%, PF 0.80. ITM .65: -2.41L. ITM .75: -2.24L. IV x0.8: -0.98L. IV x1.2: -3.72L. No spread: -0.89L.
- Grade A only: -0.83L (PF 0.85); Grade B: -1.86L. CE and PE both negative. Early half -2.87L, late half +0.18L (PF 1.03) - not stable.
- "Multi-day exits are profitable" is selection by outcome (look-ahead), NOT a rule. Nothing adopted.
Conclusion: CPR alone does not make money in the underlying or in modelled premium. Keep as watchlist/confirmation. S1/S2 numbers already use the engine's premium model.

## CPR Swing converted to INTRADAY (exit 15:15, no overnight) - research/cpr_intraday_run.py, cpr_intraday_opt.py
Underlying P&L, Rs 1L capital, 0.5% risk: swing 1-3d -19,818 (458 trades) | intraday entry<=15:05 -26,622 (950) | entry<=14:00 -16,669 (687) | entry<=14:00 1R/2R -20,492 | entry<=11:30 1R/2R -14,129 (599).
Modelled option premium (Rs 20k/trade): swing ATM -2.69L | intraday entry<=15:05 -3.62L | entry<=14:00 -1.86L | entry<=11:30 1R/2R -1.55L (PF 0.86). Every variant negative; the late half (Jul-Dec) is worse than the early half for intraday.
Conclusion: intraday does not fix CPR Swing. Live scanner left as 1-3 day swing watchlist. Knobs INTRADAY_EXIT_MIN / ENTRY_LAST_MIN / T1R / T2R in cpr_swing_backtest.py default to the live swing rules.

## CPR Swing signals managed with Strategy 2's stop/target rules (research/cpr_s2_exits.py)
S2 rules replicated from the engine: stop = 2-bar swing -/+ 0.55xATR tightened x0.75 and capped at 0.50% (VWAP/Supertrend caps not replicated), tier target 0.45/0.55/0.70/0.85%, 1:1 RR break-even + 1.2xATR trail, 0.30% pre-target trail, post-target lock 50% + 1xATR trail, EOD 15:15, entries until 14:15. Same CPR entry signals.
- Underlying: 2,809 trades, win 26.6%, -Rs 79,125, DD Rs 79,400 (early -46.7k, late -32.5k). Entry<=11:30: -54,893. Fixed 0.70% target: -76,629. Entry<=15:05: -86,448.
- Modelled ATM premium (Rs 20k/trade): -Rs 15.2L, PF 0.51 (many more trades, each paying spread + charges).
Worse than CPR's own 1-3 day rules (-19.8k underlying). S2's exits work for S2's entries, not for CPR entries. Nothing adopted.

## Market filter: 3 indices vs SECTOR bias (research/cpr_sector_run.py)
Sector bias per date (live rule): CE sector = >=60% of its F&O stocks above daily EMA21 and sector 5-day return beats NIFTY; PE sector = <=40% and lagging; else neutral. Previous completed daily candle.
A index filter only (old): 458 trades -19,818, DD 22,940 | B no filter: -24,453 | C sector strict (side must equal sector): -25,157 | D sector blocks the opposite side only: 460 trades -16,075, DD 19,875 | E index+strict: -22,635 | F index+block: -23,304.
All within noise (about +-5k on ~450 trades); none is profitable. D adopted because the user wants sector-wise sides and it is no worse. Live scanner v3.4: indices are info only; a CE in a PE-sector (or PE in a CE-sector) is a hard reject.

## Good stocks for S2 (5 years, 2021-12 to 2026-12, 25,731 Strategy 2 signals; `s2_stock_pick.py`, `results/s2_signals.csv.gz`)
Average option P&L per signal (modelled premium, after charges, before bid/ask spread). Years oldest -> newest. About 60 splits were looked at, so single results can be luck.

| Signals | Count | Avg option P&L | By year |
|---|---|---|---|
| All | 25,731 | +1.66% | 1.26 / 1.65 / 1.75 / 2.10 / 1.58 |
| Sector 70%+ on the trade's side (stocks vs 21-day EMA, previous close) | 7,866 | +2.18% | 2.22 / 2.79 / 1.98 / 1.55 / 2.18 |
| **Sector 70%+ AND daily ATR < 3% (used on the page)** | 5,134 | **+2.60%** | 2.68 / 2.96 / 2.62 / 2.27 / 2.28 |
| Sector 70%+ but daily ATR >= 3.5% | 1,471 | +1.05% | 1.28 / 0.65 / 0.55 / 0.24 / 3.30 |
| Monthly breakout on the trade's side | 5,993 | +1.52% | 1.31 / 1.80 / 2.24 / 1.44 / 0.75 |
| Best fifth by the stock's own S2 result in the past year | 4,801 | +2.17% | 2.03 / 1.97 / 1.97 / 3.31 / 1.48 |

- Monthly breakouts do not help S2. Weekly breakouts help only a little (+1.87%).
- The rule was picked after seeing all 5 years: expect a smaller gain live.
- **Spread decides everything.** Average premium per trade is about Rs 17,250, so each 1% of bid/ask spread (buy + sell together) costs about Rs 172 per trade.

## Live setups (5 years, 218 stocks, 823,992 trades; `live_setups.py`, `live_setups_backtest.py`, 2026-12-19)
Rules were fixed before the run and not tuned. Option result per trade = modelled ATM premium (15 DTE intraday, 20 DTE swing) after charges and 1% spread.
All 7 intraday / scalping setups lost: -1.1% to -1.5% per trade, 95% range below zero, negative in every year. The stock itself moved only 0.00-0.04% in the trade's direction, less than the cost. "Good stocks" and "2 setups agree" did not fix it. PE was better than CE everywhere (ORB PE +0.35%, range -0.33 to +1.14, not proven).
Swing: EMA 20 pullback +3.9% (range 0.2 to 7.8; last year -0.2%) = best of nine, not proven; 20-day breakout 0.0%. Swing option results depend on the IV guess (IV = past 20-day movement).

**Option model warning.** `calc_atm_option_leg` in the engine uses clock time for decay but IV from market hours only, so decay is about 5x too small for intraday trades. Random prices show about +2% to +3% per trade with it. With decay on market time the 25,731 Strategy 2 signals average +0.1% before spread and -0.9% after a 1% spread, not +1.66%. Corrected in `scanner_engine_time_filtered.py` on 2026-12-19 (market-time decay, 15 DTE, 1% spread); rupee results in the sections above were made with the old model.

### Confirmations and the Strategy 2 stop shield on the live setups (2026-12-19, `live_setups_improve.py`)
10 versions of each setup: volume / Supertrend / RSI / pivot alone, all four, Strategy 2's break-even + trail, Strategy 2's full stop and target rules, and combinations. Picked on the oldest 3 years, confirmed on the latest 2.
Adopted: momentum -1.25% -> -0.97% (stop hit 56.6% -> 40.3%, win 41.7% -> 53.9%) and scalping -1.50% -> -1.26%, both with all four confirmations + full Strategy 2 stop rules. Still losing after costs.
Not adopted: ORB, ORB retest, EMA 9/15, pivot retest, yesterday high/low retest and both swing setups (better only in one period, or worse). The shield made EMA 9/15 and the EMA 20 pullback worse.

### S1 / S2 / S3 with the corrected option model (1 year to 2026-12-18, caps and entry-time blocklist as on the page)
S1 Rs -20,388 (926 trades), S2 Rs -21,992 (917), S3 Rs -95,198 (252). Before the correction: +4,36,851 / +5,27,043 / -1,28,421.

## Deep dive, trend holding and candlesticks (5 years, 2026-12-19; `deep_dive.py`, `candles_backtest.py`, `strict_check.py`)
- Same-day exits: 18 stop / trail versions on 10 strategies. Small gains only (S2 -0.9% -> about -0.1% with a 3 ATR stop + 6 ATR trail), none profitable. No pair or trio of strategies was positive; their days are positively correlated (0.16 to 0.64).
- Losers differ before entry mainly by market breadth, NIFTY direction and RSI strength. A model with all 24 indicators did not give a proven profit on the last 2 years with same-day exits.
- Holding up to 3 days (stop 1, trail 1.5 daily ATR) helps every strategy. Normal pricing: S2 +3.5%. STRICT pricing (5 min late, IV +10% on the highest of 3 estimates, 2% spread): S2 with NIFTY 0.3%+ and daily trend on its side +0.24% per trade (95% range -1.67 to +1.96), last 2 years -0.32%, random side -4.06%. The edge over random is real (last 2 years +4.1%, range 1.6 to 6.7); the profit is not proven. Live as "Trend ride".
- "Low ATR stock" and "range already used" filters looked strong for multi-day holds under normal pricing; "range used" vanished under strict pricing (an option price model effect), so neither is used.
- Candlesticks: 38 patterns x 4 timeframes, 4.85 million cases. 122 of 730 versions beat a random side in the last 2 years (luck: about 18), so patterns carry some information, but under strict pricing none has a proven profit. Best: two green gapping on 1-hour candles with volume, +0.34% (range -1.46 to +2.12). Ranking for the page = weaker of the two periods under strict pricing.

## Agreement of strategies (5 years; `agree_check.py`)
Hold up to 3 days, STRICT pricing, only with NIFTY 0.3%+ and the daily trend on the same side: 1 vote -1.9%, 5 votes +1.2%, 7 votes +2.3%, 8 votes (73%) +3.2% (range -0.5 to +7.0, 464 cases), 9 votes +7.1% (99 cases). Last 2 years +2.2%, but the last 12 months -0.75%. Best found, not proven.

## Eagle eye: every trade of 2 years (370,653 trades, 2024-12-19 to 2026-12-18; `eagle_eye.py`, trades on branch `eagle-data`)
- 2,032 condition checks, 42 good and 48 bad in both periods (luck: about 1.3 each).
- Bad: NIFTY 0.3%+ against the trade (3-day hold -7.0%), most stocks against the trade (-5.9%), the first hours after a wild day.
- Company result day: 3-day hold +2.9% on average but 39% right, median -21%; the model has no extra premium before results, so it is not used. The page warns instead.
- A strategy does not "belong" to a stock: rank match between periods 0.00 to 0.18. Weekday: no effect. PE better than CE on the same day in both years, both negative.
- A few winners carry the average: 3-day hold -4.0%, median -11.5%, -5.8% without the best 1%.

## Order flow and order blocks (5 years, 1,041,312 snapshots; `order_flow_backtest.py`)
Top 3 scores per side -2.7% same day, -3.9% for 3 days. Best of 38 versions: 4 checks + price at the zone + NIFTY + daily trend, 3 days -0.5% (range -2.1 to +1.3), 4.1 points better than the random side in the last 2 years (range 1.9 to 6.3). Some information, no profit. Shown as a market view, not as a signal.

## Data errors found and fixed (2026-12-19)
- Mock Saturday sessions (2022-02-05, 2022-04-09 and others) were in the 5-minute cache. Removed on the next fetch; Budget days 2025-02-01 and 2026-02-01 stay.
- Negative volumes (43 stocks, nearly all on 2022-04-09, IDEA also later: 4-byte overflow). Set to 0.
- Price history not adjusted: SIEMENS 2025-04-07, TMPV 2025-10-14 (demergers), BSE 2022-03-21 (looks like a bonus issue).

## Why Strategy 2 fell from +5.27 lakh to -0.29 lakh (1 year; `s2_model_split.py`, needs days.csv from branch `eagle-data`)
Same trades, one change at a time: 4.5 -> 15 days to expiry about -3.3 lakh (the old model always assumed a cheap, near-expiry option, which stock options only have in the last week of a month), market-time decay about -0.5 lakh, 1% bid/ask about -1.7 lakh.
Decay is small for this strategy (average hold 29 minutes): per trade Rs 271 before costs, decay Rs 58, bid/ask Rs 164, charges Rs 78. With each date's real days to the monthly expiry the year is -25,000 to +58,000, depending on the bid/ask assumption: about break-even.

## Strategy 1 and 2 on stocks with a small option bid/ask gap (`option_gap.py`, `gap_filter.py`, `gap_rules.py`, 2026-12-19)
- Gap list: ATM CE + PE quotes of Fri 2026-12-18 after the close (14 stocks at 2% or less). Past quotes do not exist, so today's list is used on the past. From the second market day the radar's own market-hours measurements replace it: the 15 smallest gaps, never above 1%, using earlier days only.
- The signals are NOT better on these stocks at the same cost (S1 every signal -145 vs -171 Rs per trade at 1%; S2 -74 vs -149, ranges overlap). The gain is the lower real cost and fewer trades.
- The old cap "5 trades per stock a year" used up all trades in the first months on a short list, which made the result look better than it was (S2 -1,016). Replaced by at most 2 trades a day and no yearly cap.
- Result at 1% gap cost, last year / 5 years: S1 -47,875 / -3.6 lakh (all stocks -56,281 / -6.3 lakh); S2 -2,004 / -0.81 lakh (all stocks -60,685 / -6.4 lakh). At 0.5%: S1 -15,658 / -1.9 lakh, S2 +22,259 / +0.37 lakh (per trade +26, range -66 to +131). S2 is about break-even at best, S1 still loses.
