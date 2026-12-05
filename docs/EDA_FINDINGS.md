# EDA Findings

Summary of `notebooks/01_data_quality.ipynb` and `notebooks/02_eda.ipynb`
(data as ingested 2026-12-05). Figures are in [`figures/`](figures/).

**Period discipline:** findings that could shape *model* choices come from the
training period only (2016-01-04 → 2021-12-31, 1,511 sessions). Data-quality
checks and the price-scale analysis for the metric decision use the full range
through 2026-10-02, because they fit nothing to the data.

---

## 1. Data quality: clean

- 2,703 sessions per ticker, 2016-01-04 → 2026-10-02. **No missing NYSE
  sessions**, no rows on non-trading days, no duplicates, no zero-volume
  days, no stale runs of unchanged prices (never two in a row).
- Extreme moves match real events, not data errors: e.g. the March 2020 COVID
  crash (XOM, FDS, JJSF), NVDA's earnings jumps (+30% 2016-11-11, +24%
  2023-05-25), HAE −36% on 2021-04-19 and ±30% earnings moves in 2025.

## 2. Splits: `close` is split-adjusted, and so is volume

- NVDA's 4:1 (2021-07-20) and 10:1 (2024-06-10) splits produce ordinary
  split-day returns (−0.9% and +0.7%), so `close` is continuous
  ([figure](figures/01_nvda_splits.png)).
- Median volume in the 20 sessions after each split *fell* (×0.51, ×0.69)
  instead of jumping ×4 / ×10, so **volume is split-adjusted too.** That
  matters for V2 (OHLCV).

## 3. ⚠️ Yahoo prices are back-adjusted, so history changes over time

- `adj_close / close` is ~1.0 at the latest date and drifts below 1 going
  back in time: XOM 0.63 at 2016-01-04, JJSF 0.82, FDS 0.89, NVDA 0.97. HAE
  pays no dividends (1.0) ([figure](figures/01_dividend_adjustment.png)).
- That's because Yahoo **back-adjusts**: every new dividend rescales *all*
  historical `adj_close` values, and every new split rescales all historical
  `close` values and volumes.

**Consequences:**

1. Re-ingesting later will legitimately change historical rows. The snapshot
   hash will change after the next dividend (and after any future split),
   even though nothing was "wrong".
2. **Experiments must read from the frozen snapshot file, not the live
   database.** M4 adds a `load_snapshot()` read path, and the runner records
   the snapshot hash with every run.
3. The snapshot is a local, gitignored file. Sharing it with CI, other
   machines, or a training cluster is a real artifact-storage problem. That
   is a natural reason to introduce MLflow artifacts / object storage later.
4. `close` (our target) only changes on a new split, which is rarer than
   dividends. That is one more reason to prefer it over `adj_close`.

## 4. Returns: heavy tails, volatility clustering

Training-period daily log returns:

| | NVDA | FDS | XOM | HAE | JJSF |
|---|---|---|---|---|---|
| Annualized vol | 47% | 26% | 29% | 41% | 29% |
| Excess kurtosis | 9.5 | 12.8 | 8.5 | **64.4** | 23.0 |
| Days beyond 3σ (normal ≈ 0.27%) | 1.2% | 1.9% | 1.3% | 1.7% | 2.0% |
| Worst day | −21% | −12% | −13% | **−45%** | −20% |

- **Tails are far heavier than normal:** 3σ days happen **4–7× more often**
  than a Gaussian predicts ([figure](figures/02_return_tails_train.png)).
  Gaussian prediction intervals will under-cover, especially at 95%.
  Quantile-based or empirical intervals should do better. Input for #11.
- **Volatility clusters:** the autocorrelation of |returns| is 0.21–0.37 at
  lag 1 and stays significant for weeks (XOM still 0.23 at lag 20), with the
  COVID regime clearly visible ([ACF](figures/02_acf_train.png),
  [rolling vol](figures/02_rolling_vol_train.png)). Uncertainty is partly
  predictable even if direction is not, so intervals should adapt to recent
  volatility.

## 5. Small but real short-term mean reversion

- Lag-1 autocorrelation of returns: JJSF −0.22, FDS −0.20, NVDA −0.11
  (95% noise band ±0.05). Ljung–Box rejects "no autocorrelation" for 4 of 5
  stocks; HAE is the exception (p = 0.53).
- Matching that, the spread of h-session returns grows **slower than √h**
  for JJSF (0.80 of the random-walk value at h=20), FDS (0.87) and NVDA
  (0.92). XOM and HAE track √h.
- Implications: ARIMA-type models may beat the naive forecast slightly at
  `t+1` for JJSF/FDS. Random-walk √h intervals would be ~10–20% too wide at
  `t+20` for those stocks. This is a training-period result and may not hold
  out of sample.

## 6. Prices are non-stationary, returns are stationary

- ADF on log price: p = 0.20–0.95 (cannot reject a unit root). ADF on log
  returns: p ≈ 0 for all five.
- Models should learn in **return / log-ratio space** (e.g. predict
  log(P(t+h)/P(t)), then convert back to price). This supports the plan for
  XGBoost's target representation. TimesFM, Kronos, and N-HiTS handle
  scaling internally.

## 7. Cross-stock correlation is moderate

Daily return correlations are 0.24–0.44 (highest XOM–JJSF 0.44, NVDA–FDS
0.42). There is some shared market factor, which makes a market index a
reasonable V3 candidate, but no pair is close to redundant.

## 8. Price scale: dollar errors are not comparable (input for #10)

The naive forecast `P̂(t+h) = P(t)` is the bar to beat
([figure](figures/02_naive_error_scale.png)):

| Naive t+1 | NVDA | FDS | XOM | HAE | JJSF |
|---|---|---|---|---|---|
| MAE $, train 2016–21 | 0.16 | 2.71 | 0.76 | 1.21 | 1.58 |
| MAE $, eval 2022–26 | **2.09** | **4.88** | 1.42 | 1.15 | 1.63 |
| MAPE %, train | 2.03 | 1.08 | 1.22 | 1.52 | 1.11 |
| MAPE %, eval | 2.40 | 1.34 | 1.27 | 1.58 | 1.25 |

- NVDA's dollar error grew **13×** from train to eval while its percentage
  error barely moved. In dollars, FDS (a ~$400 stock) looks "harder" than
  NVDA even though NVDA is far more volatile.
- So **dollar metrics cannot be averaged across stocks or compared across
  time.** Any MASE-style scaling with a dollar-based denominator computed on
  the training period inherits the same problem (NVDA's 2016–21 scale is
  tiny). Percentage or log-ratio errors stay comparable.
- Naive MAPE grows roughly like √h: 1.39% → 3.15% → 6.84% at t+1/5/20 in
  training (t+20/t+1 = 4.9 vs √20 = 4.5)
  ([figure](figures/02_naive_mape_by_horizon.png)).
- The evaluation period is somewhat more volatile than training (naive
  t+1 MAPE 1.57% vs 1.39%).

---

## Open questions for M3 (decisions #10 and #11)

1. **Error space:** percentage/log-ratio errors (comparable across stocks
   and time) vs dollar errors (interpretable per stock), or report both but
   aggregate only the scale-free one?
2. **Relative skill:** report every model relative to the naive baseline
   (e.g. skill = 1 − error/naive error) per horizon, so "does it beat the
   random walk" is the headline number?
3. **If MASE:** which scale denominator, given finding 8? An in-sample
   naive MAE in *log* space avoids the dollar problem.
4. **Intervals:** heavy tails (finding 4) argue for quantile/CRPS-style
   evaluation and checking calibration separately at central (50/80%) and
   tail (95%) levels.
5. **Point-only or Gaussian-interval models:** compare them as-is, or
   recalibrate them (e.g. conformal on past walk-forward residuals)?
