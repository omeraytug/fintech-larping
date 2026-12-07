# Kronos-base zero-shot results (V1, M8)

Kronos-base, run zero-shot on the same walk-forward as the other models and
scored by the same code against the same naive run (`BASELINE_RESULTS.md`).

**How to reproduce:**

```bash
uv sync --group kronos  # torch + Kronos's dependencies (Linux + NVIDIA GPU)
make backtest-kronos    # fetches the pinned checkpoints, then the backtest
make report-v1          # all V1 models; tables to data/reports/V1/
make report-v1-clean    # origins from 2024-07-01: Kronos's headline (spec §7)
```

**Setup** (fixed before the run, V1 spec §3; amended once, see the changelog):

| Item | Value |
|---|---|
| Checkpoint | `NeoQuasar/Kronos-base` at revision `2b554741`, tokenizer `NeoQuasar/Kronos-Tokenizer-base` at `0e011738`; 102.3M parameters. Authors' inference code vendored unmodified at `67b630e6`. |
| Input | Open/high/low/close as raw prices, z-scored per context by the predictor. Volume zero-filled. Same information set (V1) as the other models, plus the intraday range. |
| Context | The last **40 sessions**, the daily lookback of the paper's forecasting evaluation (Table 8). |
| Sampling | Temperature 1, no top-k / top-p truncation, **200 paths** per origin, seeded by the context's sha256. |
| Quantiles | Empirical quantiles of the 200 sampled closes at each horizon (spec §4 sample rule). The paths are stored as Parquet. |
| Run | Backtest run 6, code `ece73b5`, 117,300 forecasts, 0 crossed quantiles, 0 non-positive samples. |

**How to read the numbers:** as in `BASELINE_RESULTS.md`.
- Errors are `100·ln(forecast/actual)`.
- *Relative* means model ÷ naive; below 1 is better.
- Brackets give the 95% paired block-bootstrap interval.
- \* means the interval lies entirely below 1.

**Which period is the headline.** Kronos's pretraining data covers US
stocks to mid-2024 (spec §7). The headline therefore scores only origins on
or after **2024-07-01** (547 of 1,173 origins per stock), and every model is scored on
those same origins. Full-period numbers are given too; they overlap the
pretraining data.

## 1. Headline: clearly worse than the random walk, on every metric

Relative MAE, origins from 2024-07-01 (geometric mean of the 5 stocks):

| model | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| drift | 0.999 [0.998, 1.001] | 1.000 [0.994, 1.007] | 1.005 [0.969, 1.038] | 1.002 [0.981, 1.021] |
| arima | 1.004 [0.999, 1.011] | 1.001 [0.995, 1.008] | 1.007 [0.974, 1.037] | 1.005 [0.985, 1.020] |
| timesfm3 | 1.003 [0.998, 1.010] | 1.011 [0.999, 1.026] | 1.038 [0.993, 1.075] | 1.024 [0.998, 1.046] |
| kronos-base | **1.076 [1.051, 1.104]** | **1.087 [1.030, 1.149]** | **1.187 [1.079, 1.304]** | **1.132 [1.053, 1.209]** |

Relative CRPS, same origins:

| model | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| drift | 1.000 [0.999, 1.001] | 1.002 [0.997, 1.006] | 1.006 [0.985, 1.022] | 1.004 [0.991, 1.013] |
| arima | 1.004 [0.998, 1.010] | 1.004 [0.997, 1.011] | 1.009 [0.988, 1.026] | 1.008 [0.995, 1.017] |
| timesfm3 | 0.983 [0.972, 0.993] \* | 0.998 [0.982, 1.014] | 1.038 [1.004, 1.070] | 1.019 [0.994, 1.043] |
| kronos-base | **1.120 [1.091, 1.147]** | **1.280 [1.196, 1.380]** | **1.661 [1.494, 1.829]** | **1.471 [1.347, 1.600]** |

- **Kronos-base loses to naive at every horizon, on both metrics, and every
  interval excludes 1.** Its median is 8–19% worse than "no change". Its
  distribution is 12% worse at h1 and 66% worse at h20.
- It is the worst V1 model by a wide margin. The other models stay within a
  few percent of naive.
- Over the full period the picture is the same: relative MAE 1.059 / 1.099 /
  1.167 / 1.131 and relative CRPS 1.105 / 1.291 / 1.639 / 1.479 (h1 / h5 /
  h20 / h1–20).

Relative MAE per stock, origins from 2024-07-01:

| stock | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| FDS | 1.080 | 1.135 | 1.224 | 1.153 |
| HAE | **1.146** | **1.160** | **1.303** | **1.233** |
| JJSF | 1.050 | 1.060 | 1.108 | 1.085 |
| NVDA | 1.021 | 1.005 | 1.193 | 1.089 |
| XOM | 1.089 | 1.085 | 1.120 | 1.108 |

Every stock is worse than naive over all horizons. The loss is not an
average bias: Kronos's mean h20 error is +0.17 log %, against naive's
+0.02. Section 3 shows where it comes from.

## 2. Uncertainty: far too narrow, and narrower the further out

Coverage, mean of 5 stocks, all horizons, origins from 2024-07-01 (nominal
values in brackets):

| model | 50% | 80% | 90% | 95% | below q0.025 [2.5%] | above q0.975 [2.5%] | 80% width | 95% width |
|---|---|---|---|---|---|---|---|---|
| naive | 0.55 | 0.81 | 0.89 | 0.93 | 4.0% | 2.8% | 17.2 | 26.3 |
| timesfm3 | 0.48 | 0.77 | 0.86 | 0.91 | 5.5% | 3.3% | 16.1 | 25.2 |
| kronos-base | **0.24** | **0.43** | **0.53** | **0.59** | **18.8%** | **21.9%** | 7.6 | 12.0 |

By horizon (80% interval):

| | h1 | h5 | h20 |
|---|---|---|---|
| kronos-base coverage | 0.61 | 0.51 | 0.31 |
| kronos-base width | 3.6 | 6.9 | 8.9 |
| naive width | 5.6 | 12.5 | 24.9 |

All of these levels are Kronos's own: no mapping rule is involved. The
mechanism figures below use all origins; the clean period gives the same
picture.

- **The intervals barely widen with the horizon.** From h1 to h20 Kronos's
  80% width grows 2.5×. A random walk's grows √20 ≈ 4.5×, naive's does so by
  construction, and TimesFM's grows 5.0×. At h20 the 80% interval is a third
  as wide as naive's and covers 31% of outcomes.
- **The width is scaled by the context's price range, not by volatility.**
  Across origins, the h20 width correlates 0.87 with the standard deviation
  of the 40 context closes, and 0.48 with the realized volatility of the
  last 20 daily returns. That standard deviation is the unit the predictor
  z-scores the context in. It is large after a trend and small in a sideways
  market, which is unrelated to how much the price will move next.
- **The narrowness is the main failure, not the location.** Re-centring each
  interval on the last close, which removes the median's moves, raises h20
  coverage only from 0.32 to 0.38.
- At h1 the width does follow recent volatility (correlation 0.61 with the
  20-day return volatility, like TimesFM's 0.63). Even there the intervals
  are too narrow, and h1 CRPS is 12% worse than naive.

## 3. Where the point loss comes from: a strong pull toward the 40-session mean

Spec §5.4 regresses each model's predicted move on `z_t`, the last close's
z-score within the 40 sessions up to the origin. The realized move gets the
same regression and is the benchmark. Slopes are in log % per unit of z.
ALL is the mean of the five stocks. Origins are from 2024-07-01:

| model | h1 | h5 | h20 | Spearman h20 |
|---|---|---|---|---|
| realized | −0.05 [−0.13, +0.01] | −0.26 [−0.62, +0.03] | −0.49 [−1.42, +0.41] | −0.08 |
| drift | +0.00 | +0.01 | +0.03 | +0.27 |
| arima | −0.03 | −0.02 | −0.04 | −0.10 |
| timesfm3 | −0.02 | −0.11 | −0.35 [−0.44, −0.23] | −0.35 |
| kronos-base | **−0.41 [−0.46, −0.35]** | **−1.82 [−1.99, −1.64]** | **−4.38 [−4.66, −4.03]** | **−0.96** |

- **Kronos's 20-day forecast is almost entirely a function of z.** Its
  Spearman correlation with z is −0.96 at h20, and every stock is between
  −0.95 and −0.97. A close 2 standard deviations above its 40-session mean
  gets a predicted 20-day move of about −8.8%.
- **The realized pull is roughly a tenth of that.** The realized h20 slope is
  −0.49, and its interval includes zero. These stocks revert a little over
  20 days (`EDA_FINDINGS.md` §5), so a pull is not in itself wrong. Kronos's
  pull is about 9× too strong. Over all origins, z explains 78% of the
  variance of its h20 median.
- The pull is there for every stock. Its h20 slope ranges from −3.05 (XOM)
  to −5.69 (HAE), the stock with the largest MAE loss. TimesFM shows the
  same direction at about a twelfth of the strength.
- Full-period numbers are almost identical: Kronos −0.37 / −1.72 / −4.32
  against realized −0.02 / −0.14 / −0.53.

This is the behaviour the M8 amendment found with 256–512-session contexts,
where it pushed some quantiles below zero (spec changelog). With 40 sessions
the forecasts are well-formed but the pull remains: it acts in z-score
space, and this section shows it is far stronger than what the stocks do.
Why the model behaves this way is not established. One hypothesis, untested
here: if pretraining z-scored each window over the context *and* the
forecast sessions (the open question in
[#307](https://github.com/shiyu-coder/Kronos/issues/307), spec §7), the
model only ever saw futures that stay inside the window's normalized range.
It would then learn to pull toward the window's mean and to keep its spread
small in z units. That matches both §2 and §3. M9's fine-tuning normalizes
over the context only, so it tests this directly.

## 4. Leakage and sanity review

A loss this large is not the "too good" pattern of leakage, but the same
checks were run:

- **Stored forecasts come from data up to the origin only.** At four origins
  (NVDA 2022-03-15, XOM 2024-11-12, HAE 2025-06-02, JJSF 2026-02-10), the 200
  stored paths were recomputed on the GPU from rows up to the origin and
  were bit-identical. Changing every row after a date leaves earlier
  forecasts unchanged (unit tests with a fake backend, and
  `make test-kronos` with the real checkpoint).
- **Alignment.** Target dates are the next 20 XNYS sessions (checked at 300
  origins). Each stored median equals the median of the stored paths.
- **Sample rule.** 0 non-positive sampled prices. Quantiles cannot cross. Tied
  neighbouring quantiles, a side effect of discrete tokens, occur in 0.6% of
  rows. A typical (median) row has 200 distinct values among its 200 paths.
- **Monte-Carlo handicap.** With 200 paths, quantile noise inflates the
  9-level CRPS by about 1.2% (spec §3). That is negligible against a 47%
  loss.
- **Memorization (spec §7).** Relative MAE over all horizons is **1.111 for
  origins before 2024-07-01 and 1.132 after**. That is not a meaningful
  difference.
  - There is one memorization-like signal. The part of Kronos's median that
    z does not explain correlates **+0.15** with the next day's realized
    move for origins before the cutoff, and **+0.01** after it (h5: +0.18,
    then +0.04). Before the cutoff it is positive for 4 of 5 stocks; after
    it, only NVDA keeps it.
  - That is the pattern memorized prices would leave. A change of market
    regime could leave it too. It is the reason the headline uses origins
    after the cutoff.
  - It does not change the result: the pull dominates the errors in both
    periods.

## 5. By period

Full period, by target year (all horizons):

| target year | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|
| relative MAE | 1.098 | 1.034 | 1.149 | 1.181 | 1.107 |
| relative CRPS | 1.451 | 1.212 | 1.511 | 1.529 | 1.445 |

- Kronos loses to naive in every year.
- 2023, the calm year after 2022's turbulence, is its least bad year, as it
  was TimesFM's best.
- 2025 is its worst year, as it was TimesFM's.
- In the clean report, the 2024 column covers only targets in the second
  half of 2024: relative MAE 1.003, CRPS 1.218.

## 6. Cost

On the canonical machine (Pop!_OS 22.04, Intel Core i7-14700KF, 32 GB RAM,
RTX 4080 SUPER, CUDA 13.2, torch 2.15.0). Times are for one complete backtest
of 117,300 forecasts:

| model | hardware | fits | wall time | relative to naive |
|---|---|---|---|---|
| naive | CPU | 5 | 12.5 s | 1× |
| arima | CPU | 295 | 99.2 s | 8× |
| timesfm3 | GPU | 5 | 816.6 s | 65× |
| kronos-base | GPU | 5 | **18,627 s (5 h 10 min)**, recorded | ≈ 1,500× |
| kronos-base | GPU | 5 | ≈ 15,760 s (4 h 23 min), without the shared period | ≈ 1,270× |

- **The recorded time is inflated.** For 1,373 origins (FDS's last 573 and
  XOM's first 800, 22:55–00:42 UTC), another training job shared the GPU.
  Those chunks ran at 3.3–5.3 s per origin, against 2.6–2.9 s for the rest
  of the run.
- The second row replaces the slowed chunks with the run's median speed of
  2.73 s per origin, measured from the stored chunks' timestamps. That
  matches the ~5 h synthetic-data benchmark in spec §3. The database keeps
  the recorded figure.
- **Why it is expensive.** Each origin samples 200 paths, batched, over 20
  sequential steps. Kronos has no KV cache, so every step reruns the
  transformer over the whole 40–59-token sequence of all 200 paths.
  TimesFM needs one forward pass of two series per origin.
- The 5 "fits" only load the weights; nothing is trained. Downloading the
  checkpoints is excluded, because `make backtest-kronos` fetches them first.

## 7. Configuration history

The first configuration, Kronos-small with a 512-session context, failed at
run time. In backtest run 5, at NVDA origin 2023-04-11, the 2.5% quantile at
h = 20 was ≤ 0, which the runner rejects.

A diagnostic looked only at forecast shapes, never at realized prices or
scores. It found the pull toward the context mean described in §3. With long
contexts on a trending stock, the pull became large in price: for example,
NVDA's 20-day median was at 0.5–0.66× the last close.

The spec was amended before any Kronos-base forecast existed (changelog,
"M8 amendment"):
- Context: the authors' published daily lookback of 40 sessions, instead of
  the 512 capacity limit.
- Checkpoint: Kronos-base, which a 40-session context makes affordable.

No context length was chosen by its results. Run 5's 300 NVDA forecasts stay
in the database marked `failed` and are never scored.

This run shows that the amendment fixed the failure but not the behaviour
behind it. The pull is smaller in price, yet it is still the main source of
error.

## 8. What this means for the next models

- **A financial foundation model, zero-shot, is the worst V1 model.**
  Kronos-base's point and distribution forecasts are both clearly worse than
  the random walk. The random walk still stands.
- **Two concrete defects for M9 to address:**
  1. a pull toward the 40-session mean about 9× stronger than what the
     stocks show (§3);
  2. intervals scaled by the context's price range instead of by
     volatility, which become far too narrow at longer horizons (§2).
- **Fine-tuning (M9) is the direct test of whether these are fixable.** It
  trains the predictor on these stocks' 40 + 20-session windows, with the
  loss on the 20 forecast sessions only. Its results use the same §5.4
  diagnostic, so a reduced pull and wider h20 intervals would show up there
  first.
- **The memorization caveat carries over to M9.** It starts from the same
  pretrained weights, so its headline also uses origins from 2024-07-01.
