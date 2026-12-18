# Fintech Larper — Build Roadmap

Milestones for building V1. Each milestone ships as one or more small
feature-branch PRs that pass `make check` in CI.

Key design rule: models write **raw forecasts** (point + a dense set of
quantiles per model × ticker × origin × horizon) to storage. Metrics are
computed afterwards from stored forecasts, so modeling can proceed before
metric decisions are final and metric changes never require re-running models.

## M0 — Repo foundation

- [x] Move project description into `docs/`
- [x] Rewrite README
- [x] `src/` package layout (`fintech_larper`), build backend
- [x] pytest + `make test`; `make check` = lint + format + tests
- [x] CI runs `make check`
- [x] This roadmap

## M1 — Data layer: yfinance → validation → PostgreSQL

- [x] `docker-compose.yml` with Postgres (first use of Docker), `.env.example`
- [x] `make db-up` / `db-down` / `db-shell` / `db-init`
- [x] Config (tickers, date boundaries) as single source of truth
- [x] Schema: `tickers`, `daily_bars`, `ingestion_runs`, `forecasts`
- [x] Idempotent ingestion (upsert) + `ingestion_runs` audit rows
- [x] Validators (from `scripts/validate_yfinance.py`) + XNYS session-gap check
- [x] `load_bars()` — the only read path for ML code
- [x] Unit tests (validators, mocked ingestion) + Postgres integration tests in CI
- [x] Frozen data snapshot + checksum for reproducibility (see `DATA.md`)

## M2 — EDA (Jupyter notebooks)

- [x] `01_data_quality.ipynb` — coverage, gaps, splits, dividends
- [x] `02_eda.ipynb` — returns, volatility, ACF/PACF, scale differences
- [x] `docs/EDA_FINDINGS.md`

## M3 — Decisions #10, #11, #12 (decided together)

- [x] #10 point metrics and cross-stock aggregation
- [x] #11 uncertainty representation, levels, and metrics
- [x] #12 `docs/V1_EXPERIMENT_SPEC.md` (origins, leakage review, refit cadence)

## M4 — Evaluation framework + baselines

- [x] Forecast-origin and refit-schedule generation (daily origins,
      refits every 20 / 240 sessions — `V1_EXPERIMENT_SPEC.md` §3)
- [x] `load_snapshot()` read path; runs read the frozen snapshot and record
      its hash (Yahoo back-adjusts history — see `EDA_FINDINGS.md` §3)
- [x] Expanding walk-forward splitter with leakage guard tests
- [x] `Forecaster` interface + resumable runner writing to `forecasts`
- [x] Naive, Drift, AutoARIMA (statsforecast), 9 quantiles each

## M5 — Metrics + first results report

- [x] Metrics module per `V1_EXPERIMENT_SPEC.md` §5 with unit tests
- [x] Paired moving-block bootstrap CIs
- [x] Report tables (`make report-baselines`) + `03_baseline_results.ipynb`
- [x] First results: `BASELINE_RESULTS.md` (nothing beats the random walk)

## M6 — MLflow experiment tracking

- [x] MLflow server in Docker Compose (custom image, PostgreSQL backend store,
      proxied artifacts) — `make mlflow-up`, see `TRACKING.md`
- [x] Backtests logged: params, config, snapshot hash, git SHA, per-ticker
      progress, cost
- [x] Reports logged: tables as artifacts, one child run per model with the
      §5 metrics and bootstrap intervals
- [x] CI job that builds the image and tests against the real server

## M7 — TimesFM-3 zero-shot

- [x] Baselines re-run on the canonical Linux GPU machine; cross-machine note in `BASELINE_RESULTS.md`
- [x] Spec: zero-shot configuration rule, a mapping rule for models with non-standard quantile levels, TimesFM-3 pretraining record (committed before the run)
- [x] Optional `torch` / `timesfm` dependency groups; the Mac and CI run without them
- [x] `TimesFM3Forecaster`: pinned checkpoint, log close, full context, native deciles stored next to the 9 mapped levels
- [x] GPU hardware in the run record; cost table in the report (`make report-v1`)
- [x] Results and leakage review: `TIMESFM3_RESULTS.md` (no point skill; small h1 CRPS edge from volatility adaptation)

## M8 — Kronos zero-shot

- [x] Review fixes from M7 (device threading, partial-run flag in the cost table, merge test)
- [x] Kronos inference code vendored unmodified at a pinned commit (sha256-checked); `kronos` dependency group
- [x] Sample-based models in the runner: empirical quantiles, sampled paths stored as Parquet and in MLflow
- [x] Resumable long runs: forecasts stored every 50 origins; interrupted runs are marked failed
- [x] `report --origins-from` for the clean period after a pretraining cutoff (`make report-v1-clean`)
- [x] Spec: Kronos zero-shot configuration, sample rule, pretraining record (committed before the run)
- [x] Spec amendment after the first run failed: authors' daily lookback (40 bars) instead of the 512 capacity limit, Kronos-base instead of small
- [x] Spec §5.4 pull-toward-the-mean diagnostic in `report` for every model (`pull.csv`)
- [x] Backtest (run 6), results and leakage review: `KRONOS_RESULTS.md` (worse than naive everywhere; a pull toward the 40-session mean ~9× the realized one, intervals far too narrow)

## M9 — Kronos fine-tuned (leakage-safe)

- [x] Spec: Kronos fine-tuned configuration and the inner-validation grid (committed before any fine-tuning)
- [x] Runner: pooled models, fit once per refit date on every stock's history up to that date
- [x] Fine-tuning code on the unmodified vendored classes; weights cached per refit and hashed
- [x] Inner validation (data ≤ 2021-12-31); selected learning rate and steps recorded in the spec
- [x] Backtest (run 7), results and leakage review: `KRONOS_FT_RESULTS.md` (pull toward the mean and too-narrow long-horizon intervals fixed; level with naive on MAE, CRPS 1.05; pre-cutoff edge flagged as possible memorization)

## M10 — XGBoost + N-HiTS

- [x] Review fixes from M9: shared model cache (`models/cache.py`) with a clear error for a missing or altered file; the Kronos-ft validation resumes only on the same commit and snapshot
- [x] Spec: XGBoost configuration and the inner-validation grid (committed before any XGBoost training)
- [x] `XGBoostForecaster`: pooled, one multi-quantile booster per horizon, volatility-scaled target, 19 scale-free OHLC features; boosters cached per refit and hashed
- [x] XGBoost inner validation (data ≤ 2021-12-31); selected tree settings recorded in the spec
- [x] Backtest (run 8), results and leakage review: `XGBOOST_RESULTS.md` (level with naive on MAE; best V1 CRPS, beating naive at h1 and h5; the only model with calibrated 95% tails)
- [x] Review fixes from the XGBoost PR: the inner-validation record is never overwritten; a cache record must list every booster; direct tests for the cache and the validation CLI
- [x] Spec: `naive-vol60` baseline, naive with intervals from the last 60 sessions' volatility (committed before its run)
- [x] `naive-vol60` backtest (run 9) and results: `NAIVE_VOL60_RESULTS.md` (matches XGBoost's CRPS over all horizons, 0.994 vs 0.993; XGBoost still beats it at h1 and h5)
- [ ] Spec: N-HiTS configuration (committed before any N-HiTS training)
- [ ] N-HiTS model, inner validation, backtest, results

  Deferred (2026-12-08): N-HiTS is another price-only model, and every V1 model so far is level with naive on MAE. The next steps target what moved the results: interval quality first, then new inputs (V2/V3).

(Likely introduce a Dockerfile for the experiment runtime around here.)

## M11 — V1 results write-up, then V2 (OHLCV)

- [x] V2 spec (`V2_EXPERIMENT_SPEC.md`), XGBoost first: V1 plus 3 volume features, V1's tree settings, paired against XGBoost V1 (committed before any V2 training)
- [x] Report: a baseline from another input version (`report --baseline-input-version`)
- [x] XGBoost V2 inner check, backtest (run 12) and results: `XGBOOST_V2_RESULTS.md` (volume changes nothing that matters: CRPS 0.9992 against XGBoost V1 over all horizons, median unchanged)
- [x] V3 data: S&P 500 and VIX series and past earnings release times, validated and frozen in their own snapshots (`DATA.md`); earnings dates are announced only 15–21 sessions ahead, so models may use past events only
- [x] V3 spec (`V3_EXPERIMENT_SPEC.md`), XGBoost first: V2 plus 8 market (S&P 500, VIX) and 2 earnings-timing features, V1's tree settings, paired against XGBoost V2 (committed before any V3 training)
- [x] V3 pipeline: inputs built from the three verified snapshots (`data/inputs.py`), with a test that recomputes the earnings columns with the events cut at each session; XGBoost's market and earnings features; the earnings-window split in `report --earnings-windows`; feature-group gain shares in `xgboost-gain`
- [x] XGBoost V3 inner check, backtest (run 15) and results: `XGBOOST_V3_RESULTS.md` (CRPS 0.992 against XGBoost V2 over all horizons, almost all of it in windows with an earnings release, 5–6% there at h1 and h5; no separate effect of the market features measured; first model to beat naive on CRPS over all horizons, 0.983 over all origins, not significant from 2024-07-01; median unchanged)
- [x] Volatility baselines spec (`VOL_BASELINES_SPEC.md`): four earnings-jump baselines, no trained trees, median at the last close (committed before their runs)
- [x] Volatility baselines inner check, backtest (runs 16–19) and results: `VOL_BASELINES_RESULTS.md` (`cc60-earn` beats `naive-vol60` by 2.8% CRPS over all horizons and XGBoost V3 by 1.8%; 19% at h1 in release windows; GK, HAR and GARCH add nothing over it)
- [x] Combination and recalibration spec (`COMBINATION_SPEC.md`) and code: `combo-3` quantile average, ACI recalibration (committed before any derived forecast)
- [x] TimesFM-3 under V3 (run 20, identical to V1's run 4), combination and recalibration backtests (runs 21–25) and results: `COMBINATION_RESULTS.md` (`combo-3` beats XGBoost V3 and TimesFM-3 but not `cc60-earn`, 1.007 over all horizons: it dilutes the earnings jump; ACI fixes coverage but changes CRPS by at most 0.5%)
- [x] V1 results write-up: `V1_RESULTS.md` (no model beats naive on the median; CRPS beats it only at h1 and h5, by XGBoost and TimesFM-3, and over all horizons XGBoost's 0.992 matches `naive-vol60`'s 0.993, so the edge is the volatility scaling; fine-tuning fixes Kronos's pull toward the mean but not its loss)
- [x] XGBoost with the earnings treatment spec (`XGBOOST_EARN_SPEC.md`) and code: `xgboost-earn`, XGBoost V3 with its target scaled by `cc60-earn`'s h-session std and two jump features, training rows from 8 past events (committed before any 2022+ run)
- [x] `xgboost-earn` inner check, backtest (run 26) and results: `XGBOOST_EARN_RESULTS.md` (beats `cc60-earn` at h1 only, 0.991, in and outside release windows; level over all horizons, 1.004, so `cc60-earn` stays the bar; against XGBoost V3 17% better at h1 in release windows and 1.4% over all horizons; median unchanged)
- [x] `xgboost-earn` with the early training rows spec (`XGBOOST_EARN_EARLY_SPEC.md`) and code: `xgboost-earn-early`, `xgboost-earn` plus the 2016–2017 rows whose window cannot hold a release, scaled by `σᶜ√h` (committed before any 2022+ run)
- [x] `xgboost-earn-early` inner check, backtest (run 27) and results: `XGBOOST_EARN_EARLY_RESULTS.md` (level with `xgboost-earn` at every horizon, 1.000 over h1–20, despite a 2.7% gain on the inner split; `xgboost-earn` stays as it is)
- [x] Pooling spec (`POOL_SPEC.md`): `xgboost-earn-pool` and `mlp-earn-pool`, trained on the five stocks plus about 500 US stocks drawn from the S&P 1500 holdings of 2021-12-31 (SEC N-PORT filings of IVV, IJH, IJR), forecasting only the five (committed before any fetch or code)
- [ ] Pool data: the stock list (committed under `pool/`), ingestion into separate tables, validated and frozen in their own snapshots
- [ ] `xgboost-earn-pool` and `mlp-earn-pool`: code, inner validation grids, inner check, backtests, results
- [ ] Candidate, not yet specified: a sequence model trained on the pool (a Temporal Fusion Transformer or a DeepAR-style network) that reads the raw last ~60 sessions instead of hand-made features, with the earnings timing as a known future input and the same √V target scale. Not the price-only, five-stock kind `IMPROVEMENT_RESEARCH.md` §2 rules out: it gets the earnings information and about 100 times the rows. Its own spec, most worth writing if pooling helps the trees or the MLP (`POOL_SPEC.md` D9)

## Later

Container registry → Terraform/cloud → CD → Kubernetes → Helm → Argo CD →
monitoring → Argo Workflows. Planned once V1 is done.
