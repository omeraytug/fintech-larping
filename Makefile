.PHONY: check lint format test test-integration test-mlflow test-timesfm test-kronos test-all \
	db-up db-down db-shell db-init mlflow-up mlflow-down mlflow-logs ingest snapshot backtest-baselines backtest-naive-vol60 report-baselines \
	timesfm-download backtest-timesfm kronos-download backtest-kronos kronos-ft-validate backtest-kronos-ft xgboost-validate backtest-xgboost \
	report-v1 report-v1-clean \
	xgboost-inner-check backtest-v2-baselines backtest-xgboost-v2 report-v2 report-v2-vs-v1 \
	xgboost-inner-check-v3 backtest-v3-baselines backtest-xgboost-v3 xgboost-gain-v3 \
	report-v3 report-v3-vs-v2 report-v3-vs-v1 \
	vol-baselines-inner-check backtest-vol-baselines report-vol-baselines \
	backtest-timesfm-v3 backtest-combo backtest-aci report-combo \
	xgboost-earn-inner-check backtest-xgboost-earn xgboost-gain-earn report-xgboost-earn \
	xgboost-earn-early-inner-check backtest-xgboost-earn-early xgboost-gain-earn-early \
	report-xgboost-earn-early pool-draw pool-tickers pool-ingest pool-snapshot \
	notebooks-strip notebooks-run

# Unit tests: no database, MLflow server, torch or checkpoint needed.
UNIT := -m "not integration and not mlflow and not timesfm and not kronos"
# GPU models run with their optional dependency groups (see pyproject.toml).
# Install them once with `uv sync --group timesfm --group kronos`; a plain
# `uv sync` removes them.
TIMESFM := uv run --group timesfm
KRONOS := uv run --group kronos

# --- Code quality -----------------------------------------------------------

check:
	uv run ruff check .
	uv run ruff format --check .
	uv run nbstripout --verify notebooks/*.ipynb
	uv run pytest $(UNIT)

lint:
	uv run ruff check .

format:
	uv run ruff check . --fix
	uv run ruff format .

test:
	uv run pytest $(UNIT)

test-integration:
	uv run pytest -m integration

test-mlflow:
	uv run pytest -m mlflow

# The real TimesFM-3 checkpoint (GPU if available); not run in CI.
test-timesfm:
	$(TIMESFM) pytest -m timesfm

# The real Kronos-base checkpoint (GPU if available); not run in CI.
test-kronos:
	$(KRONOS) pytest -m kronos

test-all:
	uv run pytest

# --- Database (Docker Compose) ----------------------------------------------

db-up:
	docker compose up -d --wait postgres

db-down:
	docker compose down

db-shell:
	docker compose exec postgres sh -c 'psql -U "$$POSTGRES_USER" -d "$$POSTGRES_DB"'

db-init:
	uv run fintech-larper db-init

# --- Experiment tracking (MLflow, backed by the postgres service) ------------

mlflow-up:
	docker compose up -d --build --wait mlflow
	@echo "MLflow UI: http://localhost:5001 (or MLFLOW_PORT from .env)"

mlflow-down:
	docker compose stop mlflow

mlflow-logs:
	docker compose logs -f mlflow

# --- Data -------------------------------------------------------------------

ingest:
	uv run fintech-larper ingest

snapshot:
	uv run fintech-larper snapshot

# --- Backtests (read the frozen snapshot, write to the forecasts table) -------

backtest-baselines:
	uv run fintech-larper backtest naive drift arima --input-version V1

# Naive with intervals from the last 60 sessions' volatility (M10, spec §3).
backtest-naive-vol60:
	uv run fintech-larper backtest naive-vol60 --input-version V1

# Scores stored forecasts against the snapshot; tables go to data/reports/V1/.
report-baselines:
	uv run fintech-larper report naive drift arima --input-version V1

# --- TimesFM-3 zero-shot (M7; needs `uv sync --group timesfm`) ----------------

# Fetch the pinned checkpoint first, so the download is not in the wall time.
timesfm-download:
	$(TIMESFM) python -c "from fintech_larper.models.timesfm import download_checkpoint as d; print(d())"

backtest-timesfm: timesfm-download
	$(TIMESFM) fintech-larper backtest timesfm3 --input-version V1

# --- Kronos-base zero-shot (M8; needs `uv sync --group kronos`) --------------

kronos-download:
	$(KRONOS) python -c "from fintech_larper.models.kronos import download_checkpoints as d; print(*d(), sep='\n')"

# ~5 h on the RTX 4080 SUPER. Stored every 50 origins: if interrupted, run it
# again and it resumes.
backtest-kronos: kronos-download
	$(KRONOS) fintech-larper backtest kronos-base --input-version V1

# --- Kronos-base fine-tuned (M9; needs `uv sync --group kronos`) -------------

# The pre-registered inner validation (spec §3) on data up to 2021: 12
# fine-tunes plus 2 extra seeds. Saved after each one: run again to resume.
kronos-ft-validate: kronos-download
	$(KRONOS) fintech-larper kronos-ft-validate

# Needs the learning rate and steps the inner validation selected. Weights
# are cached per refit under data/models/, so a resumed run does not retrain.
backtest-kronos-ft: kronos-download
	$(KRONOS) fintech-larper backtest kronos-base-ft --input-version V1

# --- XGBoost (M10; CPU, no extra group) ---------------------------------------

# The pre-registered inner validation (spec §3) on data up to 2021: 8 fits x
# 20 horizons scored at 5 round counts, then 2 extra seeds (~5 min).
xgboost-validate:
	uv run fintech-larper xgboost-validate

# Needs the tree settings the inner validation selected. Boosters are cached
# per refit under data/models/, so a resumed run does not retrain.
backtest-xgboost:
	uv run fintech-larper backtest xgboost --input-version V1

# --- Reports over every V1 model (read stored forecasts; no torch needed) -----

V1_MODELS := drift arima naive-vol60 timesfm3 kronos-base kronos-base-ft xgboost

report-v1:
	uv run fintech-larper report $(V1_MODELS) --input-version V1

# Only origins after Kronos's pretraining cutoff (spec §7): Kronos's headline.
report-v1-clean:
	uv run fintech-larper report $(V1_MODELS) --input-version V1 --origins-from 2024-07-01

# --- V2: OHLCV (docs/V2_EXPERIMENT_SPEC.md) ----------------------------------

# Reported only: V1's tree settings on the inner split, V1 vs V2 features.
xgboost-inner-check:
	uv run fintech-larper xgboost-inner-check

# Naive and naive-vol60 ignore volume; stored under V2 so V2 models can be
# scored against them.
backtest-v2-baselines:
	uv run fintech-larper backtest naive naive-vol60 --input-version V2

backtest-xgboost-v2:
	uv run fintech-larper backtest xgboost --input-version V2

V2_MODELS := naive-vol60 xgboost

report-v2:
	uv run fintech-larper report $(V2_MODELS) --input-version V2
	uv run fintech-larper report $(V2_MODELS) --input-version V2 --origins-from 2024-07-01

# The primary V2 comparison (spec §4): XGBoost V2 paired against XGBoost V1.
report-v2-vs-v1:
	uv run fintech-larper report xgboost --baseline xgboost --baseline-input-version V1 --input-version V2
	uv run fintech-larper report xgboost --baseline xgboost --baseline-input-version V1 --input-version V2 --origins-from 2024-07-01

# --- V3: market context and earnings timing (docs/V3_EXPERIMENT_SPEC.md) ----
# Every V3 command also reads and verifies the market and earnings snapshots.

# Reported only: V1's tree settings on the inner split, V2 vs V3 features.
xgboost-inner-check-v3:
	uv run fintech-larper xgboost-inner-check --input-versions V2 V3

# Naive and naive-vol60 read the close only; stored under V3 so V3 models can
# be scored against them.
backtest-v3-baselines:
	uv run fintech-larper backtest naive naive-vol60 --input-version V3

backtest-xgboost-v3:
	uv run fintech-larper backtest xgboost --input-version V3

# Feature-group share of gain over the backtest's cached refits (spec §4).
xgboost-gain-v3:
	uv run fintech-larper xgboost-gain --input-version V3

V3_MODELS := naive-vol60 xgboost

# Against naive, and against naive-vol60 (the bar XGBoost has to clear).
report-v3:
	uv run fintech-larper report $(V3_MODELS) --input-version V3
	uv run fintech-larper report $(V3_MODELS) --input-version V3 --origins-from 2024-07-01
	uv run fintech-larper report xgboost --baseline naive-vol60 --input-version V3
	uv run fintech-larper report xgboost --baseline naive-vol60 --input-version V3 --origins-from 2024-07-01

# The primary V3 comparison (spec §4): XGBoost V3 paired against XGBoost V2,
# with the earnings-window split.
report-v3-vs-v2:
	uv run fintech-larper report xgboost --baseline xgboost --baseline-input-version V2 --input-version V3 --earnings-windows
	uv run fintech-larper report xgboost --baseline xgboost --baseline-input-version V2 --input-version V3 --earnings-windows --origins-from 2024-07-01

report-v3-vs-v1:
	uv run fintech-larper report xgboost --baseline xgboost --baseline-input-version V1 --input-version V3
	uv run fintech-larper report xgboost --baseline xgboost --baseline-input-version V1 --input-version V3 --origins-from 2024-07-01

# --- Volatility baselines with an earnings jump (docs/VOL_BASELINES_SPEC.md) --
# They read the V3 earnings timing, so they run under V3. naive-vol60 must be
# stored under V3 first (`make backtest-v3-baselines`).

VOL_MODELS := cc60-earn gk60-earn har-earn gjrt-earn

# Reported only (spec §6, D15): the four and naive-vol60 on the V1 inner
# split. Every snapshot is cut at 2021-12-31 on read.
vol-baselines-inner-check:
	uv run fintech-larper vol-baselines-inner-check

backtest-vol-baselines:
	uv run fintech-larper backtest $(VOL_MODELS) --input-version V3

# Primary (spec §4): each model paired against naive-vol60, with the
# earnings-window split. Then against naive (XGBoost V3 shown for reference),
# the estimators against cc60-earn (same earnings treatment, another
# normal-volatility estimate) and, descriptive only, each model paired against
# XGBoost V3.
report-vol-baselines:
	uv run fintech-larper report $(VOL_MODELS) --baseline naive-vol60 --input-version V3 --earnings-windows
	uv run fintech-larper report $(VOL_MODELS) --baseline naive-vol60 --input-version V3 --earnings-windows --origins-from 2024-07-01
	uv run fintech-larper report naive-vol60 $(VOL_MODELS) xgboost --input-version V3
	uv run fintech-larper report naive-vol60 $(VOL_MODELS) xgboost --input-version V3 --origins-from 2024-07-01
	uv run fintech-larper report gk60-earn har-earn gjrt-earn --baseline cc60-earn --input-version V3 --earnings-windows
	uv run fintech-larper report gk60-earn har-earn gjrt-earn --baseline cc60-earn --input-version V3 --earnings-windows --origins-from 2024-07-01
	uv run fintech-larper report $(VOL_MODELS) --baseline xgboost --input-version V3 --earnings-windows
	uv run fintech-larper report $(VOL_MODELS) --baseline xgboost --input-version V3 --earnings-windows --origins-from 2024-07-01
# --- Combination and recalibration (docs/COMBINATION_SPEC.md) ---------------
# Built from the stored V3 forecasts of xgboost (run 15), cc60-earn (run 16)
# and timesfm3 (run it under V3 first: backtest-timesfm-v3); nothing is
# trained. Each run records the source backtest runs and a hash of the
# forecasts it read.

# TimesFM-3 reads the close only, so its V3 forecasts should equal its V1 ones
# (spec §2; checked after the run). Needs the GPU and the timesfm group.
backtest-timesfm-v3: timesfm-download
	$(TIMESFM) fintech-larper backtest timesfm3 --input-version V3

backtest-combo:
	uv run fintech-larper backtest combo-3 --input-version V3

# timesfm3-aci reads timesfm3 (no torch needed: only its stored forecasts);
# combo-3-aci reads combo-3: run backtest-combo first.
backtest-aci:
	uv run fintech-larper backtest xgboost-aci cc60-earn-aci timesfm3-aci combo-3-aci --input-version V3

COMBO_MODELS := cc60-earn timesfm3 xgboost combo-3 cc60-earn-aci xgboost-aci timesfm3-aci combo-3-aci
COMBO_OUT := --out-dir data/reports/combination --input-version V3

# Spec §4: against naive (coverage tables), against cc60-earn (primary, with
# the earnings-window split), combo-3 against each member, each recalibrated
# model against its source.
# All origins, then origins from 2024-07-01.
report-combo:
	for from in "" "--origins-from 2024-07-01"; do \
		uv run fintech-larper report $(COMBO_MODELS) $(COMBO_OUT) $$from || exit 1; \
		uv run fintech-larper report timesfm3 xgboost combo-3 cc60-earn-aci xgboost-aci timesfm3-aci combo-3-aci --baseline cc60-earn --earnings-windows $(COMBO_OUT) $$from || exit 1; \
		uv run fintech-larper report combo-3 xgboost-aci --baseline xgboost $(COMBO_OUT) $$from || exit 1; \
		uv run fintech-larper report combo-3 timesfm3-aci --baseline timesfm3 $(COMBO_OUT) $$from || exit 1; \
		uv run fintech-larper report combo-3-aci --baseline combo-3 $(COMBO_OUT) $$from || exit 1; \
	done

# --- XGBoost with the earnings treatment (docs/XGBOOST_EARN_SPEC.md) --------
# Runs under V3. The reports need cc60-earn (run 16), XGBoost V3 (run 15),
# combo-3 (run 21) and naive-vol60 stored under V3.

# Reported only (spec §3.6): one fit on targets up to 2020-06-30, scored in
# price space against cc60-earn. Every snapshot is cut at 2021-12-31 on read.
xgboost-earn-inner-check:
	uv run fintech-larper xgboost-earn-inner-check

# Boosters are cached per refit under data/models/xgboost-earn-v1/.
backtest-xgboost-earn:
	uv run fintech-larper backtest xgboost-earn --input-version V3

# Feature-group share of gain, with earn_w and earn_size as a fifth group (spec §5).
xgboost-gain-earn:
	uv run fintech-larper xgboost-gain --model xgboost-earn --input-version V3

EARN_OUT := --out-dir data/reports/xgboost-earn --input-version V3

# Spec §5: primary against cc60-earn and secondary against XGBoost V3, both
# with the earnings-window split; against naive; descriptive against combo-3.
# All origins, then origins from 2024-07-01.
report-xgboost-earn:
	for from in "" "--origins-from 2024-07-01"; do \
		uv run fintech-larper report xgboost-earn --baseline cc60-earn --earnings-windows $(EARN_OUT) $$from || exit 1; \
		uv run fintech-larper report xgboost-earn --baseline xgboost --earnings-windows $(EARN_OUT) $$from || exit 1; \
		uv run fintech-larper report naive-vol60 cc60-earn xgboost xgboost-earn $(EARN_OUT) $$from || exit 1; \
		uv run fintech-larper report xgboost-earn --baseline combo-3 --earnings-windows $(EARN_OUT) $$from || exit 1; \
	done

# --- xgboost-earn with the early training rows (docs/XGBOOST_EARN_EARLY_SPEC.md)
# Runs under V3. The reports need xgboost-earn (run 26), cc60-earn (run 16),
# XGBoost V3 (run 15) and naive-vol60 stored under V3.

# Reported only (spec §4): xgboost-earn-early, xgboost-earn and cc60-earn,
# one fit on targets up to 2020-06-30. Data up to 2021-12-31 only.
xgboost-earn-early-inner-check:
	uv run fintech-larper xgboost-earn-early-inner-check

# Boosters are cached per refit under data/models/xgboost-earn-early-v1/.
backtest-xgboost-earn-early:
	uv run fintech-larper backtest xgboost-earn-early --input-version V3

xgboost-gain-earn-early:
	uv run fintech-larper xgboost-gain --model xgboost-earn-early --input-version V3

EARLY_OUT := --out-dir data/reports/xgboost-earn-early --input-version V3

# Spec §6: primary against xgboost-earn and secondary against cc60-earn, both
# with the earnings-window split; against naive. All origins, then origins
# from 2024-07-01.
report-xgboost-earn-early:
	for from in "" "--origins-from 2024-07-01"; do \
		uv run fintech-larper report xgboost-earn-early --baseline xgboost-earn --earnings-windows $(EARLY_OUT) $$from || exit 1; \
		uv run fintech-larper report xgboost-earn-early --baseline cc60-earn --earnings-windows $(EARLY_OUT) $$from || exit 1; \
		uv run fintech-larper report naive-vol60 cc60-earn xgboost xgboost-earn xgboost-earn-early $(EARLY_OUT) $$from || exit 1; \
	done

# --- Notebooks --------------------------------------------------------------
# Notebooks are committed without outputs (clean diffs); key figures are saved
# to docs/figures/. Run `make notebooks-strip` before committing a notebook.

notebooks-strip:
	uv run nbstripout notebooks/*.ipynb

notebooks-run:
	for nb in notebooks/*.ipynb; do \
		uv run jupyter nbconvert --to notebook --execute "$$nb" --output-dir data/notebook-runs || exit 1; \
	done

# --- The pool of training stocks (docs/POOL_SPEC.md) ---------------------------
# The companies of the committed 2021-12-31 N-PORT filings (pool/nport/) and
# the fixed-seed draw of 500; no network. Never overwrites a different draw.
pool-draw:
	uv run fintech-larper pool-draw

# A ticker for each drawn company: OpenFIGI's answers (fetched once, saved to
# pool/openfigi.json) and the hand-set pool/ticker_overrides.csv.
pool-tickers:
	uv run fintech-larper pool-tickers

# Yahoo bars and earnings for the 500 drawn companies, one at a time, into the
# pool tables (about 1,000 requests, ~30 minutes). Resumes where a run
# stopped; refuses once the pool snapshot exists. LIMIT=10 tries ten.
pool-ingest:
	uv run fintech-larper pool-ingest $(if $(LIMIT),--limit $(LIMIT))

# Freezes the pool once every company is decided: the two pool snapshots and
# pool/ingest_record.csv. Never overwrites either.
pool-snapshot:
	uv run fintech-larper pool-snapshot
