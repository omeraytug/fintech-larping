# CI/CD + MLOps + Financial Time-Series Project — Handoff

## Project Background

This repository originally started as a **CI/CD learning project**.

The initial goal was to use one repository to progressively learn and implement technologies such as:

- Git and GitHub workflows
- GitHub Actions
- Automated testing
- Docker
- MLflow
- Terraform
- Kubernetes
- Helm
- Argo CD
- Argo Workflows
- Monitoring and observability

The idea was to keep evolving the same repository instead of creating many unrelated toy repositories for each technology.

However, we realized that learning CI/CD and infrastructure around an almost empty or artificial application would make many of these technologies feel forced.

For example, Docker, experiment tracking, deployment, Kubernetes, monitoring, and ML pipelines are much easier to understand when there is an actual application or ML model that needs them.

Because of this, we decided to introduce a **real ML project into the repository** and use it as the workload around which the CI/CD and MLOps infrastructure will gradually be built.

After considering possible ML project ideas, we chose:

> **Financial time-series forecasting for a basket of stocks.**

The financial forecasting project is therefore not separate from the original CI/CD learning goal.

It exists specifically to make the engineering and operations work realistic and meaningful.

The repository now has two connected learning tracks:

```text
ML / Time-Series

Data
  ↓
EDA
  ↓
Baselines
  ↓
Models
  ↓
Evaluation
  ↓
Experiments


DevOps / MLOps

Git
  ↓
CI
  ↓
Testing
  ↓
Docker
  ↓
MLflow
  ↓
Terraform
  ↓
Kubernetes
  ↓
GitOps
  ↓
Monitoring
  ↓
ML Workflows
```

These tracks should gradually meet as the project develops.

The goal is **not** to introduce every technology immediately.

New infrastructure should preferably be introduced when the ML project reaches a point where that infrastructure solves a real problem.

For example:

```text
Running many model experiments
        ↓
Need experiment tracking
        ↓
Introduce MLflow
```

```text
Need reproducible application/model runtime
        ↓
Introduce Docker
```

```text
Need deployment infrastructure
        ↓
Introduce Terraform
```

```text
Need container orchestration
        ↓
Introduce Kubernetes
```

```text
Need automated Kubernetes delivery
        ↓
Introduce Helm + Argo CD
```

```text
Need repeatable ML workflows
        ↓
Introduce Argo Workflows
```

The overall philosophy is:

> **Learn CI/CD, DevOps, and MLOps by progressively applying them to a real ML project rather than isolated toy examples.**

---

# Current Repository / CI-CD Progress

The repository already has some of the initial engineering setup completed.

Current progress:

```text
Python project + uv             ✅
Ruff                            ✅
Makefile                        ✅
Git feature branch workflow     ✅
GitHub Actions CI               ✅
Branch protection               ✅
Claude AI PR review             ✅
Actual ML project               ← starting now
```

The normal development workflow is intended to resemble a real team workflow:

```text
Create feature branch
        ↓
Make changes
        ↓
Commit
        ↓
Push
        ↓
Open Pull Request
        ↓
CI checks
        ↓
Claude code review
        ↓
Merge into main
```

The `main` branch is protected.

---

# ML Project

## General Idea

Build a financial time-series forecasting system that predicts future daily stock closing prices.

The project will use a **basket of stocks** rather than only one company.

However, each stock will initially be modeled **locally / independently**.

For example:

```text
AAPL history
      ↓
AAPL forecast

MSFT history
      ↓
MSFT forecast

NVDA history
      ↓
NVDA forecast
```

We are **not currently planning to pool every stock into one global custom model**.

Results can still be aggregated and compared across the stock basket during evaluation.

The exact stock basket has not yet been selected.

---

# Forecast Target

The primary target is:

> **Daily stock closing price**

There is still an unresolved question regarding whether the project should model:

- Raw `Close`
- Adjusted closing prices

This should be decided after selecting and inspecting the data source.

Corporate actions such as stock splits can create artificial discontinuities in raw price series, so this needs to be investigated rather than assumed.

---

# Forecast Horizons

The project was originally planned as a simple:

```text
t → t+1
```

next-trading-day forecasting problem.

After further discussion, we decided that evaluating **multiple forecast horizons** would create a more meaningful time-series experiment.

The currently planned horizons are:

- `t+1` — next trading day
- `t+5` — approximately one trading week
- `t+20` — approximately one trading month

For multi-step forecasting, we are particularly interested in forecasting the trajectory:

```text
P(t+1)
P(t+2)
P(t+3)
...
P(t+h)
```

rather than only predicting the final endpoint:

```text
P(t+h)
```

So for a 20-day forecast, the model would ideally produce something conceptually like:

```text
Observed data
──────────────────────────────●
                              │
                              ├── P(t+1)
                              ├── P(t+2)
                              ├── P(t+3)
                              │
                              ...
                              └── P(t+20)
```

---

# Why Multiple Horizons?

Stock prices are highly persistent.

Suppose:

```text
Today's close = $200
Tomorrow's close = $200.80
```

A model predicting:

```text
$200.60
```

would appear extremely accurate.

However, the trivial forecast:

```text
P_hat(t+1) = P(t)
```

would predict:

```text
$200
```

and would also appear quite accurate.

Therefore, evaluating only `t+1` can potentially make sophisticated models look impressive even when they provide little improvement over simply carrying the latest observed price forward.

Using multiple horizons allows us to investigate a more interesting question:

> **How does forecasting performance change as the prediction horizon increases?**

Importantly, we are **not assuming that longer-horizon forecasts will be more accurate**.

In fact, uncertainty will generally increase as the forecast horizon grows.

The different horizons give us a way to study how models behave as the forecasting problem becomes increasingly uncertain.

---

# Prediction Uncertainty

The models should ideally produce more than just point predictions.

Instead of only:

```text
Forecast = $201.34
```

we also want to represent predictive uncertainty using **prediction intervals**.

For example:

```text
Point forecast:
$201.34

80% prediction interval:
$198.20 – $204.10

95% prediction interval:
$195.80 – $207.30
```

The exact interval levels are **not finalized**.

80% and 95% are currently examples.

As the forecast horizon increases, we would generally expect uncertainty to increase as well.

Conceptually:

```text
          forecast
             │
             │       /--------
             │      /
-------------●-----/------------
 historical │    /
   data      │   /--------------
             │
             └──────────────────→ time
```

The forecast distribution / prediction interval should represent this growing uncertainty.

Evaluation should eventually consider both:

### Point forecast quality

Examples could include:

- MAE
- RMSE

Exact metrics have not been finalized.

### Prediction interval quality

Potential considerations include:

- Empirical coverage
- Calibration
- Interval width / sharpness

A prediction interval that covers almost everything is not automatically useful simply because its coverage is high.

---

# Modeling Approaches

The main research comparison will involve **three modeling categories**.

Exact models have intentionally **not yet been selected**.

We want to research available approaches before making those decisions.

---

## 1. Zero-Shot Time-Series Foundation Model

Use an existing pretrained time-series foundation model without specifically training it on our financial dataset.

Conceptually:

```text
Historical stock series
          ↓
Pretrained time-series
foundation model
          ↓
Forecast
```

The goal is to investigate how well a general-purpose time-series foundation model can handle financial data **zero-shot**.

Things to research before choosing the model include:

- Which current time-series foundation models exist?
- Do they support zero-shot forecasting?
- Do they support multi-step forecasting?
- Are they univariate or multivariate?
- Do they provide probabilistic / quantile forecasts?
- What data were they pretrained on?
- What are their compute requirements?

No exact foundation model has been chosen yet.

---

# 2. Pretrained / Adapted Model

The second approach will involve taking a pretrained model and adapting it to our forecasting problem.

Possible approaches include:

- Fine-tuning a time-series foundation model
- Fine-tuning another pretrained architecture
- Using a financial-domain pretrained model
- Potentially using parameter-efficient fine-tuning

The exact approach has not been selected.

Fine-tuning a model ourselves may be particularly educational because it allows us to compare:

```text
General pretrained model
        ↓
Zero-shot performance

vs

Same/similar pretrained model
        ↓
Financial adaptation
        ↓
Adapted performance
```

This could help answer whether domain adaptation improves performance.

---

# 3. Custom Model

The third approach will be a model that we design and train ourselves.

This gives us control over:

- Architecture
- Features
- Regressors
- Transformations
- Training procedure
- Hyperparameters
- Context/window length
- Probabilistic forecasting method

The exact custom model has **not been selected yet**.

Possible model families should be researched rather than chosen prematurely.

---

# Naive Baseline

In addition to the three main modeling approaches, we need a simple baseline.

For one-step forecasting:

```text
P_hat(t+1) = P(t)
```

In other words:

> Tomorrow's predicted closing price is today's closing price.

Equivalent naive strategies will need to be defined appropriately for multi-step forecasts.

The naive model is **not considered a fourth main modeling approach**.

It exists as a sanity check.

A sophisticated ML model should demonstrate whether it provides value beyond a trivial forecast.

---

# V1 — Historical Time Series Only

An important decision was made regarding input data.

The first version of the project should intentionally remain relatively controlled.

## V1 will primarily use the historical time series itself.

Conceptually:

```text
Historical stock prices
          ↓
       Model
          ↓
Future stock prices
```

The first research question is therefore roughly:

> **How much forecasting ability can different modeling approaches obtain from the historical stock time series itself?**

We do **not** want to immediately introduce dozens of financial indicators, macroeconomic variables, news data, sentiment, etc.

There are several reasons for this.

### 1. Controlled experiment

Starting with historical prices creates a much cleaner comparison between models.

### 2. Establish a baseline

Before introducing additional information, we should know how well the time series alone performs.

### 3. Avoid unnecessary complexity

Adding many financial variables immediately would dramatically expand the scope of the project.

### 4. Future comparison

A price-only V1 gives us something meaningful to compare a richer V2 against.

---

# Historical Prices Alone Are NOT a Complete Quant Model

The project overlaps with **quantitative finance**, but V1 should not be interpreted as attempting to build a complete professional quantitative trading model.

Financial markets are affected by far more than their own historical price trajectory.

Professional quantitative research may incorporate information such as:

- Trading volume
- Returns
- Market indices
- Sector performance
- Volatility
- Interest rates
- Macroeconomic variables
- Company fundamentals
- Earnings information
- Options data
- News
- Sentiment
- Cross-asset relationships
- Order-book information
- Market microstructure
- Alternative data

There is also information that simply does not exist at prediction time.

For example, a model using data through today cannot know that tomorrow an unexpected geopolitical event, earnings surprise, regulatory announcement, or other market shock will occur.

Therefore:

```text
Historical price forecasting
≠
Complete quantitative trading system
```

V1 is intentionally a **controlled financial time-series forecasting experiment**.

---

# Possible V2 — Feature-Enriched Forecasting

Once V1 is working properly, the project could be expanded into a richer forecasting problem.

Instead of:

```text
Price history
     ↓
   Model
     ↓
 Forecast
```

V2 could potentially look more like:

```text
Stock price history ──────┐
                          │
Volume ───────────────────┤
                          │
Market/index movement ────┤
                          │
Volatility ───────────────┤
                          ├──→ Model → Forecast
Sector information ───────┤
                          │
Macro variables ──────────┤
                          │
Other available data ─────┘
```

This would allow us to investigate another research question:

> **Does adding broader financial and market information improve forecasting performance compared with using the stock's historical time series alone?**

This is intentionally a **future extension**.

We should not add all of these features immediately.

---

# Important V2 Consideration — Look-Ahead Leakage

Any external feature used by a forecasting model must genuinely have been available at the time the prediction would have been made.

For example, when simulating a prediction at time `t`, the model must not accidentally receive information that became available at:

```text
t+1
t+2
...
```

This would create **look-ahead leakage**.

Financial forecasting is particularly sensitive to this problem.

A model can appear extremely accurate while actually using future information accidentally.

Therefore, chronological correctness is a major part of the project.

---

# More Features Do Not Automatically Mean Better Forecasts

Another important principle for V2:

> More financial variables do not automatically produce a better model.

Financial data is extremely noisy.

Adding many features can increase:

- Overfitting
- Spurious correlations
- Data leakage risk
- Model complexity
- Training complexity

A relationship that appears historically may disappear completely out of sample.

Therefore, additional features should eventually be introduced experimentally rather than simply throwing every available financial indicator into the model.

---

# Evaluation

Evaluation must respect the chronological nature of financial time series.

We should **not use a random train/test split**.

Instead, use proper time-series evaluation such as:

> **Walk-forward / rolling-origin evaluation**

Conceptually:

```text
Iteration 1

TRAIN──────────────│FORECAST│


Iteration 2

TRAIN──────────────────│FORECAST│


Iteration 3

TRAIN──────────────────────│FORECAST│
```

At each evaluation point:

1. The model receives only information available at that point in time.
2. It produces future forecasts.
3. Those forecasts are compared with what actually happened.
4. The forecasting origin moves forward.
5. The process repeats.

The exact choice between:

- Expanding window
- Rolling window

has not yet been finalized.

---

# Fair Model Comparison

All approaches should be evaluated using the same:

- Stock basket
- Historical periods
- Forecast origins
- Forecast horizons
- Target
- Evaluation metrics
- Walk-forward framework

Conceptually:

```text
                   Same dataset
                       │
          ┌────────────┼────────────┐
          │            │            │
          ▼            ▼            ▼
     Foundation     Adapted       Custom
      zero-shot      model         model
          │            │            │
          └────────────┼────────────┘
                       │
                       ▼
                Same evaluation
                       │
                       ▼
                    Compare
```

The models do **not** need to have identical architectures or training procedures.

Fairness means they solve the same forecasting problem under the same evaluation conditions.

---

# Current Main Research Question — V1

The project is currently evolving toward the following research question:

> **How well can different modern forecasting approaches predict stock prices using historical time-series information, and how does their performance and uncertainty change across 1-, 5-, and 20-trading-day forecast horizons?**

The approaches are:

```text
Naive baseline
      vs
Zero-shot foundation model
      vs
Adapted/pretrained model
      vs
Custom-trained model
```

Evaluation should consider:

```text
Forecast accuracy
        +
Prediction uncertainty
        +
Performance across horizons
```

---

# Possible Research Question — V2

If V1 is completed successfully, the project could then investigate:

> **Does adding broader financial and market information improve forecasting performance compared with using historical stock prices alone?**

This creates a natural progression:

```text
V1
Historical prices
      ↓
Forecasting

      ↓

Establish baseline

      ↓

V2
Historical prices
+
Additional financial information
      ↓
Forecasting

      ↓

Compare V1 vs V2
```

---

# Things Intentionally NOT Decided Yet

Several decisions should **not be made prematurely**.

These include:

- Exact stock basket
- Exact data provider/source
- Historical date range
- Raw `Close` vs adjusted price
- Exact prediction interval levels
- Exact point forecast metrics
- Exact probabilistic forecast metrics
- Foundation model
- Adapted/pretrained model
- Custom model architecture
- Custom model features
- Context/window length
- Rolling vs expanding evaluation window
- V2 external features

These should be decided through:

```text
Research
   +
Data exploration
   +
Experiments
```

rather than arbitrary choices.

---

# Immediate Next Phase

The project is now ready to move from planning into:

# Phase 1 — Data & EDA

The next steps should roughly be:

```text
1. Choose stock basket
        ↓
2. Choose trustworthy historical data source
        ↓
3. Download/load data
        ↓
4. Inspect the datasets
        ↓
5. Understand missing trading days
        ↓
6. Investigate splits/corporate actions
        ↓
7. Decide Close vs adjusted price
        ↓
8. Perform exploratory data analysis
        ↓
9. Establish naive baselines
        ↓
10. Define walk-forward evaluation
```

Only after understanding the actual data should we select the three specific forecasting models.

---

# Longer-Term MLOps / CI-CD Roadmap

The ML project will gradually be surrounded by production-style engineering.

A rough progression is:

```text
Python project + uv
        ↓
Ruff
        ↓
Makefile
        ↓
Git feature branch workflow
        ↓
GitHub Actions CI
        ↓
Branch protection
        ↓
Claude AI PR review
        ↓
Actual ML project
        ↓
Meaningful automated tests
        ↓
Docker
        ↓
MLflow / experiment tracking
        ↓
Container registry
        ↓
Terraform
        ↓
Cloud infrastructure
        ↓
Continuous deployment
        ↓
Kubernetes
        ↓
Helm
        ↓
Argo CD / GitOps
        ↓
Monitoring / observability
        ↓
Argo Workflows / ML pipelines
```

The exact order can evolve depending on what the project needs.

---

# Technologies We Intend to Learn

## CI/CD

- Git
- GitHub
- Pull Requests
- Branch protection
- GitHub Actions
- Automated testing
- Build pipelines
- Deployment pipelines

## Python / ML Engineering

- uv
- Ruff
- Testing
- Project structure
- Reproducible environments

## Containers

- Docker
- Container images
- Registries

## MLOps

- MLflow
- Experiment tracking
- Model artifacts
- Model/version management

## Infrastructure

- Terraform
- Infrastructure as Code
- Cloud infrastructure
- IAM/secrets concepts

## Kubernetes

- Pods
- Deployments
- Services
- ConfigMaps
- Secrets
- Resource management
- Health probes

## Kubernetes Ecosystem

- Helm
- Argo CD
- GitOps
- Argo Workflows

## Observability

Potentially:

- Prometheus
- Grafana
- Application/model monitoring

These should be introduced progressively rather than all at once.

---

# Important Project Philosophy

Do not overengineer the project immediately.

The purpose of this repository is **learning through progressive implementation**.

Each new technology should preferably solve a problem we have actually reached.

For example:

```text
"We are running lots of experiments."

→ Introduce MLflow.
```

```text
"We need the application to run consistently everywhere."

→ Introduce Docker.
```

```text
"We want reproducible cloud infrastructure."

→ Introduce Terraform.
```

```text
"We need to deploy/manage containers."

→ Introduce Kubernetes.
```

```text
"We are manually maintaining Kubernetes manifests."

→ Introduce Helm.
```

```text
"We want Git to define deployment state."

→ Introduce Argo CD.
```

```text
"We have repeatable multi-step ML jobs."

→ Introduce Argo Workflows.
```

Likewise, the ML side should progress experimentally.

Start with:

```text
V1

Historical time series
        ↓
Forecasting
```

Then potentially:

```text
V2

Historical time series
+
Broader financial information
        ↓
Forecasting
```

This gives us a meaningful baseline before increasing complexity.

---

# Current State in One Sentence

> This started as a CI/CD learning repository, evolved into a CI/CD + MLOps learning environment built around a real ML workload, and the chosen workload is now a multi-horizon financial time-series forecasting project comparing zero-shot foundation models, adapted pretrained models, and custom-trained models, initially using historical stock time series before potentially expanding to richer financial data.