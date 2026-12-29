# Fraud Detection ML System

> End-to-end machine learning system for card-not-present fraud detection — from raw data to a containerized inference API with drift monitoring and automated retraining simulation.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![LightGBM](https://img.shields.io/badge/LightGBM-4.x-yellow)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7%2B-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.1xx-green)
![Docker](https://img.shields.io/badge/Docker-ready-blue)
![pytest](https://img.shields.io/badge/tests-128%20passing-brightgreen)
![CI](https://img.shields.io/badge/CI-GitHub%20Actions-blue)
![ruff](https://img.shields.io/badge/linting-ruff-purple)
[![Kaggle Notebook](https://img.shields.io/badge/Kaggle-Fraud%20in%20Dollars%2C%20Not%20AUC-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/brunoramosmartins/fraud-detection-in-dollars-not-auc)

---

## Key Results

The served model is **v2** (Phase 9): LightGBM on the serving-feasible subset of
the Kaggle feature blocks, as decided in
[ADR-006](docs/decisions/ADR-006-kaggle-features-vs-serving.md). The v1 column
is the original sklearn Gradient Boosting system, kept as the before/after
comparison.

| Metric | v1 (sklearn GB) | **v2 (LightGBM, served)** |
|---|---|---|
| ROC-AUC | 0.861 | **0.930** |
| PR-AUC | 0.409 | **0.629** |
| Expected Loss Reduction | 58.7% ($357,989) | **71.3% ($435,102)** |
| Residual expected loss | $251,945 | **$174,832** (vs $609,934 baseline) |
| Operating Threshold | 0.02 | **0.003** (EML-optimal, fine grid) |
| Precision at threshold | 10.1% | **18.0%** |
| FPR at threshold | 25.9% | **13.8%** |
| Features | 380 numeric | **494 engineered** from 432 raw inputs |
| Dataset | IEEE-CIS · ~590,000 transactions | same |

> Metrics evaluated on a temporal hold-out set (most recent 20% of transactions).
> No data leakage: v2 encoders are fit on the train partition only and frozen
> into the artifact. Per-prediction explanations via native TreeSHAP
> (`scripts/shap_analysis.py`).

### What the Threshold Is Worth

Same model, same scores: only the decision threshold changes. Choosing it by cost
instead of using the default 0.5 cuts the expected loss by **56%** (95% CI 52–61%).

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/figures/threshold_loss.narrow.dark.svg">
  <source media="(max-width: 600px)" srcset="docs/figures/threshold_loss.narrow.light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/threshold_loss.wide.dark.svg">
  <img src="docs/figures/threshold_loss.wide.light.svg" alt="Expected loss by alert threshold. At 0.003 the model loses $175K, against $400K at the default 0.5, but it flags 13.8% of legitimate transactions instead of 0.3%.">
</picture>

| On the 42 validation days | Threshold 0.003 | Default 0.5 |
|---|---|---|
| Expected loss (95% CI) | **$174,832** ($156,710–$193,460) | $399,670 ($353,376–$449,266) |
| Frauds missed, out of 4,064 | 625 | 2,262 |
| Legitimate transactions flagged | 13.8% | 0.3% |

The result depends on the assumed cost of a false alarm, $5 here:

| Cost of a false alarm | $1 | $5 | $10 | $20 | $50 |
|---|---|---|---|---|---|
| Loss cut with the best threshold for that cost | 77% | 56% | 43% | 28% | 11% |

- **Intervals** resample whole days, because transactions on the same day are not
  independent. They cover sampling variation, not future drift.
- **Out of sample:** the threshold chosen on the first 21 days (0.004) cuts the loss
  by 59% (95% CI 53–64%) on the next 21.
- **Fixed threshold:** above $19.65 per false alarm, keeping 0.003 loses more than 0.5.

Reproduce with `python scripts/threshold_loss_curve.py`, which needs the Kaggle files
and a trained model. The full output is in
[`artifacts/evaluation/threshold_loss_curve.json`](artifacts/evaluation/threshold_loss_curve.json).

### Kaggle Results (Phases 8–10)

The system was extended into a Kaggle-competitive investigation on the IEEE-CIS
leaderboard (late submissions), framed as four pre-registered hypotheses. Each
feature block was added on its own and scored on the frozen leaderboard, so
every gain is attributable:

| Step | Feature block | Public LB | Private LB |
|---|---|---|---|
| EXP-000 | production baseline (sklearn GB, numeric-only) | 0.8896 | 0.8749 |
| EXP-001 | LightGBM + native NaN | 0.9134 | 0.8877 |
| EXP-002 | categorical encodings | 0.9251 | 0.8968 |
| EXP-003 | time / amount / D-normalization | 0.9284 | 0.8998 |
| EXP-004 | minimal UID key | 0.9314 | 0.9032 |
| EXP-006 | full aggregation engine | 0.9377 | 0.9078 |
| EXP-007 | temporal-stability selection | 0.9344 | 0.9077 |

A single, explainable LightGBM reached **private LB 0.9078** — up from the
production baseline's 0.8749, a **+0.033** gain that is broad and incremental
rather than driven by any one "magic" block. Every claim traces to
[`docs/kaggle/submission-log.md`](docs/kaggle/submission-log.md).

**Honest placement.** Late submissions receive leaderboard scores but no rank.
Private 0.9078 sits around the **median of the 6,381 teams** on the frozen
leaderboard (1st place 0.9459; strongest public single model, Deotte, 0.9324).
This was a learning-focused single-model investigation, deliberately *without*
the multi-model ensembling and entity-linkage the top solutions used — the goal
was a decision system you can defend, not a rank.

The headline is the method, not the number: every gain was scored one block at a
time, compared with a DeLong test on an internal temporal holdout, and given an
honest verdict — four hypotheses returned inconclusive or rejected. Central
finding: **internal validation systematically overstates private-LB gains under
temporal drift**, and a seen/unseen-client diagnostic (holdout AUC 0.99 on known
clients vs 0.90 on new ones) explains why. Full write-up in
[`docs/kaggle/`](docs/kaggle/).

📓 **Public notebook:** [Fraud Detection in Dollars, Not
AUC](https://www.kaggle.com/code/brunoramosmartins/fraud-detection-in-dollars-not-auc)
— the cost-sensitive framing (threshold as a business decision, monetary
waterfall) that reframes the problem from AUC to dollars prevented.

---

## System Architecture

```mermaid
graph LR
    A[Raw Data<br/>IEEE-CIS] --> B[Training Pipeline<br/>src/pipelines/]
    B -->|model + metadata| C[(artifacts/models/)]
    C --> D[Scoring API<br/>app/main.py<br/>FastAPI · Docker]
    E[Transaction Simulator<br/>scripts/simulate_transactions.py] -->|POST /predict| D
    D -->|predictions log| F[(artifacts/monitoring/)]
    G[Reference Data] --> H[Monitor<br/>scripts/monitor_model.py<br/>PSI · EML]
    F --> H
    H -->|drift report| I[Retrain Trigger<br/>scripts/retrain_model.py]
    I -->|max PSI > threshold| B
```

---

## Skills Demonstrated

| Phase | Focus | Skills |
|---|---|---|
| **0** | System design | ML system architecture, cost modeling, metric design |
| **1** | Baseline modeling | Cost-sensitive threshold optimization, temporal validation |
| **2** | Statistical diagnostics | EDA, distribution analysis, class imbalance characterization |
| **3** | Advanced modeling | Model comparison, PR-AUC, Expected Monetary Loss framework |
| **4** | ML Engineering | Modular pipelines, artifact versioning, experiment tracking, unit tests |
| **5** | Deployment simulation | FastAPI, Docker, PSI drift monitoring, retraining automation |
| **6** | Communication | Executive reporting, trade-off analysis, technical documentation |
| **7** | Interview readiness | Architecture diagrams, ADRs, hyperparameter analysis, demo runbook |
| **8** | Kaggle-competitive modeling | LightGBM, entity/UID aggregation, DeLong AUC tests, pre-registered hypotheses, temporal-drift diagnostics |
| **9** | Production reintegration | Research-to-serving boundary (ADR-006), stateful feature builder, calibration analysis, TreeSHAP explainability, EML operating-point tuning |

---

## Project Phases

**Phase 0 — System Framing and Architecture**
Defined the business problem as cost-sensitive decision optimization. Designed the evaluation framework around Expected Monetary Loss rather than accuracy. Documented system scope, latency constraints, and architecture.
→ [`docs/01_system_scope.md`](docs/01_system_scope.md) · [`docs/04_architecture.md`](docs/04_architecture.md)

**Phase 1 — Baseline Modeling and Cost-Sensitive Evaluation**
Trained a Logistic Regression baseline. Implemented threshold sweep for EML minimization. Established temporal train/validation split to avoid data leakage.
→ [`docs/05_modeling_strategy.md`](docs/05_modeling_strategy.md)

**Phase 2 — Statistical Diagnostics**
Characterized dataset distributions, missing value patterns, and class imbalance. Identified high-cardinality categorical features and temporal structure.
→ [`docs/02_data_understanding.md`](docs/02_data_understanding.md) · [`docs/06_statistical_diagnostics.md`](docs/06_statistical_diagnostics.md)

**Phase 3 — Advanced Modeling and Model Comparison**
Trained and compared Logistic Regression, Random Forest, and Gradient Boosting under the same cost-sensitive framework. Selected GB as the deployed model.
→ [`docs/07_model_comparison.md`](docs/07_model_comparison.md) · [`notebooks/model_comparison_v1.ipynb`](notebooks/model_comparison_v1.ipynb)

**Phase 4 — ML Engineering Pipeline**
Refactored notebooks into a modular `src/` package. Implemented artifact versioning, experiment tracking, and a CLI training script. Added unit tests.
→ [`docs/08_ml_pipeline.md`](docs/08_ml_pipeline.md)

**Phase 5 — Deployment Simulation and Monitoring**
Built a FastAPI scoring service with feature contract enforcement. Containerized with Docker. Implemented PSI-based drift monitoring and automated retraining simulation.
→ [`docs/09_deployment_and_monitoring.md`](docs/09_deployment_and_monitoring.md)

**Phase 6 — Reporting and Technical Communication**
Executive summary, technical deep-dive, trade-off analysis, model limitations, and this README.
→ [`docs/10_executive_summary.md`](docs/10_executive_summary.md) · [`docs/11_technical_report.md`](docs/11_technical_report.md)

**Phase 7 — Interview Maximization**
Architecture diagrams, hyperparameter analysis, Architecture Decision Records, and extensions roadmap.
→ [`docs/diagrams/01_system_architecture.md`](docs/diagrams/01_system_architecture.md) · [`docs/14_hyperparameter_guide.md`](docs/14_hyperparameter_guide.md) · [`docs/decisions/`](docs/decisions/)

**Phase 8 — Kaggle-Competitive Modeling** *(extension)*
Reframed modeling as a pre-registered research question (H1–H4) on the IEEE-CIS leaderboard. Built a LightGBM pipeline with categorical encodings, time/amount features, and entity (UID) aggregations replicating the competition's winning technique. Every experiment registered before running and every submission logged before upload; AUC comparisons via the DeLong test on a temporal holdout. Reached single-model private LB 0.9078 and established that internal validation overstates private-LB gains under temporal drift.
→ [`docs/kaggle/research.md`](docs/kaggle/research.md) · [`docs/kaggle/gap-analysis.md`](docs/kaggle/gap-analysis.md) · [`docs/kaggle/fe-playbook.md`](docs/kaggle/fe-playbook.md) · [`docs/kaggle/validation-and-selection-playbook.md`](docs/kaggle/validation-and-selection-playbook.md)

**Phase 9 — Production Reintegration** *(extension)*
Ported the serving-feasible Kaggle feature blocks into the production system under an explicit boundary decision (ADR-006): categorical encodings as frozen lookup tables, row-local time/amount/D-normalization features, LightGBM with native NaN handling — UID aggregations deliberately excluded (they require a client feature store and their gains concentrate on already-seen clients). Retrained locally, re-swept the EML operating point on a finer grid (0.003, −9.4% expected loss vs the clipped grid), ran a leak-free isotonic calibration test (not adopted: monotone calibration cannot improve optimal-threshold EML), and added per-prediction TreeSHAP explanations. Served holdout AUC: 0.861 → 0.930.
→ [`docs/decisions/ADR-006-kaggle-features-vs-serving.md`](docs/decisions/ADR-006-kaggle-features-vs-serving.md) · [`docs/decisions/ADR-007-lightgbm-over-sklearn-gb.md`](docs/decisions/ADR-007-lightgbm-over-sklearn-gb.md) · [`scripts/calibration_check.py`](scripts/calibration_check.py) · [`scripts/shap_analysis.py`](scripts/shap_analysis.py)

---

## Quick Start

```bash
# Clone and install
git clone https://github.com/brunoramosmartins/fraud-detection-ml.git
cd fraud-detection-ml
make setup                   # creates .venv and installs the project + dev extras

# Full demo pipeline (train + test)
make demo

# Or step by step
make train                   # train the served LightGBM v2 model
make test                    # run the test suite with coverage
make api                     # start API on port 8000 (Terminal 1)
make simulate                # score 500 transactions (Terminal 2)
make monitor                 # compute PSI and performance metrics
```

### Manual Setup (without Make)

```bash
python -m venv .venv && source .venv/Scripts/activate  # Windows
pip install -e ".[dev]"
python scripts/train_model.py --model lgbm --config configs/model_lgbm_v2.yml
python -m pytest tests/ -v
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Place the IEEE-CIS dataset files in `data/raw/` before training:
- `train_transaction.csv`
- `train_identity.csv`

---

## Repository Structure

```
fraud-detection-ml/
│
├── app/                        # FastAPI scoring service
│   └── main.py                 #   POST /predict · GET /health
│
├── src/                        # Core library
│   ├── data/                   #   Loader, schema validation, temporal split
│   ├── features/               #   Feature registry and pipeline
│   ├── models/                 #   Metrics, training factory, artifact management
│   ├── pipelines/              #   End-to-end training pipeline
│   └── utils/                  #   Config, tracking, PSI drift
│
├── scripts/                    # Operational scripts
│   ├── train_model.py          #   CLI training entrypoint
│   ├── evaluate_model.py       #   End-to-end model evaluation
│   ├── simulate_transactions.py#   Batch scoring simulation
│   ├── monitor_model.py        #   Drift + performance monitoring
│   └── retrain_model.py        #   Conditional retraining trigger
│
├── tests/                      # Unit tests (28 passing)
│   ├── test_api_scoring.py
│   ├── test_data_loader.py
│   ├── test_drift_metrics.py
│   ├── test_factory.py
│   ├── test_features.py
│   └── test_metrics.py
│
├── configs/                    # Training configurations (YAML: GB, LR, RF)
├── docs/                       # Documentation (Phases 0–7)
│   ├── diagrams/               #   Architecture diagrams (Mermaid)
│   ├── decisions/              #   Architecture Decision Records (ADR-001–005)
│   └── *.md                    #   Phase documents, trade-offs, limitations
├── notebooks/                  # Exploratory and reporting notebooks
├── artifacts/                  # Model artifacts and run metadata
│   ├── models/                 #   Trained models + metadata JSON
│   └── runs/                   #   Experiment run records
│
├── Dockerfile
├── docker-compose.yml          # One-command deployment
├── Makefile                    # One-command demo pipeline
├── pyproject.toml              # Project metadata, dependencies, tool config (pytest, ruff)
├── .pre-commit-config.yaml     # Ruff linting and formatting hooks
├── .github/workflows/ci.yml   # CI: lint + test + coverage
└── CONTRIBUTING.md             # Dev setup and commit conventions
```

---

## Documentation Index

| Document | Audience | Description |
|---|---|---|
| [`docs/10_executive_summary.md`](docs/10_executive_summary.md) | Business | Non-technical summary with monetary impact |
| [`docs/11_technical_report.md`](docs/11_technical_report.md) | Engineering | Architecture, modeling decisions, production gap |
| [`docs/12_trade_off_analysis.md`](docs/12_trade_off_analysis.md) | Engineering | 6 trade-offs with rejected alternatives |
| [`docs/13_model_limitations.md`](docs/13_model_limitations.md) | Engineering | 7 limitations and failure modes |
| [`docs/14_hyperparameter_guide.md`](docs/14_hyperparameter_guide.md) | Engineering | GB hyperparameter reasoning and sensitivity |
| [`docs/diagrams/01_system_architecture.md`](docs/diagrams/01_system_architecture.md) | Engineering | 5 Mermaid diagrams (topology, request flow, startup) |
| [`docs/decisions/`](docs/decisions/) | Engineering | 5 Architecture Decision Records (ADR-001–005) |
| [`docs/15_extensions_roadmap.md`](docs/15_extensions_roadmap.md) | Engineering | 13 concrete next steps toward production |
| [`docs/09_deployment_and_monitoring.md`](docs/09_deployment_and_monitoring.md) | Engineering | Deployment and monitoring guide |
| [`notebooks/06_results_dashboard.ipynb`](notebooks/06_results_dashboard.ipynb) | All | Visual metrics dashboard (ROC, PR, confusion matrix, EML) |

---

## Dataset

This project uses the [IEEE-CIS Fraud Detection dataset](https://www.kaggle.com/c/ieee-fraud-detection) (Kaggle).

- ~590,000 e-commerce transactions
- ~3.5% fraud rate
- Transaction and identity tables joined on `TransactionID`
- Raw data is not included in this repository

---

## Disclaimer

This project uses the IEEE-CIS dataset as a proxy for real banking data. Cost parameters, fraud rates, and operational assumptions are simulated for portfolio and educational purposes. This system is not intended for production deployment without additional validation, security review, and regulatory compliance assessment.
