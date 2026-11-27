# OTTO Multi-Objective Recommender System

> Session-based recommendation pipeline predicting next clicks, carts and orders from real-world e-commerce data — Kaggle Competition.

---

## Table of contents

1. [Project overview](#1-project-overview)
2. [Dataset](#2-dataset)
3. [Pipeline](#3-pipeline)
4. [Project structure](#4-project-structure)
5. [Installation](#5-installation)
6. [Usage](#6-usage)
7. [Results](#7-results)
8. [Limitations and future work](#8-limitations-and-future-work)

---

## 1. Project overview

This project addresses the [OTTO Multi-Objective Recommender System](https://www.kaggle.com/competitions/otto-recommender-system) Kaggle competition. The goal is to predict, for each user session, which items will be clicked, added to cart, and ordered next.

The pipeline follows a **two-stage approach**:

```
Stage 1 — Candidate generation   →   reduce 1.8M items to ~50 candidates per session
Stage 2 — Re-ranking with LightGBM  →  rank candidates using behavioral features
```

This design balances recall (finding the right items) with precision (ranking them correctly), and is the approach used by top solutions in the competition.

---

## 2. Dataset

| Property | Value |
|---|---|
| Source | [Kaggle — OTTO RecSys](https://www.kaggle.com/competitions/otto-recommender-system) |
| Training sessions | 12,899,779 |
| Total events | 216,716,096 |
| Unique items | ~1,855,603 |
| Event types | `clicks`, `carts`, `orders` |
| Time span | 2022-07-31 → 2022-08-28 (28 days) |
| File size | ~10.5 GB (train.jsonl) |

Each session is a JSON object:

```json
{
  "session": 12345,
  "events": [
    {"aid": 1001, "ts": 1659304800025, "type": "clicks"},
    {"aid": 1002, "ts": 1659304900000, "type": "carts"},
    {"aid": 1002, "ts": 1659305000000, "type": "orders"}
  ]
}
```

---

## 3. Pipeline

### Step 1 — Temporal analysis

Identify the time boundaries of the dataset to design a meaningful train/validation split.

```
Dataset spans 28 days (Jul 31 → Aug 28, 2022)
Cutoff: Aug 21 → last week reserved for validation
```

### Step 2 — Sampling (5%)

Due to hardware constraints, 5% of sessions are sampled using a **combined temporal + random** strategy:

- Sessions whose last event falls **before Aug 21** → `train_sample.jsonl` (~380k sessions)
- Sessions whose last event falls **after Aug 21** → `valid_sample.jsonl` (~265k sessions)

### Step 3 — Flattening (jsonl → parquet)

Nested JSON sessions are flattened into tabular format and saved as parquet for fast reading:

| session | aid | ts | type |
|---|---|---|---|
| 12345 | 1001 | 1659304800025 | clicks |
| 12345 | 1002 | 1659304900000 | carts |

```
train_flat.parquet  →  3,912,034 rows
valid_flat.parquet  →  6,935,565 rows
```

### Step 4 — Validation split (last-event split)

For each validation session, the last event is held out as ground truth:

```
valid_input.parquet   →  6,669,460 rows  (input to the model)
valid_labels.parquet  →    266,105 rows  (ground truth)
  - clicks :  244,580
  - carts  :   10,259
  - orders :   11,266
```

### Step 5 — Co-visitation matrix

A co-visitation matrix is computed on the training set. For each pair of items (A, B), it counts how many times they appear in the same session within a sliding window of 5 events.

```
covisit_matrix.parquet  →  13,234,254 pairs
```

This matrix is the backbone of candidate generation.

### Step 6 — Candidate generation (3 sources)

For each validation session, candidates are generated from three sources and merged:

| Source | Description | Candidates |
|---|---|---|
| Co-visitation | Top co-occurring items with session items | ~20 |
| Items already seen | Items the user already interacted with | all |
| Global top items | 20 most popular items overall | 20 |

```
candidates_enriched.parquet  →  14,154,623 rows
```

Enriching candidates from 3 sources improved positive coverage:

| Type | Before enrichment | After enrichment |
|---|---|---|
| Clicks | 13,910 | 100,684 (+7×) |
| Carts | 196 | 9,112 (+46×) |
| Orders | 48 | 10,987 (+228×) |

### Step 7 — Feature engineering

For each (session, candidate) pair, the following features are computed:

**Item-level features** (from training set):
- Total events, clicks, carts, orders
- Order-to-click ratio

**Session-level features** (from validation input):
- Session length, duration, unique items
- Number of clicks, carts, orders in session

**Interaction features:**
- Co-visitation score
- Whether the candidate was already seen in the session

Three labeled datasets are produced (one per event type), with binary labels (1 = ground truth, 0 = negative):

```
features_clicks.parquet  →  14,154,623 rows  |  100,684 positives (0.71%)
features_carts.parquet   →  14,154,623 rows  |    9,112 positives (0.06%)
features_orders.parquet  →  14,154,623 rows  |   10,987 positives (0.08%)
```

### Step 8 — LightGBM training

Three independent LightGBM binary classifiers are trained, one per event type. Class imbalance is handled via `scale_pos_weight`.

```python
params = {
    "objective":         "binary",
    "metric":            "auc",
    "learning_rate":      0.05,
    "num_leaves":         64,
    "min_data_in_leaf":   20,
    "scale_pos_weight":   int(n_neg / n_pos),
}
```

```
lgb_clicks.txt
lgb_carts.txt
lgb_orders.txt
```

### Step 9 — Evaluation (Recall@20)

For each session, the top 20 candidates are selected by predicted score and compared to ground truth.

**Metric:**

```
Recall@20 = |predicted top 20 ∩ ground truth| / min(|ground truth|, 20)
```

**Final weighted score (official OTTO metric):**

```
Score = 0.10 × Recall@20_clicks
      + 0.30 × Recall@20_carts
      + 0.60 × Recall@20_orders
```

---

## 4. Project structure

```
otto-data/
├── train.jsonl                  ← raw training data (original)
├── test.jsonl                   ← raw test data (original)
├── sample_submission.csv        ← submission format reference
├── train_sample.jsonl           ← sampled train sessions (5%)
├── valid_sample.jsonl           ← sampled valid sessions (5%)
├── train_flat.parquet           ← flattened train DataFrame
├── valid_flat.parquet           ← flattened valid DataFrame
├── valid_input.parquet          ← validation input (all but last event)
├── valid_labels.parquet         ← validation ground truth (last event)
├── covisit_matrix.parquet       ← co-visitation pair counts
├── candidates_enriched.parquet  ← enriched candidates per session
├── features_clicks.parquet      ← features + labels for clicks
├── features_carts.parquet       ← features + labels for carts
├── features_orders.parquet      ← features + labels for orders
├── lgb_clicks.txt               ← trained LightGBM model (clicks)
├── lgb_carts.txt                ← trained LightGBM model (carts)
├── lgb_orders.txt               ← trained LightGBM model (orders)
└── submission.csv               ← final Kaggle submission file
```

---

## 5. Installation

```bash
pip install polars lightgbm kaggle
```

Download the dataset:

```bash
kaggle competitions download -c otto-recommender-system -p ./otto-data
unzip ./otto-data/otto-recommender-system.zip -d ./otto-data
```

---

## 6. Usage

Run the full pipeline end-to-end:

```python
from pipeline import run_pipeline
run_pipeline()
```

Or run each step individually in the notebooks provided.

---

## 7. Results

| Metric | Score |
|---|---|
| Recall@20 — clicks | 36.51% |
| Recall@20 — carts | 70.37% |
| Recall@20 — orders | 78.12% |
| **Weighted final score** | **~65%** |

Carts and orders show strong recall, which is the most business-critical signal — recommending items users will actually purchase rather than just browse.

---

## 8. Limitations and future work

| Limitation | Possible improvement |
|---|---|
| Only 5% of data used | Train on 100% with more RAM or cloud |
| Co-visitation only (no semantics) | Add Item2Vec or product embeddings |
| 100 boosting rounds | Increase to 300+ with early stopping |
| No temporal features | Add hour of day, day of week |
| Single candidate source | Add BM25 or ANN retrieval |
