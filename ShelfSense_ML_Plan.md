# ShelfSense — End-to-End Machine Learning Engineering & Implementation Plan

> **Document Role:** Production-grade, audit-ready engineering blueprint translating [ShelfSense.docx](file:///C:/Users/anura/OneDrive/Desktop/Shelf%20Sense/ShelfSense.docx) and the four verified datasets in `data/` into a rigorous, reproducible, decision-focused ML system.  
> **Revision:** v2.3 — Phase 0 amendments applied (2026-12-20): recovery retains observed sales in flagged hours (label-noise floor), hourly profiles frozen to the 06:00–22:00 window, `discount == 0.0` treated as a placeholder regime, FoodKeeper unopened-core precedence fixed, psd rounding rule and exact 180-store holdout allocation frozen, Favorita pre-opening/closure split with PRODUCE start 2015-06-01 and earthquake window ending 2016-04-24, Instacart ceiling frozen at 59.86% recall, train-vs-eval weather audit moved to Phase 4 unlock, and Colab Python corrected to 3.13 (actual runtime). No architecture, claim-protocol, or phase-order changes from v2.2. v2.2 — Audit-ready Colab-to-Local architecture: incorporates single-shot `eval.parquet` unlock (Drive `data_locked/` + notebook-scanning AST lock guard), GitHub code-sync contract (`git_commit_hash` in bundle manifest), official uncensored scoring protocol, unseen-store spatial holdout, protection-period cumulative quantiles + **policy-own `IP_eff`** (`ℓ ∈ {0, 1, 2}`), pre-frozen matched-service evaluation with DOW-aware baselines, decision-time-legal headline features, continuous 14–28d pre-eval warm-up, dual-recovery anti-circularity requirement, shrink-benchmark plausibility gate, analytic sell-through risk scoring, precomputed full-grid dashboard data contract (`≤ 250 MB`), and **React + FastAPI local serving** on a Python `3.13` venv matching Colab pins (Colab runtime verified 3.13.18 in Phase 0).  
> **Architecture in One Line:** **FreshRetailNet-50K** = claim core (**USDA FoodKeeper** embedded inside it for shelf-life sensitivity), **Favorita** = standalone seasonality & long-horizon benchmark module, **Instacart** = standalone customer behavior module — **zero joins between datasets**. **Compute Split:** All preprocessing, training, replay, and evaluation run on **Google Colab**; exported models & precomputed artifacts power the **local FastAPI backend + frontend dashboard**.

---

## 1. Executive Summary & Architectural Contract

### 1.1 Project Vision (from `ShelfSense.docx`)
A typical retail ML project stops at predicting tomorrow's sales. **ShelfSense** converts calibrated predictions into **daily operational decisions** for perishable goods:
- **How much to order** (balancing stockout/lost-sales risk against spoilage/waste risk under demand uncertainty and replenishment lead time).
- **When to flag markdown risk** (aging-stock flags; simulated discount scenarios only when elasticity assumptions are explicitly turned on).
- **Which products are most likely to go to waste** (analytic sell-through / expiry-risk ranking).

The core evaluation criterion from `ShelfSense.docx` is explicit: **evaluate the quality of the decisions (waste, lost sales, stock availability, relative operating savings), not just the accuracy of the predictions** — and **clearly separate observed data from simulated/assumed parameters**.

### 1.2 Why This 4-Dataset Stack Replaces `ShelfSense.docx`'s "Potential Sources"
`ShelfSense.docx` listed M5 Forecasting, Favorita, UCI Online Retail II, weather data, and holidays as *candidate* sources. The actual workspace stack is strictly stronger:

| Project Need | `ShelfSense.docx` Suggestion | Actual Dataset in `data/` | Why This Upgrade Matters |
|---|---|---|---|
| Perishable demand + external drivers | M5 + separate weather/holidays | **FreshRetailNet-50K** | Includes hourly sales, **hourly stockout flags**, discounts, holidays, and weather across 898 stores × 865 perishable SKUs — enables *uncensored demand recovery*. |
| Multi-year seasonality | Favorita / M5 | **Corporación Favorita** | 4.6 years of daily data (2013–2017) with 9 perishable families, promotions, Ecuadorian holidays, oil prices, and store clusters — ideal for annual seasonality & long-horizon benchmarks. |
| Customer basket behavior | UCI Online Retail II | **Instacart Market Basket** | 3.42M real *grocery* orders (not giftware/wholesale), 206k users, reorder flags, and perishable departments (`produce`, `dairy eggs`, `bakery`, `deli`, `meat seafood`). |
| Shelf-life / expiry grounding | Purely synthetic assumptions | **USDA FoodKeeper JSON** | Real USDA/FSIS storage-life ranges for 661 food items used to ground sensitivity windows (`1/2/3/5` days) rather than arbitrary constants. |

### 1.3 System Architecture (Strict No-Join Isolation + Single-Shot Eval Gate)

```mermaid
flowchart TD
    subgraph CORE["Track A: Claim Core (FreshRetailNet-50K + FoodKeeper)"]
        FRN["FreshRetailNet-50K\n4.5M train (90d) + 350K locked eval (7d)\n898 stores × 865 SKUs"]
        FK["USDA FoodKeeper JSON\n661 foods → L ∈ {1, 2, 3, 5}d\nshelf-life regimes (simulated)"]
        REC["A2. Dual Demand Recovery (R2 & R3)\nFrozen per CV fold; psd-stratified masking test"]
        FC["A4. Decision-Time-Legal Forecasting\nProtection-period totals (ℓ ∈ {0,1,2})\nLinear, RF, LGBM, XGB, CatBoost + Quantiles + CQR"]
        RISK["A6. Expiry / Waste-Risk\nPrimary: Analytic CDF sell-through prob\nSecondary: Calibrated classifier (simulated)"]
        SIM["A5. FEFO Inventory Replay Simulator\nContinuous 14–28d warm-up\nPre-frozen matched-service (90% / 95%)"]
        LOCK{{"SINGLE-SHOT EVAL UNLOCK\n(Phase 4 — Manifest-Locked)\nScore forecasts + replay ONCE"}}
        FRN --> REC --> FC --> SIM
        FK -. "shelf-life sensitivity\n(no SKU name join)" .-> SIM
        FC --> RISK --> SIM
        SIM -. "All models, policies & thresholds\nfrozen on CV BEFORE unlock" .-> LOCK
    end

    subgraph SEAS["Track B: Seasonality Module (Separate Scorecard)"]
        FAV["Corporación Favorita\n3.0M train rows (2013–2017)\n54 stores × 33 families"]
        SMOD["Annual Seasonality Decomposition\n+ Long-Horizon Benchmark\n(16d / 28d / 90d)"]
        FAV --> SMOD
    end

    subgraph CUST["Track C: Customer Module (Separate Scorecard)"]
        INS["Instacart Market Basket\n3.42M orders, 206k users\n32.4M prior order-products"]
        CMOD["Pairwise Co-Purchase Rules\n+ Reorder Prediction (GBDT/RF)\n+ K-Means Segments"]
        INS --> CMOD
    end

    LOCK --> EXPORT["Colab → Local Export Bundle\nmodels/ + artifacts/ + manifests\n(pinned versions + SHA-256)"]
    SMOD --> EXPORT
    CMOD --> EXPORT
    EXPORT --> APP["Local Serving & App Plane\nFastAPI Backend + Frontend / Dashboard\n(OBSERVED | SIMULATED | BENCHMARK)"]
```

> **Non-Negotiable Isolation Rule:** No entity joins, no synthetic foreign keys, and no pooled claims across FreshRetailNet-50K, Favorita, and Instacart. FoodKeeper is the **only** external input entering Track A, and only as a transparently labeled **category-anchored sensitivity regime** (never as a fabricated SKU-name join, because FreshRetailNet SKU IDs are anonymized integers).  
> **Compute Boundary Rule:** Zero raw-dataset training runs locally. **Google Colab** executes Phases 0–6 and writes checkpointed artifacts to Google Drive; the **local machine** downloads only the verified `export_bundle/` (trained models, scorecards, manifests, and compact UI-ready Parquet/JSON tables) to build the backend API and frontend.

### 1.4 Traceability Matrix — `ShelfSense.docx` → ML Plan

| `ShelfSense.docx` Requirement | Where It Lives in This Plan | Concrete Deliverable |
|---|---|---|
| Demand forecasting | Track A (A4) & Track B | Official uncensored daily scoring + protection-period cumulative totals (`ℓ ∈ {0,1,2}`); 16/28/90d benchmark |
| Expiry and waste-risk prediction | Track A (A5 + A6) | FEFO aging simulation + **analytic sell-through risk score** (primary) + classifier ranking layer (secondary, simulated) |
| Customer purchasing pattern analysis | Track C | Pairwise co-purchase rules, reorder classifier (with candidate ceiling), K-Means personas |
| Seasonal trend detection | Track B (+ short-horizon DOW/lagged-temp in Track A) | STL/MSTL/Fourier annual curves, holiday uplift indices, perishable family seasonality |
| Prediction uncertainty estimation | Track A (A4) & Track B | Direct **protection-period** quantile regression (`q10..q90`) + rolling-recalibrated CQR |
| Inventory recommendations | Track A (A5) + Dashboard | Action table: `Reorder X` / `Maintain` / `Markdown Risk Flag` (specific `%` discount shown only under explicit `η` scenario) |
| **Algorithm: Linear Regression** | Track A (Ridge/Quantile), Track B (Fourier+Ridge), Track C (Logistic baseline) | Interpretable linear benchmark & seasonality regression |
| **Algorithm: Random Forest** | Track A (sampled baseline), Track C (reorder baseline) | Bagged-tree benchmark vs boosted trees |
| **Algorithm: LightGBM** | Track A (primary core + quantile + risk layer), Track B, Track C | Fast histogram GBDT for million-row tabular data |
| **Algorithm: XGBoost** | Track A (challenger + quantile), Track B, Track C | Cross-family ensemble & robustness comparison |
| **Algorithm: CatBoost** | Track A (native categoricals), Track B, Track C | High-cardinality categorical challenger |
| **Algorithm: Quantile Regression** | Track A (direct protection-period pinball loss + Linear quantile + rolling CQR) | Drives Newsvendor order-up-to & analytic expiry probability |
| **Algorithm: K-Means Clustering** | Track C (customer segments) | Behavioral personas + elbow/silhouette/ARI validation |

---

## 2. Dataset Inventory & Verified Empirical Profiles

All facts below were verified directly against the files in `C:\Users\anura\OneDrive\Desktop\Shelf Sense\data\`.

### 2.1 Track A Primary — `data/IncFreshRetailNet-50K/`
| File | Size | Rows | Row Groups | Date Range | Nulls |
|---|---:|---:|---:|---|---:|
| `train.parquet` | 101.51 MB | **4,500,000** (50,000 series × 90d) | 4,500 | `2024-03-28` → `2024-06-25` (90 days) | **0** across all 19 cols |
| `eval.parquet` | 8.05 MB | **350,000** (50,000 series × 7d) | 350 | `2024-06-26` → `2024-07-02` (7 days) | **0** across all 19 cols |

**Verified Schema (19 columns, Parquet v2, SNAPPY compressed, arrow 17.0.0):**
- **Hierarchy IDs (anonymized integers, no text names):** `city_id` (`0..17`, 18 cities), `store_id` (`0..897`, 898 stores), `management_group_id` (`0..6`, 7 groups), `first_category_id` (`0..31`, 32), `second_category_id` (`0..83`, 84), `third_category_id` (`0..232`, 233), `product_id` (`0..864`, 865 SKUs).
- **Time & Target:** `dt` (UTF8 string `YYYY-MM-DD`), `sale_amount` (`DOUBLE`, train min `-0.0` / max `44.9`; eval min `-0.0` / max `49.9` — normalized relative sales units).
- **Hourly Sequences (nested `LIST`, 24 elements per row → 108M elements in train, 8.4M in eval):**
  - `hours_sale` (`LIST<DOUBLE>`) — normalized sales per hour `0..23`.
  - `hours_stock_status` (`LIST<INT64>`, values `{0, 1}`) — hourly stockout flag.
  - `stock_hour6_22_cnt` (`INT32`, range `0..16`) — count of stockout hours between 06:00 and 22:00.
- **Commercial & Calendar Drivers:** `discount` (`DOUBLE`, train `0.0..1.088`, eval `0.0..1.0`), `holiday_flag` (`0/1`), `activity_flag` (`0/1`).
- **Weather Drivers:** `precpt` (train `0.0..42.5`, eval `0.49..14.84`), `avg_temperature` (train `12.06..30.88°C`, eval `26.40..32.29°C`), `avg_humidity` (train `27.35..100.0`, eval `51.47..86.38`), `avg_wind_level` (train `0.97..3.85`, eval `1.05..3.68`).

**Critical Data Quirks & Limits Discovered:**
1. **No text names, no unit prices, no COGS, no expiry/waste logs, no delivery lead-time column.**
2. **Covariate shift (`train` → `eval`):** `eval` (`2024-06-26` → `2024-07-02`) is uniformly hotter (`avg_temperature` `26.4–32.3°C` vs `12.1–30.9°C` in train), breaking exchangeability for conformal intervals.
3. **`discount` range (`0.0..1.088`) — RESOLVED in Phase 0:** `discount` is a *price multiplier* (`0.8 = 20% off`, `1.0 = full price`). `discount == 0.0` (16,039 rows, ~5.17% of sales volume, mean sale 14.475) is a **placeholder regime, not a 100% discount**: set it to missing and add `is_discount_placeholder`; clip `>1.0` (34 rows, max 1.088) to `1.0`. Target-day `discount` is **ORACLE-only** (`discount_is_planned = false`); LEGAL uses cleaned lagged discount + placeholder flag only.
4. **`hours_stock_status` sign convention — RESOLVED in Phase 0:** `1 = stockout` (`sum(hours_stock_status[6:22]) == stock_hour6_22_cnt` on 100% of rows); recorded as `stockout_flag_value: 1` in config and propagated programmatically, never hardcoded in recovery/scoring text.
5. **Normalized sales (`-0.0` float sign):** Sanitize `-0.0 → 0.0`. Report **relative metrics (% unsold stock reduction, % lost-sales change, fill rate, normalized unit-days)** — never fabricate dollar totals as real.
6. **Memory footprint of nested lists:** Unrolling `4.5M × 24 = 108M` rows into pandas naively will blow RAM. Use **DuckDB / Polars / PyArrow vectorized list ops** or chunked row-group streaming.
7. **Target-day weather is realized, not forecast:** Realized `eval` weather cannot be used in the deployable headline model (see Section 5.3).

---

### 2.2 Track A Sensitivity Reference — `data/foodkeeper.json`
- **File:** 0.63 MB JSON, **USDA/FSIS FoodKeeper Data v128** (latest `Modified_Date`: `2018-09-06` — note dataset age).
- **6 Sheets:** `Version` (21 rows), `Category` (25 categories/subcategories), `Product` (**661 food items**, 38 sparse attributes), `CookingTips` (93), `CookingMethods` (89), `Data Dictionary` (62).
- **Nested Quirks:** Every row is stored as a list of single-key dicts (`[{"ID": 1.0}, {"Name": "Butter"}, ...]`). Storage fields span **9 sub-regimes**: `Pantry`, `DOP_Pantry`, `Pantry_After_Opening`, `Refrigerate`, `DOP_Refrigerate`, `Refrigerate_After_Opening`, `Refrigerate_After_Thawing`, `Freeze`, `DOP_Freeze`.
- **Unit Heterogeneity:** `Months` (509 entries), `Days` (251), `Years` (120), `Weeks` (113), `Not Recommended` (60), `Package use-by date` (35), `Indefinitely` (12), `When Ripe` (12), `Hours` (4). Only **586 / 661** products have at least one numeric `DOP/Refrigerate/Pantry` minimum.
- **Verified Perishable Category Medians (unopened `DOP_Refrigerate` → `Refrigerate` → `DOP_Pantry` → `Pantry`):**

| FoodKeeper Category | n (with numeric range) | Median Midpoint | P25–P75 | Representative Items |
|---|---:|---:|---:|---|
| Poultry / Fresh | 16 | **1.5 d** | 1.5–1.5 d | Chicken / Turkey / Ground poultry (1–2 d) |
| Seafood / Fresh | 5 | **1.5 d** | 1.5–3.5 d | Lean & fatty fish (1–2 d) |
| Seafood / Shellfish | 13 | **2.0 d** | 2.0–3.5 d | Scallops, shrimp, squid (1–3 d) |
| Meat / Fresh | 49 | **4.0 d** | 4.0–4.0 d | Fresh beef cuts (3–5 d) |
| Deli & Prepared Foods | 35 | **4.0 d** | 3.5–14.0 d | Prepared poultry/deli (3–4 d) |
| Baked Goods / Bakery | 18 | **5.0 d** | 1.5–75.0 d | Artisan vs commercial bread (14–18 d) vs cookies |
| Produce / Fresh Fruits | 33 | **7.0 d** | 3.5–17.5 d | Apricots (2–5 d), avocados (3–4 d), apples (28–42 d) |
| Produce / Fresh Vegetables | 67 | **8.5 d** | 4.5–17.5 d | Asparagus (3–4 d), artichokes (7–14 d) |
| Dairy Products & Eggs | 37 | **14.0 d** | 8.5–90.0 d | Buttermilk (7–14 d), butter (30–60 d), cheese (180 d) |

> **Engineering Insight:** Category medians in Bakery (`5d`, p75 `75d`) and Dairy (`14d`, p75 `90d`) are skewed by shelf-stable/hard items (cookies, hard cheese). **Do not** blindly take raw category medians; anchor the simulation sweep to **short-life retail perishables (`L ∈ {1, 2, 3, 5}` days)** — directly supported by FoodKeeper's Poultry/Seafood (`1–2 d`), Fresh Meat/Deli/Soft Produce (`3–5 d`) — and clearly state that USDA FoodKeeper gives *consumer storage guidance*, not commercial retail sell-by/cold-chain expiry dates.

---

### 2.3 Track B Standalone — `data/store-sales-time-series-forecasting/` (Corporación Favorita)
| File | Size | Rows | Key Details / Nulls |
|---|---:|---:|---|
| `train.csv` | 116.16 MB | **3,000,888** | `2013-01-01` → `2017-08-15` (1,684 unique dates), 54 stores × 33 families, **0 nulls**, **31.3% zero sales** (939,130 rows), 0 negative sales, `onpromotion > 0` in 20.4% (611,329 rows) |
| `test.csv` | 0.97 MB | 28,512 | `2017-08-16` → `2017-08-31` (16 days), **no target `sales`** (cannot evaluate against test) |
| `stores.csv` | <0.01 MB | 54 | 22 cities, 16 states, 5 store types (`D`:18, `C`:15, `A`:9, `B`:8, `E`:4), 17 clusters |
| `holidays_events.csv` | 0.02 MB | 350 | Types: `Holiday`(221), `Event`(56), `Additional`(51), `Transfer`(12), `Bridge`(5), `Work Day`(5); Locales: National(174), Local(152), Regional(24); **`transferred=True`: 12 rows** |
| `oil.csv` | 0.02 MB | 1,218 | `2013-01-01` → `2017-08-31`, **43 missing `dcoilwtico`** + missing weekends/holidays |
| `transactions.csv` | 1.48 MB | 83,488 | `2013-01-01` → `2017-08-15`, 54 stores — **absent in test horizon (leakage trap!)** |
| `sample_submission.csv` | 0.33 MB | 28,512 | Submission template only (not used) |

**Verified Perishable Families (9 of 33):** `BREAD/BAKERY`, `DAIRY`, `DELI`, `EGGS`, `MEATS`, `POULTRY`, `PREPARED FOODS`, `PRODUCE`, `SEAFOOD`. (Remaining 24 = grocery/beverages/frozen/general merchandise, retained as context/benchmark contrast.)

**Critical Data Quirks & Traps:**
1. **Missing calendar dates & hidden store closures:** `2013-12-25`, `2014-12-25`, `2015-12-25`, `2016-12-25` are missing entirely, AND individual stores have **additional full-closure days** (all 33 families simultaneously `0.0`). Detect and flag both explicitly!
2. **Early reporting artifacts:** Verify early `PRODUCE` zeros and the **2013 `DAIRY` / `POULTRY` level shift** (store rollout / data-system change); add a `train_start = 2014-01-01` sensitivity check alongside full history.
3. **Transferred holidays:** Rows with `transferred == True` were *normal working days*; the actual holiday moved to the matching `type == 'Transfer'` row.
4. **2016 Ecuador earthquake (`2016-04-16`):** Multi-week demand shock requiring an **explicit `is_earthquake_window` indicator** (do not rely solely on a single-day row in `holidays_events.csv`).
5. **Horizon-alignment leakage (`transactions.csv` AND `oil.csv`):** Never use same-day `transactions` or future `oil` values; align **both** strictly to forecast origin `t - h`.
6. **Family-level only:** No SKU IDs, no stockouts, no expiry, no waste — **never claim waste reduction from Favorita**.

---

### 2.4 Track C Standalone — `data/Instacart-Market-Basket/`
| File | Size | Rows | Key Details / Nulls |
|---|---:|---:|---|
| `orders.csv` | 103.92 MB | **3,421,083** | **206,209 unique users**. `eval_set`: `prior` (3,214,874 / 206,209 users), `train` (131,209 / 131,209 users), `test` (75,000 / 75,000 users). **206,209 nulls in `days_since_prior_order`** (= each user's `order_number == 1`) |
| `order_products__prior.csv` | 550.80 MB | **32,434,489** | `order_id, product_id, add_to_cart_order, reordered`, **0 nulls** |
| `order_products__train.csv` | 23.54 MB | **1,384,617** | Ground-truth next-order baskets for the 131,209 `train` users, **0 nulls** |
| `products.csv` | 2.07 MB | 49,688 | `product_id, product_name, aisle_id, department_id`, **0 nulls** |
| `aisles.csv` | <0.01 MB | 134 | `aisle_id, aisle` |
| `departments.csv` | <0.01 MB | 21 | Perishable focus: `dairy eggs`(3,449), `produce`(1,684), `bakery`(1,516), `deli`(1,322), `meat seafood`(907); **`missing` dept has 1,258 products** |

**Critical Data Quirks & Limits:**
1. **`order_products__test.csv` does NOT exist.** Exclude the 75,000 `test` users from supervised reorder evaluation.
2. **Candidate-set ceiling:** A `(user, prior_product)` formulation **cannot predict first-time products** never bought in `prior` — explicitly measure and report that mathematical ceiling on basket F1!
3. **`days_since_prior_order` capped at `30.0`:** Right-censored! Summing capped values **distorts `days_since_last_bought`** for infrequent shoppers.
4. **Scale:** 32.4M rows in `order_products__prior.csv` — convert to partitioned Parquet once and query in DuckDB/Polars.
5. **No prices, no quantities, no calendar dates:** Segments are **behavior-only**, not monetary RFM.

---

## 3. Environment, Colab-to-Local Workflow & Repository Blueprint

### 3.1 Two-Plane Compute, Git Sync & Environment Split

#### A. Code Sync Contract (GitHub Single Source of Truth)
- **GitHub Repository** owns `src/`, `configs/`, `notebooks/`, `tests/`, `pyproject.toml`, and `ShelfSense_ML_Plan.md` (`data/` and `export_bundle/` are gitignored).
- **Every Colab notebook starts with a bootstrap cell:**
  1. `git clone` (first run) or `git fetch && git checkout <branch/commit>` into **`/content/ShelfSense`**.
  2. `pip install -e /content/ShelfSense` (or prepend `/content/ShelfSense/src` to `sys.path`).
  3. Record `git rev-parse HEAD` and `git status --porcelain` so **no divergent code copies live exclusively on Drive**.
- Finished notebook edits are **committed back to GitHub** (strip large inline outputs via `nbstripout` or clear outputs before commit).
- **`bundle_manifest.json` records the exact `git_commit_hash` and `git_dirty` flag** for full reproducibility! (`splits_manifest.json` records the pre-Phase-0-commit hash by construction; Phase 1 records the final Phase 0 commit hash at its start.)

#### B. Google Colab — ML & Compute Plane (Phases 0–6.5)
All preprocessing, EDA verification, stockout recovery, model training, CQR calibration, FEFO replay simulation, single-shot `eval.parquet` unlock, and Track B/C modeling run **exclusively on Google Colab**:
- **Storage & Fast I/O Pattern (With Physical Eval Lock!):**
  - Store training datasets in **`MyDrive/ShelfSense/data/`** (copy only the active track's training files to local `/content/data/` NVMe SSD — reading 550 MB CSV over Drive FUSE is slow and timeout-prone).
  - Isolate **`eval.parquet`** in a separate folder: **`MyDrive/ShelfSense/data_locked/eval.parquet`**. **Notebooks `00`–`03` MUST NEVER copy or read `data_locked/`!** Only **`04_track_a_single_shot_eval_unlock.ipynb`** copies `eval.parquet` to `/content/data_locked/`, strictly *after* checking that `frozen_policy_params.json` exists and `eval_unlock_manifest.json` does **not** already exist!
- **Checkpointing After Every Phase:** Write every completed artifact immediately back to **`MyDrive/ShelfSense/artifacts/`** so Colab disconnects are cleanly resumable.
- **Runtime Tier:** CPU / high-RAM for DuckDB/Polars preprocessing, `R2`, Track B MSTL/Fourier, Track C co-occurrence; **GPU (T4 / L4)** recommended for XGBoost (`device="cuda"`), CatBoost (`task_type="GPU"`), and dense quantile sweeps.
- **Pinned ML Packages (`requirements_colab_lock.txt`):** `duckdb`, `polars`, `pyarrow`, `pandas`, `scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `statsmodels`, `scipy`, `shap`, `matplotlib`, `plotly`, `pyyaml`, `pydantic`, `joblib`, `pytest`.

#### C. Local Machine — Serving, Backend & Frontend Plane (Phase 7)
- **Create a dedicated local Python `3.13` venv (`.venv-serve`)** matching Colab's actual Python minor version (verified `3.13.18` in Phase 0) & pinned packages from `requirements_colab_lock.txt` *(native-format export below already removes pickle risk; matching the minor version keeps `pyarrow`/`duckdb` behaviour identical. Existing `C:\Users\anura\.venv` may continue only if verified as Python 3.13 for backend packages `fastapi`, `uvicorn`, `pydantic`, `pyarrow`, `duckdb`, `pandas`)*.
- **Zero raw `data/` and zero ML training required locally** — serving is **precomputed-first** strictly from `export_bundle/`.

### 3.2 Colab-to-Local Export Bundle Contract (Precomputed Full Grid, `≤ 250 MB` Budget)
After Phase 6 completes on Colab, `07_package_export_bundle.ipynb` packages **`ShelfSense_export_bundle_v1.zip`** (target **`≤ 250 MB` compressed**):

| Bundle Path | Format | Exact Schema / Selection Rule & Size Budget | Consumed By |
|---|---|---|---|
| `bundle_manifest.json` | JSON (<100 KB) | Timestamp, **`git_commit_hash`**, `git_dirty`, pinned Python `3.13` (Colab actual) & library versions, random seeds, SHA-256 of every file, copy of `eval_unlock_manifest.json` | Local FastAPI startup validator |
| `models/` | **Portable native formats** (~50–120 MB) | LightGBM `.txt`, XGBoost `.ubj`/`.json`, CatBoost `.cbm`. **NO raw `pickle`/`joblib` for `sklearn`:** export Linear/Ridge/Logistic **coefficients & intercepts as plain JSON**; serve **Random Forest benchmark outputs precomputed only** (no RF pickle shipped!). | Archived reproducibility (+ optional future inference) |
| `scorecards/` | JSON (<1 MB) | `track_a_scorecard.json`, `track_b_scorecard.json`, `track_c_scorecard.json` | Executive & Benchmark APIs |
| `tables/track_a/` | Compact Parquet (**≤ 30 MB**) | • **`kpi_grid.parquet` & `pareto_grid.parquet`** (~few thousand rows, <5 MB): **FULL precomputed matrix** over `L ∈ {1,2,3,5}` × `ℓ ∈ {0,1,2}` × `policy ∈ {P0,P1-MA,P1-DOW,P2,P3,P4,P5}` × `operating_point ∈ {svc_90, svc_95, cost_0.5..4.0}` × `cohort ∈ {seen, unseen}` × `recovery ∈ {R2, R3, R0_biased}` × `tier ∈ {LEGAL, ORACLE}` × `eta ∈ {0.0, 0.5, 1.0, 1.5}` (P5 only)!<br>• **`action_table_snapshot.parquet`** (~36k rows, ~3 MB): **deterministic stratified sample of 500 store-SKU pairs** — 25 representative stores (stratified across top/mid/bottom cities & volume) × 20 perishable SKUs per store (balanced across `Low < 1` & `High ≥ 1` `psd` strata + aging examples, seed logged in manifest), final scored day across `L × ℓ × cohort × recovery (R2/R3) × eta ∈ {0.0, 0.5, 1.0}` (`LEGAL` tier). Clearly labeled as sample; **all KPIs/Pareto use the full 50,000 series!**<br>• `forecast_metrics_by_psd.parquet`, `cqr_coverage_by_temp.parquet`, `masking_errors_by_psd.parquet`, `foodkeeper_clean.parquet`. | Local FastAPI endpoints & React UI |
| `tables/track_b/` | Compact Parquet (**≤ 10 MB**) | Full 33-family aggregates, `seasonal_indices.parquet`, holiday uplifts, 16/28/90d benchmark metrics (`2013+` vs `2014+`), plus **6 representative store curves** (one per store type A–E + high-volume anchor). | Seasonality API & React UI |
| `tables/track_c/` | Compact Parquet (**≤ 10 MB**) | **Top 500 perishable pairwise rules** (sorted by Lift with `support ≥` floor), reorder ROC/PR/calibration curves + candidate-ceiling stats, **all-206k-user segment summary stats** + deterministic **2,000-user stratified scatter sample** for plotting. | Customer API & React UI |
| `reports/` | Markdown / JSON (<2 MB) | `eda_summary.md`, `splits_manifest.json`, `frozen_policy_params.json`, `shrink_plausibility.md`, `model_cards.md`, `requirements_colab_lock.txt` | Governance & Provenance UI |

> **Portability Guard:** Run `verify_export_bundle.py` on **local Windows Python `3.13`** immediately after download — asserts SHA-256 checksums, `bundle_manifest.json` git commit + package pin match, schema presence, and native `.txt`/`.ubj`/`.cbm` loadability.

### 3.3 Project Directory Structure

```text
Shelf Sense/
├── data/                          # Raw train datasets (Drive: MyDrive/ShelfSense/data/; gitignored)
├── data_locked/                   # Isolated eval.parquet (Drive ONLY; touched solely by notebook 04!)
├── configs/
│   ├── paths.yaml                 # Local vs Colab (/content & Drive) path profiles
│   ├── track_a_freshretail.yaml   # CV folds, store holdout, legal/oracle flags, L={1,2,3,5}, ℓ={0,1,2}
│   ├── track_b_favorita.yaml      # Horizons, folds, perishable families, earthquake window
│   └── track_c_instacart.yaml     # User split seeds, k-range, min_support/lift
├── notebooks/                     # Ordered Google Colab execution notebooks (committed to GitHub)
│   ├── 00_setup_and_eda_gate.ipynb                # Clones repo; train-only EDA (NO data_locked/ read!)
│   ├── 01_track_a_foodkeeper_and_recovery.ipynb
│   ├── 02_track_a_cv_forecast_and_cqr.ipynb       # NO eval.parquet reads!
│   ├── 03_track_a_fefo_sim_and_policy_freeze.ipynb # Freezes b, q*, risk, SHA-256 manifest
│   ├── 04_track_a_single_shot_eval_unlock.ipynb   # Copies data_locked/eval.parquet ONCE; manifest-guarded
│   ├── 05_track_b_favorita_seasonality.ipynb
│   ├── 06_track_c_instacart_customer.ipynb
│   └── 07_package_export_bundle.ipynb             # Builds checksummed ≤250MB export bundle
├── src/                           # Reusable Python modules (cloned into Colab & imported by local API)
│   ├── common/                    # io.py, metrics.py, provenance.py
│   ├── track_a/                   # eda_verify, splits, foodkeeper_parser, demand_recovery, features, train_forecast, inventory_sim, tune_policies, train_expiry_risk, unlock_eval
│   ├── track_b/                   # preprocess, seasonality, train_benchmark
│   ├── track_c/                   # preprocess, copurchase, reorder_model, segmentation
│   ├── backend/                   # Local FastAPI app (precomputed bundle serving ONLY)
│   └── frontend/                  # Local React (Vite + Tailwind + Plotly/Recharts) UI
├── export_bundle/                 # Downloaded & extracted Colab export (≤250MB; gitignored)
├── tests/                         # eval-lock (src + ipynb!), leakage, FEFO/IP_eff physics, bundle-load
├── ShelfSense_ML_Plan.md          # This document
├── pyproject.toml
└── README.md
```

---

## 4. Phase 0: Data Verification, Hygiene & EDA Gate (Go/No-Go)

Before training any model, `eda_verify.py` and track preprocessors must pass these assertions: inspect **only `train.parquet`** for all EDA, feature, and policy design decisions. For `data_locked/eval.parquet`, notebook `00` performs a **metadata-only check** (schema and row count read strictly from the Parquet footer — **zero data rows read**); all row-level null/duplicate/integrity assertions on `eval.parquet` move inside **`unlock_eval.py` at Phase 4**, executed immediately before scoring!

1. **FreshRetailNet-50K (`IncFreshRetailNet-50K`):**
   - Verify exact length of `hours_sale` and `hours_stock_status` lists (`== 24` for all rows).
   - **Stockout sign convention check:** Assert correlation between `sum(hours_stock_status[6:22])` and `stock_hour6_22_cnt` (`≈ +1.0` confirms `1 = stockout`; `≈ -1.0` confirms `0 = stockout` — propagate programmatically).
   - **Sale-vs-stockout consistency:** Verify `hours_sale` values during stockout hours and check `sum(hours_sale) ≈ sale_amount`.
   - **`discount` semantics (on `train` only) — DONE:** Price multiplier confirmed. `discount == 0.0` is a placeholder regime (16,039 rows, ~5.17% of volume) → missing + `is_discount_placeholder`; `>1.0` clipped to `1.0`. Target-day discount decided **ORACLE-only** (`discount_is_planned = false`).
   - **Panel completeness & `psd` strata (from `train`):** Verify all 50,000 `(store_id, product_id)` series have 90 rows in `train` (7 in `eval`), zero duplicate keys. Compute **`psd`** = mean daily training `sale_amount` per series, **rounded to 6 decimals before applying bin thresholds** (float summation order otherwise flips boundary series), and fix stratification bins `[0, 0.5), [0.5, 1.0), [1.0, 2.0), [2.0, 5.0), [5.0, ∞)` — calibrated strictly on `train`. **Frozen Phase 0 counts:** High (≥1) 13,546 / Low 36,454; bins 13,143 / 23,311 / 9,316 / 3,753 / 477.
   - **Stockout prevalence & selection bias check — DONE:** `stock_hour6_22_cnt > 0` on **44.2668%** of rows; mean psd 0.9324 (in-stock) vs 1.0819 (stockout) — selection bias confirmed, `psd`-stratified masking in A2 is mandatory. **Label noise:** 2.5131% of sales volume sits in flagged hours and 2.874% of flagged hours record sales — recovery must retain observed flagged-hour sales (see A2).
   - **Weather covariate-shift audit:** Train-only weather statistics in Phase 0. The train-vs-eval comparison needs eval rows, so it runs **inside `unlock_eval.py` at Phase 4** (eval-lock consistent), not in Phase 0.
2. **USDA FoodKeeper (`foodkeeper.json`):**
   - Verify all 661 `Product` entries parse cleanly; log counts of non-numeric entries (`Not Recommended`, `Package use-by date`, `When Ripe`, `Indefinitely`). **Phase 0 result:** 586/661 products have a numeric Min in the unopened core; **15** have no numeric Min in any regime; 3 text Min values (all `Refrigerate_After_Thawing`) coerce to missing.
   - Strictly separate **unopened** metrics (`DOP_*` / base `Refrigerate` / `Pantry`) from `*_After_Opening` and `*_After_Thawing`. **34 products are numeric only after opening/thawing and must never become unopened shelf life.**
3. **Favorita:**
   - Detect store-closure days **after separating pre-opening days**: of 7,330 all-zero store-days, **6,729 are pre-opening** (before the store's first sales date) and only **601 are true closures** (196 on Jan 1). Series start at store opening; `is_store_closed = 1` applies only post-opening.
   - **Breakpoints recorded:** `PRODUCE` has a ~434× recording break — full scale continuous only from **2015-06** (`produce_regime_start = 2015-06-01`); `DAIRY`/`POULTRY` level shift in **Nov 2013** (sidestepped by the 2014-01-01 sensitivity arm).
   - Verify the 12 `transferred == True` holiday pairs match `type == 'Transfer'` rows and map by locale (`National`/`Regional`/`Local`).
   - Earthquake window set from Phase 0: elevation **2016-04-17 → 2016-04-24**, normal 2016-04-25 (`earthquake_window_end = 2016-04-24`).
   - Audit `oil.csv` gaps (43 missing prices, all weekdays; oil extends past train end → cut at forecast origin) and confirm horizon-aligned feature rules for both `oil.csv` and `transactions.csv`. **118 store-days have sales > 0 but no transactions row** (112 in 2016) → `tx_missing` flag; never zero-fill footfall.
4. **Instacart:**
   - Verify `order_number == 1` ↔ `days_since_prior_order IS NULL` (all 206,209 rows).
   - Measure **exact fraction of `days_since_prior_order == 30.0`** right-censored entries.
   - **Candidate-set ceiling (measured in Phase 0):** **40.1406%** of `order_products__train` items never appeared in that user's `prior` history → history-only recall ceiling **59.86%** (F1 ceiling ≈ 0.749 at perfect precision). C2 is judged against this ceiling, never against F1 = 1.0. Capped-30 share frozen at **11.4879%** of non-null gaps.
   - Flag the missing catalogue bucket **once**: the same **1,258 products** are missing both aisle and department (overlap = 1,258) → single `is_missing_catalogue` flag.

---

## 5. Track A (Claim Core): FreshRetailNet-50K + USDA FoodKeeper

### 5.1 Sub-module A1 — FoodKeeper Shelf-Life Regime Engine
Because FreshRetailNet-50K SKUs are anonymized (`product_id: 0..864`) with **no product names**, we **do not** fake a product-level join. Instead:
1. Build `artifacts/track_a/foodkeeper_clean.parquet` (661 foods normalized into `min_days`, `max_days`, `mid_days`, `storage_mode`, `source_metric`, `is_perishable_category`, `raw_note`). **Parser precedence (frozen in Phase 0):** unopened core only, in order `DOP_Refrigerate` → `Refrigerate` → `DOP_Pantry` → `Pantry` (first numeric Min+Max wins; `Freeze`/`DOP_Freeze` recorded separately, never used for retail `L`); `*_After_Opening`/`*_After_Thawing` values are stored in separate columns and excluded from unopened shelf life; non-numeric metrics (`Not Recommended`, `Package use-by date`, `When Ripe`, `Indefinitely`) and text Mins are logged and excluded from numeric anchoring. Metric counts are reported over the 6 unopened regimes (Phase 0: Months 509, Days 251, Years 120, Weeks 113, Not Recommended 60, Package use-by date 35, Indefinitely 12, When Ripe 12, Hours 4).
2. Anchor **four uniform shelf-life regimes** to FoodKeeper's short-life perishable sub-items:
   - **`L = 1 day`:** Fresh poultry/seafood lower bound, intraday deli/bakery.
   - **`L = 2 days`:** Fresh poultry/fish upper bound, delicate berries/cut greens.
   - **`L = 3 days`:** Fresh meat lower bound, shellfish upper bound, avocados/prepared foods.
   - **`L = 5 days`:** Fresh beef/pork upper bound, soft produce (`2–5 d`), short-life bakery.
3. **Primary sensitivity design:** Run the **entire** inventory replay across **all four regimes `L ∈ {1, 2, 3, 5}` days** and report the **range across `L`**, never cherry-picking a single `L = 3` headline!
4. **Optional heterogeneity robustness check (`SIMULATED`):** Assign FreshRetailNet `first_category_id` / `psd` velocity quartiles into `{1, 2, 3, 5}` days (plus 5-seed random permutation check) to verify claims hold under mixed-shelf-life baskets.

---

### 5.2 Sub-module A2 — Hourly Stockout Detection & Dual Latent Demand Recovery
When a perishable SKU stocks out mid-day, observed `sale_amount` **undercounts true demand** (right-censoring). Training directly on raw `sale_amount` creates a downward ordering spiral.

**Recovery Methods (Dual-Recovery Requirement!):**
- **R0 — Naive Baseline (Observed Sales):** `ŷ = sale_amount` (no recovery; ablation reference only).
- **R1 — Simple Proportional Scaling:** Scale observed sales up by total-hours / in-stock-hours (naive flat hourly profile; capped).
- **R2 — Hierarchical Empirical Hourly Profile Imputation (Explicit Definition):**
  1. Fit smoothed hourly demand shares $w_h$ over the **06:00–22:00 window only (hours 6..21, $\sum w_h = 1$)** — frozen by Phase 0 (95.2% of sales fall in this window; night flags are noisy) — **strictly on non-stockout rows inside the current CV training fold**, with hierarchical shrinkage. Night-hour (22..5) sales are added as observed, never imputed from profiles.
     `(store_id, product_id, is_weekend)` → `(city_id, product_id, is_weekend)` → `(third_category_id, is_weekend)` → `(first_category_id, is_weekend)` → global.
  2. For a day with in-stock hour set $\mathcal{O}_t$ and observed in-stock hourly sales $s_{t,h}$, define the **observed share** $W_{\text{obs},t} = \sum_{h \in \mathcal{O}_t} w_h$ and the **base daily demand estimate**:
     $$\hat{D}_{\text{base},t} = \frac{\sum_{h \in \mathcal{O}_t} s_{t,h}}{\max(W_{\text{obs},t},\; w_{\min})}$$
     where $w_{\min}$ (e.g. `0.20`) prevents variance explosion when almost the whole day is stocked out.
  3. **Shrinkage for severe stockouts:** Blend $\hat{D}_{\text{base},t}$ with the trailing same-SKU uncensored daily mean $\bar{D}_{\text{hist}}$ via credibility weight $\lambda_t = \frac{W_{\text{obs},t}}{W_{\text{obs},t} + \kappa}$ (tuned on CV masking, e.g., $\kappa \in [0.10, 0.30]$):
     $$\hat{D}^{\text{R2}}_t = \sum_{h \in \mathcal{O}_t} s_{t,h} + \sum_{h \notin \mathcal{O}_t} \max\big(s_{t,h},\; w_h \cdot \big[\lambda_t \hat{D}_{\text{base},t} + (1 - \lambda_t)\bar{D}_{\text{hist}}\big]\big)$$
     The $\max(s_{t,h}, \cdot)$ term is the **Phase 0 label-noise floor**: 2.874% of flagged hours still record sales (mid-hour stockouts), so a flagged hour's contribution is never below what was actually sold there. Guarantees recovered demand **never falls below total observed sales** ($\hat{D}^{\text{R2}}_t \ge \sum_{h=0}^{23} s_{t,h}$) and handles 16-hour stockout days gracefully!
- **R3 — ML Hourly Demand Model (Independent Second Recovery Method):**
  - LightGBM (Tweedie/Poisson objective) trained **strictly inside each CV training fold** on non-stockout `(row, hour)` observations (`hours_stock_status[h] == 0`), predicting `hours_sale[h]` from hour, DOW, holiday, weather, discount/activity, SKU/store historical in-stock hourly rates, and lagged SKU daily velocity.
  - **Frozen per fold BEFORE any validation scoring or `eval.parquet` unlock** (zero target leakage, zero cross-fold leakage!).
  - Imputed stockout total: $\hat{D}^{\text{R3}}_t = \sum_{h \in \mathcal{O}_t} s_{t,h} + \sum_{h \notin \mathcal{O}_t} \max\big(s_{t,h}, \hat{d}^{\text{R3}}_{t,h}\big)$ — same Phase 0 label-noise floor as R2 (flagged-hour contribution never below observed flagged-hour sales). R3 training rows use cleaned discount (`discount == 0.0` → missing + placeholder flag).

**Selection-Bias-Aware Synthetic Masking Validation:**
Because 100% in-stock days are systematically **lower-demand** than days that actually stock out, unstratified masking validation understates error on busy SKUs!
1. Hold out 100% in-stock days inside CV validation folds (true daily demand $D^*$ known).
2. Synthetically mask realistic stockout intervals matching the empirical joint distribution of `(start_hour, duration)` conditioned on `psd` bin.
3. Report masking **WAPE, WPE (Bias), MAE, RMSE stratified by `psd` bin** (`low`, `mid`, `high`, `very high` velocity), AND report a **propensity-reweighted masking score** matching the `psd` distribution of real stockout days! **Label-noise robustness check (Phase 0):** synthetic masks on clean in-stock days cannot reproduce real flag noise (2.874% of flagged hours sell), so also report recovery error on masked days with a retained sales floor (~0.037 × series mean at zero availability) to confirm R2/R3 do not over-impute on noisy real flags.

**Anti-Circularity Rule (Must-Fix #8):**
- **Require the headline waste-reduction claim to hold under BOTH independent recovery methods (`R2` and `R3`).** Report the **range** `[min%, max%]` across `R2` and `R3` (if the sign flips between them → **no claim!**).
- Replay against **raw observed sales (`R0`)** is retained strictly as a **biased sensitivity** (explicitly labeled: *"penalizes policies that order more on historically stocked-out SKUs; NOT a neutral lower bound"*).

---

### 5.3 Sub-module A3 — Dual Validation Splits & Decision-Time-Legal Feature Tiers

#### Dual Validation Architecture (Temporal + Unseen-Store Spatial Holdout!)
1. **Seen-Store Temporal CV (`80%` of stores ≈ 718 stores, stratified by `city_id` × store volume quartile):**
   - Rolling-origin expanding-window inside `train.parquet` (`2024-03-28` → `2024-06-25`, 90 days):
     - Fold 1: Train d1–62 → Val d63–69 (7d)
     - Fold 2: Train d1–69 → Val d70–76 (7d)
     - Fold 3: Train d1–76 → Val d77–83 (7d)
     - Fold 4: Train d1–83 → Val d84–90 (7d)
   - *Replay warm-up note:* Each CV validation fold runs a **continuous 14–28d pre-fold warm-up** using strictly out-of-sample rolling predictions from earlier days (see Section 5.5).
2. **Unseen-Store Spatial Holdout (exactly 180 of 898 stores; 718 seen — frozen in `splits_manifest.json`):** Allocation rule (Phase 0): store volume = sum of `sale_amount` over 90 days; volume quartiles by rank on (volume, store_id) — sizes 225/225/224/224, cut points 2,764.56 / 4,449.07 / 6,745.77; strata = `city_id` × quartile (57 non-empty); **largest-remainder allocation to exactly 180** (naive per-stratum rounding gives 156–209 and is forbidden); seed 42; holdout = 10,069 series. The manifest store list is the single source of truth.
   - **Zero rows from these ~180 stores ever enter model training, target encoding, recovery hourly profiles (`R2`/`R3`), or policy tuning!**
   - Evaluated across the same CV validation dates (and on locked `eval.parquet` at Phase 4) for **both forecasting AND inventory replay** to test cold-start / cross-store generalization.
   - *Feature rule for unseen-store models:* Train an entity-agnostic variant (no `store_id` ID / store target encoding; relies on `city_id`, category hierarchy, normalized store-relative features computed from trailing observed store history if warm, or pure category/city priors for true day-0 cold-start). Report **Seen-Store** and **Unseen-Store** scorecards **separately**!
3. **Locked Final Holdout (`eval.parquet`, 7 days, `2024-06-26` → `2024-07-02`):**
   - **STRICTLY UNTOUCHED** until Phase 4 (`unlock_eval.py`), **after** recovery methods, features, hyperparameters, CQR calibration, matched-service operating points (`b`, `q*`), and bootstrap scripts are **frozen** and SHA-256 manifest-logged!
   - Unlocked **once** to score both forecast accuracy AND the FEFO replay claim simultaneously.

#### Feature Tiers (Decision-Time Legality Firewall — Must-Fix #6!)
| Tier | Name | Allowed Features for Predicting Day `t` (ordered at end of day `t - ℓ - 1` for lead time `ℓ`) | Role |
|---|---|---|---|
| **`LEGAL`** | **Decision-Time-Legal (Deployable)** | • Lags of recovered target & observed sales (`≥ ℓ + 1` days back: `lag_{ℓ+1}, ..., lag_28`)<br>• Rolling mean/median/std/IQR/max/same-DOW mean (ending at `t - ℓ - 1`)<br>• Trailing stockout counts/rates & zero-sale rate<br>• Hierarchy cross-features (trailing city×SKU, category index, SKU share)<br>• Calendar (`dow`, `is_weekend`, Fourier weekly, `holiday_flag`, days-to/since-holiday — all deterministically known!)<br>• **Lagged weather only** (`t - ℓ - 1` temp/precip/humidity/wind + 14d rolling anomalies; also run a **no-weather** sub-ablation)<br>• Cleaned lagged `discount` (placeholder `0.0` → missing + `is_discount_placeholder` flag; `>1.0` clipped) and lagged `activity_flag` only — Phase 0 decided target-day discount is **ORACLE-only** (`discount_is_planned = false`), so LEGAL is the strict `no-future-discount` variant | **PRIMARY HEADLINE & CLAIM BASIS** |
| **`ORACLE`** | **Oracle-Covariate Upper Bound** | Everything in `LEGAL` **plus** realized target-day weather (`avg_temperature`, `precpt`, `avg_humidity`, `avg_wind_level`) and realized target-day `discount`/`activity_flag` | **Diagnostic upper bound ONLY — NEVER the claim basis!** |

#### Target Definitions (Daily Official + Protection-Period Totals — Must-Fix #4!)
- **Daily target (for Official Scoring Protocol):** $y_{t} = D_{t}$ (forecast horizon $h = 1$ primary; also evaluate $h \in \{1..7\}$).
- **Protection-period cumulative target (for Inventory Ordering under Lead Time $\ell \in \{0, 1, 2\}$ days):**
  $$Y_{t,\ell}^{\text{prot}} = \sum_{k=0}^{\ell} D_{t+k}$$
  - Timing convention: order $Q_t$ placed at end of day $t - 1$ protects inventory through end of day $t + \ell$ (**$\ell + 1$ days of demand**). Under $\ell = 0$, $Y_{t,0}^{\text{prot}} = D_t$ (single day); under $\ell = 1$, $Y_{t,1}^{\text{prot}} = D_t + D_{t+1}$; under $\ell = 2$, $Y_{t,2}^{\text{prot}} = D_t + D_{t+1} + D_{t+2}$.
  - **Crucial math rule:** Quantiles are trained and CQR-calibrated **directly on $Y_{t,\ell}^{\text{prot}}$** for each $\ell \in \{0, 1, 2\}$ — **never** approximated by summing daily quantiles ($\sum_k \hat{q}_\alpha(D_{t+k}) \neq \hat{q}_\alpha(\sum_k D_{t+k})$)!

---

### 5.4 Sub-module A4 — Official Scoring Protocol, Model Ladder & Rolling CQR

#### Official Headline Scoring Protocol (Must-Fix #2!)
For **every** model in CV (and in the single-shot Phase 4 `eval.parquet` unlock), the **headline forecast metrics** follow the **uncensored official protocol**:
1. **Filter strictly to uncensored rows:** `stock_hour6_22_cnt == 0` (true demand is fully observed — zero contamination from stockout-censored ground truth!).
2. **Compute per target date, then average across dates:**
   $$\text{WAPE}_{\text{official}} = \frac{1}{|T|}\sum_{d \in T} \frac{\sum_{i \in \mathcal{U}_d} |y_{i,d} - \hat{y}_{i,d}|}{\sum_{i \in \mathcal{U}_d} y_{i,d}}, \qquad \text{WPE}_{\text{official}} = \frac{1}{|T|}\sum_{d \in T} \frac{\sum_{i \in \mathcal{U}_d} (\hat{y}_{i,d} - y_{i,d})}{\sum_{i \in \mathcal{U}_d} y_{i,d}}$$
   where $\mathcal{U}_d = \{i : \text{stock\_hour6\_22\_cnt}_{i,d} = 0\}$.
3. **Stratify by `psd` (mean training `sale_amount` per series):** Report both overall date-averaged `WAPE`/`WPE` AND breakdown across `psd` strata (`<0.5`, `0.5–1`, `1–2`, `2–5`, `≥5`), plus `MAE`/`RMSE`.
4. **Secondary diagnostic (reported separately, never mixed into headline):** Recovered-demand WAPE/WPE across **all** rows (including stocked-out rows) under `R2` and `R3`.

#### Model Ladder (All Trained Under `LEGAL` Tier First; Best Also Tested Under `ORACLE`)
| Stage | Model Family | Role | Key Settings / Notes |
|---|---|---|---|
| M0a | **Seasonal Naive (`lag_7`)** | Floor benchmark | Calendar-weekday repeat |
| M0b | **DOW Rolling Mean (`same_dow_4w`)** | Fair retail heuristic | Matches `P1-DOW` baseline |
| M1 | **Linear / Ridge & Linear Quantile Regression** (`ShelfSense.docx`) | Interpretable linear benchmark | Log1p / Huber / Tweedie + linear pinball |
| M2 | **Random Forest Regressor** (`ShelfSense.docx`) | Bagged-tree benchmark | Stratified 250k–500k subsample (document exact N) |
| M3 | **LightGBM (Tweedie / L1 / L2)** (`ShelfSense.docx`) | **Primary workhorse** | Fast on 4.5M rows, native categoricals, CV early stopping |
| M4 | **XGBoost (`hist`)** (`ShelfSense.docx`) | Strong tree challenger | `tree_method='hist'`, `enable_categorical=True` |
| M5 | **CatBoost** (`ShelfSense.docx`) | High-cardinality categorical challenger | Ordered boosting across hierarchy |
| M6 | **Direct Protection-Period Quantile GBDT** (`ShelfSense.docx`) | **Uncertainty & Newsvendor engine** | Trained directly on $Y_{t,\ell}^{\text{prot}}$ for $\ell \in \{0,1,2\}$ over dense grid `q ∈ {0.10, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95}` |
| M7 | **Crossing Fix + Rolling CQR** | Calibrated intervals | Row-wise isotonic/sort fix (assert 0 crossings). **Rolling Conformalized Quantile Regression** recalibrated on the immediately preceding calibration window! |

> **Conformal Coverage Caveat (Should-Fix #3):** Conformalized Quantile Regression provides **marginal finite-sample coverage under exchangeability** — *not* an unconditional guarantee! Because the hotter `eval` week (`26.4–32.3°C`) breaks exchangeability relative to spring/early-summer train data, we (1) use **rolling temporal recalibration** right before each scored window, and (2) report empirical coverage **`PICP` and width `MPIW` stratified by temperature bin** (`<20°C`, `20–26°C`, `>26°C`) **and `psd` tier**!

---

### 5.5 Sub-module A5 — FEFO Inventory Replay Simulator (Decision Core)

#### Exact Mathematical Mechanics (Cohort-Aging FEFO + Lead Time `ℓ ∈ {0, 1, 2}`!)
For each store-SKU `(s, p)` and shelf-life regime `L ∈ {1, 2, 3, 5}` days, maintain:
- **On-hand age-cohort vector** $I_t = [I_{t,1}, I_{t,2}, \dots, I_{t,L}]$ where $I_{t,a}$ has **$a$ days of remaining shelf life** at start of day $t$.
- **In-transit pipeline vector** $P_t = [P_{t,1}, \dots, P_{t,\ell}]$ for lead time $\ell \in \{0, 1, 2\}$ (orders already placed and arriving in $1..\ell$ days with fresh age $L$).

Daily step:
1. **Receive arriving order:** $I_{t,L} \leftarrow I_{t,L} + Q^{\text{arrive}}_t$ (where $Q^{\text{arrive}}_t = Q_{t-\ell}$).
2. **Realize demand** $D_t$ (run full replay independently under **both** `R2` and `R3` recovered demand, plus `R0` labeled *biased sensitivity*).
3. **FEFO depletion** (oldest cohorts $a = 1 \to 2 \to \dots \to L$ sell first):
   $$\text{sold}_{t,a} = \min\!\big(I_{t,a},\; \max(0, D_t - \sum_{k<a}\text{sold}_{t,k})\big)$$
4. **Lost sales:** $\text{lost}_t = \max\!\big(0, D_t - \sum_{a=1}^{L} I_{t,a}\big)$.
5. **End-of-day expiration (unsold perishable stock):** $\text{waste}_t = I_{t,1} - \text{sold}_{t,1}$.
6. **Age remaining stock:** $I_{t+1,a-1} = I_{t,a} - \text{sold}_{t,a}$ for $a = 2..L$.
7. **Pipeline shift:** Advance in-transit orders by 1 day.

#### Effective Inventory Position & Order Quantity (Must-Fix #4 — Corrected!)
Stock expiring during the protection period $t \dots t+\ell$ still serves **early-period demand** before it expires — it must be credited for the demand it actually covers (only the *unconsumed* expiring remainder is excluded!).
1. **Virtual FEFO simulation over the protection period ($k = 0 \dots \ell$):** Using current on-hand cohorts $I_t = [I_{t,1}, \dots, I_{t,L}]$, already-placed pipeline orders $P_t = [P_{t,1}, \dots, P_{t,\ell}]$ (each arriving on day $t+k$ with fresh shelf life $L$), and **each policy's OWN daily demand scenario $\hat{d}^{(p)}_{t+k}$ (NO ML leakage into traditional baselines!)**:
   - **`P0` / `P1-MA`:** 14-day trailing mean (`MA_14`) — *zero ML!*
   - **`P1-DOW`:** same-weekday 4-week rolling mean (`same_dow_mean_4w(t+k)`) — *zero ML!*
   - **`P2`:** observed-sales ML `p50` ($\hat{d}^{\text{obs}}_{t+k,p50}$)
   - **`P3` / `P4` / `P5`:** recovered-demand ML `p50` ($\hat{d}^{\text{rec}}_{t+k,p50}$)
   - *Approximation note (`P4`/`P5`):* When $S^*$ uses quantile $q^* > 0.50$, depleting virtually at `p50` rather than a $q^*$-matched daily scenario is a **disclosed approximation that slightly over-orders** (optional sensitivity: scale daily depletion scenario proportionally to $S^* / \sum \hat{d}_{p50}$!).
   - Virtual step per day $k$: add arriving pipeline order into cohort $L$; deplete oldest cohorts first (FEFO: $a = 1 \to L$) up to $\hat{d}^{(p)}_{t+k}$, recording $\widehat{\text{sold}}_{t+k}$; remove unconsumed stock expiring at end of day $t+k$ (cohort $a = 1$); age surviving cohorts by 1 day.
2. **Effective inventory position:** Total demand that existing on-hand and pipeline stock will actually serve during the protection period (plus any viable stock surviving past $t+\ell$):
   $$\text{IP}^{\text{eff}}_{t,\ell} = \sum_{k=0}^{\ell} \widehat{\text{sold}}_{t+k} + \sum_{a=1}^{L} I^{\text{end}}_{t+\ell,a} = \sum_{a=1}^{L} I_{t,a} + \sum_{k=1}^{\ell} P_{t,k} - \sum_{k=0}^{\ell} \widehat{\text{waste}}_{t+k}$$
3. **Order quantity (applied identically to ALL policies P0, P1-MA, P1-DOW, P2, P3, P4, P5):**
   $$Q_t = \max\!\Big(0,\; S^*_{t,\ell} - \text{IP}^{\text{eff}}_{t,\ell}\Big)$$
   where $S^*_{t,\ell}$ is that policy's protection-period order-up-to target.
4. **Worked check (`L = 1, ℓ = 1`):** Today's expiring stock $I_{t,1} = 10$, no pipeline, today's demand scenario $\hat{d}_t = 8$, tomorrow's demand $\hat{d}_{t+1} = 8$. Virtual FEFO sells `8` today and removes the remaining `2` at day end → $\text{IP}^{\text{eff}}_{t,1} = 8$ (not `0`!), so with $S^*_{t,1} = 16$, $Q_t = \max(0, 16 - 8) = 8$ (not `16`).
5. **Unit test assertion:** For `L = 1, lead time = 1, stock expiring today = 10, today's demand scenario = 8`, assert **`IP_eff == 8`** (not `0`).

#### Continuous Pre-Eval Warm-Up & Initial-Cohort Sensitivity (Must-Fix #7!)
- **NO "discard first `L` days" shortcut!** (On a 7-day `eval` week with `L = 5`, discarding 5 days leaves only 2 scored days!)
- **Fix:** Run the simulator **continuously through a 14–28 day pre-evaluation warm-up** (using rolling out-of-sample CV predictions from train days `63..90` right before `eval` starts on `2024-06-26`, and equivalently 14–28 warm-up days before each scored CV block!). Thus, **opening age-cohort vectors $I_{\text{eval\_start}}$ are earned naturally** by each policy's own simulated order/sales dynamics — and **all 7 `eval` days are 100% scored for every `L ∈ {1, 2, 3, 5}`!**
- **Initial-cohort sensitivity:** At the start of the 28-day warm-up, run **both** (a) **Empty start** ($I_0 = 0$) and (b) **Steady-state start** ($I_{0,a} \approx \bar{D}/L$ across cohorts), and assert KPI divergence after warm-up is `< 0.1 pp`!

#### Policies Compared Head-to-Head (Fair DOW-Aware Traditional Baseline!)
| Policy ID | Name | Order-Up-To Target $S^*_{t,\ell}$ | Markdown Rule | What It Tests |
|---|---|---|---|---|
| **P0** | Static Par (`MA_14`) | $(\ell+1) \cdot \text{mean}_{14\text{d}}$ | None | Naive floor |
| **P1-MA** | Moving-Avg Par + Buffer | $(\ell+1) \cdot \text{mean}_{14\text{d}} \cdot (1 + b)$ | None | Classic buffered heuristic |
| **P1-DOW** | **DOW-Aware Par + Buffer (Fair Traditional Baseline!)** | $\big(\sum_{k=0}^{\ell}\text{same\_dow\_mean}_{4\text{w}}(t+k)\big) \cdot (1 + b)$ | None | **Strong, realistic non-ML comparator!** |
| **P2** | ML Mean (Observed Sales, No Recovery) | $\hat{Y}^{\text{obs}}_{t,\ell}(p50) \cdot (1 + b)$ | None | **Ablation:** isolates value of *demand recovery* |
| **P3** | ShelfSense ML (Uncensored Point + Buffer) | $\hat{Y}^{\text{rec}}_{t,\ell}(p50) \cdot (1 + b)$ | None | Value of ML + recovery without quantiles |
| **P4** | **ShelfSense ML (Protection-Period Quantile Newsvendor)** | $\hat{Y}^{\text{rec}}_{t,\ell}(q^*)$ (direct CQR quantile!) | None | **PRIMARY CLAIM ENGINE:** calibrated uncertainty! |
| **P5** | **ShelfSense ML + Dynamic Markdown (`SIMULATED`)** | Same as P4 | When aging risk exceeds threshold $\tau$, apply simulated markdown `m ∈ {20%, 30%}` with uplift $D_t^{\text{eff}} = D_t(1 + \eta \cdot m)$ | **Default `η = 0` (off = Risk Flag only).** Sensitivity sweep `η ∈ {0.0, 0.5, 1.0, 1.5}` — **never in headline claim!** |

#### Pre-Frozen Matched-Service Evaluation Protocol (Must-Fix #5!)
**Never match service levels post-hoc on `eval.parquet`!**
1. **On CV validation folds ONLY (`tune_policies.py`):**
   - Tune `P1-DOW`'s buffer $b$ (and `P1-MA`, `P2`, `P3` buffers) to hit target fill rates **`90.0%` and `95.0%`** (tolerance `±0.5 pp`).
   - Tune `P4`'s critical fractile $q^*$ to hit the **exact same `90.0%` and `95.0%`** fill rates (AND also freeze cost-ratio grid $q^* = C_u / (C_u + C_o)$ for $C_u/C_o \in \{0.5, 1.0, 2.0, 3.0, 4.0\}$).
2. **Freeze `(b_90, b_95)` and `(q*_90, q*_95)`** into `artifacts/track_a/frozen_policy_params.json`.
3. **At Phase 4 single-shot `eval` unlock:** Evaluate frozen policies **once** — report **both** achieved fill rate AND unsold stock / waste rate delta, plus normalized cost index!
4. **Statistical significance:** Use **paired** day-block + store-cluster bootstrap (1,000 resamples — **identical `(day, store)` sample drawn for P4 and P1-DOW together**) for 95% CIs on every headline delta!

#### Baseline Plausibility Gate & Explicit Claim Invalidators (Should-Fix #1!)
Before trusting *any* relative waste-reduction percentage:
1. **External shrink plausibility benchmark (literature reference, clearly tagged `REFERENCE`):** Compare `P1-DOW` simulated waste rate at 90%–95% fill rate against published fresh retail shrink rates (**produce ~5%, bakery ~7%, deli ~9%**). If `P1-DOW` wastes e.g. 25–35% at `L = 3–5`, investigate and recalibrate ordering/shelf-life assumptions (e.g., pack-size, order frequency, replenishment realism) rather than celebrating a big relative drop off an absurd baseline!
2. **Explicit Claim Invalidators (automatic pass/fail in `evaluate_claims.py`):**
   - Claim flips sign across shelf-life regimes `L ∈ {1, 2, 3, 5}` → **NO uniform claim** (report per-`L` regime only, or no claim).
   - Claim flips sign between independent recovery methods **`R2` vs `R3`** → **NO claim!**
   - 95% paired-bootstrap CI for delta includes `0` → **NO statistically significant claim!**
   - Claim holds on `ORACLE` features but fails on `LEGAL` features → **NO deployable claim!**

---

### 5.6 Sub-module A6 — Expiry & Waste-Risk Prediction (Analytic Primary + Classifier Secondary)
*(Should-Fix #2: avoids simulator distillation!)*
- **Primary Expiry-Risk Score (`ANALYTIC` — zero distillation circularity!):**
  - Directly compute **sell-through / waste probability from the calibrated CQR forecast distribution** $\hat{F}_{D_t}$:
    $$P(\text{expiring cohort goes unsold}) = P(D_t < I_{t,1}) = \hat{F}_{D_t}(I_{t,1})$$
    (plus expected unsold units $\mathbb{E}[(I_{t,1} - D_t)^+]$ integrated numerically over the dense quantile grid!).
  - Actionable, exact, fast, and **not** circularly fit on simulator arithmetic!
- **Secondary Supervised Risk Classifier (`SIMULATED` ranking layer):**
  - Optional binary classifier (`y_high_risk = 1` if `waste_t / available_stock_t > 0.15` in CV ledger) comparing Logistic Regression, Random Forest, LightGBM, XGBoost, CatBoost.
  - **Audit transparency:** Because ledger stock ratios (`I_1 / ŷ_p50`) directly encode FEFO mechanics, **report an ablation WITHOUT ledger stock-ratio features** (using only forecast uncertainty width, trailing volatility, zero-sale rate, weather/holiday, category) so reviewers see *real predictive signal*, not just arithmetic distillation!
  - Metrics: `PR-AUC`, `ROC-AUC`, `Brier Score`, `Precision@Top-K alerts`.

---

### 5.7 Track A Claim-Honesty Contract
- ✅ **Defensible headline wording (exact template):** *"Under decision-time-legal features, replay-estimated **X_min%–X_max%** less unsold perishable stock (paired-bootstrap 95% CI, matched 90%/95% pre-frozen fill rate) on recorded real demand across **FoodKeeper-anchored shelf-life regimes (`L ∈ {1, 2, 3, 5}` days)** and **two independent recovery methods (`R2` & `R3`)**, separately reported for seen stores and 20% held-out unseen stores. A live store field pilot is required to verify real-world shrink, supplier lead times, and causal markdown elasticity."*
- ❌ **Forbidden claims:** Real dollar savings, exact SKU-level USDA expiry matches, causal markdown uplift without assumed `η`, `ORACLE`-weather performance marketed as deployable, or post-hoc matched service levels.

---

## 6. Track B (Seasonality Module): Corporación Favorita

**Role:** Standalone multi-year annual seasonality, holiday dynamics, and long-horizon forecasting benchmark (**zero joins to FreshRetailNet**).

### 6.1 Preprocessing & Leakage Controls (Updated for Should-Fix #5!)
1. **Calendar integrity, store openings & closures:** Reindex every `(store_nbr, family)` to complete calendar dates (`2013-01-01` → `2017-08-15`, 1,688 days), then **start each store's series at its opening date** (first date with sales > 0). Days before opening (6,729 store-days) are excluded entirely — they are not closures and not zero demand. Flag `is_store_closed = 1` only for post-opening days where all 33 families equal `0.0` (**601 true closures**, incl. the 4 missing Dec 25s and Jan 1 holidays). Exclude closed days from RMSLE/WAPE evaluation, and never let lag/rolling features reach across a store's opening date or a long closure.
2. **Early reporting & regime shifts:** Evaluate benchmark sensitivity on **full history (`2013-01-01+`) vs clean regime (`2014-01-01+`)** (the 2014 start sidesteps the Nov 2013 DAIRY/POULTRY shift). **PRODUCE is the exception:** its ~434× recording break runs until 2015-05, so PRODUCE history starts **2015-06-01 in both arms**; PRODUCE seasonal indices carry a lower-confidence label (~2.2 years of clean data). SEAFOOD's extra family-level zeros (19.36% vs the 8.06% closure share) are genuine no-sale days, kept as zero demand.
3. **Holiday reconciliation:** Filter `transferred == True` (keep as workday); match `National` → all, `Regional` → `stores.state`, `Local` → `stores.city`.
4. **Explicit earthquake-window indicator:** `is_earthquake_window` = **2016-04-16 → 2016-04-24** (Phase 0: elevation Apr 17–24, normal Apr 25; the earlier multi-week guess to mid-May is superseded) — do **not** assume `holidays_events.csv` captures the full shock!
5. **Strict horizon-alignment for BOTH `oil.csv` AND `transactions.csv`:**
   - Reindex `oil.csv` to calendar days, forward-fill missing values backward-blindly, and compute **horizon-aligned** features (`oil_lag_{h}`, `oil_ma_30_lag_{h}`, `oil_pct_chg_30d_lag_{h}` — never future oil!).
   - Ban same-day `transactions.csv`; build strictly horizon-aligned `store_tx_lag_{h}`, `store_tx_dow_ma_8w_lag_{h}`. The **118 sales-without-transactions store-days** get `tx_missing = 1`; their lag features are missing (rolling means computed over present days), never zero-filled.
6. **Reporting slices:** Train globally across all 33 families; report **(a) 9 Perishable Families** (`BREAD/BAKERY`, `DAIRY`, `DELI`, `EGGS`, `MEATS`, `POULTRY`, `PREPARED FOODS`, `PRODUCE`, `SEAFOOD`) separately from **(b) All 33 families**.

### 6.2 Seasonality Analysis (`seasonality.py`)
- **MSTL Decomposition** (period 7 weekly + period 365.25 annual) isolating trend, weekly rhythm, annual seasonality curve, and shocks (2016 earthquake).
- **Fourier + Ridge Regression** (`K = 6` annual + `K = 3` weekly harmonics + reconciled holidays + 15th/month-end paydays + `is_earthquake_window`) extracting clean **seasonal indices** and **holiday uplift factors** per perishable family.

### 6.3 Long-Horizon Benchmark & Validation
- **Rolling-Origin CV inside `train.csv` (`test.csv` has no labels!):**
  - **16-day horizon:** 4 seasonal folds across 2017 (+ YoY `2016-08` check).
  - **28-day & 90-day horizons:** 3 rolling folds ending inside 2016–2017.
- **Models:** Seasonal Naive (`lag_364` / `lag_7`), Fourier + Ridge, LightGBM (point + quantile `q10/q50/q90`), XGBoost (`hist`), CatBoost (`log1p(sales)` optimizing **RMSLE**).
- **Metrics (Separate Scorecard):** `RMSLE` (primary), `WAPE`, `MASE`, `Bias`, `PICP_80`, `MPIW_80` — broken down by Perishable vs Non-Perishable, `2013+` vs `2014+`, and **with vs without earthquake window**.

---

## 7. Track C (Customer Module): Instacart Market Basket

**Role:** Standalone customer purchasing pattern intelligence (**behavior-only, no prices/quantities, zero joins to Tracks A/B**).

### 7.1 Preprocessing, Boundaries & Data Limits (Updated for Should-Fix #6!)
1. Convert all 6 CSVs to Parquet via DuckDB.
2. Strict boundaries: `prior` (`3.21M` orders, `206,209` users) = feature history & affinity only; `train` (`131,209` users) = supervised targets; `test` (`75,000` users) = excluded from supervised eval (no labels!).
3. Single `is_missing_catalogue` flag for the 1,258 products missing both aisle and department (Phase 0: the two missing sets are identical).
4. **Capped `days_since_prior_order == 30.0` handling:** Add explicit `is_gap_capped_30` flag and `pct_gaps_capped_30` user feature; note in all reports that cumulative `days_since_last_bought` is a **lower bound** whenever a capped 30-day gap occurs (rely primarily on **`orders_since_last_bought`** and capped-aware ratios!).
5. **User-grouped split** on the 131,209 `train` users: `70% train / 15% val / 15% test` (zero user overlap!).

### 7.2 Sub-module C1 — Pairwise Co-Purchase Rules (Association Analysis)
- Compute **exact pairwise (2-itemset) co-occurrence counts** via DuckDB self-join over all `3.21M` `prior` orders (zero sampling error!).
- Scope to perishable pairings (`produce`, `dairy eggs`, `bakery`, `deli`, `meat seafood`) at aisle level (`134` aisles) and top-`1,000` SKU level.
- **Explicit limitation:** Rules are **pairwise-only (2-itemsets)**; optionally run `mlxtend` FP-Growth on a stratified sample only if exploring 3+ multi-item bundles.
- Metrics: `support`, `confidence`, `lift`, `conviction` (with minimum support pruning).

### 7.3 Sub-module C2 — Next-Basket Reorder Prediction
- Candidate pairs: `(user, previously-bought prior product)`.
- **Report Candidate-Set Ceiling (Mandatory!):** Phase 0 measured **40.1406%** of `order_products__train` items never appeared in `prior` — the hard upper bound is recall **59.86%** / F1 ≈ 0.749. Print model F1 **as a share of this ceiling** in every C2 report; the dashboard must not promise new-product discovery from the history-only candidate set.
- Features (strictly from `prior`): user cadence/size/perishable-share, product reorder rate/cart position, user×product count, `orders_since_last_bought`, overdue ratio, streak, `days_since_last_bought_lb` (**explicitly labeled lower bound due to 30-day cap** + `any_gap_capped_30`).
- Models: Repeat-last-order heuristic → Logistic Regression → Random Forest (stratified users) → **LightGBM, XGBoost, CatBoost**.
- **Threshold tuning rule:** Tune probability threshold maximizing **mean basket-level F1 strictly on the `val` user split**, freeze it, and evaluate **once** on the held-out `test` user split!
- Metrics: `ROC-AUC`, `PR-AUC`, `LogLoss`, `Brier Score`, **Mean Basket-F1 (val-tuned threshold)** vs **Candidate-Set Ceiling**, and perishable-department slice.

### 7.4 Sub-module C3 — K-Means Customer Behavioral Segmentation
- All `206,209` users from `prior` (**behavior-only — no monetary spend claims**).
- Curated, winsorized (p1/p99), scaled feature vector: `order_count`, `mean/std days_since_prior_order` (+ `pct_gaps_capped_30`), `avg_basket_size`, `reorder_rate`, `perishable_share`, `produce_share`, `dairy_share`, `bakery_deli_share`, `weekend_order_share`, `sin/cos` peak order hour.
- Sweep `k ∈ {3..10}`: Elbow, Silhouette (20k fixed sample), Davies-Bouldin, Calinski-Harabasz, and **5-seed pairwise ARI stability** (gate: `ARI > 0.85`). Assign descriptive persona names from centroids.

---

## 8. Consolidated Evaluation & Governance Scorecards

All three tracks publish **separate, non-comparable JSON scorecards** under `artifacts/scorecards/`:

| Track | Scorecard | Headline ML Metric | Headline Decision / Business Metric | Mandatory Baselines | Statistical & Integrity Guard |
|---|---|---|---|---|---|
| **Track A** (`FreshRetailNet + FoodKeeper`) | `track_a_scorecard.json` | **Official uncensored date-avg WAPE/WPE** (`stock_hour6_22_cnt==0`, stratified by `psd`); temp-binned CQR `PICP/MPIW`; analytic risk calibration | **Unsold perishable stock % delta** at **pre-frozen 90%/95% fill** across `L ∈ {1,2,3,5}`, `ℓ ∈ {0,1,2}`, **`R2` & `R3`**, **seen + unseen stores** | R0/R1 recovery; M0a/M0b/M1; P0/P1-MA/**P1-DOW**/P2/P3 | Single-shot `eval` manifest; 1,000-resample **paired** block bootstrap 95% CIs; shrink plausibility gate; claim invalidators |
| **Track B** (`Favorita`) | `track_b_scorecard.json` | RMSLE (16d / 28d / 90d), WAPE, MASE | Perishable vs non-perishable seasonal amplitude & holiday lift factors | Seasonal Naive, Fourier + Ridge | All-closure filter, horizon-aligned oil/tx, `2013+` vs `2014+`, earthquake window check |
| **Track C** (`Instacart`) | `track_c_scorecard.json` | PR-AUC, ROC-AUC, Mean Basket-F1 (**val-tuned vs ceiling**), Brier, Lift, Silhouette | Pairwise rule count (lift > 1.5), cluster stability (ARI > 0.85) | Last-order heuristic, Logistic, RF | 0 user overlap, capped-30 flag, candidate-set ceiling reported |

### Automated Leakage, Lock & Physics Tests (`tests/`)
- [ ] **`test_eval_lock.py`:** AST/source guard scanning **BOTH `src/` Python scripts AND every code cell in `notebooks/*.ipynb`** (excluding `04_track_a_single_shot_eval_unlock.ipynb` and `unlock_eval.py`). **Whitelists exactly one metadata-only footer read in notebook `00`** (`pyarrow.parquet.ParquetFile(...).metadata` / `.schema_arrow` — schema + row count only, **zero data rows read**), and **fails** on any row-level read, copy, or reference to `data_locked/` or `eval.parquet` anywhere else! Enforces that `eval_unlock_manifest.json` blocks re-execution and `frozen_policy_params.json` exists first.
- [ ] **`test_leakage_track_a.py`:** `LEGAL` tier excludes target-day `hours_stock_status`, `hours_sale`, and realized target-day weather; `R2`/`R3` fit strictly inside each fold; unseen-store split has 0 store overlap in train/encoders/recovery.
- [ ] **`test_fefo_physics.py`:** Exact unit conservation ($\sum Q + I_{\text{init}} = \sum \text{sold} + \sum \text{waste} + I_{\text{final}}$, tolerance `1e-9`), zero negative inventory, `L=1, ℓ=1, I_{t,1}=10, d̂_t=8 → IP_eff == 8` (not `0`), **zero ML forecast contamination inside `P0`/`P1-MA`/`P1-DOW` depletion**, zero quantile crossings.
- [ ] **`test_horizon_alignment.py`:** Track B `oil` & `transactions` lags strictly `≥ h`; Track C zero user overlap & val-only F1 threshold.
- [ ] **`test_no_cross_joins.py`:** Zero cross-dataset IDs or merges between FreshRetailNet, Favorita, and Instacart.

---

## 9. Local Backend, Frontend & Decision-Support UX Blueprint

All serving, backend API, and frontend/dashboard work runs **locally** consuming **only the verified `export_bundle/`** (`≤ 250 MB` precomputed full grid + manifests — zero raw `data/` files and zero ML training required locally!).

### Locked Architecture: **React + FastAPI (Precomputed Serving Only)**
- **Single frontend choice:** **React (Vite + Tailwind + Plotly/Recharts)** consuming the FastAPI REST API *(do NOT layer Streamlit in front of FastAPI — Streamlit is only a fallback if dropping FastAPI completely!)*.
- **FastAPI Backend (`src/backend/`, running in local Python `3.13` `.venv-serve`):** Validates `bundle_manifest.json` (SHA-256 checksums, `git_commit_hash`, pinned versions) on startup; serves **precomputed** Parquet/JSON endpoints in `< 50 ms`:
  - `GET /api/overview` — headline KPI ranges (`L ∈ {1,2,3,5}`), `eval_unlock_manifest.json` status, `git_commit_hash`, provenance metadata.
  - `GET /api/inventory/kpi-grid` & `GET /api/inventory/pareto` — slices the **FULL precomputed matrix** (`kpi_grid.parquet` / `pareto_grid.parquet`: `L × ℓ × policy × operating_point × cohort × recovery × tier × eta`, computed over all 50,000 series!).
  - `GET /api/inventory/action-table?L=&lead_time=&cohort=&recovery=&eta=` — deterministic **500 store-SKU sample** (`action_table_snapshot.parquet`, `LEGAL` tier, clearly badged as representative sample).
  - `GET /api/inventory/forecast-metrics` — official uncensored `WAPE`/`WPE` by `psd` bin, temp-binned CQR coverage, `psd`-stratified masking errors.
  - `GET /api/seasonality/{family}` — Favorita STL curves, holiday uplifts, `2013+` vs `2014+`, 6 representative store curves, 16/28/90d scorecard.
  - `GET /api/customers/copurchase`, `/reorder`, `/segments` — top 500 pairwise rules, Basket-F1 vs candidate ceiling, 206k-user segment summaries + 2k-point stratified scatter sample.
- **Live `/predict` Scope Decision:** **Explicitly dropped from default scope** — serving live Track A GBDT predictions requires shipping multi-GB rolling lag/feature-history stores for 50k series. Native `.txt`/`.ubj`/`.cbm` models remain archived in `export_bundle/models/` for reproducibility, while UI/API serves honest **precomputed** outputs!

### Provenance Badge System (Always Visible)
- 🟢 **`OBSERVED`** — Directly measured from real dataset records.
- 🟡 **`SIMULATED`** — Depends on FoodKeeper shelf-life regimes, cost ratios, or markdown elasticity.
- 🔵 **`BENCHMARK / SEPARATE MODULE`** — Favorita or Instacart standalone insight (zero join to Track A).
- ⚪ **`REFERENCE`** — External published retail shrink benchmark (~5% produce, ~7% bakery, ~9% deli).

### Four Dashboard Tabs
1. **Executive Overview & Claim Card:**
   - One-line architecture visual + proven single-shot `eval` manifest badge + `git_commit_hash` bundle badge.
   - Headline KPI cards **showing the full `L ∈ {1, 2, 3, 5}` range** (never a single `L = 3` default!), **both `R2` and `R3`**, **seen vs unseen stores**, and explicit **"field pilot required"** disclaimer!
2. **Inventory Optimizer & Replay Simulator (Claim Core):**
   - Controls: **Shelf-life regime `L` (`1/2/3/5` d)**, **Lead time `ℓ` (`0/1/2` d)**, **Service target (`90%` / `95%` pre-frozen) or Cost Ratio (`C_u/C_o`)**, **Store cohort (`Seen` / `Unseen 20%`)**, **Recovery basis (`R2` / `R3` / `R0 biased sensitivity`)**, **Feature tier (`LEGAL` default / `ORACLE` upper bound)**, and **Markdown Elasticity toggle (`η = 0.0` default = off!)** — all served instantaneously from `kpi_grid.parquet` / `pareto_grid.parquet`!
   - **Action Table (500-SKU Deterministic Sample Badge):** `Store-SKU | Effective Inv. Position (IP_eff) | Protection-Period P50 (P10–P90) | Analytic Expiry Risk % | Recommended Action` — aging stock shows **`Markdown Risk Flag`** by default and **`Apply Y% Discount (Simulated, η=…)`** *only* when `η > 0`!
   - **Waste vs. Lost-Sales Pareto Frontier** (P0, P1-MA, **P1-DOW**, P2, P3, P4, optional P5) + shrink-benchmark reference band (`5%–9%`).
   - **Official Uncensored Forecast Panel:** Date-averaged `WAPE`/`WPE` by `psd` bin + temp-binned CQR coverage (`<20°C`, `20–26°C`, `>26°C`) + `psd`-stratified masking error chart.
3. **Seasonality Explorer (Favorita — Separate Module):**
   - Perishable (9 families) vs non-perishable filter, MSTL decomposition, annual seasonal index, holiday uplift, earthquake window shaded, `2013+` vs `2014+` toggle, and 16d/28d/90d scorecard.
4. **Customer Intelligence (Instacart — Separate Module):**
   - Top 500 pairwise co-purchase rules table (sorted by Lift & Support), reorder calibration/PR/ROC + **Basket-F1 vs Candidate-Set Ceiling** bar, and K-Means behavioral personas with ARI stability badge.

---

## 10. Phased Execution Roadmap & Milestones (Colab ML → Local App!)

| Phase | Where | Scope | Key Deliverables (Saved to Drive in Phases 0–6.5!) | Hard Gate | Est. Effort |
|---|---|---|---|---|---|
| **Phase 0: Setup & EDA Gate** | **Colab** (`00_setup_and_eda_gate.ipynb`) | **Clone GitHub repo** into `/content/ShelfSense`, upload train `data/` to Drive (`eval.parquet` isolated in **`data_locked/`**, NOT copied!), record actual Colab Python (`3.13.18` verified) in the lock file, run `eda_verify.py` & `splits.py` | `reports/eda_summary.md`, `splits_manifest.json`, Parquet mirrors, `requirements_colab_lock.txt` | `hours_stock_status` sign, `discount`, `psd` bins, closures, Instacart ceiling & 30d-cap verified; `test_eval_lock.py` green across `src/` + `notebooks/` | 1–2 days |
| **Phase 1: Track A — FoodKeeper & Dual Recovery (CV Only)** | **Colab** (`01_track_a_foodkeeper_and_recovery.ipynb`) | `foodkeeper_parser.py`, `demand_recovery.py` (`R0, R1, R2, R3` fit **per CV fold**), `psd`-stratified masking harness | `foodkeeper_clean.parquet`, `recovery_benchmark.json`, per-fold recovered targets | Both `R2` and `R3` beat `R0` on `psd`-stratified/reweighted masked WAPE & Bias | 2–3 days |
| **Phase 2: Track A — CV Forecasting & Rolling CQR (NO `eval`!)** | **Colab** (`02_track_a_cv_forecast_and_cqr.ipynb`) | GPU/CPU training: `LEGAL` vs `ORACLE`, protection-period targets `ℓ ∈ {0,1,2}`, M0a–M7 on **seen CV + unseen-store CV** | Native models (`.txt`/`.ubj`/`.cbm`), Ridge/Logistic JSON coeffs, precomputed RF metrics, `track_a_cv_forecast.json` | GBDTs beat M0a/M0b/M1 under official uncensored protocol; 0 quantile crossings; **`data_locked/eval.parquet` untouched!** | 4–5 days |
| **Phase 3: Track A — FEFO Simulator, Policy Freeze & Risk (CV Only!)** | **Colab** (`03_track_a_fefo_sim_and_policy_freeze.ipynb`) | `inventory_sim.py` (**policy-own `IP_eff`**, 14–28d continuous warm-up + empty-vs-steady check), `tune_policies.py` (freeze `P1-DOW` `b` & `P4` `q*` for 90%/95% fill), `train_expiry_risk.py`, shrink plausibility check | `frozen_policy_params.json`, `track_a_cv_replay.json`, `shrink_plausibility.md`, SHA-256 pre-unlock manifest | FEFO conservation exact (`1e-9`); `IP_eff` & no-ML-baseline tests pass; `P1-DOW` shrink plausible vs 5–9% ref; **all choices FROZEN!** | 3–4 days |
| **Phase 4: Single-Shot `eval.parquet` Unlock Gate** | **Colab** (`04_track_a_single_shot_eval_unlock.ipynb`) | Verify Drive manifest absent + frozen manifest present → **copy `data_locked/eval.parquet` ONCE** → 28d pre-eval warm-up → score uncensored forecasts + full replay grid (`R2` & `R3`, `L ∈ {1,2,3,5}`, `ℓ ∈ {0,1,2}`, seen + unseen) + paired bootstrap CIs + claim invalidators | `eval_unlock_manifest.json` (timestamp + SHA-256 + `git_commit_hash`), **`track_a_scorecard.json`** | All automated tests green; claim invalidators evaluated honestly (pass or report "no claim") | 1 day |
| **Phase 5: Track B — Favorita Seasonality Module** | **Colab** (`05_track_b_favorita_seasonality.ipynb`) | All-closure filter, holiday Transfer, earthquake window, horizon-aligned oil/tx, `2013+` vs `2014+`, MSTL + Fourier + 16/28/90d CV | Native models, JSON Fourier/Ridge coeffs, `seasonal_indices.parquet`, `track_b_scorecard.json` | Leakage tests pass; GBDTs beat Seasonal Naive across horizons | 2–3 days |
| **Phase 6: Track C — Instacart Customer Module** | **Colab** (`06_track_c_instacart_customer.ipynb`) | Exact DuckDB top-500 pairwise rules, `prior→train` features (capped-30 flag), candidate ceiling, val-tuned F1 threshold, K-Means + ARI | Native models, JSON Logistic coeffs, `copurchase_rules.parquet`, `customer_segments_summary.parquet`, `track_c_scorecard.json` | 0 user overlap; ceiling reported; K-Means ARI > 0.85 | 3–4 days |
| **Phase 6.5: Package & Verify Export Bundle** | **Colab → Local** (`07_package_export_bundle.ipynb`) | Commit notebooks to GitHub; build **`≤ 250 MB`** `ShelfSense_export_bundle_v1.zip` (precomputed full grid + deterministic table samples + `git_commit_hash` + `requirements_colab_lock.txt`); verify on **local Python `3.13` venv** | `export_bundle/` verified locally (`verify_export_bundle.py`) | 100% SHA-256 match; bundle ≤ 250 MB; schema + native model load check green on Windows Py3.13 | 0.5 day |
| **Phase 7: Local Backend, Frontend, Repro Gate & QA** | **Local** (`.venv-serve` Py3.13) + **Colab repro check** | FastAPI backend (`src/backend/`) serving precomputed `export_bundle/` + **React (Vite)** 4-tab UI, `pytest` suite, `README.md`, Model Cards, **clean-run reproduction gate on deterministic subset/fold** | Running React + FastAPI app + reproducible repo + `repro_check.json` | **Clean-run repro matches scorecards within tolerance (`|Δ WAPE| ≤ 0.002`, `|Δ RMSLE| ≤ 0.002`, `|Δ waste%| ≤ 0.2 pp`)**; `<50ms` API; zero forbidden claims | 2–4 days |

> **Total Estimated Engineering Time:** ~19–29 focused engineering days (**Phases 0–6.5 on Colab, Phase 7 React+FastAPI locally**).

---

## 11. Risks, Limitations & Engineering Mitigations

| Risk / Failure Mode | Impact | Severity | Concrete Mitigation |
|---|---|---|---|
| **Eval unlock leakage** (tuning policies after seeing eval forecasts, or notebook cell reading `eval.parquet` early) | Inflated, irreproducible headline claim | 🔴 High | Physically isolate **`MyDrive/ShelfSense/data_locked/eval.parquet`** (only copied in notebook `04`); AST/source guard `test_eval_lock.py` scans **both `src/` and `notebooks/*.ipynb`**; Drive-persisted SHA-256 `eval_unlock_manifest.json` blocks re-execution. |
| **ML contamination of traditional baselines in `IP_eff`** | Biased/meaningless baseline comparison | 🔴 High | Each policy depletes using **its own demand scenario** (`P0`/`P1-MA` = `MA_14`, `P1-DOW` = `same_dow_mean_4w`, `P2` = obs `p50`, `P3–P5` = rec `p50`); unit-tested in `test_fefo_physics.py`. |
| **Colab ↔ Local code drift** | Exported artifacts don't match repo code | 🟡 Medium | GitHub single source of truth; notebook 00/every notebook clones repo into `/content/ShelfSense`; finished notebooks committed back; **`git_commit_hash`** stamped in `bundle_manifest.json`. |
| **Colab disconnects / slow Drive FUSE I/O / RAM exhaustion** | Lost training runs or OOM on 108M hourly / 32.4M prior rows | 🔴 High | Copy active train data to `/content/data` NVMe SSD; checkpoint every completed phase to Drive; DuckDB/Polars lazy scans; T4/L4/high-RAM runtime. |
| **Cross-version / pickle deserialization failures (Colab Py3.13 → Local)** | Crashes loading exported models locally | 🟡 Medium | Local **Python `3.13` venv** matching Colab pins (Colab verified 3.13.18 in Phase 0); native formats (`.txt`, `.ubj`, `.cbm`), **JSON coefficients for Linear/Ridge/Logistic**, **precomputed-only RF**, and precomputed serving architecture. |
| **Non-bit-exact GPU reproduction** | Re-run metrics drift slightly from scorecard | 🟢 Low–Med | Phase 7 clean-run reproduction gate on deterministic subset/fold with explicit tolerances (`|Δ WAPE| ≤ 0.002`, `|Δ RMSLE| ≤ 0.002`, `|Δ waste%| ≤ 0.2 pp`). |
| **Recovery circularity & masking selection bias** | Overstated waste gains / understated high-demand bias | 🔴 High | Require claim to hold under **both `R2` & `R3`** (report range); stratify & reweight masking by `psd`; label `R0` replay as *biased sensitivity*. |
| **Wrong `hours_stock_status` or `discount` sign** | Inverted recovery / promo features | 🔴 High | Phase 0 hard-stop assertions verifying correlation with `stock_hour6_22_cnt`, `hours_sale`, and `activity_flag`. |
| **Unrealistic baseline shrink rate** (e.g., 30% waste in `P1-DOW`) | Impressive % reduction off an absurd baseline | 🔴 High | Phase 3 plausibility gate vs published 5% produce / 7% bakery / 9% deli benchmarks + automatic claim invalidators. |
| **Summing daily quantiles / p50-depletion approximation for `ℓ ≥ 1`** | Wrong stock coverage under lead time | 🟡 Medium | Direct protection-period quantiles $Y_{t,\ell}^{\text{prot}}$ (`ℓ ∈ {0, 1, 2}`) + policy-own `IP_eff`; disclose slight over-ordering when `P4`/`P5` deplete at `p50` while ordering at $q^* > 0.50$. |
| **Heatwave shift breaking CQR exchangeability** (`26.4–32.3°C` in eval) | Under-coverage in hottest week | 🟡 Medium | Rolling temporal CQR recalibration + empirical `PICP/MPIW` reported by temperature bin and `psd` tier. |
| **Deployable vs oracle feature leakage** (realized future weather) | Unachievable live performance | 🟡 Medium | `LEGAL` tier (lagged/no weather) is mandatory headline; `ORACLE` isolated as diagnostic upper bound only. |
| **Simulator distillation in A6 expiry-risk classifier** | Inflated PR-AUC measuring FEFO arithmetic | 🟡 Medium | **Analytic CDF sell-through probability** is primary risk score; classifier demoted to labeled `SIMULATED` ranking layer with no-stock-ratio ablation. |
| **Normalized units & missing COGS/price/lead-time** | Cannot claim real dollars | 🟡 Medium | Dimensionless KPIs (% unsold stock, fill rate, normalized cost index), field-pilot caveat. |
| **Instacart 30-day cap & candidate ceiling** | Distorted gap features / unexplained F1 cap | 🟢 Low–Med | Explicit `is_gap_capped_30` flag, `orders_since_last_bought` primary feature, exact candidate-set ceiling printed. |
| **Favorita hidden closures / 2013 shifts / earthquake** | Inflated RMSLE & distorted seasonal curves | 🟢 Low–Med | Detect all-33-zero store closures, test `2013+` vs `2014+`, explicit `is_earthquake_window`, horizon-aligned `oil`/`transactions`. |

---

## 12. Defensible Portfolio & Interview Framing

### What Makes ShelfSense Stand Out to a Senior Reviewer
1. **Leakage-Proof Evaluation Protocol:** Single-shot SHA-256-locked `eval.parquet` unlock, official uncensored date-averaged scoring, unseen-store 20% holdout, decision-time-legal features, and pre-frozen matched-service tuning against a fair DOW-aware baseline.
2. **Real-World Censoring Rigor:** Two independent stockout-recovery methods (`R2` & `R3`) validated with `psd`-stratified masking — claim must hold across **both** or it is retracted.
3. **Math-Grounded Inventory Decisions:** Direct protection-period CQR quantiles (`ℓ ∈ {0, 1, 2}`), effective inventory position ($\text{IP}^{\text{eff}}_{t,\ell}$), continuous 14–28d warm-up FEFO replay, shrink-benchmark plausibility gate, and analytic CDF sell-through risk.
4. **Clean ML-to-Product Separation:** All ML compute checkpointed cleanly on Google Colab with portable native model export + checksummed manifest feeding a fast local FastAPI backend and frontend.
5. **Scientific Honesty & Isolation:** Strict zero-join separation across FreshRetailNet, Favorita, and Instacart; explicit `OBSERVED` / `SIMULATED` / `BENCHMARK` / `REFERENCE` provenance badges; no invented dollars or fake SKU-name joins.
6. **All 7 Classical ML Families Used Purposefully:** Linear/Ridge/Logistic, Random Forest, LightGBM, XGBoost, CatBoost, Quantile Regression, and K-Means — each deployed where it fits best.

### Defensible Headline Summary Template
> *"Built **ShelfSense**, an ML-powered perishable inventory optimization platform that turns decision-time-legal, CQR-calibrated protection-period demand forecasts (`ℓ ∈ {0, 1, 2}`) into FEFO replenishment decisions across 50,000 real store-SKU series (seen + 20% unseen-store holdout). Evaluated via a single-shot locked holdout with pre-frozen matched service levels against a DOW-aware traditional baseline, delivering **replay-estimated X_min%–X_max% less unsold perishable stock on recorded real demand under USDA FoodKeeper-anchored shelf-life regimes (`L ∈ {1, 2, 3, 5}` days)** and two independent stockout-recovery methods — paired with standalone seasonality (Favorita) and grocery customer behavior (Instacart) intelligence modules. Trained and validated on Google Colab with checksummed native model export powering a local FastAPI backend and decision-simulation frontend. Live store field pilot required to verify real-world shrink, lead times, and markdown elasticity."*

---
*End of Plan (v2.2 — Audit-Ready Colab-to-Local) — Ready to execute starting at **Phase 0 (`00_setup_and_eda_gate.ipynb` on Google Colab, cloning GitHub repo)**.*
