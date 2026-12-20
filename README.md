# ShelfSense

Perishable-inventory ML: stockout demand recovery, protection-period quantile forecasting,
FEFO inventory replay, and a replay-estimated unsold-stock claim on recorded real demand.
Full blueprint: `ShelfSense_ML_Plan.md` (v2.2). A live store field pilot is required to
verify real-world shrink - see the claim-honesty contract in plan §5.7.

## Architecture in one line
FreshRetailNet-50K = claim core (FoodKeeper shelf-life regimes inside it) ·
Favorita = seasonality module · Instacart = customer module · zero joins between datasets.
All ML compute runs on Google Colab; the local app serves a precomputed export bundle.

## Setup
1. **GitHub** holds code only (`src/ configs/ notebooks/ tests/`). Data is gitignored.
2. **Google Drive** `MyDrive/ShelfSense/`: train data in `data/`, the locked eval file
   alone in `data_locked/`, checkpoints in `artifacts/` and `reports/`.
3. **Colab**: open `notebooks/00_setup_and_eda_gate.ipynb`, set your repo URL in the
   bootstrap cell, run top to bottom. Notebooks 00-07 run in order; notebook 04 runs once.
4. **Local (Phase 7)**: Python 3.12 venv `.venv-serve`, `pip install -r requirements_serve.txt`,
   verify the bundle, then build FastAPI + React under `src/backend/` and `src/frontend/`.

## Layout
`configs/` run settings · `notebooks/` Colab phases 00-07 · `src/` reusable modules ·
`tests/` eval-lock, leakage and physics guards · `scripts/` setup/bundle checks.
