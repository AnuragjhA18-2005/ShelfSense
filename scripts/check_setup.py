"""Local sanity check: structure present, no data committed. Run: python scripts/check_setup.py"""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
need = ["configs/paths.yaml","notebooks/00_setup_and_eda_gate.ipynb","tests/test_eval_lock.py","ShelfSense_ML_Plan.md"]
missing = [n for n in need if not (ROOT/n).exists()]
print("MISSING:", missing or "none")
print("data/ present (must stay gitignored):", (ROOT/"data").exists())
