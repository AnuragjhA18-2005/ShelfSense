"""Eval-lock guard. Scans src/ and notebooks/. Whitelists ONE metadata-only footer read in notebook 00."""
import json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_FILES = {"04_track_a_single_shot_eval_unlock.ipynb", "unlock_eval.py"}
FORBIDDEN = re.compile(r"data_locked|eval\.parquet")
METADATA_OK = re.compile(r"ParquetFile\s*\(.*\)\s*\.\s*(metadata|schema_arrow)")

def _code_text(path: Path) -> str:
    if path.suffix == ".ipynb":
        nb = json.loads(path.read_text(encoding="utf-8"))
        return "\n".join("".join(c.get("source", [])) for c in nb.get("cells", []) if c.get("cell_type") == "code")
    return path.read_text(encoding="utf-8")

def test_no_eval_reads_outside_unlock():
    offenders = []
    targets = list((ROOT / "src").rglob("*.py")) + list((ROOT / "notebooks").glob("*.ipynb"))
    for path in targets:
        if path.name in ALLOWED_FILES:
            continue
        for i, line in enumerate(_code_text(path).splitlines(), 1):
            if not FORBIDDEN.search(line):
                continue
            # the single whitelisted metadata-only footer read in notebook 00
            if path.name == "00_setup_and_eda_gate.ipynb" and METADATA_OK.search(line):
                continue
            offenders.append(f"{path.name}:{i}: {line.strip()}")
    assert not offenders, "Eval-lock violations:\n" + "\n".join(offenders)

def test_unlock_requires_frozen_params():
    src = (ROOT / "src/track_a/unlock_eval.py").read_text(encoding="utf-8")
    assert "frozen_policy_params" in src and "eval_unlock_manifest" in src
