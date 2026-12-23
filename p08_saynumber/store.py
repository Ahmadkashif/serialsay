"""Save and load results as JSON in outputs/, so that the report and the deck read real runs."""
from __future__ import annotations

import json

from p08_saynumber import OUTPUT_DIR


def save(name: str, value) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / f"{name}.json").write_text(json.dumps(value, separators=(",", ":")) + "\n")


def load(name: str):
    path = OUTPUT_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"outputs/{name}.json. Run the subcommand that makes it first.")
    return json.loads(path.read_text())
