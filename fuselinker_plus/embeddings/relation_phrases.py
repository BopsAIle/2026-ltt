"""Loader for the hand-written relation phrase table (relation_phrases.yaml)."""
from __future__ import annotations

from pathlib import Path

import yaml

PATH = Path(__file__).with_name("relation_phrases.yaml")


def load_phrases(path: Path = PATH) -> dict[str, dict[str, dict[str, str]]]:
    with open(path) as f:
        return yaml.safe_load(f)


def is_symmetric(phrases: dict, relation: str) -> bool:
    return "sym" in phrases[relation]
