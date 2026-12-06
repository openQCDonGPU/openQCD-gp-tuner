"""Read and update observation records stored as JSON lines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .model import Observation


def load_observations(path: str | Path) -> list[Observation]:
    """Load records, returning an empty list if the file does not exist."""
    db_path = Path(path)
    if not db_path.exists():
        return []

    observations: list[Observation] = []
    for line_number, line in enumerate(
        db_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            observations.append(Observation.from_record(json.loads(line)))
        except Exception as exc:  # pragma: no cover - defensive error message
            raise ValueError(f"failed to parse {db_path}:{line_number}: {exc}") from exc
    return observations


def append_observations(path: str | Path, observations: Iterable[Observation]) -> None:
    """Append observation records to a JSON-lines file."""
    db_path = Path(path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with db_path.open("a", encoding="utf-8") as stream:
        for observation in observations:
            stream.write(json.dumps(observation.to_record(), sort_keys=True))
            stream.write("\n")


def write_observations(path: str | Path, observations: Iterable[Observation]) -> None:
    """Replace the file contents with the supplied observation records."""
    db_path = Path(path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with db_path.open("w", encoding="utf-8") as stream:
        for observation in observations:
            stream.write(json.dumps(observation.to_record(), sort_keys=True))
            stream.write("\n")


def replace_observations(path: str | Path, observations: Iterable[Observation]) -> None:
    """Update the store, replacing old records with matching run_id/source_file pairs."""
    db_path = Path(path)
    new_observations = list(observations)
    replacements = {
        (observation.run_id, observation.source_file)
        for observation in new_observations
    }
    kept = [
        observation
        for observation in load_observations(db_path)
        if (observation.run_id, observation.source_file) not in replacements
    ]
    write_observations(db_path, kept + new_observations)
