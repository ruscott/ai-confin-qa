# data/loader.py

import json
from functools import lru_cache
from pathlib import Path

from config import settings
from src.models.record import Record


@lru_cache(maxsize=1)
def _load_all_records() -> list[Record]:
    """
    Load and validate all records once.
    Cached to avoid repeated disk reads.
    """
    path = Path(settings.data_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {settings.data_path}")

    records = []

    with path.open() as f:
        raw_data = json.load(f)
        for item in raw_data["train"]:
            records.append(Record(**item))

    return records


def load_record(record_id: str) -> Record:
    """
    Retrieve a single record by ID.
    """
    records = _load_all_records()

    for record in records:
        if record.id == record_id:
            return record

    raise ValueError(f"Record ID not found: {record_id}")
