# tests/test_loader.py

import json
from typing import Any

import pytest

from src.data.loader import _load_all_records, load_record
from src.models.record import Record

# Sample fake data
FAKE_DATA = {
    "train": [
        {
            "id": "rec1",
            "doc": {"pre_text": "Pre 1", "table": {}, "post_text": "Post 1"},
        },
        {
            "id": "rec2",
            "doc": {"pre_text": "Pre 2", "table": {}, "post_text": "Post 2"},
        },
    ]
}


@pytest.fixture
def fake_data_file(
    tmp_path: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> Any:
    """
    Create a temporary JSON data file and patch settings.data_path to point to it.
    """
    data_file = tmp_path / "fake_data.json"
    with data_file.open("w") as f:
        json.dump(FAKE_DATA, f)

    # Patch settings.data_path
    from config import settings

    monkeypatch.setattr(settings, "data_path", str(data_file))

    return data_file


def test_load_all_records(fake_data_file: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that _load_all_records loads and validates records correctly."""
    # Clear lru_cache to reload
    _load_all_records.cache_clear()

    records = _load_all_records()
    assert len(records) == 2
    assert all(isinstance(r, Record) for r in records)
    assert [r.id for r in records] == ["rec1", "rec2"]


def test_load_record_success(
    fake_data_file: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test that load_record successfully retrieves a record by ID."""
    _load_all_records.cache_clear()
    record = load_record("rec1")
    assert isinstance(record, Record)
    assert record.id == "rec1"


def test_load_record_not_found(
    fake_data_file: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test that loading a non-existent record ID raises ValueError."""
    _load_all_records.cache_clear()
    with pytest.raises(ValueError, match="Record ID not found"):
        load_record("nonexistent")


def test_load_file_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a FileNotFoundError is raised when the data file does not exist."""
    # Patch settings.data_path to a non-existent file
    from config import settings

    monkeypatch.setattr(settings, "data_path", "/non/existent/file.json")

    # Clear cache so it tries to reload
    _load_all_records.cache_clear()
    with pytest.raises(FileNotFoundError, match="Data file not found"):
        _load_all_records()
