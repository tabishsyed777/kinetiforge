"""Shared pytest fixtures for KinetiForge."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def tmp_replay_path(tmp_path: Path) -> Path:
    """Return a clean temporary JSONL replay file path."""
    return tmp_path / "trajectory.jsonl"
