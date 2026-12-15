"""Fixtures for end-to-end tests: each test gets a unique run id and both its run and private directories are deleted afterwards."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import e2e_helpers as H  # noqa: E402


@pytest.fixture
def rid():
    r = H.new_run_id()
    yield r
    H.cleanup(r)
