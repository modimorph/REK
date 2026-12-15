"""Skips device-marked backend tests unless REK_GPU=1 is set."""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))


def pytest_collection_modifyitems(config, items):
    if os.environ.get("REK_GPU") == "1":
        return
    skip = pytest.mark.skip(reason="device test: set REK_GPU=1 to run on the assigned GPU")
    for item in items:
        if "device" in item.keywords:
            item.add_marker(skip)
