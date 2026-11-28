import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SAMPLE = (ROOT / "samples" / "sample_english.txt").read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def sample_text():
    return SAMPLE


def pytest_collection_modifyitems(config, items):
    """Transformer tests download/load large models; run them with RUN_SLOW=1."""
    if os.environ.get("RUN_SLOW") == "1":
        return
    skip = pytest.mark.skip(reason="slow transformer test; set RUN_SLOW=1 to run")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
