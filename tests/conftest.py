from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from kessler.data.catalog import load_catalog

FIX = Path(__file__).parent / "fixtures"
# The fixtures were captured from the live sources on this date.
FIXTURE_NOW = pd.Timestamp("2026-12-20T00:00:00Z")
T0 = datetime(2026, 12, 20, 0, 0, tzinfo=UTC)


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    return FIX


@pytest.fixture(scope="session")
def catalog():
    cat, _ = load_catalog(fixtures_dir=FIX, now=FIXTURE_NOW)
    return cat
