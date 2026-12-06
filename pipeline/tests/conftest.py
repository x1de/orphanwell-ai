from pathlib import Path

import geopandas as gpd
import pytest

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"


@pytest.fixture
def load():
    return lambda name: gpd.read_file(FIXTURES / name)
