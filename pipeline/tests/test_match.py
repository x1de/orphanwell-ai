import pytest
from maps.match import nearest_well


def test_matcher_distances(load):
    out = nearest_well(load("matcher_symbols.geojson"), load("matcher_wells.geojson"))
    for _, row in out.iterrows():
        assert row.well_id == "W1"
        assert row.dist_m == pytest.approx(row.expected_dist_m, abs=1.0)
