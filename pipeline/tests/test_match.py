import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from maps.match import eligible, match_sheet, measure_cutoff, nearest_well
from shapely.geometry import Point


def test_matcher_distances(load):
    out = nearest_well(load("matcher_symbols.geojson"), load("matcher_wells.geojson"))
    for _, row in out.iterrows():
        assert row.well_id == "W1"
        assert row.dist_m == pytest.approx(row.expected_dist_m, abs=1.0)


def test_spud_filter_and_clear_match():
    sym = gpd.GeoDataFrame(geometry=[Point(0, 0), Point(1000, 0)], crs="EPSG:32617")
    wells = gpd.GeoDataFrame(
        {
            "well_id": ["old", "new", "unknown"],
            "well_status": ["Active", "Active", "Plugged OG Well"],
            "spud_date": pd.to_datetime(["1930-05-01", "1960-01-01", None]),
            "permit_date": pd.to_datetime([None, None, None]),
        },
        geometry=[Point(40, 0), Point(5, 0), Point(1200, 0)],
        crs="EPSG:32617",
    )
    m = match_sheet(sym, eligible(wells, 1954))  # "new" was drilled after the edition
    assert list(m.well_id) == ["old", "unknown"]
    assert m.dist_m.tolist() == pytest.approx([40, 200])
    assert m.clear.tolist() == [True, True]


def test_cutoff_subtracts_chance_pairs():
    true = np.arange(0.5, 100, 1.0)  # 100 true matches, 10 per 10 m bin up to 100 m
    tail = np.arange(1.0, 300, 2.0)  # chance pairs, the same in both
    clear, null = pd.Series(np.concatenate([true, tail])), pd.Series(tail)
    assert measure_cutoff(clear, null, draws=1) == 100  # 95 of 100 reached in the 90-100 bin
    assert measure_cutoff(pd.Series([10.0] * 50), pd.Series(tail), draws=1) == 50  # floor
