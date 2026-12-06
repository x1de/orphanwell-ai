from split import assert_no_leakage, assign_split


def test_no_test_block_well_in_training(load):
    hucs = load("split_hucs.geojson")
    wells = assign_split(load("split_wells.geojson"), hucs, test_hucs={"A"}, val_hucs={"D"})
    assert list(wells["split"]) == list(wells["expected_split"])
    assert_no_leakage(wells[wells["split"] == "train"], hucs, test_hucs={"A"})
