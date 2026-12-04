"""Tests for env/pollen.py on a small FAKE NAB export (invented numbers, same layout).

The real NAB file is private and never read here.
"""
import numpy as np
import pandas as pd
import pytest

from env import pollen

FAMILY = ["Date", "Aceraceae (maple family)", "Gramineae / Poaceae", "Polygonaceae (buckwheat family)",
          "Pinaceae (pine family)", "", "", "Pleosporaceae/Ascomycota", "Station Name"]
TAXON = ["", "Acer", "Gramineae / Poaceae", "Rumex", "Pinaceae", "Other Tree Pollen",
         "Unidentified Pollen", "Alternaria", ""]


def fake_export(path, rows):
    """rows: list of (date, acer, grass, rumex, pinaceae, other_tree). None = blank cell."""
    body = [[d, a, g, r, p, o, 3, 50, "Fake Station"] for d, a, g, r, p, o in rows]
    pd.DataFrame([FAMILY, TAXON, *body]).to_excel(path, header=False, index=False)
    return path


@pytest.fixture
def export(tmp_path):
    rows = [
        # 2010 week 0 (Jan 1-7): counted, nothing
        ("2010-01-04", 0, 0, 0, 0, 0),
        # week 12: trees Moderate (Acer 10 + other 10 = 20 >= 15); conifers huge but excluded
        ("2010-03-26", 10, 0, 0, 5000, 10),
        # week 23: grass mean (30 + 10) / 2 = 20 -> High; weed 12 -> Moderate
        ("2010-06-11", None, 30, 12, None, None),
        ("2010-06-12", None, 10, 12, None, None),
        # week 30: only one taxon counted, blanks elsewhere -> grass 4 -> Low
        ("2010-07-30", None, 4, None, None, None),
        # last counted day: 2010-12-31 (folds into week 51)
        ("2010-12-31", 0, 0, 0, 0, 0),
    ]
    return fake_export(tmp_path / "fake_nab.xlsx", rows)


def run(path, **kw):
    daily, cat, info = pollen.read_nab(path)
    cd = pollen.category_daily(daily, cat, kw.pop("include_conifers", False))
    opts = {**{k: v for k, v in pollen.DEFAULTS.items() if k != "include_conifers"}, **kw}
    return pollen.weekly_levels(cd, **opts).set_index(["year", "week"]), cat, info


def test_columns_classified(export):
    _, cat, info = run(export)
    assert cat == {"acer": "tree", "gramineae / poaceae": "grass", "rumex": "weed",
                   "pinaceae": "conifer", "other tree pollen": "tree"}
    assert info["unknown"] == [] and info["stations"] == ["Fake Station"]


def test_levels(export):
    w, _, _ = run(export)
    assert w.loc[(2010, 0), "pollen_level"] == 0
    assert w.loc[(2010, 12), "tree_level"] == 1 and w.loc[(2010, 12), "pollen_level"] == 1
    assert w.loc[(2010, 23), "grass_level"] == 2 and w.loc[(2010, 23), "weed_level"] == 1
    assert w.loc[(2010, 23), "pollen_level"] == 2
    assert w.loc[(2010, 30), "pollen_level"] == 0
    assert pd.isna(w.loc[(2010, 30), "tree_level"])
    assert (w["pollen_source"] == "nab").all()


def test_conifers_optional(export):
    w, _, _ = run(export, include_conifers=True)
    assert w.loc[(2010, 12), "tree_level"] == 2


def test_weekly_max(export):
    w, _, _ = run(export, weekly_stat="max")
    assert w.loc[(2010, 23), "grass_level"] == 2   # peak day 30


def test_missing_and_offseason_fill(export):
    w, _, _ = run(export)
    assert pd.isna(w.loc[(2010, 5), "pollen_level"])       # in season, not counted -> missing
    assert w.loc[(2010, 46), "pollen_level"] == 0          # off season, not counted -> Low
    assert w.loc[(2010, 46), "filled_offseason"]
    w, _, _ = run(export, offseason_weeks=())
    assert pd.isna(w.loc[(2010, 46), "pollen_level"])


def test_no_fill_before_record_starts(tmp_path):
    rows = [("2007-09-07", 0, 0, 0, 0, 0), ("2008-03-01", 20, 0, 0, 0, 0)]
    w, _, _ = run(fake_export(tmp_path / "f.xlsx", rows))
    assert pd.isna(w.loc[(2007, 0), "pollen_level"])       # before the first count
    assert w.loc[(2007, 47), "pollen_level"] == 0          # after it: filled
    assert pd.isna(w.loc[(2008, 50), "pollen_level"])      # after the last count


def test_output_merges_with_discretize(export, tmp_path):
    from env.discretize import add_pollen
    w, _, _ = run(export)
    smoke = pd.DataFrame({"year": 2010, "week": np.arange(52),
                          "smoke_level": pd.array([0] * 52, dtype="Int64")})
    merged = add_pollen(smoke, w.reset_index())
    assert merged.loc[merged["week"] == 23, "exposure"].item() == 2
    assert pd.isna(merged.loc[merged["week"] == 5, "exposure"].item())
