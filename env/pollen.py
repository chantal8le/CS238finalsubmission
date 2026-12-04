"""Real NAB pollen counts -> weekly Low / Moderate / High pollen levels for Eugene, OR.

Replaces the placeholder from env/synthetic_pollen.py. It writes the same output file
(data/processed/eugene_weekly_pollen.csv) with pollen_source = "nab", so everything
downstream (discretize.py -> transitions.py -> scenarios.py -> validate.py) reruns unchanged.

PRIVACY: the NAB export is licensed data and stays outside the repo. Pass its path with
--input. This script prints only aggregate summaries (weeks per level, coverage counts),
never raw daily counts, and its output keeps only weekly levels, not counts.

Input: the NAB Excel export (one station, daily rows), with TWO header rows:
    row 1: "Date", then the plant family per column (blank for some), then station columns
           ("Station Name", "Station City", ...)
    row 2: the taxon per column ("Acer", "Alnus", ..., "Gramineae / Poaceae", ...,
           then fungi: "Alternaria", "Cladosporium", ...)
    data:  date, then daily counts in grains/m^3. A BLANK cell means that taxon was not
           counted that day (missing). A 0 means it was counted and none was found.
Columns are identified by the taxon row (row 2), falling back to row 1 where row 2 is blank.

Method
------
1. Each pollen taxon belongs to one category: tree, grass or weed (TAXA below). Fungi,
   "Unidentified Pollen" and station columns are ignored. By default the conifers
   (Pinaceae, Pseudotsuga) are also left out of the tree total: their pollen is large and
   weakly allergenic, but Douglas fir and pine shed heavily in Oregon and would push the
   tree total to High for reasons unrelated to asthma. [CHOICE] Use --include-conifers to
   keep them.
2. Daily category count = sum of that category's taxa. A day counts for a category if at
   least one of its taxa has a value (not blank).
3. Weekly category count = MEAN of the daily counts over the counted days in that week
   (--weekly-stat max uses the peak day instead). Weeks use the same numbering as the
   smoke data: week = (day_of_year - 1) // 7, the last 1-2 days of the year fold into 51.
   A week with fewer than --min-valid-days counted days has no level for that category.
4. Category level from the NAB / AAAAI reporting scale (grains/m^3):
                 Low        Moderate     High        Very high
       tree      1-14       15-89        90-1499     >= 1500
       grass     1-4        5-19         20-199      >= 200
       weed      1-9        10-49        50-499      >= 500
   Our levels: Low = absent or NAB Low, Moderate = NAB Moderate, High = NAB High or Very high.
   Thresholds are in THRESHOLDS; check them against the current AAAAI page before reporting.
5. Weekly pollen_level = worst of the tree, grass and weed levels that were counted.
   Missing if no category was counted.
6. Off-season gaps: NAB stations usually stop counting in winter. Missing weeks in
   OFFSEASON_WEEKS (default Nov - mid-Jan) are set to Low, but only between the station's
   first and last counted day, so years before the record starts stay missing.
   Missing weeks during the pollen season stay missing (transitions.py drops those pairs).

Usage (from the repo root):
    python3 env/pollen.py --input "/path/to/NAB export.xlsx"
    python3 env/pollen.py --input ... --weekly-stat max --include-conifers
    python3 env/pollen.py --input ... --list-columns     # show how each column was classified
Then rerun, in order: env/discretize.py, env/transitions.py, env/scenarios.py, env/validate.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
POLLEN_PATH = REPO_ROOT / "data" / "processed" / "eugene_weekly_pollen.csv"

N_WEEKS = 52
LOW, MODERATE, HIGH = 0, 1, 2
CATEGORIES = ("tree", "grass", "weed")

# Taxon label (row 2 of the NAB header, case-insensitive, whitespace-trimmed) -> category.
TAXA = {
    # trees
    "acer": "tree", "alnus": "tree", "betula": "tree", "carpinus/ostrya": "tree",
    "corylus": "tree", "cupressaceae": "tree", "fraxinus": "tree", "juglans": "tree",
    "liquidambar": "tree", "other tree pollen": "tree", "populus": "tree", "quercus": "tree",
    "salix": "tree", "ulmus": "tree", "morus": "tree", "platanus": "tree", "tilia": "tree",
    "fagus": "tree", "olea": "tree", "carya": "tree", "celtis": "tree", "myrica": "tree",
    # conifers: tree, but excluded unless --include-conifers
    "pinaceae": "conifer", "pseudotsuga": "conifer",
    # grass
    "gramineae / poaceae": "grass", "poaceae": "grass", "gramineae": "grass",
    # weeds
    "artemisia": "weed", "asteraceae (excluding ambrosia and artemisia)": "weed",
    "ambrosia": "weed", "chenopodiaceae/amaranthaceae": "weed", "other weed pollen": "weed",
    "plantago": "weed", "rumex": "weed", "urticaceae": "weed", "typha": "weed",
    "cyperaceae": "weed",
    # pollen we can't assign to a category
    "unidentified pollen": "ignore",
}
# Fungi and station metadata, recognized so they aren't reported as unknown.
FUNGI = {
    "alternaria", "ascospores (undifferentiated)", "basidiospores (undifferentiated)",
    "cladosporium", "curvularia", "dreshslera / helminthosporium", "drechslera / helminthosporium",
    "epicoccum", "ganoderma", "nigrospora", "other fungi", "periconia", "peronospora",
    "pleospora", "rusts", "stemphylium", "torula", "unidentified fungi", "smuts",
    "aspergillus/penicillium", "fusarium", "powdery mildew", "myxomycetes",
}
STATION = {"station name", "station city", "station state", "station postal code",
           "station country"}

# NAB scale lower bounds (grains/m^3) for Moderate and High. Very high folds into High.
THRESHOLDS = {"tree": (15, 90), "grass": (5, 20), "weed": (10, 50)}

DEFAULTS = dict(weekly_stat="mean", min_valid_days=1, include_conifers=False)
# Weeks where a missing week is assumed Low (no counting because there is no pollen):
# weeks 44-51 (~Nov 1 - Dec 31) and 0-1 (Jan 1-14).
OFFSEASON_WEEKS = tuple(range(44, 52)) + (0, 1)


def _clean(label) -> str:
    if label is None or (isinstance(label, float) and np.isnan(label)):
        return ""
    return " ".join(str(label).split()).strip().lower()


def read_nab(path: Path) -> tuple[pd.DataFrame, dict[str, str], dict]:
    """Read the export. Returns (daily counts indexed by date, column -> category, info).

    Only columns classified as tree / conifer / grass / weed are kept. `info` has the
    unrecognized labels and station names (no data values).
    """
    raw = pd.read_excel(path, header=None, dtype=object) if path.suffix.lower() in (".xlsx", ".xls") \
        else pd.read_csv(path, header=None, dtype=object, sep=None, engine="python")
    first = raw.iloc[:, 0].map(_clean)
    hdr = int(np.flatnonzero(first.to_numpy() == "date")[0]) if (first == "date").any() else 0
    fam, tax = raw.iloc[hdr], raw.iloc[hdr + 1]
    labels = [_clean(t) or _clean(f) for f, t in zip(fam, tax)]
    data = raw.iloc[hdr + 2:]

    date = pd.to_datetime(data.iloc[:, 0], errors="coerce")
    keep = date.notna().to_numpy()
    data, date = data[keep], date[keep]

    info = {"unknown": [], "stations": []}
    if "station name" in labels:
        info["stations"] = sorted(data.iloc[:, labels.index("station name")].dropna()
                                  .astype(str).str.strip().unique())

    cols, category, seen = {}, {}, {}
    for j, lab in enumerate(labels[1:], start=1):
        if not lab or lab in FUNGI or lab in STATION:
            continue
        cat = TAXA.get(lab)
        if cat is None:
            info["unknown"].append(lab)
            continue
        if cat == "ignore":
            continue
        n = seen.get(lab, 0)
        seen[lab] = n + 1
        name = lab if n == 0 else f"{lab} ({n + 1})"
        cols[name] = pd.to_numeric(data.iloc[:, j], errors="coerce").to_numpy(dtype=float)
        category[name] = cat
    daily = pd.DataFrame(cols, index=pd.DatetimeIndex(date, name="date"))
    # Same date listed twice (e.g. a correction): average the rows.
    daily = daily.groupby(level=0).mean()
    return daily.sort_index(), category, info


def category_daily(daily: pd.DataFrame, category: dict[str, str], include_conifers: bool) -> pd.DataFrame:
    """Daily total per category; NaN when none of the category's taxa was counted that day."""
    out = {}
    for cat in CATEGORIES:
        members = [c for c, k in category.items()
                   if k == cat or (cat == "tree" and k == "conifer" and include_conifers)]
        if not members:
            out[cat] = pd.Series(np.nan, index=daily.index)
            continue
        block = daily[members]
        out[cat] = block.sum(axis=1, min_count=1)
    return pd.DataFrame(out)


def week_of_year(dates: pd.DatetimeIndex) -> np.ndarray:
    """Week 0-51, same as env/discretize.py; the last 1-2 days of the year fold into 51."""
    return np.minimum((dates.dayofyear.to_numpy() - 1) // 7, N_WEEKS - 1)


def level_from_count(x: pd.Series, cat: str) -> pd.Series:
    mod, high = THRESHOLDS[cat]
    lvl = pd.Series(np.where(x >= high, HIGH, np.where(x >= mod, MODERATE, LOW)), index=x.index, dtype=float)
    return lvl.where(x.notna())


def weekly_levels(cat_daily: pd.DataFrame, *, weekly_stat: str, min_valid_days: int,
                  offseason_weeks=OFFSEASON_WEEKS) -> pd.DataFrame:
    """One row per (year, week) from the first to the last year in the record."""
    df = cat_daily.copy()
    df["year"], df["week"] = df.index.year, week_of_year(df.index)
    g = df.groupby(["year", "week"])
    stat = g[list(CATEGORIES)].agg(weekly_stat)
    n_valid = g[list(CATEGORIES)].count()

    years = range(df["year"].min(), df["year"].max() + 1)
    grid = pd.MultiIndex.from_product([years, range(N_WEEKS)], names=["year", "week"])
    stat, n_valid = stat.reindex(grid), n_valid.reindex(grid, fill_value=0)

    out = pd.DataFrame(index=grid)
    for cat in CATEGORIES:
        x = stat[cat].where(n_valid[cat] >= min_valid_days)
        out[f"{cat}_level"] = level_from_count(x, cat)
    out["n_days_counted"] = n_valid.max(axis=1)
    out["pollen_level"] = out[[f"{c}_level" for c in CATEGORIES]].max(axis=1, skipna=True)

    # Off-season fill: only between the first and last counted day of the record.
    counted = cat_daily.index[cat_daily.notna().any(axis=1)]
    order = lambda years, weeks: np.asarray(years) * N_WEEKS + np.asarray(weeks)
    first, last = order(counted.year, week_of_year(counted))[[0, -1]]
    y, w = grid.get_level_values("year"), grid.get_level_values("week")
    in_record = (order(y, w) >= first) & (order(y, w) <= last)
    fill = out["pollen_level"].isna().to_numpy() & in_record & np.isin(w, offseason_weeks)
    out.loc[fill, "pollen_level"] = LOW
    out["filled_offseason"] = fill

    for c in [f"{c}_level" for c in CATEGORIES] + ["pollen_level"]:
        out[c] = out[c].astype("Int64")
    out["pollen_source"] = "nab"
    return out.reset_index()


def print_summary(weekly: pd.DataFrame, category: dict[str, str], info: dict, args) -> None:
    names = {LOW: "Low", MODERATE: "Moderate", HIGH: "High"}
    counted = {k: sorted(c for c, v in category.items() if v == k) for k in ("tree", "conifer", "grass", "weed")}
    print(f"Columns used: tree {len(counted['tree'])}, grass {len(counted['grass'])}, "
          f"weed {len(counted['weed'])}, conifer {len(counted['conifer'])} "
          f"({'included in tree' if args.include_conifers else 'excluded'})")
    if info["unknown"]:
        print("  WARNING: unrecognized columns, ignored (add them to TAXA if they are pollen):")
        for lab in info["unknown"]:
            print(f"    - {lab}")
    if len(info["stations"]) > 1:
        print(f"  WARNING: {len(info['stations'])} stations in the file; all rows were pooled.")

    lv = weekly["pollen_level"]
    status = lv.map(names).fillna("Missing")
    per_year = (pd.crosstab(weekly["year"], status)
                  .reindex(columns=["Low", "Moderate", "High", "Missing"], fill_value=0))
    per_year["filled"] = weekly.groupby("year")["filled_offseason"].sum()
    print("\nWeeks per pollen level by year (filled = off-season weeks set to Low):")
    print(per_year.to_string())
    full = per_year[per_year["Missing"] == 0]
    if len(full):
        print("\nAverage weeks per year, years with no missing weeks:",
              full[["Low", "Moderate", "High"]].mean().round(1).to_dict())

    month = pd.cut(weekly["week"], [-1, 8, 17, 21, 26, 30, 51],
                   labels=["Jan-Feb", "Mar-Apr", "May", "Jun", "Jul", "Aug-Dec"])
    print("\nShare of non-missing weeks at each level, by season (0=Low, 1=Moderate, 2=High):")
    print(weekly.groupby(month, observed=True)["pollen_level"].value_counts(normalize=True)
          .unstack(fill_value=0).round(2).to_string())
    print("\nWhich category sets the weekly level when it is High (weeks):")
    hi = weekly[lv == HIGH]
    print({c: int((hi[f"{c}_level"] == HIGH).sum()) for c in CATEGORIES})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True, help="NAB export (.xlsx or .csv); kept outside the repo")
    ap.add_argument("--output", type=Path, default=POLLEN_PATH)
    ap.add_argument("--weekly-stat", choices=["mean", "max"], default=DEFAULTS["weekly_stat"],
                    help="weekly count = mean of counted days (default) or the peak day")
    ap.add_argument("--min-valid-days", type=int, default=DEFAULTS["min_valid_days"],
                    help="counted days needed in a week for a category level")
    ap.add_argument("--include-conifers", action="store_true", help="count Pinaceae / Pseudotsuga as tree pollen")
    ap.add_argument("--no-offseason-fill", action="store_true", help="leave missing winter weeks missing")
    ap.add_argument("--list-columns", action="store_true", help="print how each column was classified and exit")
    args = ap.parse_args(argv)

    if REPO_ROOT in args.input.resolve().parents:
        print("WARNING: the raw NAB file is inside the repo. Keep it outside, or under data/raw/ (gitignored).")

    daily, category, info = read_nab(args.input)
    if args.list_columns:
        for col, cat in category.items():
            print(f"  {cat:8} {col}")
        for lab in info["unknown"]:
            print(f"  {'UNKNOWN':8} {lab}")
        return 0
    if daily.empty:
        print("ERROR: no dated rows found. Check the header layout (see the docstring).")
        return 1

    cat_daily = category_daily(daily, category, args.include_conifers)
    weekly = weekly_levels(cat_daily, weekly_stat=args.weekly_stat, min_valid_days=args.min_valid_days,
                           offseason_weeks=() if args.no_offseason_fill else OFFSEASON_WEEKS)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    weekly.to_csv(args.output, index=False)
    y0, y1 = weekly["year"].min(), weekly["year"].max()
    print(f"Saved NAB weekly pollen, {y0}-{y1} ({len(weekly)} weeks) -> {args.output}\n")
    print_summary(weekly, category, info, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
