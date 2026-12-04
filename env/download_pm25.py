"""Download EPA AQS daily PM2.5 bulk files and build a clean daily Eugene, OR series.

For each year, this fetches the nationwide pre-generated daily files from EPA
(https://aqs.epa.gov/aqsweb/airdata/download_files.html), keeps only Lane County
rows, and saves a small per-year extract. It then combines the extracts into one
daily Eugene PM2.5 table.

Parameters downloaded:
    88101  PM2.5 FRM/FEM mass (regulatory-grade)
    88502  PM2.5 non-FRM/FEM (continuous monitors; fills days 88101 missed in
           early years when filter samplers ran only every 3rd/6th day)

Usage (from the repo root):
    python env/download_pm25.py                      # 2003-2025
    python env/download_pm25.py --start 2018 --end 2020
    python env/download_pm25.py --local-dir ~/Downloads   # use zips already on disk first
    python env/download_pm25.py --force              # re-download even if extracts exist

Outputs:
    data/raw/epa/lane_{param}_{year}.csv   Lane County rows, all monitors (small)
    data/processed/eugene_pm25_daily.csv   one row per day for Eugene
"""

from __future__ import annotations

import argparse
import io
import ssl
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw" / "epa"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

BASE_URL = "https://aqs.epa.gov/aqsweb/airdata/daily_{param}_{year}.zip"
PARAMS = ["88101", "88502"]

STATE_CODE = "41"   # Oregon
COUNTY_CODE = "039"  # Lane County

# Eugene monitors in priority order. Amazon Park is LRAPA's long-running
# residential site; Wilkes Drive fills gaps. Highway 99 (0059) is a roadside /
# industrial-area site and is excluded so it doesn't inflate baseline exposure.
EUGENE_SITE_PRIORITY = ["0060", "0101"]
EXCLUDED_SITES = {"0059"}

# When one monitor reports the same day several times (different averaging
# summaries), prefer the official 24-hour value.
DURATION_PRIORITY = {"24-HR BLK AVG": 0, "24 HOUR": 1, "1 HOUR": 2}

KEEP_COLS = [
    "State Code", "County Code", "Site Num", "Parameter Code", "POC",
    "Latitude", "Longitude", "Sample Duration", "Pollutant Standard",
    "Date Local", "Event Type", "Observation Count", "Observation Percent",
    "Arithmetic Mean", "1st Max Value", "AQI", "Method Name",
    "Local Site Name", "City Name",
]
STR_COLS = {"State Code": str, "County Code": str, "Site Num": str, "Parameter Code": str}


def _ssl_context() -> ssl.SSLContext:
    # python.org macOS installs often lack system CA certs; use certifi's bundle if available.
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _read_zip_csv(data: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
        if len(csv_names) != 1:
            raise ValueError(f"expected one CSV in zip, found {zf.namelist()}")
        with zf.open(csv_names[0]) as fh:
            return pd.read_csv(fh, dtype=STR_COLS, low_memory=False)


def _fetch_zip(param: str, year: int, local_dir: Path | None) -> bytes | None:
    """Return zip bytes from local_dir if present, else download. None if EPA has no file."""
    name = f"daily_{param}_{year}.zip"
    if local_dir is not None and (local_dir / name).exists():
        print(f"  using local {local_dir / name}")
        return (local_dir / name).read_bytes()

    url = BASE_URL.format(param=param, year=year)
    print(f"  downloading {url}")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=120, context=_ssl_context()) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                print(f"  no file on EPA for {param} {year}, skipping")
                return None
            err = e
        except (urllib.error.URLError, TimeoutError) as e:
            err = e
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"failed to download {url}: {err}")


def extract_lane_county(param: str, year: int, local_dir: Path | None, force: bool) -> Path | None:
    """Save Lane County rows for one parameter-year. Returns the extract path."""
    out = RAW_DIR / f"lane_{param}_{year}.csv"
    if out.exists() and not force:
        print(f"  {out.name} already exists, skipping (use --force to redo)")
        return out

    data = _fetch_zip(param, year, local_dir)
    if data is None:
        return None
    df = _read_zip_csv(data)
    lane = df[(df["State Code"] == STATE_CODE) & (df["County Code"] == COUNTY_CODE)]
    lane = lane[[c for c in KEEP_COLS if c in lane.columns]]

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    lane.to_csv(out, index=False)
    print(f"  saved {len(lane)} Lane County rows -> {out.relative_to(REPO_ROOT)}")
    return out


def one_value_per_site_day(lane: pd.DataFrame) -> pd.DataFrame:
    """Collapse to one PM2.5 value per (site, date).

    Within a site: keep the best-duration row per (param, POC, date), average across
    POCs, and prefer 88101 over 88502 on days where both exist.
    """
    df = lane.copy()
    df["dur_rank"] = df["Sample Duration"].map(DURATION_PRIORITY).fillna(9)
    df = (df.sort_values("dur_rank")
            .drop_duplicates(["Site Num", "Parameter Code", "POC", "Date Local"]))
    per_param = (df.groupby(["Site Num", "Parameter Code", "Date Local"], as_index=False)
                   .agg(pm25=("Arithmetic Mean", "mean"),
                        n_poc=("POC", "nunique"),
                        site_name=("Local Site Name", "first")))
    per_param["param_rank"] = per_param["Parameter Code"].map({"88101": 0, "88502": 1})
    return (per_param.sort_values("param_rank")
                     .drop_duplicates(["Site Num", "Date Local"])
                     .drop(columns="param_rank"))


def build_eugene_daily(extracts: list[Path]) -> pd.DataFrame:
    lane = pd.concat([pd.read_csv(p, dtype=STR_COLS) for p in extracts], ignore_index=True)
    eugene = lane[(lane["City Name"] == "Eugene") & (~lane["Site Num"].isin(EXCLUDED_SITES))]
    site_day = one_value_per_site_day(eugene)

    # Pick the highest-priority site available each day; unknown Eugene sites go last.
    rank = {s: i for i, s in enumerate(EUGENE_SITE_PRIORITY)}
    site_day["site_rank"] = site_day["Site Num"].map(rank).fillna(len(rank))
    n_sites = site_day.groupby("Date Local")["Site Num"].nunique().rename("n_sites_reporting")
    daily = (site_day.sort_values("site_rank")
                     .drop_duplicates("Date Local")
                     .set_index("Date Local")
                     .join(n_sites))

    daily = daily.rename(columns={"Site Num": "site", "Parameter Code": "param"})
    daily.index = pd.to_datetime(daily.index)
    daily.index.name = "date"
    daily = daily[["pm25", "site", "site_name", "param", "n_sites_reporting"]].sort_index()

    # Reindex to every calendar day so missing days are explicit (NaN), not silently absent.
    full = pd.date_range(daily.index.min(), daily.index.max(), freq="D", name="date")
    return daily.reindex(full)


def print_coverage(daily: pd.DataFrame) -> None:
    by_year = daily.groupby(daily.index.year)
    summary = pd.DataFrame({
        "days_with_data": by_year["pm25"].count(),
        "days_in_range": by_year.size(),
        "days_over_35.4": by_year["pm25"].apply(lambda s: int((s > 35.4).sum())),
        "max": by_year["pm25"].max().round(1),
    })
    site_share = (daily.dropna(subset=["site"])
                       .groupby([daily.dropna(subset=["site"]).index.year, "site"])
                       .size().unstack(fill_value=0))
    print("\nCoverage by year:")
    print(summary.join(site_share.add_prefix("site_")).to_string())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=int, default=2003)
    ap.add_argument("--end", type=int, default=2025)
    ap.add_argument("--local-dir", type=Path, default=None,
                    help="folder with already-downloaded daily_*_YYYY.zip files to use before downloading")
    ap.add_argument("--force", action="store_true", help="re-create extracts that already exist")
    args = ap.parse_args(argv)
    local_dir = args.local_dir.expanduser() if args.local_dir else None

    jobs = [(year, param) for year in range(args.start, args.end + 1) for param in PARAMS]
    extracts = []
    t0 = time.monotonic()
    for i, (year, param) in enumerate(jobs, start=1):
        print(f"[{i}/{len(jobs)}] {param} {year}", flush=True)
        path = extract_lane_county(param, year, local_dir, args.force)
        if path is not None:
            extracts.append(path)
        elapsed = time.monotonic() - t0
        remaining = elapsed / i * (len(jobs) - i)
        print(f"  elapsed {elapsed / 60:.1f} min, ~{remaining / 60:.1f} min remaining", flush=True)

    if not extracts:
        print("No data extracted.", file=sys.stderr)
        return 1

    daily = build_eugene_daily(extracts)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / "eugene_pm25_daily.csv"
    daily.to_csv(out)
    print(f"\nSaved {daily['pm25'].count()} days of Eugene PM2.5 -> {out.relative_to(REPO_ROOT)}")
    print_coverage(daily)
    return 0


if __name__ == "__main__":
    sys.exit(main())
