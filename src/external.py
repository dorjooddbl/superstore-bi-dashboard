"""Second data-collection method: open API (Nager.Date holidays).

Nager.Date terms: free, no key, please be gentle. We therefore
  * request one year at a time, pausing `pause_s` seconds between requests,
  * cache every year in `data/external/holidays.csv` and only download years
    that are missing from the cache,
  * never invent holidays: if the API is unreachable the function returns what
    is cached and reports which years failed.
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

NAGER_URL = "https://date.nager.at/api/v3/PublicHolidays/{year}/US"
HOLIDAY_COLUMNS = ["date", "localName", "name", "global", "types", "year"]
USER_AGENT = "superstore-dashboard-student-project/1.0"


def _read_cache(cache_path: Path) -> pd.DataFrame:
    if cache_path.exists():
        cached = pd.read_csv(cache_path, parse_dates=["date"])
        if not cached.empty:
            return cached
    return pd.DataFrame(columns=HOLIDAY_COLUMNS)


def fetch_holidays(
    years: list[int],
    cache_path: str | Path,
    pause_s: float = 1.0,
    timeout_s: float = 10.0,
) -> tuple[pd.DataFrame, list[int]]:
    """Return US public holidays for `years` and the list of years that failed."""
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached = _read_cache(cache_path)
    have = set(cached["year"].astype(int)) if not cached.empty else set()
    todo = sorted(set(int(y) for y in years) - have)

    frames, failed = [cached], []
    for i, year in enumerate(todo):
        if i > 0:
            time.sleep(pause_s)  # rate-limit courtesy
        try:
            resp = requests.get(NAGER_URL.format(year=year), timeout=timeout_s,
                                headers={"User-Agent": USER_AGENT})
            resp.raise_for_status()
            data = pd.DataFrame(resp.json())
            data["year"] = year
            data["types"] = data["types"].apply(lambda t: ",".join(t) if isinstance(t, list) else t)
            data["date"] = pd.to_datetime(data["date"])
            frames.append(data[HOLIDAY_COLUMNS])
        except (requests.RequestException, ValueError, KeyError):
            failed.append(year)

    result = pd.concat([f for f in frames if not f.empty], ignore_index=True) if any(
        not f.empty for f in frames) else pd.DataFrame(columns=HOLIDAY_COLUMNS)
    if not result.empty:
        result = result.drop_duplicates(["date", "name"]).sort_values("date")
        if todo and len(failed) < len(todo):
            result.to_csv(cache_path, index=False)
    wanted = set(int(y) for y in years)
    result = result[result["year"].astype(int).isin(wanted)] if not result.empty else result
    return result.reset_index(drop=True), failed


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    orders = pd.read_csv(root / "data/processed/superstore_clean.csv", usecols=["Year"])
    hol, failed = fetch_holidays(sorted(orders["Year"].unique()), root / "data/external/holidays.csv")
    print(hol.to_string())
    print("failed years:", failed)
