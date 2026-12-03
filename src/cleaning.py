"""Data understanding & preparation for the Superstore dataset (CRISP-DM steps 2-3).

Cleaning steps (each step is logged in `CleaningResult.log`):

1. Read the raw CSV, trying utf-8 first and latin-1 second (Kaggle copies are
   often saved as latin-1 / cp1252).
2. Normalise column names (strip spaces, map common aliases such as
   "Sub Category" -> "Sub-Category").
3. Split embedded tables: some copies are an Excel workbook flattened into one
   CSV, so the "People" (Person, Region) and "Returns" (Returned, Order ID)
   sheets are appended below the orders. Order rows are those whose
   "Row ID" is numeric; the other blocks are parsed into separate tables.
4. Trim whitespace in text columns.
5. Convert numeric columns (Sales, Quantity, Discount, Profit) with
   `pd.to_numeric(errors="coerce")`.
6. Parse Order Date / Ship Date to datetime (US m/d/Y first, then fallback).
7. Drop rows without Order Date or Sales (they cannot be analysed).
8. Drop exact duplicate rows (ignoring the technical "Row ID").
9. Keep Postal Code as a 5-digit string (leading zeros restored); missing
   postal codes are left missing - never imputed.
10. Derive: Ship Days, Year, Month, Quarter, Year-Month, Profit Margin
    (only when Profit exists), State Code (USPS code for the map),
    Returned flag (only when a Returns table exists).
11. Flag (but keep) outliers on Sales / Profit with the 1.5*IQR rule.

The raw file is never modified; outputs go to `data/processed/`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ENCODINGS = ("utf-8", "latin-1")
OPTIONAL_NUMERIC = ("Quantity", "Discount", "Profit")
REQUIRED = ("Order ID", "Order Date", "Sales")

COLUMN_ALIASES = {
    "sub category": "Sub-Category",
    "subcategory": "Sub-Category",
    "sub-category": "Sub-Category",
    "order date": "Order Date",
    "ship date": "Ship Date",
    "order id": "Order ID",
    "customer id": "Customer ID",
    "customer name": "Customer Name",
    "product name": "Product Name",
    "product id": "Product ID",
    "postal code": "Postal Code",
    "ship mode": "Ship Mode",
    "row id": "Row ID",
}

US_STATE_CODES = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR",
    "California": "CA", "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE",
    "District of Columbia": "DC", "Florida": "FL", "Georgia": "GA", "Hawaii": "HI",
    "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS",
    "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD",
    "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS",
    "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV",
    "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY",
    "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK",
    "Oregon": "OR", "Pennsylvania": "PA", "Rhode Island": "RI", "South Carolina": "SC",
    "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX", "Utah": "UT",
    "Vermont": "VT", "Virginia": "VA", "Washington": "WA", "West Virginia": "WV",
    "Wisconsin": "WI", "Wyoming": "WY",
}


@dataclass
class CleaningResult:
    orders: pd.DataFrame
    extra_tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    log: list[str] = field(default_factory=list)
    encoding: str = ""
    raw_shape: tuple[int, int] = (0, 0)
    missing_optional: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# 1. Reading
# --------------------------------------------------------------------------- #
def read_raw_csv(path: str | Path) -> tuple[pd.DataFrame, str]:
    """Read the CSV as text columns, trying utf-8 then latin-1."""
    last_error: Exception | None = None
    for enc in ENCODINGS:
        try:
            df = pd.read_csv(path, encoding=enc, dtype=str, keep_default_na=True)
            return df, enc
        except UnicodeDecodeError as exc:
            last_error = exc
    raise ValueError(f"Could not decode {path} with {ENCODINGS}: {last_error}")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {}
    for col in df.columns:
        key = str(col).strip().lower().replace("_", " ")
        rename[col] = COLUMN_ALIASES.get(key, str(col).strip())
    return df.rename(columns=rename)


# --------------------------------------------------------------------------- #
# 2. Embedded tables (Excel sheets flattened into one CSV)
# --------------------------------------------------------------------------- #
def split_embedded_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Separate order rows from extra sheets appended below them.

    Order rows have a numeric "Row ID". Remaining rows form blocks whose first
    row is a header (e.g. "Person,Region" or "Returned,Order ID").
    """
    if "Row ID" not in df.columns:
        return df, {}
    is_order = pd.to_numeric(df["Row ID"], errors="coerce").notna()
    orders = df[is_order].copy()
    rest = df[~is_order]
    extras: dict[str, pd.DataFrame] = {}
    if rest.empty:
        return orders, extras

    used_cols = rest.dropna(axis=1, how="all").columns.tolist()
    block = rest[used_cols].reset_index(drop=True)
    header_idx = [
        i for i, row in block.iterrows()
        if row.iloc[0] in {"Person", "Returned"} or (i == 0)
    ]
    header_idx.append(len(block))
    for start, end in zip(header_idx[:-1], header_idx[1:]):
        header = [str(h) for h in block.iloc[start].tolist()]
        table = block.iloc[start + 1:end].copy()
        table.columns = header
        name = "returns" if "Returned" in header else ("people" if "Person" in header else f"table_{start}")
        extras[name] = table.reset_index(drop=True)
    return orders, extras


# --------------------------------------------------------------------------- #
# 3. Type conversion & derived columns
# --------------------------------------------------------------------------- #
def parse_dates(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, format="%m/%d/%Y", errors="coerce")
    if parsed.isna().mean() > 0.5:  # other export format (e.g. ISO or d-m-Y)
        parsed = pd.to_datetime(series, errors="coerce")
    return parsed


def iqr_outlier_flag(s: pd.Series, k: float = 1.5) -> pd.Series:
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return (s < q1 - k * iqr) | (s > q3 + k * iqr)


def add_derived_columns(df: pd.DataFrame, log: list[str]) -> pd.DataFrame:
    df = df.copy()
    if "Ship Date" in df.columns:
        df["Ship Days"] = (df["Ship Date"] - df["Order Date"]).dt.days
        log.append("Ship Days = Ship Date − Order Date (хоногоор) тооцов.")
    df["Year"] = df["Order Date"].dt.year
    df["Month"] = df["Order Date"].dt.month
    df["Quarter"] = df["Order Date"].dt.quarter
    df["Year-Month"] = df["Order Date"].dt.to_period("M").dt.to_timestamp()
    log.append("Year, Month, Quarter, Year-Month баганыг Order Date-аас гаргав.")
    if "Profit" in df.columns:
        df["Profit Margin"] = np.where(df["Sales"] != 0, df["Profit"] / df["Sales"], np.nan)
        log.append("Profit Margin = Profit / Sales (мөр бүрээр) тооцов.")
    if "State" in df.columns:
        df["State Code"] = df["State"].map(US_STATE_CODES)
        unmapped = df.loc[df["State Code"].isna() & df["State"].notna(), "State"].unique()
        log.append(f"State Code (USPS) газрын зурагт зориулж нэмэв; таараагүй муж: {list(unmapped) or 'байхгүй'}.")
    df["Sales Outlier"] = iqr_outlier_flag(df["Sales"])
    if "Profit" in df.columns:
        df["Profit Outlier"] = iqr_outlier_flag(df["Profit"])
    log.append("Sales/Profit-ийн хэт ялгаатай утгыг 1.5×IQR дүрмээр тэмдэглэв (устгаагүй — бодит томоохон захиалга байж болно).")
    return df


def clean_orders(raw: pd.DataFrame, extras: dict[str, pd.DataFrame], log: list[str]) -> pd.DataFrame:
    df = raw.copy()
    obj_cols = df.select_dtypes(include=["object", "string"]).columns
    df[obj_cols] = df[obj_cols].apply(lambda s: s.str.strip())
    log.append("Текст баганын эхлэл/төгсгөлийн хоосон зайг арилгав.")

    for col in ("Sales", *OPTIONAL_NUMERIC):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    log.append("Sales, Quantity, Discount, Profit-ийг тоон төрөлд хөрвүүлэв.")

    for col in ("Order Date", "Ship Date"):
        if col in df.columns:
            df[col] = parse_dates(df[col])
    log.append("Order Date, Ship Date-ийг datetime болгов (m/d/Y формат).")

    before = len(df)
    df = df.dropna(subset=[c for c in ("Order Date", "Sales") if c in df.columns])
    log.append(f"Order Date эсвэл Sales дутуу {before - len(df)} мөрийг хасав.")

    before = len(df)
    subset = [c for c in df.columns if c != "Row ID"]
    df = df.drop_duplicates(subset=subset)
    log.append(f"Row ID-ээс бусад бүх багана ижил {before - len(df)} давхардсан мөрийг хасав.")

    if "Row ID" in df.columns:
        df["Row ID"] = pd.to_numeric(df["Row ID"], errors="coerce").astype("Int64")
    if "Postal Code" in df.columns:
        pc = pd.to_numeric(df["Postal Code"], errors="coerce").astype("Int64")
        df["Postal Code"] = pc.astype("string").str.zfill(5)
        log.append(f"Postal Code-ийг 5 оронтой текст болгов; дутуу {int(pc.isna().sum())} утгыг нөхөөгүй (зохиохгүй).")

    df = add_derived_columns(df, log)

    returns = extras.get("returns")
    if returns is not None and "Order ID" in returns.columns:
        returned_ids = set(returns.loc[returns["Returned"].str.strip().str.lower() == "yes", "Order ID"].str.strip())
        df["Returned"] = df["Order ID"].isin(returned_ids)
        log.append(f"Returns хүснэгтээс 'Returned' тэмдэглэгээ нэмэв ({len(returned_ids)} захиалга буцаагдсан).")
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 4. Data understanding report
# --------------------------------------------------------------------------- #
def profile(df: pd.DataFrame) -> pd.DataFrame:
    """Column-level quality report: dtype, missing, unique, example."""
    return pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "missing_%": (df.isna().mean() * 100).round(2),
        "unique": df.nunique(),
        "example": df.apply(lambda s: s.dropna().iloc[0] if s.notna().any() else None),
    })


def run_pipeline(raw_path: str | Path, processed_dir: str | Path | None = None) -> CleaningResult:
    """Full cleaning pipeline. Writes processed files when `processed_dir` is given."""
    log: list[str] = []
    raw, enc = read_raw_csv(raw_path)
    log.append(f"Файлыг '{enc}' encoding-оор уншив: {raw.shape[0]} мөр × {raw.shape[1]} багана.")
    raw = normalize_columns(raw)

    orders_raw, extras = split_embedded_tables(raw)
    if extras:
        log.append(
            f"CSV-д залгагдсан нэмэлт хүснэгт илрэв: {', '.join(f'{k} ({len(v)} мөр)' for k, v in extras.items())}. "
            f"Захиалгын {len(orders_raw)} мөрийг тусад нь салгав."
        )
    missing_required = [c for c in REQUIRED if c not in orders_raw.columns]
    if missing_required:
        raise ValueError(f"Заавал байх багана алга: {missing_required}")

    missing_optional = [c for c in OPTIONAL_NUMERIC if c not in orders_raw.columns]
    if missing_optional:
        log.append(f"Энэ хувилбарт байхгүй багана: {missing_optional} — холбогдох KPI/графикийг нууна.")

    orders = clean_orders(orders_raw, extras, log)
    log.append(f"Эцсийн цэвэр өгөгдөл: {orders.shape[0]} мөр × {orders.shape[1]} багана.")

    if processed_dir is not None:
        out = Path(processed_dir)
        out.mkdir(parents=True, exist_ok=True)
        orders.to_csv(out / "superstore_clean.csv", index=False)
        for name, table in extras.items():
            table.to_csv(out / f"{name}.csv", index=False)
        (out / "cleaning_log.md").write_text(
            "# Cleaning log\n\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(log, 1)) + "\n",
            encoding="utf-8",
        )
    return CleaningResult(orders, extras, log, enc, raw.shape, missing_optional)


if __name__ == "__main__":
    import sys

    root = Path(__file__).resolve().parents[1]
    raw_file = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "data/raw/superstore.csv"
    res = run_pipeline(raw_file, root / "data/processed")
    print("\n".join(res.log))
    print(profile(res.orders).to_string())
