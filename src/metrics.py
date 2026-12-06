"""Analysis functions (CRISP-DM step 4): KPIs, trends, profitability,
discount-profit relationship, geography, RFM, holiday effect and insights.

Every function accepts an already-filtered DataFrame and returns tables; none of
them invents data. Functions that need an optional column (Profit, Discount,
Quantity) check for it via `has(df, col)` and return None when it is missing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DISCOUNT_BINS = [-0.001, 0.0, 0.1, 0.2, 0.3, 0.5, 1.0]
DISCOUNT_LABELS = ["0%", "1–10%", "11–20%", "21–30%", "31–50%", "51%+"]


def has(df: pd.DataFrame, col: str) -> bool:
    return col in df.columns and df[col].notna().any()


def safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else float("nan")


# --------------------------------------------------------------------------- #
# KPIs
# --------------------------------------------------------------------------- #
def kpis(df: pd.DataFrame) -> dict[str, float | None]:
    sales = df["Sales"].sum()
    orders = df["Order ID"].nunique()
    profit = df["Profit"].sum() if has(df, "Profit") else None
    return {
        "sales": sales,
        "profit": profit,
        "margin": safe_div(profit, sales) if profit is not None else None,
        "orders": orders,
        "aov": safe_div(sales, orders),
        "customers": df["Customer ID"].nunique() if "Customer ID" in df else None,
        "quantity": df["Quantity"].sum() if has(df, "Quantity") else None,
        "avg_discount": df["Discount"].mean() if has(df, "Discount") else None,
    }


def kpi_delta(df_dims: pd.DataFrame, df: pd.DataFrame) -> dict[str, float | None]:
    """Year-over-year change for the latest selected year.

    `df_dims` = data with the same dimension filters (region, segment, ...) but
    without the date filter. The current window (e.g. 2018-01-01..2018-06-30)
    is compared with the identical calendar window one year earlier.
    """
    if df.empty:
        return {}
    last = int(df["Year"].max())
    cur_df = df[df["Year"] == last]
    start, end = cur_df["Order Date"].min(), cur_df["Order Date"].max()
    p_start, p_end = start - pd.DateOffset(years=1), end - pd.DateOffset(years=1)
    prev_df = df_dims[(df_dims["Order Date"] >= p_start) & (df_dims["Order Date"] <= p_end)]
    if prev_df.empty or cur_df.empty:
        return {}
    cur, prev = kpis(cur_df), kpis(prev_df)
    out = {}
    for k in ("sales", "profit", "orders", "aov"):
        if cur.get(k) is not None and prev.get(k):
            out[k] = cur[k] / prev[k] - 1
    out["year"] = last
    return out


# --------------------------------------------------------------------------- #
# Trends
# --------------------------------------------------------------------------- #
def monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    agg = {"Sales": "sum", "Order ID": "nunique"}
    if has(df, "Profit"):
        agg["Profit"] = "sum"
    out = df.groupby("Year-Month").agg(agg).rename(columns={"Order ID": "Orders"}).reset_index()
    return out.sort_values("Year-Month")


def daily_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Daily sales incl. days with no orders (0 = no recorded orders, not imputed)."""
    s = df.groupby(df["Order Date"].dt.normalize())["Sales"].sum()
    if s.empty:
        return pd.DataFrame(columns=["Date", "Sales"])
    full = pd.date_range(s.index.min(), s.index.max(), freq="D")
    return s.reindex(full, fill_value=0).rename_axis("Date").reset_index()


def weekly_sales(df: pd.DataFrame) -> pd.DataFrame:
    d = daily_sales(df)
    if d.empty:
        return pd.DataFrame(columns=["Week", "Sales"])
    return (d.set_index("Date")["Sales"].resample("W-MON", label="left", closed="left")
            .sum().rename_axis("Week").reset_index())


def seasonality_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Year × Month sales matrix for the heatmap."""
    return df.pivot_table(index="Year", columns="Month", values="Sales", aggfunc="sum")


# --------------------------------------------------------------------------- #
# Products
# --------------------------------------------------------------------------- #
def group_perf(df: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    agg = {"Sales": ("Sales", "sum"), "Orders": ("Order ID", "nunique")}
    if has(df, "Profit"):
        agg["Profit"] = ("Profit", "sum")
    if has(df, "Quantity"):
        agg["Quantity"] = ("Quantity", "sum")
    if has(df, "Discount"):
        agg["Avg Discount"] = ("Discount", "mean")
    out = df.groupby(by).agg(**agg).reset_index()
    if "Profit" in out:
        out["Profit Margin"] = np.where(out["Sales"] != 0, out["Profit"] / out["Sales"], np.nan)
    return out.sort_values("Sales", ascending=False)


def top_products(df: pd.DataFrame, n: int = 10, by: str = "Sales", ascending: bool = False) -> pd.DataFrame:
    if by not in df.columns:
        return pd.DataFrame()
    return group_perf(df, ["Product Name", "Category"]).sort_values(by, ascending=ascending).head(n)


# --------------------------------------------------------------------------- #
# Discount vs profit
# --------------------------------------------------------------------------- #
def discount_correlation(df: pd.DataFrame) -> dict[str, float] | None:
    if not (has(df, "Discount") and has(df, "Profit")) or len(df) < 3:
        return None
    sub = df[["Discount", "Profit", "Profit Margin"]].dropna()
    if sub["Discount"].nunique() < 2:
        return None
    return {
        "pearson_profit": sub["Discount"].corr(sub["Profit"]),
        # Spearman ρ = Pearson r of ranks (avoids a scipy dependency)
        "spearman_profit": sub["Discount"].rank().corr(sub["Profit"].rank()),
        "pearson_margin": sub["Discount"].corr(sub["Profit Margin"]),
        "n": len(sub),
    }


def discount_bands(df: pd.DataFrame) -> pd.DataFrame | None:
    if not (has(df, "Discount") and has(df, "Profit")):
        return None
    d = df.assign(**{"Discount Band": pd.cut(df["Discount"], DISCOUNT_BINS, labels=DISCOUNT_LABELS)})
    out = d.groupby("Discount Band", observed=True).agg(
        Lines=("Sales", "size"), Sales=("Sales", "sum"), Profit=("Profit", "sum"),
        Avg_Profit=("Profit", "mean"), Loss_Share=("Profit", lambda s: (s < 0).mean()),
    ).reset_index()
    out["Profit Margin"] = out["Profit"] / out["Sales"].replace(0, np.nan)
    return out


def discount_category_matrix(df: pd.DataFrame) -> pd.DataFrame | None:
    if not (has(df, "Discount") and has(df, "Profit")):
        return None
    d = df.assign(**{"Discount Band": pd.cut(df["Discount"], DISCOUNT_BINS, labels=DISCOUNT_LABELS)})
    g = d.groupby(["Sub-Category", "Discount Band"], observed=True)[["Profit", "Sales"]].sum()
    g["Margin"] = g["Profit"] / g["Sales"].replace(0, np.nan)
    return g["Margin"].unstack("Discount Band")


# --------------------------------------------------------------------------- #
# Geography
# --------------------------------------------------------------------------- #
def state_perf(df: pd.DataFrame) -> pd.DataFrame:
    if "State" not in df.columns:
        return pd.DataFrame()
    keys = ["State", "State Code"] if "State Code" in df.columns else ["State"]
    return group_perf(df, keys)


# --------------------------------------------------------------------------- #
# Customers: RFM
# --------------------------------------------------------------------------- #
RFM_SEGMENTS = [
    ("Champions", "Саяхан, олон удаа, их мөнгөөр худалдан авдаг"),
    ("Loyal", "Тогтмол, давтамж өндөр"),
    ("Potential Loyalist", "Саяхан авсан, давтамж дунд"),
    ("New / Promising", "Саяхан эхэлсэн, цөөн захиалга"),
    ("At Risk", "Өмнө идэвхтэй байсан, удаж байна"),
    ("Hibernating / Lost", "Удаан хугацаанд худалдан аваагүй, бага идэвх"),
]


def _score(s: pd.Series, ascending: bool = True) -> pd.Series:
    """1–5 quintile score using ranks so ties never break qcut."""
    if s.nunique() < 2:
        return pd.Series(3, index=s.index)
    r = s.rank(method="first", ascending=ascending)
    return pd.qcut(r, 5, labels=[1, 2, 3, 4, 5]).astype(int)


def _segment(r: int, f: int) -> str:
    if r >= 4 and f >= 4:
        return "Champions"
    if f >= 4:
        return "Loyal" if r >= 3 else "At Risk"
    if r >= 4 and f >= 2:
        return "Potential Loyalist"
    if r >= 4:
        return "New / Promising"
    if r <= 2 and f >= 3:
        return "At Risk"
    if r == 3:
        return "Potential Loyalist" if f >= 2 else "New / Promising"
    return "Hibernating / Lost"


def rfm_table(df: pd.DataFrame) -> pd.DataFrame:
    """RFM per customer, reference date = day after the last order in the selection."""
    if df.empty or "Customer ID" not in df.columns:
        return pd.DataFrame()
    ref = df["Order Date"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("Customer ID").agg(
        Customer=("Customer Name", "first") if "Customer Name" in df else ("Customer ID", "first"),
        Segment=("Segment", "first") if "Segment" in df else ("Customer ID", "first"),
        Recency=("Order Date", lambda s: (ref - s.max()).days),
        Frequency=("Order ID", "nunique"),
        Monetary=("Sales", "sum"),
    ).reset_index()
    if len(rfm) < 5:
        rfm["R"] = rfm["F"] = rfm["M"] = 3
    else:
        rfm["R"] = _score(rfm["Recency"], ascending=False)  # recent → high score
        rfm["F"] = _score(rfm["Frequency"])
        rfm["M"] = _score(rfm["Monetary"])
    rfm["RFM Score"] = rfm["R"].astype(str) + rfm["F"].astype(str) + rfm["M"].astype(str)
    rfm["RFM Segment"] = [_segment(r, f) for r, f in zip(rfm["R"], rfm["F"])]
    return rfm


def rfm_summary(rfm: pd.DataFrame) -> pd.DataFrame:
    if rfm.empty:
        return pd.DataFrame()
    out = rfm.groupby("RFM Segment").agg(
        Customers=("Customer ID", "size"), Revenue=("Monetary", "sum"),
        Avg_Recency=("Recency", "mean"), Avg_Frequency=("Frequency", "mean"),
    ).reset_index()
    out["Revenue Share"] = out["Revenue"] / out["Revenue"].sum()
    order = {name: i for i, (name, _) in enumerate(RFM_SEGMENTS)}
    return out.sort_values("RFM Segment", key=lambda s: s.map(order))


# --------------------------------------------------------------------------- #
# Holiday effect
# --------------------------------------------------------------------------- #
def holiday_window_effect(df: pd.DataFrame, holidays: pd.DataFrame, half_window: int = 3) -> dict | None:
    """Compare mean daily sales in ±3-day windows (7 days) around federal holidays
    with all other days. Uses nationwide (global) holidays only.

    A permutation test (2 000 shuffles of the window labels) gives a rough
    p-value; daily retail sales are autocorrelated so treat it as indicative.
    """
    if holidays is None or holidays.empty:
        return None
    daily = daily_sales(df)
    if len(daily) < 30:
        return None
    hol = holidays
    if "global" in hol.columns:
        hol = hol[hol["global"].astype(str).str.lower() == "true"]
    hol_dates = pd.to_datetime(hol["date"]).dt.normalize().unique()
    in_window = np.zeros(len(daily), dtype=bool)
    dates = daily["Date"].values
    for h in hol_dates:
        lo, hi = h - np.timedelta64(half_window, "D"), h + np.timedelta64(half_window, "D")
        in_window |= (dates >= lo) & (dates <= hi)
    if in_window.sum() == 0 or (~in_window).sum() == 0:
        return None
    sales = daily["Sales"].to_numpy()
    obs = sales[in_window].mean() - sales[~in_window].mean()
    rng = np.random.default_rng(42)
    perm = np.empty(2000)
    for i in range(perm.size):
        m = rng.permutation(in_window)
        perm[i] = sales[m].mean() - sales[~m].mean()
    p = float((np.abs(perm) >= abs(obs)).mean())

    per_holiday = []
    for _, row in hol.iterrows():
        h = pd.Timestamp(row["date"]).normalize()
        w = daily[(daily["Date"] >= h - pd.Timedelta(days=half_window)) &
                  (daily["Date"] <= h + pd.Timedelta(days=half_window))]
        if len(w):
            per_holiday.append({"Holiday": row["name"], "Date": h, "Window Avg Daily Sales": w["Sales"].mean()})
    per_h = pd.DataFrame(per_holiday)
    base = sales[~in_window].mean()
    if not per_h.empty:
        per_h["vs Normal Day"] = per_h["Window Avg Daily Sales"] / base - 1
    return {
        "holiday_mean": sales[in_window].mean(), "normal_mean": base,
        "lift": safe_div(sales[in_window].mean(), base) - 1,
        "p_value": p, "holiday_days": int(in_window.sum()), "normal_days": int((~in_window).sum()),
        "by_holiday": per_h,
    }


# --------------------------------------------------------------------------- #
# Dynamic insights (Mongolian text)
# --------------------------------------------------------------------------- #
def fmt_money(x: float) -> str:
    if x is None or pd.isna(x):
        return "—"
    sign = "-" if x < 0 else ""
    x = abs(x)
    if x >= 1e6:
        return f"{sign}${x / 1e6:.2f}M"
    if x >= 1e3:
        return f"{sign}${x / 1e3:.1f}K"
    return f"{sign}${x:,.0f}"


def build_insights(df: pd.DataFrame, holiday_effect: dict | None = None) -> list[tuple[str, str]]:
    """3–5 data-driven statements that change with the sidebar filters.

    Each item is (tone, markdown) with tone in {"good", "bad", "info"}.
    """
    out: list[tuple[str, str]] = []
    if df.empty:
        return out
    has_profit = has(df, "Profit")
    cat = group_perf(df, "Category")
    sub = group_perf(df, "Sub-Category")

    if has_profit:
        best = cat.sort_values("Profit", ascending=False).iloc[0]
        out.append(("good", f"**Хамгийн ашигтай ангилал:** {best['Category']} — ашиг {fmt_money(best['Profit'])}, "
                   f"ашгийн хувь {best['Profit Margin']:.1%}."))
        losers = sub[sub["Profit"] < 0].sort_values("Profit")
        if not losers.empty:
            names = ", ".join(f"{r['Sub-Category']} ({fmt_money(r['Profit'])})" for _, r in losers.head(3).iterrows())
            out.append(("bad", f"**Алдагдалтай дэд ангилал ({len(losers)}):** {names}."))
        else:
            out.append(("good", "**Алдагдалтай дэд ангилал алга** — сонгосон хүрээнд бүх дэд ангилал ашигтай."))
    else:
        best = cat.iloc[0]
        out.append(("good", f"**Хамгийн их орлоготой ангилал:** {best['Category']} ({fmt_money(best['Sales'])})."))

    corr = discount_correlation(df)
    bands = discount_bands(df)
    if corr is not None and bands is not None:
        neg = bands[bands["Profit"] < 0]
        tail = f" Хямдрал {neg.iloc[0]['Discount Band']}-аас эхлэн нийт ашиг сөрөг болж байна." if not neg.empty else ""
        out.append(("bad" if tail else "info", f"**Хямдрал ба ашиг:** Pearson r = {corr['pearson_profit']:.2f} "
                   f"(ашгийн хувьтай r = {corr['pearson_margin']:.2f}).{tail}"))

    if "Region" in df.columns and df["Region"].nunique() > 1:
        reg = group_perf(df, "Region")
        key = "Profit Margin" if has_profit else "Sales"
        lo, hi = reg.sort_values(key).iloc[0], reg.sort_values(key).iloc[-1]
        if has_profit:
            out.append(("info", f"**Бүс нутаг:** {hi['Region']} хамгийн өндөр ({hi[key]:.1%}), "
                       f"{lo['Region']} хамгийн бага ({lo[key]:.1%}) ашгийн хувьтай."))
        else:
            out.append(("info", f"**Бүс нутаг:** {hi['Region']} хамгийн их орлоготой ({fmt_money(hi['Sales'])})."))
    elif "State" in df.columns and has_profit:
        st_ = state_perf(df).sort_values("Profit")
        out.append(("bad", f"**Хамгийн их алдагдалтай муж:** {st_.iloc[0]['State']} ({fmt_money(st_.iloc[0]['Profit'])})."))

    if "Segment" in df.columns and df["Segment"].nunique() > 1:
        seg = group_perf(df, "Segment")
        seg["AOV"] = seg["Sales"] / seg["Orders"]
        top = seg.sort_values("AOV", ascending=False).iloc[0]
        out.append(("info", f"**Хэрэглэгчийн сегмент:** {top['Segment']} нэг захиалгад хамгийн их зарцуулдаг "
                   f"(AOV {fmt_money(top['AOV'])})."))

    if holiday_effect is not None and len(out) < 5:
        sig = "статистикийн хувьд ач холбогдолтой" if holiday_effect['p_value'] < 0.05 else "статистикийн ач холбогдолгүй"
        tone = "good" if holiday_effect["p_value"] < 0.05 and holiday_effect["lift"] > 0 else "info"
        out.append((tone, f"**Баярын 7 хоног:** өдрийн дундаж орлого энгийн өдрөөс {holiday_effect['lift']:+.1%} "
                   f"зөрүүтэй ({sig}, p ≈ {holiday_effect['p_value']:.3f})."))
    return out[:5]
