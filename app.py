"""Superstore Sales dashboard — Streamlit entry point.

Run:  streamlit run app.py
"""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from src import charts, metrics
from src.cleaning import profile, run_pipeline
from src.external import fetch_holidays
from src.metrics import fmt_money, has

ROOT = Path(__file__).resolve().parent
RAW_PATH = Path(os.environ.get("SUPERSTORE_CSV", ROOT / "data/raw/superstore.csv"))
PROCESSED_DIR = ROOT / "data/processed"
HOLIDAY_PATH = ROOT / "data/external/holidays.csv"
METHODOLOGY_MD = ROOT / "docs/methodology.md"

st.set_page_config(page_title="Superstore Sales Dashboard", page_icon="📊", layout="wide")

CHART = dict(width="stretch")  # = use_container_width=True (new Streamlit API)

# Mongolian headers for every table the dashboard shows
_MONEY = st.column_config.NumberColumn
COLUMNS = {
    "Sales": _MONEY("Орлого", format="dollar"),
    "Profit": _MONEY("Ашиг", format="dollar"),
    "Profit Margin": _MONEY("Ашгийн хувь", format="percent"),
    "Avg Discount": _MONEY("Дундаж хямдрал", format="percent"),
    "Orders": _MONEY("Захиалга", format="%d"),
    "Quantity": _MONEY("Тоо ширхэг", format="%d"),
    "Product Name": st.column_config.TextColumn("Бүтээгдэхүүн"),
    "Category": st.column_config.TextColumn("Ангилал"),
    "State": st.column_config.TextColumn("Муж"),
    "RFM Segment": st.column_config.TextColumn("RFM сегмент"),
    "Customers": _MONEY("Хэрэглэгч", format="%d"),
    "Revenue": _MONEY("Орлого", format="dollar"),
    "Revenue Share": _MONEY("Орлогын хувь", format="percent"),
    "Avg_Recency": _MONEY("Дундаж recency (хоног)", format="%.0f"),
    "Avg_Frequency": _MONEY("Дундаж давтамж", format="%.1f"),
    "Holiday": st.column_config.TextColumn("Баяр"),
    "Date": st.column_config.DateColumn("Огноо", format="YYYY-MM-DD"),
    "Window Avg Daily Sales": _MONEY("±3 хоногийн өдрийн дундаж орлого", format="dollar"),
    "vs Normal Day": _MONEY("Энгийн өдөртэй харьцуулахад", format="percent"),
}
METRIC_NAMES = {"Sales": "Орлого", "Profit": "Ашиг", "Profit Margin": "Ашгийн хувь"}
FILTER_LABELS = {"Region": "Бүс нутаг", "Segment": "Хэрэглэгчийн сегмент", "Category": "Ангилал"}


def table(df: pd.DataFrame, **kwargs) -> None:
    st.dataframe(df, hide_index=True, column_config=COLUMNS, **CHART, **kwargs)


def choice(label: str, options: list[str], key: str, **kwargs) -> str:
    """Segmented control that never returns None (clicking the active option deselects it)."""
    value = st.segmented_control(label, options, default=options[0], key=key, **kwargs)
    return value or options[0]


# --------------------------------------------------------------------------- #
# Data loading (cached)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Өгөгдөл цэвэрлэж байна…")
def load_data(raw_path: str, mtime: float):
    res = run_pipeline(raw_path, PROCESSED_DIR)
    return res.orders, res.log, res.encoding, res.raw_shape, res.missing_optional, profile(res.orders)


@st.cache_data(show_spinner="Баярын өдрүүдийг Nager.Date API-аас татаж байна…", ttl=24 * 3600)
def load_holidays(years: tuple[int, ...]):
    return fetch_holidays(list(years), HOLIDAY_PATH)


@st.cache_data
def to_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")  # BOM so Excel reads Cyrillic correctly


def mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


# --------------------------------------------------------------------------- #
# Sidebar filters
# --------------------------------------------------------------------------- #
FILTER_KEYS = ("f_dates", "f_quick", "f_Region", "f_Segment", "f_Category")
ALL = "Бүгд"


def reset_filters() -> None:
    for key in FILTER_KEYS:
        st.session_state.pop(key, None)


def apply_quick_range(dmin: date, dmax: date) -> None:
    """Year shortcut → fill the date range with that calendar year (clipped to the data)."""
    pick = st.session_state.get("f_quick")
    if pick is None or pick == ALL:
        st.session_state["f_dates"] = (dmin, dmax)
    else:
        st.session_state["f_dates"] = (max(date(pick, 1, 1), dmin), min(date(pick, 12, 31), dmax))


def clear_quick_range() -> None:
    st.session_state["f_quick"] = None  # a hand-picked range is no longer "a year"


def sidebar_filters(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    sb = st.sidebar
    sb.header("🔎 Шүүлтүүр")
    sb.button("↺ Шүүлтүүрийг цэвэрлэх", on_click=reset_filters, width="stretch")

    dmin, dmax = df["Order Date"].min().date(), df["Order Date"].max().date()
    st.session_state.setdefault("f_dates", (dmin, dmax))
    st.session_state.setdefault("f_quick", ALL)
    years = sorted(int(y) for y in df["Year"].unique())
    sb.segmented_control("Он", [ALL, *years], key="f_quick", on_change=apply_quick_range, args=(dmin, dmax),
                         help="Нэг оныг дарахад огнооны муж тухайн оноор солигдоно.")
    dates = sb.date_input("Захиалгын огнооны муж", min_value=dmin, max_value=dmax, key="f_dates",
                          on_change=clear_quick_range, help="Эхлэх, дуусах хоёр өдрийг дараалан сонгоно.")
    if isinstance(dates, (list, tuple)) and len(dates) == 2:
        start, end = dates
    elif isinstance(dates, (list, tuple)) and len(dates) == 1:  # only the first day picked so far
        start, end = dates[0], dmax
        sb.info(f"Дуусах өдрөө сонгоно уу. Одоогоор {start:%Y-%m-%d}-аас хойшхи бүх өгөгдлийг харуулж байна.")
    else:
        start, end = dmin, dmax

    def pills(col: str):
        if col not in df.columns:
            return None
        options = sorted(df[col].dropna().unique())
        st.session_state.setdefault(f"f_{col}", options)
        return sb.pills(FILTER_LABELS[col], options, selection_mode="multi", key=f"f_{col}")

    regions, segments, categories = pills("Region"), pills("Segment"), pills("Category")

    mask = pd.Series(True, index=df.index)
    for col, sel in (("Region", regions), ("Segment", segments), ("Category", categories)):
        if sel is not None:
            mask &= df[col].isin(sel)
    df_dims = df[mask]
    date_mask = (df_dims["Order Date"].dt.date >= start) & (df_dims["Order Date"].dt.date <= end)
    filtered = df_dims[date_mask]

    sb.caption(f"Сонгогдсон: **{len(filtered):,}** мөр / нийт {len(df):,}")
    sb.download_button("⬇ Шүүсэн өгөгдлийг CSV-ээр татах", to_csv(filtered), file_name="superstore_filtered.csv",
                       mime="text/csv", on_click="ignore", width="stretch", disabled=filtered.empty)
    sb.divider()
    sb.caption("Эх сурвалж: Superstore (Tableau-ийн жишээ, синтетик өгөгдөл) + Nager.Date API.")
    info = {"start": start, "end": end, "dmin": dmin, "dmax": dmax, "Region": regions, "Segment": segments,
            "Category": categories, "all": {c: sorted(df[c].dropna().unique()) for c in FILTER_LABELS if c in df},
            "dims_rows": len(df_dims)}
    return filtered, df_dims, info


def active_filters(info: dict) -> str:
    """One line that says what is filtered, visible even when the sidebar is collapsed (mobile)."""
    parts = []
    if (info["start"], info["end"]) != (info["dmin"], info["dmax"]):
        parts.append(f"📅 {info['start']:%Y-%m-%d} – {info['end']:%Y-%m-%d}")
    for col, label in FILTER_LABELS.items():
        sel = info.get(col)
        if sel is not None and set(sel) != set(info["all"].get(col, [])):
            parts.append(f"{label}: {', '.join(sel) if sel else '—'}")
    if not parts:
        return f"Шүүлтүүр: **бүх өгөгдөл** ({info['dmin']:%Y}–{info['dmax']:%Y}, бүх бүс, сегмент, ангилал)"
    return "Шүүлтүүр: " + " · ".join(f"**{p}**" for p in parts)


def empty_reason(info: dict) -> str:
    """Explain in plain words why the current filter combination returns no rows."""
    emptied = [FILTER_LABELS[c] for c in FILTER_LABELS if info.get(c) is not None and len(info[c]) == 0]
    if emptied:
        return f"**{', '.join(emptied)}** шүүлтүүрт нэг ч утга сонгогдоогүй байна."
    start, end = info["start"], info["end"]
    days = (end - start).days + 1
    span = f"{start:%Y-%m-%d} – {end:%Y-%m-%d}"
    if info["dims_rows"] > 0:
        size = "ганцхан өдөр" if days == 1 else f"{days} хоног"
        return (f"Огнооны муж **{span}** ({size}) байна. Энэ хугацаанд сонгосон бүс, сегмент, ангиллын "
                "хослолоор захиалга гараагүй. Огнооны мужаа уртасгана уу.")
    return "Сонгосон бүс, сегмент, ангиллын хослолоор захиалга байхгүй байна."


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #
def render_kpis(df: pd.DataFrame, df_dims: pd.DataFrame) -> None:
    k = metrics.kpis(df)
    d = metrics.kpi_delta(df_dims, df)
    trend = metrics.monthly_trend(df)
    spark = {"sales": trend["Sales"], "orders": trend["Orders"], "aov": trend["Sales"] / trend["Orders"]}
    if "Profit" in trend:
        spark |= {"profit": trend["Profit"], "margin": trend["Profit"] / trend["Sales"]}
    yoy = (lambda key: f"{d[key]:+.1%} vs {d['year'] - 1}" if key in d else None)

    cards = [("Нийт орлого", fmt_money(k["sales"]), "sales")]
    if k["profit"] is not None:
        cards += [("Нийт ашиг", fmt_money(k["profit"]), "profit"),
                  ("Ашгийн хувь", f"{k['margin']:.1%}" if pd.notna(k["margin"]) else "—", "margin")]
    cards += [("Захиалгын тоо", f"{k['orders']:,}", "orders"),
              ("Дундаж захиалга (AOV)", fmt_money(k["aov"]), "aov")]
    # 5 cards → 3 + 2 rows keep cards readable; Streamlit stacks columns on mobile anyway
    for row in (cards[:3], cards[3:]):
        if not row:
            continue
        for col, (label, value, key) in zip(st.columns(len(row)), row):
            data = spark.get(key)
            col.metric(label, value, None if key == "margin" else yoy(key), border=True,
                       chart_data=data.fillna(0).tolist() if data is not None and len(data) > 1 else None,
                       chart_type="area")
    note = "Жижиг график: сар бүрийн утга."
    if d:
        note += f" Өөрчлөлт: {d['year']} оны сонгосон хугацааг өмнөх оны ижил хугацаатай (ижил шүүлтүүрээр) харьцуулав."
    st.caption(note)


INSIGHT_ICONS = {"good": "✅", "bad": "⚠️", "info": "💡"}


def render_insights(df: pd.DataFrame, holiday_effect: dict | None) -> None:
    st.subheader("Гол дүгнэлтүүд")
    items = metrics.build_insights(df, holiday_effect)
    if not items:
        st.info("Дүгнэлт гаргах өгөгдөл хүрэлцэхгүй байна.")
        return
    for i in range(0, len(items), 2):
        for col, (tone, text) in zip(st.columns(2), items[i:i + 2]):
            with col.container(border=True):
                st.markdown(f"{INSIGHT_ICONS.get(tone, '💡')} {text}")


def tab_overview(df: pd.DataFrame, df_dims: pd.DataFrame, holiday_effect: dict | None) -> None:
    render_kpis(df, df_dims)
    render_insights(df, holiday_effect)
    col1, col2 = st.columns([3, 2])
    with col1:
        st.plotly_chart(charts.monthly_trend_line(metrics.monthly_trend(df)), **CHART)
        st.caption("Орлогын өсөлт ашгийн өсөлттэй хэр уялдаж байгааг харна.")
    with col2:
        st.plotly_chart(charts.seasonality_heatmap(metrics.seasonality_matrix(df)), **CHART)
        st.caption("Өнгө бараан байх тусам орлого их. 9, 11, 12-р сард оргилдог эсэхийг харна.")


def tab_holidays(df: pd.DataFrame, holidays: pd.DataFrame, holiday_failed: list[int],
                 holiday_effect: dict | None) -> None:
    st.plotly_chart(charts.weekly_sales_with_holidays(metrics.weekly_sales(df), holidays), **CHART)
    st.caption("Шар тэмдэг: АНУ-ын албан ёсны баярын өдөр орсон 7 хоног (Nager.Date API).")
    if holiday_failed:
        st.warning(f"Дараах оны баярын өдрийг API-аас татаж чадсангүй: {holiday_failed}. "
                   "Кэшид байгаа өгөгдлийг л харуулав.")
    if not holiday_effect:
        msg = ("Баярын өдрийн өгөгдөл байхгүй тул баярын нөлөөг шинжилсэнгүй." if holidays is None or holidays.empty
               else "Баярын нөлөөг тооцоход сонгосон хугацаа хэт богино байна (30-аас доош өдөр).")
        st.info(msg)
        return

    st.markdown("#### Баярын 7 хоногт борлуулалт өсдөг үү?")
    c1, c2, c3 = st.columns(3)
    c1.metric("Баярын ±3 хоногийн өдрийн дундаж", fmt_money(holiday_effect["holiday_mean"]), border=True)
    c2.metric("Бусад өдрийн дундаж", fmt_money(holiday_effect["normal_mean"]), border=True)
    c3.metric("Зөрүү", f"{holiday_effect['lift']:+.1%}", f"p ≈ {holiday_effect['p_value']:.3f}",
              delta_color="off", border=True)
    st.caption(
        f"Баярын өдрийн өмнөх/дараах 3 хоногийг оролцуулсан 7 хоногийн цонх ({holiday_effect['holiday_days']} өдөр) "
        f"vs бусад {holiday_effect['normal_days']} өдөр. p-утгыг 2,000 удаагийн permutation тестээр тооцов; "
        "өдөр тутмын борлуулалт автокорреляцтай тул чиглүүлэх төдий үзүүлэлт. Зөвхөн улсын хэмжээний (global) баярыг тооцов.")
    bh = holiday_effect["by_holiday"]
    if not bh.empty:
        st.markdown("##### Баяр бүрээр")
        table(bh)


def tab_products(df: pd.DataFrame) -> None:
    cat = metrics.group_perf(df, "Category")
    sub = metrics.group_perf(df, ["Category", "Sub-Category"])
    col1, col2 = st.columns([2, 3])
    with col1:
        st.plotly_chart(charts.category_bar(cat), **CHART)
    with col2:
        opts = ["Profit", "Sales"] if has(df, "Profit") else ["Sales"]
        metric = choice("Дэд ангиллын үзүүлэлт", opts, key="sub_metric", format_func=METRIC_NAMES.get)
        st.plotly_chart(charts.subcategory_bar(sub, metric), **CHART)

    st.markdown("#### Хямдрал ба ашгийн хамаарал")
    if not (has(df, "Discount") and has(df, "Profit")):
        st.info("Энэ өгөгдлийн хувилбарт **Discount** эсвэл **Profit** багана байхгүй тул хямдралын шинжилгээг нуув.")
    else:
        corr = metrics.discount_correlation(df)
        if corr:
            c1, c2, c3 = st.columns(3)
            c1.metric("Pearson r (хямдрал, ашиг)", f"{corr['pearson_profit']:.2f}", border=True)
            c2.metric("Spearman ρ (хямдрал, ашиг)", f"{corr['spearman_profit']:.2f}", border=True)
            c3.metric("Pearson r (хямдрал, ашгийн хувь)", f"{corr['pearson_margin']:.2f}", border=True)
            st.caption(f"n = {corr['n']:,} захиалгын мөр. Корреляц нь шалтгаан-үр дагаврыг батлахгүй.")
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(charts.discount_scatter(df), **CHART)
            st.caption("Хямдрал өсөхөд алдагдалтай мөр олширч байгааг харна.")
        with col2:
            st.plotly_chart(charts.discount_band_bar(metrics.discount_bands(df)), **CHART)
        st.plotly_chart(charts.discount_heatmap(metrics.discount_category_matrix(df)), **CHART)
        st.caption("Улаан = алдагдал, ногоон = ашиг, саарал ≈ 0. Ямар бүтээгдэхүүнд хямдралын босго хамгийн нам вэ?")

    st.markdown("#### Бүтээгдэхүүний жагсаалт")
    by = choice("Эрэмбэлэх", ["Sales", "Profit"] if has(df, "Profit") else ["Sales"], key="top_by",
                format_func={"Profit": "Ашиг (хамгийн бага нь эхэндээ)", "Sales": "Орлого"}.get)
    table(metrics.top_products(df, 10, by, ascending=(by == "Profit")))


def tab_geography(df: pd.DataFrame) -> None:
    states = metrics.state_perf(df)
    if states.empty or "State Code" not in states:
        st.info("Муж (State) багана байхгүй тул газрын зургийг харуулах боломжгүй.")
        return
    opts = ["Sales"] + (["Profit", "Profit Margin"] if has(df, "Profit") else [])
    metric = choice("Газрын зургийн үзүүлэлт", opts, key="map_metric", format_func=METRIC_NAMES.get)
    st.plotly_chart(charts.state_map(states, metric), **CHART)
    st.caption("Орлого: цайвар→бараан цэнхэр. Ашиг: улаан = алдагдал, ногоон = ашиг. Өгөгдөлгүй муж саарал.")
    col1, col2 = st.columns(2)
    if "Region" in df.columns:
        with col1:
            st.plotly_chart(charts.region_bar(metrics.group_perf(df, "Region")), **CHART)
    with col2:
        key = "Profit" if has(df, "Profit") else "Sales"
        st.markdown(f"**Хамгийн {'их алдагдалтай' if key == 'Profit' else 'бага орлоготой'} 10 муж**")
        table(states.sort_values(key).head(10).drop(columns=["State Code"]))


def tab_customers(df: pd.DataFrame) -> None:
    st.markdown("#### RFM сегментчилэл")
    st.caption("R = сүүлийн захиалгаас хойшх хоног, F = захиалгын тоо, M = нийт зарцуулалт. "
               "Сонгосон хугацааны сүүлийн огноог лавлах огноо болгож, оноог 1–5 квинтилээр тооцов.")
    rfm = metrics.rfm_table(df)
    if len(rfm) < 5:
        st.info("RFM-д дор хаяж 5 хэрэглэгч хэрэгтэй. Шүүлтүүрээ өргөсгөнө үү.")
    else:
        summary = metrics.rfm_summary(rfm)
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(charts.rfm_segment_bar(summary), **CHART)
        with col2:
            desc = pd.DataFrame(metrics.RFM_SEGMENTS, columns=["RFM Segment", "Тайлбар"])
            table(summary.merge(desc, on="RFM Segment", how="left"))
        st.plotly_chart(charts.rfm_scatter(rfm), **CHART)
        st.caption("Цэгийн хэмжээ = захиалгын тоо. Баруун доод хэсэг (удаж, бага зарцуулсан) нь эргүүлэн татах "
                   "кампанит ажлын бай.")
    if "Segment" in df.columns:
        st.plotly_chart(charts.segment_bar(metrics.group_perf(df, "Segment")), **CHART)


def tab_methodology(log: list[str], encoding: str, raw_shape: tuple[int, int], prof: pd.DataFrame,
                    missing_optional: list[str], df: pd.DataFrame) -> None:
    st.warning("⚠️ **Superstore нь Tableau-аас гаргасан жишээ (синтетик) өгөгдөл.** Бодит компанийн гүйлгээ биш тул "
               "дүгнэлтийг сургалтын зорилгоор л ашиглана.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Түүхий файл", f"{raw_shape[0]:,} × {raw_shape[1]}", border=True)
    c2.metric("Цэвэр өгөгдөл", f"{df.shape[0]:,} × {df.shape[1]}", border=True)
    c3.metric("Хугацаа", f"{df['Order Date'].min():%Y-%m-%d} → {df['Order Date'].max():%Y-%m-%d}", border=True)
    if missing_optional:
        st.info(f"Энэ хувилбарт байхгүй багана: {', '.join(missing_optional)}. Холбогдох KPI, графикийг нуусан.")
    with st.expander("Цэвэрлэгээний алхмууд (src/cleaning.py)", expanded=True):
        st.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(log, 1)))
        st.caption(f"Encoding: {encoding}. Цэвэр файл: data/processed/superstore_clean.csv")
    with st.expander("Баганын чанарын тайлан (Data understanding)"):
        st.dataframe(prof.astype({"example": str}), **CHART)
    if METHODOLOGY_MD.exists():
        st.markdown(METHODOLOGY_MD.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    st.title("📊 Superstore борлуулалтын шинжилгээ")
    st.caption("Хямдрал, бүтээгдэхүүний ангилал, бүс нутаг, хэрэглэгчийн сегмент нь орлого ба ашигт хэрхэн "
               "нөлөөлж байгааг 2015–2018 оны захиалга болон АНУ-ын баярын өдрийн API-аар шинжилнэ. "
               "Зүүн талын шүүлтүүрээр бүх KPI, график, дүгнэлт шинэчлэгдэнэ.")

    if not RAW_PATH.exists():
        st.error(f"Өгөгдлийн файл олдсонгүй: `{RAW_PATH}`. README-г үзнэ үү.")
        st.stop()
    df, log, encoding, raw_shape, missing_optional, prof = load_data(str(RAW_PATH), mtime(RAW_PATH))
    filtered, df_dims, finfo = sidebar_filters(df)
    st.markdown(active_filters(finfo))

    holidays, failed = load_holidays(tuple(sorted(int(y) for y in df["Year"].unique())))
    holiday_effect = metrics.holiday_window_effect(filtered, holidays) if not filtered.empty else None

    tabs = st.tabs(["Тойм", "Бүтээгдэхүүн", "Газарзүй", "Хэрэглэгч", "Баярын нөлөө", "Арга зүй"])
    empty_msg = ("Сонгосон шүүлтүүрт тохирох өгөгдөл алга. " + empty_reason(finfo) +
                 " Зүүн дээд талын **↺ Шүүлтүүрийг цэвэрлэх** товчоор бүгдийг анхны байдалд нь буцааж болно.")
    data_tabs = [
        lambda: tab_overview(filtered, df_dims, holiday_effect),
        lambda: tab_products(filtered),
        lambda: tab_geography(filtered),
        lambda: tab_customers(filtered),
        lambda: tab_holidays(filtered, holidays, failed, holiday_effect),
    ]
    for tab, render in zip(tabs[:5], data_tabs):
        with tab:
            if filtered.empty:
                st.warning(empty_msg)
            else:
                render()
    with tabs[5]:
        tab_methodology(log, encoding, raw_shape, prof, missing_optional, df)


main()
