"""Superstore Sales dashboard — Streamlit entry point.

Run:  streamlit run app.py
"""
from __future__ import annotations

import os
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


def mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


# --------------------------------------------------------------------------- #
# Sidebar filters
# --------------------------------------------------------------------------- #
FILTER_KEYS = ("f_dates", "f_years", "f_Region", "f_Segment", "f_Category")


def reset_filters() -> None:
    for key in FILTER_KEYS:
        st.session_state.pop(key, None)


def sidebar_filters(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    st.sidebar.header("🔎 Шүүлтүүр")
    st.sidebar.button("↺ Шүүлтүүрийг цэвэрлэх", on_click=reset_filters, width="stretch")
    dmin, dmax = df["Order Date"].min().date(), df["Order Date"].max().date()
    dates = st.sidebar.date_input("Захиалгын огнооны муж", value=(dmin, dmax), min_value=dmin, max_value=dmax,
                                  key="f_dates", help="Эхлэх, дуусах хоёр өдрийг дараалан сонгоно.")
    if isinstance(dates, (list, tuple)) and len(dates) == 2:
        start, end = dates
    elif isinstance(dates, (list, tuple)) and len(dates) == 1:  # only the first day picked so far
        start, end = dates[0], dmax
        st.sidebar.info(f"Дуусах өдрөө сонгоно уу. Одоогоор {start:%Y-%m-%d}-аас хойшхи бүх өгөгдлийг харуулж байна.")
    else:
        start, end = dmin, dmax

    def multiselect(label: str, col: str):
        if col not in df.columns:
            return None
        options = sorted(df[col].dropna().unique())
        return st.sidebar.multiselect(label, options, default=options, key=f"f_{col}")

    year_options = sorted(df["Year"].unique())
    years = st.sidebar.multiselect("Он", year_options, default=year_options, key="f_years")
    regions = multiselect("Бүс нутаг", "Region")
    segments = multiselect("Хэрэглэгчийн сегмент", "Segment")
    categories = multiselect("Ангилал", "Category")

    mask = pd.Series(True, index=df.index)
    for col, sel in (("Region", regions), ("Segment", segments), ("Category", categories)):
        if sel is not None:
            mask &= df[col].isin(sel)
    df_dims = df[mask]
    date_mask = (df_dims["Order Date"].dt.date >= start) & (df_dims["Order Date"].dt.date <= end) & \
        df_dims["Year"].isin(years)
    filtered = df_dims[date_mask]

    st.sidebar.caption(f"Сонгогдсон: **{len(filtered):,}** мөр / нийт {len(df):,}")
    st.sidebar.divider()
    st.sidebar.caption("Эх сурвалж: Superstore (Tableau-ийн жишээ, синтетик өгөгдөл) + Nager.Date API.")
    info = {"start": start, "end": end, "years": years, "Region": regions, "Segment": segments,
            "Category": categories, "dims_rows": len(df_dims)}
    return filtered, df_dims, info


def empty_reason(df: pd.DataFrame, info: dict) -> str:
    """Explain in plain words why the current filter combination returns no rows."""
    labels = {"Region": "Бүс нутаг", "Segment": "Хэрэглэгчийн сегмент", "Category": "Ангилал"}
    emptied = [labels[c] for c in labels if info.get(c) is not None and len(info[c]) == 0]
    if emptied:
        return f"**{', '.join(emptied)}** шүүлтүүрт нэг ч утга сонгогдоогүй байна."
    if not info["years"]:
        return "**Он** шүүлтүүрт нэг ч он сонгогдоогүй байна."
    start, end = info["start"], info["end"]
    days = (end - start).days + 1
    span = f"{start:%Y-%m-%d} – {end:%Y-%m-%d}"
    outside = [y for y in info["years"] if not (start.year <= y <= end.year)]
    if len(outside) == len(info["years"]):
        return f"Огнооны муж ({span}) сонгосон онтой ({', '.join(map(str, info['years']))}) давхцахгүй байна."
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
    yoy = (lambda key: f"{d[key]:+.1%} ({d['year']} vs {d['year'] - 1})" if key in d else None)
    cards = [("Нийт орлого", fmt_money(k["sales"]), yoy("sales"))]
    if k["profit"] is not None:
        cards += [("Нийт ашиг", fmt_money(k["profit"]), yoy("profit")),
                  ("Ашгийн хувь", f"{k['margin']:.1%}" if pd.notna(k["margin"]) else "—", None)]
    cards += [("Захиалгын тоо", f"{k['orders']:,}", yoy("orders")),
              ("Дундаж захиалга (AOV)", fmt_money(k["aov"]), yoy("aov"))]
    # 5 cards → 3 + 2 rows keep cards readable on narrow / mobile screens
    for row in (cards[:3], cards[3:]):
        if not row:
            continue
        cols = st.columns(len(row))
        for col, (label, value, delta) in zip(cols, row):
            col.metric(label, value, delta, border=True)
    if d:
        st.caption(f"Өөрчлөлт: {d['year']} оны сонгосон хугацааг өмнөх оны ижил хугацаатай (ижил шүүлтүүрээр) харьцуулав.")


def render_insights(df: pd.DataFrame, holiday_effect: dict | None) -> None:
    st.subheader("💡 Insight — сонгосон шүүлтүүрт үндэслэсэн дүгнэлт")
    items = metrics.build_insights(df, holiday_effect)
    if not items:
        st.info("Дүгнэлт гаргах өгөгдөл хүрэлцэхгүй байна.")
    for it in items:
        st.markdown(f"- {it}")


def tab_overview(df: pd.DataFrame, df_dims: pd.DataFrame, holidays: pd.DataFrame, holiday_failed: list[int],
                 holiday_effect: dict | None) -> None:
    render_kpis(df, df_dims)
    render_insights(df, holiday_effect)

    st.plotly_chart(charts.monthly_trend_line(metrics.monthly_trend(df)), **CHART)
    st.caption("Сар бүрийн нийт орлого ба ашиг. Орлогын өсөлт ашгийн өсөлттэй хэр уялдаж байгааг харна.")

    st.plotly_chart(charts.weekly_sales_with_holidays(metrics.weekly_sales(df), holidays), **CHART)
    st.caption("Улаан тэмдэг: АНУ-ын албан ёсны баярын өдөр орсон 7 хоног (Nager.Date API).")
    if holiday_failed:
        st.warning(f"Дараах оны баярын өдрийг API-аас татаж чадсангүй: {holiday_failed}. "
                   "Кэшид байгаа өгөгдлийг л харуулав.")

    if holiday_effect:
        st.markdown("##### Баярын 7 хоногт борлуулалт өсдөг үү?")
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
            with st.expander("Баяр бүрээр харах"):
                st.dataframe(bh.style.format({"Window Avg Daily Sales": "${:,.0f}", "vs Normal Day": "{:+.1%}",
                                              "Date": lambda x: x.strftime("%Y-%m-%d")}),
                             hide_index=True, **CHART)
    elif holidays is None or holidays.empty:
        st.info("Баярын өдрийн өгөгдөл байхгүй тул баярын нөлөөг шинжилсэнгүй.")

    if df["Year"].nunique() >= 1:
        st.plotly_chart(charts.seasonality_heatmap(metrics.seasonality_matrix(df)), **CHART)
        st.caption("Он × сарын heatmap: өнгө бараан байх тусам орлого их. Жил бүрийн 9, 11, 12-р сард оргилдог эсэхийг харна.")


def tab_products(df: pd.DataFrame) -> None:
    cat = metrics.group_perf(df, "Category")
    sub = metrics.group_perf(df, ["Category", "Sub-Category"])
    st.plotly_chart(charts.category_bar(cat), **CHART)
    st.caption("Ангилал бүрийн нийт орлого (цэнхэр) ба ашиг (ногоон).")

    metric_options = ["Profit", "Sales"] if has(df, "Profit") else ["Sales"]
    metric = st.radio("Дэд ангилалын үзүүлэлт", metric_options, horizontal=True,
                      format_func={"Profit": "Ашиг", "Sales": "Орлого"}.get)
    st.plotly_chart(charts.subcategory_bar(sub, metric), **CHART)
    st.caption("Дэд ангилалыг сонгосон үзүүлэлтээр эрэмбэлэв. Улаан баганууд алдагдалтайг илтгэнэ.")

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
            st.caption("Цэг бүр нэг захиалгын мөр. Хямдрал өсөхөд алдагдалтай мөр олширч байгааг харна.")
        with col2:
            st.plotly_chart(charts.discount_band_bar(metrics.discount_bands(df)), **CHART)
            st.caption("Хямдралын түвшин бүрийн нийт ашгийн хувь.")
        st.plotly_chart(charts.discount_heatmap(metrics.discount_category_matrix(df)), **CHART)
        st.caption("Улаан = алдагдал, цэнхэр = ашиг, саарал ≈ 0. Ямар бүтээгдэхүүнд хямдралын босго хамгийн нам вэ?")

    st.markdown("#### Бүтээгдэхүүний жагсаалт")
    by = st.radio("Эрэмбэлэх", ["Sales", "Profit"] if has(df, "Profit") else ["Sales"], horizontal=True,
                  format_func={"Profit": "Ашиг (хамгийн бага нь эхэндээ)", "Sales": "Орлого"}.get, key="top_by")
    top = metrics.top_products(df, 10, by, ascending=(by == "Profit"))
    st.dataframe(top, hide_index=True, **CHART,
                 column_config={"Sales": st.column_config.NumberColumn(format="dollar"),
                                "Profit": st.column_config.NumberColumn(format="dollar"),
                                "Profit Margin": st.column_config.NumberColumn(format="percent"),
                                "Avg Discount": st.column_config.NumberColumn(format="percent")})


def tab_geography(df: pd.DataFrame) -> None:
    states = metrics.state_perf(df)
    if states.empty or "State Code" not in states:
        st.info("Муж (State) багана байхгүй тул газрын зургийг харуулах боломжгүй.")
        return
    opts = ["Sales"] + (["Profit", "Profit Margin"] if has(df, "Profit") else [])
    metric = st.radio("Газрын зургийн үзүүлэлт", opts, horizontal=True,
                      format_func={"Sales": "Орлого", "Profit": "Ашиг", "Profit Margin": "Ашгийн хувь"}.get)
    st.plotly_chart(charts.state_map(states, metric), **CHART)
    st.caption("Орлого: цайвар→бараан цэнхэр. Ашиг: улаан = алдагдал, цэнхэр = ашиг. Өгөгдөлгүй муж цагаан.")
    col1, col2 = st.columns(2)
    if "Region" in df.columns:
        with col1:
            st.plotly_chart(charts.region_bar(metrics.group_perf(df, "Region")), **CHART)
            st.caption("Бүс нутгийн ашгийн хувь (эсвэл орлого).")
    with col2:
        key = "Profit" if has(df, "Profit") else "Sales"
        st.markdown(f"**Хамгийн {'их алдагдалтай' if key == 'Profit' else 'бага орлоготой'} 10 муж**")
        st.dataframe(states.sort_values(key).head(10).drop(columns=["State Code"]), hide_index=True, **CHART,
                     column_config={"Sales": st.column_config.NumberColumn(format="dollar"),
                                    "Profit": st.column_config.NumberColumn(format="dollar"),
                                    "Profit Margin": st.column_config.NumberColumn(format="percent"),
                                    "Avg Discount": st.column_config.NumberColumn(format="percent")})


def tab_customers(df: pd.DataFrame) -> None:
    if "Segment" in df.columns:
        st.plotly_chart(charts.segment_bar(metrics.group_perf(df, "Segment")), **CHART)
        st.caption("Сегмент бүрийн нэг захиалгад ногдох дундаж орлого.")
    st.markdown("#### RFM сегментчилэл")
    st.caption("R = сүүлийн захиалгаас хойшх хоног, F = захиалгын тоо, M = нийт зарцуулалт. "
               "Сонгосон хугацааны сүүлийн огноог лавлах огноо болгож, оноог 1–5 квинтилээр тооцов.")
    rfm = metrics.rfm_table(df)
    if len(rfm) < 5:
        st.info("RFM-д дор хаяж 5 хэрэглэгч хэрэгтэй. Шүүлтүүрээ өргөсгөнө үү.")
        return
    summary = metrics.rfm_summary(rfm)
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(charts.rfm_segment_bar(summary), **CHART)
    with col2:
        desc = pd.DataFrame(metrics.RFM_SEGMENTS, columns=["RFM Segment", "Тайлбар"])
        st.dataframe(summary.merge(desc, on="RFM Segment", how="left"), hide_index=True, **CHART,
                     column_config={"Revenue": st.column_config.NumberColumn(format="dollar"),
                                    "Revenue Share": st.column_config.NumberColumn(format="percent"),
                                    "Avg_Recency": st.column_config.NumberColumn("Avg Recency (хоног)", format="%.0f"),
                                    "Avg_Frequency": st.column_config.NumberColumn("Avg Frequency", format="%.1f")})
    st.plotly_chart(charts.rfm_scatter(rfm), **CHART)
    st.caption("Цэгийн хэмжээ = захиалгын тоо. Баруун доод хэсэг (удаж, бага зарцуулсан) нь эргүүлэн татах кампанит ажлын бай.")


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
    st.title("📊 Superstore Sales: хямдрал, ангилал, бүс нутаг ба сегментийн нөлөө")
    st.markdown(
        "Энэхүү dashboard нь **хямдрал, бүтээгдэхүүний ангилал, бүс нутаг, хэрэглэгчийн сегмент** нь орлого ба ашигт "
        "хэрхэн нөлөөлж байгааг Superstore-ийн 2015–2018 оны захиалгын өгөгдөл болон АНУ-ын баярын өдрийн API-аар "
        "шинжилнэ. Зүүн талын шүүлтүүрээр бүх KPI, график, дүгнэлт шинэчлэгдэнэ.")

    if not RAW_PATH.exists():
        st.error(f"Өгөгдлийн файл олдсонгүй: `{RAW_PATH}`. README-г үзнэ үү.")
        st.stop()
    df, log, encoding, raw_shape, missing_optional, prof = load_data(str(RAW_PATH), mtime(RAW_PATH))
    filtered, df_dims, finfo = sidebar_filters(df)

    holidays, failed = load_holidays(tuple(sorted(int(y) for y in df["Year"].unique())))
    holiday_effect = metrics.holiday_window_effect(filtered, holidays) if not filtered.empty else None

    tabs = st.tabs(["Overview", "Products", "Geography", "Customers", "Methodology"])
    empty_msg = ("Сонгосон шүүлтүүрт тохирох өгөгдөл алга. " + empty_reason(df, finfo) +
                 " Зүүн дээд талын **↺ Шүүлтүүрийг цэвэрлэх** товчоор бүгдийг анхны байдалд нь буцааж болно.")
    data_tabs = [
        lambda: tab_overview(filtered, df_dims, holidays, failed, holiday_effect),
        lambda: tab_products(filtered),
        lambda: tab_geography(filtered),
        lambda: tab_customers(filtered),
    ]
    for tab, render in zip(tabs[:4], data_tabs):
        with tab:
            if filtered.empty:
                st.warning(empty_msg)
            else:
                render()
    with tabs[4]:
        tab_methodology(log, encoding, raw_shape, prof, missing_optional, df)


main()