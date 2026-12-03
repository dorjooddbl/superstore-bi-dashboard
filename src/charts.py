"""Plotly figure builders. One light palette, shared layout, clear titles/axes.

Color roles (validated reference palette):
  * categorical (identity, fixed order): CATEGORY_COLORS / REGION_COLORS
  * sequential (magnitude, e.g. Sales map): one blue hue, light → dark
  * diverging (profit sign): red ← gray → blue, gray at zero
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CATEGORY_COLORS = {"Furniture": SERIES[0], "Office Supplies": SERIES[1], "Technology": SERIES[2]}
REGION_COLORS = {"Central": SERIES[0], "East": SERIES[1], "South": SERIES[2], "West": SERIES[3]}
SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING = [[0.0, "#b3262a"], [0.25, "#ec4647"], [0.5, "#efefef"], [0.75, "#338ced"], [1.0, "#1757ac"]]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
HOLIDAY_COLOR = "#ec4647"

MONTHS = ["1-р", "2-р", "3-р", "4-р", "5-р", "6-р", "7-р", "8-р", "9-р", "10-р", "11-р", "12-р"]


def style(fig: go.Figure, title: str, x: str | None = None, y: str | None = None,
          height: int = 380, money_y: bool = False) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=INK), x=0, xanchor="left"),
        height=height, margin=dict(l=10, r=10, t=56, b=10),
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", color=INK_2, size=12),
        # legend below the plot so it never collides with a wrapped title on mobile
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0, title=None),
        hoverlabel=dict(bgcolor="#ffffff", font_color=INK, bordercolor=AXIS),
    )
    fig.update_xaxes(title_text=x, gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS)
    fig.update_yaxes(title_text=y, gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS)
    if money_y:
        fig.update_yaxes(tickprefix="$", tickformat="~s")
    return fig


def _diverging_range(s: pd.Series) -> tuple[float, float]:
    m = float(s.abs().max()) if len(s) else 1.0
    return -m or -1.0, m or 1.0


# --------------------------------------------------------------------------- #
# Overview
# --------------------------------------------------------------------------- #
def monthly_trend_line(trend: pd.DataFrame) -> go.Figure:
    long = trend.melt(id_vars="Year-Month", value_vars=[c for c in ("Sales", "Profit") if c in trend],
                      var_name="Metric", value_name="Value")
    long["Metric"] = long["Metric"].map({"Sales": "Орлого", "Profit": "Ашиг"})
    fig = px.line(long, x="Year-Month", y="Value", color="Metric", markers=True,
                  color_discrete_map={"Орлого": SERIES[0], "Ашиг": SERIES[2]})
    fig.update_traces(line_width=2, marker_size=6,
                      hovertemplate="%{x|%Y-%m}<br>%{fullData.name}: $%{y:,.0f}<extra></extra>")
    fig.update_layout(hovermode="x unified")
    return style(fig, "Сарын орлого ба ашгийн чиг хандлага", "Сар", "Дүн (USD)", money_y=True)


def weekly_sales_with_holidays(weekly: pd.DataFrame, holidays: pd.DataFrame | None) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=weekly["Week"], y=weekly["Sales"], mode="lines", name="7 хоногийн орлого",
                             line=dict(color=SERIES[0], width=2),
                             hovertemplate="%{x|%Y-%m-%d} эхэлсэн 7 хоног<br>$%{y:,.0f}<extra></extra>"))
    if holidays is not None and not holidays.empty and not weekly.empty:
        h = holidays.copy()
        h["date"] = pd.to_datetime(h["date"])
        h = h[(h["date"] >= weekly["Week"].min()) & (h["date"] <= weekly["Week"].max() + pd.Timedelta(days=6))]
        if not h.empty:
            wk = h["date"] - pd.to_timedelta(h["date"].dt.weekday, unit="D")
            y = weekly.set_index("Week")["Sales"].reindex(wk).to_numpy()
            fig.add_trace(go.Scatter(
                x=wk, y=y, mode="markers", name="Баярын өдөр орсон 7 хоног",
                marker=dict(color=HOLIDAY_COLOR, size=10, symbol="diamond", line=dict(color="#fff", width=2)),
                text=h["name"] + " (" + h["date"].dt.strftime("%Y-%m-%d") + ")",
                hovertemplate="%{text}<br>7 хоногийн орлого: $%{y:,.0f}<extra></extra>"))
    fig.update_layout(hovermode="closest")
    return style(fig, "7 хоногийн орлого ба баярын өдрүүд", "7 хоног", "Орлого (USD)",
                 money_y=True)


def seasonality_heatmap(matrix: pd.DataFrame) -> go.Figure:
    m = matrix.reindex(columns=range(1, 13))
    fig = go.Figure(go.Heatmap(
        z=m.values, x=MONTHS, y=[str(y) for y in m.index], colorscale=SEQUENTIAL, xgap=2, ygap=2,
        colorbar=dict(title="Орлого", tickprefix="$", tickformat="~s"),
        hovertemplate="%{y} он, %{x} сар<br>Орлого: $%{z:,.0f}<extra></extra>"))
    return style(fig, "Улирлын хэв шинж: он × сарын орлого", "Сар", "Он", height=300)


# --------------------------------------------------------------------------- #
# Products
# --------------------------------------------------------------------------- #
def subcategory_bar(sub: pd.DataFrame, metric: str) -> go.Figure:
    d = sub.sort_values(metric)
    label = {"Sales": "Орлого (USD)", "Profit": "Ашиг (USD)"}[metric]
    if metric == "Profit":
        colors = [SERIES[0] if v >= 0 else SERIES[7] for v in d[metric]]
        fig = go.Figure(go.Bar(x=d[metric], y=d["Sub-Category"], orientation="h", marker_color=colors,
                               customdata=d[["Category"]],
                               hovertemplate="%{y} (%{customdata[0]})<br>Ашиг: $%{x:,.0f}<extra></extra>"))
        title = "Дэд ангилал бүрийн ашиг (улаан = алдагдал)"
    else:
        fig = px.bar(d, x=metric, y="Sub-Category", color="Category", orientation="h",
                     color_discrete_map=CATEGORY_COLORS)
        fig.update_traces(hovertemplate="%{y}<br>Орлого: $%{x:,.0f}<extra></extra>")
        title = "Дэд ангилал бүрийн орлого"
    fig.update_traces(marker_line_width=0)
    fig.update_layout(bargap=0.25)
    fig = style(fig, title, label, None, height=max(380, 26 * len(d) + 90))
    fig.update_xaxes(tickprefix="$", tickformat="~s")
    return fig


def category_bar(cat: pd.DataFrame) -> go.Figure:
    metrics = [c for c in ("Sales", "Profit") if c in cat]
    long = cat.melt(id_vars="Category", value_vars=metrics, var_name="Metric", value_name="Value")
    long["Metric"] = long["Metric"].map({"Sales": "Орлого", "Profit": "Ашиг"})
    fig = px.bar(long, x="Category", y="Value", color="Metric", barmode="group",
                 color_discrete_map={"Орлого": SERIES[0], "Ашиг": SERIES[2]})
    fig.update_traces(hovertemplate="%{x}<br>%{fullData.name}: $%{y:,.0f}<extra></extra>", marker_line_width=0)
    return style(fig, "Ангилал бүрийн орлого ба ашиг", "Ангилал", "Дүн (USD)", money_y=True)


def discount_scatter(df: pd.DataFrame, max_points: int = 4000) -> go.Figure:
    d = df.sample(max_points, random_state=1) if len(df) > max_points else df
    fig = px.scatter(d, x="Discount", y="Profit", color="Category", color_discrete_map=CATEGORY_COLORS,
                     opacity=0.6, hover_data={"Sub-Category": True, "Sales": ":$,.0f", "Discount": ":.0%",
                                              "Profit": ":$,.0f", "Category": False})
    fig.update_traces(marker=dict(size=8, line=dict(color="#ffffff", width=1)))
    fig.add_hline(y=0, line_color=AXIS, line_width=1)
    fig = style(fig, "Хямдрал ба ашгийн хамаарал (захиалгын мөр бүр)", "Хямдрал", "Ашиг (USD)", height=420)
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(tickprefix="$", tickformat="~s")
    return fig


def discount_band_bar(bands: pd.DataFrame) -> go.Figure:
    colors = [SERIES[0] if v >= 0 else SERIES[7] for v in bands["Profit Margin"]]
    fig = go.Figure(go.Bar(x=bands["Discount Band"].astype(str), y=bands["Profit Margin"], marker_color=colors,
                           customdata=bands[["Lines", "Profit"]],
                           hovertemplate="Хямдрал %{x}<br>Ашгийн хувь: %{y:.1%}<br>Мөр: %{customdata[0]:,}"
                                         "<br>Ашиг: $%{customdata[1]:,.0f}<extra></extra>"))
    fig.add_hline(y=0, line_color=AXIS, line_width=1)
    fig = style(fig, "Хямдралын түвшин бүрийн ашгийн хувь", "Хямдралын түвшин", "Ашгийн хувь")
    fig.update_yaxes(tickformat=".0%")
    return fig


def discount_heatmap(matrix: pd.DataFrame) -> go.Figure:
    lo, hi = _diverging_range(matrix.stack()) if not matrix.empty else (-1, 1)
    lim = min(max(abs(lo), abs(hi)), 1.5)
    fig = go.Figure(go.Heatmap(
        z=matrix.values, x=[str(c) for c in matrix.columns], y=matrix.index, colorscale=DIVERGING,
        zmin=-lim, zmax=lim, zmid=0, xgap=2, ygap=2,
        colorbar=dict(title="Ашгийн хувь", tickformat=".0%"),
        hovertemplate="%{y}, хямдрал %{x}<br>Ашгийн хувь: %{z:.1%}<extra></extra>"))
    return style(fig, "Дэд ангилал × хямдралын түвшин: ашгийн хувь", "Хямдралын түвшин", None,
                 height=max(380, 24 * len(matrix) + 110))


# --------------------------------------------------------------------------- #
# Geography
# --------------------------------------------------------------------------- #
def state_map(states: pd.DataFrame, metric: str) -> go.Figure:
    label = {"Sales": "Орлого", "Profit": "Ашиг", "Profit Margin": "Ашгийн хувь"}[metric]
    is_div = metric != "Sales"
    if is_div:
        lo, hi = _diverging_range(states[metric])
        if metric == "Profit Margin":
            lo, hi = max(lo, -0.6), min(hi, 0.6)
        kwargs = dict(color_continuous_scale=DIVERGING, range_color=(lo, hi), color_continuous_midpoint=0)
    else:
        kwargs = dict(color_continuous_scale=SEQUENTIAL)
    fig = px.choropleth(states, locations="State Code", locationmode="USA-states", scope="usa", color=metric,
                        hover_name="State",
                        hover_data={"State Code": False, "Sales": ":$,.0f",
                                    **({"Profit": ":$,.0f", "Profit Margin": ":.1%"} if "Profit" in states else {})},
                        labels={metric: label}, **kwargs)
    fig.update_geos(bgcolor="#ffffff", lakecolor="#ffffff", showlakes=False)
    fig.update_traces(marker_line_color="#ffffff", marker_line_width=1)
    fig = style(fig, f"Муж бүрийн {label.lower()}", height=460)
    if metric == "Profit Margin":
        fig.update_coloraxes(colorbar_tickformat=".0%")
    else:
        fig.update_coloraxes(colorbar_tickprefix="$", colorbar_tickformat="~s")
    return fig


def region_bar(reg: pd.DataFrame) -> go.Figure:
    y = "Profit Margin" if "Profit Margin" in reg else "Sales"
    d = reg.sort_values(y, ascending=False)
    fig = px.bar(d, x="Region", y=y, color="Region", color_discrete_map=REGION_COLORS, text_auto=False)
    fmt = "%{y:.1%}" if y == "Profit Margin" else "$%{y:,.0f}"
    fig.update_traces(hovertemplate="%{x}<br>" + fmt + "<extra></extra>", marker_line_width=0, showlegend=False)
    title = "Бүс нутгийн ашгийн хувь" if y == "Profit Margin" else "Бүс нутгийн орлого"
    fig = style(fig, title, "Бүс", "Ашгийн хувь" if y == "Profit Margin" else "Орлого (USD)")
    fig.update_yaxes(tickformat=".0%" if y == "Profit Margin" else "~s",
                     tickprefix="" if y == "Profit Margin" else "$")
    return fig


# --------------------------------------------------------------------------- #
# Customers
# --------------------------------------------------------------------------- #
def segment_bar(seg: pd.DataFrame) -> go.Figure:
    seg = seg.assign(AOV=seg["Sales"] / seg["Orders"])
    fig = px.bar(seg, x="Segment", y="AOV", color_discrete_sequence=[SERIES[0]])
    fig.update_traces(hovertemplate="%{x}<br>AOV: $%{y:,.0f}<extra></extra>", marker_line_width=0)
    return style(fig, "Сегмент бүрийн дундаж захиалгын дүн (AOV)", "Сегмент", "AOV (USD)", money_y=True)


def rfm_segment_bar(summary: pd.DataFrame) -> go.Figure:
    d = summary.sort_values("Customers")
    fig = go.Figure(go.Bar(x=d["Customers"], y=d["RFM Segment"], orientation="h", marker_color=SERIES[0],
                           marker_line_width=0, customdata=d[["Revenue", "Revenue Share"]],
                           hovertemplate="%{y}<br>Хэрэглэгч: %{x}<br>Орлого: $%{customdata[0]:,.0f} "
                                         "(%{customdata[1]:.1%})<extra></extra>"))
    return style(fig, "RFM сегмент бүрийн хэрэглэгчийн тоо", "Хэрэглэгчийн тоо", None)


def rfm_scatter(rfm: pd.DataFrame) -> go.Figure:
    fig = px.scatter(rfm, x="Recency", y="Monetary", size="Frequency", color="Segment",
                     color_discrete_sequence=SERIES[:3], hover_name="Customer", opacity=0.7, size_max=18,
                     hover_data={"RFM Segment": True, "RFM Score": True, "Frequency": True,
                                 "Monetary": ":$,.0f"})
    fig.update_traces(marker_line=dict(color="#ffffff", width=1))
    fig = style(fig, "Хэрэглэгч бүр: сүүлийн худалдан авалтаас хойш хоног ба нийт зарцуулалт",
                "Recency (хоног, бага = саяхан)", "Monetary (USD)", height=420, money_y=True)
    return fig
