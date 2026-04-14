# -*- coding: utf-8 -*-
import json
import math
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dash import Dash, html, dcc, Input, Output, State
import dash_leaflet as dl
from dash_extensions.javascript import assign

# =========================
# 用户参数
# =========================
GRID_DEG = 2.5
TABLES_DIR = r"./data"

GRID_GEOJSON = os.path.join(TABLES_DIR, f"grid_{GRID_DEG}deg.geojson")
GRID_DEF_CSV = os.path.join(TABLES_DIR, f"grid_definition_{GRID_DEG}deg.csv")
GRID_STATS_CSV = os.path.join(TABLES_DIR, f"grid_metric_stats_{GRID_DEG}deg.csv")
GRID_STATS_BY_ECO_CSV = os.path.join(TABLES_DIR, f"grid_metric_stats_by_eco_{GRID_DEG}deg.csv")
ECO_FRACTION_CSV = os.path.join(TABLES_DIR, f"grid_ecosystem_fraction_{GRID_DEG}deg.csv")
BOXPLOT_SAMPLE_PARQUET = os.path.join(TABLES_DIR, f"grid_metric_boxplot_samples_{GRID_DEG}deg.parquet")

APP_TITLE = f"Metric Grid Explorer Enhanced ({GRID_DEG}°)"
MAP_TITLE = f"Protected vs Non-protected Difference ({GRID_DEG}° grid)"

METRIC_LABELS = {
    "LOSStot": "LOSStot",
    "DECmax": "DECmax",
    "TIMEdec_days": "TIMEdec_days",
    "TIMErec_days": "TIMErec_days",
}
METRIC_ORDER = list(METRIC_LABELS.keys())

ECO_OPTIONS = {
    "ALL": "全部生态系统",
    "1": "ENF",
    "2": "EBF",
    "4": "DBF",
    "8": "SAV",
    "6": "SHR",
    "10": "GRA",
}

MAP_VALUE_LABELS = {
    "delta_mean_protected_minus_nonprotected": "Protected - Non-protected (mean)",
    "delta_median_protected_minus_nonprotected": "Protected - Non-protected (median)",
    "rank_biserial": "Rank-biserial effect size",
}


# =========================
# 工具函数
# =========================
def robust_color_limit(values, q=95, floor=0.02):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 1.0
    vmax = float(np.nanpercentile(np.abs(arr), q))
    if (not np.isfinite(vmax)) or (vmax <= 0):
        vmax = float(np.nanmax(np.abs(arr)))
    if (not np.isfinite(vmax)) or (vmax <= 0):
        vmax = floor
    return max(vmax, floor)


def hex_to_rgb(hex_color):
    hex_color = hex_color.strip("#")
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))


def lerp(a, b, t):
    return a + (b - a) * t


def interp_color(c1, c2, t):
    r = round(lerp(c1[0], c2[0], t))
    g = round(lerp(c1[1], c2[1], t))
    b = round(lerp(c1[2], c2[2], t))
    return f"rgb({r},{g},{b})"


def value_to_color(v, vmax):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "#d9d9d9"

    vmax = max(float(vmax), 1e-12)
    v = max(min(float(v), vmax), -vmax)

    neg = hex_to_rgb("#2166ac")
    mid = hex_to_rgb("#f7f7f7")
    pos = hex_to_rgb("#b2182b")

    if v < 0:
        t = (v + vmax) / vmax
        return interp_color(neg, mid, t)
    else:
        t = v / vmax
        return interp_color(mid, pos, t)


def build_feature_lookup(geojson_obj):
    lookup = {}
    for feat in geojson_obj["features"]:
        gid = int(feat["properties"]["grid_id"])
        lookup[gid] = feat
    return lookup


def get_active_stats(metric_name, eco_value, stats_df, stats_by_eco_df):
    if eco_value == "ALL":
        cur = stats_df.loc[stats_df["metric"] == metric_name].copy()
        cur["eco_filter_label"] = "全部生态系统"
        cur["eco_filter_value"] = "ALL"
        return cur

    eco_group = int(eco_value)
    cur = stats_by_eco_df.loc[
        (stats_by_eco_df["metric"] == metric_name) &
        (stats_by_eco_df["eco_group"] == eco_group)
    ].copy()
    cur["eco_filter_label"] = ECO_OPTIONS[eco_value]
    cur["eco_filter_value"] = eco_value
    return cur


def build_map_geojson(metric_name, eco_value, value_field, significant_only, enough_only,
                      selected_grid_id, stats_df, stats_by_eco_df, feature_lookup):
    cur = get_active_stats(metric_name, eco_value, stats_df, stats_by_eco_df)

    if significant_only:
        cur = cur.loc[cur["mw_p_fdr_bh"].notna() & (cur["mw_p_fdr_bh"] < 0.05)].copy()

    if enough_only:
        cur = cur.loc[cur["enough_pixels"] == True].copy()

    valid = cur.loc[cur[value_field].notna()].copy()
    vals = valid[value_field].to_numpy(dtype=float)
    vmax = robust_color_limit(vals, q=95, floor=0.02)

    features = []

    for _, row in valid.iterrows():
        gid = int(row["grid_id"])
        if gid not in feature_lookup:
            continue

        base_feat = feature_lookup[gid]
        feat = {
            "type": "Feature",
            "geometry": base_feat["geometry"],
            "properties": {
                "grid_id": gid,
                "metric": metric_name,
                "eco_filter": eco_value,
                "value_field": value_field,
                "value": float(row[value_field]) if pd.notna(row[value_field]) else None,
                "pa_n": int(row["pa_n"]) if pd.notna(row["pa_n"]) else None,
                "nonpa_n": int(row["nonpa_n"]) if pd.notna(row["nonpa_n"]) else None,
                "pa_mean": float(row["pa_mean"]) if pd.notna(row["pa_mean"]) else None,
                "nonpa_mean": float(row["nonpa_mean"]) if pd.notna(row["nonpa_mean"]) else None,
                "pa_median": float(row["pa_median"]) if pd.notna(row["pa_median"]) else None,
                "nonpa_median": float(row["nonpa_median"]) if pd.notna(row["nonpa_median"]) else None,
                "diff_mean": float(row["delta_mean_protected_minus_nonprotected"]) if pd.notna(row["delta_mean_protected_minus_nonprotected"]) else None,
                "diff_median": float(row["delta_median_protected_minus_nonprotected"]) if pd.notna(row["delta_median_protected_minus_nonprotected"]) else None,
                "mw_p_fdr_bh": float(row["mw_p_fdr_bh"]) if pd.notna(row["mw_p_fdr_bh"]) else None,
                "rank_biserial": float(row["rank_biserial"]) if pd.notna(row["rank_biserial"]) else None,
                "enough_pixels": bool(row["enough_pixels"]) if pd.notna(row["enough_pixels"]) else None,
                "style": {
                    "color": "black" if gid == selected_grid_id else "#666666",
                    "weight": 1.5 if gid == selected_grid_id else 0.25,
                    "fillColor": value_to_color(row[value_field], vmax),
                    "fillOpacity": 0.84 if bool(row["enough_pixels"]) else 0.45,
                }
            }
        }
        features.append(feat)

    geojson = {"type": "FeatureCollection", "features": features}
    return geojson, vmax, len(features)


def get_selected_stat_row(selected_grid_id, metric_name, eco_value, stats_df, stats_by_eco_df):
    cur = get_active_stats(metric_name, eco_value, stats_df, stats_by_eco_df)
    sub = cur.loc[cur["grid_id"] == selected_grid_id].copy()
    if len(sub) == 0:
        return None
    return sub.iloc[0]


def build_metric_detail_figure(selected_grid_id, metric_name, eco_value, stats_df, stats_by_eco_df):
    r = get_selected_stat_row(selected_grid_id, metric_name, eco_value, stats_df, stats_by_eco_df)

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=False,
        vertical_spacing=0.12,
        row_heights=[0.65, 0.35],
        subplot_titles=("Mean / Median", "Pixel Count")
    )

    if r is None:
        fig.update_layout(title=f"Grid {selected_grid_id}: No data", height=500)
        return fig

    fig.add_trace(
        go.Bar(
            x=["Mean", "Median"],
            y=[r["nonpa_mean"], r["nonpa_median"]],
            name="Non-protected"
        ),
        row=1, col=1
    )
    fig.add_trace(
        go.Bar(
            x=["Mean", "Median"],
            y=[r["pa_mean"], r["pa_median"]],
            name="Protected"
        ),
        row=1, col=1
    )

    fig.add_trace(
        go.Bar(
            x=["Non-protected", "Protected"],
            y=[r["nonpa_n"], r["pa_n"]],
            showlegend=False,
            name="Pixel count"
        ),
        row=2, col=1
    )

    eco_txt = ECO_OPTIONS[eco_value]
    ptxt = "NA" if pd.isna(r["mw_p_fdr_bh"]) else f"{r['mw_p_fdr_bh']:.3g}"
    etxt = "NA" if pd.isna(r["rank_biserial"]) else f"{r['rank_biserial']:.4f}"

    fig.update_layout(
        title=(
            f"Grid {selected_grid_id} | {metric_name} | {eco_txt} | "
            f"Δmean={r['delta_mean_protected_minus_nonprotected']:.4f} | "
            f"Δmedian={r['delta_median_protected_minus_nonprotected']:.4f} | "
            f"FDR p={ptxt} | RBC={etxt}"
        ),
        barmode="group",
        height=500,
        margin=dict(l=40, r=20, t=70, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )
    fig.update_yaxes(title_text="Metric value", row=1, col=1)
    fig.update_yaxes(title_text="n", row=2, col=1)
    return fig


def build_metric_overview_figure(selected_grid_id, eco_value, stats_df, stats_by_eco_df):
    if eco_value == "ALL":
        sub = stats_df.loc[stats_df["grid_id"] == selected_grid_id].copy()
    else:
        sub = stats_by_eco_df.loc[
            (stats_by_eco_df["grid_id"] == selected_grid_id) &
            (stats_by_eco_df["eco_group"] == int(eco_value))
        ].copy()

    sub["metric"] = pd.Categorical(sub["metric"], categories=METRIC_ORDER, ordered=True)
    sub = sub.sort_values("metric")

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        row_heights=[0.60, 0.40],
        subplot_titles=("Difference across metrics", "Effect size")
    )

    if len(sub) == 0:
        fig.update_layout(title=f"Grid {selected_grid_id}: No metric data", height=500)
        return fig

    fig.add_trace(
        go.Bar(
            x=sub["metric"],
            y=sub["delta_mean_protected_minus_nonprotected"],
            name="Δmean"
        ),
        row=1, col=1
    )
    fig.add_trace(
        go.Bar(
            x=sub["metric"],
            y=sub["delta_median_protected_minus_nonprotected"],
            name="Δmedian"
        ),
        row=1, col=1
    )

    fig.add_trace(
        go.Scatter(
            x=sub["metric"],
            y=sub["rank_biserial"],
            mode="lines+markers+text",
            text=[
                "NA" if pd.isna(p) else f"p={p:.2g}"
                for p in sub["mw_p_fdr_bh"]
            ],
            textposition="top center",
            name="Rank-biserial"
        ),
        row=2, col=1
    )

    fig.update_layout(
        title=f"Grid {selected_grid_id} | All metrics overview | {ECO_OPTIONS[eco_value]}",
        barmode="group",
        height=500,
        margin=dict(l=40, r=20, t=70, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )
    fig.update_yaxes(title_text="Difference", row=1, col=1)
    fig.update_yaxes(title_text="Rank-biserial", row=2, col=1)
    return fig


def build_boxplot_figure(selected_grid_id, metric_name, eco_value, box_df):
    sub = box_df.loc[
        (box_df["grid_id"] == selected_grid_id) &
        (box_df["metric"] == metric_name)
    ].copy()

    if eco_value != "ALL":
        sub = sub.loc[sub["eco_group"] == int(eco_value)].copy()

    fig = go.Figure()

    if len(sub) == 0:
        fig.update_layout(
            title=f"Grid {selected_grid_id} | {metric_name} | No boxplot sample data",
            height=360
        )
        return fig

    x0 = sub.loc[sub["pa_group"] == 0, "value"].to_numpy(dtype=float)
    x1 = sub.loc[sub["pa_group"] == 1, "value"].to_numpy(dtype=float)

    if len(x0) > 0:
        fig.add_trace(
            go.Box(
                y=x0,
                name="Non-protected",
                boxpoints="all",
                jitter=0.28,
                pointpos=0,
                marker_size=3,
                opacity=0.75
            )
        )

    if len(x1) > 0:
        fig.add_trace(
            go.Box(
                y=x1,
                name="Protected",
                boxpoints="all",
                jitter=0.28,
                pointpos=0,
                marker_size=3,
                opacity=0.75
            )
        )

    eco_txt = ECO_OPTIONS[eco_value]
    fig.update_layout(
        title=f"Grid {selected_grid_id} | {metric_name} | Boxplot samples | {eco_txt}",
        yaxis_title=metric_name,
        height=360,
        margin=dict(l=40, r=20, t=60, b=30)
    )
    return fig


def build_ecosystem_figure(selected_grid_id, eco_df):
    sub = eco_df.loc[eco_df["grid_id"] == selected_grid_id].copy()
    sub = sub.loc[sub["fraction"].notna()].sort_values("fraction", ascending=True)

    fig = go.Figure()

    if len(sub) == 0:
        fig.update_layout(title=f"Grid {selected_grid_id}: No ecosystem data", height=300)
        return fig

    fig.add_trace(
        go.Bar(
            x=sub["fraction"],
            y=sub["ecosystem_name_cn"],
            orientation="h",
            text=[f"{x:.1%}" if pd.notna(x) else "" for x in sub["fraction"]],
            textposition="outside",
            name="Fraction"
        )
    )
    fig.update_xaxes(range=[0, 1], title="Fraction")
    fig.update_layout(
        title=f"Grid {selected_grid_id} Ecosystem Composition",
        height=300,
        margin=dict(l=90, r=20, t=60, b=40)
    )
    return fig


def build_info_panel(selected_grid_id, metric_name, eco_value, stats_df, stats_by_eco_df, grid_def, eco_df):
    g = grid_def.loc[grid_def["grid_id"] == selected_grid_id]
    r = get_selected_stat_row(selected_grid_id, metric_name, eco_value, stats_df, stats_by_eco_df)
    e = eco_df.loc[eco_df["grid_id"] == selected_grid_id].copy().sort_values("fraction", ascending=False)

    if len(g) == 0:
        return html.Div("No grid metadata.")

    g = g.iloc[0]

    if r is not None:
        pa_mean = "NA" if pd.isna(r["pa_mean"]) else f"{r['pa_mean']:.4f}"
        nonpa_mean = "NA" if pd.isna(r["nonpa_mean"]) else f"{r['nonpa_mean']:.4f}"
        pa_median = "NA" if pd.isna(r["pa_median"]) else f"{r['pa_median']:.4f}"
        nonpa_median = "NA" if pd.isna(r["nonpa_median"]) else f"{r['nonpa_median']:.4f}"
        diff_mean = "NA" if pd.isna(r["delta_mean_protected_minus_nonprotected"]) else f"{r['delta_mean_protected_minus_nonprotected']:.4f}"
        diff_median = "NA" if pd.isna(r["delta_median_protected_minus_nonprotected"]) else f"{r['delta_median_protected_minus_nonprotected']:.4f}"
        pa_n = "NA" if pd.isna(r["pa_n"]) else int(r["pa_n"])
        nonpa_n = "NA" if pd.isna(r["nonpa_n"]) else int(r["nonpa_n"])
        p_fdr = "NA" if pd.isna(r["mw_p_fdr_bh"]) else f"{r['mw_p_fdr_bh']:.4g}"
        rbc = "NA" if pd.isna(r["rank_biserial"]) else f"{r['rank_biserial']:.4f}"
        enough = "NA" if pd.isna(r["enough_pixels"]) else bool(r["enough_pixels"])
        significant = "NA" if pd.isna(r["mw_p_fdr_bh"]) else ("Yes" if r["mw_p_fdr_bh"] < 0.05 else "No")
    else:
        pa_mean = nonpa_mean = pa_median = nonpa_median = diff_mean = diff_median = "NA"
        pa_n = nonpa_n = p_fdr = rbc = enough = significant = "NA"

    if len(e) > 0 and pd.notna(e.iloc[0]["fraction"]):
        dom = f"{e.iloc[0]['ecosystem_name_cn']} ({e.iloc[0]['fraction']:.1%})"
    else:
        dom = "NA"

    return html.Div(
        [
            html.Div(f"Grid ID: {selected_grid_id}"),
            html.Div(f"Center: ({g['lon_center']:.2f}, {g['lat_center']:.2f})"),
            html.Div(f"Metric: {metric_name}"),
            html.Div(f"Ecosystem filter: {ECO_OPTIONS[eco_value]}"),
            html.Hr(),
            html.Div(f"Protected mean: {pa_mean}"),
            html.Div(f"Non-protected mean: {nonpa_mean}"),
            html.Div(f"Δmean (Protected - Non-protected): {diff_mean}"),
            html.Div(f"Protected median: {pa_median}"),
            html.Div(f"Non-protected median: {nonpa_median}"),
            html.Div(f"Δmedian (Protected - Non-protected): {diff_median}"),
            html.Div(f"Protected n: {pa_n}"),
            html.Div(f"Non-protected n: {nonpa_n}"),
            html.Div(f"Enough pixels: {enough}"),
            html.Div(f"FDR-adjusted p: {p_fdr}"),
            html.Div(f"Rank-biserial: {rbc}"),
            html.Div(f"Significant (FDR<0.05): {significant}"),
            html.Hr(),
            html.Div(f"Dominant ecosystem: {dom}"),
        ],
        style={
            "padding": "12px",
            "border": "1px solid #ddd",
            "borderRadius": "8px",
            "backgroundColor": "#fafafa",
            "lineHeight": "1.8"
        }
    )


def make_legend(vmax):
    vals = np.linspace(-vmax, vmax, 7)
    return html.Div(
        [
            html.Div("Map value", style={"fontWeight": "bold", "marginBottom": "4px"}),
            html.Div(
                [
                    html.Div(
                        style={
                            "flex": 1,
                            "height": "14px",
                            "backgroundColor": value_to_color(v, vmax),
                            "border": "1px solid rgba(0,0,0,0.08)"
                        }
                    ) for v in vals
                ],
                style={"display": "flex"}
            ),
            html.Div(
                [
                    html.Div(
                        f"{v:.2f}",
                        style={"flex": 1, "textAlign": "center", "fontSize": "11px"}
                    ) for v in vals
                ],
                style={"display": "flex", "marginTop": "3px"}
            )
        ],
        style={
            "padding": "8px 10px",
            "backgroundColor": "white",
            "border": "1px solid #ccc",
            "borderRadius": "6px",
            "boxShadow": "0 1px 4px rgba(0,0,0,0.15)",
            "width": "240px"
        }
    )


# =========================
# 读数据
# =========================
with open(GRID_GEOJSON, "r", encoding="utf-8") as f:
    raw_geojson = json.load(f)

feature_lookup = build_feature_lookup(raw_geojson)

grid_def = pd.read_csv(GRID_DEF_CSV)
grid_def["grid_id"] = grid_def["grid_id"].astype(int)

stats_df = pd.read_csv(GRID_STATS_CSV)
stats_df["grid_id"] = stats_df["grid_id"].astype(int)

stats_by_eco_df = pd.read_csv(GRID_STATS_BY_ECO_CSV)
stats_by_eco_df["grid_id"] = stats_by_eco_df["grid_id"].astype(int)
stats_by_eco_df["eco_group"] = stats_by_eco_df["eco_group"].astype("Int64")

eco_df = pd.read_csv(ECO_FRACTION_CSV)
eco_df["grid_id"] = eco_df["grid_id"].astype(int)
eco_df["eco_group"] = eco_df["eco_group"].astype("Int64")

box_df = pd.read_parquet(BOXPLOT_SAMPLE_PARQUET)
box_df["grid_id"] = box_df["grid_id"].astype(int)
box_df["eco_group"] = box_df["eco_group"].astype(int)
box_df["pa_group"] = box_df["pa_group"].astype(int)

default_metric = METRIC_ORDER[0]
default_eco = "ALL"
default_value_field = "delta_mean_protected_minus_nonprotected"

first_df = stats_df.loc[
    (stats_df["metric"] == default_metric) &
    stats_df["pa_n"].notna() &
    stats_df["nonpa_n"].notna()
].copy()

if len(first_df) > 0:
    first_df["sample_sum"] = first_df["pa_n"].fillna(0) + first_df["nonpa_n"].fillna(0)
    default_grid_id = int(first_df.sort_values("sample_sum", ascending=False).iloc[0]["grid_id"])
else:
    default_grid_id = int(grid_def.iloc[0]["grid_id"])

initial_geojson, initial_vmax, initial_n = build_map_geojson(
    metric_name=default_metric,
    eco_value=default_eco,
    value_field=default_value_field,
    significant_only=False,
    enough_only=False,
    selected_grid_id=default_grid_id,
    stats_df=stats_df,
    stats_by_eco_df=stats_by_eco_df,
    feature_lookup=feature_lookup
)

# =========================
# App
# =========================
style_handle = assign("""
function(feature, context){
    return feature.properties.style;
}
""")

app = Dash(__name__)
app.title = APP_TITLE

app.layout = html.Div(
    [
        html.H2("Protected vs Non-protected Metric Explorer"),
        html.Div("选择指标、生态系统和显示字段；点击地图格网查看详细统计和箱线图样本分布。"),

        dcc.Store(id="selected-grid-store", data=default_grid_id),

        html.Div(
            [
                html.Div(
                    [
                        html.Div("Metric"),
                        dcc.Dropdown(
                            id="metric-dropdown",
                            options=[{"label": METRIC_LABELS[k], "value": k} for k in METRIC_ORDER],
                            value=default_metric,
                            clearable=False
                        )
                    ],
                    style={"width": "20%", "display": "inline-block", "marginRight": "2%"}
                ),
                html.Div(
                    [
                        html.Div("Ecosystem filter"),
                        dcc.Dropdown(
                            id="eco-dropdown",
                            options=[{"label": ECO_OPTIONS[k], "value": k} for k in ECO_OPTIONS.keys()],
                            value=default_eco,
                            clearable=False
                        )
                    ],
                    style={"width": "18%", "display": "inline-block", "marginRight": "2%"}
                ),
                html.Div(
                    [
                        html.Div("Map value"),
                        dcc.RadioItems(
                            id="value-field-radio",
                            options=[
                                {"label": MAP_VALUE_LABELS["delta_mean_protected_minus_nonprotected"], "value": "delta_mean_protected_minus_nonprotected"},
                                {"label": MAP_VALUE_LABELS["delta_median_protected_minus_nonprotected"], "value": "delta_median_protected_minus_nonprotected"},
                                {"label": MAP_VALUE_LABELS["rank_biserial"], "value": "rank_biserial"},
                            ],
                            value=default_value_field
                        )
                    ],
                    style={"width": "34%", "display": "inline-block", "verticalAlign": "top"}
                ),
                html.Div(
                    [
                        html.Div("Filter"),
                        dcc.Checklist(
                            id="filter-checklist",
                            options=[
                                {"label": "只显示显著网格 (FDR<0.05)", "value": "sig"},
                                {"label": "只显示样本量足够网格", "value": "enough"},
                            ],
                            value=[]
                        )
                    ],
                    style={"width": "22%", "display": "inline-block", "verticalAlign": "top"}
                )
            ],
            style={"marginTop": "12px", "marginBottom": "14px"}
        ),

        html.Div(
            [
                html.Div(
                    [
                        html.Div(id="map-title", style={"fontWeight": "bold", "marginBottom": "8px"}),

                        html.Div(
                            [
                                dl.Map(
                                    [
                                        dl.TileLayer(),
                                        dl.GeoJSON(
                                            id="grid-layer",
                                            data=initial_geojson,
                                            style=style_handle,
                                            zoomToBounds=True,
                                        ),
                                        dl.ScaleControl(position="bottomleft"),
                                    ],
                                    center=[20, 0],
                                    zoom=2,
                                    style={"width": "100%", "height": "75vh"},
                                    id="main-map"
                                ),

                                html.Div(
                                    id="legend-box",
                                    style={
                                        "position": "absolute",
                                        "left": "10px",
                                        "bottom": "10px",
                                        "zIndex": 1000
                                    }
                                ),
                            ],
                            style={"position": "relative"}
                        )
                    ],
                    style={"width": "58%", "display": "inline-block", "verticalAlign": "top"}
                ),

                html.Div(
                    [
                        html.Div(id="info-panel", style={"marginBottom": "12px"}),
                        dcc.Graph(id="detail-graph"),
                        dcc.Graph(id="overview-graph"),
                        dcc.Graph(id="boxplot-graph"),
                        dcc.Graph(id="ecosystem-graph"),
                    ],
                    style={"width": "41%", "display": "inline-block", "marginLeft": "1%", "verticalAlign": "top"}
                )
            ]
        ),
    ],
    style={"padding": "16px 20px"}
)


@app.callback(
    Output("selected-grid-store", "data"),
    Input("grid-layer", "clickData"),
    State("selected-grid-store", "data")
)
def update_selected_grid(click_data, current_grid):
    if click_data and "properties" in click_data:
        gid = click_data["properties"].get("grid_id")
        if gid is not None:
            return int(gid)
    return current_grid


@app.callback(
    Output("grid-layer", "data"),
    Output("map-title", "children"),
    Output("detail-graph", "figure"),
    Output("overview-graph", "figure"),
    Output("boxplot-graph", "figure"),
    Output("ecosystem-graph", "figure"),
    Output("info-panel", "children"),
    Output("legend-box", "children"),
    Input("metric-dropdown", "value"),
    Input("eco-dropdown", "value"),
    Input("value-field-radio", "value"),
    Input("filter-checklist", "value"),
    Input("selected-grid-store", "data"),
)
def update_all(metric_name, eco_value, value_field, filter_values, selected_grid_id):
    significant_only = "sig" in filter_values if filter_values else False
    enough_only = "enough" in filter_values if filter_values else False

    if selected_grid_id is None:
        selected_grid_id = default_grid_id

    map_geojson, vmax, n_valid = build_map_geojson(
        metric_name=metric_name,
        eco_value=eco_value,
        value_field=value_field,
        significant_only=significant_only,
        enough_only=enough_only,
        selected_grid_id=selected_grid_id,
        stats_df=stats_df,
        stats_by_eco_df=stats_by_eco_df,
        feature_lookup=feature_lookup
    )

    detail_fig = build_metric_detail_figure(selected_grid_id, metric_name, eco_value, stats_df, stats_by_eco_df)
    overview_fig = build_metric_overview_figure(selected_grid_id, eco_value, stats_df, stats_by_eco_df)
    boxplot_fig = build_boxplot_figure(selected_grid_id, metric_name, eco_value, box_df)
    eco_fig = build_ecosystem_figure(selected_grid_id, eco_df)
    info = build_info_panel(selected_grid_id, metric_name, eco_value, stats_df, stats_by_eco_df, grid_def, eco_df)

    title = (
        f"{MAP_TITLE} | Metric = {metric_name} | "
        f"Ecosystem = {ECO_OPTIONS[eco_value]} | "
        f"Field = {MAP_VALUE_LABELS[value_field]} | "
        f"valid grids = {n_valid}"
    )

    return (
        map_geojson,
        title,
        detail_fig,
        overview_fig,
        boxplot_fig,
        eco_fig,
        info,
        make_legend(vmax)
    )


if __name__ == "__main__":
    app.run(debug=True)