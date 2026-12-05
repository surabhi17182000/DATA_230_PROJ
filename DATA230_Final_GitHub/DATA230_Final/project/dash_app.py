"""SF Rent Market Explorer — Plotly Dash dashboard.

Run from the project folder (after both notebooks):
    python dash_app.py        then open http://127.0.0.1:8050
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, Input, Output, dash_table, dcc, html

DATA = Path(__file__).parent
TARGET = "monthly_rent_midpoint"
BED_ORDER = ["Studio", "One-Bedroom", "Two-Bedroom", "Three-Bedroom", "Four-Bedroom", "5+"]
TEN_BINS = [-0.1, 1, 3, 5, 10, 20, np.inf]
TEN_LABELS = ["≤1", "1–3", "3–5", "5–10", "10–20", "20+"]
TENANCY_FILTERS = {"all": "All tenancies", "new": "New (≤ 1 year)", "mid": "1–10 years", "long": "10+ years"}

units = pd.read_csv(DATA / "rent_dashboard_data.csv", dtype={"block_num": str})
preds = pd.read_csv(DATA / "ml_test_predictions.csv", dtype={"block_num": str})
metrics = pd.read_csv(DATA / "ml_metrics.csv").set_index("model")
group_imp = pd.read_csv(DATA / "ml_group_importance.csv").sort_values("MAE increase (USD)")
for d in (units, preds):
    d["tenancy_band"] = pd.cut(d["tenancy_years"], TEN_BINS, labels=TEN_LABELS)
BEST = metrics["CV MAE"].idxmin()


def filt(d, years, nbhds, beds, tenancy):
    m = d["submission_year"].isin(years) & d["bedroom_count"].isin(beds)
    if nbhds:
        m &= d["analysis_neighborhood"].isin(nbhds)
    if tenancy == "new":
        m &= d["tenancy_years"] <= 1
    elif tenancy == "mid":
        m &= (d["tenancy_years"] > 1) & (d["tenancy_years"] <= 10)
    elif tenancy == "long":
        m &= d["tenancy_years"] > 10
    return d[m]


def kpi(label, value, note=""):
    return html.Div([html.Div(label, className="kpi-label"), html.Div(value, className="kpi-value"),
                     html.Div(note, className="kpi-note")], className="kpi")


def card(title, graph_id, note=None):
    return html.Div([html.H4(title), dcc.Graph(id=graph_id, config={"displaylogo": False}),
                     html.P(note, className="note") if note else None], className="card")


def empty_fig(msg="No data for this selection"):
    fig = go.Figure()
    fig.add_annotation(text=msg, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False)
    fig.update_layout(xaxis_visible=False, yaxis_visible=False, height=380)
    return fig


app = Dash(__name__, title="SF Rent Market Explorer")
app.layout = html.Div([
    html.Div([
        html.H1("San Francisco Rent Market Explorer"),
        html.P(f"Tenant-occupied units reported to the SF Rent Board, 2022–2026 ({len(units):,} units). "
               f"Model results come from {BEST}, evaluated on {len(preds):,} test units in blocks it never saw. "
               "Rents are reported in $250 bands; patterns are associations, not causes."),
    ], className="header"),
    html.Div([
        html.Div([html.Label("Reporting year"),
                  dcc.Checklist(id="years", options=[{"label": str(y), "value": y} for y in range(2022, 2027)],
                                value=list(range(2022, 2027)), inline=True)], className="filter"),
        html.Div([html.Label("Neighborhood (empty = all)"),
                  dcc.Dropdown(id="nbhds", options=sorted(units["analysis_neighborhood"].unique()), multi=True,
                               placeholder="All neighborhoods")], className="filter wide"),
        html.Div([html.Label("Bedrooms"),
                  dcc.Checklist(id="beds", options=BED_ORDER, value=BED_ORDER, inline=True)], className="filter"),
        html.Div([html.Label("Tenancy"),
                  dcc.RadioItems(id="tenancy", options=[{"label": v, "value": k} for k, v in TENANCY_FILTERS.items()],
                                 value="all", inline=True)], className="filter"),
    ], className="filters"),
    html.Div(id="kpis", className="kpis"),
    html.Div([html.Div([html.H4("Median rent by location"),
                        dcc.RadioItems(id="map_bg", options=[{"label": "Street map (needs internet)", "value": "street"},
                                                             {"label": "Plain (works offline)", "value": "plain"}],
                                       value="plain", inline=True, className="map-toggle"),
                        dcc.Graph(id="map", config={"displaylogo": False}),
                        html.P("Each dot is a mid-block point; colour = median rent, size = number of units.", className="note")],
                       className="card"),
              card("Current rent vs model estimate for a new lease, by tenancy", "tenancy_fig",
                   "Blue: actual rents (all units). Orange: the model's new-lease estimate for the same test units. "
                   "The gap is an estimate, not proof of what a landlord would charge.")], className="row"),
    html.Div([card("Model check: predicted vs actual (test units)", "pva", "Red dashed line = perfect prediction."),
              card("Where the model is least and most accurate", "err_nbhd",
                   "Mean absolute error by neighborhood (test units, at least 100 per neighborhood).")], className="row"),
    html.Div([card("Rent over time", "year",
                   "Reporting expanded from 10+-unit buildings in 2022 to all buildings from 2023, so the trend mixes "
                   "rent change with a changing sample. The median moves in $250 steps; the mean is smoother."),
              card("Rent by unit type: actual vs predicted", "beds_fig")], className="row"),
    html.Div([html.Div([html.H4("What the model relies on (grouped permutation importance)"),
                        dcc.Graph(figure=px.bar(group_imp, x="MAE increase (USD)", y="group", orientation="h",
                                                error_x="sd", color_discrete_sequence=["#0072B2"])
                                  .update_layout(height=340, yaxis_title="", margin=dict(l=10, r=10, t=10, b=40)),
                                  config={"displaylogo": False})], className="card"),
              html.Div([html.H4("Model comparison (test set, unseen blocks)"),
                        dash_table.DataTable(
                            data=metrics.reset_index()[["model", "Test MAE", "Test R2", "Within $500 %"]].round(
                                {"Test MAE": 0, "Test R2": 2, "Within $500 %": 1}).to_dict("records"),
                            columns=[{"name": c, "id": c} for c in ["model", "Test MAE", "Test R2", "Within $500 %"]],
                            style_cell={"fontFamily": "inherit", "padding": "6px", "textAlign": "left"},
                            style_header={"fontWeight": "600", "backgroundColor": "#F3F4F6"},
                            style_data_conditional=[{"if": {"filter_query": f'{{model}} = "{BEST}"'},
                                                     "backgroundColor": "#FFF4E0", "fontWeight": "600"}])],
                       className="card")], className="row"),
], className="page")


@app.callback(
    Output("kpis", "children"), Output("map", "figure"), Output("tenancy_fig", "figure"), Output("pva", "figure"),
    Output("err_nbhd", "figure"), Output("year", "figure"), Output("beds_fig", "figure"),
    Input("years", "value"), Input("nbhds", "value"), Input("beds", "value"), Input("tenancy", "value"),
    Input("map_bg", "value"))
def update(years, nbhds, beds, tenancy, map_bg):
    U = filt(units, years or [], nbhds, beds or [], tenancy)
    P = filt(preds, years or [], nbhds, beds or [], tenancy)
    if U.empty:
        e = empty_fig()
        return [kpi("Units", "0")], e, e, e, e, e, e

    err = P["abs_error"]
    inside = ((P[TARGET] >= P["pred_low_80"]) & (P[TARGET] <= P["pred_high_80"])).mean() * 100 if len(P) else np.nan
    kpis = [kpi("Units", f"{len(U):,}"), kpi("Median rent", f"${U[TARGET].median():,.0f}"),
            kpi("Median tenancy", f"{U['tenancy_years'].median():.0f} " + ("yr" if round(U['tenancy_years'].median()) == 1 else "yrs")),
            kpi("Test units", f"{len(P):,}"),
            kpi("Model MAE", f"${err.mean():,.0f}" if len(P) else "–", "average error, test units"),
            kpi("Within $500", f"{(err <= 500).mean() * 100:.0f}%" if len(P) else "–"),
            kpi("80% range coverage", f"{inside:.0f}%" if len(P) else "–", "actual inside predicted range")]

    pts = (U.groupby(["latitude", "longitude"]).agg(median_rent=(TARGET, "median"), units=(TARGET, "size"),
                                                    neighborhood=("analysis_neighborhood", "first")).reset_index())
    hover = {"median_rent": ":,.0f", "units": True, "latitude": False, "longitude": False}
    if map_bg == "street":
        fig_map = px.scatter_map(pts, lat="latitude", lon="longitude", color="median_rent", size="units", size_max=14,
                                 hover_name="neighborhood", hover_data=hover, color_continuous_scale="Viridis",
                                 range_color=(1000, 5000), zoom=11.2, center={"lat": 37.765, "lon": -122.44},
                                 map_style="carto-positron")
    else:
        fig_map = px.scatter(pts, x="longitude", y="latitude", color="median_rent", size="units", size_max=12,
                             hover_name="neighborhood", hover_data=hover, color_continuous_scale="Viridis",
                             range_color=(1000, 5000), render_mode="svg")   # SVG: no WebGL or internet needed
        fig_map.update_yaxes(scaleanchor="x", scaleratio=1.27, showgrid=False, title="")
        fig_map.update_xaxes(showgrid=False, title="")
        fig_map.update_layout(plot_bgcolor="#EEF0F3")
    fig_map.update_layout(height=460, margin=dict(l=0, r=0, t=0, b=0), coloraxis_colorbar_title="Median rent")

    ten_actual = U.groupby("tenancy_band", observed=True)[TARGET].median()
    ten_new = P.groupby("tenancy_band", observed=True)["pred_new_lease"].median()
    fig_ten = go.Figure([go.Bar(name="Current rent (actual)", x=ten_actual.index.astype(str), y=ten_actual.values, marker_color="#0072B2"),
                         go.Bar(name="New-lease estimate (model)", x=ten_new.index.astype(str), y=ten_new.values, marker_color="#E69F00")])
    fig_ten.update_layout(barmode="group", height=460, xaxis_title="Tenancy (years)", yaxis_title="Median monthly rent (USD)",
                          legend=dict(orientation="h", y=1.08), margin=dict(l=10, r=10, t=30, b=40))

    if len(P) >= 50:
        fig_pva = px.density_heatmap(P, x=TARGET, y="predicted_rent", nbinsx=40, nbinsy=40, color_continuous_scale="Viridis")
        fig_pva.add_trace(go.Scatter(x=[0, 7200], y=[0, 7200], mode="lines", line=dict(color="red", dash="dash"), showlegend=False))
        fig_pva.update_layout(height=420, xaxis_title="Actual rent (USD)", yaxis_title="Predicted rent (USD)",
                              margin=dict(l=10, r=10, t=10, b=40))
        en = P.groupby("analysis_neighborhood")["abs_error"].agg(["mean", "size"]).query("size >= 100").sort_values("mean")
        if len(en) > 16:
            en = pd.concat([en.head(8), en.tail(8)])
        fig_err = px.bar(en.reset_index(), x="mean", y="analysis_neighborhood", orientation="h",
                         color="mean", color_continuous_scale=["#009E73", "#F0E442", "#D55E00"],
                         labels={"mean": "MAE (USD)", "analysis_neighborhood": ""})
        fig_err.update_layout(height=420, coloraxis_showscale=False, margin=dict(l=10, r=10, t=10, b=40))
    else:
        fig_pva = fig_err = empty_fig("Fewer than 50 test units for this selection")

    yr = U.groupby("submission_year")[TARGET].agg(["median", "mean", "size"]).reset_index()
    fig_year = go.Figure([go.Scatter(x=yr["submission_year"], y=yr["median"], mode="lines+markers", name="Median"),
                          go.Scatter(x=yr["submission_year"], y=yr["mean"], mode="lines+markers", name="Mean")])
    fig_year.update_layout(height=380, xaxis=dict(dtick=1, title="Reporting year"), yaxis_title="Monthly rent (USD)",
                           legend=dict(orientation="h", y=1.1), margin=dict(l=10, r=10, t=30, b=40))

    bd_actual = U.groupby("bedroom_count")[TARGET].median().reindex(BED_ORDER)
    bd_pred = P.groupby("bedroom_count")["predicted_rent"].median().reindex(BED_ORDER)
    fig_beds = go.Figure([go.Bar(name="Actual (all units)", x=BED_ORDER, y=bd_actual.values, marker_color="#56B4E9"),
                          go.Bar(name="Predicted (test units)", x=BED_ORDER, y=bd_pred.values, marker_color="#E69F00")])
    fig_beds.update_layout(barmode="group", height=380, yaxis_title="Median monthly rent (USD)",
                           legend=dict(orientation="h", y=1.1), margin=dict(l=10, r=10, t=30, b=40))
    return kpis, fig_map, fig_ten, fig_pva, fig_err, fig_year, fig_beds


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)
