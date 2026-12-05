"""SF Rent Estimator — Streamlit dashboard.

Run from the project folder (after both notebooks):
    streamlit run streamlit_app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st

from rent_features import FEATURES, UTILITIES, original_feature

DATA = Path(__file__).parent
BED_LABELS = {0: "Studio", 1: "1 bedroom", 2: "2 bedrooms", 3: "3 bedrooms", 4: "4 bedrooms", 5: "5+ bedrooms"}
BED_DATA_LABELS = {0: "Studio", 1: "One-Bedroom", 2: "Two-Bedroom", 3: "Three-Bedroom", 4: "Four-Bedroom", 5: "5+"}
BATH_LABELS = {0.0: "Shared", 1.0: "1", 1.5: "1.5", 2.0: "2", 2.5: "2.5", 3.0: "3+"}
SQFT_BANDS = {125.5: "0–250", 375.5: "251–500", 625.5: "501–750", 875.5: "751–1,000", 1125.5: "1,001–1,250",
              1375.5: "1,251–1,500", 1625.5: "1,501–1,750", 1875.5: "1,751–2,000", 2125.5: "2,001–2,250",
              2375.5: "2,251–2,500", 2750.5: "2,501–3,000", 3500.5: "3,001–4,000", 4000.0: "4,000+"}
UTIL_LABELS = {"base_rent_includes_water_sewer": "Water / sewer", "base_rent_includes_natural_gas": "Natural gas",
               "base_rent_includes_electricity": "Electricity", "base_rent_includes_refuse_recycling": "Refuse / recycling"}
FEATURE_LABELS = {"tenancy_years": "Tenancy length", "tenancy_estimated": "Tenancy estimated from a range",
                  "past_occupancy": "Turnover in last 12 months", "bedrooms": "Bedrooms", "bathrooms": "Bathrooms",
                  "square_footage_midpoint": "Square footage", "property_age": "Building age",
                  "unit_count": "Units in building", "submission_year": "Reporting year", "latitude": "Latitude",
                  "longitude": "Longitude", "analysis_neighborhood": "Neighborhood",
                  "supervisor_district": "Supervisor district", **UTIL_LABELS}

st.set_page_config(page_title="SF Rent Estimator", page_icon="🏠", layout="wide")


@st.cache_resource
def load_models():
    card = json.loads((DATA / "model_card.json").read_text())
    model = joblib.load(DATA / "rent_model_lightgbm.joblib")
    q10, q90 = joblib.load(DATA / "rent_model_q10.joblib"), joblib.load(DATA / "rent_model_q90.joblib")
    explainer = shap.TreeExplainer(model.named_steps["model"])
    enc_names = list(model.named_steps["prep"].named_steps["columns"].get_feature_names_out())
    return card, model, q10, q90, explainer, enc_names


@st.cache_data
def load_tables():
    t = {name: pd.read_csv(DATA / f"{name}.csv") for name in [
        "ml_metrics", "ml_feature_importance", "ml_group_importance", "ml_scenarios", "ml_scenario_neighborhood_1br",
        "ml_new_lease_gap_by_tenancy", "ml_time_check", "ml_shap_sample", "typical_unit_by_bedrooms"]}
    t["profiles"] = pd.read_csv(DATA / "neighborhood_profiles.csv", dtype={"supervisor_district": str}).set_index("analysis_neighborhood")
    t["preds"] = pd.read_csv(DATA / "ml_test_predictions.csv")
    t["all_units"] = pd.read_csv(DATA / "rent_dashboard_data.csv",
                                 usecols=["analysis_neighborhood", "bedroom_count", "tenancy_years", "monthly_rent_midpoint"])
    return t


card, model, q10, q90, explainer, enc_names = load_models()
T = load_tables()
profiles, typical = T["profiles"], T["typical_unit_by_bedrooms"].set_index("bedrooms")
metrics = T["ml_metrics"].set_index("model")
best = card["best_model"]
new_lease = card["new_lease_setting"]
adjust = card.get("range_adjust_usd", 0.0)

# ----------------------------------------------------------------- sidebar inputs
st.sidebar.title("Describe the unit")
nbhd = st.sidebar.selectbox("Neighborhood", sorted(profiles.index), index=sorted(profiles.index).index("Mission")
                            if "Mission" in profiles.index else 0)
prof = profiles.loc[nbhd]
bed = st.sidebar.selectbox("Bedrooms", list(BED_LABELS), index=1, format_func=BED_LABELS.get)
typ_bath, typ_sqft = float(typical.loc[bed, "bathrooms"]), float(typical.loc[bed, "square_footage_midpoint"])
bath_keys = list(BATH_LABELS)
bath = st.sidebar.selectbox("Bathrooms", bath_keys, index=bath_keys.index(typ_bath) if typ_bath in bath_keys else 1,
                            format_func=BATH_LABELS.get, key=f"bath_{bed}")
sqft_keys = list(SQFT_BANDS)
nearest = min(sqft_keys, key=lambda k: abs(k - typ_sqft))
sqft = st.sidebar.selectbox("Size (sq ft)", sqft_keys, index=sqft_keys.index(nearest), format_func=SQFT_BANDS.get,
                            key=f"sqft_{bed}")

st.sidebar.subheader("Building")
year = st.sidebar.selectbox("Reporting year", [2026, 2025, 2024, 2023, 2022], index=0)
built_default = int(year - (prof["property_age"] if pd.notna(prof["property_age"]) else 100))
year_built = st.sidebar.slider("Year built", 1850, int(year), min(built_default, int(year)), key=f"built_{nbhd}")
units = st.sidebar.number_input("Residential units in the building", 1, 1500,
                                int(prof["unit_count"]) if pd.notna(prof["unit_count"]) else 10, key=f"units_{nbhd}")
st.sidebar.caption("Utilities included in the base rent")
utils = {u: st.sidebar.checkbox(lbl, value=bool(prof[u] >= 0.5), key=f"{u}_{nbhd}") for u, lbl in UTIL_LABELS.items()}

st.sidebar.subheader("Tenancy")
mode = st.sidebar.radio("Estimate for", ["New lease (tenant moving in now)", "Current tenant"])
if mode.startswith("Current"):
    tenancy = st.sidebar.slider("Years since the tenant moved in", 0, 60, 10)
    past_occ = st.sidebar.selectbox("Turnover in the last 12 months?", ["No", "Yes", "Unknown"])
else:
    tenancy, past_occ = 0, new_lease["past_occupancy"]


def make_row(tenancy_years, past_occupancy):
    row = {"bedrooms": float(bed), "bathrooms": float(bath), "square_footage_midpoint": float(sqft),
           "property_age": float(year - year_built), "tenancy_years": float(tenancy_years), "tenancy_estimated": 0.0,
           "unit_count": float(units), "submission_year": float(year), "latitude": float(prof["latitude"]),
           "longitude": float(prof["longitude"]), "past_occupancy": past_occupancy,
           "analysis_neighborhood": nbhd, "supervisor_district": str(prof["supervisor_district"])}
    row.update({u: float(v) for u, v in utils.items()})
    return pd.DataFrame([row])[FEATURES]


def estimate(frame):
    p = float(model.predict(frame)[0])
    lo = max(0.0, min(float(q10.predict(frame)[0]) - adjust, p))
    hi = max(float(q90.predict(frame)[0]) + adjust, p)
    return p, lo, hi


X_in = make_row(tenancy, past_occ)
pred, low, high = estimate(X_in)

# ----------------------------------------------------------------- header
st.title("San Francisco Rent Estimator")
st.caption(f"{best} model trained on 383,000 tenant-occupied units from the SF Rent Board Housing Inventory (2022–2026). "
           "Rents are reported in $250 bands; predictions are associations learned from the data, not appraisals.")

tab_est, tab_perf, tab_drivers, tab_market = st.tabs(
    ["Estimate", "How accurate is the model?", "What drives rent?", "Neighborhood market"])

# ----------------------------------------------------------------- Estimate
with tab_est:
    c1, c2, c3 = st.columns(3)
    c1.metric("Estimated monthly rent", f"${pred:,.0f}")
    c2.metric("Likely range (80%)", f"${low:,.0f} – ${high:,.0f}")
    if mode.startswith("Current"):
        p_new, _, _ = estimate(make_row(0, new_lease["past_occupancy"]))
        c3.metric("Same unit on a new lease", f"${p_new:,.0f}", f"{p_new - pred:+,.0f} vs current tenant",
                  delta_color="off")
    else:
        mae_test = metrics.loc[best, "Test MAE"]
        c3.metric("Typical model error", f"±${mae_test:,.0f}", "mean absolute error on unseen blocks", delta_color="off")
    if pred >= 6500:
        st.warning("Rents above $7,000 are recorded only as \"$7,000+\", so estimates near the top are capped and less reliable.")

    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Why this estimate?")
        Xt = model.named_steps["prep"].transform(X_in)
        sv = explainer(Xt).values[0]
        contrib = pd.Series(sv, index=[original_feature(n) for n in enc_names]).groupby(level=0).sum()
        ordered = contrib.reindex(contrib.abs().sort_values(ascending=False).index)
        top, rest = ordered.head(8), ordered.iloc[8:]
        contrib = pd.concat([pd.Series({f"{len(rest)} other features": rest.sum()}), top[::-1]])
        base = float(np.ravel(explainer.expected_value)[0])
        fig = go.Figure(go.Bar(x=contrib.values, y=[FEATURE_LABELS.get(i, i) for i in contrib.index], orientation="h",
                               marker_color=["#D55E00" if v > 0 else "#0072B2" for v in contrib.values],
                               text=[f"{v:+,.0f}" for v in contrib.values], textposition="outside", cliponaxis=False))
        span = max(abs(contrib.values).max(), 1) * 1.35
        fig.update_xaxes(range=[-span if contrib.min() < 0 else -span * 0.15, span if contrib.max() > 0 else span * 0.15])
        fig.update_layout(height=380, margin=dict(l=10, r=60, t=30, b=10), xaxis_title="Effect on the estimate (USD)",
                          title=f"Starting from the average prediction (${base:,.0f})")
        st.plotly_chart(fig, width="stretch")
        st.caption("Red pushes the estimate up, blue pushes it down (SHAP values for this unit). Effects are measured "
                   "against the average unit, so a feature close to its typical value (for example a ~10-year tenancy) "
                   "shows little effect even if it matters a lot for other units.")
    with right:
        st.subheader("Comparable units (actual rents)")
        A = T["all_units"]
        comp = A[(A["analysis_neighborhood"] == nbhd) & (A["bedroom_count"] == BED_DATA_LABELS[bed])]
        if mode.startswith("New"):
            comp = comp[comp["tenancy_years"] <= 1]
            label = "new tenancies (≤ 1 year)"
        else:
            comp = comp[(comp["tenancy_years"] - tenancy).abs() <= 5]
            label = f"tenancies of {max(0, tenancy - 5)}–{tenancy + 5} years"
        if len(comp) >= 10:
            fig = px.histogram(comp, x="monthly_rent_midpoint", nbins=25, color_discrete_sequence=["#9ECAE1"])
            fig.add_vline(x=pred, line_color="#D55E00", line_width=3, annotation_text="estimate")
            fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="Monthly rent (USD)",
                              yaxis_title="Units", title=f"{len(comp):,} units: {BED_LABELS[bed]} in {nbhd}, {label}")
            st.plotly_chart(fig, width="stretch")
            st.caption(f"Median actual rent of these units: ${comp['monthly_rent_midpoint'].median():,.0f}")
        else:
            st.info(f"Fewer than 10 comparable units ({len(comp)}) for this combination.")

    with st.expander("How to read this estimate"):
        st.markdown(
            f"""
* **New lease** sets tenancy to 0 and turnover to "{new_lease['past_occupancy']}", the most common value for new tenancies. On real new tenancies in the test set this mode has about the same error as the model overall.
* **Current tenant** estimates what a tenant who moved in *n* years ago is paying. Long tenancies are associated with much lower rents; this is a learned pattern, not proof of its cause.
* The **80% range** is calibrated on blocks the model did not see: about 8 in 10 actual rents fall inside it overall, fewer for very cheap or very expensive units.
* Location inputs (coordinates, district) use the neighborhood's typical values, because exact addresses are not in the data.
""")

# ----------------------------------------------------------------- Accuracy
with tab_perf:
    m = metrics.copy()
    show_cols = ["CV MAE", "Test MAE", "Test R2", "Within $500 %",
                 "MAE reduction vs Neighborhood × bedroom baseline %", "MAE reduction vs Linear Regression %"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Test MAE (unseen blocks)", f"${m.loc[best, 'Test MAE']:,.0f}")
    k2.metric("Test R²", f"{m.loc[best, 'Test R2']:.2f}")
    k3.metric("Within $500 of actual", f"{m.loc[best, 'Within $500 %']:.0f}%")
    k4.metric("80% range coverage", f"{card['range_80_coverage_pct']:.0f}%")
    order = list(m.index)
    fig = px.bar(m.reset_index(), x="model", y="Test MAE", text_auto=".0f", category_orders={"model": order},
                 color="model", color_discrete_sequence=["#D9D9D9", "#BDBDBD", "#969696", "#56B4E9", "#009E73", "#E69F00"])
    fig.update_layout(showlegend=False, height=360, title="Test MAE by model (lower is better)", yaxis_title="USD")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(m[show_cols].round({"CV MAE": 0, "Test MAE": 0, "Test R2": 2, "Within $500 %": 1,
                                  "MAE reduction vs Neighborhood × bedroom baseline %": 1,
                                  "MAE reduction vs Linear Regression %": 1}).rename(columns={"MAE reduction vs Neighborhood × bedroom baseline %": "% lower MAE than nbhd × bedroom median",
                                                      "MAE reduction vs Linear Regression %": "% lower MAE than Linear Regression"}),
                 width="stretch")

    P = T["preds"]
    a, b = st.columns(2)
    with a:
        edges = np.linspace(0, 7250, 30)
        counts, xe, ye = np.histogram2d(P["monthly_rent_midpoint"], P["predicted_rent"], bins=[edges, edges])
        z = np.where(counts > 0, np.log10(counts), np.nan).T          # log scale; empty squares left blank
        centers = (edges[:-1] + edges[1:]) / 2
        fig = go.Figure(go.Heatmap(
            x=centers, y=centers, z=z, colorscale=[[0, "#C6DBEF"], [1, "#08306B"]], zmin=0,
            colorbar=dict(title="Units", tickvals=[0, 1, 2, 3, 4], ticktext=["1", "10", "100", "1,000", "10,000"]),
            hovertemplate="Actual ≈ $%{x:,.0f}<br>Predicted ≈ $%{y:,.0f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[0, 7250], y=[0, 7250], mode="lines",
                                 line=dict(color="#D55E00", dash="dash", width=2), name="Perfect prediction"))
        fig.update_layout(height=420, title="Predicted vs actual (test set, log color scale)",
                          xaxis_title="Actual rent (USD)", yaxis_title="Predicted rent (USD)",
                          plot_bgcolor="#F7F7F7", legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")
    with b:
        P2 = P.assign(rent_level=pd.cut(P["monthly_rent_midpoint"], [0, 1000, 2000, 3000, 4000, 5000, 6999, 7001],
                                        labels=["<$1k", "$1–2k", "$2–3k", "$3–4k", "$4–5k", "$5–7k", "$7k+"]))
        g = P2.groupby("rent_level", observed=True)["abs_error"].mean().reset_index()
        fig = px.bar(g, x="rent_level", y="abs_error", text_auto=".0f", color_discrete_sequence=["#DD8452"])
        fig.update_layout(height=420, title="Error by actual rent level", xaxis_title="", yaxis_title="MAE (USD)")
        st.plotly_chart(fig, width="stretch")
    tc = T["ml_time_check"].set_index(T["ml_time_check"].columns[0])
    st.markdown(f"**Forecasting check:** a model trained only on 2022–2025 has MAE **${tc.iloc[1, 0]:,.0f}** on 2026 rows "
                f"of unseen blocks and underestimates them by **${tc.iloc[1, 1]:,.0f}** on average, so the model should be "
                f"retrained each year as rents change.")

# ----------------------------------------------------------------- Drivers
with tab_drivers:
    gi = T["ml_group_importance"].sort_values("MAE increase (USD)")
    fi = T["ml_feature_importance"].sort_values("permutation_mae_increase")
    a, b = st.columns(2)
    with a:
        fig = px.bar(gi, x="MAE increase (USD)", y="group", orientation="h", error_x="sd", color_discrete_sequence=["#0072B2"])
        fig.update_layout(height=380, title="Which kinds of information matter (grouped importance)",
                          xaxis_title="Increase in MAE when shuffled (USD)", yaxis_title="")
        st.plotly_chart(fig, width="stretch")
    with b:
        fig = px.bar(fi.assign(name=fi["feature"].map(lambda f: FEATURE_LABELS.get(f, f))), x="permutation_mae_increase",
                     y="name", orientation="h", color_discrete_sequence=["#009E73"])
        fig.update_layout(height=380, title="Individual features (permutation importance)",
                          xaxis_title="Increase in MAE when shuffled (USD)", yaxis_title="")
        st.plotly_chart(fig, width="stretch")

    st.subheader("What-if cases")
    sc = T["ml_scenarios"]
    case = st.selectbox("Change one factor (all others kept at real values for 5,000 test units)", sc["case"].unique())
    d = sc[sc["case"] == case]
    fig = px.line(d, x="value", y="median_predicted_rent", markers=True) if case not in ("unit type", "utilities") else \
        px.bar(d, x="value", y="median_predicted_rent", text_auto=",.0f")
    fig.update_layout(height=360, xaxis_title=case, yaxis_title="Median predicted rent (USD)")
    st.plotly_chart(fig, width="stretch")
    st.caption("These are what-ifs on patterns the model learned (associations), not causal effects.")

    sh = T["ml_shap_sample"]
    feat = st.selectbox("SHAP dependence for", ["tenancy_years", "square_footage_midpoint", "property_age", "unit_count",
                                                "latitude", "longitude"], format_func=lambda f: FEATURE_LABELS.get(f, f))
    fig = px.scatter(sh, x=feat, y=f"shap_{feat}", color="bedrooms", opacity=0.6, color_continuous_scale="Viridis")
    fig.add_hline(y=0, line_color="black")
    fig.update_layout(height=380, xaxis_title=FEATURE_LABELS.get(feat, feat), yaxis_title="Effect on prediction (USD)",
                      title="How the model's use of this feature changes with its value (2,000 test units)")
    st.plotly_chart(fig, width="stretch")

# ----------------------------------------------------------------- Market
with tab_market:
    nb = T["ml_scenario_neighborhood_1br"].sort_values("estimated new-lease 1BR rent")
    fig = go.Figure()
    fig.add_trace(go.Bar(x=nb["estimated new-lease 1BR rent"], y=nb["neighborhood"], orientation="h",
                         marker_color="#009E73", name="model estimate"))
    fig.add_trace(go.Scatter(x=nb["actual new 1BR tenancies (median)"], y=nb["neighborhood"], mode="markers",
                             marker=dict(color="black", size=8), name="actual new 1BR tenancies (median, n ≥ 20)"))
    fig.update_layout(height=900, title="New-lease one-bedroom (1 bath, 501–750 sq ft) by neighborhood",
                      xaxis_title="Monthly rent (USD)", legend=dict(orientation="h", y=-0.08))
    st.plotly_chart(fig, width="stretch")
    gap = T["ml_new_lease_gap_by_tenancy"]
    fig = go.Figure([go.Bar(name="Current rent (actual)", x=gap["tenancy_band"], y=gap["median current rent"], marker_color="#0072B2"),
                     go.Bar(name="New-lease estimate (model)", x=gap["tenancy_band"], y=gap["median new-lease estimate"], marker_color="#E69F00")])
    fig.update_layout(barmode="group", height=380, title="Current rent vs estimated new-lease rent, by tenancy (test set)",
                      xaxis_title="Tenancy (years)", yaxis_title="Median monthly rent (USD)")
    st.plotly_chart(fig, width="stretch")
    st.caption("The gap is a model estimate of what similar units rent for on new leases; some long tenancies may be "
               "in subsidized units that would not be re-let at market rent.")
