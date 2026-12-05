"""Final presentation charts, drawn from the FINAL run's output files only."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.colors import LinearSegmentedColormap

R = Path(sys.argv[1]); D = Path(sys.argv[2]); OUT = Path(sys.argv[3]); OUT.mkdir(exist_ok=True)
NAVY, TEAL, ORANGE, GREY, LIGHT = "#1B2F45", "#2A9D8F", "#E07B39", "#8A97A6", "#DCE3EA"
BLUE, RED = "#1E88E5", "#FF0D57"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.family": "DejaVu Sans",
    "font.size": 12, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#E6E9ED",
    "axes.axisbelow": True, "legend.frameon": False, "text.parse_math": False})
dollar = mtick.FuncFormatter(lambda v, _: f"−${-v:,.0f}" if v < 0 else f"${v:,.0f}")
kdollar = mtick.FuncFormatter(lambda v, _: f"${v/1000:,.0f}k" if v else "$0")
def save(fig, name): fig.savefig(OUT / f"{name}.png", facecolor="white"); plt.close(fig)

card = json.load(open(R / "model_card.json")); met = pd.read_csv(R / "ml_metrics.csv").set_index("model")
pred = pd.read_csv(R / "ml_test_predictions.csv"); shap = pd.read_csv(R / "ml_shap_sample.csv")
grp = pd.read_csv(R / "ml_group_importance.csv"); fimp = pd.read_csv(R / "ml_feature_importance.csv")
gap = pd.read_csv(R / "ml_new_lease_gap_by_tenancy.csv"); tc = pd.read_csv(R / "ml_time_check.csv", index_col=0)
units = pd.read_csv(D / "rent_dashboard_data.csv", usecols=["monthly_rent_midpoint", "tenancy_years", "square_footage_midpoint"])
S = {}
LBL = {"tenancy_years": "Tenancy (years)", "bedrooms": "Bedrooms", "square_footage_midpoint": "Square footage",
       "latitude": "Latitude", "longitude": "Longitude", "bathrooms": "Bathrooms", "property_age": "Building age",
       "unit_count": "Units in building", "submission_year": "Reporting year", "past_occupancy": "Recent turnover",
       "analysis_neighborhood": "Neighborhood", "supervisor_district": "Supervisor district",
       "base_rent_includes_water_sewer": "Water included", "base_rent_includes_natural_gas": "Gas included",
       "base_rent_includes_electricity": "Electricity included", "base_rent_includes_refuse_recycling": "Refuse included",
       "tenancy_estimated": "Tenancy estimated"}

# R1 cleaning funnel --------------------------------------------------------------------------
steps = [("Raw records", 551551), ("Tenant-occupied units", 484805), ("Rent reported", 482910),
         ("Rent above $0", 479853), ("Readable bedrooms, baths, area", 478782)]
fig, ax = plt.subplots(figsize=(9, 4.2))
lab, val = zip(*steps)
b = ax.barh(lab[::-1], val[::-1], color=([NAVY] + [GREY] * 3 + [TEAL])[::-1])
ax.bar_label(b, labels=[f"{v:,}" for v in val[::-1]], padding=5, fontsize=11)
ax.set_xlim(0, 640000); ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v/1000:,.0f}k"))
ax.set_xlabel("Records"); ax.grid(axis="y", visible=False)
save(fig, "R1_funnel")

# R2 EDA signals that shaped the model: tenancy and size ------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"wspace": 0.28})
tb = pd.cut(units.tenancy_years, [-0.1, 1, 3, 5, 10, 20, 200], labels=["≤1", "1–3", "3–5", "5–10", "10–20", "20+"])
tm = units.groupby(tb, observed=True).monthly_rent_midpoint.agg(["median", "size"])
b = axes[0].bar(tm.index.astype(str), tm["median"], color=[TEAL] * 4 + [ORANGE] * 2)
axes[0].bar_label(b, labels=[f"${v:,.0f}" for v in tm["median"]], padding=3, fontsize=10)
axes[0].set_title("Median rent by tenancy length"); axes[0].set_xlabel("Years the current tenant has lived there")
axes[0].set_ylabel("Median monthly rent"); axes[0].yaxis.set_major_formatter(dollar); axes[0].set_ylim(0, 3500)
axes[0].grid(axis="x", visible=False)
sb = pd.cut(units.square_footage_midpoint, [0, 500, 1000, 1500, 2000, 1e9], labels=["≤500", "501–1k", "1k–1.5k", "1.5k–2k", "2k+"])
sm = units.groupby(sb, observed=True).monthly_rent_midpoint.median()
b = axes[1].bar(sm.index.astype(str), sm.values, color=NAVY)
axes[1].bar_label(b, labels=[f"${v:,.0f}" for v in sm.values], padding=3, fontsize=10)
axes[1].set_title("Median rent by unit size"); axes[1].set_xlabel("Square feet"); axes[1].yaxis.set_major_formatter(dollar)
axes[1].set_ylim(0, 6800); axes[1].grid(axis="x", visible=False)
save(fig, "R2_eda_signals")
S["tenancy_medians"] = tm["median"].to_dict(); S["size_medians"] = sm.to_dict()

# M1 model comparison --------------------------------------------------------------------------------
order = ["Median baseline", "Bedroom median baseline", "Neighborhood × bedroom baseline", "Linear Regression", "Random Forest", "LightGBM"]
m = met.loc[order]
fig, ax = plt.subplots(figsize=(10.5, 4.8))
cols = [GREY] * 3 + [TEAL, TEAL, ORANGE]
ax.barh(m.index[::-1], m["Test MAE"][::-1], color=cols[::-1], xerr=m["CV MAE sd"][::-1], error_kw=dict(ecolor=NAVY, capsize=3))
for i, (mae, r2) in enumerate(zip(m["Test MAE"][::-1], m["Test R2"][::-1])):
    ax.text(mae + 40, i, f"${mae:,.0f}   R² {r2:.2f}", va="center", fontsize=10.5)
ax.set_xlim(0, 1350); ax.xaxis.set_major_formatter(dollar)
ax.set_xlabel("Test MAE: average error on unseen blocks (lower is better); bar = CV spread")
ax.grid(axis="y", visible=False); save(fig, "M1_model_comparison")

# M2 predicted vs actual + error by rent level -------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5), gridspec_kw={"width_ratios": [1, 1.05], "wspace": 0.3})
hb = axes[0].hexbin(pred.monthly_rent_midpoint, pred.predicted_rent, gridsize=38, cmap="YlGnBu", mincnt=3, bins="log")
axes[0].plot([0, 7200], [0, 7200], "--", color=ORANGE, lw=2, label="Perfect prediction")
axes[0].set_xlim(0, 7300); axes[0].set_ylim(0, 7300)
axes[0].xaxis.set_major_formatter(kdollar); axes[0].yaxis.set_major_formatter(kdollar)
axes[0].set_xlabel("Actual rent"); axes[0].set_ylabel("Predicted rent"); axes[0].set_title("Predicted vs actual (95,795 test units)")
axes[0].legend(loc="upper left", fontsize=10)
cb = fig.colorbar(hb, ax=axes[0], shrink=0.8); cb.set_label("Units (log)"); cb.ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v:,.0f}"))
bands = pd.cut(pred.monthly_rent_midpoint, [0, 1500, 2500, 3500, 5000, 6999, 8000], labels=["< $1.5k", "$1.5–2.5k", "$2.5–3.5k", "$3.5–5k", "$5–7k", "$7k+ cap"])
bb = pred.groupby(bands, observed=True).agg(bias=("error", "mean"), mae=("abs_error", "mean"), n=("error", "size"))
b = axes[1].bar(bb.index.astype(str), bb.bias, color=[BLUE if v < 0 else RED for v in bb.bias])
axes[1].bar_label(b, labels=[f"{v:+,.0f}" for v in bb.bias], padding=3, fontsize=9.5)
axes[1].axhline(0, color=GREY, lw=1); axes[1].set_ylim(bb.bias.min() * 1.35, bb.bias.max() * 1.25)
axes[1].set_xticks(range(len(bb)), [f"{l}\nn={n:,}" for l, n in zip(bb.index.astype(str), bb.n)], fontsize=9)
axes[1].yaxis.set_major_formatter(dollar); axes[1].set_ylabel("Mean error (actual − predicted)")
axes[1].set_title("Bias by actual rent level"); axes[1].grid(axis="x", visible=False)
save(fig, "M2_pred_vs_actual")
S["bias_bands"] = bb.round(0).reset_index().astype(str).to_dict("records")

# M3 80% prediction range ----------------------------------------------------------------------------------
inside = (pred.monthly_rent_midpoint >= pred.pred_low_80) & (pred.monthly_rent_midpoint <= pred.pred_high_80)
width = pred.pred_high_80 - pred.pred_low_80
cov = inside.groupby(bands, observed=True).mean() * 100
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.25})
show = pred.sample(45, random_state=3).sort_values("predicted_rent").reset_index(drop=True)
ok = (show.monthly_rent_midpoint >= show.pred_low_80) & (show.monthly_rent_midpoint <= show.pred_high_80)
axes[0].vlines(show.index, show.pred_low_80, show.pred_high_80, color=LIGHT, lw=6, label="80% range")
axes[0].scatter(show.index, show.predicted_rent, color=NAVY, s=14, zorder=3, label="Prediction")
axes[0].scatter(show.index[ok], show.monthly_rent_midpoint[ok], color=TEAL, marker="x", s=28, zorder=4, label="Actual (inside)")
axes[0].scatter(show.index[~ok], show.monthly_rent_midpoint[~ok], color=RED, marker="x", s=28, zorder=4, label="Actual (outside)")
axes[0].set_xticks([]); axes[0].set_xlabel("45 random test units, sorted by prediction"); axes[0].yaxis.set_major_formatter(kdollar)
axes[0].set_ylabel("Monthly rent"); axes[0].legend(loc="upper left", fontsize=9, ncol=2); axes[0].set_title("Every estimate comes with a range")
b = axes[1].bar(cov.index.astype(str), cov.values, color=[TEAL if 70 <= v <= 90 else ORANGE for v in cov.values])
axes[1].bar_label(b, labels=[f"{v:.0f}%" for v in cov.values], padding=3, fontsize=9.5)
axes[1].axhline(80, color=NAVY, ls="--", lw=1.2); axes[1].text(5.45, 82, "target 80%", ha="right", fontsize=9, color=NAVY)
axes[1].set_ylim(0, 105); axes[1].set_ylabel("Actual rent inside range (%)"); axes[1].tick_params(axis="x", labelsize=9, rotation=20)
axes[1].set_title("Coverage by rent level"); axes[1].grid(axis="x", visible=False)
save(fig, "M3_prediction_range")
S["coverage"] = round(inside.mean() * 100, 1); S["width_median"] = float(width.median()); S["cov_bands"] = cov.round(0).to_dict()

# M4 grouped + individual importance ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"wspace": 0.55})
g = grp.sort_values("MAE increase (USD)")
b = axes[0].barh(g.group, g["MAE increase (USD)"], xerr=g.sd, color=[ORANGE if x == "Tenancy" else TEAL for x in g.group], error_kw=dict(ecolor=NAVY))
axes[0].bar_label(b, labels=[f"+${v:,.0f}" for v in g["MAE increase (USD)"]], padding=5, fontsize=10)
axes[0].set_xlim(0, 600); axes[0].set_title("By kind of information"); axes[0].set_xlabel("Increase in error when shuffled (USD)")
axes[0].grid(axis="y", visible=False)
f = fimp.sort_values("permutation_mae_increase", ascending=False).head(10).iloc[::-1]
b = axes[1].barh([LBL.get(x, x) for x in f.feature], f.permutation_mae_increase, xerr=f.permutation_sd,
                 color=[ORANGE if x == "tenancy_years" else TEAL for x in f.feature], error_kw=dict(ecolor=NAVY))
axes[1].bar_label(b, labels=[f"+${v:,.0f}" for v in f.permutation_mae_increase], padding=5, fontsize=10)
axes[1].set_xlim(0, 310); axes[1].set_title("Top 10 single features"); axes[1].set_xlabel("Increase in error when shuffled (USD)")
axes[1].grid(axis="y", visible=False)
save(fig, "M4_importance")

# M5 SHAP summary ----------------------------------------------------------------------------------------
sc = [c for c in shap.columns if c.startswith("shap_")]
mean_abs = shap[sc].abs().mean().sort_values(ascending=False)
top = [c for c in mean_abs.index[:12]][::-1]
cmap = LinearSegmentedColormap.from_list("s", [BLUE, "#A35BB0", RED]); rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(10.5, 6.2))
for i, c in enumerate(top):
    f = c[5:]; xv = pd.to_numeric(shap[f], errors="coerce")
    col = xv.rank(pct=True).fillna(0.5) if xv.notna().mean() > 0.5 else pd.Series(0.5, index=shap.index)
    sct = ax.scatter(shap[c], i + rng.uniform(-0.32, 0.32, len(shap)), c=col, cmap=cmap, vmin=0, vmax=1, s=6, alpha=0.6, linewidths=0)
ax.set_yticks(range(len(top)), [LBL.get(c[5:], c[5:]) for c in top]); ax.axvline(0, color=GREY, lw=1)
ax.set_xlabel("SHAP value: effect on one unit's predicted rent (USD)"); ax.xaxis.set_major_formatter(dollar)
cb = fig.colorbar(sct, ax=ax, ticks=[0, 1], shrink=0.7); cb.ax.set_yticklabels(["Low", "High"]); cb.set_label("Feature value")
ax.grid(axis="y", visible=False); save(fig, "M5_shap_summary")
S["shap_mean_abs_top"] = mean_abs.head(6).round(0).to_dict()

# M6 SHAP dependence: tenancy and size ---------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"wspace": 0.25})
t = pd.to_numeric(shap.tenancy_years, errors="coerce")
axes[0].scatter(t + rng.uniform(-0.3, 0.3, len(t)), shap.shap_tenancy_years, s=7, alpha=0.4, color=TEAL)
tmn = shap.shap_tenancy_years.groupby(pd.cut(t, [-0.1, 1, 3, 5, 10, 15, 20, 30, 80]), observed=True).mean()
axes[0].plot([iv.mid for iv in tmn.index], tmn.values, "o-", color=NAVY, lw=2, label="Average effect")
axes[0].axhline(0, color=GREY, lw=1); axes[0].set_xlim(-1, 50); axes[0].set_xlabel("Tenancy (years)")
axes[0].set_ylabel("Effect on predicted rent (USD)"); axes[0].yaxis.set_major_formatter(dollar); axes[0].set_title("Tenancy length"); axes[0].legend()
q = pd.to_numeric(shap.square_footage_midpoint, errors="coerce"); bd = pd.to_numeric(shap.bedrooms, errors="coerce")
s2 = axes[1].scatter(q + rng.uniform(-60, 60, len(q)), shap.shap_square_footage_midpoint, c=bd, cmap="viridis", s=7, alpha=0.6)
axes[1].axhline(0, color=GREY, lw=1); axes[1].set_xlim(0, 3300); axes[1].set_xlabel("Square footage (range midpoint)")
axes[1].yaxis.set_major_formatter(dollar); axes[1].set_title("Unit size"); cb = fig.colorbar(s2, ax=axes[1]); cb.set_label("Bedrooms")
save(fig, "M6_shap_dependence")
S["tenancy_shap"] = {str(k): v for k, v in tmn.round(0).items()}
S["sqft_shap"] = shap.shap_square_footage_midpoint.groupby(q).mean().round(0).to_dict()

# M7 tenancy gap -----------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 4.8)); x = np.arange(len(gap))
ax.bar(x - 0.2, gap["median current rent"], 0.4, color=NAVY, label="Current rent (actual)")
ax.bar(x + 0.2, gap["median new-lease estimate"], 0.4, color=ORANGE, label="Same unit, new lease (model)")
for i, r in gap.iterrows():
    ax.text(i, max(r["median current rent"], r["median new-lease estimate"]) + 90, f"gap ${r['median gap']:,.0f}", ha="center", fontsize=10, color=NAVY)
ax.set_xticks(x, [f"{b}\nn={n:,}" for b, n in zip(gap.tenancy_band, gap.units)], fontsize=10)
ax.set_xlabel("Tenancy (years)"); ax.set_ylabel("Median monthly rent"); ax.yaxis.set_major_formatter(dollar); ax.set_ylim(0, 4300)
ax.legend(loc="upper left", ncol=2); ax.grid(axis="x", visible=False); save(fig, "M7_tenancy_gap")

# M8 robustness: forward check + MAE by neighborhood -----------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5), gridspec_kw={"width_ratios": [0.75, 1.25], "wspace": 0.45})
lab = ["Trained on\nall years", "Trained on\n2022–2025 only"]; v = tc["MAE on 2026 test rows"].values; bias = tc["mean error (actual − predicted)"].values
b = axes[0].bar(lab, v, color=[TEAL, ORANGE], width=0.55)
axes[0].bar_label(b, labels=[f"${a:,.0f}\nbias {round(c):+,d}" if round(c) else f"${a:,.0f}\nbias $0" for a, c in zip(v, bias)], padding=3, fontsize=10)
axes[0].set_ylim(0, 560); axes[0].set_ylabel("MAE on 2026 test units"); axes[0].yaxis.set_major_formatter(dollar)
axes[0].set_title("Predicting a future year"); axes[0].grid(axis="x", visible=False)
nb = pred.groupby("analysis_neighborhood").agg(mae=("abs_error", "mean"), n=("abs_error", "size")).query("n >= 300").sort_values("mae")
sel = pd.concat([nb.head(6), nb.tail(6)]).iloc[::-1]
axes[1].barh(sel.index, sel.mae, color=[ORANGE] * 6 + [TEAL] * 6)
for i, (mv, n) in enumerate(zip(sel.mae, sel.n)): axes[1].text(mv + 8, i, f"${mv:,.0f}  (n={n:,})", va="center", fontsize=9)
axes[1].axhline(5.5, color=GREY, lw=1, ls=":"); axes[1].set_xlim(0, sel.mae.max() * 1.35); axes[1].xaxis.set_major_formatter(dollar)
axes[1].set_xlabel("MAE (test units)"); axes[1].set_title("Least and most accurate neighborhoods"); axes[1].grid(axis="y", visible=False)
axes[1].tick_params(axis="y", labelsize=10)
save(fig, "M8_robustness")
S["nb_best"] = nb.head(3).round(0).reset_index().to_dict("records"); S["nb_worst"] = nb.tail(3).round(0).reset_index().to_dict("records")
json.dump(S, open(OUT / "stats.json", "w"), indent=1, default=str)
print(sorted(p.name for p in OUT.glob("*.png")))
