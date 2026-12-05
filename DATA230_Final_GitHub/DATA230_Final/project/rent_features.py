"""Feature lists and preprocessing shared by the ML notebook and the dashboards."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

UTILITIES = ["base_rent_includes_water_sewer", "base_rent_includes_natural_gas",
             "base_rent_includes_electricity", "base_rent_includes_refuse_recycling"]
IMPUTE_MEDIAN = ["property_age", "tenancy_years", "unit_count"]
COMPLETE_NUMERIC = ["bedrooms", "bathrooms", "tenancy_estimated", "submission_year", "latitude", "longitude"] + UTILITIES
CATEGORICAL = ["past_occupancy", "analysis_neighborhood", "supervisor_district"]
FEATURES = (["bedrooms", "bathrooms", "square_footage_midpoint", "property_age", "tenancy_years", "tenancy_estimated",
             "unit_count", "submission_year", "latitude", "longitude"] + UTILITIES + CATEGORICAL)
TARGET = "monthly_rent_midpoint"


class SqftByBedroomImputer(BaseEstimator, TransformerMixin):
    """Fill missing square footage with the training median for the same bedroom count, and add a flag."""

    def fit(self, X, y=None):
        self.medians_ = X.groupby("bedrooms")["square_footage_midpoint"].median()
        self.overall_ = X["square_footage_midpoint"].median()
        return self

    def transform(self, X):
        X = X.copy()
        missing = X["square_footage_midpoint"].isna()
        X["sqft_missing"] = missing.astype(float)
        X.loc[missing, "square_footage_midpoint"] = X.loc[missing, "bedrooms"].map(self.medians_).fillna(self.overall_)
        return X


class GroupMedianBaseline(BaseEstimator):
    """Predict the training median rent of units sharing the same values of `keys` (falls back to coarser keys)."""

    def __init__(self, keys=("bedrooms",)):
        self.keys = keys

    def fit(self, X, y):
        keys = list(self.keys)
        frame = X[keys].copy()
        frame["_y"] = np.asarray(y)
        self.levels_ = [frame.groupby(keys[:k])["_y"].median() for k in range(len(keys), 0, -1)]
        self.overall_ = float(np.median(y))
        return self

    def predict(self, X):
        keys = list(self.keys)
        pred = pd.Series(np.nan, index=X.index)
        for k, table in zip(range(len(keys), 0, -1), self.levels_):
            idx = pd.MultiIndex.from_frame(X[keys[:k]]) if k > 1 else X[keys[0]]
            fill = pd.Series(table.reindex(idx).to_numpy(), index=X.index)
            pred = pred.fillna(fill)
        return pred.fillna(self.overall_).to_numpy()


def make_preprocess():
    return Pipeline([
        ("sqft", SqftByBedroomImputer()),
        ("columns", ColumnTransformer([
            ("median_impute", SimpleImputer(strategy="median", add_indicator=True), IMPUTE_MEDIAN),
            ("numeric", "passthrough", COMPLETE_NUMERIC + ["square_footage_midpoint", "sqft_missing"]),
            ("categorical", OneHotEncoder(min_frequency=100, handle_unknown="infrequent_if_exist",
                                          sparse_output=False), CATEGORICAL),
        ])),
    ])


def original_feature(encoded_name):
    """Map an encoded column name back to one of the 17 features."""
    name = encoded_name.split("__", 1)[1]
    if name.startswith("missingindicator_"):
        return name.replace("missingindicator_", "")
    if name == "sqft_missing":
        return "square_footage_midpoint"
    for cat in CATEGORICAL:
        if name.startswith(cat + "_"):
            return cat
    return name


def readable_name(encoded_name):
    """Short label for plots."""
    name = encoded_name.split("__", 1)[1]
    name = name.replace("missingindicator_", "missing: ").replace("sqft_missing", "missing: square_footage")
    name = name.replace("analysis_neighborhood_", "nbhd: ").replace("supervisor_district_", "district: ")
    name = name.replace("past_occupancy_", "past occupancy: ").replace("base_rent_includes_", "incl. ")
    return name.replace("_infrequent_sklearn", " (infrequent)").replace("infrequent_sklearn", "(infrequent)")
