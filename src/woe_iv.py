"""Train-only Weight of Evidence encoding and Information Value ranking."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class WoeIVEncoder:
    """Unsupervised bin boundaries plus supervised WoE learned from train only."""
    n_bins: int = 10
    min_iv: float = 0.01
    max_features: int | None = None
    smoothing: float = 0.5
    bin_edges_: dict[str, list[float]] = field(default_factory=dict, init=False)
    category_maps_: dict[str, dict[str, str]] = field(default_factory=dict, init=False)
    woe_maps_: dict[str, dict[str, float]] = field(default_factory=dict, init=False)
    iv_: dict[str, float] = field(default_factory=dict, init=False)
    features_: list[str] = field(default_factory=list, init=False)
    columns_: list[str] = field(default_factory=list, init=False)

    def _bucket_train(self, x: pd.Series, name: str) -> pd.Series:
        values = pd.to_numeric(x, errors="coerce")
        finite = values.dropna()
        if finite.nunique() < 2:
            edges = [-np.inf, np.inf]
        else:
            quantiles = np.unique(np.nanquantile(finite, np.linspace(0, 1, self.n_bins + 1)))
            inner = quantiles[1:-1].tolist()
            edges = [-np.inf, *inner, np.inf]
        self.bin_edges_[name] = edges
        return pd.cut(values, bins=edges, include_lowest=True, duplicates="drop").astype("string").fillna("__MISSING__")

    def _bucket_transform(self, x: pd.Series, name: str) -> pd.Series:
        if name in self.bin_edges_:
            return pd.cut(pd.to_numeric(x, errors="coerce"), bins=self.bin_edges_[name],
                          include_lowest=True, duplicates="drop").astype("string").fillna("__MISSING__")
        mapping = self.category_maps_[name]
        text = x.astype("string").fillna("__MISSING__")
        return text.map(mapping).fillna("__OTHER__")

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "WoeIVEncoder":
        if len(X) != len(y):
            raise ValueError("X and y must have the same number of rows")
        target = pd.Series(y, index=X.index).astype(int)
        if target.nunique() != 2:
            raise ValueError("WoE fitting requires both target classes")
        self.columns_ = list(X.columns)
        self.bin_edges_.clear(); self.category_maps_.clear(); self.woe_maps_.clear(); self.iv_.clear()
        total_good = int((target == 0).sum())
        total_bad = int((target == 1).sum())
        for col in self.columns_:
            series = X[col]
            numeric = pd.api.types.is_numeric_dtype(series) or pd.to_numeric(series, errors="coerce").notna().mean() > .95
            if numeric:
                buckets = self._bucket_train(series, col)
            else:
                text = series.astype("string").fillna("__MISSING__")
                counts = text.value_counts()
                rare = set(counts[counts < max(20, int(len(X) * .005))].index.astype(str))
                self.category_maps_[col] = {str(v): ("__OTHER__" if str(v) in rare else str(v)) for v in counts.index}
                buckets = text.map(self.category_maps_[col]).fillna("__OTHER__")
            table = pd.DataFrame({"bucket": buckets.astype(str), "y": target.to_numpy()})
            counts = table.groupby("bucket", observed=True)["y"].agg(["count", "sum"])
            bad_dist = (counts["sum"] + self.smoothing) / (total_bad + self.smoothing * len(counts))
            good_dist = (counts["count"] - counts["sum"] + self.smoothing) / (total_good + self.smoothing * len(counts))
            woe = np.log(bad_dist / good_dist)
            self.woe_maps_[col] = woe.to_dict()
            self.iv_[col] = float(((bad_dist - good_dist) * woe).sum())
        ranked = sorted((c for c in self.columns_ if self.iv_[c] >= self.min_iv), key=self.iv_.get, reverse=True)
        self.features_ = ranked[:self.max_features] if self.max_features else ranked
        if not self.features_:
            self.features_ = sorted(self.columns_, key=self.iv_.get, reverse=True)[:min(5, len(self.columns_))]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.woe_maps_:
            raise RuntimeError("WoeIVEncoder must be fit before transform")
        missing = set(self.columns_).difference(X.columns)
        if missing:
            raise ValueError(f"Transform data missing fitted columns: {sorted(missing)}")
        result = {}
        for col in self.features_:
            buckets = self._bucket_transform(X[col], col).astype(str)
            result[col] = buckets.map(self.woe_maps_[col]).fillna(0.0).astype(float)
        return pd.DataFrame(result, index=X.index)

    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    def get_iv_table(self) -> pd.DataFrame:
        return pd.DataFrame({"feature": list(self.iv_), "iv": list(self.iv_.values())}).sort_values("iv", ascending=False).reset_index(drop=True)
