from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Dict, Any

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize


@dataclass
class RecommenderConfig:
    out_dir: Path
    items_filename: str = "items.csv"
    features_filename: str = "features_csr.joblib"
    feature_info_filename: str = "feature_info.joblib"


class Recommender:
    """
    Content-based recommender that uses a precomputed feature matrix and an items catalog.

    Expects artifacts created by `02_feature_engineering.ipynb` in `out_dir`:
      - items.csv               (must include `_item_id`, `name`, optional `cuisines`, `location`, etc.)
      - features_csr.joblib     (scipy CSR matrix aligned by `_item_id`)
      - feature_info.joblib     (optional metadata; handled with fallback)
    """

    def __init__(self, config: RecommenderConfig):
        self.config = config
        self.items = pd.read_csv(config.out_dir / config.items_filename)
        self.X = joblib.load(config.out_dir / config.features_filename)

        # Optional metadata
        feature_info_path = config.out_dir / config.feature_info_filename
        if feature_info_path.exists():
            self.feature_info = joblib.load(feature_info_path)
        else:
            self.feature_info = {
                "note": "feature_info.joblib missing — run 02_feature_engineering.ipynb to generate.",
                "total_features": self.X.shape[1],
            }

        # Normalize once for cosine similarity via dot product
        self.X_norm = normalize(self.X, norm="l2")

        # Index lookups
        # Assume `_item_id` corresponds to row index in X; build helper maps
        if "_item_id" not in self.items.columns:
            # Fall back to the row index as id
            self.items["_item_id"] = np.arange(len(self.items))
        self._name_key = self.items.get("name", pd.Series(["" for _ in range(len(self.items))]))
        self.items["_name_lc"] = self._name_key.astype(str).str.strip().str.lower()
        self._name_to_id = (
            self.items.groupby("_name_lc")["_item_id"].first().to_dict()
        )

    def _similar_items(self, item_id: int, top_k: int = 10, exclude_self: bool = True) -> List[int]:
        q = self.X_norm[item_id]
        sims = (self.X_norm @ q.T).toarray().ravel()
        if exclude_self:
            sims[item_id] = -1
        # Get top_k sorted indices by similarity
        top_idx = np.argpartition(-sims, range(min(top_k, len(sims))))[:top_k]
        # Sort by score desc
        top_idx = top_idx[np.argsort(-sims[top_idx])]
        return top_idx.tolist()

    def recommend_by_id(
        self,
        item_id: int,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
        dedupe_by: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Return top-K similar items for a given internal `_item_id`.
        Optional filters: e.g., {"location": "Indiranagar", "min_rate": 3.5}
        """
        candidate_ids = self._similar_items(item_id, top_k=top_k * 5)  # fetch extra before filtering
        df = self.items[self.items["_item_id"].isin(candidate_ids)].copy()

        # Apply simple filters
        if filters:
            if "location" in filters and "location" in df.columns and filters["location"]:
                df = df[df["location"].astype(str).str.lower() == str(filters["location"]).lower()]
            if "min_rate" in filters and "rate_num" in df.columns and filters["min_rate"] is not None:
                df = df[df["rate_num"] >= float(filters["min_rate"])]
            if "max_cost" in filters and "cost_for_two" in df.columns and filters["max_cost"] is not None:
                df = df[df["cost_for_two"] <= float(filters["max_cost"])]

        # Reattach similarity scores
        q = self.X_norm[item_id]
        sims = (self.X_norm @ q.T).toarray().ravel()
        df["similarity"] = df["_item_id"].map(lambda i: sims[int(i)])

        # Optionally de-duplicate by columns (e.g., same brand/location rows)
        if dedupe_by is None:
            # Default: collapse exact same name+location entries to the best-scored one
            dedupe_by = [c for c in ["name", "location"] if c in df.columns]
        if dedupe_by:
            df = (
                df.sort_values("similarity", ascending=False)
                  .drop_duplicates(subset=dedupe_by, keep="first")
            )

        df = df.sort_values("similarity", ascending=False).head(top_k)
        return df

    def recommend_by_name(
        self,
        name: str,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
        dedupe_by: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        key = str(name).strip().lower()
        if key not in self._name_to_id:
            raise ValueError(f"Restaurant not found: {name}")
        item_id = int(self._name_to_id[key])
        return self.recommend_by_id(item_id, top_k=top_k, filters=filters, dedupe_by=dedupe_by)


def load_default_recommender() -> Recommender:
    # Default paths matching the repo
    out_dir = Path(r"d:\RnD\zomato\src\outputs") if Path(r"d:\RnD\zomato\src\outputs").exists() else Path("src/outputs")
    cfg = RecommenderConfig(out_dir=out_dir)
    return Recommender(cfg)
