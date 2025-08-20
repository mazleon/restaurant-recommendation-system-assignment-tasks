from __future__ import annotations

import os
from typing import Optional, List

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from pathlib import Path
import pandas as pd

from src.recommender.model import Recommender, RecommenderConfig, load_default_recommender

app = FastAPI(title="Zomato Recommender API", version="1.0.0")

# Lazy global recommender
_recommender: Optional[Recommender] = None


class Recommendation(BaseModel):
    item_id: int
    name: str
    similarity: float
    location: Optional[str] = None
    cuisines: Optional[str] = None
    rate_num: Optional[float] = None
    cost_for_two: Optional[float] = None


class RecommendResponse(BaseModel):
    query: str
    top_k: int
    results: List[Recommendation]


def get_recommender() -> Recommender:
    global _recommender
    if _recommender is None:
        _recommender = load_default_recommender()
    return _recommender


@app.get("/health")
async def health():
    rec = get_recommender()
    return {
        "status": "ok",
        "items": len(rec.items),
        "features_shape": list(rec.X.shape),
    }


@app.get("/recommend", response_model=RecommendResponse)
async def recommend(
    name: str = Query(..., description="Restaurant name to search for"),
    top_k: int = Query(10, ge=1, le=50),
    location: Optional[str] = Query(None),
    min_rate: Optional[float] = Query(None, ge=0.0, le=5.0),
    max_cost: Optional[float] = Query(None, ge=0.0),
):
    rec = get_recommender()
    try:
        df = rec.recommend_by_name(
            name=name,
            top_k=top_k,
            filters={
                "location": location,
                "min_rate": min_rate,
                "max_cost": max_cost,
            },
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    cols = [c for c in ["_item_id", "name", "similarity", "location", "cuisines", "rate_num", "cost_for_two"] if c in df.columns]
    out = df[cols].rename(columns={"_item_id": "item_id"})

    return RecommendResponse(
        query=name,
        top_k=top_k,
        results=[Recommendation(**row._asdict()) for row in out.itertuples(index=False)],
    )


# Uvicorn entrypoint (useful for `python -m src.api.main`)
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=False)
