import streamlit as st
import pandas as pd

from src.recommender.model import load_default_recommender

st.set_page_config(page_title="Zomato Recommender", layout="wide")

@st.cache_resource
def get_recommender():
    return load_default_recommender()

rec = get_recommender()

st.title("🍽️ Zomato Restaurant Recommender")

col1, col2 = st.columns([2, 1])
with col1:
    name = st.text_input("Restaurant name", placeholder="e.g., Empire Restaurant")
with col2:
    top_k = st.number_input("Top K", min_value=1, max_value=50, value=10, step=1)

with st.expander("Filters", expanded=False):
    fcol1, fcol2, fcol3 = st.columns(3)
    with fcol1:
        location = st.text_input("Location (exact match)", value="")
    with fcol2:
        min_rate = st.slider("Min Rating", 0.0, 5.0, 0.0, 0.1)
    with fcol3:
        max_cost = st.number_input("Max Cost for Two", min_value=0.0, value=0.0, step=50.0, help="0 means no limit")

run = st.button("Recommend", type="primary")

if run:
    if not name.strip():
        st.warning("Please enter a restaurant name.")
    else:
        filters = {
            "location": location.strip() or None,
            "min_rate": min_rate if min_rate > 0 else None,
            "max_cost": max_cost if max_cost > 0 else None,
        }
        try:
            df = rec.recommend_by_name(name=name, top_k=top_k, filters=filters)
            show_cols = [c for c in ["name", "similarity", "location", "cuisines", "rate_num", "cost_for_two"] if c in df.columns]
            st.success(f"Found {len(df)} recommendations for '{name}'.")
            st.dataframe(df[show_cols].reset_index(drop=True), use_container_width=True)
        except ValueError as e:
            st.error(str(e))

st.caption("Model artifacts loaded from src/outputs. Run 02_feature_engineering.ipynb if artifacts are missing.")
