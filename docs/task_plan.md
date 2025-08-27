# Execution Task Plan — Intelligent Restaurant Recommendation System

This plan translates `docs/bonus_task.md` and the assignment requirements into concrete, actionable tasks with deliverables, owners, and acceptance criteria.

## 0. Scope & Objectives
- Build a content-based restaurant recommender over Zomato Bengaluru (~12k rows).
- Provide four notebooks, an API, and an interactive UI.
- Package with Docker; provide reproducible artifacts.

## 1. Deliverables
- Notebooks (`src/notebooks/`):
  - 01_eda.ipynb
  - 02_feature_engineering.ipynb
  - 03_model_training.ipynb
  - 04_evaluation.ipynb
- API service: `src/api/main.py` (FastAPI, `/recommend`, `/health`).
- UI: `src/app/streamlit_app.py` (interactive search & filters).
- Artifacts: `src/outputs/items.csv`, `features_csr.joblib`, `feature_info.joblib`.
- Docs: `README.md`, this plan `docs/task_plan.md`.
- Ops: `Dockerfile`, `docker-compose.yml`, `requirements.txt`.

## 2. Work Breakdown Structure (WBS)

### Phase A — Data & EDA
- A1: Data ingestion to `src/data/zomato.csv`; schema sanity checks.
- A2: EDA visuals: missingness, distributions, top categories, correlations.
- A3: Insights: cuisine/location patterns; rating vs cost; votes distribution.
- Output: `01_eda.ipynb` with plots and bullets of insights.

### Phase B — Feature Engineering
- B1: Clean fields: `rate` to numeric (`rate_num`), `approx_cost` to numeric (`cost_for_two`).
- B2: Text document assembly: `cuisines + rest_type + dish_liked` (fallbacks when missing).
- B3: Vectorization: TF‑IDF for text; One‑Hot for categorical; scaled numerics.
- B4: Build sparse CSR feature matrix X aligned to `_item_id`.
- B5: Persist artifacts: `items.csv`, `features_csr.joblib`, `feature_info.joblib`.
- Output: `02_feature_engineering.ipynb` and artifacts in `src/outputs/`.

### Phase C — Model & Retrieval
- C1: Implement cosine similarity retrieval with L2 normalization.
- C2: Recommendation API in notebook: `recommend(name, top_k)` for demo.
- C3: Add de‑duplication by `name, location` and filtering by `min_rate`, `max_cost`, `location`.
- Output: `03_model_training.ipynb` with function definitions and examples.

### Phase D — Evaluation
- D1: Define offline relevance (e.g., same cuisine overlap + location proximity heuristic).
- D2: Metrics: Precision@K, Recall@K, NDCG@K.
- D3: Sensitivity analysis across K and filters.
- Output: `04_evaluation.ipynb` with metric tables/plots and conclusions.

### Phase E — API & UI Integration
- E1: Wire artifacts to `src/recommender/model.py`.
- E2: FastAPI endpoints: `/health`, `/recommend` with query params.
- E3: Streamlit UI: name input, Top‑K, filters, tabular results.
- E4: Smoke tests against known names (Truffles, Meghana Foods, Empire Restaurant, Toit, Onesta).
- Output: Running services via Docker Compose.

### Phase F — Packaging & Ops
- F1: Update `requirements.txt`; lock if needed.
- F2: Dockerize with `PYTHONPATH=/workspace` and non‑root user.
- F3: Compose services: jupyter:8888, api:8220->8000, streamlit:8501.
- F4: README with end‑to‑end run instructions.

## 3. Acceptance Criteria
- AC1: All four notebooks execute top‑to‑bottom without errors.
- AC2: `src/outputs/` contains valid artifacts; `features_csr.shape[0] == len(items)`.
- AC3: API returns 200 with non‑empty recommendations for known inputs.
- AC4: Streamlit shows diversified results (no obvious duplicates), sortable table.
- AC5: Docker Compose brings up jupyter, api, streamlit successfully on Windows.

## 4. Milestones & Estimates
- M1: EDA complete — 0.5 day
- M2: Feature engineering + artifacts — 1.0 day
- M3: Retrieval + evaluation notebook — 1.0 day
- M4: API + UI integration — 0.5 day
- M5: Dockerization + docs — 0.5 day
- Buffer/QA — 0.5 day

## 5. How to Run
- Generate artifacts (from notebooks): ensure `src/outputs/` has `items.csv` and `features_csr.joblib`.
- Docker:
  - `docker compose up --build -d`
  - API: http://localhost:8220/docs
  - UI: http://localhost:8501
  - Jupyter: http://localhost:8888 (token per compose)
- Local (venv):
  - `python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8282`
  - `streamlit run src/app/streamlit_app.py`

## 6. QA Checklist
- Names tested: Truffles, Meghana Foods, Empire Restaurant, Toit, Onesta, Corner House Ice Cream.
- Filters tested: `location=Indiranagar`, `min_rate>=4.0`, `max_cost<=600`.
- Edge cases: unknown name -> 400/ValueError; empty results after filters; duplicates removed.
- Performance: first request warms cache; subsequent requests sub‑100ms on laptop scale.

## 7. Risks & Mitigations
- R1: Missing/dirty fields → robust cleaning with fallbacks; document imputation rules.
- R2: Artifact mismatch → assert alignment between `_item_id` and rows in X.
- R3: Over‑duplication in chains → de‑duplicate by `name, location` at retrieval.
- R4: Port conflicts → map api to 8220 and allow override; document.

## 8. Stretch Goals (Bonus)
- Hybrid scoring (content + popularity), MMR diversification.
- SBERT embeddings for text; FAISS index for ANN.
- Explainability hints (top contributing features/terms).

---

# Updated Comprehensive Project Plan — Intelligent Restaurant Recommendation System (v2)

This section presents a world-class, end-to-end plan covering design, implementation, deployment, and iterative improvement.

## 1. Project Description
Build a sophisticated, content-based restaurant recommender. Given a restaurant name, return a ranked list of similar restaurants by cuisine, price, location, ratings, and overall vibe. Each restaurant is represented as a high-dimensional vector combining numerical, categorical, and NLP-derived text features. Recommendations use cosine similarity against the query restaurant’s vector. Target outcome: a production-ready, Dockerized FastAPI backend.

## 2. Project Planning: Design & Implementation
Phased execution ensures structure and iterative improvement.

### Phase 1: Foundation & Exploration (1 week)
- Setup repo and Python env; define data paths and .env config.
- Perform EDA; clean and preprocess data.
- Establish baseline (e.g., cuisine + location similarity).

### Phase 2: Core Model Development (2 weeks)
- Implement comprehensive feature engineering.
- Model v1: TF‑IDF (content-only baseline).
- Model v2: Word2Vec (semantic content).
- Offline metrics (Precision/Recall@K); select primary candidate.

### Phase 3: API Development & Containerization (1 week)
- Build FastAPI with `/recommend` and `/health`.
- Integrate trained model and precomputed vectors.
- Create Dockerfile and test container locally.

### Phase 4: Advanced Modeling & Refinement (ongoing)
- Hybrid model (Content + Collaborative, e.g., SVD).
- SOTA embeddings (Sentence‑BERT).
- Continuous monitoring and refinement.

## 3. EDA Planning & Design
- Data Integrity: quantify missingness; fix types (e.g., `rate`).
- Distributions: histograms/boxplots (`rate`, `votes`, `approx_cost`).
- Categoricals: bar charts (`location`, `rest_type`, `online_order`).
- Text: word clouds and N‑gram analysis on `dish_liked`/`reviews_list`.
- Relationships: correlation heatmap; mean rating by cuisine/location.

## 4. Feature Engineering Plan
- Numerical (rate, votes, approx_cost): clean, impute (median), scale (MinMaxScaler).
- Categorical (location, rest_type, online_order): One‑Hot (limit to top‑N for high cardinality).
- Text (cuisines, dish_liked, reviews_list): combine, clean (lowercase, punct/stopword removal), vectorize with TF‑IDF/Word2Vec/SBERT.
- Concatenate all features into unified vector per restaurant.

## 5. Dataset Preparation Plan
- Load raw CSV.
- Clean and type‑fix per EDA.
- Create combined text document.
- Vectorize text + encode/scale other features.
- Concatenate into final vectors.
- Persist processed DataFrame and fitted vectorizers/scalers (pickle/joblib) for API consumption.

## 6. Model Planning & Design
### Approach 1: Traditional (Baseline)
- TF‑IDF + cosine similarity; combine with scaled numerics and OHE categoricals.

### Approach 2: Hybrid (Advanced)
- Content: Word2Vec embeddings (average word vectors) for text.
- Collaborative: SVD on user‑restaurant matrix (if user data exists).
- Hybrid Score: `score = α * content_sim + (1‑α) * collaborative_pred`.

### Approach 3: State‑of‑the‑Art
- Sentence‑BERT to compute context‑aware text embeddings; concatenate with other features; cosine similarity for retrieval.

## 7. Evaluation Criteria & Metrics
### Offline
- Precision@K, Recall@K, NDCG@K using relevance heuristics (e.g., cuisine/location overlap).

### Online (future)
- CTR and session conversion rate; measure via A/B tests.

## 8. Future Scope & Improvement Areas
- Personalization with user history.
- Image embeddings for visual vibe similarity.
- Real‑time updates of data and vectors.
- Explainability (e.g., “recommended due to rooftop seating and Italian cuisine”).

## 9. Expected Findings & Outcome
- Text features will dominate subtle similarity signals; semantic models outperform TF‑IDF.
- Location/cuisine act as strong filters; text ranks nuance.
- Deliverables: serialized model + processing artifacts; FastAPI backend; Dockerfile; `/recommend` returning top‑K with scores.

## 10. Technology Stacks
- Python 3.9+
- Pandas, NumPy, Matplotlib, Seaborn
- Scikit‑learn, Gensim, NLTK/spaCy, sentence‑transformers
- FastAPI, Uvicorn; Docker

## 11. Deployment Plan: Docker & FastAPI
FastAPI loads precomputed vectors and mapping on startup.
- Endpoint: `GET /recommend?restaurant_name=...`

Dockerfile (reference):
```Dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "80"]
```

Execution:
- Build: `docker build -t restaurant-recommender .`
- Run: `docker run -p 8000:80 restaurant-recommender`
- API: http://localhost:8000
