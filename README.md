## Run with Docker (Recommended)

Prereqs: Docker Desktop (Windows/macOS) or Docker Engine (Linux).

### Quick Start
1) Build and start:
```bash
docker compose up --build -d
```

2) Access JupyterLab at <http://localhost:8888>

---

# Zomato Recommendation System

Restaurant recommendation system using the Zomato Bengaluru dataset (~12k restaurants).

## Project Structure

- `src/notebooks/`
  - `01_eda.ipynb`
  - `02_feature_engineering.ipynb`
  - `03_model_training.ipynb`
  - `04_evaluation.ipynb`
- `src/data/` – input data (expected `zomato.csv`)
- `src/outputs/` – generated artifacts (feature matrix, scalers, vectorizers, evaluation)
- `scripts/` – utilities

## Run with Docker (Detailed)

The repository includes a reproducible JupyterLab setup.

### Start

```bash
docker compose up --build -d
```

- Jupyter URL: http://localhost:8888
- Default token: `zomato` (configured in `docker-compose.yml` via `JUPYTER_TOKEN`)
- Project is mounted to `/workspace` in the container

### Stop

```bash
docker compose down
```

### Configuration

- Auth: use `JUPYTER_TOKEN` (simple) or `JUPYTER_PASSWORD` (argon2 hash) env vars
- Port: change `ports` mapping (e.g., `8889:8888`)
- Rebuild after dependency changes:

```bash
docker compose build --no-cache
```

### Useful

```bash
# Tail logs
docker compose logs -f

# Open a shell
docker compose exec jupyter bash
```

## Local Setup (without Docker)

Requires Python 3.12.

```bash
python -m venv .venv
# PowerShell: .\.venv\Scripts\Activate.ps1  |  CMD: .\.venv\Scripts\activate.bat
pip install -r requirements.txt
jupyter lab
```

## Notebook Execution Order

1. `01_eda.ipynb`
2. `02_feature_engineering.ipynb` – generates `src/outputs/feature_info.joblib`, `features_csr.joblib`, etc.
3. `03_model_training.ipynb`
4. `04_evaluation.ipynb`

## Data

- Place dataset at `src/data/zomato.csv` (adjust paths in notebooks if different)
- Generated artifacts are saved to `src/outputs/`

## Troubleshooting

- Missing artifacts (e.g., `feature_info.joblib`): run `02_feature_engineering.ipynb` end-to-end
- Port in use: change host port in `docker-compose.yml`
- Dependency changes not reflected: rebuild image (`docker compose build --no-cache`)

## License

For academic/assignment use. Ensure dataset usage complies with its terms.