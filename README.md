# recsys-web

## Project Structure

```text
recsys-web/
  backend/app/
  frontend/
  training/
  artifacts/
  data/
  README.md
```

## Run: Training

```bash
cd training
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python generate_data.py
python train_models.py
python generate_images.py
```

## Run: Backend (FastAPI)

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## Run: Frontend (Streamlit)

```bash
cd frontend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run streamlit_app.py --server.port 8501
```

## Deploy Backend (Render)

1. Push this repository to GitHub.
2. In Render, create a new **Blueprint** service from the repo (uses `render.yaml`).
3. Wait for deploy, then verify:

```bash
curl https://<your-render-backend>/health
```

Expected:

```json
{"status":"ok","artifacts_loaded":true}
```

## Deploy Frontend (Streamlit Community Cloud)

1. Create a new app from this repo:
   - Repository: `adiadila123/recsys-web`
   - Branch: `main`
   - Main file path: `frontend/streamlit_app.py`
2. In Streamlit app settings, add secret:

```toml
API_BASE_URL = "https://<your-render-backend>"
```

3. Redeploy app.
