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
python train.py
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
streamlit run app.py --server.port 8501
```
