# Demo Steps (Assessor Guide)

This guide describes a full local demonstration of the recommender system on macOS/Linux.

## Prerequisites
- Terminal opened at project root: `recsys-web/`
- Python 3 available (`python3 --version`)
- Dependencies installed (`make setup`)

## 1) Generate Data
Run:

```bash
make data
```

Expected output:
- Synthetic data generation stats printed (users/items/sparsity/top categories)
- Files created under `data/`:
  - `data/interactions.parquet`
  - `data/items.parquet`

## 2) Train Models
Run:

```bash
make train
```

Expected output:
- Evaluation table printed for `popularity`, `itemknn`, and `mf_als` at `@10`
- Artefacts created in `artifacts/` (mappings, model files, metrics files)

## 3) Start API
Open a new terminal, go to project root, then run:

```bash
make api
```

API base URL:
- `http://127.0.0.1:8000`

Interactive API docs:
- `http://127.0.0.1:8000/docs`

## 4) Start UI
Open another terminal, go to project root, then run:

```bash
make ui
```

UI URL:
- `http://127.0.0.1:8501`

## 5) Run 3 Example Queries
Use a third terminal while API is running.

### A) Popularity for `user_id=1`
```bash
curl -s "http://127.0.0.1:8000/recommendations?user_id=1&model=popularity&k=10&exclude_seen=true" | python3 -m json.tool
```

### B) Item-kNN for `user_id=1`
```bash
curl -s "http://127.0.0.1:8000/recommendations?user_id=1&model=itemknn&k=10&exclude_seen=true" | python3 -m json.tool
```

### C) MF for `user_id=1`
```bash
curl -s "http://127.0.0.1:8000/recommendations?user_id=1&model=mf&k=10&exclude_seen=true" | python3 -m json.tool
```

Optional UI verification:
- In Streamlit, run the same three models for `user_id=1` and confirm visible recommendation rows.

## 6) Locate Metrics Table and Plots
Metrics table:
- `artifacts/results_metrics.md`
- `artifacts/results_metrics.csv`

Plots:
- `artifacts/precision_at_10.png`
- `artifacts/recall_at_10.png`
- `artifacts/ndcg_at_10.png`

## Submission Screenshot Checklist
- [ ] Terminal showing model training evaluation table output (`make train`)
- [ ] Browser showing FastAPI Swagger page at `http://127.0.0.1:8000/docs`
- [ ] Streamlit UI showing popularity results for `user_id=1`
- [ ] Streamlit UI showing itemknn results for `user_id=1`
- [ ] Streamlit UI showing mf results for `user_id=1`
