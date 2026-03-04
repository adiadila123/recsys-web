# System Architecture

## 1. Architectural Overview
The system is implemented as a recommender stack with separation between offline model preparation and online inference. It comprises five layers: data, training, artefacts, API serving, and user interface. This partitioning is intentional. Training tasks are batch-oriented and compute-intensive, whereas recommendation requests must be handled interactively with predictable latency. By decoupling these phases, the platform can regenerate model outputs without coupling retraining cycles to API availability.

At present, the data layer uses synthetic e-commerce events and item metadata stored in Parquet format. The training layer consumes these datasets, applies interaction threshold filtering, and performs a temporal train/test split. Three recommenders are then trained: a popularity baseline, item-based k-nearest neighbours, and implicit ALS matrix factorisation. The artefact layer serialises model-ready outputs, including user/item mappings, ranked popularity scores, nearest-neighbour arrays, latent factor matrices, and evaluation summaries. The FastAPI layer loads these artefacts at startup and serves recommendations; the Streamlit layer provides a lightweight interactive client. Together, these components form an auditable offline-to-online pipeline suitable for demonstration and benchmarking.

Placeholder for architecture figure: [Insert Architecture Diagram](./architecture.md)

## 2. Component Summary
### Data Layer
The data layer provides two core resources: interactions and item catalogue records. Interaction data encode implicit feedback intensity and time order, while item data provide descriptive attributes (`title`, `category`) used for enriched responses. Although synthetic, the schema resembles production recommendation logs and supports direct replacement with real telemetry.

### Training Layer
The training pipeline performs preprocessing (minimum activity thresholds), chronological splitting (first 80% train, last 20% test), model fitting, and evaluation at `k=10`. The popularity model provides a robust baseline; item-kNN captures local co-engagement structure; ALS captures latent preference patterns. Outputs are persisted for serving rather than recalculated online.

### Artefact Layer
Artefacts act as the interface contract between offline and online stages. Stored files include mapping dictionaries, model arrays, and evaluation outputs. This approach reduces online complexity, shortens startup uncertainty, and improves traceability because served recommendations can be tied directly to specific artefact versions.

### API and UI Layers
The FastAPI service handles validation, routing by model, seen-item exclusion, optional explanations, and structured logging. The Streamlit UI exposes user-facing controls (user ID, model, `k`, filtering, explanation toggle, timeout) and displays recommendation outputs in tabular form. The UI deliberately contains minimal business logic; inference decisions remain in the backend.

## 3. API Endpoints: Request/Response Summary
The API exposes two primary endpoints.

1. `GET /health`  
   Returns service liveness plus an artefact readiness flag. This supports operational checks and quickly distinguishes infrastructure issues from model-loading failures.

2. `GET /recommendations`  
   Required/optional query parameters include:
   - `user_id` (non-empty string)
   - `k` (integer in `[1, 50]`)
   - `model` in `{popularity, itemknn, mf}`
   - `exclude_seen` (boolean)
   - `explain` (boolean, optional)

   The response includes:
   - `user_id`, `model`, `k`
   - `items`, each containing `item_id`, `score`, optional `title`, optional `category`, and optional `reason`

When `explain=true`, a simple model-specific rationale is attached to each item. If the requested user is unknown, the system falls back to popularity recommendations, preserving service continuity. Error handling is structured via `HTTPException` detail objects containing a machine-readable error code and a clear message. This improves client-side handling and observability compared with unstructured text failures.

## 4. Caching Strategy and Justification
The backend uses an in-memory TTL cache keyed by `(model, user_id, k, exclude_seen, explain)`, with a 15-minute expiry. This strategy is appropriate for the current workload, where repeated interactive queries are common and artefacts remain static between retraining runs.

The principal justification is latency reduction: repeated requests can return directly from memory, avoiding recurrent ranking operations, particularly for neighbour aggregation and latent factor scoring. A second benefit is improved throughput under bursty access, since fewer compute paths are exercised per repeated query. From a scalability perspective, this is a pragmatic single-node optimisation: it improves responsiveness without introducing external dependencies (for example, Redis) or cache-invalidation orchestration. The trade-off is finite memory capacity and potential key-cardinality growth; TTL expiry and bounded cache size mitigate this risk sufficiently for a prototype deployment.

## 5. Reproducibility Controls
Reproducibility is enforced through deterministic controls in both data generation and model training. Fixed random seeds are applied to stochastic components, including synthetic event generation and matrix factorisation initialisation. Temporal split logic is deterministic, ensuring stable train/test partitions for a fixed dataset. Evaluation and exported metrics are therefore repeatable when code, seeds, and inputs are unchanged.

Artefact-oriented deployment also supports reproducibility. The API serves from explicit files rather than hidden runtime state, allowing recommendation behaviour to be tied to identifiable artefact outputs (mappings, neighbour matrices, factors, and metric reports). In a fuller production setting, this can be strengthened with run IDs, metadata manifests, and hash-based integrity checks. Nevertheless, the current implementation already provides a transparent provenance path from generated data to served recommendations.

Placeholder for evaluation table: [Insert Metrics Table](../artifacts/results_metrics.md)

## 6. Limitations
Three limitations are material. First, the deployment model is single-machine and in-memory; there is no distributed serving, shared cache, or multi-instance coordination. Secondly, the dataset is synthetic. This is appropriate for architecture validation but cannot represent full production phenomena such as delayed feedback, bot traffic, catalogue churn, and behavioural seasonality. Thirdly, the API currently has no authentication, authorisation, or rate limiting, so it is unsuitable for exposure beyond controlled environments.

Consequently, the platform should be regarded as a technically coherent prototype: it demonstrates clean separation of concerns, reproducible pipeline outputs, and an extensible serving interface, while leaving enterprise hardening as future work.
