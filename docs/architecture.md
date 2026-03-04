# System Architecture

This diagram describes the end-to-end recommendation workflow and serving path.

```mermaid
flowchart LR
    A["Data"]
    B["Preprocessing"]
    subgraph T["Training"]
        T1["Popularity"]
        T2["Item-kNN"]
        T3["ALS MF"]
    end
    D["Artifacts"]
    subgraph S["FastAPI Service"]
        S1["Cache (TTL)"]
        S2["Endpoints (/health, /recommendations)"]
    end
    U["Streamlit UI"]
    X["User"]
    L["Optional Logging"]

    A --> B --> T
    T --> T1
    T --> T2
    T --> T3
    T1 --> D
    T2 --> D
    T3 --> D
    D --> S
    S --> U --> X

    S -.-> L
```
