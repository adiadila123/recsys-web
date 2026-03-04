from __future__ import annotations

from html import escape
from math import ceil
import os
from pathlib import Path
from time import perf_counter
import traceback
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st


def get_api_base_url() -> str:
    # Priority: Streamlit secrets -> environment variable -> local development default.
    try:
        secrets_url = st.secrets.get("API_BASE_URL")
        if isinstance(secrets_url, str) and secrets_url.strip():
            return secrets_url.strip().rstrip("/")
    except Exception:  # noqa: BLE001
        pass

    env_url = os.getenv("API_BASE_URL")
    if isinstance(env_url, str) and env_url.strip():
        return env_url.strip().rstrip("/")

    return "http://127.0.0.1:8000"


API_BASE_URL = get_api_base_url()
API_URL = f"{API_BASE_URL}/recommendations"
HEALTH_URL = f"{API_BASE_URL}/health"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS = ["mf", "itemknn", "popularity"]


def inject_css() -> None:
    st.markdown(
        """
<style>
    :root {
        --cb-50: #E8F4F8;
        --cb-200: #5DADE2;
        --cb-500: #2874A6;
        --cb-700: #1B4F72;
        --cb-900: #154360;
    }
    .main .block-container {
        max-width: 1220px;
        padding-top: 1.25rem;
        padding-bottom: 2rem;
    }
    .app-header {
        background: var(--cb-50);
        border: 1px solid var(--cb-200);
        border-radius: 16px;
        padding: 1.1rem 1.25rem;
        box-shadow: 0 6px 22px rgba(21, 67, 96, 0.08);
    }
    .header-right {
        display: flex;
        justify-content: flex-end;
        align-items: center;
        height: 100%;
    }
    .status-badge {
        min-width: 148px;
        border-radius: 14px;
        border: 1px solid var(--cb-200);
        padding: 0.85rem 0.9rem;
        font-size: 0.88rem;
        font-weight: 800;
        text-align: center;
        letter-spacing: 0.01em;
        box-shadow: 0 6px 18px rgba(21, 67, 96, 0.12);
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .status-badge.online {
        background: var(--cb-50);
        color: var(--cb-700);
        border-color: var(--cb-200);
    }
    .status-badge.offline {
        background: #ffffff;
        color: var(--cb-900);
        border-color: var(--cb-500);
    }
    .app-header h1 {
        margin: 0;
        font-size: 2.2rem;
        line-height: 1.2;
        font-weight: 800;
        letter-spacing: -0.02em;
    }
    .app-header p {
        margin: 0.4rem 0 0 0;
        color: var(--cb-700);
        font-size: 1rem;
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid var(--cb-200);
        border-radius: 14px;
        padding: 0.85rem 1rem;
        min-height: 96px;
        box-shadow: 0 4px 14px rgba(21, 67, 96, 0.08);
    }
    .kpi-title {
        font-size: 0.85rem;
        font-weight: 600;
        color: var(--cb-700);
        margin: 0 0 0.35rem 0;
    }
    .kpi-value {
        font-size: 1.35rem;
        font-weight: 800;
        color: var(--cb-900);
        letter-spacing: -0.01em;
        margin: 0;
    }
    .section-card {
        background: #ffffff;
        border: 1px solid var(--cb-200);
        border-radius: 16px;
        padding: 1rem 1.1rem;
        box-shadow: 0 4px 16px rgba(21, 67, 96, 0.08);
        margin-bottom: 0.9rem;
    }
    .product-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        margin: 0 0 0.55rem 0;
    }
    .product-chip {
        display: inline-flex;
        align-items: center;
        padding: 0.22rem 0.56rem;
        border-radius: 999px;
        border: 1px solid var(--cb-200);
        background: var(--cb-50);
        color: var(--cb-700);
        font-size: 0.76rem;
        font-weight: 700;
        line-height: 1;
        white-space: nowrap;
    }
    .product-score {
        display: inline-flex;
        align-items: center;
        padding: 0.28rem 0.62rem;
        border-radius: 999px;
        background: var(--cb-900);
        color: #ffffff;
        font-weight: 800;
        font-size: 0.78rem;
        line-height: 1;
        white-space: nowrap;
        letter-spacing: 0.01em;
    }
    .product-empty-image {
        display: flex;
        align-items: center;
        justify-content: center;
        min-height: 240px;
        border-radius: 12px;
        margin: 0.1rem 0 0.65rem 0;
        background: var(--cb-50);
        border: 1px solid var(--cb-200);
        color: var(--cb-700);
        font-size: 0.86rem;
        font-weight: 600;
    }
    .product-title {
        font-size: 1.02rem;
        font-weight: 800;
        line-height: 1.3;
        margin: 0.15rem 0 0.18rem 0;
        color: var(--cb-900);
    }
    .product-category {
        color: var(--cb-700);
        font-size: 0.84rem;
        margin-bottom: 0.42rem;
    }
    .product-reason {
        margin-top: 0.4rem;
        border: 1px solid var(--cb-200);
        border-radius: 10px;
        padding: 0.42rem 0.52rem;
        background: var(--cb-50);
        color: var(--cb-700);
        font-size: 0.85rem;
        line-height: 1.35;
    }
    div.stButton > button:first-child {
        border-radius: 999px;
        font-weight: 700;
        padding: 0.55rem 1rem;
        border: 0;
        background: var(--cb-500);
        color: #ffffff;
        box-shadow: 0 8px 20px rgba(40, 116, 166, 0.28);
    }
    div.stButton > button:first-child:hover {
        background: var(--cb-700);
    }
    div[data-testid="stSidebar"] label {
        font-weight: 600;
    }
    .sidebar-panel-title {
        font-size: 1.05rem;
        font-weight: 800;
        color: #154360;
        margin: 0 0 0.15rem 0;
        letter-spacing: 0.01em;
    }
    .sidebar-panel-subtitle {
        font-size: 0.82rem;
        color: #2874A6;
        margin: 0 0 0.65rem 0;
    }
    .sidebar-divider {
        border-top: 1px solid rgba(40, 116, 166, 0.22);
        margin: 0.55rem 0 0.8rem 0;
    }
    div[data-testid="stSidebar"] div.stButton > button:first-child {
        background: #5DADE2;
        color: #154360;
        border: 1px solid #2874A6;
        box-shadow: 0 8px 18px rgba(93, 173, 226, 0.35);
    }
    div[data-testid="stSidebar"] div.stButton > button:first-child:hover {
        background: #2874A6;
        color: #ffffff;
    }
    div[data-testid="stSidebar"] input[type="checkbox"] {
        accent-color: #2874A6;
    }
    div[data-testid="stSidebar"] div[data-baseweb="checkbox"] > label > div:first-child {
        border-color: #5DADE2 !important;
        background: #E8F4F8;
    }
    div[data-testid="stSidebar"] div[data-baseweb="checkbox"] > label:hover > div:first-child {
        border-color: #2874A6 !important;
    }
    .app-footer {
        margin-top: 1.25rem;
        text-align: center;
        color: var(--cb-700);
        font-size: 0.9rem;
        border-top: 1px solid var(--cb-200);
        padding-top: 0.9rem;
    }
</style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(title: str, value: str) -> None:
    st.markdown(
        f"""
<div class="kpi-card">
  <div class="kpi-title">{escape(title)}</div>
  <div class="kpi-value">{escape(value)}</div>
</div>
        """,
        unsafe_allow_html=True,
    )


def model_label(model: str) -> str:
    labels = {
        "mf": "Matrix Factorization (ALS)",
        "itemknn": "Item-kNN",
        "popularity": "Popularity",
    }
    return labels.get(model, model)


@st.cache_data(ttl=60)
def fetch_health(timeout_seconds: float) -> dict[str, Any]:
    try:
        response = requests.get(HEALTH_URL, timeout=(3.05, timeout_seconds))
        status_code = int(response.status_code)
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        ok = response.ok and isinstance(payload, dict) and payload.get("status") == "ok"
        return {
            "ok": ok,
            "status_code": status_code,
            "payload": payload,
            "response_text": response.text,
            "error": None,
            "error_kind": None if ok else "http",
            "traceback": None,
        }
    except requests.exceptions.Timeout as exc:
        return {
            "ok": False,
            "status_code": None,
            "payload": {},
            "response_text": "",
            "error": str(exc),
            "error_kind": "timeout",
            "traceback": None,
        }
    except requests.exceptions.RequestException as exc:
        return {
            "ok": False,
            "status_code": None,
            "payload": {},
            "response_text": "",
            "error": str(exc),
            "error_kind": "request",
            "traceback": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "status_code": None,
            "payload": {},
            "response_text": "",
            "error": str(exc),
            "error_kind": "unexpected",
            "traceback": traceback.format_exc(),
        }


def _error_message_from_response(response: requests.Response, payload: dict[str, Any]) -> str:
    detail = payload.get("detail")
    if isinstance(detail, dict):
        return str(detail.get("message") or detail.get("error") or response.text)
    if isinstance(detail, str):
        return detail
    return response.text or f"HTTP {response.status_code}"


@st.cache_data(ttl=60)
def fetch_recommendations(params: dict[str, Any]) -> dict[str, Any]:
    model = str(params.get("model", "popularity"))
    timeout_seconds = float(params.get("_timeout_seconds", 15.0))
    query_params = {
        "user_id": params.get("user_id", ""),
        "model": model,
        "k": params.get("k", 10),
        "exclude_seen": params.get("exclude_seen", "true"),
        "explain": params.get("explain", "false"),
    }
    try:
        started = perf_counter()
        response = requests.get(API_URL, params=query_params, timeout=(3.05, timeout_seconds))
        latency_ms = (perf_counter() - started) * 1000.0
    except requests.exceptions.Timeout as exc:
        return {
            "success": False,
            "error": str(exc),
            "error_kind": "timeout",
            "traceback": None,
            "response_text": "",
            "status_code": None,
            "latency_ms": None,
            "served_model": model,
            "items": [],
            "payload": {},
            "request_params": query_params,
        }
    except requests.exceptions.RequestException as exc:
        return {
            "success": False,
            "error": str(exc),
            "error_kind": "request",
            "traceback": None,
            "response_text": "",
            "status_code": None,
            "latency_ms": None,
            "served_model": model,
            "items": [],
            "payload": {},
            "request_params": query_params,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "success": False,
            "error": str(exc),
            "error_kind": "unexpected",
            "traceback": traceback.format_exc(),
            "response_text": "",
            "status_code": None,
            "latency_ms": None,
            "served_model": model,
            "items": [],
            "payload": {},
            "request_params": query_params,
        }

    status_code = int(response.status_code)
    try:
        payload: dict[str, Any] = response.json()
    except ValueError:
        payload = {}

    if not response.ok:
        return {
            "success": False,
            "error": _error_message_from_response(response, payload),
            "error_kind": "http",
            "traceback": None,
            "response_text": response.text,
            "status_code": status_code,
            "latency_ms": latency_ms,
            "served_model": model,
            "items": [],
            "payload": payload if payload else {"raw_text": response.text},
            "request_params": query_params,
        }

    items = payload.get("items")
    if not isinstance(items, list):
        return {
            "success": False,
            "error": "Invalid API response: missing 'items' list.",
            "error_kind": "validation",
            "traceback": None,
            "response_text": response.text,
            "status_code": status_code,
            "latency_ms": latency_ms,
            "served_model": model,
            "items": [],
            "payload": payload,
            "request_params": query_params,
        }

    served_model = payload.get("model")
    if not isinstance(served_model, str):
        served_model = model

    return {
        "success": True,
        "error": None,
        "error_kind": None,
        "traceback": None,
        "response_text": response.text,
        "status_code": status_code,
        "latency_ms": latency_ms,
        "served_model": served_model,
        "items": items,
        "payload": payload,
        "request_params": query_params,
    }


def items_to_df(items: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for item in items:
        rows.append(
            {
                "item_id": item.get("item_id"),
                "score": item.get("score"),
                "title": item.get("title"),
                "category": item.get("category"),
                "image_path": item.get("image_path"),
                "reason": item.get("reason"),
            }
        )
    return pd.DataFrame(rows, columns=["item_id", "score", "title", "category", "image_path", "reason"])


def display_cards(df: pd.DataFrame, show_reason: bool, n_cols: int = 4) -> None:
    n_cols = max(1, int(n_cols))
    cols = st.columns(n_cols)
    for idx, (_, row) in enumerate(df.iterrows()):
        with cols[idx % n_cols]:
            title = row["title"] if pd.notna(row["title"]) and row["title"] else row["item_id"]
            category = row["category"] if pd.notna(row["category"]) and row["category"] else "Unknown"
            reason = row["reason"] if pd.notna(row["reason"]) and row["reason"] else ""
            image_path = row["image_path"] if pd.notna(row["image_path"]) and row["image_path"] else None

            score = row["score"]
            score_text = f"{float(score):.3f}" if pd.notna(score) else "N/A"

            with st.container(border=True):
                st.markdown(
                    f"""
<div class="product-head">
  <span class="product-chip">{escape(str(category))}</span>
  <span class="product-score">Score {escape(score_text)}</span>
</div>
                    """,
                    unsafe_allow_html=True,
                )

                if image_path:
                    full_image_path = PROJECT_ROOT / str(image_path)
                    if full_image_path.exists():
                        st.image(str(full_image_path), use_container_width=True)
                    else:
                        st.markdown('<div class="product-empty-image">Image unavailable</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="product-empty-image">Image unavailable</div>', unsafe_allow_html=True)

                st.markdown(f'<div class="product-title">{escape(str(title))}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="product-category">{escape(str(category))}</div>', unsafe_allow_html=True)
                if show_reason and reason:
                    st.markdown(
                        f'<div class="product-reason"><strong>Reason:</strong> {escape(str(reason))}</div>',
                        unsafe_allow_html=True,
                    )
                elif show_reason:
                    st.markdown('<div class="product-reason"><strong>Reason:</strong> -</div>', unsafe_allow_html=True)


def render_download_button(df: pd.DataFrame, file_name: str, key: str) -> None:
    csv_data = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download CSV",
        data=csv_data,
        file_name=file_name,
        mime="text/csv",
        key=key,
        use_container_width=False,
    )


def paginate_df(df: pd.DataFrame, key_prefix: str, default_page_size: int = 8) -> pd.DataFrame:
    if df.empty:
        st.info("No recommendations to display.")
        return df

    page_size_options = [4, 8, 12, 16, 20]
    if default_page_size not in page_size_options:
        default_page_size = 8
    default_index = page_size_options.index(default_page_size)

    page_size = st.selectbox(
        "Items per page",
        options=page_size_options,
        index=default_index,
        key=f"{key_prefix}-page-size",
        help="Number of recommendation cards shown per page.",
    )

    total_items = len(df)
    total_pages = max(1, int(ceil(total_items / page_size)))
    page_key = f"{key_prefix}-page"
    if page_key not in st.session_state:
        st.session_state[page_key] = 1
    current_page = int(st.session_state[page_key])
    if current_page < 1:
        current_page = 1
    if current_page > total_pages:
        current_page = total_pages
    st.session_state[page_key] = current_page

    nav_left, nav_mid, nav_right = st.columns([1, 1, 2.2])
    with nav_left:
        if st.button("<", key=f"{key_prefix}-prev", disabled=current_page <= 1, help="Previous page"):
            st.session_state[page_key] = max(1, current_page - 1)
            st.rerun()
    with nav_mid:
        if st.button(">", key=f"{key_prefix}-next", disabled=current_page >= total_pages, help="Next page"):
            st.session_state[page_key] = min(total_pages, current_page + 1)
            st.rerun()
    with nav_right:
        start_idx = (st.session_state[page_key] - 1) * page_size
        end_idx = min(total_items, start_idx + page_size)
        st.caption(
            f"Page {st.session_state[page_key]} / {total_pages} • Showing {start_idx + 1}-{end_idx} of {total_items}"
        )

    current_page = int(st.session_state[page_key])
    start_idx = (current_page - 1) * page_size
    end_idx = min(total_items, start_idx + page_size)
    return df.iloc[start_idx:end_idx].reset_index(drop=True)


def display_category_chart(df: pd.DataFrame, title: str) -> None:
    category_counts = df["category"].fillna("Unknown").value_counts()
    if category_counts.empty:
        return

    fig, ax = plt.subplots()
    category_counts.plot(kind="bar", ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Category")
    ax.set_ylabel("Count")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def display_score_histogram(df: pd.DataFrame, title: str) -> None:
    if df.empty:
        return

    scores = pd.to_numeric(df["score"], errors="coerce").dropna()
    if scores.empty:
        return

    fig, ax = plt.subplots()
    ax.hist(scores.to_numpy(), bins=10)
    ax.set_title(title)
    ax.set_xlabel("Score")
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def category_summary(df: pd.DataFrame) -> str:
    counts = df["category"].fillna("Unknown").value_counts()
    if counts.empty:
        return "-"
    return ", ".join(f"{cat} ({count})" for cat, count in counts.items())


def top_category(df: pd.DataFrame) -> str:
    counts = df["category"].fillna("Unknown").value_counts()
    if counts.empty:
        return "-"
    return str(counts.index[0])


def render_model_kpis(served_model: str, latency_ms: float | None, df: pd.DataFrame, prefix: str) -> None:
    latency_value = f"{latency_ms:.1f}" if isinstance(latency_ms, (int, float)) else "-"
    items_returned = len(df)
    unique_categories = int(df["category"].fillna("Unknown").nunique()) if not df.empty else 0
    top_cat = top_category(df)

    col_1, col_2, col_3, col_4 = st.columns(4)
    with col_1:
        render_kpi_card("Latency (ms)", latency_value)
    with col_2:
        render_kpi_card("Recommendations returned", str(items_returned))
    with col_3:
        render_kpi_card("Unique categories", str(unique_categories))
    with col_4:
        render_kpi_card("Top category", top_cat)

    st.markdown(
        f"**Model summary ({escape(prefix)}):** Model used: {escape(model_label(served_model))}",
        unsafe_allow_html=False,
    )


def init_state() -> None:
    if "dashboard" not in st.session_state:
        st.session_state.dashboard = {
            "primary": None,
            "compare": None,
            "health": None,
            "errors": [],
            "params": {},
        }


def main() -> None:
    st.set_page_config(page_title="E-commerce Recommendation System Dashboard", layout="wide", page_icon="🛒")
    init_state()
    inject_css()

    health_badge = fetch_health(3.0)
    api_online = health_badge.get("status_code") == 200
    badge_class = "online" if api_online else "offline"
    badge_text = "API Online" if api_online else "API Offline"

    header_left, header_right = st.columns([6, 1.4])
    with header_left:
        st.markdown(
            """
<div class="app-header">
  <h1>E-commerce Recommendation System Dashboard</h1>
  <p>Interactive evaluation of collaborative filtering models for e-commerce recommendations</p>
</div>
            """,
            unsafe_allow_html=True,
        )
    with header_right:
        st.markdown(
            f"""
<div class="header-right">
  <div class="status-badge {badge_class}">{badge_text}</div>
</div>
            """,
            unsafe_allow_html=True,
        )

    with st.sidebar:
        st.markdown('<div class="sidebar-panel-title">Recommendation Controls</div>', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-panel-subtitle">Configure user, model and system settings</div>', unsafe_allow_html=True)
        st.markdown("### SECTION 1")
        st.markdown("**User settings**")
        user_id = st.text_input(
            "User ID",
            value="user_0001",
            help="Identifier of the user for whom recommendations are requested (for example: user_0001).",
        )
        k = st.slider(
            "Top-K",
            min_value=1,
            max_value=50,
            value=10,
            step=1,
            help="Number of recommendations returned. Higher values return more items, up to 50.",
        )
        st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

        st.markdown("### SECTION 2")
        st.markdown("**Model settings**")
        primary_model = st.selectbox(
            "Primary model",
            options=MODELS,
            index=0,
            help="Main algorithm used for recommendations in this run.",
        )
        compare_models = st.checkbox(
            "Compare models",
            value=False,
            help="Enable side-by-side comparison between the primary model and a second model.",
        )
        compare_model = None
        if compare_models:
            compare_options = [m for m in MODELS if m != primary_model]
            compare_model = st.selectbox(
                "Compare model",
                options=compare_options,
                index=0,
                help="Secondary algorithm used for comparison with the primary model.",
            )
        st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

        st.markdown("### SECTION 3")
        st.markdown("**Filters**")
        exclude_seen = st.checkbox(
            "Exclude seen items",
            value=True,
            help="When enabled, items already seen by this user are filtered out of recommendations.",
        )
        explain = st.checkbox(
            "Explain recommendations",
            value=False,
            help="Include a short explanation for each recommendation in the results.",
        )
        st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

        st.markdown("### SECTION 4")
        st.markdown("**System**")
        timeout_seconds = st.number_input(
            "Request timeout (seconds)",
            min_value=1.0,
            max_value=60.0,
            value=15.0,
            step=1.0,
            help="Maximum wait time for API responses before showing a timeout warning.",
        )
        run = st.button(
            "Run recommendations",
            type="primary",
            use_container_width=True,
            help="Send requests to the API with the current settings.",
        )
        clear_cache = st.button(
            "Clear cache",
            use_container_width=True,
            help="Clear cached API responses and reset stored dashboard outputs.",
        )

        if clear_cache:
            st.cache_data.clear()
            st.session_state.dashboard = {
                "primary": None,
                "compare": None,
                "health": None,
                "errors": [],
                "params": {},
            }
            for key in [
                "recs-primary-page",
                "recs-primary-page-size",
                "recs-compare-page",
                "recs-compare-page-size",
            ]:
                st.session_state.pop(key, None)
            st.success("Cache and stored responses cleared.")

    if run:
        state = st.session_state.dashboard
        state["errors"] = []
        for key in ["recs-primary-page", "recs-compare-page"]:
            st.session_state[key] = 1
        state["params"] = {
            "user_id": user_id.strip(),
            "primary_model": primary_model,
            "compare_models": compare_models,
            "compare_model": compare_model,
            "k": int(k),
            "exclude_seen": bool(exclude_seen),
            "explain": bool(explain),
            "timeout_seconds": float(timeout_seconds),
        }

        if not user_id.strip():
            state["primary"] = None
            state["compare"] = None
            state["health"] = None
            state["errors"].append("Query parameter 'user_id' must be a non-empty string.")
        else:
            with st.spinner("Running recommendation pipeline..."):
                state["health"] = fetch_health(float(timeout_seconds))
                primary_params = {
                    "user_id": user_id.strip(),
                    "model": primary_model,
                    "k": int(k),
                    "exclude_seen": str(bool(exclude_seen)).lower(),
                    "explain": str(bool(explain)).lower(),
                    "_timeout_seconds": float(timeout_seconds),
                }
                state["primary"] = fetch_recommendations(primary_params)
                if not state["primary"]["success"]:
                    state["errors"].append(
                        f"Primary model error ({primary_model}): {state['primary']['error']}"
                    )

                if compare_models and compare_model is not None:
                    compare_params = {
                        "user_id": user_id.strip(),
                        "model": compare_model,
                        "k": int(k),
                        "exclude_seen": str(bool(exclude_seen)).lower(),
                        "explain": str(bool(explain)).lower(),
                        "_timeout_seconds": float(timeout_seconds),
                    }
                    state["compare"] = fetch_recommendations(compare_params)
                    if not state["compare"]["success"]:
                        state["errors"].append(
                            f"Compare model error ({compare_model}): {state['compare']['error']}"
                        )
                else:
                    state["compare"] = None

    state = st.session_state.dashboard
    primary_result = state.get("primary")
    compare_result = state.get("compare")
    params = state.get("params", {})
    show_reason = bool(params.get("explain", False))

    tab_overview, tab_recs, tab_diag = st.tabs(["Overview", "Recommendations", "Diagnostics"])

    with tab_overview:
        if not primary_result:
            st.info("Configure controls in the sidebar and click 'Run recommendations'.")
        elif not primary_result["success"]:
            st.warning("Primary recommendation request failed. See Diagnostics for details.")
        else:
            st.subheader("Recommendation Summary")
            primary_df = items_to_df(primary_result["items"])

            render_model_kpis(
                served_model=primary_result["served_model"],
                latency_ms=primary_result.get("latency_ms"),
                df=primary_df,
                prefix="Primary",
            )

            if compare_result and compare_result.get("success"):
                compare_df = items_to_df(compare_result["items"])
                render_model_kpis(
                    served_model=compare_result["served_model"],
                    latency_ms=compare_result.get("latency_ms"),
                    df=compare_df,
                    prefix="Compare",
                )
                st.subheader("Model Comparison")

            with st.container(border=True):
                st.markdown("#### Category Mix")
                st.write(f"Top categories (primary): {category_summary(primary_df)}")

                if compare_result and compare_result.get("success"):
                    compare_df = items_to_df(compare_result["items"])
                    st.write(f"Top categories (compare): {category_summary(compare_df)}")
                else:
                    compare_df = None

            charts_left, charts_right = st.columns(2)
            with charts_left:
                with st.container(border=True):
                    display_category_chart(
                        primary_df,
                        "Category distribution of recommendations",
                    )
            with charts_right:
                with st.container(border=True):
                    display_score_histogram(
                        primary_df,
                        "Score distribution",
                    )

    with tab_recs:
        if not primary_result:
            st.info("No recommendations yet. Run from the sidebar.")
        elif not primary_result["success"]:
            st.warning("Primary recommendation request failed. See Diagnostics for details.")
        else:
            primary_df = items_to_df(primary_result["items"])
            has_compare_success = bool(compare_result and compare_result.get("success"))
            if has_compare_success:
                compare_df = items_to_df(compare_result["items"])
                left_col, right_col = st.columns(2, gap="small")

                with left_col:
                    with st.container(border=True):
                        st.subheader("Primary model results")
                        st.write(f"Model used: {model_label(primary_result['served_model'])}")
                        primary_latency = primary_result.get("latency_ms")
                        primary_latency_text = (
                            f"{primary_latency:.1f}"
                            if isinstance(primary_latency, (int, float))
                            else "-"
                        )
                        render_kpi_card("Latency (ms)", primary_latency_text)
                        render_download_button(
                            primary_df,
                            file_name=f"recommendations_primary_{primary_result['served_model']}.csv",
                            key="download-primary-csv",
                        )
                        primary_page_df = paginate_df(primary_df, "recs-primary", default_page_size=8)
                        display_cards(primary_page_df, show_reason=show_reason, n_cols=2)
                        display_category_chart(
                            primary_df,
                            f"Category distribution ({model_label(primary_result['served_model'])})",
                        )

                with right_col:
                    with st.container(border=True):
                        st.subheader("Comparison model results")
                        st.write(f"Model used: {model_label(compare_result['served_model'])}")
                        compare_latency = compare_result.get("latency_ms")
                        compare_latency_text = (
                            f"{compare_latency:.1f}"
                            if isinstance(compare_latency, (int, float))
                            else "-"
                        )
                        render_kpi_card("Latency (ms)", compare_latency_text)
                        render_download_button(
                            compare_df,
                            file_name=f"recommendations_compare_{compare_result['served_model']}.csv",
                            key="download-compare-csv",
                        )
                        compare_page_df = paginate_df(compare_df, "recs-compare", default_page_size=8)
                        display_cards(compare_page_df, show_reason=show_reason, n_cols=2)
                        display_category_chart(
                            compare_df,
                            f"Category distribution ({model_label(compare_result['served_model'])})",
                        )
            else:
                with st.container(border=True):
                    st.subheader("Primary")
                    st.write(f"Model used: {model_label(primary_result['served_model'])}")
                    st.success(
                        f"Received {len(primary_df)} recommendations in {primary_result['latency_ms']:.1f} ms"
                    )
                    render_download_button(
                        primary_df,
                        file_name=f"recommendations_primary_{primary_result['served_model']}.csv",
                        key="download-primary-csv",
                    )
                    primary_page_df = paginate_df(primary_df, "recs-primary", default_page_size=12)
                    display_cards(primary_page_df, show_reason=show_reason)

                if compare_result:
                    st.warning("Comparison request failed. See Diagnostics for details.")

    with tab_diag:
        with st.container(border=True):
            st.subheader("API Status")
            st.write(f"API base URL: `{API_BASE_URL}`")
            effective_params = params if params else {}
            st.write("Effective request params used for last run:")
            st.json(effective_params)

            health_result = state.get("health")
            if health_result is None:
                st.info("Health check has not run yet. Click 'Run recommendations' in the sidebar.")
            else:
                st.write(f"Health status code: {health_result.get('status_code') or 'N/A'}")
            if health_result and health_result.get("ok"):
                payload = health_result.get("payload", {})
                st.write(f"status: `{payload.get('status', '-')}`")
                st.write(f"artifacts_loaded: `{payload.get('artifacts_loaded', '-')}`")
                st.write(f"timestamp: `{payload.get('timestamp', 'N/A')}`")
            elif health_result:
                if health_result.get("error_kind") == "timeout":
                    st.warning(
                        "Health request timed out. Increase 'Request timeout (seconds)' in the sidebar and retry."
                    )
                elif health_result.get("error_kind") == "http":
                    st.error("Health endpoint returned a non-200 status.")
                    st.code(health_result.get("response_text", ""), language="text")
                else:
                    st.error(f"Health check failed: {health_result.get('error', 'Unknown error')}")
                if health_result.get("traceback"):
                    with st.expander("Health error details (stack trace)"):
                        st.code(health_result["traceback"], language="text")

        with st.container(border=True):
            st.subheader("Errors")
            diagnostics = [
                ("Primary", primary_result),
                ("Compare", compare_result),
            ]
            shown_any = False
            for label, result in diagnostics:
                if not result or result.get("success"):
                    continue
                shown_any = True
                error_kind = result.get("error_kind")
                status_code = result.get("status_code")
                response_text = result.get("response_text", "")
                if error_kind == "timeout":
                    st.warning(
                        f"{label} request timed out. Increase 'Request timeout (seconds)' in the sidebar and retry."
                    )
                elif error_kind == "http":
                    st.error(f"{label} request failed with HTTP {status_code}.")
                    if response_text:
                        st.code(response_text, language="text")
                else:
                    st.error(f"{label} request error: {result.get('error', 'Unknown error')}")

                if result.get("traceback"):
                    with st.expander(f"{label} error details (stack trace)"):
                        st.code(result["traceback"], language="text")

            errors: list[str] = state.get("errors", [])
            if errors and not shown_any:
                for msg in errors:
                    st.error(msg)
            else:
                if not shown_any:
                    st.success("No errors recorded.")

        with st.container(border=True):
            st.subheader("Raw JSON")
            if primary_result:
                st.write(f"Primary status code: {primary_result.get('status_code')}")
                with st.expander("Raw response JSON (Primary)", expanded=False):
                    st.json(primary_result.get("payload", {}))
            else:
                st.info("Primary response not available.")

            if compare_result:
                st.write(f"Compare status code: {compare_result.get('status_code')}")
                with st.expander("Raw response JSON (Compare)", expanded=False):
                    st.json(compare_result.get("payload", {}))
            else:
                st.info("Compare response not available.")

    st.markdown(
        '<div class="app-footer">recsys-web • Offline training + Online serving • Demo dataset</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
