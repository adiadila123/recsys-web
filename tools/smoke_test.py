from __future__ import annotations

import json
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

BASE_URL = "http://127.0.0.1:8000"


def check_artifacts(project_root: Path) -> None:
    artifacts_dir = project_root / "artifacts"
    required = [
        artifacts_dir / "mappings.json",
        artifacts_dir / "popularity_top_items.json",
        artifacts_dir / "itemknn_neighbors.npy",
        artifacts_dir / "mf_user_factors.npy",
        artifacts_dir / "mf_item_factors.npy",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        print("Missing artifacts:")
        for path in missing:
            print(f"  - {path}")
        raise SystemExit(1)
    print("Artifacts check: OK")


def get_json(url: str) -> tuple[int, dict]:
    req = Request(url=url, method="GET")
    with urlopen(req, timeout=10) as response:
        status = int(response.status)
        payload = json.loads(response.read().decode("utf-8"))
    return status, payload


def call_health() -> None:
    url = f"{BASE_URL}/health"
    status, payload = get_json(url)
    print(f"/health status={status} payload={payload}")


def call_recommendations(user_id: str, model: str) -> None:
    query = urlencode(
        {
            "user_id": user_id,
            "model": model,
            "k": 10,
            "exclude_seen": "true",
        }
    )
    url = f"{BASE_URL}/recommendations?{query}"
    status, payload = get_json(url)
    items = payload.get("items", [])
    first_three = [str(item.get("item_id")) for item in items[:3] if isinstance(item, dict)]
    print(f"/recommendations model={model} status={status} first_3_item_ids={first_three}")


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    check_artifacts(project_root)

    try:
        call_health()
        call_recommendations(user_id="1", model="popularity")
        call_recommendations(user_id="1", model="itemknn")
        call_recommendations(user_id="1", model="mf")
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        print(f"HTTP error: status={exc.code} body={body}")
        raise SystemExit(1)
    except URLError as exc:
        print(f"Network error: {exc.reason}")
        print("Is the backend running at http://127.0.0.1:8000 ?")
        raise SystemExit(1)
    except Exception as exc:  # noqa: BLE001
        print(f"Unexpected error: {exc}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
