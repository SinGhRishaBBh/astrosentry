"""Fink ZTF REST API client with retries, rate limiting, and raw JSON caching."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import requests

from src.config import load_yaml, resolve_path
from src.data.provenance import log_provenance


class FinkClient:
    """Client for querying the Fink ZTF portal API."""

    def __init__(self, config_path: str | Path = "configs/data.yaml") -> None:
        cfg = load_yaml(config_path)
        api_cfg = cfg.get("api", {})
        paths_cfg = cfg.get("paths", {})

        self.base_url: str = api_cfg.get("base_url", "https://api.ztf.fink-portal.org").rstrip("/")
        self.schema_endpoint: str = api_cfg.get("schema_endpoint", "/api/v1/schema")
        self.objects_endpoint: str = api_cfg.get("objects_endpoint", "/api/v1/objects")
        self.latests_endpoint: str = api_cfg.get("latests_endpoint", "/api/v1/latests")
        self.timeout: int = int(api_cfg.get("timeout_seconds", 30))
        self.max_retries: int = int(api_cfg.get("max_retries", 4))
        self.backoff_factor: float = float(api_cfg.get("backoff_factor", 1.5))
        self.rate_limit_delay: float = float(api_cfg.get("rate_limit_delay", 0.25))

        self.raw_dir: Path = resolve_path(paths_cfg.get("raw_dir", "data/raw"))
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir: Path = resolve_path(paths_cfg.get("metadata_dir", "data/metadata"))

        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "AstroSentry/0.1 (ZTF Pilot)"})

    def _request_json(
        self,
        method: str,
        endpoint: str,
        payload: dict[str, Any] | None = None,
    ) -> Any:
        """Execute an HTTP request with retries, exponential backoff, and 429 handling."""
        url = f"{self.base_url}{endpoint}"
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                if method.upper() == "POST":
                    resp = self.session.post(url, json=payload or {}, timeout=self.timeout)
                else:
                    resp = self.session.get(url, params=payload or {}, timeout=self.timeout)

                if resp.status_code == 429:
                    retry_after = float(resp.headers.get("Retry-After", self.backoff_factor * (attempt + 1)))
                    time.sleep(retry_after)
                    continue

                if resp.status_code >= 500:
                    raise requests.HTTPError(f"Server error {resp.status_code}: {resp.text[:200]}", response=resp)

                if 400 <= resp.status_code < 500:
                    resp.raise_for_status()

                resp.raise_for_status()
                time.sleep(self.rate_limit_delay)
                return resp.json()
            except requests.HTTPError as exc:
                if exc.response is not None and 400 <= exc.response.status_code < 500 and exc.response.status_code != 429:
                    raise RuntimeError(f"Fink API client error for {url}: {exc}") from exc
                last_exc = exc
                if attempt < self.max_retries:
                    sleep_s = self.backoff_factor * (2**attempt)
                    time.sleep(sleep_s)
                else:
                    raise RuntimeError(
                        f"Fink API request failed after {self.max_retries + 1} attempts for {url}: {last_exc}"
                    ) from last_exc
            except (requests.RequestException, ValueError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    sleep_s = self.backoff_factor * (2**attempt)
                    time.sleep(sleep_s)
                else:
                    raise RuntimeError(
                        f"Fink API request failed after {self.max_retries + 1} attempts for {url}: {last_exc}"
                    ) from last_exc

        raise RuntimeError(f"Unexpected retry termination for {url}")

    def _cache_json(self, filename: str, data: Any) -> Path:
        """Save raw API JSON response to data/raw/."""
        out_path = self.raw_dir / filename
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        return out_path

    def get_schema(self, endpoint: str | None = None, cache_name: str = "schema_objects.json") -> dict[str, Any]:
        """Fetch schema metadata from /api/v1/schema."""
        target = endpoint or self.objects_endpoint
        data = self._request_json("GET", self.schema_endpoint, {"endpoint": target})
        self._cache_json(cache_name, data)
        log_provenance(
            event_name="schema_fetch",
            endpoint=self.schema_endpoint,
            params={"endpoint": target},
            object_count=0,
            observation_count=0,
            metadata_dir=self.metadata_dir,
        )
        return data

    def get_latests(
        self,
        fink_class: str,
        n: int = 50,
        columns: str | None = None,
        cache_name: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query /api/v1/latests for recent alerts belonging to a Fink class."""
        payload: dict[str, Any] = {
            "class": fink_class,
            "n": int(n),
            "output-format": "json",
        }
        if columns:
            payload["columns"] = columns

        data = self._request_json("POST", self.latests_endpoint, payload)
        if not isinstance(data, list):
            data = []

        if cache_name:
            self._cache_json(cache_name, data)

        unique_objs = {row.get("i:objectId") for row in data if row.get("i:objectId")}
        log_provenance(
            event_name="latests_fetch",
            endpoint=self.latests_endpoint,
            params=payload,
            object_count=len(unique_objs),
            observation_count=len(data),
            metadata_dir=self.metadata_dir,
        )
        return data

    def get_objects(
        self,
        object_ids: list[str],
        withupperlim: bool = False,
        columns: str | None = None,
        cache_name: str | None = None,
        batch_size: int = 25,
    ) -> list[dict[str, Any]]:
        """Fetch full light-curve alert history for a list of ZTF objectIds."""
        all_rows: list[dict[str, Any]] = []
        clean_ids = [str(oid).strip() for oid in object_ids if str(oid).strip()]

        for i in range(0, len(clean_ids), batch_size):
            batch = clean_ids[i : i + batch_size]
            payload: dict[str, Any] = {
                "objectId": ",".join(batch),
                "output-format": "json",
                "withupperlim": bool(withupperlim),
            }
            if columns:
                payload["columns"] = columns
            try:
                rows = self._request_json("POST", self.objects_endpoint, payload)
                if isinstance(rows, list):
                    all_rows.extend(rows)
            except RuntimeError:
                if len(batch) == 1:
                    continue
                for single_id in batch:
                    single_payload: dict[str, Any] = {
                        "objectId": single_id,
                        "output-format": "json",
                        "withupperlim": bool(withupperlim),
                    }
                    if columns:
                        single_payload["columns"] = columns
                    try:
                        s_rows = self._request_json("POST", self.objects_endpoint, single_payload)
                        if isinstance(s_rows, list):
                            all_rows.extend(s_rows)
                    except RuntimeError:
                        continue

        if cache_name:
            self._cache_json(cache_name, all_rows)

        unique_objs = {row.get("i:objectId") for row in all_rows if row.get("i:objectId")}
        log_provenance(
            event_name="objects_fetch",
            endpoint=self.objects_endpoint,
            params={"n_requested": len(clean_ids), "withupperlim": withupperlim},
            object_count=len(unique_objs),
            observation_count=len(all_rows),
            metadata_dir=self.metadata_dir,
        )
        return all_rows
