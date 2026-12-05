"""HTTP fetching with a local cache, plus record/replay snapshots for reproducible demos.

Modes:
- live:   fetch over HTTP, cache responses in SQLite for `ttl_s` seconds.
- record: like live, and also write every response into a snapshot folder.
- replay: read only from a snapshot folder; never touches the network.

A snapshot's request keys depend only on the request parameters, so replaying the same
analysis (same route, same start time, same pinned "now") hits the same keys.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx


class FetchError(RuntimeError):
    pass


class ReplayMissError(FetchError):
    """The replay snapshot has no response for this request (inputs differ from the recording)."""


def request_key(url: str, params: dict[str, Any]) -> str:
    canon = url + "?" + "&".join(f"{k}={params[k]}" for k in sorted(params))
    return hashlib.sha256(canon.encode()).hexdigest()[:32]


@dataclass
class FetchResult:
    data: Any
    fetched_at: float  # unix seconds of the original network fetch
    from_cache: bool


class Fetcher:
    def __init__(
        self,
        mode: str = "live",
        cache_path: Path | None = None,
        snapshot_dir: Path | None = None,
        ttl_s: float = 1800.0,
        client: httpx.Client | None = None,
    ) -> None:
        if mode not in {"live", "record", "replay"}:
            raise ValueError(f"Unknown fetch mode '{mode}'")
        if mode in {"record", "replay"} and snapshot_dir is None:
            raise ValueError(f"Mode '{mode}' needs a snapshot_dir")
        self.mode = mode
        self.ttl_s = ttl_s
        self.snapshot_dir = snapshot_dir
        self._client = client or httpx.Client(timeout=30.0, headers={"User-Agent": "hikesafe/0.1"})
        self._db: sqlite3.Connection | None = None
        if cache_path is not None and mode != "replay":
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(cache_path, check_same_thread=False)
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, body TEXT, fetched_at REAL)"
            )
        if mode == "record" and snapshot_dir is not None:
            (snapshot_dir / "responses").mkdir(parents=True, exist_ok=True)

    def get_text(self, url: str, params: dict[str, Any] | None = None) -> FetchResult:
        """Like get_json for non-JSON bodies (XML feeds). Cached and replayed the same way."""
        return self.get_json(url, params or {}, as_text=True)

    def get_json(self, url: str, params: dict[str, Any], as_text: bool = False) -> FetchResult:
        key = request_key(url, params)
        if self.mode == "replay":
            return self._from_snapshot(key, url)

        cached = self._from_cache(key)
        if cached is not None:
            if self.mode == "record":
                self._to_snapshot(key, url, params, cached)
            return cached

        try:
            resp = self._client.get(url, params=params)
        except httpx.HTTPError as exc:
            raise FetchError(f"Network error calling {url}: {exc}") from exc
        if resp.status_code != 200:
            reason = resp.text[:300]
            raise FetchError(f"{url} answered {resp.status_code}: {reason}")
        data = resp.text if as_text else resp.json()
        if isinstance(data, dict) and data.get("error"):
            raise FetchError(f"{url} refused the request: {data.get('reason')}")
        result = FetchResult(data, time.time(), False)
        if self._db is not None:
            self._db.execute(
                "INSERT OR REPLACE INTO cache VALUES (?, ?, ?)",
                (key, json.dumps(data), result.fetched_at),
            )
            self._db.commit()
        if self.mode == "record":
            self._to_snapshot(key, url, params, result)
        return result

    # --- cache ---------------------------------------------------------------------------------
    def _from_cache(self, key: str) -> FetchResult | None:
        if self._db is None:
            return None
        row = self._db.execute("SELECT body, fetched_at FROM cache WHERE k = ?", (key,)).fetchone()
        if row is None or time.time() - row[1] > self.ttl_s:
            return None
        return FetchResult(json.loads(row[0]), row[1], True)

    # --- snapshots -----------------------------------------------------------------------------
    def _snapshot_file(self, key: str) -> Path:
        assert self.snapshot_dir is not None
        return self.snapshot_dir / "responses" / f"{key}.json"

    def _to_snapshot(self, key: str, url: str, params: dict[str, Any], res: FetchResult) -> None:
        payload = {"url": url, "params": params, "fetched_at": res.fetched_at, "data": res.data}
        self._snapshot_file(key).write_text(json.dumps(payload), encoding="utf-8")

    def _from_snapshot(self, key: str, url: str) -> FetchResult:
        path = self._snapshot_file(key)
        if not path.exists():
            raise ReplayMissError(
                f"Replay snapshot has no saved response for this request to {url}. "
                "Replay only works for the exact route and start time that were recorded."
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        return FetchResult(payload["data"], payload["fetched_at"], True)
