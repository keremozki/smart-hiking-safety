"""Firebase Cloud Function: serves the FastAPI app under /api (Hosting rewrites /api/** here).

The engine, model and demo snapshot are copied next to this file by scripts/build_functions.py
(run automatically before `firebase deploy`).
"""

import os
from pathlib import Path

HERE = Path(__file__).parent
# Only /tmp is writable on Cloud Functions; the model and demo data ship read-only.
os.environ.setdefault("HIKESAFE_CACHE", "/tmp/hikesafe-cache.sqlite")
os.environ.setdefault("HIKESAFE_MODELS", str(HERE / "models"))
os.environ.setdefault("HIKESAFE_REPLAY", str(HERE / "replay"))
os.environ.setdefault("HIKESAFE_READ_ONLY", "1")

from a2wsgi import ASGIMiddleware  # noqa: E402
from firebase_functions import https_fn, options  # noqa: E402

_wsgi = None


def _app():
    # Imported lazily so deploy-time discovery stays fast; the first request pays the import.
    global _wsgi
    if _wsgi is None:
        from hikesafe.api.app import app

        _wsgi = ASGIMiddleware(app)
    return _wsgi


@https_fn.on_request(
    region="europe-north1",  # Hamina, Finland
    memory=options.MemoryOption.GB_1,
    cpu=1,
    timeout_sec=120,
    max_instances=2,  # caps worst-case cost; 2 x 10 concurrent requests is plenty for demos
    concurrency=10,
)
def api(req: https_fn.Request) -> https_fn.Response:
    return https_fn.Response.from_app(_app(), req.environ)
