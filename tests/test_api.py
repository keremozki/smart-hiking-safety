"""API tests on a recorded replay snapshot: no network, same answer every run."""

import importlib
import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def client(tmp_path_factory, monkeypatch_module):
    data = tmp_path_factory.mktemp("data")
    shutil.copytree(FIXTURES / "replay", data / "replay")
    monkeypatch_module.setenv("HIKESAFE_DATA", str(data))
    import hikesafe.api.app as app_module

    importlib.reload(app_module)
    return TestClient(app_module.app)


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


@pytest.fixture(scope="module")
def snap():
    return json.loads((FIXTURES / "replay" / "taivaskero-demo" / "manifest.json").read_text())


def replay(client, snap, **changes):
    body = dict(snap["request"]) | {"snapshot_id": "taivaskero-demo"} | changes
    return client.post("/api/analyse", json=body)


def test_health_and_presets(client):
    assert client.get("/api/health").json()["ok"]
    ids = [r["id"] for r in client.get("/api/presets").json()["routes"]]
    assert {"hetta-pallas", "pallas-taivaskero", "pieni-karhunkierros"} <= set(ids)


def test_replay_result_shape(client, snap):
    r = replay(client, snap)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["replay"]["id"] == "taivaskero-demo"
    assert j["assessment"]["verdict"] in {"good", "care", "reconsider", "dont_go"}
    assert j["route"]["length_km"] == pytest.approx(7.2, abs=0.2)
    assert len(j["chunks"]) >= 3 and all("eta_mid" in c for c in j["chunks"])
    assert j["checklist"] and j["sources"]
    assert "not a safety guarantee" in j["disclaimer"]


def test_replay_is_deterministic(client, snap):
    a, b = replay(client, snap).json(), replay(client, snap).json()
    assert a["assessment"] == b["assessment"] and a["best_times"] == b["best_times"]


def test_changing_an_input_changes_the_output(client, snap):
    """The demo moment: a later, slower start runs into darkness."""
    day = snap["request"]["start"][:10]
    early = replay(client, snap, start=f"{day}T09:30:00").json()
    late = replay(client, snap, start=f"{day}T12:30:00", pace="slower").json()
    assert late["assessment"]["verdict"] == "dont_go"
    assert any(f["code"] == "darkness" and f["hard_stop"] for f in late["assessment"]["findings"])
    assert early["assessment"]["verdict"] != "dont_go"


def test_replay_outside_recorded_range_is_explained(client, snap):
    r = replay(client, snap, search_days=9)  # different forecast request than recorded
    assert r.status_code == 400 and r.json()["detail"].startswith(
        "Replay snapshot has no saved response"
    )


def test_bad_inputs(client):
    assert (
        client.post("/api/analyse", json={"route": {}, "start": "2026-12-06T10:00"}).status_code
        == 422
    )
    r = client.post(
        "/api/analyse",
        json={
            "route": {"preset_id": "nope"},
            "start": "2026-12-06T10:00",
            "snapshot_id": "taivaskero-demo",
        },
    )
    assert r.status_code == 404
    r = client.post(
        "/api/analyse",
        json={
            "route": {"gpx": "garbage"},
            "start": "2026-12-06T10:00",
            "snapshot_id": "taivaskero-demo",
        },
    )
    assert r.status_code == 400
