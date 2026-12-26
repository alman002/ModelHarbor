import hashlib
import json

import pytest
from fastapi.testclient import TestClient
from mlflow import MlflowClient

from modelharbor import experiment as ex
from modelharbor.api import make_app


@pytest.fixture(scope="module")
def home(tmp_path_factory):
    h = tmp_path_factory.mktemp("harbor")
    ex.build(h)
    return h


@pytest.fixture
def client(home):
    with TestClient(make_app(home)) as c:
        yield c


def test_disjoint_covering_split():
    a, b, c = map(set, ex.splits(442))
    assert [len(a), len(b), len(c)] == [264, 89, 89]
    assert not (a & b or a & c or b & c) and len(a | b | c) == 442


def test_selection_isolation(monkeypatch):
    models, old = ex.fit()
    x, y = ex.load_diabetes(return_X_y=True, scaled=False)
    te = ex.splits(len(y))[2]
    y[te] += 10000
    monkeypatch.setattr(ex, "load_diabetes", lambda **kw: (x, y))
    changed, new = ex.fit()
    assert models == changed and old["validation_mae"] == new["validation_mae"]
    assert old["selected"] == new["selected"] and new["selected_test_mae"] > 9000


def test_tree_threshold_precision():
    model = {
        "type": "forest",
        "trees": [
            {
                "left": [1, -1, -1],
                "right": [2, -1, -1],
                "feature": [0, -2, -2],
                "threshold": [1 - 1e-9, -2, -2],
                "value": [0, 11, 22],
            }
        ],
    }
    assert ex.infer(model, [1] * 10) == 22


def test_mlflow_runs_logged(home):
    r = json.loads((home / "manifest.json").read_text())
    c = MlflowClient(tracking_uri="sqlite:///" + str(home / "tracking.db"))
    assert len(set(r["runs"].values())) == 3
    for v, rid in r["runs"].items():
        run = c.get_run(rid)
        assert (
            run.info.status == "FINISHED"
            and run.data.metrics["validation_mae"] == r["validation_mae"][v]
        )
        assert ("final_holdout_mae" in run.data.metrics) == (v == r["selected"])
        assert c.list_artifacts(rid, "model")[0].path == "model/" + v + ".json"
        assert (
            hashlib.sha256((home / (v + ".json")).read_bytes()).hexdigest()
            == r["checksums"][v]
        )


def test_rollback_restores_predictions_and_survives_restart(client, home):
    s = client.get("/api/status").json()
    data = {"features": ex.PROBE}
    original = client.post("/api/predict", json=data).json()
    assert (
        client.post(
            "/api/deployment/rollback", json={"revision": s["revision"]}
        ).status_code
        == 409
    )
    promoted = client.post("/api/deployment/promote", json={"revision": s["revision"]})
    assert promoted.status_code == 200
    middle = client.post("/api/predict", json=data).json()
    assert (
        middle["model_version"] == s["selected"]
        and middle["prediction"] != original["prediction"]
    )
    assert (
        client.post(
            "/api/deployment/promote", json={"revision": s["revision"]}
        ).status_code
        == 409
    )
    assert (
        client.post(
            "/api/deployment/promote", json={"revision": s["revision"] + 1}
        ).status_code
        == 409
    )
    assert (
        client.post(
            "/api/deployment/rollback", json={"revision": s["revision"] + 1}
        ).status_code
        == 200
    )
    with TestClient(make_app(home)) as again:
        restored = again.post("/api/predict", json=data).json()
        assert all(
            original[k] == restored[k]
            for k in ("prediction", "model_version", "run_id")
        )
        assert restored["deployment_revision"] == original["deployment_revision"] + 2
        assert [e["action"] for e in again.get("/api/status").json()["events"][:3]] == [
            "rollback",
            "promote",
            "initialize",
        ]


def test_gate_refuses_weak_winner(home):
    from modelharbor.registry import apply, state, GateError

    report = {"selected": "v2", "validation_mae": {"v1": 50, "v2": 49.5}}
    with pytest.raises(GateError):
        apply(home, report, "promote", state(home)["revision"])


@pytest.mark.parametrize(
    "payload",
    [
        {"features": [0] * 9},
        {"features": [9] * 10},
        {"features": [0] * 10, "name": "not accepted"},
        {"features": ["nan"] * 10},
    ],
)
def test_input_contract(client, payload):
    assert client.post("/api/predict", json=payload).status_code == 422


def test_origin_guard(client):
    assert (
        client.post(
            "/api/deployment/promote",
            json={"revision": 1},
            headers={"Origin": "https://example.com"},
        ).status_code
        == 403
    )
    assert client.post("/api/predict", content="hello").status_code == 415


def test_dashboard_and_provenance(client):
    assert client.get("/").status_code == 200
    assert (
        client.get("/health").json()["ready"]
        and client.get("/assets/style.css").status_code == 200
    )
    assert client.get("/api/runs/v2").json()["status"] == "FINISHED"
    assert client.get("/api/runs/invalid").status_code == 404


def test_corrupted_artifact_refused(tmp_path):
    ex.build(tmp_path)
    (tmp_path / "v1.json").write_text("{}")
    with pytest.raises(RuntimeError, match="checksum"):
        with TestClient(make_app(tmp_path)):
            pass


def test_foreign_profile_refused(home):
    with pytest.raises(ValueError, match="separate state"):
        ex.build(home, "full")
