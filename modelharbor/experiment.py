"""Reproducible training. The final holdout is evaluated only after validation selection."""

from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 41
PROBE = [0.3, -0.5, 0.6, 0, 0.2, -0.2, 0.1, 0.3, 0.4, -0.3]
LABELS = {"v1": "Training mean", "v2": "Ridge", "v3": "Random forest"}


def dump(path, obj):
    text = json.dumps(obj, indent=2, allow_nan=False, sort_keys=True) + "\n"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def splits(n, seed=SEED):
    trainval, test = train_test_split(np.arange(n), test_size=0.20, random_state=seed)
    train, val = train_test_split(trainval, test_size=0.25, random_state=seed + 1)
    return train, val, test


def candidates(profile):
    if profile not in {"demo", "full"}:
        raise ValueError("unknown experiment profile")
    return {
        "v1": DummyRegressor(strategy="mean"),
        "v2": Ridge(alpha=10),
        "v3": RandomForestRegressor(
            n_estimators=48 if profile == "demo" else 256,
            min_samples_leaf=4,
            random_state=SEED,
            n_jobs=1,
        ),
    }


def encode(model, key):
    """Plain numbers only: no Python pickle deserialization during serving."""
    if key == "v1":
        return {"type": "constant", "bias": float(model.constant_.item())}
    if key == "v2":
        return {
            "type": "linear",
            "bias": float(model.intercept_),
            "weights": model.coef_.tolist(),
        }
    trees = []
    for est in model.estimators_:
        t = est.tree_
        trees.append(
            {
                "left": t.children_left.tolist(),
                "right": t.children_right.tolist(),
                "feature": t.feature.tolist(),
                "threshold": t.threshold.tolist(),
                "value": t.value[:, 0, 0].tolist(),
            }
        )
    return {"type": "forest", "trees": trees}


def infer(model, features):
    if model["type"] == "constant":
        return model["bias"]
    if model["type"] == "linear":
        return model["bias"] + float(np.dot(features, model["weights"]))
    x = np.asarray(features, dtype=np.float32)
    outputs = []
    for t in model["trees"]:
        n = 0
        while t["left"][n] != -1:
            n = (
                t["left"][n]
                if float(x[t["feature"][n]]) <= t["threshold"][n]
                else t["right"][n]
            )
        outputs.append(t["value"][n])
    return sum(outputs) / len(outputs)


def choose(scores):
    # Stable tie-break, independent of the final test.
    return min(scores, key=lambda k: (scores[k], k))


def fit(profile="demo"):
    x, y = load_diabetes(return_X_y=True, scaled=False)
    tr, va, te = splits(len(y))
    scaler = StandardScaler().fit(x[tr])
    train, valid = scaler.transform(x[tr]), scaler.transform(x[va])
    fitted, models, scores, params = {}, {}, {}, {}
    for key, model in candidates(profile).items():
        fitted[key] = model.fit(train, y[tr])
        models[key] = encode(model, key)
        pred = model.predict(valid)
        proxy = [infer(models[key], row) for row in valid]
        np.testing.assert_allclose(proxy, pred, rtol=1e-9, atol=1e-9)
        scores[key] = float(mean_absolute_error(y[va], pred))
        params[key] = {k: v for k, v in model.get_params().items() if v is not None}
    winner = choose(scores)
    final_mae = float(
        mean_absolute_error(y[te], fitted[winner].predict(scaler.transform(x[te])))
    )
    return models, {
        "seed": SEED,
        "profile": profile,
        "split": {"train": len(tr), "validation": len(va), "test": len(te)},
        "validation_mae": scores,
        "selected": winner,
        "selected_test_mae": final_mae,
        "parameters": params,
        "synthetic_probe": PROBE,
        "probe_predictions": {k: infer(m, PROBE) for k, m in models.items()},
    }


def build(home, profile="demo"):
    """Initialize once. An OS lock prevents overlapping local builds."""
    import fcntl
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    from mlflow import MlflowClient
    from .registry import initialize

    home = Path(home).resolve()
    home.mkdir(exist_ok=True, parents=True)
    with (home / "init.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if (home / "manifest.json").exists():
            manifest = json.loads((home / "manifest.json").read_text())
            if manifest["profile"] != profile:
                raise ValueError(
                    "Use a separate state directory for a different profile."
                )
            return manifest
        models, report = fit(profile)
        # The MLflow SQLite tracking store contains actual runs, parameters, metrics and JSON artifacts.
        client = MlflowClient(tracking_uri="sqlite:///" + str(home / "tracking.db"))
        name = "ModelHarbor-" + profile
        ex = client.get_experiment_by_name(name)
        eid = (
            ex.experiment_id
            if ex
            else client.create_experiment(
                name, artifact_location=(home / "artifacts").as_uri()
            )
        )
        report["runs"] = {}
        report["checksums"] = {}
        for key, model in models.items():
            path = home / (key + ".json")
            dump(path, model)
            report["checksums"][key] = hashlib.sha256(path.read_bytes()).hexdigest()
            run = client.create_run(
                eid,
                run_name=LABELS[key],
                tags={
                    "version": key,
                    "protocol": "holdout-v1",
                    "scope": "numerical-demo",
                },
            )
            rid = run.info.run_id
            for k, v in report["parameters"][key].items():
                client.log_param(rid, k, str(v))
            client.log_param(rid, "split_seed", SEED)
            client.log_metric(rid, "validation_mae", report["validation_mae"][key])
            if key == report["selected"]:
                client.log_metric(rid, "final_holdout_mae", report["selected_test_mae"])
            client.log_artifact(rid, str(path), "model")
            client.set_terminated(rid)
            report["runs"][key] = rid
        initialize(home)
        dump(home / "manifest.json", report)
        return report


def default_home():
    return Path(os.environ.get("MODELHARBOR_HOME", ".modelharbor"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--profile", choices=["demo", "full"], default="demo")
    p.add_argument("--home", type=Path, default=None)
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    out = build(a.home or default_home(), a.profile)
    public = {k: v for k, v in out.items() if k not in {"runs", "checksums"}}
    if a.report:
        dump(a.report, public)
    print(json.dumps(public, indent=2))
