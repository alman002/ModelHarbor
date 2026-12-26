"""Smoke-test a fresh instance using only the standard library."""

import json, sys
from urllib.request import Request, urlopen

base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8788"


def fetch(path, body=None):
    req = Request(
        base + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=10) as r:
        return json.load(r)


s = fetch("/api/status")
assert fetch("/health")["ready"] and s["active"] == "v1"
probe = {"features": s["probe"]}
before = fetch("/api/predict", probe)
p = fetch("/api/deployment/promote", {"revision": s["revision"]})
after = fetch("/api/predict", probe)
assert (
    after["model_version"] == s["selected"]
    and after["prediction"] != before["prediction"]
)
fetch("/api/deployment/rollback", {"revision": p["revision"]})
restored = fetch("/api/predict", probe)
assert all(before[k] == restored[k] for k in ("model_version", "run_id", "prediction"))
print("PASS: health, real prediction, promotion and exact rollback")
