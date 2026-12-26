"""FastAPI application; local experiments and a small transactional release controller."""

from contextlib import asynccontextmanager
from pathlib import Path
import hashlib
import json
import os

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .experiment import LABELS, build, default_home, infer
from .registry import GateError, apply, state

STATIC = Path(__file__).with_name("static")


class Probe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    features: list[FiniteFloat] = Field(min_length=10, max_length=10)


class Change(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: int = Field(ge=1)


def make_app(home=None, profile=None):
    folder = Path(home if home is not None else default_home()).resolve()
    options = {}

    @asynccontextmanager
    async def lifespan(app):
        report = build(folder, profile or os.getenv("MODELHARBOR_PROFILE", "demo"))
        models = {}
        for v, digest in report["checksums"].items():
            data = (folder / (v + ".json")).read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise RuntimeError("Model artifact checksum mismatch: " + v)
            models[v] = json.loads(data)
        options.update(report=report, models=models)
        yield
        options.clear()

    app = FastAPI(title="ModelHarbor", version="1.0.0", lifespan=lifespan)
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["127.0.0.1", "localhost", "testserver", "[::1]"],
    )

    @app.middleware("http")
    async def local_write_guard(request: Request, call_next):
        if request.method == "POST":
            origin = request.headers.get("origin")
            if origin is not None and origin != str(request.base_url).rstrip("/"):
                return JSONResponse(
                    {"detail": "Cross-origin writes are not supported."},
                    status_code=403,
                )
            if (
                request.headers.get("content-type", "").split(";")[0]
                != "application/json"
            ):
                return JSONResponse({"detail": "JSON requests only."}, status_code=415)
        return await call_next(request)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/assets", StaticFiles(directory=STATIC), name="assets")

    @app.get("/health")
    def health():
        s = state(folder)
        return {
            "ready": True,
            "model_version": s["active"],
            "deployment_revision": s["revision"],
        }

    @app.get("/api/status")
    def status():
        r = options["report"]
        return {
            **state(folder),
            "labels": LABELS,
            "validation_mae": r["validation_mae"],
            "selected": r["selected"],
            "test_mae": r["selected_test_mae"],
            "split": r["split"],
            "profile": r["profile"],
            "runs": r["runs"],
            "probe": r["synthetic_probe"],
        }

    @app.post("/api/predict")
    def predict(payload: Probe):
        if any(abs(x) > 8 for x in payload.features):
            raise HTTPException(422, "Synthetic features must be within [-8,8].")
        s = state(folder)
        key = s["active"]
        return {
            "prediction": infer(options["models"][key], payload.features),
            "model_version": key,
            "run_id": options["report"]["runs"][key],
            "deployment_revision": s["revision"],
        }

    @app.post("/api/deployment/{action}")
    def deploy(action: str, payload: Change):
        if action not in {"promote", "rollback"}:
            raise HTTPException(404, "Unknown action.")
        try:
            return apply(folder, options["report"], action, payload.revision)
        except GateError as e:
            raise HTTPException(409, str(e)) from e

    @app.get("/api/runs/{version}")
    def run(version: str):
        from mlflow import MlflowClient

        if version not in LABELS:
            raise HTTPException(404, "Unknown version.")
        c = MlflowClient(tracking_uri="sqlite:///" + str(folder / "tracking.db"))
        actual = c.get_run(options["report"]["runs"][version])
        return {
            "version": version,
            "status": actual.info.status,
            "run_id": actual.info.run_id,
            "parameters": actual.data.params,
            "metrics": actual.data.metrics,
        }

    return app


app = make_app()
