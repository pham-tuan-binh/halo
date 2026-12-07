"""The Space's HTTP server: the static viewer and recordings, plus a small API that runs cells.

    python -m abc_space.server            # http://localhost:7860

Static: ``/`` the viewer (``web/``), ``/data`` the curated recordings, ``/live`` the scenes and frames of live
sessions. API: ``/api/config``; ``POST /api/sessions`` starts a session (a fresh scene, or a recording up to a
turn), ``POST /api/sessions/<id>/{cell,teacher,model}`` runs the next turn and returns what is new,
``DELETE /api/sessions/<id>`` ends it. One session per browser (a cookie); the pool's limits apply to all.
"""

from __future__ import annotations

import base64
import dataclasses
import json
import logging
import os
import secrets
import threading
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .config import SpaceConfig
from .model import ModelEndpoint, ModelUnavailable
from .session import SessionLimit, SessionPool, StartSpec

logger = logging.getLogger(__name__)
_COOKIE = "abc_client"
_REAP_EVERY_S = 15.0


class StartRequest(BaseModel):
    recording: str | None = None
    turn: int | None = Field(
        default=None, ge=1, le=20
    )  # take over before this turn of the recording
    task: str | None = None
    seed: int | None = Field(default=None, ge=0, le=10**6)
    perturbation: str = Field(default="mild", pattern="^(none|mild|strong)$")


class CellRequest(BaseModel):
    code: str = Field(max_length=12000)


def _start_spec(cfg: SpaceConfig, req: StartRequest) -> StartSpec:
    if req.recording:
        index = json.loads((cfg.data / "index.json").read_text())["episodes"]
        entry = next((e for e in index if e["id"] == req.recording), None)
        if entry is None:
            raise HTTPException(404, "no such recording")
        ep = json.loads((cfg.data / entry["path"] / "episode.json").read_text())
        upto = (req.turn or 1) - 1
        return StartSpec(
            task=ep["task"],
            seed=int(ep["seed"]),
            perturbation=ep["perturbation"],
            sdk_profile=ep["sdk_profile"],
            execution_offset_m=float(ep.get("execution_offset_m") or 0.0),
            end_on_success=ep.get("end_on_success"),
            reset=ep.get("start_state"),
            prefix=[t["reply"] for t in ep["turns"][:upto]],
        )
    from abc_rl.tasks import get_task  # noqa: PLC0415

    try:
        get_task(req.task or "")
    except Exception:
        raise HTTPException(400, f"unknown task {req.task!r}") from None
    return StartSpec(task=str(req.task), seed=int(req.seed or 0), perturbation=req.perturbation)


def demo_tasks() -> list[dict[str, Any]]:
    """The tasks a visitor can start: the training families' rung tasks and their full tasks."""
    from abc_rl.tasks import RUNG_LADDERS, get_task, rung_task_name  # noqa: PLC0415

    out = []
    for scene, ladder in RUNG_LADDERS.items():
        spec = get_task(scene)
        if spec.tier == "heldout":
            continue
        for name in [*(rung_task_name(scene, r) for r in ladder), scene]:
            out.append({"name": name, "memory_gb": get_task(name).peak_memory_gb or 2.0})
    return out


def _encode(delta: dict[str, Any], session: Any) -> dict[str, Any]:
    out = dict(delta)
    out["qpos"] = base64.b64encode(delta["qpos"]).decode()
    base = f"/live/sessions/{session.id}"
    for turn in out["turns"]:
        for im in turn["images"]:
            im["url"] = f"{base}/{im['path']}"
    return out


def fetch_recordings(cfg: SpaceConfig) -> SpaceConfig:
    """With ``data_repo`` set, download the recordings without their frames; the browser loads those from the Hub."""
    if not cfg.data_repo:
        return cfg
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    repo, _, revision = cfg.data_repo.partition("@")
    local = cfg.workdir / "data"
    frames_here = (
        os.environ.get("ABC_SPACE_DATA_FRAMES") == "server"
    )  # a private repo: browsers cannot read it
    patterns = [
        "index.json",
        "episodes/*/episode.json",
        "episodes/*/*.bin.gz",
        "scenes/**",
        "assets/**",
    ]
    snapshot_download(
        repo,
        repo_type="dataset",
        revision=revision or None,
        local_dir=local,
        allow_patterns=None if frames_here else patterns,
        token=os.environ.get("HF_TOKEN") or None,
    )
    url = (
        ""
        if frames_here
        else f"https://huggingface.co/datasets/{repo}/resolve/{revision or 'main'}"
    )
    return dataclasses.replace(cfg, data=local, data_url=cfg.data_url or url)


def build_app(cfg: SpaceConfig | None = None) -> FastAPI:
    cfg = fetch_recordings(cfg or SpaceConfig.from_env())
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    pool = SessionPool(cfg.limits, cfg.contract, cfg.workdir) if cfg.live else None
    model = ModelEndpoint(cfg.base_url, cfg.model, cfg.api_key, cfg.contract)
    owners: dict[str, str] = {}  # browser cookie -> its session

    def reaper() -> None:
        while True:
            time.sleep(_REAP_EVERY_S)
            for sid in pool.reap():
                logger.info("session %s ended (idle or too long)", sid)

    if pool is not None:
        (cfg.workdir / "sessions").mkdir(parents=True, exist_ok=True)
        (cfg.workdir / "scenes").mkdir(parents=True, exist_ok=True)
        (cfg.workdir / "assets").mkdir(parents=True, exist_ok=True)
        threading.Thread(target=reaper, name="abc-reaper", daemon=True).start()

    def client(request: Request, response: Response) -> str:
        cid = request.cookies.get(_COOKIE)
        if not cid:
            cid = secrets.token_hex(12)
            response.set_cookie(_COOKIE, cid, httponly=True, samesite="lax")
        return cid

    def owned(request: Request, sid: str) -> Any:
        if pool is None or owners.get(request.cookies.get(_COOKIE, "")) != sid:
            raise HTTPException(404, "no such session (it may have ended after being idle)")
        try:
            return pool.get(sid)
        except KeyError:
            raise HTTPException(
                404, "this session has ended (idle timeout or time limit)"
            ) from None

    @app.get("/api/config")
    def config() -> dict[str, Any]:
        return {
            "live": pool is not None,
            "data_url": cfg.data_url,
            "model": model.status()
            if pool is not None
            else {"state": "off", "detail": "This copy runs no simulator."},
            "limits": {**cfg.limits.__dict__, **(pool.status() if pool else {})},
        }

    @app.get("/api/tasks")
    def tasks() -> dict[str, Any]:
        return {"tasks": demo_tasks()}

    @app.post("/api/sessions")
    async def start(req: StartRequest, request: Request, response: Response) -> dict[str, Any]:
        if pool is None:
            raise HTTPException(503, "This copy of the viewer runs no simulator.")
        cid = client(request, response)
        if cid in owners:  # one session per browser: a new one replaces the old
            pool.close(owners.pop(cid))
        spec = _start_spec(cfg, req)
        try:
            session = await run_in_threadpool(pool.create, spec)
        except SessionLimit as exc:
            raise HTTPException(429, str(exc)) from None
        owners[cid] = session.id
        with session.lock:
            delta = session.delta()
        reset_images = [
            {**im, "url": f"/live/sessions/{session.id}/{im['path']}"}
            for im in session.reset_images
        ]
        return {
            "id": session.id,
            "task": spec.task,
            "seed": spec.seed,
            "perturbation": spec.perturbation,
            "sdk_profile": spec.sdk_profile,
            "instruction": (session.trajectory.info.get("abc") or {}).get("instruction", ""),
            "system": next(
                (m.content for m in session.trajectory.messages if m.role == "system"), ""
            ),
            "scene": f"/live/{session.scene}",
            "assets": "/live/assets",
            "nq": int(session.env.backend.sim.model.nq),
            "reset_images": reset_images,
            "from_recording": req.recording,
            "prefix_turns": len(spec.prefix),
            "limits": cfg.limits.__dict__,
            "delta": _encode(delta, session),
        }

    async def _step(request: Request, sid: str, action: str, *args: Any) -> dict[str, Any]:
        session = owned(request, sid)
        try:
            delta = await run_in_threadpool(pool.run, sid, action, *args)
        except SessionLimit as exc:
            raise HTTPException(429, str(exc)) from None
        except ModelUnavailable as exc:
            raise HTTPException(503, str(exc)) from None
        return _encode(delta, session)

    @app.post("/api/sessions/{sid}/cell")
    async def cell(sid: str, req: CellRequest, request: Request) -> dict[str, Any]:
        return await _step(request, sid, "cell", req.code)

    @app.post("/api/sessions/{sid}/teacher")
    async def teacher(sid: str, request: Request) -> dict[str, Any]:
        return await _step(request, sid, "teacher")

    @app.post("/api/sessions/{sid}/model")
    async def model_turn(sid: str, request: Request) -> dict[str, Any]:
        session = owned(request, sid)
        try:
            reply = await run_in_threadpool(model.reply, session.messages())
        except ModelUnavailable as exc:
            raise HTTPException(503, str(exc)) from None
        return await _step(request, sid, "reply", reply)

    @app.delete("/api/sessions/{sid}")
    def end(sid: str, request: Request) -> dict[str, Any]:
        owned(request, sid)
        pool.close(sid)
        owners.pop(request.cookies.get(_COOKIE, ""), None)
        return {"ended": sid}

    @app.exception_handler(Exception)
    async def failed(request: Request, exc: Exception) -> JSONResponse:
        logger.warning("request failed: %s", request.url.path, exc_info=exc)
        return JSONResponse(
            {"detail": f"{type(exc).__name__}: the simulator could not do that"}, status_code=500
        )

    if pool is not None:
        app.mount("/live", StaticFiles(directory=cfg.workdir), name="live")
    if cfg.data.is_dir():
        app.mount("/data", StaticFiles(directory=cfg.data), name="data")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(cfg.web / "index.html")

    @app.get("/WRITEUP.md")
    def writeup() -> FileResponse:
        return FileResponse(
            cfg.web.parent / "WRITEUP.md", media_type="text/markdown; charset=utf-8"
        )

    app.mount("/", StaticFiles(directory=cfg.web), name="web")
    return app


def main() -> None:
    import uvicorn  # noqa: PLC0415

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    from abc_halo.runtime import select_gl_backend  # noqa: PLC0415

    select_gl_backend()
    uvicorn.run(
        build_app(), host="0.0.0.0", port=int(os.environ.get("PORT", 7860)), log_level="info"
    )


if __name__ == "__main__":
    main()
