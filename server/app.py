"""FastAPI + WebSocket server for world-lens interactive inference and telemetry."""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from server.session import ModelRuntime, PlaySession

app = FastAPI(title="world-lens API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

runtime = ModelRuntime()


class ReloadRequest(BaseModel):
    adapter: Optional[str] = None


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "device": str(runtime.device),
        "checkpoints_ready": runtime.checkpoints_ready,
        "active_adapter": runtime.active_adapter,
        "model_config": runtime.model.cfg.to_dict(),
        "num_probes": len(runtime.probes_meta),
    }


@app.get("/api/adapters")
def list_adapters() -> Dict[str, Any]:
    return {
        "active": runtime.active_adapter,
        "adapters": runtime.list_adapters(),
    }


@app.get("/api/model-diff/{adapter_name}")
def get_model_diff(adapter_name: str) -> Dict[str, Any]:
    try:
        return runtime.get_weight_diff(adapter_name)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/probes")
def list_probes() -> Dict[str, Any]:
    return {"probes": runtime.get_probes_catalog()}


@app.post("/api/reload")
def reload_checkpoints(req: ReloadRequest | None = None) -> Dict[str, Any]:
    runtime.reload(adapter_name=req.adapter if req else None)
    return {
        "status": "reloaded",
        "checkpoints_ready": runtime.checkpoints_ready,
        "active_adapter": runtime.active_adapter,
    }


@app.websocket("/ws/play")
async def ws_play(ws: WebSocket) -> None:
    await ws.accept()
    try:
        session = PlaySession(runtime)

        # Immediately send initial step + Logit Lens snapshot on connect
        initial = session.scrub(session.history[-1].step_index)
        await ws.send_json(initial)
        await ws.send_json(session.inspect())

        while True:
            msg = await ws.receive_json()
            msg_type = str(msg.get("type", ""))

            if msg_type == "step":
                action = int(msg.get("action", 0))
                payload = session.step(action)
                await ws.send_json(payload)
                if msg.get("with_lens", False):
                    await ws.send_json(session.inspect())

            elif msg_type == "set_alpha":
                alpha = float(msg.get("alpha", 1.0))
                step_idx = msg.get("step_index")
                payload = session.set_alpha(alpha, step_index=int(step_idx) if step_idx is not None else None)
                await ws.send_json(payload)
                if msg.get("with_lens", True):
                    await ws.send_json(session.inspect(step_index=payload["step_index"]))

            elif msg_type == "set_mode":
                mode = str(msg.get("mode", "anchored"))
                payload = session.set_mode(mode)
                await ws.send_json(payload)

            elif msg_type == "load_probe":
                probe_id = str(msg["probe_id"])
                payload = session.load_probe(probe_id)
                await ws.send_json(payload)
                await ws.send_json(session.inspect(step_index=payload["step_index"]))

            elif msg_type == "reset":
                payload = session.reset()
                await ws.send_json(payload)
                await ws.send_json(session.inspect(step_index=payload["step_index"]))

            elif msg_type == "scrub":
                step_idx = int(msg["step_index"])
                payload = session.scrub(step_idx)
                await ws.send_json(payload)
                await ws.send_json(session.inspect(step_index=step_idx))

            elif msg_type == "inspect":
                step_idx = msg.get("step_index")
                qp = msg.get("query_patch")
                query_patch = (int(qp[0]), int(qp[1])) if qp is not None else None
                res = session.inspect(
                    step_index=int(step_idx) if step_idx is not None else None,
                    query_patch=query_patch,
                )
                await ws.send_json(res)

            elif msg_type == "select_adapter":
                adapter = str(msg["adapter"])
                runtime.reload(adapter_name=adapter)
                payload = session.set_alpha(session.alpha)
                await ws.send_json(payload)
                await ws.send_json(session.inspect(step_index=payload["step_index"]))

            else:
                await ws.send_json({"type": "error", "message": f"Unknown message type: {msg_type}"})

    except (WebSocketDisconnect, RuntimeError):
        return
