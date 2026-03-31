from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from environment import CustomerSupportTriageProEnvironment


app = FastAPI(title="Customer Support Triage Pro Environment", version="1.0.0")
env = CustomerSupportTriageProEnvironment()


class ResetRequest(BaseModel):
    task_id: Optional[str] = None


class StepRequest(BaseModel):
    action: Dict[str, Any]


@app.get("/")
def healthcheck() -> Dict[str, str]:
    return {"status": "ok", "name": "Customer Support Triage Pro Environment"}


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/reset")
def reset(request: ResetRequest | None = None) -> Dict[str, Any]:
    try:
        observation = env.reset(task_id=request.task_id if request else None)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"observation": observation}


@app.get("/state")
def state() -> Dict[str, Any]:
    try:
        return {"observation": env.state()}
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/state")
def state_post() -> Dict[str, Any]:
    return state()


@app.post("/step")
def step(request: StepRequest) -> Dict[str, Any]:
    try:
        observation, reward, done, info = env.step(request.action)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "observation": observation,
        "reward": reward,
        "done": done,
        "info": info,
    }
