#!/usr/bin/env python3
"""Offline Mock SGLang Qwen4 Engine for GPU-less E2E testing of video-agent-gateway.

Implements:
- GET  /health
- GET  /v1/models
- POST /generate (supports max_new_tokens=0 Prefill-Warm + simulated MambaRadixCache hits + SSE streaming)
- POST /v1/chat/completions (streaming & non-streaming)
- POST /abort_request (immediately cancels in-flight generation streams)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from http.server import BaseHTTPRequestHandler
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
import uvicorn

app = FastAPI(title="Mock SGLang Qwen4 Engine")

# Simulated MambaRadixCache prefix store + active abortable request map
_PREFIX_CACHE: list[list[int]] = []
_ACTIVE_ABORTS: dict[str, asyncio.Event] = {}
_STEP_COUNTER = 0

MOCK_TRAJECTORY_RESPONSES = [
    "rotate_head(pan_deg=-30, tilt_deg=-15)",
    "detect_objects(labels=['blue cup', 'coffee table'])",
    "<tool_call>\n<function=approach_object>\n<parameter=object_id>\nblue_cup_01\n</parameter>\n<parameter=standoff_m>\n0.42\n</parameter>\n</function>\n</tool_call>",
    "<tool_call>{\"name\": \"pick_object\", \"arguments\": {\"object_id\": \"blue_cup_01\", \"grasp_mode\": \"side\", \"arm\": \"right\"}}</tool_call>",
    "verify_grasp(arm='right')",
    "retract_arm(arm='right')",
    "set_speed_limit(max_mps=0.4)",
    "navigate_to(target='kitchen_counter', speed='slow')",
    "avoid_obstacle(direction='right', clearance_m=0.4)",
    "check_surface_clearance(surface_id='kitchen_counter_01', min_radius_m=0.2)",
    "place_object(surface_id='kitchen_counter_01', arm='right')",
    "navigate_to(target='home_dock', speed='normal')",
    "<tool_call>{\"name\": \"finish_task\", \"arguments\": {\"summary\": \"已完成蓝色水杯抓放并返回待命点。\"}}</tool_call>",
]


def _longest_cached_prefix(input_ids: list[int]) -> int:
    best = 0
    for cached in _PREFIX_CACHE:
        limit = min(len(cached), len(input_ids))
        matched = 0
        while matched < limit and cached[matched] == input_ids[matched]:
            matched += 1
        # Simulate 64-token page alignment
        aligned = (matched // 64) * 64
        if aligned > best:
            best = aligned
    return best


def _record_prefix(input_ids: list[int]) -> None:
    if len(_PREFIX_CACHE) > 64:
        _PREFIX_CACHE.pop(0)
    _PREFIX_CACHE.append(list(input_ids))


@app.get("/health")
async def health() -> JSONResponse:
    return JSONResponse({"status": "ok", "mock": True})


@app.get("/v1/models")
async def list_models() -> JSONResponse:
    return JSONResponse(
        {
            "object": "list",
            "data": [{"id": "Qwen/Qwen4-35B-A3B-FP8-mock", "object": "model"}],
        }
    )


@app.post("/abort_request")
async def abort_request(request: Request) -> JSONResponse:
    body = await request.json()
    rid = str(body.get("rid", ""))
    ev = _ACTIVE_ABORTS.get(rid)
    if ev is not None:
        ev.set()
    return JSONResponse({"rid": rid, "aborted": True})


@app.post("/generate")
async def generate(request: Request) -> Any:
    global _STEP_COUNTER
    body = await request.json()
    rid = str(body.get("rid") or f"mock_{int(time.time() * 1000)}")
    input_ids: list[int] = body.get("input_ids") or []
    sampling = body.get("sampling_params") or {}
    max_new = int(sampling.get("max_new_tokens", 64))
    stream = bool(body.get("stream", False))

    prompt_tokens = len(input_ids) if input_ids else max(16, len(str(body.get("text", ""))) // 3)
    cached_tokens = _longest_cached_prefix(input_ids) if input_ids else 0

    if max_new == 0:
        await asyncio.sleep(0.015)
        if input_ids:
            _record_prefix(input_ids)
        return JSONResponse(
            {
                "text": "",
                "meta_info": {
                    "prompt_tokens": prompt_tokens,
                    "cached_tokens": cached_tokens,
                    "completion_tokens": 0,
                    "finish_reason": {"type": "length"},
                },
            }
        )

    if input_ids:
        _record_prefix(input_ids)

    # Detect epoch summary or watch check based on max_new_tokens heuristic
    if max_new == 64:
        output_text = "continue"
    elif max_new == 384:
        output_text = "已完成前期定位与接近，当前状态正常，继续前往目标点执行下一子任务。"
    else:
        output_text = MOCK_TRAJECTORY_RESPONSES[_STEP_COUNTER % len(MOCK_TRAJECTORY_RESPONSES)]
        _STEP_COUNTER += 1

    abort_ev = asyncio.Event()
    _ACTIVE_ABORTS[rid] = abort_ev

    if not stream:
        await asyncio.sleep(0.02)
        _ACTIVE_ABORTS.pop(rid, None)
        return JSONResponse(
            {
                "text": output_text,
                "meta_info": {
                    "prompt_tokens": prompt_tokens,
                    "cached_tokens": cached_tokens,
                    "completion_tokens": max(1, len(output_text) // 4),
                    "finish_reason": {"type": "stop"},
                },
            }
        )

    async def sse_gen():
        try:
            chunks = [output_text[: len(output_text) // 2], output_text]
            for idx, cum in enumerate(chunks):
                if abort_ev.is_set():
                    return
                await asyncio.sleep(0.01)
                payload = {
                    "text": cum,
                    "meta_info": {
                        "prompt_tokens": prompt_tokens,
                        "cached_tokens": cached_tokens,
                        "completion_tokens": max(1, len(cum) // 4),
                        "finish_reason": {"type": "stop"} if idx == len(chunks) - 1 else None,
                    },
                }
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            _ACTIVE_ABORTS.pop(rid, None)

    return StreamingResponse(sse_gen(), media_type="text/event-stream")


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Any:
    body = await request.json()
    rid = str(body.get("rid") or f"chat_{int(time.time() * 1000)}")
    stream = bool(body.get("stream", False))
    abort_ev = asyncio.Event()
    _ACTIVE_ABORTS[rid] = abort_ev

    if not stream:
        _ACTIVE_ABORTS.pop(rid, None)
        return JSONResponse(
            {
                "id": f"chatcmpl-{rid}",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "mock ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 64,
                    "completion_tokens": 2,
                    "prompt_tokens_details": {"cached_tokens": 0},
                },
            }
        )

    async def sse_chat():
        try:
            for piece in ["mock ", "stream ", "ok"]:
                if abort_ev.is_set():
                    return
                await asyncio.sleep(0.02)
                evt = {
                    "id": f"chatcmpl-{rid}",
                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(evt)}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            _ACTIVE_ABORTS.pop(rid, None)

    return StreamingResponse(sse_chat(), media_type="text/event-stream")


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Mock SGLang Qwen4 server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
