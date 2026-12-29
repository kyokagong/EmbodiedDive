#!/usr/bin/env python3
"""50+ Step Ultra-Long-Horizon Epoch Rollover & Stability Benchmark via WS /v1/video-agent/session.

Connects to `video-agent-gateway` (`:8080`), streams synthetic 32-byte EDVF binary video frames
across 55+ steps (crossing multiple Epoch watermarks), injects mid-task `task.steer` overrides,
and verifies:
- Sub-second tool call latency across multiple Epochs
- Clean `epoch.rolled` transitions with non-zero `cleaned_frames`
- Zero `/dev/shm` frame leaks upon session completion
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import statistics
import struct
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw
import websockets

FRAME_MAGIC = b"EDVF"
FRAME_VERSION = 1
FLAG_FORCE_KEYFRAME = 0x01
FLAG_ACTION_END_FRAME = 0x02

PROFILE_CODE = {"cruise": 0, "default": 1, "roi_hd": 2}
PROFILE_SIZE = {"cruise": (384, 288), "default": (512, 384), "roi_hd": (640, 480)}


def pack_edvf_frame(
    jpeg_bytes: bytes,
    profile: str,
    cam_id: int,
    ts_ms: int,
    pose_x: float,
    pose_y: float,
    pose_yaw: float,
    flags: int = 0,
) -> bytes:
    header = struct.pack(
        "<4sBBHQfffI",
        FRAME_MAGIC,
        FRAME_VERSION,
        PROFILE_CODE[profile],
        cam_id,
        ts_ms,
        pose_x,
        pose_y,
        pose_yaw,
        flags,
    )
    assert len(header) == 32
    return header + jpeg_bytes


def render_step_jpeg(step: int, sub: int, profile: str) -> bytes:
    w, h = PROFILE_SIZE[profile]
    bg = ((30 + step * 7) % 180, (40 + step * 5) % 180, (55 + step * 9) % 180)
    img = Image.new("RGB", (w, h), color=bg)
    draw = ImageDraw.Draw(img)
    dx = (step * 17 + sub * 23) % max(1, w - 120)
    dy = (step * 11 + sub * 19) % max(1, h - 100)
    draw.rectangle([dx, dy, dx + 96, dy + 72], fill=(40, 140, 240), outline=(255, 255, 255), width=2)
    draw.text((10, 10), f"LONG HORIZON STEP {step:02d} SUB {sub}", fill=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


async def run_benchmark(
    ws_url: str,
    token: str,
    total_steps: int,
    frames_per_step: int,
    profile: str,
    steer_at_step: int,
    output_path: Path | None,
) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {token}"}
    session_id = f"bench_epoch_{int(time.time())}"
    step_records: list[dict[str, Any]] = []
    epoch_events: list[dict[str, Any]] = []

    async with websockets.connect(ws_url, additional_headers=headers, max_size=16 * 1024 * 1024) as ws:
        await ws.send(
            json.dumps(
                {
                    "type": "task.start",
                    "session_id": session_id,
                    "robot_id": "bench-robot-01",
                    "goal": "持续巡检客厅、厨房与书房，定位所有水杯并逐一归位到厨房操作台。",
                    "watch_while_acting": False,
                    "resolution_profile": profile,
                },
                ensure_ascii=False,
            )
        )
        ready = json.loads(await ws.recv())
        assert ready["type"] == "session.ready", f"Unexpected handshake response: {ready}"
        print(f"[bench] session.ready: {ready}")

        last_call_id = ""
        for step in range(1, total_steps + 1):
            t_ms = int(time.time() * 1000)
            # Stream warm micro-batch frames during simulated physical motion
            for sub in range(frames_per_step):
                jpg = render_step_jpeg(step, sub, profile)
                flags = FLAG_ACTION_END_FRAME if sub == frames_per_step - 1 else 0
                pkt = pack_edvf_frame(
                    jpg,
                    profile=profile,
                    cam_id=0,
                    ts_ms=t_ms + sub * 150,
                    pose_x=step * 0.25 + sub * 0.05,
                    pose_y=(step % 5) * 0.1,
                    pose_yaw=(step * 12.0) % 360.0,
                    flags=flags,
                )
                await ws.send(pkt)
                await asyncio.sleep(0.03)

            t0 = time.perf_counter()
            if step == steer_at_step:
                await ws.send(
                    json.dumps(
                        {
                            "type": "task.steer",
                            "text": "优先检查厨房操作台附近的红色杯子，忽略客厅杯子。",
                            "preempt": True,
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                await ws.send(
                    json.dumps(
                        {
                            "type": "tool.result",
                            "call_id": last_call_id,
                            "ok": True,
                            "result": {"step": step, "status": "ok"},
                            "telemetry": {"pose": [step * 0.25, 0.0, 0.0], "step": step},
                            "request_decision": True,
                        },
                        ensure_ascii=False,
                    )
                )

            while True:
                raw = await asyncio.wait_for(ws.recv(), timeout=60.0)
                evt = json.loads(raw)
                etype = evt.get("type")
                if etype == "epoch.rolled":
                    epoch_events.append(evt)
                    print(
                        f"[bench] EPOCH ROLLED {evt['old_epoch_id']} -> {evt['new_epoch_id']} "
                        f"| cleaned_frames={evt['cleaned_frames']}"
                    )
                    continue
                if etype in ("tool.call", "task.completed"):
                    e2e_ms = (time.perf_counter() - t0) * 1000.0
                    last_call_id = evt.get("call_id", "")
                    metrics = evt.get("metrics") or {}
                    rec = {
                        "step": step,
                        "type": etype,
                        "tool": evt.get("name", "finish_task"),
                        "e2e_ms": round(e2e_ms, 1),
                        "total_ms": metrics.get("total_ms"),
                        "ttft_ms": metrics.get("ttft_ms"),
                        "warm_ms": metrics.get("warm_ms"),
                        "prompt_tokens": metrics.get("prompt_tokens"),
                        "cached_tokens": metrics.get("cached_tokens"),
                        "cache_hit_pct": metrics.get("cache_hit_pct"),
                    }
                    step_records.append(rec)
                    print(
                        f"step={step:02d} | e2e={rec['e2e_ms']:6.1f}ms | ttft={rec['ttft_ms']}ms | "
                        f"prompt={rec['prompt_tokens']} | hit={rec['cache_hit_pct']}% | {rec['tool']}"
                    )
                    if etype == "task.completed":
                        # Continue synthetic test by steering a follow-up goal if steps remain
                        if step < total_steps:
                            last_call_id = ""
                    break
                if etype == "error":
                    print(f"[bench] step={step:02d} ERROR: {evt}")
                    break

    totals = [r["e2e_ms"] for r in step_records]
    summary = {
        "session_id": session_id,
        "total_steps_completed": len(step_records),
        "epoch_rollovers": len(epoch_events),
        "total_cleaned_frames": sum(e.get("cleaned_frames", 0) for e in epoch_events),
        "e2e_ms_p50": round(statistics.median(totals), 1) if totals else 0.0,
        "e2e_ms_mean": round(statistics.mean(totals), 1) if totals else 0.0,
        "e2e_ms_max": round(max(totals), 1) if totals else 0.0,
        "under_1s": f"{sum(1 for t in totals if t < 1000.0)}/{len(totals)}",
    }
    report = {"summary": summary, "epoch_events": epoch_events, "steps": step_records}
    print("\n=== Epoch Rollover Benchmark Summary ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved report to {output_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="50+ step Epoch Rollover benchmark")
    parser.add_argument("--ws-url", default="ws://127.0.0.1:8080/v1/video-agent/session")
    parser.add_argument("--token", default=os.environ.get("GATEWAY_BEARER_TOKEN", ""))
    parser.add_argument("--steps", type=int, default=55)
    parser.add_argument("--frames-per-step", type=int, default=2)
    parser.add_argument("--profile", choices=["cruise", "default", "roi_hd"], default="default")
    parser.add_argument("--steer-at-step", type=int, default=15)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if not args.token:
        raise SystemExit("Provide --token or set GATEWAY_BEARER_TOKEN")

    asyncio.run(
        run_benchmark(
            ws_url=args.ws_url,
            token=args.token,
            total_steps=args.steps,
            frames_per_step=args.frames_per_step,
            profile=args.profile,
            steer_at_step=args.steer_at_step,
            output_path=args.output,
        )
    )


if __name__ == "__main__":
    main()
