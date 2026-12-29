#!/usr/bin/env python3
"""Interactive Local Video-Agent Simulator CLI (`tools/video_agent_sim_cli.py`).

Streams real MP4 video / webcam frames (via OpenCV if installed, or synthetic frames as fallback)
packed with the exact 32-byte little-endian `EDVF` binary header over `WS /v1/video-agent/session`,
while letting you interactively enter text tasks, mid-task steering commands, and aborts from stdin.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import struct
import sys
import time
from typing import Iterator

from PIL import Image, ImageDraw
import websockets

FRAME_MAGIC = b"EDVF"
FRAME_VERSION = 1
PROFILE_CODE = {"cruise": 0, "default": 1, "roi_hd": 2}
PROFILE_SIZE = {"cruise": (384, 288), "default": (512, 384), "roi_hd": (640, 480)}


def pack_edvf(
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
    return header + jpeg_bytes


def iter_video_frames(source: str | None, profile: str) -> Iterator[bytes]:
    """Yield JPEG frames from an MP4 file / webcam index (requires cv2) or synthetic fallback."""
    w, h = PROFILE_SIZE[profile]
    if source is not None:
        try:
            import cv2  # type: ignore

            cap_arg: int | str = int(source) if source.isdigit() else source
            cap = cv2.VideoCapture(cap_arg)
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video source: {source}")
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        if isinstance(cap_arg, str):
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            continue
                        break
                    resized = cv2.resize(frame, (w, h))
                    ok_enc, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                    if ok_enc:
                        yield buf.tobytes()
            finally:
                cap.release()
            return
        except ImportError:
            print("[sim] opencv-python not installed; falling back to synthetic POV frames", file=sys.stderr)

    idx = 0
    while True:
        img = Image.new("RGB", (w, h), color=(42, 48 + (idx * 5) % 40, 62))
        draw = ImageDraw.Draw(img)
        cx = 100 + (idx * 19) % max(1, w - 200)
        draw.rectangle([cx, int(h * 0.45), cx + 64, int(h * 0.72)], fill=(35, 120, 245), outline=(255, 255, 255), width=2)
        draw.text((10, 10), f"SIM CAM FRAME #{idx:05d} ({w}x{h})", fill=(240, 245, 255))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        yield buf.getvalue()
        idx += 1


async def run_sim(args: argparse.Namespace) -> None:
    headers = {"Authorization": f"Bearer {args.token}"}
    session_id = args.session_id or f"sim_{int(time.time())}"
    frame_gen = iter_video_frames(args.video, args.profile)
    stop_event = asyncio.Event()
    last_call_id = {"value": ""}

    async with websockets.connect(args.ws_url, additional_headers=headers, max_size=16 * 1024 * 1024) as ws:
        await ws.send(
            json.dumps(
                {
                    "type": "task.start",
                    "session_id": session_id,
                    "robot_id": args.robot_id,
                    "goal": args.goal,
                    "watch_while_acting": args.watch_while_acting,
                    "resolution_profile": args.profile,
                },
                ensure_ascii=False,
            )
        )

        async def recv_loop() -> None:
            try:
                async for raw in ws:
                    evt = json.loads(raw)
                    etype = evt.get("type")
                    if etype == "tool.call":
                        last_call_id["value"] = evt["call_id"]
                        m = evt.get("metrics") or {}
                        print(
                            f"\n[TOOL CALL step={evt['step']}] {evt['name']}({json.dumps(evt['arguments'], ensure_ascii=False)}) "
                            f"| total={m.get('total_ms')}ms ttft={m.get('ttft_ms')}ms warm={m.get('warm_ms')}ms hit={m.get('cache_hit_pct')}%"
                        )
                    elif etype == "task.completed":
                        print(f"\n[TASK COMPLETED] {evt.get('summary')}")
                    elif etype == "watch.alert":
                        print(f"\n[WATCH ALERT] {evt.get('action')}: {evt.get('name')} {evt.get('message')}")
                    elif etype == "epoch.rolled":
                        print(
                            f"\n[EPOCH ROLLED] {evt['old_epoch_id']} -> {evt['new_epoch_id']} "
                            f"(cleaned {evt['cleaned_frames']} frames)"
                        )
                    else:
                        print(f"\n[EVENT] {json.dumps(evt, ensure_ascii=False)}")
                    print("sim> ", end="", flush=True)
            except websockets.ConnectionClosed:
                stop_event.set()

        async def frame_pump() -> None:
            interval = 1.0 / max(0.5, args.fps)
            step_x = 0.0
            while not stop_event.is_set():
                try:
                    jpg = next(frame_gen)
                except StopIteration:
                    break
                pkt = pack_edvf(
                    jpg,
                    profile=args.profile,
                    cam_id=0,
                    ts_ms=int(time.time() * 1000),
                    pose_x=step_x,
                    pose_y=0.0,
                    pose_yaw=0.0,
                )
                step_x += 0.05
                await ws.send(pkt)
                await asyncio.sleep(interval)

        async def stdin_loop() -> None:
            print(
                "Commands:\n"
                "  step [json_result]   -> send tool.result and trigger next sub-second decision\n"
                "  steer <instruction>  -> preempt in-flight inference and steer task immediately\n"
                "  abort [reason]       -> send session.abort (20ms preemption)\n"
                "  quit                 -> disconnect\n"
            )
            loop = asyncio.get_running_loop()
            while not stop_event.is_set():
                line = await loop.run_in_executor(None, sys.stdin.readline)
                if not line:
                    stop_event.set()
                    break
                cmd = line.strip()
                if not cmd:
                    continue
                if cmd in ("quit", "exit"):
                    stop_event.set()
                    break
                if cmd.startswith("steer "):
                    text = cmd[len("steer ") :].strip()
                    await ws.send(json.dumps({"type": "task.steer", "text": text, "preempt": True}, ensure_ascii=False))
                elif cmd.startswith("abort"):
                    reason = cmd[len("abort") :].strip() or "operator_estop"
                    await ws.send(json.dumps({"type": "session.abort", "reason": reason}, ensure_ascii=False))
                elif cmd.startswith("step"):
                    rest = cmd[len("step") :].strip()
                    try:
                        res_obj = json.loads(rest) if rest else {"ok": True}
                    except Exception:
                        res_obj = {"note": rest}
                    await ws.send(
                        json.dumps(
                            {
                                "type": "tool.result",
                                "call_id": last_call_id["value"],
                                "ok": True,
                                "result": res_obj,
                                "request_decision": True,
                            },
                            ensure_ascii=False,
                        )
                    )
                else:
                    # Treat bare text as mid-task steer for convenience
                    await ws.send(json.dumps({"type": "task.steer", "text": cmd, "preempt": True}, ensure_ascii=False))

        tasks = [
            asyncio.create_task(recv_loop()),
            asyncio.create_task(frame_pump()),
            asyncio.create_task(stdin_loop()),
        ]
        await stop_event.wait()
        for t in tasks:
            t.cancel()


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Video-Agent Simulator CLI")
    parser.add_argument("--ws-url", default="ws://127.0.0.1:8080/v1/video-agent/session")
    parser.add_argument("--token", default=os.environ.get("GATEWAY_BEARER_TOKEN", ""))
    parser.add_argument("--video", default=None, help="Path to MP4 file or webcam index (optional)")
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--profile", choices=["cruise", "default", "roi_hd"], default="default")
    parser.add_argument("--robot-id", default="sim-robot-01")
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--watch-while-acting", action="store_true")
    parser.add_argument("--goal", default="定位茶几上的蓝色水杯，抓取并放到厨房操作台。")
    args = parser.parse_args()

    if not args.token:
        raise SystemExit("Provide --token or set GATEWAY_BEARER_TOKEN")
    asyncio.run(run_sim(args))


if __name__ == "__main__":
    main()
