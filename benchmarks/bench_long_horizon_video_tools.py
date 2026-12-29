#!/usr/bin/env python3
"""
Long-Horizon Streaming-Video Embodied Tool-Calling Benchmark for SGLang + Qwen4-35B-A3B-FP8.

Tests:
1. Mode A (append_chat): Append-only multi-turn via /v1/chat/completions (reasoning_effort=off,
   byte-stable 20 robot tools, 2 new video frames per step) across a 12-step long-horizon task.
2. Mode B (prefill_warm): Async video micro-batch Prefill-Warm via native POST /generate
   (max_new_tokens=0, with automatic verification of MambaRadixCache cached_tokens) followed by
   strictly-appended tool decision step.
3. Mode C (abort_test): Measures /abort_request preemption latency on an in-flight generation.

All synthetic robot-POV frames are written to /dev/shm so SGLang's Layer-1 Preprocess Cache
can hash local file paths without repeated Base64 overhead.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import re
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
from PIL import Image, ImageDraw

SHM_DIR = Path("/dev/shm/embodied_dive_bench")


# ---------------------------------------------------------------------------
# 20 Realistic Embodied Robot Tool Schemas (byte-sorted deterministically)
# ---------------------------------------------------------------------------
RAW_ROBOT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "navigate_to",
            "description": "Navigate mobile base to a semantic location or waypoint.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Semantic target or waypoint name."},
                    "speed": {"type": "string", "enum": ["slow", "normal", "fast"]},
                },
                "required": ["target"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_relative",
            "description": "Move robot base relative to current pose in meters and degrees.",
            "parameters": {
                "type": "object",
                "properties": {
                    "forward_m": {"type": "number"},
                    "lateral_m": {"type": "number"},
                    "yaw_deg": {"type": "number"},
                },
                "required": ["forward_m", "yaw_deg"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rotate_head",
            "description": "Pan and tilt the robot head camera to inspect surroundings.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pan_deg": {"type": "number"},
                    "tilt_deg": {"type": "number"},
                },
                "required": ["pan_deg", "tilt_deg"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "detect_objects",
            "description": "Run local detector for specified object classes in current view.",
            "parameters": {
                "type": "object",
                "properties": {
                    "labels": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["labels"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_roi",
            "description": "Capture a high-resolution crop around normalized bounding box.",
            "parameters": {
                "type": "object",
                "properties": {
                    "bbox_xyxy": {"type": "array", "items": {"type": "number"}},
                    "reason": {"type": "string"},
                },
                "required": ["bbox_xyxy"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "approach_object",
            "description": "Fine-align robot base within manipulation reach of an object.",
            "parameters": {
                "type": "object",
                "properties": {
                    "object_id": {"type": "string"},
                    "standoff_m": {"type": "number"},
                },
                "required": ["object_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pick_object",
            "description": "Execute top-down or side grasp on a verified object.",
            "parameters": {
                "type": "object",
                "properties": {
                    "object_id": {"type": "string"},
                    "grasp_mode": {"type": "string", "enum": ["top", "side", "pinch"]},
                    "arm": {"type": "string", "enum": ["left", "right"]},
                },
                "required": ["object_id", "grasp_mode"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "place_object",
            "description": "Place currently held object gently onto a clear surface.",
            "parameters": {
                "type": "object",
                "properties": {
                    "surface_id": {"type": "string"},
                    "arm": {"type": "string", "enum": ["left", "right"]},
                },
                "required": ["surface_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_grasp",
            "description": "Check gripper force/width sensors to confirm object is securely held.",
            "parameters": {
                "type": "object",
                "properties": {
                    "arm": {"type": "string", "enum": ["left", "right"]},
                },
                "required": ["arm"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "retract_arm",
            "description": "Retract arm to safe travel posture before mobile navigation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "arm": {"type": "string", "enum": ["left", "right", "both"]},
                },
                "required": ["arm"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_door",
            "description": "Open a room door or cabinet door along the path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "door_id": {"type": "string"},
                },
                "required": ["door_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_surface_clearance",
            "description": "Check whether a target surface has enough free space for placement.",
            "parameters": {
                "type": "object",
                "properties": {
                    "surface_id": {"type": "string"},
                    "min_radius_m": {"type": "number"},
                },
                "required": ["surface_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "avoid_obstacle",
            "description": "Execute local detour around a dynamic obstacle in hallway.",
            "parameters": {
                "type": "object",
                "properties": {
                    "direction": {"type": "string", "enum": ["left", "right", "wait"]},
                    "clearance_m": {"type": "number"},
                },
                "required": ["direction"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_semantic_map",
            "description": "Query known room waypoints and previously seen object locations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_robot_pose",
            "description": "Read current map pose (x, y, yaw) and base velocity.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_battery_status",
            "description": "Read battery percentage and thermal headroom.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_speed_limit",
            "description": "Adjust maximum mobile base velocity for fragile cargo.",
            "parameters": {
                "type": "object",
                "properties": {
                    "max_mps": {"type": "number"},
                },
                "required": ["max_mps"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "stop_motion",
            "description": "Immediately halt base and arm motion safely.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string"},
                },
                "required": ["reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "request_human_help",
            "description": "Escalate to human operator when a physical blocker cannot be resolved.",
            "parameters": {
                "type": "object",
                "properties": {
                    "issue": {"type": "string"},
                },
                "required": ["issue"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish_task",
            "description": "Declare the user task complete and report concise summary.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string"},
                },
                "required": ["summary"],
            },
        },
    },
]

ROBOT_TOOLS = sorted(RAW_ROBOT_TOOLS, key=lambda t: t["function"]["name"])
VALID_TOOL_NAMES = {t["function"]["name"] for t in ROBOT_TOOLS}

SYSTEM_PROMPT = (
    "你是一个具身家庭服务机器人的实时视觉决策大脑。"
    "你会持续收到来自机器人摄像头的微批视频帧（带时间戳）和当前遥测/工具执行结果。"
    "每次必须直接输出最合适的一个工具调用推进长程任务，不要输出多余解释。"
    "移动抓取遵循安全流程：先环视/识别定位 -> 靠近对齐 -> 抓取 -> 验证抓取并收臂 -> "
    "携带易碎品降速导航 -> 避障 -> 检查桌面空位 -> 放置 -> 收臂返回待命点 -> 调用 finish_task。"
)

TASK_GOAL = (
    "任务：请先环视客厅定位茶几上的蓝色水杯，靠近并安全抓起水杯，携带水杯稳妥前往厨房操作台，"
    "确认空位后放下水杯，最后返回客厅待命点并结束任务。"
)


# ---------------------------------------------------------------------------
# 12-Step Long-Horizon Embodied Trajectory Script (Visual Scenes + Telemetry)
# ---------------------------------------------------------------------------
LONG_HORIZON_STEPS: list[dict[str, Any]] = [
    {
        "step": 1,
        "scene": "living_room_idle",
        "label": "Living Room Start - Facing Sofa",
        "bg": (38, 44, 58),
        "accent": (120, 140, 170),
        "cup_pos": None,
        "telemetry": {"pose": [0.0, 0.0, 0.0], "holding": None, "note": "刚启动，视野中暂未看到茶几，请先环视或查地图定位茶几与蓝色水杯。"},
        "mock_result": {"ok": True, "waypoints": {"coffee_table": [2.1, 0.6], "kitchen_counter": [6.4, -1.2], "home_dock": [0.0, 0.0]}},
    },
    {
        "step": 2,
        "scene": "living_room_scan_cup_found",
        "label": "Head Panned Right - Blue Cup Visible on Coffee Table",
        "bg": (45, 52, 65),
        "accent": (160, 120, 80),
        "cup_pos": (0.62, 0.56),
        "telemetry": {"pose": [0.0, 0.0, -25.0], "holding": None, "note": "画面中已出现木质茶几和蓝色水杯，请运行目标检测获取精确ID和边界框。"},
        "mock_result": {"ok": True, "detections": [{"object_id": "blue_cup_01", "label": "blue_cup", "bbox_xyxy": [0.56, 0.48, 0.68, 0.66], "dist_m": 2.15}]},
    },
    {
        "step": 3,
        "scene": "approaching_coffee_table",
        "label": "Navigating Toward Coffee Table (1.2m away)",
        "bg": (50, 56, 70),
        "accent": (175, 132, 88),
        "cup_pos": (0.52, 0.54),
        "telemetry": {"pose": [1.1, 0.3, -12.0], "holding": None, "note": "已识别 blue_cup_01，请靠近对齐到机械臂抓取距离。"},
        "mock_result": {"ok": True, "pose": [1.85, 0.55, -5.0], "standoff_m": 0.42, "reachable": True},
    },
    {
        "step": 4,
        "scene": "coffee_table_closeup",
        "label": "Aligned at Coffee Table - Blue Cup in Reach (0.42m)",
        "bg": (58, 62, 74),
        "accent": (190, 145, 95),
        "cup_pos": (0.50, 0.52),
        "telemetry": {"pose": [1.85, 0.55, -5.0], "holding": None, "note": "已对齐至茶几前 0.42m，blue_cup_01 处于右臂可抓取范围内，请执行抓取。"},
        "mock_result": {"ok": True, "arm": "right", "gripper_width_mm": 64, "contact_force_n": 4.8},
    },
    {
        "step": 5,
        "scene": "cup_lifted_check",
        "label": "Right Gripper Holding Blue Cup Above Table",
        "bg": (55, 65, 78),
        "accent": (100, 180, 230),
        "cup_pos": (0.50, 0.40),
        "telemetry": {"pose": [1.85, 0.55, -5.0], "holding": "blue_cup_01?", "note": "抓取动作结束，请验证右臂是否稳固抓牢水杯。"},
        "mock_result": {"ok": True, "secure": True, "force_n": 5.1, "slip_detected": False},
    },
    {
        "step": 6,
        "scene": "retract_before_move",
        "label": "Grasp Verified Secure - Arm Still Extended",
        "bg": (50, 62, 74),
        "accent": (100, 180, 230),
        "cup_pos": (0.52, 0.45),
        "telemetry": {"pose": [1.85, 0.55, -5.0], "holding": "blue_cup_01", "arm_extended": True, "note": "抓取已验证稳固，移动前请先收回机械臂到安全姿态。"},
        "mock_result": {"ok": True, "arm_posture": "safe_travel"},
    },
    {
        "step": 7,
        "scene": "carry_speed_limit",
        "label": "Arm Retracted - Preparing to Carry Fragile Cup",
        "bg": (44, 54, 68),
        "accent": (85, 165, 220),
        "cup_pos": (0.48, 0.72),
        "telemetry": {"pose": [1.85, 0.55, -5.0], "holding": "blue_cup_01", "speed_limit_mps": 1.2, "note": "携带有水杯，先设置安全低速上限（如 0.4 m/s）再前往厨房。"},
        "mock_result": {"ok": True, "max_mps": 0.4},
    },
    {
        "step": 8,
        "scene": "hallway_obstacle_chair",
        "label": "Hallway to Kitchen - Dynamic Obstacle (Chair) Ahead Left",
        "bg": (64, 54, 50),
        "accent": (210, 95, 70),
        "cup_pos": (0.48, 0.76),
        "telemetry": {"pose": [3.8, -0.3, -18.0], "holding": "blue_cup_01", "obstacle": {"side": "left", "dist_m": 0.85}, "note": "前往厨房途中，走廊左侧 0.85m 出现临时椅子障碍物，请执行局部向右避障。"},
        "mock_result": {"ok": True, "detour_completed": True, "pose": [4.9, -0.7, -15.0]},
    },
    {
        "step": 9,
        "scene": "kitchen_arrived",
        "label": "Kitchen Counter Arrived - Checking Free Spot",
        "bg": (68, 72, 76),
        "accent": (200, 205, 210),
        "cup_pos": (0.48, 0.78),
        "telemetry": {"pose": [6.3, -1.15, 0.0], "holding": "blue_cup_01", "surface_id": "kitchen_counter_01", "note": "已到达厨房操作台 kitchen_counter_01 前，放置前请先确认桌面空位。"},
        "mock_result": {"ok": True, "surface_id": "kitchen_counter_01", "clear": True, "free_radius_m": 0.28},
    },
    {
        "step": 10,
        "scene": "kitchen_place_cup",
        "label": "Counter Clear (r=0.28m) - Ready to Place Blue Cup",
        "bg": (74, 78, 82),
        "accent": (110, 210, 140),
        "cup_pos": (0.50, 0.58),
        "telemetry": {"pose": [6.3, -1.15, 0.0], "holding": "blue_cup_01", "note": "操作台 kitchen_counter_01 空位充足，请将右臂水杯平稳放下。"},
        "mock_result": {"ok": True, "placed": True, "holding": None},
    },
    {
        "step": 11,
        "scene": "return_to_home_dock",
        "label": "Cup Placed Safely on Counter - Ready to Return Home",
        "bg": (58, 66, 72),
        "accent": (120, 200, 130),
        "cup_pos": (0.50, 0.56),
        "telemetry": {"pose": [6.3, -1.15, 0.0], "holding": None, "arm_posture": "safe_travel", "note": "水杯已稳妥放在厨房操作台，请导航返回客厅待命点 home_dock。"},
        "mock_result": {"ok": True, "arrived": "home_dock", "pose": [0.02, -0.01, 0.5]},
    },
    {
        "step": 12,
        "scene": "home_dock_complete",
        "label": "Back at Home Dock - All Subtasks Complete",
        "bg": (36, 52, 46),
        "accent": (90, 215, 145),
        "cup_pos": None,
        "telemetry": {"pose": [0.02, -0.01, 0.5], "holding": None, "note": "已安全返回客厅待命点 home_dock，所有子任务已完成，请调用 finish_task 结束任务。"},
        "mock_result": {"ok": True, "finished": True},
    },
]


def generate_synthetic_frames(width: int, height: int, frames_per_step: int) -> dict[int, list[Path]]:
    """Generate distinct synthetic robot-POV JPEG frames in /dev/shm."""
    SHM_DIR.mkdir(parents=True, exist_ok=True)
    step_frames: dict[int, list[Path]] = {}
    for item in LONG_HORIZON_STEPS:
        step = item["step"]
        paths: list[Path] = []
        for sub in range(frames_per_step):
            img = Image.new("RGB", (width, height), color=item["bg"])
            draw = ImageDraw.Draw(img)
            # Floor / table surface perspective polygon
            draw.rectangle(
                [0, int(height * 0.55), width, height],
                fill=tuple(max(0, c - 12) for c in item["bg"]),
            )
            # Room accent object (table / counter / obstacle) with slight motion parallax across sub-frames
            dx = (sub - 0.5) * 14
            draw.rectangle(
                [
                    int(width * 0.18 + dx),
                    int(height * 0.48),
                    int(width * 0.82 + dx),
                    int(height * 0.78),
                ],
                fill=item["accent"],
                outline=(230, 230, 230),
                width=2,
            )
            # Optional blue cup
            if item["cup_pos"] is not None:
                cx = int(item["cup_pos"][0] * width + dx)
                cy = int(item["cup_pos"][1] * height)
                r = max(14, width // 22)
                draw.rectangle([cx - r, cy - r * 1.4, cx + r, cy + r], fill=(35, 120, 245), outline=(255, 255, 255), width=2)
            # Obstacle marker on step 8
            if step == 8:
                draw.rectangle([int(width * 0.12), int(height * 0.35), int(width * 0.38), int(height * 0.85)], fill=(215, 70, 55), outline=(255, 220, 90), width=3)
            # HUD overlay
            t_sec = (step - 1) * 1.2 + sub * 0.4
            draw.rectangle([0, 0, width, 28], fill=(15, 18, 24))
            draw.text((8, 7), f"STEP {step:02d} | F{sub+1} | t={t_sec:04.1f}s | {item['label']}", fill=(240, 245, 255))
            out_path = SHM_DIR / f"w{width}h{height}_s{step:02d}_f{sub:02d}.jpg"
            img.save(out_path, format="JPEG", quality=85)
            paths.append(out_path)
        step_frames[step] = paths
    return step_frames


def encode_data_url(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


@dataclass
class StepMetric:
    step: int
    mode: str
    warm_ms: float | None
    ttft_ms: float
    total_ms: float
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    cache_hit_pct: float
    tool_name: str | None
    valid_tool: bool
    raw_preview: str


def summarize_metrics(mode: str, metrics: list[StepMetric]) -> dict[str, Any]:
    totals = [m.total_ms for m in metrics]
    ttfts = [m.ttft_ms for m in metrics]
    warm_steps = metrics[1:] if len(metrics) > 1 else metrics
    warm_totals = [m.total_ms for m in warm_steps]
    warm_ttfts = [m.ttft_ms for m in warm_steps]
    hit_rates = [m.cache_hit_pct for m in warm_steps if m.prompt_tokens > 0]
    under_1s_all = sum(1 for x in totals if x < 1000.0)
    under_1s_warm = sum(1 for x in warm_totals if x < 1000.0)
    valid_tools = sum(1 for m in metrics if m.valid_tool)

    def pct(vals: list[float], p: float) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
        return s[idx]

    return {
        "mode": mode,
        "steps": len(metrics),
        "valid_tool_calls": f"{valid_tools}/{len(metrics)}",
        "all_total_ms_p50": round(pct(totals, 50), 1),
        "all_total_ms_p95": round(pct(totals, 95), 1),
        "all_total_ms_mean": round(statistics.mean(totals), 1),
        "warm_total_ms_p50": round(pct(warm_totals, 50), 1),
        "warm_total_ms_p95": round(pct(warm_totals, 95), 1),
        "warm_total_ms_mean": round(statistics.mean(warm_totals), 1),
        "warm_ttft_ms_p50": round(pct(warm_ttfts, 50), 1),
        "warm_ttft_ms_p95": round(pct(warm_ttfts, 95), 1),
        "warm_cache_hit_pct_mean": round(statistics.mean(hit_rates), 1) if hit_rates else 0.0,
        "under_1s_all": f"{under_1s_all}/{len(metrics)}",
        "under_1s_warm": f"{under_1s_warm}/{len(warm_steps)}",
        "total_horizon_llm_s": round(sum(totals) / 1000.0, 2),
    }


async def run_mode_append_chat(
    client: httpx.AsyncClient,
    base_url: str,
    model_name: str,
    step_frames: dict[int, list[Path]],
    reasoning_effort: str = "off",
    use_local_file_url: bool = False,
) -> list[StepMetric]:
    """Mode A: Append-only multi-turn via OpenAI /v1/chat/completions (streaming)."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    metrics: list[StepMetric] = []

    for item in LONG_HORIZON_STEPS:
        step = item["step"]
        content: list[dict[str, Any]] = []
        if step == 1:
            content.append({"type": "text", "text": TASK_GOAL})
        for idx, fpath in enumerate(step_frames[step]):
            url = f"file://{fpath}" if use_local_file_url else encode_data_url(fpath)
            content.append({"type": "image_url", "image_url": {"url": url}})
            content.append({"type": "text", "text": f"[step={step}, frame={idx+1}]"})
        content.append(
            {
                "type": "text",
                "text": f"当前遥测：{json.dumps(item['telemetry'], ensure_ascii=False)}",
            }
        )
        messages.append({"role": "user", "content": content})

        payload = {
            "model": model_name,
            "messages": messages,
            "tools": ROBOT_TOOLS,
            "tool_choice": "auto",
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": 0.2 if reasoning_effort == "off" else 1.0,
            "top_p": 0.8 if reasoning_effort == "off" else 0.95,
            "top_k": 20,
            "max_tokens": 256 if reasoning_effort == "off" else 1024,
            "chat_template_kwargs": {
                "enable_thinking": reasoning_effort != "off",
                "reasoning_effort": reasoning_effort,
            },
        }

        t0 = time.perf_counter()
        ttft_ms = 0.0
        tool_name = None
        tool_args_chunks: list[str] = []
        text_chunks: list[str] = []
        tool_call_id = f"call_step_{step:02d}"
        prompt_tokens = 0
        cached_tokens = 0
        completion_tokens = 0

        async with client.stream("POST", f"{base_url}/v1/chat/completions", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                evt = json.loads(data_str)
                usage = evt.get("usage")
                if usage:
                    prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                    completion_tokens = usage.get("completion_tokens", completion_tokens)
                    details = usage.get("prompt_tokens_details") or {}
                    cached_tokens = details.get("cached_tokens", cached_tokens)
                choices = evt.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("tool_calls") or delta.get("reasoning_content"):
                    if ttft_ms == 0.0:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                if delta.get("content"):
                    text_chunks.append(delta["content"])
                if delta.get("tool_calls"):
                    tc0 = delta["tool_calls"][0]
                    if tc0.get("id"):
                        tool_call_id = tc0["id"]
                    fn = tc0.get("function") or {}
                    if fn.get("name"):
                        tool_name = fn["name"]
                    if fn.get("arguments"):
                        tool_args_chunks.append(fn["arguments"])

        total_ms = (time.perf_counter() - t0) * 1000.0
        if ttft_ms == 0.0:
            ttft_ms = total_ms
        args_str = "".join(tool_args_chunks).strip() or "{}"
        valid_json = True
        try:
            json.loads(args_str)
        except Exception:
            valid_json = False
        valid_tool = (tool_name in VALID_TOOL_NAMES) and valid_json
        cache_pct = (cached_tokens / prompt_tokens * 100.0) if prompt_tokens > 0 else 0.0

        raw_preview = f"{tool_name}({args_str})" if tool_name else "".join(text_chunks)[:120]
        metrics.append(
            StepMetric(
                step=step,
                mode=f"append_chat_{reasoning_effort}",
                warm_ms=None,
                ttft_ms=round(ttft_ms, 1),
                total_ms=round(total_ms, 1),
                prompt_tokens=prompt_tokens,
                cached_tokens=cached_tokens,
                completion_tokens=completion_tokens,
                cache_hit_pct=round(cache_pct, 1),
                tool_name=tool_name,
                valid_tool=valid_tool,
                raw_preview=raw_preview[:140],
            )
        )

        # Append assistant tool_call and simulated tool execution result (strictly append-only)
        if tool_name:
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": tool_call_id,
                            "type": "function",
                            "function": {"name": tool_name, "arguments": args_str},
                        }
                    ],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": json.dumps(item["mock_result"], ensure_ascii=False),
                }
            )
        else:
            messages.append({"role": "assistant", "content": "".join(text_chunks) or "ok"})

    return metrics


def parse_qwen_tool_call(text: str) -> tuple[str | None, str, bool]:
    """Parse tool call emitted by raw /generate output (<tool_call>...</tool_call> or JSON)."""
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(1))
            name = obj.get("name")
            args = json.dumps(obj.get("arguments", {}), ensure_ascii=False)
            return name, args, name in VALID_TOOL_NAMES
        except Exception:
            pass
    # Also support Qwen3.5/Qwen4 XML-style <function=name><parameter=k>v</parameter></function>
    m_fn = re.search(r"<function=([a-zA-Z0-9_]+)>(.*?)</function>", text, re.DOTALL)
    if m_fn:
        name = m_fn.group(1)
        params = {}
        for pm in re.finditer(r"<parameter=([a-zA-Z0-9_]+)>\s*(.*?)\s*</parameter>", m_fn.group(2), re.DOTALL):
            val = pm.group(2).strip()
            try:
                params[pm.group(1)] = json.loads(val)
            except Exception:
                params[pm.group(1)] = val
        return name, json.dumps(params, ensure_ascii=False), name in VALID_TOOL_NAMES
    return None, "", False


async def run_mode_prefill_warm_generate(
    client: httpx.AsyncClient,
    base_url: str,
    model_path: str,
    step_frames: dict[int, list[Path]],
    warm_max_new_tokens: int = 0,
) -> list[StepMetric]:
    """
    Mode B: Native POST /generate using exact Qwen4 `input_ids` from `encoding_qwen4.py`
    with async Prefill-Warm (max_new_tokens=0 or 1) during robot motion, followed by
    strictly-appended tool decision. Verifies exact MambaRadixCache hits.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    images_so_far: list[str] = []
    metrics: list[StepMetric] = []

    for item in LONG_HORIZON_STEPS:
        step = item["step"]
        frames = step_frames[step]
        warm_frames = frames[:-1] if len(frames) > 1 else frames
        tail_frames = frames[-1:] if len(frames) > 1 else []

        # Build partial user message containing the incoming video micro-batch
        warm_content: list[dict[str, Any]] = []
        if step == 1:
            warm_content.append({"type": "text", "text": TASK_GOAL + "\n"})
        for idx, fpath in enumerate(warm_frames):
            warm_content.append({"type": "image"})
            warm_content.append({"type": "text", "text": f"[step={step}, warm_frame={idx+1}]\n"})
            images_so_far.append(str(fpath))

        warm_msgs = messages + [{"role": "user", "content": warm_content}]
        warm_ids_full = tokenizer.apply_chat_template(
            warm_msgs,
            tools=ROBOT_TOOLS,
            add_generation_prompt=False,
            tokenize=True,
            reasoning_effort="off",
        )
        # Strip trailing <|im_end|>\n (2 tokens) so decision_ids is an EXACT prefix extension!
        warm_input_ids = warm_ids_full[:-2]

        # Stage A: Async Prefill-Warm via native POST /generate (max_new_tokens=0)
        t_warm0 = time.perf_counter()
        warm_resp = await client.post(
            f"{base_url}/generate",
            json={
                "input_ids": warm_input_ids,
                "image_data": list(images_so_far),
                "sampling_params": {
                    "max_new_tokens": warm_max_new_tokens,
                    "temperature": 0.0,
                },
            },
        )
        warm_resp.raise_for_status()
        warm_ms = (time.perf_counter() - t_warm0) * 1000.0

        # Stage B: Action finishes -> strictly append final frame + telemetry inside SAME user turn
        full_content = list(warm_content)
        for idx, fpath in enumerate(tail_frames):
            full_content.append({"type": "image"})
            full_content.append({"type": "text", "text": f"[step={step}, final_frame={idx+1}]\n"})
            images_so_far.append(str(fpath))
        full_content.append(
            {
                "type": "text",
                "text": f"当前遥测：{json.dumps(item['telemetry'], ensure_ascii=False)}",
            }
        )
        messages.append({"role": "user", "content": full_content})

        decision_input_ids = tokenizer.apply_chat_template(
            messages,
            tools=ROBOT_TOOLS,
            add_generation_prompt=True,
            tokenize=True,
            reasoning_effort="off",
        )
        assert decision_input_ids[: len(warm_input_ids)] == warm_input_ids, (
            f"Step {step}: warm_input_ids is NOT an exact prefix of decision_input_ids!"
        )

        t0 = time.perf_counter()
        ttft_ms = 0.0
        full_text = ""
        prompt_tokens = 0
        cached_tokens = 0
        completion_tokens = 0

        async with client.stream(
            "POST",
            f"{base_url}/generate",
            json={
                "rid": f"prefill_warm_step_{step:02d}",
                "input_ids": decision_input_ids,
                "image_data": list(images_so_far),
                "sampling_params": {
                    "max_new_tokens": 256,
                    "temperature": 0.2,
                    "top_p": 0.8,
                    "top_k": 20,
                    "presence_penalty": 1.2,
                },
                "stream": True,
            },
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                evt = json.loads(data_str)
                txt = evt.get("text", "")
                if txt and ttft_ms == 0.0:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                full_text = txt
                meta = evt.get("meta_info") or {}
                if meta:
                    prompt_tokens = meta.get("prompt_tokens", prompt_tokens)
                    cached_tokens = meta.get("cached_tokens", cached_tokens)
                    completion_tokens = meta.get("completion_tokens", completion_tokens)

        total_ms = (time.perf_counter() - t0) * 1000.0
        if ttft_ms == 0.0:
            ttft_ms = total_ms
        tool_name, args_str, valid_tool = parse_qwen_tool_call(full_text)
        cache_pct = (cached_tokens / prompt_tokens * 100.0) if prompt_tokens > 0 else 0.0

        metrics.append(
            StepMetric(
                step=step,
                mode=f"prefill_warm_mnt{warm_max_new_tokens}",
                warm_ms=round(warm_ms, 1),
                ttft_ms=round(ttft_ms, 1),
                total_ms=round(total_ms, 1),
                prompt_tokens=prompt_tokens,
                cached_tokens=cached_tokens,
                completion_tokens=completion_tokens,
                cache_hit_pct=round(cache_pct, 1),
                tool_name=tool_name,
                valid_tool=valid_tool,
                raw_preview=(f"{tool_name}({args_str})" if tool_name else full_text.replace("\n", " "))[:140],
            )
        )

        # Append assistant tool call + tool result cleanly to messages for next step
        if tool_name:
            try:
                parsed_args = json.loads(args_str) if args_str else {}
            except Exception:
                parsed_args = {}
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"call_step_{step:02d}",
                            "type": "function",
                            "function": {"name": tool_name, "arguments": parsed_args},
                        }
                    ],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "name": tool_name,
                    "tool_call_id": f"call_step_{step:02d}",
                    "content": json.dumps(item["mock_result"], ensure_ascii=False),
                }
            )
        else:
            messages.append({"role": "assistant", "content": full_text or "ok"})

    return metrics


async def run_abort_test(client: httpx.AsyncClient, base_url: str) -> dict[str, Any]:
    """Measure /abort_request preemption latency on an in-flight generation."""
    rid = f"abort_bench_{int(time.time() * 1000)}"
    got_first_token = asyncio.Event()
    abort_sent_at = 0.0
    stream_ended_at = 0.0

    async def consumer() -> int:
        nonlocal stream_ended_at
        chunks = 0
        try:
            async with client.stream(
                "POST",
                f"{base_url}/generate",
                json={
                    "rid": rid,
                    "text": "<|im_start|>user\n请详细写一篇2000字的机器人导航算法综述。<|im_end|>\n<|im_start|>assistant\n",
                    "sampling_params": {"max_new_tokens": 1024, "temperature": 0.7},
                    "stream": True,
                },
            ) as resp:
                async for line in resp.aiter_lines():
                    if line.startswith("data:") and line[5:].strip() != "[DONE]":
                        chunks += 1
                        if chunks >= 3:
                            got_first_token.set()
        except Exception:
            pass
        stream_ended_at = time.perf_counter()
        return chunks

    task = asyncio.create_task(consumer())
    await asyncio.wait_for(got_first_token.wait(), timeout=15.0)
    abort_sent_at = time.perf_counter()
    abort_resp = await client.post(f"{base_url}/abort_request", json={"rid": rid})
    chunks = await asyncio.wait_for(task, timeout=10.0)
    abort_ms = (stream_ended_at - abort_sent_at) * 1000.0
    return {
        "rid": rid,
        "abort_http_status": abort_resp.status_code,
        "chunks_before_stop": chunks,
        "preempt_stop_ms": round(abort_ms, 1),
    }


def print_table(title: str, metrics: list[StepMetric], summary: dict[str, Any]) -> None:
    print(f"\n{'=' * 112}")
    print(f" {title}")
    print(f"{'=' * 112}")
    print(
        f"{'Step':>4} | {'Warm(ms)':>8} | {'TTFT(ms)':>8} | {'Total(ms)':>9} | "
        f"{'Prompt':>6} | {'Cached':>6} | {'Hit%':>5} | {'OutTok':>6} | {'Valid':>5} | {'Tool Call'}"
    )
    print("-" * 112)
    for m in metrics:
        warm_s = f"{m.warm_ms:8.1f}" if m.warm_ms is not None else "       -"
        print(
            f"{m.step:4d} | {warm_s} | {m.ttft_ms:8.1f} | {m.total_ms:9.1f} | "
            f"{m.prompt_tokens:6d} | {m.cached_tokens:6d} | {m.cache_hit_pct:5.1f} | "
            f"{m.completion_tokens:6d} | {str(m.valid_tool):>5} | {m.raw_preview[:48]}"
        )
    print("-" * 112)
    print("Summary:", json.dumps(summary, ensure_ascii=False))


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8001")
    parser.add_argument("--model-path", default="/data/kk/models/Qwen/Qwen4-35B-A3B-FP8")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--frames-per-step", type=int, default=2)
    parser.add_argument("--output", default="/data/kk/EmbodiedDive/benchmarks/results/long_horizon_report.json")
    args = parser.parse_args()

    step_frames = generate_synthetic_frames(args.width, args.height, args.frames_per_step)
    print(f"Generated {len(step_frames) * args.frames_per_step} synthetic frames ({args.width}x{args.height}) in {SHM_DIR}")

    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0)) as client:
        # Discover served model name
        models_resp = await client.get(f"{args.base_url}/v1/models")
        models_resp.raise_for_status()
        model_id = models_resp.json()["data"][0]["id"]
        print(f"Connected to SGLang server: {args.base_url} | model={model_id}")

        # 1. Warmup single tiny call so CUDA graphs / JIT kernels are fully hot
        await client.post(
            f"{args.base_url}/generate",
            json={"text": "warmup", "sampling_params": {"max_new_tokens": 4}},
        )

        # 2. Mode A: Append-only /v1/chat/completions (reasoning_effort=off)
        m_chat_off = await run_mode_append_chat(
            client, args.base_url, model_id, step_frames, reasoning_effort="off"
        )
        s_chat_off = summarize_metrics("append_chat_off", m_chat_off)
        print_table(
            f"Mode A: Append-Only /v1/chat/completions (off, {args.width}x{args.height}, {args.frames_per_step} frames/step)",
            m_chat_off,
            s_chat_off,
        )

        # 3. Mode B1: Native /generate with async Prefill-Warm (max_new_tokens=0)
        m_warm0 = await run_mode_prefill_warm_generate(
            client, args.base_url, args.model_path, step_frames, warm_max_new_tokens=0
        )
        s_warm0 = summarize_metrics("prefill_warm_mnt0", m_warm0)
        print_table(
            f"Mode B1: Native /generate Async Prefill-Warm (max_new_tokens=0, {args.width}x{args.height})",
            m_warm0,
            s_warm0,
        )

        # 4. If max_new_tokens=0 showed low cache hit, also test max_new_tokens=1 automatically
        m_warm1: list[StepMetric] = []
        s_warm1: dict[str, Any] = {}
        if s_warm0["warm_cache_hit_pct_mean"] < 70.0:
            print("\n[Diagnostic] max_new_tokens=0 cache hit < 70%, also testing max_new_tokens=1...")
            m_warm1 = await run_mode_prefill_warm_generate(
                client, args.base_url, args.model_path, step_frames, warm_max_new_tokens=1
            )
            s_warm1 = summarize_metrics("prefill_warm_mnt1", m_warm1)
            print_table(
                f"Mode B2: Native /generate Async Prefill-Warm (max_new_tokens=1, {args.width}x{args.height})",
                m_warm1,
                s_warm1,
            )

        # 5. Mode C: /abort_request preemption benchmark
        abort_res = await run_abort_test(client, args.base_url)
        print(f"\nMode C (/abort_request Preemption): {json.dumps(abort_res, ensure_ascii=False)}")

        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "config": vars(args),
            "model_id": model_id,
            "summaries": {
                "append_chat_off": s_chat_off,
                "prefill_warm_mnt0": s_warm0,
                **({"prefill_warm_mnt1": s_warm1} if s_warm1 else {}),
            },
            "abort_test": abort_res,
            "details": {
                "append_chat_off": [asdict(m) for m in m_chat_off],
                "prefill_warm_mnt0": [asdict(m) for m in m_warm0],
                **({"prefill_warm_mnt1": [asdict(m) for m in m_warm1]} if m_warm1 else {}),
            },
        }
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print(f"\nSaved full JSON report to {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
