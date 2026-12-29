#!/usr/bin/env python3
"""Headless end-to-end 2048 gameplay smoke test against live WS /v1/video-agent/session.

Renders crisp 512x384 2048 board JPEG frames, streams them with 32-byte EDVF binary headers,
executes the server's `move_board` tool calls locally, and prints per-step E2E latency,
tool-call interval, TTFT, cache hit %, and 2048 score progression.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import random
import statistics
import struct
import time
from typing import Any

from PIL import Image, ImageDraw
import websockets

FRAME_MAGIC = b"EDVF"
FRAME_VERSION = 1
FLAG_FORCE_KEYFRAME = 0x01
FLAG_ACTION_END_FRAME = 0x02

GAME_2048_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "finish_task",
            "description": "Declare the 2048 game finished when 2048 is reached or user asked to stop.",
            "parameters": {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_board",
            "description": "Slide and merge all tiles on the 2048 board in one direction (up, down, left, or right).",
            "parameters": {
                "type": "object",
                "properties": {
                    "direction": {
                        "type": "string",
                        "enum": ["up", "down", "left", "right"],
                    }
                },
                "required": ["direction"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "restart_game",
            "description": "Reset the 2048 board to start a brand new game when game over.",
            "parameters": {
                "type": "object",
                "properties": {"reason": {"type": "string"}},
                "required": ["reason"],
            },
        },
    },
]

TILE_RGB = {
    0: (43, 50, 60),
    2: (238, 228, 218),
    4: (237, 224, 200),
    8: (242, 177, 121),
    16: (245, 149, 99),
    32: (246, 124, 95),
    64: (246, 94, 59),
    128: (237, 207, 114),
    256: (237, 204, 97),
    512: (237, 200, 80),
    1024: (237, 197, 63),
    2048: (34, 197, 94),
}


class Game2048:
    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)
        self.reset()

    def reset(self) -> None:
        self.grid = [[0] * 4 for _ in range(4)]
        self.score = 0
        self.moves = 0
        self.valid_moves = 0
        self.last_dir = "NONE"
        self.last_moved = True
        self._spawn()
        self._spawn()

    def _spawn(self) -> None:
        empty = [(r, c) for r in range(4) for c in range(4) if self.grid[r][c] == 0]
        if empty:
            r, c = self.rng.choice(empty)
            self.grid[r][c] = 2 if self.rng.random() < 0.9 else 4

    def max_tile(self) -> int:
        return max(max(row) for row in self.grid)

    @staticmethod
    def _slide_left(row: list[int]) -> tuple[list[int], int]:
        nz = [x for x in row if x != 0]
        out: list[int] = []
        gained = 0
        i = 0
        while i < len(nz):
            if i + 1 < len(nz) and nz[i] == nz[i + 1]:
                v = nz[i] * 2
                out.append(v)
                gained += v
                i += 2
            else:
                out.append(nz[i])
                i += 1
        out.extend([0] * (4 - len(out)))
        return out, gained

    def move(self, direction: str) -> dict[str, Any]:
        d = direction.lower().strip()
        nxt = [r[:] for r in self.grid]
        gained = 0
        changed = False
        for idx in range(4):
            if d == "left":
                before = nxt[idx][:]
                after, g = self._slide_left(before)
                nxt[idx] = after
            elif d == "right":
                before = nxt[idx][::-1]
                after, g = self._slide_left(before)
                nxt[idx] = after[::-1]
            elif d == "up":
                before = [nxt[r][idx] for r in range(4)]
                after, g = self._slide_left(before)
                for r in range(4):
                    nxt[r][idx] = after[r]
            else:
                before = [nxt[r][idx] for r in range(3, -1, -1)]
                after, g = self._slide_left(before)
                for k, r in enumerate(range(3, -1, -1)):
                    nxt[r][idx] = after[k]
            gained += g
            if before != after:
                changed = True

        self.moves += 1
        self.last_dir = d.upper()
        self.last_moved = changed
        if changed:
            self.grid = nxt
            self.score += gained
            self.valid_moves += 1
            self._spawn()
        return {
            "moved": changed,
            "direction": d,
            "gained": gained,
            "score": self.score,
            "max_tile": self.max_tile(),
        }

    def render_jpeg(self, w: int = 512, h: int = 384) -> bytes:
        img = Image.new("RGB", (w, h), color=(20, 25, 33))
        draw = ImageDraw.Draw(img)
        hud_h = int(h * 0.14)
        draw.rectangle([0, 0, w, hud_h], fill=(11, 15, 20))
        draw.text(
            (12, 16),
            f"2048  SCORE:{self.score}  MAX:{self.max_tile()}  MOVES:{self.moves}  LAST:{self.last_dir}",
            fill=(240, 246, 252),
        )
        board = min(h - hud_h - 20, w - 20)
        bx = (w - board) // 2
        by = hud_h + (h - hud_h - board) // 2
        draw.rectangle([bx, by, bx + board, by + board], fill=(59, 67, 79))
        gap = 8
        cell = (board - gap * 5) // 4
        for r in range(4):
            for c in range(4):
                v = self.grid[r][c]
                x0 = bx + gap + c * (cell + gap)
                y0 = by + gap + r * (cell + gap)
                bg = TILE_RGB.get(v, (147, 51, 234))
                draw.rectangle([x0, y0, x0 + cell, y0 + cell], fill=bg)
                if v > 0:
                    fg = (30, 30, 30) if v in (2, 4, 128, 256, 512, 1024) else (255, 255, 255)
                    draw.text((x0 + cell // 3, y0 + cell // 3), str(v), fill=fg)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        return buf.getvalue()


def pack_edvf(jpeg: bytes, profile_code: int, pose_x: float, flags: int) -> bytes:
    hdr = struct.pack(
        "<4sBBHQfffI",
        FRAME_MAGIC,
        FRAME_VERSION,
        profile_code,
        0,
        int(time.time() * 1000),
        pose_x,
        0.0,
        0.0,
        flags,
    )
    return hdr + jpeg


async def run_test(ws_url: str, token: str, steps: int) -> None:
    game = Game2048()
    headers = {"Authorization": f"Bearer {token}"}
    e2es: list[float] = []
    intervals: list[float] = []
    last_call_ts = 0.0

    async with websockets.connect(ws_url, additional_headers=headers, max_size=16 * 1024 * 1024) as ws:
        await ws.send(
            json.dumps(
                {
                    "type": "task.start",
                    "session_id": f"smoke2048_{int(time.time())}",
                    "robot_id": "mac-2048-smoke",
                    "goal": "用户指令：玩2048这个游戏\n观察视频帧中的 4x4 棋盘，每次调用 move_board(direction) 合并相同数字拿高分。",
                    "tools": GAME_2048_TOOLS,
                    "watch_while_acting": False,
                    "reasoning_effort": "off",
                    "resolution_profile": "default",
                },
                ensure_ascii=False,
            )
        )
        ready = json.loads(await ws.recv())
        assert ready["type"] == "session.ready", ready
        print(f"[2048-smoke] session.ready (tools={ready['tools_count']})")

        call_id = ""
        res_obj: dict[str, Any] = {"event": "game_started", "score": 0, "max_tile": game.max_tile()}
        ok = True

        for i in range(1, steps + 1):
            jpg = game.render_jpeg(512, 384)
            await ws.send(pack_edvf(jpg, 1, i * 0.1, FLAG_FORCE_KEYFRAME | FLAG_ACTION_END_FRAME))
            t0 = time.perf_counter()
            await ws.send(
                json.dumps(
                    {
                        "type": "tool.result",
                        "call_id": call_id,
                        "ok": ok,
                        "result": res_obj,
                        "telemetry": {"score": game.score, "max_tile": game.max_tile(), "moves": game.moves},
                        "request_decision": True,
                    },
                    ensure_ascii=False,
                )
            )

            evt = json.loads(await ws.recv())
            while evt.get("type") == "epoch.rolled":
                print(f"[2048-smoke] epoch rolled -> {evt['new_epoch_id']}")
                evt = json.loads(await ws.recv())

            now = time.perf_counter()
            e2e_ms = (now - t0) * 1000.0
            interval_ms = (now - last_call_ts) * 1000.0 if last_call_ts > 0 else None
            last_call_ts = now
            e2es.append(e2e_ms)
            if interval_ms is not None:
                intervals.append(interval_ms)

            if evt.get("type") != "tool.call":
                print(f"step={i:02d} non-tool event: {evt}")
                break

            call_id = evt["call_id"]
            name = evt["name"]
            args = evt.get("arguments") or {}
            m = evt.get("metrics") or {}

            if name == "move_board":
                res_obj = game.move(args.get("direction", "left"))
                ok = bool(res_obj["moved"])
            elif name == "restart_game":
                game.reset()
                res_obj = {"restarted": True}
                ok = True
            else:
                res_obj = {"ok": True}
                ok = True

            int_s = f"{interval_ms:6.1f}ms" if interval_ms is not None else "     - "
            print(
                f"step={i:02d} | {name}({args}) | moved={ok!s:5} score={game.score:4d} max={game.max_tile():3d} | "
                f"e2e={e2e_ms:6.1f}ms int={int_s} ttft={m.get('ttft_ms')}ms hit={m.get('cache_hit_pct')}%"
            )

    print(
        f"\nSummary: moves={game.moves} valid={game.valid_moves} score={game.score} max_tile={game.max_tile()} | "
        f"e2e_p50={statistics.median(e2es):.1f}ms interval_p50={statistics.median(intervals):.1f}ms"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ws-url", default="ws://1.94.0.106:31234/v1/video-agent/session")
    parser.add_argument("--token", default=os.environ.get("GATEWAY_BEARER_TOKEN", ""))
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    asyncio.run(run_test(args.ws_url, args.token, args.steps))


if __name__ == "__main__":
    main()
