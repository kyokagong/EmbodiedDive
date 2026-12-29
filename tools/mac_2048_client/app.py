#!/usr/bin/env python3
"""Mac Local Bridge & Web UI Server for EmbodiedDive 2048 Streaming-Video Agent Test Client.

Runs on macOS (or Linux), serves the interactive 2048 Visual Agent UI at http://127.0.0.1:8765,
and bridges Browser WebSocket <-> 4x RTX 4090 `WS /v1/video-agent/session` with:
- `Authorization: Bearer <token>` injection (browser WebSocket API cannot set custom headers)
- Zero-copy passthrough of 32-byte little-endian `EDVF` binary JPEG frames
- Read-only `/api/healthz` proxy for live 4x RTX 4090 GPU telemetry display
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import aiohttp
from aiohttp import WSMsgType, web

STATIC_DIR = Path(__file__).resolve().parent / "static"


def http_to_ws_url(http_base: str) -> str:
    base = http_base.rstrip("/")
    if base.startswith("https://"):
        return "wss://" + base[len("https://") :] + "/v1/video-agent/session"
    if base.startswith("http://"):
        return "ws://" + base[len("http://") :] + "/v1/video-agent/session"
    return f"ws://{base}/v1/video-agent/session"


async def handle_index(_request: web.Request) -> web.FileResponse:
    return web.FileResponse(STATIC_DIR / "index.html")


async def handle_config(request: web.Request) -> web.Response:
    cfg = request.app["client_config"]
    return web.json_response(
        {
            "server_http_url": cfg["server_http_url"],
            "server_ws_url": cfg["server_ws_url"],
            "has_token": bool(cfg["token"]),
        }
    )


async def handle_healthz(request: web.Request) -> web.Response:
    cfg = request.app["client_config"]
    server_http = request.query.get("server_url") or cfg["server_http_url"]
    url = f"{server_http.rstrip('/')}/healthz"
    headers = {}
    token = cfg["token"]
    if token:
        headers["Authorization"] = f"Bearer {token}"

    session: aiohttp.ClientSession = request.app["http_session"]
    try:
        async with session.get(url, headers=headers, timeout=aiohttp.ClientTimeout(total=4)) as resp:
            text = await resp.text()
            return web.Response(
                status=resp.status,
                text=text,
                content_type="application/json",
            )
    except Exception as exc:
        return web.json_response(
            {"status": "unreachable", "error": str(exc)},
            status=503,
        )


async def handle_ws_bridge(request: web.Request) -> web.WebSocketResponse:
    browser_ws = web.WebSocketResponse(max_msg_size=16 * 1024 * 1024)
    await browser_ws.prepare(request)

    cfg = request.app["client_config"]
    override_server = request.query.get("server_url")
    override_token = request.query.get("token")

    ws_url = http_to_ws_url(override_server) if override_server else cfg["server_ws_url"]
    token = override_token if override_token else cfg["token"]

    if not token:
        await browser_ws.send_json(
            {
                "type": "error",
                "code": "MISSING_TOKEN",
                "message": "请在启动参数 --token / 环境变量 GATEWAY_BEARER_TOKEN 或页面右上角填写 Bearer Token",
                "recoverable": False,
            }
        )
        await browser_ws.close()
        return browser_ws

    session: aiohttp.ClientSession = request.app["http_session"]
    headers = {"Authorization": f"Bearer {token}"}

    try:
        upstream_ws = await session.ws_connect(
            ws_url,
            headers=headers,
            heartbeat=20.0,
            max_msg_size=16 * 1024 * 1024,
            timeout=aiohttp.ClientTimeout(total=15),
        )
    except Exception as exc:
        await browser_ws.send_json(
            {
                "type": "error",
                "code": "UPSTREAM_CONNECT_FAILED",
                "message": f"无法连接服务端 {ws_url}: {exc}",
                "recoverable": False,
            }
        )
        await browser_ws.close()
        return browser_ws

    await browser_ws.send_json(
        {
            "type": "bridge.connected",
            "upstream_ws_url": ws_url,
        }
    )

    async def browser_to_upstream() -> None:
        try:
            async for msg in browser_ws:
                if msg.type == WSMsgType.BINARY:
                    await upstream_ws.send_bytes(msg.data)
                elif msg.type == WSMsgType.TEXT:
                    await upstream_ws.send_str(msg.data)
                elif msg.type in (WSMsgType.CLOSE, WSMsgType.ERROR):
                    break
        except Exception:
            pass

    async def upstream_to_browser() -> None:
        try:
            async for msg in upstream_ws:
                if msg.type == WSMsgType.TEXT:
                    await browser_ws.send_str(msg.data)
                elif msg.type == WSMsgType.BINARY:
                    await browser_ws.send_bytes(msg.data)
                elif msg.type in (WSMsgType.CLOSE, WSMsgType.ERROR):
                    break
        except Exception:
            pass

    t1 = asyncio.create_task(browser_to_upstream())
    t2 = asyncio.create_task(upstream_to_browser())
    done, pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
    for task in pending:
        task.cancel()
    for task in done:
        _ = task.exception() if not task.cancelled() else None

    if not upstream_ws.closed:
        await upstream_ws.close()
    if not browser_ws.closed:
        await browser_ws.close()
    return browser_ws


async def on_startup(app: web.Application) -> None:
    # Bypass system proxy for direct connection to public IP / LAN server
    app["http_session"] = aiohttp.ClientSession(trust_env=False)


async def on_cleanup(app: web.Application) -> None:
    await app["http_session"].close()


def create_app(server_http_url: str, token: str) -> web.Application:
    app = web.Application()
    app["client_config"] = {
        "server_http_url": server_http_url.rstrip("/"),
        "server_ws_url": http_to_ws_url(server_http_url),
        "token": token,
    }
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_get("/", handle_index)
    app.router.add_get("/api/config", handle_config)
    app.router.add_get("/api/healthz", handle_healthz)
    app.router.add_get("/ws/bridge", handle_ws_bridge)
    return app


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Mac 2048 Streaming-Video Agent Test Client for EmbodiedDive 4x4090"
    )
    parser.add_argument(
        "--server",
        default=os.environ.get("EMBODIED_SERVER_URL", "http://1.94.0.106:31234"),
        help="EmbodiedDive gateway HTTP URL (default: http://1.94.0.106:31234)",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("GATEWAY_BEARER_TOKEN", ""),
        help="Gateway Bearer token (or set GATEWAY_BEARER_TOKEN env var)",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    print(
        f"[2048-client] UI ready at http://{args.host}:{args.port}\n"
        f"[2048-client] Target server: {args.server} (token={'configured' if args.token else 'not set — enter in UI'})"
    )
    app = create_app(args.server, args.token)
    web.run_app(app, host=args.host, port=args.port, print=None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
