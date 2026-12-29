#!/usr/bin/env python3
"""Unified Docker Compose operations CLI for EmbodiedDive 4x RTX 4090 server.

Subcommands: build | up | down | status | warmup | health | logs
(Strictly Docker Compose managed — no systemd units.)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import httpx

DEPLOY_DIR = Path(__file__).resolve().parent
COMPOSE_FILE = DEPLOY_DIR / "docker-compose.yaml"


def compose_cmd() -> list[str]:
    if shutil.which("docker"):
        # Prefer `docker compose` plugin, fallback to standalone `docker-compose`
        check = subprocess.run(
            ["docker", "compose", "version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if check.returncode == 0:
            return ["docker", "compose", "-f", str(COMPOSE_FILE)]
    if shutil.which("docker-compose"):
        return ["docker-compose", "-f", str(COMPOSE_FILE)]
    raise RuntimeError("Neither `docker compose` nor `docker-compose` is available")


def run_compose(extra_args: list[str]) -> int:
    cmd = compose_cmd() + extra_args
    print(f"[manage] $ {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=str(DEPLOY_DIR)).returncode


def ensure_runtime_dirs() -> None:
    shm_dir = Path("/dev/shm/embodied_dive")
    shm_dir.mkdir(parents=True, exist_ok=True)
    cfg = DEPLOY_DIR / "config" / "gateway.yaml"
    example_cfg = DEPLOY_DIR / "config" / "gateway.example.yaml"
    if not cfg.exists() and example_cfg.exists():
        print(f"[manage] Creating {cfg} from {example_cfg}")
        shutil.copyfile(example_cfg, cfg)


def cmd_build(args: argparse.Namespace) -> int:
    extra = ["build"]
    if args.no_cache:
        extra.append("--no-cache")
    if args.service:
        extra.append(args.service)
    return run_compose(extra)


def cmd_up(args: argparse.Namespace) -> int:
    ensure_runtime_dirs()
    extra = ["up", "-d"]
    if args.build:
        extra.append("--build")
    return run_compose(extra)


def cmd_down(args: argparse.Namespace) -> int:
    extra = ["down"]
    if args.volumes:
        extra.append("-v")
    return run_compose(extra)


def cmd_status(_args: argparse.Namespace) -> int:
    return run_compose(["ps"])


def cmd_warmup(args: argparse.Namespace) -> int:
    cmd = compose_cmd() + [
        "exec",
        "-T",
        "sglang-qwen4",
        "/opt/venv/bin/python",
        "/app/scripts/warmup_qwen4.py",
        "--base-url",
        "http://127.0.0.1:8001",
    ]
    if args.skip_multimodal:
        cmd.append("--skip-multimodal")
    print(f"[manage] $ {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=str(DEPLOY_DIR)).returncode


def cmd_health(args: argparse.Namespace) -> int:
    url = f"{args.gateway_url.rstrip('/')}/healthz"
    headers = {}
    token = args.token or os.environ.get("GATEWAY_BEARER_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        with httpx.Client(trust_env=False, timeout=5.0) as client:
            resp = client.get(url, headers=headers)
            print(f"HTTP {resp.status_code} ({url})")
            try:
                print(json.dumps(resp.json(), ensure_ascii=False, indent=2))
            except Exception:
                print(resp.text)
            return 0 if resp.status_code == 200 else 1
    except Exception as exc:
        print(f"[manage] health probe failed: {exc}", file=sys.stderr)
        return 1


def cmd_logs(args: argparse.Namespace) -> int:
    extra = ["logs", f"--tail={args.tail}"]
    if args.follow:
        extra.append("-f")
    if args.service:
        extra.append(args.service)
    return run_compose(extra)


def main() -> int:
    parser = argparse.ArgumentParser(description="EmbodiedDive 4x4090 Docker Compose CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Build container images")
    p_build.add_argument("--no-cache", action="store_true")
    p_build.add_argument("--service", default=None)
    p_build.set_defaults(func=cmd_build)

    p_up = sub.add_parser("up", help="Start sglang-qwen4 + video-agent-gateway stack")
    p_up.add_argument("--build", action="store_true")
    p_up.set_defaults(func=cmd_up)

    p_down = sub.add_parser("down", help="Stop and remove stack containers")
    p_down.add_argument("--volumes", action="store_true")
    p_down.set_defaults(func=cmd_down)

    p_status = sub.add_parser("status", help="Show container status")
    p_status.set_defaults(func=cmd_status)

    p_warmup = sub.add_parser("warmup", help="Run multi-bucket (1k/3k/6k) JIT warmup inside sglang-qwen4")
    p_warmup.add_argument("--skip-multimodal", action="store_true")
    p_warmup.set_defaults(func=cmd_warmup)

    p_health = sub.add_parser("health", help="Query gateway /healthz snapshot")
    p_health.add_argument("--gateway-url", default="http://127.0.0.1:8080")
    p_health.add_argument("--token", default=None)
    p_health.set_defaults(func=cmd_health)

    p_logs = sub.add_parser("logs", help="View container logs")
    p_logs.add_argument("--service", default=None)
    p_logs.add_argument("--tail", type=int, default=100)
    p_logs.add_argument("-f", "--follow", action="store_true")
    p_logs.set_defaults(func=cmd_logs)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
