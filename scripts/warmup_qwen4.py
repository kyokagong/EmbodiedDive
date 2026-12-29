#!/usr/bin/env python3
"""Multi-length bucket (1k / 3k / 6k tokens) Startup JIT Warmup for SGLang Qwen4-35B-A3B-FP8.

Design Section 2.3 (#6):
Eliminates one-time ~10s Triton / FlashInfer kernel compilation jitter when crossing
sequence length buckets (~2k / 4k / 8k tokens) before exposing external traffic.
"""

from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

import httpx
from PIL import Image, ImageDraw


def wait_for_health(client: httpx.Client, base_url: str, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        try:
            resp = client.get(f"{base_url}/health", timeout=5.0)
            if resp.status_code == 200:
                print(f"[warmup] SGLang /health ready at {base_url}")
                return
            last_err = f"HTTP {resp.status_code}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(2.0)
    raise RuntimeError(f"SGLang did not become healthy within {timeout_s}s (last error: {last_err})")


def make_warmup_frame(path: Path, width: int = 512, height: int = 384) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (width, height), color=(42, 48, 62))
    draw = ImageDraw.Draw(img)
    draw.rectangle([80, 120, 430, 320], fill=(160, 125, 85), outline=(240, 240, 240), width=2)
    draw.rectangle([220, 160, 280, 250], fill=(40, 120, 245), outline=(255, 255, 255), width=2)
    draw.text((12, 12), "WARMUP FRAME 512x384", fill=(255, 255, 255))
    img.save(path, format="JPEG", quality=85)
    return path


def warmup_text_buckets(client: httpx.Client, base_url: str, buckets: list[int]) -> None:
    """Warm up both prefill-only (max_new_tokens=0) and decode (max_new_tokens=16) across token buckets."""
    unit = "Robot navigation sensor telemetry waypoint clearance verification step. "
    for target_tokens in buckets:
        # ~10 tokens per unit repetition
        repeats = max(16, target_tokens // 10)
        prompt = (
            "<|im_start|>system\nYou are a robot controller.<|im_end|>\n"
            f"<|im_start|>user\n{unit * repeats}\nReply with ok.<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>"
        )

        # 1. Warmup prefill-only path (max_new_tokens=0)
        t0 = time.perf_counter()
        r_warm = client.post(
            f"{base_url}/generate",
            json={
                "text": prompt,
                "sampling_params": {"max_new_tokens": 0, "temperature": 0.0},
            },
            timeout=180.0,
        )
        r_warm.raise_for_status()
        warm_ms = (time.perf_counter() - t0) * 1000.0
        meta_w = (r_warm.json().get("meta_info") or {})

        # 2. Warmup decode + MTP speculative path (max_new_tokens=16)
        t1 = time.perf_counter()
        r_dec = client.post(
            f"{base_url}/generate",
            json={
                "text": prompt,
                "sampling_params": {
                    "max_new_tokens": 16,
                    "temperature": 0.2,
                    "top_p": 0.8,
                    "top_k": 20,
                },
            },
            timeout=180.0,
        )
        r_dec.raise_for_status()
        dec_ms = (time.perf_counter() - t1) * 1000.0
        meta_d = (r_dec.json().get("meta_info") or {})

        print(
            f"[warmup] bucket~{target_tokens} tok | "
            f"actual_prompt={meta_w.get('prompt_tokens', '?')} | "
            f"prefill_0={warm_ms:.1f}ms | decode_16={dec_ms:.1f}ms | "
            f"cached={meta_d.get('cached_tokens', 0)}"
        )


def warmup_multimodal_path(client: httpx.Client, base_url: str, shm_dir: Path) -> None:
    """Warm up 27-layer ViT + Layer-1 SHA256 Preprocess Cache + MambaRadixCache multimodal path."""
    frame_path = make_warmup_frame(shm_dir / "_warmup" / "warmup_512x384.jpg")
    prompt = (
        "<|im_start|>system\nYou are a robot vision controller.<|im_end|>\n"
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>\n"
        "Identify the primary object briefly.<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )
    t0 = time.perf_counter()
    resp = client.post(
        f"{base_url}/generate",
        json={
            "text": prompt,
            "image_data": [str(frame_path)],
            "sampling_params": {"max_new_tokens": 16, "temperature": 0.2},
        },
        timeout=180.0,
    )
    resp.raise_for_status()
    ms = (time.perf_counter() - t0) * 1000.0
    meta = resp.json().get("meta_info") or {}
    print(
        f"[warmup] multimodal ViT 512x384 | prompt_tokens={meta.get('prompt_tokens', '?')} | "
        f"elapsed={ms:.1f}ms"
    )
    try:
        frame_path.unlink(missing_ok=True)
        frame_path.parent.rmdir()
    except OSError:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-bucket JIT warmup for SGLang Qwen4")
    parser.add_argument("--base-url", default="http://127.0.0.1:8001")
    parser.add_argument("--wait-timeout", type=float, default=600.0)
    parser.add_argument("--buckets", nargs="+", type=int, default=[1024, 3072, 6144])
    parser.add_argument("--shm-dir", default="/dev/shm/embodied_dive")
    parser.add_argument("--skip-multimodal", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    with httpx.Client(trust_env=False) as client:
        wait_for_health(client, args.base_url.rstrip("/"), args.wait_timeout)
        warmup_text_buckets(client, args.base_url.rstrip("/"), args.buckets)
        if not args.skip_multimodal:
            warmup_multimodal_path(client, args.base_url.rstrip("/"), Path(args.shm_dir))

    print(f"[warmup] all buckets complete in {time.perf_counter() - t_start:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
