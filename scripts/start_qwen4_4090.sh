#!/usr/bin/env bash
set -euo pipefail

# 4x RTX 4090 (NUMA 0): TP=4 cuts per-GPU weights from ~20.2GB to ~10.3GB,
# leaving ~40GB+ combined VRAM for MambaRadixCache, video KV, and breakable Prefill CUDA Graphs.
export CUDA_HOME="/data/kk/EmbodiedDive/.venv/lib/python3.12/site-packages/nvidia/cu13"
export PATH="${CUDA_HOME}/bin:/data/kk/EmbodiedDive/.venv/bin:${PATH}"
export CPATH="${CUDA_HOME}/include:${CUDA_HOME}/include/cccl:${CPATH:-}"
export LIBRARY_PATH="${CUDA_HOME}/lib:/usr/local/cuda-12.4/lib64:/usr/local/cuda-12.4/lib64/stubs:/usr/lib/x86_64-linux-gnu:${LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export SGLANG_MM_PRECOMPUTE_HASH=true
export SGLANG_MM_AVOID_RETOKENIZE=true
export no_proxy="localhost,127.0.0.1,::1,${no_proxy:-}"

MODEL_PATH="${MODEL_PATH:-/data/kk/models/Qwen/Qwen4-35B-A3B-FP8}"
PORT="${PORT:-8001}"
HOST="${HOST:-127.0.0.1}"
TP_SIZE="${TP_SIZE:-4}"
MEM_FRACTION="${MEM_FRACTION:-0.72}"

exec /data/kk/EmbodiedDive/.venv/bin/python -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --trust-remote-code \
  --tp-size "${TP_SIZE}" \
  --disable-custom-all-reduce \
  --host "${HOST}" \
  --port "${PORT}" \
  --ple-offload-embedding \
  --ple-offload-backend pinned \
  --qsa-indexer-dtype bfloat16 \
  --mamba-ssm-dtype bfloat16 \
  --mem-fraction-static "${MEM_FRACTION}" \
  --cuda-graph-bs-prefill 16 32 64 128 192 256 384 512 768 1024 1536 2048 \
  --context-length 65536 \
  --max-running-requests 8 \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --enable-cache-report \
  --speculative-algorithm NEXTN \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4
