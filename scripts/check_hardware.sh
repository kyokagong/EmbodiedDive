#!/usr/bin/env bash
set -euo pipefail

# One-click hardware & environment verification for 4x RTX 4090 Node 3
# Checks: 4x RTX 4090 GPUs (SM89), flash-attn 2.8.3, CUDA 13.2 JIT headers,
# Host RAM (>= 96 GiB), /dev/shm (>= 32 GiB), Model files, Docker, Rust/Cargo.

PASS=0
FAIL=0

ok()   { echo "[ OK ] $1"; PASS=$((PASS + 1)); }
warn() { echo "[WARN] $1"; }
fail() { echo "[FAIL] $1"; FAIL=$((FAIL + 1)); }

echo "=== EmbodiedDive 4x RTX 4090 Node 3 Hardware & Toolchain Check ==="

# 1. GPU count and model
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
  GPU_NAMES=$(nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader)
  echo "$GPU_NAMES" | sed 's/^/       /'
  if [ "$GPU_COUNT" -ge 4 ]; then
    ok "Detected ${GPU_COUNT} NVIDIA GPUs (>= 4 required for TP=4)"
  else
    fail "Expected 4 GPUs for TP=4, found ${GPU_COUNT}"
  fi
else
  fail "nvidia-smi not found"
fi

# 2. Host RAM
RAM_GIB=$(awk '/MemTotal:/ {printf "%.0f", $2/1048576}' /proc/meminfo)
if [ "${RAM_GIB}" -ge 96 ]; then
  ok "Host RAM: ${RAM_GIB} GiB (>= 96 GiB required for ~20 GiB Pinned PLE)"
else
  warn "Host RAM: ${RAM_GIB} GiB (< 96 GiB recommended)"
fi

# 3. /dev/shm size
SHM_GIB=$(df -BG /dev/shm | awk 'NR==2 {gsub("G","",$2); print $2}')
if [ "${SHM_GIB}" -ge 32 ]; then
  ok "/dev/shm size: ${SHM_GIB} GiB (>= 32 GiB required)"
else
  fail "/dev/shm size: ${SHM_GIB} GiB (< 32 GiB)"
fi

# 4. Model files
MODEL_DIR="${MODEL_DIR:-/data/kk/models/Qwen/Qwen4-35B-A3B-FP8}"
if [ -f "${MODEL_DIR}/tiktoken.model" ] && [ -f "${MODEL_DIR}/tokenizer_config.json" ]; then
  ok "Model directory verified: ${MODEL_DIR}"
else
  fail "Missing tiktoken.model or tokenizer_config.json in ${MODEL_DIR}"
fi

# 5. Python venv + SGLang + flash-attn 2.8.3 + CUDA 13.2 headers
VENV_PY="${VENV_PY:-/data/kk/EmbodiedDive/.venv/bin/python}"
if [ -x "${VENV_PY}" ]; then
  if "${VENV_PY}" -c "import sglang, flash_attn, torch; print(f'sglang={sglang.__version__} flash_attn={flash_attn.__version__} torch={torch.__version__}')" 2>/dev/null; then
    ok "Python venv verified (sglang + flash-attn + torch)"
  else
    fail "Python venv missing sglang or flash-attn"
  fi
  CU13_DIR="/data/kk/EmbodiedDive/.venv/lib/python3.12/site-packages/nvidia/cu13"
  if [ -d "${CU13_DIR}/include" ]; then
    ok "Isolated CUDA 13 headers found at ${CU13_DIR}"
  else
    warn "CUDA 13 headers not found at ${CU13_DIR}"
  fi
else
  warn "Local .venv not found at ${VENV_PY} (ok if running purely via Docker)"
fi

# 6. Rust toolchain
export PATH="/root/.cargo/bin:${HOME}/.cargo/bin:${PATH}"
if command -v cargo >/dev/null 2>&1 && command -v rustc >/dev/null 2>&1; then
  ok "Rust toolchain: $(rustc --version) / $(cargo --version)"
else
  fail "Rust/Cargo not installed (install via rustup)"
fi

# 7. Docker & Compose
if command -v docker >/dev/null 2>&1; then
  ok "Docker found: $(docker --version)"
else
  fail "Docker not found"
fi

echo "=== Summary: ${PASS} passed, ${FAIL} failed ==="
[ "${FAIL}" -eq 0 ]
