# EmbodiedDive — 4× RTX 4090 Streaming-Video Embodied Agent Server (Node 3)

4× RTX 4090 具身机器人服务端（三节点架构中的节点 3）：**文字任务与随时文字纠偏 + 连续视频流 Micro-Batch 异步预填充（`MambaRadixCache` 精确前缀对齐）+ 亚秒级工具调用闭环**。

- **推理引擎**：`SGLang 1.0.1` + `Qwen/Qwen4-35B-A3B-FP8`（`TP=4` + Pinned PLE + 原生 FA2 `2.8.3` + 12 桶 Prefill CUDA Graph + NEXTN MTP 投机解码）
- **自研编排网关**：纯 Rust `video-agent-gateway`（`:8080`，`axum` + `tokio` + `tiktoken-rs` + `zune-jpeg` + `fast_image_resize` + `nvml-wrapper`，零 Python 运行时依赖，与官方 `encoding_qwen4.py` 逐 token 100% 比特级一致）
- **实机验证延迟（4× RTX 4090）**：`512×384` 单步工具决策 P50 `416.6 ms` / P95 `568.9 ms`（12/12 `<1s`），`384×288` P50 `356.5 ms` / P95 `406.9 ms`，`MambaRadixCache` 平均命中率 `94.0%`，`/abort_request` 抢占 `20 ms`。

---

## 目录导航

- 主详细设计：[docs/design/2026-12-28-4090-streaming-video-agent-server-design.md](docs/design/2026-12-28-4090-streaming-video-agent-server-design.md)
- 协议契约与 JSON Schema：[docs/contracts/video-session-ws.v1.md](docs/contracts/video-session-ws.v1.md) · [docs/contracts/healthz-telemetry.v1.md](docs/contracts/healthz-telemetry.v1.md) · [contracts/schemas/](contracts/schemas/)
- 运维手册：[docs/runbooks/server-4090-ops.md](docs/runbooks/server-4090-ops.md)
- 纯 Rust 网关源码：[services/video-agent-gateway/](services/video-agent-gateway/)
- Docker Compose 部署编排：[deploy/server-4090/](deploy/server-4090/)
- 压测与仿真工具：[benchmarks/](benchmarks/) · [tools/video_agent_sim_cli.py](tools/video_agent_sim_cli.py)

---

## 快速开始

### 1. 硬件与环境一键核验
```bash
bash scripts/check_hardware.sh
```

### 2. 运行纯 Rust 网关测试（含官方 `encoding_qwen4.py` Golden 比特级对齐）
```bash
cd services/video-agent-gateway
cargo test
cargo clippy --all-targets -- -D warnings
cargo build --release
```

### 3. Docker Compose 生产部署（无 systemd）
```bash
cd deploy/server-4090
cp .env.example .env
cp config/gateway.example.yaml config/gateway.yaml
chmod 600 .env   # 填入强随机 GATEWAY_BEARER_TOKEN

python3 manage.py build
python3 manage.py up
python3 manage.py health
```

### 4. 本地仿真推流联调
```bash
GATEWAY_BEARER_TOKEN="<your-token>" \
  .venv/bin/python tools/video_agent_sim_cli.py --fps 2.0 --profile default
```
