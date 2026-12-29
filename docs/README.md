# EmbodiedDive 4× RTX 4090 服务端文档目录

本目录归档 `EmbodiedDive` 4× RTX 4090 服务端（三节点具身机器人架构中的 **节点 3**）的架构与开发设计、对外协议契约、运维手册与实机压测证据。

---

## 1. 文档总索引

| 分类 | 文档 | 定位与说明 | 当前状态 |
|---|---|---|---|
| **主设计方案（v1 当前路线）** | [2026-12-28-4090-streaming-video-agent-server-design.md](design/2026-12-28-4090-streaming-video-agent-server-design.md) | **v1 现行主设计**：无语音、文字任务 + 流式视频 Micro-Batch 异步预填充（`POST /generate` `max_new_tokens=0` + `MambaRadixCache`）+ 4×4090 `TP=4` `Qwen4-35B-A3B-FP8` + **纯 Rust `video-agent-gateway`** 模块拆解、目录规划与实测证据 | **已落地** |
| **历史参考设计（全双工语音路线）** | [2026-12-28-4090-full-duplex-server-architecture.md](desigin/2026-12-28-4090-full-duplex-server-architecture.md) | 原路线 A 参考稿（GPU 0 `sglang-omni` `MiniCPM-o 4.5` + GPU 1–2 `Qwen4-35B-A3B`）；v1 已暂缓实时语音，留作 v2 参考 | 已归档参考 |
| **对外接口契约** | [contracts/video-session-ws.v1.md](contracts/video-session-ws.v1.md) | `WS /v1/video-agent/session` 32B 二进制视频帧头、文字任务/纠偏、工具调用与 Epoch 滚动契约 | **已落地** |
| | [contracts/healthz-telemetry.v1.md](contracts/healthz-telemetry.v1.md) | `GET /healthz`（`embodied.server4090.health/v1`）遥测与告警字段规范 | **已落地** |
| **运维与排障手册** | [runbooks/server-4090-ops.md](runbooks/server-4090-ops.md) | 4×4090 Docker Compose 构建与部署、`shm_size`/`memlock` 配置、JIT 缓存卷与故障降级 SOP | **已落地** |

---

## 2. 配套脚本与实机验证证据

- **推理启动与预热脚本**：[scripts/start_qwen4_4090.sh](../scripts/start_qwen4_4090.sh) · [scripts/warmup_qwen4.py](../scripts/warmup_qwen4.py) · [scripts/check_hardware.sh](../scripts/check_hardware.sh)
- **纯 Rust 网关服务**：[services/video-agent-gateway/](../services/video-agent-gateway/)
- **Docker Compose 编排**：[deploy/server-4090/](../deploy/server-4090/)
- **12 步长程 & 50+ 步 Epoch Rollover 压测**：[benchmarks/bench_long_horizon_video_tools.py](../benchmarks/bench_long_horizon_video_tools.py) · [benchmarks/bench_epoch_rollover.py](../benchmarks/bench_epoch_rollover.py)
- **实机稳态压测数据**：
  - `512×384`（2 帧/步，12 步全部 `< 1s`，Mode B1 P50 `416.6 ms` / P95 `568.9 ms`，缓存命中 `94.0%`）：[steady_512x384.json](../benchmarks/results/steady_512x384.json)
  - `384×288`（2 帧/步，12 步全部 `< 1s`，Mode B1 P50 `356.5 ms` / P95 `406.9 ms`，缓存命中 `93.9%`）：[steady_384x288.json](../benchmarks/results/steady_384x288.json)
