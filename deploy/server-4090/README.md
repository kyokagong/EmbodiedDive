# 4× RTX 4090 Docker Compose 部署指南（`deploy/server-4090`）

本目录托管节点 3（4× RTX 4090 服务端）的双容器编排（`sglang-qwen4` + 纯 Rust `video-agent-gateway`），**不使用宿主机 `systemd`**。

## 硬性约束核对

1. **`shm_size: "32g"` + `memlock: -1`**：保障 4 卡 NCCL AllReduce 与 ~20 GiB Pinned PLE 卸载无 OOM。
2. **跨容器 `/dev/shm/embodied_dive` 零拷贝帧共享**：网关 `:rw` 写帧、SGLang `:ro` 读帧。
3. **JIT 编译缓存卷 `sglang_jit_cache:/root/.cache`**：重启容器无需重复编译 Triton / FlashInfer 内核。
4. **最小端口暴露**：仅网关监听 `:8080`，`sglang-qwen4:8001` 仅在 Docker 内网 `embodied-net` 可见。
5. **只读 NVML 遥测**：网关通过 `NVIDIA_DRIVER_CAPABILITIES=utility` 读取 4 卡遥测，不占 GPU 计算显存。
6. **就绪探针**：`sglang-qwen4` 启动并自动跑完 `warmup_qwen4.py`（1k/3k/6k 桶）后标记 healthy，再放行网关启动。

## 快速开始

```bash
cd deploy/server-4090
cp .env.example .env
cp config/gateway.example.yaml config/gateway.yaml
# 编辑 .env 填入高强度随机 GATEWAY_BEARER_TOKEN
chmod 600 .env

# 构建并拉起服务
python3 manage.py build
python3 manage.py up

# 检查状态与只读遥测
python3 manage.py status
python3 manage.py health
python3 manage.py logs --service video-agent-gateway --tail 100
```

## 排障建议

- 若首启时间较长（2–5 分钟），通常是首次编译 FlashInfer/Triton JIT 内核；后续重启将直接命中 `sglang_jit_cache` 命名卷。
- 手动复跑预热：`python3 manage.py warmup`。
- 完整 SOP 请参阅 [docs/runbooks/server-4090-ops.md](../../docs/runbooks/server-4090-ops.md)。
