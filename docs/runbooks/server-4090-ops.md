# 4× RTX 4090 服务端部署、JIT 预热与排障手册（Runbook）

本手册面向 **节点 3（4× RTX 4090 服务端）**，严格遵循 Docker Compose 双容器化部署（**禁用宿主机 `systemd`**）。

---

## 1. 部署前硬件与环境核验

执行一键核验脚本，确保 4× RTX 4090（`SM89`）、原生 `flash-attn 2.8.3`、CUDA 13.2 工具链、物理内存（≥ 96 GiB）、`/dev/shm`（≥ 32 GiB）及 Rust 工具链全部就绪：

```bash
bash scripts/check_hardware.sh
```

强制检查红线（见主设计 2.3 节）：
1. 必须安装与 `torch 2.15 + cu132 + cp312` 匹配的 `flash-attn==2.8.3+cu132torch2.15`。
2. 禁止在 `SM89` 上启用 `--qsa-indexer-dtype fp8_e4m3`，必须显式锁定 `bfloat16` 与 `--mamba-ssm-dtype bfloat16`。
3. 显式配置 `--mem-fraction-static 0.72` 与 12 桶 `--cuda-graph-bs-prefill 16 32 64 128 192 256 384 512 768 1024 1536 2048`。
4. 必须启用 `--ple-offload-embedding --ple-offload-backend pinned` 与 `--disable-custom-all-reduce`。
5. `sglang-qwen4` 容器必须配置 `shm_size: "32g"` 与 `ulimits: { memlock: { soft: -1, hard: -1 } }`。
6. 必须持久化 `sglang_jit_cache:/root/.cache`，并在开放流量前跑完 `scripts/warmup_qwen4.py`。

---

## 2. Docker Compose 生产启停

```bash
cd deploy/server-4090
cp .env.example .env
cp config/gateway.example.yaml config/gateway.yaml
# 设置强随机 Token（严禁入库）
chmod 600 .env
```

使用统一运维 CLI `manage.py`：

```bash
# 构建双容器镜像（sglang-qwen4 + 纯 Rust video-agent-gateway）
python3 deploy/server-4090/manage.py build

# 启动服务（自动等待 sglang-qwen4 healthcheck + warmup 就绪后再启动 gateway）
python3 deploy/server-4090/manage.py up

# 查看容器状态、健康快照与最近日志
python3 deploy/server-4090/manage.py status
python3 deploy/server-4090/manage.py health
python3 deploy/server-4090/manage.py logs --service video-agent-gateway --tail 100

# 手动补跑多长度桶 (1k / 3k / 6k) JIT 预热
python3 deploy/server-4090/manage.py warmup

# 优雅停服
python3 deploy/server-4090/manage.py down
```

---

## 3. 宿主机直跑调试（已有 SGLang 进程在 `:8001`）

当宿主机已通过 `scripts/start_qwen4_4090.sh` 启动 SGLang（`:8001`）时，可先执行多长度桶预热再启动本地编译的 Rust 网关：

```bash
# 1. 多长度桶 (1k / 3k / 6k) JIT 预热
.venv/bin/python scripts/warmup_qwen4.py --base-url http://127.0.0.1:8001

# 2. 启动纯 Rust video-agent-gateway
GATEWAY_BEARER_TOKEN="<your-secret-token>" \
  ./services/video-agent-gateway/target/release/video-agent-gateway \
  --config deploy/server-4090/config/gateway.example.yaml
```

---

## 4. 故障排查与降级 SOP

| 现象 | 排查命令 / 检查点 | 处置措施 |
|---|---|---|
| `/healthz` 返回 `503` 且 `upstream_unavailable=true` | `manage.py logs --service sglang-qwen4 --tail 100` | 检查 4 卡显存与 NCCL 状态；Docker `restart: unless-stopped` 会自动拉起容器并复用 `sglang_jit_cache` 卷 |
| `/healthz` 显示 `shm_warning=true` | `df -h /dev/shm && du -sh /dev/shm/embodied_dive/*` | 网关会自动驱逐最老非活跃会话帧目录；确认是否有异常僵尸会话未断开 |
| 首步请求出现 ~10s 卡顿 | 确认是否跳过 `warmup_qwen4.py` 或丢失 `sglang_jit_cache` 卷 | 重新执行 `python3 deploy/server-4090/manage.py warmup` |
| WS 连接返回 `401` / `403` | 检查 `Authorization: Bearer` 头与来源 IP 是否在 `allowed_cidrs` 白名单内 | 更新 `config/gateway.yaml` 白名单或校验 `.env` 中 `GATEWAY_BEARER_TOKEN` |
| 模型偶发输出非法工具格式 | 检查审计日志 `tool_iterations.jsonl` 中 `retry_count` 与 `parse_error` | 网关内置三语法解析器（JSON / XML / Pythonic）+ 失败自动带格式提示重试 1 次；若持续失败可由节点 1 切换 `reasoning_effort="low"` |
