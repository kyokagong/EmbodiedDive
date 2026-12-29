# `GET /healthz` 只读遥测契约（`embodied.server4090.health/v1`）

- **端点**：`GET /healthz`
- **设计要求**：由后台每 2 秒运行的无锁采集器（`nvml-wrapper` + `/proc/meminfo` + `statvfs(/dev/shm)` + `:8001/health`）更新 `ArcSwap<HealthSnapshot>`；`/healthz` 处理函数直接原子读内存快照，P99 响应 `< 0.2 ms`，**严禁在请求路径中 fork `nvidia-smi` 或阻塞等待上游**。
- **JSON Schema**：[contracts/schemas/healthz.v1.schema.json](../../contracts/schemas/healthz.v1.schema.json)

## 响应示例

```json
{
  "schema": "embodied.server4090.health/v1",
  "status": "ok",
  "timestamp_ms": 1798478400000,
  "uptime_s": 3600,
  "backend_llm": {
    "healthy": true,
    "url": "http://sglang-qwen4:8001",
    "latency_ms": 1.4,
    "error": null
  },
  "gateway_sessions": {
    "active_count": 1,
    "in_flight_requests": 0,
    "total_frames_ingested": 240,
    "total_warm_calls": 48,
    "total_decision_calls": 12
  },
  "gpus": [
    {
      "index": 0,
      "name": "NVIDIA GeForce RTX 4090",
      "memory_used_mib": 20040,
      "memory_total_mib": 24564,
      "utilization_gpu_pct": 12,
      "temperature_c": 44,
      "power_w": 68.5
    }
  ],
  "host_ram": {
    "total_mib": 128000,
    "available_mib": 62000,
    "used_mib": 66000
  },
  "shm_tmpfs": {
    "path": "/dev/shm/embodied_dive",
    "total_bytes": 67645734912,
    "available_bytes": 67500000000,
    "gateway_used_bytes": 4194304,
    "quota_bytes": 8589934592,
    "shm_warning": false
  },
  "warnings": {
    "shm_warning": false,
    "upstream_unavailable": false,
    "nvml_unavailable": false
  }
}
```

## 状态判定规则

- `ok`：`backend_llm.healthy == true` 且 `warnings.shm_warning == false`。
- `degraded`：`backend_llm.healthy == true`，但 `warnings.shm_warning == true` 或 `warnings.nvml_unavailable == true`。
- `unhealthy`：`backend_llm.healthy == false`（HTTP 状态码仍返回 `503 Service Unavailable` 并携带完整 JSON 体，便于节点 1 `console-web` 展示根因）。
