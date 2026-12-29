# WS `/v1/video-agent/session` 与 HTTP 兼容接口契约（v1）

- **协议版本**：`v1`
- **服务端点**：`video-agent-gateway`（默认 `:8080`）
- **鉴权要求**：
  - 所有接口（除显式配置为免鉴权的只读 `/healthz` 外，默认 `/healthz` 仅校验 LAN CIDR 白名单，可配置要求 Bearer）均需通过 **Bearer Token（常量时间比对）** + **来源 IP 命中 LAN CIDR 白名单**。
  - WS 握手支持 `Authorization: Bearer <token>` 请求头（推荐）。
  - 鉴权失败返回 `401 Unauthorized`；IP 不在白名单返回 `403 Forbidden`。

---

## 1. WebSocket 多路复用会话：`WS /v1/video-agent/session`

同一条 WebSocket 连接上复用 **Binary Frame（视频帧）** 与 **Text JSON Frame（控制、工具调用与指标）**。

### 1.1 上行 Binary Frame：固定 32 字节小端序视频帧头 (`EDVF`)

| 偏移 (Bytes) | 长度 | 类型 (Little-Endian) | 字段名 | 说明 |
|---:|---:|---|---|---|
| `0..4` | 4 | `[u8; 4]` | `magic` | 固定魔数 `b"EDVF"`（Embodied Dive Video Frame） |
| `4` | 1 | `u8` | `version` | 协议版本，当前必须为 `1` |
| `5` | 1 | `u8` | `profile` | 目标分辨率档位：`0`=`384×288`（极速巡航）、`1`=`512×384`（默认通用）、`2`=`640×480`（高清特写 ROI） |
| `6..8` | 2 | `u16` | `cam_id` | 摄像头 ID（`0`=主视角头摄，`1`=腕摄等） |
| `8..16` | 8 | `u64` | `ts_ms` | 机器人采集单调/UTC 毫秒时间戳 |
| `16..20` | 4 | `f32` | `pose_x` | 里程计 X（米） |
| `20..24` | 4 | `f32` | `pose_y` | 里程计 Y（米） |
| `24..28` | 4 | `f32` | `pose_yaw` | 航向角 Yaw（弧度或度，保持端内一致；帧差去重默认按度阈值 `2.0°` 判断） |
| `28..32` | 4 | `u32` | `flags` | 位标志：`bit0 (0x01)`=强制关键帧（绕过静止去重）、`bit1 (0x02)`=动作结束尾帧 |
| `32..` | N | `[u8]` | `jpeg_bytes` | 原始 JPEG 图像字节流（必须以 `0xFF 0xD8` 开头） |

### 1.2 上行 Text JSON Frame（机器人 → 服务端）

#### `task.start`
```json
{
  "type": "task.start",
  "session_id": "robot01-20261228-001",
  "robot_id": "robot-01",
  "goal": "请定位茶几上的蓝色水杯，抓取并放到厨房操作台后返回待命点。",
  "tools": [],
  "watch_while_acting": false,
  "evict_previous": true,
  "reasoning_effort": "off",
  "resolution_profile": "default"
}
```
- `tools` 省略或为空时自动使用服务端注册的标准 20 工具集（按 `function.name` 严格字典序排序）。
- `evict_previous=true`（默认）：同一 `robot_id` 开启新会话时自动抢占并清理旧会话（向旧会话发送 `SESSION_EVICTED` 并中止在途推理）。

#### `tool.result`
```json
{
  "type": "tool.result",
  "call_id": "call_step_01",
  "ok": true,
  "result": { "detections": [{ "object_id": "blue_cup_01" }] },
  "telemetry": { "pose": [1.1, 0.3, -12.0], "holding": null },
  "request_decision": true,
  "reasoning_effort": "off"
}
```
- 收到 `tool.result` 且 `request_decision=true` 时，立即封包挂起的微批帧并触发严格前缀延续的工具决策。
- 若连续 2 次 `ok=false` 且未显式指定 `reasoning_effort`，网关自动临时升档至 `low` 辅助重规划。

#### `task.steer`（用户中途文字纠偏）
```json
{
  "type": "task.steer",
  "text": "别拿蓝色杯子了，改拿旁边红色那个",
  "preempt": true
}
```
- `preempt=true`（默认）：若有在途推理，20 ms 内发送 `POST /abort_request` 中止，并立即基于最新文字纠偏触发重决策。

#### `session.abort`
```json
{
  "type": "session.abort",
  "reason": "l0_estop"
}
```
- 立即向 SGLang 发送 `POST /abort_request` 释放计算槽位，暂停 Watch-While-Acting 巡检。

### 1.3 下行 Text JSON Frame（服务端 → 机器人）

- `session.ready`：会话就绪确认与生效分辨率/Epoch 水位线。
- `tool.call`：标准化工具调用与延迟/缓存命中指标（`warm_ms`, `ttft_ms`, `total_ms`, `prompt_tokens`, `cached_tokens`, `completion_tokens`, `cache_hit_pct`）。
- `watch.alert`：Watch-While-Acting 模式下发出的纠偏工具调用或异常预警。
- `task.completed`：模型调用 `finish_task` 后的标准化完结事件。
- `epoch.rolled`：上下文触达水位线触发 Epoch Rollover 摘要压缩与旧帧清理后的通知。
- `error`：结构化机器可读错误码（`BAD_REQUEST`、`INVALID_FRAME_HEADER`、`SESSION_NOT_STARTED`、`SESSION_EVICTED`、`UPSTREAM_UNAVAILABLE`、`UPSTREAM_TIMEOUT`、`TOOL_PARSE_FAILED`、`ABORTED`、`INTERNAL_ERROR`）。

---

## 2. 兼容 HTTP 接口

- `POST /v1/chat/completions`：鉴权后透明代理至 SGLang `:8001/v1/chat/completions`；强制注入唯一 `rid`，并绑定 `InFlightGuard` RAII 守卫，若客户端提前断开 SSE 连接自动在 20 ms 级补发 `:8001/abort_request`。
- `POST /v1/llm/abort`：鉴权后转发 `{"rid": "..."}` 至 `:8001/abort_request`。
- `GET /healthz`：详见 [healthz-telemetry.v1.md](healthz-telemetry.v1.md)。
