# Mac 端 2048 实时流式视觉 Agent 测试客户端

本客户端用于在 **macOS** 上直观验证 4× RTX 4090 服务端（`video-agent-gateway` + `SGLang Qwen4-35B-A3B-FP8`）的真实端到端效果：
- 浏览器渲染 2048 棋盘，以固定 **32 字节小端 `EDVF` 二进制帧头 + JPEG** 实时推流至服务端 `WS /v1/video-agent/session`；
- 在对话框输入 **`玩2048这个游戏`** 后自动开始实时推画面 + 连续调用 `move_board(direction)` 游玩；运行中随时输入文字即可触发 **`task.steer`**（20 ms 抢占纠偏）；
- 实时可视化展示：**单步 E2E 耗时（当前 / P50 / P95）**、**连续工具调用间隔耗时与步/秒**、**服务端 TTFT / LLM / Prefill-Warm 耗时**、**`MambaRadixCache` 命中率与 Epoch 滚动**，以及 **4× RTX 4090 显存/利用率/温度/功耗**。

---

## Mac 快速部署与启动（仅需 `python3`，单依赖 `aiohttp`）

### 1. 将目录同步到你的 Mac（或直接 `git clone` 本仓库）

```bash
scp -r -P 6000 root@1.94.0.106:/data/kk/EmbodiedDive/tools/mac_2048_client ~/mac_2048_client
cd ~/mac_2048_client
```

### 2. 一键启动（自动创建 venv、安装 `aiohttp` 并打开浏览器）

将服务端 `/data/kk/EmbodiedDive/deploy/server-4090/.env` 中的 `GATEWAY_BEARER_TOKEN` 填入环境变量后运行：

```bash
export GATEWAY_BEARER_TOKEN="<从服务端 .env 获取的 Token>"
export EMBODIED_SERVER_URL="http://1.94.0.106:31234"
bash start_mac.sh
```

> 也可以不设环境变量直接运行 `bash start_mac.sh`，启动后在页面右上角输入框填入 Bearer Token 即可。

### 3. 玩法与测试建议

1. 在对话框输入 **`玩2048这个游戏`** 点击「发送」（或点击快捷按钮），页面将立即以 `512×384`（可切换 `384×288` 极速档）实时推帧并不断交互。
2. 观察右侧实时面板与曲线图：
   - **纯视觉模式（默认开启）**：仅靠视频画面让模型读懂 4×4 棋盘，不传数字矩阵；取消勾选可对比「视觉 + 状态矩阵」效果。
   - **随时文字纠偏**：游玩过程中直接输入「优先把最大数字固定在左上角，尽量不要向下滑」，验证 `task.steer` 即时抢占生效。
   - **20 ms 急停**：点击「🛑 急停」验证 `/abort_request` 立即中止在途推理。
   - **导出压测数据**：点击「💾 导出压测 JSON」保存每步耗时与缓存命中明细。
