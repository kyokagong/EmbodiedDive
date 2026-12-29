# 4× RTX 4090 服务端详细设计方案（v1）：文字任务 + 流式视频 Micro-Batch 异步预填充 + 亚秒级工具调用闭环

> **状态**：v1 详细设计稿（核心推理引擎 `SGLang 1.0.1` + `Qwen/Qwen4-35B-A3B-FP8` `TP=4` 部署、`POST /generate` 异步视频预填充热缓存与 12 步长程工具调用链路**已在 4× RTX 4090 实机验证通过**；自研网关 `video-agent-gateway` 待按本文档进入编码实施）
> **实机验证硬件**：4× NVIDIA GeForce RTX 4090 24 GB（总显存 96 GB，Ada Lovelace `SM89`，Driver `580.65.06`，`GPU 0↔1` 与 `GPU 2↔3` 为 `PHB`，四卡同属 NUMA 0）；宿主机物理内存 **125 GiB**（Swap 0 B）；`/dev/shm` 内存盘 **63 GiB**；NVMe 剩余 **1.1 TB**
> **系统定位（三节点具身机器人架构中的节点 3）**：
> - **节点 1（机器人本体板 `embodied_edge`）**：负责本机 L0 `<10 ms` 急停、运控/导航安全门禁（`control-core` / `robot-runtime` / `navi-core`）及 `crates/agent`；
> - **节点 2（独立 AGX Orin 64GB）**：独立 `vln-runner`（`APXinf` + `LightNav-0.5`）；
> - **节点 3（本服务端，4× RTX 4090）**：v1 聚焦 **文字任务下达 / 随时文字纠偏 + 连续视频流 Micro-Batch 异步预填充 + 亚秒级工具调用迭代**，彻底去掉 v1 非必需的实时语音（ASR/TTS）链路，并保留 v2 平滑扩展语音或下一代单模型全双工引擎的契约接口。
> **关联文件**：[启动脚本](../../scripts/start_qwen4_4090.sh) · [12 步长程压测脚本](../../benchmarks/bench_long_horizon_video_tools.py) · [512×384 实测报告](../../benchmarks/results/steady_512x384.json) · [384×288 实测报告](../../benchmarks/results/steady_384x288.json) · [原语音全双工参考设计](../desigin/2026-12-28-4090-full-duplex-server-architecture.md)

---

## 1. 架构目标、v1 范式收敛与边界红线

### 1.1 为什么 v1 收敛为「无语音 + 单大脑流式视频工具迭代」？

相比早期「GPU 0 跑 `MiniCPM-o 4.5` 语音全双工 + GPU 1–2 跑 `Qwen4-35B-A3B` 后端」的双模型方案，本版 v1 依据核心业务诉求（文字表达任务、LLM 快速流式读视频并高频输出工具调用加速任务完成）和 4×4090 实机摸底结果，做出三项关键收敛：

1. **砍掉 v1 语音链路（ASR + TTS），全算力集中服务视觉-动作闭环**：
   - 不再部署 `sglang-omni` 与 `MiniCPM-o 4.5`（9B），彻底消除双模型上下文割裂、`<delegate>` 委派额外跳变、Talker 误读标签风险与 1s 音频 TDM 边界延迟。
2. **基于实机显存核算，推理拓扑从 `TP=2` 升级为 `TP=4`**：
   - 实机验证表明：`Qwen/Qwen4-35B-A3B-FP8` 在 `TP=2` 下每卡仅主模型 FP8 权重（`18.83 GB`）+ MTP 层（`1.36 GB`）+ CUDA/NCCL 上下文（`1.10 GB`）即达 **`21.29 GB/卡`**，导致 `--mem-fraction-static 0.82` 静态缓存余量为 `-1.50 GB` 无法启动。
   - `SGLang 1.0.1` 的 `Qwen4` 实现已原生通过 `ReplicatedLinear` 复制 `key_proj` / `value_proj`（无需改源码支持 `num_key_value_heads=2`），切为 **`TP=4`（4× RTX 4090 全开）** 后每卡主权重降至 **`10.03 GB`**，四卡合计释放 **377,408 tokens** KV 缓存池与 **4× 显存聚合带宽**，单次工具调用稳态压缩至 **0.35s – 0.57s**。
3. **零修改 SGLang 内核，靠编排层驱动原生 `POST /generate` 异步预填充**：
   - 不侵入 SGLang 源码，而是通过自研编排网关 **`video-agent-gateway (:8080)`** 掌控 `encoding_qwen4.py` 精确 `input_ids` 拼接权，趁机器人执行物理动作的 0.5s – 3.0s 窗口，异步调用 SGLang 原生 **`POST /generate`（`max_new_tokens=0` + `/dev/shm` 本地帧路径）** 将新攒好的视频 Micro-Batch 提前刷进 **`MambaRadixCache`**，决策步实测命中率达 **87.4% – 96.7%**。

### 1.2 三条不可突破的系统边界

- **零硬件控制权**：4×4090 服务端只接收视频流、遥测和文字任务，只输出结构化工具调用建议、巡检告警与状态摘要；**绝不直连机器人 ROS 2 / SDK / HAL 或节点 2 `vln-runner`**，一切实体动作必须经节点 1 安全门禁执行。
- **零 SGLang 源码侵入**：推理引擎保持官方 `sglang` 发行包纯净可升级，所有视频帧流摄取、帧差去重、分辨率分级、前缀树对齐、异步预热与 Epoch 滚动压缩全部收口在自研 `video-agent-gateway` 层。
- **零密钥入库与日志脱敏**：不暴露无鉴权端口；Bearer Token 仅从环境变量或 `0600` 文件加载，严禁写入代码、镜像或 JSONL 审计日志；审计日志严禁落盘原始图像 Base64/字节。

---

## 2. 总体拓扑与 4× RTX 4090 实机资源核算

### 2.1 服务拓扑图

```mermaid
flowchart TB
  subgraph Node1["节点 1：机器人本体板 (embodied_edge)"]
    Agent["crates/agent (文字任务 + 工具执行器 + 本机 L0 <10ms 急停)"]
    Cam["机器人摄像头流 (2-5 Hz 原始 JPEG 二进制帧 + 位姿遥测)"]
    Console["control-core / console-web (只读遥测与文字控制台)"]
  end

  subgraph Node3["节点 3：4x RTX 4090 服务器 (96 GB VRAM, 125 GiB RAM, 63 GiB /dev/shm)"]
    subgraph GW["自研核心服务: video-agent-gateway (:8080, 纯 Rust: axum + tokio + tiktoken-rs)"]
      Auth["Bearer 鉴权 (subtle) & LAN CIDR 白名单 (ipnet)"]
      Ingest["二进制帧流接入 & SIMD 缩放/帧差关键帧过滤 (zune-jpeg + fast_image_resize)"]
      Assembler["Micro-Batch 组装器 & Append-Only 会话状态机 (Epoch Rollover)"]
      Tok["纯 Rust Qwen4 Codec (tiktoken-rs + EncodeSegment IR 精确 input_ids)"]
      Sched["异步 Prefill-Warm 调度器 & 工具循环代理 & RAII 20ms /abort_request"]
      Health["2s 后台无锁采集器 (nvml-wrapper / /proc/meminfo / /dev/shm / :8001)"]
    end

    SHM["宿主机共享帧盘: /dev/shm/embodied_dive (63 GiB tmpfs, gateway:rw / sglang:ro)"]

    subgraph SGL["容器 2: sglang-qwen4 (SGLang 1.0.1, sglang-qwen4:8001 仅内部网络可见, TP=4)"]
      GPU03["GPU 0 + GPU 1 + GPU 2 + GPU 3 (4x RTX 4090, NUMA 0, shm_size=32g, memlock=-1)\nQwen/Qwen4-35B-A3B-FP8 (30 GDN + 10 QSA + 27-layer ViT + MTP)\n- 原生 FA2 (flash-attn 2.8.3) + BF16 QSA Indexer\n- 12 桶 breakable Prefill CUDA Graph + Full Decode CUDA Graph\n- MambaRadixCache (KV + GDN SSM 状态) + 377K tokens KV 池\n- NEXTN MTP 投机解码 (steps=3, draft=4)"]
      HostRAM["宿主机物理内存 (125 GiB RAM)\n承载 ~20 GiB Pinned FP8 PLE N-gram 查表 + Layer-1 Preprocess Cache"]
      GPU03 <-->|"PCIe 4.0 Pinned"| HostRAM
    end

    Audit["异步脱敏 JSONL 审计落盘 (/var/log/embodied_dive/)"]
  end

  Cam ==>|"LAN WS 二进制帧流 (JPEG bytes + 帧头)"| GW
  Agent <==>|"LAN WS /v1/video-agent/session (文字任务/纠偏/tool_result <-> tool_call)"| GW
  Console -.->|"GET /healthz (只读遥测)"| GW

  Ingest -->|"零拷贝写帧"| SHM
  SHM -.->|"本地路径读取 (Layer-1 SHA256 缓存)"| SGL
  Sched -->|"动作期后台 POST /generate (max_new_tokens=0)"| SGL
  Sched <-->|"决策期 POST /generate (stream=true) & POST /abort_request"| SGL
  GW -.-> Audit
```

### 2.2 实机验证资源核算表（`TP=4` 稳态实测）

| 资源项 | 实测占用 | 容量上限 | 余量与说明 |
|---|---|---|---|
| **GPU 0–3 单卡主模型权重（FP8 + ViT BF16）** | **10.03 GB / 卡** | 24.56 GB / 卡 | 4 卡均摊，加载耗时 ~24s |
| **GPU 0–3 单卡 MTP 投机层权重** | **~0.70 GB / 卡** | 24.56 GB / 卡 | `Qwen4ExpForCausalLMMTP` |
| **GPU 0–3 单卡 Prefill CUDA Graph（12 桶）** | **1.04 GB / 卡** | 24.56 GB / 卡 | `16..2048` 12 桶，捕获耗时 14.8s |
| **GPU 0–3 稳态总显存占用（含 KV + Mamba 池）** | **19.5 – 20.0 GB / 卡** | 24.56 GB / 卡 | `--mem-fraction-static 0.72`；**KV 池总计 377,408 tokens**，每卡留 ~4.5–5.0 GB 激活安全余量 |
| **宿主机物理内存（含 PLE Pinned 表）** | **42 GiB 已用（含 20 GiB shared PLE）** | **125 GiB** | 剩余可用 **61 GiB**，Swap 0 B |
| **`/dev/shm` 临时视频帧缓存盘** | 按需配置上限 **≤ 8 GiB** | **63 GiB** | 单帧 `512×384` JPEG 约 15–35 KB，1000 帧仅 ~25 MB，配合会话退出与 TTL 清理零泄漏 |
| **模型权重磁盘占用** | **56.07 GiB**（55 文件） | 1.1 TB 可用 | 路径 `/data/kk/models/Qwen/Qwen4-35B-A3B-FP8` |

### 2.3 RTX 4090（`SM89`）实机避坑与环境锁定清单（已验证）

部署或迁移到同型号 4× RTX 4090 服务器时，以下 **6 条实机踩坑项为强制检查红线**：

1. **必须安装匹配版本的预编译原生 `flash-attn`（FA2）**：
   - `sglang[all]` 默认不安装 `flash-attn`；在 `SM89` 上缺失 FA2 时，QSA 稀疏解码会回退至实验性 `FA4 CuTeDSL` 内核并在 `pack_gqa` 触发 MLIR `crd2idx` 编译报错。
   - **已验证解法**：安装与 `torch 2.15 + cu132 + cp312` 精确匹配的预编译 wheel `flash-attn==2.8.3+cu132torch2.15`（无需从源码编译，零改 SGLang）。
2. **禁止在 `SM89` 启用 `--qsa-indexer-dtype fp8_e4m3`**：
   - 必须显式指定 `--qsa-indexer-dtype bfloat16` 与 `--mamba-ssm-dtype bfloat16`。
3. **必须显式收敛 Prefill CUDA Graph 分桶并控制静态显存占比**：
   - 默认 50 个 `breakable` Prefill 分桶会消耗约 3.5 GB 显存并在 `mem-fraction-static=0.85` 下触发图实例化 OOM；
   - **已验证配方**：`--mem-fraction-static 0.72` + `--cuda-graph-bs-prefill 16 32 64 128 192 256 384 512 768 1024 1536 2048`（12 桶全覆盖微批区间，仅占 1.04 GB/卡）。
4. **必须启用 PLE Pinned 卸载与禁用 Custom AllReduce**：
   - 必传 `--ple-offload-embedding --ple-offload-backend pinned`（严禁 `--no-ple-offload-embedding`）；
   - 消费级 RTX 4090 驱动不支持 GPU P2P，显式传 `--disable-custom-all-reduce` 走 NCCL 避免启动告警与无效探测。
5. **隔离宿主机旧版 CUDA Toolkit，锁定 `.venv` 内 CUDA 13.2 JIT 工具链**：
   - 若宿主机 `/usr/local/cuda` 为旧版 CUDA 12.4，首次请求编译 FlashInfer `speculative_sampling` / `sampling` JIT 模块会报缺少 CCCL 13 头文件或链接失败；
   - **已验证解法**：安装 `nvidia-curand`，并在启动脚本中强制将 `CUDA_HOME` / `PATH` / `CPATH` / `LIBRARY_PATH` 指向 `.venv/lib/python3.12/site-packages/nvidia/cu13`（已固化于 [start_qwen4_4090.sh](../../scripts/start_qwen4_4090.sh)）。
6. **服务就绪前必须执行多长度桶预热（Startup JIT Warmup）**：
   - 实测发现首次跨过新的序列长度阈值（如 ~2k / 4k / 8k tokens）时会触发一次性 ~10s 的 Triton 内核编译；生产启动脚本必须在 `/health` 放行外部流量前，自动跑完覆盖 1k / 3k / 6k tokens 的预热请求，将稳态首包抖动归零。

---

## 3. 核心机理设计：流式视频 Micro-Batch 异步预填充与 `MambaRadixCache` 对齐

### 3.1 端到端异步预填充与抢占时序

```mermaid
sequenceDiagram
  autonumber
  participant Robot as "节点 1: 机器人 Agent + 摄像头"
  participant GW as "video-agent-gateway (:8080)"
  participant SHM as "/dev/shm (tmpfs)"
  participant SGL as "SGLang TP=4 (:8001)"

  Note over Robot,SGL: 1. 文字下达长程任务并启动视频流会话
  Robot->>GW: WS task.start (文字任务 + 初始帧)
  GW->>SHM: 写入 f_000.jpg
  GW->>SGL: POST /generate (input_ids + image_data, stream=true, reasoning_effort=off)
  SGL-->>GW: 流式输出 Tool Call #1 (0.35-0.57s)
  GW-->>Robot: WS tool.call #1 (如 navigate_to / approach_object)

  Note over Robot,SGL: 2. 机器人执行物理动作 (0.5-3.0s)，后台并行“边动边预填充”
  loop 每 250-500ms 或视觉变化超阈值
    Robot->>GW: WS 二进制视频帧流 (2-5 Hz JPEG)
    GW->>GW: 帧差/位姿去重 + 缩放到 512x384 (192 tok/帧)
    GW->>SHM: 写入 f_k.jpg
    GW->>SGL: POST /generate (warm_input_ids[:-2], max_new_tokens=0)
    Note right of SGL: 仅算新增 1-2 帧 ViT + 增量 Prefill\n在帧末尾精确落盘 KV + GDN Checkpoint (~230-370ms)\n零 Decode 开销！
  end

  Note over Robot,SGL: 3. 动作结束 (或触发 Watch-While-Acting / 用户文字纠偏)
  Robot->>GW: WS tool.result (含最终帧 f_final) 或 task.steer (用户文字插话)
  GW->>SHM: 写入 f_final.jpg
  GW->>GW: 校验 decision_ids[:len(warm_ids)] == warm_ids (100% 严格前缀)
  GW->>SGL: POST /generate (decision_ids, stream=true)
  Note right of SGL: MambaRadixCache 命中 87%-97% (严格 64-tok 页对齐)\nTTFT ~250-380ms -> 输出 Tool Call #2 (Total ~330-570ms)
  SGL-->>GW: 流式输出 Tool Call #2
  GW-->>Robot: WS tool.call #2

  Note over Robot,SGL: 4. 急停或用户中途文字打断
  Robot->>GW: WS session.abort / task.steer (新指令)
  GW->>SGL: POST /abort_request (rid)
  SGL-->>GW: 20 ms 内中止当前推理释放算力
```

### 3.2 两档动态视觉分辨率策略（Foveated Vision）

`Qwen4-35B-A3B` 的 27 层 ViT 采用 `16×16` patch + `2×2` 空间合并，**每 `32×32` 像素 = 1 个视觉 Token**。网关依据任务阶段动态控制送入 SGLang 的图像尺寸，兼顾视觉辨识度与上下文预算：

| 档位 | 分辨率 | 单帧视觉 Token | 2 帧 Micro-Batch 增量 | 实测稳态单步总耗时（Mode B1） | 适用阶段 |
|---|---|---:|---:|---:|---|
| **极速巡航档** | `384 × 288` | **108 tok** | ~216 tok | **P50 356 ms / P95 407 ms** | 走廊移动、粗导航、Watch-While-Acting 过程监控 |
| **默认通用档（推荐）** | `512 × 384` | **192 tok** | ~384 tok | **P50 417 ms / P95 569 ms** | 常规桌面物体定位、避障、抓取前对齐、放置确认 |
| **按需高清特写档** | `640 × 480`（或 ROI 裁剪） | **300 tok** | 单帧按需触发 | 仅单步触发 | 模型显式调用 `inspect_roi` 读小字/精细抓取点时按需下发 |

> **帧差与静止去重规则**：当机器人静止且相邻帧像素差异（缩放后灰度 MSE / SSIM）低于阈值、且机器人里程计位姿变化 `< 3 cm` / `< 2°` 时，网关直接丢弃冗余帧，不向 SGLang 推送空转 Micro-Batch，既省显存又不污染长程上下文。

### 3.3 `MambaRadixCache` 精确对齐协议（零失效率的核心约束）

`Qwen4-35B-A3B` 包含 30 层 GDN（线性递归状态）+ 10 层 QSA（稀疏注意力）。因为 GDN 递归状态 $S_t$ 原地演进、无法像纯 Transformer KV 那样任意向后截断回滚，`MambaRadixCache` 仅在请求结束节点（按 `page_size=64` 对齐）落盘有效的 GDN 状态 Checkpoint。

网关必须严格遵守以下 **4 条前缀纪律**：

1. **禁止用 `/v1/chat/completions` 做半截预热**：
   - `/v1/chat/completions` 会自动在末尾追加 `<|im_start|>assistant\n`，使 GDN Checkpoint 落在 `assistant` 标记之后；随后追加 `tool_result` 或尾帧时会触发树中间切分（`_split_node`），切出节点 `mamba_value=None`，导致刚刚预热的新帧缓存直接 0 命中。
2. **网关内置纯 Rust `Qwen4ChatEncoder` 精确构造 `input_ids`（零 Python 依赖）**：
   - 模型目录自带原始 BPE 词表 `tiktoken.model`（248,044 base ranks）与 `tokenizer_config.json`（276 special/reserved slots，见 `tokenization_qwen4.py`），以及分段编码协议参考实现 `encoding_qwen4.py`；
   - Rust 网关通过 `qwen4_codec.rs`（基于 `tiktoken-rs`）在本地纯 Rust 实现完全等价的 `EncodeSegment { text, allow_special }` 编码器（仅协议分隔符启用 `allow_special=true`，业务数据强制 `allow_special=false` 防提示注入），加载开销仅 ~15 MB RAM、单次编码 `< 0.2 ms`，并通过 **Golden Parity 自动化测试**确保与官方 `encoding_qwen4.py` 输出的 `input_ids` **逐 token 100% 比特级一致**；
   - **不可变前缀锁定**：`tools` 数组按函数名严格字典序排序、System Prompt 零动态变量（禁止在 System Prompt 放当前时间）；
   - **Stage A（异步预热）**：对 `messages + [user(warm_frames)]` 调用 `qwen4_codec.encode(..., add_generation_prompt=false, reasoning_effort=Off)`，**剥离末尾 2 个封口 token（`<|im_end|>` `248046`、`'\n'` `198`）** 得到 `warm_input_ids`，发送 `POST /generate`（`"max_new_tokens": 0`）；
   - **Stage B（工具决策）**：在同一条 `user` 消息中严格往后追加尾帧与遥测 JSON，调用 `qwen4_codec.encode(..., add_generation_prompt=true, reasoning_effort=Off)` 得到 `decision_input_ids`。网关强断言 `decision_input_ids.starts_with(&warm_input_ids)`，确保 100% 字节级前缀延续。
3. **三层多模态缓存与 `/dev/shm` 零拷贝路径**：
   - 启动 SGLang 时固定 `SGLANG_MM_PRECOMPUTE_HASH=true` 与 `SGLANG_MM_AVOID_RETOKENIZE=true`；
   - 网关收到的 JPEG 原始字节直接写入 `/dev/shm/embodied_dive/<session_id>/f_XXXX.jpg`，传本地路径给 SGLang `image_data`，避免 24+ 帧历史图每轮重复 Base64 编码与 HTTP 拷贝，稳定命中 Layer-1 Preprocess Cache（按内容 SHA256）与 Layer-2 `MambaRadixCache`（按视觉 token 前缀树）。
4. **Append-Only + Epoch 检查点滚动压缩（解决超长程任务上限）**：
   - 任务执行期间**严禁使用每步丢弃最早 1 帧的滑动窗口**（每次删旧帧都会击穿整棵前缀树）；
   - 当会话累计上下文达到水位线（默认 **`20,000 tokens`** 或 **累计 25 步 / 50 帧**，可根据实测在 `16k–28k` 间调优）且处于安全动作间隙时，触发一次 **Epoch Rollover**：
     - 请求模型用 150–250 字总结已完成子目标、已确认物体坐标、当前手持状态与未完成子目标；
     - 立即清理旧 Epoch 的 `/dev/shm` 帧文件，以 `[Immutable System + Tools] + [原始任务目标 + Epoch 摘要 + 当前最新关键帧]` 开启新 Epoch。平摊全任务缓存命中率保持在 **> 92%**。

### 3.4 Watch-While-Acting（边动边看视觉闭环）与用户文字随时纠偏

- **常规模式（Step-Locked + Async Pre-Warm）**：动作执行期间只发 `max_new_tokens=0` 预热视频帧；动作一结束立即触发决策，0.35–0.57s 下发下一步工具。
- **长动作监控模式（Watch-While-Acting，按动作类型开关）**：对耗时 `> 1.5s` 的连续移动/导航动作，每 `0.8–1.0s` 在最新预热帧后发起一次极短巡检（`max_new_tokens=64`），模型仅输出 `continue`（或直接吐出 `stop_motion` / `avoid_obstacle` 纠偏工具），在不引入语音的前提下实现视觉级实时抢占。
- **用户文字随时插话（Mid-Task Steer）**：用户随时在控制台发来新文字指令（如“别拿蓝色杯子了，改拿旁边红色那个”），网关立即：① 若有在途推理，20 ms 内发 `POST /abort_request` 掐断；② 将新文字作为最高优先级用户纠偏片段追加至当前轨迹并立刻触发重决策。

---

## 4. 推理服务部署基线与调用规范

### 4.1 4× RTX 4090（`TP=4`）生产启动基线

已固化于 [scripts/start_qwen4_4090.sh](../../scripts/start_qwen4_4090.sh)，实机稳定运行参数如下：

```bash
export CUDA_HOME="/data/kk/EmbodiedDive/.venv/lib/python3.12/site-packages/nvidia/cu13"
export PATH="${CUDA_HOME}/bin:/data/kk/EmbodiedDive/.venv/bin:${PATH}"
export CPATH="${CUDA_HOME}/include:${CUDA_HOME}/include/cccl:${CPATH:-}"
export LIBRARY_PATH="${CUDA_HOME}/lib:/usr/local/cuda-12.4/lib64:/usr/local/cuda-12.4/lib64/stubs:/usr/lib/x86_64-linux-gnu:${LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES="0,1,2,3"
export SGLANG_MM_PRECOMPUTE_HASH=true
export SGLANG_MM_AVOID_RETOKENIZE=true

exec /data/kk/EmbodiedDive/.venv/bin/python -m sglang.launch_server \
  --model-path /data/kk/models/Qwen/Qwen4-35B-A3B-FP8 \
  --trust-remote-code \
  --tp-size 4 \
  --disable-custom-all-reduce \
  --host 127.0.0.1 \
  --port 8001 \
  --ple-offload-embedding \
  --ple-offload-backend pinned \
  --qsa-indexer-dtype bfloat16 \
  --mamba-ssm-dtype bfloat16 \
  --mem-fraction-static 0.72 \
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
```

> **相比初版实测脚本的 1 项增强**：新增 `--enable-cache-report`，确保走 `/v1/chat/completions` 兼容接口时也在 `usage.prompt_tokens_details.cached_tokens` 返回真实前缀命中数，便于全路径监控。容器化部署时，`sglang-qwen4` 在隔离 Docker 内网中监听 `0.0.0.0:8001`（**不映射宿主机端口**），由同内网的 `video-agent-gateway` 通过 `http://sglang-qwen4:8001` 访问。

### 4.2 Docker Compose 容器化部署架构与硬性约束（禁用 `systemd`）

生产与测试环境统一通过 **Docker Compose（`deploy/server-4090/docker-compose.yaml`）** 托管双容器（`sglang-qwen4` + `video-agent-gateway`），不使用宿主机 `systemd` 单元文件。针对 4× RTX 4090 `TP=4` + 20 GiB Pinned PLE + `/dev/shm` 零拷贝帧共享场景，容器编排必须满足以下 **6 条硬性配置约束**：

| 约束项 | 具体配置 | 缺失后果 |
|---|---|---|
| **1. 大共享内存与无上限 `memlock`** | `sglang-qwen4` 容器必须设置 `shm_size: "32g"` 与 `ulimits: { memlock: { soft: -1, hard: -1 } }` | Docker 默认 64 MB `/dev/shm` 与 64 KB `memlock` 会导致 4 卡 NCCL AllReduce 或 20 GiB Pinned PLE 卸载直接失败/OOM |
| **2. 跨容器共享 `/dev/shm` 零拷贝帧盘** | 将宿主机 `/dev/shm/embodied_dive` 绑定挂载至两容器同一路径：`video-agent-gateway` 为 `:rw`，`sglang-qwen4` 为 `:ro` | 保证 Rust 网关写入的 `/dev/shm/embodied_dive/<sid>/f_XXXX.jpg` 路径可被 SGLang 原地零拷贝读取，不走 Base64 网络拷贝 |
| **3. JIT 编译缓存持久化卷** | 挂载命名卷 `sglang_jit_cache:/root/.cache` 至 `sglang-qwen4` | 避免容器重建或重启时重复编译 Triton / FlashInfer / TileLang / `speculative_sampling` 内核（省去数分钟冷编译） |
| **4. 隔离内网与最小端口暴露** | 创建专用 bridge 网络 `embodied-net`；`sglang-qwen4` **不配置 `ports:`**，仅 `video-agent-gateway` 对宿主机暴露 `${BIND_IP:-0.0.0.0}:8080:8080` | 杜绝 `:8001` 无鉴权推理端口意外暴露到局域网 |
| **5. Rust 网关多阶段构建与只读 NVML 权限** | `Dockerfile.gateway` 采用 `rust` builder → `debian:bookworm-slim`（镜像 `< 50 MB`，零 Python）；挂载 `NVIDIA_VISIBLE_DEVICES=all` + `NVIDIA_DRIVER_CAPABILITIES=utility` | 仅向网关注入 `libnvidia-ml.so` 用于 `nvml-wrapper` 读取 4 卡遥测，不占用任何 GPU 计算上下文显存 |
| **6. 就绪探针、多桶预热与自愈策略** | `sglang-qwen4` 容器入口拉起服务后自动跑 `warmup_qwen4.py`（覆盖 1k/3k/6k 桶），`healthcheck` 通过后由 `depends_on: { condition: service_healthy }` 启动网关；两容器均配 `restart: unless-stopped` | 确保对外放行前已完成 JIT 预热，进程异常退出由 Docker daemon 自动拉起 |

**双容器核心编排示意（`deploy/server-4090/docker-compose.yaml`）**：

```yaml
services:
  sglang-qwen4:
    build:
      context: ../..
      dockerfile: deploy/server-4090/Dockerfile.sglang-qwen4
    container_name: embodied-sglang-qwen4
    restart: unless-stopped
    shm_size: "32g"
    ulimits:
      memlock: { soft: -1, hard: -1 }
    environment:
      - CUDA_VISIBLE_DEVICES=0,1,2,3
      - SGLANG_MM_PRECOMPUTE_HASH=true
      - SGLANG_MM_AVOID_RETOKENIZE=true
    volumes:
      - ${MODEL_DIR:-/data/kk/models/Qwen/Qwen4-35B-A3B-FP8}:/models/Qwen4-35B-A3B-FP8:ro
      - /dev/shm/embodied_dive:/dev/shm/embodied_dive:ro
      - sglang_jit_cache:/root/.cache
      - ${LOG_DIR:-/var/log/embodied_dive}/sglang:/var/log/sglang
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              device_ids: ["0", "1", "2", "3"]
              capabilities: [gpu]
    healthcheck:
      test: ["CMD", "curl", "-sf", "http://127.0.0.1:8001/health"]
      interval: 10s
      timeout: 5s
      retries: 30
      start_period: 120s
    networks: [embodied-net]

  video-agent-gateway:
    build:
      context: ../..
      dockerfile: deploy/server-4090/Dockerfile.gateway
    container_name: embodied-video-gateway
    restart: unless-stopped
    depends_on:
      sglang-qwen4:
        condition: service_healthy
    ports:
      - "${GATEWAY_BIND_IP:-0.0.0.0}:${GATEWAY_PORT:-8080}:8080"
    environment:
      - RUST_LOG=${RUST_LOG:-info}
      - GATEWAY_CONFIG=/etc/embodied-dive/gateway.yaml
      - GATEWAY_BEARER_TOKEN=${GATEWAY_BEARER_TOKEN}
      - NVIDIA_VISIBLE_DEVICES=all
      - NVIDIA_DRIVER_CAPABILITIES=utility
    volumes:
      - ${MODEL_DIR:-/data/kk/models/Qwen/Qwen4-35B-A3B-FP8}/tiktoken.model:/models/tiktoken.model:ro
      - ${MODEL_DIR:-/data/kk/models/Qwen/Qwen4-35B-A3B-FP8}/tokenizer_config.json:/models/tokenizer_config.json:ro
      - /dev/shm/embodied_dive:/dev/shm/embodied_dive:rw
      - ./config/gateway.yaml:/etc/embodied-dive/gateway.yaml:ro
      - ${LOG_DIR:-/var/log/embodied_dive}/gateway:/var/log/embodied-dive
    networks: [embodied-net]

volumes:
  sglang_jit_cache:

networks:
  embodied-net:
    driver: bridge
```

### 4.3 动态思考档位与三语法工具解析规范

| 档位 | `reasoning_effort` | 采样参数 | `max_new_tokens` | 触发条件 | 目标延迟 |
|---|---|---|---|---|---|
| **常规高频步（默认）** | `"off"` | `temp=0.2`, `top_p=0.80`, `top_k=20`, `presence_penalty=1.2` | `256` | 所有常规导航、检测、对齐、抓放、确认迭代步 | **0.35 – 0.60 s** |
| **轻量重规划步** | `"low"` | `temp=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.0` | `768` | 首步复杂多目标拆解、连续 2 次工具失败、避障死锁重试 | **1.0 – 1.8 s** |
| **深度异常诊断步** | `"high"` | `temp=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.0` | `2048` | 仅异常排查或人工触发诊断 | 按需异步 |

- **三语法统一安全工具解析器（实测重要发现，纯 Rust 实现）**：
  - 本次实测中，通过原生 `POST /generate` 调用 `Qwen4-35B-A3B` 时，模型在不同输入长度下既可能输出标准 XML/JSON 风格（`<function=name><parameter=k>v</parameter></function>` / `<tool_call>{...}</tool_call>`），也可能输出更紧凑的 Pythonic 调用风格（如 `detect_objects(labels=['blue cup'])`，输出仅 8–24 tokens，速度更快）。
  - 因此 Rust 网关的 `tool_parser.rs` **必须内置零外部依赖的三语法统一解析器**：按顺序解析 ① `<tool_call>{JSON}</tool_call>`（`serde_json`）、② `<function=name><parameter=k>v</parameter></function>`（手写无回溯状态机）、③ Pythonic `tool_name(k=v, ...)`（纯 Rust 递归下降字面量解析器，仅支持字符串/数值/布尔/数组/字典字面量，严禁任何代码执行），并对照已注册的 `ToolSchema` 校验函数名与必填参数；解析失败或遇截断时带明确提示自动重试 1 次。

---

## 5. 核心自研服务设计：`video-agent-gateway`（`:8080`，纯 Rust）

### 5.1 技术栈选型与 Crate 清单（100% 纯 Rust，零 Python 运行时依赖）

`video-agent-gateway` 强制使用 **Rust** 开发（编译为单个原生二进制，不嵌入也不依赖 Python 解释器），仅把 Python 留在 `SGLang` 推理引擎与离线压测/Golden 生成脚本中。核心收益：
1. **极致确定性与低开销**：单二进制常驻内存 **`< 60 MB`**（含 ~15 MB Qwen4 BPE 词表），无 GIL 锁竞争、无 GC 停顿，WS 转发与协议解析增量延迟 **`< 0.5 ms`**；
2. **与节点 1 机器人端同构**：节点 1 `embodied_edge/crates/agent` 同为 Rust，双方可直接共享 32 字节二进制视频帧头定义与 WS JSON 事件契约结构体，零跨语言序列化误差；
3. **RAII 级连接生命周期安全**：借助 Rust `Drop` 与 `tokio_util::sync::CancellationToken`，WS/SSE 异常断连时必然触发 20 ms 级 `POST /abort_request` 清理，杜绝 4090 孤儿推理槽位泄漏。

**推荐核心 Cargo Crates**：

| 能力域 | 推荐 Crate | 选型依据 |
|---|---|---|
| 异步运行时 & Web/WS | `tokio`, `axum` (`ws`), `tower-http`, `tokio-util` | 成熟高性能异步栈，支持 `TCP_NODELAY`、背压与结构化取消 |
| 上游 HTTP/SSE 客户端 | `reqwest` (`rustls-tls`, `stream`), `eventsource-stream` | 长连接复用、零拷贝 SSE/NDJSON 流式解析与超时取消 |
| Qwen4 原生分词与模板 | `tiktoken-rs`（或 `tokenizers`）+ 自研 `qwen4_codec.rs` | 直接加载模型目录 `tiktoken.model` + `tokenizer_config.json`（与 `tokenization_qwen4.py` 同源），零 Python 依赖 |
| SIMD 图像解码/缩放/帧差 | `zune-jpeg`（纯 Rust SIMD 解码）+ `fast_image_resize`（AVX2/NEON）+ `image`（JPEG 编码；可选 `turbojpeg`） | 在 `tokio::task::spawn_blocking` 线程池中完成解码 + 灰度 MSE 帧差 + 缩放，单帧 `512×384` 处理 **`< 2–4 ms`**，不阻塞网络事件循环 |
| 安全鉴权与配置 | `subtle`（常量时间比对）, `ipnet`（CIDR）, `serde`, `serde_yaml`, `serde_json` | 防时序侧信道；启动期强校 `0o600` 密钥文件权限 |
| 无锁遥测与 NVML | `nvml-wrapper`, `arc-swap`, `nix`（`statvfs` `/dev/shm`） | 直接调用 libnvidia-ml C ABI（不 fork `nvidia-smi`），`/healthz` 读 `ArcSwap` 内存快照 `< 0.2 ms` |
| 日志与脱敏审计 | `tracing`, `tracing-subscriber`, `tracing-appender` | 有界 `tokio::sync::mpsc` 通道异步写盘 + 按日轮转，绝不阻塞推理热路径 |

### 5.2 纯 Rust 落地必须打通的 3 项关键工程设计

1. **`qwen4_codec.rs` 与官方 `encoding_qwen4.py` 的 Golden Parity 比特级对齐**：
   - `encoding_qwen4.py` 本身是一个极其干净的分段协议（`EncodeSegment { text, allow_special }`），仅 ~700 行无外部依赖逻辑；
   - Rust 版 `qwen4_codec.rs` 直接加载 `/data/kk/models/Qwen/Qwen4-35B-A3B-FP8/tiktoken.model`（248,044 个 BPE rank）与 `tokenizer_config.json` 的 276 个 special token 映射，逐段按 `allow_special` 编码；
   - 在仓库 `tests/golden/` 固化一组覆盖「System + 20 排序 Tools + 多图 user + assistant tool_call + tool_response + `reasoning_effort` (`off`/`low`/`high`) + 特殊字符注入」的 Golden Fixture（由官方 `encoding_qwen4.py` 一次性生成），`cargo test` 强制逐 token ID 比对 **`rust_ids == python_ids`**，任何一字节偏差直接阻断合入。
2. **固定 32 字节二进制视频帧头（与节点 1 零拷贝对齐）**：
   - 帧头严格采用小端序固定 32 字节布局（`magic: [u8; 4]` = `b"EDVF"`、`version: u8`、`profile: u8`、`cam_id: u16`、`ts_ms: u64`、`pose_x: f32`、`pose_y: f32`、`pose_yaw: f32`、`flags: u32`），后紧跟原始 JPEG 字节流；网关零拷贝切片解析帧头后，仅在需要缩放或帧差计算时进入 `spawn_blocking` 池。
3. **基于 `RAII Drop` + `CancellationToken` 的断连自动抢占**：
   - 每个发往 SGLang `:8001` 的在途请求都被包装为 `InFlightGuard { rid, sglang_client, completed: bool }`；
   - 若正常完成则置 `completed = true`；若因客户端断网、`task.steer` 插话或 `session.abort` 导致 Future 被取消/Drop，`Drop` 自动向后台 abort executor 投递一次 `POST http://127.0.0.1:8001/abort_request`（带 500 ms 超时与 1 次重试），确保 20 ms 内释放 4090 计算槽位。

### 5.3 核心模块拆解（`services/video-agent-gateway/src/`）

| # | 模块文件 | 核心职责与关键设计 |
|---|---|---|
| 1 | `main.rs` | 初始化 `tracing`、加载配置与 `Qwen4Codec`、装配 `AppState`、启动后台采集器与清理任务、监听 `:8080` 并处理 `SIGINT/SIGTERM` 优雅退出 |
| 2 | `config.rs` | `serde_yaml` 解析 `gateway.yaml`；校验 Token 环境变量或 `0o600` 权限文件（宽权限直接报错退出）；校验上游 URL 仅允许 `127.0.0.1` 或受控 Docker 内网服务名（如 `http://sglang-qwen4:8001`） |
| 3 | `auth.rs` | `axum` Middleware：基于 `subtle::ConstantTimeEq` 校验 Bearer Token（支持 HTTP 与 WS 握手）+ 基于 `ipnet::IpNet` 校验局域网 CIDR 白名单 |
| 4 | `protocol.rs` | 32 字节二进制视频帧头零拷贝解码器 + WS 上下行 JSON 枚举（`ClientEvent` / `ServerEvent`）+ 统一 HTTP 错误码（`ApiError`） |
| 5 | `qwen4_codec.rs` | 纯 Rust `tiktoken-rs` BPE 加载器 + `Qwen4ChatEncoder`（`EncodeSegment` IR、`warm_input_ids` 剥离末尾 2 token、`starts_with` 前缀强断言） |
| 6 | `tool_parser.rs` | 纯 Rust 三语法安全工具解析器（`<tool_call>` JSON + `<function=...>` 状态机 + 递归下降 Pythonic 字面量解析）+ `ToolSchema` 必填参数校验 |
| 7 | `video_ingest.rs` | `spawn_blocking` SIMD 解码/缩放（`384×288` / `512×384` / ROI）+ 写入 `/dev/shm/embodied_dive/<session_id>/` + `AtomicU64` 配额守卫与 TTL 清理协程 |
| 8 | `microbatch.rs` | 灰度 MSE 帧差 + 位姿位移去重过滤器；三条件微批封包触发器（满 `N` 帧 / 满时间窗 `350 ms` / 收到 `tool.result` 或 `task.steer` 强事件） |
| 9 | `session_state.rs` | Append-Only 轨迹状态机（`messages`、帧路径、当前 `warm_input_ids`、`epoch_id`）、单机器人会话互斥/抢占锁（`evict_previous`）、水位线 **Epoch Rollover** 压缩 |
| 10 | `prefill_scheduler.rs` | Per-Session 串行化任务队列：动作期异步派发 `POST /generate (max_new_tokens=0)` 预热；若预热在途时到达决策/纠偏请求，按已耗时决定等待落盘（`<250 ms`）或立即 `/abort_request` 抢占 |
| 11 | `sglang_client.rs` | 封装 `:8001` 的 `/generate`（预热 & 流式决策）、`/v1/chat/completions`（兼容代理）、`/abort_request` 与 `InFlightGuard` RAII 断连自动中止 |
| 12 | `health_collector.rs` | 后台 2s `tokio::time::interval` 采样 `nvml-wrapper`（4 卡显存/利用率/温度/功耗）、`/proc/meminfo`、`/dev/shm` `statvfs` 与 `:8001/health`，写入 `ArcSwap<HealthSnapshot>` 供 `/healthz` 无锁读取 |
| 13 | `audit.rs` | 有界 `mpsc` 通道异步写盘、按日轮转输出 `video_sessions.jsonl` / `tool_iterations.jsonl` / `gateway_access.jsonl`，结构化字段强制脱敏（零 Token / 零图像载荷） |

### 5.4 对外接口契约总览

#### 1. 核心流式视频 Agent 会话：`WS /v1/video-agent/session`
采用 **同一 WebSocket 连接上的二进制帧（视频）+ 文本 JSON 帧（控制与工具）多路复用**：

| 方向 | 帧类型 / 事件名 | 载荷与语义 |
|---|---|---|
| **上行（机器人 → 服务端）** | **Binary Frame**（视频帧） | 固定 32 字节小端帧头（`magic="EDVF"`, `version: u8`, `profile: u8` (`0=384x288`, `1=512x384`, `2=roi_hd`), `cam_id: u16`, `ts_ms: u64`, `pose_x/y/yaw: 3×f32`, `flags: u32`）+ 原始 JPEG bytes |
| | JSON `task.start` | `{"type":"task.start","session_id":"...","goal":"文字任务","tools":[...],"watch_while_acting":false}`（`tools` 若省略则使用服务端注册的标准 20 工具集） |
| | JSON `tool.result` | `{"type":"tool.result","call_id":"...","ok":true,"result":{...},"telemetry":{...},"request_decision":true}`（触发新一轮亚秒工具决策） |
| | JSON `task.steer` | `{"type":"task.steer","text":"中途文字纠正/补充指令","preempt":true}`（若 `preempt=true` 立即 `/abort_request` 在途推理并重决策） |
| | JSON `session.abort` | `{"type":"session.abort","reason":"l0_estop"}`（立即中止在途推理并暂停巡检） |
| **下行（服务端 → 机器人）** | JSON `session.ready` | 会话就绪确认与生效分辨率/Epoch 水位参数 |
| | JSON `tool.call` | `{"type":"tool.call","call_id":"...","step":4,"name":"pick_object","arguments":{...},"reasoning_effort":"off","metrics":{"warm_ms":275.8,"ttft_ms":273.9,"total_ms":416.6,"cache_hit_pct":92.7}}` |
| | JSON `watch.alert` | Watch-While-Acting 模式下发出的纠偏工具调用或异常预警 |
| | JSON `task.completed` | 模型调用 `finish_task` 后的标准化任务完结事件 |
| | JSON `epoch.rolled` | 触发 Epoch Rollover 摘要压缩的通知事件（含压缩后摘要与清理帧数） |
| | JSON `error` | 机器可读错误码（`UPSTREAM_UNAVAILABLE`、`TOOL_PARSE_FAILED`、`SESSION_EVICTED` 等） |

#### 2. 兼容 HTTP 接口与只读遥测
- `POST /v1/chat/completions` → 透明代理至 `:8001`（强制注入 `rid` + RAII `InFlightGuard` 保障客户端 SSE 断连自动补发 `:8001/abort_request`）
- `POST /v1/llm/abort` → 校验鉴权后转发 `:8001/abort_request`
- `GET /healthz` → 无锁返回 `embodied.server4090.health/v1`（含 `backend_llm`、`gateway_sessions`、4 卡 `gpus`、`host_ram`、`shm_tmpfs` 与告警位），供节点 1 `console-web` 状态栏消费。

---

## 6. 实机验证证据汇总（4× RTX 4090 实测）

已在目标 4× RTX 4090 实机完成 `SGLang 1.0.1` + `Qwen/Qwen4-35B-A3B-FP8`（`TP=4`）全链路长程压测（12 步家务抓放任务、20 工具 Schema、2 帧/步共 24 帧、上下文 2,025 → 8,403 tokens）：

| 测试模式 | `< 1s` 达标率 | 总延迟 P50 | 总延迟 P95 | 总延迟均值 | Warm TTFT P50 | `MambaRadixCache` 平均命中率 | 12 步累计 LLM 耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Mode B1（本设计核心方案）@ `512×384`** | **12/12 (100%)** | **444.7 ms** (Warm **416.6 ms**) | **553.6 ms** (Warm **568.9 ms**) | **439.1 ms** (Warm **428.7 ms**) | **329.2 ms** | **94.0%**（87.4%→96.7%） | **5.27 s** |
| **Mode B1（本设计核心方案）@ `384×288`** | **12/12 (100%)** | **356.5 ms** | **406.9 ms** (Warm **501.3 ms**) | **353.6 ms** | **315.4 ms** | **93.9%**（88.3%→95.9%） | **4.24 s** |
| **Mode A（`/v1/chat/completions` 无预热基线）@ `512×384`** | 11/12 (91.7%) | 592.8 ms | 693.9 ms（尾步 1273 ms） | 644.6 ms | 588.1 ms | — | 7.73 s |
| **Mode A（无预热基线）@ `384×288`** | **12/12 (100%)** | 525.4 ms | 609.5 ms | 531.6 ms | 523.0 ms | — | 6.38 s |
| **Mode C（`/abort_request` 抢占中止）** | HTTP 200 | — | — | **20.0 – 20.4 ms** | — | — | — |

**实测核心结论**：
1. 异步视频预填充本身仅耗 **232 – 372 ms**，完全隐藏在机器人 0.5 – 3.0s 实体动作执行期中；
2. 正式工具决策步稳定落在 **333 – 569 ms**（`512×384`）与 **278 – 501 ms**（`384×288`），**100% 满足 `< 1s` 目标**，且相比不预热基线提速 **30% – 40%**、TTFT 降低近一半；
3. 原始实测数据归档于 [steady_512x384.json](../../benchmarks/results/steady_512x384.json) 与 [steady_384x288.json](../../benchmarks/results/steady_384x288.json)。

---

## 7. 仓库目录规划与开发实施路线图

### 7.1 `EmbodiedDive` 工程目录结构（标注已落地 vs 待开发）

```text
EmbodiedDive/
├── pyproject.toml                                # [已落地] uv Python 3.12 工程（仅用于 SGLang 推理引擎与离线压测脚本）
├── README.md                                     # [待更新] 项目总览与快速启动指南
├── docs/
│   ├── README.md                                 # [已落地] 文档目录索引页
│   ├── design/
│   │   └── 2026-12-28-4090-streaming-video-agent-server-design.md  # [本文档] v1 主详细设计
│   ├── contracts/                                # [待开发] 对外协议契约（WS / HTTP / healthz）
│   │   ├── video-session-ws.v1.md
│   │   └── healthz-telemetry.v1.md
│   └── runbooks/                                 # [待开发] 4x4090 部署、JIT 预热与排障手册
│       └── server-4090-ops.md
├── contracts/                                    # [待开发] 机器可读 JSON Schema 与标准工具集
│   └── schemas/
│       ├── healthz.v1.schema.json
│       ├── video-session-events.v1.schema.json
│       └── robot-tools.v1.json
├── services/                                     # [待开发] 自研核心网关服务（纯 Rust Cargo 工程）
│   └── video-agent-gateway/
│       ├── Cargo.toml                            # Rust 依赖定义 (axum/tokio/tiktoken-rs/zune-jpeg/nvml-wrapper)
│       ├── Cargo.lock
│       ├── src/
│       │   ├── main.rs                           # 入口、依赖装配、:8080 监听与优雅退出
│       │   ├── config.rs                         # YAML + 0o600 密钥文件权限强检
│       │   ├── auth.rs                           # Bearer Token (subtle) + LAN CIDR (ipnet) 中间件
│       │   ├── protocol.rs                       # 32B 二进制视频帧头解析 + WS JSON 事件 & 错误码
│       │   ├── qwen4_codec.rs                    # 纯 Rust tiktoken-rs + EncodeSegment 精确 input_ids 编码器
│       │   ├── tool_parser.rs                    # 纯 Rust 三语法安全工具解析器 (JSON / XML / Pythonic)
│       │   ├── video_ingest.rs                   # SIMD 解码缩放 + /dev/shm 帧盘写入与配额/TTL 清理
│       │   ├── microbatch.rs                     # 灰度 MSE 帧差/位姿去重与三条件微批触发器
│       │   ├── session_state.rs                  # Append-Only 轨迹状态机、会话互斥锁与 Epoch Rollover
│       │   ├── prefill_scheduler.rs              # Per-Session 串行异步 Prefill-Warm 调度与抢占
│       │   ├── sglang_client.rs                  # :8001 /generate & /abort_request 客户端 + InFlightGuard RAII
│       │   ├── health_collector.rs               # 2s 后台 NVML / /proc/meminfo / /dev/shm 无锁采集器
│       │   └── audit.rs                          # 有界 mpsc 异步脱敏 JSONL 审计落盘
│       └── tests/                                # Rust 单元与集成测试 (`cargo test`)
│           ├── qwen4_codec_golden_test.rs        # 与官方 encoding_qwen4.py 逐 token 100% 比特对齐测试
│           ├── tool_parser_test.rs               # 三语法解析 + Schema 校验单测
│           ├── prefix_invariant_test.rs          # warm_input_ids 严格前缀不变量测试
│           └── gateway_integration_test.rs       # 鉴权 401/403、断连 RAII 自动 /abort、/shm 清理集成测试
├── profiles/                                     # [待开发] 模型运行画像与提示词配置
│   └── qwen4-video/
│       ├── system_prompt.md                      # 具身视觉决策与安全流程 System Prompt
│       ├── epoch_summary_prompt.md               # 长程任务 Epoch 摘要压缩 Prompt
│       └── sampling_profiles.yaml                # off / low / high 分档采样参数
├── deploy/                                       # [待开发] Docker 容器化部署编排与运维入口（无 systemd）
│   └── server-4090/
│       ├── README.md                             # Docker Compose 构建、启停、JIT 缓存卷与排障手册
│       ├── docker-compose.yaml                   # 双容器编排（sglang-qwen4 + 纯 Rust video-agent-gateway）
│       ├── Dockerfile.sglang-qwen4               # SGLang 1.0.1 + flash-attn 2.8.3 + nvidia-curand + cu13 镜像
│       ├── Dockerfile.gateway                    # Rust 多阶段构建（rust builder -> bookworm-slim < 50 MB）
│       ├── .env.example                          # 环境变量模板（模型目录、绑定 IP、端口、Token 占位，零密钥）
│       ├── manage.py                             # Docker Compose 统一运维 CLI (build/up/down/status/warmup/health/logs)
│       └── config/
│           └── gateway.example.yaml              # 零密钥示例配置（默认上游 http://sglang-qwen4:8001）
├── scripts/
│   ├── start_qwen4_4090.sh                       # [已落地] 4x4090 TP=4 实机验证启动脚本
│   ├── warmup_qwen4.py                           # [待开发] 启动后多长度桶 (1k/3k/6k) JIT 预热脚本
│   └── check_hardware.sh                         # [待开发] 一键核验 4x4090/FA2/CUDA13/RAM/shm/Rust 工具链
├── benchmarks/
│   ├── bench_long_horizon_video_tools.py         # [已落地] 12 步长程流式视频工具压测脚本
│   ├── bench_epoch_rollover.py                   # [待开发] 50+ 步超长任务 Epoch 压缩与长稳压测
│   └── results/
│       ├── steady_512x384.json                   # [已落地] 512x384 稳态实测数据
│       └── steady_384x288.json                   # [已落地] 384x288 稳态实测数据
├── tools/                                        # [待开发] 本地仿真联调工具
│   └── video_agent_sim_cli.py                    # 读本地真实 MP4/摄像头推流（32B 二进制帧头）+ 终端文字发任务/纠偏
└── tests/                                        # [待开发] 跨语言 Golden 生成器与离线 Mock 引擎
    ├── golden/
    │   ├── generate_qwen4_golden.py              # 调用官方 encoding_qwen4.py 产出 token_ids 基准夹具
    │   └── qwen4_chat_golden.json                # 供 Rust `qwen4_codec_golden_test.rs` 比特级校验
    └── mocks/
        └── mock_sglang_qwen4.py                  # 离线 Mock SGLang 引擎（供无 GPU 端到端测试）
```

### 7.2 分阶段实施里程碑（M0 → M4）

| 阶段 | 核心交付 | 验收门槛 |
|---|---|---|
| **M0：底座验证（已完成）** | 4×4090 `uv` 环境 + `SGLang 1.0.1` + `flash-attn 2.8.3` + `Qwen4-35B-A3B-FP8` `TP=4` 部署；12 步长程压测 | **已达标**：`512×384` P50 `416.6 ms` / P95 `568.9 ms`（12/12 `<1s`），缓存命中 94%，`/abort_request` `20 ms` |
| **M1：纯 Rust 核心网关与协议落地** | 安装 Rust 工具链（`rustup`/`cargo`）；固化 `docs/contracts/` & `contracts/schemas/`；产出 `tests/golden/qwen4_chat_golden.json`；开发纯 Rust `services/video-agent-gateway/` 全部 13 个模块 + `scripts/warmup_qwen4.py` | ① `cargo test` 含 **`qwen4_codec_golden_test` 100% 与官方 `encoding_qwen4.py` 逐 token 比特一致**；② `cargo clippy -- -D warnings` 零警告；③ 三语法工具解析器、RAII 断连自动 `/abort_request` 与 `/dev/shm` 清理集成测试 100% 通过；④ 网关常驻内存 `< 60 MB`，实机经 `warmup_qwen4.py` 后首步无 10s JIT 抖动 |
| **M2：真实视频流与超长程验证** | 开发 `tools/video_agent_sim_cli.py` 与 `bench_epoch_rollover.py`；使用真实机器人第一视角 MP4/摄像头推流测试 40–60 步连续任务与中途文字纠偏 | ① 真实画面物体定位与工具参数合理；② 触发 Epoch Rollover 后上下文恢复稳定、`/dev/shm` 零帧残留；③ 用户中途文字插话 `< 100 ms` 完成旧推理抢占并输出新工具 |
| **M3：节点 1 跨机联调（`dry_run`）** | 机器人板 `crates/agent` 对接 `:8080/v1/video-agent/session` 与 `/healthz`；开启节点 2 `vln-runner` 只读联调 | 局域网端到端文字下达长程任务 → 连续推帧 → 亚秒出工具 → 本机 L0 `<10 ms` 急停联动 20 ms 服务端中止 |
| **M4：Docker 化生产交付与长稳压测** | 落地 `deploy/server-4090/`（`docker-compose.yaml`、`Dockerfile.sglang-qwen4`、`Dockerfile.gateway`、`manage.py`）；容器内执行连续 2 小时高频推流 + 模拟 Wi-Fi 拔插断网压测 | Docker 一键 `up -d` 自动就绪且无 JIT 重编译；容器常驻无 OOM、无 `/dev/shm` 泄漏、无孤儿 `rid` 挂死、断网重连自愈 |

---

## 8. 故障隔离、降级策略与 v2 平滑演进

### 8.1 故障隔离与降级矩阵

| 故障场景 | 服务端行为 | 机器人端（节点 1）预期反应 |
|---|---|---|
| **机器人 Wi-Fi 瞬间断连** | 网关检测 WS/SSE 断开，20 ms 内向 `:8001/abort_request` 中止在途推理，并按短 TTL 保留/回收 `/dev/shm` 帧 | 机器人本机 `navi-core`/`robot-runtime` 安全停稳；重连后带 `session_id` 续接或从最新帧重启 Epoch |
| **`/dev/shm` 帧缓存逼近配额（> 8 GiB）** | 网关立即触发最老非活跃会话清理并置 `/healthz` `shm_warning=true`，绝不写爆 tmpfs 影响宿主机 | 控制台告警，活跃会话不受影响 |
| **SGLang 容器推理超时或异常重启** | 网关返回明确错误码（`503` / `UPSTREAM_UNAVAILABLE`）并更新 `/healthz`；Docker `restart: unless-stopped` 自动拉起容器、复用 `sglang_jit_cache` 卷并重跑 `warmup_qwen4.py` | 机器人暂停新动作派发，本机 L0 急停与安全盾 100% 独立有效 |
| **工具输出格式异常或被 `max_tokens` 截断** | `tool_parser.rs` 识别解析失败后由 `prefill_scheduler.rs` 自动附带格式纠偏提示 + 增大 `max_new_tokens` 重试 1 次；仍失败则上抛结构化错误给 Agent | Agent 不执行未校验参数，可切换 `low` 档重试或请求人工接管 |

### 8.2 v2 语音与下一代单模型平滑演进

本设计将「任务入口」抽象为标准文本/事件通道（`task.start` / `task.steer`），因此未来进入 v2 时无需推倒重来：
- **轻量化补语音**：只需在 `video-agent-gateway` 外围挂接独立的流式 ASR（将语音转文字喂给 `task.steer`）与轻量流式 TTS（播报关键进度/异常），核心流式视频预填充与工具迭代底座 **零改动**；
- **演进至原生单模型全双工 Agent**：若未来开源出现更细粒度切片且工具精度匹敌 `Qwen4-35B-A3B` 的原生全双工模型，仅替换 `:8001` 推理引擎与适配层即可沿用同一套机器人端工具执行协议。
