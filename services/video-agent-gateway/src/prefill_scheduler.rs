//! Per-Session serialized Prefill-Warm & Tool-Decision scheduler.
//!
//! Coordinates:
//! - Background `POST /generate (max_new_tokens=0)` micro-batch prefill warming during robot motion
//! - Smart in-flight warm handling on decision arrival (<250ms wait vs immediate `/abort_request`)
//! - Immediate 20ms preemption on `task.steer(preempt=true)` and `session.abort`
//! - 3-syntax tool parsing with 1 automatic format-correction retry on parse/truncation failure
//! - Watch-While-Acting periodic visual safety checks (`max_new_tokens=64`)
//! - Append-only Epoch Rollover at safe action gaps with immediate `/dev/shm` cleanup

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::audit::{AuditEvent, AuditLogger};
use crate::config::{
    EpochConfig, MicroBatchConfig, SamplingProfile, SamplingProfilesFile, SchedulerConfig,
};
use crate::microbatch::{FilterDecision, MicroBatchAssembler};
use crate::protocol::{ClientEvent, DecisionMetrics, ResolutionProfile, ServerEvent, VideoFrameHeader};
use crate::qwen4_codec::{Qwen4Codec, ReasoningEffort};
use crate::session_state::{SessionRegistry, SessionState};
use crate::sglang_client::{SglangClient, WarmResult};
use crate::tool_parser::{parse_and_validate_tool_call, strip_think_block};
use crate::video_ingest::{StoredFrame, VideoIngestManager};

#[derive(Default)]
pub struct SchedulerMetrics {
    pub total_warm_calls: AtomicU64,
    pub total_decision_calls: AtomicU64,
}

impl SchedulerMetrics {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }
}

#[derive(Clone)]
pub struct SessionResources {
    pub codec: Arc<Qwen4Codec>,
    pub sglang: SglangClient,
    pub video_ingest: Arc<VideoIngestManager>,
    pub registry: Arc<SessionRegistry>,
    pub audit: AuditLogger,
    pub metrics: Arc<SchedulerMetrics>,
    pub default_system_prompt: Arc<String>,
    pub epoch_summary_prompt: Arc<String>,
    pub default_tools: Arc<Vec<Value>>,
    pub sampling_profiles: Arc<SamplingProfilesFile>,
    pub microbatch_cfg: MicroBatchConfig,
    pub epoch_cfg: EpochConfig,
    pub scheduler_cfg: SchedulerConfig,
}

pub enum SessionInput {
    BinaryFrame {
        header: VideoFrameHeader,
        jpeg_bytes: Vec<u8>,
    },
    Control(ClientEvent),
}

struct InFlightWarm {
    rid: String,
    started_at: Instant,
    warm_ids: Vec<u32>,
    effort: ReasoningEffort,
    handle: JoinHandle<anyhow::Result<WarmResult>>,
}

struct InFlightDecision {
    rid: String,
    handle: JoinHandle<()>,
}

/// Spawn the per-session serialized actor loop. Returns the input sender to feed WS events.
pub fn spawn_session_actor(
    res: SessionResources,
    outbound_tx: mpsc::Sender<ServerEvent>,
    ws_cancel: CancellationToken,
) -> mpsc::Sender<SessionInput> {
    let (in_tx, in_rx) = mpsc::channel::<SessionInput>(128);
    tokio::spawn(async move {
        let mut actor = SessionActor::new(res, outbound_tx, ws_cancel);
        actor.run(in_rx).await;
    });
    in_tx
}

struct SessionActor {
    res: SessionResources,
    outbound_tx: mpsc::Sender<ServerEvent>,
    ws_cancel: CancellationToken,
    state: Option<SessionState>,
    assembler: MicroBatchAssembler,
    in_flight_warm: Option<InFlightWarm>,
    in_flight_decision: Option<InFlightDecision>,
    last_watch_check: Instant,
    has_unwatched_frames: bool,
}

impl SessionActor {
    fn new(
        res: SessionResources,
        outbound_tx: mpsc::Sender<ServerEvent>,
        ws_cancel: CancellationToken,
    ) -> Self {
        let assembler = MicroBatchAssembler::new(res.microbatch_cfg.clone());
        Self {
            res,
            outbound_tx,
            ws_cancel,
            state: None,
            assembler,
            in_flight_warm: None,
            in_flight_decision: None,
            last_watch_check: Instant::now(),
            has_unwatched_frames: false,
        }
    }

    async fn run(&mut self, mut in_rx: mpsc::Receiver<SessionInput>) {
        let mut window_tick = tokio::time::interval(Duration::from_millis(50));
        window_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        loop {
            tokio::select! {
                _ = self.ws_cancel.cancelled() => {
                    break;
                }
                maybe_msg = in_rx.recv() => {
                    let Some(msg) = maybe_msg else {
                        break;
                    };
                    match msg {
                        SessionInput::BinaryFrame { header, jpeg_bytes } => {
                            self.handle_binary_frame(header, jpeg_bytes).await;
                        }
                        SessionInput::Control(evt) => {
                            self.handle_control_event(evt).await;
                        }
                    }
                }
                _ = window_tick.tick() => {
                    self.poll_background_timers().await;
                }
            }
        }

        // Clean shutdown: abort any in-flight requests (RAII InFlightGuard + explicit abort)
        // and mark /dev/shm directory inactive / unregister session.
        self.abort_in_flight_warm().await;
        self.abort_in_flight_decision().await;
        if let Some(ref st) = self.state {
            self.res.registry.unregister(&st.robot_id, &st.session_id);
            self.res.video_ingest.mark_session_inactive(&st.session_id);
            self.res.audit.log(AuditEvent::session(
                &st.session_id,
                "session_closed",
                json!({
                    "robot_id": st.robot_id,
                    "epoch_id": st.epoch_id,
                    "steps": st.step,
                    "dropped_static_frames": self.assembler.dropped_duplicates(),
                }),
            ));
        }
    }

    async fn handle_binary_frame(&mut self, header: VideoFrameHeader, jpeg_bytes: Vec<u8>) {
        let Some(ref mut st) = self.state else {
            let _ = self.outbound_tx.try_send(ServerEvent::Error {
                code: "SESSION_NOT_STARTED".to_string(),
                message: "send task.start before streaming video frames".to_string(),
                recoverable: true,
            });
            return;
        };

        let profile = Some(header.profile);
        let decoded = match self
            .res
            .video_ingest
            .decode_and_resize(header, jpeg_bytes, profile)
            .await
        {
            Ok(d) => d,
            Err(err) => {
                let _ = self.outbound_tx.try_send(ServerEvent::Error {
                    code: "INVALID_FRAME_HEADER".to_string(),
                    message: format!("JPEG decode/resize failed: {err}"),
                    recoverable: true,
                });
                return;
            }
        };

        if self
            .assembler
            .evaluate_frame(&decoded.header, &decoded.gray_thumb)
            == FilterDecision::DropStaticDuplicate
        {
            return;
        }

        let seq = st.next_frame_seq();
        let stored = match self
            .res
            .video_ingest
            .persist_frame(&st.session_id, st.epoch_id, seq, decoded)
            .await
        {
            Ok(f) => f,
            Err(err) => {
                let _ = self.outbound_tx.try_send(ServerEvent::Error {
                    code: "INTERNAL_ERROR".to_string(),
                    message: format!("failed to persist frame to /dev/shm: {err}"),
                    recoverable: true,
                });
                return;
            }
        };

        self.has_unwatched_frames = true;
        if let Some((batch, _reason)) = self.assembler.push_stored_frame(stored) {
            self.dispatch_prefill_warm(batch).await;
        }
    }

    async fn handle_control_event(&mut self, evt: ClientEvent) {
        match evt {
            ClientEvent::Ping { ts_ms } => {
                let _ = self.outbound_tx.send(ServerEvent::Pong { ts_ms }).await;
            }
            ClientEvent::TaskStart {
                session_id,
                robot_id,
                goal,
                tools,
                watch_while_acting,
                evict_previous,
                reasoning_effort,
                resolution_profile,
            } => {
                self.handle_task_start(
                    session_id,
                    robot_id.unwrap_or_else(|| "default-robot".to_string()),
                    goal,
                    tools,
                    watch_while_acting,
                    evict_previous,
                    reasoning_effort,
                    resolution_profile,
                )
                .await;
            }
            ClientEvent::ToolResult {
                call_id,
                ok,
                result,
                telemetry,
                request_decision,
                reasoning_effort,
            } => {
                self.handle_tool_result(
                    call_id,
                    ok,
                    result,
                    telemetry,
                    request_decision,
                    reasoning_effort,
                )
                .await;
            }
            ClientEvent::TaskSteer {
                text,
                preempt,
                reasoning_effort,
            } => {
                self.handle_task_steer(text, preempt, reasoning_effort)
                    .await;
            }
            ClientEvent::SessionAbort { reason } => {
                self.handle_session_abort(reason).await;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn handle_task_start(
        &mut self,
        session_id: String,
        robot_id: String,
        goal: String,
        tools: Option<Vec<Value>>,
        watch_while_acting: bool,
        evict_previous: bool,
        reasoning_effort: Option<String>,
        resolution_profile: Option<ResolutionProfile>,
    ) {
        if let Some(ref prev) = self.state {
            self.res
                .registry
                .unregister(&prev.robot_id, &prev.session_id);
        }

        if let Err(msg) = self.res.registry.register(
            &robot_id,
            &session_id,
            evict_previous,
            self.ws_cancel.clone(),
            self.outbound_tx.clone(),
        ) {
            let _ = self
                .outbound_tx
                .send(ServerEvent::Error {
                    code: "SESSION_EVICTED".to_string(),
                    message: msg,
                    recoverable: false,
                })
                .await;
            return;
        }

        let effort = reasoning_effort
            .as_deref()
            .and_then(|s| ReasoningEffort::parse(s).ok())
            .unwrap_or(ReasoningEffort::Off);
        let profile = resolution_profile.unwrap_or(ResolutionProfile::Default);
        let effective_tools = match tools {
            Some(t) if !t.is_empty() => t,
            _ => (*self.res.default_tools).clone(),
        };
        let tools_count = effective_tools.len();

        let _ = self.res.video_ingest.register_session(&session_id);
        let state = SessionState::new(
            session_id.clone(),
            robot_id.clone(),
            goal.clone(),
            (*self.res.default_system_prompt).clone(),
            effective_tools,
            watch_while_acting,
            profile,
            effort,
        );
        self.state = Some(state);
        self.assembler.clear_pending();
        self.last_watch_check = Instant::now();
        self.has_unwatched_frames = false;

        self.res.audit.log(AuditEvent::session(
            &session_id,
            "task_start",
            json!({
                "robot_id": robot_id,
                "goal": goal,
                "watch_while_acting": watch_while_acting,
                "resolution_profile": profile.as_str(),
                "tools_count": tools_count,
            }),
        ));

        let _ = self
            .outbound_tx
            .send(ServerEvent::SessionReady {
                session_id,
                epoch_id: 1,
                resolution_profile: profile.as_str().to_string(),
                epoch_token_watermark: self.res.epoch_cfg.token_watermark,
                epoch_step_watermark: self.res.epoch_cfg.step_watermark,
                epoch_frame_watermark: self.res.epoch_cfg.frame_watermark,
                watch_while_acting,
                tools_count,
            })
            .await;
    }

    async fn handle_tool_result(
        &mut self,
        call_id: String,
        ok: bool,
        result: Value,
        telemetry: Option<Value>,
        request_decision: bool,
        reasoning_effort: Option<String>,
    ) {
        if self.state.is_none() {
            let _ = self
                .outbound_tx
                .send(ServerEvent::Error {
                    code: "SESSION_NOT_STARTED".to_string(),
                    message: "send task.start before tool.result".to_string(),
                    recoverable: true,
                })
                .await;
            return;
        }

        // Wait or preempt any in-flight warm before mutating state / launching decision
        self.settle_in_flight_warm().await;
        self.abort_in_flight_decision().await;

        let tail_frames = self.assembler.flush_for_hard_event();

        let should_rollover = {
            let st = self.state.as_mut().unwrap();
            if !call_id.is_empty() && st.step > 0 {
                st.commit_tool_result(&call_id, ok, &result);
            }
            st.paused = false;
            st.needs_epoch_rollover(&self.res.epoch_cfg)
        };

        if should_rollover {
            self.perform_epoch_rollover().await;
        }

        if request_decision {
            let effort = self.resolve_decision_effort(reasoning_effort.as_deref());
            self.run_decision_step(effort, &tail_frames, telemetry.as_ref(), None)
                .await;
        }
    }

    async fn handle_task_steer(
        &mut self,
        text: String,
        preempt: bool,
        reasoning_effort: Option<String>,
    ) {
        if self.state.is_none() {
            let _ = self
                .outbound_tx
                .send(ServerEvent::Error {
                    code: "SESSION_NOT_STARTED".to_string(),
                    message: "send task.start before task.steer".to_string(),
                    recoverable: true,
                })
                .await;
            return;
        }

        if preempt {
            self.abort_in_flight_decision().await;
            self.abort_in_flight_warm().await;
        } else {
            self.settle_in_flight_warm().await;
        }

        let tail_frames = self.assembler.flush_for_hard_event();
        if let Some(ref mut st) = self.state {
            st.paused = false;
            self.res.audit.log(AuditEvent::session(
                &st.session_id,
                "task_steer",
                json!({ "text": text, "preempt": preempt }),
            ));
        }

        let effort = self.resolve_decision_effort(reasoning_effort.as_deref());
        self.run_decision_step(effort, &tail_frames, None, Some(&text))
            .await;
    }

    async fn handle_session_abort(&mut self, reason: Option<String>) {
        self.abort_in_flight_decision().await;
        self.abort_in_flight_warm().await;
        self.assembler.clear_pending();

        if let Some(ref mut st) = self.state {
            st.paused = true;
            self.res.audit.log(AuditEvent::session(
                &st.session_id,
                "session_abort",
                json!({ "reason": reason.clone().unwrap_or_else(|| "client_abort".into()) }),
            ));
        }

        let _ = self
            .outbound_tx
            .send(ServerEvent::Error {
                code: "ABORTED".to_string(),
                message: format!(
                    "session aborted: {}",
                    reason.unwrap_or_else(|| "client_abort".to_string())
                ),
                recoverable: true,
            })
            .await;
    }

    async fn poll_background_timers(&mut self) {
        // Reap finished background warm task so its warm_input_ids prefix is recorded promptly
        if let Some(ref warm) = self.in_flight_warm {
            if warm.handle.is_finished() {
                if let Some(done) = self.in_flight_warm.take() {
                    self.apply_warm_join(done).await;
                }
            }
        }

        // Check micro-batch Condition 2 (window_ms elapsed)
        if let Some((batch, _reason)) = self.assembler.poll_window_flush() {
            self.dispatch_prefill_warm(batch).await;
        }

        // Watch-While-Acting periodic safety inspection
        let should_watch = match self.state {
            Some(ref st) => {
                st.watch_while_acting
                    && !st.paused
                    && self.has_unwatched_frames
                    && self.in_flight_decision.is_none()
                    && self.in_flight_warm.is_none()
                    && st.open_user_frame_count() > 0
                    && self.last_watch_check.elapsed()
                        >= Duration::from_millis(self.res.scheduler_cfg.watch_interval_ms)
            }
            None => false,
        };
        if should_watch {
            self.run_watch_check().await;
        }
    }

    async fn dispatch_prefill_warm(&mut self, batch: Vec<StoredFrame>) {
        if batch.is_empty() {
            return;
        }
        // Finish any prior in-flight warm before launching a strictly extending one
        if let Some(prev) = self.in_flight_warm.take() {
            if prev.handle.is_finished() {
                self.apply_warm_join(prev).await;
            } else {
                prev.handle.abort();
                let _ = self.res.sglang.abort_request(&prev.rid).await;
            }
        }

        let Some(ref mut st) = self.state else {
            return;
        };
        if st.paused {
            return;
        }

        st.append_warm_frames(&batch);
        let effort = st.default_effort;
        let (warm_ids, image_data) = match st.build_warm_request(&self.res.codec, effort) {
            Ok(pair) => pair,
            Err(err) => {
                tracing::warn!(error = %err, "failed to encode warm_input_ids");
                return;
            }
        };

        let rid = format!("warm_{}_{}", st.session_id, Uuid::new_v4().simple());
        let sglang = self.res.sglang.clone();
        let warm_ids_clone = warm_ids.clone();
        let rid_clone = rid.clone();

        self.res
            .metrics
            .total_warm_calls
            .fetch_add(1, Ordering::Relaxed);

        let handle = tokio::spawn(async move {
            sglang
                .prefill_warm(rid_clone, warm_ids_clone, image_data)
                .await
        });

        self.in_flight_warm = Some(InFlightWarm {
            rid,
            started_at: Instant::now(),
            warm_ids,
            effort,
            handle,
        });
    }

    async fn settle_in_flight_warm(&mut self) {
        let Some(warm) = self.in_flight_warm.take() else {
            return;
        };
        let elapsed_ms = warm.started_at.elapsed().as_millis() as u64;
        if warm.handle.is_finished() {
            self.apply_warm_join(warm).await;
            return;
        }
        if elapsed_ms < self.res.scheduler_cfg.warm_wait_threshold_ms {
            let max_wait = Duration::from_millis(self.res.scheduler_cfg.warm_max_wait_ms);
            let rid = warm.rid.clone();
            let warm_ids = warm.warm_ids;
            let effort = warm.effort;
            let mut handle = warm.handle;
            match tokio::time::timeout(max_wait, &mut handle).await {
                Ok(Ok(Ok(res))) => {
                    if let Some(ref mut st) = self.state {
                        st.mark_warm_completed(warm_ids, effort, res.warm_ms);
                    }
                }
                Ok(_) => {}
                Err(_) => {
                    handle.abort();
                    let _ = self.res.sglang.abort_request(&rid).await;
                }
            }
        } else {
            warm.handle.abort();
            let _ = self.res.sglang.abort_request(&warm.rid).await;
        }
    }

    async fn apply_warm_join(&mut self, warm: InFlightWarm) {
        if let Ok(Ok(res)) = warm.handle.await {
            if let Some(ref mut st) = self.state {
                st.mark_warm_completed(warm.warm_ids, warm.effort, res.warm_ms);
            }
        }
    }

    async fn abort_in_flight_warm(&mut self) {
        if let Some(warm) = self.in_flight_warm.take() {
            warm.handle.abort();
            let _ = self.res.sglang.abort_request(&warm.rid).await;
        }
    }

    async fn abort_in_flight_decision(&mut self) {
        if let Some(dec) = self.in_flight_decision.take() {
            dec.handle.abort();
            let _ = self.res.sglang.abort_request(&dec.rid).await;
        }
    }

    fn resolve_decision_effort(&self, explicit: Option<&str>) -> ReasoningEffort {
        if let Some(s) = explicit {
            if let Ok(e) = ReasoningEffort::parse(s) {
                return e;
            }
        }
        if let Some(ref st) = self.state {
            if st.consecutive_tool_failures >= self.res.scheduler_cfg.auto_low_after_failures {
                return ReasoningEffort::Low;
            }
            return st.default_effort;
        }
        ReasoningEffort::Off
    }

    fn sampling_profile_for(&self, key: &str) -> SamplingProfile {
        self.res
            .sampling_profiles
            .profiles
            .get(key)
            .cloned()
            .unwrap_or_else(|| SamplingProfilesFile::default().profiles[key].clone())
    }

    async fn run_decision_step(
        &mut self,
        effort: ReasoningEffort,
        tail_frames: &[StoredFrame],
        telemetry: Option<&Value>,
        steer_text: Option<&str>,
    ) {
        let profile = self.sampling_profile_for(effort.as_str());
        let Some(ref mut st) = self.state else {
            return;
        };

        let (decision_ids, image_data) = match st.prepare_decision_request(
            &self.res.codec,
            effort,
            tail_frames,
            telemetry,
            steer_text,
        ) {
            Ok(pair) => pair,
            Err(err) => {
                let _ = self
                    .outbound_tx
                    .send(ServerEvent::Error {
                        code: "INTERNAL_ERROR".to_string(),
                        message: format!("failed to prepare decision_input_ids: {err}"),
                        recoverable: true,
                    })
                    .await;
                return;
            }
        };

        let rid = format!(
            "dec_{}_s{:03}_{}",
            st.session_id,
            st.step + 1,
            Uuid::new_v4().simple()
        );
        self.res
            .metrics
            .total_decision_calls
            .fetch_add(1, Ordering::Relaxed);

        let gen = match self
            .res
            .sglang
            .generate_stream(rid.clone(), decision_ids, image_data.clone(), &profile, None)
            .await
        {
            Ok(r) => r,
            Err(err) => {
                let _ = self
                    .outbound_tx
                    .send(ServerEvent::Error {
                        code: "UPSTREAM_UNAVAILABLE".to_string(),
                        message: format!("SGLang generation failed: {err}"),
                        recoverable: true,
                    })
                    .await;
                return;
            }
        };

        let mut final_gen = gen;
        let mut parsed = parse_and_validate_tool_call(&final_gen.text, &st.tool_registry);
        let mut retry_count = 0u8;

        // Automatic 1x format-correction retry with bumped max_new_tokens if parse or truncation failed
        if let Err(ref parse_err) = parsed {
            retry_count = 1;
            let correction = format!(
                "上一次输出格式无效（{}）。请严格仅输出一个符合工具 Schema 的标准 <tool_call> 调用。",
                parse_err
            );
            if let Ok((retry_ids, retry_images)) =
                st.prepare_decision_request(&self.res.codec, effort, &[], None, Some(&correction))
            {
                let retry_rid = format!("{rid}_retry1");
                let bumped = (profile.max_new_tokens * 2).min(1024);
                if let Ok(retry_gen) = self
                    .res
                    .sglang
                    .generate_stream(retry_rid, retry_ids, retry_images, &profile, Some(bumped))
                    .await
                {
                    final_gen = retry_gen;
                    parsed = parse_and_validate_tool_call(&final_gen.text, &st.tool_registry);
                }
            }
        }

        st.last_prompt_tokens = final_gen.prompt_tokens;
        let cache_hit_pct = if final_gen.prompt_tokens > 0 {
            (final_gen.cached_tokens as f64 / final_gen.prompt_tokens as f64) * 100.0
        } else {
            0.0
        };
        let metrics = DecisionMetrics {
            warm_ms: st.last_warm_ms.take(),
            ttft_ms: (final_gen.ttft_ms * 10.0).round() / 10.0,
            total_ms: (final_gen.total_ms * 10.0).round() / 10.0,
            prompt_tokens: final_gen.prompt_tokens,
            cached_tokens: final_gen.cached_tokens,
            completion_tokens: final_gen.completion_tokens,
            cache_hit_pct: (cache_hit_pct * 10.0).round() / 10.0,
        };

        match parsed {
            Ok(tool_call) => {
                let call_id = format!("call_e{}_s{:03}", st.epoch_id, st.step + 1);
                st.commit_tool_call(&call_id, &tool_call.name, &tool_call.arguments);
                let step_num = st.step;
                let session_id = st.session_id.clone();

                self.res.audit.log(AuditEvent::tool_iteration(
                    &session_id,
                    st.epoch_id,
                    step_num,
                    &json!({
                        "call_id": call_id,
                        "tool": tool_call.name,
                        "syntax": tool_call.syntax.as_str(),
                        "effort": effort.as_str(),
                        "retry_count": retry_count,
                        "metrics": metrics,
                    }),
                ));

                if tool_call.name == "finish_task" {
                    let summary = tool_call
                        .arguments
                        .get("summary")
                        .and_then(Value::as_str)
                        .unwrap_or("任务已完成")
                        .to_string();
                    let _ = self
                        .outbound_tx
                        .send(ServerEvent::TaskCompleted {
                            session_id,
                            step: step_num,
                            call_id,
                            summary,
                            metrics,
                        })
                        .await;
                } else {
                    let _ = self
                        .outbound_tx
                        .send(ServerEvent::ToolCall {
                            call_id,
                            step: step_num,
                            name: tool_call.name,
                            arguments: tool_call.arguments,
                            reasoning_effort: effort.as_str().to_string(),
                            syntax: tool_call.syntax.as_str().to_string(),
                            metrics,
                        })
                        .await;
                }
            }
            Err(err) => {
                self.res.audit.log(AuditEvent::tool_iteration(
                    &st.session_id,
                    st.epoch_id,
                    st.step + 1,
                    &json!({
                        "error": err.to_string(),
                        "retry_count": retry_count,
                        "metrics": metrics,
                    }),
                ));
                let _ = self
                    .outbound_tx
                    .send(ServerEvent::Error {
                        code: "TOOL_PARSE_FAILED".to_string(),
                        message: format!("failed to parse valid tool call after retry: {err}"),
                        recoverable: true,
                    })
                    .await;
            }
        }
    }

    async fn run_watch_check(&mut self) {
        self.last_watch_check = Instant::now();
        self.has_unwatched_frames = false;

        let Some(ref st) = self.state else {
            return;
        };
        let Ok((ids, images)) = st.build_watch_request(&self.res.codec, ReasoningEffort::Off)
        else {
            return;
        };
        let profile = self.sampling_profile_for("watch");
        let rid = format!("watch_{}_{}", st.session_id, Uuid::new_v4().simple());

        let Ok(gen) = self
            .res
            .sglang
            .generate_stream(rid, ids, images, &profile, None)
            .await
        else {
            return;
        };

        let cleaned = strip_think_block(&gen.text);
        if cleaned.eq_ignore_ascii_case("continue") || cleaned.is_empty() {
            return;
        }

        let cache_hit_pct = if gen.prompt_tokens > 0 {
            (gen.cached_tokens as f64 / gen.prompt_tokens as f64) * 100.0
        } else {
            0.0
        };
        let metrics = DecisionMetrics {
            warm_ms: st.last_warm_ms,
            ttft_ms: (gen.ttft_ms * 10.0).round() / 10.0,
            total_ms: (gen.total_ms * 10.0).round() / 10.0,
            prompt_tokens: gen.prompt_tokens,
            cached_tokens: gen.cached_tokens,
            completion_tokens: gen.completion_tokens,
            cache_hit_pct: (cache_hit_pct * 10.0).round() / 10.0,
        };

        if let Ok(tc) = parse_and_validate_tool_call(cleaned, &st.tool_registry) {
            let call_id = format!("watch_e{}_s{:03}", st.epoch_id, st.step + 1);
            let _ = self
                .outbound_tx
                .send(ServerEvent::WatchAlert {
                    step: st.step + 1,
                    action: "preempt_tool".to_string(),
                    call_id: Some(call_id),
                    name: Some(tc.name),
                    arguments: Some(tc.arguments),
                    message: "Watch-While-Acting triggered corrective tool call".to_string(),
                    metrics,
                })
                .await;
        } else {
            let _ = self
                .outbound_tx
                .send(ServerEvent::WatchAlert {
                    step: st.step + 1,
                    action: "advisory".to_string(),
                    call_id: None,
                    name: None,
                    arguments: None,
                    message: cleaned.chars().take(240).collect(),
                    metrics,
                })
                .await;
        }
    }

    async fn perform_epoch_rollover(&mut self) {
        let profile = self.sampling_profile_for("epoch_summary");
        let Some(ref mut st) = self.state else {
            return;
        };
        let summary_text = match st
            .build_epoch_summary_request(&self.res.codec, &self.res.epoch_summary_prompt)
        {
            Ok((ids, images)) => {
                let rid = format!("epoch_{}_{}", st.session_id, st.epoch_id);
                match self
                    .res
                    .sglang
                    .generate_stream(rid, ids, images, &profile, None)
                    .await
                {
                    Ok(res) => strip_think_block(&res.text).to_string(),
                    Err(err) => {
                        tracing::warn!(error = %err, "epoch summary generation failed; using fallback summary");
                        format!(
                            "已完成前 {} 步，当前目标：{}，请基于最新关键帧继续推进。",
                            st.step, st.goal
                        )
                    }
                }
            }
            Err(_) => format!("已完成前 {} 步，请基于最新关键帧继续推进。", st.step),
        };

        let (old_epoch, new_epoch, old_paths) = st.apply_epoch_rollover(&summary_text);
        let cleaned = self
            .res
            .video_ingest
            .cleanup_frames(&st.session_id, &old_paths);

        self.res.audit.log(AuditEvent::session(
            &st.session_id,
            "epoch_rolled",
            json!({
                "old_epoch_id": old_epoch,
                "new_epoch_id": new_epoch,
                "cleaned_frames": cleaned,
            }),
        ));

        let _ = self
            .outbound_tx
            .send(ServerEvent::EpochRolled {
                session_id: st.session_id.clone(),
                old_epoch_id: old_epoch,
                new_epoch_id: new_epoch,
                summary: summary_text,
                cleaned_frames: cleaned,
            })
            .await;
    }
}
