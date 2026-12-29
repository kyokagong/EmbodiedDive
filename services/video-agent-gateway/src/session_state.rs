//! Append-Only trajectory state machine, per-robot session registry (`evict_previous`),
//! strict MambaRadixCache warm prefix tracking, and Epoch Rollover compression.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use dashmap::DashMap;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::config::EpochConfig;
use crate::protocol::{ResolutionProfile, ServerEvent};
use crate::qwen4_codec::{sort_tools_deterministically, Qwen4Codec, ReasoningEffort};
use crate::tool_parser::ToolRegistry;
use crate::video_ingest::StoredFrame;

/// Handle registered in `SessionRegistry` for per-robot mutual exclusion / eviction.
pub struct ActiveSessionHandle {
    pub session_id: String,
    pub robot_id: String,
    pub cancel: CancellationToken,
    pub outbound_tx: mpsc::Sender<ServerEvent>,
}

/// Global registry tracking active sessions by `robot_id` to enforce single-session ownership.
#[derive(Default)]
pub struct SessionRegistry {
    by_robot: DashMap<String, ActiveSessionHandle>,
}

impl SessionRegistry {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn active_count(&self) -> usize {
        self.by_robot.len()
    }

    /// Register a new session for `robot_id`. If `evict_previous` is true and an existing
    /// session is active for that robot, notify it with `SESSION_EVICTED` and cancel it.
    pub fn register(
        &self,
        robot_id: &str,
        session_id: &str,
        evict_previous: bool,
        cancel: CancellationToken,
        outbound_tx: mpsc::Sender<ServerEvent>,
    ) -> Result<Option<String>, String> {
        if let Some(existing) = self.by_robot.get(robot_id) {
            if !evict_previous {
                return Err(format!(
                    "robot '{}' already has active session '{}'",
                    robot_id, existing.session_id
                ));
            }
        }
        let handle = ActiveSessionHandle {
            session_id: session_id.to_string(),
            robot_id: robot_id.to_string(),
            cancel,
            outbound_tx,
        };
        let evicted = self.by_robot.insert(robot_id.to_string(), handle);
        if let Some(prev) = evicted {
            let _ = prev.outbound_tx.try_send(ServerEvent::Error {
                code: "SESSION_EVICTED".to_string(),
                message: format!(
                    "session '{}' evicted by new session '{}'",
                    prev.session_id, session_id
                ),
                recoverable: false,
            });
            prev.cancel.cancel();
            return Ok(Some(prev.session_id));
        }
        Ok(None)
    }

    /// Remove the entry only if it still corresponds to `session_id`.
    pub fn unregister(&self, robot_id: &str, session_id: &str) {
        self.by_robot
            .remove_if(robot_id, |_, v| v.session_id == session_id);
    }
}

/// Append-only conversation & visual frame trajectory for a single video agent session.
pub struct SessionState {
    pub session_id: String,
    pub robot_id: String,
    pub goal: String,
    pub system_prompt: String,
    pub tools: Vec<Value>,
    pub tool_registry: ToolRegistry,
    pub watch_while_acting: bool,
    pub resolution_profile: ResolutionProfile,
    pub default_effort: ReasoningEffort,

    pub epoch_id: u32,
    pub step: u32,
    pub steps_in_epoch: usize,
    pub frames_in_epoch: usize,
    pub frame_seq: u64,
    pub last_prompt_tokens: usize,
    pub consecutive_tool_failures: u32,
    pub paused: bool,
    pub last_warm_ms: Option<f64>,

    /// Append-only committed messages (`system`, `user`, `assistant`, `tool`).
    messages: Vec<Value>,
    /// All image file paths referenced by `messages` (strictly ordered for SGLang `image_data`).
    committed_images: Vec<PathBuf>,

    /// Open (in-progress) user turn parts accumulated during robot motion via Prefill-Warm.
    /// Decision step strictly appends tail frames + telemetry to this exact open turn!
    open_user_parts: Vec<Value>,
    open_user_images: Vec<PathBuf>,

    /// Last successfully prefill-warmed token IDs (with trailing `<|im_end|>\n` stripped).
    /// Must be a 100% prefix of the next decision `input_ids` when reasoning effort matches.
    warm_input_ids: Option<Vec<u32>>,
    warm_effort: Option<ReasoningEffort>,

    /// Latest frame persisted in the session (carried over when rolling into a new Epoch).
    latest_frame_path: Option<PathBuf>,

    /// Track all frame paths created in the current Epoch for clean `/dev/shm` disposal on Rollover.
    epoch_frame_paths: Vec<PathBuf>,
}

impl SessionState {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        session_id: String,
        robot_id: String,
        goal: String,
        system_prompt: String,
        tools: Vec<Value>,
        watch_while_acting: bool,
        resolution_profile: ResolutionProfile,
        default_effort: ReasoningEffort,
    ) -> Self {
        let sorted_tools = sort_tools_deterministically(tools);
        let tool_registry = ToolRegistry::from_tool_values(&sorted_tools);
        let messages = vec![json!({
            "role": "system",
            "content": system_prompt,
        })];

        let mut state = Self {
            session_id,
            robot_id,
            goal: goal.clone(),
            system_prompt,
            tools: sorted_tools,
            tool_registry,
            watch_while_acting,
            resolution_profile,
            default_effort,
            epoch_id: 1,
            step: 0,
            steps_in_epoch: 0,
            frames_in_epoch: 0,
            frame_seq: 0,
            last_prompt_tokens: 0,
            consecutive_tool_failures: 0,
            paused: false,
            last_warm_ms: None,
            messages,
            committed_images: Vec::new(),
            open_user_parts: Vec::new(),
            open_user_images: Vec::new(),
            warm_input_ids: None,
            warm_effort: None,
            latest_frame_path: None,
            epoch_frame_paths: Vec::new(),
        };

        // Seed the first user turn with the text task goal so incoming frames append cleanly
        state.open_user_parts.push(json!({
            "type": "text",
            "text": format!("任务：{goal}\n"),
        }));
        state
    }

    pub fn next_frame_seq(&mut self) -> u64 {
        self.frame_seq += 1;
        self.frame_seq
    }

    pub fn current_warm_prefix(&self) -> Option<&[u32]> {
        self.warm_input_ids.as_deref()
    }

    pub fn open_user_frame_count(&self) -> usize {
        self.open_user_images.len()
    }

    pub fn all_frame_paths(&self) -> &[PathBuf] {
        &self.epoch_frame_paths
    }

    /// Append a warmed micro-batch of video frames to the currently open user turn.
    pub fn append_warm_frames(&mut self, frames: &[StoredFrame]) {
        for frame in frames {
            self.open_user_parts.push(json!({ "type": "image" }));
            self.open_user_parts.push(json!({
                "type": "text",
                "text": format!(
                    "[epoch={}, step={}, ts_ms={}, cam={}, pose=({:.2},{:.2},{:.1})]\n",
                    self.epoch_id,
                    self.step + 1,
                    frame.header.ts_ms,
                    frame.header.cam_id,
                    frame.header.pose_x,
                    frame.header.pose_y,
                    frame.header.pose_yaw,
                ),
            }));
            self.open_user_images.push(frame.path.clone());
            self.epoch_frame_paths.push(frame.path.clone());
            self.latest_frame_path = Some(frame.path.clone());
            self.frames_in_epoch += 1;
        }
    }

    /// Build Stage A (`warm_input_ids` + `image_data`) for `POST /generate (max_new_tokens=0)`.
    /// Strips trailing `<|im_end|>\n` (2 tokens) so Stage B is guaranteed a strict prefix extension.
    pub fn build_warm_request(
        &self,
        codec: &Qwen4Codec,
        effort: ReasoningEffort,
    ) -> Result<(Vec<u32>, Vec<String>)> {
        let mut msgs = self.messages.clone();
        msgs.push(json!({
            "role": "user",
            "content": self.open_user_parts,
        }));
        let warm_ids = codec.render_warm_input_ids(&msgs, Some(&self.tools), effort)?;
        let image_data = self.collect_image_paths();
        Ok((warm_ids, image_data))
    }

    /// Record that Stage A Prefill-Warm succeeded for `warm_ids`.
    pub fn mark_warm_completed(&mut self, warm_ids: Vec<u32>, effort: ReasoningEffort, warm_ms: f64) {
        self.warm_input_ids = Some(warm_ids);
        self.warm_effort = Some(effort);
        self.last_warm_ms = Some(warm_ms);
    }

    /// Build Stage B (`decision_input_ids` + `image_data`) by strictly appending tail frames,
    /// optional telemetry, and optional user steering text to the SAME open user turn.
    ///
    /// Asserts `decision_input_ids.starts_with(warm_input_ids)` when `effort` matches warm effort!
    pub fn prepare_decision_request(
        &mut self,
        codec: &Qwen4Codec,
        effort: ReasoningEffort,
        tail_frames: &[StoredFrame],
        telemetry: Option<&Value>,
        steer_text: Option<&str>,
    ) -> Result<(Vec<u32>, Vec<String>)> {
        if !tail_frames.is_empty() {
            self.append_warm_frames(tail_frames);
        }
        if let Some(tel) = telemetry {
            if !tel.is_null() {
                self.open_user_parts.push(json!({
                    "type": "text",
                    "text": format!("当前遥测：{}\n", serde_json::to_string(tel).unwrap_or_default()),
                }));
            }
        }
        if let Some(steer) = steer_text {
            self.open_user_parts.push(json!({
                "type": "text",
                "text": format!("【用户即时文字纠偏（最高优先级）】：{steer}\n请立即按最新指令调整动作并输出下一步工具调用。"),
            }));
        }
        if self.open_user_parts.is_empty() {
            self.open_user_parts.push(json!({
                "type": "text",
                "text": "请根据当前状态输出下一步工具调用。",
            }));
        }

        let mut msgs = self.messages.clone();
        msgs.push(json!({
            "role": "user",
            "content": self.open_user_parts,
        }));

        let expected_prefix = if self.warm_effort == Some(effort) {
            self.warm_input_ids.as_deref()
        } else {
            None
        };
        let decision_ids =
            codec.render_decision_input_ids(&msgs, Some(&self.tools), effort, expected_prefix)?;
        let image_data = self.collect_image_paths();
        Ok((decision_ids, image_data))
    }

    /// Build a lightweight Watch-While-Acting inspection request extending the current warmed prefix
    /// WITHOUT mutating the committed history unless an alert is triggered.
    pub fn build_watch_request(
        &self,
        codec: &Qwen4Codec,
        effort: ReasoningEffort,
    ) -> Result<(Vec<u32>, Vec<String>)> {
        let mut parts = self.open_user_parts.clone();
        parts.push(json!({
            "type": "text",
            "text": "【过程巡检】：机器人正在执行长动作。若画面安全正常仅回复 continue；若发现碰撞风险、动态障碍或偏离目标，立即调用 stop_motion 或 avoid_obstacle。",
        }));
        let mut msgs = self.messages.clone();
        msgs.push(json!({
            "role": "user",
            "content": parts,
        }));
        let expected_prefix = if self.warm_effort == Some(effort) {
            self.warm_input_ids.as_deref()
        } else {
            None
        };
        let ids =
            codec.render_decision_input_ids(&msgs, Some(&self.tools), effort, expected_prefix)?;
        let image_data = self.collect_image_paths();
        Ok((ids, image_data))
    }

    /// Commit the open user turn + assistant tool call into the append-only trajectory.
    pub fn commit_tool_call(&mut self, call_id: &str, name: &str, arguments: &Value) {
        let user_parts = std::mem::take(&mut self.open_user_parts);
        let user_images = std::mem::take(&mut self.open_user_images);
        if !user_parts.is_empty() {
            self.messages.push(json!({
                "role": "user",
                "content": user_parts,
            }));
            self.committed_images.extend(user_images);
        }

        self.messages.push(json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": arguments,
                    }
                }
            ]
        }));
        self.step += 1;
        self.steps_in_epoch += 1;
        // A new turn starts after assistant output; invalidate previous open-turn warm prefix.
        self.warm_input_ids = None;
        self.warm_effort = None;
    }

    /// Commit a tool execution result into the append-only trajectory.
    pub fn commit_tool_result(&mut self, call_id: &str, ok: bool, result: &Value) {
        if ok {
            self.consecutive_tool_failures = 0;
        } else {
            self.consecutive_tool_failures = self.consecutive_tool_failures.saturating_add(1);
        }
        let content_str = json!({
            "ok": ok,
            "result": result,
        })
        .to_string();
        self.messages.push(json!({
            "role": "tool",
            "tool_call_id": call_id,
            "content": content_str,
        }));
        self.warm_input_ids = None;
        self.warm_effort = None;
    }

    /// Check whether any Epoch Rollover watermark has been crossed (Design Section 3.3 #4).
    pub fn needs_epoch_rollover(&self, cfg: &EpochConfig) -> bool {
        self.last_prompt_tokens >= cfg.token_watermark
            || self.steps_in_epoch >= cfg.step_watermark
            || self.frames_in_epoch >= cfg.frame_watermark
    }

    /// Build the Epoch summary prompt request extending the current committed trajectory.
    pub fn build_epoch_summary_request(
        &self,
        codec: &Qwen4Codec,
        summary_prompt: &str,
    ) -> Result<(Vec<u32>, Vec<String>)> {
        let mut msgs = self.messages.clone();
        msgs.push(json!({
            "role": "user",
            "content": summary_prompt,
        }));
        let ids = codec.render_decision_input_ids(&msgs, Some(&self.tools), ReasoningEffort::Off, None)?;
        let images: Vec<String> = self
            .committed_images
            .iter()
            .map(|p| p.to_string_lossy().to_string())
            .collect();
        Ok((ids, images))
    }

    /// Perform Epoch Rollover:
    /// - Keep immutable `[System + Tools]` prefix intact;
    /// - Start a fresh Epoch seeded with `[Original Goal + Epoch Summary + Latest Keyframe]`;
    /// - Return old `/dev/shm` frame paths (excluding the retained latest keyframe) for immediate deletion.
    pub fn apply_epoch_rollover(&mut self, summary: &str) -> (u32, u32, Vec<PathBuf>) {
        let old_epoch = self.epoch_id;
        self.epoch_id += 1;
        let new_epoch = self.epoch_id;

        let retained = self.latest_frame_path.clone();
        let old_paths: Vec<PathBuf> = self
            .epoch_frame_paths
            .drain(..)
            .filter(|p| retained.as_ref() != Some(p))
            .collect();

        self.messages = vec![json!({
            "role": "system",
            "content": self.system_prompt,
        })];
        self.committed_images.clear();
        self.open_user_parts.clear();
        self.open_user_images.clear();
        self.warm_input_ids = None;
        self.warm_effort = None;
        self.steps_in_epoch = 0;
        self.frames_in_epoch = 0;
        self.last_prompt_tokens = 0;

        self.open_user_parts.push(json!({
            "type": "text",
            "text": format!(
                "任务：{}\n【Epoch {} 进度摘要】：{}\n",
                self.goal, old_epoch, summary.trim()
            ),
        }));

        if let Some(latest) = retained {
            self.open_user_parts.push(json!({ "type": "image" }));
            self.open_user_parts.push(json!({
                "type": "text",
                "text": format!("[epoch={new_epoch}, carry_over_keyframe]\n"),
            }));
            self.open_user_images.push(latest.clone());
            self.epoch_frame_paths.push(latest);
            self.frames_in_epoch = 1;
        }

        (old_epoch, new_epoch, old_paths)
    }

    fn collect_image_paths(&self) -> Vec<String> {
        self.committed_images
            .iter()
            .chain(self.open_user_images.iter())
            .map(|p| p.to_string_lossy().to_string())
            .collect()
    }
}
