//! Grayscale MSE frame-diff & pose-displacement deduplication + 3-condition Micro-Batch assembler.
//!
//! Flush conditions (Design Section 5.3):
//! 1. Accumulated keyframe count >= `max_frames` (default 2)
//! 2. Elapsed time since first buffered frame >= `window_ms` (default 350 ms)
//! 3. Hard event arrives (`tool.result`, `task.steer`, or frame `FLAG_ACTION_END_FRAME`)

use std::time::{Duration, Instant};

use crate::config::MicroBatchConfig;
use crate::protocol::{VideoFrameHeader, FLAG_ACTION_END_FRAME, FLAG_FORCE_KEYFRAME};
use crate::video_ingest::StoredFrame;

#[derive(Debug, Clone, Copy)]
pub struct FramePose {
    pub x: f32,
    pub y: f32,
    pub yaw_deg: f32,
}

impl From<&VideoFrameHeader> for FramePose {
    fn from(h: &VideoFrameHeader) -> Self {
        Self {
            x: h.pose_x,
            y: h.pose_y,
            yaw_deg: h.pose_yaw,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterDecision {
    AcceptKeyframe,
    DropStaticDuplicate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlushReason {
    MaxFramesReached,
    WindowElapsed,
    ActionEndFrame,
    HardEvent,
}

pub struct MicroBatchAssembler {
    cfg: MicroBatchConfig,
    last_gray_thumb: Option<Vec<u8>>,
    last_pose: Option<FramePose>,
    pending_frames: Vec<StoredFrame>,
    first_pending_at: Option<Instant>,
    dropped_duplicates: u64,
}

impl MicroBatchAssembler {
    pub fn new(cfg: MicroBatchConfig) -> Self {
        Self {
            cfg,
            last_gray_thumb: None,
            last_pose: None,
            pending_frames: Vec::new(),
            first_pending_at: None,
            dropped_duplicates: 0,
        }
    }

    pub fn dropped_duplicates(&self) -> u64 {
        self.dropped_duplicates
    }

    pub fn pending_len(&self) -> usize {
        self.pending_frames.len()
    }

    pub fn clear_pending(&mut self) {
        self.pending_frames.clear();
        self.first_pending_at = None;
    }

    /// Evaluate whether a newly decoded frame should be kept or dropped as a static duplicate.
    ///
    /// Rules (Design Section 3.2):
    /// - Always accept the first frame, `FLAG_FORCE_KEYFRAME`, or `FLAG_ACTION_END_FRAME`.
    /// - Drop if grayscale MSE < threshold AND translation delta < 3 cm AND yaw delta < 2 deg.
    pub fn evaluate_frame(
        &mut self,
        header: &VideoFrameHeader,
        gray_thumb: &[u8],
    ) -> FilterDecision {
        let pose = FramePose::from(header);
        let force = (header.flags & (FLAG_FORCE_KEYFRAME | FLAG_ACTION_END_FRAME)) != 0;

        if force || self.last_gray_thumb.is_none() || self.last_pose.is_none() {
            self.last_gray_thumb = Some(gray_thumb.to_vec());
            self.last_pose = Some(pose);
            return FilterDecision::AcceptKeyframe;
        }

        let mse = grayscale_mse(self.last_gray_thumb.as_ref().unwrap(), gray_thumb);
        let prev_pose = self.last_pose.unwrap();
        let dx = pose.x - prev_pose.x;
        let dy = pose.y - prev_pose.y;
        let dist_m = (dx * dx + dy * dy).sqrt();
        let yaw_delta = angular_delta_deg(pose.yaw_deg, prev_pose.yaw_deg);

        if mse < self.cfg.grayscale_mse_threshold
            && dist_m < self.cfg.min_pose_delta_m
            && yaw_delta < self.cfg.min_yaw_delta_deg
        {
            self.dropped_duplicates += 1;
            return FilterDecision::DropStaticDuplicate;
        }

        self.last_gray_thumb = Some(gray_thumb.to_vec());
        self.last_pose = Some(pose);
        FilterDecision::AcceptKeyframe
    }

    /// Push a persisted keyframe into the pending micro-batch and return a ready batch if
    /// Condition 1 (`max_frames`) or Condition 3 (`FLAG_ACTION_END_FRAME`) triggers immediately.
    pub fn push_stored_frame(&mut self, frame: StoredFrame) -> Option<(Vec<StoredFrame>, FlushReason)> {
        let is_action_end = (frame.header.flags & FLAG_ACTION_END_FRAME) != 0;
        if self.first_pending_at.is_none() {
            self.first_pending_at = Some(Instant::now());
        }
        self.pending_frames.push(frame);

        if is_action_end {
            return Some((self.drain_pending(), FlushReason::ActionEndFrame));
        }
        if self.pending_frames.len() >= self.cfg.max_frames.max(1) {
            return Some((self.drain_pending(), FlushReason::MaxFramesReached));
        }
        None
    }

    /// Check Condition 2 (`window_ms` elapsed since first pending frame).
    pub fn poll_window_flush(&mut self) -> Option<(Vec<StoredFrame>, FlushReason)> {
        let started = self.first_pending_at?;
        if self.pending_frames.is_empty() {
            self.first_pending_at = None;
            return None;
        }
        if started.elapsed() >= Duration::from_millis(self.cfg.window_ms) {
            return Some((self.drain_pending(), FlushReason::WindowElapsed));
        }
        None
    }

    /// Condition 3: hard event (`tool.result` or `task.steer`) immediately flushes all pending frames.
    pub fn flush_for_hard_event(&mut self) -> Vec<StoredFrame> {
        self.drain_pending()
    }

    fn drain_pending(&mut self) -> Vec<StoredFrame> {
        self.first_pending_at = None;
        std::mem::take(&mut self.pending_frames)
    }
}

pub fn grayscale_mse(a: &[u8], b: &[u8]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return f32::MAX;
    }
    let mut acc: u64 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x as i32) - (y as i32);
        acc += (d * d) as u64;
    }
    (acc as f64 / a.len() as f64) as f32
}

fn angular_delta_deg(a: f32, b: f32) -> f32 {
    let mut diff = (a - b).abs() % 360.0;
    if diff > 180.0 {
        diff = 360.0 - diff;
    }
    diff
}
