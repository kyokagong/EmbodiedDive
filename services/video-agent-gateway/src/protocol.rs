use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const FRAME_HEADER_LEN: usize = 32;
pub const FRAME_MAGIC: [u8; 4] = *b"EDVF";
pub const FRAME_VERSION_V1: u8 = 1;

pub const FLAG_FORCE_KEYFRAME: u32 = 0x01;
pub const FLAG_ACTION_END_FRAME: u32 = 0x02;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResolutionProfile {
    Cruise,  // 384x288 (108 visual tokens)
    Default, // 512x384 (192 visual tokens)
    RoiHd,   // 640x480 (300 visual tokens)
}

impl ResolutionProfile {
    pub fn from_u8(val: u8) -> Option<Self> {
        match val {
            0 => Some(Self::Cruise),
            1 => Some(Self::Default),
            2 => Some(Self::RoiHd),
            _ => None,
        }
    }

    pub fn to_u8(self) -> u8 {
        match self {
            Self::Cruise => 0,
            Self::Default => 1,
            Self::RoiHd => 2,
        }
    }

    pub fn dimensions(self) -> (u32, u32) {
        match self {
            Self::Cruise => (384, 288),
            Self::Default => (512, 384),
            Self::RoiHd => (640, 480),
        }
    }

    pub fn visual_tokens(self) -> usize {
        let (w, h) = self.dimensions();
        ((w / 32) * (h / 32)) as usize
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cruise => "cruise",
            Self::Default => "default",
            Self::RoiHd => "roi_hd",
        }
    }
}

/// Fixed 32-byte little-endian binary header preceding raw JPEG bytes on WS Binary frames.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoFrameHeader {
    pub version: u8,
    pub profile: ResolutionProfile,
    pub cam_id: u16,
    pub ts_ms: u64,
    pub pose_x: f32,
    pub pose_y: f32,
    pub pose_yaw: f32,
    pub flags: u32,
}

#[derive(Debug, thiserror::Error)]
pub enum FrameHeaderError {
    #[error("frame packet too short: {0} bytes (minimum 34 bytes including header + JPEG SOI)")]
    TooShort(usize),
    #[error("invalid magic bytes: expected EDVF")]
    InvalidMagic,
    #[error("unsupported frame header version: {0}")]
    UnsupportedVersion(u8),
    #[error("unknown resolution profile code: {0}")]
    UnknownProfile(u8),
    #[error("payload is not a valid JPEG (missing 0xFF 0xD8 SOI marker)")]
    InvalidJpegHeader,
}

/// Zero-copy decode of the 32-byte little-endian EDVF header and JPEG payload slice.
pub fn parse_binary_video_frame(buf: &[u8]) -> Result<(VideoFrameHeader, &[u8]), FrameHeaderError> {
    if buf.len() < FRAME_HEADER_LEN + 2 {
        return Err(FrameHeaderError::TooShort(buf.len()));
    }
    if buf[0..4] != FRAME_MAGIC {
        return Err(FrameHeaderError::InvalidMagic);
    }
    let version = buf[4];
    if version != FRAME_VERSION_V1 {
        return Err(FrameHeaderError::UnsupportedVersion(version));
    }
    let profile = ResolutionProfile::from_u8(buf[5])
        .ok_or(FrameHeaderError::UnknownProfile(buf[5]))?;
    let cam_id = u16::from_le_bytes([buf[6], buf[7]]);
    let ts_ms = u64::from_le_bytes(buf[8..16].try_into().unwrap());
    let pose_x = f32::from_le_bytes(buf[16..20].try_into().unwrap());
    let pose_y = f32::from_le_bytes(buf[20..24].try_into().unwrap());
    let pose_yaw = f32::from_le_bytes(buf[24..28].try_into().unwrap());
    let flags = u32::from_le_bytes(buf[28..32].try_into().unwrap());

    let jpeg = &buf[FRAME_HEADER_LEN..];
    if jpeg.len() < 2 || jpeg[0] != 0xFF || jpeg[1] != 0xD8 {
        return Err(FrameHeaderError::InvalidJpegHeader);
    }

    Ok((
        VideoFrameHeader {
            version,
            profile,
            cam_id,
            ts_ms,
            pose_x,
            pose_y,
            pose_yaw,
            flags,
        },
        jpeg,
    ))
}

/// Encode a 32-byte little-endian EDVF header + JPEG bytes into a single WebSocket binary payload.
pub fn encode_binary_video_frame(header: &VideoFrameHeader, jpeg_bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(FRAME_HEADER_LEN + jpeg_bytes.len());
    out.extend_from_slice(&FRAME_MAGIC);
    out.push(header.version);
    out.push(header.profile.to_u8());
    out.extend_from_slice(&header.cam_id.to_le_bytes());
    out.extend_from_slice(&header.ts_ms.to_le_bytes());
    out.extend_from_slice(&header.pose_x.to_le_bytes());
    out.extend_from_slice(&header.pose_y.to_le_bytes());
    out.extend_from_slice(&header.pose_yaw.to_le_bytes());
    out.extend_from_slice(&header.flags.to_le_bytes());
    out.extend_from_slice(jpeg_bytes);
    out
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type")]
pub enum ClientEvent {
    #[serde(rename = "task.start")]
    TaskStart {
        session_id: String,
        #[serde(default)]
        robot_id: Option<String>,
        goal: String,
        #[serde(default)]
        tools: Option<Vec<Value>>,
        #[serde(default)]
        watch_while_acting: bool,
        #[serde(default = "default_true")]
        evict_previous: bool,
        #[serde(default)]
        reasoning_effort: Option<String>,
        #[serde(default)]
        resolution_profile: Option<ResolutionProfile>,
    },
    #[serde(rename = "tool.result")]
    ToolResult {
        call_id: String,
        ok: bool,
        #[serde(default)]
        result: Value,
        #[serde(default)]
        telemetry: Option<Value>,
        #[serde(default = "default_true")]
        request_decision: bool,
        #[serde(default)]
        reasoning_effort: Option<String>,
    },
    #[serde(rename = "task.steer")]
    TaskSteer {
        text: String,
        #[serde(default = "default_true")]
        preempt: bool,
        #[serde(default)]
        reasoning_effort: Option<String>,
    },
    #[serde(rename = "session.abort")]
    SessionAbort {
        #[serde(default)]
        reason: Option<String>,
    },
    #[serde(rename = "ping")]
    Ping {
        #[serde(default)]
        ts_ms: Option<u64>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionMetrics {
    pub warm_ms: Option<f64>,
    pub ttft_ms: f64,
    pub total_ms: f64,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub cache_hit_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ServerEvent {
    #[serde(rename = "session.ready")]
    SessionReady {
        session_id: String,
        epoch_id: u32,
        resolution_profile: String,
        epoch_token_watermark: usize,
        epoch_step_watermark: usize,
        epoch_frame_watermark: usize,
        watch_while_acting: bool,
        tools_count: usize,
    },
    #[serde(rename = "tool.call")]
    ToolCall {
        call_id: String,
        step: u32,
        name: String,
        arguments: Value,
        reasoning_effort: String,
        syntax: String,
        metrics: DecisionMetrics,
    },
    #[serde(rename = "watch.alert")]
    WatchAlert {
        step: u32,
        action: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        call_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        arguments: Option<Value>,
        message: String,
        metrics: DecisionMetrics,
    },
    #[serde(rename = "task.completed")]
    TaskCompleted {
        session_id: String,
        step: u32,
        call_id: String,
        summary: String,
        metrics: DecisionMetrics,
    },
    #[serde(rename = "epoch.rolled")]
    EpochRolled {
        session_id: String,
        old_epoch_id: u32,
        new_epoch_id: u32,
        summary: String,
        cleaned_frames: usize,
    },
    #[serde(rename = "error")]
    Error {
        code: String,
        message: String,
        recoverable: bool,
    },
    #[serde(rename = "pong")]
    Pong {
        #[serde(skip_serializing_if = "Option::is_none")]
        ts_ms: Option<u64>,
    },
}

#[derive(Debug, Serialize)]
struct ErrorEnvelope {
    error: ErrorBody,
}

#[derive(Debug, Serialize)]
struct ErrorBody {
    code: String,
    message: String,
}

#[derive(Debug)]
pub struct ApiError {
    pub status: StatusCode,
    pub code: String,
    pub message: String,
}

impl ApiError {
    pub fn unauthorized(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::UNAUTHORIZED,
            code: "UNAUTHORIZED".to_string(),
            message: msg.into(),
        }
    }

    pub fn forbidden(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::FORBIDDEN,
            code: "FORBIDDEN".to_string(),
            message: msg.into(),
        }
    }

    pub fn bad_request(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            code: "BAD_REQUEST".to_string(),
            message: msg.into(),
        }
    }

    pub fn upstream_unavailable(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            code: "UPSTREAM_UNAVAILABLE".to_string(),
            message: msg.into(),
        }
    }

    pub fn internal(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            code: "INTERNAL_ERROR".to_string(),
            message: msg.into(),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = ErrorEnvelope {
            error: ErrorBody {
                code: self.code,
                message: self.message,
            },
        };
        (self.status, Json(body)).into_response()
    }
}

fn default_true() -> bool {
    true
}
