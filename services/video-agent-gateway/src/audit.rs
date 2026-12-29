//! Bounded asynchronous redacted JSONL audit logger with daily file rotation.
//!
//! Writes structured events to:
//! - `video_sessions.jsonl`
//! - `tool_iterations.jsonl`
//! - `gateway_access.jsonl`
//!
//! Strictly excludes Bearer tokens and raw image bytes/Base64 payloads.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use chrono::Utc;
use serde::Serialize;
use serde_json::{json, Value};
use tokio::sync::mpsc;

#[derive(Debug, Clone, Copy)]
pub enum AuditStream {
    VideoSessions,
    ToolIterations,
    GatewayAccess,
}

impl AuditStream {
    fn file_prefix(self) -> &'static str {
        match self {
            Self::VideoSessions => "video_sessions",
            Self::ToolIterations => "tool_iterations",
            Self::GatewayAccess => "gateway_access",
        }
    }
}

#[derive(Debug, Clone)]
pub struct AuditEvent {
    pub stream: AuditStream,
    pub payload: Value,
}

impl AuditEvent {
    pub fn access(method: &str, path: &str, client_ip: &str, status: u16, outcome: &str) -> Self {
        Self {
            stream: AuditStream::GatewayAccess,
            payload: json!({
                "ts": Utc::now().to_rfc3339(),
                "method": method,
                "path": path,
                "client_ip": client_ip,
                "status": status,
                "outcome": outcome,
            }),
        }
    }

    pub fn session(session_id: &str, event: &str, details: Value) -> Self {
        Self {
            stream: AuditStream::VideoSessions,
            payload: json!({
                "ts": Utc::now().to_rfc3339(),
                "session_id": session_id,
                "event": event,
                "details": redact_value(details),
            }),
        }
    }

    pub fn tool_iteration<T: Serialize>(
        session_id: &str,
        epoch_id: u32,
        step: u32,
        details: &T,
    ) -> Self {
        let val = serde_json::to_value(details).unwrap_or(Value::Null);
        Self {
            stream: AuditStream::ToolIterations,
            payload: json!({
                "ts": Utc::now().to_rfc3339(),
                "session_id": session_id,
                "epoch_id": epoch_id,
                "step": step,
                "details": redact_value(val),
            }),
        }
    }
}

/// Recursively strip any accidental secret or image payload fields before logging.
fn redact_value(val: Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut clean = serde_json::Map::new();
            for (k, v) in map {
                let lower = k.to_ascii_lowercase();
                if lower.contains("token")
                    || lower.contains("authorization")
                    || lower.contains("secret")
                    || lower.contains("password")
                {
                    clean.insert(k, Value::String("[REDACTED]".to_string()));
                } else if lower.contains("image_base64")
                    || lower.contains("jpeg_bytes")
                    || lower.contains("raw_image")
                {
                    clean.insert(k, Value::String("[OMITTED_BINARY]".to_string()));
                } else {
                    clean.insert(k, redact_value(v));
                }
            }
            Value::Object(clean)
        }
        Value::Array(arr) => Value::Array(arr.into_iter().map(redact_value).collect()),
        Value::String(s) if s.starts_with("data:image/") => {
            Value::String("[OMITTED_DATA_URL]".to_string())
        }
        other => other,
    }
}

#[derive(Clone)]
pub struct AuditLogger {
    tx: Option<mpsc::Sender<AuditEvent>>,
}

impl AuditLogger {
    pub fn disabled() -> Self {
        Self { tx: None }
    }

    pub fn spawn(log_dir: PathBuf, capacity: usize, enabled: bool) -> Self {
        if !enabled {
            return Self::disabled();
        }
        if let Err(err) = fs::create_dir_all(&log_dir) {
            tracing::warn!(
                error = %err,
                dir = %log_dir.display(),
                "failed to create audit log directory; audit logging degraded"
            );
            return Self::disabled();
        }

        let (tx, mut rx) = mpsc::channel::<AuditEvent>(capacity.max(64));
        tokio::spawn(async move {
            while let Some(evt) = rx.recv().await {
                let dir = log_dir.clone();
                let _ = tokio::task::spawn_blocking(move || {
                    write_audit_line(&dir, evt.stream, &evt.payload);
                })
                .await;
            }
        });

        Self { tx: Some(tx) }
    }

    pub fn log(&self, event: AuditEvent) {
        if let Some(ref tx) = self.tx {
            // Non-blocking try_send so audit I/O never stalls the inference hot path.
            let _ = tx.try_send(event);
        }
    }

    pub fn log_access(&self, event: AuditEvent) {
        self.log(event);
    }
}

fn write_audit_line(dir: &Path, stream: AuditStream, payload: &Value) {
    let date = Utc::now().format("%Y-%m-%d");
    let filename = format!("{}.{}.jsonl", stream.file_prefix(), date);
    let path = dir.join(filename);
    if let Ok(line) = serde_json::to_string(payload) {
        if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(&path) {
            let _ = writeln!(file, "{line}");
        }
    }
}
