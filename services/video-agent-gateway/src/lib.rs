pub mod audit;
pub mod auth;
pub mod config;
pub mod health_collector;
pub mod microbatch;
pub mod prefill_scheduler;
pub mod protocol;
pub mod qwen4_codec;
pub mod session_state;
pub mod sglang_client;
pub mod tool_parser;
pub mod video_ingest;

use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use axum::body::Body;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::http::{header, HeaderValue, StatusCode};
use axum::middleware;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use futures_util::{SinkExt, Stream, StreamExt};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::auth::{auth_middleware, AuthState};
use crate::health_collector::HealthCollector;
use crate::prefill_scheduler::{spawn_session_actor, SessionInput, SessionResources};
use crate::protocol::{parse_binary_video_frame, ApiError, ClientEvent, ServerEvent};
use crate::sglang_client::InFlightGuard;

#[derive(Clone)]
pub struct AppState {
    pub session_resources: SessionResources,
    pub health: Arc<HealthCollector>,
    pub auth: AuthState,
}

/// Build the production Axum router for `video-agent-gateway` (`:8080`).
pub fn build_router(state: AppState) -> Router {
    let auth_state = state.auth.clone();
    Router::new()
        .route("/v1/video-agent/session", get(ws_session_handler))
        .route("/v1/chat/completions", post(chat_completions_proxy))
        .route("/v1/llm/abort", post(llm_abort_handler))
        .route("/healthz", get(healthz_handler))
        .layer(middleware::from_fn_with_state(auth_state, auth_middleware))
        .with_state(state)
}

async fn healthz_handler(State(state): State<AppState>) -> Response {
    let snap = state.health.current_snapshot();
    let status = if snap.backend_llm.healthy {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (status, Json((*snap).clone())).into_response()
}

#[derive(Debug, Deserialize)]
struct AbortPayload {
    rid: String,
}

async fn llm_abort_handler(
    State(state): State<AppState>,
    Json(payload): Json<AbortPayload>,
) -> Response {
    if payload.rid.trim().is_empty() {
        return ApiError::bad_request("rid must not be empty").into_response();
    }
    match state
        .session_resources
        .sglang
        .abort_request(&payload.rid)
        .await
    {
        Ok(res) => (StatusCode::OK, Json(res)).into_response(),
        Err(err) => ApiError::upstream_unavailable(err.to_string()).into_response(),
    }
}

/// Wrapper stream that binds an `InFlightGuard` to a proxied SSE response body.
/// If the downstream HTTP client disconnects early, Axum drops the body stream ->
/// drops `InFlightGuard` -> automatically fires `POST /abort_request` within ~20 ms.
struct GuardedByteStream<S> {
    inner: S,
    guard: InFlightGuard,
}

impl<S> Stream for GuardedByteStream<S>
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Unpin,
{
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match Pin::new(&mut self.inner).poll_next(cx) {
            Poll::Ready(Some(Ok(chunk))) => Poll::Ready(Some(Ok(chunk))),
            Poll::Ready(Some(Err(err))) => {
                Poll::Ready(Some(Err(std::io::Error::other(err.to_string()))))
            }
            Poll::Ready(None) => {
                self.guard.mark_completed();
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

/// Transparent proxy for `POST /v1/chat/completions` -> `:8001/v1/chat/completions`.
/// Injects a unique `rid` and binds RAII `InFlightGuard` so premature SSE disconnect
/// automatically aborts the upstream request on the 4090 GPUs.
async fn chat_completions_proxy(
    State(state): State<AppState>,
    Json(mut body): Json<Value>,
) -> Response {
    let rid = body
        .get("rid")
        .and_then(Value::as_str)
        .map(ToString::to_string)
        .unwrap_or_else(|| format!("chat_{}", Uuid::new_v4().simple()));

    if let Some(obj) = body.as_object_mut() {
        obj.insert("rid".to_string(), json!(rid));
    }

    let is_stream = body
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let sglang = state.session_resources.sglang.clone();
    let url = format!("{}/v1/chat/completions", sglang.base_url());
    let mut guard = InFlightGuard::new(rid.clone(), sglang.clone());

    let upstream_resp = match sglang.http_client().post(&url).json(&body).send().await {
        Ok(r) => r,
        Err(err) => {
            guard.mark_completed();
            return ApiError::upstream_unavailable(format!(
                "upstream /v1/chat/completions unreachable: {err}"
            ))
            .into_response();
        }
    };

    let status = StatusCode::from_u16(upstream_resp.status().as_u16())
        .unwrap_or(StatusCode::BAD_GATEWAY);
    let content_type = upstream_resp
        .headers()
        .get(header::CONTENT_TYPE)
        .cloned()
        .unwrap_or_else(|| {
            if is_stream {
                HeaderValue::from_static("text/event-stream")
            } else {
                HeaderValue::from_static("application/json")
            }
        });

    if is_stream {
        let guarded = GuardedByteStream {
            inner: upstream_resp.bytes_stream(),
            guard,
        };
        let mut resp = Response::new(Body::from_stream(guarded));
        *resp.status_mut() = status;
        resp.headers_mut().insert(header::CONTENT_TYPE, content_type);
        if let Ok(rid_hdr) = HeaderValue::from_str(&rid) {
            resp.headers_mut().insert("x-embodied-rid", rid_hdr);
        }
        resp
    } else {
        match upstream_resp.bytes().await {
            Ok(bytes) => {
                guard.mark_completed();
                let mut resp = Response::new(Body::from(bytes));
                *resp.status_mut() = status;
                resp.headers_mut().insert(header::CONTENT_TYPE, content_type);
                if let Ok(rid_hdr) = HeaderValue::from_str(&rid) {
                    resp.headers_mut().insert("x-embodied-rid", rid_hdr);
                }
                resp
            }
            Err(err) => {
                ApiError::upstream_unavailable(format!("failed reading upstream response: {err}"))
                    .into_response()
            }
        }
    }
}

async fn ws_session_handler(
    ws: WebSocketUpgrade,
    State(state): State<AppState>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_ws_connection(socket, state))
}

async fn handle_ws_connection(socket: WebSocket, state: AppState) {
    let (mut ws_sink, mut ws_stream) = socket.split();
    let (out_tx, mut out_rx) = mpsc::channel::<ServerEvent>(128);
    let cancel = CancellationToken::new();

    let actor_tx = spawn_session_actor(
        state.session_resources.clone(),
        out_tx.clone(),
        cancel.clone(),
    );

    let send_cancel = cancel.clone();
    let send_task = tokio::spawn(async move {
        while let Some(evt) = out_rx.recv().await {
            let Ok(text) = serde_json::to_string(&evt) else {
                continue;
            };
            if ws_sink.send(Message::Text(text.into())).await.is_err() {
                send_cancel.cancel();
                break;
            }
        }
    });

    while let Some(msg_res) = ws_stream.next().await {
        if cancel.is_cancelled() {
            break;
        }
        match msg_res {
            Ok(Message::Binary(bytes)) => match parse_binary_video_frame(&bytes) {
                Ok((header, jpeg_slice)) => {
                    let input = SessionInput::BinaryFrame {
                        header,
                        jpeg_bytes: jpeg_slice.to_vec(),
                    };
                    if actor_tx.send(input).await.is_err() {
                        break;
                    }
                }
                Err(err) => {
                    let _ = out_tx
                        .try_send(ServerEvent::Error {
                            code: "INVALID_FRAME_HEADER".to_string(),
                            message: err.to_string(),
                            recoverable: true,
                        });
                }
            },
            Ok(Message::Text(text)) => match serde_json::from_str::<ClientEvent>(&text) {
                Ok(evt) => {
                    if actor_tx.send(SessionInput::Control(evt)).await.is_err() {
                        break;
                    }
                }
                Err(err) => {
                    let _ = out_tx.try_send(ServerEvent::Error {
                        code: "BAD_REQUEST".to_string(),
                        message: format!("invalid JSON control event: {err}"),
                        recoverable: true,
                    });
                }
            },
            Ok(Message::Ping(_)) | Ok(Message::Pong(_)) => {}
            Ok(Message::Close(_)) | Err(_) => {
                break;
            }
        }
    }

    // Signal the session actor to abort any in-flight SGLang requests immediately
    cancel.cancel();
    drop(actor_tx);
    drop(out_tx);
    let _ = send_task.await;
}
