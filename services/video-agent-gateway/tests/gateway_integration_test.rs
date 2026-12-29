use std::net::SocketAddr;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::State as AxumState;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use futures_util::{SinkExt, StreamExt};
use image::codecs::jpeg::JpegEncoder;
use image::ColorType;
use serde_json::{json, Value};
use tempfile::TempDir;
use tokio::net::TcpListener;
use tokio::sync::Mutex;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::Message as WsMsg;

use video_agent_gateway::audit::AuditLogger;
use video_agent_gateway::auth::AuthState;
use video_agent_gateway::config::{
    read_secret_file_0600, EpochConfig, GatewayConfig, HealthConfig, MicroBatchConfig,
    SamplingProfilesFile, SchedulerConfig, ShmConfig,
};
use video_agent_gateway::health_collector::{HealthCollector, HEALTH_SCHEMA_V1};
use video_agent_gateway::prefill_scheduler::{SchedulerMetrics, SessionResources};
use video_agent_gateway::protocol::{
    encode_binary_video_frame, ResolutionProfile, VideoFrameHeader, FLAG_ACTION_END_FRAME,
    FRAME_VERSION_V1,
};
use video_agent_gateway::qwen4_codec::Qwen4Codec;
use video_agent_gateway::session_state::SessionRegistry;
use video_agent_gateway::sglang_client::SglangClient;
use video_agent_gateway::video_ingest::VideoIngestManager;
use video_agent_gateway::{build_router, AppState};

#[derive(Default)]
struct MockSglangState {
    warm_calls: AtomicUsize,
    decision_calls: AtomicUsize,
    last_warm_ids: Mutex<Option<Vec<u32>>>,
    aborted_rids: Mutex<Vec<String>>,
    slow_stream_mode: std::sync::atomic::AtomicBool,
    emit_finish_on_next: std::sync::atomic::AtomicBool,
}

async fn start_mock_sglang() -> (String, Arc<MockSglangState>) {
    let state = Arc::new(MockSglangState::default());

    let app = Router::new()
        .route("/health", get(|| async { StatusCode::OK }))
        .route(
            "/abort_request",
            post(
                |AxumState(st): AxumState<Arc<MockSglangState>>, Json(body): Json<Value>| async move {
                    if let Some(rid) = body.get("rid").and_then(Value::as_str) {
                        st.aborted_rids.lock().await.push(rid.to_string());
                    }
                    Json(json!({"aborted": true}))
                },
            ),
        )
        .route(
            "/generate",
            post(
                |AxumState(st): AxumState<Arc<MockSglangState>>, Json(body): Json<Value>| async move {
                    let max_new = body
                        .get("sampling_params")
                        .and_then(|s| s.get("max_new_tokens"))
                        .and_then(Value::as_u64)
                        .unwrap_or(64);
                    let input_ids: Vec<u32> = body
                        .get("input_ids")
                        .and_then(Value::as_array)
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|v| v.as_u64().map(|x| x as u32))
                                .collect()
                        })
                        .unwrap_or_default();

                    if max_new == 0 {
                        st.warm_calls.fetch_add(1, Ordering::SeqCst);
                        *st.last_warm_ids.lock().await = Some(input_ids.clone());
                        return Json(json!({
                            "text": "",
                            "meta_info": {
                                "prompt_tokens": input_ids.len(),
                                "cached_tokens": input_ids.len().saturating_sub(128),
                                "completion_tokens": 0
                            }
                        }))
                        .into_response();
                    }

                    let step_idx = st.decision_calls.fetch_add(1, Ordering::SeqCst) + 1;
                    let cached = {
                        let warm = st.last_warm_ids.lock().await;
                        if let Some(ref w) = *warm {
                            if input_ids.starts_with(w) {
                                w.len()
                            } else {
                                0
                            }
                        } else {
                            0
                        }
                    };

                    let text = if max_new == 384 {
                        "已完成前两步定位与导航，准备放置水杯并结束任务。".to_string()
                    } else if st.emit_finish_on_next.swap(false, Ordering::SeqCst) {
                        "<tool_call>\n<function=finish_task>\n<parameter=summary>\n已将蓝色水杯放到厨房操作台。\n</parameter>\n</function>\n</tool_call>".to_string()
                    } else if step_idx % 2 == 1 {
                        "detect_objects(labels=['blue cup'])".to_string()
                    } else {
                        "<tool_call>{\"name\": \"navigate_to\", \"arguments\": {\"target\": \"kitchen_counter\"}}</tool_call>".to_string()
                    };

                    let sse = format!(
                        "data: {}\n\ndata: [DONE]\n\n",
                        json!({
                            "text": text,
                            "meta_info": {
                                "prompt_tokens": input_ids.len(),
                                "cached_tokens": cached,
                                "completion_tokens": 14,
                                "finish_reason": {"type": "stop"}
                            }
                        })
                    );
                    let mut resp = Response::new(Body::from(sse));
                    resp.headers_mut().insert(
                        header::CONTENT_TYPE,
                        "text/event-stream".parse().unwrap(),
                    );
                    resp
                },
            ),
        )
        .route(
            "/v1/chat/completions",
            post(
                |AxumState(st): AxumState<Arc<MockSglangState>>, Json(body): Json<Value>| async move {
                    let is_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
                    if !is_stream {
                        return Json(json!({
                            "id": "chatcmpl-mock",
                            "choices": [{"message": {"role": "assistant", "content": "ok"}}]
                        }))
                        .into_response();
                    }

                    let slow = st.slow_stream_mode.load(Ordering::SeqCst);
                    let stream = async_stream_chunks(slow);
                    let mut resp = Response::new(Body::from_stream(stream));
                    resp.headers_mut().insert(
                        header::CONTENT_TYPE,
                        "text/event-stream".parse().unwrap(),
                    );
                    resp
                },
            ),
        )
        .with_state(Arc::clone(&state));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    (format!("http://{addr}"), state)
}

fn async_stream_chunks(
    slow: bool,
) -> impl futures_util::Stream<Item = Result<Bytes, std::io::Error>> {
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(8);
    tokio::spawn(async move {
        let _ = tx
            .send(Ok(Bytes::from(
                "data: {\"choices\":[{\"delta\":{\"content\":\"chunk1\"}}]}\n\n",
            )))
            .await;
        if slow {
            tokio::time::sleep(Duration::from_secs(10)).await;
        }
        let _ = tx.send(Ok(Bytes::from("data: [DONE]\n\n"))).await;
    });
    futures_util::stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    })
}

fn load_real_codec() -> Arc<Qwen4Codec> {
    let model_dir = std::env::var("QWEN4_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/data/kk/models/Qwen/Qwen4-35B-A3B-FP8"));
    Arc::new(
        Qwen4Codec::load(
            &model_dir.join("tiktoken.model"),
            &model_dir.join("tokenizer_config.json"),
        )
        .expect("failed to load real Qwen4 codec"),
    )
}

fn load_tools() -> Arc<Vec<Value>> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("contracts/schemas/robot-tools.v1.json");
    let tools: Vec<Value> =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    Arc::new(tools)
}

fn make_synthetic_jpeg(w: u32, h: u32, r: u8, g: u8, b: u8) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            rgb.push(r.wrapping_add((x % 32) as u8));
            rgb.push(g.wrapping_add((y % 32) as u8));
            rgb.push(b);
        }
    }
    let mut out = Vec::new();
    let mut enc = JpegEncoder::new_with_quality(&mut out, 85);
    enc.encode(&rgb, w, h, ColorType::Rgb8.into()).unwrap();
    out
}

async fn start_gateway(
    upstream_url: String,
    token: &str,
    allowed_cidrs: Vec<ipnet::IpNet>,
    shm_dir: PathBuf,
    epoch_step_watermark: usize,
) -> (SocketAddr, Arc<VideoIngestManager>, Arc<HealthCollector>) {
    let codec = load_real_codec();
    let tools = load_tools();
    let audit = AuditLogger::disabled();
    let shm_cfg = ShmConfig {
        base_dir: shm_dir,
        quota_bytes: 64 * 1024 * 1024,
        warning_ratio: 0.85,
        inactive_ttl_secs: 60,
        jpeg_quality: 85,
    };
    let video_ingest = VideoIngestManager::new(shm_cfg).unwrap();
    let sglang = SglangClient::new(upstream_url, 10_000, 500).unwrap();
    let registry = SessionRegistry::new();
    let sched_metrics = SchedulerMetrics::new();

    let health = HealthCollector::new(
        HealthConfig {
            poll_interval_ms: 500,
            upstream_timeout_ms: 1000,
        },
        sglang.clone(),
        Arc::clone(&registry),
        Arc::clone(&video_ingest),
        Arc::clone(&sched_metrics),
    );
    health.collect_once(None).await;

    let auth = AuthState::new(token.to_string(), allowed_cidrs, false, audit.clone());
    let session_resources = SessionResources {
        codec,
        sglang,
        video_ingest: Arc::clone(&video_ingest),
        registry,
        audit,
        metrics: sched_metrics,
        default_system_prompt: Arc::new("You are an embodied robot decision brain.".to_string()),
        epoch_summary_prompt: Arc::new("Summarize progress briefly.".to_string()),
        default_tools: tools,
        sampling_profiles: Arc::new(SamplingProfilesFile::default()),
        microbatch_cfg: MicroBatchConfig {
            max_frames: 2,
            window_ms: 250,
            grayscale_mse_threshold: 10.0,
            min_pose_delta_m: 0.03,
            min_yaw_delta_deg: 2.0,
        },
        epoch_cfg: EpochConfig {
            token_watermark: 50_000,
            step_watermark: epoch_step_watermark,
            frame_watermark: 100,
        },
        scheduler_cfg: SchedulerConfig::default(),
    };

    let app = build_router(AppState {
        session_resources,
        health: Arc::clone(&health),
        auth,
    });

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(
            listener,
            app.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await
        .unwrap();
    });
    (addr, video_ingest, health)
}

#[test]
fn config_enforces_0600_token_file_and_upstream_url_restriction() {
    let tmp = TempDir::new().unwrap();
    let tok_file = tmp.path().join("bearer.token");
    std::fs::write(&tok_file, "super-secret-token\n").unwrap();

    // 0644 must be rejected
    std::fs::set_permissions(&tok_file, std::fs::Permissions::from_mode(0o644)).unwrap();
    assert!(read_secret_file_0600(&tok_file).is_err());

    // 0600 must succeed
    std::fs::set_permissions(&tok_file, std::fs::Permissions::from_mode(0o600)).unwrap();
    assert_eq!(read_secret_file_0600(&tok_file).unwrap(), "super-secret-token");

    // External upstream host must be rejected
    let mut cfg = GatewayConfig {
        upstream_url: "http://evil.example.com:8001".to_string(),
        ..Default::default()
    };
    assert!(cfg.validate_upstream_url().is_err());

    // Controlled Docker internal service name must pass
    cfg.upstream_url = "http://sglang-qwen4:8001".to_string();
    assert!(cfg.validate_upstream_url().is_ok());
}

#[tokio::test]
async fn gateway_auth_401_403_and_healthz_telemetry() {
    let (mock_url, _) = start_mock_sglang().await;
    let tmp = TempDir::new().unwrap();

    // 1. Allowed loopback CIDR -> test 401 vs 200 and /healthz
    let (addr, _, _) = start_gateway(
        mock_url.clone(),
        "test-secret-token",
        vec!["127.0.0.0/8".parse().unwrap()],
        tmp.path().join("shm1"),
        25,
    )
    .await;

    let http = reqwest::Client::new();
    // Missing Bearer on /v1/llm/abort -> 401
    let r_unauth = http
        .post(format!("http://{addr}/v1/llm/abort"))
        .json(&json!({"rid": "abc"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_unauth.status(), StatusCode::UNAUTHORIZED);

    // Wrong Bearer -> 401
    let r_bad = http
        .post(format!("http://{addr}/v1/llm/abort"))
        .bearer_auth("wrong-token")
        .json(&json!({"rid": "abc"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_bad.status(), StatusCode::UNAUTHORIZED);

    // Valid Bearer -> 200
    let r_ok = http
        .post(format!("http://{addr}/v1/llm/abort"))
        .bearer_auth("test-secret-token")
        .json(&json!({"rid": "abc"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_ok.status(), StatusCode::OK);

    // /healthz returns embodied.server4090.health/v1
    let h_resp = http
        .get(format!("http://{addr}/healthz"))
        .send()
        .await
        .unwrap();
    assert_eq!(h_resp.status(), StatusCode::OK);
    let h_json: Value = h_resp.json().await.unwrap();
    assert_eq!(h_json["schema"], HEALTH_SCHEMA_V1);
    assert_eq!(h_json["backend_llm"]["healthy"], true);

    // 2. Disallowed CIDR (only 10.0.0.0/8) -> loopback gets 403 Forbidden
    let (addr_403, _, _) = start_gateway(
        mock_url,
        "test-secret-token",
        vec!["10.0.0.0/8".parse().unwrap()],
        tmp.path().join("shm2"),
        25,
    )
    .await;
    let r_forbidden = http
        .get(format!("http://{addr_403}/healthz"))
        .send()
        .await
        .unwrap();
    assert_eq!(r_forbidden.status(), StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn raii_guard_auto_aborts_on_sse_client_disconnect() {
    let (mock_url, mock_state) = start_mock_sglang().await;
    mock_state.slow_stream_mode.store(true, Ordering::SeqCst);
    let tmp = TempDir::new().unwrap();

    let (addr, _, _) = start_gateway(
        mock_url,
        "tok123",
        vec!["127.0.0.0/8".parse().unwrap()],
        tmp.path().join("shm_abort"),
        25,
    )
    .await;

    let http = reqwest::Client::new();
    let rid = "sse_disconnect_test_rid_01";
    let resp = http
        .post(format!("http://{addr}/v1/chat/completions"))
        .bearer_auth("tok123")
        .json(&json!({
            "rid": rid,
            "model": "qwen4",
            "stream": true,
            "messages": [{"role": "user", "content": "write a long essay"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // Read only the first chunk, then abruptly drop the response stream to simulate Wi-Fi drop!
    let mut stream = resp.bytes_stream();
    let first = stream.next().await.unwrap().unwrap();
    assert!(std::str::from_utf8(&first).unwrap().contains("chunk1"));
    drop(stream);

    // Wait briefly and assert the RAII InFlightGuard automatically sent /abort_request!
    let mut aborted = false;
    for _ in 0..30 {
        tokio::time::sleep(Duration::from_millis(25)).await;
        if mock_state
            .aborted_rids
            .lock()
            .await
            .iter()
            .any(|r| r == rid)
        {
            aborted = true;
            break;
        }
    }
    assert!(
        aborted,
        "RAII InFlightGuard failed to automatically fire /abort_request on SSE disconnect"
    );
}

#[tokio::test]
async fn ws_streaming_video_prefill_warm_epoch_rollover_and_shm_cleanup() {
    let (mock_url, mock_state) = start_mock_sglang().await;
    let tmp = TempDir::new().unwrap();
    let shm_root = tmp.path().join("shm_ws");

    // Use step_watermark=2 so Epoch Rollover triggers on step 2 -> 3
    let (addr, video_ingest, _) = start_gateway(
        mock_url,
        "ws-token",
        vec!["127.0.0.0/8".parse().unwrap()],
        shm_root.clone(),
        2,
    )
    .await;

    let mut req = format!("ws://{addr}/v1/video-agent/session")
        .into_client_request()
        .unwrap();
    req.headers_mut().insert(
        header::AUTHORIZATION,
        "Bearer ws-token".parse().unwrap(),
    );

    let (mut ws, _) = tokio_tungstenite::connect_async(req).await.unwrap();

    // 1. Send task.start
    ws.send(WsMsg::Text(
        json!({
            "type": "task.start",
            "session_id": "sess_int_01",
            "robot_id": "robot-01",
            "goal": "定位茶几上的蓝色水杯并送到厨房操作台",
            "watch_while_acting": false
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();

    let ready_txt = match ws.next().await.unwrap().unwrap() {
        WsMsg::Text(t) => t,
        other => panic!("expected session.ready text, got {other:?}"),
    };
    let ready: Value = serde_json::from_str(&ready_txt).unwrap();
    assert_eq!(ready["type"], "session.ready");
    assert_eq!(ready["tools_count"], 20);

    // 2. Stream 3 binary frames: frame 1 & frame 2 identical (frame 2 must be deduped!), frame 3 distinct -> triggers 2-frame micro-batch Prefill-Warm!
    let jpg_a = make_synthetic_jpeg(640, 480, 40, 80, 180);
    let jpg_b = make_synthetic_jpeg(640, 480, 200, 50, 40);

    let h1 = VideoFrameHeader {
        version: FRAME_VERSION_V1,
        profile: ResolutionProfile::Default,
        cam_id: 0,
        ts_ms: 1000,
        pose_x: 0.0,
        pose_y: 0.0,
        pose_yaw: 0.0,
        flags: 0,
    };
    let h2_dup = VideoFrameHeader { ts_ms: 1200, ..h1 };
    let h3_new = VideoFrameHeader {
        ts_ms: 1400,
        pose_x: 0.5,
        ..h1
    };

    ws.send(WsMsg::Binary(encode_binary_video_frame(&h1, &jpg_a).into()))
        .await
        .unwrap();
    ws.send(WsMsg::Binary(encode_binary_video_frame(&h2_dup, &jpg_a).into()))
        .await
        .unwrap();
    ws.send(WsMsg::Binary(encode_binary_video_frame(&h3_new, &jpg_b).into()))
        .await
        .unwrap();

    // Wait for async Prefill-Warm to land on mock SGLang
    for _ in 0..40 {
        if mock_state.warm_calls.load(Ordering::SeqCst) >= 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert_eq!(
        mock_state.warm_calls.load(Ordering::SeqCst),
        1,
        "2 distinct keyframes (with 1 static duplicate dropped) should trigger exactly 1 Prefill-Warm"
    );

    // 3. Send initial tool.result (or start decision trigger) -> verifies cache hit from warm prefix!
    let h_tail = VideoFrameHeader {
        ts_ms: 1800,
        pose_x: 0.9,
        flags: FLAG_ACTION_END_FRAME,
        ..h1
    };
    ws.send(WsMsg::Binary(
        encode_binary_video_frame(&h_tail, &make_synthetic_jpeg(640, 480, 90, 190, 60)).into(),
    ))
    .await
    .unwrap();
    tokio::time::sleep(Duration::from_millis(60)).await;

    ws.send(WsMsg::Text(
        json!({
            "type": "tool.result",
            "call_id": "",
            "ok": true,
            "result": {},
            "telemetry": {"pose": [0.9, 0.0, 0.0]},
            "request_decision": true
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();

    let call1_txt = match ws.next().await.unwrap().unwrap() {
        WsMsg::Text(t) => t,
        other => panic!("expected tool.call 1, got {other:?}"),
    };
    let call1: Value = serde_json::from_str(&call1_txt).unwrap();
    assert_eq!(call1["type"], "tool.call");
    assert_eq!(call1["name"], "detect_objects");
    assert_eq!(call1["syntax"], "pythonic");
    assert!(
        call1["metrics"]["cache_hit_pct"].as_f64().unwrap() > 50.0,
        "expected warm prefix cache hit > 50%, got {}",
        call1["metrics"]["cache_hit_pct"]
    );

    // 4. Send step 2 tool.result -> triggers step 2 tool.call
    ws.send(WsMsg::Text(
        json!({
            "type": "tool.result",
            "call_id": call1["call_id"],
            "ok": true,
            "result": {"detections": [{"object_id": "blue_cup_01"}]},
            "request_decision": true
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();

    let call2_txt = match ws.next().await.unwrap().unwrap() {
        WsMsg::Text(t) => t,
        other => panic!("expected tool.call 2, got {other:?}"),
    };
    let call2: Value = serde_json::from_str(&call2_txt).unwrap();
    assert_eq!(call2["type"], "tool.call");
    assert_eq!(call2["name"], "navigate_to");
    assert_eq!(call2["step"], 2);

    // 5. Next tool.result crosses step_watermark=2 -> MUST emit epoch.rolled and delete old /dev/shm frames,
    //    then emit task.completed when mock returns finish_task!
    mock_state
        .emit_finish_on_next
        .store(true, Ordering::SeqCst);
    ws.send(WsMsg::Text(
        json!({
            "type": "tool.result",
            "call_id": call2["call_id"],
            "ok": true,
            "result": {"arrived": "kitchen_counter"},
            "request_decision": true
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();

    let ev1: Value = serde_json::from_str(&ws.next().await.unwrap().unwrap().into_text().unwrap()).unwrap();
    let ev2: Value = serde_json::from_str(&ws.next().await.unwrap().unwrap().into_text().unwrap()).unwrap();
    assert_eq!(ev1["type"], "epoch.rolled");
    assert_eq!(ev1["old_epoch_id"], 1);
    assert_eq!(ev1["new_epoch_id"], 2);
    assert!(ev1["cleaned_frames"].as_u64().unwrap() >= 2);

    assert_eq!(ev2["type"], "task.completed");
    assert_eq!(ev2["session_id"], "sess_int_01");

    // Close WS and verify explicit session cleanup removes remaining /dev/shm files
    let _ = ws.close(None).await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    let removed = video_ingest.cleanup_session_dir("sess_int_01");
    assert!(removed >= 1);
    assert_eq!(video_ingest.used_bytes(), 0);
}
