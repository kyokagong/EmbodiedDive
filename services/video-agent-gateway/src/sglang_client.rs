//! Upstream SGLang `:8001` HTTP/SSE client with RAII `InFlightGuard` disconnect preemption.
//!
//! Dropping an incomplete `InFlightGuard` (on WS disconnect, Future cancellation, or steer
//! preemption) automatically dispatches `POST /abort_request` with 500ms timeout + 1 retry
//! so 4090 compute slots are released within ~20 ms.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use eventsource_stream::Eventsource;
use futures_util::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::config::SamplingProfile;

#[derive(Debug, Clone)]
pub struct GenerateResult {
    pub rid: String,
    pub text: String,
    pub ttft_ms: f64,
    pub total_ms: f64,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone)]
pub struct WarmResult {
    pub rid: String,
    pub warm_ms: f64,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AbortResponse {
    pub rid: String,
    pub status_code: u16,
    pub elapsed_ms: f64,
}

/// RAII guard for any in-flight request to SGLang `:8001`.
/// If dropped without calling `mark_completed()`, spawns an immediate `/abort_request`.
pub struct InFlightGuard {
    rid: String,
    client: SglangClient,
    completed: bool,
}

impl InFlightGuard {
    pub fn new(rid: String, client: SglangClient) -> Self {
        client.in_flight.fetch_add(1, Ordering::Relaxed);
        Self {
            rid,
            client,
            completed: false,
        }
    }

    pub fn rid(&self) -> &str {
        &self.rid
    }

    pub fn mark_completed(&mut self) {
        self.completed = true;
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.client.in_flight.fetch_sub(1, Ordering::Relaxed);
        if !self.completed {
            let rid = self.rid.clone();
            let client = self.client.clone();
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn(async move {
                    if let Err(err) = client.abort_request(&rid).await {
                        tracing::warn!(rid = %rid, error = %err, "RAII InFlightGuard abort_request failed");
                    } else {
                        tracing::info!(rid = %rid, "RAII InFlightGuard aborted in-flight SGLang request");
                    }
                });
            }
        }
    }
}

#[derive(Clone)]
pub struct SglangClient {
    base_url: Arc<String>,
    http: Client,
    abort_timeout: Duration,
    decision_timeout: Duration,
    in_flight: Arc<AtomicUsize>,
}

impl SglangClient {
    pub fn new(
        base_url: String,
        decision_timeout_ms: u64,
        abort_timeout_ms: u64,
    ) -> Result<Self> {
        let http = Client::builder()
            .no_proxy()
            .tcp_nodelay(true)
            .pool_max_idle_per_host(16)
            .build()
            .context("failed to build reqwest client for SGLang")?;
        let trimmed = base_url.trim_end_matches('/').to_string();
        Ok(Self {
            base_url: Arc::new(trimmed),
            http,
            abort_timeout: Duration::from_millis(abort_timeout_ms),
            decision_timeout: Duration::from_millis(decision_timeout_ms),
            in_flight: Arc::new(AtomicUsize::new(0)),
        })
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn in_flight_count(&self) -> usize {
        self.in_flight.load(Ordering::Relaxed)
    }

    pub fn http_client(&self) -> &Client {
        &self.http
    }

    /// Stage A: Async Prefill-Warm via native `POST /generate` (`max_new_tokens=0`).
    pub async fn prefill_warm(
        &self,
        rid: String,
        input_ids: Vec<u32>,
        image_data: Vec<String>,
    ) -> Result<WarmResult> {
        let mut guard = InFlightGuard::new(rid.clone(), self.clone());
        let t0 = Instant::now();
        let url = format!("{}/generate", self.base_url);

        let mut body = json!({
            "rid": rid,
            "input_ids": input_ids,
            "sampling_params": {
                "max_new_tokens": 0,
                "temperature": 0.0,
            },
            "stream": false,
        });
        if !image_data.is_empty() {
            body["image_data"] = json!(image_data);
        }

        let resp = self
            .http
            .post(&url)
            .timeout(self.decision_timeout)
            .json(&body)
            .send()
            .await
            .context("SGLang /generate prefill-warm request failed")?;

        let status = resp.status();
        if !status.is_success() {
            let err_text = resp.text().await.unwrap_or_default();
            guard.mark_completed();
            return Err(anyhow!("SGLang prefill-warm HTTP {status}: {err_text}"));
        }

        let val: Value = resp
            .json()
            .await
            .context("failed to parse SGLang prefill-warm JSON response")?;
        guard.mark_completed();

        let meta = val.get("meta_info");
        let prompt_tokens = meta
            .and_then(|m| m.get("prompt_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let cached_tokens = meta
            .and_then(|m| m.get("cached_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;

        Ok(WarmResult {
            rid,
            warm_ms: t0.elapsed().as_secs_f64() * 1000.0,
            prompt_tokens,
            cached_tokens,
        })
    }

    /// Stage B: Streaming decision generation via native `POST /generate (stream=true)`.
    pub async fn generate_stream(
        &self,
        rid: String,
        input_ids: Vec<u32>,
        image_data: Vec<String>,
        profile: &SamplingProfile,
        override_max_tokens: Option<u32>,
    ) -> Result<GenerateResult> {
        let mut guard = InFlightGuard::new(rid.clone(), self.clone());
        let t0 = Instant::now();
        let url = format!("{}/generate", self.base_url);

        let max_new_tokens = override_max_tokens.unwrap_or(profile.max_new_tokens);
        let mut body = json!({
            "rid": rid,
            "input_ids": input_ids,
            "sampling_params": {
                "max_new_tokens": max_new_tokens,
                "temperature": profile.temperature,
                "top_p": profile.top_p,
                "top_k": profile.top_k,
                "presence_penalty": profile.presence_penalty,
            },
            "stream": true,
        });
        if !image_data.is_empty() {
            body["image_data"] = json!(image_data);
        }

        let resp = self
            .http
            .post(&url)
            .timeout(self.decision_timeout)
            .json(&body)
            .send()
            .await
            .context("SGLang /generate stream request failed")?;

        let status = resp.status();
        if !status.is_success() {
            let err_text = resp.text().await.unwrap_or_default();
            guard.mark_completed();
            return Err(anyhow!("SGLang /generate HTTP {status}: {err_text}"));
        }

        let mut sse = resp.bytes_stream().eventsource();
        let mut ttft_ms: Option<f64> = None;
        let mut full_text = String::new();
        let mut prompt_tokens = 0usize;
        let mut cached_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut finish_reason: Option<String> = None;

        while let Some(item) = sse.next().await {
            let ev = item.map_err(|e| anyhow!("SGLang SSE stream error: {e}"))?;
            let data = ev.data.trim();
            if data.is_empty() || data == "[DONE]" {
                break;
            }
            if let Ok(parsed) = serde_json::from_str::<Value>(data) {
                if let Some(txt) = parsed.get("text").and_then(Value::as_str) {
                    if !txt.is_empty() && ttft_ms.is_none() {
                        ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                    }
                    // SGLang /generate SSE emits cumulative `text` in each chunk
                    full_text = txt.to_string();
                }
                if let Some(meta) = parsed.get("meta_info") {
                    if let Some(v) = meta.get("prompt_tokens").and_then(Value::as_u64) {
                        prompt_tokens = v as usize;
                    }
                    if let Some(v) = meta.get("cached_tokens").and_then(Value::as_u64) {
                        cached_tokens = v as usize;
                    }
                    if let Some(v) = meta.get("completion_tokens").and_then(Value::as_u64) {
                        completion_tokens = v as usize;
                    }
                    if let Some(fr) = meta.get("finish_reason") {
                        if let Some(s) = fr.as_str() {
                            finish_reason = Some(s.to_string());
                        } else if let Some(t) = fr.get("type").and_then(Value::as_str) {
                            finish_reason = Some(t.to_string());
                        }
                    }
                }
            }
        }

        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        guard.mark_completed();

        Ok(GenerateResult {
            rid,
            text: full_text,
            ttft_ms: ttft_ms.unwrap_or(total_ms),
            total_ms,
            prompt_tokens,
            cached_tokens,
            completion_tokens,
            finish_reason,
        })
    }

    /// Abort an in-flight SGLang request (`POST /abort_request`) with 500ms timeout and 1 retry.
    pub async fn abort_request(&self, rid: &str) -> Result<AbortResponse> {
        let url = format!("{}/abort_request", self.base_url);
        let t0 = Instant::now();
        let mut last_err = None;

        for attempt in 0..2 {
            let res = self
                .http
                .post(&url)
                .timeout(self.abort_timeout)
                .json(&json!({ "rid": rid }))
                .send()
                .await;
            match res {
                Ok(resp) => {
                    return Ok(AbortResponse {
                        rid: rid.to_string(),
                        status_code: resp.status().as_u16(),
                        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    });
                }
                Err(err) => {
                    last_err = Some(err);
                    if attempt == 0 {
                        tokio::time::sleep(Duration::from_millis(15)).await;
                    }
                }
            }
        }

        Err(anyhow!(
            "abort_request for rid '{rid}' failed after 2 attempts: {}",
            last_err.unwrap()
        ))
    }

    /// Probe `:8001/health` for the background health collector.
    pub async fn probe_health(&self, timeout: Duration) -> Result<f64> {
        let url = format!("{}/health", self.base_url);
        let t0 = Instant::now();
        let resp = self.http.get(&url).timeout(timeout).send().await?;
        if !resp.status().is_success() {
            return Err(anyhow!("upstream /health returned HTTP {}", resp.status()));
        }
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }
}
