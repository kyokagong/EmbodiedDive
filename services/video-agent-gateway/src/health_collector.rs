//! Lock-free 2-second background telemetry collector for `GET /healthz`.
//!
//! Samples:
//! - 4x RTX 4090 GPUs via `nvml-wrapper` (direct C ABI, never forks `nvidia-smi`)
//! - Host RAM via `/proc/meminfo`
//! - `/dev/shm` capacity via `nix::sys::statvfs`
//! - Upstream SGLang `:8001/health`
//!
//! Publishes immutable snapshots into `ArcSwap<HealthSnapshot>` so `/healthz` reads in < 0.2 ms.

use std::ffi::OsStr;
use std::fs;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use arc_swap::ArcSwap;
use nix::sys::statvfs::statvfs;
use nvml_wrapper::Nvml;
use serde::{Deserialize, Serialize};

use crate::config::HealthConfig;
use crate::prefill_scheduler::SchedulerMetrics;
use crate::session_state::SessionRegistry;
use crate::sglang_client::SglangClient;
use crate::video_ingest::VideoIngestManager;

pub const HEALTH_SCHEMA_V1: &str = "embodied.server4090.health/v1";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthSnapshot {
    pub schema: String,
    pub status: String,
    pub timestamp_ms: u64,
    pub uptime_s: u64,
    pub backend_llm: BackendLlmHealth,
    pub gateway_sessions: GatewaySessionsHealth,
    pub gpus: Vec<GpuTelemetry>,
    pub host_ram: HostRamTelemetry,
    pub shm_tmpfs: ShmTmpfsTelemetry,
    pub warnings: HealthWarnings,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendLlmHealth {
    pub healthy: bool,
    pub url: String,
    pub latency_ms: Option<f64>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GatewaySessionsHealth {
    pub active_count: usize,
    pub in_flight_requests: usize,
    pub total_frames_ingested: u64,
    pub total_warm_calls: u64,
    pub total_decision_calls: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuTelemetry {
    pub index: u32,
    pub name: String,
    pub memory_used_mib: u64,
    pub memory_total_mib: u64,
    pub utilization_gpu_pct: u32,
    pub temperature_c: u32,
    pub power_w: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostRamTelemetry {
    pub total_mib: u64,
    pub available_mib: u64,
    pub used_mib: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShmTmpfsTelemetry {
    pub path: String,
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub gateway_used_bytes: u64,
    pub quota_bytes: u64,
    pub shm_warning: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthWarnings {
    pub shm_warning: bool,
    pub upstream_unavailable: bool,
    pub nvml_unavailable: bool,
}

pub struct HealthCollector {
    snapshot: Arc<ArcSwap<HealthSnapshot>>,
    started_at: Instant,
    cfg: HealthConfig,
    sglang: SglangClient,
    registry: Arc<SessionRegistry>,
    video_ingest: Arc<VideoIngestManager>,
    sched_metrics: Arc<SchedulerMetrics>,
}

impl HealthCollector {
    pub fn new(
        cfg: HealthConfig,
        sglang: SglangClient,
        registry: Arc<SessionRegistry>,
        video_ingest: Arc<VideoIngestManager>,
        sched_metrics: Arc<SchedulerMetrics>,
    ) -> Arc<Self> {
        let initial = HealthSnapshot {
            schema: HEALTH_SCHEMA_V1.to_string(),
            status: "degraded".to_string(),
            timestamp_ms: now_ms(),
            uptime_s: 0,
            backend_llm: BackendLlmHealth {
                healthy: false,
                url: sglang.base_url().to_string(),
                latency_ms: None,
                error: Some("initializing".to_string()),
            },
            gateway_sessions: GatewaySessionsHealth {
                active_count: 0,
                in_flight_requests: 0,
                total_frames_ingested: 0,
                total_warm_calls: 0,
                total_decision_calls: 0,
            },
            gpus: Vec::new(),
            host_ram: read_proc_meminfo(),
            shm_tmpfs: read_shm_stats(&video_ingest),
            warnings: HealthWarnings {
                shm_warning: false,
                upstream_unavailable: true,
                nvml_unavailable: false,
            },
        };

        Arc::new(Self {
            snapshot: Arc::new(ArcSwap::from_pointee(initial)),
            started_at: Instant::now(),
            cfg,
            sglang,
            registry,
            video_ingest,
            sched_metrics,
        })
    }

    /// Lock-free read of the latest cached health snapshot (< 0.2 ms).
    pub fn current_snapshot(&self) -> Arc<HealthSnapshot> {
        self.snapshot.load_full()
    }

    /// Perform one synchronous/async collection cycle and publish atomically.
    pub async fn collect_once(&self, nvml: Option<&Nvml>) {
        let probe_timeout = Duration::from_millis(self.cfg.upstream_timeout_ms);
        let backend_llm = match self.sglang.probe_health(probe_timeout).await {
            Ok(ms) => BackendLlmHealth {
                healthy: true,
                url: self.sglang.base_url().to_string(),
                latency_ms: Some((ms * 10.0).round() / 10.0),
                error: None,
            },
            Err(err) => BackendLlmHealth {
                healthy: false,
                url: self.sglang.base_url().to_string(),
                latency_ms: None,
                error: Some(err.to_string()),
            },
        };

        let (gpus, nvml_unavailable) = match nvml {
            Some(n) => (sample_gpus(n), false),
            None => (Vec::new(), true),
        };

        let host_ram = read_proc_meminfo();
        let shm_tmpfs = read_shm_stats(&self.video_ingest);
        let shm_warning = shm_tmpfs.shm_warning;
        let upstream_unavailable = !backend_llm.healthy;

        let status = if upstream_unavailable {
            "unhealthy"
        } else if shm_warning || nvml_unavailable {
            "degraded"
        } else {
            "ok"
        };

        let snap = HealthSnapshot {
            schema: HEALTH_SCHEMA_V1.to_string(),
            status: status.to_string(),
            timestamp_ms: now_ms(),
            uptime_s: self.started_at.elapsed().as_secs(),
            backend_llm,
            gateway_sessions: GatewaySessionsHealth {
                active_count: self.registry.active_count(),
                in_flight_requests: self.sglang.in_flight_count(),
                total_frames_ingested: self.video_ingest.total_frames_ingested(),
                total_warm_calls: self.sched_metrics.total_warm_calls.load(Ordering::Relaxed),
                total_decision_calls: self
                    .sched_metrics
                    .total_decision_calls
                    .load(Ordering::Relaxed),
            },
            gpus,
            host_ram,
            shm_tmpfs,
            warnings: HealthWarnings {
                shm_warning,
                upstream_unavailable,
                nvml_unavailable,
            },
        };

        self.snapshot.store(Arc::new(snap));
    }

    /// Start the 2-second background polling loop.
    pub fn spawn_background_loop(self: &Arc<Self>) -> tokio::task::JoinHandle<()> {
        let collector = Arc::clone(self);
        let interval_ms = self.cfg.poll_interval_ms.max(250);
        tokio::spawn(async move {
            let nvml = init_nvml();
            let mut ticker = tokio::time::interval(Duration::from_millis(interval_ms));
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                ticker.tick().await;
                collector.collect_once(nvml.as_ref()).await;
            }
        })
    }
}

fn init_nvml() -> Option<Nvml> {
    if let Ok(n) = Nvml::init() {
        return Some(n);
    }
    for candidate in [
        "libnvidia-ml.so.1",
        "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
        "/usr/lib64/libnvidia-ml.so.1",
    ] {
        if let Ok(n) = Nvml::builder().lib_path(OsStr::new(candidate)).init() {
            tracing::info!(lib = candidate, "initialized NVML via versioned library");
            return Some(n);
        }
    }
    tracing::warn!("NVML unavailable (expected in CPU-only CI/mock environments)");
    None
}

fn sample_gpus(nvml: &Nvml) -> Vec<GpuTelemetry> {
    let Ok(count) = nvml.device_count() else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(count as usize);
    for idx in 0..count {
        let Ok(dev) = nvml.device_by_index(idx) else {
            continue;
        };
        let name = dev.name().unwrap_or_else(|_| format!("GPU {idx}"));
        let mem = dev.memory_info().ok();
        let util = dev.utilization_rates().ok();
        let temp = dev
            .temperature(nvml_wrapper::enum_wrappers::device::TemperatureSensor::Gpu)
            .unwrap_or(0);
        let power_mw = dev.power_usage().unwrap_or(0);
        out.push(GpuTelemetry {
            index: idx,
            name,
            memory_used_mib: mem.as_ref().map(|m| m.used / (1024 * 1024)).unwrap_or(0),
            memory_total_mib: mem.as_ref().map(|m| m.total / (1024 * 1024)).unwrap_or(0),
            utilization_gpu_pct: util.map(|u| u.gpu).unwrap_or(0),
            temperature_c: temp,
            power_w: (power_mw as f64 / 100.0).round() / 10.0,
        });
    }
    out
}

fn read_proc_meminfo() -> HostRamTelemetry {
    let mut total_kb = 0u64;
    let mut avail_kb = 0u64;
    if let Ok(content) = fs::read_to_string("/proc/meminfo") {
        for line in content.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                total_kb = parse_meminfo_kb(rest);
            } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                avail_kb = parse_meminfo_kb(rest);
            }
        }
    }
    let total_mib = total_kb / 1024;
    let available_mib = avail_kb / 1024;
    HostRamTelemetry {
        total_mib,
        available_mib,
        used_mib: total_mib.saturating_sub(available_mib),
    }
}

fn parse_meminfo_kb(rest: &str) -> u64 {
    rest.split_whitespace()
        .next()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0)
}

fn read_shm_stats(video_ingest: &VideoIngestManager) -> ShmTmpfsTelemetry {
    let path = video_ingest.base_dir();
    let (total_bytes, available_bytes) = match statvfs(path) {
        Ok(st) => {
            let frsize = st.fragment_size();
            (
                st.blocks().saturating_mul(frsize),
                st.blocks_available().saturating_mul(frsize),
            )
        }
        Err(_) => (0, 0),
    };
    ShmTmpfsTelemetry {
        path: path.to_string_lossy().to_string(),
        total_bytes,
        available_bytes,
        gateway_used_bytes: video_ingest.used_bytes(),
        quota_bytes: video_ingest.quota_bytes(),
        shm_warning: video_ingest.shm_warning(),
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}
