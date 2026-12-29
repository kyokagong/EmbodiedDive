use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::Parser;
use serde_json::Value;
use tokio::net::TcpListener;
use tracing_subscriber::EnvFilter;

use video_agent_gateway::audit::AuditLogger;
use video_agent_gateway::auth::AuthState;
use video_agent_gateway::config::{GatewayConfig, SamplingProfilesFile};
use video_agent_gateway::health_collector::HealthCollector;
use video_agent_gateway::prefill_scheduler::{SchedulerMetrics, SessionResources};
use video_agent_gateway::qwen4_codec::Qwen4Codec;
use video_agent_gateway::session_state::SessionRegistry;
use video_agent_gateway::sglang_client::SglangClient;
use video_agent_gateway::video_ingest::VideoIngestManager;
use video_agent_gateway::{build_router, AppState};

#[derive(Debug, Parser)]
#[command(
    name = "video-agent-gateway",
    about = "Pure-Rust streaming-video embodied agent gateway for 4x RTX 4090"
)]
struct Cli {
    /// Path to gateway YAML configuration file.
    #[arg(long, env = "GATEWAY_CONFIG")]
    config: Option<PathBuf>,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_target(true)
        .init();

    let cli = Cli::parse();
    let cfg = match cli.config {
        Some(ref path) => GatewayConfig::load(path)?,
        None => {
            let default_cfg = GatewayConfig::default();
            default_cfg.validate_upstream_url()?;
            default_cfg
        }
    };

    let bearer_token = cfg.resolve_bearer_token()?;

    tracing::info!(
        bind_addr = %cfg.bind_addr,
        upstream_url = %cfg.upstream_url,
        tiktoken = %cfg.tokenizer.tiktoken_model_path.display(),
        "initializing pure-Rust video-agent-gateway"
    );

    let codec = Arc::new(Qwen4Codec::load(
        &cfg.tokenizer.tiktoken_model_path,
        &cfg.tokenizer.tokenizer_config_path,
    )?);
    tracing::info!(
        vocab_size = codec.vocab_size(),
        eos_id = codec.eos_token_id,
        "loaded Qwen4 BPE codec cleanly"
    );

    let default_system_prompt = Arc::new(load_text_or_fallback(
        &cfg.profiles.system_prompt_path,
        "你是一个具身家庭服务机器人的实时视觉决策大脑。每次必须直接输出最合适的一个工具调用推进长程任务。",
    ));
    let epoch_summary_prompt = Arc::new(load_text_or_fallback(
        &cfg.profiles.epoch_summary_prompt_path,
        "请用150-250字总结已完成子目标、已确认物体坐标、当前手持状态与未完成子目标，禁止调用工具。",
    ));
    let sampling_profiles = Arc::new(load_sampling_profiles(&cfg.profiles.sampling_profiles_path));
    let default_tools = Arc::new(load_default_tools(&cfg.profiles.robot_tools_path)?);

    let audit = AuditLogger::spawn(
        cfg.audit.log_dir.clone(),
        cfg.audit.channel_capacity,
        cfg.audit.enabled,
    );
    let video_ingest = VideoIngestManager::new(cfg.shm.clone())?;
    let _ttl_handle = video_ingest.spawn_ttl_cleaner();

    let sglang = SglangClient::new(
        cfg.upstream_url.clone(),
        cfg.scheduler.decision_timeout_ms,
        cfg.scheduler.abort_timeout_ms,
    )?;
    let registry = SessionRegistry::new();
    let sched_metrics = SchedulerMetrics::new();

    let health = HealthCollector::new(
        cfg.health.clone(),
        sglang.clone(),
        Arc::clone(&registry),
        Arc::clone(&video_ingest),
        Arc::clone(&sched_metrics),
    );
    let _health_handle = health.spawn_background_loop();

    let auth = AuthState::new(
        bearer_token,
        cfg.auth.allowed_cidrs.clone(),
        cfg.auth.healthz_require_auth,
        audit.clone(),
    );

    let session_resources = SessionResources {
        codec,
        sglang,
        video_ingest,
        registry,
        audit,
        metrics: sched_metrics,
        default_system_prompt,
        epoch_summary_prompt,
        default_tools,
        sampling_profiles,
        microbatch_cfg: cfg.microbatch.clone(),
        epoch_cfg: cfg.epoch.clone(),
        scheduler_cfg: cfg.scheduler.clone(),
    };

    let app = build_router(AppState {
        session_resources,
        health,
        auth,
    });

    let addr: SocketAddr = cfg
        .bind_addr
        .parse()
        .with_context(|| format!("invalid bind_addr: {}", cfg.bind_addr))?;
    let listener = TcpListener::bind(addr)
        .await
        .with_context(|| format!("failed to bind {addr}"))?;

    tracing::info!(%addr, "video-agent-gateway listening");
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown_signal())
    .await
    .context("axum server exited with error")?;

    tracing::info!("video-agent-gateway shut down cleanly");
    Ok(())
}

fn load_text_or_fallback(path: &Path, fallback: &str) -> String {
    match fs::read_to_string(path) {
        Ok(s) if !s.trim().is_empty() => s.trim().to_string(),
        _ => {
            tracing::warn!(path = %path.display(), "profile text not found; using embedded fallback");
            fallback.to_string()
        }
    }
}

fn load_sampling_profiles(path: &Path) -> SamplingProfilesFile {
    match fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_yaml::from_str::<SamplingProfilesFile>(&s).ok())
    {
        Some(p) => p,
        None => {
            tracing::warn!(path = %path.display(), "sampling_profiles.yaml not found; using defaults");
            SamplingProfilesFile::default()
        }
    }
}

fn load_default_tools(path: &Path) -> Result<Vec<Value>> {
    match fs::read_to_string(path) {
        Ok(raw) => {
            let tools: Vec<Value> = serde_json::from_str(&raw).with_context(|| {
                format!("failed to parse robot tools JSON at {}", path.display())
            })?;
            Ok(tools)
        }
        Err(_) => {
            tracing::warn!(path = %path.display(), "default robot-tools.v1.json not found; starting with empty tool list");
            Ok(Vec::new())
        }
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sigterm) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sigterm.recv().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => tracing::info!("received SIGINT"),
        _ = terminate => tracing::info!("received SIGTERM"),
    }
}
