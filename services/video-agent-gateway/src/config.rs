use std::collections::HashMap;
use std::fs;
use std::net::IpAddr;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use ipnet::IpNet;
use serde::{Deserialize, Serialize};
use url::Url;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GatewayConfig {
    #[serde(default = "default_bind_addr")]
    pub bind_addr: String,

    #[serde(default = "default_upstream_url")]
    pub upstream_url: String,

    #[serde(default = "default_allowed_upstream_hosts")]
    pub allowed_upstream_hosts: Vec<String>,

    #[serde(default)]
    pub auth: AuthConfig,

    #[serde(default)]
    pub tokenizer: TokenizerConfig,

    #[serde(default)]
    pub shm: ShmConfig,

    #[serde(default)]
    pub microbatch: MicroBatchConfig,

    #[serde(default)]
    pub epoch: EpochConfig,

    #[serde(default)]
    pub scheduler: SchedulerConfig,

    #[serde(default)]
    pub profiles: ProfilesConfig,

    #[serde(default)]
    pub health: HealthConfig,

    #[serde(default)]
    pub audit: AuditConfig,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AuthConfig {
    /// Optional path to a 0600 file containing the Bearer token.
    /// Overridden by `GATEWAY_BEARER_TOKEN` environment variable when set.
    #[serde(default)]
    pub token_file: Option<PathBuf>,

    /// Environment variable name for the Bearer token.
    #[serde(default = "default_token_env")]
    pub token_env: String,

    /// Allowed client CIDR ranges (LAN / loopback whitelist).
    #[serde(default = "default_allowed_cidrs")]
    pub allowed_cidrs: Vec<IpNet>,

    /// Whether GET /healthz also requires Bearer token (CIDR whitelist always applies).
    #[serde(default)]
    pub healthz_require_auth: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TokenizerConfig {
    #[serde(default = "default_tiktoken_path")]
    pub tiktoken_model_path: PathBuf,

    #[serde(default = "default_tokenizer_config_path")]
    pub tokenizer_config_path: PathBuf,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ShmConfig {
    #[serde(default = "default_shm_dir")]
    pub base_dir: PathBuf,

    /// Hard quota in bytes (default 8 GiB).
    #[serde(default = "default_shm_quota_bytes")]
    pub quota_bytes: u64,

    /// Warning threshold fraction (default 0.85 -> ~6.8 GiB).
    #[serde(default = "default_shm_warn_ratio")]
    pub warning_ratio: f64,

    /// Inactive session TTL in seconds before /dev/shm frame directory is reaped.
    #[serde(default = "default_shm_ttl_secs")]
    pub inactive_ttl_secs: u64,

    /// JPEG re-encode quality (1-100).
    #[serde(default = "default_jpeg_quality")]
    pub jpeg_quality: u8,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MicroBatchConfig {
    /// Flush micro-batch when accumulated frames reach this count.
    #[serde(default = "default_mb_max_frames")]
    pub max_frames: usize,

    /// Flush micro-batch after this time window in milliseconds.
    #[serde(default = "default_mb_window_ms")]
    pub window_ms: u64,

    /// Minimum grayscale MSE (0..65025) to treat a frame as visually changed.
    #[serde(default = "default_mse_threshold")]
    pub grayscale_mse_threshold: f32,

    /// Minimum translation change (meters) to bypass static-frame dedup.
    #[serde(default = "default_pose_dist_m")]
    pub min_pose_delta_m: f32,

    /// Minimum yaw change (degrees) to bypass static-frame dedup.
    #[serde(default = "default_pose_yaw_deg")]
    pub min_yaw_delta_deg: f32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct EpochConfig {
    #[serde(default = "default_epoch_token_watermark")]
    pub token_watermark: usize,

    #[serde(default = "default_epoch_step_watermark")]
    pub step_watermark: usize,

    #[serde(default = "default_epoch_frame_watermark")]
    pub frame_watermark: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SchedulerConfig {
    /// If an in-flight prefill-warm has been running for less than this threshold (ms),
    /// wait for it to finish so its GDN checkpoint lands; otherwise abort & preempt.
    #[serde(default = "default_warm_wait_threshold_ms")]
    pub warm_wait_threshold_ms: u64,

    /// Upper bound for waiting on an in-flight prefill-warm (ms).
    #[serde(default = "default_warm_max_wait_ms")]
    pub warm_max_wait_ms: u64,

    /// Timeout for decision /generate requests (ms).
    #[serde(default = "default_decision_timeout_ms")]
    pub decision_timeout_ms: u64,

    /// Timeout for /abort_request calls (ms).
    #[serde(default = "default_abort_timeout_ms")]
    pub abort_timeout_ms: u64,

    /// Watch-While-Acting check interval (ms).
    #[serde(default = "default_watch_interval_ms")]
    pub watch_interval_ms: u64,

    /// Number of consecutive failed tool results before auto-upgrading reasoning_effort to low.
    #[serde(default = "default_auto_low_after_failures")]
    pub auto_low_after_failures: u32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ProfilesConfig {
    #[serde(default = "default_system_prompt_path")]
    pub system_prompt_path: PathBuf,

    #[serde(default = "default_epoch_summary_prompt_path")]
    pub epoch_summary_prompt_path: PathBuf,

    #[serde(default = "default_sampling_profiles_path")]
    pub sampling_profiles_path: PathBuf,

    #[serde(default = "default_robot_tools_path")]
    pub robot_tools_path: PathBuf,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct HealthConfig {
    #[serde(default = "default_health_interval_ms")]
    pub poll_interval_ms: u64,

    #[serde(default = "default_health_timeout_ms")]
    pub upstream_timeout_ms: u64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AuditConfig {
    #[serde(default = "default_audit_dir")]
    pub log_dir: PathBuf,

    #[serde(default = "default_audit_channel_capacity")]
    pub channel_capacity: usize,

    #[serde(default = "default_audit_enabled")]
    pub enabled: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SamplingProfile {
    pub reasoning_effort: String,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub presence_penalty: f32,
    pub max_new_tokens: u32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SamplingProfilesFile {
    pub profiles: HashMap<String, SamplingProfile>,
}

impl Default for SamplingProfilesFile {
    fn default() -> Self {
        let mut profiles = HashMap::new();
        profiles.insert(
            "off".to_string(),
            SamplingProfile {
                reasoning_effort: "off".to_string(),
                temperature: 0.2,
                top_p: 0.80,
                top_k: 20,
                presence_penalty: 1.2,
                max_new_tokens: 256,
            },
        );
        profiles.insert(
            "low".to_string(),
            SamplingProfile {
                reasoning_effort: "low".to_string(),
                temperature: 1.0,
                top_p: 0.95,
                top_k: 20,
                presence_penalty: 0.0,
                max_new_tokens: 768,
            },
        );
        profiles.insert(
            "high".to_string(),
            SamplingProfile {
                reasoning_effort: "high".to_string(),
                temperature: 1.0,
                top_p: 0.95,
                top_k: 20,
                presence_penalty: 0.0,
                max_new_tokens: 2048,
            },
        );
        profiles.insert(
            "watch".to_string(),
            SamplingProfile {
                reasoning_effort: "off".to_string(),
                temperature: 0.1,
                top_p: 0.80,
                top_k: 20,
                presence_penalty: 0.0,
                max_new_tokens: 64,
            },
        );
        profiles.insert(
            "epoch_summary".to_string(),
            SamplingProfile {
                reasoning_effort: "off".to_string(),
                temperature: 0.2,
                top_p: 0.80,
                top_k: 20,
                presence_penalty: 0.5,
                max_new_tokens: 384,
            },
        );
        Self { profiles }
    }
}

impl Default for AuthConfig {
    fn default() -> Self {
        Self {
            token_file: None,
            token_env: default_token_env(),
            allowed_cidrs: default_allowed_cidrs(),
            healthz_require_auth: false,
        }
    }
}

impl Default for TokenizerConfig {
    fn default() -> Self {
        Self {
            tiktoken_model_path: default_tiktoken_path(),
            tokenizer_config_path: default_tokenizer_config_path(),
        }
    }
}

impl Default for ShmConfig {
    fn default() -> Self {
        Self {
            base_dir: default_shm_dir(),
            quota_bytes: default_shm_quota_bytes(),
            warning_ratio: default_shm_warn_ratio(),
            inactive_ttl_secs: default_shm_ttl_secs(),
            jpeg_quality: default_jpeg_quality(),
        }
    }
}

impl Default for MicroBatchConfig {
    fn default() -> Self {
        Self {
            max_frames: default_mb_max_frames(),
            window_ms: default_mb_window_ms(),
            grayscale_mse_threshold: default_mse_threshold(),
            min_pose_delta_m: default_pose_dist_m(),
            min_yaw_delta_deg: default_pose_yaw_deg(),
        }
    }
}

impl Default for EpochConfig {
    fn default() -> Self {
        Self {
            token_watermark: default_epoch_token_watermark(),
            step_watermark: default_epoch_step_watermark(),
            frame_watermark: default_epoch_frame_watermark(),
        }
    }
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            warm_wait_threshold_ms: default_warm_wait_threshold_ms(),
            warm_max_wait_ms: default_warm_max_wait_ms(),
            decision_timeout_ms: default_decision_timeout_ms(),
            abort_timeout_ms: default_abort_timeout_ms(),
            watch_interval_ms: default_watch_interval_ms(),
            auto_low_after_failures: default_auto_low_after_failures(),
        }
    }
}

impl Default for ProfilesConfig {
    fn default() -> Self {
        Self {
            system_prompt_path: default_system_prompt_path(),
            epoch_summary_prompt_path: default_epoch_summary_prompt_path(),
            sampling_profiles_path: default_sampling_profiles_path(),
            robot_tools_path: default_robot_tools_path(),
        }
    }
}

impl Default for HealthConfig {
    fn default() -> Self {
        Self {
            poll_interval_ms: default_health_interval_ms(),
            upstream_timeout_ms: default_health_timeout_ms(),
        }
    }
}

impl Default for AuditConfig {
    fn default() -> Self {
        Self {
            log_dir: default_audit_dir(),
            channel_capacity: default_audit_channel_capacity(),
            enabled: default_audit_enabled(),
        }
    }
}

impl Default for GatewayConfig {
    fn default() -> Self {
        Self {
            bind_addr: default_bind_addr(),
            upstream_url: default_upstream_url(),
            allowed_upstream_hosts: default_allowed_upstream_hosts(),
            auth: AuthConfig::default(),
            tokenizer: TokenizerConfig::default(),
            shm: ShmConfig::default(),
            microbatch: MicroBatchConfig::default(),
            epoch: EpochConfig::default(),
            scheduler: SchedulerConfig::default(),
            profiles: ProfilesConfig::default(),
            health: HealthConfig::default(),
            audit: AuditConfig::default(),
        }
    }
}

impl GatewayConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read gateway config: {}", path.display()))?;
        let cfg: Self = serde_yaml::from_str(&raw)
            .with_context(|| format!("failed to parse gateway YAML: {}", path.display()))?;
        cfg.validate_upstream_url()?;
        Ok(cfg)
    }

    /// Enforce that the upstream SGLang URL only targets loopback or a controlled Docker internal service host.
    pub fn validate_upstream_url(&self) -> Result<()> {
        let parsed = Url::parse(&self.upstream_url)
            .with_context(|| format!("invalid upstream_url: {}", self.upstream_url))?;
        match parsed.scheme() {
            "http" | "https" => {}
            other => bail!("unsupported upstream_url scheme: {other}"),
        }
        let host = parsed
            .host_str()
            .ok_or_else(|| anyhow::anyhow!("upstream_url missing host"))?;
        let is_loopback = host.eq_ignore_ascii_case("localhost")
            || host
                .trim_matches(['[', ']'])
                .parse::<IpAddr>()
                .map(|ip| ip.is_loopback())
                .unwrap_or(false);
        let is_allowed_service = self
            .allowed_upstream_hosts
            .iter()
            .any(|allowed| allowed.eq_ignore_ascii_case(host));

        if !is_loopback && !is_allowed_service {
            bail!(
                "upstream_url host '{host}' is not allowed; only loopback or configured internal Docker service names ({:?}) are permitted",
                self.allowed_upstream_hosts
            );
        }
        Ok(())
    }

    /// Resolve Bearer token strictly from environment variable or a 0600-permission token file.
    pub fn resolve_bearer_token(&self) -> Result<String> {
        if let Ok(env_val) = std::env::var(&self.auth.token_env) {
            let trimmed = env_val.trim();
            if !trimmed.is_empty() {
                return Ok(trimmed.to_string());
            }
        }
        if let Some(ref path) = self.auth.token_file {
            return read_secret_file_0600(path);
        }
        bail!(
            "no bearer token configured: set environment variable '{}' or configure auth.token_file (0600)",
            self.auth.token_env
        )
    }
}

/// Read a secret token file while strictly enforcing Unix 0600 permissions (no group/world permissions).
pub fn read_secret_file_0600(path: &Path) -> Result<String> {
    let meta = fs::metadata(path)
        .with_context(|| format!("failed to stat token file: {}", path.display()))?;
    let mode = meta.permissions().mode() & 0o777;
    if (mode & 0o177) != 0 {
        bail!(
            "insecure permissions {:04o} on token file '{}': must be 0600 (or 0400)",
            mode,
            path.display()
        );
    }
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read token file: {}", path.display()))?;
    let token = raw.trim().to_string();
    if token.is_empty() {
        bail!("token file '{}' is empty", path.display());
    }
    Ok(token)
}

fn default_bind_addr() -> String {
    "0.0.0.0:8080".to_string()
}

fn default_upstream_url() -> String {
    "http://127.0.0.1:8001".to_string()
}

fn default_allowed_upstream_hosts() -> Vec<String> {
    vec![
        "127.0.0.1".to_string(),
        "localhost".to_string(),
        "::1".to_string(),
        "sglang-qwen4".to_string(),
    ]
}

fn default_token_env() -> String {
    "GATEWAY_BEARER_TOKEN".to_string()
}

fn default_allowed_cidrs() -> Vec<IpNet> {
    vec![
        "127.0.0.0/8".parse().unwrap(),
        "::1/128".parse().unwrap(),
        "10.0.0.0/8".parse().unwrap(),
        "172.16.0.0/12".parse().unwrap(),
        "192.168.0.0/16".parse().unwrap(),
    ]
}

fn default_tiktoken_path() -> PathBuf {
    PathBuf::from("/data/kk/models/Qwen/Qwen4-35B-A3B-FP8/tiktoken.model")
}

fn default_tokenizer_config_path() -> PathBuf {
    PathBuf::from("/data/kk/models/Qwen/Qwen4-35B-A3B-FP8/tokenizer_config.json")
}

fn default_shm_dir() -> PathBuf {
    PathBuf::from("/dev/shm/embodied_dive")
}

fn default_shm_quota_bytes() -> u64 {
    8 * 1024 * 1024 * 1024 // 8 GiB
}

fn default_shm_warn_ratio() -> f64 {
    0.85
}

fn default_shm_ttl_secs() -> u64 {
    300
}

fn default_jpeg_quality() -> u8 {
    85
}

fn default_mb_max_frames() -> usize {
    2
}

fn default_mb_window_ms() -> u64 {
    350
}

fn default_mse_threshold() -> f32 {
    12.0
}

fn default_pose_dist_m() -> f32 {
    0.03
}

fn default_pose_yaw_deg() -> f32 {
    2.0
}

fn default_epoch_token_watermark() -> usize {
    20_000
}

fn default_epoch_step_watermark() -> usize {
    25
}

fn default_epoch_frame_watermark() -> usize {
    50
}

fn default_warm_wait_threshold_ms() -> u64 {
    250
}

fn default_warm_max_wait_ms() -> u64 {
    450
}

fn default_decision_timeout_ms() -> u64 {
    30_000
}

fn default_abort_timeout_ms() -> u64 {
    500
}

fn default_watch_interval_ms() -> u64 {
    900
}

fn default_auto_low_after_failures() -> u32 {
    2
}

fn default_system_prompt_path() -> PathBuf {
    PathBuf::from("profiles/qwen4-video/system_prompt.md")
}

fn default_epoch_summary_prompt_path() -> PathBuf {
    PathBuf::from("profiles/qwen4-video/epoch_summary_prompt.md")
}

fn default_sampling_profiles_path() -> PathBuf {
    PathBuf::from("profiles/qwen4-video/sampling_profiles.yaml")
}

fn default_robot_tools_path() -> PathBuf {
    PathBuf::from("contracts/schemas/robot-tools.v1.json")
}

fn default_health_interval_ms() -> u64 {
    2_000
}

fn default_health_timeout_ms() -> u64 {
    1_500
}

fn default_audit_dir() -> PathBuf {
    PathBuf::from("/var/log/embodied_dive/gateway")
}

fn default_audit_channel_capacity() -> usize {
    4096
}

fn default_audit_enabled() -> bool {
    true
}
