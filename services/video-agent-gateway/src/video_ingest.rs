//! SIMD JPEG decoding, resizing (`384x288` / `512x384` / `640x480`), grayscale thumbnail
//! extraction for frame-diffing, and `/dev/shm/embodied_dive` quota + TTL management.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use dashmap::DashMap;
use fast_image_resize::images::Image as FirImage;
use fast_image_resize::{PixelType, ResizeAlg, ResizeOptions, Resizer};
use image::codecs::jpeg::JpegEncoder;
use image::ColorType;
use zune_jpeg::JpegDecoder;

use crate::config::ShmConfig;
use crate::protocol::{ResolutionProfile, VideoFrameHeader};

/// Thumbnail dimensions used for ultra-fast grayscale MSE frame-diffing.
pub const DIFF_THUMB_W: u32 = 64;
pub const DIFF_THUMB_H: u32 = 48;

#[derive(Debug, Clone)]
pub struct DecodedFrameMeta {
    pub header: VideoFrameHeader,
    pub target_width: u32,
    pub target_height: u32,
    pub gray_thumb: Vec<u8>,
    pub encoded_jpeg: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct StoredFrame {
    pub path: PathBuf,
    pub bytes: u64,
    pub header: VideoFrameHeader,
    pub epoch_id: u32,
    pub seq: u64,
}

#[derive(Debug)]
struct SessionShmEntry {
    bytes: u64,
    active: bool,
    last_touch: Instant,
}

pub struct VideoIngestManager {
    config: ShmConfig,
    used_bytes: AtomicU64,
    shm_warning: AtomicBool,
    total_frames_ingested: AtomicU64,
    sessions: DashMap<String, SessionShmEntry>,
}

impl VideoIngestManager {
    pub fn new(config: ShmConfig) -> Result<Arc<Self>> {
        fs::create_dir_all(&config.base_dir).with_context(|| {
            format!(
                "failed to create /dev/shm frame directory: {}",
                config.base_dir.display()
            )
        })?;

        let mgr = Arc::new(Self {
            config,
            used_bytes: AtomicU64::new(0),
            shm_warning: AtomicBool::new(false),
            total_frames_ingested: AtomicU64::new(0),
            sessions: DashMap::new(),
        });
        mgr.reconcile_disk_usage();
        Ok(mgr)
    }

    pub fn base_dir(&self) -> &Path {
        &self.config.base_dir
    }

    pub fn quota_bytes(&self) -> u64 {
        self.config.quota_bytes
    }

    pub fn used_bytes(&self) -> u64 {
        self.used_bytes.load(Ordering::Relaxed)
    }

    pub fn shm_warning(&self) -> bool {
        self.shm_warning.load(Ordering::Relaxed)
    }

    pub fn total_frames_ingested(&self) -> u64 {
        self.total_frames_ingested.load(Ordering::Relaxed)
    }

    /// Spawn periodic TTL cleanup task for inactive session directories.
    pub fn spawn_ttl_cleaner(self: &Arc<Self>) -> tokio::task::JoinHandle<()> {
        let mgr = Arc::clone(self);
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(15));
            loop {
                interval.tick().await;
                mgr.reap_expired_inactive();
            }
        })
    }

    pub fn register_session(&self, session_id: &str) -> Result<PathBuf> {
        let safe_id = sanitize_session_id(session_id);
        let dir = self.config.base_dir.join(&safe_id);
        fs::create_dir_all(&dir)?;
        self.sessions
            .entry(safe_id)
            .and_modify(|e| {
                e.active = true;
                e.last_touch = Instant::now();
            })
            .or_insert_with(|| SessionShmEntry {
                bytes: 0,
                active: true,
                last_touch: Instant::now(),
            });
        Ok(dir)
    }

    pub fn mark_session_inactive(&self, session_id: &str) {
        let safe_id = sanitize_session_id(session_id);
        if let Some(mut entry) = self.sessions.get_mut(&safe_id) {
            entry.active = false;
            entry.last_touch = Instant::now();
        }
    }

    /// Decode JPEG via zune-jpeg SIMD, compute 64x48 grayscale thumbnail for frame-diffing,
    /// and resize to the requested profile using fast_image_resize inside `spawn_blocking`.
    pub async fn decode_and_resize(
        &self,
        header: VideoFrameHeader,
        jpeg_bytes: Vec<u8>,
        override_profile: Option<ResolutionProfile>,
    ) -> Result<DecodedFrameMeta> {
        let profile = override_profile.unwrap_or(header.profile);
        let quality = self.config.jpeg_quality;

        tokio::task::spawn_blocking(move || {
            decode_and_resize_sync(header, &jpeg_bytes, profile, quality)
        })
        .await
        .context("SIMD decode/resize task panicked")?
    }

    /// Write a processed frame JPEG into `/dev/shm/embodied_dive/<session_id>/e{epoch}_f{seq}.jpg`.
    pub async fn persist_frame(
        self: &Arc<Self>,
        session_id: &str,
        epoch_id: u32,
        seq: u64,
        meta: DecodedFrameMeta,
    ) -> Result<StoredFrame> {
        let safe_id = sanitize_session_id(session_id);
        let dir = self.register_session(&safe_id)?;
        let frame_size = meta.encoded_jpeg.len() as u64;

        // Enforce quota before writing; evict oldest inactive sessions if needed.
        self.ensure_quota_headroom(frame_size);

        let filename = format!("e{epoch_id:03}_f{seq:06}.jpg");
        let path = dir.join(filename);
        let bytes_to_write = meta.encoded_jpeg;
        let path_clone = path.clone();

        tokio::task::spawn_blocking(move || fs::write(&path_clone, &bytes_to_write))
            .await
            .context("shm frame write task panicked")?
            .with_context(|| format!("failed to write frame to {}", path.display()))?;

        let new_total = self.used_bytes.fetch_add(frame_size, Ordering::SeqCst) + frame_size;
        self.total_frames_ingested.fetch_add(1, Ordering::Relaxed);
        if let Some(mut entry) = self.sessions.get_mut(&safe_id) {
            entry.bytes = entry.bytes.saturating_add(frame_size);
            entry.last_touch = Instant::now();
        }
        self.update_warning_flag(new_total);

        Ok(StoredFrame {
            path,
            bytes: frame_size,
            header: meta.header,
            epoch_id,
            seq,
        })
    }

    /// Delete specific frame files (e.g., during Epoch Rollover) and update quota accounting.
    pub fn cleanup_frames(&self, session_id: &str, paths: &[PathBuf]) -> usize {
        let safe_id = sanitize_session_id(session_id);
        let mut removed = 0usize;
        let mut freed_bytes = 0u64;
        for p in paths {
            if let Ok(meta) = fs::metadata(p) {
                if fs::remove_file(p).is_ok() {
                    removed += 1;
                    freed_bytes = freed_bytes.saturating_add(meta.len());
                }
            }
        }
        if freed_bytes > 0 {
            let prev = self.used_bytes.fetch_sub(
                freed_bytes.min(self.used_bytes.load(Ordering::SeqCst)),
                Ordering::SeqCst,
            );
            let new_total = prev.saturating_sub(freed_bytes);
            if let Some(mut entry) = self.sessions.get_mut(&safe_id) {
                entry.bytes = entry.bytes.saturating_sub(freed_bytes);
            }
            self.update_warning_flag(new_total);
        }
        removed
    }

    /// Remove an entire session's `/dev/shm` frame directory immediately.
    pub fn cleanup_session_dir(&self, session_id: &str) -> usize {
        let safe_id = sanitize_session_id(session_id);
        let dir = self.config.base_dir.join(&safe_id);
        let (files_removed, freed_bytes) = remove_dir_and_count(&dir);
        self.sessions.remove(&safe_id);
        if freed_bytes > 0 {
            let cur = self.used_bytes.load(Ordering::SeqCst);
            let new_total = cur.saturating_sub(freed_bytes);
            self.used_bytes.store(new_total, Ordering::SeqCst);
            self.update_warning_flag(new_total);
        }
        files_removed
    }

    fn ensure_quota_headroom(&self, incoming_bytes: u64) {
        let quota = self.config.quota_bytes;
        if self.used_bytes.load(Ordering::Relaxed) + incoming_bytes <= quota {
            return;
        }
        // Evict oldest inactive sessions until under quota
        let mut candidates: Vec<(String, Instant)> = self
            .sessions
            .iter()
            .filter(|e| !e.active)
            .map(|e| (e.key().clone(), e.last_touch))
            .collect();
        candidates.sort_by_key(|(_, ts)| *ts);

        for (sid, _) in candidates {
            if self.used_bytes.load(Ordering::Relaxed) + incoming_bytes <= quota {
                break;
            }
            let removed = self.cleanup_session_dir(&sid);
            tracing::warn!(
                session_id = %sid,
                removed_files = removed,
                "evicted inactive /dev/shm session directory to stay within quota"
            );
        }
        self.update_warning_flag(self.used_bytes.load(Ordering::Relaxed));
    }

    pub fn reap_expired_inactive(&self) -> usize {
        let ttl = Duration::from_secs(self.config.inactive_ttl_secs);
        let now = Instant::now();
        let expired: Vec<String> = self
            .sessions
            .iter()
            .filter(|e| !e.active && now.duration_since(e.last_touch) >= ttl)
            .map(|e| e.key().clone())
            .collect();

        let mut total_removed = 0;
        for sid in expired {
            total_removed += self.cleanup_session_dir(&sid);
        }
        total_removed
    }

    fn update_warning_flag(&self, used: u64) {
        let warn_limit = (self.config.quota_bytes as f64 * self.config.warning_ratio) as u64;
        self.shm_warning
            .store(used >= warn_limit, Ordering::Relaxed);
    }

    fn reconcile_disk_usage(&self) {
        let mut total = 0u64;
        if let Ok(entries) = fs::read_dir(&self.config.base_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    let bytes = dir_size_bytes(&path);
                    total = total.saturating_add(bytes);
                    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                        self.sessions.insert(
                            name.to_string(),
                            SessionShmEntry {
                                bytes,
                                active: false,
                                last_touch: Instant::now(),
                            },
                        );
                    }
                }
            }
        }
        self.used_bytes.store(total, Ordering::SeqCst);
        self.update_warning_flag(total);
    }
}

fn decode_and_resize_sync(
    header: VideoFrameHeader,
    jpeg_bytes: &[u8],
    profile: ResolutionProfile,
    jpeg_quality: u8,
) -> Result<DecodedFrameMeta> {
    let mut decoder = JpegDecoder::new(jpeg_bytes);
    let rgb = decoder
        .decode()
        .map_err(|e| anyhow::anyhow!("zune-jpeg decode failed: {e:?}"))?;
    let info = decoder
        .info()
        .ok_or_else(|| anyhow::anyhow!("zune-jpeg missing image info"))?;
    let src_w = info.width as u32;
    let src_h = info.height as u32;
    if src_w == 0 || src_h == 0 {
        bail!("decoded JPEG has zero dimensions");
    }

    // Ensure 3-channel RGB buffer
    let rgb_buf = match rgb.len() {
        len if len == (src_w * src_h * 3) as usize => rgb,
        len if len == (src_w * src_h) as usize => {
            // Grayscale -> expand to RGB
            let mut expanded = Vec::with_capacity(len * 3);
            for g in rgb {
                expanded.extend_from_slice(&[g, g, g]);
            }
            expanded
        }
        other => bail!(
            "unexpected decoded pixel buffer size {other} for {}x{}",
            src_w,
            src_h
        ),
    };

    let src_img = FirImage::from_vec_u8(src_w, src_h, rgb_buf, PixelType::U8x3)
        .context("failed to wrap decoded RGB buffer")?;
    let mut resizer = Resizer::new();

    // 1. Produce 64x48 thumbnail for ultra-fast grayscale MSE frame-diffing
    let mut thumb_img = FirImage::new(DIFF_THUMB_W, DIFF_THUMB_H, PixelType::U8x3);
    resizer
        .resize(
            &src_img,
            &mut thumb_img,
            &ResizeOptions::new().resize_alg(ResizeAlg::Nearest),
        )
        .context("failed to resize diff thumbnail")?;
    let gray_thumb: Vec<u8> = thumb_img
        .buffer()
        .as_chunks::<3>()
        .0
        .iter()
        .map(|px| ((77u32 * px[0] as u32 + 150u32 * px[1] as u32 + 29u32 * px[2] as u32) >> 8) as u8)
        .collect();

    // 2. Resize to target profile dimensions (skip re-encode if already exact match)
    let (target_w, target_h) = profile.dimensions();
    let encoded_jpeg = if src_w == target_w && src_h == target_h {
        jpeg_bytes.to_vec()
    } else {
        let mut dst_img = FirImage::new(target_w, target_h, PixelType::U8x3);
        resizer
            .resize(
                &src_img,
                &mut dst_img,
                &ResizeOptions::new()
                    .resize_alg(ResizeAlg::Convolution(fast_image_resize::FilterType::Bilinear)),
            )
            .context("failed to SIMD-resize video frame")?;
        let mut out = Vec::with_capacity(32 * 1024);
        let mut enc = JpegEncoder::new_with_quality(&mut out, jpeg_quality);
        enc.encode(dst_img.buffer(), target_w, target_h, ColorType::Rgb8.into())
            .context("failed to re-encode resized JPEG")?;
        out
    };

    Ok(DecodedFrameMeta {
        header,
        target_width: target_w,
        target_height: target_h,
        gray_thumb,
        encoded_jpeg,
    })
}

pub fn sanitize_session_id(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "default_session".to_string()
    } else {
        cleaned
    }
}

fn dir_size_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            if let Ok(meta) = entry.metadata() {
                if meta.is_file() {
                    total = total.saturating_add(meta.len());
                }
            }
        }
    }
    total
}

fn remove_dir_and_count(dir: &Path) -> (usize, u64) {
    let mut count = 0usize;
    let mut freed = 0u64;
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if let Ok(meta) = entry.metadata() {
                if meta.is_file() && fs::remove_file(&p).is_ok() {
                    count += 1;
                    freed = freed.saturating_add(meta.len());
                }
            }
        }
    }
    let _ = fs::remove_dir_all(dir);
    (count, freed)
}
