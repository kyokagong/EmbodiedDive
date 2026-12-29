use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;

use axum::extract::{ConnectInfo, Request, State};
use axum::http::header::AUTHORIZATION;
use axum::http::StatusCode;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use ipnet::IpNet;
use subtle::ConstantTimeEq;

use crate::audit::{AuditEvent, AuditLogger};
use crate::protocol::ApiError;

#[derive(Clone)]
pub struct AuthState {
    expected_token: Arc<Vec<u8>>,
    allowed_cidrs: Arc<Vec<IpNet>>,
    healthz_require_auth: bool,
    audit: AuditLogger,
}

impl AuthState {
    pub fn new(
        token: String,
        allowed_cidrs: Vec<IpNet>,
        healthz_require_auth: bool,
        audit: AuditLogger,
    ) -> Self {
        Self {
            expected_token: Arc::new(token.into_bytes()),
            allowed_cidrs: Arc::new(allowed_cidrs),
            healthz_require_auth,
            audit,
        }
    }

    pub fn is_ip_allowed(&self, ip: IpAddr) -> bool {
        let normalized = match ip {
            IpAddr::V6(v6) => v6
                .to_ipv4_mapped()
                .map(IpAddr::V4)
                .unwrap_or(IpAddr::V6(v6)),
            v4 => v4,
        };
        self.allowed_cidrs.iter().any(|net| net.contains(&normalized))
    }

    pub fn verify_bearer_constant_time(&self, candidate: &str) -> bool {
        let a = candidate.as_bytes();
        let b = self.expected_token.as_slice();
        // Compare lengths in constant-time-safe way: subtle::ct_eq returns Choice(0) when lengths differ.
        bool::from(a.ct_eq(b))
    }
}

pub async fn auth_middleware(
    State(auth): State<AuthState>,
    req: Request,
    next: Next,
) -> Response {
    let method = req.method().to_string();
    let path = req.uri().path().to_string();
    let client_ip = req
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|ci| ci.0.ip());

    if let Some(ip) = client_ip {
        if !auth.is_ip_allowed(ip) {
            auth.audit.log_access(AuditEvent::access(
                &method,
                &path,
                &ip.to_string(),
                StatusCode::FORBIDDEN.as_u16(),
                "cidr_denied",
            ));
            return ApiError::forbidden("client IP is outside allowed LAN CIDR whitelist")
                .into_response();
        }
    }

    let require_token = if path == "/healthz" {
        auth.healthz_require_auth
    } else {
        true
    };

    if require_token {
        let auth_header = req
            .headers()
            .get(AUTHORIZATION)
            .and_then(|v| v.to_str().ok());

        let token = auth_header.and_then(|raw| {
            let trimmed = raw.trim();
            trimmed
                .strip_prefix("Bearer ")
                .or_else(|| trimmed.strip_prefix("bearer "))
        });

        match token {
            Some(tok) if auth.verify_bearer_constant_time(tok) => {}
            _ => {
                let ip_str = client_ip
                    .map(|ip| ip.to_string())
                    .unwrap_or_else(|| "unknown".to_string());
                auth.audit.log_access(AuditEvent::access(
                    &method,
                    &path,
                    &ip_str,
                    StatusCode::UNAUTHORIZED.as_u16(),
                    "invalid_bearer",
                ));
                return ApiError::unauthorized("missing or invalid Bearer token").into_response();
            }
        }
    }

    let resp = next.run(req).await;
    let ip_str = client_ip
        .map(|ip| ip.to_string())
        .unwrap_or_else(|| "unknown".to_string());
    auth.audit.log_access(AuditEvent::access(
        &method,
        &path,
        &ip_str,
        resp.status().as_u16(),
        "ok",
    ));
    resp
}
