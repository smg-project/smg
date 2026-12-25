//! Global and per-tenant pending/active session bounds for native Realtime WebSockets.

use std::{collections::HashMap, sync::Arc, time::Duration};

use parking_lot::Mutex;

use crate::tenant::TenantKey;

/// Concurrency, size, and timeout limits governing native gRPC Realtime sessions.
/// Defaults are currently hardcoded (`RouterConfig`/CLI/bindings plumbing is tracked in #14054);
/// unauthenticated callers behind an ingress share one client-IP tenant key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeRealtimeLimits {
    pub max_pending_total: usize,
    pub max_pending_per_tenant: usize,
    pub max_sessions_total: usize,
    pub max_sessions_per_tenant: usize,
    pub setup_timeout: Duration,
    pub open_timeout: Duration,
    pub idle_timeout: Duration,
    pub heartbeat_interval: Duration,
    pub write_timeout: Duration,
    pub grpc_send_timeout: Duration,
    pub max_open_attempts: usize,
    pub max_ws_message_bytes: usize,
    pub max_consecutive_client_errors: usize,
}

impl Default for NativeRealtimeLimits {
    fn default() -> Self {
        Self {
            max_pending_total: 64,
            max_pending_per_tenant: 8,
            max_sessions_total: 1024,
            max_sessions_per_tenant: 64,
            setup_timeout: Duration::from_secs(10),
            open_timeout: Duration::from_secs(5),
            idle_timeout: Duration::from_secs(300),
            heartbeat_interval: Duration::from_secs(15),
            write_timeout: Duration::from_secs(15),
            grpc_send_timeout: Duration::from_secs(15),
            max_open_attempts: 3,
            max_ws_message_bytes: 512 * 1024,
            max_consecutive_client_errors: 16,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LimitKind {
    PendingTotal,
    PendingPerTenant,
    ActiveTotal,
    ActivePerTenant,
}

impl LimitKind {
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::PendingTotal | Self::PendingPerTenant => "realtime_pending_limit_exceeded",
            Self::ActiveTotal | Self::ActivePerTenant => "realtime_session_limit_exceeded",
        }
    }

    #[must_use]
    pub const fn message(self) -> &'static str {
        match self {
            Self::PendingTotal => "Gateway pending Realtime WebSocket limit reached",
            Self::PendingPerTenant => "Per-tenant pending Realtime WebSocket limit reached",
            Self::ActiveTotal => "Gateway active Realtime WebSocket session limit reached",
            Self::ActivePerTenant => "Per-tenant active Realtime WebSocket session limit reached",
        }
    }
}

#[derive(Default, Debug)]
struct Counts {
    pending_total: usize,
    pending_tenants: HashMap<TenantKey, usize>,
    active_total: usize,
    active_tenants: HashMap<TenantKey, usize>,
}

/// Tracks pending upgrades and active native Realtime sessions with RAII permits.
#[derive(Debug)]
pub struct NativeRealtimeLimiter {
    limits: NativeRealtimeLimits,
    counts: Mutex<Counts>,
}

impl NativeRealtimeLimiter {
    #[must_use]
    pub fn new(limits: NativeRealtimeLimits) -> Self {
        Self {
            limits,
            counts: Mutex::new(Counts::default()),
        }
    }

    #[must_use]
    pub fn limits(&self) -> &NativeRealtimeLimits {
        &self.limits
    }

    pub fn try_acquire_pending(
        self: &Arc<Self>,
        tenant: TenantKey,
    ) -> Result<PendingPermit, LimitKind> {
        let mut counts = self.counts.lock();
        if counts.pending_total >= self.limits.max_pending_total {
            return Err(LimitKind::PendingTotal);
        }
        let tenant_count = counts.pending_tenants.entry(tenant.clone()).or_default();
        if *tenant_count >= self.limits.max_pending_per_tenant {
            if *tenant_count == 0 {
                counts.pending_tenants.remove(&tenant);
            }
            return Err(LimitKind::PendingPerTenant);
        }
        *tenant_count += 1;
        counts.pending_total += 1;
        Ok(PendingPermit {
            limiter: Arc::clone(self),
            tenant,
            armed: true,
        })
    }

    pub fn try_acquire_active(
        self: &Arc<Self>,
        tenant: TenantKey,
    ) -> Result<ActivePermit, LimitKind> {
        let mut counts = self.counts.lock();
        try_add_active(&mut counts, &self.limits, tenant.clone())?;
        Ok(ActivePermit {
            limiter: Arc::clone(self),
            tenant,
        })
    }

    /// Atomically trade a pending permit for an active permit, releasing pending either way.
    pub fn promote(
        self: &Arc<Self>,
        mut pending: PendingPermit,
    ) -> Result<ActivePermit, LimitKind> {
        let mut counts = self.counts.lock();
        let tenant = pending.tenant.clone();
        if pending.armed {
            decrement_pending(&mut counts, &tenant);
            pending.armed = false;
        }
        try_add_active(&mut counts, &self.limits, tenant.clone())?;
        Ok(ActivePermit {
            limiter: Arc::clone(self),
            tenant,
        })
    }

    #[cfg(test)]
    pub(crate) fn snapshot(&self) -> (usize, usize) {
        let counts = self.counts.lock();
        (counts.pending_total, counts.active_total)
    }
}

fn try_add_active(
    counts: &mut Counts,
    limits: &NativeRealtimeLimits,
    tenant: TenantKey,
) -> Result<(), LimitKind> {
    if counts.active_total >= limits.max_sessions_total {
        return Err(LimitKind::ActiveTotal);
    }
    let tenant_count = counts.active_tenants.entry(tenant.clone()).or_default();
    if *tenant_count >= limits.max_sessions_per_tenant {
        if *tenant_count == 0 {
            counts.active_tenants.remove(&tenant);
        }
        return Err(LimitKind::ActivePerTenant);
    }
    *tenant_count += 1;
    counts.active_total += 1;
    Ok(())
}

fn decrement_pending(counts: &mut Counts, tenant: &TenantKey) {
    if let Some(count) = counts.pending_tenants.get_mut(tenant) {
        *count -= 1;
        if *count == 0 {
            counts.pending_tenants.remove(tenant);
        }
    }
    counts.pending_total -= 1;
}

/// RAII reservation for one pending native Realtime connection.
#[derive(Debug)]
pub struct PendingPermit {
    limiter: Arc<NativeRealtimeLimiter>,
    tenant: TenantKey,
    armed: bool,
}

impl Drop for PendingPermit {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut counts = self.limiter.counts.lock();
        decrement_pending(&mut counts, &self.tenant);
    }
}

/// RAII reservation for one active bound native Realtime session.
#[derive(Debug)]
pub struct ActivePermit {
    limiter: Arc<NativeRealtimeLimiter>,
    tenant: TenantKey,
}

impl Drop for ActivePermit {
    fn drop(&mut self) {
        let mut counts = self.limiter.counts.lock();
        if let Some(count) = counts.active_tenants.get_mut(&self.tenant) {
            *count -= 1;
            if *count == 0 {
                counts.active_tenants.remove(&self.tenant);
            }
        }
        counts.active_total -= 1;
    }
}
