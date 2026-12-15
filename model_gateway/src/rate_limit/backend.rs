//! A distributed HTTP backend can implement the same trait as the in-memory backend.

use async_trait::async_trait;
use uuid::Uuid;

use crate::tenant::TenantKey;

#[derive(Debug, Clone)]
pub struct ReserveRequest<'a> {
    pub request_charge_id: Uuid,
    pub tenant_key: TenantKey,
    /// Borrowed from the request for `reserve`. `None` skips the tenant's model rules.
    pub model_id: Option<&'a str>,
    pub estimated_input_tokens: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReserveOutcome {
    Admitted,
    Denied { retry_after_secs: u64 },
}

/// On success with reported usage, adjust the reservation by
/// `actual_input_tokens + completion_tokens - estimated_input_tokens`.
/// The engine's prefix cache and reasoning counts are for pricing and reporting.
/// Both are already in the totals. Do not add them again.
/// Use zero for a split the engine omits, even if the gateway parser inferred reasoning tokens.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UsageSettlement {
    pub actual_input_tokens: u32,
    pub completion_tokens: u32,
    /// Of `actual_input_tokens`, the tokens served from the engine's cache.
    pub cached_input_tokens: u32,
    /// Of `completion_tokens`, the tokens the engine counted as reasoning.
    pub reasoning_tokens: u32,
}

/// One reservation per logical request, including retries. Its key is `request_charge_id`,
/// distinct from the ID clients can correlate. Only the first settle, close or abandon counts.
#[async_trait]
pub trait RateLimitBackend: Send + Sync {
    async fn reserve(&self, request: ReserveRequest<'_>) -> ReserveOutcome;

    /// Settle the reservation from final, authoritative usage.
    async fn settle_success(&self, request_charge_id: Uuid, usage: UsageSettlement);

    /// After admission, keep the input debit on terminal failure or success without reported usage.
    async fn close_reserved_only(&self, request_charge_id: Uuid);

    /// On drop, cancellation or disconnect while open, keep the debit as in `close_reserved_only`.
    async fn abandon(&self, request_charge_id: Uuid);
}
