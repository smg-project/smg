use async_trait::async_trait;
use uuid::Uuid;

pub use crate::routers::http::token_estimate::UsageSettlement;
use crate::tenant::TenantKey;

#[derive(Debug, Clone)]
pub struct ReserveRequest<'a> {
    pub request_charge_id: Uuid,
    pub tenant_key: TenantKey,
    pub model_id: Option<&'a str>,
    pub estimated_input_tokens: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReserveOutcome {
    Admitted,
    Denied { retry_after_secs: u64 },
}

/// Reserves and settles a request's rate-limit charge: one reservation per logical request,
/// retries included.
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
