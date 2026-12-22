//! Per-tenant LLM token/request rate limiting.

mod backend;
mod backend_in_use;
mod bucket;
mod config;
mod document;
mod local_backend;
mod manager;
mod policy;
mod rejection;
mod reservation;
#[cfg(test)]
#[path = "../../tests/unit/rate_limit/test_support.rs"]
pub(crate) mod test_support;

pub use backend::{RateLimitBackend, ReserveOutcome, ReserveRequest, UsageSettlement};
pub use config::{
    ModelMatcherSpec, ModelRuleSpec, RateLimitConfigError, RateLimitYaml, TenantPolicySpec,
};
pub use document::{PolicyChanges, PolicySummary};
pub use local_backend::PolicyReplacement;
pub use manager::{DocumentOutcome, DocumentRefusal, RateLimitManager, Reservation};
pub use policy::{CompiledPolicySet, ScopeLimits};
pub use rejection::{rejection_response, RATE_LIMIT_ERROR_CODE};
pub use reservation::{ReservationAttachment, SharedReservationHandle};
