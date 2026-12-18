//! The backend in use, below the manager and the reservation handle that both call it.

use std::sync::Arc;

use uuid::Uuid;

use super::{
    backend::{RateLimitBackend, ReserveOutcome, ReserveRequest, UsageSettlement},
    local_backend::LocalRateLimitBackend,
};

/// `Local` lets managers and handles call synchronous methods without boxing a future.
/// `Dyn` is any other backend, called through the trait object.
#[derive(Clone)]
pub(crate) enum Backend {
    Local(Arc<LocalRateLimitBackend>),
    Dyn(Arc<dyn RateLimitBackend>),
}

impl Backend {
    pub(crate) async fn reserve(&self, request: ReserveRequest<'_>) -> ReserveOutcome {
        match self {
            Self::Local(backend) => backend.reserve_now(request),
            Self::Dyn(backend) => backend.reserve(request).await,
        }
    }

    pub(crate) async fn settle_success(&self, request_charge_id: Uuid, usage: UsageSettlement) {
        match self {
            Self::Local(backend) => backend.settle_success_now(request_charge_id, usage),
            Self::Dyn(backend) => backend.settle_success(request_charge_id, usage).await,
        }
    }

    pub(crate) async fn close_reserved_only(&self, request_charge_id: Uuid) {
        match self {
            Self::Local(backend) => backend.close_reserved_only_now(request_charge_id),
            Self::Dyn(backend) => backend.close_reserved_only(request_charge_id).await,
        }
    }

    pub(crate) async fn abandon(&self, request_charge_id: Uuid) {
        match self {
            Self::Local(backend) => backend.abandon_now(request_charge_id),
            Self::Dyn(backend) => backend.abandon(request_charge_id).await,
        }
    }
}

impl From<Arc<dyn RateLimitBackend>> for Backend {
    fn from(backend: Arc<dyn RateLimitBackend>) -> Self {
        Self::Dyn(backend)
    }
}
