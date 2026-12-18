//! Dispatch-phase ownership of request memory, shared by every router.

use std::sync::{Mutex, MutexGuard, PoisonError};

use bytes::Bytes;

use super::trim_serialization_slack;
use crate::{
    config::types::RetryConfig, observability::metrics::Metrics, policies::CacheNamespace,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReleasePoint {
    /// Retries disabled: release at dispatch, once the upstream bytes exist.
    AfterDispatch,
    /// With retries, keep for replay until lease drop at the first non-retryable response.
    AtRetryClose,
}

impl ReleasePoint {
    pub(crate) fn from_retry_config(config: &RetryConfig) -> Self {
        if config.max_retries.max(1) <= 1 {
            Self::AfterDispatch
        } else {
            Self::AtRetryClose
        }
    }
}

/// Routing inputs derived from the request body before dispatch.
#[derive(Default)]
pub(crate) struct RoutingDerivatives {
    pub tokens: Option<Vec<u32>>,
    pub text: Option<String>,
    pub rid_key: Option<String>,
    pub cache_namespace: Option<CacheNamespace>,
}

#[derive(Clone, Copy)]
pub(crate) struct LeaseView<'a, T> {
    pub request: &'a T,
    pub tokens: Option<&'a [u32]>,
    pub text: Option<&'a str>,
    pub rid_key: Option<&'a str>,
    pub cache_namespace: Option<CacheNamespace>,
}

/// Sole owner of the parsed request and routing derivatives until [`ReleasePoint`].
/// The lease also caches the serialized upstream body.
pub(crate) struct RequestLease<T> {
    inner: Mutex<Inner<T>>,
    release: ReleasePoint,
}

struct Inner<T> {
    held: Option<Held<T>>,
    body: SerializedBody,
}

struct Held<T> {
    request: T,
    routing: RoutingDerivatives,
}

enum SerializedBody {
    None,
    Single(Bytes),
    Sides(Bytes, Bytes),
}

impl SerializedBody {
    /// Count one rendering in bytes. PD sides differ only by injected fields, so use the larger.
    fn released_len(&self) -> usize {
        match self {
            Self::None => 0,
            Self::Single(body) => body.len(),
            Self::Sides(prefill, decode) => prefill.len().max(decode.len()),
        }
    }
}

impl<T> RequestLease<T> {
    pub(crate) fn new(request: T, routing: RoutingDerivatives, release: ReleasePoint) -> Self {
        Self {
            inner: Mutex::new(Inner {
                held: Some(Held { request, routing }),
                body: SerializedBody::None,
            }),
            release,
        }
    }

    pub(crate) fn release_point(&self) -> ReleasePoint {
        self.release
    }

    /// Borrow synchronously under the lock, only before release.
    pub(crate) fn with_view<R>(&self, f: impl FnOnce(LeaseView<'_, T>) -> R) -> R {
        let inner = self.lock();
        f(Self::view(&inner))
    }

    /// Each successful call refreshes [`Self::body`]. A retry's worker may need different bytes.
    pub(crate) fn serialize_with<E>(
        &self,
        f: impl FnOnce(LeaseView<'_, T>) -> Result<Vec<u8>, E>,
    ) -> Result<Bytes, E> {
        let mut inner = self.lock();
        let mut buf = f(Self::view(&inner))?;
        // Retry replay can keep these bytes alive past dispatch. Trim spare capacity first.
        trim_serialization_slack(&mut buf);
        let body = Bytes::from(buf);
        inner.body = SerializedBody::Single(body.clone());
        Ok(body)
    }

    /// PD variant of [`Self::serialize_with`]. Produce both bodies in one pass so
    /// intermediate trees can drop with the closure.
    pub(crate) fn serialize_sides_with<E>(
        &self,
        f: impl FnOnce(LeaseView<'_, T>) -> Result<(Vec<u8>, Vec<u8>), E>,
    ) -> Result<(Bytes, Bytes), E> {
        let mut inner = self.lock();
        let (mut prefill, mut decode) = f(Self::view(&inner))?;
        trim_serialization_slack(&mut prefill);
        trim_serialization_slack(&mut decode);
        let sides = (Bytes::from(prefill), Bytes::from(decode));
        inner.body = SerializedBody::Sides(sides.0.clone(), sides.1.clone());
        Ok(sides)
    }

    /// A cheap handle for redispatch if the cached body is a single rendering.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "accessor for dispatch paths that resend an unchanged memoized body"
        )
    )]
    pub(crate) fn body(&self) -> Option<Bytes> {
        match &self.lock().body {
            SerializedBody::Single(body) => Some(body.clone()),
            SerializedBody::None | SerializedBody::Sides(..) => None,
        }
    }

    /// Call once upstream bytes exist. [`ReleasePoint::AfterDispatch`] releases the request
    /// and records its serialized size as freed early. `AtRetryClose` does nothing here.
    pub(crate) fn release_dispatch(&self) {
        if self.release != ReleasePoint::AfterDispatch {
            return;
        }
        let mut inner = self.lock();
        if inner.held.take().is_some() {
            Metrics::record_request_buffers_released_early(inner.body.released_len());
        }
        // In-flight sends hold their own handles to the serialized bytes.
        inner.body = SerializedBody::None;
    }

    fn lock(&self) -> MutexGuard<'_, Inner<T>> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn view<'a>(inner: &'a Inner<T>) -> LeaseView<'a, T> {
        #[expect(
            clippy::expect_used,
            reason = "using a lease after release_dispatch is a dispatch-order bug, not a runtime condition"
        )]
        let held = inner
            .held
            .as_ref()
            .expect("request lease used after release");
        LeaseView {
            request: &held.request,
            tokens: held.routing.tokens.as_deref(),
            text: held.routing.text.as_deref(),
            rid_key: held.routing.rid_key.as_deref(),
            cache_namespace: held.routing.cache_namespace,
        }
    }
}

/// Release tests gate loopback stubs on the request probe's weak count.
#[cfg(test)]
#[path = "../../../tests/unit/routers/common/request_lease/test_probe.rs"]
pub(crate) mod test_probe;

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/request_lease/tests.rs"]
mod tests;
