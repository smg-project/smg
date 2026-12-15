//! Tenant resolution and request-meta insertion for serving paths.

use std::{
    convert::Infallible,
    net::SocketAddr,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    task::{Context, Poll},
    time::Instant,
};

use axum::{
    body::Body,
    extract::{connect_info::ConnectInfo, FromRequestParts, Request, State},
    http::{header::InvalidHeaderName, request::Parts, Extensions, HeaderMap, HeaderName},
    middleware::Next,
    response::Response,
};
use futures_util::future::{ready, Either, Ready};
use tower::{Layer, Service};

use super::{logging::AccessLogRecord, request_id::RequestId};
#[cfg(feature = "gateway-api")]
use crate::routers::inference_pool::InferencePoolScope;
use crate::{
    config::{RouterConfig, TenantResolutionConfig},
    routers::error,
    tenant::{
        canonical_tenant_key, AuthenticatedTenantId, DataPlaneCaller, RouteRequestMeta,
        TenantIdentity, TenantKey, MAX_TENANT_ID_LEN,
    },
};

/// Tenant resolution stamps the route meta after WASM request hooks and serving auth,
/// excluding both from the wait before worker selection. Admission may reset the stamp
/// (see [`restamp_accepted_at`]). The first selection with a wait bound consumes it
/// via [`Self::take_for_selection`].
#[derive(Clone, Debug)]
pub struct AcceptedAt {
    at: Instant,
    spent: Arc<AtomicBool>,
}

impl AcceptedAt {
    pub fn now() -> Self {
        Self::at(Self::clock_now())
    }

    /// Use the same runtime clock as `request_start` for both acceptance and the wait bound.
    /// It follows wall time in production and paused time in tests that advance it.
    pub fn clock_now() -> Instant {
        super::request_start::clock_now()
    }

    pub fn at(at: Instant) -> Self {
        Self {
            at,
            spent: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn instant(&self) -> Instant {
        self.at
    }

    /// Once taken here or on any clone, the stamp yields `None`. Later Responses tool
    /// iterations reuse the same meta, so this stamp does not bound their pipeline runs.
    pub fn take_for_selection(&self) -> Option<Instant> {
        (!self.spent.swap(true, Ordering::AcqRel)).then_some(self.at)
    }
}

/// Reset [`AcceptedAt`] on a permit grant to exclude queue time, which has its own timeout.
/// The scheduler calls this on every admission. The legacy limiter calls it only after
/// a queue wait. An immediate legacy grant keeps the tenant resolution stamp.
/// Returns `false` if the request has no route meta.
pub fn restamp_accepted_at(extensions: &mut Extensions) -> bool {
    match extensions.get_mut::<RouteRequestMeta>() {
        Some(meta) => {
            meta.insert_extension(AcceptedAt::now());
            true
        }
        None => false,
    }
}

#[derive(Clone)]
pub struct TenantResolutionState {
    trust_tenant_header: bool,
    trusted_tenant_header_name: HeaderName,
}

impl TenantResolutionState {
    pub fn new(config: &RouterConfig) -> Result<Self, InvalidHeaderName> {
        Self::from_config(&config.tenant_resolution)
    }

    pub fn from_config(config: &TenantResolutionConfig) -> Result<Self, InvalidHeaderName> {
        let trusted_tenant_header_name: HeaderName = config.tenant_header_name.parse()?;

        Ok(Self {
            trust_tenant_header: config.trust_tenant_header,
            trusted_tenant_header_name,
        })
    }
}

/// Every response and conversation stores the tenant key. An overlong key would fail
/// only on SQL backends, and silently dropping the trusted header would lose the tenant.
fn resolve_raw_tenant_key(
    state: &TenantResolutionState,
    request: &Request<Body>,
) -> Result<TenantKey, Response> {
    if let Some(caller) = request.extensions().get::<DataPlaneCaller>() {
        return Ok(caller.tenant_key().clone());
    }
    if state.trust_tenant_header {
        if let Some(tenant_id) = extract_trusted_tenant_id(state, request.headers()) {
            if tenant_id.len() > MAX_TENANT_ID_LEN {
                return Err(error::bad_request(
                    "invalid_tenant_header",
                    format!(
                        "The {} header value is longer than {MAX_TENANT_ID_LEN} characters",
                        state.trusted_tenant_header_name
                    ),
                ));
            }
            return Ok(canonical_tenant_key(TenantIdentity::Header(Arc::from(
                tenant_id,
            ))));
        }
    }

    if let Some(ConnectInfo(addr)) = request.extensions().get::<ConnectInfo<SocketAddr>>() {
        return Ok(canonical_tenant_key(TenantIdentity::IpAddress(addr.ip())));
    }

    Ok(canonical_tenant_key(TenantIdentity::Anonymous))
}

fn extract_trusted_tenant_id<'a>(
    state: &TenantResolutionState,
    headers: &'a HeaderMap,
) -> Option<&'a str> {
    headers
        .get(&state.trusted_tenant_header_name)
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

/// Returns 400 if the selected trusted tenant header exceeds `MAX_TENANT_ID_LEN` after trimming.
pub fn resolve_route_request_meta(
    state: &TenantResolutionState,
    request: &Request<Body>,
) -> Result<RouteRequestMeta, Response> {
    let mut meta = RouteRequestMeta::new(resolve_raw_tenant_key(state, request)?)
        .with_extension(AcceptedAt::now());
    if let Some(tenant_id) = request
        .extensions()
        .get::<DataPlaneCaller>()
        .and_then(DataPlaneCaller::named_tenant_id)
    {
        meta = meta.with_extension(AuthenticatedTenantId::new(Arc::clone(tenant_id)));
    }
    #[cfg(feature = "gateway-api")]
    if let Some(scope) = request.extensions().get::<Arc<InferencePoolScope>>() {
        meta = meta.with_extension(Arc::clone(scope));
    }
    // Keep the outer RequestIdLayer's ID when present so backend IDs can derive from it.
    Ok(match request.extensions().get::<RequestId>() {
        Some(request_id) => meta.with_extension(request_id.clone()),
        None => meta,
    })
}

pub async fn route_request_meta_middleware(
    State(state): State<TenantResolutionState>,
    mut request: Request<Body>,
    next: Next,
) -> Response {
    if let Err(response) = attach_route_request_meta(&state, &mut request) {
        return response;
    }
    next.run(request).await
}

fn attach_route_request_meta(
    state: &TenantResolutionState,
    request: &mut Request<Body>,
) -> Result<(), Response> {
    let request_meta = resolve_route_request_meta(state, request)?;
    if let Some(record) = request.extensions().get::<AccessLogRecord>() {
        record.tenant(request_meta.tenant_key().as_str());
    }
    request.extensions_mut().insert(request_meta);
    Ok(())
}

/// Takes optional route meta without the clone made by `Extension`. Use only when
/// nothing downstream needs it on the request. Realtime setup lends it to the route
/// and only the body extractor follows.
pub(crate) struct TakenRouteRequestMeta(pub(crate) Option<RouteRequestMeta>);

impl<S> FromRequestParts<S> for TakenRouteRequestMeta
where
    S: Send + Sync,
{
    type Rejection = Infallible;

    async fn from_request_parts(parts: &mut Parts, _state: &S) -> Result<Self, Infallible> {
        Ok(Self(parts.extensions.remove::<RouteRequestMeta>()))
    }
}

impl TenantResolutionState {
    /// Like [`route_request_meta_middleware`], attaches meta before calling the inner service
    /// or returns the resolution error immediately. Reuses the service's future without
    /// cloning the service or boxing the future per request.
    pub fn layer(self) -> RouteRequestMetaLayer {
        RouteRequestMetaLayer { state: self }
    }
}

/// [`TenantResolutionState::layer`].
#[derive(Clone)]
pub struct RouteRequestMetaLayer {
    state: TenantResolutionState,
}

impl<S> Layer<S> for RouteRequestMetaLayer {
    type Service = RouteRequestMetaService<S>;

    fn layer(&self, inner: S) -> Self::Service {
        RouteRequestMetaService {
            inner,
            state: self.state.clone(),
        }
    }
}

#[derive(Clone)]
pub struct RouteRequestMetaService<S> {
    inner: S,
    state: TenantResolutionState,
}

impl<S> Service<Request<Body>> for RouteRequestMetaService<S>
where
    S: Service<Request<Body>, Response = Response, Error = Infallible>,
{
    type Response = Response;
    type Error = Infallible;
    type Future = Either<Ready<Result<Response, Infallible>>, S::Future>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, mut request: Request<Body>) -> Self::Future {
        match attach_route_request_meta(&self.state, &mut request) {
            Ok(()) => Either::Right(self.inner.call(request)),
            Err(response) => Either::Left(ready(Ok(response))),
        }
    }
}

/// Backward-compatible alias for [`route_request_meta_middleware`].
pub async fn ordinary_tenant_resolution_middleware(
    state: State<TenantResolutionState>,
    request: Request<Body>,
    next: Next,
) -> Response {
    route_request_meta_middleware(state, request, next).await
}

#[cfg(test)]
#[path = "../../tests/unit/middleware/tenant_resolution/tests.rs"]
mod tests;
