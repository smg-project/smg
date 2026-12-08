//! The Gateway API (`gateway.networking.k8s.io/v1`, release v1.5) and
//! Gateway API Inference Extension (`inference.networking.k8s.io/v1`,
//! release v1.5; `endpointPickerRef` is required through GAIE v1.5 and optional
//! from GAIE v1.6.0 on, where the gateway picks natively when unset) resources
//! the gateway reads.
//!
//! The types carry the fields the gateway acts on; a field they do not name
//! is ignored when an object is read. Status types round-trip in full so a
//! status patch writes back what it read.

mod backend_tls_policy;
mod common;
mod gateway;
mod gateway_class;
mod http_route;
mod inference_pool;
mod reference_grant;

pub use backend_tls_policy::{
    BackendTLSPolicy, BackendTLSPolicySpec, BackendTLSPolicyValidation, LocalObjectReference,
    LocalPolicyTargetReferenceWithSectionName, PolicyAncestorStatus, PolicyStatus, SubjectAltName,
    SubjectAltNameType, WellKnownCACertificatesType,
};
pub use common::{
    ObjectReference, ParentReference, RouteGroupKind, RouteParentStatus, SecretObjectReference,
    CORE_GROUP, GATEWAY_API_GROUP, INFERENCE_API_GROUP,
};
pub use gateway::{
    AllowedRoutes, FrontendTLSConfig, FrontendTLSValidation, Gateway, GatewayBackendTls,
    GatewaySpec, GatewaySpecAddress, GatewayStatus, GatewayStatusAddress, GatewayTlsConfig,
    Listener, ListenerStatus, ListenerTlsConfig, RouteNamespaces, TLSConfig, TLSPortConfig,
};
pub use gateway_class::{
    GatewayClass, GatewayClassSpec, GatewayClassStatus, ParametersReference, SupportedFeature,
};
pub use http_route::{
    BackendObjectReference, Fraction, HTTPBackendRef, HTTPHeader, HTTPHeaderFilter,
    HTTPHeaderMatch, HTTPPathMatch, HTTPPathModifier, HTTPPathModifierType, HTTPQueryParamMatch,
    HTTPRequestMirrorFilter, HTTPRequestRedirectFilter, HTTPRoute, HTTPRouteFilter,
    HTTPRouteFilterType, HTTPRouteMatch, HTTPRouteRetry, HTTPRouteRule, HTTPRouteSpec,
    HTTPRouteStatus, HTTPRouteTimeouts, HTTPURLRewriteFilter, PathMatchType, StringMatchType,
};
pub use inference_pool::{
    EndpointPickerFailureMode, EndpointPickerRef, InferencePool, InferencePoolParentReference,
    InferencePoolParentStatus, InferencePoolSpec, InferencePoolStatus, Port, APP_PROTOCOL_H2C,
    APP_PROTOCOL_HTTP,
};
pub use reference_grant::{
    ReferenceGrant, ReferenceGrantFrom, ReferenceGrantSpec, ReferenceGrantTo,
};

#[cfg(test)]
mod tests;
