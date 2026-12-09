//! Status conditions and the reasons the compiler reports.

use k8s_openapi::apimachinery::pkg::apis::meta::v1::{Condition, Time};

/// Condition types.
pub mod types {
    /// The object is valid and taken by the controller.
    pub const ACCEPTED: &str = "Accepted";
    /// The object is configured in the data plane.
    pub const PROGRAMMED: &str = "Programmed";
    /// Every reference of the object resolved.
    pub const RESOLVED_REFS: &str = "ResolvedRefs";
    /// The listener conflicts with another listener, of its Gateway or of
    /// another Gateway of the controller.
    pub const CONFLICTED: &str = "Conflicted";
    /// The class names a Gateway API version the controller supports.
    pub const SUPPORTED_VERSION: &str = "SupportedVersion";
}

/// Condition reasons.
pub mod reasons {
    /// The object is accepted.
    pub const ACCEPTED: &str = "Accepted";
    /// The object is programmed.
    pub const PROGRAMMED: &str = "Programmed";
    /// Every reference resolved.
    pub const RESOLVED_REFS: &str = "ResolvedRefs";
    /// The class's version is supported.
    pub const SUPPORTED_VERSION: &str = "SupportedVersion";
    /// The object is invalid.
    pub const INVALID: &str = "Invalid";
    /// Some or all listeners of the Gateway are invalid.
    pub const LISTENERS_NOT_VALID: &str = "ListenersNotValid";
    /// The Gateway asks for addresses the controller cannot assign.
    pub const UNSUPPORTED_ADDRESS: &str = "UnsupportedAddress";
    /// The listener's protocol is not supported.
    pub const UNSUPPORTED_PROTOCOL: &str = "UnsupportedProtocol";
    /// The class names parameters the controller cannot use.
    pub const INVALID_PARAMETERS: &str = "InvalidParameters";
    /// The listener asks for something the controller does not support.
    pub const UNSUPPORTED_VALUE: &str = "UnsupportedValue";
    /// The listener's port is not usable.
    pub const PORT_UNAVAILABLE: &str = "PortUnavailable";
    /// The listener allows a kind of Route the controller does not support.
    pub const INVALID_ROUTE_KINDS: &str = "InvalidRouteKinds";
    /// A certificate reference is invalid.
    pub const INVALID_CERTIFICATE_REF: &str = "InvalidCertificateRef";
    /// The Gateway's backend client certificate reference is invalid.
    pub const INVALID_CLIENT_CERTIFICATE_REF: &str = "InvalidClientCertificateRef";
    /// A reference to another namespace that is not permitted.
    pub const REF_NOT_PERMITTED: &str = "RefNotPermitted";
    /// The listener shares its port with a listener of another protocol, or
    /// with an older listener of another Gateway.
    pub const PROTOCOL_CONFLICT: &str = "ProtocolConflict";
    /// The listener shares its port and hostname with another listener of
    /// its Gateway, or its port and an overlapping hostname with an older
    /// listener of another Gateway.
    pub const HOSTNAME_CONFLICT: &str = "HostnameConflict";
    /// The listener conflicts with no other.
    pub const NO_CONFLICTS: &str = "NoConflicts";
    /// The Route names no listener of the parent that can take it.
    pub const NO_MATCHING_PARENT: &str = "NoMatchingParent";
    /// No listener the Route matches allows it.
    pub const NOT_ALLOWED_BY_LISTENERS: &str = "NotAllowedByListeners";
    /// The Route's hostnames match no listener's.
    pub const NO_MATCHING_LISTENER_HOSTNAME: &str = "NoMatchingListenerHostname";
    /// A backend reference names a kind the controller does not support.
    pub const INVALID_KIND: &str = "InvalidKind";
    /// A backend reference names an object that does not exist or cannot
    /// be used.
    pub const BACKEND_NOT_FOUND: &str = "BackendNotFound";
    /// The pool names an endpoint picker other than the gateway itself.
    pub const UNSUPPORTED_ENDPOINT_PICKER: &str = "UnsupportedEndpointPicker";
    /// The parent cannot serve the pool as written.
    pub const NOT_SUPPORTED_BY_PARENT: &str = "NotSupportedByParent";
    /// A policy conflicts with an older policy targeting the same backend.
    pub const CONFLICTED: &str = "Conflicted";
    /// A CA certificate reference could not be resolved.
    pub const INVALID_CA_CERTIFICATE_REF: &str = "InvalidCACertificateRef";
    /// A frontend CA certificate reference names an unsupported group or kind.
    pub const INVALID_CA_CERTIFICATE_KIND: &str = "InvalidCACertificateKind";
    /// No valid CA certificate was resolved for a `BackendTLSPolicy`.
    pub const NO_VALID_CA_CERTIFICATE: &str = "NoValidCACertificate";
}

/// A condition at `now` for an object of `generation`.
pub(crate) fn condition(
    type_: &str,
    status: bool,
    reason: &str,
    message: impl Into<String>,
    generation: Option<i64>,
    now: &Time,
) -> Condition {
    Condition {
        type_: type_.to_owned(),
        status: if status { "True" } else { "False" }.to_owned(),
        reason: reason.to_owned(),
        message: message.into(),
        observed_generation: generation,
        last_transition_time: now.clone(),
    }
}
