//! The backends of a rule and the weighted choice among them.

use std::sync::Arc;

use super::filter::RouteFilter;
use crate::ObjectKey;

/// The protocol a pool's endpoints speak (`spec.appProtocol`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AppProtocol {
    /// HTTP/1.1, the default.
    #[default]
    Http,
    /// HTTP/2 over cleartext (`kubernetes.io/h2c`).
    H2c,
}

/// A valid backend of a rule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BackendTarget {
    /// A Kubernetes Service port.
    Service {
        /// The Service's namespace (the route's own, or permitted by a ReferenceGrant).
        namespace: String,
        /// The Service's name.
        name: String,
        /// The Service port.
        port: u16,
        /// Filters applied only to requests sent to this backend.
        filters: Arc<[RouteFilter]>,
    },
    /// An `InferencePool`, whose endpoints the gateway picks among itself.
    InferencePool {
        /// The pool's namespace (the route's own, or permitted by a ReferenceGrant).
        namespace: String,
        /// The pool's name.
        name: String,
        /// The protocol of the pool's endpoints.
        app_protocol: AppProtocol,
        /// Filters applied only to requests sent to this backend.
        filters: Arc<[RouteFilter]>,
    },
}

impl BackendTarget {
    /// The namespace and name of the backend.
    pub fn key(&self) -> ObjectKey {
        match self {
            Self::Service {
                namespace, name, ..
            }
            | Self::InferencePool {
                namespace, name, ..
            } => ObjectKey::new(namespace, name),
        }
    }

    /// The filters applied only to requests sent to this backend.
    pub fn filters(&self) -> &[RouteFilter] {
        match self {
            Self::Service { filters, .. } | Self::InferencePool { filters, .. } => filters,
        }
    }
}

/// One backend reference of a rule with its weight. A reference that did
/// not resolve keeps its weight with no target, so the share of requests it
/// would have taken fail with HTTP 500 as the Gateway API asks.
#[derive(Clone, Debug, PartialEq)]
pub struct WeightedBackend {
    /// The share of requests, relative to the other backends of the rule.
    pub weight: u32,
    /// The backend, `None` for a reference that did not resolve.
    pub target: Option<BackendTarget>,
}

/// The outcome of choosing a backend for one request.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BackendSelection<'a> {
    /// Send the request to this backend.
    Target(&'a BackendTarget),
    /// The choice fell on a reference that did not resolve: answer 500.
    Invalid,
    /// The rule has no backend with a weight above zero: answer 500.
    NoBackend,
}

/// The backends of a rule, chosen among by weight.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WeightedBackends {
    backends: Vec<WeightedBackend>,
    total: u64,
}

impl WeightedBackends {
    /// The backends of a rule, in the order the rule lists them.
    pub fn new(backends: Vec<WeightedBackend>) -> Self {
        let total = backends.iter().map(|b| u64::from(b.weight)).sum();
        Self { backends, total }
    }

    /// The backends, in the order the rule lists them.
    pub fn backends(&self) -> &[WeightedBackend] {
        &self.backends
    }

    /// The sum of the weights.
    pub fn total_weight(&self) -> u64 {
        self.total
    }

    /// Whether the rule lists no backend at all.
    pub fn is_empty(&self) -> bool {
        self.backends.is_empty()
    }

    /// Choose a backend from a caller-supplied random number. The same
    /// `roll` always makes the same choice, so a caller can seed it or
    /// derive it from the request for stickiness; a uniform `roll` gives
    /// each backend its weight's share.
    pub fn select(&self, roll: u64) -> BackendSelection<'_> {
        if self.total == 0 {
            return BackendSelection::NoBackend;
        }
        let mut point = roll % self.total;
        for backend in &self.backends {
            let weight = u64::from(backend.weight);
            if point < weight {
                return match &backend.target {
                    Some(target) => BackendSelection::Target(target),
                    None => BackendSelection::Invalid,
                };
            }
            point -= weight;
        }
        BackendSelection::NoBackend
    }
}
