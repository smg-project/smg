use std::sync::Arc;

use super::filter::RouteFilter;
use crate::ObjectKey;

/// The protocol a pool's endpoints speak (`spec.appProtocol`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AppProtocol {
    #[default]
    Http,
    H2c,
}

/// A resolved Service or InferencePool backend, with the filters for requests sent to it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BackendTarget {
    Service {
        namespace: String,
        name: String,
        port: u16,
        filters: Arc<[RouteFilter]>,
    },
    InferencePool {
        namespace: String,
        name: String,
        app_protocol: AppProtocol,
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

/// Weights are relative within a rule. An unresolved reference keeps its weight with `target: None`
/// so its share of requests gets HTTP 500 as required by the Gateway API.
#[derive(Clone, Debug, PartialEq)]
pub struct WeightedBackend {
    pub weight: u32,
    pub target: Option<BackendTarget>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BackendSelection<'a> {
    Target(&'a BackendTarget),
    /// The choice fell on a reference that did not resolve: answer 500.
    Invalid,
    /// The rule has no backend with a weight above zero: answer 500.
    NoBackend,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct WeightedBackends {
    backends: Vec<WeightedBackend>,
    total: u64,
}

impl WeightedBackends {
    /// Supply backends in rule order.
    pub fn new(backends: Vec<WeightedBackend>) -> Self {
        let total = backends.iter().map(|b| u64::from(b.weight)).sum();
        Self { backends, total }
    }

    pub fn backends(&self) -> &[WeightedBackend] {
        &self.backends
    }

    pub fn total_weight(&self) -> u64 {
        self.total
    }

    pub fn is_empty(&self) -> bool {
        self.backends.is_empty()
    }

    /// The same `roll` gives the same choice. Callers can seed the roll or derive it from a
    /// request for stickiness. A uniform roll over `0..total_weight` gives proportional shares.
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
