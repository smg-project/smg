//! Stages, the building blocks of a policy: filters, scorers and pickers, and the registry that
//! finds one by its name.

pub(crate) mod cost_terms;
pub(crate) mod filters;
pub(crate) mod lifecycle;
pub(crate) mod pickers;
pub(crate) mod registry;
pub(crate) mod retired_workers;
pub(crate) mod scorers;

pub use filters::{HasCapacity, HasRoom, Healthy, NotOverloaded, NotTried};
pub use lifecycle::{Forwarding, Lifecycle};
pub use pickers::{Best, BestWithTemperature, CountFirst, SampledBest};
pub use registry::{Callers, StageBuild, StageError, StageKind, StageRegistry, StageRegistryError};
pub use retired_workers::RETIRED_WORKER_TTL;
pub use scorers::{
    score_costs, FewestSessions, LatencyFeedback, LeastCost, LeastRequests, ResidentWork,
    SessionAffinity, DEFAULT_KV_PRESSURE_WEIGHT, DEFAULT_MEAN_PREFILL_TOKENS, DEFAULT_THROUGHPUT,
};
