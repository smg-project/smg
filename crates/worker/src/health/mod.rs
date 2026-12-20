//! A worker's health: the thresholds past which a load report marks it overloaded; the `runtime`
//! feature adds liveness, circuit breaker, resilience and probe lifecycle.

#[cfg(feature = "runtime")]
pub mod bootstrap_probe;
#[cfg(feature = "runtime")]
pub mod circuit_breaker;
#[cfg(feature = "runtime")]
pub mod liveness;
#[cfg(feature = "runtime")]
pub mod manager;
pub mod overload;
#[cfg(feature = "runtime")]
pub mod port;
#[cfg(feature = "runtime")]
pub mod resilience;
