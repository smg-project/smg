/// The `model` label of a request that names no served model; one fixed value so a client cannot
/// mint label values.
pub const MODEL_OTHER: &str = "other";

/// The `outcome` of a request the circuit breaker counted as a success, and the `result` of a
/// health check that passed.
pub const CB_SUCCESS: &str = "success";

/// The `outcome` of a request the circuit breaker counted as a failure, and the `result` of a
/// health check that failed.
pub const CB_FAILURE: &str = "failure";
