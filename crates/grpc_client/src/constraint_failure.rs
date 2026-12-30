//! A worker's report that the engine could not continue a request under the request's own
//! constraint, carried on the status that ends its `Generate` stream.

use std::fmt;

use tonic::{metadata::MetadataValue, Status};

/// The gRPC trailer that carries the report; its value names the side that
/// reports it (`engine`: the engine's own account, relayed by the wire).
pub const CONSTRAINT_FAILED_METADATA_KEY: &str = "smg-constraint-failed";

const REPORTED_BY_ENGINE: &str = "engine";

/// The `FAILED_PRECONDITION` status that ends a constrained request the engine could not continue
/// under its constraint; `detail` is the engine's own account.
pub fn constraint_failed_status(detail: impl fmt::Display) -> Status {
    let mut status = Status::failed_precondition(format!(
        "the engine could not continue the request under its constraint: {detail}"
    ));
    status.metadata_mut().insert(
        CONSTRAINT_FAILED_METADATA_KEY,
        MetadataValue::from_static(REPORTED_BY_ENGINE),
    );
    status
}

/// Whether `status` is the report [`constraint_failed_status`] builds.
pub fn is_constraint_failure(status: &Status) -> bool {
    status
        .metadata()
        .get(CONSTRAINT_FAILED_METADATA_KEY)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value == REPORTED_BY_ENGINE)
}

/// The gRPC trailer that marks a worker's refusal of a constraint its engine cannot enforce or
/// failed to compile.
pub const CONSTRAINT_REFUSED_METADATA_KEY: &str = "smg-constraint-refused";

const REFUSED_BY_WORKER: &str = "worker";

/// The status a wire refuses a request with when its engine cannot enforce the request's
/// constraint; `message` names the constraint and why.
pub fn constraint_refused_status(message: impl Into<String>) -> Status {
    let mut status = Status::invalid_argument(message);
    status.metadata_mut().insert(
        CONSTRAINT_REFUSED_METADATA_KEY,
        MetadataValue::from_static(REFUSED_BY_WORKER),
    );
    status
}

/// Whether `status` is the refusal [`constraint_refused_status`] builds.
pub fn is_constraint_refusal(status: &Status) -> bool {
    status
        .metadata()
        .get(CONSTRAINT_REFUSED_METADATA_KEY)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value == REFUSED_BY_WORKER)
}

#[cfg(test)]
mod tests {
    use tonic::Code;

    use super::*;

    #[test]
    fn the_report_names_the_constraint_and_keeps_the_engines_words() {
        let status = constraint_failed_status("the scheduler aborted the request: Aborted");
        assert_eq!(status.code(), Code::FailedPrecondition);
        assert_eq!(
            status.message(),
            "the engine could not continue the request under its constraint: the scheduler \
             aborted the request: Aborted"
        );
        assert!(is_constraint_failure(&status));
    }

    #[test]
    fn a_status_without_the_report_is_not_one() {
        assert!(!is_constraint_failure(&Status::failed_precondition(
            "string `stop` sequences need the model tokenizer"
        )));
        assert!(!is_constraint_failure(&Status::internal(
            "the scheduler aborted the request: Aborted"
        )));
        let mut odd = Status::failed_precondition("odd");
        odd.metadata_mut().insert(
            CONSTRAINT_FAILED_METADATA_KEY,
            MetadataValue::from_static("elsewhere"),
        );
        assert!(!is_constraint_failure(&odd));
    }

    #[test]
    fn a_refusal_is_an_invalid_argument_under_its_own_trailer() {
        let status = constraint_refused_status("The JSON schema constraint cannot be enforced");
        assert_eq!(status.code(), Code::InvalidArgument);
        assert_eq!(
            status.message(),
            "The JSON schema constraint cannot be enforced"
        );
        assert!(is_constraint_refusal(&status));
        assert!(!is_constraint_failure(&status));
        assert!(!is_constraint_refusal(&constraint_failed_status("aborted")));
        assert!(!is_constraint_refusal(&Status::invalid_argument(
            "The JSON schema constraint cannot be enforced"
        )));
    }
}
