//! `ConfigValidator::validate` checks policy-independent numeric bounds before binding for
//! CLI, file and language binding inputs. Policy-specific bounds belong in `validate_policy`.
//! Each row names the configuration field and explains it in the error.

use std::{fmt, ops::RangeInclusive};

use serde::{de, Deserialize, Deserializer};

use super::{ConfigError, ConfigResult, RouterConfig};
use crate::routers::grpc::multimodal::INFLIGHT_UNIT_BYTES;

pub(crate) const CONTROLLER_ANSWER_WAIT_MS: RangeInclusive<i64> = 1..=50;
pub(super) const ANSWER_WAIT_REQUIREMENT: &str =
    "--grand-central-answer-wait-ms must be a whole number from 1 to 50 milliseconds";

pub(super) fn default_answer_wait_ms() -> i64 {
    super::DEFAULT_GRAND_CENTRAL_ANSWER_WAIT_MS
}

pub(super) fn read_answer_wait_ms<'de, D: Deserializer<'de>>(input: D) -> Result<i64, D::Error> {
    i64::deserialize(input).map_err(|_| {
        de::Error::custom(format_args!(
            "grand_central_answer_wait_ms: {ANSWER_WAIT_REQUIREMENT}"
        ))
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Bound {
    /// A finite share from 0.0 to 1.0, both included.
    UnitFraction,
    /// A count or duration of at least one when set.
    AtLeastOneWhenSet,
    /// Minimum count when set. A budget smaller than one unit would round to zero.
    AtLeastWhenSet(u64),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Knob {
    /// Widening `f32` to `f64` would change how values like `1.1` print in errors.
    Float(f32),
    /// Unset keeps the documented default.
    OptionalCount(Option<u64>),
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Row {
    pub field: &'static str,
    pub value: Knob,
    pub bound: Bound,
    pub reason: &'static str,
}

impl Bound {
    /// NaN fails every comparison, so a `v < 0.0 || v > 1.0` rejection would let it through.
    fn holds(self, value: Knob) -> bool {
        match (self, value) {
            (Bound::UnitFraction, Knob::Float(v)) => v.is_finite() && (0.0..=1.0).contains(&v),
            (Bound::AtLeastOneWhenSet, Knob::OptionalCount(v)) => v.is_none_or(|n| n >= 1),
            (Bound::AtLeastWhenSet(least), Knob::OptionalCount(v)) => v.is_none_or(|n| n >= least),
            // A mismatched bound and value indicate a table bug. Fail validation.
            (Bound::UnitFraction, Knob::OptionalCount(_))
            | (Bound::AtLeastOneWhenSet | Bound::AtLeastWhenSet(_), Knob::Float(_)) => false,
        }
    }

    fn requirement(self) -> String {
        match self {
            Bound::UnitFraction => "Must be a finite value from 0.0 to 1.0".to_string(),
            Bound::AtLeastOneWhenSet => "Must be at least 1 when set".to_string(),
            Bound::AtLeastWhenSet(least) => format!("Must be at least {least} when set"),
        }
    }
}

impl fmt::Display for Knob {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Knob::Float(v) => write!(f, "{v}"),
            Knob::OptionalCount(Some(n)) => write!(f, "{n}"),
            Knob::OptionalCount(None) => f.write_str("unset"),
        }
    }
}

pub(crate) fn rows(config: &RouterConfig) -> [Row; 4] {
    [
        Row {
            field: "worker_warmup_share",
            value: Knob::Float(config.worker_warmup_share),
            bound: Bound::UnitFraction,
            reason: "the share of cache misses offered to warming workers",
        },
        Row {
            field: "worker_warmup_thin_ratio",
            value: Knob::Float(config.worker_warmup_thin_ratio),
            bound: Bound::UnitFraction,
            reason: "the share of the fleet's index level under which a worker is thin; \
                     0 keeps the age rule alone",
        },
        Row {
            field: "multimodal_max_inflight_bytes",
            value: Knob::OptionalCount(
                config
                    .multimodal_max_inflight_bytes
                    .map(|bytes| u64::try_from(bytes).unwrap_or(u64::MAX)),
            ),
            bound: Bound::AtLeastWhenSet(INFLIGHT_UNIT_BYTES as u64),
            reason: "the budget of media bytes in flight, counted in units of 1024 bytes; \
                     below one unit it rounds to 0 and would refuse every request carrying \
                     media, unset holds an unbounded amount",
        },
        Row {
            field: "rdma_slot_ttl_s",
            value: Knob::OptionalCount(config.rdma_slot_ttl_s),
            bound: Bound::AtLeastOneWhenSet,
            reason: "the seconds a leased RDMA pixel slot lives; unset derives the TTL from \
                     the worker's hold",
        },
    ]
}

/// Every row holds, or the first that does not as the configuration error.
pub(crate) fn validate(config: &RouterConfig) -> ConfigResult<()> {
    rows(config)
        .into_iter()
        .find(|row| !row.bound.holds(row.value))
        .map_or(Ok(()), |row| {
            Err(ConfigError::InvalidValue {
                field: row.field.to_string(),
                value: row.value.to_string(),
                reason: format!("{} ({})", row.bound.requirement(), row.reason),
            })
        })
}

#[cfg(test)]
#[path = "../../tests/unit/config/bounds/tests.rs"]
mod tests;
