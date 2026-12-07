//! The `overload_limits` section: each limit's checks, and the limits of
//! each role built for the host that judges them at a worker's load
//! reports.
//!
//! A limit sums names of a worker's load report, as `has-room` sums
//! them: the `load.` fields and the signals the document declares. It is
//! judged at each report, off a request's path, so it reads no send of
//! the host's and no value of a request. Its capacity is a number or a
//! declared signal, as `has-room`'s and an admission's load limit's are.
//!
//! A host judges the limits where it builds its workers from the document
//! it runs in its own process: its catalog says so
//! ([`StageRegistry::judging_overload_limits`]). Over any other catalog a
//! document that lists a limit is refused as not in this build: no
//! worker would be judged by it.
//!
//! [`StageRegistry::judging_overload_limits`]: crate::stages::registry::StageRegistry::judging_overload_limits

use super::{named_term, profile::capacity_of, At, Deferred, Named};
use crate::{
    document::spec::{
        OverloadLimit, PolicySpec, SpecError, COST_PARAMETER_LIMIT, MAX_OVERLOAD_LIMITS,
    },
    load::signals::SignalColumn,
    stages::cost_terms::CostTerm,
};

/// What this build lacks where a document lists an overload limit and its
/// host judges none.
const UNJUDGED: &str = "overload limits, judged by a host that builds its workers from the \
                        document it runs in its own process";

/// One limit as its names resolve: the report's fields and the declared
/// signals it sums, each with its coefficient, its line under a capacity
/// of one where a signal holds the capacity, the signal that does, and
/// its reopen share.
#[cfg_attr(
    not(feature = "in-process"),
    expect(
        dead_code,
        reason = "only a build that judges the limits reads a resolved limit"
    )
)]
pub(crate) struct Resolved {
    pub(crate) terms: Vec<(CostTerm, f64)>,
    pub(crate) signals: Vec<(SignalColumn, f64)>,
    pub(crate) line: f64,
    pub(crate) capacity: Option<SignalColumn>,
    pub(crate) reopen: f64,
}

/// The limit at `at`, checked and resolved over the document's `signals`.
///
/// # Errors
///
/// A sum of no name; a coefficient that is zero, not finite, or past the
/// bound of a cost's parameter; a name that is neither a field of a
/// worker's load report nor a signal the document declares; a capacity
/// that is neither a finite number above zero nor such a signal; a
/// headroom out of `[0, 1)`; a reopen share out of `(0, 1]`.
pub(crate) fn resolve(
    limit: &OverloadLimit,
    signals: &[SignalColumn],
    at: &At,
) -> Result<Resolved, SpecError> {
    if limit.used.is_empty() {
        return Err(at.bad("used", "{}", "at least one name with its coefficient"));
    }
    let mut terms = Vec::with_capacity(limit.used.len());
    let mut signal_terms = Vec::new();
    for (name, &coefficient) in &limit.used {
        let finite = coefficient.is_finite() && coefficient.abs() <= COST_PARAMETER_LIMIT;
        if coefficient == 0.0 || !finite {
            return Err(at.bad(
                "used",
                format!("{name}: {coefficient}"),
                "a coefficient other than zero, of magnitude at most 1e15",
            ));
        }
        match named_term(signals, at, "used", name)? {
            Named::Field(term) if term.reads_load() => terms.push((term, coefficient)),
            Named::Field(_) => {
                return Err(at.bad(
                    "used",
                    name,
                    "a `load.` field or a declared signal: a limit is judged at a worker's load \
                     report, which states no send and no request",
                ));
            }
            Named::Signal(column) => signal_terms.push((column, coefficient)),
        }
    }
    let (capacity, by_signal) = capacity_of(&limit.capacity, signals, at)?;
    let headroom = limit.headroom;
    if !(0.0..1.0).contains(&headroom) {
        return Err(at.bad("headroom", headroom, "a share from 0 to under 1"));
    }
    let reopen = limit.reopen;
    if !(reopen > 0.0 && reopen <= 1.0) {
        return Err(at.bad("reopen", reopen, "a share above 0, at most 1"));
    }
    Ok(Resolved {
        terms,
        signals: signal_terms,
        line: (1.0 - headroom) * capacity,
        capacity: by_signal,
        reopen,
    })
}

/// A role's list, refused by its path past [`MAX_OVERLOAD_LIMITS`] limits.
fn check_count(role: &str, limits: &[OverloadLimit]) -> Result<(), SpecError> {
    if limits.len() > MAX_OVERLOAD_LIMITS {
        return Err(SpecError::BadField {
            path: format!("overload_limits.{role}"),
            value: format!("{} limits", limits.len()),
            reason: "a list of at most 4 limits",
        });
    }
    Ok(())
}

/// The section's checks, each refused by its path: at most
/// [`MAX_OVERLOAD_LIMITS`] limits a role, and each limit's own
/// ([`resolve`]). `judged` is the catalog's word that its host judges the
/// limits: a section that lists one under any other host is noted in
/// `deferred`.
pub(super) fn check_overload_limits(
    spec: &PolicySpec,
    signals: &[SignalColumn],
    judged: bool,
    deferred: &mut Deferred,
) -> Result<(), SpecError> {
    for (role, limits) in spec.overload_limits.roles() {
        check_count(role, limits)?;
        for (index, limit) in limits.iter().enumerate() {
            resolve(
                limit,
                signals,
                &At::new(format!("overload_limits.{role}[{index}]")),
            )?;
        }
    }
    if spec.overload_limits.any() && !judged {
        deferred.note("overload_limits".to_owned(), UNJUDGED);
    }
    Ok(())
}

#[cfg(feature = "in-process")]
mod built {
    use std::sync::Arc;

    use smg_worker::health::overload::{OverloadLimits, RoleOverloadLimits};

    use super::{
        super::{check_signals, resolve_signals},
        check_count, resolve, At, SpecError,
    };
    use crate::{
        document::spec::{OverloadLimit, PolicySpec},
        engine::view::Role,
        load::overload_limits::{LimitRule, ReportLimits},
    };

    impl PolicySpec {
        /// The document's overload limits, built for each role that lists
        /// one: what a host that runs the document in its own process hands
        /// the workers it builds ([`RoleOverloadLimits`]). A role that lists
        /// none has none, and keeps the host's default thresholds.
        ///
        /// # Errors
        ///
        /// A limit, a role's count of limits or a declared signal that the
        /// document's own check refuses, by its path: the bounds a built
        /// limit is judged under hold for a document no check has read.
        pub fn role_overload_limits(&self) -> Result<RoleOverloadLimits, SpecError> {
            check_signals(&self.signals)?;
            let signals = resolve_signals(&self.signals);
            let section = &self.overload_limits;
            let built = |role: Role, name: &str, limits: &[OverloadLimit]| {
                if limits.is_empty() {
                    return Ok(None);
                }
                check_count(name, limits)?;
                let rules = limits
                    .iter()
                    .enumerate()
                    .map(|(index, limit)| {
                        let at = At::new(format!("overload_limits.{name}[{index}]"));
                        let resolved = resolve(limit, &signals, &at)?;
                        Ok(LimitRule {
                            terms: resolved.terms,
                            signals: resolved.signals,
                            line: resolved.line,
                            capacity: resolved.capacity,
                            reopen: resolved.reopen,
                        })
                    })
                    .collect::<Result<Vec<_>, SpecError>>()?;
                let limits: Arc<dyn OverloadLimits> = Arc::new(ReportLimits::new(role, rules));
                Ok::<_, SpecError>(Some(limits))
            };
            let mut table = RoleOverloadLimits::default();
            table.regular = built(Role::Single, "regular", &section.regular)?;
            table.prefill = built(Role::Prefill, "prefill", &section.prefill)?;
            table.decode = built(Role::Decode, "decode", &section.decode)?;
            table.encode = built(Role::Encode, "encode", &section.encode)?;
            Ok(table)
        }
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/document/spec/validate/overload_limits/tests.rs"]
mod tests;
