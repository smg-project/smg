use std::collections::BTreeMap;

use super::{named_as_a_signal, At, SIGNAL_NAME_FORM};
use crate::{
    document::spec::{
        routing_key::ISSUED_BYTES, KeySourceSpec, RoutingKeySpec, SessionsSpec, SpecError,
        ViewSpec, KEY_BYTES,
    },
    engine::{
        framework::Plan,
        sticky_sessions::{SessionRule, SessionSides},
    },
};

pub(super) fn check_session_rules(
    sessions: &BTreeMap<String, SessionsSpec>,
) -> Result<(), SpecError> {
    for (name, rule) in sessions {
        if !named_as_a_signal(name) {
            return Err(SpecError::BadField {
                path: "sessions".to_owned(),
                value: name.clone(),
                reason: SIGNAL_NAME_FORM,
            });
        }
        let at = At::new(format!("sessions.{name}"));
        at.nonzero("ttl_s", Some(rule.ttl_s))?;
        at.nonzero("sweep_s", Some(rule.sweep_s))?;
        at.nonzero("inflight_cap", Some(rule.inflight_cap))?;
        // A sweep for ever under a finite idle time would forget no key.
        if rule.sweep_s == u32::MAX && rule.ttl_s != u32::MAX {
            return Err(at.bad("sweep_s", rule.sweep_s, "finite while ttl_s is"));
        }
        if let Err(reason) = sides_named(rule) {
            let named = rule.sides.as_deref().unwrap_or_default();
            return Err(at.bad("sides", format!("{named:?}"), reason));
        }
    }
    Ok(())
}

pub(super) fn check_sessions<'a>(
    name: &str,
    view: &'a ViewSpec,
    index: usize,
) -> Result<&'a RoutingKeySpec, SpecError> {
    view.routing_key.as_ref().ok_or_else(|| {
        At::new(format!("bindings[{index}]")).bad(
            "sessions",
            format!("{name:?}"),
            "left out while the spec names no view.routing_key",
        )
    })
}

/// The target's header is no id source where it is also a session's source: a request names a
/// worker by its number, and an id is no number.
pub(super) fn check_issued_id(
    sessions: &SessionsSpec,
    name: &str,
    index: usize,
    issues_session_ids: bool,
    block: &RoutingKeySpec,
) -> Result<Option<(String, &'static str)>, SpecError> {
    if !issues_session_ids {
        let at = At::new(format!("sessions.{name}"));
        return Ok(Some((at.field("issue_session_id"), "issuing a session id")));
    }
    let refused = |reason| SpecError::BadSessions {
        index,
        rule: name.to_owned(),
        name: "issue_session_id",
        reason,
    };
    if sessions.ttl_s == u32::MAX {
        let reason = "left out while ttl_s is 4294967295: an issued id's pin would never leave";
        return Err(refused(reason));
    }
    let target = block.sources.iter().find(|source| source.target);
    let target = target.and_then(|source| source.header.as_ref());
    let takes = |source: &KeySourceSpec| {
        let cap = usize::try_from(source.max_bytes.unwrap_or(KEY_BYTES));
        let session = source.header.is_some() && !source.client && !source.target;
        session && source.header.as_ref() != target && cap.is_ok_and(|cap| cap >= ISSUED_BYTES)
    };
    if !block.sources.iter().any(takes) {
        return Err(refused(
            "left out while no header of the key takes an id's 32 bytes",
        ));
    }
    Ok(None)
}

/// The rule covers no encode side: a gateway's sticky map keeps no pin of one.
fn session_sides(
    sessions: &SessionsSpec,
    rule: &str,
    index: usize,
    plan: Plan,
) -> Result<SessionSides, SpecError> {
    let refused = |reason| SpecError::BadSessions {
        index,
        rule: rule.to_owned(),
        name: "sides",
        reason,
    };
    if sessions.sides.is_some() && matches!(plan, Plan::Single) {
        return Err(refused(
            "left out under the single plan: a single request has one side",
        ));
    }
    sides_named(sessions).map_err(refused)
}

fn sides_named(sessions: &SessionsSpec) -> Result<SessionSides, &'static str> {
    let Some(named) = &sessions.sides else {
        return Ok(SessionSides::Any);
    };
    let mut covered = [false; 2];
    for side in named {
        let at = match side.as_str() {
            "prefill" => 0,
            "decode" => 1,
            _ => return Err("`prefill`, `decode` or both: a rule covers no other side"),
        };
        if std::mem::replace(&mut covered[at], true) {
            return Err("a list that names each side once");
        }
    }
    match covered {
        [true, true] => Ok(SessionSides::Any),
        [true, false] => Ok(SessionSides::Prefill),
        [false, true] => Ok(SessionSides::Decode),
        [false, false] => Err("a list of one side at least: leave it out for both"),
    }
}

/// The schema's largest cap is no cap, and its largest idle time or sweep is for ever.
pub(super) fn session_rule(
    sessions: &SessionsSpec,
    rule: &str,
    index: usize,
    plan: Plan,
) -> Result<SessionRule, SpecError> {
    let forever = |secs: u32| secs == u32::MAX;
    Ok(SessionRule {
        assignment: sessions.assignment,
        inflight_cap: if sessions.inflight_cap == u16::MAX {
            0
        } else {
            sessions.inflight_cap
        },
        ttl_micros: (!forever(sessions.ttl_s)).then(|| u64::from(sessions.ttl_s) * 1_000_000),
        sweep_micros: if forever(sessions.ttl_s) {
            0
        } else {
            u64::from(sessions.sweep_s) * 1_000_000
        },
        recovery: sessions.recovery,
        rule_placed: sessions.rule_placed,
        sides: session_sides(sessions, rule, index, plan)?,
    })
}
