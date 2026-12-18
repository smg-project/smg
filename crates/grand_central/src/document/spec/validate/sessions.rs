//! The checks of a document's sessions rules: each rule's own shape where
//! the document lists it, what a rule owes the binding that names it, and
//! the rule as the engine runs it.

use std::collections::BTreeMap;

use super::{check_header_name, check_unique, named_as_a_signal, At, SIGNAL_NAME_FORM};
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

/// Checks the sticky rules the spec lists under `sessions`: each name, which
/// is written as a signal's, and each rule's own shape by its path. A rule
/// that no binding names is checked for that shape too, and pins nothing.
/// A spec names its key's sources once: under `view.routing_key` no rule
/// spells them itself, a binding's rule or not. What a rule owes the binding
/// that names it under no such block is checked at that binding
/// ([`check_sessions`]).
pub(super) fn check_session_rules(
    sessions: &BTreeMap<String, SessionsSpec>,
    view: &ViewSpec,
    denied: &[&str],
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
        // Under `view.routing_key` the rule's own spelling is refused by
        // name: its sticky header, with which its `headers` stand or fall
        // ([`check_session_headers`]).
        if view.routing_key.is_some() && !rule.sticky_header.is_empty() {
            let reason = "left out while the spec names view.routing_key";
            return Err(at.bad("sticky_header", &rule.sticky_header, reason));
        }
        check_session_headers(rule, view, denied, &at)?;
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

/// What the sticky rule `name` owes a binding that names it under a spec
/// that writes no `view.routing_key`: its sticky header, the one source of
/// the binding's key. Under the view's block no listed rule writes one
/// ([`check_session_rules`]).
pub(super) fn check_sessions(
    sessions: &SessionsSpec,
    name: &str,
    view: &ViewSpec,
    index: usize,
) -> Result<(), SpecError> {
    if view.routing_key.is_none() && sessions.sticky_header.is_empty() {
        return Err(SpecError::BadSessions {
            index,
            rule: name.to_owned(),
            name: "sticky_header",
            reason: "named while the spec names no view.routing_key",
        });
    }
    Ok(())
}

/// The headers a sessions rule names itself: each a header name on the
/// view's allow-list, the sticky header among the listed ones.
fn check_session_headers(
    sessions: &SessionsSpec,
    view: &ViewSpec,
    denied: &[&str],
    at: &At,
) -> Result<(), SpecError> {
    // A rule may write no sticky header: under the spec's
    // `view.routing_key` a binding owes the rule none.
    let sticky = Some(&sessions.sticky_header).filter(|name| !name.is_empty());
    if let Some(sticky) = sticky {
        check_header_name(sticky, at.field("sticky_header"), denied)?;
    }
    for (i, header) in sessions.headers.iter().enumerate() {
        check_header_name(header, format!("{}.headers[{i}]", at.0), denied)?;
    }
    check_unique(&sessions.headers, &at.field("headers"))?;
    let Some(sticky) = sticky else {
        // No binding can follow a rule that lists `headers` and names no
        // sticky header: under `view.routing_key` a binding owes the rule
        // no header at all, and under no block it owes a sticky header.
        if !sessions.headers.is_empty() {
            let listed = format!("{:?}", sessions.headers);
            let reason = "left out while the rule names no sticky_header";
            return Err(at.bad("headers", listed, reason));
        }
        return Ok(());
    };
    if !sessions.headers.is_empty() && !sessions.headers.contains(sticky) {
        return Err(at.bad("sticky_header", sticky, "one of the rule's `headers`"));
    }
    if !view.headers.contains(sticky) {
        return Err(SpecError::HeaderNotAllowed {
            path: at.field("sticky_header"),
            name: sticky.clone(),
        });
    }
    for header in &sessions.headers {
        if !view.headers.contains(header) {
            return Err(SpecError::HeaderNotAllowed {
                path: at.field("headers"),
                name: header.clone(),
            });
        }
    }
    Ok(())
}

/// A sessions rule that issues a session id to a request that brings no
/// key (`issue_session_id`).
///
/// A host says on its catalog that it issues ids. One that issues none
/// refuses the word in the words it always did, whatever else the rule
/// says: it would take a word that does nothing there.
///
/// The id comes back in a request header. So a source of the spec's key
/// is a header that takes an id's bytes, as a rule's own headers do. The
/// target's header takes none where it is a session's source too: a request
/// names a worker by the number under it, and an id is no number.
///
/// A client that never sends its id back leaves one pin a request. A rule
/// that never expires sweeps none of them, so its table would fill and
/// then pin no new session: such a rule takes no issued id.
///
/// The answer is the word's path and what this build lacks for it, where
/// the host issues no ids.
pub(super) fn check_issued_id(
    sessions: &SessionsSpec,
    name: &str,
    index: usize,
    issues_session_ids: bool,
    routing_key: Option<&RoutingKeySpec>,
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
    let Some(block) = routing_key else {
        return Ok(None);
    };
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

/// The sides of a pair a sessions rule covers (`sides`): both where the
/// document names none. The field is a pair's: the `pd-pair` plan's, and
/// the `epd` plan's for its pair. A single request has one side and takes
/// no list. A list names `prefill`, `decode` or both, each once. The rule
/// covers no encode side: a gateway's sticky map keeps no pin of one.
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

/// The sides that a rule's `sides` names, or what the list is not: a list
/// of the two words, each once and one at least. It is the rule's own
/// shape, whatever the plan of a binding that names the rule
/// ([`check_session_rules`]).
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

/// The sessions rule as the engine runs it: the schema's largest cap is no
/// cap, its largest idle time or sweep is for ever (a sweep for ever under a
/// finite idle time is refused, as nothing would forget the keys; an idle
/// time for ever sweeps nothing). The rule runs under the `single` plan, and
/// on the sides of a `pd-pair` plan it covers: each side of a pair's pick states
/// its own word for whether its stages hear of it. A rule that keeps what
/// it places from the profile runs in the build of either host. A host
/// that makes the lifecycle's calls by the decision in its own hand tells
/// each side by the pick it holds. One that tells a lease's words off a
/// file of leases, as the standalone controller does, tells each side by
/// the word its file keeps for that side.
/// Under a cap each side's records carry the count of its key's requests
/// in flight, as a single's do.
///
/// Under the `epd` plan the rule runs on the pair's two sides, or on the
/// one its `sides` names, each by its own session. It places no item: an
/// item goes by its side's policy.
/// The rule is in both builds, whichever word it states of what it places:
/// an encode request's pair is filed as a pair's is. Under a cap each
/// side's records carry the count as a pair's do.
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
