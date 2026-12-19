//! JSON for hosts that expose sampled decisions outside the control call.

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use super::DecisionRecord;
use crate::engine::{
    decision::{Decision, LiftedVeto, LimitAmount, PairSide, ShedReason, Target},
    framework::Engine,
    view::WorkerId,
};

const fn shed_reason(reason: ShedReason) -> &'static str {
    match reason {
        ShedReason::Saturated => "SHED_REASON_SATURATED",
        ShedReason::FlowLimit => "SHED_REASON_FLOW_LIMIT",
        ShedReason::NoEndpoints => "SHED_REASON_NO_ENDPOINTS",
        ShedReason::PolicyDeclined => "SHED_REASON_POLICY_DECLINED",
        ShedReason::Deadline => "SHED_REASON_DEADLINE",
    }
}

const fn limit_amount(amount: LimitAmount) -> &'static str {
    match amount {
        LimitAmount::Requests => "LIMIT_AMOUNT_REQUESTS",
        LimitAmount::Tokens => "LIMIT_AMOUNT_TOKENS",
        LimitAmount::OutputTokens => "LIMIT_AMOUNT_OUTPUT_TOKENS",
        LimitAmount::UncachedTokens => "LIMIT_AMOUNT_UNCACHED_TOKENS",
        LimitAmount::CachedTokens => "LIMIT_AMOUNT_CACHED_TOKENS",
        LimitAmount::InputTokens => "LIMIT_AMOUNT_INPUT_TOKENS",
    }
}

const fn lifted(veto: LiftedVeto) -> &'static str {
    match veto {
        LiftedVeto::None => "LIFTED_VETO_NONE",
        LiftedVeto::Overload => "LIFTED_VETO_OVERLOAD",
        LiftedVeto::Liveness => "LIFTED_VETO_LIVENESS",
    }
}

fn stated(value: Value) -> Value {
    match value {
        Value::Object(fields) => {
            let held = fields.into_iter().filter(|(_, held)| !held.is_null());
            Value::Object(held.map(|(name, held)| (name, stated(held))).collect())
        }
        Value::Array(items) => Value::Array(items.into_iter().map(stated).collect()),
        other => other,
    }
}

impl DecisionRecord {
    /// Uses the contract's `DecisionRecord` field and enum names at every level. Plan, profile
    /// and stage names require a matching generation and binding ([`Self::names`]). Missing
    /// options and unrecorded fields are omitted. Zero, `false` and empty lists remain.
    ///
    /// To preserve precision, 64-bit integers are decimal strings. Narrower integers and finite
    /// scores are numbers. A nonfinite score leaves its row intact without `score`. Time is in
    /// wall-clock microseconds since the Unix epoch.
    ///
    /// The trace writes `shadow_target` as `shadow_pick`. JSON omits `request_id`, `gateway_id`
    /// and the decode shadow fields, which no kept record sets yet. Extra fields are the
    /// binding's `shadow`, a shed's `side` when named (`prefill` or `decode`) and host addresses
    /// when available (`url` for targets and top rows, `decode_url` for a pair's decode worker).
    #[must_use]
    pub fn json(&self, engine: &Engine, url: &dyn Fn(WorkerId) -> Option<String>) -> Value {
        let trace = self.decision.trace();
        let age = Instant::now().saturating_duration_since(self.at);
        let at = SystemTime::now().checked_sub(age);
        let since = at.and_then(|at| at.duration_since(UNIX_EPOCH).ok());
        let micros = since.and_then(|since| i64::try_from(since.as_micros()).ok());
        let names = self.names(engine);
        let names = names.as_ref();
        let target = |target: &Target| {
            json!({
                "id": target.id.0.to_string(),
                "dp_rank": target.dp_rank,
                "url": url(target.id),
                "pair": target.pair.map(|pair| json!({
                    "decode_id": pair.decode_id.0.to_string(),
                    "decode_dp_rank": pair.decode_dp_rank,
                    "decode_url": url(pair.decode_id),
                })),
            })
        };
        let (outcome, held) = match &self.decision {
            Decision::Pick(pick) => {
                let targets: Vec<Value> = pick.targets.iter().map(target).collect();
                ("pick", json!({ "targets": targets }))
            }
            Decision::Shed(shed) => (
                "shed",
                json!({
                    "reason": shed_reason(shed.reason),
                    "emptied_by": shed.emptied_by,
                    "retry_after_secs": shed.retry_after_secs,
                    "wait_allowed": shed.wait_allowed,
                    "amount": shed.amount.map(limit_amount),
                    "side": shed.side.map(PairSide::as_str),
                }),
            ),
            Decision::Queue(queue) => (
                "queue",
                json!({
                    "ticket": queue.ticket.to_string(),
                    "max_wait_micros": queue.max_wait_micros,
                }),
            ),
        };
        let top = trace.top.iter().take(usize::from(trace.top_len));
        let top: Vec<Value> = top
            .map(|&(id, score)| {
                json!({ "worker_id": id.0.to_string(), "score": score, "url": url(id) })
            })
            .collect();
        stated(json!({
            "generation": trace.generation.to_string(),
            "binding": self.binding,
            "decision": {
                (outcome): held,
                "trace": {
                    "profile": trace.made_under().unwrap_or_default(),
                    "no_profile": trace.made_under().is_none(),
                    "survivors": trace.survivors.get(),
                    "drew_first": trace.drew_first(),
                    "top": top,
                    "seed": trace.seed.to_string(),
                    "generation": trace.generation.to_string(),
                    "lifted": lifted(trace.lifted),
                    "shadow_pick": self.shadow_target.map(|picked| picked.0.to_string()),
                },
            },
            "at_unix_micros": micros.map(|micros| micros.to_string()),
            "plan_name": names.map(|names| names.plan),
            "profile_name": names.map(|names| names.profile.as_str()),
            "picker_name": names.map(|names| names.picker.as_str()),
            "filter_names": names.map(|names| names.filters.as_slice()),
            "scorer_names": names.map(|names| names.scorers.as_slice()),
            "shadow": self.shadow.map(|said| said.as_str()),
        }))
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/explain/json/tests.rs"]
mod tests;
