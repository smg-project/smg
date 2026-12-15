//! A seat's holder counts picks and sheds before locking the ring for one push. A reader
//! locks it for one scan. In a gateway process, each calling thread counts separately and
//! threads share one ring per document (`InProcess::explained`).

#![cfg_attr(
    not(any(test, feature = "in-process")),
    expect(
        dead_code,
        reason = "Only an engine built under `in-process` keeps sampled records: a served controller's, and the one in a gateway's own process."
    )
)]

use std::{collections::VecDeque, time::Instant};

use crate::{
    document::spec::PlanName,
    engine::{
        decision::{Decision, ShadowKind},
        explain::shadow::Shadowed,
        framework::{Engine, Plan},
        view::{fingerprint, WorkerId},
    },
    store::GatewayId,
};

#[cfg(feature = "in-process")]
mod json;
pub(crate) mod shadow;

const SLOTS: usize = 1_024;

/// A sampled decision keyed by gateway and request fingerprint. The record omits the raw
/// request ID, routing value, session key, headers, prompt and credentials.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecisionRecord {
    /// The trace carries the generation. When one pick decides an in-process request,
    /// its drawn pick trace has one target and no survivors counted.
    pub decision: Decision,
    /// Binding position in that generation, if matched. A decode decided after prefill uses
    /// the pair's binding regardless of the stated phase.
    pub binding: Option<u32>,
    /// The instant the request was taken.
    pub at: Instant,
    /// The binding's shadow outcome when due, or the prefill side's for a pair.
    pub shadow: Option<ShadowKind>,
    /// The first target of the shadow's pick.
    pub shadow_target: Option<WorkerId>,
    /// The decode side's shadow outcome when due.
    pub decode_shadow: Option<ShadowKind>,
    /// The first target of the decode side's shadow.
    pub decode_shadow_target: Option<WorkerId>,
    gateway: GatewayId,
    request: u64,
}

/// Names from the deciding generation. Profile and stage names stay empty for decisions
/// made before any profile or under a profile outside a pair's binding. For `single`, use
/// the trace's profile even when it differs from the binding's. A canary or a request
/// with `override: allowed` may select another profile.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct DecisionNames {
    /// The binding's plan, spelled as in the policy document.
    pub plan: &'static str,
    /// The profile named by the trace.
    pub profile: String,
    pub picker: String,
    /// The profile's filters, in their declared order.
    pub filters: Vec<String>,
    /// The profile's scorers, in their declared order.
    pub scorers: Vec<String>,
}

impl DecisionRecord {
    /// Reads names if `engine` has the recorded generation number and binding.
    #[must_use]
    pub fn names(&self, engine: &Engine) -> Option<DecisionNames> {
        let trace = self.decision.trace();
        if trace.generation != engine.generation() {
            return None;
        }
        let binding = engine.binding_at(self.binding?)?;
        let plan = match binding.plan {
            Plan::Single => PlanName::Single,
            Plan::PdPair => PlanName::PdPair,
            Plan::Epd { .. } => PlanName::Epd,
        };
        let mut names = DecisionNames {
            plan: plan.name(),
            ..DecisionNames::default()
        };
        let Some(at) = trace.made_under() else {
            return Some(names);
        };
        let named = || {
            let named = engine.profiles().get(usize::from(at));
            let named = named.filter(|_| binding.plan == Plan::Single);
            named.map(|profile| &**profile)
        };
        if let Some(profile) = engine.profile_under(binding, at).or_else(named) {
            names.profile.clone_from(&profile.name);
            profile.picker.name().clone_into(&mut names.picker);
            names.filters = profile
                .filters
                .iter()
                .map(|f| f.name().to_owned())
                .collect();
            names.scorers = profile
                .scorers
                .iter()
                .map(|w| w.scorer.name().to_owned())
                .collect();
        }
        Some(names)
    }
}

/// A decider without a term uses its document number as the sampling term.
#[derive(Clone, Copy, Default)]
pub(crate) struct SampleCount {
    term: u64,
    generation: u64,
    count: u32,
}

impl SampleCount {
    #[cfg(feature = "in-process")]
    pub(crate) const NEW: Self = Self {
        term: 0,
        generation: 0,
        count: 0,
    };

    /// Counts a pick or shed, restarting under a new term or generation.
    /// Returns true when the count reaches the sampling rate.
    pub(crate) fn keeps(&mut self, term: u64, engine: &Engine, decision: &Decision) -> bool {
        matches!(decision, Decision::Pick(_) | Decision::Shed(_)) && self.steps(term, engine)
    }

    /// Like [`Self::keeps`] for a known pick or shed, even before the pick has a `Decision`.
    pub(crate) fn steps(&mut self, term: u64, engine: &Engine) -> bool {
        let generation = engine.generation();
        if self.term != term || self.generation != generation {
            *self = Self {
                term,
                generation,
                count: 0,
            };
        }
        self.count += 1;
        if self.count != engine.explain_sample() {
            return false;
        }
        self.count = 0;
        true
    }
}

#[derive(Debug, Default)]
pub(crate) struct Samples {
    records: VecDeque<DecisionRecord>,
    term: u64,
}

impl Samples {
    /// A new leadership term starts with an empty ring, allocated on first write. Supply the
    /// binding position if matched, when the request was taken, the gateway and the stated ID.
    #[cold]
    pub(crate) fn push(
        &mut self,
        term: u64,
        binding: Option<u32>,
        (at, gateway, id): (Instant, GatewayId, &[u8]),
        decision: &Decision,
        shadow: Option<Shadowed>,
        sides: [Option<Shadowed>; 2],
    ) {
        debug_assert!(
            matches!(decision, Decision::Pick(_) | Decision::Shed(_)),
            "a record is a pick's or a shed's: the count keeps no other"
        );
        if self.term != term {
            *self = Self {
                term,
                ..Self::default()
            };
        }
        if self.records.capacity() == 0 {
            self.records = VecDeque::with_capacity(SLOTS);
        }
        if self.records.len() == SLOTS {
            self.records.pop_front();
        }
        let [prefill, decode] = sides;
        self.records.push_back(DecisionRecord {
            decision: *decision,
            binding,
            at,
            shadow: shadow.or(prefill).map(|said| said.kind),
            shadow_target: shadow.or(prefill).and_then(|said| said.first),
            decode_shadow: decode.map(|said| said.kind),
            decode_shadow_target: decode.and_then(|said| said.first),
            gateway,
            request: fingerprint(id),
        });
    }

    /// The last record of this key at the seat, from the lead being read.
    pub(crate) fn find(
        &self,
        term: u64,
        gateway: GatewayId,
        request: u64,
    ) -> Option<DecisionRecord> {
        if self.term != term {
            return None;
        }
        self.records
            .iter()
            .rev()
            .find(|record| record.gateway == gateway && record.request == request)
            .copied()
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/explain/tests.rs"]
mod tests;
