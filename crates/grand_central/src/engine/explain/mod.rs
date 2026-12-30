//! A seat's holder counts picks and sheds before locking the ring for one push; a reader locks it
//! for one scan.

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
    /// A decode decided after prefill uses the pair's binding regardless of the stated phase.
    pub binding: Option<u32>,
    pub at: Instant,
    pub shadow: Option<ShadowKind>,
    pub shadow_target: Option<WorkerId>,
    pub decode_shadow: Option<ShadowKind>,
    pub decode_shadow_target: Option<WorkerId>,
    gateway: GatewayId,
    request: u64,
}

/// The plan, profile, picker, filter and scorer names a decision ran under, from its generation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct DecisionNames {
    pub plan: &'static str,
    pub profile: String,
    pub picker: String,
    pub filters: Vec<String>,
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
        if let Some(profile) = engine.profile_under(binding, at) {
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
