use std::{
    sync::{atomic::Ordering, Arc},
    time::Instant,
};

use smg_worker::{identity::basic::Worker, load::state::LoadSnapshot};

use super::{
    made::Made,
    single::{self, Stepped, WholeDecision},
    InProcess, Loaded, PoolMembers,
};
use crate::engine::{
    decision::Decision,
    decision_engine::{DecideOutcome, Request, RequestMaker},
    explain::shadow::{Shadow, ShadowCount, ShadowSide, Shadowed, ShadowsRead},
    framework::{Engine, ShadowRows},
    records,
    view::{Constraints, RequestFacts},
};

struct WithShadow<'a> {
    binding: (u32, ShadowRows, records::with_shadow::Lends<'a>),
    host_named: bool,
    outcome: &'a mut Shadow,
}

impl WholeDecision for WithShadow<'_> {
    fn decide(
        &mut self,
        engine: &Engine,
        records: &records::PoolRecords,
        workers: &[Arc<dyn Worker>],
        live: &records::Live<'_>,
        facts: &mut RequestFacts<'_>,
        cx: &Constraints<'_>,
    ) -> Decision {
        // A shadow that reads or shows a lent map's head and is not known held to the live
        // profile's test is owed rows no caller builds, so it is not run and is counted as skipped.
        let (at, rows, lends) = self.binding;
        let named = if self.host_named { None } else { facts.named };
        let head = named.and_then(|named| named.tree);
        let rows = match rows {
            ShadowRows::Same | ShadowRows::SameShown
                if head.is_some_and(|head| head.counted) && !engine.shadow_held_alike(at) =>
            {
                ShadowRows::Own
            }
            rows => rows,
        };
        let binding = (at, rows, lends);
        let (decided, outcome) =
            records::with_shadow::decide(engine, records, workers, live, facts, cx, binding);
        *self.outcome = outcome;
        decided
    }
}

struct ShadowByRequest<'a> {
    rows: u16,
    lends: records::with_shadow::Lends<'a>,
    outcome: &'a mut Shadow,
}

impl WholeDecision for ShadowByRequest<'_> {
    const KEYED: bool = false;
    const BY_REQUEST: bool = true;

    #[inline(always)]
    fn rows(&self) -> u16 {
        self.rows
    }

    fn decide(
        &mut self,
        engine: &Engine,
        records: &records::PoolRecords,
        workers: &[Arc<dyn Worker>],
        live: &records::Live<'_>,
        facts: &mut RequestFacts<'_>,
        cx: &Constraints<'_>,
    ) -> Decision {
        let lends = self.lends;
        let (decided, outcome) = records::with_shadow::decide_by_request(
            engine, records, workers, live, facts, cx, lends,
        );
        *self.outcome = outcome;
        decided
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Beside {
    Shadow(Shadowed),
    Kept(Option<Shadowed>),
}

impl Beside {
    pub(super) const fn shadow(self) -> Option<Shadowed> {
        match self {
            Self::Shadow(said) => Some(said),
            Self::Kept(said) => said,
        }
    }

    pub(super) fn keep(said: &mut Option<Self>) {
        *said = Some(Self::Kept(said.and_then(Self::shadow)));
    }
}

#[inline(never)]
pub(super) fn issued(
    own: Loaded<'_, '_>,
    decision: Decision,
    request: &Request<'_>,
    now: Instant,
    said: Beside,
) -> DecideOutcome {
    let decided = match said {
        Beside::Shadow(_) => single::issued(own, decision, request, now),
        Beside::Kept(_) => single::issued_kept(own, decision, request, now),
    };
    if let Some(said) = said.shadow() {
        count(own, said, ShadowSide::Single);
    }
    decided
}

impl Loaded<'_, '_> {
    /// Call it once the caller's filing of the decision's lease stands, a shed included; a caller
    /// whose filing fails calls nothing. Call it on the value the decision ran under.
    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "a controller's deciding thread calls it")
    )]
    pub(crate) fn count_shadow(self, said: Option<Shadowed>) {
        if let Some(said) = said {
            count(self, said, ShadowSide::Single);
        }
    }

    /// A store's scrape holds `last` under its scrape's lock, so two scrapes at once add a growth
    /// once.
    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "a controller's scrape calls it")
    )]
    pub(crate) fn shadow_growth(self, last: &mut ShadowsRead, each: impl FnMut(ShadowCount, u64)) {
        self.document.shadow_growth(last, each);
    }
}

impl InProcess {
    /// Answers the number of the document read: a count read under another number starts at zero.
    pub fn shadow_counts(&self, each: impl FnMut(ShadowCount)) -> u64 {
        self.in_force().shadow_counts(each)
    }
}

#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "what the whole decision takes, the binding's shadow and the road's word of a step"
)]
pub(super) fn decide<S: Stepped>(
    own: Loaded<'_, '_>,
    request: &mut Request<'_>,
    members: &PoolMembers,
    maker: &(impl RequestMaker + ?Sized),
    late: Option<&Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    binding: (u32, ShadowRows),
    stepped: S,
) -> (Decision, Option<Shadowed>) {
    let spec = &own.document.spec;
    // One test tells the three words of a model whose requests ask by the request from a
    // binding's position: a shadowed request pays what it paid under the one word.
    if binding.0 >= Engine::SHADOW_BY_REQUEST.0 {
        let engine = spec.engine();
        if binding.0 == Engine::BY_REQUEST.0 {
            let own_rows = engine.reads_holders_itself(&request.facts);
            let whole = stepped.whole(single::ByRequest(own_rows));
            let decision = single::decide(own, request, members, maker, late, loads, now, whole);
            return (decision, None);
        }
        let rows = engine.names_holders(&request.facts);
        if engine.canary_places_apart() {
            if let Some(profile) = engine.canary_ring_of(&request.facts) {
                let decision = super::by_canary::decide_apart_by_request(
                    own, profile, rows, request, members, maker, late, loads, now, stepped,
                );
                return (decision, None);
            }
        }
        if binding.0 == Engine::SHADOW_BY_REQUEST.0 {
            return by_request(
                own, request, members, maker, late, loads, now, rows, stepped,
            );
        }
        let whole = stepped.whole(single::SecondByRequest(rows));
        let decision = single::decide(own, request, members, maker, late, loads, now, whole);
        return (decision, None);
    }
    let mut outcome = Shadow::NotDue;
    let lends = |shadow| maker.shadow_ring(spec, shadow);
    let whole = stepped.whole(WithShadow {
        binding: (binding.0, binding.1, &lends),
        host_named: request.facts.named.is_some(),
        outcome: &mut outcome,
    });
    let decision = single::decide(own, request, members, maker, late, loads, now, whole);
    (decision, said_by(own, outcome))
}

#[inline(always)]
fn said_by(own: Loaded<'_, '_>, outcome: Shadow) -> Option<Shadowed> {
    match outcome {
        Shadow::Said(said) => Some(said),
        Shadow::NotDue => None,
        Shadow::Faulted => {
            own.held.decisions.fetch_add(1, Ordering::Relaxed);
            None
        }
    }
}

#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "what the whole decision takes, the request's own word of its holders and the road's word of a step"
)]
fn by_request<S: Stepped>(
    own: Loaded<'_, '_>,
    request: &mut Request<'_>,
    members: &PoolMembers,
    maker: &(impl RequestMaker + ?Sized),
    late: Option<&Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    rows: u16,
    stepped: S,
) -> (Decision, Option<Shadowed>) {
    let spec = &own.document.spec;
    let mut outcome = Shadow::NotDue;
    let lends = |shadow| maker.shadow_ring(spec, shadow);
    let whole = stepped.whole(ShadowByRequest {
        rows,
        lends: &lends,
        outcome: &mut outcome,
    });
    let decision = single::decide(own, request, members, maker, late, loads, now, whole);
    (decision, said_by(own, outcome))
}

pub(super) fn count(own: Loaded<'_, '_>, said: Shadowed, asked: ShadowSide) {
    own.document.count_shadow(said, asked);
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/with_shadow/tests.rs"]
pub(super) mod tests;
