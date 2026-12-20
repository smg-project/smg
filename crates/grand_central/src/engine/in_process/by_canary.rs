use std::{sync::Arc, time::Instant};

use smg_worker::{identity::basic::Worker, load::state::LoadSnapshot};

use super::{
    made::Made,
    single::{self, Stepped, WholeDecision},
    Loaded, PoolMembers,
};
use crate::{
    engine::{
        decision::Decision,
        decision_engine::{Request, RequestMaker},
        framework::Engine,
        records,
        view::{Constraints, RequestFacts},
    },
    policies::consistent_hashing::LentRing,
};

type Stated<'a> = Option<(&'a dyn LentRing, &'a [u64])>;

struct ByCanary;

impl WholeDecision for ByCanary {
    const KEYED: bool = false;

    fn decide(
        &mut self,
        engine: &Engine,
        records: &records::PoolRecords,
        workers: &[Arc<dyn Worker>],
        live: &records::Live<'_>,
        facts: &mut RequestFacts<'_>,
        cx: &Constraints<'_>,
    ) -> Decision {
        records::decide_by_canary(engine, records, workers, live, facts, cx)
    }
}

struct ByCanaryApart<'a>(Stated<'a>);

impl WholeDecision for ByCanaryApart<'_> {
    const KEYED: bool = false;

    fn decide(
        &mut self,
        engine: &Engine,
        records: &records::PoolRecords,
        workers: &[Arc<dyn Worker>],
        live: &records::Live<'_>,
        facts: &mut RequestFacts<'_>,
        cx: &Constraints<'_>,
    ) -> Decision {
        // On `None` from `Made::canary_ring`, each canary ring stage uses its own ring.
        let (ring, places) = match self.0 {
            Some((ring, places)) => (Some(ring), places),
            None => (None, &[][..]),
        };
        let mut restated = RequestFacts {
            ring,
            ring_positions: places,
            ..*facts
        };
        let decided = WholeDecision::decide(
            &mut ByCanary,
            engine,
            records,
            workers,
            live,
            &mut restated,
            cx,
        );
        // The decision instant is the only fact the call updates.
        facts.now_micros = restated.now_micros;
        decided
    }
}

/// The caller issues the lease.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "a made request, its list, its maker and the request its call made, the loads, the instant and the road's word of a step"
)]
pub(super) fn decide<S: Stepped>(
    own: Loaded<'_, '_>,
    request: &mut Request<'_>,
    members: &PoolMembers,
    maker: &(impl RequestMaker + ?Sized),
    late: Option<&Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    stepped: S,
) -> Decision {
    let whole = stepped.whole(ByCanary);
    single::decide(own, request, members, maker, late, loads, now, whole)
}

/// Pass the engine's own `made` request so only the deciding profile's positions apply; requests
/// from other makers do not come here.
#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "the canary's profile, the request its call made, its list, its maker, the loads, the instant and the road's word of a step"
)]
pub(super) fn decide_apart<S: Stepped>(
    own: Loaded<'_, '_>,
    canary: u16,
    made: &Made<'_, '_>,
    request: &mut Request<'_>,
    members: &PoolMembers,
    maker: &(impl RequestMaker + ?Sized),
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    stepped: S,
) -> Decision {
    let stated = made.canary_ring(&own.document.spec, canary);
    let whole = stepped.whole(ByCanaryApart(stated));
    single::decide(own, request, members, maker, Some(made), loads, now, whole)
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/by_canary/tests.rs"]
mod tests;
