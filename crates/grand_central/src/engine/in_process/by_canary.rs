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

struct ByCanaryApart<'a, const BY_REQUEST: bool> {
    stated: Stated<'a>,
    rows: u16,
}

impl<const BY_REQUEST: bool> WholeDecision for ByCanaryApart<'_, BY_REQUEST> {
    const KEYED: bool = false;
    const BY_REQUEST: bool = BY_REQUEST;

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
        // On `None` from `RequestMaker::canary_ring`, each canary ring stage uses its own ring.
        let (ring, places) = match self.stated {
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

/// Decide under a canary whose ring rule differs from its binding's own, replacing the ring
/// positions with the canary profile's own from `maker`.
#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "the canary's profile, its made request, its list, its maker and call request, the loads, the instant and the road's word of a step"
)]
pub(super) fn decide_apart<S: Stepped>(
    own: Loaded<'_, '_>,
    canary: u16,
    request: &mut Request<'_>,
    members: &PoolMembers,
    maker: &(impl RequestMaker + ?Sized),
    late: Option<&Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    stepped: S,
) -> Decision {
    let stated = maker.canary_ring(&own.document.spec, canary);
    let whole = stepped.whole(ByCanaryApart::<false> { stated, rows: 1 });
    single::decide(own, request, members, maker, late, loads, now, whole)
}

/// Like [`decide_apart`], for a binding resolved by a fact of the request with its holder rows.
#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "the canary's profile and holder rows, its made request, its list, its maker and call request, the loads, the instant and the road's word of a step"
)]
pub(super) fn decide_apart_by_request<S: Stepped>(
    own: Loaded<'_, '_>,
    canary: u16,
    rows: u16,
    request: &mut Request<'_>,
    members: &PoolMembers,
    maker: &(impl RequestMaker + ?Sized),
    late: Option<&Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    stepped: S,
) -> Decision {
    let stated = maker.canary_ring(&own.document.spec, canary);
    let whole = stepped.whole(ByCanaryApart::<true> { stated, rows });
    single::decide(own, request, members, maker, late, loads, now, whole)
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/by_canary/tests.rs"]
mod tests;
