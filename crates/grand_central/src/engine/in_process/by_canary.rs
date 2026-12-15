//! A canary serves its share of single requests. A shadow's answer is only counted.
//! For a binding with a canary, a pick alone cannot decide the request. Ask the canary
//! once on the made request, by draw or request facts. The binding's own profile decides
//! what the canary leaves.
//!
//! [`Engine::decide_by_canary`] shares the binding's records, counts and session pins.
//! Keyed rows answer for the binding's own profile, so the canary handles any pin
//! in the whole decision. If it reads an affinity column, it normally uses that profile's
//! rows. Validation allows two exceptions to sharing the live inputs.
//!
//! - If only the canary reads prompt holders, its rules govern the list's holder table.
//!   Taken requests read holders and record their sends. For the rest, [`Engine::left_by`]
//!   puts the per-request setting in the shadow slot. [`super::with_shadow::decide`] then
//!   names no holders, reports no overlap and records no send for the prompt. The canary
//!   learns of those prompts only through worker cache events.
//! - A canary may use its own positions on a lent ring. See [`decide_apart`].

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

/// The lent ring and the request's positions for the canary profile alone.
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

/// Decide a request the canary took. Pass its own `maker` for prompt entries in a
/// host's tree or placement map. [`Stepped`] runs any step before the whole decision.
/// The canary decision's trace names its profile. The caller issues the lease.
/// Handle lease events and pass on the prompt after a pick as for the binding's own profile.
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

/// Like [`decide`], with the positions of profile index `canary` replacing the binding's
/// on the lent ring. Use the engine's own `made` request so only the deciding profile's
/// positions apply. Validation permits this canary only if the host uses the placing
/// calls or lends no ring. Requests from other makers do not come here.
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
