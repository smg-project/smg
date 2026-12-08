//! A single request's decision by its binding's canary profile.
//!
//! A binding may name a canary: a second profile that decides a share of
//! the binding's requests ([`Engine::decides_a_share`]). Where a shadow's
//! answer is only counted, a canary's serves its request.
//!
//! **The path.** Under a document that names a canary, a single request
//! of a binding that does comes to its whole decision, where the
//! document's word of its binding is asked: no pick of a picker alone
//! answers it. The canary is asked of the request there, by a draw or by
//! what the request states. One it leaves is decided by the binding's own
//! profile, as under no canary. One it takes comes here for its whole
//! decision ([`decide`]).
//!
//! **What the canary decides over.** The records, the counts and the
//! session pins the binding's own profile would read, and the affinity
//! rows named for that profile where the canary profile reads a column
//! ([`Engine::decide_by_canary`]). The validator takes a canary where
//! those are what its profile would be handed live, and in the two shapes
//! below, where the canary profile reads rows or a ring place of its own.
//! The rows a key names say what the binding's own profile would, so no
//! keyed request is answered by them here: the canary's whole decision
//! follows the key's pin itself.
//!
//! **Rows of its own.** A canary profile may read who holds a prompt
//! behind a binding's own profile that reads none
//! ([`Canary::holds_alone`](crate::engine::framework::Canary::holds_alone)).
//! The list's table of holders is then read by the canary profile's
//! words. A request the canary takes is named its holders from it, and its
//! send is kept for the next. A request the canary leaves is named none,
//! states no overlap and leaves nothing of where its prompt went: the
//! binding's own profile reads none of it. Its list keeps, in the shadow's
//! place, the word of a request that is named its holders by the request
//! ([`Engine::left_by`]). So it is decided where such a request is
//! ([`with_shadow::decide`](super::with_shadow::decide)), and this file
//! holds nothing for it. The canary's profile so learns of the sends it
//! decided, and of every other prompt from the workers' cache events
//! alone.
//!
//! **What it leaves as it was.** The answer is a live decision's: its
//! caller issues its lease, its trace names the canary profile, and the
//! lease's words are told as every lease's are. The prompt is handed on
//! behind the pick as behind the binding's own.
//!
//! **A ring place of its own.** A request is made with its places on a
//! lent ring stated by the word of its binding's own profile. A canary
//! profile may read the ring by another place
//! ([`Canary::ring_of_its_own`](crate::engine::framework::Canary::ring_of_its_own)).
//! A request such a canary takes is stated the canary profile's places
//! here, in the place of the binding's own, where the engine's own call
//! made the request ([`decide_apart`], [`Made::canary_ring`]): one list a
//! request, the deciding profile's. The canary was asked once, of the made
//! request, so the side whose places are stated is the side that decides.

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

/// What a request states of a lent ring by its canary profile's word
/// alone ([`Made::canary_ring`]): the ring and the request's places on
/// it, or nothing.
type Stated<'a> = Option<(&'a dyn LentRing, &'a [u64])>;

/// The whole decision of a request its binding's canary decides: one call
/// of [`records::decide_by_canary`].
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

/// The whole decision of a request that a canary with a ring place of its
/// own takes ([`decide_apart`]). The value is what the request states of a
/// lent ring by the canary profile's word: the decision runs over the
/// request's facts with that ring and those places in the place of the
/// binding's own. It asks [`ByCanary`]'s one call, so that call stands at
/// one place, and a request of any other canary holds no part of this.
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
        // A statement of nothing lends no ring: each ring stage of the
        // canary places by its own.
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
        // The decision's instant is the one word that call writes into
        // the facts.
        facts.now_micros = restated.now_micros;
        decided
    }
}

/// The decision of one single request that its binding's canary takes:
/// the whole decision under the canary's profile ([`single::decide`]).
/// `maker` is the request's own, handed on for its
/// entry in a tree or a placement map its host lends.
///
/// Nothing is issued here: the caller issues the decision as it issues the
/// binding's own. `stepped` is the road's word of a step, which the
/// canary's form runs behind ([`Stepped`]).
///
/// Out of line: the path of a binding that names no canary holds no part
/// of this one.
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

/// [`decide`] under a canary whose profile reads a hash ring by a place of
/// its own: `canary` is that profile's place among the document's, and
/// `made` the request the engine's own call made. It is asked for the
/// canary profile's places on the ring it is lent ([`Made::canary_ring`]),
/// and the decision reads those. A request another maker made does not
/// come here: the validator takes such a canary only where no ring is lent
/// or the host asks by the placing calls.
///
/// Cold and out of line: a request of a canary whose profile reads what
/// the binding's own is stated pays one test where its canary is asked,
/// and holds no part of this.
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
