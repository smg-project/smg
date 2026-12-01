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
//! ([`Engine::decide_by_canary`]). The validator takes a canary only
//! where those are what its profile would be handed live. The rows a key
//! names say what the binding's own profile would, so no keyed request is
//! answered by them here: the canary's whole decision follows the key's
//! pin itself.
//!
//! **What it leaves as it was.** The answer is a live decision's: its
//! caller issues its lease, its trace names the canary profile, and the
//! lease's words are told as every lease's are. The prompt is handed on
//! behind the pick as behind the binding's own.

use std::{sync::Arc, time::Instant};

use smg_worker::{identity::basic::Worker, load::state::LoadSnapshot};

use super::{
    place::Made,
    single::{self, WholeDecision},
    Loaded, PoolMembers,
};
use crate::engine::{
    decision::Decision,
    decision_engine::{Request, RequestMaker},
    framework::Engine,
    records,
    view::{Constraints, RequestFacts},
};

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

/// The decision of one single request that its binding's canary takes:
/// the whole decision under the canary's profile ([`single::decide`]).
/// `maker` is the request's own, handed on for its
/// entry in a tree or a placement map its host lends.
///
/// Nothing is issued here: the caller issues the decision as it issues the
/// binding's own.
///
/// Out of line: the path of a binding that names no canary holds no part
/// of this one.
#[inline(never)]
pub(super) fn decide(
    own: Loaded<'_, '_>,
    request: &mut Request<'_>,
    members: &PoolMembers,
    maker: &(impl RequestMaker + ?Sized),
    late: Option<&Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> Decision {
    single::decide(own, request, members, maker, late, loads, now, ByCanary)
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/by_canary/tests.rs"]
mod tests;
