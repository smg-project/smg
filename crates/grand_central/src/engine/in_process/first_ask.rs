//! [`SingleFirst`] says what the engine can try before building a single request.
//! Compute each flag once in [`FirstAsk::of`]. [`super::document::InForce`]
//! stores them inline for the placing call and the decision that may follow.
//!
//! When only send counts and any active admission load limits consume lease events
//! and the spec keeps no samples, the engine's own call can account for a dispatch
//! by worker without issuing a lease ([`FirstAsk::owes_sends_unadmitted`]).
//! - A placement decided by one pick owes its send unless [`FirstAsk::sends_serve_load_limits`]
//!   exempts the list. Its binding has no admission or only limits charged before the pick.
//! - A bare decision ([`super::single::issued_bare`]) has no admission and owes its
//!   send on every list.
//! - A built request with admission keeps its lease.

use super::document::SingleFirst;
use crate::{document::spec::AppliedSpec, tracking::lease::EventSet};

/// The flags describe what the spec permits. The request and list still have to qualify.
/// Lease events here exclude token-limit settlement ([`crate::engine::Engine::hears_untrued`]).
///
/// When counts serve load limits alone, a worker may enter a pool on registration,
/// relabelling or the engine's first request for the pool's model. That pool and a later
/// spec's count-reading stage miss skipped sends until a worker report includes them
/// ([`crate::engine::Engine::sends_serve_load_limits`]).
#[derive(Debug)]
pub(super) struct FirstAsk {
    /// The engine's own call can report the send by worker instead of issuing a lease
    /// ([`crate::engine::Engine::owes_sends_unadmitted`]).
    pub(super) owes_sends_unadmitted: bool,
    /// When no profile stage reads the counts and only load limits use them, one pick
    /// owes a send only if a limit's pool ever took a list worker ([`super::PoolMembers::listed`]).
    pub(super) sends_serve_load_limits: bool,
    /// If the list gives no profile for the model, use the request's matching binding.
    /// Apart from matching, a two-row draw decides every single place.
    pub(super) drawn_by_request: bool,
    /// If the list gives no pick, use the request's matching binding.
    /// Apart from matching, one pick decides every single place.
    pub(super) picked_by_request: bool,
    /// Without lease events or sampling, a rate limit with no load limit can be charged
    /// before one pick ([`crate::engine::Engine::picks_charged`]), even after a missed pick.
    pub(super) picks_charged: bool,
    /// With lease events but no samples, return the charged pick for the session table
    /// alone or [`Self::owes_sends_unadmitted`]. Otherwise try [`super::single::noted`].
    pub(super) notes_charged: bool,
    /// Without lease events or sampling, try [`super::place::labelled_made`] after
    /// a labelled pick finds nobody, to charge before picking where required.
    pub(super) charges_labelled: bool,
    /// If the list gives no profile for the model, a rate limit with no load limit
    /// may need charging before a two-row draw ([`crate::engine::Engine::draws_charged`]).
    pub(super) draws_charged: bool,
    /// [`SingleFirst::Key`] may follow a settled pin without building the request where
    /// sessions assign keyless requests and impose no per-key request cap.
    pub(super) follows_settled: bool,
    /// Binding index whose target header every single-phase request must read unconditionally.
    pub(super) every_single_target: Option<u32>,
}

impl FirstAsk {
    /// Compute the flags and [`SingleFirst`] together because each depends on the other.
    /// Supply the same spec's event kinds outside the session table, whether it handles
    /// lease events or keeps samples, whether it keeps samples, and whether only send
    /// counts consume lease events.
    ///
    /// Build the charged request when sampling, since an early pick leaves no record.
    /// Under [`SingleFirst::Owing`] a decision that skips picking after the list names
    /// no pick also builds the request. Neither charged-pick flag covers a place with
    /// a token limit. Charge it in the whole decision because settlement at lease end
    /// needs a record that an early charge cannot keep.
    pub(super) fn of(
        spec: &AppliedSpec,
        hears_beside_table: EventSet,
        leases_or_samples: bool,
        samples: bool,
        owes_sends_alone: bool,
    ) -> (Self, SingleFirst) {
        let engine = spec.engine();
        let owes_sends_unadmitted = engine.owes_sends_unadmitted();
        let draws = owes_sends_alone && !spec.names_key_source();
        // Both by-request flags require a binding that matches request facts. Neither path
        // hashes the prompt against the list to estimate uncached tokens.
        // A draw names no holders. Check all single places and, for overrides, all profiles.
        let estimates = engine.matches_by_estimate();
        let drawn_by_request = draws
            && !estimates
            && engine.singles_drawn_by_request()
            && !super::singles_read_holders(spec);
        // A built request's placement names its key. A pick names none.
        let picked_by_request = !leases_or_samples
            && !estimates
            && engine.singles_alone_by_request()
            && !spec.names_key_source();
        let every_single_target = spec
            .names_target()
            .then(|| engine.every_single_target())
            .flatten();
        #[cfg(debug_assertions)]
        if let Some(first) = every_single_target {
            let target_of = |at| {
                spec.key_sources_at(at)
                    .and_then(crate::document::KeySources::target_name)
            };
            let expected = target_of(first);
            debug_assert!(expected.is_some(), "target spec must name a target header");
            for at in 0_u32.. {
                if spec.key_sources_at(at).is_none() {
                    break;
                }
                debug_assert_eq!(
                    target_of(at),
                    expected,
                    "every_single_target requires all bindings to share the target header"
                );
            }
        }
        let single_first = if spec.names_target() {
            SingleFirst::Target
        } else if picked_by_request || (!leases_or_samples && engine.singles_alone()) {
            SingleFirst::Place
        } else if draws && (engine.singles_drawn() || drawn_by_request) {
            SingleFirst::Drawn
        } else if !samples
            && !hears_beside_table.intersects(EventSet::LEASE)
            && engine.singles_alone_unkeyed()
        {
            SingleFirst::Key
        } else if owes_sends_unadmitted && engine.singles_alone_or_made() {
            // A binding may read a key source here. This pick asks for no key and its
            // placement names none, both before and inside the decision pass.
            SingleFirst::Owing
        } else {
            SingleFirst::Decision
        };
        // The call checks for a draw by request facts before trying a charged draw.
        // A draw by request facts cannot charge.
        debug_assert!(
            !(drawn_by_request && engine.draws_charged()),
            "a document that draws by the request names no charged draw"
        );
        let made = Self {
            owes_sends_unadmitted,
            sends_serve_load_limits: engine.sends_serve_load_limits(),
            drawn_by_request,
            picked_by_request,
            picks_charged: !leases_or_samples && engine.picks_charged(),
            notes_charged: leases_or_samples && !samples && engine.picks_charged(),
            charges_labelled: !leases_or_samples && engine.charges_labelled(),
            draws_charged: single_first == SingleFirst::Drawn && engine.draws_charged(),
            follows_settled: single_first == SingleFirst::Key && engine.follows_settled(),
            every_single_target,
        };
        (made, single_first)
    }
}
