use super::document::SingleFirst;
use crate::{document::spec::AppliedSpec, tracking::lease::EventSet};

/// When counts serve load limits alone, a pool a worker enters later misses skipped sends until a
/// worker report includes them.
#[derive(Debug)]
pub(super) struct FirstAsk {
    pub(super) owes_sends_unadmitted: bool,
    pub(super) sends_serve_load_limits: bool,
    pub(super) drawn_by_request: bool,
    pub(super) picked_by_request: bool,
    pub(super) picks_charged: bool,
    pub(super) notes_charged: bool,
    pub(super) charges_labelled: bool,
    pub(super) draws_charged: bool,
    pub(super) follows_settled: bool,
    pub(super) every_single_target: Option<u32>,
}

impl FirstAsk {
    /// Neither charged-pick flag covers a place with a token limit: settlement at lease end needs a
    /// record that an early charge cannot keep.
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
        let estimates = engine.matches_by_estimate();
        let drawn_by_request = draws
            && !estimates
            && engine.singles_drawn_by_request()
            && !super::singles_read_holders(spec);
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
            for at in (0_u32..).take_while(|&at| engine.binding_at(at).is_some()) {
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
            SingleFirst::Owing
        } else {
            SingleFirst::Decision
        };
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
