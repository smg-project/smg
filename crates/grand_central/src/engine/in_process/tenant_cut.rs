//! Cut a request's priority band to its tenant's cap before binding, admission and
//! plugins read it. A spec needs `TenantBands` if it sets priorities (`view.priority`
//! or `tenants`) or reads them in binding matches or admission load limits.
//!
//! With a table and no band made yet, [`PlaceRequest::stated_band`] takes the first
//! available priority from the mapped header, nonzero host value, tenant or table default.
//! Host-made facts supply the band directly, without a header lookup.
//!
//! - Local placement shares one cut band for the call ([`Loaded::make_band`]), including
//!   named requests placed by estimate count (`overriding::placed_by_count`).
//! - `ByModel::walked` applies the cap independently, even before a request is made.
//!   Named profiles, pair decodes and controller frames thus match on the cut band.
//! - [`Loaded::made`] cuts host-made requests unless the entry handles the cut itself.
//!   A pair's decode made before the spec is known is cut without copying.
//!   For a request supplied with the host's own lists, `PairLists::decide` and
//!   `EncodeLists::decide` cut the host's request in place before admission.
//! - A controller frame carries the uncut band. The controller applies its own spec
//!   at entry after making the request ([`Loaded::cut_asked`]). Encode requests
//!   are also cut after construction.
//!
//! Taking the minimum twice under the same cap leaves the band unchanged.
//! Count a reduction once, at the first decision. Retries, repeated asks and a pair's
//! decode decided again do not count. A returned ticket normally suppresses counting.
//! See `Loaded::cut_asked` for the controller exception and `Loaded::count_cut` for
//! a host's own ticket.

use std::{cell::Cell, sync::atomic::Ordering};

use super::{hold::Asker, request::PlaceRequest, Loaded};
use crate::engine::{decision_engine::Request, view::Identity};

/// Keep the band in the request's cell for one call. Drop clears it on every exit.
pub(super) struct MadeBand<'r> {
    made: &'r Cell<Option<i32>>,
    /// Whether the cap lowered the band, for deferred counting at ticket mint.
    #[cfg(feature = "follower")]
    cut: bool,
}

impl Drop for MadeBand<'_> {
    fn drop(&mut self) {
        self.made.set(None);
    }
}

impl Loaded<'_, '_> {
    /// True if the spec sets or reads priority.
    #[inline(always)]
    pub(super) fn cuts_bands(self) -> bool {
        self.document.cuts_bands
    }

    /// Call only if [`Self::cuts_bands`] and the request's band cell is empty
    /// (see [`Self::band_made`]). Hold the guard through the call so all readers share
    /// one header read and one tenant lookup ([`PlaceRequest::made_band`]) without copying
    /// the request.
    ///
    /// Set `first` if this may be the first decision. A retry, ticket or repeated ask
    /// suppresses counting. Giving up a controller pick makes the next ask a repeat,
    /// so the local engine applies the cap without counting the cut.
    #[cold]
    #[inline(never)]
    pub(super) fn make_band<'r>(self, request: &'r PlaceRequest<'_>, first: bool) -> MadeBand<'r> {
        self.band_made_in_line(request, first)
    }

    /// Inline [`Self::make_band`] in `place::placed_cut`, which is already out of line.
    #[inline(always)]
    pub(super) fn band_made_in_line<'r>(
        self,
        request: &'r PlaceRequest<'_>,
        first: bool,
    ) -> MadeBand<'r> {
        let first =
            first && request.attempt == 0 && !request.asked_again && request.ticket.is_none();
        let (asked, band) = request.made_band(&self.document.spec);
        if first && band < asked {
            self.object.band_cuts.fetch_add(1, Ordering::Relaxed);
        }
        request.made.set(Some(band));
        MadeBand {
            made: &request.made,
            #[cfg(feature = "follower")]
            cut: band < asked,
        }
    }

    /// Check both preconditions of [`Self::make_band`].
    #[inline(always)]
    pub(super) fn band_made<'r>(
        self,
        request: &'r PlaceRequest<'_>,
        first: bool,
    ) -> Option<MadeBand<'r>> {
        let makes = self.cuts_bands() && request.made.get().is_none();
        makes.then(|| self.make_band(request, first))
    }

    /// Use `first = false` when making the band before the host knows it owns the request.
    /// Minting its own ticket under a controller is the host's first decision. The caller
    /// must have a first attempt without a ticket. Hold, count and keep the ticket in the
    /// cut band. Pass `None` if an earlier call made the band, so this call counts no cut.
    #[cfg(feature = "follower")]
    pub(super) fn count_cut(self, made: Option<&MadeBand<'_>>) {
        if made.is_some_and(|made| made.cut) {
            self.object.band_cuts.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Use the band in the made facts. For `first` ([`Self::make_band`]), only the retry
    /// is visible here. The caller must account for other exclusions.
    /// No cap can lower a band at or below the lowest cap. Keep this check inline and
    /// pass fields by value. Passing the request's address out of line can force a copy
    /// of the entire request under every spec.
    #[inline(always)]
    pub(super) fn cut_made(self, request: &mut Request<'_>, first: bool) {
        let facts = &mut request.facts;
        if facts.priority > self.document.least_cap {
            let first = first && facts.attempt == 0;
            facts.priority = self.band_of(facts.tenant, facts.priority, first);
        }
    }

    /// Match controller admission. A first decision requires no retry and no ticket
    /// from `asker`. Check the ticket only if the spec uses priorities. With no workers
    /// the controller passes no asker, so a ticket alone cannot suppress the cut count.
    #[inline(always)]
    pub(super) fn cut_asked(self, request: &mut Request<'_>, asker: Option<&Asker>) {
        if self.document.cuts_bands {
            let first = asker.is_none_or(|asker| asker.ticket.is_none());
            self.cut_made(request, first);
        }
    }

    /// One tenant lookup with a table. Without one, the requested band stands.
    #[cold]
    #[inline(never)]
    fn band_of(self, tenant: Identity<'_>, band: i32, first: bool) -> i32 {
        let cut = self.document.spec.engine().cut_band(tenant, band);
        if first && cut < band {
            self.object.band_cuts.fetch_add(1, Ordering::Relaxed);
        }
        cut
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/tenant_cut/tests.rs"]
mod tests;
