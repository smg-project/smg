use std::sync::atomic::Ordering;

use super::{
    hold::Asker,
    request::{BandCell, PlaceRequest},
    Loaded,
};
use crate::engine::{decision_engine::Request, view::Identity};

/// Keep the band in the request's cell for one call. Drop clears it on every exit.
pub(super) struct MadeBand<'r> {
    made: &'r BandCell,
    #[cfg(feature = "follower")]
    cut: bool,
}

impl Drop for MadeBand<'_> {
    fn drop(&mut self) {
        self.made.set(None);
    }
}

impl Loaded<'_, '_> {
    #[inline(always)]
    pub(super) fn cuts_bands(self) -> bool {
        self.document.cuts_bands
    }

    /// Call only if [`Self::cuts_bands`] and the request's band cell is empty; hold the guard
    /// through the call so all readers share one header read and one tenant lookup.
    #[cold]
    #[inline(never)]
    pub(super) fn make_band<'r>(self, request: &'r PlaceRequest<'_>, first: bool) -> MadeBand<'r> {
        self.band_made_in_line(request, first)
    }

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

    #[inline(always)]
    pub(super) fn band_made<'r>(
        self,
        request: &'r PlaceRequest<'_>,
        first: bool,
    ) -> Option<MadeBand<'r>> {
        let makes = self.cuts_bands() && request.made.get().is_none();
        makes.then(|| self.make_band(request, first))
    }

    /// Make `made` with `first = false`, or the cut counts twice. The caller must have a first
    /// attempt without a ticket; pass `None` if an earlier call made the band, so this call counts
    /// no cut.
    #[cfg(feature = "follower")]
    pub(super) fn count_cut(self, made: Option<&MadeBand<'_>>) {
        if made.is_some_and(|made| made.cut) {
            self.object.band_cuts.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline(always)]
    pub(super) fn cut_made(self, request: &mut Request<'_>, first: bool) {
        let facts = &mut request.facts;
        if facts.priority > self.document.least_cap {
            let first = first && facts.attempt == 0;
            facts.priority = self.band_of(facts.tenant, facts.priority, first);
        }
    }

    /// With no workers the controller passes no asker, so a ticket alone cannot suppress the cut
    /// count.
    #[inline(always)]
    pub(super) fn cut_asked(self, request: &mut Request<'_>, asker: Option<&Asker>) {
        if self.document.cuts_bands {
            let first = asker.is_none_or(|asker| asker.ticket.is_none());
            self.cut_made(request, first);
        }
    }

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
