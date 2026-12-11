//! The making of a request's priority band: the band it asks, and the cut
//! of that band to its tenant's cap.
//!
//! A document may state a request's priority: by the values of a header
//! (`view.priority`), and by each tenant's own priority and its cap
//! (`tenants`). The engine of a document that states one, or reads one by
//! a binding's match or by an admission's load limits, holds a table of
//! those words (`TenantBands`). Under such a document a request's band is
//! made in two steps.
//!
//! **The band it asks** is read where a request's facts are stated of its
//! headers ([`stated_band`](super::request::stated_band)): the header's
//! value through the table, else the number its host states, else its
//! tenant's own priority, else the table's default. A request that the
//! engine makes of a caller's request
//! states that band, and so does a frame that asks a controller. A request
//! whose facts its host made states its band whole: no header is read for
//! it.
//!
//! **The cut** follows where the request enters a call, so a binding's
//! match, an admission and a plugin all read the cut band:
//!
//! - **The engine's own placing calls** take the request as their caller
//!   states it, and read its band at several places ahead of its making.
//!   A call that places a request makes the band once, out of line
//!   (`place::placed_cut`), and writes it into the request's own cell
//!   for the length of the call ([`Loaded::make_band`]): one read of the
//!   header and one lookup of the tenant a call, and no copy of the
//!   request. Each reader of the call reads that band
//!   (`PlaceRequest::band`), and the request the call makes states it.
//!   A named request that the count of its estimate places has its band
//!   made on that road (`overriding::placed_by_count`).
//! - **A binding's match** cuts the band it reads by itself, of whatever
//!   facts a lookup hands it (`ByModel::walked`). So a request that names
//!   its profile, a pair's decode call and a controller's frame find
//!   their binding by the cut band, with a request made or with none.
//! - **A request that its host makes** is cut where it is made
//!   ([`Loaded::made`]). So is the request of a call that makes it ahead
//!   of the document in force, with no copy: a pair's decode call. A
//!   controller's frame is cut right behind its making, at the entry its
//!   deciding thread calls ([`Loaded::cut_asked`]), and an encode
//!   request's there too. An ask of a controller states the band that
//!   its request asks, uncut: that controller cuts it by its own
//!   document.
//! - **A request that its host hands made**, over its own lists, is cut
//!   in the host's own request, ahead of the admission's judge
//!   (`PairLists::decide`, `EncodeLists::decide`).
//! - **A host's own ticket under a controller** is held, counted and kept
//!   in the cut band, made so too. Its mint is its request's first
//!   decision at this host ([`Loaded::count_cut`]).
//!
//! The cut is the lower of two numbers, so a band cut once more stands as
//! it stood.
//!
//! The engine counts a request whose asked band stood over its tenant's
//! cap, once, at its first decision (`InProcess::render_series`): where
//! the band is first cut. A retry, a request that states a ticket, an ask
//! made again and a pair's decode decided again count nothing. A
//! controller counts a frame as its admission judges one: a frame that
//! states no retry and hands back no ticket is a first decision. So is
//! one that it decides over no worker, with a ticket too: no step reads
//! the ticket there.
//!
//! Under a document that neither states a priority nor reads one a
//! request pays one test at each place it passes, and nothing here runs.
//! No such test stands between a request's making and its use: the cut
//! reads the made request's own fields in line, and its lookup alone
//! stands out of line.

use std::{cell::Cell, sync::atomic::Ordering};

use super::{
    hold::Asker,
    request::{made_band, PlaceRequest},
    Loaded,
};
use crate::engine::{decision_engine::Request, view::Identity};

/// The band that a call made of a request, standing in the request's own
/// cell ([`Loaded::make_band`]). Dropped, it takes the band back out: the
/// call's end, by whatever road the call leaves.
pub(super) struct MadeBand<'r> {
    made: &'r Cell<Option<i32>>,
    /// Whether the band stands under the one that the request asked: what
    /// a host's own ticket counts at its mint ([`Loaded::count_cut`]).
    #[cfg(feature = "follower")]
    cut: bool,
}

impl Drop for MadeBand<'_> {
    fn drop(&mut self) {
        self.made.set(None);
    }
}

impl Loaded<'_, '_> {
    /// Whether the document states a priority or reads one: the word an
    /// entry reads ahead of its cut ([`Self::band_of`]).
    #[inline(always)]
    pub(super) fn cuts_bands(self) -> bool {
        self.document.cuts_bands
    }

    /// Makes the band of `request` for the call under way, under a
    /// document that states a priority or reads one: the band it asks,
    /// cut to its tenant's cap, by one read of the table's header and one
    /// lookup of the tenant ([`made_band`]). The band is written into the
    /// request's own cell (`PlaceRequest::made`), where every reader of
    /// the call finds it: no copy of the request is made. The answer
    /// takes the band back out where it drops, at the call's end, so a
    /// caller's request states none behind the call. Its caller asks
    /// behind one test of the document's word ([`Self::cuts_bands`]), and
    /// for a request whose band no call made yet ([`Self::band_made`]).
    /// Out of line and cold: a request under any other document holds no
    /// part of it.
    ///
    /// `first` says whether the call may be the request's first decision.
    /// The cut is then counted, unless the request states a retry, a
    /// ticket or an ask made again. A request behind a pick that its
    /// host gave up comes as such an ask: its controller judged it, so
    /// this engine cuts its band and counts no cut of it.
    #[cold]
    #[inline(never)]
    pub(super) fn make_band<'r>(self, request: &'r PlaceRequest<'_>, first: bool) -> MadeBand<'r> {
        self.band_made_in_line(request, first)
    }

    /// [`Self::make_band`] built into its caller: for the placing call's
    /// own arm under such a document (`place::placed_cut`), which stands
    /// out of line itself and runs for every request of the document.
    #[inline(always)]
    pub(super) fn band_made_in_line<'r>(
        self,
        request: &'r PlaceRequest<'_>,
        first: bool,
    ) -> MadeBand<'r> {
        let first =
            first && request.attempt == 0 && !request.asked_again && request.ticket.is_none();
        let (asked, band) = made_band(&self.document.spec, request);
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

    /// [`Self::make_band`] behind its two tests: nothing under a document
    /// that neither states a priority nor reads one, and nothing for a
    /// request whose band a call made already.
    #[inline(always)]
    pub(super) fn band_made<'r>(
        self,
        request: &'r PlaceRequest<'_>,
        first: bool,
    ) -> Option<MadeBand<'r>> {
        let makes = self.cuts_bands() && request.made.get().is_none();
        makes.then(|| self.make_band(request, first))
    }

    /// Counts the request of `made` where the making cut its band
    /// ([`Self::make_band`]): the count of a call that made the band
    /// ahead of knowing the request for its own. Its caller knows the
    /// request for a first attempt that states no ticket: a host's own
    /// ticket under a controller, at its mint. A request whose band an
    /// earlier call made hands none, and counts nothing here.
    #[cfg(feature = "follower")]
    pub(super) fn count_cut(self, made: Option<&MadeBand<'_>>) {
        if made.is_some_and(|made| made.cut) {
            self.object.band_cuts.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Cuts the band of `request` as it was made: the band its facts
    /// state, which is the band it asks. `first` is the word of
    /// [`Self::make_band`]: a request made states its retry, and
    /// nothing else that this cut reads. A band at or under the table's
    /// lowest cap is cut by none, so its tenant is not looked up.
    ///
    /// In line, and it hands the lookup the request's fields by value:
    /// a made request whose address a call out of line took is built
    /// apart and copied whole into its place, under every document.
    #[inline(always)]
    pub(super) fn cut_made(self, request: &mut Request<'_>, first: bool) {
        let facts = &mut request.facts;
        if facts.priority > self.document.least_cap {
            let first = first && facts.attempt == 0;
            facts.priority = self.band_of(facts.tenant, facts.priority, first);
        }
    }

    /// [`Self::cut_made`] for the request of a controller's frame, where
    /// its deciding thread's entry has made it, behind the one test of
    /// the document's word. A frame that hands back a ticket is no first
    /// decision, by the word of its `asker`. That word is read behind the
    /// test: a frame under a document that cuts no band reads none of it.
    /// An entry that is handed no asker reads no ticket: a controller
    /// hands none with a frame that it decides over no worker.
    #[inline(always)]
    pub(super) fn cut_asked(self, request: &mut Request<'_>, asker: Option<&Asker>) {
        if self.document.cuts_bands {
            let first = asker.is_none_or(|asker| asker.ticket.is_none());
            self.cut_made(request, first);
        }
    }

    /// The band that a request of `tenant` is decided in where it asks
    /// `band`: the lower of `band` and its tenant's cap, and `band` under
    /// a document that holds no table. One lookup of the tenant. Where
    /// `first` is set and the band was cut, the request is counted. Out
    /// of line and cold, as [`Self::make_band`] is.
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
