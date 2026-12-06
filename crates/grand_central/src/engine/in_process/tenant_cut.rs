//! The cut of a request's priority band to its tenant's highest.
//!
//! A document may state a tenant's highest band (`tenants`). Under such a
//! document the engine cuts the band that a request states where the
//! request enters a call, so a binding's match, an admission and a plugin
//! all read the cut band:
//!
//! - **The engine's own placing calls** take the request as their caller
//!   states it, and read its band at several places ahead of its making.
//!   A call that places a request goes on with a copy of the request that
//!   bears the cut band ([`Loaded::cut_copy`]), out of line
//!   (`place::placed_cut`): one lookup a call. The request such a call
//!   makes is made of the copy. A named request that the count of its
//!   estimate places takes its copy on that road
//!   (`overriding::placed_by_count`).
//! - **A binding's match** cuts the band it reads by itself, of whatever
//!   facts a lookup hands it (`ByModel::walked`). So a request that names
//!   its profile, a pair's decode call and a controller's frame find
//!   their binding by the cut band, with a request made or with none.
//! - **A request that its host makes** is cut where it is made
//!   ([`Loaded::made`]). So is the request of a call that makes it ahead
//!   of the document in force, with no copy: a pair's decode call. A
//!   controller's frame is cut right behind its making, at the entry its
//!   deciding thread calls ([`Loaded::cut_asked`]), and an encode
//!   request's there too. An ask of a controller states the band as its
//!   host stated it: that controller cuts it by its own document.
//! - **A request that its host hands made**, over its own lists, is cut
//!   in the host's own request, ahead of the admission's judge
//!   (`PairLists::decide`, `EncodeLists::decide`).
//! - **A host's own ticket under a controller** is held, counted and kept
//!   in the cut band, by such a copy too. Its mint is its request's first
//!   decision at this host ([`Loaded::count_cut`]).
//!
//! The cut is the lower of two numbers, so a band cut once more stands as
//! it stood.
//!
//! The engine counts a request whose stated band stood over its tenant's
//! highest, once, at its first decision (`InProcess::render_series`):
//! where the band is first cut. A retry, a request that states a ticket,
//! an ask made again and a pair's decode decided again count nothing. A
//! controller counts a frame as its admission judges one: a frame that
//! states no retry and hands back no ticket is a first decision. So is
//! one that it decides over no worker, with a ticket too: no step reads
//! the ticket there.
//!
//! Under a document with no `tenants` a request pays one test at each
//! place it passes, and nothing here runs. No such test stands between a
//! request's making and its use: the cut reads the made request's own
//! fields in line, and its lookup alone stands out of line.

use std::sync::atomic::Ordering;

use super::{
    hold::Asker,
    request::{tenant_of, PlaceRequest},
    Loaded,
};
use crate::engine::{decision_engine::Request, view::Identity};

impl Loaded<'_, '_> {
    /// Whether the document states a tenant's highest band: the word an
    /// entry reads ahead of its cut ([`Self::band_of`]).
    #[inline(always)]
    pub(super) fn cuts_bands(self) -> bool {
        self.document.cuts_bands
    }

    /// The copy of `request` that a call goes on with under a document
    /// that states a tenant's highest band: `request` with its band cut
    /// to its tenant's. Its caller asks for it behind one test of that
    /// word ([`Self::cuts_bands`]), and for a request that is no such
    /// copy already. Out of line and cold: a request under a document
    /// with no `tenants` holds no part of it.
    ///
    /// `first` says whether the call may be the request's first decision.
    /// The cut is then counted, unless the request states a retry, a
    /// ticket or an ask made again. A request behind a pick that its
    /// host gave up comes as such an ask: its controller judged it, so
    /// this engine cuts its band and counts no cut of it.
    #[cold]
    #[inline(never)]
    pub(super) fn cut_copy<'a>(self, request: &PlaceRequest<'a>, first: bool) -> PlaceRequest<'a> {
        let first =
            first && request.attempt == 0 && !request.asked_again && request.ticket.is_none();
        PlaceRequest {
            priority: self.band_of(tenant_of(request), request.priority, first),
            band_cut: true,
            ..*request
        }
    }

    /// Counts `request` where `band`, the band of its copy
    /// ([`Self::cut_copy`]), is under the band it states: the count of a
    /// call that made the copy ahead of knowing the request for its own.
    /// Its caller knows the request for a first attempt that states no
    /// ticket: a host's own ticket under a controller, at its mint.
    #[cfg(feature = "follower")]
    pub(super) fn count_cut(self, request: &PlaceRequest<'_>, band: i32) {
        if band < request.priority {
            self.object.band_cuts.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Cuts the band of `request` as it was made. `first` is the word of
    /// [`Self::cut_copy`]: a request made states its retry, and
    /// nothing else that this cut reads.
    ///
    /// In line, and it hands the lookup the request's fields by value:
    /// a made request whose address a call out of line took is built
    /// apart and copied whole into its place, under every document.
    #[inline(always)]
    pub(super) fn cut_made(self, request: &mut Request<'_>, first: bool) {
        let facts = &mut request.facts;
        facts.priority = self.band_of(facts.tenant, facts.priority, first && facts.attempt == 0);
    }

    /// [`Self::cut_made`] for the request of a controller's frame, where
    /// its deciding thread's entry has made it, behind the one test of
    /// the document's word. A frame that hands back a ticket is no first
    /// decision, by the word of its `asker`. That word is read behind the
    /// test: a frame under a document with no `tenants` reads none of it.
    /// An entry that is handed no asker reads no ticket: a controller
    /// hands none with a frame that it decides over no worker.
    #[inline(always)]
    pub(super) fn cut_asked(self, request: &mut Request<'_>, asker: Option<&Asker>) {
        if self.document.cuts_bands {
            let first = asker.is_none_or(|asker| asker.ticket.is_none());
            self.cut_made(request, first);
        }
    }

    /// The band that a request of `tenant` is decided in where it states
    /// `band`: the lower of `band` and its tenant's highest, and `band`
    /// under a document that states none. One lookup of the tenant.
    /// Where `first` is set and the band was cut, the request is counted.
    /// Out of line and cold, as [`Self::cut_copy`] is.
    #[cold]
    #[inline(never)]
    fn band_of(self, tenant: Identity<'_>, band: i32, first: bool) -> i32 {
        let Some(bands) = self.document.spec.engine().tenant_bands() else {
            return band;
        };
        let cut = bands.cut(tenant, band);
        if first && cut < band {
            self.object.band_cuts.fetch_add(1, Ordering::Relaxed);
        }
        cut
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/tenant_cut/tests.rs"]
mod tests;
