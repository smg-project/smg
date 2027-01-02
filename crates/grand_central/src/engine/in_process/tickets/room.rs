//! Ticket orders share a band level. Only `first-fit` and `best-fit` size
//! tickets against the remaining room on individual workers.

use std::time::Duration;

use super::{put_out, Carried, FastBook, Measure, Part, PutOut, Room, Terms};
use crate::engine::framework::admission::{
    booked::{FastFit, Under},
    BandEntries, LoadLimits, TicketEnd,
};

impl Room for LoadLimits {
    fn holds(&self, band: i32) -> bool {
        Self::holds(self, band)
    }

    fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
        let Some(band) = band else {
            return Self::book(self, part, pools);
        };
        let entries = self.entries();
        let part = Under {
            part,
            level: entries.level_of(band),
        };
        (!entries.sizes(band) || self.fits(part, pools)) && Self::book(self, part, pools)
    }

    fn book_fast(&self, part: Part, pools: u8, band: i32) -> FastBook {
        let entries = self.entries();
        let part = Under {
            part,
            level: entries.level_of(band),
        };
        if !entries.sizes(band) {
            return FastBook::from_booked(Self::book(self, part, pools));
        }
        match self.fits_fast(part, pools) {
            FastFit::Fits => FastBook::from_booked(Self::book(self, part, pools)),
            FastFit::NoRoom => FastBook::NoRoom,
            FastFit::Dirty => FastBook::Dirty,
            FastFit::Unsummarized => FastBook::Unsummarized,
        }
    }

    fn book_exact(&self, part: Part, pools: u8, band: i32) -> Option<bool> {
        let entries = self.entries();
        let part = Under {
            part,
            level: entries.level_of(band),
        };
        if !entries.sizes(band) {
            return Some(Self::book(self, part, pools));
        }
        match self.fits_exact(part, pools) {
            FastFit::Fits => Some(Self::book(self, part, pools)),
            FastFit::NoRoom => Some(false),
            FastFit::Dirty | FastFit::Unsummarized => None,
        }
    }

    fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
        let entries = self.entries();
        let part = Under {
            part,
            level: entries.level_of(band),
        };
        if entries.sizes(band) {
            self.fits(part, pools)
        } else {
            Self::candidate(self, part)
        }
    }

    fn turn_stands(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
        let entries = self.entries();
        let (level, sized) = band.map_or((0, false), |b| (entries.level_of(b), entries.sizes(b)));
        Self::turn_stands(self, part, pools, level, sized)
    }

    fn arrives(&self, part: Part, _: u8, band: i32) -> bool {
        let level = self.entries().level_of(band);
        Self::candidate(self, Under { part, level }) && self.pass_first()
    }

    fn arrives_binding(&self, _: Part, _: u8, band: i32, (ahead, record): (bool, bool)) -> bool {
        Self::arrives_binding(self, self.entries().level_of(band), ahead, record)
    }

    fn measure(&self, band: i32) -> Measure {
        Self::measure(self, self.hold().entries.level_of(band))
    }

    fn unbook(&self, _: Part, pools: u8) {
        Self::unbook(self, pools);
    }

    fn unbook_quiet(&self, _: Part, pools: u8) {
        let _ = Self::unbook_quiet(self, pools);
    }

    fn begin_unbook_hold(&self) -> bool {
        Self::begin_unbook_hold(self)
    }

    fn end_unbook_hold(&self) {
        Self::end_unbook_hold(self);
    }

    fn defer_unbook(&self, _: Part, pools: u8, unbook: bool) {
        Self::defer_unbook(self, pools, unbook);
    }

    fn mark_unobservable_stale(&self) {
        Self::mark_unobservable_stale(self);
    }

    fn unbooking_closed(&self) -> bool {
        Self::unbooking_closed(self)
    }

    fn needs_unobservable_refresh(&self) -> bool {
        Self::needs_unobservable_recheck(self)
    }

    fn unstaffed(&self) -> bool {
        Self::unstaffed(self)
    }

    fn unlisted(&self) -> bool {
        Self::unlisted(self)
    }

    fn number(&self) -> u64 {
        Self::number(self)
    }

    fn waits(&self, any: bool) {
        Self::waits(self, any);
    }

    fn terms(&self) -> Terms {
        let hold = self.hold();
        Terms {
            queue_timeout: Duration::from_millis(hold.queue_timeout_ms.into()),
            queue_size: hold.queue_size,
            retry_after: hold.retry_after_s,
        }
    }

    fn entries(&self) -> &BandEntries {
        &self.hold().entries
    }

    fn ended(&self, band: i32, end: TicketEnd, waited: Duration) {
        Self::ended(self, band, end, waited);
    }

    fn put_out_checked(&self, part: Part, pools: u8, band: (i32, bool), scan_open: bool) -> PutOut {
        // A starved ticket's turn is not sized, but `request.` terms still judge its pick.
        let sizes = self.entries().sizes(band.0) && (!band.1 || self.reads_request());
        Self::put_out_checked(self, band, sizes.then_some((part, pools)), scan_open)
    }

    fn sought(&self, band: i32) -> (bool, bool) {
        Self::sought(self, band)
    }

    fn took_turn(&self, part: Part, pools: u8, band: i32, carried: Carried) {
        if self.prices_sends() {
            put_out::offer(self, part, pools, band, carried);
        }
    }

    fn owing(&self) -> Option<&LoadLimits> {
        let list = self.put_out_list()?;
        list.take_owed().then_some(self)
    }
}
