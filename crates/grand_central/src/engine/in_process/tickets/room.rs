//! Ticket orders share a band level. Only `first-fit` and `best-fit` size
//! tickets against the remaining room on individual workers.

use std::time::Duration;

use super::{put_out, Carried, Measure, Part, PutOut, Room, Terms};
use crate::engine::framework::admission::{
    booked::Under, BandEntries, LoadLimits, RequestScales, TicketEnd,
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
        let ok = if entries.sizes(band) {
            self.fits(part, pools)
        } else {
            !self.reads_queue_request() || self.fits_request(part, pools)
        };
        ok && Self::book(self, part, pools)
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
                && (!self.reads_queue_request() || self.fits_request(part, pools))
        }
    }

    fn arrives(&self, part: Part, pools: u8, band: i32) -> bool {
        let level = self.entries().level_of(band);
        let under = Under { part, level };
        Self::candidate(self, under)
            && (!self.reads_queue_request() || self.fits_request(under, pools))
            && self.pass_first()
    }

    fn measure(&self, band: i32) -> Measure {
        Self::measure(self, self.hold().entries.level_of(band))
    }

    fn request_scales(&self) -> RequestScales {
        Self::request_scales(self)
    }

    fn unbook(&self, _: Part, pools: u8) {
        Self::unbook(self, pools);
    }

    fn begin_unbook_hold(&self) -> bool {
        Self::begin_unbook_hold(self)
    }

    fn end_unbook_hold(&self) {
        Self::end_unbook_hold(self);
    }

    fn mark_unobservable_stale(&self) {
        Self::mark_unobservable_stale(self);
    }

    fn unbooking_closed(&self) -> bool {
        Self::unbooking_closed(self)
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

    fn put_out(&self, part: Part, pools: u8, band: i32) -> bool {
        let arrival =
            (self.entries().sizes(band) || self.reads_queue_request()).then_some((part, pools));
        Self::put_out(self, band, arrival).is_some()
    }

    fn put_out_checked(&self, part: Part, pools: u8, band: i32) -> PutOut {
        let arrival =
            (self.entries().sizes(band) || self.reads_queue_request()).then_some((part, pools));
        Self::put_out_checked(self, band, arrival)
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
