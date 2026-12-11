//! The room that an admission's load limits are to the file of tickets
//! ([`Room`]): a turn, the two looks and the measure, each at the level of
//! the ticket's band.

use std::time::Duration;

use super::{put_out, Measure, Part, Room, Terms};
use crate::{
    document::spec::QueueOrder,
    engine::framework::admission::{
        booked::{Booked, Under},
        BandEntries, LoadLimits, TicketEnd,
    },
};

impl Room for LoadLimits {
    fn holds(&self, band: i32) -> bool {
        Self::holds(self, band)
    }

    fn book(&self, part: Part, pools: u8, band: i32) -> bool {
        (!sizes(self, band) || counted::<Looks>(self, part, pools, band))
            && counted::<Books>(self, part, pools, band)
    }

    fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
        if sizes(self, band) {
            counted::<Looks>(self, part, pools, band)
        } else {
            counted::<Arrives>(self, part, pools, band)
        }
    }

    fn arrives(&self, part: Part, pools: u8, band: i32) -> bool {
        counted::<Arrives>(self, part, pools, band)
    }

    fn measure(&self, band: i32) -> Measure {
        // The band's own mark; the level is 0 where no entry reserves.
        Self::measure(self, self.hold().entries.level_of(band))
    }

    fn unbook(&self, _: Part, pools: u8) {
        Self::unbook(self, pools);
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

    fn put_out(&self, _: Part, _: u8, band: i32) -> bool {
        Self::put_out(self, band).is_some()
    }

    fn sought(&self, band: i32) -> (bool, bool) {
        Self::sought(self, band)
    }

    /// Only load limits that price sends ([`LoadLimits::prices_sends`]) keep a booking past
    /// the answer, so only they list the request for eviction.
    fn took_turn(&self, part: Part, pools: u8, band: i32, seed: u64) {
        if self.prices_sends() {
            put_out::offer(self, part, pools, band, seed);
        }
    }

    fn owing(&self) -> Option<&LoadLimits> {
        let list = self.put_out_list()?;
        list.take_owed().then_some(self)
    }
}

/// Whether `band`'s order is `first-fit` or `best-fit`, which size a ticket against one worker's
/// room. No entry names a starved ticket's `i32::MAX`.
fn sizes(load_limits: &LoadLimits, band: i32) -> bool {
    let entries = &load_limits.hold().entries;
    let order = || entries.order_of(band).0;
    entries.chooses() && matches!(order(), QueueOrder::FirstFit | QueueOrder::BestFit)
}

/// What judges a ticket's part once [`counted`] said the level of its
/// band: the turn, or the look that writes no count.
trait Judges {
    /// Whether a turn for `part` stands on the load limits of `pools`.
    fn judge(load_limits: &LoadLimits, part: impl Booked, pools: u8) -> bool;
}

/// The booking ([`LoadLimits::book`]).
struct Books;

impl Judges for Books {
    fn judge(load_limits: &LoadLimits, part: impl Booked, pools: u8) -> bool {
        load_limits.book(part, pools)
    }
}

/// The sized look of `first-fit` and `best-fit` ([`LoadLimits::fits`]).
struct Looks;

impl Judges for Looks {
    fn judge(load_limits: &LoadLimits, part: impl Booked, pools: u8) -> bool {
        load_limits.fits(part, pools)
    }
}

/// The look that reads no size ([`LoadLimits::candidate`]).
struct Arrives;

impl Judges for Arrives {
    fn judge(load_limits: &LoadLimits, part: impl Booked, _: u8) -> bool {
        load_limits.candidate(part)
    }
}

/// Has `J` judge a ticket's `part` at the level of `band` under
/// `load_limits`. The room's turn and its look share this one dispatch,
/// so a look judges a ticket as the turn behind it does.
fn counted<J: Judges>(load_limits: &LoadLimits, part: Part, pools: u8, band: i32) -> bool {
    // A band that an entry's reserve lies over is judged by its own
    // marks. An admission that reserves nothing pays this one test.
    let entries = &load_limits.hold().entries;
    if entries.reserves() {
        let level = entries.level_of(band);
        return J::judge(load_limits, Under { part, level }, pools);
    }
    J::judge(load_limits, part, pools)
}
