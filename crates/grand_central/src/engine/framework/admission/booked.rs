//! The turns an admission gives out, and the parts it keeps on its workers.
//!
//! **Which admission keeps a booking** ([`Hold::keeps`]): one under
//! `enforce`, and one under `count-only` whose document states a `share`
//! under 1, or whose part follows the count of hosts (`share: auto` in a
//! host that states its count), so that its count reads what `enforce`
//! would hold. Under
//! `count-only` at the whole share a request takes no turn and reads the
//! latch alone: its part goes on no worker at its pick, and its send is
//! counted where it goes.
//!
//! A waiting request whose turn comes takes that turn on the pools of its
//! road ([`LoadLimits::book`]): it counts as on its way to a worker, and
//! no number of its part is read. An arrival that passes takes no turn
//! ([`LoadLimits::open`]). Where a request's placing call picks its
//! workers a turn ends, and the request's part goes on them there: one
//! request and its prompt's tokens, as a count of sends takes them. The
//! part stays on each worker until its send is counted there, or until its
//! request is given up ([`Admitted::unbook`]). So one waiting request goes
//! for each worker that has room, and a worker's load reads every request
//! that picked it.
//!
//! A booking is kept by the key of its request ([`Admitted::record`]): a
//! single request's seed, a pair's lease. The key says which of the two
//! it is ([`Key`]). The words of the request's lease end it, a pool at a
//! time and each pool once, whichever word says so twice. A lease's guard
//! says a word of each side it holds, at its drop too, so no booking
//! outlives its request.
//!
//! **What the limits charged** a request stands beside its booking, under
//! the same key and the same lock, where a limit of tokens took its part
//! ([`Admitted::charged`]). The end of the side that states the request's
//! tokens takes it, once: a single's one side, a pair's decode
//! ([`Admitted::settled`]). A word that gives that side up takes it too,
//! untrued ([`Admitted::given_up`]), and so does a prefill's last word
//! whose decode never went ([`Admitted::never_went`]). A decode call that
//! takes no decode leaves its pair's decode chosen again, and the word
//! with it ([`Admitted::decode_given_up`]). So the word ends with the
//! last word of its request's lease, and the table holds one for each
//! request that is out under a limit of tokens. A request that is charged
//! and issued no lease leaves none. A document that states no limit of
//! tokens keeps none, and its bookings stand as they did.

use std::{
    collections::hash_map::{Entry, OccupiedEntry},
    sync::{
        atomic::Ordering::{Relaxed, SeqCst},
        Arc,
    },
};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

pub(crate) use self::{DECODE_POOL as DECODES, FIRST_POOL as FIRST};
#[cfg(feature = "controller")]
use super::put_out::OfLease;
use super::{
    crossed_for,
    limits::{self, Charged},
    member_among, Admitted, Engine, LoadLimits, Part, Senders, Since, UNLISTED, WAITS,
};
use crate::{
    document::spec::QueueOrder,
    engine::{
        decision::{Decision, Target},
        decision_engine::HeldDecision,
        view::{Phase, WorkerId},
    },
    tracking::lease::{Lease, Outcome, Side, TransportClass},
};

/// The encoders' pool among the pools of a request's road
/// ([`LoadLimits::ENCODERS`]): the road of a request with an item holds it
/// beside its pair's two. No part is booked on it.
pub(crate) const ENCODERS: u8 = 1 << LoadLimits::ENCODERS;

/// What one queue of an admission's scheduler says of the tickets of its
/// bands: an entry. A queue that states the hold's own size and wait and
/// nothing more gives none.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct BandTerms {
    /// The entry's bands, both inclusive: the queue's priority last.
    pub(crate) bands: (i32, i32),
    /// The longest a ticket of those bands waits, in milliseconds
    /// (the queue's `timeout_ms`).
    pub(crate) queue_timeout_ms: u32,
    /// The age at which the first waiting ticket of those bands is
    /// starved, in milliseconds (`starvation_threshold_ms`): zero where
    /// the entry states none, and its tickets do not age.
    pub(crate) starvation_threshold_ms: u32,
    /// The most tickets of those bands in one host (the queue's `size`).
    pub(crate) queue_size: u16,
    /// The order in which the queue's tickets take their turns (the
    /// queue's `order`): `fifo` where the queue states none.
    pub(crate) queue_order: QueueOrder,
    /// The share of every load limit that the bands under the entry leave
    /// free (`reserved_share`).
    pub(crate) reserved_share: f64,
}

impl BandTerms {
    /// Whether `band` is one of the entry's.
    pub(crate) const fn names(&self, band: i32) -> bool {
        self.bands.0 <= band && band <= self.bands.1
    }

    /// Whether `order` gives every turn of its band, the earliest
    /// ticket's too. `fifo` and `first-fit` do not: under them a band's
    /// earliest ticket takes its turn by arrival where it fits. That is
    /// their own choice, and no rule of the queue.
    pub(crate) const fn every_turn(order: QueueOrder) -> bool {
        !matches!(order, QueueOrder::Fifo | QueueOrder::FirstFit)
    }
}

/// The entries an admission's queues give, in the document's order. A band
/// that no entry names reads the hold's own words.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct BandEntries {
    entries: [BandTerms; Self::MOST],
    /// How many of them the document's queues give.
    listed: u8,
    /// Whether one of them states the age at which its first ticket is
    /// starved ([`Self::ages`]).
    ages: bool,
    /// The entries that state that age, each by its place among `entries`,
    /// the lowest band's first ([`Self::ageing`]). A place behind the last
    /// of them names no entry: no count of them is kept.
    aged: [u8; Self::MOST],
    /// The lowest band of each entry that reserves a share
    /// (`reserved_share`), the highest entry first, and how many they are.
    floors: [i32; Self::MOST],
    reserving: u8,
    /// The part of a load limit that a band of each level may fill on a
    /// worker: 1 less the reserves of the entries over it.
    factors: [f64; Self::LEVELS],
    /// What the entries' orders (a queue's `order`) ask of a turn and of
    /// a filing, four bits: [`Self::CHOOSES`] where an entry says an
    /// order other than `fifo`, [`Self::EVERY_TURN`] where such an order
    /// gives every turn of its bands ([`BandTerms::every_turn`]),
    /// [`Self::OWN_FILING`] where one files its tickets a second time,
    /// and [`Self::BY_TENANT`] where it files them by tenant. One byte: a
    /// filing reads it whole ([`Self::chooses`]), and a turn by one
    /// compare ([`Self::walks`]).
    chosen: u8,
    /// The entries that may put a placed request of a lower band out
    /// (`can_preempt`), a bit an entry in the document's order
    /// ([`Self::putting_out`]).
    rights: u8,
    /// Whether an entry reserves a share or states that right
    /// ([`Self::banded`]): one byte, so the request that reads it behind a
    /// closed latch reads no second word.
    banded: bool,
    /// Whether an entry says an order other than `fifo` or states that
    /// right ([`Self::files_apart`]): one byte, so the filing of a ticket
    /// reads no second word where neither stands.
    apart: bool,
    /// How many queues the scheduler lists, with an entry or none.
    queues: u8,
    /// Each queue's own priority, the highest first.
    tops: [i32; Self::MOST],
    /// Whether the table is one plain queue's ([`Self::plain`]).
    plain: bool,
}

impl Default for BandEntries {
    fn default() -> Self {
        Self::NONE
    }
}

impl BandEntries {
    /// The most entries an admission's queues give: the shape's check holds
    /// a document to as many queues.
    pub(crate) const MOST: usize = 8;

    /// The levels a band may stand at: one for each count of entries that
    /// reserve a share over it, from none to all of them.
    pub(crate) const LEVELS: usize = Self::MOST + 1;

    /// The bit of an entry that says an order other than `fifo`.
    const CHOOSES: u8 = 1;

    /// The bit of an entry whose order gives every turn of its bands.
    const EVERY_TURN: u8 = 2;

    /// The bit of an entry whose order files a ticket a second time, in
    /// an order of its own: `tenant-fair` by its request's tenant, and
    /// `smallest-first` by its size. Such an order gives every turn too.
    /// The byte's top bit: a filing reads this word by one test of the
    /// byte's sign.
    const OWN_FILING: u8 = 0x80;

    /// The bit of an entry whose order files a ticket by its request's
    /// tenant: `tenant-fair`.
    const BY_TENANT: u8 = 0x40;

    /// No entry: every band reads the hold's own words.
    pub(crate) const NONE: Self = Self {
        entries: [BandTerms {
            bands: (0, 0),
            queue_timeout_ms: 0,
            starvation_threshold_ms: 0,
            queue_size: 0,
            queue_order: QueueOrder::Fifo,
            reserved_share: 0.0,
        }; Self::MOST],
        listed: 0,
        ages: false,
        aged: [u8::MAX; Self::MOST],
        floors: [0; Self::MOST],
        reserving: 0,
        factors: [1.0; Self::LEVELS],
        chosen: 0,
        rights: 0,
        banded: false,
        apart: false,
        queues: 0,
        tops: [i32::MAX; Self::MOST],
        plain: false,
    };

    /// The entries of `listed`, in their order: the first eight stand.
    pub(crate) fn of(listed: impl IntoIterator<Item = BandTerms>) -> Self {
        let mut entries = Self::NONE;
        for (kept, entry) in entries.entries.iter_mut().zip(listed) {
            *kept = entry;
            entries.listed += 1;
            entries.ages |= entry.starvation_threshold_ms != 0;
            if entry.queue_order != QueueOrder::Fifo {
                entries.chosen |= Self::CHOOSES;
            }
            if BandTerms::every_turn(entry.queue_order) {
                entries.chosen |= Self::EVERY_TURN;
            }
            if entry.queue_order == QueueOrder::TenantFair {
                entries.chosen |= Self::OWN_FILING | Self::BY_TENANT;
            }
            if entry.queue_order == QueueOrder::SmallestFirst {
                entries.chosen |= Self::OWN_FILING;
            }
        }
        // The entries that age, the lowest band's first: the order a pass
        // tries their starved tickets in, written once, so a pass walks
        // it in place. No band stands in two entries, so the entries stand
        // apart by their lowest band.
        let table = entries.entries;
        let stated = (0_u8..).zip(table).take(usize::from(entries.listed));
        let ageing = stated.filter(|(_, entry)| entry.starvation_threshold_ms != 0);
        let mut aged = 0;
        for (place, (at, _)) in entries.aged.iter_mut().zip(ageing) {
            *place = at;
            aged += 1;
        }
        if let Some(aged) = entries.aged.get_mut(..aged) {
            aged.sort_unstable_by_key(|&at| table.get(usize::from(at)).map(|entry| entry.bands.0));
        }
        // A level's factor leaves the reserves of the entries over it, the
        // highest entry first: ranges do not meet, so an entry lies wholly
        // over a band or not at all. An entry that reserves nothing makes
        // no level.
        let mut over = entries.entries;
        let over = over
            .get_mut(..usize::from(entries.listed))
            .unwrap_or_default();
        over.sort_unstable_by_key(|entry| core::cmp::Reverse(entry.bands.0));
        let mut reserving = over.iter().filter(|entry| entry.reserved_share > 0.0);
        let mut reserved = 0.0;
        let levels = entries
            .floors
            .iter_mut()
            .zip(entries.factors.iter_mut().skip(1));
        for (floor, factor) in levels {
            if let Some(entry) = reserving.next() {
                (*floor, reserved) = (entry.bands.0, reserved + entry.reserved_share);
                entries.reserving += 1;
            }
            *factor = 1.0 - reserved;
        }
        entries.banded = entries.reserving != 0;
        entries.apart = entries.chosen != 0;
        entries
    }

    /// These entries under a scheduler whose queues' own priorities are
    /// `tops`, the first eight: the whole list.
    pub(crate) fn over(mut self, tops: impl IntoIterator<Item = i32>) -> Self {
        (self.queues, self.tops) = (0, [i32::MAX; Self::MOST]);
        for (kept, top) in self.tops.iter_mut().zip(tops) {
            *kept = top;
            self.queues += 1;
        }
        if let Some(stated) = self.tops.get_mut(..usize::from(self.queues)) {
            stated.sort_unstable_by_key(|&top| core::cmp::Reverse(top));
        }
        self.plain = self.queues == 1 && self.listed == 0;
        self
    }

    /// The own priority of the queue that takes `band`: the lowest queue
    /// whose priority stands at or over it. A table of no queues, as a
    /// room's default ([`Self::NONE`]), reads each band as a queue of its own.
    #[inline(never)]
    pub(crate) fn queue_of(&self, band: i32) -> i32 {
        let tops = self.tops.iter().take(usize::from(self.queues));
        let over = tops.take_while(|&&top| top >= band);
        over.last().copied().unwrap_or(band)
    }

    /// Whether the table is one plain queue's: the whole list is one queue
    /// that gives no entry, so a ticket is filed under [`Self::only`].
    pub(crate) const fn plain(&self) -> bool {
        self.plain
    }

    /// The own priority of the table's highest queue.
    pub(crate) const fn only(&self) -> i32 {
        self.tops[0]
    }

    /// Whether an entry reserves a share of the load limits. Where none
    /// does, every band stands at the highest level.
    pub(crate) const fn reserves(&self) -> bool {
        self.reserving != 0
    }

    /// Whether a request of these entries is judged by its band behind a
    /// latch that never stands open: an entry reserves a share
    /// ([`Self::reserves`]) or may put a request out ([`Self::puts_out`]).
    /// The step reads this one byte for both.
    pub(crate) const fn banded(&self) -> bool {
        self.banded
    }

    /// Whether the filing of a ticket runs rows beside the file's own: an
    /// entry says an order other than `fifo` ([`Self::chooses`]) or may
    /// put a request out ([`Self::puts_out`]). The filing reads this one
    /// byte for both.
    pub(crate) const fn files_apart(&self) -> bool {
        self.apart
    }

    /// The level of `band`: how many entries that reserve a share lie
    /// wholly over it. A band of the highest level, 0, reads a load limit
    /// whole.
    pub(crate) fn level_of(&self, band: i32) -> usize {
        if !self.reserves() {
            return 0;
        }
        self.level_under(band)
    }

    /// [`Self::level_of`] under entries that reserve a share, as the caller
    /// read: it asks that word no second time.
    pub(crate) fn level_under(&self, band: i32) -> usize {
        let floors = self.floors.iter().take(usize::from(self.reserving));
        floors.filter(|&&floor| floor > band).count()
    }

    /// The mark of a band of `level` on a load limit under which a worker
    /// can hold `ceiling`: that, less the reserves of the entries over the
    /// band. Every reader of a band's mark takes it here
    /// ([`super::LoadLimitRule::marks`]). The highest level reads the worker's
    /// whole capacity, and multiplies nothing.
    #[inline(always)]
    pub(crate) fn ceiling_of(&self, level: usize, ceiling: f64) -> f64 {
        if level == 0 {
            return ceiling;
        }
        self.factors
            .get(level)
            .map_or(ceiling, |factor| ceiling * factor)
    }

    /// How many levels the bands stand at: one more than the entries that
    /// reserve a share, and one where none does.
    pub(crate) fn levels(&self) -> usize {
        usize::from(self.reserving) + 1
    }

    /// The bit of every level the bands stand at ([`crossed_for`]): the
    /// one bit where no entry reserves.
    pub(crate) const fn every_level(&self) -> u32 {
        (2 << self.reserving) - 1
    }

    /// Whether the document's queues give no entry.
    pub(crate) const fn is_empty(&self) -> bool {
        self.listed == 0
    }

    /// Whether an entry ages: the one word of the entries that a turn's
    /// choice reads. Where none does, an order's turns are chosen as
    /// under a document whose queues give none.
    pub(crate) const fn ages(&self) -> bool {
        self.ages
    }

    /// Whether an entry says an order other than `fifo`: the word of the
    /// entries that the filing of a ticket reads. Where none does, no
    /// ticket passes another, as under a document whose queues give none. A
    /// band reads its own entry's order ([`Self::order_of`]). Such an
    /// entry ages: the validator refuses one that states no threshold.
    pub(crate) const fn chooses(&self) -> bool {
        self.chosen != 0
    }

    /// Whether an entry says an order other than `fifo`, and each such
    /// order walks its band by arrival, as `first-fit` does: none gives
    /// every turn ([`Self::every_turn`]). The turns of such a document go
    /// on by arrival, ahead of each band's pass. One compare of the byte:
    /// the test a turn's pass of the starved tickets makes.
    pub(crate) const fn walks(&self) -> bool {
        self.chosen == Self::CHOOSES
    }

    /// Whether an entry's order gives every turn of its bands
    /// ([`BandTerms::every_turn`]): the pass of such a band goes ahead of
    /// its earliest ticket's own turn.
    pub(crate) const fn every_turn(&self) -> bool {
        self.chosen & Self::EVERY_TURN != 0
    }

    /// Whether an entry's order files a ticket a second time, in an order
    /// of its own (a queue's `order: tenant-fair` or `smallest-first`):
    /// the filing of a ticket under such entries files it there, ahead of
    /// its pass. A band reads its own entry's order ([`Self::order_of`]).
    pub(crate) const fn own_filing(&self) -> bool {
        self.chosen & Self::OWN_FILING != 0
    }

    /// Whether an entry's order files a ticket by its request's tenant
    /// (a queue's `order: tenant-fair`): the filing of a ticket under such
    /// entries has it join its tenant's line, and their document reads
    /// each request's tenant. A band reads its own entry's order
    /// ([`Self::order_of`]).
    pub(crate) const fn by_tenant(&self) -> bool {
        self.chosen & Self::BY_TENANT != 0
    }

    /// The order of the tickets of `band` (its queue's `order`), with the age
    /// at which one of them is starved, in milliseconds: the words of the
    /// entry that names the band. A band that no entry names is `fifo`,
    /// and reads no age.
    #[inline(always)]
    pub(crate) fn order_of(&self, band: i32) -> (QueueOrder, u32) {
        self.of_band(band).map_or((QueueOrder::Fifo, 0), |entry| {
            (entry.queue_order, entry.starvation_threshold_ms)
        })
    }

    /// These entries with their rights: `rights` says of each entry, in
    /// the document's order, whether it may put a placed request of a
    /// lower band out (`can_preempt`).
    pub(crate) fn putting_out(mut self, rights: impl IntoIterator<Item = bool>) -> Self {
        let listed = rights.into_iter().take(usize::from(self.listed));
        for (index, right) in listed.enumerate() {
            self.rights |= u8::from(right) << index;
        }
        self.banded |= self.rights != 0;
        self.apart |= self.rights != 0;
        self
    }

    /// Whether an entry may put a request out. Where none may, the engine
    /// keeps no list of the requests it placed, and no arrival looks for
    /// one.
    pub(crate) const fn puts_out(&self) -> bool {
        self.rights != 0
    }

    /// The lowest band of the entry that names `band`, where that entry may
    /// put a request out: an arrival of `band` may put out a request of a
    /// band under it. `None` for a band whose entry states no such right,
    /// and for a band that no entry names.
    pub(crate) fn right_of(&self, band: i32) -> Option<i32> {
        let listed = self.entries.iter().take(usize::from(self.listed));
        let (index, entry) = listed.enumerate().find(|(_, entry)| entry.names(band))?;
        (self.rights & (1 << index) != 0).then_some(entry.bands.0)
    }

    /// The entries' bands, the lowest entry first, and how many they are:
    /// the order a list of placed requests keeps its classes in. No band
    /// stands in two entries, so the entries stand apart by their lowest
    /// band.
    pub(crate) fn ranges(&self) -> ([(i32, i32); Self::MOST], usize) {
        let listed = usize::from(self.listed);
        let mut ranges = self.entries.map(|entry| entry.bands);
        if let Some(stated) = ranges.get_mut(..listed) {
            stated.sort_unstable_by_key(|&(lowest, _)| lowest);
        }
        (ranges, listed)
    }

    /// The highest of the lowest bands of the entries that may put a
    /// request out: a request of a band under it may be put out. `None`
    /// where no entry states the right.
    pub(crate) fn right_over(&self) -> Option<i32> {
        let listed = self.entries.iter().take(usize::from(self.listed));
        let stated = listed.enumerate();
        let rights = stated.filter(|(index, _)| self.rights & (1 << index) != 0);
        rights.map(|(_, entry)| entry.bands.0).max()
    }

    /// The entries that age, the lowest band's first: the order their
    /// starved tickets are tried in. The table wrote that order once
    /// ([`Self::of`]): a pass reads the entries where they stand, and
    /// neither copies nor sorts them.
    pub(crate) fn ageing(&self) -> impl Iterator<Item = &BandTerms> {
        let aged = self.aged.iter();
        aged.map_while(|&at| self.entries.get(usize::from(at)))
    }

    /// What the entry that names `band` says: `None` for a band that no
    /// entry names. No band stands in two entries, so the first that
    /// names it is the one.
    #[inline(always)]
    pub(crate) fn of_band(&self, band: i32) -> Option<&BandTerms> {
        let mut listed = self.entries.iter().take(usize::from(self.listed));
        listed.find(|entry| entry.names(band))
    }
}

/// What an admission's document says of the requests it holds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Hold {
    /// Whether the admission holds requests (`mode: enforce`). Under
    /// `count-only` it counts what it would hold.
    pub(crate) enforce: bool,
    /// The part of a load limit's room this host may use (`share`): the whole
    /// of it for a host that reads no share, and under `share: auto` for
    /// a host that states no count of hosts. Under `share: auto` in a
    /// host that states its count the word here is zero
    /// ([`Self::FOLLOWS`]): the part in force is the load limits' own
    /// ([`LoadLimits::sides`]).
    pub(crate) share: f64,
    /// The longest a ticket waits, in milliseconds (a queue's `timeout_ms`):
    /// the word of every band that no entry names.
    pub(crate) queue_timeout_ms: u32,
    /// The most tickets the admission holds in one host (the scheduler's
    /// `size`, or its queues' sizes together), over every band.
    pub(crate) queue_size: u16,
    /// The range a refusal's retry hint is drawn from, in seconds
    /// (the scheduler's `retry_after_s`).
    pub(crate) retry_after_s: (u16, u16),
    /// What the queues that give an entry say of their bands' tickets.
    pub(crate) entries: BandEntries,
}

impl Hold {
    /// The `share` of a hold whose part follows the count of hosts that
    /// decide alone (`share: auto`): no number of its own, and the part
    /// of its load limits until a host states a count. A document's
    /// number is above zero, so no number that a document writes reads
    /// as this word.
    ///
    /// Such a hold keeps a booking from its start, as a hold under a
    /// share below 1 does ([`Self::keeps`]): the count may move at any
    /// time, and the host's own side is read off the parts that it put on
    /// each worker. At a count of one its part is the whole.
    pub(crate) const FOLLOWS: f64 = 0.0;

    /// Whether the hold's part follows the count of hosts
    /// ([`Self::FOLLOWS`]).
    pub(crate) fn follows(&self) -> bool {
        self.share == Self::FOLLOWS
    }

    /// Whether the part of a request that passes stands on its picked
    /// workers until its send: under `enforce`, and under
    /// `count-only` at a `share` under 1, or at one that follows the count
    /// of hosts ([`Self::FOLLOWS`]). Such an admission's document hears
    /// the words of its leases that end a booking, and a send of the
    /// document reads its pick's word of one. Under `count-only` at the
    /// whole share a request reads the latch alone, and the document pays
    /// none of it.
    pub(crate) fn keeps(&self) -> bool {
        self.enforce || self.share < 1.0
    }
}

impl LoadLimits {
    /// What the admission's document says of the requests it holds.
    pub(crate) const fn hold(&self) -> &Hold {
        &self.hold
    }

    /// Whether a request of a held band passes with no word of the file
    /// of tickets: a worker of each pool has room, and no ticket waits. Never
    /// under entries that reserve a share, whose request reads the word of
    /// its own band ([`Self::open_at`]): the one read says that too, so an
    /// admission that reserves nothing reads no word of a reserve here.
    pub(crate) fn open(&self) -> bool {
        self.latch.load(Relaxed) == 0
    }

    /// [`Self::open`] for a request of a band of `level`, under entries
    /// that reserve a share: a worker of each pool has room for its band,
    /// and no ticket waits. A pool none of whose workers has room for the
    /// bands under a reserve closes nothing to a band over it.
    pub(crate) fn open_at(&self, level: usize) -> bool {
        self.latch.load(Relaxed) & (WAITS | crossed_for(level)) == 0
    }

    /// Says whether a ticket of the admission waits for the model: the
    /// word a request of a held band reads first ([`Self::open`]).
    pub(crate) fn waits(&self, any: bool) {
        if any {
            self.latch.fetch_or(WAITS, Relaxed);
        } else {
            self.latch.fetch_and(!WAITS, Relaxed);
        }
    }

    /// Whether a pool the load limits read holds no worker at all: its lists
    /// stand empty, or the last one that stood did. A pool whose workers
    /// stand and are not counted, their reports stale, is staffed. So is
    /// a pool between two lists of its host, by the count its last list
    /// left ([`Self::unlisted`]). The file of tickets asks this word, of a
    /// pair's two pools alone: the encoders' pool gives no ticket its
    /// turn.
    pub(crate) fn unstaffed(&self) -> bool {
        self.unstaffed_on(FIRST | DECODES)
    }

    /// [`Self::unstaffed`] of the pools of `road`, a request's own. A
    /// request passes at a pool with no worker since its decision sheds it
    /// there, and a pool off its road sheds it nowhere. A request with no
    /// item needs no encoder: the encoders' pool is of the road of a
    /// request with an item alone ([`ENCODERS`]). So under a model with no
    /// encoder a request with an item passes to the decision that sheds it.
    /// One with no item is judged by its pair's load limits: a load limit
    /// of the encoders closes nothing there ([`Self::encoders_absent`]).
    pub(crate) fn unstaffed_on(&self, road: u8) -> bool {
        let pools = self.rules.iter().map(|rule| rule.pool);
        pools.into_iter().any(|pool| {
            let members = self.members.get(pool);
            road & (1 << pool) != 0
                && members.is_some_and(|members| members.load(Relaxed) & !UNLISTED == 1)
        })
    }

    /// Whether no list of a pool the load limits read stands, said once: the
    /// host dropped the list that was asked, and no request was judged
    /// over the next one yet. So it is where no request asked the load limits
    /// at all: a ticket that waits across a pushed document stands on
    /// the later document's load limits, which no request was judged over.
    /// Such a pool's load limits count no worker, and a request alone asks a
    /// list. The word is taken at its read, and the next whole pass of
    /// the load limits says it again while it holds: the file of tickets gives
    /// one ticket its turn by it, whose request has the list asked.
    ///
    /// The word is a pair's two pools': a request with no item asks no
    /// list of the encoders, so their pool says it to nobody. Its bit
    /// stands until its next list, as the pool's state
    /// ([`Self::encoders_absent`]).
    pub(crate) fn unlisted(&self) -> bool {
        let mut said = false;
        for rule in self.rules.iter() {
            if rule.pool == Self::ENCODERS {
                continue;
            }
            let Some(members) = self.members.get(rule.pool) else {
                continue;
            };
            // The word is taken by the call that reads it set.
            if members.load(Relaxed) & UNLISTED != 0 {
                said |= members.fetch_and(!UNLISTED, Relaxed) & UNLISTED != 0;
            }
        }
        said
    }

    /// The load limits' number, which no other load limits of the process have.
    pub(crate) const fn number(&self) -> u64 {
        self.number
    }

    /// Whether a part weighs on a worker: a load limit's sum names a
    /// `sent.` term, the load limit's own among them ([`Self::sized`]).
    /// Where none does, a part adds nothing to any worker's load, and no
    /// count of sends ends it: the admission keeps no part past its turn.
    pub(crate) const fn prices_sends(&self) -> bool {
        self.prices
    }

    /// Takes a turn for one waiting request on the pools of `pools`, where
    /// every pool that a load limit reads has a worker with room for the
    /// request's band beyond the turns out: the answer is whether the turn
    /// stands. A ticket's turn alone counts so: an arrival passes by the
    /// latch's read of the same counts, and writes none ([`Self::open`]).
    /// The turn stands until the request's placing call picks its
    /// workers, where its part goes on them ([`Admitted::record`]), or
    /// gives the request up ([`Self::unbook`]). So one waiting request
    /// goes for each worker that has room, and the next when that one has
    /// been placed.
    ///
    /// The turn counts first on the pools of the request's road, and is
    /// judged behind its own count: two tickets that are woken together
    /// never take the one worker that has room. A turn that does not stand is
    /// taken back, and the latch is set by the counts as they stand behind
    /// that ([`Self::latched`]): another turn may have ended between this
    /// turn's count and its taking back, and a close written blind would
    /// stand over a worker with room. A turn that stands closes the levels
    /// that its own count closes: the next request then reads the latch
    /// alone.
    ///
    /// The part's type states the level of its band ([`Booked::level`]): a
    /// band under a reserve reads the workers that have room under its own
    /// share of each limit. No number of the part is read: a worker under
    /// its limit takes the next request whatever its size.
    pub(crate) fn book(&self, part: impl Booked, pools: u8) -> bool {
        let level = part.level();
        let on = pools & self.ruled & (FIRST | DECODES);
        let mut stands = true;
        for (pool, room) in self.pools.iter().enumerate() {
            let bit = 1 << pool;
            if self.ruled & bit == 0 {
                continue;
            }
            let out = if on & bit == 0 {
                room.turns_out.load(SeqCst)
            } else {
                room.turns_out.fetch_add(1, SeqCst)
            };
            // A case's step runs here, between a turn's count and its
            // judgment.
            #[cfg(test)]
            super::tests::run_the_set_step();
            let free = room.free.get(level).map_or(0, |free| free.load(SeqCst));
            stands &= i64::from(free) > i64::from(out)
                || (pool == Self::ENCODERS && self.encoders_absent());
        }
        for (pool, room) in self.pools.iter().enumerate() {
            if on & (1 << pool) == 0 {
                continue;
            }
            if stands {
                self.close(pool);
            } else {
                room.turns_out.fetch_sub(1, SeqCst);
            }
        }
        if !stands {
            self.latched();
        }
        stands
    }

    /// Whether a turn would stand for a request of the part's band now
    /// ([`Self::book`]), with no count written: the look that a turn takes
    /// at a ticket which may pass an earlier one, and the look by which an
    /// arrival passes at the file of tickets. The answer is a look:
    /// another request may take the worker ahead of the turn that
    /// follows, and that turn is judged again.
    ///
    /// Out of line: the turn of a band whose order is not `fifo` asks it,
    /// and an arrival that the latch sent to the file.
    #[inline(never)]
    pub(crate) fn candidate(&self, part: impl Booked) -> bool {
        let level = part.level();
        self.pools.iter().enumerate().all(|(pool, room)| {
            let free = room.free.get(level).map_or(0, |free| free.load(SeqCst));
            self.ruled & (1 << pool) == 0
                || i64::from(free) > i64::from(room.turns_out.load(SeqCst))
                || (pool == Self::ENCODERS && self.encoders_absent())
        })
    }

    /// Ends a turn on the pools of `pools`: the request's placing call
    /// picked its workers, or gave the request up. Where a level stands
    /// closed the latch is set by the counts again ([`Self::latched`]),
    /// and an order that waits is owed a wake ([`Self::owe`]): its next
    /// ticket may take the turn.
    pub(crate) fn unbook(&self, pools: u8) {
        let on = pools & self.ruled & (FIRST | DECODES);
        if on == 0 {
            return;
        }
        for (pool, room) in self.pools.iter().enumerate() {
            if on & (1 << pool) != 0 {
                room.turns_out.fetch_sub(1, SeqCst);
            }
        }
        if self.latch.load(SeqCst) & self.hold.entries.every_level() != 0 {
            self.latched();
        }
        self.owe();
    }
}

/// The measure of one turn of a band that says `best-fit`, or of a pass
/// of `first-fit` behind its first look, as the turn's room gives it: a
/// limit that sizes a request, with its room and the terms a part is
/// sized by on it. The looks of one turn read one measure, so each
/// ticket's part is set against the same room. An admission's load limits
/// size no request: a worker under its limit takes the next request
/// whatever its size. They give [`Self::NONE`] where a worker has room,
/// and [`Self::FULL`] where none has.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Measure {
    /// The room the load limit has for a part of the turn's band, in the
    /// unit of its sum.
    pub(crate) room: f64,
    /// The load limit's whole ceiling, in that unit. A part that asks
    /// more books only where the load limit stands low enough.
    pub(crate) whole: f64,
    /// What one request adds to the load limit's sum (`sent.requests`).
    pub(crate) request: f64,
    /// What a token of a prompt adds (`sent.tokens`).
    pub(crate) token: f64,
    /// What a token left to prefill adds (`sent.uncached_tokens`).
    pub(crate) uncached: f64,
    /// The bit of the pool the load limit reads: a part that books
    /// nothing on that pool adds nothing to it.
    pub(crate) pool: u8,
}

impl Measure {
    /// No limit sizes a request: every part leaves the same, and the
    /// earliest candidate goes.
    pub(crate) const NONE: Self = Self {
        room: 0.0,
        whole: 0.0,
        request: 0.0,
        token: 0.0,
        uncached: 0.0,
        pool: 0,
    };

    /// No worker has room for the turn's band: no part fits, whatever it
    /// asks, and a pass that fits its tickets ends at it ([`Self::full`]).
    pub(crate) const FULL: Self = Self {
        pool: u8::MAX,
        ..Self::NONE
    };

    /// What a sum of the judgment may be off by, as a share of the load
    /// limit's whole ceiling and the part: far over what its few additions
    /// round by, and far under any part.
    const ROUNDING: f64 = 1e-9;

    /// Whether the measure load limit stands at its band's ceiling, or
    /// over it. The judgment then holds no part of that band, whatever
    /// the part asks ([`LoadLimits::candidate`]): a turn that reads such
    /// a measure has no candidate. Never so where no load limit is the
    /// measure ([`Self::NONE`]).
    #[inline(always)]
    pub(crate) fn full(&self) -> bool {
        self.pool != 0 && self.room <= 0.0
    }

    /// The room that `part`, booked on `pools`, would leave on the
    /// measure: its room less what the part adds there, as the part's
    /// booking counts it ([`Left`]). A part over the load limit's whole
    /// ceiling books where the load limit stands low enough
    /// ([`LoadLimits::book`]): it leaves none, whatever the room reads.
    ///
    /// None where the part cannot fit there: it asks more than the room,
    /// and no more than the whole ceiling. A room that sizes its requests
    /// holds such a part nowhere, so its ticket needs no look. A part
    /// within a rounding of either bound is left to the look, and leaves
    /// none where it fits.
    #[inline(always)]
    pub(crate) fn left_by(&self, part: Part, pools: u8) -> Option<f64> {
        let asked = if pools & self.pool == 0 {
            0.0
        } else {
            let Part { tokens, uncached } = Left(part).whole();
            let whole = self.request + f64::from(tokens) * self.token;
            whole + f64::from(uncached) * self.uncached
        };
        let left = self.room - asked;
        if left >= 0.0 && asked <= self.whole {
            return Some(left);
        }
        let rounding = Self::ROUNDING * (self.whole + asked);
        (-left <= rounding || asked > self.whole - rounding).then_some(0.0)
    }
}

/// A part as the load limits take a turn for it ([`LoadLimits::book`]):
/// its numbers, and the level of its band. The level is the part's type,
/// which its caller states in its source ([`Under`]): a part as it stands
/// is of a band that no reserve lies over. So the turn of a request under
/// an admission that reserves nothing holds no instruction of a level.
pub(crate) trait Booked: Copy {
    /// The part's numbers.
    fn whole(self) -> Part;

    /// How many entries reserve room over the part's band
    /// ([`BandEntries::level_of`]). None for a part that states no level
    /// ([`Under`]): a worker has room for it under each load limit's whole
    /// mark.
    #[inline(always)]
    fn level(self) -> usize {
        0
    }
}

impl Booked for Part {
    #[inline(always)]
    fn whole(self) -> Part {
        self
    }
}

/// A part of load limits that read the tokens left to prefill
/// ([`LoadLimits::sized`]): its own number of those tokens goes on its
/// worker with it, and comes off with it.
///
/// A part that states none of those tokens beside its prompt's was sized
/// by load limits of another term: a ticket's, kept across a pushed document.
/// It counts at its whole prompt here, as a request with no estimate
/// does. No part that such load limits sized states so, since the floor of
/// their count is above zero ([`LoadLimits::left`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Left(pub(crate) Part);

impl Booked for Left {
    #[inline(always)]
    fn whole(self) -> Part {
        let Part { tokens, uncached } = self.0;
        let uncached = if uncached == 0 { tokens } else { uncached };
        Part { tokens, uncached }
    }
}

/// A part of a band that `level` entries lie over, under an
/// admission whose entries reserve room (`reserved_share`): a worker has
/// room for it under the band's own mark on each load limit
/// ([`BandEntries::ceiling_of`]). The level is the part's type: the turn
/// of a part under an admission that reserves nothing holds no instruction
/// of a level.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Under<B> {
    /// The part, as its load limits count it.
    pub(crate) part: B,
    /// The level of its band ([`BandEntries::level_of`]).
    pub(crate) level: usize,
}

impl<B: Booked> Booked for Under<B> {
    #[inline(always)]
    fn whole(self) -> Part {
        self.part.whole()
    }

    #[inline(always)]
    fn level(self) -> usize {
        self.level
    }
}

/// How many locks the bookings stand under: a request takes the one of
/// its key.
const SHARDS: usize = 16;

/// One request whose part stands on the workers that its placing call
/// picked: the member it stands on in each pool, the pools where it still
/// stands, whether its decodes' part stands on to the decode's send
/// ([`Admitted::books_to_send`]), and whether a decode call issued the
/// side ([`Admitted::asked_by_call`]).
#[derive(Debug)]
struct Booking {
    /// The member that the part stands on in the first pool and in the
    /// decodes' ([`Since`]): `None` where no load limit counts the picked
    /// worker there, and where the part was never put on that pool.
    on: [Option<Arc<Since>>; 2],
    part: Part,
    /// The tokens of the part left to prefill, as the first pool's member
    /// counts them: zero under load limits that read none.
    left: i64,
    pools: u8,
    /// The pools in which the picked worker has another member beside the
    /// one in `on`: other load limits count that worker too, and take the
    /// request's send where it is counted ([`Admitted::sent_booked`]).
    beside: u8,
    to_send: bool,
    /// A decode call issued the pair's decode, and no other word of the
    /// pair came since but a release of that side alone. The record then
    /// stands with no pool left too: a call that takes no decode puts
    /// the part on its worker again from it ([`Admitted::books_again`]).
    asked: bool,
}

impl Booking {
    /// The tokens left to prefill that the member of `pool` counts of the
    /// part: the first pool's load limits alone name that term.
    const fn left_in(&self, pool: usize) -> i64 {
        if pool == 0 {
            self.left
        } else {
            0
        }
    }

    /// Puts the part on the member that a pick of `named` stands on in
    /// the pool at `pool`, as `senders` names that worker's members, and
    /// keeps the member: the worker is judged by the part
    /// ([`Since::picked`]). Nothing where no load limit counts the worker
    /// there. A worker that other load limits count too is marked so
    /// ([`Self::beside`]).
    #[inline(always)]
    fn put(
        &mut self,
        senders: &Senders,
        load_limits: &Arc<LoadLimits>,
        pool: usize,
        named: (WorkerId, u16),
    ) {
        let Some((member, beside)) = member_among(senders, load_limits, pool, named) else {
            return;
        };
        member.picked(self.part, self.left_in(pool));
        self.beside |= u8::from(beside) << pool;
        if let Some(on) = self.on.get_mut(pool) {
            *on = Some(Arc::clone(member));
        }
    }

    /// The part stands on its workers in `pools` from here, with no test:
    /// each is judged by it ([`Since::picked`]).
    fn stands(&mut self, pools: u8) {
        self.pools |= pools;
        for (pool, member) in self.on.iter().enumerate() {
            if pools & (1 << pool) != 0 {
                if let Some(member) = member {
                    member.picked(self.part, self.left_in(pool));
                }
            }
        }
    }

    /// The part comes off the workers it stands on in those of `pools`
    /// where it still stands, with no send: each is judged again
    /// ([`Since::unpicked`]).
    fn ends(&mut self, pools: u8) {
        let ending = self.pools & pools;
        self.pools &= !pools;
        for (pool, member) in self.on.iter().enumerate() {
            if ending & (1 << pool) != 0 {
                if let Some(member) = member {
                    member.unpicked(self.part, self.left_in(pool));
                }
            }
        }
    }

    /// The send of the side whose pool is `pool` was counted on the rank
    /// that `went` names, as its dispatch states it: `part`, on a worker
    /// that holds `held` of the prompt. Where the booked part stands on
    /// that worker it moves among the worker's sends as the dispatch
    /// states it ([`Since::went`]), and the answer is yes. A part that
    /// stands on another worker comes off it, and one that stands on none
    /// ends: the send is counted on its own worker by the caller.
    fn sent(&mut self, pool: u8, went: (WorkerId, u16), (part, held): (Part, Option<u32>)) -> bool {
        if self.pools & pool == 0 {
            return false;
        }
        self.pools &= !pool;
        let at = usize::from(pool == DECODES);
        let Some(member) = self.on.get(at).and_then(Option::as_ref) else {
            return false;
        };
        let left = self.left_in(at);
        if member.names(went) {
            member.went((self.part, left), (part, member.left_of(part, held)));
            true
        } else {
            member.unpicked(self.part, left);
            false
        }
    }
}

/// The key a booking is kept under: its request's seed, or the number of
/// its request's lease. The value says which of the two it is. A host
/// states a request's seed and a store mints a lease's number, so one
/// number may be both: a booking kept under the one is never found under
/// the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Key {
    /// A request's seed: a single request's, and under a controller each
    /// request's until its lease is filed.
    Seed(u64),
    /// The number of a request's lease: a pair's, and under a controller
    /// each request's from its filing on.
    Lease(u64),
}

/// The pool of a plan's one list, and of a pair's prefills, as a booking
/// on an admission's load limits names its pools: the pool a single's word or a
/// prefill's ends a booking on.
pub(crate) const FIRST_POOL: u8 = 1;
/// The pool of a pair's decodes: the pool a decode's word ends a booking
/// on.
pub(crate) const DECODE_POOL: u8 = 2;

/// The pool a booking ends on at the dispatch of `side`: none at an
/// encode side's, which books none.
pub(crate) const fn pool_of(side: Side) -> u8 {
    match side {
        Side::Single | Side::Prefill => FIRST_POOL,
        Side::Decode => DECODE_POOL,
        Side::Encode => 0,
    }
}

/// The key a request's booking is kept under, by the `decision` and the
/// `lease` its host lends of it, where the pick bears the word that the
/// request's part stands booked on an admission's load limits. A single
/// request's is its seed: its booking is kept ahead of its lease. A
/// pair's is its lease, which every word of the pair is told under, a
/// decode decided again too, and whose number both sides' leases bear.
///
/// It takes the two by themselves and not the held decision whole: a
/// caller on a cold road that hands that value on by its address has it
/// built in memory on its road in line too.
pub(crate) fn booked(decision: &Decision, lease: &Lease) -> Option<Key> {
    let pick = decision.pick()?;
    pick.targets.booked().then_some(match lease.side {
        Side::Single => Key::Seed(pick.trace.seed),
        Side::Prefill | Side::Decode | Side::Encode => Key::Lease(lease.id.0),
    })
}

/// The key an admission keeps what the limits charged a request under,
/// whatever its pick bears: the key of its booking ([`booked`]), which no
/// word of the pick says for a charge. `None` for a decision that picked
/// no worker: nothing stands for it.
///
/// A function of its own beside [`booked`], which stands as it did: a
/// lease's word under a document that states no limit of tokens runs no
/// line of this one.
pub(crate) fn key(decision: &Decision, lease: &Lease) -> Option<Key> {
    let pick = decision.pick()?;
    Some(match lease.side {
        Side::Single => Key::Seed(pick.trace.seed),
        Side::Prefill | Side::Decode | Side::Encode => Key::Lease(lease.id.0),
    })
}

/// What stands under one lock of an engine, by the key of each one's
/// request: the parts that stand booked, and what the limits charged the
/// requests that are out under a limit of tokens. Maps of their own, so a
/// booking holds no byte of a charge: a document that states no limit of
/// tokens keeps its bookings as it did.
#[derive(Debug, Default)]
struct Standing {
    booked: FxHashMap<Key, Booking>,
    charged: FxHashMap<Key, Charged>,
    /// The words of the pairs whose decode still stands chosen: nothing
    /// was issued for that side yet ([`Admitted::stands_chosen`]). The
    /// prefill's last word takes a word here, and leaves the word of a
    /// pair whose decode went ([`Admitted::never_went`]).
    chosen: FxHashMap<Key, Charged>,
    /// The words of the pairs whose decode a decode call issued, until
    /// the pair's next word ([`Admitted::asked`]). The call may take no
    /// decode: its release of the side then puts the word back with the
    /// chosen ones ([`Admitted::decode_given_up`]). Every other word of
    /// the pair ends that wait.
    asked: FxHashMap<Key, Charged>,
    /// What a controller keeps of the leases whose requests an arrival may
    /// put out, by each lease's number ([`Admitted::keep_out`]). A map of
    /// its own, as the others are: a document whose admissions state no
    /// such right keeps none.
    #[cfg(feature = "controller")]
    outs: FxHashMap<u64, OfLease>,
}

impl Standing {
    /// Keeps under `key` the booking that `made` makes
    /// ([`Admitted::record`]): the answer is whether it is kept. A key
    /// that keeps one already makes none.
    #[inline(always)]
    fn record(&mut self, key: Key, made: impl FnOnce() -> Booking) -> bool {
        match self.booked.entry(key) {
            Entry::Occupied(_) => false,
            Entry::Vacant(free) => {
                free.insert(made());
                true
            }
        }
    }

    /// The booking kept under `key`, as the entry that can take it out:
    /// one find serves the word that reads the record and ends it
    /// ([`Admitted::unbook`], [`Admitted::left`]). `None` where the key
    /// keeps none.
    ///
    /// A map that keeps no booking is asked for no entry. The entry of a
    /// key that the map does not hold reserves room for it, and a map
    /// that never kept a booking has none: the test keeps a word that
    /// ends nothing from that allocation. Under a map that keeps
    /// bookings such an entry may grow the map as the next booking would
    /// have: a word that finds no record there is a release behind its
    /// dispatch, a second end of one pool, or a word of a lease that
    /// keeps none ([`Admitted::unbook`]).
    #[inline(always)]
    fn record_of(&mut self, key: Key) -> Option<OccupiedEntry<'_, Key, Booking>> {
        if self.booked.is_empty() {
            return None;
        }
        match self.booked.entry(key) {
            Entry::Occupied(record) => Some(record),
            Entry::Vacant(_) => None,
        }
    }
}

/// What stands under one engine until the words of each request's lease
/// end it, by the key of each one's request.
#[derive(Debug, Default)]
pub(super) struct Bookings([Mutex<Standing>; SHARDS]);

impl Bookings {
    fn of(&self, key: Key) -> &Mutex<Standing> {
        // A seed's low bits are drawn, and a lease's number counts up.
        let (Key::Seed(number) | Key::Lease(number)) = key;
        let at = usize::try_from(number % SHARDS as u64).unwrap_or(0);
        &self.0[at % SHARDS]
    }
}

impl Admitted {
    /// Whether an admission of the document keeps a booking
    /// ([`Hold::keeps`]): such a document takes the release of a lease,
    /// which ends a booking. One word, said where an admission is turned
    /// on: a lease's word reads it ahead of each end of a booking.
    #[inline(always)]
    pub(crate) const fn holds(&self) -> bool {
        self.keeps
    }

    /// Whether an admission of the document holds requests
    /// ([`Hold::enforce`]).
    #[cfg(feature = "follower")]
    pub(crate) fn enforces(&self) -> bool {
        self.admissions.iter().any(|of| of.hold.enforce)
    }

    /// Whether an admission of the document may put a placed request out:
    /// a queue of its scheduler states the right
    /// ([`BandEntries::puts_out`]).
    pub(crate) fn puts_out(&self) -> bool {
        self.admissions.iter().any(|of| of.hold.entries.puts_out())
    }

    /// Keeps `kept` under the number of the lease `lease`: what a
    /// controller keeps of a request that an arrival may put out
    /// ([`OfLease`]), until a word of that lease takes it
    /// ([`Self::take_out`]).
    #[cfg(feature = "controller")]
    pub(crate) fn keep_out(&self, lease: u64, kept: OfLease) {
        let mut standing = self.bookings.of(Key::Lease(lease)).lock();
        standing.outs.insert(lease, kept);
    }

    /// Takes what [`Self::keep_out`] kept under the number of the lease
    /// `lease`. `None` where nothing stands under it: the lease's request
    /// was offered to no list, or the lease is an earlier document's. A
    /// map that keeps none is asked for no entry.
    #[cfg(feature = "controller")]
    pub(crate) fn take_out(&self, lease: u64) -> Option<OfLease> {
        let mut standing = self.bookings.of(Key::Lease(lease)).lock();
        if standing.outs.is_empty() {
            return None;
        }
        standing.outs.remove(&lease)
    }

    /// The bands that the document's admissions which keep a booking hold
    /// ([`Hold::keeps`]), as one range over each one's, both ends
    /// inclusive: `None` where no admission keeps one. A request of a band
    /// outside the range books on none of them.
    pub(crate) fn held_bands(&self) -> Option<(i32, i32)> {
        let holding = self.admissions.iter().filter(|of| of.hold.keeps());
        let bands = holding.map(|of| of.bands);
        bands.reduce(|(least, most), (low, high)| (least.min(low), most.max(high)))
    }

    /// A request's placing call picked its workers: its `part` goes on
    /// the workers that `picked` names in `pools` of `load_limits`, and
    /// stands there under `key`, so that the words of its request's lease
    /// end it ([`Self::unbook`], [`Self::sent_booked`]). The answer is
    /// whether it is kept: no, where a booking stands under the key
    /// already, as under a host that states one seed for two requests.
    /// Nothing is put on a worker then.
    pub(crate) fn record(
        &self,
        key: Key,
        load_limits: &Arc<LoadLimits>,
        part: Part,
        pools: u8,
        picked: &Target,
    ) -> bool {
        let mut standing = self.bookings.of(key).lock();
        standing.record(key, || self.put_on(load_limits, part, pools, picked))
    }

    /// Puts `part` on the workers that `picked` names in `pools` of
    /// `load_limits`: the first pool's on the pick's own worker, and the
    /// decodes' on its pair's decode. A worker that no load limit counts
    /// there bears nothing. Load limits that read the tokens left to
    /// prefill take the part's own number of them on the first pool, and
    /// its whole prompt where it states none ([`Left`]).
    #[inline(always)]
    fn put_on(
        &self,
        load_limits: &Arc<LoadLimits>,
        part: Part,
        pools: u8,
        picked: &Target,
    ) -> Booking {
        let left = if load_limits.sized() {
            i64::from(Left(part).whole().uncached)
        } else {
            0
        };
        let mut booking = Booking {
            on: [None, None],
            part,
            left,
            pools,
            beside: 0,
            to_send: false,
            asked: false,
        };
        // One read of the table of senders serves both pools.
        let senders = self.senders.load();
        if pools & FIRST_POOL != 0 {
            booking.put(&senders, load_limits, 0, (picked.id, picked.dp_rank));
        }
        if let Some(pair) = picked.pair.filter(|_| pools & DECODE_POOL != 0) {
            let decode = (pair.decode_id, pair.decode_dp_rank);
            booking.put(&senders, load_limits, 1, decode);
        }
        booking
    }

    /// The members that a part placed on `picked` stands on in `pools` of
    /// `load_limits`: the first pool's is the pick's own worker, and the
    /// decodes' its pair's decode. `None` for a worker that no load limit
    /// counts there, and for a pool outside `pools`. The entry of a
    /// request that an arrival may put out keeps them
    /// ([`Self::list_placed`]). A booking finds its own
    /// ([`Self::put_on`]).
    pub(super) fn members_of(
        &self,
        load_limits: &Arc<LoadLimits>,
        pools: u8,
        picked: &Target,
    ) -> [Option<Arc<Since>>; 2] {
        let member = |pool, named| self.member_of(load_limits, pool, named);
        let first = if pools & FIRST_POOL == 0 {
            None
        } else {
            member(0, (picked.id, picked.dp_rank))
        };
        let decode = picked.pair.filter(|_| pools & DECODE_POOL != 0);
        let second = decode.and_then(|pair| member(1, (pair.decode_id, pair.decode_dp_rank)));
        [first.map(|of| of.0), second.map(|of| of.0)]
    }

    /// The send of the side whose pool is `pool` was counted on the rank
    /// that `went` names, for the request booked under `key`: whether its
    /// part stood on that worker, and so stands among the worker's sends
    /// from here ([`Since::went`]). Where it did not, the caller counts
    /// the send on its worker. Where it did, and other load limits count
    /// that worker too, each of their members takes the send as `sent`
    /// states it, as it takes a send that no pick put on its worker
    /// ([`Self::sent_beside`]): the booked part stood on one member alone.
    /// That member takes the send as `sent` states it too: its whole
    /// prompt, and what its worker holds of that. The record's pool ends
    /// either way, as at [`Self::unbook`].
    pub(crate) fn sent_booked(
        &self,
        key: Key,
        pool: u8,
        went: (WorkerId, u16),
        sent: (Part, Option<u32>),
    ) -> bool {
        let mut kept = self.bookings.of(key).lock();
        let Some(mut record) = kept.record_of(key) else {
            return false;
        };
        let booking = record.get_mut();
        let moved = booking.sent(pool, went, sent);
        if moved && booking.beside & pool != 0 {
            let on = booking.on.get(usize::from(pool == DECODES));
            if let Some(booked) = on.and_then(Option::as_ref) {
                self.sent_beside(went, sent.0, sent.1, booked);
            }
        }
        booking.asked = false;
        if booking.pools == 0 {
            record.remove();
        }
        moved
    }

    /// The decodes' part of the booking under `key` books on to its
    /// decode's send: the side was issued, with its prefill or by a
    /// decode call, and no count of sends took it there, since its
    /// sessions rule keeps it from the profile. The admissions' own count
    /// takes it at its send, which ends the part ([`Self::unbook`]), as
    /// its release does. Its prefill's end leaves it ([`Self::left`]).
    pub(crate) fn books_to_send(&self, key: Key) {
        if let Some(booking) = self.bookings.of(key).lock().booked.get_mut(&key) {
            booking.to_send = true;
        }
    }

    /// Ends the booking under `key` on those of `pools` it still books:
    /// its part leaves their load limits. A pool ends once, whatever word says
    /// it again, and a key that keeps no booking ends nothing: a lease of
    /// an earlier document's engine, or a request that booked none. What
    /// the limits charged the request stands until its own end.
    pub(crate) fn unbook(&self, key: Key, pools: u8) {
        self.end(key, pools, false);
    }

    /// [`Self::unbook`], by a word that is the release of the decode alone
    /// where `released`. Behind a decode call such a release may be the
    /// call's own, of a side it issued and could send to nobody: the
    /// record of a pair that a call asked stays then, off the load limits, for
    /// the part to stand again ([`Self::books_again`]). Every other word
    /// ends that wait, and a record with no pool left goes with it. The
    /// prefill's last word always comes, so no record outlives its pair.
    ///
    /// The record is found once ([`Standing::record_of`]): the entry that
    /// reads it takes it out. Read by one find and removed by a second,
    /// the end of a booking hashed its key and probed the map twice.
    fn end(&self, key: Key, pools: u8, released: bool) {
        let mut kept = self.bookings.of(key).lock();
        let Some(mut record) = kept.record_of(key) else {
            return;
        };
        let booking = record.get_mut();
        booking.ends(pools);
        booking.asked &= released;
        if booking.pools == 0 && !booking.asked {
            record.remove();
        }
    }

    /// Moves the booking kept under the seed `seed` to the number `lease`
    /// of its request's lease. A controller keeps a request's booking
    /// under its seed at the decision ([`Self::record`]). From the filing
    /// on it keeps it under the lease's number: the words the file tells
    /// of that lease end it there ([`Self::unbook`]). Nothing moves where
    /// no booking stands under the seed.
    ///
    /// Another request's seed that reads as the lease's number is another
    /// key ([`Key`]). Its booking stands where it stood, and the words of
    /// that lease never reach it. A lease whose own number keeps a booking
    /// already takes no second: the moved one ends at once.
    #[cfg(feature = "controller")]
    pub(crate) fn rekey(&self, seed: u64, lease: u64) {
        let (from, to) = (Key::Seed(seed), Key::Lease(lease));
        let Some(mut booking) = self.bookings.of(from).lock().booked.remove(&from) else {
            return;
        };
        match self.bookings.of(to).lock().booked.entry(to) {
            Entry::Occupied(_) => booking.ends(FIRST | DECODES),
            Entry::Vacant(free) => {
                free.insert(booking);
            }
        }
    }

    /// A decode call issued the decode of the pair booked under `key`. A
    /// count of sends took the side at that issue where its stages hear
    /// of it: its part leaves the decodes' load limits. A side `kept` from the
    /// profile books on to its send ([`Self::books_to_send`]). Either way
    /// the record stays until the pair's next word: the call may take no
    /// decode, and the part then stands again ([`Self::books_again`]).
    /// One lock, the one this word took before it kept the record.
    pub(crate) fn asked_by_call(&self, key: Key, kept: bool) {
        let mut records = self.bookings.of(key).lock();
        let Some(booking) = records.booked.get_mut(&key) else {
            return;
        };
        if kept {
            booking.to_send = true;
        } else {
            booking.ends(DECODES);
        }
        booking.asked = true;
    }

    /// Behind a decode call that took no decode: the pair stands as it
    /// stood before the call, its decode chosen again, and its part
    /// stands on the decodes' load limits again. It is booked with no test of
    /// room: the request passed once, and no load limit holds it a second time.
    /// A decode that stands chosen leaves with its prefill, so the mark of
    /// a side that goes at its own instant is cleared. A pair that no call
    /// asked, or that keeps no record under this engine, books nothing.
    pub(crate) fn books_again(&self, key: Key) {
        let mut kept = self.bookings.of(key).lock();
        let Some(booking) = kept.booked.get_mut(&key) else {
            return;
        };
        if !booking.asked {
            return;
        }
        booking.asked = false;
        booking.to_send = false;
        if booking.pools & DECODES == 0 {
            booking.stands(DECODES);
        }
    }

    /// Ends, on the pools `pools`, the booking of the request `held`
    /// lends, where its pick bears the word of one
    /// ([`booked`]): a side of the request was given up, or
    /// left with its prefill. Out of line and cold: a release reads the
    /// held decision here alone.
    #[cold]
    #[inline(never)]
    pub(crate) fn ended(&self, held: &HeldDecision<'_>, pools: u8) {
        if let Some(key) = booked(held.decision, held.lease) {
            // A release that ends the prefill is the pair's last word.
            self.end(key, pools, pools & FIRST == 0);
        }
    }

    /// Ends the decodes' part of the booking of the request `held` lends
    /// at its prefill's end, or at the release of a prefill that never
    /// went: a decode that never went leaves with its prefill. A part
    /// that books on to its decode's send stays
    /// ([`Self::books_to_send`]): that decode goes at its own later
    /// instant, and the load limits read it until then. Out of line and cold,
    /// as [`Self::ended`] is.
    #[cold]
    #[inline(never)]
    pub(crate) fn left(&self, held: &HeldDecision<'_>) {
        let Some(key) = booked(held.decision, held.lease) else {
            return;
        };
        // The record's one lock holds the read of a part that stays and
        // the end of one that leaves. The prefill's end is no release of
        // the decode: a call's wait ends here.
        let mut kept = self.bookings.of(key).lock();
        let Some(mut record) = kept.record_of(key) else {
            return;
        };
        let booking = record.get_mut();
        booking.asked = false;
        if booking.to_send && booking.pools & DECODES != 0 {
            return;
        }
        booking.ends(DECODES);
        if booking.pools == 0 {
            record.remove();
        }
    }

    /// Keeps what the limits charged a request, `charged`, under `key`: a
    /// single request's seed, a pair's lease. The end of the request's
    /// lease takes the word and trues the limits up ([`Self::settled`]),
    /// and a word that gives the request up takes it untrued
    /// ([`Self::given_up`]). A word of no limit is kept nowhere. A
    /// key that keeps a word already keeps its own, as under a host that
    /// states one seed for two requests: the charge that is not kept is
    /// never trued up.
    ///
    /// A controller keeps a single request's word under no seed: the
    /// seed is its gateway's to state, and two requests of one seed may
    /// stand between their decisions and their filings at once. The
    /// word waits with the thread that decided the request, and that
    /// thread's filing keeps it here under the number of the lease that
    /// it files. That lease's words find it there
    /// ([`Self::settled_under`], [`Self::given_up_under`]).
    pub(crate) fn charged(&self, key: Key, charged: Charged) {
        if charged.any() {
            let mut kept = self.bookings.of(key).lock();
            kept.charged.entry(key).or_insert(charged);
        }
    }

    /// [`Self::record`] for a request that the limits charged too: its
    /// booking and the word of its charge are kept under the key's one
    /// lock ([`Self::charged`]). The answer is whether the booking is
    /// kept, as [`Self::record`] says it.
    pub(crate) fn record_charged(
        &self,
        key: Key,
        (load_limits, part, pools, picked): (&Arc<LoadLimits>, Part, u8, &Target),
        charged: Charged,
    ) -> bool {
        let mut kept = self.bookings.of(key).lock();
        if charged.any() {
            kept.charged.entry(key).or_insert(charged);
        }
        kept.record(key, || self.put_on(load_limits, part, pools, picked))
    }

    /// The word kept under `key` is a pair's whose decode stands chosen:
    /// its request sends the decode later, and nothing was issued for
    /// that side at the pair's first decision. The word stands apart from
    /// here until the side goes ([`Self::went`], [`Self::asked`]), and the
    /// prefill's last word takes it where the side never did
    /// ([`Self::never_went`]).
    pub(crate) fn stands_chosen(&self, key: Key) {
        let mut kept = self.bookings.of(key).lock();
        if let Some(word) = kept.charged.remove(&key) {
            kept.chosen.entry(key).or_insert(word);
        }
    }

    /// The chosen decode of the pair under `key` went with no decode
    /// call: its dispatch says so. Its word stands with those of the
    /// requests that are out from here: the decode's own end takes it
    /// ([`Self::settled`]), and the prefill's last word leaves it.
    pub(crate) fn went(&self, key: Key) {
        let mut kept = self.bookings.of(key).lock();
        if let Some(word) = kept.chosen.remove(&key) {
            kept.charged.entry(key).or_insert(word);
        }
    }

    /// A decode call issued the chosen decode of the pair under `key`.
    /// The call may take no decode: it then gives the side up by name,
    /// and the pair stands as before the call, its decode chosen again
    /// ([`Self::decode_given_up`]). So the word waits apart for the pair's
    /// next word. The decode's own end takes it there
    /// ([`Self::settled`]), and the prefill's last word puts it with those
    /// of the requests that are out ([`Self::never_went`]).
    pub(crate) fn asked(&self, key: Key) {
        let mut kept = self.bookings.of(key).lock();
        if let Some(word) = kept.chosen.remove(&key) {
            kept.asked.entry(key).or_insert(word);
        }
    }

    /// The prefill of the pair that `held` lends said its last word, its
    /// end or its release. A decode that never went leaves with it: one
    /// that still stood chosen, and one its host gave up by name, of which
    /// no word was said. The word of such a pair's charge ends here,
    /// untrued. A decode that went keeps the word for its own end: one
    /// that a decode call issued is out from here, whatever the call's
    /// host does with it.
    #[cold]
    #[inline(never)]
    pub(crate) fn never_went(&self, held: &HeldDecision<'_>) {
        if let Some(key) = key(held.decision, held.lease) {
            self.never_went_under(key);
        }
    }

    /// [`Self::never_went`] by the key that the word stands under: the
    /// pair's prefill said its last word, and the word of a pair whose
    /// decode never went ends here, untrued. A controller's file tells a
    /// lease's words under no seed, so it names the key itself: the
    /// number of the pair's lease.
    pub(crate) fn never_went_under(&self, key: Key) {
        let mut kept = self.bookings.of(key).lock();
        kept.chosen.remove(&key);
        if let Some(word) = kept.asked.remove(&key) {
            kept.charged.entry(key).or_insert(word);
        }
    }

    /// The decode of the pair that `held` lends was given up alone, by
    /// name, ahead of its send. Where a decode call issued the side and no
    /// other word of the pair came since, the release may be that call's
    /// own, of a side it could send to nobody: the decode stands chosen
    /// again, and the word with it ([`Self::stands_chosen`]). The pair's
    /// prefill has its last word still to say there, since a decode call
    /// asks behind a prefill that is held. Any other decode that is given
    /// up ends the word of its pair's charge, untrued.
    #[cold]
    #[inline(never)]
    pub(crate) fn decode_given_up(&self, held: &HeldDecision<'_>) {
        if let Some(key) = key(held.decision, held.lease) {
            self.decode_given_up_under(key);
        }
    }

    /// [`Self::decode_given_up`] by the key that the word stands under:
    /// the pair's decode was given up alone, ahead of its send. A word
    /// that waits behind a decode call stands chosen again, and any other
    /// ends untrued. A controller names the key itself, the number of the
    /// pair's lease: at the release its file tells of the decode's side,
    /// and where a decider takes its own decode call's issue back.
    pub(crate) fn decode_given_up_under(&self, key: Key) {
        let mut kept = self.bookings.of(key).lock();
        match kept.asked.remove(&key) {
            Some(word) => {
                kept.chosen.entry(key).or_insert(word);
            }
            None => {
                kept.charged.remove(&key);
            }
        }
    }

    /// The side that states the tokens of the request `held` lends was
    /// given up with no outcome: a single's one side, or a pair's two
    /// sides in one word. The word of the request's charge ends here,
    /// untrued, wherever it stands: a request that is given up keeps its
    /// charge. A part of it that was charged as cached by an estimate
    /// moves to the uncached budget, at the instant `now` reads
    /// ([`Self::untrued`]).
    #[cold]
    #[inline(never)]
    pub(crate) fn given_up(&self, held: &HeldDecision<'_>, now: impl FnOnce() -> u64) {
        if let Some(key) = key(held.decision, held.lease) {
            if let Some(charged) = self.given_up_under(key) {
                self.untrued(charged, now);
            }
        }
    }

    /// [`Self::given_up`] by the key that the word stands under: the word
    /// of a request's charge ends untrued, wherever it stands. A
    /// controller's file tells a lease's words under no seed, so it names
    /// the key itself: the number of the lease that it filed. The answer
    /// is the word that stood with the requests that are out: a single's,
    /// which alone may hold an estimate, and never does at a controller.
    pub(crate) fn given_up_under(&self, key: Key) -> Option<Charged> {
        let mut kept = self.bookings.of(key).lock();
        kept.chosen.remove(&key);
        kept.asked.remove(&key);
        kept.charged.remove(&key)
    }

    /// The limits' part of a word that ends untrued, `charged`: an end
    /// that failed, and a request that is given up. The part that its
    /// decision charged as cached by an estimate moves to the uncached
    /// budget ([`limits::untrued`]): no count confirmed it, and a retry or
    /// a later ask of the request is handed no word of it. Out of line: a
    /// good end runs none of it.
    #[cold]
    #[inline(never)]
    fn untrued(&self, charged: Charged, now: impl FnOnce() -> u64) {
        let (limits, _) = self.trued_at(charged.admission());
        limits::untrued(limits, charged, now);
    }

    /// The limits' part of a lease's end: a side of the request `held`
    /// lends ended with `outcome`, at `now` on the engine's clock in
    /// microseconds, read only for a charge the end moves
    /// ([`limits::true_up`]). Where that side states the request's tokens,
    /// the charge kept under the request's key is taken, once: a good end
    /// trues its limits up by the outcome's counts, and a failed one drops
    /// the word untrued, its estimate's part moving to the uncached budget
    /// ([`Self::untrued`]). A key that keeps no charge settles nothing. A
    /// decode call's word is taken where it waits ([`Self::asked`]). The
    /// key's lock is held for the take alone. Out of line: a document that
    /// states no limit of tokens runs none of it.
    #[inline(never)]
    pub(crate) fn settled(
        &self,
        held: &HeldDecision<'_>,
        outcome: &Outcome,
        now: impl FnOnce() -> u64,
    ) {
        if held.lease.side != Side::Single && outcome.side != Side::Decode {
            return;
        }
        let Some(key) = key(held.decision, held.lease) else {
            return;
        };
        self.settled_under(key, outcome, now);
    }

    /// [`Self::settled`] by the key that the word stands under, for the
    /// end of the side that states the request's tokens: the charge kept
    /// under `key` is taken, once, and a good end trues its limits up by
    /// the counts that `outcome` states. An end that failed keeps its
    /// charge, less an estimate's part that moves to the uncached budget
    /// ([`Self::untrued`]), and a key that keeps no word settles nothing.
    ///
    /// A controller's file tells a lease's words under no seed, so it
    /// names the key itself: the number of the lease that it filed
    /// ([`Self::charged`]). Its caller hands the end of a single's lease or
    /// of a pair's decode.
    #[inline]
    pub(crate) fn settled_under(&self, key: Key, outcome: &Outcome, now: impl FnOnce() -> u64) {
        let taken = {
            let mut kept = self.bookings.of(key).lock();
            let out = kept.charged.remove(&key);
            out.or_else(|| kept.asked.remove(&key))
        };
        match taken {
            Some(charged) if outcome.class == TransportClass::Ok => {
                let (limits, by_kind) = self.trued_at(charged.admission());
                let counts = limits::EndCounts {
                    tokens_in: outcome.tokens_in,
                    tokens_out: outcome.tokens_out,
                    tokens_cached: outcome.tokens_cached,
                };
                limits::true_up(limits, by_kind, charged, counts, now);
            }
            Some(charged) => self.untrued(charged, now),
            None => {}
        }
    }

    /// The load limits of the admission named `name` for `model`, where the
    /// bindings that take the model's requests at `phase` name that
    /// admission and it holds requests: made where the model was not
    /// asked yet, so a ticket that waits under an earlier document keeps
    /// its place under this one.
    pub(crate) fn room(
        &self,
        engine: &Engine,
        name: &str,
        model: &str,
        phase: Phase,
    ) -> Option<Arc<LoadLimits>> {
        let (admission, ..) = engine.admission_for(model, phase)?;
        let of = self.admissions.get(admission)?;
        if *of.name != *name || !of.hold.enforce {
            return None;
        }
        self.load_limits(admission, model)
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/framework/admission/booked/tests.rs"]
pub(crate) mod tests;
