//! The parts an admission books on its load limits.
//!
//! **Which admission keeps a booking** ([`Hold::keeps`]): one under
//! `enforce`, and one under `count-only` whose document states a `share`
//! under 1, or whose part follows the count of hosts (`share: auto` in a
//! host that states its count), so that its count reads what `enforce`
//! would hold. Under
//! `count-only` at the whole share a part is judged by the booking's own
//! rule with nothing booked ([`LoadLimits::fits`]): requests that arrive
//! together are each judged against the same room.
//!
//! A request of a held band that passes books its part on every load limit
//! of its pools at once ([`LoadLimits::book`]): one request and its
//! prompt's tokens, as a count of sends takes them. The part stays in each
//! load limit's use until its send is counted there, or until its request
//! is given up ([`Admitted::unbook`]). So the room a load report opens is
//! handed out once, and a load limit reads every request that is on its way
//! to its workers.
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
        atomic::{
            AtomicI64,
            Ordering::{Acquire, Relaxed, Release},
        },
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
    percent_of, Admitted, Engine, LoadLimitRule, LoadLimits, Part, Sums, POOLS, UNLISTED, WAITS,
};
use crate::{
    document::spec::{AdmissionQueue, QueueOrder},
    engine::{decision::Decision, decision_engine::HeldDecision, view::Phase},
    stages::cost_terms::Coefficients,
    tracking::lease::{Lease, Outcome, Side, TransportClass},
};

/// The encoders' pool among the pools of a request's road
/// ([`LoadLimits::ENCODERS`]): the road of a request with an item holds it
/// beside its pair's two. No part is booked on it.
pub(crate) const ENCODERS: u8 = 1 << LoadLimits::ENCODERS;

/// What one queue of an admission's scheduler says of the tickets of its
/// bands: an entry. A queue that states the hold's own size and wait, and
/// beside them no more than its own ceiling, gives none.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct BandTerms {
    /// The entry's bands, both inclusive.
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
    /// The order in which the tickets of one of those bands take their
    /// turns (the queue's `order`): `fifo` where the queue states none.
    pub(crate) queue_order: QueueOrder,
    /// The entry's own ceiling: the percent of every load limit's ceiling
    /// under which a request of those bands passes (the queue's
    /// `limit_percent`, a whole number). 100 where the queue states none:
    /// the whole. Entries that are built by themselves give the levels by
    /// it ([`BandEntries::of`]).
    pub(crate) limit_percent: u8,
}

/// An entry that states nothing ([`BandTerms::NOTHING`]).
impl Default for BandTerms {
    fn default() -> Self {
        Self::NOTHING
    }
}

impl BandTerms {
    /// An entry that states nothing: the one band 0, no ticket and no
    /// wait, `fifo`, no age, and every load limit whole.
    pub(crate) const NOTHING: Self = Self {
        bands: (0, 0),
        queue_timeout_ms: 0,
        starvation_threshold_ms: 0,
        queue_size: 0,
        queue_order: QueueOrder::Fifo,
        limit_percent: Self::WHOLE,
    };

    /// The whole of a ceiling, in percent: the spec's own number
    /// ([`AdmissionQueue::WHOLE_LIMIT`]).
    pub(crate) const WHOLE: u8 = AdmissionQueue::WHOLE_LIMIT;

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
/// that no entry names reads the hold's own words. The levels of the
/// queues' own ceilings stand beside the entries: a queue gives its level
/// with an entry or with none ([`Self::lowering`]).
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
    /// The highest band of each queue that states a lower ceiling of its
    /// own (`limit_percent`) than every queue over it, the highest queue
    /// first, and how many they are: a band at or under one of them
    /// stands one level lower.
    level_tops: [i32; Self::MOST],
    lowered: u8,
    /// The percent of a load limit's ceiling that a band of each level may
    /// fill: the whole at the highest level, and at each level under it
    /// the percent that the queue at its top states
    /// ([`Self::ceiling_of`]).
    percents: [u8; Self::LEVELS],
    /// The bands of each queue that states a ceiling of its own under the
    /// whole and gives no entry, and how many they are. Such a queue keeps
    /// a class of its own among the placed requests that may be put out,
    /// as an entry does ([`Self::ranges`]).
    own_ceilings: [(i32, i32); Self::MOST],
    ceiled: u8,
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
    /// Whether a queue states a ceiling of its own under the whole or an
    /// entry states that right ([`Self::banded`]): one byte, so the
    /// request that reads it behind a closed latch reads no second word.
    banded: bool,
    /// Whether an entry says an order other than `fifo` or states that
    /// right ([`Self::files_apart`]): one byte, so the filing of a ticket
    /// reads no second word where neither stands.
    apart: bool,
}

impl Default for BandEntries {
    fn default() -> Self {
        Self::NONE
    }
}

impl BandEntries {
    /// The most entries an admission's queues give: the shape's check holds
    /// a document to as many queues.
    pub(crate) const MOST: usize = 4;

    /// The levels a band may stand at: one for each count of queues at or
    /// over it that state a lower ceiling than every queue over them, from
    /// none to all of them.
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
        entries: [BandTerms::NOTHING; Self::MOST],
        listed: 0,
        ages: false,
        aged: [u8::MAX; Self::MOST],
        level_tops: [0; Self::MOST],
        lowered: 0,
        percents: [BandTerms::WHOLE; Self::LEVELS],
        own_ceilings: [(0, 0); Self::MOST],
        ceiled: 0,
        chosen: 0,
        rights: 0,
        banded: false,
        apart: false,
    };

    /// The entries of `listed`, in their order: the first four stand. Each
    /// entry's own ceiling gives a level, as under a scheduler whose
    /// queues all give an entry ([`Self::lowering`]).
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
        entries.apart = entries.chosen != 0;
        let own = table.map(|entry| (entry.bands, entry.limit_percent));
        entries.lowering(own.into_iter().take(usize::from(entries.listed)))
    }

    /// These entries with the queues' own ceilings: `ceilings` says the
    /// bands and the percent (`limit_percent`) of each queue of the
    /// scheduler, the first four, the queues that give no entry among
    /// them. A queue's own ceiling is a word of its bands: a band reads it
    /// by its level ([`Self::level_of`]), and no entry is kept for it.
    ///
    /// A level starts at each queue that states a lower ceiling than every
    /// queue over it, the highest queue first, and reads that queue's
    /// percent. Ranges do not meet, so the queues stand apart by their
    /// bands, and a band at or under such a queue's highest reads that
    /// ceiling or a lower one. A queue that states no lower ceiling than
    /// the ones over it starts no level: it stands at theirs.
    ///
    /// The bands of a queue that states a ceiling under the whole and
    /// gives no entry are kept too: the list of the placed requests that
    /// may be put out keeps a class for each such queue, as for an entry
    /// ([`Self::ranges`]).
    pub(crate) fn lowering(mut self, ceilings: impl IntoIterator<Item = ((i32, i32), u8)>) -> Self {
        let mut over = [((0, 0), BandTerms::WHOLE); Self::MOST];
        let mut queues = 0;
        for (kept, ceiling) in over.iter_mut().zip(ceilings) {
            *kept = ceiling;
            queues += 1;
        }
        let over = over.get_mut(..queues).unwrap_or_default();
        over.sort_unstable_by_key(|&((least, _), _)| core::cmp::Reverse(least));
        let mut stated = over.iter();
        let mut lowest = BandTerms::WHOLE;
        (self.level_tops, self.lowered) = ([0; Self::MOST], 0);
        let levels = self
            .level_tops
            .iter_mut()
            .zip(self.percents.iter_mut().skip(1));
        for (top, percent) in levels {
            if let Some(&((_, most), own)) = stated.find(|(_, own)| *own < lowest) {
                (*top, lowest) = (most, own);
                self.lowered += 1;
            }
            *percent = lowest;
        }
        let mut own_ceilings = [(0, 0); Self::MOST];
        let mut ceiled = 0;
        let alone = over
            .iter()
            .filter(|&&((least, _), own)| own < BandTerms::WHOLE && self.of_band(least).is_none());
        for (kept, &(bands, _)) in own_ceilings.iter_mut().zip(alone) {
            *kept = bands;
            ceiled += 1;
        }
        (self.own_ceilings, self.ceiled) = (own_ceilings, ceiled);
        self.banded = self.lowered != 0 || self.rights != 0;
        self
    }

    /// Whether a queue states a ceiling of its own under the whole of a
    /// load limit's (`limit_percent`). Where none does, every band stands
    /// at the highest level.
    pub(crate) const fn lowers(&self) -> bool {
        self.lowered != 0
    }

    /// Whether a request of these entries is judged by its band behind a
    /// latch that never stands open: a queue states a ceiling of its own
    /// ([`Self::lowers`]) or an entry may put a request out
    /// ([`Self::puts_out`]). The step reads this one byte for both.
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

    /// The level of `band`: how many of the queues that start a level
    /// ([`Self::lowering`]) stand at or over it. A band of the highest
    /// level, 0, reads a load limit whole.
    pub(crate) fn level_of(&self, band: i32) -> usize {
        if !self.lowers() {
            return 0;
        }
        self.lowered_level(band)
    }

    /// [`Self::level_of`] where a queue states a ceiling of its own, as
    /// the caller read: it asks that word no second time.
    pub(crate) fn lowered_level(&self, band: i32) -> usize {
        let tops = self.level_tops.iter().take(usize::from(self.lowered));
        tops.filter(|&&top| top >= band).count()
    }

    /// The ceiling of a band of `level` on a load limit whose ceiling is
    /// `ceiling`: the percent of the load limit's that the band's queue
    /// states (`limit_percent`). Every reader of a band's ceiling takes it
    /// here: the judge, a ticket's issue and turn, a crossing and its
    /// clearing. The highest level reads the load limit's own ceiling, and
    /// computes nothing.
    ///
    /// A level under it takes its percent of the ceiling by the one
    /// function of a load limit's percents ([`percent_of`]). A percent
    /// that makes a whole number of a ceiling gives exactly that number:
    /// 29 percent of 100 reads 29. A ceiling with a fraction is right to
    /// one step of a double, and each reader's test takes a use within
    /// the slack of a bound for at it ([`super::fits`]): a queue of 60
    /// percent closes at a held 0.186 of a load limit of 0.31.
    #[inline(always)]
    pub(crate) fn ceiling_of(&self, level: usize, ceiling: f64) -> f64 {
        if level == 0 {
            return ceiling;
        }
        self.percents
            .get(level)
            .map_or(ceiling, |&percent| percent_of(ceiling, percent))
    }

    /// How many levels there are: the whole ceiling's, which a starved
    /// ticket reads under every entry, and one more for each entry that
    /// starts a level ([`Self::of`]).
    pub(crate) fn levels(&self) -> usize {
        usize::from(self.lowered) + 1
    }

    /// The highest band of `level`: that of the queue that starts it
    /// ([`Self::lowering`]). The log names the level by it. None for the
    /// highest level, which reads a load limit whole.
    pub(crate) fn top_of(&self, level: usize) -> Option<i32> {
        let tops = self.level_tops.get(..usize::from(self.lowered))?;
        tops.get(level.checked_sub(1)?).copied()
    }

    /// The bit of every level there is ([`crossed_for`]): the one bit
    /// where no queue states a ceiling of its own.
    pub(crate) const fn every_level(&self) -> u32 {
        (2 << self.lowered) - 1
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

    /// The bands of each queue that keeps a class of its own in a list of
    /// placed requests, the lowest queue first, and how many they are:
    /// every entry, and every queue that states a ceiling of its own and
    /// gives no entry ([`Self::lowering`]). No band stands in two queues,
    /// so they stand apart by their lowest band.
    pub(crate) fn ranges(&self) -> ([(i32, i32); Self::MOST], usize) {
        let entries = self.entries.iter().take(usize::from(self.listed));
        let entries = entries.map(|entry| entry.bands);
        let ceiled = self.own_ceilings.iter().take(usize::from(self.ceiled));
        let mut ranges = [(0, 0); Self::MOST];
        let mut stated = 0;
        for (kept, bands) in ranges.iter_mut().zip(entries.chain(ceiled.copied())) {
            *kept = bands;
            stated += 1;
        }
        if let Some(stated) = ranges.get_mut(..stated) {
            stated.sort_unstable_by_key(|&(lowest, _)| lowest);
        }
        (ranges, stated)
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
    /// ([`LoadLimits::own_sides`]).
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
    /// time, and the host's own side is read off the booked parts. At a
    /// count of one its room is the whole share's, and its requests that
    /// arrive together are judged with each other's parts.
    pub(crate) const FOLLOWS: f64 = 0.0;

    /// Whether the hold's part follows the count of hosts
    /// ([`Self::FOLLOWS`]).
    pub(crate) fn follows(&self) -> bool {
        self.share == Self::FOLLOWS
    }

    /// Whether a part that passes stays booked until its send: under
    /// `enforce`, and under `count-only` at a `share` under 1, or at one
    /// that follows the count of hosts ([`Self::FOLLOWS`]). Such an
    /// admission's document hears the words of its leases that end a
    /// booking, and a send of the document reads its pick's word of one.
    /// Under `count-only` at the whole share a part is judged with
    /// nothing booked ([`LoadLimits::fits`]), and the document pays none
    /// of it.
    pub(crate) fn keeps(&self) -> bool {
        self.enforce || self.share < 1.0
    }
}

impl LoadLimits {
    /// The two sides of the share's test, under a `share` below 1: the one
    /// statement of the share's bound. This host's whole side stays under
    /// its share of the ceiling less the reports' side. `others` are the
    /// parts it added beside what its workers hold, `held` is what they
    /// hold by its sign ([`super::by_sign`]), `sent` is this host's own
    /// sends in what they hold ([`super::LoadLimitSums::whole_and_sent`]),
    /// and `ceiling` is the ceiling of the part's band. Each term stands
    /// on the side where it adds, and no side subtracts. The four numbers
    /// are the host's side, the share's bound, what stands beside that
    /// bound with no slack ([`super::fits`]), and what one part
    /// that leaves the host's side adds there: the part judged where it
    /// stands among the others, and a part that a request's end frees.
    ///
    /// The word in force is read once for the test: the hold's own
    /// number, or where the hold follows the count of hosts that count,
    /// as the engine's upkeep stated it last ([`super::Admitted::turn`]):
    /// above 1 from two hosts on, where no share is. Under a count the
    /// host's side is taken that many times against the whole ceiling,
    /// with no division: a ceiling that the count divides whole is met at
    /// that whole number. At one host, and at a share of 1, the test is
    /// the room's.
    ///
    /// A booking holds the host's parts beside the one judged to it
    /// ([`LoadLimits::book`]). The look for a request to put out lacks by
    /// it too.
    #[inline(always)]
    pub(super) fn own_sides(
        &self,
        others: f64,
        (above, below): (f64, f64),
        sent: f64,
        ceiling: f64,
    ) -> (f64, f64, f64, f64) {
        let share = f64::from_bits(self.share.load(Relaxed));
        if share > 1.0 {
            let mine = share * others + above + (share - 1.0) * sent;
            (mine, ceiling, below, share)
        } else {
            let mine = others + share * above + (1.0 - share) * sent;
            (mine, share * ceiling, share * below, 1.0)
        }
    }

    /// What the admission's document says of the requests it holds.
    pub(crate) const fn hold(&self) -> &Hold {
        &self.hold
    }

    /// Whether a request of a held band passes with no word of the file
    /// of tickets: no load limit is crossed, and no ticket waits. Never
    /// where a queue states a ceiling of its own: such an admission's
    /// request reads the word of its own band ([`Self::open_at`]): the one
    /// read says that too, so an admission whose queues state no such
    /// ceiling reads no word of a level here.
    pub(crate) fn open(&self) -> bool {
        self.latch.load(Relaxed) == 0
    }

    /// [`Self::open`] for a request of a band of `level`, where a queue
    /// states a ceiling of its own: no load limit is crossed for its band,
    /// and no ticket waits. A load limit that is crossed for the
    /// bands of a lower level alone closes nothing to a band over them.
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

    /// Whether a pool the load limits book on holds no worker at all: its lists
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

    /// Whether a booking weighs on a load limit: a load limit's sum names a
    /// `sent.` term, the load limit's own among them ([`Self::sized`]).
    /// Where none does, a part adds nothing to any load limit, and no count
    /// of sends ends it: the admission books none.
    pub(crate) fn prices_sends(&self) -> bool {
        let priced = |terms: &Coefficients| terms.sent_requests != 0.0 || terms.sent_tokens != 0.0;
        self.rules.iter().any(|rule| priced(&rule.terms)) || self.sized()
    }

    /// Books `part` on the load limits of `pools` where no load limit is
    /// crossed and every load limit holds with it: the answer is whether it
    /// stands booked. The part is tried first, and judged with what every
    /// other request booked or tries: two requests never take the same
    /// room. A part that is tried is in no load limit's use
    /// ([`Self::tried`]). It holds back the other bookings, and no request
    /// and no pass reads a load limit as at its ceiling by it: a part that
    /// is taken back the next instant crosses no load limit. A part that
    /// holds is booked ahead of the end of its try, so a read finds it
    /// tried or booked, and never in neither.
    ///
    /// This host keeps to its share of a load limit's room (`share`), but
    /// for one part. What it added since the workers' reports beside the
    /// part judged, sent, booked or tried, stays inside that share of the
    /// ceiling less what the reports hold. The part then holds where that
    /// room takes it beside them. So a part larger than the share holds
    /// too, and the host stands above its share by one part at the most.
    /// At the whole share the second test is the rule. A part over a load
    /// limit's whole ceiling fits where the load limit stands at or under
    /// its reopen mark, and under its ceiling: no share is read there. A
    /// load limit found at its ceiling is marked crossed here, where it
    /// counts a worker: the next request then reads the latch alone. A pool
    /// that a restate left with nobody has no room either, and no request
    /// marks it: that crossing is its pass's word, and its first counted
    /// worker ends it.
    ///
    /// A part of a band whose queue states a ceiling of its own ([`Under`])
    /// reads its band's ceiling wherever a part reads a ceiling here: that
    /// percent of the load limit's ([`BandEntries::ceiling_of`]). One word
    /// stays the load limit's own: a part is over the whole ceiling by that
    /// ceiling. A part over its band's ceiling alone holds nowhere, and
    /// what lies over that ceiling stays free for the bands above.
    ///
    /// The caller says by the part's type whether these load limits read the
    /// tokens left to prefill ([`Booked`]). A part of such load limits moves
    /// them through the same stations, each behind its whole tokens
    /// ([`move_left`]). A part of any other load limits runs what it ran.
    pub(crate) fn book(&self, part: impl Booked, pools: u8) -> bool {
        self.book_where::<true>(part, pools)
    }

    /// [`Self::book`] for the ticket that takes the room of a request put
    /// out: with no word of the latch. The part books where every load
    /// limit holds with it under the ceiling of its level, though a load
    /// limit stands crossed: one request left, and one enters. The crossing
    /// stays until its mark, for every other request.
    ///
    /// Out of line and cold: only the end of a request that was put out
    /// asks it.
    #[cold]
    #[inline(never)]
    pub(crate) fn book_handed(&self, part: impl Booked, pools: u8) -> bool {
        self.book_where::<false>(part, pools)
    }

    /// [`Self::candidate`] for the room of a request put out: the look
    /// that [`Self::book_handed`] judges again, with no word of the latch.
    #[cold]
    #[inline(never)]
    pub(crate) fn candidate_handed(&self, part: impl Booked, pools: u8) -> bool {
        self.candidate_where::<false>(part, pools)
    }

    /// The one body of a booking: `LATCHED` says whether a crossed load
    /// limit refuses the part ([`Self::book`]), or is passed over
    /// ([`Self::book_handed`]). In line at both. The word is a constant of
    /// the body's type, so each body is compiled with it settled: the
    /// booking of a request reads the latch as it did, and is laid out as
    /// it was. As an argument the word was folded behind the fact, and
    /// every booking paid one jump for it, counted with Callgrind.
    #[inline(always)]
    fn book_where<const LATCHED: bool>(&self, part: impl Booked, pools: u8) -> bool {
        let whole = part.whole();
        of_pools(&self.tried, pools).for_each(|sums| sums.add(whole));
        move_left(part, &self.left.tried, 1);
        let open = !LATCHED || self.latch.load(Relaxed) & crossed_for(part.level()) == 0;
        let holds = open && self.holds_booked(part, pools, true, true);
        if holds {
            of_pools(&self.booked, pools).for_each(|sums| sums.add(whole));
            move_left(part, &self.left.booked, 1);
        }
        of_pools(&self.tried, pools).for_each(|sums| sums.end(whole));
        move_left(part, &self.left.tried, -1);
        holds
    }

    /// Whether `part` would stand booked on the load limits of `pools`, by
    /// [`Self::book`]'s own rule, with nothing tried and nothing booked:
    /// the judgment of an admission that keeps no booking
    /// ([`Hold::keeps`]). It writes no sum, so requests that arrive
    /// together are each judged against the same room. A load limit found at
    /// its ceiling is marked crossed, as a booking marks it.
    ///
    /// No part is ever tried or booked on such an admission's load limits, so
    /// the sums of both are not read. In line at the step, whose caller
    /// settles which admission it serves: a road that keeps a booking
    /// holds none of it.
    #[inline(always)]
    pub(crate) fn fits(&self, part: impl Booked, pools: u8) -> bool {
        let open = self.latch.load(Relaxed) & crossed_for(part.level()) == 0;
        open && self.holds_booked(part, pools, false, false)
    }

    /// Whether `part` would stand booked on the load limits of `pools` now,
    /// by [`Self::book`]'s own rule: judged beside every part that is
    /// booked or tried, with no sum written. A pass may ask it of many
    /// parts, and none of them holds back another request's booking. The
    /// answer is a look: the room may go to another request ahead of the
    /// booking that follows, and that booking judges again. A load limit
    /// found at its ceiling is marked crossed, as a booking marks it.
    ///
    /// Out of line: the turn of a band whose order is not `fifo` asks it,
    /// and neither road of the rule's two other callers holds a word of it.
    #[inline(never)]
    pub(crate) fn candidate(&self, part: impl Booked, pools: u8) -> bool {
        self.candidate_where::<true>(part, pools)
    }

    /// The one body of a look: `LATCHED` says whether a crossed load limit
    /// refuses the part ([`Self::candidate`]), or is passed over
    /// ([`Self::candidate_handed`]). In line at both, and a constant of
    /// the body's type as the booking's is ([`Self::book_where`]): the look
    /// of a turn reads the latch as it did.
    #[inline(always)]
    fn candidate_where<const LATCHED: bool>(&self, part: impl Booked, pools: u8) -> bool {
        let open = !LATCHED || self.latch.load(Relaxed) & crossed_for(part.level()) == 0;
        open && self.holds_booked(part, pools, true, false)
    }

    /// The measure of a turn of a band of `level` ([`Measure`]): the
    /// tightest of the load limits that size a request. A load limit's
    /// room is its band's ceiling less its use, as a reader is told the
    /// two ([`Self::used`]): what its workers hold and what this host
    /// added, with no part that is only tried. The tightest is the one
    /// whose room is the smallest share of its band's ceiling, and a tie
    /// goes to the first listed. A load limit whose sum names no `sent.`
    /// term is never the measure: no part adds to it. Neither is one that
    /// counts no worker: no part fits there.
    ///
    /// The pass of a band that says `best-fit` reads it once a turn, and
    /// sets each ticket's part against it ahead of the ticket's look. A
    /// pass of `first-fit` reads it behind its first look, and again
    /// behind each ticket it gave. It passes no part: the look does
    /// ([`Self::candidate`]). It tells the parts that cannot fit on it,
    /// which need no look ([`Measure::left_by`]). It writes no sum and
    /// marks no load limit crossed.
    ///
    /// Out of line: those passes alone ask it.
    #[inline(never)]
    pub(crate) fn measure(&self, level: usize) -> Measure {
        let mut measure = Measure::NONE;
        let mut tightest = f64::INFINITY;
        for (rule, sums) in self.rules.iter().zip(&self.sums) {
            let terms = &rule.terms;
            if terms.sent_requests == 0.0 && terms.sent_tokens == 0.0 && rule.uncached == 0.0 {
                continue;
            }
            let (held, added, whole) = self.parts(rule, sums);
            let ceiling = self.hold.entries.ceiling_of(level, whole);
            if ceiling <= 0.0 {
                continue;
            }
            // The test goes first, on its two sides: a use at its ceiling
            // leaves no room, whatever the difference reads. The room is
            // an amount, which a pass orders its parts by.
            let room = ceiling - (held + added);
            let (above, below) = super::by_sign(held);
            let room = if super::reaches(above + added, ceiling, below) {
                room.min(0.0)
            } else {
                room
            };
            if room / ceiling < tightest {
                tightest = room / ceiling;
                measure = Measure {
                    room,
                    whole,
                    request: terms.sent_requests,
                    token: terms.sent_tokens,
                    uncached: rule.uncached,
                    pool: 1 << rule.pool,
                };
            }
        }
        measure
    }

    /// Books `part` on the load limits of `pools` again, with no test of room:
    /// the part of a request that passed once, which a word took off the
    /// load limits and its pair's state puts back ([`Admitted::books_again`]).
    pub(crate) fn book_again(&self, part: Part, pools: u8) {
        of_pools(&self.booked, pools).for_each(|sums| sums.add(part));
        self.end_left(part, pools, -1);
    }

    /// Ends a booking of `part` on the load limits of `pools`.
    pub(crate) fn unbook(&self, part: Part, pools: u8) {
        of_pools(&self.booked, pools).for_each(|sums| sums.end(part));
        self.end_left(part, pools, 1);
    }

    /// Takes the tokens left to prefill of `part` out of the booked ones,
    /// `sign` times, where the load limits read them and the part stood booked
    /// on the first pool: a booking's end, and with a sign under zero its
    /// second start. They are the tokens its booking put there, by the
    /// one rule of such a part ([`Left`]): what a booking moves in, its
    /// end moves out. Load limits that read none move nothing, whatever the
    /// part states.
    fn end_left(&self, part: Part, pools: u8, sign: i64) {
        if self.sized() && pools & FIRST != 0 {
            let left = sign * i64::from(Left(part).whole().uncached);
            self.left.booked.fetch_sub(left, Release);
        }
    }

    /// What the requests that try to book add to a load limit, the one that
    /// asks among them ([`Self::book`]). No load limit's use counts it
    /// ([`Self::added`]).
    fn tried(&self, rule: &LoadLimitRule) -> f64 {
        let tried = &self.tried[rule.pool];
        let (requests, tokens) = (tried.requests.load(Acquire), tried.tokens.load(Acquire));
        requests as f64 * rule.terms.sent_requests + tokens as f64 * rule.terms.sent_tokens
    }

    /// What the requests that try to book add to a load limit beside
    /// `part`, which stands among them ([`Self::book`]): [`Self::tried`]
    /// and the tried tokens left to prefill, less the part. The part
    /// leaves the counts, which are whole numbers, ahead of the load
    /// limit's terms: no sum takes its size in and out again, whatever
    /// that size.
    ///
    /// Out of line and cold: only the judgment of a part over a load
    /// limit's whole ceiling asks it.
    #[cold]
    #[inline(never)]
    fn tried_beside(&self, rule: &LoadLimitRule, part: impl Booked, pools: u8) -> f64 {
        let whole = part.whole();
        let own = if pools & (1 << rule.pool) == 0 {
            (0, 0, 0)
        } else {
            (1, i64::from(whole.tokens), i64::from(whole.uncached))
        };
        let tried = &self.tried[rule.pool];
        let requests = tried.requests.load(Acquire) - own.0;
        let tokens = tried.tokens.load(Acquire) - own.1;
        let terms = &rule.terms;
        let rest = requests as f64 * terms.sent_requests + tokens as f64 * terms.sent_tokens;
        if part.sized() {
            let left = self.left.tried.load(Acquire) - own.2;
            rest + left as f64 * rule.uncached
        } else {
            rest
        }
    }

    /// The sends counted to a load limit's pool since its workers' restates:
    /// all that this host added to a load limit no part is booked on
    /// ([`Self::added`], less the booked parts).
    // In line at its callers: as a call it costs the judge of a `count-only`
    // request 8 instructions, counted with Callgrind.
    #[inline(always)]
    fn sent(&self, rule: &LoadLimitRule) -> f64 {
        let since = &self.since[rule.pool];
        let (requests, tokens) = (since.requests.load(Acquire), since.tokens.load(Acquire));
        requests as f64 * rule.terms.sent_requests + tokens as f64 * rule.terms.sent_tokens
    }

    /// What the load limit's own term adds to a judgment's three numbers on
    /// `rule` ([`Self::holds_booked`]): to what the part asks, to what
    /// the requests that try to book add, and to what this host added.
    /// Each is the tokens left to prefill at the station of its whole
    /// tokens, by the term's coefficient: the booked ones are read ahead
    /// of the sent, as [`Self::added`] reads its own.
    fn left_of(&self, rule: &LoadLimitRule, part: Part, pools: u8, own: bool) -> [f64; 3] {
        let by = |left: i64| left as f64 * rule.uncached;
        let asked = if pools & (1 << rule.pool) == 0 {
            0
        } else {
            i64::from(part.uncached)
        };
        let (tried, booked) = if own {
            let (tried, booked) = (&self.left.tried, &self.left.booked);
            (tried.load(Acquire), booked.load(Acquire))
        } else {
            (0, 0)
        };
        let sent = self.left.since.load(Acquire);
        [by(asked), by(tried), by(booked + sent)]
    }

    /// Whether every load limit holds with `part` booked on the load limits of
    /// `pools`. `own` says whether the tried and the booked parts are read:
    /// they are where the load limits keep a booking ([`Self::book`],
    /// [`Self::candidate`]), and they are not where the load limits hold
    /// none ([`Self::fits`]). `among` says whether the part stands among
    /// the tried ones, as [`Self::book`] puts it there: any other part is
    /// counted beside what it is judged against. In line at its three
    /// callers, each with its own words settled: one rule in the source,
    /// and the booking's road reads no word of the others.
    ///
    /// Under a `share` below 1 the host's own sends in what the workers
    /// hold are read with that pair, and stay on the host's side of the
    /// share ([`super::LoadLimitSums::whole_and_sent`]). Only load limits
    /// that keep a booking state such a share ([`Hold::keeps`]): the
    /// judgment that keeps none tests for no share.
    #[inline(always)]
    fn holds_booked(&self, part: impl Booked, pools: u8, own: bool, among: bool) -> bool {
        let mut holds = true;
        // Whether the host keeps to a share of each load limit's room.
        let shared = own && self.hold.share < 1.0;
        for (rule, sums) in self.rules.iter().zip(&self.sums) {
            // A load limit of a pool the request books nothing on reads no
            // part.
            let asked = if pools & (1 << rule.pool) == 0 {
                0.0
            } else {
                rule.asked(part.whole())
            };
            // The stations in the order a part passes them: tried, then
            // booked and sent ([`Self::added`]), then what the workers
            // held and the ceiling as one restate left the two
            // ([`Self::used`]). A part moves on by an add to the next
            // station ahead of its end at the one it leaves.
            let (tried, added) = if own {
                (self.tried(rule), self.added(rule))
            } else {
                (0.0, self.sent(rule))
            };
            // The load limit's own term beside the three, where the part's
            // load limits read the tokens left to prefill.
            let (asked, tried, added) = if part.sized() {
                let left = self.left_of(rule, part.whole(), pools, own);
                (asked + left[0], tried + left[1], added + left[2])
            } else {
                (asked, tried, added)
            };
            // Under a share the host's own sends in what the workers hold
            // are read with the two, as one restate left the three.
            let (held, whole, sent) = if shared {
                sums.whole_and_sent()
            } else {
                let (held, whole) = sums.whole();
                (held, whole, 0.0)
            };
            // The ceiling of the part's band: the percent of the load
            // limit's own that the band's queue states. A part that states
            // no level reads the load limit's own, and multiplies nothing.
            let ceiling = self.hold.entries.ceiling_of(part.level(), whole);
            // No test here subtracts. What the workers hold stands with
            // the use at or above 0, and its size beside each bound where
            // a load term of a negative weight took it under 0
            // ([`super::by_sign`]). Each side then keeps its own size: two
            // that cancel would leave their rounding in a sum against the
            // ceiling alone. The slack stays the bound's own.
            let (above, below) = super::by_sign(held);
            // The load limit's use, as the judge reads it: no tried part.
            let used = above + added;
            // A full load limit ends its own pass out of line and cold
            // ([`Self::closes_full`]): no word of the load limit is read
            // behind that call, so the loop keeps none across it. In line,
            // the test of an encoders' load limit laid the loop anew, and
            // each load limit of a judged request paid 3 instructions for
            // it, counted with Callgrind.
            if super::reaches(used, ceiling, below) {
                holds &= !self.closes_full(rule, sums, ceiling, part.level());
                continue;
            }
            // A part is over the whole ceiling by the load limit's own. One
            // over its band's ceiling alone holds nowhere: what lies over
            // that ceiling stays free for the bands above.
            holds &= if super::fits(asked, whole, 0.0) {
                // What the host added since the reports, tried, booked
                // or sent, with the part judged.
                let others = added + tried;
                let with = if among { others } else { others + asked };
                // The room holds the part, beside what the workers hold.
                let roomy = super::fits(above + with, ceiling, below);
                if shared {
                    // Two tests. The host's parts beside the one judged
                    // stand inside its share ([`Self::own_sides`]), and
                    // the room holds the part beside them. So a part
                    // larger than the share holds where the room takes
                    // it, and the host stands above its share by one
                    // part at the most. The share's test reads two sums
                    // as well: the part judged stands beside the share
                    // where it stands among the others.
                    let (mine, share, beside, each) =
                        self.own_sides(others, (above, below), sent, ceiling);
                    let beside = if among { beside + each * asked } else { beside };
                    super::fits(mine, share, beside) && roomy
                } else {
                    // The whole share: the first test follows from the
                    // second, which stands here alone. No part is
                    // judged here under a share below 1: such a hold
                    // keeps a booking ([`Hold::keeps`]), and its parts
                    // take the arm above.
                    debug_assert!(
                        self.hold.share >= 1.0,
                        "a hold with a share under 1 keeps a booking"
                    );
                    roomy
                }
            } else {
                // The use stands at or under the reopen mark, with the
                // parts that other requests try. The part judged stands
                // among the tried ones where its booking put it there:
                // it leaves their counts ahead of the load limit's terms
                // ([`Self::tried_beside`]), so its size stands on no side.
                let rest = if among {
                    self.tried_beside(rule, part, pools)
                } else {
                    tried
                };
                super::fits(used + rest, rule.reopen * ceiling, below)
            };
        }
        holds
    }

    /// Whether a full load limit closes, with its mark where it does. A
    /// load limit of the encoders whose pool holds no list with a worker
    /// closes nothing: it counts nobody, so its ceiling is zero, and the
    /// judge passes over it ([`Self::encoders_absent`]). Every other full
    /// load limit closes.
    ///
    /// The mark is a counted load limit's: its ceiling is above zero. A
    /// mark stored behind an empty load limit's first worker would hold
    /// that load limit to its reopen mark: an empty pool's crossing is its
    /// pass's.
    ///
    /// `limit` is the ceiling of the part's band, of `level`. A load limit
    /// at that ceiling is at the ceiling of every band under it too: the
    /// mark is the level's bit and the bit of each level under it.
    #[cold]
    #[inline(never)]
    fn closes_full(
        &self,
        rule: &LoadLimitRule,
        sums: &super::LoadLimitSums,
        limit: f64,
        level: usize,
    ) -> bool {
        if rule.pool == Self::ENCODERS && self.encoders_absent() {
            return false;
        }
        let under = self.hold.entries.every_level() & !(crossed_for(level) - 1);
        if limit > 0.0 && sums.crossed.fetch_or(under, Relaxed) & under != under {
            // The close releases the mark: a pass whose open writes
            // over this close reads the flag set behind it.
            self.latch.fetch_or(under, Release);
        }
        true
    }
}

/// The measure of one turn of a band that says `best-fit`, or of a pass
/// of `first-fit` behind its first look ([`LoadLimits::measure`]): the
/// tightest load limit that sizes a request, as that turn finds it, with
/// its room and the terms a part is sized by on it. The looks of one turn
/// read one measure, so each ticket's part is set against the same room.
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
    /// No load limit sizes a request, or none of them counts a worker:
    /// every part leaves the same, and the earliest candidate goes.
    pub(crate) const NONE: Self = Self {
        room: 0.0,
        whole: 0.0,
        request: 0.0,
        token: 0.0,
        uncached: 0.0,
        pool: 0,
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
    /// ([`LoadLimits::book`]): it leaves none, whatever the room reads. A
    /// load term of a negative weight can lift the room over the ceiling.
    ///
    /// None where the part cannot fit there: it asks more than the room,
    /// and no more than the whole ceiling. The judgment holds such a part
    /// nowhere: what the part adds beside the host's own parts must stay
    /// inside the room that this measure states, under any share the host
    /// keeps to ([`LoadLimits::candidate`]). So its ticket needs no look.
    /// A part within a rounding of either bound is left to the look, and
    /// leaves none where it fits.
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

/// A part as the load limits book and judge it ([`LoadLimits::book`],
/// [`LoadLimits::fits`]): its numbers, and the word of its load limits that
/// says whether they read the tokens left to prefill
/// ([`LoadLimits::sized`]). The word is the part's type, which its caller
/// states in its source: a part as it stands is of load limits that read
/// none, and [`Left`] is of load limits that read them. So the booking of a
/// part of the first kind holds no instruction of the second.
pub(crate) trait Booked: Copy {
    /// The part's numbers.
    fn whole(self) -> Part;

    /// Whether the part's load limits read the tokens left to prefill.
    fn sized(self) -> bool;

    /// The level of the part's band ([`BandEntries::level_of`]). A part
    /// states one by its type ([`Under`]): any other stands at the highest,
    /// 0, and is judged by each load limit's whole ceiling.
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

    #[inline(always)]
    fn sized(self) -> bool {
        false
    }
}

/// A part of load limits that read the tokens left to prefill
/// ([`LoadLimits::sized`]): the third sum moves with it, and each load limit is
/// judged with that sum, whatever the part states of it.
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

    #[inline(always)]
    fn sized(self) -> bool {
        true
    }
}

/// A part of a band of `level`, under an admission of which a queue states
/// a ceiling of its own (`limit_percent`): each load limit is judged by
/// the band's own ceiling ([`BandEntries::ceiling_of`]). The level is the
/// part's type, as the word of [`Left`] is: the booking of a part under an
/// admission whose queues state no such ceiling holds no instruction of a
/// level.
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
    fn sized(self) -> bool {
        self.part.sized()
    }

    #[inline(always)]
    fn level(self) -> usize {
        self.level
    }
}

/// Moves the tokens left to prefill of `part` into the station `at`, or
/// out of it under a sign below zero, where the part's load limits read them
/// ([`Booked::sized`]): one word of the part's type, so the booking of a
/// part of any other load limits holds no instruction of it.
#[inline(always)]
fn move_left(part: impl Booked, at: &AtomicI64, sign: i64) {
    if part.sized() {
        at.fetch_add(sign * i64::from(part.whole().uncached), Release);
    }
}

/// The pools a part books on: a single request's one, and a pair's two.
/// They are the pools ahead of the encoders' ([`LoadLimits::ENCODERS`]), which
/// is the last: no part books on it ([`ENCODERS`]).
const BOOKED_POOLS: usize = LoadLimits::ENCODERS;
// A pool behind the encoders' would be one that no booking walks.
const _: () = assert!(BOOKED_POOLS + 1 == POOLS);

/// The sums of `sums` that the pools of `pools` name, among the pools a
/// part books on. A walk of every pool cost a pair that books its part 16
/// instructions, counted with Callgrind: the encoders' sums were passed
/// three times a booking, and no part is ever theirs.
fn of_pools(sums: &[Sums; POOLS], pools: u8) -> impl Iterator<Item = &Sums> {
    let named = move |(pool, _): &(usize, &Sums)| pools & (1 << pool) != 0;
    let booked = &sums[..BOOKED_POOLS];
    booked
        .iter()
        .enumerate()
        .filter(named)
        .map(|(_, sums)| sums)
}

/// How many locks the bookings stand under: a request takes the one of
/// its key.
const SHARDS: usize = 16;

/// One part that stands booked: the load limits it is booked on, the pools
/// that still book it, whether its decodes' part books on to the
/// decode's send ([`Admitted::books_to_send`]), and whether a decode call
/// issued the side ([`Admitted::asked_by_call`]).
#[derive(Debug)]
struct Booking {
    load_limits: Arc<LoadLimits>,
    part: Part,
    pools: u8,
    to_send: bool,
    /// A decode call issued the pair's decode, and no other word of the
    /// pair came since but a release of that side alone. The record then
    /// stands with no pool left too: a call that takes no decode books
    /// the part again from it ([`Admitted::books_again`]).
    asked: bool,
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
    /// Keeps the booking of `part` on `load_limits`' pools `pools` under `key`
    /// ([`Admitted::record`]): the answer is whether it is kept.
    #[inline(always)]
    fn record(&mut self, key: Key, load_limits: &Arc<LoadLimits>, part: Part, pools: u8) -> bool {
        match self.booked.entry(key) {
            Entry::Occupied(_) => false,
            Entry::Vacant(free) => {
                free.insert(Booking {
                    load_limits: Arc::clone(load_limits),
                    part,
                    pools,
                    to_send: false,
                    asked: false,
                });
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

    /// Keeps the booking of `part` on `load_limits`' pools `pools` under `key`,
    /// so that the words of its request's lease end it
    /// ([`Self::unbook`]). The answer is whether it is kept: no, where a
    /// booking stands under the key already, as under a host that states
    /// one seed for two requests. Its caller ends a booking that is not
    /// kept at once.
    pub(crate) fn record(
        &self,
        key: Key,
        load_limits: &Arc<LoadLimits>,
        part: Part,
        pools: u8,
    ) -> bool {
        self.bookings
            .of(key)
            .lock()
            .record(key, load_limits, part, pools)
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
        booking
            .load_limits
            .unbook(booking.part, booking.pools & pools);
        booking.pools &= !pools;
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
        let Some(booking) = self.bookings.of(from).lock().booked.remove(&from) else {
            return;
        };
        match self.bookings.of(to).lock().booked.entry(to) {
            Entry::Occupied(_) => booking.load_limits.unbook(booking.part, booking.pools),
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
            booking
                .load_limits
                .unbook(booking.part, booking.pools & DECODES);
            booking.pools &= !DECODES;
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
            booking.load_limits.book_again(booking.part, DECODES);
            booking.pools |= DECODES;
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
        booking
            .load_limits
            .unbook(booking.part, booking.pools & DECODES);
        booking.pools &= !DECODES;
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
        (load_limits, part, pools): (&Arc<LoadLimits>, Part, u8),
        charged: Charged,
    ) -> bool {
        let mut kept = self.bookings.of(key).lock();
        if charged.any() {
            kept.charged.entry(key).or_insert(charged);
        }
        kept.record(key, load_limits, part, pools)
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
    /// lends ended with `outcome`, at the instant `now` reads on the
    /// engine's clock, in microseconds. The clock is read for a charge
    /// that the end moves, and for no other end: a request that no limit
    /// charged reads none, and neither does an end that states no count
    /// ([`limits::true_up`]). Where that side states the request's tokens, a
    /// single's one and a pair's decode, the charge kept under the
    /// request's key is taken, once, and a good end trues its limits up by
    /// the counts the outcome states ([`limits::true_up`]): its two, and
    /// under a limit that states a kind the cached part of its input. An
    /// end that failed keeps its charge: the word is dropped untrued, and
    /// an estimate's part of it moves to the uncached budget
    /// ([`Self::untrued`]). A key that keeps no charge settles nothing: a
    /// request that no limit of tokens charged, and a lease of an earlier
    /// document's engine.
    ///
    /// The word of a decode that a decode call issued is taken where it
    /// waits ([`Self::asked`]): that side ended ahead of its prefill.
    ///
    /// The key's lock is held for the take alone, and each limit trues up
    /// under its own. Out of line: a document that states no limit of
    /// tokens runs none of it.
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
