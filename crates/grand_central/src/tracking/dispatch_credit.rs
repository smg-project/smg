//! Dispatches to a candidate since its last report, counted per profile.

#[cfg(feature = "in-process")]
use std::sync::atomic::{AtomicU64, Ordering};
use std::{
    marker::PhantomData,
    sync::{Arc, OnceLock},
};

use arc_swap::Guard;

#[cfg(feature = "in-process")]
use crate::engine::view::WorkerId;
#[cfg(feature = "in-process")]
use crate::tracking::rank_credit::RankSend;
use crate::{
    engine::{Candidate, RequestFacts, Target},
    tracking::{
        rank_credit::{Credits, DispatchCounts, RankTable, SendSize, SentCredit},
        Lease, Membership, Side,
    },
};

/// What the deciding host sent a row that no report of the row reflects.
/// The type is open to further numbers: code outside the crate reads its
/// fields, and matches them with `..`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct CreditedDispatches {
    /// The number of sends.
    pub requests: u32,
    /// The prompt tokens the sends stated. A send of unstated size adds none.
    /// Under a profile that writes `spill.uncached_credit` a send to a
    /// worker its decision says holds part of the prompt adds what is left
    /// to prefill, as the classic policy books it ([`DispatchCredit`]).
    pub tokens: u64,
    /// How many of the sends stated no size. A reader that prices such a
    /// send chooses the price: `least-load` takes its mean prefill.
    pub unsized_requests: u32,
    /// The estimates of the sends that stated no token count, summed: for
    /// each, the bytes of its text over four, and nothing for a send of
    /// no text. A reader that prices such a send by its text adds this to
    /// `tokens`, as a document's `sent.` terms do
    /// ([`DispatchCounts::tokens`]). Such a reader is to ask for each
    /// request's size
    /// ([`Needs::prompt_size`](crate::document::Needs::prompt_size)):
    /// where no stage asks, a host that can send a request on without
    /// reading its prompt may state no bytes of its text.
    pub estimated_tokens: u64,
}

/// A profile's settings on its count of sends, as its document writes
/// them: an unset one is `None`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SentSettings {
    /// `sent_ttl_ms`: how long a send counts.
    pub(crate) ttl_ms: Option<u32>,
    /// `sent_report_delay_ms`: how long behind a send a report is sampled
    /// before it ends the send.
    pub(crate) report_delay_ms: Option<u32>,
    /// The least a send to a holder counts, in tokens, where the profile's
    /// `prefix-affinity` writes `spill.uncached_credit: true`: the mean
    /// prefill of the profile's `least-load`, or that parameter's default
    /// where the profile holds no `least-load`. `None` where the profile
    /// does not write the word: every send then counts whole.
    pub(crate) uncached_floor: Option<u32>,
}

/// A profile's count of what its host sent each row since the row's last
/// report, under the profile's time limit and its report delay. The engine
/// feeds it and stages read it: a registered stage, `least-cost` through
/// its `sent.` terms, and `least-load` for its credit. Under a standalone
/// controller it counts sends from every gateway through that controller.
/// The profiles of a document that set the same time limit and report
/// delay read one count: the engine tells every count each send it
/// counts, and a report or a time limit ends a send only at a read. A
/// profile that decides no request would give a count of its own no read
/// from its decisions.
///
/// A send enters the count at its dispatch. A pair's decode enters where
/// its side's issue is told: with its prefill at the pair's first decision,
/// or at its decode call. So it counts ahead of a send that waits for its
/// prefill's answer, and the pairs decided meanwhile read it. A decode that
/// stood chosen enters at its dispatch, as does one sent to another target
/// than its pick's first. A decode that is issued and never sent counts
/// until its row's next report or the time limit.
///
/// Under a profile whose `prefix-affinity` writes `spill.uncached_credit`
/// a send counts the prompt its worker still has to prefill, as the
/// classic policy books a hit: the tokens its lease states less the tokens
/// its decision says the worker holds
/// ([`Pick::overlap`](crate::engine::Pick::overlap)), never under the mean
/// prefill of the profile's `least-load` and never over the whole prompt.
/// A decode's send, a send of no stated size and a send whose decision
/// states no holding of its worker count whole. Every reader of the count
/// reads the remainder: `least-load`, `least-cost`'s `sent.` terms,
/// `resident-work`, `has-room` and a registered stage. Two profiles that
/// differ in the word, or in the floor, read two counts.
///
/// Where a new document keeps a profile that reads a count, its engine
/// goes on with that count, and the count built for the document's
/// readers follows it (`follow`): the readers kept and the readers
/// built new read one set of entries. Any other count of a new document
/// takes over the rows' entries of the standing count under the same two
/// settings and shares them with it
/// ([`Engine::succeed`](crate::engine::Engine::succeed)): a send that a
/// read of one releases has left the other count too. A count under two
/// settings no standing count has shares none. A standing count has let
/// go what its own settings ended, so such a count takes a copy of the
/// sends that stand, of each row those of the standing count that holds
/// the most, and its own reads let go what its own settings end.
///
/// Two stages of a decision read under the same row sample and clock. With
/// the same membership, their reads can still differ: a send can land
/// between them, a send to a row whose folds are full can let sends go,
/// and another read can release sends. The later read has the newer count.
///
/// A report sampled at or after a send ends it, as do the profile's time
/// limit and the row's removal. Under a report delay the report that ends
/// a send is one sampled that long after the send, or longer: a report
/// sampled sooner behind it leaves it counted. A row folds what stands
/// past 8,192 entries: its newest sends keep an entry each, and one or
/// two folds hold the older ones, each dated at the newest send it holds.
/// A folded send counts on, and a fold's sends end together: at a report
/// sampled at or after that newest send, or when it reaches the time
/// limit. So a folded send can count for longer than it would alone. A
/// row whose folds hold 49,152 sends folds no more: where it would fold,
/// it lets go the oldest sends outside its folds, down to 8,192 of them.
#[derive(Debug)]
pub struct DispatchCredit {
    /// The rows' entries of this count's own: what every word of it reads
    /// and writes, unless it follows another count ([`Self::credits`]).
    credits: Credits,
    /// The standing count this one follows, from the keep that built it
    /// beside that count's readers on ([`Self::follow`]): every word of
    /// this count reads and writes that count's entries. Unset for a count
    /// an engine holds as its own.
    follows: OnceLock<Arc<DispatchCredit>>,
    /// The profile's time limit, `u64::MAX` where it sets none: no clock
    /// reaches a cutoff that far back.
    ttl_micros: u64,
    /// The profile's report delay: a report ends the sends made this long
    /// before its sample, or longer. Zero where the profile sets none: a
    /// report then ends the sends made at its sample and before.
    report_delay_micros: u64,
    /// Whether the profile sets either of the two: what a pass asks once
    /// ([`Self::limited`]).
    limited: bool,
    /// The least a send to a holder counts where the profile credits a
    /// send's remainder, and zero where it counts every send whole: a
    /// floor is one token at the least.
    floor: u32,
    /// The two settings as the document writes them: a later profile of
    /// the document that writes the same two reads this count, and a
    /// later document's count under the same two takes its entries over
    /// ([`Engine::succeed`](crate::engine::Engine::succeed)).
    pub(crate) settings: SentSettings,
    /// The first generation whose leases' ends the count takes
    /// ([`Self::send_ended`]): zero for a count that took the end of
    /// every send it holds. An engine moves it where the count's rows
    /// took no end until then ([`Self::ends_from`]).
    #[cfg(feature = "in-process")]
    ends_since: AtomicU64,
    /// The standing counts an admission's line reads beside this one,
    /// the newest first ([`Self::stand_beside`]): each held the sends of
    /// earlier documents' leases where a push laid this count's rows as
    /// a copy. Unset for any other count.
    #[cfg(feature = "in-process")]
    beside: OnceLock<Box<[Arc<DispatchCredit>]>>,
}

impl DispatchCredit {
    pub(crate) fn new(settings: SentSettings) -> Self {
        let micros = |ms: u32| u64::from(ms) * 1000;
        Self {
            credits: Credits::default(),
            follows: OnceLock::new(),
            ttl_micros: settings.ttl_ms.map_or(u64::MAX, micros),
            report_delay_micros: settings.report_delay_ms.map_or(0, micros),
            limited: settings.ttl_ms.is_some() || settings.report_delay_ms.is_some(),
            floor: settings.uncached_floor.map_or(0, |floor| floor.max(1)),
            settings,
            #[cfg(feature = "in-process")]
            ends_since: AtomicU64::new(0),
            #[cfg(feature = "in-process")]
            beside: OnceLock::new(),
        }
    }

    /// Whether the count credits a send to a holder with its remainder
    /// ([`SentSettings::uncached_floor`]).
    #[inline]
    pub(crate) fn credits_remainder(&self) -> bool {
        self.floor != 0
    }

    /// The rows' entries every word of this count reads and writes: its
    /// own, or those of the count it follows. One load of the cell, which
    /// a count that follows none answers by its own entries.
    #[inline(always)]
    pub(crate) fn credits(&self) -> &Credits {
        match self.follows.get() {
            Some(leader) => &leader.credits,
            None => &self.credits,
        }
    }

    /// This count reads and writes `leader`'s entries from here on. A new
    /// document's count is built for its readers, and where the standing
    /// engine holds a count under the same settings the engine goes on
    /// with that count: the count built follows it, so the readers built
    /// new and the readers kept read one set of entries, and a rank first
    /// heard later stands once. The engine tells the count it
    /// goes on with and no count that follows: a send is counted once.
    /// Called once, before a word reaches this count, with a count that
    /// follows none: a count follows one count for its life, and no chain
    /// of them grows.
    #[cfg(feature = "in-process")]
    pub(crate) fn follow(&self, leader: &Arc<Self>) {
        debug_assert_eq!(self.settings, leader.settings, "one pair of settings");
        debug_assert!(leader.follows.get().is_none(), "its leader follows none");
        debug_assert!(self.credits.tally.load().is_empty(), "no word yet");
        let set = self.follows.set(Arc::clone(leader));
        debug_assert!(set.is_ok(), "a count follows one count");
    }

    /// Takes over the rows' entries `standing` holds, a count under the
    /// same two settings: the map as it stands, so both counts credit and
    /// release the same entries, and each enters a rank the other never
    /// saw in a map of its own. Neither count follows another: an engine
    /// holds the count followed in the place of each count that follows,
    /// and it alone calls this. A count an engine kept is the standing
    /// one itself and takes nothing over: stored over itself, its map
    /// would lose a rank another thread entered meanwhile. An engine
    /// that keeps (`Engine::keep_from`) holds the standing count under
    /// these settings, so the call is left to an engine that keeps
    /// nothing: one of a build without the engine over worker lists,
    /// and one made in code.
    ///
    /// The notes of the workers that the standing count's membership
    /// changes named come with the map, and first
    /// ([`Credits::take_notes`]): a row this count lays for such a worker
    /// stands behind the worker's note, as the standing count's would.
    pub(crate) fn succeed(&self, standing: &Self) {
        debug_assert!(!std::ptr::eq(self, standing), "a count kept takes none");
        debug_assert_eq!(self.settings, standing.settings, "one pair of settings");
        debug_assert!(self.follows.get().is_none(), "an engine's own count");
        debug_assert!(standing.follows.get().is_none(), "an engine's own count");
        self.credits.take_notes(std::iter::once(&standing.credits));
        let held = standing.credits.tally.load_full();
        self.credits.tally.store(held);
        // The counts the standing count's line read beside it go on
        // beside this one, with the rows.
        #[cfg(feature = "in-process")]
        if let Some(beside) = standing.beside.get() {
            let _ = self.beside.set(beside.clone());
        }
    }

    /// Takes a copy of the sends the `standing` counts hold, none of them
    /// under this count's two settings: of each row, the sends of the
    /// standing count that holds the most there, each at its instant and
    /// its size, and a folded send in its fold
    /// ([`Credits::copy_fullest`]). The count shares no entry
    /// with them: a read of it releases its own alone, and it starts
    /// empty where no count stands. An engine alone calls this, with its
    /// own count and a standing engine's own.
    pub(crate) fn copy_fullest(&self, standing: &[Arc<Self>]) {
        debug_assert!(self.follows.get().is_none(), "an engine's own count");
        let rows = standing.iter().map(|count| {
            debug_assert!(count.follows.get().is_none(), "an engine's own count");
            &count.credits
        });
        self.credits.copy_fullest(rows);
    }

    /// Counts one send. `present` is asked only where the send would
    /// enter a rank the count does not know. Built into each caller, as
    /// the count's own function is ([`Credits::dispatched`]).
    #[inline(always)]
    pub(crate) fn dispatched(
        &self,
        lease: &Lease,
        target: &Target,
        side: Side,
        since_decision_micros: u32,
        present: impl FnOnce() -> bool,
    ) {
        self.credits().dispatched(
            lease,
            target,
            side,
            since_decision_micros,
            present,
            |since, at_micros, size| since.record(at_micros, size),
        );
    }

    /// Counts one send that no lease states: the send of a placement that
    /// owes it under no lease
    /// ([`Placement::sent`](super::Placement::sent)). It enters the count
    /// by the function a lease's dispatch enters it by ([`Credits::sent`]),
    /// and `present` is asked as [`Self::dispatched`] asks it.
    #[cfg(feature = "in-process")]
    pub(crate) fn sent(&self, sent: RankSend, present: impl FnOnce() -> bool) {
        self.credits()
            .sent(sent, present, |since, at_micros, size| {
                since.record(at_micros, size);
            });
    }

    /// [`Self::sent`] by the share the send states of what its worker
    /// holds, as [`Self::dispatched_holding`] counts a lease's dispatch by
    /// its decision's statement: a count that credits a remainder counts
    /// the send at what is left to prefill ([`Self::remainder`]), and any
    /// other counts it whole. The engine tells an owed send this way to
    /// each of its counts where one of them credits a remainder, as it
    /// tells a lease's dispatch there: the count in force at the send may
    /// be a later document's than the one that decided.
    ///
    /// In line at its caller, the road of a document with no admission.
    /// One that turns an admission on counts such a send out of line
    /// ([`Self::sent_ended`]).
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn sent_holding(&self, sent: RankSend, present: impl FnOnce() -> bool) {
        let held = sent.share.held_of(sent.size.tokens());
        self.credits()
            .sent(sent, present, |since, at_micros, size| {
                since.record(at_micros, self.remainder(Side::Single, size, held));
            });
    }

    /// Counts one send whose worker holds `held` tokens of its prompt, by
    /// its decision's statement. A count that credits a remainder
    /// ([`Self::credits_remainder`]) counts the send at what is left to
    /// prefill ([`Self::remainder`]); any other counts it whole, as
    /// [`Self::dispatched`] does. The engine tells a send this way where
    /// one of its counts credits a remainder, and never under a document
    /// that writes no such profile.
    ///
    /// In line at its two callers, the road of a document with no
    /// admission and the road of one that turns an admission on: with one
    /// caller a build had it in line, and with two it stood out of line.
    #[inline(always)]
    pub(crate) fn dispatched_holding(
        &self,
        lease: &Lease,
        target: &Target,
        side: Side,
        since_decision_micros: u32,
        present: impl FnOnce() -> bool,
        held: u32,
    ) {
        self.credits().dispatched(
            lease,
            target,
            side,
            since_decision_micros,
            present,
            |since, at_micros, size| since.record(at_micros, self.remainder(side, size, held)),
        );
    }

    /// The size a send counts at where its worker holds `held` tokens of
    /// the prompt: the tokens its lease states less those, never under the
    /// count's floor and never over the tokens stated, as the classic
    /// policy credits a pick on a holder. A count with no floor counts the
    /// send whole. So does every count for a decode's send, as a decode
    /// worker prefills nothing, for a send of no stated size, which each
    /// reader prices, and for a send that states no holding.
    fn remainder(&self, side: Side, size: SendSize, held: u32) -> SendSize {
        let tokens = size.tokens();
        if self.floor == 0 || held == 0 || tokens == 0 || side == Side::Decode {
            return size;
        }
        let left = tokens.saturating_sub(held);
        SendSize::stated(left.max(self.floor).min(tokens))
    }

    pub(crate) fn membership(&self, change: &Membership<'_>) {
        self.membership_at(change, &|| 0);
    }

    /// [`Self::membership`] with the engine's clock, `now`, which the
    /// count reads behind its removal ([`Credits::membership_at`]). The
    /// counts a line reads beside this one hear the change with it
    /// ([`Self::stand_beside`]): the engine in force alone hears a
    /// change, and it tells no count that its push left behind.
    pub(crate) fn membership_at(&self, change: &Membership<'_>, now: &dyn Fn() -> u64) {
        self.credits().membership_at(change, now);
        #[cfg(feature = "in-process")]
        for left in self.beside() {
            left.credits().membership_at(change, now);
        }
    }

    /// Whether the count takes a send's end ([`Self::send_ended`]): one
    /// under no time limit. A count under a time limit lets a send go
    /// between two reports, by that limit, where nothing starts a row's
    /// ended sends anew: an end there would be taken out of sends the
    /// count holds no more. Its lines read each send to the limit.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn takes_ends(&self) -> bool {
        self.ttl_micros == u64::MAX
    }

    /// The first generation whose leases' ends the count takes: zero
    /// where it took the end of every send it holds.
    #[cfg(feature = "in-process")]
    pub(crate) fn ends_since(&self) -> u64 {
        self.ends_since.load(Ordering::Relaxed)
    }

    /// The count takes ends from the generation `since` on, as the
    /// standing count under its settings did: that count itself, or the
    /// one whose rows it took over, whose ended sends came with their
    /// sends.
    #[cfg(feature = "in-process")]
    pub(crate) fn ends_carried(&self, since: u64) {
        self.ends_since.store(since, Ordering::Relaxed);
    }

    /// The count takes the ends of the leases issued under `generation`
    /// and under later ones, and reads every send it holds as ended
    /// ([`Credits::end_held`]). An engine asks it of a count whose rows
    /// took no end until now, where the standing engine's document
    /// stated no line, and of every count whose rows are a copy. Which
    /// of a first line's sends ended is known to nobody, and a copy
    /// misses each word told to the standing engine behind its read. So
    /// the count's own rows read its sends from here on, and the end of
    /// no earlier send takes anything of them. A send decided ahead of
    /// the push and sent behind it joins the ended sends at its dispatch
    /// ([`Self::dispatched_ended`]): the rows read nothing of it either.
    ///
    /// A line reads a copy's earlier sends on the standing count beside
    /// the copy, each until it ends ([`Self::stand_beside`]). Where none
    /// stands beside, the line reads low by the sends in flight at the
    /// push, until each has ended: at a first line, and where the push
    /// leaves no count behind for the copy. A count under a time limit
    /// takes no end, and keeps nothing of this.
    #[cfg(feature = "in-process")]
    pub(crate) fn ends_from(&self, generation: u64) {
        if self.takes_ends() {
            self.ends_since.store(generation, Ordering::Relaxed);
            self.credits().end_held();
        }
    }

    /// The tokens this count took of the send under `lease` on the side
    /// `side`, where the send's worker held `held` tokens of its prompt:
    /// the size its dispatch recorded, stated or estimated, as a `sent.`
    /// term reads it ([`Self::dispatched_holding`]). A count that credits
    /// a send's remainder took the remainder. An end gives back what its
    /// send put in, and no more.
    #[cfg(feature = "in-process")]
    #[inline]
    fn took(&self, lease: &Lease, side: Side, held: u32) -> u32 {
        self.remainder(side, SendSize::of(lease), held).read()
    }

    /// Whether a send under `lease` is born ended in this count: the
    /// lease was issued under a generation the count takes no end of
    /// ([`Self::ends_from`]). Such a send was decided ahead of the push
    /// that brought the count's sends under a line, and is sent behind
    /// it. Its end takes nothing of this count's rows, so they read
    /// nothing of it, as they read nothing of the sends in flight at
    /// that push ([`Self::dispatched_ended`]). The count beside this one
    /// takes the send and its end, where one stands ([`Self::taker`]).
    /// One compare a send.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn ahead(&self, lease: &Lease) -> bool {
        lease.generation < self.ends_since()
    }

    /// The standing counts an admission's line reads beside this one,
    /// the newest first: none for a count no push laid as a copy beside
    /// one ([`Self::stand_beside`]). A count that follows another
    /// answers that one's.
    #[cfg(feature = "in-process")]
    pub(crate) fn beside(&self) -> &[Arc<Self>] {
        let count = self.follows.get().map_or(self, |leader| &**leader);
        count.beside.get().map_or(&[][..], |beside| &beside[..])
    }

    /// Stands beside `left` from here on: a standing count that the
    /// push which laid this count's rows as a copy leaves behind, with
    /// no count of the next engine under its settings. This count reads
    /// each send it holds as ended ([`Self::ends_from`]), and `left`
    /// goes on holding those sends as it read them: an admission's line
    /// reads the two as one, so it reads each earlier send until it
    /// ends there. The next engine tells `left` no send of its own
    /// leases. It hands on the dispatch and the end of an earlier lease
    /// ([`Self::dispatched_ended`], [`Self::send_ended`]) and each
    /// membership change ([`Self::membership_at`]).
    ///
    /// The counts `left` stood beside come along while a rank of theirs
    /// holds a send in flight, so the list grows by no count that has
    /// run empty. A count that stays behind takes no later word: a send
    /// of its leases that goes behind this push counts nowhere, as one
    /// decided ahead of a first line. Made once: a push's second
    /// take-over finds the first one's list.
    #[cfg(feature = "in-process")]
    pub(crate) fn stand_beside(&self, left: &Arc<Self>) {
        self.beside.get_or_init(|| {
            let older = left.beside().iter().filter(|count| count.flies());
            std::iter::once(left).chain(older).cloned().collect()
        });
    }

    /// Whether a rank of the count holds a send in flight, as a line
    /// reads it with no report: more sends than ended ones.
    #[cfg(feature = "in-process")]
    fn flies(&self) -> bool {
        self.credits().tally.load().iter().any(|(_, row)| {
            let (counts, ended) = row.flying_through(0);
            i64::from(counts.requests) > ended.0
        })
    }

    /// The count that takes a word of `lease` in this count's place:
    /// the newest of the counts beside it that takes the lease's ends,
    /// or stands under a time limit. `None` where none stands beside,
    /// and for a lease older than each of them took ends from.
    #[cfg(feature = "in-process")]
    fn taker(&self, lease: &Lease) -> Option<&Self> {
        let takes = |count: &&Arc<Self>| !count.ahead(lease);
        self.beside().iter().find(takes).map(|count| &**count)
    }

    /// [`Self::dispatched_holding`] of a send that is born ended
    /// ([`Self::ahead`]), out of line: a push's own moment. The row
    /// that takes the send keeps it among its ended sends in the same
    /// step, under the lock that holds the send
    /// ([`RankCredit::record_ended`](super::rank_credit::RankCredit::record_ended)):
    /// no release and no change of membership comes between the two,
    /// and the part joins no other row. A send dated at or before the
    /// instant its row's ended sends count behind adds no part: a report
    /// of its worker states it already, or it was made ahead of the
    /// worker's last membership change. A send that states no holding
    /// hands `held` as zero and is counted whole.
    ///
    /// The count beside this one that takes the lease's words counts
    /// the send as one of its own, behind this count's step
    /// ([`Self::taker`]): a line reads the send there, until its end. A
    /// line's read between the two steps reads nothing of the send yet.
    #[cfg(feature = "in-process")]
    #[cold]
    #[inline(never)]
    pub(crate) fn dispatched_ended(
        &self,
        lease: &Lease,
        target: &Target,
        side: Side,
        since_decision_micros: u32,
        present: impl Fn() -> bool,
        held: u32,
    ) {
        self.credits().dispatched(
            lease,
            target,
            side,
            since_decision_micros,
            &present,
            |row, at_micros, size| row.record_ended(at_micros, self.remainder(side, size, held)),
        );
        if let Some(taker) = self.taker(lease) {
            taker.dispatched_holding(lease, target, side, since_decision_micros, present, held);
        }
    }

    /// Counts one send that no lease states ([`Self::sent`]), under a
    /// document whose admission states a line. Such a document issues
    /// every request a lease, so the send is of a placement that a
    /// document with no line made, and no word of a lease ends it. A
    /// count that takes ends keeps it among its rank's ended sends in
    /// the step that takes it, as it keeps a leased send decided ahead
    /// of that push ([`Self::dispatched_ended`]): a line reads nothing
    /// of it. `holding` says that the count takes the send by the share
    /// it states ([`Self::sent_holding`]).
    #[cfg(feature = "in-process")]
    #[cold]
    #[inline(never)]
    pub(crate) fn sent_ended(&self, sent: RankSend, holding: bool, present: impl FnOnce() -> bool) {
        let held = if holding {
            sent.share.held_of(sent.size.tokens())
        } else {
            0
        };
        let ends = self.takes_ends();
        self.credits().sent(sent, present, |row, at_micros, size| {
            let size = self.remainder(Side::Single, size, held);
            if ends {
                row.record_ended(at_micros, size);
            } else {
                row.record(at_micros, size);
            }
        });
    }

    /// One send to `rank`, a worker and a rank of it, ended: the send of
    /// the side `side` under `lease`, whose worker held `held` tokens of
    /// its prompt. The rank's row keeps it among its ended sends where it
    /// still counts the send, by the size the count took of it
    /// ([`RankCredit::send_ended`](super::rank_credit::RankCredit::send_ended)).
    /// An admission's lines read the row's sends less its ended ones
    /// ([`DispatchCreditPass::flying`]). Every other reader reads the
    /// sends alone, as it did: no stage's answer moves. The row is found
    /// in the count's own map, so the end waits for no list's ask, and a
    /// push that hands the rows on hands the ended sends on with them
    /// ([`Self::succeed`]). A rank the count holds no row of ends
    /// nothing. A lease of a generation the count took no end under
    /// ends nothing here ([`Self::ends_from`]): the count beside this
    /// one that took its send hears the end ([`Self::ended_beside`]).
    ///
    /// The count dates a send at its dispatch, at or behind its lease's
    /// issue, and an end knows the issue alone. So a send whose worker's
    /// report was sampled between the two ends nothing here, and counts
    /// to the next report.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn send_ended(&self, rank: (WorkerId, u16), lease: &Lease, side: Side, held: u32) {
        if !self.takes_ends() {
            return;
        }
        if lease.generation < self.ends_since() {
            self.ended_beside(rank, lease, side, held);
            return;
        }
        if let Some(row) = self.credits().tally.load().get(&rank) {
            row.send_ended(self.took(lease, side, held), lease.issued_micros);
        }
    }

    /// [`Self::send_ended`] of a lease this count took no end under:
    /// the count that took its send beside this one hears the end
    /// ([`Self::taker`]). Out of line: a push's own moment.
    #[cfg(feature = "in-process")]
    #[cold]
    #[inline(never)]
    fn ended_beside(&self, rank: (WorkerId, u16), lease: &Lease, side: Side, held: u32) {
        if let Some(taker) = self.taker(lease) {
            taker.send_ended(rank, lease, side, held);
        }
    }

    /// Whether the profile sets a time limit or a report delay on its
    /// sends. The pass a stage's row loop makes over a count with neither
    /// ([`Self::reads_unlimited`]) compares no cutoff and takes no delay
    /// off a sample.
    #[inline(always)]
    pub(crate) fn limited(&self) -> bool {
        self.limited
    }

    /// One row's sends.
    pub fn read(&self, facts: &RequestFacts<'_>, row: &Candidate) -> CreditedDispatches {
        self.pass(facts).of(row)
    }

    /// One pass's reads. The pass loads the tally map once and reads each
    /// row's count when asked. A request clock of zero applies no time limit.
    #[inline]
    pub fn pass<'a>(&'a self, facts: &RequestFacts<'_>) -> DispatchCreditPass<'a> {
        DispatchCreditPass {
            tally: self.credits().tally.load(),
            cutoff: facts.now_micros.saturating_sub(self.ttl_micros),
            delay: self.report_delay_micros,
            credit: PhantomData,
        }
    }

    /// [`Self::pass`] for a count that sets no time limit and no report
    /// delay ([`Self::limited`]): the pass holds the tally map alone, and
    /// neither a cutoff nor a delay is worked out or kept.
    #[inline(always)]
    pub(crate) fn reads_unlimited(&self) -> UnlimitedPass<'_> {
        debug_assert!(!self.limited(), "the count sets no limit and no delay");
        UnlimitedPass {
            tally: self.credits().tally.load(),
            credit: PhantomData,
        }
    }
}

type Tally = RankTable;

/// The instant a read releases a row's sends through, where the row's
/// report was sampled at `sample`, under the report delay `delay` and the
/// time cutoff `cutoff`: the sample less the delay, or the cutoff where
/// that is later. The one place the delay is applied, so every reader of
/// the count follows it, and so does the instant a row's ended sends
/// count behind ([`DispatchCreditPass::flying`]). A sample sooner than
/// the delay behind the clock's start releases through instant zero, as
/// a row without a report does.
#[inline(always)]
fn released_through(sample: u64, delay: u64, cutoff: u64) -> u64 {
    sample.saturating_sub(delay).max(cutoff)
}

/// A pass over a profile's send tally at one request's clock.
pub struct DispatchCreditPass<'a> {
    tally: Guard<Arc<Tally>>,
    cutoff: u64,
    /// The count's report delay, zero where its profile sets none.
    delay: u64,
    credit: PhantomData<&'a DispatchCredit>,
}

impl DispatchCreditPass<'_> {
    /// The instant a row's read releases through, where the row's report
    /// was sampled at `sample`: the sample less the count's report delay,
    /// or the time cutoff where that is later ([`released_through`]).
    #[inline(always)]
    fn through(&self, sample: u64) -> u64 {
        released_through(sample, self.delay, self.cutoff)
    }

    /// Whether the count holds an entry of any row. A row enters at its
    /// first send and leaves with its removal, so a count that holds none
    /// reads zero of every row: a pass that only sums its reads skips
    /// them.
    #[inline(always)]
    pub(crate) fn holds_any(&self) -> bool {
        !self.tally.is_empty()
    }

    /// The sends since the later of the row's sample, less the count's
    /// report delay, and the time cutoff. A row without a report has a
    /// sample instant of zero.
    ///
    /// Inlined into its caller's row loop, so the four numbers come back
    /// in no memory. Where the row holds sends it loads four words, read
    /// or not: a stage that wants the requests and their tokens, stated
    /// or estimated, reads [`Self::counts`], which loads three.
    #[inline(always)]
    pub fn of(&self, row: &Candidate) -> CreditedDispatches {
        self.tally
            .get(&(row.id, row.dp_rank))
            .map_or_else(CreditedDispatches::default, |since| {
                let sample = row.load.map_or(0, |_| row.load_sampled_at_micros);
                let (sent, estimated_tokens) = since.credited_through(self.through(sample));
                // The count of sends of no stated size and their
                // estimates are read apart from the other two: beside a
                // send that lands between the reads the count is held to
                // the sends counted.
                CreditedDispatches {
                    requests: sent.requests,
                    tokens: sent.tokens,
                    unsized_requests: sent.unsized_requests.min(sent.requests),
                    estimated_tokens,
                }
            })
    }

    /// The requests of [`Self::of`] and their tokens, stated or estimated:
    /// what a document's `sent.` terms read. A send that stated no token
    /// count adds the bytes of its text over four. It releases what a
    /// report or the time limit reaches, as [`Self::of`] does, and loads
    /// three words where it releases none: the count of the sends of no
    /// stated size is read only by a release. Inlined into its caller's
    /// row loop.
    #[inline(always)]
    pub fn counts(&self, row: &Candidate) -> DispatchCounts {
        self.tally
            .get(&(row.id, row.dp_rank))
            .map_or_else(DispatchCounts::default, |since| {
                let sample = row.load.map_or(0, |_| row.load_sampled_at_micros);
                since.counts_through(self.through(sample))
            })
    }

    /// [`Self::counts`] less the row's ended sends: the sends in flight,
    /// as an admission's line reads a count that takes ends
    /// ([`DispatchCredit::takes_ends`]). The count's own release runs
    /// first: it starts the ended sends anew where it runs through a
    /// later instant than they count behind
    /// ([`RankCredit::start_ended`](super::rank_credit::RankCredit::start_ended)).
    /// The sends and the ended sends are then read under one lock of
    /// the row, which no end, settle or release crosses
    /// ([`RankCredit::flying_through`](super::rank_credit::RankCredit::flying_through)):
    /// the read takes out no end of a send it does not count.
    /// Neither number reads under zero. Past the row's far bound the
    /// ended sends may stand under zero: the row then holds fewer sends
    /// than are in flight, and the read says the ones in flight.
    #[cfg(feature = "in-process")]
    pub(crate) fn flying(&self, row: &Candidate) -> DispatchCounts {
        let Some(since) = self.tally.get(&(row.id, row.dp_rank)) else {
            return DispatchCounts::default();
        };
        let sample = row.load.map_or(0, |_| row.load_sampled_at_micros);
        let (counts, ended) = since.flying_through(self.through(sample));
        let less = |held: u64, ended: i64| {
            let flying = i128::from(held) - i128::from(ended);
            u64::try_from(flying.max(0)).unwrap_or(u64::MAX)
        };
        let requests = less(u64::from(counts.requests), ended.0);
        DispatchCounts {
            requests: u32::try_from(requests).unwrap_or(u32::MAX),
            tokens: less(counts.tokens, ended.1),
        }
    }

    /// Calls `each` with the instant and the stated prompt tokens of every
    /// send that has an entry of its own: the sends [`Self::of`] counts,
    /// one call a send, but for the older sends that a row past 8,192 has
    /// folded, which keep no instant and no size of their own
    /// ([`DispatchCredit`]). The instant is the one the count dates the send
    /// by: its lease's issue instant plus the time its host reported from
    /// the decision to the dispatch, in microseconds of the engine's
    /// clock. A send of no stated size states no tokens. The sends come
    /// lane by lane as the count keeps them, oldest first within a lane: a
    /// stage that wants one order sorts.
    ///
    /// It releases what a report or the time limit reaches, as
    /// [`Self::of`] does, and holds the row's sends still from that
    /// release until it returns: a send to the row waits and lands behind
    /// the read. So `each` must not read this row through any count that
    /// holds it, report a send or wait, because each may need what the
    /// read holds. A document's count that took over the rows of the one
    /// it follows shares them with it. A stage that asks takes the row's
    /// locks at every read, which a total takes only where it releases.
    pub fn sends(&self, row: &Candidate, each: impl FnMut(u64, u32)) {
        if let Some(since) = self.tally.get(&(row.id, row.dp_rank)) {
            let sample = row.load.map_or(0, |_| row.load_sampled_at_micros);
            since.each_through(self.through(sample), each);
        }
    }
}

/// A pass over a count that sets no time limit and no report delay
/// ([`DispatchCredit::reads_unlimited`]). A row's report alone ends its
/// sends there, so the pass keeps the tally map and nothing else: a profile
/// that sets neither setting stores no cutoff and no delay.
pub(crate) struct UnlimitedPass<'a> {
    tally: Guard<Arc<Tally>>,
    credit: PhantomData<&'a DispatchCredit>,
}

/// The requests, the stated tokens and the count of the sends of no stated
/// size of [`DispatchCreditPass::of`], for a row that holds a report, in
/// the row loop of a stage that prices such a send itself: three loads,
/// and no estimate. Each of a count's two passes answers it by its own
/// rule, and which pass reads is settled once a pass
/// ([`DispatchCredit::limited`]): the pass of a count with no time limit
/// and no report delay compares no cutoff and takes no delay off a sample.
/// The count of sends of no stated size is as its word stands: beside a
/// send that lands between the reads it may differ by that send.
pub(crate) trait ReportedSends {
    fn reported(&self, row: &Candidate) -> SentCredit;
}

impl ReportedSends for DispatchCreditPass<'_> {
    #[inline(always)]
    fn reported(&self, row: &Candidate) -> SentCredit {
        reported_through(&self.tally, row, |sample| self.through(sample))
    }
}

impl ReportedSends for UnlimitedPass<'_> {
    #[inline(always)]
    fn reported(&self, row: &Candidate) -> SentCredit {
        reported_through(&self.tally, row, |sample| sample)
    }
}

/// The sends of a row that holds a report, released through the instant
/// `through` makes of the report's sample.
#[inline(always)]
fn reported_through(
    tally: &Tally,
    row: &Candidate,
    through: impl FnOnce(u64) -> u64,
) -> SentCredit {
    debug_assert!(row.load.is_some(), "the row holds a report");
    tally
        .get(&(row.id, row.dp_rank))
        .map_or_else(SentCredit::default, |since| {
            since.sent_through(through(row.load_sampled_at_micros))
        })
}

#[cfg(test)]
#[path = "../../tests/unit/tracking/dispatch_credit/tests.rs"]
mod tests;
