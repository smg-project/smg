//! Dispatches to a candidate since its last report, counted per profile.

#[cfg(feature = "in-process")]
use std::sync::Weak;
use std::{
    marker::PhantomData,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, OnceLock,
    },
};

use arc_swap::Guard;
#[cfg(feature = "in-process")]
use parking_lot::Mutex;

#[cfg(feature = "in-process")]
use crate::tracking::rank_credit::{RankCredit, RankSend};
use crate::{
    engine::{view::WorkerId, Candidate, RequestFacts, Target},
    tracking::{
        rank_credit::{Credits, DispatchCounts, RankRows, RankTable, SendSize, SentCredit},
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
/// them: an unset one is `None`. The last word is no profile's: the count
/// of an admission's load limit says it.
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
    /// does not write the word: every send then counts whole. An
    /// admission's load limit that reads `sent.uncached_tokens` asks a count
    /// under that floor too, whatever the profile writes.
    pub(crate) uncached_floor: Option<u32>,
    /// Whether the count credits a send that states no token count too,
    /// by its text's bytes over four. The count that an admission's load
    /// limit reads `sent.uncached_tokens` from says so, and no profile's
    /// does: a profile's own count leaves such a send whole, for each
    /// reader to price. So the load limit's count stands apart from a
    /// profile's under the same three settings.
    pub(crate) credits_text: bool,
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
/// reads the remainder: `least-load`, the `sent.` terms of `least-cost`
/// and of `has-room`, and a registered stage. `resident-work` keeps a
/// count of its own, where each send counts whole. Two profiles that
/// differ in the word, or in the floor, read two counts.
///
/// An admission's load limit that reads `sent.uncached_tokens` keeps a
/// count of its own under such a floor, apart from a profile's
/// (`SentSettings::credits_text`). A send of no stated size counts there
/// by its text's bytes over four less the tokens held, under the same two
/// bounds: the load limit sizes a request of text by that estimate.
///
/// Where a new document keeps a profile that reads a count, its engine goes
/// on with that count, and the count built for the document's readers
/// follows it (`follow`): the readers kept and the readers built new read
/// one set of entries. Under a document whose admission states a load
/// limit, a count that a load limit reads goes on the same way with a
/// standing count its document leaves behind, under another report delay: a
/// read alone applies the delay, and the count built reads that count's
/// entries by its own. Any other count of a new document takes over the
/// rows' entries of the standing count under the same two settings and
/// shares them with it
/// ([`Engine::succeed`](crate::engine::Engine::succeed)): a send that a
/// read of one releases has left the other count too. A count under two
/// settings no standing count has shares none. A standing count has let go
/// what its own settings ended, so such a count takes a copy of the sends
/// that stand, of each row those of the standing count that holds the most,
/// and its own reads let go what its own settings end.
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
    ends_since: AtomicU64,
    /// The heirs of this count and of each count of its family
    /// ([`Self::copy_told`]): one list, set where the count first takes
    /// a copy or a copy is first taken of it. A word goes on to the
    /// heirs named at the count it was told to ([`Self::forward`]), and
    /// through no count between: one that fell takes nothing with it.
    #[cfg(feature = "in-process")]
    heirs: OnceLock<Arc<Heirs>>,
}

/// The heirs of a count and of the counts that descend from it by
/// copies: the count told, the generation its heir is named under
/// there, and the heir. A word goes on to the heirs named for an
/// engine later than its teller: that engine and each later one tell
/// their own counts themselves. A copy's walk and a word handed on
/// hold the one lock: a word is in a copy's read or is handed to it.
#[cfg(feature = "in-process")]
type Heirs = Mutex<Vec<(Weak<DispatchCredit>, u64, Weak<DispatchCredit>)>>;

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
            ends_since: AtomicU64::new(0),
            #[cfg(feature = "in-process")]
            heirs: OnceLock::new(),
        }
    }

    /// Whether the count credits a send to a holder with its remainder
    /// ([`SentSettings::uncached_floor`]).
    #[inline]
    pub(crate) fn credits_remainder(&self) -> bool {
        self.floor != 0
    }

    /// The least a send to a holder counts, and zero for a count that
    /// counts every send whole: what an admission's load limit sizes a request
    /// by, where it reads this count
    /// ([`left`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn floor(&self) -> u32 {
        self.floor
    }

    /// Whether the underlying tally holds any rank row.
    #[inline(always)]
    pub(crate) fn has_entries(&self) -> bool {
        self.credits().has_entries()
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
    /// The admissions' own count of a later document follows the
    /// standing one the same way (`Admitted::succeed_untold`). There
    /// each engine tells its own count, and a send is told to one
    /// engine: it is counted once, in the one set of entries.
    /// Called once, before a word reaches this count, with a count that
    /// follows none: a count follows one count for its life, and no chain
    /// of them grows.
    ///
    /// The two count a send at one size and let it go by one time limit.
    /// Their report delays may differ where both count each send whole
    /// under no time limit, as a load limit's count that goes on with a count
    /// left behind (`Engine::keep_left`): a read alone applies the delay,
    /// and this count's reads apply its own ([`Self::pass`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn follow(&self, leader: &Arc<Self>) {
        let alike = |count: &Self| (count.ttl_micros, count.floor, count.settings.credits_text);
        debug_assert_eq!(alike(self), alike(leader), "one time limit, one size");
        let delay = self.report_delay_micros == leader.report_delay_micros;
        let whole = self.takes_ends() && self.floor == 0;
        debug_assert!(delay || whole, "one delay, but for a whole count");
        debug_assert!(leader.follows.get().is_none(), "its leader follows none");
        debug_assert!(self.credits.tally.load().is_empty(), "no word yet");
        let set = self.follows.set(Arc::clone(leader));
        debug_assert!(set.is_ok(), "a count follows one count");
    }

    /// The count whose entries this one reads and writes: the count it
    /// follows ([`Self::follow`]), or itself. A count that goes on with
    /// those entries follows that count: no chain of followers grows.
    #[cfg(feature = "in-process")]
    pub(crate) fn leader(self: &Arc<Self>) -> &Arc<Self> {
        self.follows.get().unwrap_or(self)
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
    /// ([`Credits::succeed`]): a row this count lays for such a worker
    /// stands behind the worker's note, as the standing count's would.
    pub(crate) fn succeed(&self, standing: &Self) {
        debug_assert!(!std::ptr::eq(self, standing), "a count kept takes none");
        debug_assert_eq!(self.settings, standing.settings, "one pair of settings");
        debug_assert!(self.follows.get().is_none(), "an engine's own count");
        debug_assert!(standing.follows.get().is_none(), "an engine's own count");
        self.credits.succeed(&standing.credits);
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
    /// In line at its two callers, the road of a document with no
    /// admission and the road of one that turns an admission on: with one
    /// caller a build had it in line, and with two it stood out of line.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn sent_holding(&self, sent: RankSend, present: impl FnOnce() -> bool) {
        let held = sent.held();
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
    /// In line at its two callers, as [`Self::sent_holding`] is: the road
    /// of a document with no admission keeps it in line as it had it with
    /// one caller.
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
    /// worker prefills nothing, and for a send that states no holding. A
    /// send of no stated size counts whole in a profile's count, where
    /// each reader prices it. The count of a load limit's own term takes
    /// it by the same rule over its estimate, and keeps it an estimate
    /// ([`SentSettings::credits_text`]).
    fn remainder(&self, side: Side, size: SendSize, held: u32) -> SendSize {
        let tokens = size.tokens();
        if self.floor == 0 || held == 0 || side == Side::Decode {
            return size;
        }
        if tokens != 0 {
            return SendSize::stated(left(tokens, held, self.floor));
        }
        if self.settings.credits_text {
            return SendSize::estimated(left(size.estimate(), held, self.floor));
        }
        size
    }

    pub(crate) fn membership(&self, change: &Membership<'_>) {
        self.credits().membership(change);
    }

    /// [`Self::membership`] with the engine's clock, `now`, which the
    /// count reads behind its removal ([`Credits::membership_at`]).
    pub(crate) fn membership_at(&self, change: &Membership<'_>, now: &dyn Fn() -> u64) {
        self.credits().membership_at(change, now);
    }

    /// Whether the count takes a send's end ([`Self::send_ended`]): one
    /// under no time limit. A count under a time limit lets a send go
    /// between two reports, by that limit, where nothing starts a row's
    /// ended sends anew: an end there would be taken out of sends the
    /// count holds no more. Its load limits read each send to the limit.
    #[inline]
    pub(crate) fn takes_ends(&self) -> bool {
        self.ttl_micros == u64::MAX
    }

    /// The first generation whose leases' ends the count takes: zero
    /// where it took the end of every send it holds. A thread that
    /// reads a push's generation here reads what that push and each
    /// earlier one stored ahead of it: the mark of a copy taken by
    /// then ([`Self::send_ended`]).
    pub(crate) fn ends_since(&self) -> u64 {
        self.ends_since.load(Ordering::Acquire)
    }

    /// The count takes ends from the generation `since` on, as the
    /// standing count under its settings did: that count itself, or the
    /// one whose rows it took over, whose ended sends came with their
    /// sends.
    #[cfg(feature = "in-process")]
    fn ends_carried(&self, since: u64) {
        self.ends_since.store(since, Ordering::Release);
    }

    /// What the count takes of ends behind a take-over of the standing
    /// counts, under a document that states a load limit. `stood` is the
    /// generation that the standing count under its settings took ends
    /// from, where that count handed this one its rows or hands it each
    /// later word: the count takes ends on from there
    /// ([`Self::ends_carried`]). Any other count takes the ends of the
    /// leases of `generation` and of later ones, and reads every send it
    /// holds as ended ([`Self::ends_from`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn ends_behind(&self, stood: Option<u64>, generation: u64) {
        match stood {
            Some(since) => self.ends_carried(since),
            None => self.ends_from(generation),
        }
    }

    /// The count takes the ends of the leases issued under `generation`
    /// and under later ones, and reads every send it holds as ended
    /// ([`Credits::end_held`]). An engine asks it of a count whose rows
    /// took no end until now, where the standing engine's document
    /// stated no load limit, and of each count whose rows are a copy that no
    /// count tells on ([`Self::copy_told`]). Which of a first load limit's
    /// sends ended is known to nobody, and such a copy misses each word
    /// told to the standing engine behind its read. So the
    /// count's load limits read its sends from here on: they read low by the
    /// sends in flight at the push, until each has ended, and the end of
    /// none of them takes anything. A send under a lease that was
    /// decided ahead of the push and sent behind it joins the ended
    /// sends at its dispatch ([`Self::dispatched_from`]): a load limit reads
    /// nothing of it either. A count under a time limit takes no end,
    /// and keeps nothing of this.
    #[cfg(feature = "in-process")]
    pub(crate) fn ends_from(&self, generation: u64) {
        if self.takes_ends() {
            self.ends_since.store(generation, Ordering::Release);
            self.credits().end_held();
        }
    }

    /// The tokens this count took of the send under `lease` on the side
    /// `side`, where the send's worker held `held` tokens of its prompt:
    /// the size its dispatch recorded, stated or estimated, as a `sent.`
    /// term reads it ([`Self::dispatched_holding`]). A count that credits
    /// a send's remainder took the remainder. An end gives back what its
    /// send put in, and no more.
    #[inline]
    fn took(&self, lease: &Lease, side: Side, held: u32) -> u32 {
        self.remainder(side, SendSize::of(lease), held).read()
    }

    /// Whether a send under `lease` is born ended in this count: the
    /// lease was issued under a generation the count takes no end of
    /// ([`Self::ends_from`]). Such a send was decided ahead of the push
    /// that brought the count's sends under a load limit, and is sent behind
    /// it. Its end takes nothing, so a load limit reads nothing of it, as it
    /// reads nothing of the sends in flight at that push
    /// ([`Self::dispatched_from`]). One compare a send.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn ahead(&self, lease: &Lease) -> bool {
        lease.generation < self.ends_since()
    }

    /// [`Self::dispatched_holding`] under a document that states a load
    /// limit, told by an engine: `told` is that engine's generation and
    /// what the send's worker held of its prompt, and `ENDED` says whether
    /// the send is born ended ([`Self::ahead`]). Where it is, the row that
    /// takes the send keeps it among its ended sends in the same step,
    /// under the lock that holds the send
    /// ([`RankCredit::record_told`](super::rank_credit::RankCredit::record_told)):
    /// no release and no change of membership comes between the two, and
    /// the part joins no other row. A send dated at or before the instant
    /// its row's ended sends count behind adds no part: a report of its
    /// worker states it already, or it was made ahead of the worker's last
    /// membership change. A send that states no holding hands none and is
    /// counted whole.
    ///
    /// Every other send takes its record out of line, as
    /// [`Self::dispatched_holding`] takes it, with the tally's mark
    /// read under the lane's lock
    /// ([`RankCredit::record_marked`](super::rank_credit::RankCredit::record_marked)):
    /// one load and one test a send where no count took a copy of this
    /// one. Where a later engine's count took a copy of the row ahead
    /// of this send, the send is handed on ([`Self::forward`]), and
    /// each heir asks its own cutoff whether the send is born ended
    /// there. Built into its caller, which names `ENDED` in place: the
    /// road of a send born ended is built apart, and what records
    /// every other send is a remainder and one call, built in line.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn dispatched_from<const ENDED: bool>(
        &self,
        told: (u64, u32),
        lease: &Lease,
        target: &Target,
        side: Side,
        since_decision_micros: u32,
        present: &impl Fn() -> bool,
    ) {
        let (teller, held) = told;
        let credits = self.credits();
        let mut laid = None;
        let credit = |row: &RankCredit, at_micros: u64, size: SendSize| {
            let size = self.remainder(side, size, held);
            let copied = if ENDED {
                credits.record_told(row, at_micros, size, || true)
            } else {
                credits.record_marked(row, at_micros, size)
            };
            laid = Some((copied, at_micros, size));
        };
        let since = since_decision_micros;
        let rank = credits.dispatched(lease, target, side, since, present, credit);
        if let Some((copied, at_micros, size)) = laid.filter(|laid| laid.0 > teller) {
            let word = move |heir: &Self, row: &RankCredit| {
                heir.credits
                    .record_told(row, at_micros, size, || heir.ahead(lease))
            };
            self.forward((teller, copied), rank, present(), &word);
        }
    }

    /// [`Self::sent_holding`] under a document that states a load limit, told
    /// by the engine of the generation `teller`: counted by the share
    /// the send states where `holding`, and whole else, and handed on
    /// as a lease's dispatch is ([`Self::dispatched_from`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn sent_from(
        &self,
        teller: u64,
        sent: RankSend,
        present: &impl Fn() -> bool,
        holding: bool,
    ) {
        let held = if holding { sent.held() } else { 0 };
        let size = self.remainder(Side::Single, sent.size, held);
        let word = |count: &Self, row: &RankCredit| {
            count.credits().record_marked(row, sent.at_micros, size)
        };
        let mut copied = 0;
        self.credits()
            .sent(sent, present, |row, _, _| copied = word(self, row));
        if copied > teller {
            self.forward((teller, copied), sent.rank, present(), &word);
        }
    }

    /// Takes `copy`, a count of the engine of `generation`, a copy of
    /// what this count holds, and tells it each word that an older
    /// engine tells this count from here on by a road that names its
    /// teller ([`Credits::copy_told`], [`Self::forward`]). A thread
    /// that entered under the document that stood speaks to that
    /// document's engine to its entry's end, and that engine holds no
    /// count of the next. So the copy misses no send and no end of
    /// such a thread, and its load limit reads the sends in flight across
    /// the push.
    ///
    /// The copy is named an heir of this count, and of each count that
    /// this one is an heir of, under the generation this one is named
    /// by there. So a word told to a count above reaches the copy from
    /// that count itself, whether this one stands or fell. The copy
    /// takes ends from the generation this count takes them from,
    /// ahead of the first word it is handed. The walk holds the heirs'
    /// lock, as a word handed on does: such a word is in the copy's
    /// read, or finds the copy named.
    ///
    /// A count takes a copy once. One asked for again lays nothing, as
    /// a push asks it at its second run (`Engine::succeed_counts`). The
    /// roads of a document with no load limit name no teller and hand nothing
    /// on: its send would be born ended in the copy, which reads the
    /// same without it.
    #[cfg(feature = "in-process")]
    pub(crate) fn copy_told(self: &Arc<Self>, copy: &Arc<Self>, generation: u64) {
        debug_assert!(self.follows.get().is_none(), "an engine's own count");
        debug_assert!(copy.follows.get().is_none(), "an engine's own count");
        let list = self.heirs.get_or_init(Arc::default);
        let mut heirs = list.lock();
        if copy.heirs.set(Arc::clone(list)).is_err() {
            return;
        }
        heirs.retain(|(at, _, heir)| at.strong_count() > 0 && heir.strong_count() > 0);
        let (own, heir) = (Arc::as_ptr(self), Arc::downgrade(copy));
        let above = heirs.iter().filter(|(.., named)| named.as_ptr() == own);
        let above = above.map(|(at, by, _)| (at.clone(), *by, heir.clone()));
        let above: Vec<_> = above.collect();
        heirs.extend(above);
        heirs.push((Arc::downgrade(self), generation, heir));
        copy.ends_carried(self.ends_since());
        self.credits.copy_told(&copy.credits, generation);
    }

    /// Hands a word of the row of `rank` on to the heirs named at this
    /// count ([`Self::copy_told`]): those named for an engine later
    /// than the word's teller, and no later than the mark the word
    /// found on its row, the two generations of `told`. A count made
    /// later read the row behind the word, and holds it. `word` lays
    /// the word on an heir's row, reckoned by that heir's own cutoff.
    /// The mark it answers there is read by nobody: each count that
    /// descends from the heir is named here itself. A send says
    /// whether its row is `listed`, asked ahead of the heirs' lock,
    /// and enters a rank its copy does not know where it is. An end
    /// says no and enters nothing. The lock is held from the first
    /// heir to the last, as a copy's walk holds it. Out of line: a
    /// push's own moment.
    #[cfg(feature = "in-process")]
    #[cold]
    #[inline(never)]
    fn forward(
        &self,
        told: (u64, u64),
        rank: (WorkerId, u16),
        listed: bool,
        word: &dyn Fn(&Self, &RankCredit) -> u64,
    ) {
        let (teller, copied) = told;
        let heirs = self.heirs.get().map(|heirs| heirs.lock());
        for (at, made, heir) in heirs.iter().flat_map(|heirs| heirs.iter()) {
            let missed = std::ptr::eq(at.as_ptr(), self) && teller < *made && *made <= copied;
            if let Some(heir) = heir.upgrade().filter(|_| missed) {
                if let Some(row) = heir.credits.row_told(rank, listed) {
                    word(&heir, &row);
                }
            }
        }
    }

    /// One send to `rank`, a worker and a rank of it, ended: the send of
    /// the side `side` under `lease`, whose worker held `held` tokens of
    /// its prompt. The rank's row keeps it among its ended sends where it
    /// still counts the send, by the size the count took of it
    /// ([`RankCredit::send_ended`](super::rank_credit::RankCredit::send_ended)).
    /// An admission's load limits read the row's sends less its ended ones
    /// ([`DispatchCreditPass::flying`]). Every other reader reads the sends
    /// alone, as it did: no stage's answer moves. The row is found in the
    /// count's own map, so the end waits for no list's ask, and a push that
    /// hands the rows on hands the ended sends on with them
    /// ([`Self::succeed`]). A rank the count holds no row of ends nothing,
    /// and neither does a lease of a generation the count took no end under
    /// ([`Self::ends_from`]). Each count reckons that by its own cutoff,
    /// read under the row's lock. So a count that takes nothing of an end
    /// still hands it on, to an heir that counts the send
    /// ([`Self::forward`]), and an heir whose load limit was stated again
    /// takes nothing of an end this count took. A count that no copy was
    /// taken of hands nothing on, and is asked its cutoff first.
    ///
    /// The count dates a send at its dispatch, at or behind its lease's
    /// issue, and an end knows the issue alone. So a send whose worker's
    /// report was sampled between the two ends nothing here, and counts
    /// to the next report.
    ///
    /// Built into each of its two callers. The end of a send its stages
    /// heard of runs it in line, as it did with that one caller. The
    /// end of a send the admissions' own counts took runs it out of
    /// line, with its caller.
    #[inline(always)]
    pub(crate) fn send_ended(
        &self,
        teller: u64,
        rank: (WorkerId, u16),
        lease: &Lease,
        side: Side,
        held: u32,
    ) {
        let decided = (lease.generation, lease.issued_micros);
        self.ended_under(teller, rank, decided, || self.took(lease, side, held));
    }

    /// [`Self::send_ended`] when the caller knows the worker id but not its DP
    /// rank (direct [`Lifecycle::on_completed`](crate::stages::Lifecycle::on_completed)
    /// on controller and remote hosts): ends the send only when `worker` has a
    /// single rank entry in the tally. Multi-rank DP workers on those hosts
    /// have no `dp_rank` on [`Lease`] or [`Outcome`](crate::tracking::lease::Outcome)
    /// and leave credit cleanup to the next report or cutoff rather than
    /// guessing a rank.
    pub(crate) fn send_ended_worker(
        &self,
        teller: u64,
        worker: WorkerId,
        lease: &Lease,
        side: Side,
        held: u32,
    ) {
        let rank = {
            let tally = self.credits().tally.load();
            let mut found = None;
            for &(id, dp_rank) in tally.keys() {
                if id == worker {
                    if found.is_some() {
                        return;
                    }
                    found = Some((id, dp_rank));
                }
            }
            found
        };
        if let Some(rank) = rank {
            self.send_ended(teller, rank, lease, side, held);
        }
    }

    /// [`Self::send_ended`] for a send that no lease states
    /// ([`Self::sent_from`]): `sent` names the rank, the send's issue and
    /// its size, and `held` what its worker held of its prompt, as its
    /// send stated them. The count took the send under the generation
    /// `teller`, the engine's that tells its end: its placement tells the
    /// end while the document that counted its send stands, and under no
    /// other (`InProcess::sent_ended`).
    #[cfg(feature = "in-process")]
    pub(crate) fn sent_ended(&self, teller: u64, sent: RankSend, held: u32) {
        let took = || self.remainder(Side::Single, sent.size, held).read();
        self.ended_under(teller, sent.rank, (teller, sent.at_micros), took);
    }

    /// The body of an end ([`Self::send_ended`], [`Self::sent_ended`]):
    /// `decided` is the generation the end is reckoned by, a lease's own
    /// or the one that counted a send no lease states, and the instant of
    /// the send's issue. `took` reads the tokens this count took of it,
    /// asked where the count takes the end. Built into each caller.
    #[inline(always)]
    fn ended_under(
        &self,
        teller: u64,
        rank: (WorkerId, u16),
        decided: (u64, u64),
        took: impl FnOnce() -> u32,
    ) {
        let (generation, issued) = decided;
        let credits = self.credits();
        if !self.takes_ends() || (generation < self.ends_since() && credits.unmarked()) {
            return;
        }
        let took = took();
        let takes = move |count: &Self| generation >= count.ends_since();
        let tally = credits.tally.load();
        let copied = tally.get(&rank).map_or(0, |row| {
            credits.send_ended(row, took, issued, || takes(self))
        });
        #[cfg(feature = "in-process")]
        if copied > teller {
            let word = move |heir: &Self, row: &RankCredit| {
                heir.credits.send_ended(row, took, issued, || takes(heir))
            };
            self.forward((teller, copied), rank, false, &word);
        }
        #[cfg(not(feature = "in-process"))]
        let _ = (teller, copied);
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

/// The tokens left to prefill of a prompt of `tokens` whose worker holds
/// `held` of them: the tokens less those, never under `floor` and never
/// over the prompt. The one statement of the credit's rule: a count takes
/// a send by it ([`DispatchCredit::remainder`]), and an admission's load limit
/// that reads `sent.uncached_tokens` sizes a request and a send by it.
#[inline(always)]
pub(crate) fn left(tokens: u32, held: u32, floor: u32) -> u32 {
    tokens.saturating_sub(held).max(floor).min(tokens)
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

    /// [`Self::counts`] less the row's ended sends: the sends in flight, as
    /// an admission's load limit reads a count that takes ends
    /// ([`DispatchCredit::takes_ends`]). The count's own release runs
    /// first: it starts the ended sends anew where it runs through a later
    /// instant than they count behind
    /// ([`RankCredit::start_ended`](super::rank_credit::RankCredit::start_ended)).
    /// The sends and the ended sends are then read under one lock of the
    /// row, which no end, settle or release crosses
    /// ([`RankCredit::flying_through`](super::rank_credit::RankCredit::flying_through)):
    /// the read takes out no end of a send it does not count. Neither
    /// number reads under zero. Past the row's far bound the ended sends
    /// may stand under zero: the row then holds fewer sends than are in
    /// flight, and the read says the ones in flight.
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
/// A pass makes its reads once ahead of the loop
/// ([`DispatchCreditPass::rows`], [`UnlimitedPass::rows`]). The count of
/// sends of no stated size is as its word stands: beside a send that lands
/// between the reads it may differ by that send.
pub(crate) trait ReportedSends {
    fn reported(&self, row: &Candidate) -> SentCredit;

    /// Outstanding (still in-flight) post-sample `(tokens, requests)` for
    /// `row`, subtracting ended sends recorded on this rank since its last
    /// release. Lock-free on the hot path.
    fn outstanding(&self, row: &Candidate, mean_prefill_tokens: u32) -> (u64, u32);

    /// Read-only outstanding `(tokens, requests)` for dispatches made strictly
    /// after `after_micros` (adjusted by any report delay / cutoff of the pass),
    /// without releasing held entries. Used on staggered multi-rank spill paths.
    fn outstanding_after(
        &self,
        row: &Candidate,
        after_micros: u64,
        mean_prefill_tokens: u32,
    ) -> (u64, u32);
}

impl DispatchCreditPass<'_> {
    /// The pass's reads for a stage's row loop, made once ahead of it: the
    /// tally's slots, the cutoff and the delay are taken here, and the loop
    /// loads none of them at a row.
    #[inline(always)]
    pub(crate) fn rows(&self) -> impl ReportedSends + '_ {
        let (delay, cutoff) = (self.delay, self.cutoff);
        RowReads {
            ranks: self.tally.rows(),
            through: move |sample| released_through(sample, delay, cutoff),
        }
    }
}

impl UnlimitedPass<'_> {
    /// [`DispatchCreditPass::rows`] for a count with no time limit and no
    /// report delay: a row's read releases through its report's sample.
    #[inline(always)]
    pub(crate) fn rows(&self) -> impl ReportedSends + '_ {
        RowReads {
            ranks: self.tally.rows(),
            through: |sample| sample,
        }
    }
}

/// One pass's reads of the rows that hold a report: the tally's slots, and
/// the instant a row's read releases through, made of its report's sample.
struct RowReads<'a, T> {
    ranks: RankRows<'a>,
    through: T,
}

impl<T: Fn(u64) -> u64> ReportedSends for RowReads<'_, T> {
    #[inline(always)]
    fn reported(&self, row: &Candidate) -> SentCredit {
        debug_assert!(row.load.is_some(), "the row holds a report");
        self.ranks
            .get(&(row.id, row.dp_rank))
            .map_or_else(SentCredit::default, |since| {
                since.sent_through((self.through)(row.load_sampled_at_micros))
            })
    }

    #[inline(always)]
    fn outstanding(&self, row: &Candidate, mean_prefill_tokens: u32) -> (u64, u32) {
        debug_assert!(row.load.is_some(), "the row holds a report");
        self.ranks
            .get(&(row.id, row.dp_rank))
            .map_or((0, 0), |since| {
                since.flying_sent_through(
                    (self.through)(row.load_sampled_at_micros),
                    mean_prefill_tokens,
                )
            })
    }

    fn outstanding_after(
        &self,
        row: &Candidate,
        after_micros: u64,
        mean_prefill_tokens: u32,
    ) -> (u64, u32) {
        self.ranks
            .get(&(row.id, row.dp_rank))
            .map_or((0, 0), |since| {
                since.outstanding_after_read_only((self.through)(after_micros), mean_prefill_tokens)
            })
    }
}

#[cfg(test)]
#[path = "../../tests/unit/tracking/dispatch_credit/tests.rs"]
mod tests;
