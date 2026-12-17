//! Dispatches to a candidate since its last report, counted per profile.

#[cfg(feature = "in-process")]
use std::sync::{atomic::AtomicU64, Weak};
use std::{
    marker::PhantomData,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, OnceLock,
    },
};

use arc_swap::Guard;
#[cfg(feature = "in-process")]
use parking_lot::Mutex;

#[cfg(any(feature = "in-process", feature = "controller", test))]
use crate::engine::view::WorkerId;
#[cfg(feature = "in-process")]
use crate::tracking::rank_credit::{RankCredit, RankSend};
use crate::{
    engine::{Candidate, RequestFacts, Target},
    tracking::{
        rank_credit::{
            Credits, DispatchCounts, RankRows, RankTable, SendSize, SentCredit,
            MAX_PREFILL_WINDOW_MICROS,
        },
        Lease, Membership, Side,
    },
};

/// Minimum prompt size (tokens) that opens an active prefill window. Tiny
/// prompts below this threshold fold into a single chunked-prefill / decode
/// step without creating head-of-line TTFT stacking.
const MIN_PREFILL_WINDOW_TOKENS: u32 = 256;
/// Fixed per-prefill window base (100 ms): covers launch, KV allocation, and first forward-pass
/// latency on large models while remaining bounded under non-accumulating `fetch_max`.
const BASE_PREFILL_US: u64 = 100_000;
/// Marginal prefill window per 1,024 uncached tokens (5 ms/ktok ~= 205k tok/s).
const US_PER_KTOK: u64 = 5_000;
/// Default prompt tokens assumed when a request states no prompt size.
const FALLBACK_PREFILL_TOKENS: u32 = 1_024;
/// Estimated active prefill window (microseconds) for a prompt of `prompt_tokens`
/// when the worker already holds `held` cached tokens. Applies the unsized
/// [`FALLBACK_PREFILL_TOKENS`] default before subtracting `held` so a known full
/// cache hit (`held >= prompt_tokens`) produces `0` instead of the fallback window.
/// Returns `0` for uncached remainders below [`MIN_PREFILL_WINDOW_TOKENS`].
#[inline]
pub(crate) const fn prefill_duration_micros(prompt_tokens: u32, held: u32) -> u64 {
    let prompt = if prompt_tokens == 0 {
        FALLBACK_PREFILL_TOKENS
    } else {
        prompt_tokens
    };
    let uncached = prompt.saturating_sub(held);
    if uncached < MIN_PREFILL_WINDOW_TOKENS {
        return 0;
    }
    BASE_PREFILL_US.saturating_add((uncached as u64).saturating_mul(US_PER_KTOK) >> 10)
}

/// Anchor instant for a dispatch's prefill window: `lease.issued_micros` plus
/// `since_decision_micros`, bounded above by `ceiling` (`u64::MAX` for trusted
/// local hosts; controller receipt time for wire frames). Returns `0` when the
/// lease carries no clock.
#[inline(always)]
fn prefill_dispatch_at(lease: &Lease, since_decision_micros: u32, ceiling: u64) -> u64 {
    if lease.issued_micros == 0 {
        return 0;
    }
    lease
        .issued_micros
        .saturating_add(u64::from(since_decision_micros))
        .min(ceiling)
}

/// What the deciding host sent a row that no report of the row reflects.
/// The type is open to further numbers: code outside the crate reads its
/// fields, and matches them with `..`. A reader that prices a send of no stated size by its text
/// is to ask for each request's size ([`Needs::prompt_size`](crate::document::Needs::prompt_size)):
/// where no stage asks, a host that can send a request on without reading its prompt may state no
/// bytes of its text.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct CreditedDispatches {
    /// The number of sends.
    pub requests: u32,
    /// Prompt tokens the sends stated (none for an unsized send). Under `spill.uncached_credit` a
    /// send to a worker its decision says holds part of the prompt adds what is left to prefill.
    pub tokens: u64,
    /// How many of the sends stated no size. A reader that prices such a
    /// send chooses the price: `least-load` takes its mean prefill.
    pub unsized_requests: u32,
    /// The estimates of the sends that stated no token count, summed: each its text's bytes over
    /// four, none for no text. A reader that prices them by their text adds this to `tokens`.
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
    /// The least a send to a holder counts under `spill.uncached_credit: true` or a load limit on
    /// `sent.uncached_tokens`: `least-load`'s mean prefill, its default without one. `None`: whole.
    pub(crate) uncached_floor: Option<u32>,
    /// Whether a send of no stated token count is credited by its text's bytes over four: only in a
    /// load limit's `sent.uncached_tokens` count; a profile's count leaves it whole for readers.
    pub(crate) credits_text: bool,
}

/// A profile's count of what its host sent each row since the row's last report (under a standalone
/// controller, from every gateway through it). Profiles of a document with equal `SentSettings`
/// read one count. Under `spill.uncached_credit` every reader reads a send at what its worker still
/// has to prefill, never under the profile's floor or over the prompt
/// ([`Pick::overlap`](crate::engine::Pick::overlap)); a decode's send, one stating no holding and,
/// in a profile's count, an unsized one count whole. A new document's count follows (`follow`),
/// takes over or copies a standing one ([`Engine::succeed`](crate::engine::Engine::succeed)).
///
/// # Invariants
/// - A send enters at its dispatch, but a pair's decode where its side's issue is told (with its
///   prefill at the pair's first decision, or at its decode call): pairs decided meanwhile read it.
/// - A decode that stood chosen, or was sent to another target than its pick's first, enters at its
///   dispatch; one issued and never sent counts until its row's next report or the time limit.
/// - A report sampled at least the report delay after a send ends it, as do the time limit and the
///   row's removal; a report or the time limit ends a send only at a read.
/// - Past 8,192 entries a row keeps its newest sends an entry each and folds the older into one or
///   two folds, each dated at its newest send, whose sends end together (so may count longer).
/// - A row whose folds hold 49,152 sends folds no more: where it would fold, it lets go the oldest
///   sends outside its folds, down to 8,192 of them.
#[derive(Debug)]
pub struct DispatchCredit {
    /// The rows' entries of this count's own: what every word of it reads
    /// and writes, unless it follows another count ([`Self::credits`]).
    credits: Credits,
    /// The standing count whose entries every word of this one reads and writes (`Self::follow`).
    /// Unset for a count an engine holds as its own.
    follows: OnceLock<Arc<DispatchCredit>>,
    /// The profile's time limit, `u64::MAX` where it sets none: no clock
    /// reaches a cutoff that far back.
    ttl_micros: u64,
    /// The profile's report delay: a report ends the sends made this long before its sample, or
    /// longer. Zero where the profile sets none.
    report_delay_micros: u64,
    /// Whether the profile sets either of the two: what a pass asks once
    /// ([`Self::limited`]).
    limited: bool,
    /// The least a send to a holder counts where the count credits a remainder (one token at the
    /// least); zero where it counts every send whole.
    floor: u32,
    /// Whether at least one `least-load` stage reads this count's active prefill window.
    tracks_prefill: AtomicBool,
    /// The settings as the document writes them: a later profile of the document under equal ones
    /// reads this count, and a later document's count under them takes its entries over.
    pub(crate) settings: SentSettings,
    /// The first generation whose leases' ends the count takes ([`Self::send_ended`]): zero for a
    /// count that took the end of every send it holds ([`Self::ends_from`] moves it).
    #[cfg(feature = "in-process")]
    ends_since: AtomicU64,
    /// The heirs of this count's family, one list set at the first copy it takes or is taken of
    /// ([`Self::copy_told`]); a word reaches those named at the count told it ([`Self::forward`]).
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
            tracks_prefill: AtomicBool::new(false),
            settings,
            #[cfg(feature = "in-process")]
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

    /// Mark this count as backing a `least-load` scorer so dispatches book
    /// active prefill windows onto it (counts read only by `avoid-sent` or
    /// admissions skip cache-holding reads and prefill bookkeeping).
    #[inline]
    pub(crate) fn enable_prefill_window(&self) {
        self.tracks_prefill.store(true, Ordering::Relaxed);
        #[cfg(feature = "in-process")]
        if let Some(leader) = self.follows.get() {
            leader.enable_prefill_window();
        }
    }

    /// Whether a `least-load` stage reads active prefill windows from this count.
    #[inline(always)]
    pub(crate) fn tracks_prefill(&self) -> bool {
        self.tracks_prefill.load(Ordering::Relaxed)
    }

    /// The least a send to a holder counts, and zero for a count that
    /// counts every send whole: what an admission's load limit sizes a request
    /// by, where it reads this count
    /// ([`left`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn floor(&self) -> u32 {
        self.floor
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

    /// This count reads and writes `leader`'s entries from here on. Where the standing engine holds
    /// a count under the same settings, the engine goes on with it and the new document's count
    /// follows it, so readers built new and readers kept read one set of entries. The engine tells
    /// the count it goes on with and no count that follows: a send is counted once. The admissions'
    /// own count of a later document follows the standing one the same way
    /// (`Admitted::succeed_untold`). Called once, before a word reaches this count, with a count
    /// that follows none: no chain of followers grows.
    ///
    /// The two count a send at one size and let it go by one time limit. Their report delays may
    /// differ only where both count each send whole under no time limit (`Engine::keep_left`): a
    /// read alone applies the delay, and this count's reads apply its own ([`Self::pass`]).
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
        if self.tracks_prefill() {
            leader.enable_prefill_window();
        }
    }

    /// The count whose entries this one reads and writes: the count it
    /// follows ([`Self::follow`]), or itself. A count that goes on with
    /// those entries follows that count: no chain of followers grows.
    #[cfg(feature = "in-process")]
    pub(crate) fn leader(self: &Arc<Self>) -> &Arc<Self> {
        self.follows.get().unwrap_or(self)
    }

    /// Takes over the rows' entries `standing` holds, a count under the same settings: the map as
    /// it stands, so both counts credit and release the same entries, and each enters a rank the
    /// other never saw in a map of its own. Neither count follows another; an engine alone calls
    /// this. The notes of the workers the standing count's membership changes named come first
    /// ([`Credits::succeed`]): a row this count lays for such a worker stands behind its note.
    ///
    /// A count an engine kept (`Engine::keep_from`) is the standing one itself and takes nothing
    /// over: stored over itself, its map would lose a rank another thread entered meanwhile. So the
    /// call is left to an engine that keeps nothing: one of a build without the engine over worker
    /// lists, and one made in code.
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
    /// ([`Credits::copy_fullest_under`]). The count shares no entry
    /// with them: a read of it releases its own alone, and it starts
    /// empty where no count stands. An engine alone calls this, with its
    /// own count and a standing engine's own.
    pub(crate) fn copy_fullest(&self, standing: &[Arc<Self>]) {
        debug_assert!(self.follows.get().is_none(), "an engine's own count");
        let rows = standing.iter().map(|count| {
            debug_assert!(count.follows.get().is_none(), "an engine's own count");
            &count.credits
        });
        self.credits.copy_fullest_under(self.ttl_micros, rows);
    }

    /// The profile's configured send TTL in microseconds (`u64::MAX` when unset).
    #[inline(always)]
    pub(crate) fn ttl_micros(&self) -> u64 {
        self.ttl_micros
    }

    /// Raw prefill window duration (bounded only by [`MAX_PREFILL_WINDOW_MICROS`]),
    /// or `0` when this count does not track prefill windows or the uncached
    /// remainder is below [`MIN_PREFILL_WINDOW_TOKENS`].
    #[inline(always)]
    pub(crate) fn prefill_raw_duration(&self, prompt_tokens: u32, held: u32) -> u64 {
        if !self.tracks_prefill() {
            return 0;
        }
        prefill_duration_micros(prompt_tokens, held).min(MAX_PREFILL_WINDOW_MICROS)
    }

    #[inline(always)]
    fn prefill_booking(
        &self,
        prefill_at: u64,
        prompt_tokens: u32,
        held: u32,
    ) -> Option<(u64, u64, u64)> {
        if prefill_at == 0 {
            return None;
        }
        let raw_dur = self.prefill_raw_duration(prompt_tokens, held);
        (raw_dur != 0).then_some((prefill_at, raw_dur, self.ttl_micros))
    }

    /// Book committed active prefill window onto `rank` starting from `at_micros`.
    #[cfg(test)]
    #[inline]
    pub(crate) fn book_prefill(
        &self,
        rank: (WorkerId, u16),
        at_micros: u64,
        prompt_tokens: u32,
        held: u32,
        present: impl FnOnce() -> bool,
    ) {
        let raw_dur = self.prefill_raw_duration(prompt_tokens, held);
        if at_micros == 0 || raw_dur == 0 {
            return;
        }
        self.credits()
            .book_prefill(rank, at_micros, raw_dur, self.ttl_micros, present);
    }

    /// Record a provisional prefill window for controller lease `lease_id` on `rank`.
    #[cfg(any(feature = "controller", test))]
    #[inline]
    pub(crate) fn reserve_prefill(
        &self,
        rank: (WorkerId, u16),
        lease_id: u64,
        at_micros: u64,
        prompt_tokens: u32,
        held: u32,
        present: impl FnOnce() -> bool,
    ) {
        let raw_dur = self.prefill_raw_duration(prompt_tokens, held);
        if at_micros == 0 || raw_dur == 0 {
            return;
        }
        self.credits().reserve_prefill(
            rank,
            lease_id,
            at_micros,
            raw_dur,
            self.ttl_micros,
            present,
        );
    }

    /// Retire the provisional prefill reservation for controller lease `lease_id` on `rank`.
    #[cfg(any(feature = "controller", test))]
    #[inline]
    pub(crate) fn retire_prefill(&self, rank: (WorkerId, u16), lease_id: u64) {
        self.credits()
            .retire_prefill(rank, lease_id, self.ttl_micros);
    }

    /// Counts one send whole and books its active prefill window onto non-decode ranks using
    /// `prefill_held` cached tokens to size the uncached portion.
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "inlined hot-path dispatch helper avoiding wrapper struct overhead"
    )]
    pub(crate) fn dispatched_whole(
        &self,
        lease: &Lease,
        target: &Target,
        side: Side,
        since_decision_micros: u32,
        present: impl FnOnce() -> bool,
        prefill_held: u32,
        prefill_ceiling: u64,
    ) {
        let prefill_at = if side == Side::Decode || !self.tracks_prefill() {
            0
        } else {
            prefill_dispatch_at(lease, since_decision_micros, prefill_ceiling)
        };
        self.credits().dispatched(
            lease,
            target,
            side,
            since_decision_micros,
            present,
            |since, at_micros, size| {
                let prefill = self.prefill_booking(prefill_at, size.read(), prefill_held);
                since.record_prefill(at_micros, size, prefill);
            },
        );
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
        self.dispatched_whole(
            lease,
            target,
            side,
            since_decision_micros,
            present,
            0,
            u64::MAX,
        );
    }

    /// Counts one send that no lease states: the send of a placement that
    /// owes it under no lease
    /// ([`Placement::sent`](super::Placement::sent)). It enters the count
    /// by the function a lease's dispatch enters it by ([`Credits::sent`]),
    /// and `present` is asked as [`Self::dispatched`] asks it.
    #[cfg(feature = "in-process")]
    pub(crate) fn sent(&self, sent: RankSend, present: impl FnOnce() -> bool) {
        let held = sent.held();
        self.credits()
            .sent(sent, present, |since, at_micros, size| {
                let prefill = self.prefill_booking(at_micros, size.read(), held);
                since.record_prefill(at_micros, size, prefill);
            });
    }

    /// [`Self::sent`] by the share the send states of what its worker holds, as
    /// [`Self::dispatched_holding_capped`] counts a lease's dispatch: a count that credits a remainder
    /// counts what is left to prefill ([`Self::remainder`]), any other counts it whole. The engine
    /// tells an owed send this way to each of its counts where one of them credits a remainder: the
    /// count in force at the send may be a later document's than the one that decided. Always
    /// inlined: with its second caller a build left it out of line.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn sent_holding(&self, sent: RankSend, present: impl FnOnce() -> bool) {
        let held = sent.held();
        self.credits()
            .sent(sent, present, |since, at_micros, size| {
                let prefill = self.prefill_booking(at_micros, size.read(), held);
                since.record_prefill(at_micros, self.remainder(Side::Single, size, held), prefill);
            });
    }

    /// Counts one send whose worker holds `held` tokens of its prompt, by its decision's statement.
    /// A count that credits a remainder ([`Self::credits_remainder`]) counts what is left to
    /// prefill ([`Self::remainder`]); any other counts it whole, as [`Self::dispatched`] does. The
    /// engine tells a send this way where one of its counts credits a remainder, and never under a
    /// document that writes no such profile. Always inlined, as `Self::sent_holding` is.
    #[cfg(all(feature = "in-process", test))]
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
        self.dispatched_holding_capped(
            lease,
            target,
            side,
            since_decision_micros,
            present,
            held,
            u64::MAX,
        );
    }

    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "inlined hot-path dispatch helper avoiding wrapper struct overhead"
    )]
    pub(crate) fn dispatched_holding_capped(
        &self,
        lease: &Lease,
        target: &Target,
        side: Side,
        since_decision_micros: u32,
        present: impl FnOnce() -> bool,
        held: u32,
        prefill_ceiling: u64,
    ) {
        let prefill_at = if side == Side::Decode || !self.tracks_prefill() {
            0
        } else {
            prefill_dispatch_at(lease, since_decision_micros, prefill_ceiling)
        };
        self.credits().dispatched(
            lease,
            target,
            side,
            since_decision_micros,
            present,
            |since, at_micros, size| {
                let prefill = self.prefill_booking(prefill_at, size.read(), held);
                since.record_prefill(at_micros, self.remainder(side, size, held), prefill);
            },
        );
    }

    /// The size a send counts at where its worker holds `held` tokens of the prompt: its stated
    /// tokens less `held`, never under the count's floor or over those tokens ([`left`]). Whole
    /// under no floor, for a decode's send (a decode worker prefills nothing), for one stating no
    /// holding and for one of no stated size, except in a count that credits text
    /// ([`SentSettings::credits_text`]): that takes [`left`] of its estimate, kept an estimate.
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
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn takes_ends(&self) -> bool {
        self.ttl_micros == u64::MAX
    }

    /// The first generation whose leases' ends the count takes: zero
    /// where it took the end of every send it holds. A thread that
    /// reads a push's generation here reads what that push and each
    /// earlier one stored ahead of it: the mark of a copy taken by
    /// then ([`Self::send_ended`]).
    #[cfg(feature = "in-process")]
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

    /// The count takes the ends of the leases issued under `generation` and later ones, and reads
    /// every send it holds as ended ([`Credits::end_held`]). An engine asks it of a count whose
    /// rows took no end until now, where the standing engine's document stated no load limit, and
    /// of each count whose rows are a copy that no count tells on ([`Self::copy_told`]): which of a
    /// first load limit's sends ended is known to nobody, and such a copy misses each word told to
    /// the standing engine behind its read. So the count's load limits read low by the sends in
    /// flight at the push until each has ended, and the end of none of them takes anything. A send
    /// decided ahead of the push and sent behind it joins the ended sends at its dispatch
    /// ([`Self::dispatched_from`]): a load limit reads nothing of it either. A count under a time
    /// limit takes no end, and keeps nothing of this.
    #[cfg(feature = "in-process")]
    pub(crate) fn ends_from(&self, generation: u64) {
        if self.takes_ends() {
            self.ends_since.store(generation, Ordering::Release);
            self.credits().end_held();
        }
    }

    /// The tokens this count took of the send under `lease` on `side`, whose worker held `held`
    /// tokens of its prompt: the size its dispatch recorded, stated or estimated, as a `sent.` term
    /// reads it, and the remainder where the count credits one ([`Self::dispatched_holding_capped`]). An
    /// end gives back what its send put in, and no more.
    #[cfg(feature = "in-process")]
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

    /// [`Self::dispatched_holding_capped`] under a document that states a load limit, told by an engine:
    /// `told` is that engine's generation and what the send's worker held of its prompt, and
    /// `ENDED` says whether the send is born ended ([`Self::ahead`]). Where it is, the row keeps it
    /// among its ended sends in the same step, under the lock that holds the send
    /// ([`RankCredit::record_told_with_prefill`]): no release or membership change comes between, and the part
    /// joins no other row. A send dated at or before the instant its row's ended sends count behind
    /// adds no part: a report states it already, or it predates the worker's last membership
    /// change. Every other send records out of line with the tally's mark read under the lane's
    /// lock ([`RankCredit::record_marked_with_prefill`]). Where a later engine's count copied the row ahead of
    /// this send, the send is handed on ([`Self::forward`]) and each heir asks its own cutoff
    /// whether it is born ended there. Always inlined: its caller names `ENDED` in place, so a send
    /// born ended is built apart.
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
        self.dispatched_from_capped::<ENDED>(
            told,
            lease,
            target,
            side,
            since_decision_micros,
            present,
            u64::MAX,
        );
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "inlined hot-path dispatch helper avoiding wrapper struct overhead"
    )]
    pub(crate) fn dispatched_from_capped<const ENDED: bool>(
        &self,
        told: (u64, u32),
        lease: &Lease,
        target: &Target,
        side: Side,
        since_decision_micros: u32,
        present: &impl Fn() -> bool,
        prefill_ceiling: u64,
    ) {
        let (teller, held) = told;
        let credits = self.credits();
        let prefill_at = if side == Side::Decode {
            0
        } else {
            prefill_dispatch_at(lease, since_decision_micros, prefill_ceiling)
        };
        let mut laid = None;
        let credit = |row: &RankCredit, at_micros: u64, raw_size: SendSize| {
            let prompt_tokens = raw_size.read();
            let prefill = self.prefill_booking(prefill_at, prompt_tokens, held);
            let size = self.remainder(side, raw_size, held);
            let copied = if ENDED {
                credits.record_told(row, at_micros, size, prefill, || true)
            } else {
                credits.record_marked(row, at_micros, size, prefill)
            };
            laid = Some((copied, at_micros, size, prompt_tokens));
        };
        let since = since_decision_micros;
        let rank = credits.dispatched(lease, target, side, since, present, credit);
        if let Some((copied, at_micros, size, prompt_tokens)) = laid.filter(|laid| laid.0 > teller)
        {
            let word = move |heir: &Self, row: &RankCredit| {
                let prefill = heir.prefill_booking(prefill_at, prompt_tokens, held);
                heir.credits
                    .record_told(row, at_micros, size, prefill, || heir.ahead(lease))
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
        let prompt_tokens = sent.size.read();
        let prefill_held = sent.held();
        let word = |count: &Self, row: &RankCredit| {
            let prefill = count.prefill_booking(sent.at_micros, prompt_tokens, prefill_held);
            count
                .credits()
                .record_marked(row, sent.at_micros, size, prefill)
        };
        let mut copied = 0;
        self.credits()
            .sent(sent, present, |row, _, _| copied = word(self, row));
        if copied > teller {
            self.forward((teller, copied), sent.rank, present(), &word);
        }
    }

    /// Takes `copy`, a count of the engine of `generation`, a copy of what this count holds, and
    /// tells it each word an older engine tells this count from here on by a road that names its
    /// teller ([`Credits::copy_told_under`], [`Self::forward`]). A thread that entered under the standing
    /// document speaks to that document's engine to its entry's end, so the copy misses no send and
    /// no end of such a thread. Roads of a document with no load limit name no teller and hand
    /// nothing on: the copy would read their sends as born ended anyway. The copy is named an heir
    /// of this count and of each count this one is an heir of, under the generation this one is
    /// named by there, so a word told above reaches it whether this one stands or fell. It takes
    /// ends from where this count takes them, ahead of its first word. The walk holds the heirs'
    /// lock, as a word handed on does: such a word is in the copy's read or finds the copy named. A
    /// count takes a copy once; asked again (`Engine::succeed_counts`), it lays nothing.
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
        self.credits
            .copy_told_under(&copy.credits, generation, copy.ttl_micros);
    }

    /// Hands a word of `rank`'s row to the heirs named at this count ([`Self::copy_told`]) for an
    /// engine later than the word's teller and no later than the row's mark (`told`): a count made
    /// later read the row behind the word. `word` lays it by the heir's own cutoff; its mark is
    /// read by nobody, as each heir's descendants are named here. A send enters a rank the heir
    /// lacks if `listed` (asked before the heirs' lock, held throughout); an end does not.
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

    /// One send to `rank` ended: the send on `side` under `lease`, whose worker held `held` tokens
    /// of its prompt. The row keeps it among its ended sends where it still counts the send, at the
    /// size the count took
    /// ([`RankCredit::send_ended`](super::rank_credit::RankCredit::send_ended)), which only an
    /// admission's load limits read ([`DispatchCreditPass::flying`]). A rank with no row here ends
    /// nothing, nor does a lease of a generation the count took no end under ([`Self::ends_from`]).
    /// Each count reckons that by its own cutoff under the row's lock, so a count that takes
    /// nothing of an end still hands it on to an heir that counts the send ([`Self::forward`]). A
    /// push that hands the rows on hands their ended sends with them ([`Self::succeed`]). A send is
    /// dated at its dispatch, at or after its lease's issue, and an end knows the issue alone: a
    /// send whose worker's report was sampled between the two ends nothing here and counts to the
    /// next report. Always inlined: with its second caller a build left it out of line.
    #[cfg(feature = "in-process")]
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
    #[cfg(feature = "in-process")]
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
        if copied > teller {
            let word = move |heir: &Self, row: &RankCredit| {
                heir.credits.send_ended(row, took, issued, || takes(heir))
            };
            self.forward((teller, copied), rank, false, &word);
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
    ///
    /// Two stages of a decision read under the same row sample and clock. With the same
    /// membership their reads can still differ: a send can land between them, a send to a row
    /// whose folds are full can let sends go, and another read can release sends. The later read
    /// has the newer count.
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

/// The instant a read releases a row's sends through, where its report was sampled at `sample`:
/// the sample less `delay` (zero if the delay is longer), or `cutoff` where that is later. The one
/// place the delay is applied, so every reader of the count follows it, and so does the instant a
/// row's ended sends count behind (`DispatchCreditPass::flying`).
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
                // Sends of no stated size and their estimates are read apart from the other two:
                // if a send lands between the reads, their count is held to the sends counted.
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

    /// [`Self::counts`] less the row's ended sends: the sends in flight, as an admission's load
    /// limit reads a count that takes ends ([`DispatchCredit::takes_ends`]). The count's own
    /// release runs first: it starts the ended sends anew where it runs through a later instant
    /// than they count behind
    /// ([`RankCredit::start_ended`](super::rank_credit::RankCredit::start_ended)). The sends and
    /// the ended sends are then read under one lock of the row, which no end, settle or release
    /// crosses ([`RankCredit::flying_through`](super::rank_credit::RankCredit::flying_through)):
    /// the read takes out no end of a send it does not count. Neither number reads under zero.
    /// Past the row's far bound the ended sends may stand under zero: the row then holds fewer
    /// sends than are in flight, and the read says the ones in flight.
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

    /// Calls `each` with the instant and the stated prompt tokens of every send that has an entry
    /// of its own: the sends [`Self::of`] counts, one call a send, but for the older sends a row
    /// past 8,192 has folded ([`DispatchCredit`]). The instant is the one the count dates the send
    /// by: its lease's issue instant plus the time its host reported from decision to dispatch, in
    /// microseconds of the engine's clock. A send of no stated size states no tokens. Sends come
    /// lane by lane, oldest first within a lane: a stage that wants one order sorts.
    ///
    /// It releases what a report or the time limit reaches, as [`Self::of`] does, and holds the
    /// row's sends still until it returns: a send to the row waits and lands behind the read. So
    /// `each` must not read this row through any count that holds it (one that took over its rows
    /// shares them), report a send or wait. A stage that asks takes the row's locks at every read,
    /// which a total takes only where it releases.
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

/// The requests, the stated tokens and the count of the sends of no stated size of
/// [`DispatchCreditPass::of`], for a row that holds a report, in the row loop of a stage that
/// prices such a send itself: three loads, and no estimate. Each of a count's two passes answers
/// it by its own rule, and which pass reads is settled once a pass ([`DispatchCredit::limited`]).
/// A pass makes its reads once ahead of the loop ([`DispatchCreditPass::rows`],
/// [`UnlimitedPass::rows`]). The count of sends of no stated size may differ by a send that lands
/// between the reads.
pub(crate) trait ReportedSends {
    fn reported(&self, row: &Candidate) -> SentCredit;

    /// [`Self::reported`] together with the rank's active prefill completion
    /// instant (`0` when none) from the same row lookup, so non-decode rows
    /// read it without a second lookup and decode rows never load it.
    fn reported_with_prefill(&self, row: &Candidate) -> (SentCredit, u64);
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
    fn reported_with_prefill(&self, row: &Candidate) -> (SentCredit, u64) {
        debug_assert!(row.load.is_some(), "the row holds a report");
        self.ranks.get(&(row.id, row.dp_rank)).map_or_else(
            || (SentCredit::default(), 0),
            |since| {
                (
                    since.sent_through((self.through)(row.load_sampled_at_micros)),
                    since.prefill_done_micros(),
                )
            },
        )
    }
}

#[cfg(test)]
#[path = "../../tests/unit/tracking/dispatch_credit/tests.rs"]
mod tests;
