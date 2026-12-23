#[cfg(feature = "in-process")]
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Weak,
};
use std::{
    marker::PhantomData,
    sync::{Arc, OnceLock},
};

#[cfg(feature = "in-process")]
use arc_swap::ArcSwapOption;
use arc_swap::Guard;
#[cfg(feature = "in-process")]
use parking_lot::Mutex;
#[cfg(feature = "in-process")]
use rustc_hash::FxHashMap;

#[cfg(feature = "in-process")]
use crate::engine::view::WorkerId;
#[cfg(feature = "in-process")]
use crate::tracking::rank_credit::RankSend;
#[cfg(all(test, feature = "in-process"))]
use crate::tracking::rank_credit::SentCredit;
use crate::{
    engine::{Candidate, RequestFacts, Target},
    tracking::{
        rank_credit::{Credits, DispatchCounts, RankCredit, RankRows, RankTable, SendSize},
        Lease, Membership, Side,
    },
};

/// What the deciding host sent a row that no report of the row reflects.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct CreditedDispatches {
    pub requests: u32,
    pub tokens: u64,
    pub unsized_requests: u32,
    /// Summed over the sends of no stated size: each its text's bytes over four, none for no text.
    pub estimated_tokens: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SentSettings {
    pub(crate) ttl_ms: Option<u32>,
    pub(crate) report_delay_ms: Option<u32>,
    pub(crate) uncached_floor: Option<u32>,
    pub(crate) credits_text: bool,
}

/// A profile's count of what its host sent each row since the row's last report; profiles of a
/// document with equal `SentSettings` read one count. A send enters at its dispatch, but a pair's
/// decode where its side's issue is told.
#[derive(Debug)]
pub struct DispatchCredit {
    credits: Credits,
    follows: OnceLock<Arc<DispatchCredit>>,
    /// `u64::MAX` where the profile sets no time limit: no clock reaches a cutoff that far back.
    ttl_micros: u64,
    pub(crate) report_delay_micros: u64,
    limited: bool,
    floor: u32,
    /// The settings as the document writes them: a later profile of the document under equal ones
    /// reads this count, and a later document's count under them takes its entries over.
    pub(crate) settings: SentSettings,
    /// Set once at profile build before `keep_from`; read per generation by `Engine`.
    #[cfg(feature = "in-process")]
    counts_ended: OnceLock<()>,
    /// The first generation whose leases' ends the count takes ([`Self::send_ended`]): zero for a
    /// count that took the end of every send it holds ([`Self::ends_from`] moves it).
    #[cfg(feature = "in-process")]
    ends_since: AtomicU64,
    #[cfg(feature = "in-process")]
    heirs: OnceLock<Arc<Heirs>>,
    #[cfg(feature = "in-process")]
    provenance: ArcSwapOption<Provenance>,
}

#[cfg(feature = "in-process")]
type Heirs = Mutex<Vec<(Weak<DispatchCredit>, u64, Weak<DispatchCredit>)>>;

#[cfg(feature = "in-process")]
type CopiedAncestors = FxHashMap<(u64, (WorkerId, u16), u64), (u64, Weak<DispatchCredit>)>;

#[cfg(feature = "in-process")]
#[derive(Debug, Default)]
struct Provenance {
    shared: Vec<(u64, Option<Weak<DispatchCredit>>)>,
    copied: CopiedAncestors,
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
            counts_ended: OnceLock::new(),
            #[cfg(feature = "in-process")]
            ends_since: AtomicU64::new(0),
            #[cfg(feature = "in-process")]
            heirs: OnceLock::new(),
            #[cfg(feature = "in-process")]
            provenance: ArcSwapOption::const_empty(),
        }
    }

    #[inline]
    pub(crate) fn credits_remainder(&self) -> bool {
        self.floor != 0
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn floor(&self) -> u32 {
        self.floor
    }

    #[inline(always)]
    pub(crate) fn credits(&self) -> &Credits {
        match self.follows.get() {
            Some(leader) => &leader.credits,
            None => &self.credits,
        }
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn credits_id(&self) -> u64 {
        self.credits().id()
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn leader_ref(&self) -> &Self {
        self.follows.get().map_or(self, Arc::as_ref)
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn shared_seq(
        &self,
        seq_of: impl Fn(u64) -> Option<(u64, u64)>,
    ) -> Option<(u64, u64)> {
        if let Some(seq) = seq_of(self.credits_id()) {
            return Some(seq);
        }
        let prov = self.leader_ref().provenance.load();
        let prov = prov.as_deref()?;
        for (id, weak) in &prov.shared {
            if weak.as_ref().is_none_or(|w| w.strong_count() > 0) {
                if let Some(seq) = seq_of(*id) {
                    return Some(seq);
                }
            }
        }
        None
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn copied_covers(
        &self,
        rank: (WorkerId, u16),
        first: Option<(u64, u64, u64)>,
        rest: &[(u64, u64, u64)],
    ) -> bool {
        let prov = self.leader_ref().provenance.load();
        let Some(prov) = prov.as_deref() else {
            return false;
        };
        if prov.copied.is_empty() {
            return false;
        }
        for (id, row_id, seq) in first.into_iter().chain(rest.iter().copied()) {
            if row_id == 0 {
                continue;
            }
            if let Some((copied_seq, weak)) = prov.copied.get(&(id, rank, row_id)) {
                if *copied_seq >= seq && weak.strong_count() > 0 {
                    return true;
                }
            }
        }
        false
    }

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

    #[cfg(feature = "in-process")]
    pub(crate) fn count_ended(&self) {
        debug_assert!(
            self.follows.get().is_none(),
            "marked before the count follows"
        );
        self.counts_ended.get_or_init(|| ());
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn counts_ended(&self) -> bool {
        self.counts_ended.get().is_some()
    }

    #[cfg(feature = "controller")]
    pub(crate) fn reported(
        &self,
        rank: (WorkerId, u16),
        publication: u64,
        sampled: impl FnOnce() -> u64,
        delay: (u64, u64),
        told_micros: u64,
    ) {
        if let Some(row) = self.credits().tally.load().get(&rank) {
            row.count_behind(publication, sampled, delay, told_micros);
        }
    }

    #[cfg(feature = "controller")]
    pub(crate) fn completed(
        &self,
        rank: (WorkerId, u16),
        (sent, ended): (u64, u64),
        delay: (u64, u64),
        latest: Option<(u64, u64)>,
        sampled: impl FnOnce() -> u64,
    ) {
        if let Some(row) = self.credits().tally.load().get(&rank) {
            if let Some((publication, told)) = latest {
                row.count_behind(publication, sampled, delay, told);
            }
            row.completed(sent, ended);
        }
    }

    /// The count whose entries this one reads and writes: the count it
    /// follows ([`Self::follow`]), or itself. A count that goes on with
    /// those entries follows that count: no chain of followers grows.
    #[cfg(feature = "in-process")]
    pub(crate) fn leader(self: &Arc<Self>) -> &Arc<Self> {
        self.follows.get().unwrap_or(self)
    }

    /// A count an engine kept is the standing one itself and takes nothing over: stored over
    /// itself, its map would lose a rank another thread entered meanwhile.
    #[cfg(any(test, not(feature = "in-process")))]
    pub(crate) fn succeed(&self, standing: &Self) {
        self.succeed_from(
            standing,
            #[cfg(feature = "in-process")]
            None,
        );
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn succeed_arc(&self, standing: &Arc<Self>) {
        self.succeed_from(standing, Some(Arc::downgrade(standing.leader())));
    }

    fn succeed_from(
        &self,
        standing: &Self,
        #[cfg(feature = "in-process")] keep: Option<Weak<Self>>,
    ) {
        debug_assert!(!std::ptr::eq(self, standing), "a count kept takes none");
        debug_assert_eq!(self.settings, standing.settings, "one pair of settings");
        debug_assert!(self.follows.get().is_none(), "an engine's own count");
        debug_assert!(standing.follows.get().is_none(), "an engine's own count");
        #[cfg(feature = "in-process")]
        {
            let mut shared = vec![(standing.credits_id(), keep)];
            let mut copied = FxHashMap::default();
            if let Some(prev) = standing.leader_ref().provenance.load().as_deref() {
                for (id, weak) in &prev.shared {
                    if weak.as_ref().is_none_or(|w| w.strong_count() > 0)
                        && !shared.iter().any(|(cur, _)| cur == id)
                    {
                        shared.push((*id, weak.clone()));
                    }
                }
                for (key, (seq, weak)) in &prev.copied {
                    if weak.strong_count() > 0 {
                        copied.insert(*key, (*seq, Weak::clone(weak)));
                    }
                }
            }
            self.provenance
                .store(Some(Arc::new(Provenance { shared, copied })));
        }
        self.credits.succeed(&standing.credits);
    }

    #[cfg(feature = "in-process")]
    fn record_copied_provenance<'a>(
        &self,
        sources: impl IntoIterator<Item = ((WorkerId, u16), &'a Arc<Self>, (u64, u64))>,
    ) {
        let mut copied = CopiedAncestors::default();
        let mut insert = |key, seq: u64, weak: &Weak<Self>| {
            if seq == 0 || weak.strong_count() == 0 {
                return;
            }
            copied
                .entry(key)
                .and_modify(|(cur, _)| *cur = (*cur).max(seq))
                .or_insert_with(|| (seq, Weak::clone(weak)));
        };
        for (rank, source, (row_id, seq)) in sources {
            let src = source.leader();
            let src_weak = Arc::downgrade(src);
            if row_id != 0 {
                insert((src.credits_id(), rank, row_id), seq, &src_weak);
            }
            if let Some(src_prov) = src.provenance.load().as_deref() {
                if row_id != 0 {
                    for (sid, sw) in &src_prov.shared {
                        let w = sw.as_ref().unwrap_or(&src_weak);
                        insert((*sid, rank, row_id), seq, w);
                    }
                }
                for (&(aid, r, arow), (cseq, aw)) in &src_prov.copied {
                    if r == rank {
                        insert((aid, rank, arow), *cseq, aw);
                    }
                }
            }
        }
        self.provenance.store((!copied.is_empty()).then(|| {
            Arc::new(Provenance {
                shared: Vec::new(),
                copied,
            })
        }));
    }

    pub(crate) fn copy_fullest(&self, standing: &[Arc<Self>]) {
        debug_assert!(self.follows.get().is_none(), "an engine's own count");
        let rows = standing.iter().map(|count| {
            debug_assert!(count.follows.get().is_none(), "an engine's own count");
            &count.credits
        });
        #[cfg(feature = "in-process")]
        {
            let winners = self.credits.copy_fullest_tracked(rows);
            self.record_copied_provenance(
                winners
                    .into_iter()
                    .map(|(rank, idx, seq)| (rank, &standing[idx], seq)),
            );
        }
        #[cfg(not(feature = "in-process"))]
        self.credits.copy_fullest(rows);
    }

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

    #[cfg(feature = "in-process")]
    pub(crate) fn sent(&self, sent: RankSend, present: impl FnOnce() -> bool) {
        self.credits()
            .sent(sent, present, |since, at_micros, size| {
                since.record(at_micros, size);
            });
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn sent_holding(&self, sent: RankSend, present: impl FnOnce() -> bool) {
        let held = sent.held();
        self.credits()
            .sent(sent, present, |since, at_micros, size| {
                since.record(at_micros, self.remainder(Side::Single, size, held));
            });
    }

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

    #[cfg(feature = "controller")]
    #[inline(always)]
    pub(crate) fn dispatched_issued(
        &self,
        lease: &Lease,
        target: &Target,
        side: Side,
        present: impl FnOnce() -> bool,
        held: u32,
    ) {
        self.credits()
            .dispatched(lease, target, side, 0, present, |row, at_micros, size| {
                row.record_ahead(at_micros, self.remainder(side, size, held), || {
                    self.ahead(lease)
                });
            });
    }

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

    pub(crate) fn membership_at(&self, change: &Membership<'_>, now: &dyn Fn() -> u64) {
        self.credits().membership_at(change, now);
    }

    /// A count under a time limit lets a send go by that limit, so an end there would be taken out
    /// of sends the count holds no more.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn takes_ends(&self) -> bool {
        self.ttl_micros == u64::MAX
    }

    /// A thread that reads a push's generation here reads what that push and each earlier one
    /// stored ahead of it.
    #[cfg(feature = "in-process")]
    pub(crate) fn ends_since(&self) -> u64 {
        self.ends_since.load(Ordering::Acquire)
    }

    #[cfg(feature = "in-process")]
    fn ends_carried(&self, since: u64) {
        self.ends_since.store(since, Ordering::Release);
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn ends_behind(&self, stood: Option<u64>, generation: u64) {
        match stood {
            Some(since) => self.ends_carried(since),
            None => self.ends_from(generation),
        }
    }

    /// The count's load limits read low by the sends in flight at the push until each has ended,
    /// and the end of none of them takes anything.
    #[cfg(feature = "in-process")]
    pub(crate) fn ends_from(&self, generation: u64) {
        if self.takes_ends() {
            self.ends_since.store(generation, Ordering::Release);
            self.credits().end_held();
        }
    }

    #[cfg(feature = "in-process")]
    #[inline]
    fn took(&self, lease: &Lease, side: Side, held: u32) -> u32 {
        self.remainder(side, SendSize::of(lease), held).read()
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn ahead(&self, lease: &Lease) -> bool {
        lease.generation < self.ends_since()
    }

    /// Where the send is born ended, the row keeps it among its ended sends in the same step, under
    /// the lock that holds the send: no release or membership change comes between.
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
            let mut word = |heir: &Self, row: &RankCredit| {
                heir.credits
                    .record_told(row, at_micros, size, || heir.ahead(lease))
            };
            self.forward((teller, copied), rank, present(), &mut word);
        }
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "dispatched_from plus write-sequence recorder"
    )]
    pub(crate) fn dispatched_from_into<const ENDED: bool>(
        &self,
        told: (u64, u32),
        lease: &Lease,
        target: &Target,
        side: Side,
        since_decision_micros: u32,
        present: &impl Fn() -> bool,
        on_write: &mut impl FnMut(u64, u64, u64),
    ) {
        let (teller, held) = told;
        let credits = self.credits();
        let mut laid = (0_u64, 0_u64, 0_u64);
        let credit = |row: &RankCredit, at_micros: u64, size: SendSize| {
            let size = self.remainder(side, size, held);
            let (copied, seq) = if ENDED {
                credits.record_told_seq(row, at_micros, size, || true)
            } else {
                credits.record_marked_seq(row, at_micros, size)
            };
            laid = (copied, row.row_id(), seq);
        };
        let since = since_decision_micros;
        let rank = credits.dispatched(lease, target, side, since, present, credit);
        let (copied, row_id, seq) = laid;
        if row_id != 0 {
            on_write(credits.id(), row_id, seq);
            if copied > teller {
                let at_micros = lease.issued_micros + u64::from(since);
                let size = self.remainder(side, SendSize::of(lease), held);
                let mut word = |heir: &Self, row: &RankCredit| {
                    let (copied, seq) = heir
                        .credits
                        .record_told_seq(row, at_micros, size, || heir.ahead(lease));
                    on_write(heir.credits.id(), row.row_id(), seq);
                    copied
                };
                self.forward((teller, copied), rank, present(), &mut word);
            }
        }
    }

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
        let mut copied = 0;
        self.credits().sent(sent, present, |row, _, _| {
            copied = self.credits().record_marked(row, sent.at_micros, size);
        });
        if copied > teller {
            let mut word = |heir: &Self, row: &RankCredit| {
                heir.credits.record_marked(row, sent.at_micros, size)
            };
            self.forward((teller, copied), sent.rank, present(), &mut word);
        }
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn sent_from_into(
        &self,
        teller: u64,
        sent: RankSend,
        present: &impl Fn() -> bool,
        holding: bool,
        on_write: &mut impl FnMut(u64, u64, u64),
    ) {
        let held = if holding { sent.held() } else { 0 };
        let size = self.remainder(Side::Single, sent.size, held);
        let mut laid = (0_u64, 0_u64, 0_u64);
        self.credits().sent(sent, present, |row, _, _| {
            let (copied, seq) = self.credits().record_marked_seq(row, sent.at_micros, size);
            laid = (copied, row.row_id(), seq);
        });
        let (copied, row_id, seq) = laid;
        if row_id != 0 {
            on_write(self.credits().id(), row_id, seq);
            if copied > teller {
                let mut word = |heir: &Self, row: &RankCredit| {
                    let (copied, seq) = heir.credits.record_marked_seq(row, sent.at_micros, size);
                    on_write(heir.credits.id(), row.row_id(), seq);
                    copied
                };
                self.forward((teller, copied), sent.rank, present(), &mut word);
            }
        }
    }

    /// The walk holds the heirs' lock, as a word handed on does: such a word is in the copy's read
    /// or finds the copy named.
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
        let copied_ranks = self.credits.copy_told(&copy.credits, generation);
        copy.record_copied_provenance(
            copied_ranks
                .into_iter()
                .map(|(rank, seq)| (rank, self, seq)),
        );
    }

    /// `listed` is asked before the heirs' lock, which is held throughout.
    #[cfg(feature = "in-process")]
    #[cold]
    #[inline(never)]
    fn forward(
        &self,
        told: (u64, u64),
        rank: (WorkerId, u16),
        listed: bool,
        word: &mut dyn FnMut(&Self, &RankCredit) -> u64,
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

    /// An end knows the lease's issue alone: a send whose worker's report was sampled between issue
    /// and dispatch ends nothing here and counts to the next report.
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

    #[cfg(feature = "in-process")]
    pub(crate) fn sent_ended(&self, teller: u64, sent: RankSend, held: u32) {
        let took = || self.remainder(Side::Single, sent.size, held).read();
        self.ended_under(teller, sent.rank, (teller, sent.at_micros), took);
    }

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
            let mut word = move |heir: &Self, row: &RankCredit| {
                heir.credits.send_ended(row, took, issued, || takes(heir))
            };
            self.forward((teller, copied), rank, false, &mut word);
        }
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn flying_live(
        &self,
        (id, first, ranks): (WorkerId, u16, u16),
        at: Option<u64>,
    ) -> Option<(f64, f64, bool)> {
        let max = at.map_or(u64::MAX, |at| at.saturating_sub(self.report_delay_micros));
        let tally = self.credits().tally.load();
        let (mut reqs, mut toks, mut saw) = (0.0, 0.0, false);
        for rank in first..first.saturating_add(ranks) {
            if let Some(row) = tally.get(&(id, rank)) {
                let (r, t) = row.flying_live(max)?;
                (reqs, toks, saw) = (reqs + f64::from(r), toks + t as f64, true);
            }
        }
        Some((reqs, toks, saw))
    }
    #[inline(always)]
    pub(crate) fn limited(&self) -> bool {
        self.limited
    }

    /// What the host sent `row` that its reports do not yet show, read at the request's clock.
    pub fn read(&self, facts: &RequestFacts<'_>, row: &Candidate) -> CreditedDispatches {
        self.pass(facts).of(row)
    }

    /// A request clock of zero applies no time limit.
    #[inline]
    pub fn pass<'a>(&'a self, facts: &RequestFacts<'_>) -> DispatchCreditPass<'a> {
        DispatchCreditPass {
            tally: self.credits().tally.load(),
            cutoff: facts.now_micros.saturating_sub(self.ttl_micros),
            delay: self.report_delay_micros,
            credit: PhantomData,
        }
    }

    #[inline(always)]
    pub(crate) fn reads_unlimited(&self) -> UnlimitedPass<'_> {
        debug_assert!(!self.limited(), "the count sets no limit and no delay");
        UnlimitedPass {
            tally: self.credits().tally.load(),
            credit: PhantomData,
        }
    }
}

#[inline(always)]
pub(crate) fn left(tokens: u32, held: u32, floor: u32) -> u32 {
    tokens.saturating_sub(held).max(floor).min(tokens)
}

type Tally = RankTable;

#[inline(always)]
fn released_through(sample: u64, delay: u64, cutoff: u64) -> u64 {
    sample.saturating_sub(delay).max(cutoff)
}

/// A pass over a profile's send tally at one request's clock.
pub struct DispatchCreditPass<'a> {
    tally: Guard<Arc<Tally>>,
    cutoff: u64,
    delay: u64,
    credit: PhantomData<&'a DispatchCredit>,
}

impl DispatchCreditPass<'_> {
    #[inline(always)]
    fn through(&self, sample: u64) -> u64 {
        released_through(sample, self.delay, self.cutoff)
    }

    #[inline(always)]
    pub(crate) fn holds_any(&self) -> bool {
        !self.tally.is_empty()
    }

    /// The sends since the later of the row's sample, less the count's report delay, and the time
    /// cutoff.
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

    /// The requests of [`Self::of`] and their tokens, stated or estimated: what a document's
    /// `sent.` terms read.
    #[inline(always)]
    pub fn counts(&self, row: &Candidate) -> DispatchCounts {
        self.tally
            .get(&(row.id, row.dp_rank))
            .map_or_else(DispatchCounts::default, |since| {
                let sample = row.load.map_or(0, |_| row.load_sampled_at_micros);
                since.counts_through(self.through(sample))
            })
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn counts_with_seq(&self, row: &Candidate) -> (DispatchCounts, (u64, u64)) {
        self.tally.get(&(row.id, row.dp_rank)).map_or_else(
            || (DispatchCounts::default(), (0, 0)),
            |since| {
                let sample = row.load.map_or(0, |_| row.load_sampled_at_micros);
                since.counts_through_with_seq(self.through(sample))
            },
        )
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn flying_counts(counts: DispatchCounts, ended: (i64, i64)) -> DispatchCounts {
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

    /// Past the row's far bound the ended sends may stand under zero: the row then holds fewer
    /// sends than are in flight.
    #[cfg(all(test, feature = "in-process"))]
    pub(crate) fn flying(&self, row: &Candidate) -> DispatchCounts {
        let Some(since) = self.tally.get(&(row.id, row.dp_rank)) else {
            return DispatchCounts::default();
        };
        let sample = row.load.map_or(0, |_| row.load_sampled_at_micros);
        let (counts, ended) = since.flying_through(self.through(sample));
        Self::flying_counts(counts, ended)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn flying_with_seq(&self, row: &Candidate) -> (DispatchCounts, (u64, u64)) {
        let Some(since) = self.tally.get(&(row.id, row.dp_rank)) else {
            return (DispatchCounts::default(), (0, 0));
        };
        let sample = row.load.map_or(0, |_| row.load_sampled_at_micros);
        let (counts, ended, seq) = since.flying_through_with_seq(self.through(sample));
        (Self::flying_counts(counts, ended), seq)
    }

    /// Calls `each` with the instant and the stated prompt tokens of every send that has an entry
    /// of its own: the sends [`Self::of`] counts, one call a send, but for the older sends a row
    /// past 8,192 entries has folded. The instant is the one the count dates the send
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
    #[cfg(all(test, feature = "in-process"))]
    fn reported(&self, row: &Candidate) -> SentCredit;

    fn entry(&self, row: &Candidate) -> Option<(&RankCredit, u64)>;
}

impl DispatchCreditPass<'_> {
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
    #[inline(always)]
    pub(crate) fn rows(&self) -> impl ReportedSends + '_ {
        RowReads {
            ranks: self.tally.rows(),
            through: |sample| sample,
        }
    }
}

struct RowReads<'a, T> {
    ranks: RankRows<'a>,
    through: T,
}

impl<T: Fn(u64) -> u64> ReportedSends for RowReads<'_, T> {
    #[cfg(all(test, feature = "in-process"))]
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
    fn entry(&self, row: &Candidate) -> Option<(&RankCredit, u64)> {
        let since = self.ranks.get(&(row.id, row.dp_rank))?;
        Some((since, (self.through)(row.load_sampled_at_micros)))
    }
}

#[cfg(test)]
#[path = "../../tests/unit/tracking/dispatch_credit/tests.rs"]
mod tests;
