//! The words an engine hears, and how it tells them to its session table and stages.

#[cfg(feature = "in-process")]
use super::admission::booked::{pool_of, BookingKey};
use super::{Engine, StagePlace, Tells};
#[cfg(feature = "in-process")]
use crate::engine::decision_engine::HeldDecision;
#[cfg(feature = "in-process")]
use crate::engine::view::Session;
#[cfg(feature = "controller")]
use crate::tracking::dispatch_credit::DispatchCredit;
#[cfg(feature = "in-process")]
use crate::tracking::rank_credit::RankSend;
use crate::{
    engine::{
        decision::{Decision, Target},
        sticky_sessions::SessionVerdict,
        view::WorkerId,
    },
    stages::lifecycle::Lifecycle,
    tracking::lease::{
        EventKind, EventSet, Lease, Membership, Outcome, ReleaseReason, Side, Signal,
    },
};

impl Engine {
    /// A dispatch is told counts, then this table, then stages, so a stage's call that unwinds
    /// leaves the table's entry written; every teller of a dispatch keeps that order.
    pub(crate) fn dispatched_table(&self, lease: &Lease, target: &Target, side: Side) {
        let dispatched = match (side, target.pair) {
            (Side::Decode, Some(pair)) => pair.decode_id,
            _ => target.id,
        };
        if lease.session_verdict != SessionVerdict::None {
            let (verdict, at) = (lease.session_verdict, lease.issued_micros);
            self.sessions
                .dispatched(lease.session, verdict, dispatched, at);
        }
    }

    /// The claim is found by the lease's issue instant; the table keeps its low 32 bits, and a
    /// lease issued at zero reaches a claim by its worker alone.
    pub(crate) fn released_table(&self, lease: &Lease, reason: ReleaseReason) {
        if matches!(
            reason,
            ReleaseReason::CommitFailed | ReleaseReason::LateDecision
        ) {
            if let SessionVerdict::Claimed(claimed) = lease.session_verdict {
                let at = lease.issued_micros;
                self.sessions
                    .move_claim(lease.session, claimed, WorkerId(0), at);
            }
        }
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn told_under(
        &self,
        key: Session,
        claimed: Option<WorkerId>,
        at: u64,
        issued: u64,
        first: WorkerId,
    ) {
        self.sessions.told_under(key, claimed, at, issued, first);
    }

    pub(crate) fn released_stages(&self, lease: &Lease, reason: ReleaseReason) {
        let stages = self.stages(self.taking(EventKind::Released));
        tell_released(stages, lease, reason);
    }

    #[inline(always)]
    pub(super) fn taking(&self, kind: EventKind) -> &[StagePlace] {
        self.takers.of(kind)
    }

    #[inline(always)]
    fn stages<'a>(&'a self, takers: &'a [StagePlace]) -> impl Iterator<Item = &'a dyn Lifecycle> {
        takers.iter().map(|place| place.stage(&self.profiles))
    }

    #[inline]
    pub(crate) fn dispatched_sent(
        &self,
        lease: &Lease,
        target: &Target,
        side: Side,
        since_decision_micros: u32,
        present: impl Fn() -> bool,
    ) {
        self.dispatched_held(lease, target, side, since_decision_micros, present, || 0);
    }

    #[inline]
    pub(crate) fn dispatched_held(
        &self,
        lease: &Lease,
        target: &Target,
        side: Side,
        since_decision_micros: u32,
        present: impl Fn() -> bool,
        stated: impl Stated,
    ) {
        if self.sent_credits.is_empty() && !self.tells_load_limits() {
            return;
        }
        if self.one_whole_count {
            let first = &self.sent_credits[0];
            // The flag may be stale to no and never to yes: a yes over another list would tell one
            // count and skip the rest.
            debug_assert!(
                self.sent_credits.len() == 1 && !first.credits_remainder(),
                "one count, and it counts every send whole"
            );
            first.dispatched(lease, target, side, since_decision_micros, present);
        } else {
            self.credit_dispatch(lease, target, side, since_decision_micros, present, stated);
        }
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn decode_issued(
        &self,
        decode: &Lease,
        target: &Target,
        present: impl Fn() -> bool,
    ) {
        self.dispatched_held(decode, target, Side::Decode, 0, present, || 0);
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn decode_issued_booked(
        &self,
        decode: &Lease,
        target: &Target,
        present: impl Fn() -> bool,
        booked: BookingKey,
    ) {
        self.dispatched_held(decode, target, Side::Decode, 0, present, booked);
    }

    /// Any load limit, even a report-only one, sets `ends_sends` so a later push to a send-reading
    /// limit trusts this engine to have ended every send it counted.
    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) fn counts_issued_singles(&self) -> bool {
        !self.sent_credits.is_empty() && !self.ends_sends()
    }

    /// Each count checks its generation cutoff under the row's lock so a call racing behind a
    /// load-limit push's sweep records born ended.
    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) fn single_issued(
        &self,
        lease: &Lease,
        first: &Target,
        present: impl Fn() -> bool,
        stated: impl Stated,
    ) {
        if self.sent_credits.is_empty() {
            return;
        }
        if self.one_whole_count {
            let count = &self.sent_credits[0];
            debug_assert!(
                self.sent_credits.len() == 1 && !count.credits_remainder(),
                "one count, and it counts every send whole"
            );
            count.dispatched_issued(lease, first, Side::Single, present, 0);
        } else {
            self.credit_single_issued(lease, first, present, stated);
        }
    }

    #[cfg(feature = "controller")]
    #[inline(never)]
    fn credit_single_issued(
        &self,
        lease: &Lease,
        first: &Target,
        present: impl Fn() -> bool,
        stated: impl Stated,
    ) {
        let held = if self.tells == Tells::Holding {
            stated.holding()
        } else {
            0
        };
        for credit in &self.sent_credits {
            credit.dispatched_issued(lease, first, Side::Single, &present, held);
        }
    }

    #[inline(never)]
    fn credit_dispatch(
        &self,
        lease: &Lease,
        target: &Target,
        side: Side,
        since_decision_micros: u32,
        present: impl Fn() -> bool,
        stated: impl Stated,
    ) {
        let tells = self.tells;
        if tells == Tells::Holding {
            let held = stated.holding();
            for credit in &self.sent_credits {
                let since = since_decision_micros;
                credit.dispatched_holding(lease, target, side, since, &present, held);
            }
        } else if tells == Tells::Whole {
            for credit in &self.sent_credits {
                credit.dispatched(lease, target, side, since_decision_micros, &present);
            }
        } else {
            #[cfg(feature = "in-process")]
            self.credit_admitted(
                lease,
                target,
                side,
                since_decision_micros,
                &present,
                &stated,
            );
        }
    }

    #[cfg(feature = "in-process")]
    #[inline(never)]
    fn credit_admitted(
        &self,
        lease: &Lease,
        target: &Target,
        side: Side,
        since_decision_micros: u32,
        present: &impl Fn() -> bool,
        stated: &impl Stated,
    ) {
        if self.ends_by_holding() {
            self.credit_admitted_with::<true>(
                lease,
                target,
                side,
                since_decision_micros,
                present,
                stated,
            );
        } else {
            self.credit_admitted_with::<false>(
                lease,
                target,
                side,
                since_decision_micros,
                present,
                stated,
            );
        }
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn credit_admitted_with<const HOLDING: bool>(
        &self,
        lease: &Lease,
        target: &Target,
        side: Side,
        since_decision_micros: u32,
        present: &impl Fn() -> bool,
        stated: &impl Stated,
    ) {
        let since = since_decision_micros;
        let admitted = if self.tells_load_limits() {
            self.admitted.as_deref()
        } else {
            None
        };
        let held = if HOLDING {
            Some(stated.holding())
        } else {
            None
        };
        let told = (self.generation, held.unwrap_or(0));
        let Some(admitted) = admitted else {
            for credit in &self.sent_credits {
                if credit.ahead(lease) {
                    credit.dispatched_from::<true>(told, lease, target, side, since, present);
                } else {
                    credit.dispatched_from::<false>(told, lease, target, side, since, present);
                }
            }
            return;
        };
        let (worker, rank) = counted_on(target, side);
        // A decode worker prefills nothing, so its dispatch counts the whole prompt.
        let part = super::admission::Part {
            tokens: lease.prompt_size(),
            uncached: 0,
            output: 0,
        };
        let held = if HOLDING {
            let whole = side == Side::Decode;
            held.filter(|_| admitted.sized())
                .map(|h| if whole { 0 } else { h })
        } else {
            None
        };
        admitted.dispatch_booked(
            stated.booked(),
            pool_of(side),
            (worker, rank),
            (part, held),
            |writes| {
                #[cfg(test)]
                super::admission::run_the_before_credit_step();
                let mut record = |id, row_id, seq| writes.record(id, row_id, seq);
                if let [only] = self.sent_credits.as_slice() {
                    if only.ahead(lease) {
                        only.dispatched_from_into::<true>(
                            told,
                            lease,
                            target,
                            side,
                            since,
                            present,
                            &mut record,
                        );
                    } else {
                        only.dispatched_from_into::<false>(
                            told,
                            lease,
                            target,
                            side,
                            since,
                            present,
                            &mut record,
                        );
                    }
                } else {
                    self.publish_many_credits(told, lease, target, side, since, present, writes);
                }
                #[cfg(test)]
                super::admission::run_the_after_credit_write_step();
            },
        );
    }

    #[cfg(feature = "in-process")]
    #[cold]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "cold multi-credit dispatch path mirrors credit_admitted"
    )]
    fn publish_many_credits(
        &self,
        told: (u64, u32),
        lease: &Lease,
        target: &Target,
        side: Side,
        since: u32,
        present: &impl Fn() -> bool,
        writes: &mut super::admission::CreditWrites,
    ) {
        let mut record = |id, row_id, seq| writes.record(id, row_id, seq);
        for credit in &self.sent_credits {
            if credit.ahead(lease) {
                credit.dispatched_from_into::<true>(
                    told,
                    lease,
                    target,
                    side,
                    since,
                    present,
                    &mut record,
                );
            } else {
                credit.dispatched_from_into::<false>(
                    told,
                    lease,
                    target,
                    side,
                    since,
                    present,
                    &mut record,
                );
            }
        }
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn dispatched_untold(
        &self,
        lease: &Lease,
        target: &Target,
        side: Side,
        since_decision_micros: u32,
        present: impl Fn() -> bool,
        stated: impl Stated,
    ) {
        if let Some(admitted) = &self.admitted {
            let since = since_decision_micros;
            Self::credit_untold(admitted, lease, target, side, since, &present, &stated);
        }
    }

    #[cfg(feature = "in-process")]
    #[cold]
    #[inline(never)]
    fn credit_untold(
        admitted: &super::admission::Admitted,
        lease: &Lease,
        target: &Target,
        side: Side,
        since_decision_micros: u32,
        present: &impl Fn() -> bool,
        stated: &impl Stated,
    ) {
        let (worker, rank) = counted_on(target, side);
        let part = super::admission::Part {
            tokens: lease.prompt_size(),
            uncached: 0,
            output: 0,
        };
        let held = admitted.sized().then_some(0);
        admitted.dispatch_booked(
            stated.booked(),
            pool_of(side),
            (worker, rank),
            (part, held),
            |writes| {
                admitted.dispatched_untold_into(
                    lease,
                    target,
                    side,
                    since_decision_micros,
                    present,
                    &mut |id, row_id, seq| writes.record(id, row_id, seq),
                );
            },
        );
    }

    #[cfg(feature = "in-process")]
    #[cold]
    #[inline(never)]
    pub(crate) fn untold_ended(&self, lease: &Lease, went: (WorkerId, u16), side: Side) {
        if let Some(admitted) = &self.admitted {
            admitted.untold_ended(lease, went, side);
        }
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn succeed_again(&self, standing: &Engine, list: Option<&Membership<'_>>) {
        if !self.ends_sends() {
            return;
        }
        self.succeed_counts(standing);
        self.succeed_untold(standing);
        let Some(list) = list else {
            return;
        };
        for credit in &self.sent_credits {
            // A count kept is the standing engine's own, and heard each
            // change as it came.
            let mut prior = standing.sent_credits.iter();
            if !prior.any(|stood| std::sync::Arc::ptr_eq(credit, stood)) {
                credit.membership(list);
            }
        }
        // The push's first list reached none of the admissions' own
        // counts: each drops here what stands under an id that is gone.
        if let Some(own) = &self.admitted {
            own.membership(list);
        }
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn succeed_untold(&self, standing: &Engine) {
        if let Some(own) = &self.admitted {
            let stood = standing.admitted.as_deref();
            own.succeed_untold(stood, |count, since| {
                self.ends_behind(standing, count, since);
            });
        }
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn ends_sends(&self) -> bool {
        self.seat_flags & super::ADMISSIONS != 0
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn ends_by_holding(&self) -> bool {
        matches!(self.tells, Tells::EndedHolding | Tells::LoadLimitsHolding)
    }

    #[cfg(feature = "in-process")]
    #[inline(never)]
    pub(crate) fn send_ended(&self, lease: &Lease, went: (WorkerId, u16), side: Side, held: u32) {
        for credit in &self.sent_credits {
            credit.send_ended(self.generation, went, lease, side, held);
        }
        if let Some(admitted) = &self.admitted {
            admitted.ended_on(went);
        }
    }

    /// Profile send counts that track ended requests, paired with this generation's report delay
    /// in microseconds ([`Self::sent_settings`]).
    #[cfg(feature = "controller")]
    pub(crate) fn counting_ended(&self) -> impl Iterator<Item = (&DispatchCredit, u64)> {
        self.sent_credits
            .iter()
            .enumerate()
            .filter_map(|(at, count)| {
                let delay = self
                    .sent_settings(at)
                    .report_delay_ms
                    .map_or(0, |ms| u64::from(ms) * 1_000);
                self.sent_counts_ended_at(at).then_some((&**count, delay))
            })
    }

    #[cfg(feature = "in-process")]
    #[inline(never)]
    pub(crate) fn sent_ended(&self, sent: RankSend) {
        debug_assert!(self.ends_sends(), "an end is told under a load limit alone");
        let held = if self.ends_by_holding() {
            sent.held()
        } else {
            0
        };
        for credit in &self.sent_credits {
            credit.sent_ended(self.generation, sent, held);
        }
        if let Some(admitted) = &self.admitted {
            admitted.ended_on(sent.counted().0);
        }
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn sent(&self, sent: RankSend, present: impl Fn() -> bool) {
        if self.sent_credits.is_empty() && !self.tells_load_limits() {
            return;
        }
        if self.one_whole_count {
            let first = &self.sent_credits[0];
            debug_assert!(
                self.sent_credits.len() == 1 && !first.credits_remainder(),
                "one count, and it counts every send whole"
            );
            first.sent(sent, present);
        } else {
            self.credit_sent(sent, present);
        }
    }

    #[cfg(feature = "in-process")]
    #[inline(never)]
    fn credit_sent(&self, sent: RankSend, present: impl Fn() -> bool) {
        let tells = self.tells;
        if tells == Tells::Holding {
            for credit in &self.sent_credits {
                credit.sent_holding(sent, &present);
            }
        } else if tells == Tells::Whole {
            for credit in &self.sent_credits {
                credit.sent(sent, &present);
            }
        } else {
            self.sent_admitted(sent, &present);
        }
    }

    #[cfg(feature = "in-process")]
    #[inline(never)]
    fn sent_admitted(&self, sent: RankSend, present: &impl Fn() -> bool) {
        let holding = self.ends_by_holding();
        let admitted = if self.tells_load_limits() {
            self.admitted.as_deref()
        } else {
            None
        };
        let Some(admitted) = admitted else {
            for credit in &self.sent_credits {
                credit.sent_from(self.generation, sent, present, holding);
            }
            return;
        };
        let mut writes = super::admission::CreditWrites::default();
        let mut record = |id, row_id, seq| writes.record(id, row_id, seq);
        for credit in &self.sent_credits {
            credit.sent_from_into(self.generation, sent, present, holding, &mut record);
        }
        let after = admitted.restate_epoch();
        let window = writes.window(after);
        let held = holding.then(|| sent.held());
        Self::lines_sent(admitted, sent, held, window);
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn lines_sent(
        admitted: &super::admission::Admitted,
        sent: RankSend,
        held: Option<u32>,
        window: super::admission::CreditWindow<'_>,
    ) {
        let ((worker, rank), tokens) = sent.counted();
        let part = super::admission::Part {
            tokens,
            uncached: 0,
            output: 0,
        };
        let held = held.filter(|_| admitted.sized());
        admitted.sent_credited(worker, rank, part, held, window);
    }

    #[inline(always)]
    pub(crate) fn dispatched_stages(
        &self,
        lease: &Lease,
        target: &Target,
        side: Side,
        since_decision_micros: u32,
    ) {
        let stages = self.stages(self.taking(EventKind::Dispatched));
        tell_dispatched(stages, lease, target, side, since_decision_micros);
    }
}

#[cfg(feature = "in-process")]
#[inline(always)]
fn counted_on(target: &Target, side: Side) -> (WorkerId, u16) {
    match (side, target.pair) {
        (Side::Decode, Some(pair)) => (pair.decode_id, pair.decode_dp_rank),
        _ => (target.id, target.dp_rank),
    }
}

#[inline(always)]
fn tell_released<'p>(
    stages: impl IntoIterator<Item = &'p dyn Lifecycle>,
    lease: &Lease,
    reason: ReleaseReason,
) {
    for stage in stages {
        stage.on_released(lease, reason);
    }
}

#[inline(always)]
fn tell_dispatched<'p>(
    stages: impl IntoIterator<Item = &'p dyn Lifecycle>,
    lease: &Lease,
    target: &Target,
    side: Side,
    since_decision_micros: u32,
) {
    for stage in stages {
        stage.on_dispatched(lease, target, side, since_decision_micros);
    }
}

#[inline(always)]
fn tell_issued<'p>(
    stages: impl IntoIterator<Item = &'p dyn Lifecycle>,
    lease: &Lease,
    decision: &Decision,
) {
    for stage in stages {
        stage.on_decision_issued(lease, decision);
    }
}

#[inline(always)]
fn tell_completed<'p>(
    stages: impl IntoIterator<Item = &'p dyn Lifecycle>,
    lease: &Lease,
    outcome: &Outcome,
) {
    for stage in stages {
        stage.on_completed(lease, outcome);
    }
}

#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Stood<'a> {
    pub(super) engine: &'a Engine,
    /// A profile made under a generation below this one stood. With
    /// none, every profile stood: the engine whole.
    pub(super) below: Option<u64>,
}

#[cfg(feature = "in-process")]
impl<'a> Stood<'a> {
    #[inline]
    fn stages(self, takers: &'a [StagePlace]) -> impl Iterator<Item = &'a dyn Lifecycle> {
        let Self { engine, below } = self;
        takers.iter().filter_map(move |place| {
            if below.is_none_or(|below| engine.born[place.profile()] < below) {
                return Some(place.stage(&engine.profiles));
            }
            engine.heard_on(*place, below?)
        })
    }
}

/// What the teller of a dispatch states of the send's request
/// ([`Engine::dispatched_held`]). Each word is asked once, and only by an
/// engine that reads it: a count that credits a send's remainder asks what
/// the send's worker holds, and an admission's load limits ask for the part the
/// request booked. A closure states the first word alone: its request
/// booked none.
pub(crate) trait Stated {
    fn holding(&self) -> u32;

    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn booked(&self) -> Option<BookingKey> {
        None
    }
}

impl<F: Fn() -> u32> Stated for F {
    #[inline(always)]
    fn holding(&self) -> u32 {
        self()
    }
}

#[cfg(feature = "in-process")]
impl Stated for BookingKey {
    fn holding(&self) -> u32 {
        0
    }
    fn booked(&self) -> Option<BookingKey> {
        Some(*self)
    }
}

#[cfg(feature = "in-process")]
pub(crate) trait Issuing: Copy {
    const BOOKS: bool = false;

    #[inline(always)]
    fn unbooked(self, held: &HeldDecision<'_>, pools: u8) {
        let _ = (held, pools);
    }

    #[inline(always)]
    fn left(self, held: &HeldDecision<'_>) {
        let _ = held;
    }

    fn dispatched_table(self, lease: &Lease, target: &Target, side: Side);

    fn dispatched_stages(self, lease: &Lease, target: &Target, side: Side, since_micros: u32);

    fn released_table(self, lease: &Lease, reason: ReleaseReason);

    fn released_stages(self, lease: &Lease, reason: ReleaseReason);

    fn decision_issued(self, lease: &Lease, decision: &Decision);

    fn completed(self, lease: &Lease, outcome: &Outcome);

    fn takes_completed(self) -> bool;

    #[inline(always)]
    fn released(self, lease: &Lease, reason: ReleaseReason) {
        self.released_table(lease, reason);
        self.released_stages(lease, reason);
    }
}

#[cfg(feature = "in-process")]
impl Issuing for &Engine {
    const BOOKS: bool = true;

    #[inline(always)]
    fn unbooked(self, held: &HeldDecision<'_>, pools: u8) {
        if let Some(admitted) = self.admitted().filter(|admitted| admitted.holds()) {
            admitted.bookings().ended(held, pools);
        }
    }

    #[inline(always)]
    fn left(self, held: &HeldDecision<'_>) {
        if let Some(admitted) = self.admitted().filter(|admitted| admitted.holds()) {
            admitted.bookings().left(held);
        }
    }

    #[inline(always)]
    fn dispatched_table(self, lease: &Lease, target: &Target, side: Side) {
        Engine::dispatched_table(self, lease, target, side);
    }

    #[inline(always)]
    fn dispatched_stages(self, lease: &Lease, target: &Target, side: Side, since_micros: u32) {
        Engine::dispatched_stages(self, lease, target, side, since_micros);
    }

    #[inline(always)]
    fn released_table(self, lease: &Lease, reason: ReleaseReason) {
        Engine::released_table(self, lease, reason);
    }

    #[inline(always)]
    fn released_stages(self, lease: &Lease, reason: ReleaseReason) {
        Engine::released_stages(self, lease, reason);
    }

    #[inline(always)]
    fn decision_issued(self, lease: &Lease, decision: &Decision) {
        self.on_decision_issued(lease, decision);
    }

    #[inline(always)]
    fn completed(self, lease: &Lease, outcome: &Outcome) {
        self.on_completed(lease, outcome);
    }

    #[inline(always)]
    fn takes_completed(self) -> bool {
        !self.taking(EventKind::Completed).is_empty()
    }
}

#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Apart<'a>(pub(crate) &'a Engine);

#[cfg(feature = "in-process")]
impl Issuing for Apart<'_> {
    const BOOKS: bool = true;

    fn unbooked(self, held: &HeldDecision<'_>, pools: u8) {
        <&Engine as Issuing>::unbooked(self.0, held, pools);
    }

    fn left(self, held: &HeldDecision<'_>) {
        <&Engine as Issuing>::left(self.0, held);
    }

    fn dispatched_table(self, lease: &Lease, target: &Target, side: Side) {
        self.0.dispatched_table(lease, target, side);
    }

    fn dispatched_stages(self, lease: &Lease, target: &Target, side: Side, since_micros: u32) {
        self.0.dispatched_stages(lease, target, side, since_micros);
    }

    fn released_table(self, lease: &Lease, reason: ReleaseReason) {
        self.0.released_table(lease, reason);
    }

    fn released_stages(self, lease: &Lease, reason: ReleaseReason) {
        self.0.released_stages(lease, reason);
    }

    fn decision_issued(self, lease: &Lease, decision: &Decision) {
        self.0.on_decision_issued(lease, decision);
    }

    fn completed(self, lease: &Lease, outcome: &Outcome) {
        self.0.on_completed(lease, outcome);
    }

    fn takes_completed(self) -> bool {
        <&Engine as Issuing>::takes_completed(self.0)
    }
}

// The session table is the engine's own, whatever generation a lease is
// of. A word's stages are the ones that take it and whose profile stood.
#[cfg(feature = "in-process")]
impl Issuing for Stood<'_> {
    const BOOKS: bool = true;
    #[inline]
    fn dispatched_table(self, lease: &Lease, target: &Target, side: Side) {
        self.engine.dispatched_table(lease, target, side);
    }

    fn dispatched_stages(self, lease: &Lease, target: &Target, side: Side, since_micros: u32) {
        let stages = self.stages(self.engine.taking(EventKind::Dispatched));
        tell_dispatched(stages, lease, target, side, since_micros);
    }

    #[inline]
    fn released_table(self, lease: &Lease, reason: ReleaseReason) {
        self.engine.released_table(lease, reason);
    }

    fn released_stages(self, lease: &Lease, reason: ReleaseReason) {
        let stages = self.stages(self.engine.taking(EventKind::Released));
        tell_released(stages, lease, reason);
    }

    fn decision_issued(self, lease: &Lease, decision: &Decision) {
        let stages = self.stages(self.engine.taking(EventKind::Issued));
        tell_issued(stages, lease, decision);
    }

    fn completed(self, lease: &Lease, outcome: &Outcome) {
        let stages = self.stages(self.engine.taking(EventKind::Completed));
        tell_completed(stages, lease, outcome);
    }

    #[inline]
    fn takes_completed(self) -> bool {
        !self.engine.taking(EventKind::Completed).is_empty()
    }
}

impl Engine {
    #[cfg(feature = "in-process")]
    pub(crate) fn tell_loads(&self, reports: impl Fn(&mut dyn FnMut(&Signal<'_>))) {
        for keeper in &self.keepers {
            let stage = keeper.stage(&self.profiles);
            reports(&mut |report| stage.on_signal(report));
        }
    }

    /// A host states a told report's values under this word: every stage that keeps reports is told
    /// them, or none is.
    #[cfg(feature = "in-process")]
    pub(crate) fn keepers_read_signals(&self) -> bool {
        self.keepers.iter().any(|keeper| match *keeper {
            StagePlace::Scorer { profile, stage } => {
                let scorer = &self.profiles[profile].scorers[stage];
                scorer.scorer.needs().signal_cells
            }
            StagePlace::Picker { profile } => {
                let picker = &self.profiles[profile].picker;
                picker.needs().signal_cells
            }
        })
    }

    pub(crate) fn membership_stages_at(&self, change: &Membership<'_>, now: &dyn Fn() -> u64) {
        for credit in &self.sent_credits {
            credit.membership_at(change, now);
        }
        #[cfg(feature = "in-process")]
        if let Some(admitted) = &self.admitted {
            admitted.membership(change);
        }
        for profile in &self.profiles {
            for w in &profile.scorers {
                w.scorer.on_membership(change);
            }
            profile.picker.on_membership(change);
        }
    }

    fn membership_sessions(&self, change: &Membership<'_>) {
        match change {
            // The pins of a worker that left stand for the absence's time: its key may be
            // registered again.
            Membership::Removed(worker) => self.sessions.left(*worker),
            Membership::Replaced { old, new } => {
                self.sessions.left(*old);
                self.sessions.returned(*new);
            }
            Membership::Added(worker) => self.sessions.returned(*worker),
            Membership::Snapshot(workers) => self.sessions.returned_all(workers),
            _ => {}
        }
    }

    pub(crate) fn membership_heard_at(&self, change: &Membership<'_>, now: &dyn Fn() -> u64) {
        self.membership_sessions(change);
        self.membership_stages_at(change, now);
    }

    #[cfg(feature = "controller")]
    pub(crate) fn membership_non_keepers_heard_at(
        &self,
        change: &Membership<'_>,
        now: &dyn Fn() -> u64,
    ) {
        self.membership_sessions(change);
        for credit in &self.sent_credits {
            credit.membership_at(change, now);
        }
        if let Some(admitted) = &self.admitted {
            admitted.membership(change);
        }
        for (at, profile) in self.profiles.iter().enumerate() {
            for (stage, w) in profile.scorers.iter().enumerate() {
                if !self
                    .keepers
                    .contains(&StagePlace::Scorer { profile: at, stage })
                {
                    w.scorer.on_membership(change);
                }
            }
            if !self.keepers.contains(&StagePlace::Picker { profile: at }) {
                profile.picker.on_membership(change);
            }
        }
    }

    #[cfg(feature = "controller")]
    pub(crate) fn membership_keepers(&self, change: &Membership<'_>) {
        for keeper in &self.keepers {
            keeper.stage(&self.profiles).on_membership(change);
        }
    }
}

impl Lifecycle for Engine {
    fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
        let stages = self.stages(self.taking(EventKind::Issued));
        tell_issued(stages, lease, decision);
    }

    #[inline(always)]
    fn on_dispatched(
        &self,
        lease: &Lease,
        target: &Target,
        side: Side,
        since_decision_micros: u32,
    ) {
        self.dispatched_sent(lease, target, side, since_decision_micros, || true);
        self.dispatched_table(lease, target, side);
        self.dispatched_stages(lease, target, side, since_decision_micros);
    }

    fn on_completed(&self, lease: &Lease, outcome: &Outcome) {
        let stages = self.stages(self.taking(EventKind::Completed));
        tell_completed(stages, lease, outcome);
    }

    fn on_released(&self, lease: &Lease, reason: ReleaseReason) {
        self.released_table(lease, reason);
        self.released_stages(lease, reason);
    }

    fn on_membership(&self, change: &Membership<'_>) {
        self.membership_heard_at(change, &|| 0);
    }

    fn on_signal(&self, signal: &Signal<'_>) {
        for profile in &self.profiles {
            for w in &profile.scorers {
                w.scorer.on_signal(signal);
            }
            profile.picker.on_signal(signal);
        }
    }

    fn keeps_loads(&self) -> bool {
        !self.keepers.is_empty()
    }

    fn needs_lifecycle(&self) -> bool {
        self.profiles.iter().any(|profile| {
            profile.picker.needs_lifecycle()
                || profile.scorers.iter().any(|w| w.scorer.needs_lifecycle())
        })
    }

    fn hears(&self) -> EventSet {
        self.with_sends(self.hears)
    }
}
