//! The words an engine hears, and how it tells them to its session table and stages.
//!
//! The engine implements [`Lifecycle`] itself, and its own entries tell a word whole:
//! - an issue and an end: the stages that take them ([`Takers`]), in the engine's order;
//! - a dispatch ([`Lifecycle::on_dispatched`]): the tallies of sends, the session table, then
//!   the stages that take it;
//! - a release ([`Lifecycle::on_released`]): the session table, then the stages;
//! - a change of membership ([`Lifecycle::on_membership`]): the session table, then the
//!   stages' part ([`Engine::membership_stages_at`]: the tallies of sends and each profile's
//!   scorers and picker);
//! - a signal: each profile's scorers and picker.
//!
//! Each part is a function of its own: a host may tell a word part by part, and a change of
//! membership's stages' part alone.
//!
//! Under `in-process`, the trait `Issuing` names what hears a lease's words at the engine that
//! issued it: the engine whole (the engine itself, `Apart` for it on a road out of line, or a
//! `Stood` under no generation's bound), or a `Stood` of what a later engine kept of the
//! stages of the lease's generation. Only the engine itself and `Apart` hear where a booking
//! on an admission's load limits ends. A host's load reports are told under that feature too,
//! to the stages that keep a number of them (`Engine::tell_loads`).
//!
//! A child of the framework module because it reads that module's private items: the engine's
//! fields, `with_sends` and `heard_on`, [`StagePlace`] and its methods, and the method `of` of
//! [`Takers`].

#[cfg(feature = "in-process")]
use super::admission::booked::pool_of;
// `Takers` is named only by doc links of this module.
#[cfg(doc)]
use super::Takers;
use super::{Engine, StagePlace, Tells};
#[cfg(feature = "in-process")]
use crate::engine::decision_engine::HeldDecision;
#[cfg(feature = "in-process")]
use crate::engine::view::Session;
// `DispatchCredit` is named only by doc links of this module.
#[cfg(doc)]
use crate::tracking::dispatch_credit::DispatchCredit;
#[cfg(any(feature = "in-process", feature = "controller"))]
use crate::tracking::rank_credit::RankCredit;
#[cfg(feature = "in-process")]
use crate::tracking::rank_credit::RankSend;
// `Needs` and `SessionTable` are named only by doc links of this module,
// on functions under `in-process`.
#[cfg(all(doc, feature = "in-process"))]
use crate::{document::spec::Needs, engine::sticky_sessions::SessionTable};
use crate::{
    engine::{
        decision::{Decision, Target},
        sticky_sessions::SessionVerdict,
        view::WorkerId,
    },
    stages::lifecycle::Lifecycle,
    tracking::{
        lease::{EventKind, EventSet, Lease, Membership, Outcome, ReleaseReason, Side, Signal},
        rank_credit::CompletionSlot,
    },
};

impl Engine {
    /// The session table's part of a dispatch ([`Lifecycle::on_dispatched`]): the
    /// session pin follows the dispatched worker of the side, the decode
    /// of a pair target on the decode side and the target itself
    /// otherwise. A dispatch is told in parts: the counts of sends, this
    /// table, then the stages ([`Self::dispatched_stages`]), so a stage's
    /// call that unwinds leaves the table's entry written. Every teller of
    /// a dispatch keeps that order, the trait's own entry among them.
    ///
    /// The table is handed the instant the lease was issued under
    /// ([`Lease::issued_micros`]). A dispatch elsewhere withdraws the claim
    /// that lease's decision made, and no later decision's claim on the
    /// same worker.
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

    /// The session table's part of a release ([`Lifecycle::on_released`]), told ahead of the
    /// stages' part ([`Self::released_stages`]). A pair's release word tells the table each side
    /// it ends ahead of that word's stages (`lease_events`).
    ///
    /// Two reasons take the decision's claim back, where no dispatch confirmed it: a commit that
    /// refused every target, and a late decision (no request went by the decision). Under any
    /// other reason this part writes nothing.
    ///
    /// The claim that goes is the one that lease's decision made, found by the lease's issue
    /// instant ([`Lease::issued_micros`]): a release told late leaves a later decision's claim on
    /// the same worker, which bears a later instant. The table keeps the instant's low 32 bits
    /// (two alike are one claim); a lease issued at zero reaches a claim by its worker alone.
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

    /// The session table's part of a decode call that states a verdict of
    /// its key ([`SessionTable::told_under`]). The call read `key` at `at`,
    /// its own instant, and tells its words under `issued`, the instant of
    /// the lease its pair's first decision issued. A claim it made, of
    /// `claimed`, takes that date. `first` is the worker that decision
    /// claimed for `key`, `WorkerId(0)` where it claimed none. The pair's
    /// decode entries ask here, so they read no table of the engine's.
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

    /// The stages' part of a release, behind the table's
    /// ([`Self::released_table`]).
    pub(crate) fn released_stages(&self, lease: &Lease, reason: ReleaseReason) {
        let stages = self.stages(self.taking(EventKind::Released));
        tell_released(stages, lease, reason);
    }

    /// The places of this engine's stages that take the word `kind`: its
    /// list of them ([`Takers`]), in the engine's order.
    #[inline(always)]
    pub(super) fn taking(&self, kind: EventKind) -> &[StagePlace] {
        self.takers.of(kind)
    }

    /// The stages of `takers`, one of this engine's lists of the stages
    /// that take a word ([`Self::taking`]), in the list's order.
    #[inline(always)]
    fn stages<'a>(&'a self, takers: &'a [StagePlace]) -> impl Iterator<Item = &'a dyn Lifecycle> {
        takers.iter().map(|place| place.stage(&self.profiles))
    }

    /// Records a dispatch in each profile tally that stages read. A tally
    /// asks `present` only where the send would enter a rank it does not
    /// know: a served controller asks its worker objects there, so a late
    /// report enters no rank behind a removal. An engine whose profiles
    /// read no sends asks nothing. The send states no holding of its
    /// worker: every tally counts it whole ([`Self::dispatched_held`]).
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
        let _ = CompletionSlot::swap_last(0);
    }

    /// [`Self::dispatched_sent`] for a host that holds the send's
    /// decision: `stated` answers the tokens of the prompt the send's
    /// worker holds by that decision's statement, and none where it
    /// states none ([`Stated::holding`]). A tally whose profile credits a
    /// send's remainder counts the send less those
    /// ([`DispatchCredit::dispatched_holding`]). The word is asked once,
    /// and only by an engine that holds such a tally: under any other
    /// document no instruction of it runs. So is the word of a part the
    /// send's request booked on an admission's load limits
    /// (`Stated::booked`): a document that turns an admission on asks
    /// it, and no other.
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
            // The common document, one count that counts every send whole, runs in line. The
            // flag may be stale to no and never to yes: a yes over another list would tell one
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

    /// The counts' part of a pair's decode, taken where the side's issue is told: with its
    /// prefill at the pair's first decision, or at its decode call. Each count of sends takes
    /// the decode's send there, dated at the issue and whole ([`Self::dispatched_held`]). A host
    /// sends the decode behind its prefill's answer, so the pairs decided in between read the
    /// decode in the count, as the classic policy credits a pick where it is decided.
    ///
    /// The side's dispatch then tells the counts nothing
    /// ([`lease_events::pair`](crate::engine::lease_events::pair)); a side that stood chosen, and
    /// a decode sent to another target than the pick's first, are issued by their dispatch and
    /// counted there. A decode issued and never sent counts until its worker's next report or the
    /// count's time limit; an admission's load limit lets it go at the release that ends the side
    /// ([`Self::send_ended`]).
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn decode_issued(
        &self,
        decode: &Lease,
        target: &Target,
        present: impl Fn() -> bool,
    ) {
        self.dispatched_held(decode, target, Side::Decode, 0, present, || 0);
        let _ = CompletionSlot::swap_last(0);
    }

    /// Whether a controller's counts of sends take a single lease's send where its issue is told
    /// ([`Self::single_issued`]): under a document that counts sends (`!sent_credits.is_empty()`)
    /// and whose admission states no load limit (`!Self::ends_sends`). Any load limit, including a
    /// report-only one, sets `ends_sends` so a later push to a send-reading limit trusts this
    /// engine to have ended every send it counted; under one, a single is counted at its dispatch.
    /// A rate-limit-only admission does not set `ends_sends` and keeps issue-time counting.
    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) fn counts_issued_singles(&self) -> bool {
        !self.sent_credits.is_empty() && !self.ends_sends()
    }

    /// The counts' part of a single lease's send on a controller's file (a single request, or a
    /// prefill or decode frame that stands alone under a non-pair plan), taken where its issue is
    /// told under a document that counts it there ([`Self::counts_issued_singles`]). Each count of
    /// sends takes the send on `first`, the pick's first target, dated at the issue, by what
    /// `stated` says that target holds of the prompt ([`Self::dispatched_held`]). A gateway's
    /// dispatch comes back a round trip behind its answer, so the requests decided in between read
    /// the send in the count, as they read a pair's decode ([`Self::decode_issued`]).
    ///
    /// The send's dispatch to that target then tells the counts nothing
    /// ([`lease_events::single`](crate::engine::lease_events::single)); one to another target is
    /// counted there. A single issued and never sent counts until its worker's next report or the
    /// count's time limit, as a pair's decode does. Each count checks its generation cutoff under
    /// the row's lock so a call racing behind a load-limit push's sweep records born ended.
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

    /// Out of line: a document of several counts, or whose count credits a send's remainder, is
    /// rare; one count that counts every send whole is told in line ([`Self::dispatched_held`]).
    /// One byte of the engine names the road ([`Tells`]); under a document that turns an admission
    /// on it is `Engine::credit_admitted`, as the other two roads keep nothing for load limits.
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
            // The holding is read once, for every count that credits by it.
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
        if self.completion_credits > 1 {
            let _ = CompletionSlot::swap_last(0);
        }
    }

    /// [`Self::credit_dispatch`] under a document that turns an admission on: the tallies take
    /// the send by its decision's holding under [`Tells::LoadLimitsHolding`], else whole; then
    /// the load limits count it and end any part its request booked ([`Self::load_limits_take`]).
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
        // A send of a lease issued ahead of the generation a count takes ends from is born ended
        // in that count (`ahead`): its end takes nothing. The holding is read once, for the load
        // limits too (they may read tokens left to prefill); each branch states their part alone.
        let since = since_decision_micros;
        if self.tells == Tells::LoadLimitsHolding {
            let held = stated.holding();
            let told = (self.generation, held);
            for credit in &self.sent_credits {
                if credit.ahead(lease) {
                    credit.dispatched_from::<true>(told, lease, target, side, since, present);
                } else {
                    credit.dispatched_from::<false>(told, lease, target, side, since, present);
                }
            }
            if let Some(admitted) = &self.admitted {
                Self::load_limits_take(admitted, lease, target, side, stated, Some(held));
            }
        } else {
            let told = (self.generation, 0);
            for credit in &self.sent_credits {
                if credit.ahead(lease) {
                    credit.dispatched_from::<true>(told, lease, target, side, since, present);
                } else {
                    credit.dispatched_from::<false>(told, lease, target, side, since, present);
                }
            }
            if let Some(admitted) = &self.admitted {
                Self::load_limits_take(admitted, lease, target, side, stated, None);
            }
        }
    }

    /// Every admission counting this worker takes the dispatch at its stated size.
    /// Only the member holding the booking converts it into a send.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn load_limits_take(
        admitted: &super::admission::Admitted,
        lease: &Lease,
        target: &Target,
        side: Side,
        stated: &impl Stated,
        held: Option<u32>,
    ) {
        let (worker, rank) = counted_on(target, side);
        // A decode worker prefills nothing, so its dispatch counts the whole prompt.
        let part = super::admission::Part {
            tokens: lease.prompt_size(),
            uncached: 0,
        };
        let whole = side == Side::Decode;
        let held = held.filter(|_| admitted.sized());
        let held = held.map(|held| if whole { 0 } else { held });
        if admitted.holds() {
            if let Some(key) = stated.booked() {
                if admitted.sent_booked(key, pool_of(side), (worker, rank), (part, held)) {
                    return;
                }
            }
        }
        match held {
            Some(held) => admitted.sent_left(worker, rank, part, held),
            None => admitted.sent(worker, rank, part),
        }
    }

    /// The dispatch of a side that its sessions rule keeps from the profile
    /// ([`stages_hear`](crate::engine::lease_events::stages_hear)): no count of sends takes it,
    /// and no stage hears it. Under a document that turns an admission on, the admissions' own
    /// count takes the send and the load limits count it behind that count
    /// ([`Self::credit_untold`]); `stated` ([`Stated::booked`]) is asked behind that test, as the
    /// load limits alone read it. Under any other document this is one test, in line at its two
    /// callers so that they hand over no words for a document that reads none of them.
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

    /// Out of line, as [`Self::credit_dispatch`] is. The admissions' own count takes the send
    /// whole, by its worker as a count of sends names it ([`Admitted::dispatched_untold`]);
    /// then the load limits take it whole too ([`Self::load_limits_take`]).
    ///
    /// [`Admitted::dispatched_untold`]: super::admission::Admitted::dispatched_untold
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
        admitted.dispatched_untold(lease, target, side, since_decision_micros, present);
        Self::load_limits_take(admitted, lease, target, side, stated, Some(0));
    }

    /// The end of a send that the admissions' own counts took ([`Self::dispatched_untold`]): the
    /// send of a side that its sessions rule keeps from the profile, under `lease`, to the worker
    /// and rank its dispatch counted it on. Each own count of the side's pool takes the end as a
    /// count of sends takes one ([`Admitted::untold_ended`]), and a load limit reads that count
    /// less its ended sends. No count of sends hears it: none took the send.
    ///
    /// Cold and out of line. The rule of a lease's words calls it for the completion of a kept
    /// side alone, under a document whose admission states a load limit ([`Self::ends_sends`]).
    ///
    /// [`Admitted::untold_ended`]: super::admission::Admitted::untold_ended
    #[cfg(feature = "in-process")]
    #[cold]
    #[inline(never)]
    pub(crate) fn untold_ended(&self, lease: &Lease, went: (WorkerId, u16), side: Side) {
        if let Some(admitted) = &self.admitted {
            admitted.untold_ended(lease, went, side);
        }
    }

    /// The last step of a push, ahead of the store that puts this engine's document in force,
    /// under a document that states a load limit: the counts and the admissions' own counts take
    /// over once more (`Engine::succeed_counts`, [`Self::succeed_untold`]) for the words the
    /// standing engine took since [`Self::succeed`], then hear `list`, if given, to drop rows
    /// brought back under a gone id. A count kept (the standing one) takes nothing, hears no list.
    ///
    /// A thread that read the standing document may still tell its engine a word behind this step:
    /// a kept count's rows take it, and so does a copy told on ([`DispatchCredit::copy_told`]); any
    /// other copy's load limits read nothing of it, and under a count that starts taking ends the
    /// send counts on to its worker's next report, or with none its next membership change. The
    /// list states no instant: a row it drops is noted when the row counted its sends through, and
    /// a later note the push's first list left stands.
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

    /// The admissions' own counts' part of a take-over, at both runs of a push ([`Self::succeed`],
    /// [`Self::succeed_again`]). Each goes on from the own counts of `standing`
    /// ([`Admitted::succeed_untold`]), then takes its ends by the rule of a count of sends
    /// ([`Self::ends_behind`]): one that goes on with the entries of the standing own count under
    /// its settings takes ends on as that one did; every other (a copy, or a count where none
    /// stood, behind an engine that holds no admission too) reads each send it holds as ended and
    /// takes the ends of this engine's own leases and of later ones. So a pick kept from its
    /// profile that was sent ahead of such a push takes nothing at its end of a row a later one
    /// laid.
    ///
    /// [`Admitted::succeed_untold`]: super::admission::Admitted::succeed_untold
    #[cfg(feature = "in-process")]
    pub(crate) fn succeed_untold(&self, standing: &Engine) {
        if let Some(own) = &self.admitted {
            let stood = standing.admitted.as_deref();
            own.succeed_untold(stood, |count, since| {
                self.ends_behind(standing, count, since);
            });
        }
    }

    /// Whether an admission of the document states a load limit: its load
    /// limits count each send ([`Self::credit_admitted`]), and its counts
    /// of sends take each send's end ([`Self::send_ended`]). One byte of
    /// the engine, which the rule of a lease's words reads at an end.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn ends_sends(&self) -> bool {
        self.seat_flags & super::ADMISSIONS != 0
    }

    /// Whether an end states what its send's worker held of the prompt:
    /// under an admission's load limit a count of the document credits a
    /// send's remainder ([`Tells::LoadLimitsHolding`]), as a dispatch
    /// asks it ([`Self::credit_admitted`]). One byte of the engine, which
    /// the rule of a lease's words reads ahead of the end's call: an end
    /// under any other document reads no statement of its decision.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn ends_by_holding(&self) -> bool {
        self.tells == Tells::LoadLimitsHolding
    }

    /// The end of a send, told to each count of sends that took it ([`Self::credit_admitted`]):
    /// the send of the side `side` under `lease` to the worker and rank its dispatch counted it
    /// on. Each count gives back the size it took: `held` states what the send's worker held of
    /// its prompt where a count credits a send's remainder ([`Self::ends_by_holding`]), and
    /// nothing under any other document. The rank's row keeps it among its ended sends
    /// ([`DispatchCredit::send_ended`]), and an admission's load limits read the row's sends less
    /// them. No stage hears an end: each reads a send until a report states it.
    ///
    /// The count dates a send at its dispatch, at or behind its lease's issue, and the row is
    /// asked of the issue's instant: a send whose worker's report was sampled between the two ends
    /// nothing here, and counts to the next report. Out of line: the rule of a lease's words calls
    /// it under a document whose admission states a load limit, and under no other.
    #[cfg(feature = "in-process")]
    #[inline(never)]
    pub(crate) fn send_ended(&self, lease: &Lease, went: (WorkerId, u16), side: Side, held: u32) {
        for credit in &self.sent_credits {
            credit.send_ended(self.generation, went, lease, side, held);
        }
    }

    /// The end of a send that no lease states ([`Self::sent`]), told to
    /// each count of sends that took the send ([`Self::sent_admitted`]).
    /// This engine's own document counted the send, so each count
    /// reckons the end by this engine's generation. Each gives back
    /// the size it took of the send, by the share the send states where a
    /// count credits a send's remainder ([`Self::ends_by_holding`]), as
    /// the send was counted ([`DispatchCredit::sent_from`]). The rank's
    /// row keeps it among its ended sends, and an admission's load limits
    /// read the row's sends less them: a load limit reads the send from
    /// its dispatch to its request's end. The row is asked of the send's
    /// issue, as a lease's end asks it ([`Self::send_ended`]).
    #[cfg(feature = "in-process")]
    #[inline(never)]
    pub(crate) fn sent_ended(&self, sent: RankSend) {
        if self.completion_credits != 0 {
            self.on_tracked_rank(sent.counted().0, RankCredit::record_completed);
        }
        if !self.ends_sends() {
            return;
        }
        let held = if self.ends_by_holding() {
            sent.held()
        } else {
            0
        };
        for credit in &self.sent_credits {
            credit.sent_ended(self.generation, sent, held);
        }
    }

    #[cfg(any(feature = "in-process", feature = "controller"))]
    pub(crate) fn on_tracked_rank(&self, rank: (WorkerId, u16), f: fn(&RankCredit)) {
        for c in self.sent_credits.iter().filter(|c| c.tracks_completions()) {
            if let Some(row) = c.credits().tally.load().get(&rank) {
                f(row);
            }
        }
    }

    /// Records a send that no lease states in each profile tally that
    /// stages read: the send of a placement that owes it under no lease
    /// ([`Self::owes_sends_alone`]). Each tally takes it as it takes a
    /// lease's dispatch ([`Self::dispatched_held`]), by the same function
    /// and under the same test of a rank it does not know. One tally that
    /// counts every send whole is told in line, as that dispatch tells it.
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

    /// Out of line, as [`Self::credit_dispatch`] is, by the same byte ([`Tells`]). Where one
    /// count credits a remainder, each takes the send less the share it states of what its worker
    /// holds ([`DispatchCredit::sent_holding`]): a count with no floor counts it whole there.
    /// Under a document that turns an admission on, the road is [`Self::sent_admitted`].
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
        if self.completion_credits > 1 {
            let _ = CompletionSlot::swap_last(0);
        }
    }

    /// [`Self::credit_sent`] under a document that turns an admission on: the tallies take the
    /// send by the engine's byte, then the load limits count it ([`Self::lines_sent`]). Its
    /// placement tells its end while this document stands ([`Self::sent_ended`]); a send still in
    /// flight when a push succeeds this document is ended by no word, and a load limit reads it
    /// as a stage does, until its worker's next report states it.
    #[cfg(feature = "in-process")]
    #[inline(never)]
    fn sent_admitted(&self, sent: RankSend, present: &impl Fn() -> bool) {
        let holding = self.tells == Tells::LoadLimitsHolding;
        for credit in &self.sent_credits {
            credit.sent_from(self.generation, sent, present, holding);
        }
        if holding {
            // By the share the send states, as each tally took it.
            self.lines_sent(sent, Some(sent.held()));
        } else {
            self.lines_sent(sent, None);
        }
    }

    /// The load limits' part of a send that no lease states
    /// ([`Self::sent_admitted`]), in line at each of its two words: a send
    /// with no word of a holding runs no test of one.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn lines_sent(&self, sent: RankSend, held: Option<u32>) {
        if let Some(admitted) = &self.admitted {
            let ((worker, rank), tokens) = sent.counted();
            let part = super::admission::Part {
                tokens,
                uncached: 0,
            };
            match held {
                Some(held) if admitted.sized() => admitted.sent_left(worker, rank, part, held),
                _ => admitted.sent(worker, rank, part),
            }
        }
    }

    /// The stages' part of a dispatch: the stages that take it hear it.
    // In line at its callers: as a call it costs a pair's decision 41
    // instructions, counted with Callgrind.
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

/// The worker and the rank of it that a send of the side `side` to
/// `target` is counted on, as a tally names them: a decode's worker is
/// its pair's decode, at the decode's rank. A send's end names that
/// worker and that rank by the word that ends it.
#[cfg(feature = "in-process")]
#[inline(always)]
fn counted_on(target: &Target, side: Side) -> (WorkerId, u16) {
    match (side, target.pair) {
        (Side::Decode, Some(pair)) => (pair.decode_id, pair.decode_dp_rank),
        _ => (target.id, target.dp_rank),
    }
}

/// A release told to `stages`, the ones that take it, in their order:
/// the engine's, a profile's scorers ahead of its picker.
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

/// A dispatch told to `stages`, the ones that take it, in their order.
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

/// A lease's issue told to `stages`, the ones that take it, in their
/// order.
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

/// An end told to `stages`, the ones that take it, in their order.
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

/// What an engine kept of the stages that stood by an earlier generation ([`Engine::stood_by`]):
/// the session table, and each profile whose object was made below that generation. It hears
/// the words of a lease issued under it, and holds nothing of its own: a word walks the engine's
/// takers ([`Takers`]) and tells those whose profile stood, and of a stage built since at most
/// its lasting part ([`Lifecycle::lasting_part`]). So no earlier generation costs a list. Under
/// no bound it is the engine whole, as a host that tells leases off a file names it
/// (`Engine::stands`).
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
    /// The stages of `takers` ([`Engine::taking`]) whose profile stood, in the list's order. A
    /// stage built since stands in that order by one part at most, the part that hears on in the
    /// place of a stage that stood ([`Lifecycle::lasting_part`]), where the engine carried that
    /// hearing from a generation below the bound ([`Engine::keep_from`]).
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
    /// The tokens of the prompt the send's worker holds, by the statement
    /// of the send's decision: none where it states none.
    fn holding(&self) -> u32;

    /// The key the send's request booked its part under on an admission's
    /// load limits, where its pick bears that word
    /// ([`Targets::book`](crate::engine::decision::Targets::book)).
    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn booked(&self) -> Option<super::admission::booked::Key> {
        None
    }
}

impl<F: Fn() -> u32> Stated for F {
    #[inline(always)]
    fn holding(&self) -> u32 {
        self()
    }
}

/// What hears a lease's words at the engine that issued it: that engine's session table and
/// stages. Either the engine whole, for the leases of its own generation (the engine itself, or
/// a [`Stood`] under no bound), or what a later engine kept of the stages of the lease's
/// generation (a [`Stood`] by [`Engine::stood_by`]). The rule of a lease's words tells either
/// in its one order ([`lease_events`](crate::engine::lease_events)). A hearer that says
/// [`Self::BOOKS`] is told beside its own engine as the engine in force: the rule ends a pair's
/// booking at its prefill's end behind that engine's test of a load limit. For a [`Stood`],
/// which says no, the rule holds no instruction of a booking.
#[cfg(feature = "in-process")]
pub(crate) trait Issuing: Copy {
    /// Whether this hearer's engine's requests book parts on an admission's load limits: the
    /// rule then tells it where a booking ends ([`Self::unbooked`]) and a dispatch states its part.
    const BOOKS: bool = false;

    /// Ends, on the pools `pools`, the booking an admission's load limits keep
    /// for the request `held` lends: a side of it was given up, or left
    /// with its prefill. Told to a hearer that says [`Self::BOOKS`], and
    /// to no other: none of the others keeps a booking.
    #[inline(always)]
    fn unbooked(self, held: &HeldDecision<'_>, pools: u8) {
        let _ = (held, pools);
    }

    /// Ends the decodes' part of that booking at its prefill's end, and at the release of a
    /// prefill that never went. A part that books on to its decode's send stays: that side was
    /// issued and its sessions rule keeps it from the profile, so it goes at its own instant. Told
    /// as [`Self::unbooked`] is.
    #[inline(always)]
    fn left(self, held: &HeldDecision<'_>) {
        let _ = held;
    }

    /// The session table's part of a dispatch
    /// ([`Engine::dispatched_table`]).
    fn dispatched_table(self, lease: &Lease, target: &Target, side: Side);

    /// The stages' part of a dispatch ([`Engine::dispatched_stages`]).
    fn dispatched_stages(self, lease: &Lease, target: &Target, side: Side, since_micros: u32);

    /// The session table's part of a release ([`Engine::released_table`]).
    fn released_table(self, lease: &Lease, reason: ReleaseReason);

    /// The stages' part of a release ([`Engine::released_stages`]).
    fn released_stages(self, lease: &Lease, reason: ReleaseReason);

    /// A lease's issue, told to the stages
    /// ([`Lifecycle::on_decision_issued`]).
    fn decision_issued(self, lease: &Lease, decision: &Decision);

    /// A lease's end, told to the stages ([`Lifecycle::on_completed`]).
    fn completed(self, lease: &Lease, outcome: &Outcome);

    /// Whether a stage of this hearer takes a lease's end
    /// ([`Self::completed`]). The rule of a pair's words asks it ahead of
    /// an end's word: an end that no stage and no count of sends takes is
    /// told to nobody, and builds nothing for a word.
    fn takes_completed(self) -> bool;

    /// A release whole, as [`Lifecycle::on_released`] tells it: the
    /// session table, then the stages.
    #[inline(always)]
    fn released(self, lease: &Lease, reason: ReleaseReason) {
        self.released_table(lease, reason);
        self.released_stages(lease, reason);
    }
}

// The engine in force, hearing its own leases. A booking's end is one test in line (does an
// admission keep a booking?) and a call behind it: an engine whose admissions keep none calls
// nothing.
#[cfg(feature = "in-process")]
impl Issuing for &Engine {
    const BOOKS: bool = true;

    #[inline(always)]
    fn unbooked(self, held: &HeldDecision<'_>, pools: u8) {
        if let Some(admitted) = self.admitted().filter(|admitted| admitted.holds()) {
            admitted.ended(held, pools);
        }
    }

    #[inline(always)]
    fn left(self, held: &HeldDecision<'_>) {
        if let Some(admitted) = self.admitted().filter(|admitted| admitted.holds()) {
            admitted.left(held);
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

/// The engine itself, as a road out of line names it for a lease of its own: a word told there
/// (`InProcess::told_held`), and a side issued by a decode call behind a held lease. It hears
/// what the engine itself hears, a booking's ends too ([`Issuing::BOOKS`]).
///
/// A type of its own so the rule of a lease's words has one caller in line and stands in it;
/// one type for both roads put it in neither, at 31 to 49 instructions a word (Callgrind).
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

    // The engine's list answers: where it names no stage, none that
    // stood takes an end. A stage of the list whose profile did not
    // stand is passed over by the word's own walk, as before.
    #[inline]
    fn takes_completed(self) -> bool {
        !self.engine.taking(EventKind::Completed).is_empty()
    }
}

impl Engine {
    /// Tells a host's reports, each as the host shows it to decisions, to
    /// every stage that keeps a number of the reports
    /// ([`Lifecycle::keeps_loads`]), and to no other stage. `reports` is
    /// run once for each such stage and hands every report to the call it
    /// is given. An engine with no such stage never runs it: a load
    /// snapshot that tells nobody walks no row. A plugin that watches
    /// signals hears of a snapshot's reports no more than it did before a
    /// stage kept any. The engine over worker lists is the one host that
    /// tells reports.
    #[cfg(feature = "in-process")]
    pub(crate) fn tell_loads(&self, reports: impl Fn(&mut dyn FnMut(&Signal<'_>))) {
        for keeper in &self.keepers {
            let stage = keeper.stage(&self.profiles);
            reports(&mut |report| stage.on_signal(report));
        }
    }

    /// Whether a stage that keeps the reports ([`Lifecycle::keeps_loads`])
    /// keeps a signal's column too ([`Needs::signal_cells`]). Such a stage
    /// reads a told report's named values by its column. A host states the
    /// values of a report it tells under this word: every stage that keeps
    /// reports is told them, or none is. It converts none under an engine
    /// that answers no. It asks once, where it makes its value of the
    /// document.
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

    /// The stages' part of a change of membership
    /// ([`Lifecycle::on_membership`]): the tallies of sends and each
    /// profile's scorers and its picker hear it, and the session table does
    /// not. The engine over a host's worker lists tells this part alone: a
    /// leave there takes no pin away. A session's pin stands on a worker
    /// that is gone until the session's idle time or two other workers end
    /// it, and is a routable pin again once a worker stands under its id.
    ///
    /// `now` is the engine's clock: it reads zero where its host states no instant. Each tally of
    /// sends reads the change's instant on it behind its own removal, and notes it beside the
    /// worker the change names ([`DispatchCredit::membership_at`]); no stage is told it.
    pub(crate) fn membership_stages_at(&self, change: &Membership<'_>, now: &dyn Fn() -> u64) {
        for credit in &self.sent_credits {
            credit.membership_at(change, now);
        }
        // The admissions' own counts of sends hear it as those do.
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

    /// A change of membership as the engine hears it whole
    /// ([`Lifecycle::on_membership`]), with the engine's clock, `now`:
    /// the session table, then the stages' part
    /// ([`Self::membership_stages_at`]). A store's word of membership
    /// hands its clock through this, as a gateway's word does: one that
    /// reads zero where a host states no instant.
    pub(crate) fn membership_heard_at(&self, change: &Membership<'_>, now: &dyn Fn() -> u64) {
        match change {
            // The pins of a worker that left stand for the absence's time: its key may be
            // registered again, and a host that knows says which way
            // ([`Engine::pins_follow`], [`Engine::pins_forget`]).
            Membership::Removed(worker) => self.sessions.left(*worker),
            Membership::Replaced { old, new } => {
                self.sessions.left(*old);
                self.sessions.returned(*new);
            }
            // A join under an id that left ends its absence, whoever tells
            // it: the worker is back as it was, and its pins stand.
            Membership::Added(worker) => self.sessions.returned(*worker),
            Membership::Snapshot(workers) => self.sessions.returned_all(workers),
            _ => {}
        }
        self.membership_stages_at(change, now);
    }
}

impl Lifecycle for Engine {
    fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
        let stages = self.stages(self.taking(EventKind::Issued));
        tell_issued(stages, lease, decision);
    }

    /// A host that tells the engine a dispatch itself states no holding
    /// of the send's worker: every count of sends counts the send whole,
    /// and a profile's `spill.uncached_credit` does nothing for it.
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
        // The session table, then the stages. What hears a lease's words
        // spells the same two steps once more, under `in-process`
        // (`Issuing::released`): this entry stands without that feature.
        self.released_table(lease, reason);
        self.released_stages(lease, reason);
    }

    /// A host that tells the engine a change of membership itself states
    /// no instant of it (`Engine::membership_heard_at`).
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

    /// The words the document takes: a stage's, the session table's at a
    /// dispatch and at a release under a sessions rule, the record of
    /// dispatched prefixes at an issue, a count of sends at a dispatch,
    /// and an admission's load limits at an end. Folded at the build: one read
    /// here.
    fn hears(&self) -> EventSet {
        self.with_sends(self.hears)
    }
}
