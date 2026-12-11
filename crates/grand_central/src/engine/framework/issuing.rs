//! The words an engine hears, and how it tells them to its stages.
//!
//! The engine implements the lifecycle itself ([`Lifecycle`]): it hears a
//! lease's issue, its dispatch, its end and its release, a change of
//! membership and a signal. Its own entries tell a word whole. An issue
//! and an end are told to the stages that take them ([`Takers`]), in the
//! engine's order. A dispatch ([`Lifecycle::on_dispatched`]) is counted
//! in the tallies of sends, then has the session table's part, then is
//! told to the stages that take it. A release
//! ([`Lifecycle::on_released`]) has the table's part, then the stages'.
//! Each part is a function of its own, and a host may tell a word part
//! by part. A change of membership ([`Lifecycle::on_membership`]) has
//! the session table's part first as well, then the stages' part
//! ([`Engine::membership_stages_at`]): the tallies of sends and each
//! profile's scorers and its picker hear it, and a host may tell that
//! part alone. A signal is told to each profile's scorers and its picker.
//!
//! Under `in-process`, the trait `Issuing` names what hears a lease's
//! words at the engine that issued it: an engine whole, or what a later
//! engine kept of the stages that stood by the lease's generation. An
//! engine whole is named as the engine itself, or as a `Stood` under no
//! generation's bound; what a later engine kept is a `Stood` too. The
//! engine itself hears where a booking that a request keeps on an
//! admission's load limits ends, and a `Stood` hears nothing of one. A
//! road out of line names the engine itself by a type of its own
//! (`Apart`), which hears as the engine does. A
//! host's load reports are told under that feature too, to the stages
//! that keep a number of them (`Engine::tell_loads`).
//!
//! This module is a child of the framework's because it reads private
//! items of that module as they stand: the engine's fields `sessions`,
//! `takers`, `profiles`, `keepers`, `hears` and `one_whole_count`, its
//! method `with_sends`,
//! [`StagePlace`] and its method `stage`, the method `of` of [`Takers`],
//! and under `in-process` the engine's field `born`, its method
//! `heard_on` and the method `profile` of [`StagePlace`].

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
    tracking::lease::{
        EventKind, EventSet, Lease, Membership, Outcome, ReleaseReason, Side, Signal,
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

    /// The session table's part of a release ([`Lifecycle::on_released`]).
    /// Two reasons take the decision's claim back, where no dispatch
    /// confirmed it. A commit that refused every target leaves the claim
    /// no worker to move to. A release that says a late decision says no
    /// request went by the decision: its answer was cut before it left, or
    /// its host could not use the answer it got. Under any other reason
    /// this part writes nothing. A release is told in parts, as a dispatch
    /// is: this table, then the stages ([`Self::released_stages`]). An
    /// engine in its host's process tells the table each side a pair's
    /// release ends ahead of any stage, a decode stated for later among
    /// them: no stage hears that side's end, and the pair's first decision
    /// made its claim. A controller's file lends a release that names no
    /// side and ends its two live sides as one word, so the table hears
    /// those two ahead of any stage too. A release frame that ends a side
    /// a decode call issued ends the chosen side it replaced too: the file
    /// tells that one by a second word, behind the first word's stages.
    ///
    /// The table is handed the instant the lease was issued under
    /// ([`Lease::issued_micros`]). The claim that goes is the one that
    /// lease's decision made: a release told late leaves a later decision's
    /// claim on the same worker, which bears a later date. The table keeps
    /// the low 32 bits of a date, and two that read alike are one claim to
    /// it. A lease issued at instant zero states no date: its release
    /// reaches a claim by its worker alone.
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
    /// ([`Stated::booked`]): a document that turns an admission on asks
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
        let Some(first) = self.sent_credits.first() else {
            return;
        };
        if self.one_whole_count {
            // One count that counts every send whole is the common
            // document: its record runs in line behind the caller's
            // telling. The word may be stale to no and never to yes: a
            // yes over another list would tell one count and skip the
            // rest.
            debug_assert!(
                self.sent_credits.len() == 1 && !first.credits_remainder(),
                "one count, and it counts every send whole"
            );
            first.dispatched(lease, target, side, since_decision_micros, present);
        } else {
            self.credit_dispatch(lease, target, side, since_decision_micros, present, stated);
        }
    }

    /// The counts' part of a pair's decode, taken where the side's issue is
    /// told: with its prefill at the pair's first decision, or at its decode
    /// call. Each count of sends takes the decode's send there, dated at
    /// the issue and whole, by the function a dispatch enters it by
    /// ([`Self::dispatched_held`]). A host can make a decode's guard ahead
    /// of its send, and sends the decode behind its prefill's answer. The
    /// pairs decided in between read the decode in the count, as the
    /// classic policy credits a pick where it is decided.
    ///
    /// The side's dispatch then tells the counts nothing
    /// ([`lease_events::pair`](crate::engine::lease_events::pair)). A side
    /// that stood chosen is issued by its dispatch and counted there, and
    /// so is a decode sent to another target than the pick's first. A
    /// served controller issues a pair again where a late dispatch files
    /// its lease again, and counts the decode at that issue too. A
    /// decode that is issued and never sent counts until its worker's next
    /// report or the count's time limit: no word takes a send back. An
    /// admission's load limit lets it go at the release that ends the side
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
    }

    /// Out of line: a document of several counts is rare, and so is one
    /// whose count credits a send's remainder. One count that counts every
    /// send whole is told in line ([`Self::dispatched_held`]). One byte of
    /// the engine names the road here ([`Tells`]). Under a document that
    /// turns an admission on it names a road of its own
    /// (`Engine::credit_admitted`): the two roads of every other document
    /// keep nothing for the load limits.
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
    }

    /// [`Self::credit_dispatch`] under a document that turns an admission
    /// on. The tallies take the send as they do under any document: by
    /// the holding its decision states where the engine's byte says that
    /// one of them credits a remainder ([`Tells::LoadLimitsHolding`]), and
    /// whole under the other word. Then the send is counted to the
    /// admission's load limits ([`Admitted::sent`]): by its worker as a tally
    /// names it, and by the size a tally counts. A part the send's
    /// request booked on those load limits ends there, on the pool of the side
    /// that went ([`Admitted::unbook`]): the load limits count the send from
    /// here. The road takes `present` and `stated` by reference: its
    /// caller hands on what it was handed, and copies neither for the
    /// call.
    ///
    /// [`Admitted::sent`]: super::admission::Admitted::sent
    /// [`Admitted::unbook`]: super::admission::Admitted::unbook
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
        // A send of a lease issued ahead of the generation a count takes
        // ends from is born ended in that count: its end takes nothing,
        // so the row that takes it keeps it among its ended sends in
        // the same step. Each count is told this engine's generation
        // with the send: one that a later engine's count took a copy
        // of hands the send on ([`DispatchCredit::dispatched_from`]).
        // One compare a count ahead of the record, and one behind it.
        //
        // The holding is read ahead of the loop. A document whose
        // tallies take a send whole hands each count a constant zero
        // there, so its road holds no instruction of a remainder.
        //
        // The load limits take the send by the holding too, where the
        // tallies do: a load limit may read the tokens left to prefill.
        // Each word states the load limits' part itself, so the other
        // word's send runs no test of a holding.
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

    /// The load limits' part of a send, behind its count: the load limits'
    /// sums take it, by its worker as a count of sends names it and by the
    /// size one counts, and a part its request booked ends on the pool of
    /// the side that went. A send its stages hear of
    /// ([`Self::credit_admitted`]) and one its sessions rule keeps from the
    /// profile ([`Self::credit_untold`]) reach the load limits by this one
    /// road, in line at both.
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
        let part = super::admission::Part {
            tokens: lease.prompt_size(),
            uncached: 0,
        };
        match held {
            // A decode's send counts whole in every count: a decode
            // worker prefills nothing. Load limits that read no tokens left to
            // prefill take the send whole, behind one test.
            Some(held) if admitted.sized() => {
                let held = if side == Side::Decode { 0 } else { held };
                admitted.sent_left(worker, rank, part, held);
            }
            _ => admitted.sent(worker, rank, part),
        }
        // The word of a booked part is asked behind the admissions' own
        // word that one of them keeps a booking: under any other document
        // the pick is not read for it.
        if admitted.holds() {
            if let Some(key) = stated.booked() {
                admitted.unbook(key, pool_of(side));
            }
        }
    }

    /// The dispatch of a side that its sessions rule keeps from the
    /// profile
    /// ([`stages_hear`](crate::engine::lease_events::stages_hear)): no
    /// count of sends takes it, and no stage hears it. Under a document
    /// that turns an admission on, the admissions' own count takes the
    /// send and the load limits count it behind that count
    /// ([`Self::credit_untold`]). `stated` says the key its request booked
    /// a part under on those load limits, where its pick bears that word
    /// ([`Stated::booked`]): it is asked behind the test, as the load limits
    /// alone read it. Under any other document this is one test, on a
    /// road that such a pick alone takes. The test stands in line at its
    /// two callers: as a call it handed the dispatch's words over for a
    /// document that reads none of them.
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

    /// Out of line, as [`Self::credit_dispatch`] is, and by the same
    /// order: the count first, the load limits' sums second, and the end of a
    /// part the send's request booked last, on the pool of the side that
    /// went. The count is the admissions' own
    /// ([`Admitted::dispatched_untold`]): it takes the send whole, by its
    /// worker as a count of sends names it.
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
        // The admissions' own count takes the send whole: so do the load
        // limits.
        Self::load_limits_take(admitted, lease, target, side, stated, Some(0));
    }

    /// The end of a send that the admissions' own counts took: the send
    /// of a side that its sessions rule keeps from the profile, under
    /// `lease`, to the worker and the rank its dispatch counted it on
    /// ([`Self::dispatched_untold`]). Each own count of the side's pool
    /// takes the end as a count of sends takes one
    /// ([`Admitted::untold_ended`]), and a load limit reads that count less
    /// its ended sends. No count of sends hears it: none took the send.
    ///
    /// Cold and out of line, as that dispatch's road is. The rule of a
    /// lease's words calls it for the completion of a kept side alone,
    /// under a document whose admission states a load limit
    /// ([`Self::ends_sends`]).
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

    /// The last step of a push, ahead of the store that puts this
    /// engine's document in force, under a document that states a
    /// load limit. Each count takes over once more what the counts of
    /// `standing` hold, and its ends by the same rule, as
    /// [`Self::succeed`] had it do first (`Engine::succeed_counts`).
    /// The admissions' own counts take over with them, and take their
    /// ends by the same rule ([`Self::succeed_untold`]).
    /// Then each count built new hears `list`, the workers that stand,
    /// where the push told one: the second take-over brought back each
    /// row under an id that stands no more. A count kept is the standing
    /// one itself, as each count under a standing count's settings
    /// is: it takes nothing over and hears no list here. The
    /// admissions' own counts hear the list here alone: the push's
    /// first list is told to an engine that holds no admission
    /// (`Engine::hearing`).
    ///
    /// The engine that stood took words while the push did its own
    /// work behind [`Self::succeed`]. A copy made there lacks each send
    /// told since: the second copy holds them for the stages that read
    /// the count whole. A count that read its held sends as ended
    /// ([`DispatchCredit::ends_from`]) read none of the sends counted
    /// since. The second take-over reads each as it stands. A copy that
    /// is told on took each word as it came: it is laid once.
    ///
    /// A thread may enter under the document that stood until the
    /// push's document and its number both stand, and an entry that
    /// read that document speaks to its engine to the entry's end. A
    /// word it tells a count kept reaches the one set of rows, and its
    /// send's end finds the row that counted it. A load limit's count that
    /// took a copy of the count its load limit read is handed such a word by
    /// that count ([`DispatchCredit::copy_told`]). Any other copy's
    /// load limits read nothing of it: such a copy takes ends from this
    /// engine's own generation, and keeps no send of an older lease for
    /// a load limit to read. Under a count that starts taking ends, a send
    /// told there
    /// behind this step counts on, to its worker's next report, and
    /// with no report to that worker's next membership change.
    ///
    /// The list states no instant here. A row it drops is noted at the
    /// instant the row counted its sends through, and the note the
    /// push's first list left stands where it is later.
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

    /// The admissions' own counts' part of a take-over, at both runs of
    /// a push ([`Self::succeed`], [`Self::succeed_again`]). Each goes on
    /// from the own counts of `standing`
    /// ([`Admitted::succeed_untold`]), and then takes its ends by the
    /// rule of a count of sends ([`Self::ends_behind`]). A count that
    /// goes on with the entries of the standing own count under its
    /// settings takes ends on as that one did. Every other reads each send it
    /// holds as ended and takes the ends of this engine's own leases
    /// and of later ones: a copy, and a count where none stood, behind
    /// an engine that holds no admission too. So a pick kept from its
    /// profile that was sent ahead of such a push takes nothing at its
    /// end, of a row that a later one laid.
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

    /// Whether this engine's dispatch credits track completed sends: true when
    /// an admission states a load limit (under `in-process`) OR when a profile
    /// spill gate reads outstanding post-sample dispatches.
    #[inline(always)]
    pub(crate) fn ends_sends(&self) -> bool {
        #[cfg(feature = "in-process")]
        {
            self.seat_flags & super::ADMISSIONS != 0 || self.spill_ends_sends
        }
        #[cfg(not(feature = "in-process"))]
        {
            self.spill_ends_sends
        }
    }

    /// Whether an end states what its send's worker held of the prompt: true
    /// whenever a count of the document credits a send's uncached remainder
    /// ([`Tells::Holding`] or [`Tells::LoadLimitsHolding`]), as a dispatch
    /// asks it. One byte of the engine, which the rule of a lease's words
    /// reads ahead of the end's call: an end under any other document reads
    /// no statement of its decision.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn ends_by_holding(&self) -> bool {
        matches!(self.tells, Tells::Holding | Tells::LoadLimitsHolding)
    }

    /// The end of a send, told to each count of sends that took the send
    /// ([`Self::credit_admitted`]): the send of the side `side` under
    /// `lease` to the worker and the rank its dispatch counted it on,
    /// made at the lease's issue. Each count gives back the size it took
    /// of the send: `held` states what the send's worker held of its
    /// prompt where a count credits a send's remainder
    /// ([`Self::ends_by_holding`]), and nothing under any other document.
    /// The rank's row keeps it among its ended sends
    /// ([`DispatchCredit::send_ended`]), and an admission's load limits read
    /// the row's sends less them. No stage hears an end: each reads a
    /// send until a report states it, as it did.
    ///
    /// The count dates a send at its dispatch, at or behind its lease's
    /// issue. So the row is asked of the issue's instant: a send whose
    /// worker's report was sampled between the two ends nothing here,
    /// and counts to the next report.
    ///
    /// Out of line: the rule of a lease's words calls it under a document
    /// whose admission states a load limit, and under no other
    /// ([`Self::ends_sends`]).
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
        debug_assert!(self.ends_sends(), "an end is told under a load limit alone");
        let held = if self.ends_by_holding() {
            sent.held()
        } else {
            0
        };
        for credit in &self.sent_credits {
            credit.sent_ended(self.generation, sent, held);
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
        let Some(first) = self.sent_credits.first() else {
            return;
        };
        if self.one_whole_count {
            debug_assert!(
                self.sent_credits.len() == 1 && !first.credits_remainder(),
                "one count, and it counts every send whole"
            );
            first.sent(sent, present);
        } else {
            self.credit_sent(sent, present);
        }
    }

    /// Out of line, as [`Self::credit_dispatch`] is: a document of several
    /// counts is rare, and so is one whose count credits a send's
    /// remainder. The engine's byte names the road here too ([`Tells`]).
    /// Where one count credits a remainder, each takes the send less the
    /// share it states of what its worker holds
    /// ([`DispatchCredit::sent_holding`]), as each takes a lease's
    /// dispatch by its holding: a count with no floor counts the send
    /// whole there. Under a document that turns an admission on the byte
    /// names a road of its own ([`Self::sent_admitted`]): the two roads
    /// of every other document keep nothing for the load limits.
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

    /// [`Self::credit_sent`] under a document that turns an admission on:
    /// the tallies take the send as they do under any document, by the
    /// engine's byte, and then the send is counted to the admission's
    /// load limits ([`Admitted::sent`]), as a dispatch is
    /// ([`Self::credit_admitted`]): by its worker as a tally names it,
    /// and by the size a tally counts. The send is of a place that holds
    /// no lease beside the admission ([`Self::owes_sends_unadmitted`]),
    /// or of a placement made under the document before. Each count
    /// records it whole. Its placement tells its end while this document
    /// stands ([`Self::sent_ended`]): a load limit reads it from its
    /// dispatch to its request's end. A send still in flight when a push
    /// succeeds this document is ended by no word, and a load limit reads
    /// it as a stage does, until its worker's next report states it.
    ///
    /// [`Admitted::sent`]: super::admission::Admitted::sent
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

/// What an engine kept of the stages that stood by an earlier generation
/// ([`Engine::stood_by`]): the engine's session table, and each of its
/// profiles whose object was made below a generation. It hears the words
/// of a lease issued under that earlier generation.
///
/// It holds nothing of its own. A word told to the stages walks the
/// engine's list of the stages that take it ([`Takers`]), beside the
/// generations their profiles were made under, and tells the ones whose
/// profile stood. Of a stage built since it tells one part at most: the
/// part that hears for something that outlived a stage that stood, as a
/// plugin outlives its stage ([`Lifecycle::lasting_part`]), where the engine
/// carried that hearing ([`Engine::keep_from`]): one entry for each such
/// stage of its own. So an engine keeps no list for an earlier generation,
/// whatever the number of generations its profiles were made under: a
/// document that gained one profile at each of a thousand applies holds a
/// thousand profiles once.
///
/// A host that tells leases off a file of its own names the engine whole
/// as one too (`Engine::stands`): every profile stood, under no
/// generation's bound, so a profile made under the last generation a
/// document can bear hears as any other.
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
    /// The stages of `takers`, one of the engine's lists of the stages
    /// that take a word ([`Engine::taking`]), whose profile stood: in the
    /// list's order. A stage built since stands in that order by one part
    /// at most: the part that hears on in the place of a stage that stood
    /// ([`Lifecycle::lasting_part`]), where the engine carried that hearing
    /// from a generation below the bound ([`Engine::keep_from`]).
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

/// What hears a lease's words at the engine that issued it: that engine's
/// session table, and its stages. An engine whole is one: the engine in
/// force hears the leases of its own generation. A host that holds its
/// decisions names it as the engine itself, and a host with a file of
/// leases as a [`Stood`] under no bound (`Engine::stands`). What a later
/// engine kept of the stages that stood by the lease's generation is the
/// other (a [`Stood`] by [`Engine::stood_by`]): the same table, and of a
/// stage built since no more than the part that hears on
/// ([`Lifecycle::lasting_part`]). The rule of a lease's words tells either in
/// its one order ([`lease_events`](crate::engine::lease_events)).
///
/// The engine itself says by a constant that its requests may book their
/// parts on an admission's load limits ([`Self::BOOKS`]), and the rule
/// tells it where a booking ends ([`Self::unbooked`]). A [`Stood`] says
/// no: as that hearer runs it, the rule holds no instruction of a
/// booking.
#[cfg(feature = "in-process")]
pub(crate) trait Issuing: Copy {
    /// Whether the requests of this hearer's engine book their parts on
    /// an admission's load limits: the rule of a lease's words then tells it
    /// where a booking ends ([`Self::unbooked`]), and a dispatch told
    /// under it states the word of its request's part
    /// ([`Stated::booked`]). A hearer that says so is told beside its own
    /// engine as the engine in force: the rule ends a pair's booking at
    /// its prefill's end behind that engine's test of a load limit.
    const BOOKS: bool = false;

    /// Ends, on the pools `pools`, the booking an admission's load limits keep
    /// for the request `held` lends: a side of it was given up, or left
    /// with its prefill. Told to a hearer that says [`Self::BOOKS`], and
    /// to no other: none of the others keeps a booking.
    #[inline(always)]
    fn unbooked(self, held: &HeldDecision<'_>, pools: u8) {
        let _ = (held, pools);
    }

    /// Ends the decodes' part of that booking at its prefill's end, and at
    /// the release of a prefill that never went: a decode that never went
    /// leaves with its prefill. A part that books on to its decode's send
    /// stays: that side was issued and its sessions rule keeps it from
    /// the profile, so it goes at its own instant and is counted there.
    /// Told as [`Self::unbooked`] is.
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

// The engine in force, as it hears the words of its own leases: what its
// stages and its table hear, and where the booking a request keeps on an
// admission's load limits ends. Each end is one test in line, of whether
// an admission of the engine keeps a booking, and a call out of line
// behind it: an engine none of whose admissions keeps one calls nothing.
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
        self.notify_completed(lease, outcome);
    }

    #[inline(always)]
    fn takes_completed(self) -> bool {
        !self.taking(EventKind::Completed).is_empty()
    }
}

/// The engine itself, as a road out of line names it for a lease of its
/// own: a word told there (`InProcess::told_held`), and a side issued by
/// a decode call behind a held lease. It hears what the engine itself
/// hears, the ends of a booking too ([`Issuing::BOOKS`]).
///
/// A type of that road's own, so that the rule of a lease's words has one
/// caller in line and stands in it. Named by one type on both roads, the
/// rule stood in neither caller, and a word told in line paid a call for
/// it: 31 to 49 instructions a word, counted with Callgrind.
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
        self.0.notify_completed(lease, outcome);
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
    /// `now` is the engine's clock: it reads zero where its host states
    /// no instant. Each tally of sends reads the change's instant on it
    /// behind its own removal, and notes it beside the worker the
    /// change names ([`DispatchCredit::membership_at`]). No stage is
    /// told it.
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
            // The pins of a worker that left stand for the absence's
            // time: its key may be registered again, and a host that
            // knows says which way ([`Engine::pins_follow`],
            // [`Engine::pins_forget`]).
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

    /// Stages-only completion notification used by the in-process `Issuing`
    /// path, which already ended the exact `(worker, dp_rank)` send before
    /// notifying stages.
    #[inline(always)]
    fn notify_completed(&self, lease: &Lease, outcome: &Outcome) {
        let stages = self.stages(self.taking(EventKind::Completed));
        tell_completed(stages, lease, outcome);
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
        if self.ends_sends() {
            let (worker, side) = if outcome.served == WorkerId(0) {
                (lease.booked, lease.side)
            } else {
                (outcome.served, outcome.side)
            };
            if worker != WorkerId(0) {
                for credit in &self.sent_credits {
                    credit.send_ended_worker(self.generation, worker, lease, side, 0);
                }
            }
        }
        self.notify_completed(lease, outcome);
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
