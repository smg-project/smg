//! Telling a document's stages of a request's dispatch and end.
//!
//! An engine that keeps no file of leases is lent back, at each thing said
//! of a lease ([`Said`]), what the decision's holder kept of it
//! ([`HeldDecision`]): the pick, the lease as issued and the target taken.
//! The functions here make, from that, the lease and the target each stage
//! is told under: [`single`] for a single request and [`pair`] for a pair,
//! a side at a time. They take no lock and keep nothing.
//!
//! A controller keeps a file of leases and lends a lease back from it in
//! the same form (`Sides::with_held_single`, `Sides::with_held_pair`), so
//! [`single`] and [`pair`] are the one rule of a lease's words under either
//! host. The host says who hears ([`Hearers`]). Behind a later document's
//! start the stages that document kept hear a lease's words of the kinds
//! they name, and every count of sends in force takes its dispatch, under
//! either host. Each
//! keeps one engine object across its documents. A host that holds its
//! decisions names the hearers by the document in force ([`of_host`]), and
//! a controller by the one its store's standing world holds. What hears at
//! the issuing engine is one of two things ([`Issuing`]): an engine whole,
//! or the stages a later engine kept that stood by the lease's generation.
//! A host that holds its decisions names the first as the engine itself,
//! and a controller names either as a `Stood`, the first under no bound
//! (`Engine::stands`). The rule tells the engine itself where a booking
//! that a request keeps on an admission's load limits ends, and tells a
//! `Stood` nothing of one ([`Issuing::BOOKS`]). A road out of line names
//! the engine itself by a type of its own (`Apart`).
//!
//! A request its binding's sessions rule keeps from the profile is told to
//! the session table at its dispatch, and to no stage ahead of its end
//! ([`stages_hear`]): a single request, and each side of a pair by that
//! side's own word.
//! Under a document that turns an admission on, the admissions' own count
//! takes that dispatch ([`Engine::dispatched_untold`]).
//!
//! A send's end is told to the counts of sends too, under a document
//! whose admission states a load limit ([`Engine::send_ended`]): a send leaves
//! what a load limit reads of its count where its request ends. The counts are
//! those of the engine in force, as a dispatch's are, and they are told
//! ahead of what hears at the issuing engine. An end is told of a send
//! that a count took, on the worker that count names. A count takes a
//! side at its dispatch, so the completion of a side that was
//! dispatched ends its send. A decode its stages heard of was counted
//! at its issue: its completion ends that send, dispatched or not, and
//! so does its release where it was never sent. The lease's host says
//! whether a side was dispatched ([`Hearers::dispatched`]). A guard
//! says the dispatch ahead of every completion. A controller's file
//! lends the completion of a side that stands issued too, and that one
//! ends no send: no count holds one of it ([`ends_a_send`]). A guard
//! says the release of any other side in the place of its dispatch, and
//! that release ends no send. A controller's file releases a side
//! behind its dispatch too, by a word no guard says: its teller ends
//! that side's send ahead of the release (`released_send_ended`). No
//! word of a decode that stands chosen ends a send: its pick names it,
//! and no call has issued it yet. The
//! end of a side that its sessions rule keeps from the profile is told
//! to the admissions' own counts, which took its send at its dispatch
//! ([`Engine::untold_ended`]): at its completion, and at a file's
//! release behind its dispatch too.

use std::time::Instant;

pub(crate) use super::framework::admission::booked::{booked, key, DECODE_POOL, FIRST_POOL};
use super::{
    decision::{Decision, Target},
    decision_engine::HeldDecision,
    framework::{admission::booked::Key, Engine, Issuing, Stated},
    view::{Session, WorkerId},
};
use crate::tracking::{
    lease::{Lease, ReleaseReason, Said, Side},
    rank_credit::RankSend,
};

/// Whether the stages hear the issue and the dispatch of `side` of a
/// request's `decision`, and the profile counts that side among its
/// sends: of every pick but one its binding's sessions rule placed alone
/// and keeps from the profile ([`RulePlaced::Untold`]). The rule places a
/// request alone where it follows a pin of the key, and where its own
/// assignment places the key.
///
/// Under that word no stage placed such a request, and none counts it
/// among its sends: the session table hears its dispatch, where the key's
/// pin moves, and no stage hears a word of it ahead of its end. A
/// gateway's sticky map keeps a request it places from the gateway's
/// policy in the same way. A stage that prices what it sent a worker
/// still reads such a request in the count of requests its host holds on
/// that worker. Under the rule's other word, the default, the request is
/// the profile's own and every word of it is told.
///
/// What is kept of where a request's prompt went asks the same: the
/// record of sent prefixes takes no entry, and a lent tree or placement
/// map stores no prompt, behind a pick the stages do not hear of
/// (`in_process::overlap`). A pin the keyed entry followed is handed to
/// that lookup only where the stages hear of it (`in_process::single`).
/// So the rule's word has this one reader, at the words of a lease and at
/// those writes.
///
/// A controller asks where it files a pick's lease, and keeps the answer on
/// the lease's record: the dispatch it tells off its file later follows it
/// (`LeaseRecord::untold`). It asks of each side of a pair, and keeps the
/// decode side's answer with that side (`DecodeSide::untold`).
///
/// A pair's pick is read here a side at a time. Each side is placed by a
/// decision of its own, under its own key, so the rule may place one side
/// alone and leave the other to its stages: the pick states the prefill
/// side's word, and its pairs the decode side's
/// ([`Pair::decode_placing`](super::decision::Pair::decode_placing)). The
/// askers are a pair's dispatch ([`pair`]), its two issues and a later
/// decode's, and each side's write of where the prompt went
/// (`in_process::overlap`). A decode asked again states its own word of
/// the decode side, and keeps the word of the pair it is held by where it
/// names that pair's decode: the decision that put the request there
/// stands. A gateway's sticky map places each role of a pair under that
/// role's own key, once a request, and hands neither role's policy a
/// request it placed. A single asks under [`Side::Single`].
///
/// [`RulePlaced::Untold`]: crate::document::spec::RulePlaced::Untold
#[inline]
pub(crate) fn stages_hear(decision: &Decision, side: Side) -> bool {
    decision.pick().is_none_or(|pick| match side {
        Side::Decode => !pick.decode_untold(),
        Side::Single | Side::Prefill | Side::Encode => !pick.untold(),
    })
}

/// The tokens of its prompt that the worker of a dispatch holds, by the
/// statement of the decision the dispatch is held under
/// ([`Pick::overlap`](super::decision::Pick::overlap)): the share stated,
/// of the size `lease` states, which is its tokens, and under a lease of
/// text alone its text's bytes over four ([`Lease::prompt_size`]). The
/// statement is of the pick's first target, so a dispatch that took
/// another target states nothing ([`Lease::target_index`]): the test a
/// send owed under no lease states its share by
/// ([`Pick::share_at`](super::decision::Pick::share_at)). Nothing is
/// stated either by a decision that states no share, or under a lease
/// that states neither tokens nor text. A controller lends the statement
/// its file kept of the decision (`Sides::with_held_single`,
/// `Sides::with_held_pair`). A count of sends that credits a send's
/// remainder counts the send less this, and nothing else reads it. Of a
/// send of text, the count of an admission's load limit alone does: a
/// profile's own count takes such a send whole
/// ([`DispatchCredit`](crate::tracking::DispatchCredit)).
fn holding(decision: &Decision, lease: &Lease) -> u32 {
    held_at(decision, lease, usize::from(lease.target_index))
}

/// [`holding`] for a send that took the target at `index` of its pick,
/// under a lease that may name another: a single request's lease as it
/// was issued, at the request's end.
fn held_at(decision: &Decision, lease: &Lease, index: usize) -> u32 {
    let Some(pick) = decision.pick() else {
        return 0;
    };
    pick.share_at(index).held_of(lease.prompt_size())
}

/// The tokens of its prompt that the worker of a send of `side` to the
/// target at `index` holds, as an admission's load limits take that send
/// ([`single`], [`pair`]): the decision's statement, and none for a
/// decode or a side that the admissions' own count takes whole
/// ([`stages_hear`]). A single's send is [`SINGLE_SEND`]'s.
pub(crate) fn held_at_send(held: &HeldDecision<'_>, side: Side, index: u8) -> u32 {
    if side == Side::Decode || !stages_hear(held.decision, side) {
        return 0;
    }
    held_at(held.decision, held.lease, usize::from(index))
}

/// The side the counts take a single's send on, whatever side its frame
/// names: its end gives back what its dispatch took, and its listing frees
/// what their sums hold (`lease_words::sent_on_file`).
pub(crate) const SINGLE_SEND: Side = Side::Single;

/// What a single's dispatch states of its request ([`Stated`]) where the
/// requests of its engine book their parts on an admission's load limits
/// ([`Issuing::BOOKS`]): what its host lends of the decision the dispatch
/// is held under, and the lease it is told under. It states what the
/// send's worker holds as every dispatch does, and the word of the part
/// its request booked. Under any other hearer a dispatch states the first
/// word alone, by a closure.
struct SingleSend<'a, 'h> {
    held: &'a HeldDecision<'h>,
    lease: &'a Lease,
}

impl Stated for SingleSend<'_, '_> {
    #[inline(always)]
    fn holding(&self) -> u32 {
        holding(self.held.decision, self.lease)
    }

    #[inline(always)]
    fn booked(&self) -> Option<Key> {
        booked(self.held.decision, self.held.lease)
    }
}

/// What the dispatch of a pair's side states of its request
/// ([`Stated`]) where the requests of its engine book their parts, as a
/// single's does ([`SingleSend`]). A pair's pick states what its prefill
/// holds, and nothing of its decode: a count counts a decode's send
/// whole. The pair's booking is kept under its lease, whose number both
/// sides' leases bear.
struct PairSend<'a> {
    decision: &'a Decision,
    lease: &'a Lease,
}

impl Stated for PairSend<'_> {
    #[inline(always)]
    fn holding(&self) -> u32 {
        match self.lease.side {
            Side::Decode => 0,
            Side::Single | Side::Prefill | Side::Encode => holding(self.decision, self.lease),
        }
    }

    #[inline(always)]
    fn booked(&self) -> Option<Key> {
        let pick = self.decision.pick()?;
        pick.targets.booked().then_some(Key::Lease(self.lease.id.0))
    }
}

/// Who hears a lease's words, as the lease's host says it. The rule tells
/// them in its one order ([`single`], [`pair`]): a host says which engine
/// is which.
pub(crate) struct Hearers<'a, I, L, D> {
    /// The engine the lease was issued under, or behind a later document's
    /// start what that document kept of its stages ([`Issuing`]): its
    /// session table and its stages hear the lease's words. A stage built
    /// since never heard the issue, and hears no word of the lease.
    /// `None`: no stage hears.
    pub issuing: Option<I>,
    /// The engine whose counts of sends take a dispatch. A send is its
    /// host's, whatever document decided it: the standing engine counts
    /// it. Its counts take the send's end too, where an admission of its
    /// document states a load limit.
    pub sends: &'a Engine,
    /// Whether a worker stands at a rank. A count of sends asks it of a
    /// rank it does not know ([`Engine::dispatched_sent`]).
    pub listed: L,
    /// Whether a side of the lease was dispatched ahead of the word:
    /// its host heard that dispatch. A count takes a single, a pair's
    /// prefill and a side its sessions rule keeps from the profile at
    /// the dispatch, so the end of one that was not dispatched ends no
    /// send ([`ends_a_send`]). The rule asks it at a completion alone,
    /// of the side that completion names, under an engine whose
    /// admission states a load limit.
    pub dispatched: D,
}

/// The hearers of a host that holds its decisions. `issuing` is what stood
/// when the lease was issued and hears its words: the engine in force, or
/// behind a later document the stages that document kept. `sends` is the
/// engine in force: each of its counts of sends takes the dispatch once,
/// and a count takes a send at a rank it does not know yet. The test is a
/// type of no size: such a host pays for none. So is the word of a
/// side's dispatch: a guard says the dispatch first where an end comes
/// with none
/// ([`DecisionGuard::completed`](crate::tracking::DecisionGuard::completed)),
/// so each side such a host ends was dispatched.
pub(crate) fn of_host<I: Issuing>(
    issuing: I,
    sends: &Engine,
) -> Hearers<'_, I, impl Fn(WorkerId, u16) -> bool + Copy, impl Fn(Side) -> bool> {
    Hearers {
        issuing: Some(issuing),
        sends,
        listed: |_, _| true,
        dispatched: |_| true,
    }
}

/// The counts' part of a dispatch, for a send that no lease states: the
/// send of a placement that owes it under no lease
/// ([`Placement::sent`](crate::tracking::Placement::sent)), told by a host
/// that holds its decisions. Each count of sends of `sends`, the engine in
/// force, takes it once, and a count takes it at a rank it does not know
/// yet: what [`of_host`] says of a lease's dispatch. No session table and
/// no stage is told: such a placement is made only under a document where
/// a count alone takes a lease's word
/// ([`Engine::owes_sends_alone`]).
pub(crate) fn sent_of_host(sends: &Engine, sent: RankSend) {
    sends.sent(sent, || true);
}

/// The counts' part of an end, for a send that no lease states
/// ([`sent_of_host`]): each count of sends of `sends` is told the end, as
/// it is told the end of a single's send under a lease ([`send_ended`]).
/// `sends` is the engine whose document counted the send, and that
/// document still stands (`InProcess::sent_ended`).
pub(crate) fn sent_ended_of_host(sends: &Engine, sent: RankSend) {
    sends.sent_ended(sent);
}

/// Tells one word of a single's lease to those who hear it, from what the
/// lease's host lends back: a request's guard, or a controller's file of
/// leases. A dispatch is told under the lease as issued with the index the
/// word names, on the target taken, by its id and rank; an end under the
/// lease moved to that target; a release under the lease as issued.
///
/// A dispatch is told in one order: the counts of sends, the session
/// table, then the stages. A stage's call that unwinds leaves the count
/// and the table's entry written. The dispatch of a pick its sessions rule
/// keeps from the profile is told to the session table
/// ([`stages_hear`]): no profile's count takes it and no stage hears it.
/// Under a document that turns an admission on, the admissions' own count
/// takes it, and the part its request booked ends there
/// ([`Engine::dispatched_untold`]). An end and
/// a release are told to the stages of the engine that issued the lease,
/// and to no other stage. An end is told first to the counts of sends of
/// the engine in force, where an admission of its document states a load limit
/// ([`send_ended`]).
pub(crate) fn single<I: Issuing, L: Fn(WorkerId, u16) -> bool + Copy, D: Fn(Side) -> bool>(
    hearers: &Hearers<'_, I, L, D>,
    held: &HeldDecision<'_>,
    said: Said,
) {
    match said {
        Said::Dispatched(dispatch, _) => {
            let lease = Lease {
                target_index: dispatch.target_index,
                ..*held.lease
            };
            let target = Target {
                id: held.target.id,
                dp_rank: held.target.dp_rank,
                ..Target::default()
            };
            let (side, since) = (dispatch.side, dispatch.since_decision_micros);
            let counted = SINGLE_SEND;
            let own = stages_hear(held.decision, counted);
            if own {
                // The test goes to the count by value, with the worker and
                // the rank it is asked of: a test of no size leaves the
                // count no hearer to reach.
                let (listed, id, dp_rank) = (hearers.listed, target.id, target.dp_rank);
                let listed = move || listed(id, dp_rank);
                if I::BOOKS {
                    // The requests of the lease's engine book their parts
                    // on an admission's load limits: the dispatch states the
                    // word of its request's part too, which those load limits
                    // alone ask.
                    let stated = SingleSend {
                        held,
                        lease: &lease,
                    };
                    hearers
                        .sends
                        .dispatched_held(&lease, &target, counted, since, listed, stated);
                } else {
                    // What the worker holds of the prompt is the decision's
                    // own statement: a count that credits a send's remainder
                    // asks for it, and no other does.
                    let stated = || holding(held.decision, &lease);
                    hearers
                        .sends
                        .dispatched_held(&lease, &target, counted, since, listed, stated);
                }
            } else {
                // The pick is one its sessions rule keeps from the profile:
                // no count of sends takes its send. Under a document that
                // turns an admission on, the admissions' own count takes
                // it, and a part its request booked ends there. The word
                // of that part is stated as a told send states it
                // ([`SingleSend`]) and asked behind the admission's test:
                // read ahead of it, every such dispatch paid for the read
                // under a document that turns no admission on.
                let (listed, id, dp_rank) = (hearers.listed, target.id, target.dp_rank);
                let listed = move || listed(id, dp_rank);
                if I::BOOKS {
                    let stated = SingleSend {
                        held,
                        lease: &lease,
                    };
                    hearers
                        .sends
                        .dispatched_untold(&lease, &target, counted, since, listed, stated);
                } else {
                    // A hearer whose requests book no part states none.
                    hearers
                        .sends
                        .dispatched_untold(&lease, &target, counted, since, listed, || 0);
                }
            }
            let Some(engine) = hearers.issuing else {
                return;
            };
            engine.dispatched_table(&lease, &target, side);
            if own {
                engine.dispatched_stages(&lease, &target, side, since);
            }
        }
        Said::Completed(outcome) => {
            // The request's one send ended: the counts of the engine in
            // force take it, ahead of what the issuing engine hears. A
            // request that no count took ends none (`ends_a_send`).
            if hearers.sends.ends_sends()
                && ends_a_send(&hearers.dispatched, held.decision, SINGLE_SEND)
            {
                let went = (held.target.id, held.target.dp_rank);
                let index = usize::from(held.index);
                let sent = Sent {
                    lease: held.lease,
                    went,
                    side: SINGLE_SEND,
                    index,
                };
                send_ended(hearers.sends, held.decision, sent);
            }
            let Some(engine) = hearers.issuing else {
                return;
            };
            let lease = Lease {
                target_index: held.index,
                booked: held.target.id,
                ..*held.lease
            };
            engine.completed(&lease, &outcome);
        }
        // A guard says a release in the place of a dispatch: no count took
        // a send of the request, and no send ends here. A file that
        // releases a lease behind its dispatch ends that send ahead of
        // this word (`released_send_ended`).
        Said::Released(_, reason) => {
            if let Some(engine) = hearers.issuing {
                if I::BOOKS {
                    // A request given up ahead of its send books no part
                    // from here. The booking ends ahead of the stages'
                    // word: a stage that panics at it leaves none.
                    engine.unbooked(held, FIRST_POOL);
                }
                engine.released(held.lease, reason);
            }
        }
    }
}

/// The decode side's lease as issued beside `prefill`, the prefill side's:
/// it books the decode of `first`, the pick's first target, and states the
/// decode side's own session verdict, which that target's pair keeps
/// ([`Pair::decode_verdict`](super::decision::Pair::decode_verdict)).
/// `None` where that target names no pair.
pub(crate) fn decode_as_issued(prefill: &Lease, first: &Target, session: Session) -> Option<Lease> {
    let pair = first.pair?;
    Some(Lease {
        side: Side::Decode,
        target_index: 0,
        booked: pair.decode_id,
        session,
        session_verdict: pair.decode_verdict.on(pair.decode_id),
        ..*prefill
    })
}

/// The decode side as its host lends it with a pair's lease: as issued
/// beside the prefill's ([`decode_as_issued`]), under the three sizes the
/// side itself was issued under. `None` where the pick's first target names
/// no pair.
///
/// Inlined at each place that reads it: a pair's word builds this lease
/// where it reads it, and pays no call for it. A prefill's dispatch reads
/// none, and neither does its end. A decode's end builds it once, for the
/// count's call and for the stages' word, and builds none where neither
/// takes that end.
#[inline(always)]
fn decode_lent(held: &HeldDecision<'_>) -> Option<Lease> {
    let first = held.decision.pick()?.targets.first()?;
    let issued = decode_as_issued(held.lease, first, held.decode.session)?;
    Some(Lease {
        tokens: held.decode.tokens,
        chars: held.decode.chars,
        bytes: held.decode.bytes,
        ..issued
    })
}

/// The decode a pair's pick names first, as the target a count of sends
/// takes the side's issue under ([`Engine::decode_issued`]): the decode's
/// worker and the rank of it. `None` for a decision that picks no pair.
pub(crate) fn decode_target(decision: &Decision) -> Option<Target> {
    let pair = decision.pick()?.targets.first()?.pair?;
    Some(Target {
        id: pair.decode_id,
        dp_rank: pair.decode_dp_rank,
        ..Target::default()
    })
}

/// Tells those who hear it what was `said` of a pair's lease, a side at a
/// time, from what the lease's host lends back: a request's guard, or a
/// controller's file of leases.
///
/// - A dispatch is told on the side it names: the counts of sends, the
///   session table, then the stages. A decode issued with its prefill or
///   by a decode call was counted where that issue was told
///   ([`Engine::decode_issued`]). So the counts hear nothing of its
///   dispatch to the pick's first target. They hear a decode that stood
///   chosen, and one that goes to another target. A side its sessions rule
///   keeps from the profile is told to the session table, as a single is
///   ([`stages_hear`]): no profile's count takes it, and no stage hears it
///   or the issue of a decode that stood chosen. Under a document that
///   turns an admission on, the admissions' own count takes that side's
///   dispatch, a decode's to whichever target it goes
///   ([`Engine::dispatched_untold`]). The lease told is the side's as
///   issued, under the index the dispatch took, and the target is the
///   worker the side went to. A decode that stood chosen
///   ([`HeldDecode::chosen`](super::decision_engine::HeldDecode::chosen))
///   goes out as its pick's with no call:
///   its issue is told first, dated at the dispatch's instant by `micros`,
///   under the decode it goes to.
/// - A completion ends the side its outcome names. The prefill's is told
///   under its lease as issued: every target of a pair's pick names the one
///   prefill. The decode's names the decode it went to. The counts of the
///   engine in force hear that side's send end first ([`send_ended`]). A
///   completion that no count takes and no stage of the issuing engine
///   takes is told to nobody ([`Issuing::takes_completed`]).
/// - A release ends the side it names, as issued, and with none both sides:
///   the session table hears each side it ends, then the stages do, the
///   prefill's first. It states no index of its own: the decode's names
///   the decode its host lends as the pick's first, under index 0. Where
///   it ends a decode that was issued, the counts hear that decode's send
///   end first: they took it at its issue.
///
/// A word on a side a pair's lease does not hold tells nothing. No stage
/// heard of a decode that stood chosen: it leaves with its prefill, or with
/// a release that names it alone. Either release ends it for the session
/// table, where the pair's first decision made that side's claim, and for
/// no stage. Its host lends that word the pick: a request's guard its
/// decision, a controller's file the first target, on the worker the side
/// is filed on. A guard says no word for a chosen decode its host gives up
/// by name (`DecisionGuard::released_decode`): the part such a decode
/// keeps booked on an admission's load limits leaves with its prefill's last
/// word, its end or its release ([`Issuing::unbooked`]).
///
/// The hearers are a single's ([`Hearers`]). The counts of sends are those
/// of the engine that counts its host's sends, and a count asks the host's
/// test of a rank it does not know. The session table and the stages are
/// those its host names as the issuing engine's ([`Hearers::issuing`]):
/// where it names none, none of them hears a word of the lease, a chosen
/// decode's issue among them.
///
/// Every word behind a side's issue carries the instant of the pair's first
/// decision, as a lease on file does. The decode's end names the index its
/// host holds, which is the one its dispatch took.
pub(crate) fn pair<I: Issuing, L: Fn(WorkerId, u16) -> bool + Copy, D: Fn(Side) -> bool>(
    hearers: &Hearers<'_, I, L, D>,
    held: &HeldDecision<'_>,
    said: Said,
    micros: impl Fn(Instant) -> u64,
) {
    let prefill = held.lease;
    let chosen = held.decode.chosen;
    match said {
        Said::Dispatched(dispatch, at) => {
            let taken = held.target;
            let (lease, target) = match dispatch.side {
                Side::Prefill => (
                    *prefill,
                    Target {
                        id: taken.id,
                        dp_rank: taken.dp_rank,
                        ..Target::default()
                    },
                ),
                Side::Decode => {
                    let (Some(decode), Some(pair)) = (decode_lent(held), taken.pair) else {
                        return;
                    };
                    let target = Target {
                        id: pair.decode_id,
                        dp_rank: pair.decode_dp_rank,
                        ..Target::default()
                    };
                    (decode, target)
                }
                Side::Single | Side::Encode => return,
            };
            let lease = Lease {
                target_index: dispatch.target_index,
                ..lease
            };
            let since = dispatch.since_decision_micros;
            // The side's own word: the rule may keep one side of a pair
            // from the profile and leave the other to its stages.
            let own = stages_hear(held.decision, dispatch.side);
            if !own {
                // The side is one its sessions rule keeps from the profile:
                // the admissions' own count takes its send here, as a
                // single's ([`single`]). A decode's too, to whichever
                // target it goes: no issue counted it. The word of its
                // pair's part is asked behind the admission's test
                // ([`PairSend`]). The session table hears the side, and no
                // stage does: the road ends here, on a branch of its own.
                let (listed, id, dp_rank) = (hearers.listed, target.id, target.dp_rank);
                let listed = move || listed(id, dp_rank);
                let side = dispatch.side;
                if I::BOOKS {
                    let stated = PairSend {
                        decision: held.decision,
                        lease: &lease,
                    };
                    hearers
                        .sends
                        .dispatched_untold(&lease, &target, side, since, listed, stated);
                } else {
                    hearers
                        .sends
                        .dispatched_untold(&lease, &target, side, since, listed, || 0);
                }
                if let Some(engine) = hearers.issuing {
                    engine.dispatched_table(&lease, &target, side);
                }
                return;
            }
            // A decode sent to the pick's first target was counted where
            // its issue was told, unless it stood chosen: this dispatch is
            // then its issue.
            let counted = dispatch.side == Side::Decode && !chosen && dispatch.target_index == 0;
            if !counted {
                // The test goes to the count by value, as a single's does.
                let (listed, id, dp_rank) = (hearers.listed, target.id, target.dp_rank);
                let listed = move || listed(id, dp_rank);
                // A pair's pick states what its prefill holds, and nothing
                // of its decode: a count counts a decode's send whole. The
                // lease told names its own side, so the read is two words
                // and goes to the count by value. The side as a third word
                // would put the three on the stack at every dispatch, ahead
                // of the count's own test.
                let (decision, told) = (held.decision, &lease);
                // A pair's decode alone is told under a decode's lease.
                debug_assert_eq!(told.side == Side::Decode, dispatch.side == Side::Decode);
                if I::BOOKS {
                    // The side states the word of its pair's part too
                    // ([`PairSend`]).
                    let stated = PairSend {
                        decision,
                        lease: told,
                    };
                    hearers.sends.dispatched_held(
                        told,
                        &target,
                        dispatch.side,
                        since,
                        listed,
                        stated,
                    );
                } else {
                    let stated = move || match told.side {
                        Side::Decode => 0,
                        Side::Single | Side::Prefill | Side::Encode => holding(decision, told),
                    };
                    hearers.sends.dispatched_held(
                        told,
                        &target,
                        dispatch.side,
                        since,
                        listed,
                        stated,
                    );
                }
            }
            let Some(engine) = hearers.issuing else {
                return;
            };
            engine.dispatched_table(&lease, &target, dispatch.side);
            if dispatch.side == Side::Decode && chosen {
                // No call issued the side: this dispatch books it, so the
                // stages hear its issue first, under the worker that serves.
                let sent = Lease {
                    booked: target.id,
                    ..lease
                };
                let issued = Lease {
                    issued_micros: micros(at),
                    ..sent
                };
                engine.decision_issued(&issued, held.decision);
                engine.dispatched_stages(&sent, &target, dispatch.side, since);
            } else {
                engine.dispatched_stages(&lease, &target, dispatch.side, since);
            }
        }
        Said::Completed(outcome) => {
            // The side's send ended: the counts of the engine in force
            // are told first. An engine that states no load limit pays this
            // test of its byte and nothing else, and no dispatch pays it.
            // A side that no count took ends none (`ends_a_send`).
            let counts = hearers.sends.ends_sends();
            // The stages hear the end where one of the issuing engine
            // takes a completion. An end that no count and no stage takes
            // is told to nobody: the rule ends here, ahead of the decode's
            // lent lease and of the stages' word.
            let stages = hearers.issuing.filter(|engine| engine.takes_completed());
            if !counts && stages.is_none() {
                return;
            }
            // The decode's lent lease is read at a decode's end alone, by
            // the count's call and by the stages' word: one build serves
            // both, ahead of the call. A prefill's end builds none.
            let decode = if outcome.side == Side::Decode {
                decode_lent(held)
            } else {
                None
            };
            if counts {
                if ends_a_send(&hearers.dispatched, held.decision, outcome.side) {
                    pair_send_ended(hearers.sends, held, said, decode);
                }
                // A decode that never went leaves with its prefill: its
                // part leaves the decodes' load limits. That is one that
                // still stands chosen, and one its host gave up by name,
                // of which no word was said. A decode that went ended its
                // part at its send or its issue: nothing of it is booked
                // here. A decode that was issued, with its prefill or by
                // a call, and that its sessions rule keeps from the
                // profile is still to go: its part stays until its send.
                // The booking ends ahead of the stages' word, as at a
                // release. It ends behind the test of a load limit: a
                // part is booked on one, and the hearer that books is the
                // engine in force itself. So a pair's end under a
                // document that states none pays nothing for a booking.
                if I::BOOKS && outcome.side == Side::Prefill {
                    if let Some(engine) = hearers.issuing {
                        engine.left(held);
                    }
                }
            }
            match (stages, outcome.side) {
                (Some(engine), Side::Prefill) => engine.completed(prefill, &outcome),
                (Some(engine), Side::Decode) => {
                    let (Some(decode), Some(pair)) = (decode, held.target.pair) else {
                        return;
                    };
                    if chosen {
                        return;
                    }
                    let ended = Lease {
                        target_index: held.index,
                        booked: pair.decode_id,
                        ..decode
                    };
                    engine.completed(&ended, &outcome);
                }
                (None, _) | (_, Side::Single | Side::Encode) => {}
            }
        }
        Said::Released(side, reason) => pair_released(hearers, held, said, side, reason),
    }
}

/// A pair's release, told to those who hear it: the arm of the rule of a
/// pair's words ([`pair`]) for a side given up, or for both where the
/// word names none. Cold and out of line: a pair ends by its sides'
/// completions, and a release is the end of a request given up. So the
/// words of a pair that runs to its end, and a single's words beside
/// them in the same door, pay nothing for this arm's size.
#[cold]
#[inline(never)]
fn pair_released<I: Issuing, L: Fn(WorkerId, u16) -> bool + Copy, D: Fn(Side) -> bool>(
    hearers: &Hearers<'_, I, L, D>,
    held: &HeldDecision<'_>,
    said: Said,
    side: Option<Side>,
    reason: ReleaseReason,
) {
    let prefill = held.lease;
    let chosen = held.decode.chosen;
    let decode = decode_lent(held);
    // A release can end a decode's send: the counts are told
    // first here too, under the same test.
    if hearers.sends.ends_sends() {
        pair_send_ended(hearers.sends, held, said, decode);
    }
    let Some(engine) = hearers.issuing else {
        return;
    };
    let ends_prefill = matches!(side, None | Some(Side::Prefill));
    // A decode that stood chosen leaves with its prefill too, or
    // with a release that names it alone.
    let ends_decode = matches!(side, None | Some(Side::Decode)) || (chosen && ends_prefill);
    let decode = decode.filter(|_| ends_decode);
    if I::BOOKS {
        // Each side the release ends books no part from here. The
        // booking ends ahead of the stages' words: a stage that
        // panics at one leaves none.
        if ends_prefill && !ends_decode {
            // The prefill's release alone, of a pair whose decode
            // does not stand chosen. The decodes' part leaves as
            // at the prefill's end ([`Issuing::left`]): one given
            // up by name while it stood chosen was said by no
            // word, and its part goes here. A decode that was
            // issued and that its sessions rule keeps from the
            // profile is still to go: its part stays until its
            // send or its release.
            engine.unbooked(held, FIRST_POOL);
            engine.left(held);
        } else {
            let first = if ends_prefill { FIRST_POOL } else { 0 };
            let second = if ends_decode { DECODE_POOL } else { 0 };
            engine.unbooked(held, first | second);
        }
    }
    if ends_prefill {
        engine.released_table(prefill, reason);
    }
    if let Some(decode) = &decode {
        engine.released_table(decode, reason);
    }
    if ends_prefill {
        engine.released_stages(prefill, reason);
    }
    if let Some(decode) = decode.filter(|_| !chosen) {
        engine.released_stages(&decode, reason);
    }
}

/// Whether the completion of `side` ends a send that a count took,
/// asked under an engine whose admission states a load limit. A count takes
/// a single, a prefill and a side its sessions rule keeps from the
/// profile at the dispatch. So the lease's host is asked whether the
/// side was dispatched ([`Hearers::dispatched`]), and asked first: a
/// guard's answer is a constant, and its completion reads no pick
/// here. The end of a side that was not dispatched ends no send: no
/// count holds one of it. A decode its stages heard of is the one
/// exception. It was counted at its issue, and its end takes that
/// send out.
#[inline(always)]
fn ends_a_send(dispatched: &impl Fn(Side) -> bool, decision: &Decision, side: Side) -> bool {
    dispatched(side) || (side == Side::Decode && stages_hear(decision, Side::Decode))
}

/// The end of a pair's send by the word `said`, told to the counts of
/// `sends`, the engine in force ([`send_ended`]). `decode` is the decode
/// side's lease as its host lends it. A completion ends the send of the
/// side its outcome names: the prefill's on the pick's worker, the
/// decode's on the decode it went to. A release is said in the place of
/// a side's dispatch, and ends a send for a decode alone: one that was
/// issued was counted at its issue, on the decode of the pick's first
/// target. A decode that stood chosen was never issued: no count took
/// it, and no word of it ends a send. A decode that its sessions rule
/// keeps from the profile was counted at its dispatch, by the
/// admissions' own count: its completion ends that send. A release said
/// in the place of its dispatch ends none. A prefill or a kept decode
/// that a file releases behind its dispatch ends its send ahead of this
/// rule (`released_send_ended`).
///
/// Out of line: the rule of a pair's words tests the engine's byte
/// first ([`Engine::ends_sends`]), so a pair under a document that
/// states no load limit runs none of it.
#[inline(never)]
fn pair_send_ended(sends: &Engine, held: &HeldDecision<'_>, said: Said, decode: Option<Lease>) {
    if held.decode.chosen {
        // The prefill's own end is a completion's alone.
        if let Said::Completed(outcome) = said {
            if outcome.side == Side::Prefill {
                let went = (held.target.id, held.target.dp_rank);
                send_ended(
                    sends,
                    held.decision,
                    Sent::of(held.lease, went, Side::Prefill),
                );
            }
        }
        return;
    }
    match said {
        Said::Completed(outcome) => match (outcome.side, decode, held.target.pair) {
            (Side::Prefill, ..) => {
                let went = (held.target.id, held.target.dp_rank);
                send_ended(
                    sends,
                    held.decision,
                    Sent::of(held.lease, went, Side::Prefill),
                );
            }
            (Side::Decode, Some(decode), Some(pair)) => {
                let went = (pair.decode_id, pair.decode_dp_rank);
                send_ended(sends, held.decision, Sent::of(&decode, went, Side::Decode));
            }
            _ => {}
        },
        Said::Released(None | Some(Side::Decode), _) => {
            // Of a decode its stages heard of alone: no count took a
            // kept decode ahead of its dispatch.
            let told = stages_hear(held.decision, Side::Decode);
            let first = held.decision.pick().and_then(|pick| pick.targets.first());
            let first = first.filter(|_| told);
            if let (Some(decode), Some(pair)) = (decode, first.and_then(|first| first.pair)) {
                let issued_on = (pair.decode_id, pair.decode_dp_rank);
                send_ended(
                    sends,
                    held.decision,
                    Sent::of(&decode, issued_on, Side::Decode),
                );
            }
        }
        Said::Released(..) | Said::Dispatched(..) => {}
    }
}

/// One send as its end names it: the lease it went under, the worker and
/// the rank its dispatch counted it on, its side, and the place in its
/// pick of the target it took. A count that credits a send's remainder
/// asks what that target held of the prompt, as the send's dispatch did
/// ([`held_at`]): a pair's decode states nothing held. A single's end
/// states [`SINGLE_SEND`], as its dispatch's count did ([`single`]).
struct Sent<'a> {
    lease: &'a Lease,
    went: (WorkerId, u16),
    side: Side,
    index: usize,
}

impl<'a> Sent<'a> {
    /// A send that took the target its lease names: a pair's side.
    fn of(lease: &'a Lease, went: (WorkerId, u16), side: Side) -> Self {
        let index = usize::from(lease.target_index);
        Self {
            lease,
            went,
            side,
            index,
        }
    }
}

/// Tells the counts of `sends`, the engine in force, that a send ended:
/// `sent`, the send of one side under its lease, to the worker and the
/// rank it names. Its caller has tested that an admission of that
/// engine states a load limit ([`Engine::ends_sends`]), and at a completion
/// that a count took the side ([`ends_a_send`]). The end of a side its
/// stages hear of goes to the counts of sends ([`Engine::send_ended`]).
/// The end of a side that its sessions rule keeps from the profile
/// ([`stages_hear`]) goes to the admissions' own counts, which took its
/// send, and to no count of sends ([`Engine::untold_ended`]). A kept
/// side ends at its completion, and at a file's release behind its
/// dispatch too (`released_send_ended`). The rule's own release reaches
/// this for a decode its stages heard of alone ([`pair_send_ended`]).
#[inline(always)]
fn send_ended(sends: &Engine, decision: &Decision, sent: Sent<'_>) {
    let Sent {
        lease,
        went,
        side,
        index,
    } = sent;
    if stages_hear(decision, side) {
        // What the send's worker held of its prompt is read where a count
        // gives a remainder back, and by no other end: one test of the
        // engine's byte, and a plain number to the call.
        let stated = match side {
            Side::Decode => false,
            Side::Single | Side::Prefill | Side::Encode => sends.ends_by_holding(),
        };
        let held = if stated {
            held_at(decision, lease, index)
        } else {
            0
        };
        sends.send_ended(lease, went, side, held);
    } else {
        sends.untold_ended(lease, went, side);
    }
}

/// Tells the counts of `sends`, the engine in force, the end of a send
/// whose lease is released behind its dispatch: a single's, the
/// prefill's of a pair, or the send of a pair's decode that its sessions
/// rule keeps from the profile, under `side`. `held` is the lease as its
/// host lends it with that release.
///
/// No guard says such a release: a guard ends a side it sent by a
/// completion. A controller's file releases a lease it finds dispatched
/// by its own word, where the lease's gateway is let go or lists the
/// lease no more, and takes the same release off a gateway's frame. The
/// side's dispatch entered the counts, and no completion follows. So the
/// send ends here as that completion would have ended it
/// ([`send_ended`]): on the worker the lease books, under the lease the
/// release is lent with. The file's teller reads first whether the side
/// stood dispatched, and calls ahead of the rule's own word of the
/// release ([`single`], [`pair`]). It calls for no side whose dispatch
/// named no target of its pick: that dispatch entered no count.
///
/// A pair's decode that its stages heard of is none of this function's:
/// the rule ends the send of a decode that was issued at any release
/// ([`pair_send_ended`]). The admissions' own count took a kept decode at
/// its dispatch, on the decode it went to: the end is told there, under
/// the side's own lease, as the side's completion names it.
///
/// Its caller asks first whether a count of `sends` hears an end
/// ([`Engine::ends_sends`]), as the rule's own ends are asked: no lease
/// is lent where none does.
///
/// Cold and out of line: a send ends by its completion, and a release
/// behind a dispatch is rare.
#[cfg(feature = "controller")]
#[cold]
#[inline(never)]
pub(crate) fn released_send_ended(sends: &Engine, held: &HeldDecision<'_>, side: Side) {
    if side == Side::Decode {
        // The decode side as its host lends it ([`decode_lent`]), on the
        // decode it went to.
        if let (Some(decode), Some(pair)) = (decode_lent(held), held.target.pair) {
            let went = (pair.decode_id, pair.decode_dp_rank);
            send_ended(sends, held.decision, Sent::of(&decode, went, Side::Decode));
        }
        return;
    }
    let sent = Sent {
        lease: held.lease,
        went: (held.target.id, held.target.dp_rank),
        side,
        index: usize::from(held.index),
    };
    send_ended(sends, held.decision, sent);
}

#[cfg(test)]
#[path = "../../tests/unit/engine/lease_events/tests.rs"]
mod tests;
