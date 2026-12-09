//! A document's named signals, read beside the load snapshot.
//!
//! A document can declare named values of a worker's load report
//! ([`SignalSpec`](crate::document::spec::SignalSpec)), and a stage can read
//! one for each worker it is asked about
//! ([`SignalColumn::read`](crate::load::SignalColumn::read)). The stage reads
//! them in the request's facts
//! ([`RequestFacts::signal_cells`](crate::engine::RequestFacts::signal_cells)).
//!
//! The engine makes those cells itself. A worker's report stands in the load
//! snapshot a decision holds, the one its request gives or the one the
//! engine's own task keeps, and the named values are part of that report.
//! So a list's cells are made where its load reports are converted: once a
//! snapshot a list ([`PoolRecords::cells`]). A host hands its load channel
//! and nothing more, and cells a caller put on a request are not read.
//!
//! **Who is lent them.** A single request whose profile reads a signal
//! ([`decide`]), and each side of a pair whose profile reads one: the
//! prefill side its prefill list's cells, the decode side its decode
//! list's ([`sides`]). An encode request decided over its three lists is
//! lent the same for the two sides of its pair, and its encode side its
//! encoder list's cells ([`three`]). That side runs under its pair's
//! binding, whatever binding covers the encode phase first, and the
//! encoders' list answers by that binding's encode profile
//! ([`Engine::needs_for`](crate::engine::framework::Engine::needs_for)).
//! Decided as its pair, over the pair's two lists, it is lent what a pair
//! is.
//!
//! **What a value is.** The cells hold what the snapshot's reports state,
//! and nothing of an earlier snapshot. A worker with no report, a name its
//! report leaves out, a value under another unit than the document's and a
//! value out of range all read as no value. A value ends by its signal's
//! maximum age, counted from its own sample: the report's sample instant
//! as the snapshot states it, less the age the report states for the
//! value. That instant is the one the worker's load row is dated by. For a
//! polled answer it is the instant the load monitor read the answer.
//!
//! **A worker that pushes its load.** Such a worker's report holds the named
//! values of its last record alone, and a snapshot takes the report once a
//! publication. So its value is read in the snapshots behind a record that
//! stated it, and reads as no value behind a record that left it out. A
//! polled worker's every answer states its values whole, and is read so.
//!
//! The two fixed token counts are the report's to keep. Behind a record
//! that leaves one out, a report of one rank offers the count as it was
//! last stated, as old as that statement
//! ([`SchedulerLoadSnapshot::named_values`]): it is read until its signal's
//! maximum age, as any value is. A signal that declares none reads it
//! until a record states the count again.
//!
//! [`SchedulerLoadSnapshot::named_values`]: smg_worker::worker::SchedulerLoadSnapshot::named_values
//!
//! **A worker object that stands for several ranks.** Its report lists
//! each rank at that rank's latest record, and each rank's entry states its
//! own sample instant
//! ([`SchedulerLoadSnapshot::sampled_at`](smg_worker::worker::SchedulerLoadSnapshot::sampled_at)).
//! The engine reads one value a name of such a report: its ranks' values
//! made one as the signal declares across ranks, under the oldest sample
//! among them. A rank that stopped reporting keeps its last values under
//! its own last sample, so the signal's maximum age ends the worker's
//! value there, whatever its other ranks report. The report is read where
//! it lists as many ranks as the object's registration states it stands
//! for: its width, with no rank of its own. A worker's pushed report counts
//! the rows it holds, so the object's word is what says a rank is still to
//! report. A report of several ranks is read of no other object, and a
//! report that lists fewer ranks than it counts gives no value: the ranks
//! it leaves out state nothing. A report of one rank is read as the
//! worker's whole, so the first record of an object of several ranks
//! stands for it until a second rank's record. Where each rank is a row of
//! the list, a worker object of its own, the row's report holds its rank
//! alone: each rank's row reads its own values, however they arrive.
//!
//! [`PoolRecords::cells`]: crate::engine::records::PoolRecords::cells

use std::{sync::Arc, time::Instant};

use smg_worker::load::state::LoadSnapshot;

use super::{
    admitted, binding_labels, hold,
    made::Made,
    single::{Stepped, Unstepped},
    with_shadow::Beside,
    Loaded, PoolMembers,
};
use crate::{
    document::spec::AppliedSpec,
    engine::{
        decision::Decision,
        decision_engine::{Request, RequestMaker},
        framework::{
            admission::{booked::Key, FIRST},
            limits::Charged,
        },
        records::{DecisionClock, HeldCells, Live},
        view::{Phase, RequestFacts},
    },
};

impl PoolMembers {
    /// Whether a decision of `phase` for `model` reads a named signal: a
    /// stage of its profile does, or one of its binding's shadow
    /// ([`needs_for`]). The decode phase answers for the decode profile of
    /// the model's pair too, and the encode phase for the encode profile of
    /// its `epd` pair, as the needs do. Found once a list, as the
    /// profile the engine picks alone is: a request of the list's model at
    /// the list's phase pays no second read of its binding. Any other model
    /// or phase asks the document.
    ///
    /// [`needs_for`]: crate::engine::framework::Engine::needs_for
    pub(super) fn reads_signal(&self, spec: &AppliedSpec, model: &str, phase: Phase) -> bool {
        self.ahead_of(spec, model, phase).0
    }

    /// Whether a made single request of `phase` for `model` is asked a
    /// word ahead of its decision ([`decide`]): its profile reads a named
    /// signal ([`Self::reads_signal`]), a binding the model's requests
    /// can take holds its workers to labels
    /// ([`Engine::holds_labels_for`]), or one names an admission that is
    /// on ([`Engine::admits_for`]). Where a fact of the request chooses
    /// among the model's bindings, every request of the model is asked:
    /// which binding is the request's own is the labels' road's to find
    /// ([`binding_labels::decide`]). A model no labelled binding can take
    /// is asked nothing, under a labelled document too. Found once a list
    /// beside the signal's word, and read as that word is.
    ///
    /// [`Engine::holds_labels_for`]: crate::engine::Engine::holds_labels_for
    /// [`Engine::admits_for`]: crate::engine::Engine::admits_for
    pub(super) fn asks_ahead(&self, spec: &AppliedSpec, model: &str, phase: Phase) -> bool {
        self.ahead_of(spec, model, phase).1
    }

    /// Whether a binding that a request of `model` can take at `phase`
    /// names an admission that is on ([`Engine::admits_for`]): the model's
    /// requests are charged and judged, and no other model's are. An encode
    /// request is asked its admission at its entry where this says so
    /// (`encode::decision::asks_its_admission`).
    /// Found once a list beside the two words above, and read as they are.
    ///
    /// [`Engine::admits_for`]: crate::engine::Engine::admits_for
    pub(super) fn admits_ahead(&self, spec: &AppliedSpec, model: &str, phase: Phase) -> bool {
        self.ahead_of(spec, model, phase).2
    }

    /// The list's three words for a decision of `phase` for `model`:
    /// [`Self::reads_signal`], [`Self::asks_ahead`], then
    /// [`Self::admits_ahead`]. The list's cell keeps them for the model and
    /// the phase it was first asked for.
    ///
    /// The cell is read first, with nothing made for a first asking
    /// ([`Self::ahead_first`]). Made ahead of the read, the closures of
    /// that asking were written to the stack at every call: 7 to 14
    /// instructions a single request asked ahead, counted with Callgrind.
    #[inline]
    fn ahead_of(&self, spec: &AppliedSpec, model: &str, phase: Phase) -> (bool, bool, bool) {
        match self.ahead.get() {
            Some((named, asked, words)) if **named == *model && *asked == phase => *words,
            Some(_) => ahead_found(spec, model, phase),
            None => self.ahead_first(spec, model, phase),
        }
    }

    /// [`Self::ahead_of`] at a list's first asking: the cell takes the
    /// words of this model and phase. Cold and out of line: a list comes
    /// here once, and a second caller that meets it at its first asking.
    #[cold]
    #[inline(never)]
    fn ahead_first(&self, spec: &AppliedSpec, model: &str, phase: Phase) -> (bool, bool, bool) {
        let find = || ahead_found(spec, model, phase);
        let (named, asked, words) = self.ahead.get_or_init(|| (model.into(), phase, find()));
        if **named == *model && *asked == phase {
            *words
        } else {
            find()
        }
    }
}

/// The three words of a list ([`PoolMembers::ahead_of`]) as the document
/// says them for `model` at `phase`: whether a decision reads a named
/// signal, whether a made single request is asked a word ahead, and whether
/// a binding the model's requests can take names an admission that is on.
///
/// Out of line and cold: a list asks it once, and a request of another
/// model or phase than the list's first asks it by itself. In line, the
/// word of an admission kept one register more on the road that reads the
/// list's cell: three instructions a decision, counted with Callgrind.
#[cold]
#[inline(never)]
fn ahead_found(spec: &AppliedSpec, model: &str, phase: Phase) -> (bool, bool, bool) {
    let engine = spec.engine();
    let reads = engine.needs_for(model, phase).signal_cells;
    let admits = engine.admits_for(model, phase);
    let asked = admits || engine.holds_labels_for(model, phase);
    (reads, reads || asked, admits)
}

/// A request's maker as the road of a request asked a word ahead takes it
/// ([`decide`]): every maker, under a trait object's name of its own. The
/// decision that road makes for a request it lends cells is so compiled
/// for this name alone and stays in line there. The labels' road takes its
/// maker by [`RequestMaker`] itself ([`binding_labels::decide`]): as a
/// second caller of that one decision it put it out of line, and a request
/// that reads a signal ran 43 instructions more, counted with Callgrind.
pub(super) trait Maker: RequestMaker {}

impl<M: RequestMaker> Maker for M {}

/// One made single request's decision where it is asked a word ahead
/// ([`PoolMembers::asks_ahead`]). Under a document a binding of which
/// holds its workers to labels it is the labels' road's
/// ([`binding_labels::decide`]). Under any other the request's profile
/// reads a named signal, and it is decided with its list's signal cells in
/// its facts ([`lend`]).
///
/// Under a document that turns an admission on, the request is judged
/// here first ([`admitted::judge`]), and then decided by the labels' road,
/// which decides a request whose binding lists no label as it stands, with
/// its cells where its profile reads a signal. A request that a limit of
/// its admission refuses is shed ahead of both, and decided no further
/// ([`admitted::charge`]). A request held by an
/// admission that keeps a booking is answered or decided by the hold
/// ([`hold::single`]), behind the judge's answer. So the decision every
/// other request takes holds no instruction of an admission. A document of
/// signals alone pays the one test it paid, of the word that says either
/// ([`InForce::labels_road`](super::document::InForce)), and a document
/// of labels one more behind it.
///
/// Out of line: a document that reads no signal and holds no binding to
/// labels pays one test for the two, in the function that decides a made
/// single request. Under a document that holds no binding to labels, a
/// request whose profile reads no signal is not decided here
/// ([`PoolMembers::reads_signal`]): it is decided as its maker made it,
/// and no stage of it holds a signal's column. One whose profile reads a
/// signal pays the labels' test, this function's first.
///
/// `maker` is the request's own, taken as a trait object, so this function
/// is compiled once for each kind of asker ([`Maker`]). `late` is handed
/// on with it ([`Loaded::decide_into`]). `asker` is for the limits' step
/// and the hold alone: a controller's word of the ask ([`hold::Asker`]),
/// or a host's own value of no size ([`hold::NoAsker`]), for which its
/// call passes no word.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "what the decision of a request with no cells takes, its host's word of the hold, and the word its shadow said"
)]
pub(super) fn decide<'a, 'k>(
    own: Loaded<'_, '_>,
    request: &mut Request<'a>,
    members: &'a PoolMembers,
    maker: &dyn Maker,
    late: Option<&Made<'_, '_>>,
    asker: impl Into<Option<&'k hold::Asker>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    said: &mut Option<Beside>,
) -> Decision {
    if own.document.labels_road {
        if own.document.admits {
            // A call that decides again decides the same request: it is
            // judged at the call's first ask, as a pair is.
            if super::made::first_ask(late) {
                // The limits come ahead of the hold: the request is
                // charged first where an admission states a limit, and one
                // that a limit in `enforce` refuses leaves here with its
                // shed.
                let asker: Option<&hold::Asker> = asker.into();
                if own.document.charges {
                    // A limit of tokens keeps the word of its charge: the
                    // request takes a road of its own, tested here, behind
                    // the word that a limit stands at all. An ask that a
                    // controller decides takes it too, with its asker's
                    // word: the controller keeps the word of the charge
                    // under the lease that it files.
                    if own.document.settles {
                        return settling(
                            own, request, members, maker, late, asker, loads, now, said,
                        );
                    }
                    // The size is its asker's word where a controller
                    // states one, and the placing call's own otherwise.
                    let own_size = || super::made::body_tokens(late);
                    let stated = asker.map_or_else(own_size, |asker| asker.body_tokens);
                    let facts = &request.facts;
                    let refused = admitted::charge(own, facts, stated, FIRST, late, asker, now);
                    if let Some(refused) = refused {
                        return refused;
                    }
                }
                // An admission that keeps a booking answers a request of a
                // band it holds, and decides one that passes
                // ([`hold::single`]).
                let judged = admitted::judge(own, &request.facts, &[members], late, loads, now);
                if let Some(load_limits) = judged {
                    return hold::single(
                        own,
                        load_limits,
                        request,
                        members,
                        maker,
                        late,
                        asker,
                        loads,
                        now,
                        said,
                    );
                }
            } else if own.document.settles {
                // A later ask of a host's own call charges nothing and
                // takes the word of the charge made again. A controller's
                // entry hands no call's request: each of its asks is a
                // first ask.
                let asker: Option<&hold::Asker> = asker.into();
                if asker.is_none() {
                    return settling(own, request, members, maker, late, None, loads, now, said);
                }
            }
        }
        return binding_labels::decide(
            own, request, members, maker, late, loads, now, said, Unstepped,
        );
    }
    lend(
        own, request, members, maker, late, loads, now, said, Unstepped,
    )
}

/// The road of a request under a document that states a limit of tokens:
/// [`decide_estimating`] for a host's own request where one of the
/// document's limits states the budget of an input kind
/// ([`InForce::limits_estimate`](super::document::InForce::limits_estimate)),
/// and [`decide_settling`] otherwise. `asker` is what a controller says of
/// an ask that it decides: such an ask takes [`decide_settling`] under any
/// document, charged as there.
///
/// In line at [`decide`]'s two asks. A document whose limits state no
/// input kind pays that one test, and a host's own request under one that
/// states a kind runs no frame of the other road.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "what the decision of a request with no cells takes, its host's word of the hold, and the word it leaves beside itself"
)]
fn settling<'a>(
    own: Loaded<'_, '_>,
    request: &mut Request<'a>,
    members: &'a PoolMembers,
    maker: &dyn Maker,
    late: Option<&Made<'_, '_>>,
    asker: Option<&hold::Asker>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    said: &mut Option<Beside>,
) -> Decision {
    if own.document.limits_estimate && asker.is_none() {
        // A limit states the budget of an input kind: a host's own request
        // may owe its charge inside its decision.
        return decide_estimating(own, request, members, maker, late, loads, now, said);
    }
    decide_settling(own, request, members, maker, late, asker, loads, now, said)
}

/// [`decide`] under a document that states a limit of tokens, for each ask
/// of a made single request. Such a document turns
/// an admission on, so each of its requests that is asked a word ahead
/// takes the labels' road, and [`decide`] sends it here from its
/// admission's arm: at a call's first ask behind the word that a limit
/// stands, at a later ask behind the word that an admission is on. So a
/// document that turns no admission on tests the word nowhere.
///
/// Ahead of the labels' road stand the limits' step that keeps the word
/// of the charge ([`admitted::charge_keeping`]) and, at the call's first
/// ask, the judge and the hold, as under any admission. A request whose
/// word names a limit of tokens says so in `said` ([`Beside::Kept`]). The
/// word of a host's own request is kept behind its pick, under its seed,
/// with its booking where the hold booked its part
/// ([`hold::single_charged`]) or alone
/// ([`hold::charged`]), as behind a booking of load limits that read the tokens
/// left to prefill. The pass that issues the decision issues that pick
/// a lease whatever else the document hears of one, and the lease's end
/// trues the limits up by the word. Every other request keeps nothing and
/// takes the lease its document gives it: one whose admission states no
/// limit of tokens, one whose binding names no admission, and one that no
/// limit of tokens took.
///
/// `asker` is what a controller says of an ask that it decides
/// ([`hold::Asker`]), and none for a request of a host's own process. The
/// limits' step charges the size that the asker states and reads its
/// ticket, and the hold takes its word. The word of such a request's
/// charge is kept under no seed: it waits with the thread that decides
/// the request ([`hold::charged_unfiled`], [`left`]). That thread's filing
/// keeps it under the lease that it files, and that lease's end trues the
/// limits up there. So two of a controller's requests that state one seed
/// never share a word, whichever of them is filed first.
///
/// A later ask of a call and a retry charge nothing and take the word
/// made again, so the request is trued up at the end of whichever of its
/// decisions is sent. The charge's step says what each such word gives
/// back: a retry's gives nothing ([`admitted::charge_keeping`]).
///
/// A function of its own, out of line: a document that states no limit of
/// tokens runs none of it.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "what the decision of a request with no cells takes, its host's word of the hold, and the word it leaves beside itself"
)]
fn decide_settling<'a>(
    own: Loaded<'_, '_>,
    request: &mut Request<'a>,
    members: &'a PoolMembers,
    maker: &dyn Maker,
    late: Option<&Made<'_, '_>>,
    asker: Option<&hold::Asker>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    said: &mut Option<Beside>,
) -> Decision {
    // The size is its asker's word where a controller states one, and the
    // placing call's own otherwise.
    let own_size = || super::made::body_tokens(late);
    let stated = asker.map_or_else(own_size, |asker| asker.body_tokens);
    let facts = &request.facts;
    let word = match admitted::charge_keeping(own, facts, stated, FIRST, late, asker, now) {
        Ok(word) => word,
        Err(refused) => return refused,
    };
    behind_charge(
        own, request, members, maker, late, asker, loads, now, said, word,
    )
}

/// [`decide_settling`] behind the limits' step: the judge and the hold at
/// the call's first ask, the labels' road, and the word of the charge kept
/// behind the request's pick, where it names a limit of tokens. `asker` is
/// what a controller says of the ask, as [`decide_settling`] takes it: the
/// word of such a request's charge waits with the deciding thread
/// ([`left`]). In line at its two callers, each of which charged the
/// request by a step of its own.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "what the decision of a request with no cells takes, its host's word of the hold, the word it leaves beside itself and the word of its charge"
)]
fn behind_charge<'a>(
    own: Loaded<'_, '_>,
    request: &mut Request<'a>,
    members: &'a PoolMembers,
    maker: &dyn Maker,
    late: Option<&Made<'_, '_>>,
    asker: Option<&hold::Asker>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    said: &mut Option<Beside>,
    word: Charged,
) -> Decision {
    let charged = word.any();
    // A controller's request keeps no word under its seed: the word waits
    // with this thread for the filing, and the hold is handed none of it.
    let kept = if asker.is_some() { Charged::NONE } else { word };
    if super::made::first_ask(late) {
        let judged = admitted::judge(own, &request.facts, &[members], late, loads, now);
        if let Some(load_limits) = judged {
            let decision = hold::single_charged(
                own,
                load_limits,
                request,
                members,
                maker,
                late,
                asker,
                loads,
                now,
                said,
                kept,
            );
            if charged {
                left(said, asker, &decision, word);
            }
            return decision;
        }
    }
    let decision = binding_labels::decide(
        own, request, members, maker, late, loads, now, said, Unstepped,
    );
    if charged {
        if asker.is_none() {
            hold::charged(own, &decision, Key::Seed(decision.trace().seed), word);
        }
        left(said, asker, &decision, word);
    }
    decision
}

/// Behind the decision of a request that a limit of tokens charged, as the
/// road's last step. `said` says that the word of the charge is kept,
/// beside what its shadow said there ([`Beside::Kept`]). A controller's
/// request, which states its `asker`, leaves that word with the deciding
/// thread ([`hold::charged_unfiled`]): the engine kept it under no seed,
/// and the thread's filing keeps it under the lease that it files.
fn left(
    said: &mut Option<Beside>,
    asker: Option<&hold::Asker>,
    decision: &Decision,
    word: Charged,
) {
    Beside::keep(said);
    if asker.is_some() {
        hold::charged_unfiled(decision, word);
    }
}

/// [`decide_settling`] under a document one of whose limits states the
/// budget of an input kind
/// ([`InForce::limits_estimate`](super::document::InForce::limits_estimate)).
/// The limits' step first looks ([`admitted::charge_looking`]). A request
/// that owes its charge inside its decision takes the road that charges it
/// there, by the estimate of its cached part, with the hold's step behind
/// the charge ([`hold::single_estimated`]). Every other request was
/// charged by that step as under any document that states a limit of
/// tokens, and is decided as there.
///
/// A function of its own, out of line: a document whose limits state no
/// input kind pays one test for it, and runs none of it.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "what the decision of a request with no cells takes, and the word it leaves beside itself"
)]
fn decide_estimating<'a>(
    own: Loaded<'_, '_>,
    request: &mut Request<'a>,
    members: &'a PoolMembers,
    maker: &dyn Maker,
    late: Option<&Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    said: &mut Option<Beside>,
) -> Decision {
    let stated = super::made::body_tokens(late);
    let word = match admitted::charge_looking(own, &request.facts, stated, FIRST, late, now) {
        Ok(admitted::Looked::Kept(word)) => word,
        Ok(admitted::Looked::Owed(owed)) => {
            return hold::single_estimated(
                own, &owed, request, members, maker, late, loads, now, said,
            );
        }
        Err(refused) => return refused,
    };
    behind_charge(
        own, request, members, maker, late, None, loads, now, said, word,
    )
}

/// One made single request's decision where its profile reads a named
/// signal: the decision every made single request takes over its snapshot
/// ([`Loaded::decide_with_loads`]), made over a copy of the request
/// with its list's signal cells in its facts. The cells a caller put on the
/// request are not read: under no snapshot the copy carries none.
///
/// The cells are made of `loads`, the one snapshot the decision reads its
/// records from, and held here to the decision's end: the copy borrows
/// them, so it ends here too, and the request's entry issues by the
/// request it made. The cells are in the copy's facts from the decision's
/// first read. So the keyed read, which asks the profile's filters of a
/// pin's worker, reads them, and so does a shadow profile behind the live
/// one. A request the decision declines was lent them all the same.
///
/// `maker` is the request's own, handed on with the copy: where the
/// request's host lends a tree or a placement map, the copy's decision asks
/// it for the request's entry there. It is a trait object at both callers,
/// so the copy's decision is no second caller of the decision a request
/// with no cells takes: as one, it put that decision out of line for every
/// request. In line at its two callers, each under its own name for the
/// maker ([`Maker`]). `stepped` is the road's word of a step, handed on
/// with the copy ([`Stepped`]).
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "what the decision of a request with no cells takes, the word its shadow said and the road's word of a step"
)]
pub(super) fn lend<M: RequestMaker + ?Sized, S: Stepped>(
    own: Loaded<'_, '_>,
    request: &mut Request<'_>,
    members: &PoolMembers,
    maker: &M,
    late: Option<&Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    said: &mut Option<Beside>,
    stepped: S,
) -> Decision {
    let spec = &own.document.spec;
    let live = Live::of_front(spec.engine(), &own.clock, now, loads, None);
    let records = members.records(spec, &own.clock);
    let held = records.cells(members.workers(), &live);
    let mut lent = Request {
        facts: RequestFacts {
            signal_cells: held.as_ref().and_then(HeldCells::cells),
            ..request.facts
        },
        ..*request
    };
    // The binding the labels' road lent the request goes on with the
    // copy: the word names the facts it was stated for, and the copy's
    // are others.
    let _lending = spec.engine().lend_on(&request.facts, &lent.facts);
    let decision =
        own.decide_with_loads(&mut lent, members, maker, late, loads, now, said, stepped);
    hand_back(request, &lent);
    decision
}

/// The signal cells one decision of a pair lends its two sides, the
/// prefills' first: for each side whose profile reads a named signal, its
/// own list's cells of the decision's snapshot ([`PoolRecords::cells`]).
/// The prefill list is asked for the prefill phase and the decode list for
/// the decode phase ([`PoolMembers::reads_signal`]). `None` for a side that
/// reads no signal, and for both under no snapshot, where every worker
/// reads no value.
///
/// `first` says the decision is the pair's first. The decode decided again
/// asks no prefill stage, so its prefill side is lent nothing. Its decode
/// side is lent the cells of `live`, the snapshot of its own call, and
/// never those the pair's first decision read.
///
/// The cells are held by the caller to the decision's end, and the pair's
/// pools carry them
/// ([`PairPools`](crate::engine::framework::PairPools)): the engine writes
/// each side's facts itself, so no copy of the request is made, and cells
/// a caller put on the request are read by neither side.
///
/// Called behind the two lists' records' writes. A write converts its
/// list's reports where the list holds none of the decision's snapshot,
/// and the cells are made by that conversion: so a side's cells are mostly
/// its list's own, by one read. A decision that was not the one to convert
/// writes the cells of its own snapshot. The calling thread keeps one
/// buffer for that, the one the last side to write its own gave back.
/// Where both sides write their own, the second allocates, and the first
/// grows that buffer where its list needs more room than the buffer has.
///
/// Out of line: a document that reads no signal pays one test for it, in
/// the pair's decision ([`PairLists::decide`]), which hands the engine's
/// values of its two lists as `members`, the prefills' first. That test is
/// of the document's own word ([`InForce::signals`]): a document that asks
/// ahead for its labels or an admission alone makes no call here, and
/// neither list is asked a word.
///
/// [`InForce::signals`]: super::document::InForce::signals
/// [`PairLists::decide`]: super::pair::PairLists::decide
/// [`PoolRecords::cells`]: crate::engine::records::PoolRecords::cells
#[inline(never)]
pub(super) fn sides(
    [prefill, decode]: [&PoolMembers; 2],
    spec: &AppliedSpec,
    clock: &DecisionClock,
    live: &Live<'_>,
    model: &str,
    first: bool,
) -> [Option<HeldCells>; 2] {
    let lent = |members, phase| side(members, spec, clock, live, model, phase);
    let prefills = if first {
        lent(prefill, Phase::Prefill)
    } else {
        None
    };
    [prefills, lent(decode, Phase::Decode)]
}

/// The signal cells one decision lends one side: its list's own cells of
/// the decision's snapshot ([`PoolRecords::cells`]), where the side's
/// profile reads a named signal. The list is asked for `phase`
/// ([`PoolMembers::reads_signal`]). `None` for a side that reads no signal,
/// and under no snapshot. The one function that makes a side's cells: a
/// pair's decision takes each of its two by it ([`sides`]), and an encode
/// request's decision its encoders' too ([`three`]).
///
/// [`PoolRecords::cells`]: crate::engine::records::PoolRecords::cells
#[inline]
fn side(
    members: &PoolMembers,
    spec: &AppliedSpec,
    clock: &DecisionClock,
    live: &Live<'_>,
    model: &str,
    phase: Phase,
) -> Option<HeldCells> {
    if !members.reads_signal(spec, model, phase) {
        return None;
    }
    let records = members.records(spec, clock);
    records.cells(members.workers(), live)
}

/// The signal cells one decision of an encode request over its three lists
/// lends its three sides: the prefills', the decodes', the encoders'. The
/// pair's two are a pair's first decision's ([`sides`]). The encoders' are
/// their own list's cells where the encode profile reads a named signal:
/// the encoder list is asked for the encode phase ([`side`]). `None` for a
/// side that reads no signal, and for all three under no snapshot.
///
/// The cells are held by the caller to the decision's end. The pair's
/// pools carry the pair's two and the encode pool the encoders'
/// ([`EncodePool::signal_cells`]): the engine writes each side's facts
/// itself, and numbers a side's cells again with the rows it admits for
/// the request's items and with the encoders it offers a key.
///
/// Called behind the three lists' records' writes, as [`sides`] is behind
/// two. The calling thread keeps one buffer for a decision that writes its
/// own cells, the last such side's. Where all three sides write their own,
/// the second and the third allocate, and the first grows that buffer
/// where its list needs more room than the encoders' left.
///
/// Out of line: a document that reads no signal pays one test for it, in
/// the three lists' decision ([`EncodeLists::decide`]), which hands the
/// engine's values of its three lists as `members`. A document that asks
/// ahead for its admission alone, with no label and no named signal,
/// makes this call all the same: one test stands here for it, no list is
/// asked a word, and no side is lent a cell. That test stands here and
/// not at the call, where it costs the pass's two loops over the workers
/// one stack read a worker each.
///
/// [`EncodeLists::decide`]: super::encode::EncodeLists::decide
/// [`EncodePool::signal_cells`]: crate::engine::framework::EncodePool::signal_cells
#[inline(never)]
pub(super) fn three(
    [prefill, decode, encoders]: [&PoolMembers; 3],
    spec: &AppliedSpec,
    clock: &DecisionClock,
    live: &Live<'_>,
    model: &str,
) -> [Option<HeldCells>; 3] {
    if !spec.needs().signal_cells {
        return [None, None, None];
    }
    let [prefills, decodes] = sides([prefill, decode], spec, clock, live, model, true);
    let encoders = side(encoders, spec, clock, live, model, Phase::Encode);
    [prefills, decodes, encoders]
}

/// Writes into `request` every fact a decision writes, from `lent`, the
/// copy the decision was made over: the request's entry issues by the
/// request, so what a decision wrote must stand there.
///
/// A decision writes one fact today, its instant
/// ([`RequestFacts::now_micros`]), which the issue reads as the lease's. A
/// decision that comes to write another fact hands it back here.
pub(super) fn hand_back(request: &mut Request<'_>, lent: &Request<'_>) {
    request.facts.now_micros = lent.facts.now_micros;
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/signals/tests/mod.rs"]
mod tests;
