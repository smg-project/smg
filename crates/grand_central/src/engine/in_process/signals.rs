//! A spec's named signals, made into cells for the decisions whose profiles read them.
//!
//! A spec declares named values of a worker's load report
//! ([`SignalSpec`](crate::document::spec::SignalSpec)); a stage reads one for each worker
//! ([`SignalColumn::read`](crate::load::SignalColumn::read)) from the request's facts
//! ([`RequestFacts::signal_cells`](crate::engine::RequestFacts::signal_cells)). The engine
//! makes them from the decision's load snapshot where a list's reports are converted
//! ([`PoolRecords::cells`](crate::engine::records::PoolRecords::cells)); cells a caller put on a request are not read.
//!
//! Who is lent them: a single request whose profile reads a signal ([`decide`]); each side
//! of a pair whose profile reads one, from that side's own list ([`sides`]); an encode
//! request decided as its pair, as a pair; one decided over its three lists, as a pair plus
//! its encoders' list's ([`three`]), whose encode side runs under its pair's binding, whatever
//! binding covers the encode phase first, and the encoders' list answers by that binding's
//! encode profile ([`Engine::needs_for`](crate::engine::framework::Engine::needs_for)).
//!
//! What a value is: unit and range at [`SignalColumn::write`](crate::load::SignalColumn::write),
//! ranks and age at [`signal_values`](crate::load::signal_values), a missing or partial report
//! at [`PoolRecords::write_cells`](crate::engine::records::PoolRecords::write_cells), maximum age
//! at [`SignalColumn::read`](crate::load::SignalColumn::read); the cells hold nothing of an
//! earlier snapshot.
//! A pushing worker's report holds its last record's named values alone, so a value reads as
//! none behind a record that left it out; but a one-rank report offers a fixed token count as
//! last stated, as old as that statement
//! ([`SchedulerLoadSnapshot::named_values`](smg_worker::worker::SchedulerLoadSnapshot::named_values)).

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

    /// Whether a made single request of `phase` for `model` is asked a word ahead
    /// of its decision ([`decide`]): its profile reads a named signal
    /// ([`Self::reads_signal`]), a binding the model's requests can take holds its
    /// workers to labels ([`Engine::holds_labels_for`]), or one names an admission
    /// that is on ([`Engine::admits_for`]). Where a fact of the request chooses among
    /// the model's bindings, every request of the model is asked, and the labels'
    /// road finds its binding ([`binding_labels::decide`]). A model no labelled
    /// binding can take is not asked for labels, under a labelled spec too.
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
    /// phase it was first asked for. The cell is read before anything is made
    /// for a first asking ([`Self::ahead_first`]), which would cost every call.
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

/// The three words of a list ([`PoolMembers::ahead_of`]) as the spec says
/// them for `model` at `phase`. Out of line and cold: a list asks it once,
/// and a request of another model or phase than the list's first asks it by
/// itself; in line, the admission's word held one register more on the road
/// that reads the list's cell.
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
/// ([`PoolMembers::asks_ahead`]). Under a spec that holds a binding's workers
/// to labels or turns an admission on, the labels' road decides it
/// ([`binding_labels::decide`]), with its cells where its profile reads a
/// signal. Under any other its profile reads a signal, and [`lend`] decides it.
///
/// Under an admission, at a call's first ask, the request is charged where a
/// limit is stated (one a limit refuses is shed, [`admitted::charge`]), then
/// judged ([`admitted::judge`]); one held by an admission that keeps a booking
/// goes to the hold ([`hold::single`]). Under a limit of tokens a first ask, and
/// a host's later ask, take [`settling`] instead. `asker` (a controller's
/// [`hold::Asker`], or a host's [`hold::NoAsker`]) is for the limits and the hold.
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
                // The limits come ahead of the hold: a request that a limit in
                // `enforce` refuses leaves here with its shed.
                let asker: Option<&hold::Asker> = asker.into();
                if own.document.charges {
                    // A limit of tokens keeps the word of its charge, so the
                    // request takes a road of its own; a controller's ask too,
                    // and its controller keeps that word under the lease it files.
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
                // A later ask of a host's own call charges nothing and takes
                // the word of the charge made again. A controller's entry hands
                // no call's request, so each of its asks is a first ask.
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

/// The road of a request under a spec that states a limit of tokens:
/// [`decide_estimating`] for a host's own request where a limit states the
/// budget of a part of the input
/// ([`InForce::limits_estimate`](super::document::InForce::limits_estimate)),
/// else [`decide_settling`], which a controller's ask (`asker`) always takes.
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
        // A limit states the budget of a part of the input: a host's own
        // request may owe its charge inside its decision.
        return decide_estimating(own, request, members, maker, late, loads, now, said);
    }
    decide_settling(own, request, members, maker, late, asker, loads, now, said)
}

/// [`decide`] under a spec that states a limit of tokens: the limits' step
/// that keeps the word of the charge ([`admitted::charge_keeping`]), of the size
/// the asker states or else the call's own, then [`behind_charge`]. `asker` is a controller's
/// word of an ask it decides ([`hold::Asker`]), none for a host's own request.
///
/// # Invariants
/// - A host's own request keeps its word under its pick's seed; the issuing pass
///   leases that pick whatever else the spec says; the lease's end trues the limits up.
/// - A controller's request keeps its word under no seed ([`left`]), so two of
///   its requests that state one seed never share a word.
/// - A later ask of a call and a retry charge nothing and take the word made
///   again; a retry's gives nothing back ([`admitted::charge_keeping`]).
/// - A request no limit of tokens took keeps nothing, and takes its spec's lease.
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

/// [`decide_settling`] behind the limits' step: at a call's first ask the
/// judge, and the hold for a request it holds ([`hold::single_charged`]);
/// otherwise the labels' road. A word that names a limit of tokens is kept
/// under a host's request's seed (in the hold's booking or by [`hold::charged`]),
/// and [`left`] records it. Each caller charged the request by its own step.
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

/// The last step for a request a limit of tokens charged: `said` says the
/// word of the charge is kept, beside what its shadow said ([`Beside::Kept`]).
/// A controller's request (`asker` set) leaves that word with the deciding
/// thread ([`hold::charged_unfiled`]), whose filing keeps it under its lease.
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

/// [`decide_settling`] for a host's own request where a limit states the budget
/// of a part of the input. The limits' step first looks ([`admitted::charge_looking`]).
/// A request that owes its charge inside its decision is charged there, by the
/// estimate of its cached part, with the hold behind it ([`hold::single_estimated`]);
/// every other was charged by that step and is decided as [`decide_settling`] does.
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
/// signal: [`Loaded::decide_with_loads`] over a copy of the request with its
/// list's cells of `loads` in its facts. Cells a caller put on the request
/// are not read: under no snapshot the copy carries none. The cells are held
/// to the decision's end and are in the facts from its first read, so the
/// keyed read and a shadow profile read them; a request the decision declines
/// was lent them all the same. What the decision wrote goes back ([`hand_back`]).
///
/// `maker` is the request's own, handed on with the copy: the copy's decision
/// asks it for the request's entry in a tree or placement map its host lends.
/// It is a trait object at both callers ([`Maker`]), so the copy's decision is
/// no second caller of the one a request with no cells takes.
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

/// The signal cells one decision of a pair lends its two sides, prefill first:
/// each side's own list's cells of the decision's snapshot where its profile
/// reads a named signal at its phase ([`side`]); `None` for a side that reads
/// none, and for both under no snapshot. The pair's pools carry them
/// ([`PairPools`](crate::engine::framework::PairPools)), held by the caller to
/// the decision's end; cells a caller put on the request are read by neither side.
///
/// `first` says the decision is the pair's first. A decode decided again asks
/// no prefill stage, so its prefill side is lent nothing, and its decode side
/// the cells of its own call's `live`, never the first decision's. Call it
/// behind the two lists' records' writes, so a side's cells are mostly its
/// list's own ([`PairLists::decide`](super::pair::PairLists::decide)).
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

/// The signal cells one decision lends one side: its list's own cells of the
/// decision's snapshot ([`PoolRecords::cells`](crate::engine::records::PoolRecords::cells))
/// where the side's profile reads a named signal at `phase`
/// ([`PoolMembers::reads_signal`]); `None` otherwise and under no snapshot.
/// The one function that makes a side's cells ([`sides`], [`three`]).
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
/// lends its sides: the prefills' and decodes' as a pair's first decision's
/// ([`sides`]), and the encoders' list's own where the encode profile reads a
/// named signal ([`side`]). `None` for a side that reads no signal, and for all
/// three under no snapshot or a spec that reads none.
///
/// The pair's pools carry two and the encode pool the encoders', held by the
/// caller to the decision's end ([`EncodePool::signal_cells`](crate::engine::framework::EncodePool::signal_cells)).
/// Call it behind the three lists' records' writes. A spec that asks ahead for an
/// admission alone calls it too ([`EncodeLists::decide`](super::encode::EncodeLists::decide)):
/// the spec's test stands here, not at the call, where it cost the pass's two
/// loops over the workers a stack read a worker each.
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
