//! A spec's named signals, made into cells for the decisions whose profiles read them; cells a
//! caller put on a request are not read.

use std::{sync::Arc, time::Instant};

use smg_worker::load::state::LoadSnapshot;

use super::{
    admitted, binding_labels, hold,
    made::Made,
    short_eq::eq as str_eq,
    single::{Stepped, Unstepped},
    tickets::found::keep_charged,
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
    pub(super) fn reads_signal(&self, spec: &AppliedSpec, model: &str, phase: Phase) -> bool {
        self.ahead_of(spec, model, phase).0
    }

    pub(super) fn asks_ahead(&self, spec: &AppliedSpec, model: &str, phase: Phase) -> bool {
        self.ahead_of(spec, model, phase).1
    }

    pub(super) fn admits_ahead(&self, spec: &AppliedSpec, model: &str, phase: Phase) -> bool {
        self.ahead_of(spec, model, phase).2
    }

    #[inline]
    fn ahead_of(&self, spec: &AppliedSpec, model: &str, phase: Phase) -> (bool, bool, bool) {
        match self.ahead.get() {
            Some((named, asked, words)) if str_eq(named, model) && *asked == phase => *words,
            Some(_) => ahead_found(spec, model, phase),
            None => self.ahead_first(spec, model, phase),
        }
    }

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

#[cold]
#[inline(never)]
fn ahead_found(spec: &AppliedSpec, model: &str, phase: Phase) -> (bool, bool, bool) {
    let engine = spec.engine();
    let reads = engine.needs_for(model, phase).signal_cells;
    let admits = engine.admits_for(model, phase);
    let asked = admits || engine.holds_labels_for(model, phase);
    (reads, reads || asked, admits)
}

/// Every maker under a trait object's name of its own, so the decision for a request it lends cells
/// is compiled for this name alone and stays in line.
pub(super) trait Maker: RequestMaker {}

impl<M: RequestMaker> Maker for M {}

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
            // A call that decides again decides the same request: it is judged at the call's
            // first ask, as a pair is.
            if super::made::first_ask(late) {
                // The limits come ahead of the hold: a request that a limit in `enforce`
                // refuses leaves here with its shed.
                let asker: Option<&hold::Asker> = asker.into();
                if own.document.charges {
                    // A limit of tokens keeps its charge's word, so the request takes a road of its
                    // own; so does a controller's ask, whose controller keeps that word under the
                    // lease it files.
                    if own.document.settles {
                        return settling(
                            own, request, members, maker, late, asker, loads, now, said,
                        );
                    }
                    let own_size = || super::made::body_tokens(late);
                    let stated = asker.map_or_else(own_size, |asker| asker.body_tokens);
                    let facts = &request.facts;
                    let refused = admitted::charge(own, facts, stated, FIRST, late, asker, now);
                    if let Some(refused) = refused {
                        return refused;
                    }
                }
                let p = (&[members][..], None);
                let judged = admitted::judge(own, &request.facts, (p, FIRST), late, loads, now);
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
                // A controller's entry hands no call's request, so each of its asks is a first ask.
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
        return decide_estimating(own, request, members, maker, late, loads, now, said);
    }
    decide_settling(own, request, members, maker, late, asker, loads, now, said)
}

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
        let p = (&[members][..], None);
        let judged = admitted::judge(own, &request.facts, (p, FIRST), late, loads, now);
        if let Some(load_limits) = judged {
            let _c = keep_charged(own, request.facts.seed, word);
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
            (word.cached() != 0).then(|| hold::finish_turn(own, &decision, late, now));
        }
        left(said, asker, &decision, word);
    }
    decision
}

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
    let _lending = spec.engine().lend_on(&request.facts, &lent.facts);
    let decision =
        own.decide_with_loads(&mut lent, members, maker, late, loads, now, said, stepped);
    hand_back(request, &lent);
    decision
}

/// A decode decided again asks no prefill stage, so its prefill side gets nothing; call this after
/// the two lists' records are written.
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

/// Call it behind the three lists' records' writes.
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

/// Every fact a decision writes must be copied back here, since the request's entry issues by the
/// request.
pub(super) fn hand_back(request: &mut Request<'_>, lent: &Request<'_>) {
    request.facts.now_micros = lent.facts.now_micros;
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/signals/tests/mod.rs"]
mod tests;
