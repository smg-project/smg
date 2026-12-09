//! A keyed decision over rows read one at a time.
//!
//! A decision that reads its pool whole is handed every row, written for it
//! ([`Engine::decide`]). A host that keeps its workers where it always kept
//! them pays for each row it writes, and a keyed request asks about few of
//! them: its key's pin is one row, and a ring's walk is the key's owner and
//! the workers behind it. Here such a request is decided over rows its host
//! reads when the decision asks for one ([`PoolRows`]). They are the rows its
//! key names, and on one road a few more: beside a key kept on a worker that
//! is over its thresholds, the places next to that worker's in the pool are
//! read for the overload veto's word ([`BESIDE`] of them at the most),
//! whether a scorer named them or not. No other row is read.
//!
//! The answer is the whole decision's: the same targets in the same order,
//! the same session verdict and the same mark of a lifted veto. Its trace
//! counts no survivors, as a draw's counts none. Wherever the rows read
//! cannot say what the whole decision would answer, nothing is decided here
//! and the host asks the whole decision, which reads every row. No request
//! is refused here and none is shed.

use std::cell::Cell;

use super::{
    places, shadow_index, slot, trace_ordered, vetoed, Engine, Entry, Filter, Marks, Plan, Profile,
};
use crate::{
    engine::{
        decision::{Decision, Pick, Targets, Trace, MAX_TARGETS},
        sticky_sessions::{SessionRule, SessionVerdict},
        view::{Candidate, Constraints, PoolFacts, RequestFacts, WorkerId},
    },
    stages::{filters::NotOverloaded, pickers::target_of},
};

/// The most places read beside a kept key's worker for the overload veto's
/// word ([`Engine::walk_ring`]). A walk of every target reads as many rows
/// behind the one it hands out, [`MAX_TARGETS`] less one: the read keeps
/// that walk's bound.
const BESIDE: u32 = MAX_TARGETS as u32 - 1;

/// A pool's rows as a keyed decision reads them: one at a time, by place,
/// from wherever their host keeps them.
///
/// A row read here is the row a whole decision of the same instant is handed
/// at that place: its fixed fields, its health and its counts as they stand,
/// and `position` its place.
pub trait PoolRows {
    /// How many rows the pool holds.
    fn len(&self) -> usize;

    /// Whether the pool holds no row.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The row at `place`; `None` past the pool's end.
    fn read(&self, place: u32) -> Option<Candidate>;

    /// The place of the row whose id is `id`; `None` where the pool holds no
    /// such row. A session's pin names its worker by id. In a pool where
    /// two rows carry one id a pin names neither of them: such a pool
    /// answers `None` for every id, and its pins are followed by the whole
    /// decision.
    fn place_of(&self, id: WorkerId) -> Option<u32>;

    /// The generation of the document the rows are read under: the trace's
    /// ([`Trace::generation`]).
    fn generation(&self) -> u64;
}

impl Engine {
    /// Whether the keyed decision ([`Self::decide_keyed_among`]) can answer
    /// the request of `facts` at all: a binding of its phase under the
    /// single plan pins a key or walks a ring, and the request carries a
    /// session key or states a place on a ring. A pin is followed for a
    /// session key alone, and a ring is walked from a place the request
    /// states, so every answer of that decision stands behind this word. A
    /// caller that would pay to ask it asks this first: a request with no
    /// key then pays these tests and nothing else.
    #[inline]
    pub(crate) fn may_key(&self, facts: &RequestFacts<'_>) -> bool {
        self.keyed[slot(facts.phase)]
            && (!facts.session_key.is_none() || !facts.ring_positions.is_empty())
    }

    /// The decision of a keyed request of the single plan, over rows read
    /// one at a time: [`Self::decide`]'s answer for it, at the cost of the
    /// rows the key names.
    ///
    /// Two requests are decided here:
    ///
    /// - **A session's pin.** Under a binding's sessions rule, a request
    ///   whose key holds a pin goes to the pin's worker: the first of the
    ///   key's pins whose row every filter of the profile keeps, where that
    ///   row is under the rule's cap. One row is read for a pin, whatever
    ///   the profile's scorers are: the whole decision takes a standing
    ///   pin behind its filters and asks no scorer.
    /// - **A ring's walk.** Under a profile whose one scorer places a keyed
    ///   request by itself ([`Scorer::own_by_place`]), the request goes to
    ///   the workers its key reaches on the ring its caller lent
    ///   ([`RequestFacts::ring`]), the owner first. A key the whole
    ///   decision keeps on its worker over the overload veto is walked
    ///   with that veto read as lifted: the binding steers, the request
    ///   carries a session key and the profile is of the one shape that
    ///   keeps a key.
    ///
    /// A session key under a sessions rule is the rule's alone: with no pin
    /// that stands it is left to the whole decision, which may claim it,
    /// and no ring is walked for it.
    ///
    /// `None` wherever the whole decision would answer from more than these
    /// rows, and the host then asks it ([`Self::decide`]): a key with no pin
    /// that stands, a pin at its cap, a request that is lent no ring or
    /// states no place on it, a walk whose scorer says its rule ran out
    /// (the stock ring's does with a row of the pool not asked, once eight
    /// rows were refused or its ring ended short of four kept), a kept key
    /// whose every row read is over its thresholds (the whole decision
    /// says whether the veto left the pool nobody), a binding with a shadow,
    /// a profile that opens a scope or draws, a profile whose filters
    /// cannot be asked of one row alone ([`Filter::row_wise`]), a request
    /// that carries an affinity column, a request its host holds to places
    /// of the pool ([`Constraints::places`]), and every plan but the single
    /// one.
    ///
    /// A row is read here by its place, a pin's and a walk's alike,
    /// whatever places the request may take. The whole decision opens its
    /// set with those places, so a request held to any is its to answer.
    ///
    /// A pick made here states no holding, as [`Self::decide`]'s states
    /// none. A host that feeds a scorer the request's holders, and keeps
    /// for each pick the worker a prompt was sent to, does both around the
    /// whole decision. For a pin followed here it asks no scorer, and what
    /// it keeps is by the rule's own word of a request it places
    /// (`rule_placed`): nothing where the rule keeps the request from the
    /// profile, as a gateway's own sticky map keeps a pinned request from
    /// its policy, and where the request is the profile's own, what it
    /// keeps behind the whole decision's pick.
    ///
    /// The session table is read once, under one lock: a key that holds a
    /// pin has its idle time renewed by that read, whether a pin of it is
    /// followed here or the request is left to the whole decision, and of
    /// any other key nothing is written.
    ///
    /// The rows are taken for regular workers': a key keeps its worker over
    /// the overload veto among those alone, and the rows read here do not
    /// say the pool's roles. A host whose pool holds a worker of another
    /// role asks the whole decision.
    ///
    /// [`Scorer::own_by_place`]: super::Scorer::own_by_place
    pub fn decide_keyed<R: PoolRows>(
        &self,
        facts: &RequestFacts<'_>,
        rows: &R,
        cx: &Constraints<'_>,
    ) -> Option<Decision> {
        self.decide_keyed_among(facts, rows, cx, true, || false)
    }

    /// [`Self::decide_keyed`] for a host that says whether every row of the
    /// pool is a regular worker's (`regular`): over any other pool the
    /// key's walk reads the overload veto as it stands.
    ///
    /// `first_alone` is the word of a caller that reads the first target
    /// of the decision and no other: a ring's walk then hands out the
    /// first row it keeps, alone ([`Self::walk_ring`]). The caller is asked
    /// where a ring's walk is reached and nowhere else: a request no ring
    /// walks pays nothing for the word. A pin is one target under either
    /// word.
    pub(crate) fn decide_keyed_among<R: PoolRows>(
        &self,
        facts: &RequestFacts<'_>,
        rows: &R,
        cx: &Constraints<'_>,
        regular: bool,
        first_alone: impl FnOnce() -> bool,
    ) -> Option<Decision> {
        // No binding of the phase pins a key or walks a ring: one test.
        if !self.keyed[slot(facts.phase)] {
            return None;
        }
        let (entry, index, profile) = self.resolve_of(facts, facts.phase)?;
        let Entry {
            binding,
            holders_by: _,
            sides: _,
            glob: _,
            covered: _,
            placing,
            vetoed,
            sides_placed: _,
            #[cfg(feature = "in-process")]
                pair_drawn: _,
            override_allowed: _,
            labels: _,
            #[cfg(feature = "in-process")]
                stands: _,
            canary: _,
        } = entry;
        if binding.plan != Plan::Single {
            return None;
        }
        // A column of another length is refused by the whole decision. It
        // is asked behind the binding: beside the first test the two fold
        // into one branch, and every request then reads its column's length.
        if !facts.affinity.is_empty() {
            return None;
        }
        let shadow = shadow_index(binding, facts.phase);
        let at = usize::from(index);
        let marks = self.marks[at];
        // A shadow reads the rows its live decision was handed, and a
        // stage's scope is opened over them: the whole decision's, each.
        if shadow.is_some() || marks.scoped() {
            return None;
        }
        // A request held to places is the whole decision's, which opens
        // its set with them: no row is read by its place here.
        if places::stated(cx) {
            return None;
        }
        if let Some(rule) = &binding.sessions {
            if !facts.session_key.is_none() {
                return self.follow_pin(index, rule, facts, rows, cx);
            }
        }
        // No rule governs the key. A picker that leaves the placement to
        // its rule's assignment places over every row, and so does a
        // profile whose scorer places nothing by itself. A profile that
        // draws is the draw's, over rows or over engines. A request that is
        // lent no ring, or states no place on it, is placed over every row.
        let drawn = Marks::DRAWS_FIRST | Marks::JOINED | Marks::EVERY_HOLDER | Marks::ENGINES;
        let draws = marks.first() & drawn != 0;
        let unplaced = facts.ring.is_none() || facts.ring_positions.is_empty();
        if marks.by_assignment() || !marks.owns() || draws || unplaced {
            return None;
        }
        // The kept key's form: its walk reads the overload veto as lifted.
        let kept =
            marks.keyed() && regular && vetoed::keeps_its_key(binding, *placing, *vetoed, facts);
        // The walk is compiled once for each word of its caller: one that
        // reads every target runs no step of the other's.
        if first_alone() {
            self.walk_ring::<R, true>((index, profile), facts, rows, cx, kept)
        } else {
            self.walk_ring::<R, false>((index, profile), facts, rows, cx, kept)
        }
    }

    /// A keyed request under a sessions rule, where one of its key's pins
    /// stands: the pick of that pin, as the rule's whole decision makes it
    /// ([`Self::decide`]). That decision narrows the pool by the profile's
    /// filters and takes the first of the key's pins among the rows kept. A
    /// row every filter keeps is among them, and while one is, no soft
    /// filter steps aside: so the first pin whose own row every filter
    /// keeps is that pin.
    ///
    /// The pins are read once, by the read that renews the idle time of a
    /// key that holds a pin ([`SessionTable::pins_renewed`]): no lock of
    /// the table is held while the filters are asked. The whole decision
    /// renews the key behind filters that kept a row, so the one request
    /// the two differ on is that of a key with a pin whose pool every
    /// filter refuses: its key is renewed here, and there it is not.
    ///
    /// [`SessionTable::pins_renewed`]: crate::engine::sticky_sessions::SessionTable::pins_renewed
    fn follow_pin<R: PoolRows>(
        &self,
        index: u16,
        rule: &SessionRule,
        facts: &RequestFacts<'_>,
        rows: &R,
        cx: &Constraints<'_>,
    ) -> Option<Decision> {
        debug_assert!(self.may_key(facts), "a pin is followed for a session key");
        let key = facts.session();
        let test = self.row_test_at(index, facts, cx)?;
        let pins = self.sessions.pins_renewed(key, facts.now_micros, rule);
        let pinned = pins
            .iter()
            .filter(|pin| **pin != WorkerId(0))
            .filter_map(|pin| rows.read(rows.place_of(*pin)?))
            .find(|row| test.keeps(row))?;
        // At its cap a pin puts the request to the stages again, over every
        // row the filters keep.
        if Self::at_cap(rule, &pinned) {
            return None;
        }
        // The pin is followed: the sweep its key's read owes runs now, as
        // the whole decision's read runs it behind filters that kept a row.
        self.sessions.sweep_owed(facts.now_micros);
        let mut targets = Targets::new();
        targets.push(target_of(&pinned));
        // The rule's pin placed the request, as in the whole decision, and
        // the pick carries the rule's word of it on both paths. The engine
        // over worker lists reads that word behind this entry's answer as
        // behind the whole decision's: by it a followed pin is told to the
        // stages or kept from them, and its prompt handed to the record or
        // not, the same on both.
        targets.by_rule(rule.rule_placed);
        Some(Decision::Pick(Pick {
            targets,
            trace: trace(index, facts, rows.generation(), [(pinned.id, 1.0)]),
            session_verdict: SessionVerdict::Pinned,
        }))
    }

    /// A keyed request of a profile whose one scorer places it by itself:
    /// the scorer's walk over the workers it names, each found in the pool
    /// by its id, every filter of the profile asked about each row read,
    /// and the rows kept handed out in the walk's order. The trace scores
    /// each a step under the one before it, by the scorer's share of the
    /// profile's weights: the whole decision's scores of the stock ring's
    /// walk, to the bit. How many rows the walk reads is the scorer's rule:
    /// the stock ring's walk reads eleven at most.
    ///
    /// `kept` is the form of a key kept on its worker over the overload
    /// veto ([`Engine::keep`]): the filters read that veto as lifted. The
    /// whole decision then marks a pick the lift alone made possible, which
    /// it knows by a pass over every row. A row here that the filters keep
    /// and that stands under the veto as it is says the pool was not
    /// emptied, and the pick carries no mark. Where none does, the whole
    /// decision answers.
    ///
    /// `FIRST` is the word of a caller that reads the first target and no
    /// other ([`Self::decide_keyed_among`]). Under it the first row kept
    /// is handed out alone: its caller reads no target behind it, and the
    /// walk is asked for that one row ([`Scorer::own_by_place_most`]). A
    /// scorer that ends its walk there asks about no place behind it. One
    /// whose walk goes on by its own rule has the rows it names behind
    /// that row counted as kept and not read.
    ///
    /// Under `kept` that one row may be over its thresholds, kept by the
    /// lifted veto alone, and the veto's word is then owed of another row.
    /// The word is the pool's and not the ring's: any row the filters keep
    /// that stands under the veto says it. So the walk's own question is
    /// put to the places next to the handed row's, in the pool's order and
    /// round its end, [`BESIDE`] of them at the most and each once, until
    /// one says it. A place asked there names no target: it is read for
    /// the word alone. A place the filters refuse counts among them. So
    /// does one the walk refused ahead of the handed row: it is asked
    /// there as any other. The kept key's form is the plain ring's alone,
    /// whose walk ends at its one row: the scorer is asked once, and no
    /// ring is walked a second time for the word.
    ///
    /// The word is a constant of the walk, which is compiled once for
    /// each: a caller that reads every target runs no step of the other's.
    ///
    /// [`Scorer::own_by_place_most`]: super::Scorer::own_by_place_most
    fn walk_ring<R: PoolRows, const FIRST: bool>(
        &self,
        (index, profile): (u16, &Profile),
        facts: &RequestFacts<'_>,
        rows: &R,
        cx: &Constraints<'_>,
        kept: bool,
    ) -> Option<Decision> {
        debug_assert!(self.may_key(facts), "a ring is walked from a stated place");
        let weighted = profile.scorers.first()?;
        let stage = &weighted.scorer;
        // The stage's share of the profile's weights, as the whole pass
        // folds it into a score: a weight's share of itself need not be
        // one.
        let share = weighted.sole_share();
        let lifted = Constraints {
            overload_lifted: true,
            ..*cx
        };
        let test = self.row_test_at(index, facts, if kept { &lifted } else { cx })?;
        let mut targets = Targets::new();
        let mut steps = [(WorkerId(0), 0.0); MAX_TARGETS];
        // Whether a row the filters keep stands under the veto as it is.
        let stands = Cell::new(false);
        // The place of the row handed out last: the one row a caller of
        // the first target is handed.
        let first_place = Cell::new(0);
        let mut keep = |place: u32| {
            // The one target its caller reads is named. A place asked
            // behind it names no target: it is counted as kept and not
            // read, or, where the kept key's word is still owed, read for
            // that word alone.
            let behind = FIRST && !targets.is_empty();
            if behind && (!kept || stands.get()) {
                return true;
            }
            let Some(row) = rows.read(place) else {
                return false;
            };
            if !test.keeps(&row) {
                return false;
            }
            stands.set(stands.get() | NotOverloaded.keep(facts, &row, cx));
            if behind {
                return true;
            }
            if let Some(step) = steps.get_mut(targets.len()) {
                let rank = targets.len() as f32 / MAX_TARGETS as f32;
                *step = (row.id, share * (1.0 - rank));
            }
            targets.push(target_of(&row));
            if FIRST {
                first_place.set(place);
            }
            true
        };
        let place_of = |id| rows.place_of(id);
        // One row is the whole of what a caller of the first target reads.
        let most = if FIRST { 1 } else { MAX_TARGETS };
        let handed = stage.own_by_place_most(facts, rows.len(), most, &place_of, &mut keep);
        // The kept key's word, where the one row handed out is over its
        // thresholds: the walk's own question is put to the places next to
        // that row's, in the pool's order and round its end, never its own
        // again, until a row says the word. Each is read once here. A
        // place the walk refused may be one of them: it is asked as any
        // other and counts among them.
        if FIRST && kept && handed == 1 && !stands.get() {
            let (len, first) = (rows.len() as u32, first_place.get());
            for step in 1..len.min(BESIDE + 1) {
                keep((first + step) % len);
                if stands.get() {
                    break;
                }
            }
        }
        // The rows handed out are the rows kept; behind a first row handed
        // out alone the walk counted rows it did not read. A walk that
        // counts a row and kept none names no target: the whole decision
        // answers, under either word.
        let named = targets.len();
        let stands = stands.get();
        if handed == 0 || named == 0 || (handed != named && !FIRST) || (kept && !stands) {
            return None;
        }
        Some(Decision::Pick(Pick {
            targets,
            trace: trace(
                index,
                facts,
                rows.generation(),
                steps.into_iter().take(named),
            ),
            session_verdict: SessionVerdict::None,
        }))
    }
}

/// The trace of a decision made over the rows it read alone
/// ([`trace_ordered`]): `best` names the rows handed out, best first, each
/// with its score, and no survivor is counted, as behind a draw. The pool's
/// facts such a decision holds are the generation its rows are read under.
fn trace(
    profile: u16,
    facts: &RequestFacts<'_>,
    generation: u64,
    best: impl IntoIterator<Item = (WorkerId, f32)>,
) -> Trace {
    let pool = PoolFacts {
        generation,
        ..PoolFacts::default()
    };
    trace_ordered(profile, facts, &pool, best)
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/framework/keyed/tests.rs"]
mod tests;
