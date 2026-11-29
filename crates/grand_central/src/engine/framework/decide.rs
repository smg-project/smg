//! One decision: how the engine places a request by one profile over one
//! list of candidates. The functions are the engine's own, in a block of
//! this module.
//!
//! [`Engine::decide`] makes the decision: the `single` plan, or one encode
//! item of the `epd` plan. [`Engine::decide_keeping`] makes the same
//! decision for a request whose shadow will be asked, and under a sessions
//! rule it keeps in the scratch what it learned of the request's key. Both
//! are [`Engine::decide_as`], the body of the two entries.
//! [`Engine::shadow`] makes the binding's decision with its shadow profile
//! on the same rows, or none where the phase resolves to no shadow.
//! [`Engine::unlent`] gives a request's facts with no ring lent and no
//! place stated where a shadow profile reads a lent ring by another place
//! than a live profile states on it, and none where the facts stand.
//!
//! Under `in-process`, four more serve a host that writes a row's record
//! when the decision asks about the row. `Engine::drawn_for` gives the
//! draw that such a host may ask of a request's facts before the rows'
//! records are written, or none. `Engine::decide_drawn` makes the decision
//! that is such a draw's. `Engine::decide_claimed` makes it for a draw
//! that claims, or answers none, and its host then asks the whole
//! decision. `Engine::asks_standing` says whether a draw over a pool of a
//! given size is asked only where its host expects every row kept.
//!
//! This module is a child of the framework's because these functions read
//! private fields of the engine and call private functions of that module
//! as they stand.

// The imports under `cfg(doc)` hold names that only doc links of this
// module use.
#[cfg(doc)]
use super::Picker;
use super::{
    all_reports_current, column_fits, debug_assert_cells, debug_assert_indexed, debug_assert_named,
    engines::{run_engines, run_owned},
    profile_index, rows_not_written, run_drawn, run_encode, run_ranked, run_whole, shed, vetoed,
    Engine, Entry, HeadPlaces, Marks, Plan, Scratch, Set, DRAW_FROM,
};
#[cfg(feature = "in-process")]
use super::{places, run_drawn_written, Drawn};
#[cfg(all(doc, feature = "in-process"))]
use super::{DRAWS_BY_ITS_TEST, DRAWS_TWO, WRITTEN_PAIR_FROM};
#[cfg(doc)]
use crate::engine::view::AffinityRows;
use crate::engine::{
    decision::{Decision, ShedReason, Trace, AFFINITY_COLUMN, BINDING},
    view::{Candidate, Constraints, Phase, PoolFacts, RequestFacts},
};
#[cfg(feature = "in-process")]
use crate::{
    document::spec::Assignment,
    engine::{
        decision::{LiftedVeto, Target},
        sticky_sessions::{Claim, SessionVerdict},
        view::WorkerId,
    },
};

impl Engine {
    /// One profile over `candidates`: the `single` plan, or one encode item
    /// of the `epd` plan (the request's phase is `Encode` and the plan's
    /// compatibility and vision rules filter the pool before the profile);
    /// under a `single` binding's sessions rule a keyed request goes to its
    /// pinned worker first, and a profile whose picker leaves the placement
    /// to that rule is placed by its assignment. Every other request of a
    /// profile whose picker draws first ([`Picker::draw_first`]) is decided
    /// by the rows it draws where the pool is large enough, and by the whole
    /// pass under that size or when the draw keeps nobody. A picker that
    /// takes turns ([`Picker::takes_turns`]) draws under that size too, over
    /// a pool that lends its own word ([`PoolFacts::word`]). A picker the rows
    /// named join ([`Picker::joined_by_named`]) draws for a request that
    /// names rows and for no other. A pass the overload veto leaves nobody is
    /// put to the binding's all-vetoed rule: the request goes to the
    /// least-vetoed worker, or is shed where the binding says so. A pool the
    /// liveness doubt leaves nobody is put to the rule's second tier under
    /// either word: the request goes to a doubted worker, and where the
    /// binding sheds to one under its thresholds alone. A shed stands where
    /// the pool stays empty with those vetoes lifted. Where the binding
    /// steers, a keyed request of a profile that places by the session key is
    /// decided with the overload veto lifted, so the key keeps its worker;
    /// under a sessions rule with an in-flight cap, only where the host holds
    /// the key's counts ([`RequestFacts::session_counted`]). The request's
    /// affinity column is empty or holds one entry a candidate; any other is
    /// refused, as a decline under the stage name `affinity-column`. Rows
    /// named in the column's place ([`AffinityRows`]) are read as the host
    /// derived them: a debug build asserts that they stand for the pool. A
    /// profile that shows its rows to a plugin is declined over rows that
    /// carry a mask beside them, under the stage name `written-rows`
    /// ([`Self::reads_for`]).
    pub fn decide(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        self.decide_as::<false>(facts, pool, candidates, cx, scratch)
    }

    /// [`Self::decide`] for a request whose shadow will be asked
    /// ([`Self::shadow`]). It makes the same decision. Under a sessions
    /// rule it also keeps in the scratch what it learned of the request's
    /// key: the key's pins, and the pins the table held at a claim it
    /// lost. The shadow takes each where this decision took it, since the
    /// commit between the two moves the pins. A decision
    /// that answers before it reads its key keeps none, and leaves none
    /// of an earlier decision.
    /// A host that shadows a request decides it through this entry, each
    /// time it decides it.
    pub fn decide_keeping(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        // No reading yet: one an earlier decision left is no word of this
        // request, which may answer before it reads its key.
        scratch.sessions_found.forget();
        self.decide_as::<true>(facts, pool, candidates, cx, scratch)
    }

    /// Whether a draw over a pool of `rows` rows is asked only where its
    /// host expects every row kept (a list that stands, under a request
    /// that names no row refused): a pool under the floor of every
    /// profile's draw
    /// ([`DRAW_FROM`]) and at or over the least a draw is asked from
    /// before the records are written ([`WRITTEN_PAIR_FROM`], where every
    /// profile of the document draws two rows; no size in any other
    /// document). The host of the records asks its list first and
    /// [`Self::drawn_for`] behind it: two compares say so, and no binding
    /// is resolved for a list that does not stand.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn asks_standing(&self, rows: usize) -> bool {
        (self.written_least..DRAW_FROM).contains(&rows)
    }

    /// The draw a plain single decision of `facts` is, over a pool of
    /// `rows` rows whose host writes a row's record when the decision asks
    /// about the row ([`Self::decide_drawn`]). `None` where
    /// [`Self::decide`] would not decide these facts by its draw at once,
    /// or the profile's draw may not be asked before the records
    /// ([`DRAWS_BY_ITS_TEST`]): that host writes every row and asks
    /// [`Self::decide`]. One draw is asked where [`Self::decide`] reads
    /// the pool whole: a picker that draws two rows ([`DRAWS_TWO`]) draws
    /// over a pool of [`WRITTEN_PAIR_FROM`] rows or more in a document
    /// whose every profile draws so, by the rule its whole pass places the
    /// request by.
    ///
    /// The conditions are the ones [`Self::decide`] comes to its draw
    /// under, in its order: the binding the request resolves to; no column
    /// of affinity facts, which is one entry a written row; no scope to
    /// open, no assignment that places and no key that lifts a veto; no
    /// sessions rule over a keyed request, but one that leaves a key with
    /// no pin to a profile that takes turns and whose filters are one test
    /// of a row: that draw claims ([`Drawn::claims`]), and its host asks
    /// [`Self::decide_claimed`]; no encode item; no list of the
    /// pool's engines for a profile that decides over them; a pool of
    /// [`DRAW_FROM`] rows or more, or of [`WRITTEN_PAIR_FROM`] under a
    /// picker that draws two rows beside no other kind of profile; and a
    /// profile that draws for every
    /// request, or for this one, which names rows. A smaller pool is
    /// written whole, also where [`Self::decide`] then draws over it for
    /// a picker that takes turns. `pool` is read for its list of engines
    /// alone.
    ///
    /// A pool under [`DRAW_FROM`] rows is asked about only where its host
    /// expects every row kept ([`Self::asks_standing`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn drawn_for(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        rows: usize,
    ) -> Option<Drawn> {
        if rows < self.written_least || !facts.affinity.is_empty() {
            return None;
        }
        let (entry, index, _) = self.resolve(facts.model, facts.phase)?;
        let at = usize::from(index);
        if rows < self.written_from.get(at).copied().unwrap_or(usize::MAX) {
            return None;
        }
        let marks = self.marks[at];
        let binding = &entry.binding;
        let keyed = binding.sessions.is_some()
            && binding.plan == Plan::Single
            && !facts.session_key.is_none();
        let encode = matches!(
            (binding.plan, facts.phase),
            (Plan::Epd { .. }, Phase::Encode)
        );
        if !marks.asks_nothing_first() || encode {
            return None;
        }
        if marks.first() & (Marks::ENGINES | Marks::OWNS) != 0 && !pool.engines.is_empty() {
            return None;
        }
        let ahead = marks.ahead();
        let draws =
            ahead == Marks::DRAWS_FIRST || (facts.named.is_some() && ahead & Marks::JOINED != 0);
        if !draws {
            return None;
        }
        // Under a rule that leaves a key with no pin to the profile, the
        // whole decision places such a key by the list's own turn behind
        // its pass ([`Self::pool_turn`]): that turn is this draw. Held to
        // a profile whose filters fold into one test of a row, which says
        // of a row what the pass says of it. The key is asked about last:
        // a request with none pays the tests it paid before.
        if keyed
            && !(marks.turns()
                && entry.placing == Assignment::Delegate
                && self.row_tests[at].is_some())
        {
            return None;
        }
        Some(Drawn {
            index,
            vetoed: entry.vetoed,
            claims: keyed,
        })
    }

    /// [`Self::decide`] for a decision that is a draw's ([`Self::drawn_for`]
    /// said so of these facts and this pool), by a host that keeps the
    /// fixed half of its rows and writes a row's record when the decision
    /// asks about the row.
    ///
    /// `fixed` are the pool's rows with no live value, in the pool's order,
    /// and `rows` is the host's buffer of as many rows. `write` is handed a
    /// fixed row and the buffer's row at its place, and writes the whole
    /// record there: it is called for each row the draw asks about, for
    /// each row the request names, and for every row where the draw keeps
    /// nobody and the whole pass decides. The decision is the one
    /// [`Self::decide`] makes over the same rows written whole, from
    /// [`DRAW_FROM`] rows on. Under that size [`Self::decide`] reads such
    /// a pool whole and this is its picker's draw ([`DRAWS_TWO`]): the
    /// same rule and, with every row kept, the same two rows; behind it
    /// the trace counts no survivors, as behind every draw. No lock and no
    /// allocation beyond the stages' own.
    #[cfg(feature = "in-process")]
    #[expect(
        clippy::too_many_arguments,
        reason = "one decision's inputs, and the host's two halves of a row: the fixed rows, the buffer and the write"
    )]
    pub(crate) fn decide_drawn(
        &self,
        drawn: Drawn,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        fixed: &[Candidate],
        rows: &mut [Candidate],
        write: &mut dyn FnMut(&Candidate, &mut Candidate),
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        // The plain entry decides: a debug build keeps it for the shadow's
        // stop on a mix of the two.
        #[cfg(debug_assertions)]
        {
            scratch.kept_last = false;
        }
        // The draw's two words go apart, a register each: the three
        // fields of a `Drawn` are handed as one packed word.
        run_drawn_written(
            self,
            drawn.index,
            drawn.vetoed,
            facts,
            pool,
            fixed,
            rows,
            write,
            cx,
            &mut scratch.single,
        )
    }

    /// [`Self::decide_drawn`] for a draw that claims ([`Drawn::claims`]): a
    /// keyed request under a sessions rule that leaves a key with no pin to
    /// a profile that takes turns. The steps are the whole decision's, in
    /// its order ([`Self::decide`]), with the row the list's word points at
    /// in the place of the pass over the pool: that row is read with
    /// nothing added to the word, and where the profile's filters keep it
    /// the pool is not emptied; the key is read, which starts its idle
    /// time; the draw takes the list's turn; and the worker the draw leads
    /// with is claimed for the key. A claim another request took first is
    /// settled as the whole decision settles it: its worker leads where
    /// the filters keep its row, and no alternate at the rule's cap stands
    /// behind it.
    ///
    /// `None` where the whole decision answers by another way, with no
    /// turn taken and nothing written that it does not write again at the
    /// same instant: a pool that lends no word, a retry, a request held to
    /// places, a key that holds a pin, and a turn whose row is refused,
    /// which says nothing of the pool. The host asks it over rows that each
    /// carry an id of their own: behind a standing claim the rule's cap is
    /// asked of the rows the draw kept. `None` too, behind the draw, where
    /// the standing claim's worker is at the rule's cap: the whole decision
    /// hands the key on by one more placement. The host then writes every
    /// row and asks [`Self::decide`].
    ///
    /// Out of line: a draw that claims nothing holds one test and none of
    /// this.
    #[cfg(feature = "in-process")]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "one decision's inputs, and the host's two halves of a row, as decide_drawn takes them"
    )]
    pub(crate) fn decide_claimed(
        &self,
        drawn: Drawn,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        fixed: &[Candidate],
        rows: &mut [Candidate],
        write: &mut dyn FnMut(&Candidate, &mut Candidate),
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Option<Decision> {
        use std::sync::atomic::Ordering;

        let (word, tests) = (pool.word?, self.row_tests[usize::from(drawn.index)]?);
        if facts.attempt != 0 || !facts.tried.is_empty() || places::stated(cx) {
            return None;
        }
        let (entry, ..) = self.resolve(facts.model, facts.phase)?;
        let rule = entry.binding.sessions.as_ref()?;
        let key = facts.session();
        let free = [WorkerId(0); 2];
        // A pin that is down, at its cap or moved is the whole decision's.
        if self.sessions.pins_at(key, facts.now_micros) != free {
            return None;
        }
        let keeps = |row: &Candidate| {
            tests.keeps(facts, row, cx) && !(tests.masked(cx) && cx.masks(row.position))
        };
        let place = word.load(Ordering::Relaxed) as usize % fixed.len().max(1);
        let (head, row) = (fixed.get(place)?, rows.get_mut(place)?);
        write(head, row);
        let turned = *row;
        if !keeps(&turned) {
            return None;
        }
        // The whole decision reads the key behind a pass that kept a row.
        let pins = self.sessions.lookup(key, facts.now_micros, rule);
        if pins != free {
            return None;
        }
        // One read a row: the draw is handed the record read above.
        let mut once = |fixed: &Candidate, row: &mut Candidate| {
            if fixed.position == head.position {
                *row = turned;
            } else {
                write(fixed, row);
            }
        };
        let mut decision =
            self.decide_drawn(drawn, facts, pool, fixed, rows, &mut once, cx, scratch);
        // A shed and the all-vetoed rule's pick claim nothing.
        let Decision::Pick(pick) = &mut decision else {
            return Some(decision);
        };
        let first = pick.targets.first().map(|target| target.id);
        let (Some(first), LiftedVeto::None) = (first, pick.trace.lifted) else {
            return Some(decision);
        };
        pick.session_verdict = SessionVerdict::Pinned;
        match self.sessions.claim(key, pins, first, facts.now_micros) {
            Claim::Made(id) => pick.session_verdict = SessionVerdict::Claimed(id),
            // A full table records nothing of the key: the pick says no
            // verdict, and its commit passes the table by.
            Claim::NoRoom => pick.session_verdict = SessionVerdict::None,
            Claim::Standing(owner, _) => {
                // The first row of the standing worker the pass kept, in
                // the pool's order. Behind a draw that widened the rows
                // kept are every survivor. Behind a draw they are the rows
                // drawn: each row of the worker is found by its id, read
                // where the draw did not keep it, and asked the draw's
                // test.
                let kept = &scratch.single.kept;
                let stands = if pick.trace.drew_first() {
                    let of_owner = fixed.iter().filter(|head| head.id == owner);
                    of_owner
                        .filter_map(|head| {
                            let row = rows.get_mut(head.position as usize)?;
                            if !kept.contains(&head.position) {
                                once(head, row);
                            }
                            Some(*row)
                        })
                        .find(keeps)
                } else {
                    kept.iter()
                        .map(|&row| rows[row as usize])
                        .find(|row| row.id == owner)
                };
                if let Some(row) = stands {
                    if Self::at_cap(rule, &row) {
                        return None;
                    }
                    if owner != first {
                        pick.targets.lead(Target {
                            position: row.position,
                            id: row.id,
                            dp_rank: row.dp_rank,
                            pair: None,
                        });
                    }
                    Self::drop_alternates_at_cap(rule, rows, kept, &mut pick.targets);
                }
            }
        }
        Some(decision)
    }

    /// The body of the two entries. `KEEPS` is the keeping entry's form.
    /// It is a parameter of the type, so neither entry tests it. Always
    /// inlined: each entry is this body.
    #[inline(always)]
    fn decide_as<const KEEPS: bool>(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        // Which entry decides: a debug build keeps it for the shadow's
        // stop on a mix of the two.
        #[cfg(debug_assertions)]
        {
            scratch.kept_last = KEEPS;
        }
        let bare = Trace {
            seed: facts.seed,
            generation: pool.generation,
            ..Trace::default()
        };
        debug_assert_indexed(candidates);
        debug_assert_cells(facts.signal_cells, candidates);
        debug_assert_named(facts, candidates);
        if !column_fits(facts.affinity, candidates) {
            return shed(ShedReason::PolicyDeclined, AFFINITY_COLUMN, bare);
        }
        let Some((entry, index, profile)) = self.resolve(facts.model, facts.phase) else {
            return shed(ShedReason::PolicyDeclined, BINDING, bare);
        };
        let Entry {
            binding,
            glob: _,
            placing,
            vetoed,
            sides_placed: _,
            #[cfg(feature = "in-process")]
                pair_drawn: _,
        } = entry;
        // The single plan's rows, under the binding's word for a pool the
        // overload veto empties: every path below filters this set.
        let set = Set {
            candidates,
            class: None,
            partnered: None,
            fold: None,
            encode: false,
            vetoed: *vetoed,
        };
        let marks = self.marks[usize::from(index)];
        // A picker that leaves the placement to its rule is not asked: the
        // rule's pin takes a keyed request first, below, and the binding's
        // placing assignment places every other, under a rule or under none.
        let placed = || {
            marks.by_assignment()
                && binding.plan == Plan::Single
                && (binding.sessions.is_none() || facts.session_key.is_none())
        };
        // A plugin is shown each row as a record of the row's own fields:
        // its host hands rows written for the decision
        // ([`Self::reads_for`]). A mask beside the rows says they are not,
        // and the arm that would open the scope declines.
        let unwritten = || !cx.stalled.is_empty();
        // One arm a mark, the scope's and the assignment's first: a profile
        // under those two alone meets no test for the key.
        let _opened = if marks.asks_nothing_first() {
            None
        } else if marks.opens_first() {
            if unwritten() {
                return rows_not_written(bare, index);
            }
            let opened = profile.open(facts, candidates, pool);
            if placed() {
                return self.assign(profile, index, *placing, facts, pool, set, cx, scratch);
            }
            Some(opened)
        } else if marks.by_assignment() {
            if placed() {
                return self.assign(profile, index, *placing, facts, pool, set, cx, scratch);
            }
            None
        } else {
            // The key's mark: a keyed request keeps its key's worker over
            // the overload veto, where the binding steers.
            if marks.keyed_scope() && unwritten() {
                return rows_not_written(bare, index);
            }
            let opened = marks
                .keyed_scope()
                .then(|| profile.open(facts, candidates, pool));
            if vetoed::keeps_its_key(binding, *placing, *vetoed, facts)
                && vetoed::regular(candidates, cx)
            {
                let rule = binding.sessions.as_ref();
                // The lifted run stands in for the rule's overload tier. A
                // pool it leaves nobody is put to the liveness tier, by the
                // binding's own set.
                return self.keep::<KEEPS>(profile, index, rule, facts, pool, set, cx, scratch);
            }
            opened
        };
        if let Some(rule) = binding.sessions {
            if binding.plan == Plan::Single && !facts.session_key.is_none() {
                return self.decide_session::<false, KEEPS>(
                    profile, index, &rule, *placing, facts, pool, set, cx, scratch,
                );
            }
        }
        let buf = &mut scratch.single;
        // An encode item's rules are the whole pass's own: it never draws.
        if matches!(
            (binding.plan, facts.phase),
            (Plan::Epd { .. }, Phase::Encode)
        ) {
            return run_encode(profile, index, facts, pool, set, cx, buf);
        }
        // What may stand ahead of the whole pass is asked of the marks
        // once: the unit's runs, a draw or the ranks.
        let first = marks.first();
        if first != 0 {
            // Over a pool whose host lists its engines, at any pool size:
            // a picker whose unit is the engine decides by its draw over
            // them, and a scorer that places a keyed request by itself is
            // asked first. Where none is listed, or the scorer places
            // nothing, the paths below decide.
            if first & (Marks::ENGINES | Marks::OWNS) != 0 && !pool.engines.is_empty() {
                if marks.engines() {
                    return run_engines(self, index, facts, pool, set, cx, buf);
                }
                if marks.owns() && facts.ring_key() != 0 {
                    let owned = run_owned(self, index, facts, pool, candidates, cx, buf);
                    if let Some(decision) = owned {
                        return decision;
                    }
                }
            }
            // A draw or the ranks over a pool of `DRAW_FROM` rows or more:
            // the ranks' floor is the draw's. A turn's draw under the floor
            // is asked behind them.
            let ahead = marks.ahead();
            if ahead != 0 && candidates.len() >= DRAW_FROM {
                // A profile that draws for every request is the draw's at one
                // compare, the one it paid before the ranks: it holds no rank
                // mark, so its marks read `DRAWS_FIRST` alone ([`Marks::of`]).
                if ahead == Marks::DRAWS_FIRST {
                    return run_drawn(self, index, facts, pool, set, cx, buf);
                }
                // A picker the rows named join draws for a request that names
                // rows. The request is asked first: one that names none skips
                // the mark.
                if facts.named.is_some() && ahead & Marks::JOINED != 0 {
                    return run_drawn(self, index, facts, pool, set, cx, buf);
                }
                // A profile whose leading stages are ranks is asked by rank
                // where the draw left the decision and the host says that every
                // row of the pool holds a report ([`PoolFacts::reported`]). The
                // load stage costs a row without one from its reporting peers,
                // so of one in front it would say that it must be asked whole,
                // after the ranks were read: a pool not said to hold none is
                // asked whole at once. A configured age limit can make a
                // reported row use that same path.
                if marks.ranked()
                    && pool.reported
                    && self.max_report_age_ms.is_none_or(|max_age| {
                        all_reports_current(candidates, facts.now_micros, max_age)
                    })
                {
                    return run_ranked(self, index, facts, pool, set, cx, buf);
                }
            }
            // Under the floor a draw is asked of one kind of profile: one
            // whose picker takes turns, over a pool that lends its own
            // word. Its draw is the list's own turn, which the whole pass
            // does not take: it is the same decision at every pool size.
            // From the floor up such a profile's draw was asked above.
            if marks.turns() && pool.word.is_some() {
                return run_drawn(self, index, facts, pool, set, cx, buf);
            }
        }
        run_whole(self, index, facts, pool, set, cx, buf)
    }

    /// Make the binding's decision with its shadow profile on the same
    /// rows. The run only updates the shadow's stages and scratch. It
    /// claims and renews no session pin, and it is lent no word of the pool
    /// ([`PoolFacts::word`]): the live decision alone turns the list's
    /// rotation. It is lent the ring its request lends
    /// ([`RequestFacts::ring`]) only where it reads a ring by the live
    /// profile's kind of place: the place stated is the live profile's, so
    /// a shadow that reads a ring by another text places on its own ring.
    ///
    /// Make the request's live decision through [`Self::decide_keeping`]
    /// and hand this call its scratch, before the scratch decides again.
    /// Under a sessions rule that decision keeps there what it learned of
    /// the key: the key's pins, and the pins the table held at a claim it
    /// lost.
    /// The shadow of the same request (the same key, clock and seed) asks
    /// for neither again: it takes each where the live decision took
    /// it, and reads it against its own pins and its own pick. A claim's
    /// answer is never replayed: where no pin came in, that answer is the
    /// live pick, and a shadow of another profile keeps its own. So it
    /// decides by the sessions as the live decision found them, whether
    /// or not that decision is committed first: a commit moves the pins.
    /// With no keeping decision of the request on this scratch (behind
    /// [`Self::decide`] alone, or with another scratch), the shadow reads
    /// the pins as they stand.
    ///
    /// A host that shadows a request decides it through the keeping
    /// entry, each time it decides it. Behind a plain decision the
    /// scratch can still hold an earlier keeping decision's reading of
    /// the request. The shadow would start from it, and a debug build
    /// stops there.
    ///
    /// Returns `None` where the phase resolves to no shadow. When the live
    /// and shadow profiles need different sets of named affinity rows,
    /// supply the affinity column.
    pub fn shadow(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Option<Decision> {
        let (model, phase) = (facts.model, facts.phase);
        // The request's own binding and its shadow's placing beside it: by
        // the table where the engine holds one, and by a walk of the two
        // together where it holds none.
        let (entry, placing) = match &self.by_model {
            Some(by_model) => {
                let at = by_model.find(&self.bindings, model, phase)?;
                (self.bindings.get(at)?, self.shadow_placing.get(at)?)
            }
            None => {
                let mut bound = self.bindings.iter().zip(&self.shadow_placing);
                bound.find(|(entry, _)| entry.binding.matches_as(&entry.glob, model, phase))?
            }
        };
        let placing = (*placing)?;
        let index = entry.binding.shadow?;
        let profile = &self.profiles[usize::from(index)];
        let marks = self.marks[usize::from(index)];
        debug_assert_indexed(candidates);
        debug_assert_cells(facts.signal_cells, candidates);
        debug_assert_named(facts, candidates);
        if !column_fits(facts.affinity, candidates) {
            let trace = Trace {
                seed: facts.seed,
                generation: pool.generation,
                ..Trace::default()
            };
            return Some(shed(ShedReason::PolicyDeclined, AFFINITY_COLUMN, trace));
        }
        // The place a request states on a lent ring is the live profile's:
        // a shadow apart from it is lent none ([`Self::unlent`]).
        let live = profile_index(&entry.binding, facts.phase);
        let unlent = self.unlent(index, live.as_slice(), facts);
        let facts = unlent.as_ref().unwrap_or(facts);
        // The pool's own word counts the live decision's turns alone: a
        // shadow is lent none, and its picker turns a rotation of its own.
        let pool = &PoolFacts {
            word: None,
            ..*pool
        };
        let set = Set {
            candidates,
            class: None,
            partnered: None,
            fold: None,
            encode: false,
            vetoed: entry.vetoed,
        };
        let binding = &entry.binding;
        let keyed = !facts.session_key.is_none();
        let rule = binding.sessions.as_ref().filter(|_| keyed);
        if marks.by_assignment() && rule.is_none() {
            return Some(self.assign(profile, index, placing, facts, pool, set, cx, scratch));
        }
        if marks.keyed()
            && vetoed::keeps_its_key(binding, placing, entry.vetoed, facts)
            && vetoed::regular(candidates, cx)
        {
            // The binding's own set, as the live decision hands it: a pool
            // the lifted run leaves nobody is put to the liveness tier.
            return Some(match rule {
                Some(rule) => self.decide_with_session::<true, false, false, false>(
                    profile, index, rule, placing, facts, pool, set, cx, scratch,
                ),
                None => self.keep::<false>(profile, index, None, facts, pool, set, cx, scratch),
            });
        }
        if let Some(rule) = rule {
            return Some(self.decide_with_session::<false, false, false, false>(
                profile, index, rule, placing, facts, pool, set, cx, scratch,
            ));
        }
        let buf = &mut scratch.single;
        if !pool.engines.is_empty() {
            if marks.engines() {
                return Some(run_engines(self, index, facts, pool, set, cx, buf));
            }
            if marks.owns() && facts.ring_key() != 0 {
                if let Some(decision) = run_owned(self, index, facts, pool, candidates, cx, buf) {
                    return Some(decision);
                }
            }
        }
        let ahead = marks.ahead();
        if ahead != 0 && candidates.len() >= DRAW_FROM {
            if ahead == Marks::DRAWS_FIRST || (facts.named.is_some() && ahead & Marks::JOINED != 0)
            {
                return Some(run_drawn(self, index, facts, pool, set, cx, buf));
            }
            if marks.ranked()
                && pool.reported
                && self.max_report_age_ms.is_none_or(|max_age| {
                    all_reports_current(candidates, facts.now_micros, max_age)
                })
            {
                return Some(run_ranked(self, index, facts, pool, set, cx, buf));
            }
        }
        Some(run_whole(self, index, facts, pool, set, cx, buf))
    }

    /// `facts` with no ring lent and no place stated, a pair's decode
    /// side's own among them, where the shadow profile at `shadow`
    /// reads a lent ring by another place than one of the live profiles at
    /// `lives` states on it. The two read a ring by different kinds of
    /// place ([`Marks::ring_apart`]), or both place by heads and cut a
    /// request by different rules ([`HeadPlaces`]). The place a request
    /// states is its live profiles', so it is no place of such a shadow,
    /// which places on its own ring. A profile that reads no ring is apart
    /// from none, and a live profile that reads none states no place: its
    /// shadow under a single binding is stated one of its own inside its
    /// run ([`Self::shadow_ring_profile`]), and so is a side's shadow
    /// under a pair neither side of which reads a ring
    /// ([`Self::side_ring_profile`]).
    ///
    /// `None` where the facts stand: the request lends no ring, or the
    /// shadow is apart from no live profile.
    pub(super) fn unlent<'a>(
        &self,
        shadow: u16,
        lives: &[u16],
        facts: &RequestFacts<'a>,
    ) -> Option<RequestFacts<'a>> {
        facts.ring?;
        let marks = |at: u16| self.marks.get(usize::from(at)).copied().unwrap_or_default();
        let reads = |at: u16| {
            let places = self.head_places.get(usize::from(at));
            places.filter(|places| **places != HeadPlaces::Unread)
        };
        let apart = |&live: &u16| {
            let rules = (reads(shadow), reads(live));
            let heads = matches!(rules, (Some(own), Some(live)) if own != live);
            marks(shadow).ring_apart(marks(live)) || heads
        };
        lives.iter().any(apart).then_some(RequestFacts {
            ring: None,
            ring_positions: &[],
            decode_ring_positions: None,
            ..*facts
        })
    }
}
