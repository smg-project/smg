//! One side of a decision can be made once more with that side's shadow profile.

use std::cell::OnceCell;

#[cfg(feature = "in-process")]
use super::kept_decode;
use crate::{
    engine::{
        decision::{Decision, LiftedVeto, PairSide, Pick, ShedReason},
        framework::{
            held_to, keeps_its_first, live_sides, reason_of, run_side_lent, shed, vetoed,
            with_lent, AllVetoed, Buffers, Engine, Filter, Half, PairPools, Scratch, Set,
        },
        view::{Constraints, PoolFacts, RequestFacts, WorkerId},
    },
    policies::consistent_hashing::LentRing,
    stages::filters::HasCapacity,
};

impl Engine {
    pub(crate) fn shadows_side(&self, at: u32, side: PairSide) -> bool {
        let sides = self.shadow_sides.get(at as usize);
        sides.is_some_and(|sides| sides[side.index()].index().is_some())
    }

    pub(crate) fn side_apart(&self, at: u32, side: PairSide) -> bool {
        let sides = self.side_apart.get(at as usize);
        sides.is_some_and(|sides| sides[side.index()])
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn side_shown(&self, at: u32, side: PairSide) -> bool {
        let sides = self.shadow_sides.get(at as usize);
        sides.is_some_and(|sides| sides[side.index()].of::<true>().is_some())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the pair's entry and its inputs, beside the side and the live pick"
    )]
    #[cfg_attr(
        not(any(feature = "in-process", test)),
        expect(
            dead_code,
            reason = "the one caller is the engine over worker lists, built under `in-process`"
        )
    )]
    pub(crate) fn shadow_side<'l>(
        &self,
        at: u32,
        side: PairSide,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        pools: PairPools<'_>,
        cx: &Constraints<'_>,
        decode_cx: &Constraints<'_>,
        live: &Pick,
        scratch: &mut Scratch,
        lends: &dyn Fn(u16) -> Option<(&'l dyn LentRing, &'l [u64])>,
    ) -> Option<Decision> {
        self.shadow_side_as::<false>(
            at, side, facts, pool, pools, cx, decode_cx, live, scratch, lends,
        )
    }

    /// The prefill's shadow reads the classes in `scratch` as the pair's decision left them, so a
    /// caller hands the scratch that decision wrote.
    #[expect(
        clippy::too_many_arguments,
        reason = "the pair's entry and its inputs, beside the side and the live pick"
    )]
    #[inline(always)]
    pub(crate) fn shadow_side_as<'l, const SHOWN: bool>(
        &self,
        at: u32,
        side: PairSide,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        pools: PairPools<'_>,
        cx: &Constraints<'_>,
        decode_cx: &Constraints<'_>,
        live: &Pick,
        scratch: &mut Scratch,
        lends: &dyn Fn(u16) -> Option<(&'l dyn LentRing, &'l [u64])>,
    ) -> Option<Decision> {
        let index = self.shadow_sides.get(at as usize)?[side.index()].of::<SHOWN>()?;
        if self.side_apart(at, side) {
            return None;
        }
        scratch.single.reset_exclusions();
        scratch.decode.reset_exclusions();
        let profile = self.planned(index)?;
        let entry = self.bindings.get(at as usize)?;
        let lives = live_sides(&entry.binding);
        // The front vouched for the live pickers only. A shadow may take
        // turns without implementing the built-in rotation's pick_among.
        #[cfg(feature = "in-process")]
        scratch.turnless([false; 2]);
        let placed = self.places_side(entry, lives[side.index()], side, facts)
            && self.places_shadow(&entry.binding, index, facts);
        let came = facts;
        let unlent = self.unlent(index, held_to(&lives, side, facts), facts);
        let facts = unlent.as_ref().unwrap_or(facts);
        let (prefills, mut prefill_facts) = pools.side(PairSide::Prefill, facts)?;
        let (decodes, mut decode_facts) = pools.side(PairSide::Decode, facts)?;
        let asked = OnceCell::new();
        let lent = || *asked.get_or_init(|| self.side_ring_profile(at, side).and_then(lends));
        let ahead = self.marks[usize::from(index)].ring_filter();
        let ahead_lent = || if ahead { lent() } else { None };
        let defaulted = scratch.single.lifted;
        let &(_, vetoed) = self.shadow_rules.get(at as usize)?;
        let steers = vetoed == AllVetoed::Steer;
        // A rule that sheds admits no prefill behind an overloaded encoder.
        let own_places = pools.widened.filter(|_| !steers);
        let own_cx = Constraints {
            places: own_places.or(cx.places),
            ..*cx
        };
        let cx = &own_cx;
        Some(match side {
            PairSide::Prefill => {
                let _scope =
                    self.side_scope::<SHOWN>(index, &mut prefill_facts, prefills, pool, cx)?;
                let lifted_run = self.weighing_lift(index, vetoed, cx);
                let run_cx = lifted_run.as_ref().unwrap_or(cx);
                let refused = |run: &Decision| match run {
                    Decision::Shed(shed) => shed.reason != ShedReason::PolicyDeclined,
                    Decision::Pick(_) | Decision::Queue(_) => false,
                };
                let own = |classes: &[u32], buf: &mut Buffers| {
                    let set = Set::side(prefills, None, Some(classes));
                    run_side_lent(
                        profile,
                        index,
                        &prefill_facts,
                        pool,
                        set,
                        run_cx,
                        buf,
                        None,
                        None,
                        ahead,
                        &lent,
                    )
                };
                let ruled = |firsts: bool, scratch: &mut Scratch| {
                    let stated = with_lent(&prefill_facts, lent());
                    self.placed_prefill::<true>(
                        (firsts, false),
                        &entry.binding,
                        (index, &profile),
                        stated.as_ref().unwrap_or(&prefill_facts),
                        pool,
                        (prefills, pools.prefill_places),
                        run_cx,
                        None,
                        scratch,
                    )
                };
                let mut run = if placed {
                    ruled(false, scratch)
                } else {
                    own(&scratch.classes, &mut scratch.single)
                };
                // Unless a prefill waits on its limit alone, a shed among first partners runs the
                // side again over every open class, which stand in `firsts` behind the swap.
                let prefill_healthy =
                    self.session_needs_healthy(&entry.binding, index, false, &prefill_facts);
                let firsts_shed = scratch.among_first && refused(&run);
                let waits = firsts_shed && {
                    let stated = with_lent(&prefill_facts, ahead_lent());
                    let shown = stated.as_ref().unwrap_or(&prefill_facts);
                    let takes = Half::new(profile, index, shown, prefills, run_cx)
                        .with_healthy(prefill_healthy);
                    takes.waits_among(&scratch.classes)
                };
                if waits {
                    let limit = HasCapacity.name();
                    run = shed(reason_of(limit), limit, *run.trace()).of_side(PairSide::Prefill);
                } else if firsts_shed {
                    run = if placed {
                        ruled(true, scratch)
                    } else {
                        own(&scratch.firsts, &mut scratch.single)
                    };
                }
                if !waits && refused(&run) {
                    let live_decode = lives[PairSide::Decode.index()];
                    let live_decode_profile = self.planned(live_decode)?;
                    let whole = if unlent.is_some() {
                        Some(pools.side(PairSide::Decode, came)?.1)
                    } else {
                        None
                    };
                    let live_decode_facts = whole.as_ref().unwrap_or(&decode_facts);
                    let live_decode_healthy = self.session_needs_healthy(
                        &entry.binding,
                        live_decode,
                        true,
                        live_decode_facts,
                    );
                    let stated = with_lent(&prefill_facts, lent());
                    let shown = stated.as_ref().unwrap_or(&prefill_facts);
                    let sides = [
                        Half::new(profile, index, shown, prefills, cx)
                            .placed_by_rule(placed)
                            .with_healthy(prefill_healthy),
                        Half::new(
                            live_decode_profile,
                            live_decode,
                            live_decode_facts,
                            decodes,
                            decode_cx,
                        )
                        .with_healthy(live_decode_healthy),
                    ];
                    // The live decode's filters stood in the pair's decision, which is over; one
                    // that reads more than a row or holds a decision scope may answer otherwise.
                    if !sides[1].reads_rows_alone() {
                        return None;
                    }
                    // The step leaves the classes and the mark as it found
                    // them: the decode's shadow reads both behind this one.
                    let words = (steers, self.weighs(index));
                    let taken =
                        vetoed::shadow_prefill(sides, &pools, words, pool, scratch, defaulted);
                    run = taken.unwrap_or(run);
                }
                run
            }
            PairSide::Decode => {
                // Nor has it a decode to name beside a pair it would not have come to.
                if own_places.is_some() {
                    return None;
                }
                let prefill = live.targets.first()?;
                let class = prefills.get(prefill.position as usize)?.pair_class;
                let _scope =
                    self.side_scope::<SHOWN>(index, &mut decode_facts, decodes, pool, decode_cx)?;
                #[cfg(feature = "in-process")]
                let kept = |firsts| {
                    (!decode_cx.excluded.is_empty())
                        .then(|| {
                            kept_decode(
                                lives[PairSide::Decode.index()],
                                profile,
                                decode_cx,
                                pools.partner_id(class, firsts),
                            )
                        })
                        .flatten()
                };
                #[cfg(not(feature = "in-process"))]
                let kept = |_| None;
                if defaulted == LiftedVeto::None || vetoed != entry.vetoed {
                    // A different rule can change which veto the default
                    // lifts. Ask it over the partners the live pair read.
                    let firsts = scratch.among_first;
                    let classes = pools.partners(&class, firsts);
                    let partners = Set::side(decodes, Some(classes), None).ruled(vetoed);
                    if placed {
                        let stated = with_lent(&decode_facts, lent());
                        #[cfg(feature = "in-process")]
                        {
                            scratch.decode.kept_turn = kept(firsts);
                        }
                        self.placed_side::<true, true>(
                            &entry.binding,
                            index,
                            &profile,
                            stated.as_ref().unwrap_or(&decode_facts),
                            pool,
                            partners,
                            pools.decode_places,
                            decode_cx,
                            false,
                            None,
                            scratch,
                        )
                    } else {
                        run_side_lent(
                            profile,
                            index,
                            &decode_facts,
                            pool,
                            partners,
                            decode_cx,
                            &mut scratch.decode,
                            None,
                            kept(firsts),
                            ahead,
                            &lent,
                        )
                    }
                } else {
                    let decode_healthy =
                        self.session_needs_healthy(&entry.binding, index, true, &decode_facts);
                    let stated = with_lent(&decode_facts, lent());
                    let shown = stated.as_ref().unwrap_or(&decode_facts);
                    let half = Half::new(profile, index, shown, decodes, decode_cx)
                        .placed_by_rule(placed)
                        .with_healthy(decode_healthy);
                    half.usable(defaulted, steers, &mut scratch.decode);
                    let classes = pools.table.of(&class);
                    vetoed::paired_decode_with::<true>(
                        &half,
                        classes,
                        pool,
                        &mut scratch.decode,
                        false,
                        kept(false),
                    )
                }
            }
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the decode entry and its inputs, beside the binding"
    )]
    #[cfg_attr(
        not(any(feature = "in-process", test)),
        expect(
            dead_code,
            reason = "the one caller is the engine over worker lists, built under `in-process`"
        )
    )]
    pub(crate) fn shadow_decode_later<'l>(
        &self,
        at: u32,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        pools: PairPools<'_>,
        prefill: (WorkerId, u32),
        first_decode: Option<(WorkerId, u16)>,
        decode_cx: &Constraints<'_>,
        scratch: &mut Scratch,
        lends: &dyn Fn(u16) -> Option<(&'l dyn LentRing, &'l [u64])>,
    ) -> Option<Decision> {
        self.shadow_decode_later_as::<false>(
            at,
            facts,
            pool,
            pools,
            prefill,
            first_decode,
            decode_cx,
            scratch,
            lends,
        )
    }

    /// Hand the `scratch` [`Self::decide_decode`] wrote: it left there whether it read the held
    /// prefill's first partners, and the shadow reads the same partners.
    #[expect(
        clippy::too_many_arguments,
        reason = "the decode entry and its inputs, beside the binding"
    )]
    #[inline(always)]
    pub(crate) fn shadow_decode_later_as<'l, const SHOWN: bool>(
        &self,
        at: u32,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        pools: PairPools<'_>,
        prefill: (WorkerId, u32),
        first_decode: Option<(WorkerId, u16)>,
        decode_cx: &Constraints<'_>,
        scratch: &mut Scratch,
        lends: &dyn Fn(u16) -> Option<(&'l dyn LentRing, &'l [u64])>,
    ) -> Option<Decision> {
        let side = PairSide::Decode;
        let index = self.shadow_sides.get(at as usize)?[side.index()].of::<SHOWN>()?;
        if self.side_apart(at, side) {
            return None;
        }
        scratch.decode.reset_exclusions();
        let entry = self.bindings.get(at as usize)?;
        let lives = live_sides(&entry.binding);
        let placed = self.places_side(entry, lives[side.index()], side, facts)
            && self.places_shadow(&entry.binding, index, facts);
        let profile = self.planned(index)?;
        let unlent = self.unlent(index, held_to(&lives, side, facts), facts);
        let facts = unlent.as_ref().unwrap_or(facts);
        let (decodes, mut decode_facts) = pools.side(side, facts)?;
        let prefill = super::prefill_row(pools.prefills, prefill)?;
        // The call's own draw sequence, as its live decode's.
        decode_facts.seed = facts.seed;
        let _scope =
            self.side_scope::<SHOWN>(index, &mut decode_facts, decodes, pool, decode_cx)?;
        let class = prefill.pair_class;
        let &(_, vetoed) = self.shadow_rules.get(at as usize)?;
        let classes = pools.partners(&class, scratch.among_first);
        let partners = Set::side(decodes, Some(classes), None).ruled(vetoed);
        let lent = || self.side_ring_profile(at, side).and_then(lends);
        if placed {
            // The rule's run reads no `first_decode`, as the live call's reads none: the key's pin
            // answers it.
            let stated = with_lent(&decode_facts, lent());
            return Some(self.placed_side::<true, true>(
                &entry.binding,
                index,
                &profile,
                stated.as_ref().unwrap_or(&decode_facts),
                pool,
                partners,
                pools.decode_places,
                decode_cx,
                false,
                None,
                scratch,
            ));
        }
        Some(run_side_lent(
            profile,
            index,
            &decode_facts,
            pool,
            partners,
            decode_cx,
            &mut scratch.decode,
            first_decode.filter(|_| keeps_its_first(profile)),
            None,
            self.marks[usize::from(index)].ring_filter(),
            &lent,
        ))
    }
}
