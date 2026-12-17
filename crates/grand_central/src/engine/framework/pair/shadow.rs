//! One side of a decision can be made once more with that side's shadow
//! profile: [`Engine::shadow_side`] for a side of a pair's decision, and
//! [`Engine::shadow_decode_later`] for a decode decided after its
//! prefill. [`Engine::shadows_side`] says whether a pair binding names a
//! shadow for a side that the build found free to run.
//! [`Engine::side_apart`] says whether the build found that a side's
//! named shadow would be handed another column than its live side's pool
//! carries.

use std::cell::OnceCell;

#[cfg(doc)]
use crate::engine::framework::{side_reads_another_column, side_shadows, SideShadow};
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
    /// Whether the pair binding at `at` names a shadow for `side` that
    /// the build found free to run beside the live profile
    /// ([`side_shadows`]). That shadow is then due beside each decision
    /// the pair's profiles make, and a host says one that its run does
    /// not take as skipped: [`Self::shadow_side`], or
    /// [`Self::shadow_side_as`] for one that shows its rows to a plugin.
    pub(crate) fn shadows_side(&self, at: u32, side: PairSide) -> bool {
        let sides = self.shadow_sides.get(at as usize);
        sides.is_some_and(|sides| sides[side.index()].index().is_some())
    }

    /// Whether the shadow the pair binding at `at` names for `side` is
    /// not asked: its profile would be handed another column than the
    /// live side's pool carries ([`side_reads_another_column`]). A host
    /// says such a side's shadow as skipped.
    pub(crate) fn side_apart(&self, at: u32, side: PairSide) -> bool {
        let sides = self.side_apart.get(at as usize);
        sides.is_some_and(|sides| sides[side.index()])
    }

    /// Whether the shadow the pair binding at `at` names for `side`, one
    /// that is free to run ([`Self::shadows_side`]), shows its rows to a
    /// plugin ([`SideShadow::Shown`]). The run of a side that holds no
    /// scope says none for it ([`Self::shadow_side`]). The request waits
    /// for that side's answer, so a host states what the request has left
    /// and asks the side by its own word ([`Self::shadow_side_as`],
    /// [`Self::open_side_shadow`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn side_shown(&self, at: u32, side: PairSide) -> bool {
        let sides = self.shadow_sides.get(at as usize);
        sides.is_some_and(|sides| sides[side.index()].of::<true>().is_some())
    }

    /// One side of a pair's decision, made once more with that side's
    /// shadow profile, where its stages hold no scope
    /// ([`Self::shadow_side_as`]). `None` for a side whose shadow shows
    /// its rows to a plugin ([`SideShadow::Shown`]): no profile that holds
    /// a scope is run shut. Its caller asks that side by its own word,
    /// under what the request has left.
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

    /// One side of a pair's decision, made once more with that side's
    /// shadow profile over the rows its live side decided over. The
    /// prefill's shadow reads the prefills the live prefill was shown,
    /// those with a partner: their classes stand in `scratch` as the
    /// pair's decision left them, so a caller hands the scratch that
    /// decision wrote. The decode's shadow reads the partners of the
    /// live pair's prefill, never of a prefill of its own: its first
    /// partners where the pair was made among them, by the word that
    /// decision left in the scratch ([`Scratch::among_first`]). `at` is
    /// the pair binding's position ([`Self::shadow_for`]) and `live` the
    /// pair's pick, made over the same `pools`. The run writes the
    /// scratch and the shadow profile's stages, and nothing a commit
    /// reads.
    ///
    /// A side's shadow is lent the ring its request lends by the rule of a
    /// single's shadow ([`Self::shadow`]), held against the word its
    /// side's list was stated by. Where the pair is lent one list of
    /// places for its two sides ([`Self::states_key_place`]), that is
    /// both live sides' word: a shadow that reads a ring by another place
    /// than either live side states is lent none. Where each side is
    /// stated its own places ([`RequestFacts::decode_ring_positions`]),
    /// it is the side's own live profile's word: a shadow that reads the
    /// ring as its live side does is lent the ring with its side's
    /// places ([`PairPools::side`]), and one that reads it as the other
    /// side does is lent none. A shadow lent none places on its own ring
    /// ([`Self::unlent`]).
    ///
    /// A shadow that reads a ring where neither live side does is stated
    /// its own place on the ring the request lends
    /// ([`Self::side_ring_profile`]), asked of `lends` behind the filter
    /// half of its run ([`run_side_lent`]): a shadow whose set the filters
    /// emptied and that the all-vetoed rule sheds asks nothing. The pair's
    /// default that a side's shadow follows asks it too: past the overload
    /// veto its steps score.
    ///
    /// A shadow profile with a filter that declares the ring need
    /// ([`Filter::needs`]) asks ahead of the filter half of its run,
    /// whatever its filters then keep, and once a decision: a prefill's
    /// shadow that runs again reads the answer of its first run. The
    /// steps of the pair's default that a side's shadow follows show its
    /// filters that answer too. The prefill's shadow reads the answer of
    /// its run there. The decode's, which makes no run of its own beside
    /// a pair the default made, asks for it there.
    ///
    /// Both shadows use the overload rule their profiles would have if
    /// promoted. The decode applies it to the live prefill's partners
    /// ([`Set::ruled`]), the prefill to the pair's default.
    ///
    /// A side's shadow follows the pair's default as its live side does
    /// ([`vetoed::paired`]). It starts where the pair's decision ended, on
    /// the scratch that decision left. A prefill's shadow is shown the
    /// classes its live side was shown last. Where the live side shed among
    /// first partners and ran again over every open class, the shadow's
    /// one run reads every open class.
    ///
    /// A prefill's shadow that sheds goes the live decision's way
    /// ([`Self::decide_pair`]), in this order:
    ///
    /// - Among first partners, the admission limit's test of the prefills
    ///   shown. Where one of them waits on its limit, the shed is the
    ///   limit's and names the prefill side. The test reads the facts the
    ///   shadow's run showed its filters.
    /// - Among first partners, its run over every open class.
    /// - The default's first step, which answers its prefill
    ///   ([`vetoed::shadow_prefill`]). The live decode profile stands on
    ///   the other side.
    ///
    /// Where the default answers nothing, the run's own refusal stands: a
    /// shadow is compared by its outcome.
    ///
    /// The default asks the live decode profile's hard filters behind the
    /// decision they stood in. It is asked only where each of them reads a
    /// row alone and holds no decision scope ([`Half::reads_rows_alone`]).
    /// Another filter may answer otherwise there, and the side says `None`.
    ///
    /// The mark on the prefill's buffer says a pair the default made.
    /// Under the same overload rule the decode's shadow follows the default's
    /// second step for the live prefill ([`vetoed::paired_decode`]). It reads
    /// the decodes its own profile's hard filters keep in the pass that
    /// paired. Where they keep no partner of that prefill, it sheds under
    /// `partners`, as a decode side with no partner does.
    ///
    /// The prefill's shadow leaves the classes and the mark as it found
    /// them, where it panics too. The decode's shadow runs behind it on
    /// one scratch.
    ///
    /// A pair that a weighing prefill profile's lifted run placed
    /// ([`Self::weighing_lift`]) is a pair of the profiles. Each shadow
    /// runs beside it as beside any other. A prefill's shadow that does
    /// not weigh asks the default there.
    ///
    /// `None` where the binding names no shadow for the side, where the
    /// build did not find that profile free to run beside the live one
    /// ([`side_shadows`]), and where it would be handed another column
    /// than the live side's pool carries ([`Self::side_apart`]).
    ///
    /// Beside a side its binding's sessions rule or its picker's
    /// assignment placed ([`Self::places_side`]) the shadow is put to the
    /// same, as the single plan's shadow is: its bare profile beside a
    /// key's pin would say nothing true of the profile. Under the rule it
    /// decides a request with a session key from what the live side read
    /// of the key, and writes none ([`Self::placed_side`]). One whose own
    /// picker leaves the placement to the assignment is placed by it. A
    /// shadow with a picker of its own, beside a side the assignment
    /// alone placed, runs as beside any other side. A shadow that is put
    /// to the rule or the assignment is stated its own place on a lent
    /// ring ahead of that run, where it is stated one
    /// ([`Self::side_ring_profile`]), as a single binding's shadow is. A
    /// request with no key under a rule is its profiles', and its sides'
    /// shadows run.
    ///
    /// `None` too for a prefill's shadow whose default may not be asked,
    /// as said above, and only where the default would be asked. Its own
    /// pick stands, and so does its limit's shed.
    ///
    /// A shadow profile that shows its rows to a plugin runs under a scope
    /// of its own ([`Self::open_side_shadow`]): one over the side's whole
    /// list, opened ahead of the side's first run and closed on every path
    /// out. Its runs, the limit's test and the default's steps that ask
    /// its own hard filters read under it. Such a side says `None` ahead
    /// of the open over rows that carry a mask beside them, and for a
    /// request that has not its plugins' frames left: `facts` state what
    /// is left when the side is asked, the decode's behind the prefill's.
    /// A prefill's shadow whose default may not be asked says `None`
    /// behind its run: its plugins were asked by then.
    ///
    /// `SHOWN` names the kind of side that is asked: one whose shadow
    /// shows its rows to a plugin, or one whose shadow holds no scope
    /// ([`SideShadow`]). A side of the other kind says `None`. The word
    /// is a parameter of the type: the run of a side that holds no scope
    /// tests nothing for a plugin, and holds no guard.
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
        let profile = self.profiles.get(usize::from(index))?;
        let entry = self.bindings.get(at as usize)?;
        let lives = live_sides(&entry.binding);
        // The front vouched for the live pickers only. A shadow may take
        // turns without implementing the built-in rotation's pick_among.
        #[cfg(feature = "in-process")]
        scratch.turnless([false; 2]);
        // A side its binding's sessions rule or its picker's assignment
        // placed: its shadow is put to the rule or to the assignment too
        // ([`Self::places_shadow`]).
        let placed = self.places_side(entry, lives[side.index()], side, facts)
            && self.places_shadow(&entry.binding, index, facts);
        // The place stated on a lent ring is the two live sides' where
        // one list is both sides', and the side's own live profile's
        // where each side is stated its own.
        let came = facts;
        let unlent = self.unlent(index, held_to(&lives, side, facts), facts);
        let facts = unlent.as_ref().unwrap_or(facts);
        let (prefills, mut prefill_facts) = pools.side(PairSide::Prefill, facts)?;
        let (decodes, mut decode_facts) = pools.side(PairSide::Decode, facts)?;
        // The shadow's own place, asked behind the filter half, or ahead
        // of it where a filter of the profile declares the ring need. A
        // run put to the rule or to the assignment is stated it ahead
        // too, as a single binding's shadow is. It is asked once: a run
        // of the side that follows reads the answer.
        let asked = OnceCell::new();
        let lent = || *asked.get_or_init(|| self.side_ring_profile(at, side).and_then(lends));
        let ahead = self.marks[usize::from(index)].ring_filter();
        // What the hard filters asked outside a run of the side are shown:
        // the lender's answer where a filter of the profile declares the
        // ring need, as in that run.
        let ahead_lent = || if ahead { lent() } else { None };
        // The mark the pair's decision left on the prefill's buffer: the
        // tier the pair's default paired in, and none beside a pair the
        // profiles made ([`Self::decide_pair`]).
        let defaulted = scratch.single.lifted;
        let &(_, vetoed) = self.shadow_rules.get(at as usize)?;
        let steers = vetoed == AllVetoed::Steer;
        Some(match side {
            PairSide::Prefill => {
                self.arm_session_hit(
                    index,
                    &prefill_facts,
                    Some(scratch.sessions_found),
                    &mut scratch.single,
                );
                // The prefills the live prefill profile was shown: the
                // classes with a partner stand in the scratch as the
                // pair's decision left them ([`Self::decide_pair`]). The
                // shadow's own runs ask no stage of a live profile again.
                // Its decision's scope closed with it, and a stage asked
                // behind it answers by its fallback. The default below
                // asks the live decode profile's hard filters, and only
                // where each reads a row alone. The shadow's run is lifted
                // by its own profile's word, as the live run is by the
                // live profile's ([`Self::weighing_lift`]).
                let lifted_run = self.weighing_lift(index, vetoed, cx);
                let run_cx = lifted_run.as_ref().unwrap_or(cx);
                let prefill_set = Set::side(prefills, None, None).ruled(vetoed);
                let _scope = self.side_scope::<SHOWN>(
                    index,
                    &mut prefill_facts,
                    prefill_set,
                    pool,
                    run_cx,
                    &mut scratch.single,
                )?;
                // A refusal the pair's decision goes on from: a shed that is
                // no picker's decline.
                let refused = |run: &Decision| match run {
                    Decision::Shed(shed) => shed.reason != ShedReason::PolicyDeclined,
                    Decision::Pick(_) | Decision::Queue(_) => false,
                };
                // The shadow's own run over the prefills of `classes`. It asks
                // for its place behind its filter half, or ahead of it
                // ([`run_side_lent`]).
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
                        ahead,
                        &lent,
                    )
                };
                // Beside a prefill its rule or its assignment placed, the
                // run is put to the same, over the classes of the same
                // place in the scratch ([`Self::placed_prefill`]). Both
                // of its halves read the place its lender answers.
                let ruled = |firsts: bool, scratch: &mut Scratch| {
                    let stated = with_lent(&prefill_facts, lent());
                    self.placed_prefill::<true>(
                        (firsts, false),
                        &entry.binding,
                        (index, profile),
                        stated.as_ref().unwrap_or(&prefill_facts),
                        pool,
                        prefills,
                        run_cx,
                        scratch,
                    )
                };
                let mut run = if placed {
                    ruled(false, scratch)
                } else {
                    own(&scratch.classes, &mut scratch.single)
                };
                // A run that sheds goes the live decision's way. Among
                // first partners, one of the prefills shown that stands
                // but for its admission limit keeps the request under the
                // limit's stage. Else the side runs again over every open
                // class, which stand in `firsts` behind that decision's
                // swap. The limit's test asks the hard filters on the facts
                // the run showed them: with what the lender answered that
                // run where one of them declares the ring need. The answer
                // stands, and the lender is asked nothing more.
                let firsts_shed = scratch.among_first && refused(&run);
                let waits = firsts_shed && {
                    let stated = with_lent(&prefill_facts, ahead_lent());
                    let shown = stated.as_ref().unwrap_or(&prefill_facts);
                    let takes = Half::new(profile, index, shown, prefills, run_cx);
                    takes.waits_among(&scratch.classes)
                };
                if waits {
                    // The limit's shed names the prefill side, as the live
                    // decision's does.
                    let limit = HasCapacity.name();
                    run = shed(reason_of(limit), limit, *run.trace()).of_side(PairSide::Prefill);
                } else if firsts_shed {
                    run = if placed {
                        ruled(true, scratch)
                    } else {
                        own(&scratch.firsts, &mut scratch.single)
                    };
                }
                // A run that still sheds goes to the pair's default for
                // its prefill, the live decode profile on the other side.
                // The default reads every open class and the constraints
                // as they are stated. That step asks the live decode
                // profile's hard filters on the request's facts as they
                // came, as the pair's decision asked them: with the ring
                // the request lends, where the shadow itself is lent none.
                if !waits && refused(&run) {
                    let live_decode = lives[PairSide::Decode.index()];
                    let live_decode_profile = self.profiles.get(usize::from(live_decode))?;
                    let whole = if unlent.is_some() {
                        Some(pools.side(PairSide::Decode, came)?.1)
                    } else {
                        None
                    };
                    let live_decode_facts = whole.as_ref().unwrap_or(&decode_facts);
                    // The shadow's own stages are asked there with the
                    // place its lender answers: past the overload veto
                    // the step scores.
                    let stated = with_lent(&prefill_facts, lent());
                    let shown = stated.as_ref().unwrap_or(&prefill_facts);
                    let sides = [
                        Half::new(profile, index, shown, prefills, cx).placed_by_rule(placed),
                        Half::new(
                            live_decode_profile,
                            live_decode,
                            live_decode_facts,
                            decodes,
                            decode_cx,
                        ),
                    ];
                    // Those filters stood in the pair's decision, which is
                    // over. One that reads more than a row, or that holds
                    // a decision scope, may answer otherwise behind it:
                    // the side says none.
                    if !sides[1].reads_rows_alone() {
                        return None;
                    }
                    // The step leaves the classes and the mark as it found
                    // them: the decode's shadow reads both behind this one.
                    let words = (steers, self.weighs(index));
                    let table = &pools.table;
                    let taken =
                        vetoed::shadow_prefill(sides, table, words, pool, scratch, defaulted);
                    run = taken.unwrap_or(run);
                }
                run
            }
            PairSide::Decode => {
                let prefill = live.targets.first()?;
                let class = prefills.get(prefill.position as usize)?.pair_class;
                self.arm_session_hit(
                    index,
                    &decode_facts,
                    Some(scratch.decode_found),
                    &mut scratch.decode,
                );
                let open_classes = if defaulted == LiftedVeto::None || vetoed != entry.vetoed {
                    pools.partners(&class, scratch.among_first)
                } else {
                    pools.table.of(&class)
                };
                let decode_set = Set::side(decodes, Some(open_classes), None).ruled(vetoed);
                let _scope = self.side_scope::<SHOWN>(
                    index,
                    &mut decode_facts,
                    decode_set,
                    pool,
                    decode_cx,
                    &mut scratch.decode,
                )?;
                if defaulted == LiftedVeto::None || vetoed != entry.vetoed {
                    // A different rule can change which veto the default
                    // lifts. Ask it over the partners the live pair read.
                    let firsts = scratch.among_first;
                    let classes = pools.partners(&class, firsts);
                    let partners = Set::side(decodes, Some(classes), None).ruled(vetoed);
                    if placed {
                        // Beside a decode its rule or its assignment
                        // placed, the run is put to the same, from what
                        // the live decode kept of its key. Both of its
                        // halves read the place its lender answers.
                        let stated = with_lent(&decode_facts, lent());
                        self.placed_side::<true, true>(
                            &entry.binding,
                            index,
                            profile,
                            stated.as_ref().unwrap_or(&decode_facts),
                            pool,
                            partners,
                            decode_cx,
                            false,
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
                            ahead,
                            &lent,
                        )
                    }
                } else {
                    // The live default fixes the prefill and tier. No separate
                    // shadow run asks the lender, so ask here before the shadow
                    // filters and scores the partners of that prefill.
                    let stated = with_lent(&decode_facts, lent());
                    let shown = stated.as_ref().unwrap_or(&decode_facts);
                    let half =
                        Half::new(profile, index, shown, decodes, decode_cx).placed_by_rule(placed);
                    half.usable(defaulted, steers, &mut scratch.decode);
                    let classes = pools.table.of(&class);
                    vetoed::paired_decode(&half, classes, pool, &mut scratch.decode, false)
                }
            }
        })
    }

    /// A decode decided after its prefill, made once more with the side's
    /// shadow profile, where its stages hold no scope
    /// ([`Self::shadow_decode_later_as`]). `None` for a shadow that shows
    /// its rows to a plugin, as at the pair's first decision
    /// ([`Self::shadow_side`]).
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
        prefill: WorkerId,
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

    /// The decode side of a decode decided after its prefill
    /// ([`Self::decide_decode`]), made once more with the side's shadow
    /// profile over the rows that call decided over: the decodes that
    /// pair with the held `prefill`, on the call's own draw sequence. They
    /// are put to the shadow's all-vetoed rule, its liveness tier included
    /// ([`Set::ruled`]).
    /// `at` is the pair binding's position ([`Self::pair_position_of`]). The
    /// run writes the scratch and the shadow profile's stages, and
    /// nothing a commit reads. The shadow is lent the ring its request
    /// lends by the rule of a side's at the pair's decision
    /// ([`Self::shadow_side`]): held against both live sides, or against
    /// the decode's own alone where each side is stated its own places
    /// ([`Self::unlent`]). And it is asked its own place of `lends` as a
    /// side's is there: behind the filter half of its run, or ahead of it
    /// where a filter of the profile declares the ring need.
    ///
    /// `first_decode` is the decode the pair's first decision named, as
    /// that call is handed it. A shadow profile that keeps such a decode
    /// ([`keeps_its_first`]) answers it while its own filters keep it, and
    /// its picker takes no turn there, as the live profile's takes none: a
    /// rotation's shadow stays a turn a request beside its live side. The
    /// test is the shadow profile's own: one that keeps no such decode
    /// decides afresh, whatever its live side keeps.
    ///
    /// `None` where the binding names no shadow for the decode side that
    /// is free to run ([`side_shadows`]), where that shadow would be handed
    /// another column ([`Self::side_apart`]), and where the held prefill
    /// left the rows. Beside a decode its sessions rule or its picker's
    /// assignment placed ([`Self::places_side`]) the shadow is put to the
    /// same, as at the pair's first decision, from what the live call
    /// read of the key, and is stated its own place ahead of that run.
    /// `None` as well for a shadow that shows its rows to a plugin, over
    /// a mask beside the decodes and for a request that has not its
    /// plugins' frames left: it runs under a scope of its own, as at the
    /// pair's first decision ([`Self::open_side_shadow`]).
    ///
    /// The run follows that call over the same `scratch`: the call left
    /// there whether it read the held prefill's first partners
    /// ([`Scratch::among_first`]), and the shadow reads the same partners
    /// by that word.
    ///
    /// `SHOWN` names the kind of shadow that is asked, as at the pair's
    /// first decision ([`Self::shadow_side_as`]): one of the other kind
    /// says `None`.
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
        prefill: WorkerId,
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
        // A decode its binding's sessions rule or its picker's assignment
        // placed, as at the pair's decision: its shadow is put to the same.
        let entry = self.bindings.get(at as usize)?;
        let lives = live_sides(&entry.binding);
        let placed = self.places_side(entry, lives[side.index()], side, facts)
            && self.places_shadow(&entry.binding, index, facts);
        let profile = self.profiles.get(usize::from(index))?;
        // The place stated on a lent ring, by the rule of a side's at the
        // pair's first decision.
        let unlent = self.unlent(index, held_to(&lives, side, facts), facts);
        let facts = unlent.as_ref().unwrap_or(facts);
        let (decodes, mut decode_facts) = pools.side(side, facts)?;
        let prefill = pools.prefills.iter().find(|row| row.id == prefill)?;
        // The call's own draw sequence, as its live decode's.
        decode_facts.seed = facts.seed;
        self.arm_session_hit(
            index,
            &decode_facts,
            Some(scratch.decode_found),
            &mut scratch.decode,
        );
        // The partners the live call read: the held prefill's first
        // partners where it read those, by the word it left.
        let class = prefill.pair_class;
        let &(_, vetoed) = self.shadow_rules.get(at as usize)?;
        let classes = pools.partners(&class, scratch.among_first);
        let partners = Set::side(decodes, Some(classes), None).ruled(vetoed);
        // A shadow that shows its rows to a plugin runs under a scope of
        // its own over the decodes, as at the pair's first decision.
        let _scope = self.side_scope::<SHOWN>(
            index,
            &mut decode_facts,
            partners,
            pool,
            decode_cx,
            &mut scratch.decode,
        )?;
        // The shadow's own place on a lent ring, as its run asks for it.
        let lent = || self.side_ring_profile(at, side).and_then(lends);
        if placed {
            // The rule's run reads no `first_decode`, as the live call's
            // reads none: the key's pin answers it, by what that call
            // kept of the key. Both of its halves read the place its
            // lender answers.
            let stated = with_lent(&decode_facts, lent());
            return Some(self.placed_side::<true, true>(
                &entry.binding,
                index,
                profile,
                stated.as_ref().unwrap_or(&decode_facts),
                pool,
                partners,
                decode_cx,
                false,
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
            self.marks[usize::from(index)].ring_filter(),
            &lent,
        ))
    }
}
