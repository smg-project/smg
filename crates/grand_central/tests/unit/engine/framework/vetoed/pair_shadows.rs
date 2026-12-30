use super::*;
use crate::{engine::explain::shadow::SHADOW_FLOOR, policies::round_robin::RoundRobin};

#[test]
fn the_pair_default_lifts_overload_only_for_partners_that_need_it() {
    let slot = |mut row: Candidate| {
        row.has_capacity = true;
        classed(row, 1)
    };
    let prefill = slot(over(0, 1));
    let busy = slot(over(0, 0));
    let open = slot(free(1, 5));
    let full = classed(free(1, 5), 1);
    let (req, pool, cx) = (facts(1), PoolFacts::default(), Constraints::default());
    for (veto, decodes, live, shadow) in [
        (true, [busy, open], [1, 1], vec![1, 1]),
        (
            true,
            [slot(free(0, 5)), slot(over(1, 0))],
            [0, 0],
            vec![0, 0],
        ),
        (true, [busy, full], [1, 1], vec![0, 0]),
        (true, [classed(free(0, 0), 1), full], [0, 1], vec![]),
        (true, [busy, classed(open, 2)], [0, 0], vec![0, 0]),
        (true, [busy, slot(over(1, 5))], [0, 1], vec![0, 1]),
        (false, [busy, open], [0, 1], vec![1, 1]),
    ] {
        let mut spec = capacity_spec(
            "plan: pd-pair, profile: { prefill: steer, decode: other }, compare: { decode: bare }",
        );
        if !veto {
            spec.profiles.get_mut("other").expect("decode").filter = vec!["healthy".into()];
        }
        let engine = spec.validate().expect("a pair with a decode shadow");
        let pools = PairPools {
            prefills: &[prefill],
            decodes: &decodes,
            ..PairPools::default()
        };
        let scratch = &mut Scratch::new();
        let (mut chosen, mut audited) = ([0; 2], Vec::new());
        for taken in &mut chosen {
            let pair = engine.decide_pair(&req, &pool, pools, &cx, &cx, scratch);
            assert_eq!(pair.trace().lifted, LiftedVeto::Overload);
            let pick = pair.pick().expect("an overloaded prefill");
            let side = PairSide::Decode;
            let audit = engine.shadow_side(
                0,
                side,
                &req,
                &pool,
                pools,
                &cx,
                &cx,
                pick,
                scratch,
                &|_| None,
            );
            *taken = pair_of(&pair).1;
            let audit = audit.expect("a decode shadow");
            if let Some(pick) = audit.pick() {
                audited.push(pick.targets.first().expect("a partner").position);
            } else {
                assert_eq!(
                    sided(&audit),
                    ((ShedReason::NoEndpoints, "partners"), Some(side))
                );
                assert_eq!(audit.trace().lifted, LiftedVeto::None);
            }
        }
        chosen.sort_unstable();
        audited.sort_unstable();
        assert_eq!(
            (chosen, audited),
            (live, shadow),
            "veto={veto}, {decodes:?}"
        );
    }
}

#[test]
fn both_shadows_and_a_later_decode_use_the_promoted_pairs_refusal() {
    let spec = capacity_spec(
        "plan: pd-pair, profile: { prefill: other, decode: other }, \
         compare: { prefill: bare, decode: refuse }",
    );
    let engine = spec.validate().expect("only the shadow pair refuses");
    let (req, pool, cx) = (facts(1), PoolFacts::default(), Constraints::default());
    for busy in [[false, true], [true, false], [true, true], [false, false]] {
        let [prefill, decode] = busy.map(|overloaded| {
            let mut row = classed(free(0, 1), 1);
            row.has_capacity = true;
            row.health.overloaded = overloaded;
            row
        });
        let pools = PairPools {
            prefills: &[prefill],
            decodes: &[decode],
            ..PairPools::default()
        };
        let scratch = &mut Scratch::new();
        let live = engine.decide_pair(&req, &pool, pools, &cx, &cx, scratch);
        let pick = live.pick().expect("the live pair steers");
        let check = |shadow: Option<Decision>, overloaded| {
            let decision = shadow.expect("the shadow runs");
            assert_eq!(decision.pick().is_none(), overloaded, "{busy:?}");
            if overloaded {
                assert_eq!(
                    shed_of(&decision),
                    (ShedReason::Saturated, "not-overloaded")
                );
            }
        };
        for (side, overloaded) in PairSide::BOTH.into_iter().zip(busy) {
            let shadow = engine.shadow_side(
                0,
                side,
                &req,
                &pool,
                pools,
                &cx,
                &cx,
                pick,
                scratch,
                &|_| None,
            );
            check(shadow, overloaded);
        }
        let held = (prefill.id, prefill.position);
        let again = engine.decide_decode(&req, &pool, pools, held, None, &cx, scratch);
        assert!(again.pick().is_some());
        let later =
            engine.shadow_decode_later(0, &req, &pool, pools, held, None, &cx, scratch, &|_| None);
        check(later, busy[1]);
    }
}

#[test]
fn a_later_decode_shadow_reads_every_partner_its_call_read_past_a_doubt() {
    let engine = pair_engine(false);
    let prefills = [classed(free(0, 0), 2), classed(free(1, 0), 1)];
    let open = [classed(free(0, 0), 2), classed(free(1, 0), 1)];
    let decodes = [
        classed(doubted(0, 0), 1),
        classed(doubted(1, 0), 1),
        classed(doubted(2, 0), 2),
    ];
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let held = (prefills[1].id, prefills[1].position);
    let mut among_first = 0;
    for seed in 0..16 {
        let (req, scratch) = (facts(seed), &mut Scratch::new());
        let first_pair = first_pools(&prefills, &open);
        let first = engine.decide_pair(&req, &pool, first_pair, &cx, &cx, scratch);
        assert_eq!(pair_of(&first), (1, 1), "seed {seed}");
        let pools = first_pools(&prefills, &decodes);
        let again = engine.decide_decode(&req, &pool, pools, held, None, &cx, scratch);
        assert_eq!(again.trace().lifted, LiftedVeto::Liveness, "seed {seed}");
        let live = pair_of(&again).1;
        among_first += u32::from(live != 2);
        let later =
            engine.shadow_decode_later(0, &req, &pool, pools, held, None, &cx, scratch, &|_| None);
        assert_eq!(
            later.map(|shadow| order(&shadow)[0]),
            Some(live),
            "seed {seed}"
        );
    }
    assert!((1..16).contains(&among_first), "{among_first} of 16");
}

#[test]
fn a_pairs_decode_shadow_is_put_to_its_bindings_rule() {
    let (engine, prefills) = (pair_engine(false), [classed(free(0, 0), 1)]);
    let (req, pool, cx) = (facts(1), PoolFacts::default(), Constraints::default());
    let shadows = |made: [fn(u32, u32) -> Candidate; 2]| {
        let decodes = [made[0](0, 2), made[1](1, 1)].map(|worker| classed(worker, 1));
        let pools = PairPools {
            prefills: &prefills,
            decodes: &decodes,
            ..PairPools::default()
        };
        let (held, side, scratch) = (
            (prefills[0].id, prefills[0].position),
            PairSide::Decode,
            &mut Scratch::new(),
        );
        let beside = |live: &Decision, twin: Option<Decision>| {
            twin.map(|twin| {
                assert_eq!(order(&twin)[0], pair_of(live).1);
                (order(&twin)[0], twin.trace().lifted)
            })
        };
        let first = engine.decide_pair(&req, &pool, pools, &cx, &cx, scratch);
        let pick = first.pick().expect("a pair");
        let twin = engine.shadow_side(
            0,
            side,
            &req,
            &pool,
            pools,
            &cx,
            &cx,
            pick,
            scratch,
            &|_| None,
        );
        let twin = beside(&first, twin);
        let again = engine.decide_decode(&req, &pool, pools, held, None, &cx, scratch);
        let later =
            engine.shadow_decode_later(0, &req, &pool, pools, held, None, &cx, scratch, &|_| None);
        (twin, beside(&again, later))
    };
    let none = Some((0, LiftedVeto::None));
    assert_eq!(shadows([free, over]), (none, none));
    let steered = Some((1, LiftedVeto::Overload));
    assert_eq!(shadows([over, over]), (steered, steered));
    let doubt = Some((1, LiftedVeto::Liveness));
    assert_eq!(shadows([doubted, doubted]), (doubt, doubt));
}

#[test]
fn a_pairs_decode_shadow_reads_its_bindings_word() {
    let prefills = [classed(free(0, 0), 1)];
    let decodes = [over(0, 2), over(1, 1)].map(|worker| classed(worker, 1));
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        ..PairPools::default()
    };
    let (req, pool, cx) = (facts(1), PoolFacts::default(), Constraints::default());
    let said = |shed: bool| {
        let healthy: Vec<Box<dyn Filter>> = vec![Box::new(Healthy)];
        let engine = pair_engine_of(shed, [vetoes(), healthy]);
        let (held, side, scratch) = (
            (prefills[0].id, prefills[0].position),
            PairSide::Decode,
            &mut Scratch::new(),
        );
        let first = engine.decide_pair(&req, &pool, pools, &cx, &cx, scratch);
        let live = first.pick().expect("a pair");
        assert_eq!(live.trace.lifted, LiftedVeto::None);
        let twin = engine.shadow_side(
            0,
            side,
            &req,
            &pool,
            pools,
            &cx,
            &cx,
            live,
            scratch,
            &|_| None,
        );
        let again = engine.decide_decode(&req, &pool, pools, held, None, &cx, scratch);
        assert!(again.pick().is_some(), "a decode: {again:?}");
        let later =
            engine.shadow_decode_later(0, &req, &pool, pools, held, None, &cx, scratch, &|_| None);
        [twin, later].map(|shadow| shadow.expect("the decode's shadow"))
    };
    for steered in said(false) {
        let taken = (order(&steered)[0], steered.trace().lifted);
        assert_eq!(taken, (1, LiftedVeto::Overload));
    }
    for shed in said(true) {
        assert_eq!(shed_of(&shed), (ShedReason::Saturated, "not-overloaded"));
    }
}

#[test]
fn a_first_decisions_decode_shadow_is_steered_past_a_doubt() {
    let prefills = [classed(free(0, 0), 1)];
    let decodes = [doubted(0, 2), doubted(1, 1)].map(|worker| classed(worker, 1));
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        ..PairPools::default()
    };
    let (req, pool, cx) = (facts(1), PoolFacts::default(), Constraints::default());
    let loaded: Vec<Box<dyn Filter>> = vec![Box::new(NotOverloaded)];
    let (engine, scratch) = (
        pair_engine_of(false, [vetoes(), loaded]),
        &mut Scratch::new(),
    );
    let first = engine.decide_pair(&req, &pool, pools, &cx, &cx, scratch);
    let live = first.pick().expect("a pair");
    assert_eq!(live.trace.lifted, LiftedVeto::None);
    let side = PairSide::Decode;
    let twin = engine.shadow_side(
        0,
        side,
        &req,
        &pool,
        pools,
        &cx,
        &cx,
        live,
        scratch,
        &|_| None,
    );
    let twin = twin.expect("the decode's shadow");
    let taken = (order(&twin)[0], twin.trace().lifted);
    assert_eq!(taken, (1, LiftedVeto::Liveness));
}

#[test]
fn a_twin_follows_the_pairs_default_on_both_sides() {
    let (engine, scratch) = (pair_engine(false), &mut Scratch::new());
    let (req, pool, cx) = (facts(1), PoolFacts::default(), Constraints::default());
    let mut said = |engine: &Engine, prefills: [Candidate; 2], decodes: [Candidate; 2]| {
        let prefills = prefills.map(|worker| classed(worker, 1));
        let decodes = decodes.map(|worker| classed(worker, 1));
        let pools = PairPools {
            prefills: &prefills,
            decodes: &decodes,
            ..PairPools::default()
        };
        let live = engine.decide_pair(&req, &pool, pools, &cx, &cx, scratch);
        let pick = live.pick().expect("a pair");
        let twins = PairSide::BOTH.map(|side| {
            let twin = engine.shadow_side(
                0,
                side,
                &req,
                &pool,
                pools,
                &cx,
                &cx,
                pick,
                scratch,
                &|_| None,
            );
            twin.map(|shadow| order(&shadow)[0])
        });
        (pair_of(&live), live.trace().lifted, twins)
    };
    let open = [free(0, 2), free(1, 0)];
    for tier in [LiftedVeto::Overload, LiftedVeto::Liveness] {
        let made = if tier == LiftedVeto::Liveness {
            doubted
        } else {
            over
        };
        let refused = [made(0, 3), made(1, 1)];
        let pair = said(&engine, refused, open);
        assert_eq!(pair, ((1, 1), tier, [Some(1), Some(1)]));
    }
    let busy = [over(0, 2), over(1, 0)];
    let (pair, tier, twins) = said(&engine, [free(0, 0), free(1, 0)], busy);
    assert_eq!((pair.1, tier), (1, LiftedVeto::Overload));
    assert_eq!(twins, [Some(pair.0), Some(1)]);
    let mixed = [over(0, 0), free(1, 5)];
    for (prefills, decodes) in [(busy, mixed), (mixed, busy)] {
        let pair = said(&engine, prefills, decodes);
        assert_eq!(pair, ((1, 1), LiftedVeto::Overload, [Some(1), Some(1)]));
    }
    let sheds = pair_engine(true);
    let doubts = [doubted_over(0, 0), doubted(1, 1)];
    let pair = said(&sheds, doubts, [over(0, 0), free(1, 5)]);
    assert_eq!(pair, ((1, 1), LiftedVeto::Liveness, [Some(1), Some(1)]));
}

#[test]
fn a_decodes_shadow_takes_its_ruled_run_behind_a_prefills_that_asked_the_default() {
    let (req, pool, cx) = (facts(1), PoolFacts::default(), Constraints::default());
    let weighs = |weighs| {
        Some(Holds {
            holder: 0,
            reads: true,
            weighs,
        })
    };
    let engine = pair_engine_holding(false, [vetoes(), vetoes()], [weighs(true), weighs(false)]);
    let prefills = [classed(over(0, 3), 1), classed(over(1, 1), 1)];
    let said = |decodes: [Candidate; 2]| {
        let decodes = decodes.map(|worker| classed(worker, 1));
        let pools = PairPools {
            prefills: &prefills,
            decodes: &decodes,
            ..PairPools::default()
        };
        let scratch = &mut Scratch::new();
        let live = engine.decide_pair(&req, &pool, pools, &cx, &cx, scratch);
        let pick = live.pick().expect("a pair");
        let twins = PairSide::BOTH.map(|side| {
            let twin = engine.shadow_side(
                0,
                side,
                &req,
                &pool,
                pools,
                &cx,
                &cx,
                pick,
                scratch,
                &|_| None,
            );
            order(&twin.expect("the side's shadow"))[0]
        });
        (pair_of(&live), twins)
    };
    for busier in [0, 1] {
        let mut decodes = [free(0, 0), free(1, 0)];
        decodes[busier].in_flight = 4;
        let ((prefill, decode), twins) = said(decodes);
        assert_eq!(prefill, 0);
        assert_eq!(twins, [0, decode]);
    }
}

#[test]
fn a_prefills_shadow_shed_among_first_partners_goes_the_live_decisions_way() {
    let (req, pool, cx) = (facts(1), PoolFacts::default(), Constraints::default());
    let healthy = || -> Vec<Box<dyn Filter>> { vec![Box::new(Healthy)] };
    let mut limited = vetoes();
    limited.push(Box::new(HasCapacity));
    let engine = pair_engine_shadowed(false, [healthy(), vetoes(), limited], [None, None]);
    let room = |mut worker: Candidate, class: u32| {
        worker.has_capacity = true;
        classed(worker, class)
    };
    let open = [classed(free(0, 0), 2), classed(free(1, 0), 1)];
    let shadow_beside = |prefills: [Candidate; 2], decodes: [Candidate; 2]| {
        let (pools, scratch) = (first_pools(&prefills, &decodes), &mut Scratch::new());
        let live = engine.decide_pair(&req, &pool, pools, &cx, &cx, scratch);
        assert_eq!(pair_of(&live), (1, 1));
        let pick = live.pick().expect("a pair");
        let side = PairSide::Prefill;
        let shadow = engine.shadow_side(
            0,
            side,
            &req,
            &pool,
            pools,
            &cx,
            &cx,
            pick,
            scratch,
            &|_| None,
        );
        shadow.expect("the prefill's shadow")
    };
    let waits = shadow_beside([room(free(0, 0), 2), classed(free(1, 0), 1)], open);
    let limit = (ShedReason::NoEndpoints, "has-capacity");
    assert_eq!(sided(&waits), (limit, Some(PairSide::Prefill)));
    let own = shadow_beside([room(free(0, 0), 2), room(over(1, 0), 1)], open);
    assert_eq!((order(&own)[0], own.trace().lifted), (0, LiftedVeto::None));
    let default = shadow_beside([room(over(0, 1), 2), room(over(1, 5), 1)], open);
    let taken = (order(&default)[0], default.trace().lifted);
    assert_eq!(taken, (0, LiftedVeto::Overload));
    let full = shadow_beside([classed(over(0, 1), 2), room(over(1, 5), 1)], open);
    assert_eq!(
        (order(&full)[0], full.trace().lifted),
        (1, LiftedVeto::Overload)
    );
    let busy = [classed(over(0, 0), 2), classed(over(1, 0), 1)];
    let kept = shadow_beside([classed(free(0, 3), 2), room(over(1, 0), 1)], busy);
    assert_eq!(shed_of(&kept), (ShedReason::NoEndpoints, "has-capacity"));
}

#[derive(Debug)]
pub(super) struct Declines;

impl Lifecycle for Declines {}

impl Picker for Declines {
    fn name(&self) -> &'static str {
        "declines"
    }

    fn takes_turns(&self) -> bool {
        true
    }

    fn pick(
        &self,
        _: &RequestFacts<'_>,
        _: &[Candidate],
        _: &[u32],
        _: &[f32],
        _: TieBand,
        _: &mut Targets,
    ) {
    }
}

#[test]
fn a_prefill_shadows_decline_passes_through_among_first_partners() {
    let profile_of = |name: &str, picker: Box<dyn Picker>| Profile {
        name: name.into(),
        filters: vec![Box::new(Healthy)],
        scorers: vec![],
        picker,
    };
    let engine = Engine::new(
        vec![
            profile_of("prefill", Box::<RoundRobin>::default()),
            profile_of("decode", Box::new(Best)),
            Profile {
                filters: vetoes(),
                ..profile_of("prefill-twin", Box::new(Declines))
            },
        ],
        vec![Binding {
            model: "*".into(),
            plan: Plan::PdPair,
            profile: 0,
            decode_profile: Some(1),
            shadow: Some(2),
            decode_shadow: None,
            sessions: None,
        }],
        1,
        Needs::default(),
    );
    let (req, pool, cx) = (facts(1), PoolFacts::default(), Constraints::default());
    let cx = Constraints {
        places: Some(&[0, 1]),
        ..cx
    };
    let decodes = [classed(free(0, 0), 2), classed(free(1, 0), 1)];
    let scratch = &mut Scratch::new();
    for worker in [free, over] {
        let prefills = [classed(worker(0, 0), 2), classed(worker(1, 0), 1)];
        let pools = first_pools(&prefills, &decodes);
        #[cfg(feature = "in-process")]
        scratch.turnless([true, false]);
        let live = engine.decide_pair(&req, &pool, pools, &cx, &cx, scratch);
        assert_eq!(pair_of(&live), (1, 1));
        let pick = live.pick().expect("a pair");
        let side = PairSide::Prefill;
        let shadow = engine.shadow_side(
            0,
            side,
            &req,
            &pool,
            pools,
            &cx,
            &cx,
            pick,
            scratch,
            &|_| None,
        );
        let declined = shadow.expect("the prefill's shadow");
        assert_eq!(shed_of(&declined), (ShedReason::PolicyDeclined, "declines"));
    }
}

#[test]
fn a_prefills_shadow_says_none_where_its_default_would_ask_a_decode_filter_again() {
    #[derive(Debug)]
    struct Keeps {
        rows: bool,
        soft: bool,
        scope: Option<Arc<Scope>>,
        asked: Arc<AtomicUsize>,
    }

    impl Filter for Keeps {
        fn name(&self) -> &'static str {
            "keeps"
        }
        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            self.asked.fetch_add(1, Ordering::Relaxed);
            true
        }
        fn soft(&self) -> bool {
            self.soft
        }
        fn row_wise(&self) -> bool {
            self.rows
        }
        fn scope(&self) -> Option<&dyn DecisionScope> {
            let scope = self.scope.as_deref()?;
            Some(scope)
        }
    }

    let (req, pool, cx) = (facts(1), PoolFacts::default(), Constraints::default());
    let prefills = [over(0, 1), over(1, 5)].map(|worker| classed(worker, 1));
    let decodes = [free(0, 0), free(1, 0)].map(|worker| classed(worker, 1));
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        ..PairPools::default()
    };
    let shadow_under = |rows: bool, soft: bool, scoped: bool| {
        let scope = scoped.then(|| Arc::new(Scope::default()));
        let asked = Arc::new(AtomicUsize::new(0));
        let keeps = Keeps {
            rows,
            soft,
            scope,
            asked: Arc::clone(&asked),
        };
        let healthy: Vec<Box<dyn Filter>> = vec![Box::new(Healthy)];
        let mut decode = vetoes();
        decode.push(Box::new(keeps));
        let engine = pair_engine_shadowed(false, [healthy, decode, vetoes()], [None, None]);
        let scratch = &mut Scratch::new();
        let live = engine.decide_pair(&req, &pool, pools, &cx, &cx, scratch);
        let pick = live.pick().expect("a pair");
        let alone = asked.load(Ordering::Relaxed);
        let side = PairSide::Prefill;
        let shadow = engine.shadow_side(
            0,
            side,
            &req,
            &pool,
            pools,
            &cx,
            &cx,
            pick,
            scratch,
            &|_| None,
        );
        let again = asked.load(Ordering::Relaxed) > alone;
        let taken = shadow.map(|shadow| (order(&shadow)[0], shadow.trace().lifted));
        (taken, again)
    };
    let default = Some((0, LiftedVeto::Overload));
    assert_eq!(shadow_under(true, false, false), (default, true));
    assert_eq!(shadow_under(false, false, false), (None, false));
    assert_eq!(shadow_under(true, false, true), (None, false));
    assert_eq!(shadow_under(false, true, true), (default, false));
}

#[test]
fn a_prefills_shadow_that_panics_in_the_default_leaves_the_scratch_as_it_found_it() {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    #[derive(Debug)]
    struct Unwinds;

    impl Filter for Unwinds {
        fn name(&self) -> &'static str {
            "unwinds"
        }
        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            panic!("this stage unwinds where it is asked");
        }
    }

    let (req, pool, cx) = (facts(1), PoolFacts::default(), Constraints::default());
    let loaded: Vec<Box<dyn Filter>> = vec![Box::new(NotOverloaded)];
    // `Healthy` stands ahead of `Unwinds`, so the panic comes inside the pair's default.
    let shadow: Vec<Box<dyn Filter>> = vec![Box::new(Healthy), Box::new(Unwinds)];
    let engine = pair_engine_shadowed(false, [loaded, vetoes(), shadow], [None, None]);
    let prefills = [classed(doubted(0, 0), 2), classed(doubted(1, 0), 1)];
    let decodes = [classed(free(0, 0), 2), classed(free(1, 3), 1)];
    let pools = first_pools(&prefills, &decodes);
    let left = |scratch: &Scratch| {
        let classes = (scratch.classes.clone(), scratch.firsts.clone());
        (classes, scratch.single.lifted)
    };
    let decode_said = |scratch: &mut Scratch, panics: bool| {
        let live = engine.decide_pair(&req, &pool, pools, &cx, &cx, scratch);
        assert_eq!(pair_of(&live), (1, 1));
        let pick = live.pick().expect("a pair");
        if panics {
            let found = left(scratch);
            assert_ne!(found.0 .0, found.0 .1);
            assert_eq!(found.1, LiftedVeto::None);
            let side = PairSide::Prefill;
            let unwound = catch_unwind(AssertUnwindSafe(|| {
                engine.shadow_side(
                    0,
                    side,
                    &req,
                    &pool,
                    pools,
                    &cx,
                    &cx,
                    pick,
                    scratch,
                    &|_| None,
                )
            }));
            assert!(unwound.is_err(), "the stage unwound");
            assert_eq!(left(scratch), found);
        }
        let side = PairSide::Decode;
        let twin = engine.shadow_side(
            0,
            side,
            &req,
            &pool,
            pools,
            &cx,
            &cx,
            pick,
            scratch,
            &|_| None,
        );
        let twin = twin.expect("the decode's shadow");
        (order(&twin), twin.trace().lifted)
    };
    let alone = decode_said(&mut Scratch::new(), false);
    assert_eq!((alone.0[0], alone.1), (1, LiftedVeto::None));
    assert_eq!(decode_said(&mut Scratch::new(), true), alone);
}

#[test]
fn a_decodes_shadow_with_no_partner_beside_the_default_sheds_under_partners() {
    let (req, pool, cx) = (facts(1), PoolFacts::default(), Constraints::default());
    let healthy: Vec<Box<dyn Filter>> = vec![Box::new(Healthy)];
    let engine = pair_engine_of(true, [vetoes(), healthy]);
    let prefills = [doubted(0, 0), doubted(1, 1)].map(|worker| classed(worker, 1));
    let decodes = [over(0, 0), over(1, 2)].map(|worker| classed(worker, 1));
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        ..PairPools::default()
    };
    let scratch = &mut Scratch::new();
    let live = engine.decide_pair(&req, &pool, pools, &cx, &cx, scratch);
    let made = (pair_of(&live), live.trace().lifted);
    assert_eq!(made, ((0, 0), LiftedVeto::Liveness));
    let pick = live.pick().expect("a pair");
    let side = PairSide::Decode;
    let shadow = engine.shadow_side(
        0,
        side,
        &req,
        &pool,
        pools,
        &cx,
        &cx,
        pick,
        scratch,
        &|_| None,
    );
    let shadow = shadow.expect("the decode's shadow");
    let partners = (ShedReason::NoEndpoints, "partners");
    assert_eq!(sided(&shadow), (partners, Some(PairSide::Decode)));
    assert_eq!(shadow.trace().lifted, LiftedVeto::None);
}

type Opens = Arc<Mutex<Vec<(&'static str, u32, usize)>>>;

#[derive(Default)]
struct Scopes {
    opens: Opens,
    closed: Arc<AtomicUsize>,
}

impl Scopes {
    fn shown(&self, name: &'static str, frame: u32) -> Box<dyn Filter> {
        Box::new(Shown {
            name,
            frame,
            opens: Arc::clone(&self.opens),
            closed: Arc::clone(&self.closed),
        })
    }

    fn handed(&self) -> Vec<(&'static str, u32, usize)> {
        let opens = std::mem::take(&mut *self.opens.lock().expect("no case panics under it"));
        let closed = self.closed.swap(0, Ordering::Relaxed);
        assert_eq!(closed, opens.len(), "each open is closed");
        opens
    }
}

#[derive(Debug)]
struct Shown {
    name: &'static str,
    frame: u32,
    opens: Opens,
    closed: Arc<AtomicUsize>,
}

impl DecisionScope for Shown {
    fn open(&self, facts: &RequestFacts<'_>, rows: &[Candidate], _: &PoolFacts<'_>) {
        let mut opens = self.opens.lock().expect("no case panics under it");
        opens.push((self.name, facts.budget_micros, rows.len()));
    }

    fn close(&self) {
        self.closed.fetch_add(1, Ordering::Relaxed);
    }

    fn frame_micros(&self) -> u32 {
        self.frame
    }
}

impl Filter for Shown {
    fn name(&self) -> &'static str {
        self.name
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }

    fn scope(&self) -> Option<&dyn DecisionScope> {
        Some(self)
    }
}

fn pair_engine_showing(decode: Vec<Box<dyn Filter>>, twins: [Vec<Box<dyn Filter>>; 2]) -> Engine {
    let side = |name: &str, filters: Vec<Box<dyn Filter>>| Profile {
        name: name.into(),
        filters,
        scorers: vec![],
        picker: Box::new(Best),
    };
    let twin = |name: &str, last: Vec<Box<dyn Filter>>| {
        let mut filters = vetoes();
        filters.extend(last);
        side(name, filters)
    };
    let healthy: Vec<Box<dyn Filter>> = vec![Box::new(Healthy)];
    let [prefill_twin, decode_twin] = twins;
    Engine::new(
        vec![
            side("prefill", healthy),
            side("decode", decode),
            twin("decode-twin", decode_twin),
            twin("prefill-twin", prefill_twin),
        ],
        vec![Binding {
            model: "*".into(),
            plan: Plan::PdPair,
            profile: 0,
            decode_profile: Some(1),
            shadow: Some(3),
            decode_shadow: Some(2),
            sessions: None,
        }],
        1,
        Needs::default(),
    )
}

fn floor() -> u32 {
    u32::try_from(SHADOW_FLOOR.as_micros()).expect("a floor in microseconds")
}

#[test]
fn a_sides_shadow_that_shows_its_rows_runs_under_its_own_scope_where_its_frames_are_left() {
    let scopes = Scopes::default();
    let twins = [
        vec![scopes.shown("shown-prefill", 2_000)],
        vec![scopes.shown("shown-decode", 3_000)],
    ];
    let engine = pair_engine_showing(vetoes(), twins);
    let prefills = [free(0, 0), free(1, 0), free(2, 0)].map(|worker| classed(worker, 1));
    let decodes = [free(0, 0), free(1, 0)].map(|worker| classed(worker, 1));
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        ..PairPools::default()
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let agreed = |budget_micros: u32| {
        let req = RequestFacts {
            budget_micros,
            ..facts(1)
        };
        let scratch = &mut Scratch::new();
        let live = engine.decide_pair(&req, &pool, pools, &cx, &cx, scratch);
        let (pick, pair) = (live.pick().expect("a pair"), pair_of(&live));
        let sides = PairSide::BOTH.map(|side| {
            let shut = engine.shadow_side(
                0,
                side,
                &req,
                &pool,
                pools,
                &cx,
                &cx,
                pick,
                scratch,
                &|_| None,
            );
            assert!(shut.is_none(), "{side:?}: run shut");
            let shadow = engine.shadow_side_as::<true>(
                0,
                side,
                &req,
                &pool,
                pools,
                &cx,
                &cx,
                pick,
                scratch,
                &|_| None,
            );
            shadow.map(|shadow| order(&shadow)[0] == [pair.0, pair.1][side.index()])
        });
        let held = (prefills[pair.0 as usize].id, pair.0);
        let again = engine.decide_decode(&req, &pool, pools, held, None, &cx, scratch);
        let shut =
            engine.shadow_decode_later(0, &req, &pool, pools, held, None, &cx, scratch, &|_| None);
        assert!(shut.is_none(), "the decode asked again: run shut");
        let later = engine.shadow_decode_later_as::<true>(
            0,
            &req,
            &pool,
            pools,
            held,
            None,
            &cx,
            scratch,
            &|_| None,
        );
        let later = later.map(|shadow| order(&shadow)[0] == pair_of(&again).1);
        (sides, later)
    };
    let floor = floor();
    let all = ([Some(true); 2], Some(true));
    assert_eq!(agreed(floor + 3_000), all);
    let each = [
        ("shown-prefill", 3_000, 3),
        ("shown-decode", 3_000, 2),
        ("shown-decode", 3_000, 2),
    ];
    assert_eq!(scopes.handed(), each);
    for held in [floor + 2_999, floor + 2_000] {
        assert_eq!(agreed(held), ([Some(true), None], None), "{held}");
        assert_eq!(scopes.handed(), [("shown-prefill", held - floor, 3)]);
    }
    for short in [floor + 1_999, floor, floor - 1, 0] {
        assert_eq!(agreed(short), ([None; 2], None), "{short}");
        assert!(scopes.handed().is_empty(), "{short}: no scope opens");
    }
    assert_eq!(agreed(u32::MAX), all);
    let widest = scopes.handed();
    let less_the_floor = |open: &(&str, u32, usize)| open.1 == u32::MAX - floor;
    assert!(widest.iter().all(less_the_floor), "{widest:?}");
}

#[test]
fn a_sides_shadow_that_shows_its_rows_says_none_over_a_mask_beside_its_rows() {
    let scopes = Scopes::default();
    let showing = |sides: [bool; 2]| {
        let twin = |shown: bool, name| {
            let stage = shown.then(|| scopes.shown(name, 1_000));
            stage.into_iter().collect::<Vec<_>>()
        };
        let twins = [
            twin(sides[0], "shown-prefill"),
            twin(sides[1], "shown-decode"),
        ];
        pair_engine_showing(vetoes(), twins)
    };
    let engine = showing([true, true]);
    let prefills = [free(0, 0), free(1, 0)].map(|worker| classed(worker, 1));
    let decodes = [free(0, 0), free(1, 0)].map(|worker| classed(worker, 1));
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        ..PairPools::default()
    };
    let pool = PoolFacts::default();
    let req = RequestFacts {
        budget_micros: u32::MAX,
        ..facts(1)
    };
    let plain = Constraints::default();
    let masked = Constraints {
        stalled: &[1],
        ..plain
    };
    let speak = |cx: &Constraints<'_>, decode_cx: &Constraints<'_>| {
        let scratch = &mut Scratch::new();
        let live = engine.decide_pair(&req, &pool, pools, cx, decode_cx, scratch);
        let (pick, pair) = (live.pick().expect("a pair"), pair_of(&live));
        let sides = PairSide::BOTH.map(|side| {
            let shadow = engine.shadow_side_as::<true>(
                0,
                side,
                &req,
                &pool,
                pools,
                cx,
                decode_cx,
                pick,
                scratch,
                &|_| None,
            );
            shadow.is_some()
        });
        let held = (prefills[pair.0 as usize].id, pair.0);
        let _ = engine.decide_decode(&req, &pool, pools, held, None, decode_cx, scratch);
        let later = engine.shadow_decode_later_as::<true>(
            0,
            &req,
            &pool,
            pools,
            held,
            None,
            decode_cx,
            scratch,
            &|_| None,
        );
        (sides, later.is_some(), scopes.handed().len())
    };
    assert_eq!(speak(&plain, &plain), ([true, true], true, 3));
    assert_eq!(speak(&masked, &plain), ([false, true], true, 2));
    assert_eq!(speak(&plain, &masked), ([true, false], false, 1));
    assert_eq!(speak(&masked, &masked), ([false, false], false, 0));

    for sides in [[false, false], [true, false], [false, true], [true, true]] {
        let engine = showing(sides);
        for (phase, shown) in [Phase::Prefill, Phase::Decode].into_iter().zip(sides) {
            let (needs, rows_shown, _) = engine.reads_for("m", phase);
            assert_eq!(rows_shown, shown, "{sides:?}: {phase:?}");
            assert_eq!(needs, engine.needs_for("m", phase));
        }
    }
}

#[test]
fn a_sides_scope_closes_on_every_path_out_of_its_run() {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    #[derive(Debug)]
    struct Whole;

    impl Filter for Whole {
        fn name(&self) -> &'static str {
            "whole"
        }
        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }
    }

    #[derive(Debug)]
    struct Unwinds;

    impl Filter for Unwinds {
        fn name(&self) -> &'static str {
            "unwinds"
        }
        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            panic!("this stage unwinds where it is asked");
        }
    }

    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let req = RequestFacts {
        budget_micros: u32::MAX,
        ..facts(1)
    };
    let decodes = [free(0, 0), free(1, 0)].map(|worker| classed(worker, 1));
    let prefill_said = |engine: &Engine, prefills: &[Candidate]| {
        let pools = PairPools {
            prefills,
            decodes: &decodes,
            ..PairPools::default()
        };
        let scratch = &mut Scratch::new();
        let live = engine.decide_pair(&req, &pool, pools, &cx, &cx, scratch);
        let pick = live.pick().expect("a pair");
        let side = PairSide::Prefill;
        catch_unwind(AssertUnwindSafe(|| {
            engine.shadow_side_as::<true>(
                0,
                side,
                &req,
                &pool,
                pools,
                &cx,
                &cx,
                pick,
                scratch,
                &|_| None,
            )
        }))
    };
    let opened = [("shown-prefill", u32::MAX - floor(), 2)];

    let scopes = Scopes::default();
    let mut decode = vetoes();
    decode.push(Box::new(Whole));
    let twins = [vec![scopes.shown("shown-prefill", 1_000)], vec![]];
    let engine = pair_engine_showing(decode, twins);
    let busy = [over(0, 1), over(1, 5)].map(|worker| classed(worker, 1));
    let said = prefill_said(&engine, &busy);
    assert!(matches!(said, Ok(None)), "none behind its run");
    assert_eq!(
        scopes.handed(),
        opened,
        "its scope was opened, and is closed"
    );

    let scopes = Scopes::default();
    let last: Box<dyn Filter> = Box::new(Unwinds);
    let twins = [vec![scopes.shown("shown-prefill", 1_000), last], vec![]];
    let engine = pair_engine_showing(vetoes(), twins);
    let idle = [free(0, 0), free(1, 0)].map(|worker| classed(worker, 1));
    assert!(prefill_said(&engine, &idle).is_err(), "the stage unwound");
    assert_eq!(scopes.handed(), opened, "closed while the panic unwinds");
}

#[cfg(feature = "wasm")]
#[test]
fn a_sides_shadow_marks_its_thread_for_its_run_and_a_live_pair_behind_it_closes_unmarked() {
    use crate::engine::framework::ShadowRun;

    #[derive(Debug, Default)]
    struct Marked(Mutex<Vec<bool>>);

    impl Marked {
        fn note(&self) {
            let mut marks = self.0.lock().expect("no case panics under it");
            marks.push(ShadowRun::on_this_thread());
        }

        fn read(&self) -> Vec<bool> {
            std::mem::take(&mut *self.0.lock().expect("no case panics under it"))
        }
    }

    impl DecisionScope for Marked {
        fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {
            self.note();
        }

        fn close(&self) {
            self.note();
        }
    }

    #[derive(Debug)]
    struct Reads(Arc<Marked>);

    impl Filter for Reads {
        fn name(&self) -> &'static str {
            "reads-the-mark"
        }
        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }
        fn scope(&self) -> Option<&dyn DecisionScope> {
            Some(&*self.0)
        }
    }

    let [live, prefill_side, decode_side] = [(); 3].map(|()| Arc::new(Marked::default()));
    let reads = |marked: &Arc<Marked>| -> Vec<Box<dyn Filter>> {
        vec![Box::new(Reads(Arc::clone(marked)))]
    };
    let mut decode = vetoes();
    decode.extend(reads(&live));
    let engine = pair_engine_showing(decode, [reads(&prefill_side), reads(&decode_side)]);
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let req = RequestFacts {
        budget_micros: u32::MAX,
        ..facts(1)
    };
    let decodes = [free(0, 0), free(1, 0)].map(|worker| classed(worker, 1));
    let idle = [free(0, 0), free(1, 0)].map(|worker| classed(worker, 1));
    let busy = [over(0, 1), over(1, 5)].map(|worker| classed(worker, 1));
    let scratch = &mut Scratch::new();
    for (prefills, speaks) in [(&idle[..], true), (&busy[..], false)] {
        let pools = PairPools {
            prefills,
            decodes: &decodes,
            ..PairPools::default()
        };
        let first = engine.decide_pair(&req, &pool, pools, &cx, &cx, scratch);
        assert_eq!(live.read(), [false, false], "a live pair's scope");
        let pick = first.pick().expect("a pair");
        let said = PairSide::BOTH.map(|side| {
            let shadow = engine.shadow_side_as::<true>(
                0,
                side,
                &req,
                &pool,
                pools,
                &cx,
                &cx,
                pick,
                scratch,
                &|_| None,
            );
            shadow.is_some()
        });
        assert_eq!(said, [speaks, true]);
        assert_eq!(prefill_side.read(), [true, true], "the prefill's shadow");
        assert_eq!(decode_side.read(), [true, true], "the decode's shadow");
        assert!(!ShadowRun::on_this_thread(), "no mark behind the sides");
        let behind = engine.decide_pair(&req, &pool, pools, &cx, &cx, scratch);
        assert!(behind.pick().is_some());
        assert_eq!(live.read(), [false, false], "a live pair behind them");
    }
}
