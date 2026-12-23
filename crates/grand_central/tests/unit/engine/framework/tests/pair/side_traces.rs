use super::*;

#[test]
fn a_joined_sides_pick_names_no_best_row_and_its_shed_names_them() {
    #[derive(Debug)]
    struct Declines;
    impl Lifecycle for Declines {}
    impl Picker for Declines {
        fn name(&self) -> &'static str {
            "declines"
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
    let pool = [
        candidate(0, 5),
        candidate(1, 1),
        candidate(2, 3),
        candidate(3, 2),
    ];
    let facts = RequestFacts {
        model: "m",
        phase: Phase::Decode,
        seed: 7,
        ..RequestFacts::default()
    };
    let run = |profile: &Profile, joined: bool| {
        let (said, cx) = (PoolFacts::default(), Constraints::default());
        let set = Set::side(&pool, None, None);
        let mut buf = Buffers::default();
        let mut decision = undecided();
        let plan = StagePlan::of(profile);
        let planned = Planned::new(profile, &plan);
        if joined {
            #[cfg(feature = "in-process")]
            let pools = PairPools::default();
            run_profile_joined(
                planned,
                0,
                &facts,
                &said,
                set,
                &cx,
                &mut buf,
                false,
                #[cfg(feature = "in-process")]
                (&pools, 1, false),
                &mut decision,
            );
        } else {
            run_profile(planned, 0, &facts, &said, set, &cx, &mut buf, &mut decision);
        }
        assert!(written(&decision), "{UNWRITTEN_ROOM}");
        decision
    };
    let order = |pick: &Pick| -> Vec<u32> { pick.targets.iter().map(|t| t.position).collect() };

    let profile = least_requests_profile();
    let (own, joined) = (run(&profile, false), run(&profile, true));
    let own = own.pick().expect("the side's own pick");
    let joined = joined.pick().expect("a joined pick");
    assert_eq!(own.trace.top_len, 3, "the side's own run names three");
    assert_eq!(own.trace.top[0].0, WorkerId(101), "its best row first");
    assert_eq!(joined.trace.top_len, 0, "a joined pick names none");
    assert_eq!(joined.trace, Trace::default());
    assert_eq!(order(joined), order(own));
    assert_eq!(order(joined), vec![1, 3, 2, 0]);

    let declines = Profile {
        picker: Box::new(Declines),
        ..least_requests_profile()
    };
    let (own, joined) = (run(&declines, false), run(&declines, true));
    assert_eq!(joined, own, "a shed is the side's own run's");
    match joined {
        Decision::Shed(shed) => {
            assert_eq!(shed.reason, ShedReason::PolicyDeclined);
            assert_eq!(shed.emptied_by, "declines");
            assert_eq!(shed.trace.top_len, 3, "a shed names its best rows");
        }
        picked => panic!("a decline answered {picked:?}"),
    }
}

#[test]
fn a_joined_sides_pick_under_the_fronts_word_names_no_best_row_either() {
    let pool = [
        candidate(0, 5),
        candidate(1, 1),
        candidate(2, 3),
        candidate(3, 2),
    ];
    let facts = RequestFacts {
        model: "m",
        phase: Phase::Decode,
        seed: 7,
        ..RequestFacts::default()
    };
    let run = |joined: bool| {
        let profile = Profile {
            picker: Box::new(RoundRobin::new()),
            ..least_requests_profile()
        };
        let (said, cx) = (PoolFacts::default(), Constraints::default());
        let set = Set::side(&pool, None, None);
        let mut buf = Buffers {
            turnless: true,
            ..Buffers::default()
        };
        let mut decision = undecided();
        let plan = StagePlan::of(&profile);
        let planned = Planned::new(&profile, &plan);
        if joined {
            #[cfg(feature = "in-process")]
            let pools = PairPools::default();
            run_profile_joined(
                planned,
                0,
                &facts,
                &said,
                set,
                &cx,
                &mut buf,
                false,
                #[cfg(feature = "in-process")]
                (&pools, 1, false),
                &mut decision,
            );
        } else {
            run_pair_side(
                planned,
                0,
                &facts,
                &said,
                set,
                &cx,
                &mut buf,
                false,
                &mut decision,
            );
        }
        assert!(written(&decision), "{UNWRITTEN_ROOM}");
        decision
    };
    let order = |pick: &Pick| -> Vec<u32> { pick.targets.iter().map(|t| t.position).collect() };

    let (own, joined) = (run(false), run(true));
    let own = own.pick().expect("the prefill side's pick");
    let joined = joined.pick().expect("a joined pick");
    assert_eq!(own.trace.top_len, 3, "the prefill side's run names three");
    assert_eq!(own.trace.top[0].0, WorkerId(101), "its best row first");
    assert_eq!(joined.trace.top_len, 0, "a joined pick names none");
    assert_eq!(joined.trace.survivors.get(), Some(4), "and counts its rows");
    let bare = Trace {
        top: joined.trace.top,
        top_len: 0,
        ..own.trace
    };
    assert_eq!(joined.trace, bare);
    assert_eq!(order(joined), order(own));
}

#[cfg(feature = "in-process")]
#[test]
fn a_kept_joined_decode_pick_leaves_trace_default_and_skips_alike_scores() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct Counted(Arc<AtomicUsize>);
    impl Lifecycle for Counted {}
    impl Scorer for Counted {
        fn name(&self) -> &'static str {
            "counted-joined"
        }
        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.0.fetch_add(1, Ordering::Relaxed);
            out[..kept.len()].fill(0.5);
            TieBand::NORMALIZED
        }
    }

    let (prefills, mut decodes) = (classed_rows(&[1; 2]), classed_rows(&[1; 3]));
    for (i, row) in decodes.iter_mut().enumerate() {
        row.id = WorkerId(200 + i as u64);
    }
    let pools = PairPools::of(&prefills, &decodes);
    let facts = RequestFacts {
        model: "m",
        phase: Phase::Decode,
        seed: 7,
        ..RequestFacts::default()
    };
    let missed = [prefills[0].id];
    let again = Constraints {
        excluded: &missed,
        ..Constraints::default()
    };
    let _lent = Lent::of(
        Some(DecodeTurn {
            place: 0,
            profile: 0,
            partners_id: pools.partner_id(1, false),
        }),
        &missed,
    );

    let plain = round_robin_profile();
    let plain_plan = StagePlan::of(&plain);
    let mut buf = Buffers::default();
    let mut decision = undecided();
    run_profile_joined(
        Planned::new(&plain, &plain_plan),
        0,
        &facts,
        &PoolFacts::default(),
        Set::side(&decodes, None, None),
        &again,
        &mut buf,
        false,
        (&pools, 1, false),
        &mut decision,
    );
    let pick = decision.pick().expect("kept joined pick");
    assert_eq!(pick.targets.first().unwrap().position, 0);
    assert_eq!(pick.trace, Trace::default());
    assert!(
        buf.scores.is_empty(),
        "no scorers means no alike score fill"
    );

    let calls = Arc::new(AtomicUsize::new(0));
    let scored = Profile {
        scorers: vec![WeightedScorer::of(
            Box::new(Counted(Arc::clone(&calls))),
            1.0,
        )],
        ..round_robin_profile()
    };
    let scored_plan = StagePlan::of(&scored);
    let mut buf = Buffers::default();
    let mut decision = undecided();
    run_profile_joined(
        Planned::new(&scored, &scored_plan),
        0,
        &facts,
        &PoolFacts::default(),
        Set::side(&decodes, None, None),
        &again,
        &mut buf,
        false,
        (&pools, 1, false),
        &mut decision,
    );
    let pick = decision.pick().expect("scored kept joined pick");
    assert_eq!(pick.targets.first().unwrap().position, 0);
    assert_eq!(pick.trace, Trace::default());
    assert_eq!(calls.load(Ordering::Relaxed), 1);

    let mut overloaded = decodes.clone();
    for row in &mut overloaded {
        row.health.overloaded = true;
    }
    let half_live = Half::new(
        Planned::new(&plain, &plain_plan),
        0,
        &facts,
        &overloaded,
        &again,
    );
    let mut buf = Buffers::default();
    buf.reserve(overloaded.len());
    half_live.usable(LiftedVeto::Overload, true, &mut buf);
    let live_default = vetoed::paired_decode_with::<false>(
        &half_live,
        &[1],
        &PoolFacts::default(),
        &mut buf,
        false,
        Some(0),
    );
    let live_pick = live_default.pick().expect("live default kept pick");
    assert_eq!(live_pick.targets.first().unwrap().position, 0);
    assert_eq!(
        live_pick.trace,
        Trace {
            lifted: LiftedVeto::Overload,
            ..Trace::default()
        }
    );
    assert!(buf.scores.is_empty());

    let half_shadow = Half::new(
        Planned::new(&plain, &plain_plan),
        2,
        &facts,
        &overloaded,
        &again,
    );
    let mut buf = Buffers::default();
    buf.reserve(overloaded.len());
    half_shadow.usable(LiftedVeto::Overload, true, &mut buf);
    let shadow_default = vetoed::paired_decode_with::<true>(
        &half_shadow,
        &[1],
        &PoolFacts::default(),
        &mut buf,
        false,
        Some(0),
    );
    let shadow_pick = shadow_default.pick().expect("shadow default kept pick");
    assert_eq!(shadow_pick.targets.first().unwrap().position, 0);
    assert_eq!(shadow_pick.trace.profile, 2);
    assert_eq!(shadow_pick.trace.survivors, Survivors::counted(3));
    assert_eq!(shadow_pick.trace.top_len, 3);
    assert_eq!(shadow_pick.trace.lifted, LiftedVeto::Overload);
}
