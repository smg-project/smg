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
