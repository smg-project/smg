//! The cases of the trace a pair's side writes: the best rows a side's own
//! run names, and the run of a decode side whose pick is joined under the
//! prefill side's trace ([`run_profile_joined`]).

use super::*;

/// A pair's decode side is run for a pick that stands under the prefill
/// side's trace: the pick names no best row of its own, and it is the
/// side's own run's in every other field and in its targets. A shed of
/// that run is the pair's own answer: it names its best rows, as the
/// side's own run does.
#[test]
fn a_joined_sides_pick_names_no_best_row_and_its_shed_names_them() {
    /// Compares every survivor and declines.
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
        if joined {
            run_profile_joined(profile, 0, &facts, &said, set, &cx, &mut buf)
        } else {
            run_profile(profile, 0, &facts, &said, set, &cx, &mut buf)
        }
    };
    let order = |pick: &Pick| -> Vec<u32> { pick.targets.iter().map(|t| t.position).collect() };

    let profile = least_requests_profile();
    let (own, joined) = (run(&profile, false), run(&profile, true));
    let own = own.pick().expect("the side's own pick");
    let joined = joined.pick().expect("a joined pick");
    assert_eq!(own.trace.top_len, 3, "the side's own run names three");
    assert_eq!(own.trace.top[0].0, WorkerId(101), "its best row first");
    assert_eq!(joined.trace.top_len, 0, "a joined pick names none");
    assert_eq!(joined.trace.survivors.get(), Some(4), "and counts its rows");
    // Whole in every other field, with the targets of the side's own run.
    let bare = Trace {
        top: joined.trace.top,
        top_len: 0,
        ..own.trace
    };
    assert_eq!(joined.trace, bare);
    assert_eq!(order(joined), order(own));
    assert_eq!(order(joined), vec![1, 3, 2, 0]);

    // A picker that declines sheds the side, and the shed names its rows.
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

/// A side under the front's word that the decision's picks take no turn of
/// a list ends in the side's home for a name ([`side_emptied`]), which
/// writes the scoring half's end again. That end follows the half's word:
/// the joined side's pick names no best row there either, and it is the
/// prefill side's own pick in every other field and in its targets.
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
        // The crate's own rotation behind a scorer, each run with a
        // rotation of its own: the word is said under no other picker.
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
        if joined {
            run_profile_joined(&profile, 0, &facts, &said, set, &cx, &mut buf)
        } else {
            run_pair_side(&profile, 0, &facts, &said, set, &cx, &mut buf)
        }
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
