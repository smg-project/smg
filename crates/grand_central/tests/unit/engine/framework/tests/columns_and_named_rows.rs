use super::*;

#[derive(Debug)]
struct ByOverlap;

impl Lifecycle for ByOverlap {}

impl Scorer for ByOverlap {
    fn name(&self) -> &'static str {
        "by-overlap"
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        _: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        for (score, &i) in out.iter_mut().zip(kept) {
            *score = facts.affinity_at(i).overlap_blocks as f32 / 100.0;
        }
        TieBand::NORMALIZED
    }

    fn needs(&self) -> Needs {
        Needs {
            affinity: true,
            ..Needs::default()
        }
    }
}

fn overlap_engine(binding: Binding) -> Engine {
    let profile = Profile {
        name: "overlap".into(),
        filters: vec![Box::new(Healthy)],
        scorers: vec![WeightedScorer {
            scorer: Box::new(ByOverlap),
            weight: 1.0,
        }],
        picker: Box::new(Best),
    };
    Engine::new(vec![profile], vec![binding], 1, Needs::default())
}

fn refused_for_its_column(decision: &Decision) -> bool {
    matches!(
        decision,
        Decision::Shed(shed)
            if (shed.reason, shed.emptied_by) == (ShedReason::PolicyDeclined, "affinity-column")
    )
}

#[test]
fn a_column_of_another_length_is_refused_at_the_regular_entry() {
    let engine = overlap_engine(Binding {
        model: "m".into(),
        ..single_binding()
    });
    let pool = [candidate(0, 0), candidate(1, 0), candidate(2, 0)];
    let decide = |model: &'static str, column: &[AffinityFacts]| {
        let facts = RequestFacts {
            model,
            affinity: column,
            ..RequestFacts::default()
        };
        engine.decide(
            &facts,
            &PoolFacts::default(),
            &pool,
            &Constraints::default(),
            &mut Scratch::new(),
        )
    };
    assert_eq!(lead(&decide("m", &held(&[10, 90, 20]))), Some(1));
    assert!(decide("m", &[]).pick().is_some());
    for column in [held(&[10, 90]), held(&[10, 90, 20, 30])] {
        let decision = decide("m", &column);
        assert!(
            refused_for_its_column(&decision),
            "a column of {} for three candidates answered {decision:?}",
            column.len()
        );
        assert_eq!(decision.trace().made_under(), None);
    }
    assert!(refused_for_its_column(&decide("unbound", &held(&[10, 90]))));
    assert!(matches!(
        decide("unbound", &held(&[10, 90, 20])),
        Decision::Shed(shed) if shed.emptied_by == "binding"
    ));
}

#[test]
fn a_holder_a_host_named_leads_as_the_deepest_overlap_of_a_column_does() {
    use crate::engine::{AffinityHolder, AffinityRows};
    let engine = overlap_engine(Binding {
        model: "m".into(),
        ..single_binding()
    });
    let pool = [candidate(0, 0), candidate(1, 0), candidate(2, 0)];
    let decide = |column: &[AffinityFacts], named: Option<AffinityRows<'_>>| {
        let facts = RequestFacts {
            model: "m",
            affinity: column,
            named,
            ..RequestFacts::default()
        };
        engine.decide(
            &facts,
            &PoolFacts::default(),
            &pool,
            &Constraints::default(),
            &mut Scratch::new(),
        )
    };
    let holders = [
        AffinityHolder {
            row: 0,
            overlap_blocks: 10,
            predicted_blocks: 0,
        },
        AffinityHolder {
            row: 1,
            overlap_blocks: 90,
            predicted_blocks: 0,
        },
    ];
    let named = AffinityRows {
        holders: &holders,
        ..AffinityRows::default()
    };
    assert_eq!(lead(&decide(&[], Some(named))), Some(1));
    assert!(decide(&[], Some(AffinityRows::default())).pick().is_some());
    assert_eq!(lead(&decide(&held(&[10, 90, 20]), None)), Some(1));
}

/// A release build does not check, so the case is a debug build's alone.
#[cfg(debug_assertions)]
#[test]
fn rows_named_out_of_order_past_the_pool_or_beside_a_column_stop_a_debug_build() {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use crate::engine::{view::Cap, AffinityHolder, AffinityRows};
    let engine = overlap_engine(Binding {
        model: "m".into(),
        ..single_binding()
    });
    let pool = [candidate(0, 0), candidate(1, 0), candidate(2, 0)];
    let column = held(&[10, 90, 20]);
    let shapes = [
        ("holders out of order", &[][..], &[2, 1][..], &[][..]),
        ("a holder named twice", &[][..], &[1, 1][..], &[][..]),
        ("a holder past the pool", &[][..], &[1, 3][..], &[][..]),
        ("warming rows out of order", &[][..], &[][..], &[1, 0][..]),
        ("a warming row named twice", &[][..], &[][..], &[1, 1][..]),
        ("a warming row past the pool", &[][..], &[][..], &[3][..]),
        ("rows named beside a column", &column[..], &[1][..], &[][..]),
    ];
    for (what, column, holders, warming) in shapes {
        let holders: Vec<AffinityHolder> = holders
            .iter()
            .map(|&row| AffinityHolder {
                row,
                overlap_blocks: 90,
                predicted_blocks: 0,
            })
            .collect();
        let stopped = catch_unwind(AssertUnwindSafe(|| {
            let facts = RequestFacts {
                model: "m",
                affinity: column,
                named: Some(AffinityRows {
                    holders: &holders,
                    warming,
                    thin: false,
                    mean_in_flight: None,
                    drawn_idle_peer: false,
                    tree: None,
                    cap: Cap::Unsaid,
                    cut: false,
                }),
                ..RequestFacts::default()
            };
            engine.decide(
                &facts,
                &PoolFacts::default(),
                &pool,
                &Constraints::default(),
                &mut Scratch::new(),
            )
        }))
        .expect_err(what);
        let said = stopped
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| stopped.downcast_ref::<&str>().copied())
            .unwrap_or_default();
        assert!(
            said.contains("rows named in the column's place"),
            "{what} stopped by another word: {said}"
        );
    }
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "a row's position is its index")]
fn a_misplaced_row_stops_a_debug_build_at_the_regular_entry() {
    let engine = overlap_engine(single_binding());
    let mut pool = [candidate(0, 0), candidate(1, 0)];
    pool[1].position = 5;
    let decision = engine.decide(
        &RequestFacts::default(),
        &PoolFacts::default(),
        &pool,
        &Constraints::default(),
        &mut Scratch::new(),
    );
    panic!("a misplaced row answered {decision:?}");
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "a score for every row kept")]
fn a_scorer_asked_over_scores_not_sized_to_the_rows_kept_stops_a_debug_build() {
    let pool = [candidate(0, 0)];
    let mut buf = Buffers::default();
    buf.keep_rows([0]);
    let band = buf.score_by(&LeastRequests, &RequestFacts::default(), &pool);
    panic!("a scorer handed no score answered {band:?}");
}

/// The last opening's places name the pool's end, which is no row of it.
#[test]
fn the_operations_that_write_kept_rows_write_behind_the_rows_that_stand() {
    let mut buf = Buffers::default();
    buf.keep_rows([7]);
    buf.keep_rows([2]);
    assert_eq!(buf.kept, [7, 2], "rows behind the row that stood");
    buf.keep_among(&[5, 6, 9], |row| row != 6);
    assert_eq!(buf.kept, [7, 2, 5, 9], "the rows kept among three");
    let rows = [Candidate::default(); 3];
    buf.open(&rows, &Constraints::default());
    assert_eq!(buf.kept, [7, 2, 5, 9, 0, 1, 2], "every row of a pool");
    let held = Constraints {
        places: Some(&[1, 3]),
        ..Constraints::default()
    };
    buf.open(&rows, &held);
    assert_eq!(
        buf.kept,
        [7, 2, 5, 9, 0, 1, 2, 1],
        "the one place under the pool's end"
    );
    buf.keep_none();
    assert!(buf.is_empty(), "the one operation of the four that empties");
}

fn decide_pair_beside(
    engine: &Engine,
    prefills: &[Candidate],
    decodes: &[Candidate],
    prefill_affinity: &[AffinityFacts],
    decode_affinity: &[AffinityFacts],
) -> Decision {
    let facts = RequestFacts {
        model: "m",
        ..RequestFacts::default()
    };
    engine.decide_pair(
        &facts,
        &PoolFacts::default(),
        PairPools {
            prefills,
            decodes,
            prefill_affinity,
            decode_affinity,
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut Scratch::new(),
    )
}

#[test]
fn a_column_of_another_length_is_refused_at_each_side_of_the_pair_entry() {
    let engine = overlap_engine(pair_binding());
    let (prefills, decodes) = (paired(2), paired(3));
    let (two, three) = (held(&[10, 90]), held(&[10, 90, 20]));
    let refused = |prefill_affinity: &[AffinityFacts], decode_affinity: &[AffinityFacts]| {
        refused_for_its_column(&decide_pair_beside(
            &engine,
            &prefills,
            &decodes,
            prefill_affinity,
            decode_affinity,
        ))
    };
    assert!(!refused(&two, &three));
    assert!(!refused(&[], &[]));
    assert!(!refused(&two, &[]));
    assert!(refused(&three, &three));
    assert!(refused(&two, &two));
}

#[test]
fn a_column_on_the_request_is_refused_at_the_pair_entry() {
    let engine = overlap_engine(pair_binding());
    let (prefills, decodes) = (paired(2), paired(2));
    let decide = |on_the_request: &[AffinityFacts]| {
        let facts = RequestFacts {
            model: "m",
            affinity: on_the_request,
            ..RequestFacts::default()
        };
        engine.decide_pair(
            &facts,
            &PoolFacts::default(),
            PairPools {
                prefills: &prefills,
                decodes: &decodes,
                ..PairPools::default()
            },
            &Constraints::default(),
            &Constraints::default(),
            &mut Scratch::new(),
        )
    };
    assert!(decide(&[]).pick().is_some());
    assert!(refused_for_its_column(&decide(&held(&[10, 90]))));
}

#[test]
fn rows_named_on_the_request_are_refused_at_the_pair_entry() {
    let engine = overlap_engine(pair_binding());
    let (prefills, decodes) = (paired(2), paired(2));
    let facts = RequestFacts {
        model: "m",
        named: Some(AffinityRows::default()),
        ..RequestFacts::default()
    };
    let decision = engine.decide_pair(
        &facts,
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills,
            decodes: &decodes,
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    assert!(refused_for_its_column(&decision), "{decision:?}");
}

#[test]
fn a_pair_side_reads_no_rows_named_on_the_request() {
    let (prefills, decodes) = (paired(2), paired(2));
    let holders = [crate::engine::AffinityHolder {
        row: 1,
        overlap_blocks: 8,
        predicted_blocks: 0,
    }];
    let facts = RequestFacts {
        model: "m",
        named: Some(AffinityRows {
            holders: &holders,
            ..AffinityRows::default()
        }),
        ..RequestFacts::default()
    };
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        ..PairPools::default()
    };
    for (side, name) in [(PairSide::Prefill, "prefill"), (PairSide::Decode, "decode")] {
        let (_, read) = pools.side(side, &facts).expect("an empty column fits");
        assert!(read.named.is_none(), "the {name} side");
    }
}

#[test]
fn each_side_of_a_pair_reads_its_own_places_on_a_lent_ring() {
    let (prefills, decodes) = (paired(2), paired(2));
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        ..PairPools::default()
    };
    let read = |decode_ring_positions: Option<&[u64]>| {
        let facts = RequestFacts {
            model: "m",
            ring_positions: &[7],
            decode_ring_positions,
            ..RequestFacts::default()
        };
        [(PairSide::Prefill, "prefill"), (PairSide::Decode, "decode")].map(|(side, name)| {
            let (_, read) = pools.side(side, &facts).expect("an empty column fits");
            assert!(read.decode_ring_positions.is_none(), "the {name} side");
            read.ring_positions.to_vec()
        })
    };
    assert_eq!(read(None), [vec![7], vec![7]]);
    assert_eq!(read(Some(&[3, 5])), [vec![7], vec![3, 5]]);
    assert_eq!(read(Some(&[])), [vec![7], vec![]]);
}

#[test]
fn each_side_of_a_pair_reads_its_own_pools_column() {
    let engine = overlap_engine(pair_binding());
    let (prefills, decodes) = (paired(2), paired(2));
    let (rising, falling) = (held(&[10, 90]), held(&[90, 10]));
    let pair = |prefill_affinity: &[AffinityFacts], decode_affinity: &[AffinityFacts]| {
        let decision = decide_pair_beside(
            &engine,
            &prefills,
            &decodes,
            prefill_affinity,
            decode_affinity,
        );
        let target = *decision
            .pick()
            .and_then(|pick| pick.targets.first())
            .expect("a pair");
        (
            target.position,
            target.pair.expect("a decode").decode_position,
        )
    };
    assert_eq!(pair(&rising, &falling), (1, 0));
    assert_eq!(pair(&falling, &rising), (0, 1));
}

#[test]
fn a_narrowed_pool_reads_each_survivors_own_entry_of_the_column() {
    let engine = overlap_engine(single_binding());
    let mut pool = [
        candidate(0, 0),
        candidate(1, 0),
        candidate(2, 0),
        candidate(3, 0),
    ];
    pool[0].health.healthy = false;
    pool[1].health.healthy = false;
    let column = held(&[90, 80, 10, 70]);
    let facts = RequestFacts {
        model: "m",
        affinity: &column,
        ..RequestFacts::default()
    };
    let decision = engine.decide(
        &facts,
        &PoolFacts::default(),
        &pool,
        &Constraints::default(),
        &mut Scratch::new(),
    );
    assert_eq!(lead(&decision), Some(3));
}

#[test]
fn a_profile_whose_stage_may_refuse_by_reports_says_so_at_the_lookup() {
    #[derive(Debug)]
    struct Counted;

    impl Filter for Counted {
        fn name(&self) -> &'static str {
            "counted"
        }

        fn keep(&self, facts: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
            facts.in_flight(c) == 0
        }
    }

    #[derive(Debug)]
    struct Scored;

    impl Lifecycle for Scored {}

    impl Scorer for Scored {
        fn name(&self) -> &'static str {
            "scored"
        }

        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }
    }

    let engine_of =
        |profile| Engine::new(vec![profile], vec![single_binding()], 1, Needs::default());
    let word = |engine: &Engine, phase| {
        let (_, _, word) = engine.reads_for("m", phase);
        assert_eq!(engine.refuses_by_reports("m", phase), word, "{phase:?}");
        word
    };
    let plain = engine_of(least_requests_profile());
    assert!(!word(&plain, Phase::Single));
    let filtered = || Profile {
        filters: vec![Box::new(Counted)],
        ..least_requests_profile()
    };
    let scored = Profile {
        scorers: vec![WeightedScorer {
            scorer: Box::new(Scored),
            weight: 1.0,
        }],
        ..least_requests_profile()
    };
    let (_, shown, by_reports) = engine_of(filtered()).reads_for("m", Phase::Single);
    assert!(by_reports, "the filter's word is the profile's");
    assert!(!shown, "no plugin is shown its rows");
    let scored = word(&engine_of(scored), Phase::Single);
    assert!(scored, "the scorer's word is the profile's");
    assert!(word(&engine_of(filtered()), Phase::Decode));
    let ahead = Engine::new(
        vec![least_requests_profile(), filtered()],
        vec![Binding {
            decode_profile: Some(1),
            ..pair_binding()
        }],
        1,
        Needs::default(),
    );
    assert!(!word(&ahead, Phase::Prefill));
    assert!(word(&ahead, Phase::Decode));
    let behind = |plan: Plan| {
        let pair = Binding {
            plan,
            ..pair_binding()
        };
        Engine::new(
            vec![least_requests_profile(), filtered()],
            vec![pair],
            1,
            Needs::default(),
        )
    };
    let three = behind(Plan::Epd { encode: 1 });
    assert!(word(&three, Phase::Encode));
    assert!(!word(&three, Phase::Decode));
    assert!(!word(&behind(Plan::PdPair), Phase::Encode));
    let under = |live: Profile, shadow: Profile, binding: Binding| {
        Engine::new(vec![live, shadow], vec![binding], 1, Needs::default())
    };
    let single = || Binding {
        shadow: Some(1),
        ..single_binding()
    };
    let sides = || Binding {
        shadow: Some(1),
        decode_shadow: Some(1),
        ..pair_binding()
    };
    let quiet = under(least_requests_profile(), filtered(), single());
    assert!(!word(&quiet, Phase::Single));
    let refusing = under(filtered(), least_requests_profile(), single());
    assert!(word(&refusing, Phase::Single));
    for phase in [Phase::Prefill, Phase::Decode] {
        let quiet = under(least_requests_profile(), filtered(), sides());
        assert!(!word(&quiet, phase), "{phase:?}");
        let refusing = under(filtered(), least_requests_profile(), sides());
        assert!(word(&refusing, phase), "{phase:?}");
    }
}

#[test]
fn a_profile_that_shows_its_rows_is_told_and_declines_rows_not_written_for_it() {
    #[derive(Debug)]
    struct Shown;

    impl Lifecycle for Shown {}

    impl DecisionScope for Shown {
        fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {}

        fn close(&self) {}
    }

    impl Filter for Shown {
        fn name(&self) -> &'static str {
            "shown"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }

        fn scope(&self) -> Option<&dyn DecisionScope> {
            Some(self)
        }
    }

    let engine_of =
        |profile| Engine::new(vec![profile], vec![single_binding()], 1, Needs::default());
    let plain = engine_of(least_requests_profile());
    let needs = plain.needs_for("m", Phase::Single);
    assert_eq!(plain.reads_for("m", Phase::Single), (needs, false, false));
    let engine = engine_of(Profile {
        filters: vec![Box::new(Shown)],
        ..least_requests_profile()
    });
    assert!(engine.reads_for("m", Phase::Single).1);
    let pool = [candidate(0, 0), candidate(1, 0)];
    let facts = RequestFacts {
        model: "m",
        ..RequestFacts::default()
    };
    let masked = Constraints {
        stalled: &[0],
        ..Constraints::default()
    };
    let written = Constraints::default();
    let decide = |facts: &RequestFacts<'_>, cx: &Constraints<'_>| {
        engine.decide(facts, &PoolFacts::default(), &pool, cx, &mut Scratch::new())
    };
    assert!(lead(&decide(&facts, &written)).is_some());
    let Decision::Shed(shed) = decide(&facts, &masked) else {
        panic!("a mask beside the rows is declined");
    };
    assert_eq!(
        (shed.reason, shed.emptied_by),
        (ShedReason::PolicyDeclined, WRITTEN_ROWS)
    );
    assert_eq!(shed.trace.made_under(), Some(0));
    assert!(lead(&plain.decide(
        &facts,
        &PoolFacts::default(),
        &pool,
        &masked,
        &mut Scratch::new()
    ))
    .is_some());
    let pair = Engine::new(
        vec![
            least_requests_profile(),
            Profile {
                filters: vec![Box::new(Shown)],
                ..least_requests_profile()
            },
        ],
        vec![Binding {
            decode_profile: Some(1),
            ..pair_binding()
        }],
        1,
        Needs::default(),
    );
    assert!(!pair.reads_for("m", Phase::Prefill).1);
    assert!(pair.reads_for("m", Phase::Decode).1);
}

#[test]
fn a_pair_side_that_shows_its_rows_declines_a_mask_beside_them() {
    #[derive(Debug)]
    struct Shown(Arc<Mutex<(u32, u32)>>);

    impl Lifecycle for Shown {}

    impl DecisionScope for Shown {
        fn open(&self, _: &RequestFacts<'_>, rows: &[Candidate], _: &PoolFacts<'_>) {
            let mut seen = self.0.lock().expect("the lock");
            seen.0 += 1;
            seen.1 += rows.iter().filter(|row| row.health.stalled).count() as u32;
        }

        fn close(&self) {}
    }

    impl Filter for Shown {
        fn name(&self) -> &'static str {
            "shown"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }

        fn scope(&self) -> Option<&dyn DecisionScope> {
            Some(self)
        }
    }

    let seen = Arc::new(Mutex::new((0u32, 0u32)));
    let shows = || Profile {
        filters: vec![Box::new(Healthy), Box::new(Shown(Arc::clone(&seen)))],
        ..least_requests_profile()
    };
    let read = || *seen.lock().expect("the lock");
    let pair_of = |prefill: Profile, decode: Profile| {
        let binding = Binding {
            decode_profile: Some(1),
            ..pair_binding()
        };
        Engine::new(vec![prefill, decode], vec![binding], 1, Needs::default())
    };
    let (prefills, mut decodes) = (paired(2), paired(2));
    let facts = RequestFacts {
        model: "m",
        ..RequestFacts::default()
    };
    let masked = Constraints {
        stalled: &[0],
        ..Constraints::default()
    };
    let written = Constraints::default();
    let decide = |engine: &Engine, decodes: &[Candidate], sides: [&Constraints<'_>; 2]| {
        let pools = PairPools {
            prefills: &prefills,
            decodes,
            ..PairPools::default()
        };
        let pool = PoolFacts::default();
        engine.decide_pair(
            &facts,
            &pool,
            pools,
            sides[0],
            sides[1],
            &mut Scratch::new(),
        )
    };
    let declined = |decision: &Decision| {
        matches!(decision, Decision::Shed(shed)
                if (shed.reason, shed.emptied_by) == (ShedReason::PolicyDeclined, WRITTEN_ROWS))
    };
    let engine = pair_of(least_requests_profile(), shows());
    assert!(lead(&decide(&engine, &decodes, [&written, &written])).is_some());
    assert_eq!(read(), (1, 0));
    let decision = decide(&engine, &decodes, [&written, &masked]);
    assert!(declined(&decision), "{decision:?}");
    assert_eq!(decision.trace().made_under(), Some(1));
    assert_eq!(read(), (1, 0), "no scope opens for a declined decision");
    assert_eq!(
        lead(&decide(&engine, &decodes, [&masked, &written])),
        Some(1)
    );
    assert_eq!(read(), (2, 0));
    decodes[0].health.stalled = true;
    let decision = decide(&engine, &decodes, [&written, &written]);
    let decode = decision
        .pick()
        .and_then(|pick| pick.targets.first().and_then(|target| target.pair));
    assert_eq!(
        decode.map(|pair| pair.decode_position),
        Some(1),
        "{decision:?}"
    );
    assert_eq!(read(), (3, 1));
    decodes[0].health.stalled = false;

    let turned = pair_of(shows(), least_requests_profile());
    let decision = decide(&turned, &decodes, [&masked, &written]);
    assert!(declined(&decision), "{decision:?}");
    let decision = decide(&turned, &decodes, [&written, &masked]);
    let decode = decision
        .pick()
        .and_then(|pick| pick.targets.first().and_then(|target| target.pair));
    assert_eq!(
        decode.map(|pair| pair.decode_position),
        Some(1),
        "{decision:?}"
    );
    assert!(!engine.reads_for("m", Phase::Prefill).1);
    assert!(engine.reads_for("m", Phase::Decode).1);
    let encoders = Engine::new(
        vec![least_requests_profile(), shows()],
        vec![Binding {
            plan: Plan::Epd { encode: 1 },
            ..pair_binding()
        }],
        1,
        Needs::default(),
    );
    assert!(!encoders.reads_for("m", Phase::Decode).1);
    assert!(encoders.reads_for("m", Phase::Encode).1);
}
