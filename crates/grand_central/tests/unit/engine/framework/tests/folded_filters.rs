use super::*;
fn engine_of(filters: Vec<Box<dyn Filter>>, picker: Box<dyn Picker>) -> Engine {
    Engine::new(
        vec![Profile {
            name: "p".into(),
            filters,
            scorers: Vec::new(),
            picker,
        }],
        vec![single_binding()],
        1,
        Needs::default(),
    )
}
const PICKERS: [fn() -> Box<dyn Picker>; 4] = [
    || Box::new(Passthrough),
    || Box::new(Random),
    || Box::new(RoundRobin::new()),
    || Box::new(PowerOfTwo),
];

fn tested_rows() -> (Vec<Candidate>, Vec<u32>) {
    let pool = (0..64u32)
        .map(|i| {
            let mut c = Candidate {
                has_capacity: true,
                has_room: true,
                ..candidate(i, i % 5)
            };
            match i % 8 {
                1 => c.health.healthy = false,
                2 => c.health.overloaded = true,
                3 => c.has_capacity = false,
                4 => c.has_room = false,
                _ => {}
            }
            c
        })
        .collect();
    (pool, (0..64).filter(|i| i % 8 == 7).collect())
}

#[test]
fn a_profile_of_the_engines_own_filters_draws_as_one_asked_a_call_a_filter() {
    use crate::stages::filters::tests::filters_of;
    let (pool, mask) = tested_rows();
    let (mut drew, mut masked) = (0u32, 0u32);
    for set in 0..32u8 {
        for (which, picker) in PICKERS.into_iter().enumerate() {
            let folded = engine_of(filters_of(set), picker());
            let hosted = filters_of(set)
                .into_iter()
                .map(|filter| Box::new(Hosted(filter)) as Box<dyn Filter>)
                .collect();
            let each = engine_of(hosted, picker());
            assert!(folded.row_tests[0].is_some(), "set {set:#07b}: folded");
            assert_eq!(
                each.row_tests[0].is_none(),
                set != 0,
                "set {set:#07b}: a host's"
            );
            for seed in 0..24u64 {
                let tried = [pool[(seed as usize * 8 + 5) % pool.len()].id];
                let excluded = [pool[(seed as usize * 8 + 6) % pool.len()].id];
                let facts = RequestFacts {
                    tried: if seed % 2 == 0 { &tried } else { &[] },
                    ..request(seed ^ u64::from(set) << 32)
                };
                let cx = Constraints {
                    excluded: if seed % 3 == 0 { &excluded } else { &[] },
                    stalled: if seed % 4 < 2 { mask.as_slice() } else { &[] },
                    overload_lifted: seed % 5 == 0,
                    ..Constraints::default()
                };
                let decide = |engine: &Engine| {
                    engine.decide(
                        &facts,
                        &PoolFacts::default(),
                        &pool,
                        &cx,
                        &mut Scratch::new(),
                    )
                };
                let (got, want) = (decide(&folded), decide(&each));
                let at = format!("set {set:#07b}, picker {which}, seed {seed}");
                assert_eq!(got, want, "{at}");
                if got.trace().drew_first() {
                    drew += 1;
                    masked += u32::from(set & 1 != 0 && !cx.stalled.is_empty());
                }
                if set & 1 != 0 {
                    assert!(
                        positions(&got).iter().all(|&row| !cx.masks(row)),
                        "{at}: a row the host's mask names"
                    );
                }
            }
        }
    }
    assert!(drew > 1_000 && masked > 200, "{drew} drew, {masked} masked");
}

#[test]
fn the_namings_test_is_the_draws_own() {
    use crate::stages::filters::tests::filters_of;
    let (pool, mask) = tested_rows();
    let (mut refused, mut softly) = (0u32, 0u32);
    for set in 0..32u8 {
        let folded = engine_of(filters_of(set), Box::new(Random));
        let hosted = filters_of(set)
            .into_iter()
            .map(|filter| Box::new(Hosted(filter)) as Box<dyn Filter>)
            .collect();
        let each = engine_of(hosted, Box::new(Random));
        let asked = filters_of(set);
        for seed in 0..24u64 {
            let tried = [pool[(seed as usize * 8 + 5) % pool.len()].id];
            let excluded = [pool[(seed as usize * 8 + 6) % pool.len()].id];
            let facts = RequestFacts {
                tried: if seed % 2 == 0 { &tried } else { &[] },
                ..request(seed)
            };
            let cx = Constraints {
                excluded: if seed % 3 == 0 { &excluded } else { &[] },
                stalled: if seed % 4 < 2 { mask.as_slice() } else { &[] },
                overload_lifted: seed % 5 == 0,
                ..Constraints::default()
            };
            for (built, engine) in [("folded", &folded), ("a host's", &each)] {
                let keeps = engine.keeps_for(false, facts.model, facts.phase, &facts, &cx);
                let keeps = keeps.expect("every filter answers row by row");
                for row in &pool {
                    let want = asked.iter().all(|filter| filter.keep(&facts, row, &cx));
                    let at = format!("set {set:#07b}, {built}, seed {seed}");
                    assert_eq!(keeps.keeps(row), want, "{at}, row {}", row.position);
                    refused += u32::from(!want);
                    let mut hard = asked.iter().filter(|filter| !filter.soft());
                    let hard = hard.all(|filter| filter.keep(&facts, row, &cx));
                    assert_eq!(keeps.keeps_hard(row), hard, "{at}, row {}", row.position);
                    softly += u32::from(hard && !want);
                }
            }
        }
    }
    assert!(
        refused > 10_000 && softly > 1_000,
        "{refused} rows refused, {softly} by soft filters alone"
    );
}

#[test]
fn the_namings_test_is_none_where_the_pass_alone_can_say() {
    use crate::stages::filters::tests::filters_of;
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
    struct Scoped(bool);
    impl Lifecycle for Scoped {}
    impl DecisionScope for Scoped {
        fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {}

        fn close(&self) {}
    }
    impl Filter for Scoped {
        fn name(&self) -> &'static str {
            "scoped"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }

        fn row_wise(&self) -> bool {
            true
        }

        fn scope(&self) -> Option<&dyn DecisionScope> {
            self.0.then_some(self as &dyn DecisionScope)
        }
    }
    #[derive(Debug)]
    struct Reads(Needs);
    impl Filter for Reads {
        fn name(&self) -> &'static str {
            "reads"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }

        fn row_wise(&self) -> bool {
            true
        }

        fn needs(&self) -> Needs {
            self.0
        }
    }
    let cx = Constraints::default();
    let plain = request(7);
    let keyed = RequestFacts {
        session_key: Identity::hashed(59),
        ..plain
    };
    let tests = |engine: &Engine, facts: &RequestFacts<'_>| {
        let keeps = engine.keeps_for(false, facts.model, facts.phase, facts, &cx);
        keeps.is_some()
    };
    let whole = engine_of(vec![Box::new(Whole)], Box::new(Random));
    assert!(!tests(&whole, &plain), "a filter shown the whole view");
    let scoped = engine_of(vec![Box::new(Scoped(true))], Box::new(Random));
    assert!(
        !tests(&scoped, &plain),
        "a row-wise filter that holds a scope"
    );
    let unscoped = engine_of(vec![Box::new(Scoped(false))], Box::new(Random));
    assert!(tests(&unscoped, &plain), "the same filter with no scope");
    let naming = Needs {
        affinity: true,
        ..Needs::default()
    };
    let reads = engine_of(vec![Box::new(Reads(naming))], Box::new(Random));
    assert!(!tests(&reads, &plain), "a filter that reads the naming");
    let counts = Needs {
        session_in_flight: true,
        ..Needs::default()
    };
    let reads = engine_of(vec![Box::new(Reads(counts))], Box::new(Random));
    assert!(!tests(&reads, &plain), "one that reads the key's counts");
    let reads = engine_of(vec![Box::new(Reads(Needs::default()))], Box::new(Random));
    assert!(tests(&reads, &plain), "the same filter with no such need");
    // The validator sets the key's mark only for the plain ring's shape, so it is set by hand here.
    let mut marked = engine_of(filters_of(0b11), Box::new(Random));
    assert!(tests(&marked, &keyed), "no mark: a key is tested");
    marked.places_by_key(0);
    assert!(!tests(&marked, &keyed), "a key under the mark");
    assert!(!tests(&marked, &plain), "no key under the mark");
}

fn pools_under_the_floor() -> Vec<Vec<Candidate>> {
    fn shaped(rows: u32, shape: impl Fn(u32) -> u32) -> Vec<Candidate> {
        (0..rows)
            .map(|i| {
                let mut c = Candidate {
                    has_capacity: true,
                    has_room: true,
                    ..candidate(i, i % 5)
                };
                match shape(i) {
                    1 => c.health.healthy = false,
                    2 => c.health.overloaded = true,
                    3 => c.has_capacity = false,
                    4 => c.has_room = false,
                    _ => {}
                }
                c
            })
            .collect()
    }
    let mut pools = Vec::new();
    for rows in [1, 2, 7, DRAW_FROM as u32 - 1] {
        for shape in 0..5 {
            pools.push(shaped(rows, |_| shape));
        }
        for shape in 1..5 {
            pools.push(shaped(rows, |i| if i == rows / 2 { 0 } else { shape }));
        }
        for mix in 0..4 {
            pools.push(shaped(rows, |i| (i * 7 + mix * 3) % 6 % 5));
        }
    }
    pools
}

#[test]
fn a_whole_pass_by_the_folded_test_decides_as_one_asked_a_stage_at_a_time() {
    use crate::stages::filters::tests::filters_of;
    let pools = pools_under_the_floor();
    let (mut stood, mut fell, mut shed, mut aside) = (0u32, 0u32, 0u32, 0u32);
    for set in 0..32u8 {
        for (which, picker) in PICKERS.into_iter().enumerate() {
            let folded = engine_of(filters_of(set), picker());
            let hosted = filters_of(set)
                .into_iter()
                .map(|filter| Box::new(Hosted(filter)) as Box<dyn Filter>)
                .collect();
            let each = engine_of(hosted, picker());
            let filters = filters_of(set);
            for (number, pool) in pools.iter().enumerate() {
                let middle = pool.len() / 2;
                let ids: Vec<WorkerId> = pool.iter().map(|c| c.id).collect();
                let places: Vec<u32> = (0..pool.len() as u32).collect();
                // A mask as long as the pool that names its first place
                // twice: over two rows or more it leaves the last row free.
                let doubled: Vec<u32> = places.iter().map(|at| at.saturating_sub(1)).collect();
                for seed in 0..10u64 {
                    let facts = RequestFacts {
                        tried: match seed % 3 {
                            0 => &[],
                            1 => &ids[middle..=middle],
                            _ => &ids,
                        },
                        ..request(seed ^ u64::from(set) << 32)
                    };
                    let held = (seed + number as u64) % 4 == 3;
                    let cx = Constraints {
                        excluded: if seed % 4 == 3 {
                            &ids[middle..=middle]
                        } else {
                            &[]
                        },
                        stalled: match seed % 5 {
                            2 => &doubled,
                            3 => &places[middle..=middle],
                            4 => &places,
                            _ => &[],
                        },
                        places: held.then_some(&places[..=middle]),
                        overload_lifted: seed % 7 == 0,
                        ..Constraints::default()
                    };
                    let decide = |engine: &Engine| {
                        engine.decide(
                            &facts,
                            &PoolFacts::default(),
                            pool,
                            &cx,
                            &mut Scratch::new(),
                        )
                    };
                    let (got, want) = (decide(&folded), decide(&each));
                    let at = format!("set {set:#07b}, picker {which}, pool {number}, seed {seed}");
                    assert_eq!(got, want, "{at}");
                    assert!(!got.trace().drew_first(), "{at}: a whole pass");
                    let stands = pool[..if held { middle + 1 } else { pool.len() }]
                        .iter()
                        .any(|c| filters.iter().all(|f| f.keep(&facts, c, &cx)));
                    let picked = matches!(got, Decision::Pick(_));
                    stood += u32::from(stands);
                    fell += u32::from(!stands);
                    shed += u32::from(!picked);
                    aside += u32::from(!stands && picked);
                }
            }
        }
    }
    assert!(
        stood > 10_000 && fell > 10_000 && shed > 5_000 && aside > 1_000,
        "{stood} stood, {fell} fell, {shed} shed, {aside} aside"
    );
}

#[test]
fn a_held_requests_fold_keeps_the_rows_its_stages_leave() {
    use crate::stages::filters::tests::filters_of;
    let pools = pools_under_the_floor();
    let (mut stood, mut fell, mut masked) = (0u32, 0u32, 0u32);
    for set in 0..32u8 {
        let profile = Profile {
            name: "p".into(),
            filters: filters_of(set),
            scorers: Vec::new(),
            picker: Box::new(Passthrough),
        };
        let fold = RowTests::of(&profile.filters).expect("the engine's own filters fold");
        for (number, pool) in pools.iter().enumerate() {
            let middle = pool.len() / 2;
            let ids: Vec<WorkerId> = pool.iter().map(|c| c.id).collect();
            let places: Vec<u32> = (0..pool.len() as u32).collect();
            // A mask as long as the pool that names its first place twice:
            // over two rows or more it leaves the last row free.
            let doubled: Vec<u32> = places.iter().map(|at| at.saturating_sub(1)).collect();
            let spread: Vec<u32> = (0..=pool.len() as u32)
                .filter(|at| at % 2 == 0 || *at == pool.len() as u32)
                .collect();
            let beyond: Vec<u32> = (0..pool.len() as u32 + 2).collect();
            for seed in 0..10u64 {
                let facts = RequestFacts {
                    tried: match seed % 3 {
                        0 => &[],
                        1 => &ids[middle..=middle],
                        _ => &ids,
                    },
                    ..request(seed ^ u64::from(set) << 32)
                };
                let cx = Constraints {
                    excluded: if seed % 4 == 3 {
                        &ids[middle..=middle]
                    } else {
                        &[]
                    },
                    stalled: match seed % 5 {
                        2 => &doubled,
                        3 => &places[middle..=middle],
                        4 => &places,
                        _ => &[],
                    },
                    overload_lifted: seed % 7 == 0,
                    ..Constraints::default()
                };
                let forms: [&[u32]; 5] = [&places[..=middle], &spread, &[], &places, &beyond];
                for (form, stated) in forms.into_iter().enumerate() {
                    let held = Constraints {
                        places: Some(stated),
                        ..cx
                    };
                    let at = format!("set {set:#07b}, pool {number}, seed {seed}, places {form}");
                    assert!(
                        leads(fold, &facts, pool, &held, &mut Buffers::default()).is_none(),
                        "{at}: the lead sends a request held to places to the stages"
                    );
                    let whole = Set::side(pool, None, None);
                    let plan = StagePlan::of(&profile);
                    let planned = Planned::new(&profile, &plan);
                    let mut staged = Buffers::default();
                    let emptied = filter(planned, &facts, &held, &mut staged, whole);
                    let below: Vec<u32> = stated
                        .iter()
                        .copied()
                        .filter(|place| (*place as usize) < pool.len())
                        .collect();
                    let mut kept_buf = Buffers::default();
                    let tests = fold.asked(&facts, &held);
                    let keeps = keep_held(tests, &facts, pool, &held, &mut kept_buf);
                    let kept = kept_buf.kept;
                    let folded = whole.folded(Some(fold));
                    let mut buf = Buffers::default();
                    assert_eq!(
                        open_held(&facts, &held, &mut buf, &folded),
                        keeps,
                        "{at}: the opening asks the fold of the rows at the places"
                    );
                    if keeps {
                        assert_eq!(emptied, None, "{at}: no stage empties it");
                        assert_eq!(kept, staged.kept, "{at}: the stages' rows");
                        assert_eq!(buf.kept, staged.kept, "{at}: the opening's rows");
                        assert!(
                            kept.iter().all(|row| stated.contains(row)),
                            "{at}: no row outside the places"
                        );
                        stood += 1;
                        masked += u32::from(!held.stalled.is_empty());
                    } else {
                        assert!(kept.is_empty(), "{at}: nothing left behind");
                        assert_eq!(buf.kept, below, "{at}: the stages' set");
                        fell += 1;
                    }
                    let mut plain = Buffers::default();
                    assert!(
                        !open_held(&facts, &held, &mut plain, &whole),
                        "{at}: no fold, no pass of it"
                    );
                    assert_eq!(plain.kept, below, "{at}: the places under the pool's end");
                    let mut both = Buffers::default();
                    assert_eq!(
                        filter(planned, &facts, &held, &mut both, folded),
                        emptied,
                        "{at}: the same stage"
                    );
                    assert_eq!(both.kept, staged.kept, "{at}: the same rows");
                    if stated.is_empty() {
                        assert_eq!(emptied, Some(NO_STAGE), "{at}: no row, no stage");
                        assert!(kept.is_empty(), "{at}: the fold kept none");
                    }
                }
            }
        }
    }
    assert!(
        stood > 5_000 && fell > 5_000 && masked > 500,
        "{stood} stood, {fell} fell, {masked} masked"
    );
}

#[test]
fn an_assignment_over_the_folded_test_places_as_one_asked_a_stage_at_a_time() {
    use crate::stages::filters::tests::filters_of;
    fn assigned(filters: Vec<Box<dyn Filter>>, rule: Option<SessionRule>) -> Engine {
        Engine::new(
            vec![Profile {
                name: "p".into(),
                filters,
                scorers: Vec::new(),
                picker: Box::new(Manual),
            }],
            vec![Binding {
                sessions: rule,
                ..single_binding()
            }],
            1,
            Needs::default(),
        )
    }
    let rules = [
        None,
        Some(Assignment::Random),
        Some(Assignment::MinLoad),
        Some(Assignment::MinGroup),
        Some(Assignment::Delegate),
    ]
    .map(|named| {
        named.map(|assignment| SessionRule {
            assignment,
            ..SESSIONS
        })
    });
    let pools = pools_under_the_floor();
    let (mut stood, mut fell, mut shed, mut aside) = (0u32, 0u32, 0u32, 0u32);
    for set in 0..32u8 {
        for (which, rule) in rules.iter().enumerate() {
            let folded = assigned(filters_of(set), *rule);
            let hosted = filters_of(set)
                .into_iter()
                .map(|filter| Box::new(Hosted(filter)) as Box<dyn Filter>)
                .collect();
            let each = assigned(hosted, *rule);
            assert!(folded.row_tests[0].is_some(), "set {set:#07b}: folded");
            assert_eq!(
                each.row_tests[0].is_none(),
                set != 0,
                "set {set:#07b}: a host's"
            );
            let filters = filters_of(set);
            for (number, pool) in pools.iter().enumerate() {
                let middle = pool.len() / 2;
                let ids: Vec<WorkerId> = pool.iter().map(|c| c.id).collect();
                let places: Vec<u32> = (0..pool.len() as u32).collect();
                // A mask as long as the pool that names its first place
                // twice: over two rows or more it leaves the last row free.
                let doubled: Vec<u32> = places.iter().map(|at| at.saturating_sub(1)).collect();
                for seed in 0..10u64 {
                    let facts = RequestFacts {
                        tried: match seed % 3 {
                            0 => &[],
                            1 => &ids[middle..=middle],
                            _ => &ids,
                        },
                        ..request(seed ^ u64::from(set) << 32)
                    };
                    let held = (seed + number as u64) % 4 == 3;
                    let cx = Constraints {
                        excluded: if seed % 4 == 3 {
                            &ids[middle..=middle]
                        } else {
                            &[]
                        },
                        stalled: match seed % 5 {
                            2 => &doubled,
                            3 => &places[middle..=middle],
                            4 => &places,
                            _ => &[],
                        },
                        places: held.then_some(&places[..=middle]),
                        overload_lifted: seed % 7 == 0,
                        ..Constraints::default()
                    };
                    let decide = |engine: &Engine| {
                        engine.decide(
                            &facts,
                            &PoolFacts::default(),
                            pool,
                            &cx,
                            &mut Scratch::new(),
                        )
                    };
                    let (got, want) = (decide(&folded), decide(&each));
                    let at = format!("set {set:#07b}, rule {which}, pool {number}, seed {seed}");
                    assert_eq!(got, want, "{at}");
                    let stands = pool[..if held { middle + 1 } else { pool.len() }]
                        .iter()
                        .any(|c| filters.iter().all(|f| f.keep(&facts, c, &cx)));
                    let picked = matches!(got, Decision::Pick(_));
                    stood += u32::from(stands);
                    fell += u32::from(!stands);
                    shed += u32::from(!picked);
                    aside += u32::from(!stands && picked);
                    if stands {
                        assert!(picked, "{at}: a row every filter keeps is placed on");
                    }
                }
            }
        }
    }
    assert!(
        stood > 10_000 && fell > 10_000 && shed > 5_000 && aside > 1_000,
        "{stood} stood, {fell} fell, {shed} shed, {aside} aside"
    );
}

#[test]
fn an_assignment_asks_the_test_of_the_profile_its_binding_names() {
    let profile = |name: &str, filters: Vec<Box<dyn Filter>>| Profile {
        name: name.into(),
        filters,
        scorers: Vec::new(),
        picker: Box::new(Manual),
    };
    let binding = |model: &str, profile: u16| Binding {
        model: model.into(),
        profile,
        ..single_binding()
    };
    let engine = Engine::new(
        vec![
            profile("lenient", vec![Box::new(Healthy)]),
            profile("strict", vec![Box::new(Healthy), Box::new(NotOverloaded)]),
        ],
        vec![binding("strict", 1), binding("lenient", 0)],
        1,
        Needs::default(),
    );
    assert!(engine.row_tests[0].is_some() && engine.row_tests[1].is_some());
    assert_ne!(engine.row_tests[0], engine.row_tests[1]);
    let pool: Vec<Candidate> = (0..64u32)
        .map(|i| {
            let mut row = candidate(i, 0);
            row.health.overloaded = i % 2 == 0;
            row
        })
        .collect();
    let mut overloaded = [0usize; 2];
    for (at, model) in ["lenient", "strict"].into_iter().enumerate() {
        for seed in 0..64u64 {
            let facts = RequestFacts {
                model,
                ..request(seed)
            };
            let decision = engine.decide(
                &facts,
                &PoolFacts::default(),
                &pool,
                &Constraints::default(),
                &mut Scratch::new(),
            );
            assert!(
                matches!(decision, Decision::Pick(_)),
                "{model}, seed {seed}"
            );
            overloaded[at] += positions(&decision)
                .iter()
                .filter(|&&row| row % 2 == 0)
                .count();
        }
    }
    assert!(
        overloaded[0] > 0 && overloaded[1] == 0,
        "overloaded rows placed on: {overloaded:?}"
    );
}

#[test]
fn has_room_with_a_rule_folds_into_nothing_and_still_draws_first() {
    let engine = |filter: &str| {
        let document: PolicySpec = serde_json::from_str(&format!(
                r#"{{"apiVersion":"smg.policy/v1","profiles":{{"p":{{"filter":["healthy",{filter}],"pick":"random"}}}}}}"#
            ))
            .expect("a document");
        document.validate().expect("validates")
    };
    let bare = engine(r#""has-room""#);
    assert!(bare.row_tests[0].is_some(), "the host's bit folds");
    let rule = engine(r#"{"has-room":{"used":{"candidate.in_flight":1},"capacity_per_worker":8}}"#);
    assert!(rule.row_tests[0].is_none(), "the rule is asked as a stage");
    assert!(draws_first(&bare.profiles[0]) && draws_first(&rule.profiles[0]));
}

#[test]
fn a_whole_pass_over_an_encode_items_set_is_asked_a_stage_at_a_time() {
    use crate::stages::filters::tests::filters_of;
    let engine = engine_of(filters_of(0b11111), Box::new(Passthrough));
    assert!(engine.row_tests[0].is_some(), "the profile folds");
    let pool: Vec<Candidate> = (0..2u32)
        .map(|i| Candidate {
            has_capacity: true,
            has_room: true,
            ec_compatible: i == 1,
            ..candidate(i, 0)
        })
        .collect();
    let facts = request(7);
    let (entry, index, profile) = engine
        .resolve(facts.model, Phase::Single)
        .expect("a binding");
    let item = Set {
        candidates: &pool,
        class: None,
        partnered: None,
        fold: None,
        encode: true,
        vetoed: entry.vetoed,
        fence: SetFence::Unloaded(None),
    };
    let whole = |set: Set<'_>| {
        let (shown, cx) = (PoolFacts::default(), Constraints::default());
        run_whole(
            &engine,
            index,
            &facts,
            &shown,
            set,
            &cx,
            &mut Buffers::default(),
        )
    };
    let (shown, cx) = (PoolFacts::default(), Constraints::default());
    let staged = run_single(
        Planned::new(profile, &engine.plans[usize::from(index)]),
        index,
        &facts,
        &shown,
        item,
        &cx,
        &mut Buffers::default(),
    );
    assert!(matches!(staged, Decision::Pick(_)), "the second row stands");
    assert_eq!(whole(item), staged, "the item's set");
    let plain = Set {
        encode: false,
        ..item
    };
    assert_ne!(whole(plain), staged, "the whole pool");

    let over: Vec<Candidate> = pool
        .iter()
        .map(|row| Candidate {
            health: Health {
                overloaded: true,
                ..row.health
            },
            ..*row
        })
        .collect();
    let hosted = filters_of(0b11111)
        .into_iter()
        .map(|filter| Box::new(Hosted(filter)) as Box<dyn Filter>)
        .collect();
    let each = engine_of(hosted, Box::new(Passthrough));
    let lifted = |engine: &Engine, encode: bool| {
        let (entry, index, _) = engine
            .resolve(facts.model, Phase::Single)
            .expect("a binding");
        let set = Set {
            candidates: &over,
            class: None,
            partnered: None,
            fold: None,
            encode,
            vetoed: entry.vetoed,
            fence: SetFence::Unloaded(None),
        };
        let (shown, cx) = (PoolFacts::default(), Constraints::default());
        run_whole(
            engine,
            index,
            &facts,
            &shown,
            set,
            &cx,
            &mut Buffers::default(),
        )
    };
    let item = lifted(&engine, true);
    assert!(
        matches!(&item, Decision::Pick(pick) if pick.trace.lifted == LiftedVeto::Overload),
        "the rule steers the item"
    );
    assert_eq!(item, lifted(&each, true), "the item's set, lifted");
    assert_eq!(
        lifted(&engine, false),
        lifted(&each, false),
        "the pool, lifted"
    );
    assert_ne!(item, lifted(&engine, false), "the item's rule decides");
}

#[test]
fn a_folded_engine_decides_as_a_staged_one_on_scratches_that_are_kept() {
    use crate::stages::filters::tests::filters_of;
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut next = |n: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % n
    };
    let (mut whole, mut drawn, mut emptied) = (0u32, 0u32, 0u32);
    let (mut steered, mut aside) = (0u32, 0u32);
    for set in 0..32u8 {
        for turn in 0..3usize {
            for (which, picker) in PICKERS.into_iter().enumerate() {
                let order = |mut filters: Vec<Box<dyn Filter>>| {
                    if !filters.is_empty() {
                        let by = turn % filters.len();
                        filters.rotate_left(by);
                        if turn == 2 {
                            filters.reverse();
                        }
                    }
                    filters
                };
                let folded = engine_of(order(filters_of(set)), picker());
                let hosted: Vec<Box<dyn Filter>> = order(filters_of(set))
                    .into_iter()
                    .map(|filter| Box::new(Hosted(filter)) as Box<dyn Filter>)
                    .collect();
                let each = engine_of(hosted, picker());
                let filters = order(filters_of(set));
                let (mut ours, mut theirs) = (Scratch::new(), Scratch::new());
                for step in 0..160u32 {
                    let rows = 1 + u32::try_from(next(24)).expect("a small pool");
                    let pool: Vec<Candidate> = (0..rows)
                        .map(|i| {
                            let held = u32::try_from(next(5)).expect("a small count");
                            let mut c = Candidate {
                                has_capacity: next(4) != 0,
                                has_room: next(3) != 0,
                                ..candidate(i, held)
                            };
                            c.health.healthy = next(6) != 0;
                            c.health.overloaded = next(3) == 0;
                            c.health.stalled = next(9) == 0;
                            c.health.draining = next(11) == 0;
                            c.health.breaker_open = next(13) == 0;
                            c
                        })
                        .collect();
                    let (mut tried, mut excluded) = (Vec::new(), Vec::new());
                    let mut stalled = Vec::new();
                    let (t, e, m) = (next(3), next(4), next(4));
                    for c in &pool {
                        if t == 0 && next(3) == 0 {
                            tried.push(c.id);
                        }
                        if e == 0 && next(4) == 0 {
                            excluded.push(c.id);
                        }
                        if m == 0 && next(3) == 0 {
                            stalled.push(c.position);
                        }
                    }
                    let facts = RequestFacts {
                        tried: &tried,
                        ..request(next(1 << 20))
                    };
                    let cx = Constraints {
                        excluded: &excluded,
                        stalled: &stalled,
                        overload_lifted: next(6) == 0,
                        ..Constraints::default()
                    };
                    let shown = PoolFacts::default();
                    let got = folded.decide(&facts, &shown, &pool, &cx, &mut ours);
                    let want = each.decide(&facts, &shown, &pool, &cx, &mut theirs);
                    let at = format!("set {set:#07b}, turn {turn}, picker {which}, step {step}");
                    assert_eq!(got, want, "{at}");
                    if step % 7 == 6 {
                        std::mem::swap(&mut ours, &mut theirs);
                    }
                    let keeps = |f: &dyn Filter, i: u32| f.keep(&facts, &pool[i as usize], &cx);
                    let mut stand: Vec<u32> = (0..rows).collect();
                    for f in filters.iter().filter(|f| !f.soft()) {
                        stand.retain(|&i| keeps(f.as_ref(), i));
                    }
                    if stand.is_empty() {
                        emptied += 1;
                        steered += u32::from(got.trace().lifted == LiftedVeto::Overload);
                        continue;
                    }
                    let mut stepped = false;
                    for f in filters.iter().filter(|f| f.soft()) {
                        let left: Vec<u32> = stand
                            .iter()
                            .copied()
                            .filter(|&i| keeps(f.as_ref(), i))
                            .collect();
                        if left.is_empty() {
                            stepped = true;
                        } else {
                            stand = left;
                        }
                    }
                    aside += u32::from(stepped);
                    let Decision::Pick(pick) = &got else {
                        panic!("{at}: no pick over rows that stand: {got:?}")
                    };
                    let named: Vec<u32> = pick.targets.iter().map(|t| t.position).collect();
                    assert!(
                        named.iter().all(|row| stand.contains(row)),
                        "{at}: {named:?} of {stand:?}"
                    );
                    if got.trace().drew_first() {
                        drawn += 1;
                    } else {
                        whole += 1;
                        let counted = got.trace().survivors.get().map(|n| n as usize);
                        assert_eq!(counted, Some(stand.len()), "{at}: the survivors counted");
                    }
                }
            }
        }
    }
    assert!(
        whole > 10_000 && drawn > 10_000 && emptied > 500 && steered > 500 && aside > 500,
        "{whole} whole, {drawn} drawn, {emptied} emptied, {steered} steered, {aside} aside"
    );
}

#[test]
fn a_sides_fold_keeps_the_rows_its_stages_leave() {
    use crate::stages::filters::tests::filters_of;
    let pools: Vec<Vec<Candidate>> = pools_under_the_floor()
        .iter()
        .map(|pool| {
            let classed = |row: &Candidate| Candidate {
                pair_class: [1, 2, 1, 0][row.position as usize % 4],
                ..*row
            };
            pool.iter().map(classed).collect()
        })
        .collect();
    let lists: [&[u32]; 5] = [&[1], &[2], &[1, 2], &[0], &[3]];
    let (mut stood, mut fell, mut masked) = (0u32, 0u32, 0u32);
    let (mut held_stood, mut held_fell, mut unpaired) = (0u32, 0u32, 0u32);
    for set in 0..32u8 {
        let profile = Profile {
            name: "p".into(),
            filters: filters_of(set),
            scorers: Vec::new(),
            picker: Box::new(Passthrough),
        };
        let fold = RowTests::of(&profile.filters);
        assert!(fold.is_some(), "the engine's own filters fold");
        for (number, pool) in pools.iter().enumerate() {
            let middle = pool.len() / 2;
            let ids: Vec<WorkerId> = pool.iter().map(|c| c.id).collect();
            let places: Vec<u32> = (0..pool.len() as u32).collect();
            // A mask as long as the list that names its first place
            // twice: over two rows or more it leaves the last row free.
            let doubled: Vec<u32> = places.iter().map(|at| at.saturating_sub(1)).collect();
            let spread: Vec<u32> = (0..=pool.len() as u32)
                .filter(|at| at % 2 == 0 || *at == pool.len() as u32)
                .collect();
            let beyond: Vec<u32> = (0..pool.len() as u32 + 2).collect();
            for (which, list) in lists.into_iter().enumerate() {
                for seed in 0..10u64 {
                    let facts = RequestFacts {
                        tried: match seed % 3 {
                            0 => &[],
                            1 => &ids[middle..=middle],
                            _ => &ids,
                        },
                        ..request(seed ^ u64::from(set) << 32)
                    };
                    let cx = Constraints {
                        excluded: if seed % 4 == 3 {
                            &ids[middle..=middle]
                        } else {
                            &[]
                        },
                        stalled: match seed % 5 {
                            2 => &doubled,
                            3 => &places[middle..=middle],
                            4 => &places,
                            _ => &[],
                        },
                        overload_lifted: seed % 7 == 0,
                        ..Constraints::default()
                    };
                    let side = if (seed + number as u64).is_multiple_of(2) {
                        Set::side(pool, Some(list), None)
                    } else {
                        Set::side(pool, None, Some(list))
                    };
                    let at = format!("set {set:#07b}, pool {number}, list {which}, seed {seed}");
                    let item = Set {
                        encode: true,
                        ..side.folded(fold)
                    };
                    let stages = |asked| matches!(asked, SideFold::Stages);
                    assert!(stages(side_fold(&facts, side, &cx)), "{at}: no fold");
                    assert!(stages(side_fold(&facts, item, &cx)), "{at}: an item's");
                    let forms: [&[u32]; 5] = [&places[..=middle], &spread, &[], &places, &beyond];
                    for (form, stated) in forms.into_iter().enumerate() {
                        let held = Constraints {
                            places: Some(stated),
                            ..cx
                        };
                        let named = Constraints {
                            target_worker: Some(0),
                            ..held
                        };
                        assert!(
                            stages(side_fold(&facts, side.folded(fold), &named)),
                            "{at}: a decode named beside its places"
                        );
                        let mut buf = Buffers::default();
                        let plan = StagePlan::of(&profile);
                        let emptied =
                            filter(Planned::new(&profile, &plan), &facts, &held, &mut buf, side);
                        let SideFold::Held(tests, classes) =
                            side_fold(&facts, side.folded(fold), &held)
                        else {
                            panic!("{at}: a side held to places is asked its fold over them");
                        };
                        let mut kept_buf = Buffers::default();
                        let kept_ok =
                            keep_side_held(tests, &facts, pool, classes, &held, &mut kept_buf);
                        let kept = kept_buf.kept;
                        if kept_ok {
                            assert_eq!(emptied, None, "{at}, places {form}: no stage empties it");
                            assert_eq!(kept, buf.kept, "{at}, places {form}: the stages' rows");
                            assert!(
                                kept.iter().all(|row| stated.contains(row)),
                                "{at}, places {form}: no row outside the places"
                            );
                            held_stood += 1;
                        } else {
                            assert!(kept.is_empty(), "{at}, places {form}: nothing left behind");
                            held_fell += 1;
                        }
                        let rows_at = || stated.iter().filter_map(|&at| pool.get(at as usize));
                        if !rows_at().any(|c| classed(list, c.pair_class)) {
                            let stage = match (side.class, rows_at().next()) {
                                (Some(_), _) => PARTNERS,
                                (None, Some(_)) => PARTNERED,
                                (None, None) => NO_STAGE,
                            };
                            assert_eq!(emptied, Some(stage), "{at}, places {form}: its stage");
                            assert!(kept.is_empty(), "{at}, places {form}: the fold kept none");
                            unpaired += 1;
                        }
                    }
                    let mut buf = Buffers::default();
                    let plan = StagePlan::of(&profile);
                    let emptied =
                        filter(Planned::new(&profile, &plan), &facts, &cx, &mut buf, side);
                    let SideFold::Whole(tests, classes) = side_fold(&facts, side.folded(fold), &cx)
                    else {
                        panic!("{at}: a side under no places is asked its fold over its list");
                    };
                    assert_eq!(classes, list, "{at}: the side's classes");
                    let mut kept_buf = Buffers::default();
                    let stands = keep_side_folded(tests, &facts, pool, classes, &cx, &mut kept_buf);
                    let kept = kept_buf.kept;
                    if stands {
                        assert_eq!(emptied, None, "{at}: no stage empties the side");
                        assert_eq!(kept, buf.kept, "{at}: the rows the stages leave");
                        stood += 1;
                    } else {
                        assert!(kept.is_empty(), "{at}: nothing kept is left behind");
                        fell += 1;
                    }
                    if tests.masked(&cx) {
                        masked += 1;
                        assert!(
                            cx.stalled.len() < pool.len() || !stands,
                            "{at}: a mask as long as the list"
                        );
                        continue;
                    }
                    let led = pool
                        .iter()
                        .filter(|c| classed(list, c.pair_class))
                        .take(FOLD_LEAD)
                        .any(|c| profile.filters.iter().all(|f| f.keep(&facts, c, &cx)));
                    assert_eq!(stands, led, "{at}: the first rows of its classes");
                }
            }
        }
    }
    assert!(
        stood > 15_000 && fell > 45_000 && masked > 18_000,
        "{stood} stood, {fell} fell, {masked} under a standing veto"
    );
    assert!(
        held_stood > 30_000 && held_fell > 200_000 && unpaired > 50_000,
        "{held_stood} held sides stood, {held_fell} fell, {unpaired} held no row of their classes"
    );
    let every = RowTests::of(&filters_of(31));
    let narrowed: [&[u32]; 2] = [&[1], &[1, 3]];
    for list in narrowed {
        for ahead in 0..FOLD_LEAD + 2 {
            let rows: Vec<Candidate> = (0..16u32)
                .map(|i| {
                    let mut c = Candidate {
                        has_capacity: true,
                        has_room: true,
                        pair_class: 1 + i % 2,
                        ..candidate(i, 0)
                    };
                    c.health.healthy = c.pair_class == 2 || (i / 2) as usize >= ahead;
                    c
                })
                .collect();
            let (facts, cx) = (request(7), Constraints::default());
            let side = Set::side(&rows, Some(list), None).folded(every);
            let SideFold::Whole(tests, classes) = side_fold(&facts, side, &cx) else {
                panic!("a side under no places is asked its fold over its list");
            };
            let mut kept_buf = Buffers::default();
            assert_eq!(
                keep_side_folded(tests, &facts, &rows, classes, &cx, &mut kept_buf),
                ahead < FOLD_LEAD,
                "list {list:?}: {ahead} rows of the class refused ahead of the first one kept"
            );
            assert_eq!(
                kept_buf.kept.len(),
                if ahead < FOLD_LEAD { 8 - ahead } else { 0 }
            );
            let behind: Vec<u32> = (2 * ahead as u32..16).collect();
            let every_place: Vec<u32> = (0..16).collect();
            for (stated, stands, rows_kept) in [
                (&behind, true, 8 - ahead.min(8)),
                (
                    &every_place,
                    ahead < FOLD_LEAD,
                    if ahead < FOLD_LEAD { 8 - ahead } else { 0 },
                ),
            ] {
                let held = Constraints {
                    places: Some(stated),
                    ..Constraints::default()
                };
                let SideFold::Held(tests, classes) = side_fold(&facts, side, &held) else {
                    panic!("a held side is asked its fold over the rows at its places");
                };
                let mut kept_buf = Buffers::default();
                assert_eq!(
                    keep_side_held(tests, &facts, &rows, classes, &held, &mut kept_buf),
                    stands,
                    "list {list:?}: {ahead} rows of the class refused, held to {} places",
                    stated.len()
                );
                assert_eq!(
                    kept_buf.kept.len(),
                    rows_kept,
                    "list {list:?}, {ahead} refused"
                );
            }
        }
    }
}

#[test]
fn a_held_fold_keeps_every_row_in_the_room_of_its_places() {
    use crate::stages::filters::tests::filters_of;
    let every = RowTests::of(&filters_of(31)).expect("the engine's own filters fold");
    let rows: Vec<Candidate> = (0..16u32)
        .map(|i| {
            let mut c = Candidate {
                has_capacity: true,
                has_room: true,
                pair_class: 1,
                ..candidate(i, 0)
            };
            c.health.healthy = true;
            c
        })
        .collect();
    let facts = request(7);
    let all: Vec<u32> = (0..16).collect();
    let beyond: Vec<u32> = (0..18).collect();
    for stated in [&all, &beyond] {
        let held = Constraints {
            places: Some(stated),
            ..Constraints::default()
        };
        let at = format!("held to {} places", stated.len());
        let exact = stated.len() == rows.len();
        let mut kept_buf = Buffers::default();
        kept_buf.kept.reserve(rows.len());
        let room = kept_buf.kept.capacity();
        let tests = every.asked(&facts, &held);
        assert!(
            keep_held(tests, &facts, &rows, &held, &mut kept_buf),
            "{at}"
        );
        assert_eq!(kept_buf.kept, all, "{at}: a single request's rows");
        assert!(
            !exact || kept_buf.kept.capacity() == room,
            "{at}: no row grew the list"
        );
        let class: &[u32] = &[1];
        let side = Set::side(&rows, Some(class), None).folded(Some(every));
        let SideFold::Held(tests, classes) = side_fold(&facts, side, &held) else {
            panic!("{at}: a held side is asked its fold over the rows at its places");
        };
        let mut kept_buf = Buffers::default();
        kept_buf.kept.reserve(rows.len());
        let room = kept_buf.kept.capacity();
        assert!(
            keep_side_held(tests, &facts, &rows, classes, &held, &mut kept_buf),
            "{at}"
        );
        assert_eq!(kept_buf.kept, all, "{at}: a side's rows");
        assert!(
            !exact || kept_buf.kept.capacity() == room,
            "{at}: no row grew the list"
        );
    }
}

#[test]
fn a_folded_pair_decides_as_a_staged_one_on_scratches_that_are_kept() {
    use crate::stages::filters::tests::filters_of;
    fn rows(next: &mut impl FnMut(u64) -> u64, first_id: u64) -> Vec<Candidate> {
        let count = 1 + u32::try_from(next(10)).expect("a small list");
        (0..count)
            .map(|i| {
                let held = u32::try_from(next(5)).expect("a small count");
                let class = usize::try_from(next(5)).expect("a small index");
                let mut c = Candidate {
                    id: WorkerId(first_id + u64::from(i)),
                    has_capacity: next(4) != 0,
                    has_room: next(3) != 0,
                    pair_class: [1, 1, 1, 2, 0][class],
                    ..candidate(i, held)
                };
                c.health.healthy = next(6) != 0;
                c.health.overloaded = next(3) == 0;
                c.health.stalled = next(9) == 0;
                c.health.draining = next(11) == 0;
                c.health.breaker_open = next(13) == 0;
                c
            })
            .collect()
    }
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = |n: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % n
    };
    let (ends, listed) = table_of(&[&[1, 2], &[2]]);
    let manual: fn() -> Box<dyn Picker> = || Box::new(Manual);
    let (mut picked, mut shed, mut steered, mut later) = (0u32, 0u32, 0u32, 0u32);
    let mut placed = 0u32;
    for set in 0..32u8 {
        // The decode side's filters are the set's own turned by one bit, so the two sides fold
        // apart except for the empty and full sets.
        let other = (set << 1 | set >> 4) & 31;
        for (which, picker) in PICKERS.into_iter().chain([manual]).enumerate() {
            let pair = |hosted: bool| {
                let side = |name: &str, set: u8| Profile {
                    name: name.into(),
                    filters: filters_of(set)
                        .into_iter()
                        .map(|filter| {
                            if hosted {
                                Box::new(Hosted(filter)) as Box<dyn Filter>
                            } else {
                                filter
                            }
                        })
                        .collect(),
                    scorers: Vec::new(),
                    picker: picker(),
                };
                let mut engine = Engine::new(
                    vec![side("prefill", set), side("decode", other)],
                    vec![Binding {
                        decode_profile: Some(1),
                        ..pair_binding()
                    }],
                    1,
                    Needs::default(),
                );
                if set % 2 == 1 {
                    engine.shed_when_all_vetoed(0);
                }
                engine
            };
            let (folded, each) = (pair(false), pair(true));
            assert!(
                folded.row_tests.iter().all(Option::is_some),
                "the engine's own filters fold on both sides"
            );
            let (mut ours, mut theirs) = (Scratch::new(), Scratch::new());
            for step in 0..120u32 {
                let (prefills, decodes) = (rows(&mut next, 100), rows(&mut next, 500));
                let (mut tried, mut excluded) = (Vec::new(), [Vec::new(), Vec::new()]);
                let mut stalled = [Vec::new(), Vec::new()];
                let (t, e, m) = (next(3), next(4), next(4));
                for (side, list) in [&prefills, &decodes].into_iter().enumerate() {
                    for c in list {
                        if t == 0 && next(3) == 0 {
                            tried.push(c.id);
                        }
                        if e == 0 && next(4) == 0 {
                            excluded[side].push(c.id);
                        }
                        if m == 0 && next(3) == 0 {
                            stalled[side].push(c.position);
                        }
                    }
                }
                let front = |list: &[Candidate]| -> Vec<u32> {
                    (0..=u32::try_from(list.len() / 2).expect("a small list")).collect()
                };
                let fronts = [front(&prefills), front(&decodes)];
                let facts = RequestFacts {
                    tried: &tried,
                    ..request(next(1 << 20))
                };
                let lifts = [next(6) == 0, next(6) == 0];
                let holds = [next(6) == 0, next(6) == 0];
                let cx = |side: usize| Constraints {
                    excluded: &excluded[side],
                    stalled: &stalled[side],
                    overload_lifted: lifts[side],
                    places: holds[side].then_some(&fronts[side][..]),
                    ..Constraints::default()
                };
                let (prefill_cx, decode_cx) = (cx(0), cx(1));
                let pools = PairPools {
                    prefills: &prefills,
                    decodes: &decodes,
                    table: if next(3) == 0 {
                        PairTable::new(&ends, &listed)
                    } else {
                        PairTable::default()
                    },
                    ..PairPools::default()
                };
                let shown = PoolFacts::default();
                let at = format!("set {set:#07b}, picker {which}, step {step}");
                let got =
                    folded.decide_pair(&facts, &shown, pools, &prefill_cx, &decode_cx, &mut ours);
                let want =
                    each.decide_pair(&facts, &shown, pools, &prefill_cx, &decode_cx, &mut theirs);
                assert_eq!(got, want, "{at}");
                assert_eq!(
                    ours.shed_over(),
                    theirs.shed_over(),
                    "{at}: the list shed over"
                );
                if step % 7 == 6 {
                    std::mem::swap(&mut ours, &mut theirs);
                }
                let Decision::Pick(pick) = &got else {
                    shed += 1;
                    continue;
                };
                picked += 1;
                placed += u32::from(which == PICKERS.len());
                steered += u32::from(pick.trace.lifted == LiftedVeto::Overload);
                let Some(lead) = pick.targets.first() else {
                    continue;
                };
                let named = lead
                    .pair
                    .filter(|_| step % 2 == 0)
                    .and_then(|pair| decodes.get(pair.decode_position as usize))
                    .map(|decode| (decode.id, decode.dp_rank));
                let again = |engine: &Engine, scratch: &mut Scratch| {
                    engine.decide_decode(
                        &facts,
                        &shown,
                        pools,
                        (lead.id, lead.position),
                        named,
                        &decode_cx,
                        scratch,
                    )
                };
                assert_eq!(
                    again(&folded, &mut ours),
                    again(&each, &mut theirs),
                    "{at}: the decode decided again"
                );
                later += 1;
            }
        }
    }
    assert!(
        picked > 10_000 && placed > 2_000 && shed > 3_500 && steered > 150 && later > 10_000,
        "{picked} picked, {placed} placed, {shed} shed, {steered} steered, {later} decided again"
    );
}

#[test]
fn a_draw_asks_the_folded_test_of_its_own_profile() {
    let profile = |name: &str, filters: Vec<Box<dyn Filter>>| Profile {
        name: name.into(),
        filters,
        scorers: Vec::new(),
        picker: Box::new(Random),
    };
    let binding = |model: &str, profile: u16| Binding {
        model: model.into(),
        profile,
        ..single_binding()
    };
    let engine = Engine::new(
        vec![
            profile("lenient", vec![Box::new(Healthy)]),
            profile("strict", vec![Box::new(Healthy), Box::new(NotOverloaded)]),
        ],
        vec![binding("lenient", 0), binding("strict", 1)],
        1,
        Needs::default(),
    );
    assert!(engine.row_tests[0].is_some() && engine.row_tests[1].is_some());
    assert_ne!(engine.row_tests[0], engine.row_tests[1]);
    let pool: Vec<Candidate> = (0..64u32)
        .map(|i| {
            let mut c = candidate(i, 0);
            c.health.overloaded = i % 2 == 0;
            c
        })
        .collect();
    let (mut drew, mut over) = ([0u32; 2], [0usize; 2]);
    for (at, model) in ["lenient", "strict"].into_iter().enumerate() {
        for seed in 0..64u64 {
            let facts = RequestFacts {
                model,
                ..request(seed)
            };
            let decision = engine.decide(
                &facts,
                &PoolFacts::default(),
                &pool,
                &Constraints::default(),
                &mut Scratch::new(),
            );
            drew[at] += u32::from(decision.trace().drew_first());
            let handed = positions(&decision);
            over[at] += handed.iter().filter(|&&row| row % 2 == 0).count();
        }
    }
    assert!(drew[0] == 64 && drew[1] > 48, "{drew:?} drew");
    assert!(over[0] > 0, "the lenient profile handed none");
    assert_eq!(
        over[1], 0,
        "the strict profile handed a row over its ceiling"
    );
}

#[test]
fn a_draw_asks_the_test_of_the_profile_its_binding_names() {
    let profile = |name: &str, filters: Vec<Box<dyn Filter>>| Profile {
        name: name.into(),
        filters,
        scorers: Vec::new(),
        picker: Box::new(Random),
    };
    let binding = |model: &str, profile: u16| Binding {
        model: model.into(),
        profile,
        ..single_binding()
    };
    let engine = Engine::new(
        vec![
            profile("lenient", vec![Box::new(Healthy)]),
            profile("strict", vec![Box::new(Healthy), Box::new(NotOverloaded)]),
        ],
        vec![binding("strict", 1), binding("lenient", 0)],
        1,
        Needs::default(),
    );
    let pool: Vec<Candidate> = (0..64u32)
        .map(|i| {
            let mut row = candidate(i, 0);
            row.health.overloaded = i % 2 == 0;
            row
        })
        .collect();
    let (mut drew, mut overloaded) = ([0u32; 2], [0usize; 2]);
    for (at, model) in ["lenient", "strict"].into_iter().enumerate() {
        for seed in 0..64u64 {
            let facts = RequestFacts {
                model,
                ..request(seed)
            };
            let decision = drawn(&engine, &facts, &pool);
            drew[at] += u32::from(decision.trace().drew_first());
            overloaded[at] += positions(&decision)
                .iter()
                .filter(|&&row| row % 2 == 0)
                .count();
        }
    }
    assert!(drew[0] == 64 && drew[1] > 48, "{drew:?} decisions drew");
    assert!(
        overloaded[0] > 0 && overloaded[1] == 0,
        "overloaded rows handed out: {overloaded:?}"
    );
}
