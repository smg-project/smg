use super::*;
use crate::tracking::{
    lease::EventKind::{self, Completed, Dispatched, Issued, Released},
    TransportClass,
};

#[test]
fn a_profile_whose_ring_scorers_name_two_head_rules_states_none() {
    use crate::policies::{cache_aware::Gates, consistent_hashing::ConsistentHash};

    let depth_of = |depths: [u32; 2]| {
        let scorers = depths.map(|depth| {
            let ring = ConsistentHash::new(None);
            WeightedScorer {
                scorer: Box::new(ring.keyed_by_prefix(depth, Gates::default(), &[])),
                weight: 1.0,
            }
        });
        let profile = Profile {
            name: "ring".into(),
            scorers: scorers.into(),
            ..least_requests_profile()
        };
        let engine = Engine::new(vec![profile], vec![single_binding()], 1, Needs::default());
        let rule = engine.states_head_places("m", Phase::Single);
        rule.map(|rule| rule.depth)
    };
    assert_eq!(depth_of([256, 256]), Some(256));
    assert_eq!(depth_of([256, 128]), None);
}

#[cfg(feature = "in-process")]
#[test]
fn the_engine_says_whether_a_single_binding_names_a_shadow_on_a_ring() {
    use crate::policies::consistent_hashing::ConsistentHash;

    let ring = || Profile {
        name: "ring".into(),
        scorers: vec![WeightedScorer {
            scorer: Box::new(ConsistentHash::new(None)),
            weight: 1.0,
        }],
        ..least_requests_profile()
    };
    let engine_of = |bindings: Vec<Binding>| {
        let profiles = vec![
            least_requests_profile(),
            least_requests_profile(),
            ring(),
            ring(),
        ];
        Engine::new(profiles, bindings, 1, Needs::default())
    };
    let shadowed = |profile: u16, shadow: u16| Binding {
        profile,
        shadow: Some(shadow),
        ..single_binding()
    };
    let pool = [candidate(0, 0), candidate(1, 0)];
    let facts = RequestFacts {
        model: "m",
        ..RequestFacts::default()
    };

    let none = engine_of(vec![single_binding()]);
    assert!(!none.names_a_shadow_on_a_ring());
    assert_eq!(none.shadow_ring_profile(0, &facts, &pool), None);
    let plain = engine_of(vec![shadowed(0, 1)]);
    assert!(!plain.names_a_shadow_on_a_ring());
    assert_eq!(plain.shadow_ring_profile(0, &facts, &pool), None);

    let own = engine_of(vec![shadowed(0, 2)]);
    assert!(own.names_a_shadow_on_a_ring());
    assert_eq!(own.shadow_ring_profile(0, &facts, &pool), Some(2));
    assert_eq!(own.shadow_ring_profile(0, &facts, &[]), None);

    let beside = engine_of(vec![shadowed(2, 3)]);
    assert!(beside.names_a_shadow_on_a_ring());
    assert_eq!(beside.shadow_ring_profile(0, &facts, &pool), None);

    let other = Binding {
        model: "other".into(),
        ..shadowed(0, 2)
    };
    let mixed = engine_of(vec![other, shadowed(0, 1)]);
    assert!(mixed.names_a_shadow_on_a_ring());
    assert_eq!(mixed.shadow_ring_profile(0, &facts, &pool), Some(2));
    assert_eq!(mixed.shadow_ring_profile(1, &facts, &pool), None);
}

#[test]
fn the_pick_orders_targets_best_first_and_names_the_survivors() {
    let engine = engine();
    let pool = [candidate(0, 5), candidate(1, 1), candidate(2, 3)];
    let facts = RequestFacts {
        model: "m",
        ..RequestFacts::default()
    };
    let mut scratch = Scratch::new();
    let decision = engine.decide(
        &facts,
        &PoolFacts::default(),
        &pool,
        &Constraints::default(),
        &mut scratch,
    );
    let pick = decision.pick().expect("a pick");
    let order: Vec<u32> = pick.targets.iter().map(|t| t.position).collect();
    assert_eq!(order, vec![1, 2, 0]);
    assert_eq!(pick.trace.survivors.get(), Some(3));
    assert_eq!(pick.trace.top[0].0, WorkerId(101));
    assert_eq!(pick.trace.top_len, 3);
}

#[test]
fn the_trace_lists_equal_scores_in_the_pools_order_and_keeps_the_three_best() {
    let engine = engine();
    let pool = [
        candidate(0, 3),
        candidate(1, 0),
        candidate(2, 0),
        candidate(3, 0),
        candidate(4, 0),
    ];
    let facts = RequestFacts {
        model: "m",
        ..RequestFacts::default()
    };
    let mut scratch = Scratch::new();
    let decision = engine.decide(
        &facts,
        &PoolFacts::default(),
        &pool,
        &Constraints::default(),
        &mut scratch,
    );
    let trace = decision.trace();
    assert_eq!(trace.top_len, 3);
    let named: Vec<WorkerId> = trace.top.iter().map(|(id, _)| *id).collect();
    assert_eq!(named, vec![WorkerId(101), WorkerId(102), WorkerId(103)]);
    assert!(trace.top.iter().all(|(_, score)| *score == 1.0));
}

#[test]
fn a_soft_filter_steps_aside_when_it_would_empty_the_pool() {
    let engine = engine();
    let pool = [candidate(0, 1)];
    let tried = [WorkerId(100)];
    let facts = RequestFacts {
        model: "m",
        tried: &tried,
        ..RequestFacts::default()
    };
    let mut scratch = Scratch::new();
    let decision = engine.decide(
        &facts,
        &PoolFacts::default(),
        &pool,
        &Constraints::default(),
        &mut scratch,
    );
    assert_eq!(
        decision
            .pick()
            .and_then(|p| p.targets.first().map(|t| t.position)),
        Some(0)
    );
}

#[test]
fn a_hard_filter_that_empties_the_pool_sheds_with_its_name() {
    let engine = engine();
    let mut pool = [candidate(0, 1)];
    pool[0].health.healthy = false;
    let facts = RequestFacts {
        model: "m",
        ..RequestFacts::default()
    };
    let mut scratch = Scratch::new();
    match engine.decide(
        &facts,
        &PoolFacts::default(),
        &pool,
        &Constraints::default(),
        &mut scratch,
    ) {
        Decision::Shed(shed) => {
            assert_eq!(shed.reason, ShedReason::NoEndpoints);
            assert_eq!(shed.emptied_by, "healthy");
            assert_eq!(shed.trace.made_under(), Some(0));
        }
        other => panic!("an unhealthy pool answered {other:?}"),
    }
}

#[test]
fn a_profiles_needs_fold_its_filters_and_its_picker() {
    #[derive(Debug)]
    struct Reader;

    impl Lifecycle for Reader {}

    impl Filter for Reader {
        fn name(&self) -> &'static str {
            "reader"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }

        fn needs(&self) -> Needs {
            Needs {
                affinity: true,
                ..Needs::default()
            }
        }
    }

    impl Picker for Reader {
        fn name(&self) -> &'static str {
            "reader"
        }

        fn pick(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            scores: &[f32],
            band: TieBand,
            out: &mut Targets,
        ) {
            Best.pick(facts, candidates, kept, scores, band, out);
        }

        fn needs(&self) -> Needs {
            Needs {
                affinity: true,
                ..Needs::default()
            }
        }
    }

    let as_filter = Profile {
        filters: vec![Box::new(Reader)],
        ..least_requests_profile()
    };
    let as_picker = Profile {
        picker: Box::new(Reader),
        ..least_requests_profile()
    };
    assert!(!least_requests_profile().needs().affinity);
    assert!(as_filter.needs().affinity, "a filter's needs");
    assert!(as_picker.needs().affinity, "the picker's needs");
    for (profile, bound_as) in [(as_filter, "a filter"), (as_picker, "the picker")] {
        let engine = Engine::new(vec![profile], vec![single_binding()], 1, Needs::default());
        assert!(engine.needs().affinity, "the summary, bound as {bound_as}");
        assert!(
            engine.needs_for("m", Phase::Single).affinity,
            "the decision's needs, bound as {bound_as}"
        );
    }
}

#[test]
fn a_retry_passes_over_the_tried_worker_while_others_remain() {
    let engine = engine();
    let pool = [candidate(0, 1), candidate(1, 5)];
    let tried = [WorkerId(100)];
    let facts = RequestFacts {
        model: "m",
        attempt: 1,
        tried: &tried,
        ..RequestFacts::default()
    };
    let mut scratch = Scratch::new();
    let decision = engine.decide(
        &facts,
        &PoolFacts::default(),
        &pool,
        &Constraints::default(),
        &mut scratch,
    );
    let pick = decision.pick().expect("the untried worker is picked");
    let order: Vec<u32> = pick.targets.iter().map(|t| t.position).collect();
    assert_eq!(
        order,
        vec![1],
        "the tried worker is dropped while another remains"
    );
    assert_eq!(pick.trace.survivors.get(), Some(1));
    assert_eq!(pick.trace.made_under(), Some(0));
}

#[test]
fn a_request_no_binding_covers_is_declined_by_the_binding() {
    let engine = Engine::new(
        vec![least_requests_profile()],
        vec![Binding {
            model: "pd/*".into(),
            plan: Plan::Single,
            profile: 0,
            decode_profile: None,
            shadow: None,
            decode_shadow: None,
            sessions: None,
        }],
        1,
        Needs::default(),
    );
    let facts = RequestFacts {
        model: "chat",
        ..RequestFacts::default()
    };
    let mut scratch = Scratch::new();
    match engine.decide(
        &facts,
        &PoolFacts::default(),
        &[candidate(0, 0)],
        &Constraints::default(),
        &mut scratch,
    ) {
        Decision::Shed(shed) => {
            assert_eq!(shed.reason, ShedReason::PolicyDeclined);
            assert_eq!(shed.emptied_by, "binding");
            assert_eq!(shed.trace.survivors.get(), Some(0), "no pool was read");
            assert_eq!(shed.trace.made_under(), None);
        }
        other => panic!("an unbound model answered {other:?}"),
    }
}

#[test]
fn the_scorers_are_handed_the_set_the_picker_compares() {
    let mut pool = [
        candidate(0, 1),
        candidate(1, 1),
        candidate(2, 3),
        candidate(3, 3),
        candidate(4, 3),
        candidate(5, 0),
    ];
    pool[5].health.healthy = false;
    let run = |picker: Box<dyn Picker>, seed: u64| {
        let (engine, handed) = probed(picker, None);
        let facts = RequestFacts {
            model: "m",
            seed,
            ..RequestFacts::default()
        };
        let decision = engine.decide(
            &facts,
            &PoolFacts::default(),
            &pool,
            &Constraints::default(),
            &mut Scratch::new(),
        );
        let pick = *decision.pick().expect("a pick");
        let rows = handed.lock().expect("the probe's rows").clone();
        let order: Vec<u32> = pick.targets.iter().map(|t| t.position).collect();
        let top: Vec<u64> = pick.trace.top[..usize::from(pick.trace.top_len)]
            .iter()
            .map(|(id, _)| id.0 - 100)
            .collect();
        assert_eq!(pick.trace.survivors.get(), Some(5), "the filters' count");
        (rows, order, top)
    };
    let mut pairs = std::collections::BTreeSet::new();
    for seed in 0..64u64 {
        let (rows, order, top) = run(Box::new(PowerOfTwo), seed);
        assert_eq!(rows.len(), 2, "seed {seed}: the two drawn, {rows:?}");
        assert!(rows[0] != rows[1] && rows.iter().all(|&row| row < 5));
        let (better, other) = (rows[0].max(rows[1]), rows[0].min(rows[1]));
        assert_eq!(order, [better, other], "seed {seed}: the later row leads");
        assert_eq!(top, [u64::from(better), u64::from(other)], "seed {seed}");
        pairs.insert((rows[0], rows[1]));

        let (rows, order, top) = run(Box::new(PowerOfTwoCountFirst), seed);
        assert_eq!(rows.len(), 2, "seed {seed}: the two drawn, {rows:?}");
        let count = |row: u32| pool[row as usize].in_flight;
        let lead = *rows
            .iter()
            .min_by_key(|&&row| (count(row), std::cmp::Reverse(row)))
            .expect("two rows");
        assert_eq!(
            order[0], lead,
            "seed {seed}: the fewer in flight, then the later"
        );
        assert_eq!(top.len(), 2, "seed {seed}");

        let (rows, order, top) = run(Box::new(CountFirst), seed);
        assert_eq!(rows.len(), 2, "seed {seed}: {rows:?}");
        assert!(
            rows.contains(&0) && rows.contains(&1),
            "the two that hold one"
        );
        assert_eq!(
            order[..2],
            [1, 0],
            "seed {seed}: the later of the fewest leads"
        );
        assert_eq!(order.len(), 4, "seed {seed}: two passed over follow");
        assert!(order[2] != order[3] && order[2..].iter().all(|row| (2..5).contains(row)));
        assert_eq!(top, [1, 0], "seed {seed}");

        let (rows, order, top) = run(Box::new(Best), seed);
        assert_eq!(rows, [0, 1, 2, 3, 4], "seed {seed}: every survivor");
        assert_eq!(order, [4, 3, 2, 1], "seed {seed}");
        assert_eq!(top, [4, 3, 2], "seed {seed}");
    }
    assert!(pairs.len() > 4, "the draw moves the pair: {pairs:?}");
}

#[test]
fn a_picker_that_claims_more_than_the_survivors_is_held_to_them() {
    #[derive(Debug)]
    struct Claims(Shortlist);
    impl Lifecycle for Claims {}
    impl Picker for Claims {
        fn name(&self) -> &'static str {
            "claims"
        }
        fn narrow(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &mut [u32]) -> Shortlist {
            self.0
        }
        fn pick(
            &self,
            _: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            _: &[f32],
            _: TieBand,
            out: &mut Targets,
        ) {
            if let Some(&row) = kept.first() {
                out.push(target_of(&candidates[row as usize]));
            }
        }
    }
    let pool = [candidate(0, 1), candidate(1, 2), candidate(2, 3)];
    let all = Shortlist {
        compared: usize::MAX,
        alternates: usize::MAX,
    };
    let one = Shortlist {
        compared: 1,
        alternates: usize::MAX,
    };
    for (claim, compared, order) in [(all, vec![0, 1, 2], vec![0]), (one, vec![0], vec![0, 1, 2])] {
        let (engine, handed) = probed(Box::new(Claims(claim)), None);
        let facts = RequestFacts {
            model: "m",
            ..RequestFacts::default()
        };
        let decision = engine.decide(
            &facts,
            &PoolFacts::default(),
            &pool,
            &Constraints::default(),
            &mut Scratch::new(),
        );
        let pick = decision.pick().expect("a pick");
        assert_eq!(
            *handed.lock().expect("the probe's rows"),
            compared,
            "{claim:?}"
        );
        let targets: Vec<u32> = pick.targets.iter().map(|t| t.position).collect();
        assert_eq!(targets, order, "{claim:?}");
    }
}

#[test]
fn a_narrowing_picker_that_declines_sheds_whatever_it_passed_over() {
    #[derive(Debug)]
    struct Declines;
    impl Lifecycle for Declines {}
    impl Picker for Declines {
        fn name(&self) -> &'static str {
            "declines"
        }
        fn narrow(&self, _: &RequestFacts<'_>, _: &[Candidate], kept: &mut [u32]) -> Shortlist {
            Shortlist {
                compared: 1,
                alternates: kept.len().saturating_sub(1),
            }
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
    let pool = [candidate(0, 1), candidate(1, 2), candidate(2, 3)];
    for sessions in [None, Some(SESSIONS)] {
        let keyed = sessions.is_some();
        let site = if keyed {
            "a delegating rule"
        } else {
            "the profile run"
        };
        let (engine, handed) = probed(Box::new(Declines), sessions);
        let decision = if keyed {
            decide_keyed(&engine, &pool, 41, 1_000)
        } else {
            let facts = RequestFacts {
                model: "m",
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
        assert_eq!(*handed.lock().expect("the probe's rows"), [0], "{site}");
        match decision {
            Decision::Shed(shed) => {
                assert_eq!(shed.reason, ShedReason::PolicyDeclined, "{site}");
                assert_eq!(shed.emptied_by, "declines", "{site}");
            }
            picked => panic!("{site}: a decline answered {picked:?}"),
        }
    }
}

#[test]
fn bindings_match_globs_and_phases_in_order() {
    let b = Binding {
        model: "pd/*".into(),
        plan: Plan::PdPair,
        profile: 0,
        decode_profile: Some(0),
        shadow: None,
        decode_shadow: None,
        sessions: None,
    };
    assert!(b.matches("pd/a", Phase::Prefill));
    assert!(!b.matches("pd/a", Phase::Single));
    assert!(!b.matches("x/a", Phase::Prefill));
    let any = Binding {
        model: "*".into(),
        plan: Plan::Single,
        profile: 0,
        decode_profile: None,
        shadow: None,
        decode_shadow: None,
        sessions: None,
    };
    assert!(any.matches("anything", Phase::Decode));
    let suffix = Binding {
        model: "*-chat".into(),
        ..any
    };
    assert!(suffix.matches("x-chat", Phase::Single));
    assert!(!suffix.matches("x-code", Phase::Single));
}

fn bound(model: &str, plan: Plan) -> Binding {
    Binding {
        model: model.into(),
        plan,
        decode_profile: (plan != Plan::Single).then_some(0),
        ..single_binding()
    }
}

fn under(bindings: Vec<Binding>) -> Engine {
    Engine::new(
        vec![least_requests_profile()],
        bindings,
        1,
        Needs::default(),
    )
}

fn place(engine: &Engine, by_model: &ByModel, model: &str, phase: Phase) -> Option<usize> {
    let walked = engine.walked(model, phase);
    let looked = by_model.find(&engine.bindings, model, phase);
    assert_eq!(walked, looked, "{model} at {phase:?}");
    walked
}

fn covers(pattern: &str, model: &str) -> bool {
    match (pattern.strip_prefix('*'), pattern.strip_suffix('*')) {
        _ if pattern == "*" => true,
        (Some(suffix), _) => model.ends_with(suffix),
        (_, Some(prefix)) => model.starts_with(prefix),
        _ => pattern == model,
    }
}

fn orders(count: usize) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..count).collect();
    let mut turns = vec![0; count];
    let mut all = vec![order.clone()];
    let mut at = 0;
    while at < count {
        if turns[at] < at {
            order.swap(if at % 2 == 0 { 0 } else { turns[at] }, at);
            all.push(order.clone());
            turns[at] += 1;
            at = 0;
        } else {
            turns[at] = 0;
            at += 1;
        }
    }
    all
}

#[test]
fn the_index_answers_as_the_walk_for_every_order_of_a_documents_bindings() {
    use Plan::{Epd, PdPair, Single};
    let bindings = [
        ("alpha", Single),
        ("alpha", PdPair),
        ("beta", Epd { encode: 0 }),
        ("al*", Single),
        ("*ta", PdPair),
        ("*", PdPair),
    ];
    let asked = ["alpha", "beta", "alto", "delta", "gamma", "alpha "];
    let all = orders(bindings.len());
    let mut apart = all.clone();
    apart.sort_unstable();
    apart.dedup();
    assert_eq!((all.len(), apart.len()), (720, 720), "each order once");
    let (mut found, mut refused) = (0, 0);
    for order in &all {
        let document: Vec<_> = order.iter().map(|&at| bindings[at]).collect();
        let made = document.iter().map(|&(model, plan)| bound(model, plan));
        let engine = under(made.collect());
        let by_model = ByModel::over(&engine.bindings);
        for model in asked {
            for phase in PHASES {
                let first = document.iter().position(|&(pattern, plan)| {
                    let serves = match plan {
                        Single => true,
                        PdPair => matches!(phase, Phase::Prefill | Phase::Decode),
                        Epd { .. } => phase != Phase::Single,
                    };
                    covers(pattern, model) && serves
                });
                let place = place(&engine, &by_model, model, phase);
                assert_eq!(place, first, "{document:?}");
                if first.is_some() {
                    found += 1;
                } else {
                    refused += 1;
                }
            }
        }
    }
    assert!(found > 0 && refused > 0, "{found} found, {refused} not");
}

#[test]
fn a_pattern_wins_ahead_of_an_id_and_a_phase_left_out_passes_on() {
    use Plan::{PdPair, Single};
    type Document = &'static [(&'static str, Plan)];
    let table: [(Document, &str, Phase, Option<usize>); 9] = [
        (
            &[("al*", Single), ("alpha", Single)],
            "alpha",
            Phase::Single,
            Some(0),
        ),
        (
            &[("alpha", Single), ("al*", Single)],
            "alpha",
            Phase::Single,
            Some(0),
        ),
        (
            &[("alpha", Single), ("al*", Single)],
            "alto",
            Phase::Single,
            Some(1),
        ),
        (
            &[("alpha", PdPair), ("alpha", Single)],
            "alpha",
            Phase::Prefill,
            Some(0),
        ),
        (
            &[("alpha", PdPair), ("alpha", Single)],
            "alpha",
            Phase::Single,
            Some(1),
        ),
        (
            &[("alpha", PdPair), ("*", Single), ("alpha", Single)],
            "alpha",
            Phase::Single,
            Some(1),
        ),
        (
            &[("alpha", PdPair), ("*", PdPair), ("alpha", Single)],
            "alpha",
            Phase::Single,
            Some(2),
        ),
        (
            &[("alpha", PdPair), ("beta", Single)],
            "alpha",
            Phase::Single,
            None,
        ),
        (
            &[("alpha", Single), ("beta", Single)],
            "gamma",
            Phase::Single,
            None,
        ),
    ];
    for (document, model, phase, answer) in table {
        let made = document.iter().map(|&(model, plan)| bound(model, plan));
        let engine = under(made.collect());
        let by_model = ByModel::over(&engine.bindings);
        let place = place(&engine, &by_model, model, phase);
        assert_eq!(place, answer, "{document:?}");
    }
}

#[test]
fn the_engines_lookup_answers_alike_at_the_two_sides_of_the_count() {
    use Phase::{Decode, Encode, Prefill, Single};
    let ids = |named: usize| {
        let twice = [
            bound("twice", Plan::PdPair),
            bound("twice", Plan::Epd { encode: 0 }),
        ];
        let ids = (0..named - 2).map(|at| bound(&format!("id-{at}"), Plan::Single));
        let all = twice
            .into_iter()
            .chain(ids)
            .chain([bound("*", Plan::Single)]);
        all.collect::<Vec<_>>()
    };
    let at_count = under(ids(WALKED_ID_BINDINGS));
    let past_count = under(ids(WALKED_ID_BINDINGS + 1));
    assert_eq!(at_count.bindings.len(), WALKED_ID_BINDINGS + 1);
    assert!(at_count.by_model.is_none() && past_count.by_model.is_some());
    let both = [
        (&at_count, WALKED_ID_BINDINGS),
        (&past_count, WALKED_ID_BINDINGS + 1),
    ];
    for (engine, last) in both {
        for phase in PHASES {
            let want = match phase {
                Prefill | Decode => 0,
                Encode => 1,
                Single => last,
            };
            let at = engine.binding_position("twice", phase);
            assert_eq!(at, u32::try_from(want).ok(), "twice at {phase:?}");
        }
    }
    let asked = (0..WALKED_ID_BINDINGS - 2).map(|at| format!("id-{at}"));
    for model in asked.chain(["another".to_owned()]) {
        for phase in PHASES {
            let text = |engine: &Engine| {
                let entry = engine.entry(&model, phase);
                entry.map(|entry| entry.binding.model.clone())
            };
            let answer = text(&at_count);
            assert!(answer.is_some(), "{model} at {phase:?}");
            assert_eq!(answer, text(&past_count), "{model} at {phase:?}");
            let named = model.starts_with("id-");
            let catch_all = answer.as_deref() == Some("*");
            assert_ne!(named, catch_all, "{model}: an id's binding names it");
            let at = past_count.binding_position(&model, phase);
            let at = usize::try_from(at.expect("a binding")).expect("a place");
            let there = &past_count.bindings[at].binding.model;
            assert_eq!(Some(there), answer.as_ref());
        }
    }
}

#[test]
fn a_document_holds_a_table_by_its_bindings_that_name_an_id() {
    let id = |at: usize| bound(&format!("id-{at}"), Plan::Single);
    let pattern = |at: usize| match at % 3 {
        0 => bound(&format!("p{at}-*"), Plan::Single),
        1 => bound(&format!("*-s{at}"), Plan::Single),
        _ => bound("*", Plan::Single),
    };
    let most = 3 * WALKED_ID_BINDINGS;
    let further = [1_025];
    let (mut holding, mut walked) = (0, 0);
    for named in (0..=most).chain(further) {
        for beside in 0..=most {
            let patterns = || (0..beside).map(pattern);
            let ahead = (0..named).map(id).chain(patterns());
            let from_last = (0..named).rev().map(id).chain(patterns());
            let behind = patterns().chain((0..named).map(id));
            let by_turns = (0..named.max(beside)).flat_map(|at| {
                let first = (at < beside).then(|| pattern(at));
                first.into_iter().chain((at < named).then(|| id(at)))
            });
            let orders: [(&str, Vec<Binding>); 4] = [
                ("the ids ahead", ahead.collect()),
                ("the ids ahead, from the last", from_last.collect()),
                ("the patterns ahead", behind.collect()),
                ("by turns", by_turns.collect()),
            ];
            for (order, document) in orders {
                let said = format!("{named} ids, {beside} patterns, {order}");
                assert_eq!(document.len(), named + beside, "{said}");
                let texts = document.iter().map(|binding| binding.model.clone());
                let texts: Vec<String> = texts.collect();
                let engine = under(document);
                let holds = engine.by_model.is_some();
                assert_eq!(holds, named > WALKED_ID_BINDINGS, "{said}");
                for at in 0..=named {
                    let model = format!("id-{at}");
                    let first = texts.iter().position(|text| covers(text, &model));
                    let first = first.map(|at| u32::try_from(at).expect("a place"));
                    let found = engine.binding_position(&model, Phase::Single);
                    assert_eq!(found, first, "{model} under {said}");
                }
                if holds {
                    holding += 1;
                } else {
                    walked += 1;
                }
            }
        }
    }
    assert!(holding > 0 && walked > 0, "{holding} hold, {walked} do not");
}

#[test]
fn a_request_is_matched_by_the_pattern_the_engine_read_at_its_build() {
    let binding = Binding::of("left-*".into(), 0);
    let mut engine = Engine::new(vec![manual_profile()], vec![binding], 1, Needs::default());
    assert!(engine.binding("left-1", Phase::Single).is_some());
    engine.bindings[0].binding.model = "left-0".into();
    assert!(engine.binding("left-1", Phase::Single).is_some());
    assert_eq!(engine.binding_position("left-1", Phase::Single), Some(0));
}

#[test]
fn a_profile_band_is_the_weighted_sum_of_its_scorers_bands() {
    #[derive(Debug)]
    struct Wide;
    impl Lifecycle for Wide {}
    impl Scorer for Wide {
        fn name(&self) -> &'static str {
            "wide"
        }
        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.5);
            TieBand(0.2)
        }
    }
    let profile = Profile {
        name: "mixed".into(),
        filters: vec![],
        scorers: vec![
            WeightedScorer {
                scorer: Box::new(Wide),
                weight: 3.0,
            },
            WeightedScorer {
                scorer: Box::new(LeastRequests),
                weight: 1.0,
            },
        ],
        picker: Box::new(Best),
    };
    let pool = [candidate(0, 1), candidate(1, 1)];
    let kept = [0u32, 1];
    let (mut scores, mut stage) = (Vec::new(), Vec::new());
    let plan = StagePlan::of(&profile);
    let band = combine(
        Planned::new(&profile, &plan),
        &RequestFacts::default(),
        &pool,
        &kept,
        &mut scores,
        &mut stage,
    );
    let expected = 0.75 * 0.2 + 0.25 * TieBand::NORMALIZED.0;
    assert!((band.0 - expected).abs() < 1e-7, "{band:?}");
    assert!(scores
        .iter()
        .all(|&s| (s - (0.75 * 0.5 + 0.25)).abs() < 1e-6));
}

#[test]
fn a_profile_of_one_stage_scores_as_the_sum_scores_it() {
    const GIVEN: [f32; 5] = [-0.0, 1.5, -3.0, 0.25, 1.0];
    #[derive(Debug)]
    struct Given;
    impl Lifecycle for Given {}
    impl Scorer for Given {
        fn name(&self) -> &'static str {
            "given"
        }
        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.copy_from_slice(&GIVEN);
            TieBand(2.0)
        }
    }
    let pool: Vec<Candidate> = (0..5).map(|id| candidate(id, 1)).collect();
    let kept = [0u32, 1, 2, 3, 4];
    for weight in [1.0f32, 3.0, 41.0] {
        let profile = Profile {
            name: "one".into(),
            filters: vec![],
            scorers: vec![WeightedScorer {
                scorer: Box::new(Given),
                weight,
            }],
            picker: Box::new(Best),
        };
        let (mut scores, mut stage) = (Vec::new(), Vec::new());
        let plan = StagePlan::of(&profile);
        let band = combine(
            Planned::new(&profile, &plan),
            &RequestFacts::default(),
            &pool,
            &kept,
            &mut scores,
            &mut stage,
        );
        // The share is the one a decision in front of the whole pass writes its scores by.
        let share = profile.scorers[0].sole_share();
        assert_eq!(share.to_bits(), (weight * (1.0 / weight)).to_bits());
        let term = |value: f32| (0.0 + share * value.clamp(0.0, 1.0)).to_bits();
        let written: Vec<u32> = scores.iter().map(|score| score.to_bits()).collect();
        let summed: Vec<u32> = GIVEN.iter().map(|&value| term(value)).collect();
        assert_eq!(written, summed, "weight {weight}");
        assert_eq!(band.0.to_bits(), term(2.0), "weight {weight}");
    }
    // The weights stand on both sides: the share of 41 is not one.
    assert_eq!(3.0f32 * (1.0 / 3.0f32), 1.0);
    assert_ne!(41.0f32 * (1.0 / 41.0f32), 1.0);
}

#[test]
fn an_engine_lists_a_keeper_past_sixteen_bits_of_its_profiles_scorers() {
    use std::sync::atomic::{AtomicU32, Ordering};

    #[derive(Debug)]
    struct Keeps(Arc<AtomicU32>);
    impl Lifecycle for Keeps {
        fn keeps_loads(&self) -> bool {
            true
        }
        fn on_signal(&self, _: &Signal<'_>) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }
    impl Scorer for Keeps {
        fn name(&self) -> &'static str {
            "keeps"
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
    let wide = |last: Option<Box<dyn Scorer>>| {
        let ahead = (0..=u16::MAX).map(|_| -> Box<dyn Scorer> { Box::new(LeastRequests) });
        let scorers = ahead.chain(last);
        let scorers = scorers.map(|scorer| WeightedScorer {
            scorer,
            weight: 1.0,
        });
        let profile = Profile {
            name: "wide".into(),
            filters: Vec::new(),
            scorers: scorers.collect(),
            picker: Box::new(Best),
        };
        Engine::new(vec![profile], vec![single_binding()], 1, Needs::default())
    };
    assert!(!wide(None).keeps_loads(), "no stage of it keeps a report");
    let told = Arc::new(AtomicU32::new(0));
    let engine = wide(Some(Box::new(Keeps(Arc::clone(&told)))));
    assert!(engine.keeps_loads(), "the last one");
    #[cfg(feature = "in-process")]
    {
        let report = Signal::load(WorkerId(1), 0, view::LoadRow::default(), 0);
        engine.tell_loads(|tell| tell(&report));
        assert_eq!(told.load(Ordering::Relaxed), 1, "the report reaches it");
    }
}

type Told = Arc<Mutex<Vec<(&'static str, EventKind)>>>;

#[derive(Debug)]
struct Writes {
    name: &'static str,
    takes: EventSet,
    told: Told,
}

impl Writes {
    fn boxed(name: &'static str, takes: &[EventKind], told: &Told) -> Box<Self> {
        Box::new(Self {
            name,
            takes: EventSet::of(takes.iter().copied()),
            told: Arc::clone(told),
        })
    }

    fn write(&self, kind: EventKind) {
        let mut told = self.told.lock().expect("the words told");
        told.push((self.name, kind));
    }
}

impl Lifecycle for Writes {
    fn on_decision_issued(&self, _: &Lease, _: &Decision) {
        self.write(Issued);
    }

    fn on_dispatched(&self, _: &Lease, _: &Target, _: Side, _: u32) {
        self.write(Dispatched);
    }

    fn on_completed(&self, _: &Lease, _: &Outcome) {
        self.write(Completed);
    }

    fn on_released(&self, _: &Lease, _: ReleaseReason) {
        self.write(Released);
    }

    fn hears(&self) -> EventSet {
        self.takes
    }
}

impl Scorer for Writes {
    fn name(&self) -> &'static str {
        self.name
    }

    fn score(
        &self,
        _: &RequestFacts<'_>,
        _: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        for (score, _) in out.iter_mut().zip(kept) {
            *score = 1.0;
        }
        TieBand::NORMALIZED
    }
}

impl Picker for Writes {
    fn name(&self) -> &'static str {
        self.name
    }

    fn pick(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        _: &[f32],
        _: TieBand,
        out: &mut Targets,
    ) {
        if let Some(&row) = kept.first() {
            out.push(target_of(&candidates[row as usize]));
        }
    }
}

fn written(told: &Told) -> Engine {
    let scorer = |name, takes: &[EventKind]| WeightedScorer {
        scorer: Writes::boxed(name, takes, told),
        weight: 1.0,
    };
    let first = Profile {
        name: "first".into(),
        filters: vec![],
        scorers: vec![
            scorer("first-sends", &[Dispatched]),
            scorer("first-ends", &[Completed, Released]),
        ],
        picker: Writes::boxed(
            "first-picker",
            &[Issued, Dispatched, Completed, Released],
            told,
        ),
    };
    let second = Profile {
        name: "second".into(),
        filters: vec![],
        scorers: vec![scorer("second-issues", &[Issued, Released])],
        picker: Writes::boxed("second-picker", &[], told),
    };
    let binding = |model: &str, profile| Binding {
        model: model.into(),
        profile,
        ..single_binding()
    };
    let bindings = vec![binding("elsewhere", 0), binding("*", 1)];
    Engine::new(vec![first, second], bindings, 1, Needs::default())
}

#[test]
fn a_word_of_a_lease_is_told_to_the_stages_that_name_it_in_the_engines_order() {
    let told = Told::default();
    let engine = written(&told);
    let rows = [candidate(0, 3), candidate(1, 13)];
    let (facts, cx) = (RequestFacts::default(), Constraints::default());
    let pool = PoolFacts {
        generation: engine.generation(),
        ..PoolFacts::default()
    };
    let mut scratch = Scratch::new();
    let decision = engine.decide(&facts, &pool, &rows, &cx, &mut scratch);
    let target = decision.pick().and_then(|pick| pick.targets.first());
    let target = *target.expect("the second profile's pick");
    assert!(told.lock().expect("the words told").is_empty());

    let lease = Lease {
        booked: target.id,
        generation: decision.trace().generation,
        ..Lease::default()
    };
    assert_eq!(lease.generation, engine.generation());
    let outcome = Outcome::reported(200, TransportClass::Ok);
    let heard = |kind: EventKind| {
        let mut told = told.lock().expect("the words told");
        let told = std::mem::take(&mut *told);
        assert!(told.iter().all(|(_, word)| *word == kind), "{told:?}");
        told.into_iter().map(|(name, _)| name).collect::<Vec<_>>()
    };
    let issued = ["first-picker", "second-issues"];
    let dispatched = ["first-sends", "first-picker"];
    let completed = ["first-ends", "first-picker"];
    let released = ["first-ends", "first-picker", "second-issues"];

    engine.on_decision_issued(&lease, &decision);
    assert_eq!(heard(Issued), issued);
    engine.on_dispatched(&lease, &target, Side::Single, 0);
    assert_eq!(heard(Dispatched), dispatched);
    engine.on_completed(&lease, &outcome);
    assert_eq!(heard(Completed), completed);
    engine.on_released(&lease, ReleaseReason::ClientGone);
    assert_eq!(heard(Released), released);

    #[cfg(feature = "controller")]
    {
        let stands = engine.stands();
        stands.decision_issued(&lease, &decision);
        assert_eq!(heard(Issued), issued);
        stands.dispatched_stages(&lease, &target, Side::Single, 0);
        assert_eq!(heard(Dispatched), dispatched);
        stands.completed(&lease, &outcome);
        assert_eq!(heard(Completed), completed);
        stands.released(&lease, ReleaseReason::ClientGone);
        assert_eq!(heard(Released), released);
    }
}

#[test]
fn a_word_reaches_a_scorer_past_sixteen_bits_of_its_profiles_scorers() {
    let told = Told::default();
    let scorer = |name, takes: &[EventKind]| WeightedScorer {
        scorer: Writes::boxed(name, takes, &told),
        weight: 1.0,
    };
    let mut scorers: Vec<_> = (0..=u16::MAX).map(|_| scorer("ahead", &[])).collect();
    scorers.push(scorer("last", &[Released]));
    assert_eq!(scorers.len(), 65_537);
    let wide = Profile {
        name: "wide".into(),
        filters: vec![],
        scorers,
        picker: Writes::boxed("picker", &[], &told),
    };
    let engine = Engine::new(vec![wide], vec![single_binding()], 1, Needs::default());
    assert!(engine.hears().contains(Released), "the document's answer");

    let lease = Lease {
        generation: engine.generation(),
        ..Lease::default()
    };
    engine.on_released(&lease, ReleaseReason::ClientGone);
    let told = told.lock().expect("the words told");
    assert_eq!(*told, [("last", Released)]);
}

#[test]
fn the_build_asks_a_profiles_picker_ahead_of_its_scorers_and_each_once() {
    #[derive(Debug)]
    struct Asked(&'static str, Arc<Mutex<Vec<&'static str>>>);
    impl Lifecycle for Asked {
        fn hears(&self) -> EventSet {
            self.1.lock().expect("the askings").push(self.0);
            EventSet::NONE
        }
    }
    impl Scorer for Asked {
        fn name(&self) -> &'static str {
            self.0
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
    impl Picker for Asked {
        fn name(&self) -> &'static str {
            self.0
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
    let asked = Arc::new(Mutex::new(Vec::new()));
    let profile = |name: &str, scorers: &[&'static str], picker| Profile {
        name: name.into(),
        filters: vec![],
        scorers: scorers
            .iter()
            .map(|&scorer| WeightedScorer {
                scorer: Box::new(Asked(scorer, Arc::clone(&asked))),
                weight: 1.0,
            })
            .collect(),
        picker: Box::new(Asked(picker, Arc::clone(&asked))),
    };
    let profiles = vec![
        profile("first", &["first-a", "first-b"], "first-picker"),
        profile("second", &["second-a"], "second-picker"),
    ];
    let _engine = Engine::new(profiles, vec![single_binding()], 1, Needs::default());
    let asked = asked.lock().expect("the askings");
    let in_order = [
        "first-picker",
        "first-a",
        "first-b",
        "second-picker",
        "second-a",
    ];
    assert_eq!(*asked, in_order);
}

#[test]
fn no_stage_is_listed_under_a_word_that_is_none_of_a_lease() {
    let engine = written(&Told::default());
    assert_eq!(engine.taking(Issued).len(), 2, "the issue's list");
    for kind in [EventKind::Membership, EventKind::Signal] {
        assert!(engine.taking(kind).is_empty(), "{kind:?}");
    }
}
