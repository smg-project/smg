use super::*;

#[test]
fn the_lift_rests_on_a_scorers_own_word_and_on_no_need() {
    #[derive(Debug)]
    struct ReadsAffinity;
    impl Filter for ReadsAffinity {
        fn name(&self) -> &'static str {
            "reads-affinity"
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
    let decodes = [classed(free(0, 0), 1)];
    let prefills = [classed(over(0, 3), 1), classed(free(1, 0), 1)];
    let pair = |reads: bool, weighs: bool, filter_reads: bool| {
        let mut filters = vetoes();
        if filter_reads {
            filters.push(Box::new(ReadsAffinity));
        }
        let holder = 0;
        let live = Some(Holds {
            holder,
            reads,
            weighs,
        });
        let engine = pair_engine_holding(false, [filters, vetoes()], [live, None]);
        let placed = decide_pair(&engine, &prefills, &decodes);
        assert_eq!(placed.trace().lifted, LiftedVeto::None);
        pair_of(&placed)
    };
    assert_eq!(pair(true, true, false), (0, 0));
    assert_eq!(pair(false, true, false), (0, 0));
    assert_eq!(pair(true, false, false), (1, 0));
    assert_eq!(pair(false, false, true), (1, 0));
    let suspect = [classed(doubted(0, 2), 1), classed(doubted(1, 0), 1)];
    let paired = decide_pair(&holding(false, 0, true), &suspect, &decodes);
    assert_eq!(pair_of(&paired), (1, 0));
    assert_eq!(paired.trace().lifted, LiftedVeto::Liveness);
}

fn holding(shed: bool, holder: u32, weighs: bool) -> Engine {
    let live = Some(Holds {
        holder,
        reads: true,
        weighs,
    });
    pair_engine_holding(shed, [vetoes(), vetoes()], [live, None])
}

#[test]
fn a_weighing_prefill_profile_keeps_a_session_on_its_busy_holder() {
    let prefills = [classed(over(0, 3), 1), classed(free(1, 0), 1)];
    let decodes = [classed(free(0, 0), 1)];
    let kept = decide_pair(&holding(false, 0, true), &prefills, &decodes);
    assert_eq!(pair_of(&kept), (0, 0));
    assert_eq!(kept.trace().lifted, LiftedVeto::None);
    for engine in [holding(true, 0, true), holding(false, 0, false)] {
        let moved = decide_pair(&engine, &prefills, &decodes);
        assert_eq!(pair_of(&moved), (1, 0));
        assert_eq!(moved.trace().lifted, LiftedVeto::None);
    }
}

#[test]
fn a_weighing_prefill_profile_places_a_pool_over_on_every_prefill() {
    let prefills = [classed(over(0, 5), 1), classed(over(1, 1), 1)];
    let decodes = [classed(free(0, 0), 1)];
    let placed = decide_pair(&holding(false, 0, true), &prefills, &decodes);
    assert_eq!(pair_of(&placed), (0, 0));
    assert_eq!(placed.trace().lifted, LiftedVeto::Overload);
    let by_profile = decide_pair(&holding(false, 0, false), &prefills, &decodes);
    assert_eq!(pair_of(&by_profile), (0, 0));
    assert_eq!(by_profile.trace().lifted, LiftedVeto::Overload);
    let shed = decide_pair(&holding(true, 0, true), &prefills, &decodes);
    assert_eq!(shed_of(&shed), (ShedReason::Saturated, "not-overloaded"));
}

#[test]
fn a_weighing_profiles_pool_is_judged_for_the_default_with_no_lift() {
    let prefills = [classed(over(0, 2), 1), classed(over(1, 1), 1)];
    let partners = [classed(over(0, 4), 1), classed(over(1, 0), 1)];
    let decodes = [partners[0], partners[1], classed(free(2, 0), 2)];
    let paired = decide_pair(&holding(false, 0, true), &prefills, &decodes);
    assert_eq!(pair_of(&paired), (0, 1));
    assert_eq!(paired.trace().lifted, LiftedVeto::Overload);
}

#[test]
fn a_weighing_shadows_default_judges_the_pool_with_no_lift() {
    let prefills = [classed(over(0, 2), 1), classed(over(1, 1), 1)];
    let partners = [classed(over(0, 4), 1), classed(over(1, 0), 1)];
    let decodes = [partners[0], partners[1], classed(free(2, 0), 2)];
    let weighs = |weighs| {
        Some(Holds {
            holder: 0,
            reads: true,
            weighs,
        })
    };
    let engine = pair_engine_holding(false, [vetoes(), vetoes()], [weighs(false), weighs(true)]);
    let (req, pool, cx) = (facts(1), PoolFacts::default(), Constraints::default());
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        ..PairPools::default()
    };
    let scratch = &mut Scratch::new();
    let live = engine.decide_pair(&req, &pool, pools, &cx, &cx, scratch);
    assert_eq!(pair_of(&live), (0, 1));
    let pick = live.pick().expect("a pair");
    let side = PairSide::Prefill;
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
    assert_eq!(twin.map(|shadow| order(&shadow)[0]), Some(0));
}

#[test]
fn a_weighing_profiles_refusal_names_the_stage_its_lifted_run_ended_at() {
    let mut filters = vetoes();
    filters.push(Box::new(HasCapacity));
    let live = Some(Holds {
        holder: 0,
        reads: true,
        weighs: true,
    });
    let engine = pair_engine_holding(false, [filters, vetoes()], [live, None]);
    let full = decide_pair(
        &engine,
        &[classed(over(0, 1), 1)],
        &[classed(free(0, 0), 1)],
    );
    assert_eq!(shed_of(&full), (ShedReason::NoEndpoints, "has-capacity"));
    assert_eq!(full.trace().lifted, LiftedVeto::None);
    let mut down = classed(free(0, 0), 1);
    down.health.healthy = false;
    let alone = decide_pair(&holding(false, 0, true), &[classed(over(0, 1), 1)], &[down]);
    assert_eq!(shed_of(&alone), (ShedReason::NoEndpoints, "healthy"));
}

#[test]
fn the_pairs_default_is_told_the_prefill_profiles_word() {
    let limited = |weighs: bool| {
        let mut filters = vetoes();
        filters.push(Box::new(HasCapacity));
        let live = Some(Holds {
            holder: 0,
            reads: true,
            weighs,
        });
        pair_engine_holding(false, [filters, vetoes()], [live, None])
    };
    let mut slot = classed(over(1, 0), 2);
    slot.has_capacity = true;
    let prefills = [classed(over(0, 4), 1), slot];
    let decodes = [classed(free(0, 0), 1), classed(over(1, 0), 2)];
    let full = decide_pair(&limited(true), &prefills, &decodes);
    assert_eq!(shed_of(&full), (ShedReason::NoEndpoints, "has-capacity"));
    assert_eq!(full.trace().lifted, LiftedVeto::None);
    let paired = decide_pair(&limited(false), &prefills, &decodes);
    assert_eq!(pair_of(&paired), (1, 1));
    assert_eq!(paired.trace().lifted, LiftedVeto::Overload);
}

#[test]
fn a_prefills_shadow_is_lifted_by_its_own_profiles_word() {
    let (req, pool, cx) = (facts(1), PoolFacts::default(), Constraints::default());
    let decodes = [classed(free(0, 0), 1)];
    let said_under = |shed: bool, prefills: &[Candidate], live: bool, shadow: bool| {
        let sides = [live, shadow].map(|weighs| {
            Some(Holds {
                holder: 0,
                reads: true,
                weighs,
            })
        });
        let engine = pair_engine_holding(shed, [vetoes(), vetoes()], sides);
        let pools = PairPools {
            prefills,
            decodes: &decodes,
            ..PairPools::default()
        };
        let scratch = &mut Scratch::new();
        let pair = engine.decide_pair(&req, &pool, pools, &cx, &cx, scratch);
        let pick = pair.pick().expect("a pair");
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
        (pair_of(&pair).0, pick.trace.lifted, twins)
    };
    let beside = [classed(over(0, 3), 1), classed(free(1, 0), 1)];
    let over_all = [classed(over(0, 3), 1), classed(over(1, 1), 1)];
    for (live, shadow, picked, predicted) in [
        (true, true, 0, 0),
        (true, false, 0, 1),
        (false, true, 1, 0),
        (false, false, 1, 1),
    ] {
        assert_eq!(
            said_under(false, &beside, live, shadow),
            (picked, LiftedVeto::None, [Some(predicted), Some(0)]),
            "live={live}, shadow={shadow}"
        );
        assert_eq!(
            said_under(true, &beside, live, shadow),
            (1, LiftedVeto::None, [Some(1), Some(0)]),
            "live={live}, shadow={shadow}"
        );
        assert_eq!(
            said_under(false, &over_all, live, shadow),
            (0, LiftedVeto::Overload, [Some(0), Some(0)]),
            "live={live}, shadow={shadow}"
        );
    }
}

#[test]
fn the_affinity_stage_lifts_its_prefill_profile_in_every_engine() {
    static HASHES: [u64; 16] = [0; 16];
    let request = RequestFacts {
        block_hashes: &HASHES,
        prompt_tokens: 256,
        ..facts(1)
    };
    let held = |overlap_blocks| AffinityFacts {
        overlap_blocks,
        admitted_age_ms: u32::MAX,
        ..AffinityFacts::default()
    };
    let column = [held(8), held(0)];
    let prefills = [classed(over(0, 0), 1), classed(free(1, 0), 1)];
    let decodes = [classed(free(0, 0), 1)];
    let pair = |engine: &Engine| {
        let pools = PairPools {
            prefills: &prefills,
            decodes: &decodes,
            prefill_affinity: &column,
            ..PairPools::default()
        };
        let cx = Constraints::default();
        let scratch = &mut Scratch::new();
        let placed = engine.decide_pair(&request, &PoolFacts::default(), pools, &cx, &cx, scratch);
        assert_eq!(placed.trace().lifted, LiftedVeto::None);
        pair_of(&placed)
    };
    let params = PrefixAffinityParams::default();
    let stage = PrefixAffinity::new(&params, Gates::of(Some(&params), None, None));
    let side = |name: &str, scorers| Profile {
        name: name.into(),
        filters: vetoes(),
        scorers,
        picker: Box::new(Best),
    };
    let weighted = WeightedScorer {
        scorer: Box::new(stage),
        weight: 1.0,
    };
    let by_hand = Engine::new(
        vec![side("prefill", vec![weighted]), side("decode", vec![])],
        vec![Binding {
            model: "*".into(),
            plan: Plan::PdPair,
            profile: 0,
            decode_profile: Some(1),
            shadow: None,
            decode_shadow: None,
            sessions: None,
        }],
        1,
        Needs::default(),
    );
    assert_eq!(pair(&by_hand), (0, 0));
    let mut catalog = StageRegistry::builtin();
    let reads_alone = || -> Box<dyn Scorer> {
        Box::new(Holds {
            holder: 0,
            reads: true,
            weighs: false,
        })
    };
    catalog.scorer("holds", reads_alone).expect("a free name");
    let built = |score: &str, view: &str| {
        let stages = r#""filter":["healthy","not-overloaded"]"#;
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","view":{view},
                "profiles":{{"decode":{{{stages},"pick":"best"}},
                    "prefill":{{{stages},"score":[{score}],"pick":"best"}}}},
                "bindings":[{{"match":{{"model":"*"}},"plan":"pd-pair",
                    "profile":{{"prefill":"prefill","decode":"decode"}}}}]}}"#
        );
        let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
        AppliedSpec::validate_in(&document, &catalog, &[]).expect("the document validates")
    };
    for view in ["{}", r#"{"max_report_age_ms":500}"#] {
        let own = built(r#""prefix-affinity""#, view);
        assert_eq!(pair(own.engine()), (0, 0), "{view}");
        let registered = built(r#""holds""#, view);
        assert_eq!(pair(registered.engine()), (1, 0), "{view}");
        let both = built(r#""holds","prefix-affinity""#, view);
        assert_eq!(pair(both.engine()), (0, 0), "{view}");
    }
}
