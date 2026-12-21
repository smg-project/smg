use super::*;
use crate::{
    engine::sticky_sessions::{DecodeVerdict, SessionSides},
    policies::round_robin::RoundRobin,
};

#[test]
fn a_pairs_prefill_pool_with_no_usable_worker_sheds_at_the_stage_behind_the_veto() {
    let none: (&[u32], &[u32]) = (&[], &[]);
    let side = pairs_side_shed(Box::new(NotOverloaded), [over(0, 1), over(1, 2)], none);
    assert_eq!(side, ((ShedReason::NoEndpoints, "refuses"), 5));
}

#[test]
fn a_pairs_decode_side_over_on_every_worker_goes_to_the_fewest_in_flight() {
    let engine = pair_engine(false);
    let prefills = [classed(free(0, 0), 2), classed(free(1, 0), 1)];
    let mut decodes = [over(0, 3), over(1, 1), over(2, 2)].map(|worker| classed(worker, 1));
    let decision = decide_pair(&engine, &prefills, &decodes);
    assert_eq!(pair_of(&decision), (1, 1));
    assert_eq!(decision.trace().lifted, LiftedVeto::Overload);
    decodes[1].health.stalled = true;
    let decision = decide_pair(&engine, &prefills, &decodes);
    assert_eq!(pair_of(&decision), (1, 2));
    assert_eq!(decision.trace().lifted, LiftedVeto::Overload);
}

#[test]
fn a_binding_that_sheds_sheds_a_pairs_decode_side_over_on_every_worker() {
    let (prefills, decodes) = ([classed(free(0, 1), 1)], [classed(over(0, 1), 1)]);
    let decision = decide_pair(&pair_engine(true), &prefills, &decodes);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::Saturated, "not-overloaded")
    );
}

#[test]
fn a_binding_that_sheds_pairs_past_a_decodes_doubt() {
    let prefills = [classed(free(0, 0), 1)];
    let decodes = [classed(over(0, 1), 1), classed(doubted(1, 0), 1)];
    let decision = decide_pair(&pair_engine(true), &prefills, &decodes);
    assert_eq!(pair_of(&decision), (0, 1));
    assert_eq!(decision.trace().lifted, LiftedVeto::Liveness);
}

#[test]
fn a_pairs_first_decision_answers_for_a_decode_pool_over_alone() {
    let engine = pair_engine(false);
    let prefills = [classed(free(0, 0), 1), classed(free(1, 5), 2)];
    let decodes = [
        classed(over(0, 0), 1),
        classed(over(1, 0), 1),
        classed(free(2, 9), 2),
    ];
    let decision = decide_pair(&engine, &prefills, &decodes);
    assert_eq!(pair_of(&decision), (1, 2));
    assert_eq!(decision.trace().lifted, LiftedVeto::None);
    let (idle, busy) = ([classed(free(0, 0), 1)], [classed(over(0, 0), 1)]);
    let suspect = [classed(doubted(0, 0), 1)];
    let (doubt, load) = (LiftedVeto::Liveness, LiftedVeto::Overload);
    for (prefills, decodes, lifted) in [(&idle, &suspect, doubt), (&busy, &idle, load)] {
        let paired = decide_pair(&engine, prefills, decodes);
        assert_eq!((pair_of(&paired), paired.trace().lifted), ((0, 0), lifted));
    }
}

#[test]
fn a_refused_prefill_pool_goes_to_the_pair_its_profiles_pick() {
    let prefills = [
        classed(over(0, 2), 1),
        classed(over(1, 3), 2),
        classed(over(2, 1), 3),
        classed(doubted(3, 0), 3),
    ];
    let decodes = [free(0, 0), free(1, 5), free(2, 4)];
    let decodes = [0, 1, 2].map(|at| classed(decodes[at], at as u32 + 1));
    let steered = decide_pair(&pair_engine(false), &prefills, &decodes);
    assert_eq!(pair_of(&steered), (2, 2));
    let trace = steered.trace();
    assert_eq!((trace.profile, trace.lifted), (0, LiftedVeto::Overload));
    assert_eq!(trace.survivors, Survivors::counted(3));
    let shedding = pair_engine(true);
    let doubted = decide_pair(&shedding, &prefills, &decodes);
    assert_eq!(pair_of(&doubted), (3, 2));
    assert_eq!(doubted.trace().lifted, LiftedVeto::Liveness);
    let refused = decide_pair(&shedding, &prefills[..3], &decodes);
    assert_eq!(shed_of(&refused), (ShedReason::Saturated, "not-overloaded"));
}

#[test]
fn a_free_prefill_no_decode_pairs_with_is_not_of_the_refused_pool() {
    let prefills = [classed(over(0, 1), 1), classed(free(1, 0), 2)];
    let decodes = [classed(free(0, 0), 1), classed(free(1, 0), 2)];
    let same_class = [decodes[0], classed(decodes[1], 1)];
    let (req, pool, cx) = (facts(1), PoolFacts::default(), Constraints::default());
    let decode_cx = Constraints {
        places: Some(&[0]),
        ..cx
    };
    let scratch = &mut Scratch::new();
    for shed in [false, true] {
        let engine = pair_engine(shed);
        for table in [PairTable::default(), PairTable::new(&[1, 2], &[1, 2])] {
            for (rows, both_pair) in [
                (&decodes[..], true),
                (&decodes[..1], false),
                (&same_class[..], false),
            ] {
                let pools = PairPools {
                    prefills: &prefills,
                    decodes: rows,
                    table,
                    ..PairPools::default()
                };
                let decision = engine.decide_pair(&req, &pool, pools, &cx, &decode_cx, scratch);
                if both_pair {
                    let miss = (ShedReason::NoEndpoints, PARTNERED);
                    assert_eq!(sided(&decision), (miss, Some(PairSide::Decode)));
                } else if shed {
                    let over = (ShedReason::Saturated, NotOverloaded.name());
                    assert_eq!(sided(&decision), (over, Some(PairSide::Prefill)));
                } else {
                    assert_eq!(pair_of(&decision), (0, 0));
                    assert_eq!(decision.trace().lifted, LiftedVeto::Overload);
                }
            }
        }
    }
}

#[test]
fn a_pairs_default_keeps_to_each_sides_places() {
    let engine = pair_engine(false);
    let held = |prefills: &[Candidate], decodes: &[Candidate], places: [Option<&[u32]>; 2]| {
        let pools = PairPools {
            prefills,
            decodes,
            ..PairPools::default()
        };
        let [cx, decode_cx] = places.map(|places| Constraints {
            places,
            ..Constraints::default()
        });
        let (req, pool, scratch) = (facts(1), PoolFacts::default(), &mut Scratch::new());
        let paired = engine.decide_pair(&req, &pool, pools, &cx, &decode_cx, scratch);
        let lifted = paired.trace().lifted;
        let pair = paired.pick().map(|_| (pair_of(&paired), lifted));
        pair.ok_or_else(|| shed_of(&paired))
    };
    let (first, every): (Option<&[u32]>, Option<&[u32]>) = (Some(&[0]), None);
    let prefills = [classed(over(0, 1), 1), classed(free(1, 0), 1)];
    let pair = held(&prefills, &[classed(free(0, 0), 1)], [first, every]);
    assert_eq!(pair, Ok(((0, 0), LiftedVeto::Overload)));
    let decodes = [classed(doubted(0, 1), 1), classed(free(1, 0), 1)];
    let pair = held(&[classed(free(0, 0), 1)], &decodes, [every, first]);
    assert_eq!(pair, Ok(((0, 0), LiftedVeto::Liveness)));
    let prefills = [classed(over(0, 1), 1), classed(free(1, 0), 2)];
    let decodes = [classed(free(0, 0), 1), classed(free(1, 0), 2)];
    let refused = held(&prefills, &decodes, [every, first]);
    assert_eq!(refused, Err((ShedReason::NoEndpoints, "partnered")));
}

#[test]
fn a_pool_doubted_on_every_worker_pairs_by_load() {
    let mut suspect = [doubted(0, 2), doubted(1, 1), doubted(2, 0)];
    suspect[2].health.breaker_open = true;
    let suspect = suspect.map(|worker| classed(worker, 1));
    let idle = [classed(free(0, 0), 1)];
    let pools = [
        (&suspect[..], &idle[..], (1, 0)),
        (&idle[..], &suspect[..], (0, 1)),
    ];
    for shed in [false, true] {
        for (prefills, decodes, pair) in pools {
            let paired = decide_pair(&pair_engine(shed), prefills, decodes);
            assert_eq!(pair_of(&paired), pair, "shedding: {shed}");
            assert_eq!(paired.trace().lifted, LiftedVeto::Liveness);
        }
    }
}

#[test]
fn a_prefill_slot_stays_required_when_capacity_lifts_overload() {
    let filters: Vec<Box<dyn Filter>> = vec![Box::new(Healthy), Box::new(HasCapacity)];
    let engine = pair_engine_of(false, [filters, vetoes()]);
    let mut prefill = classed(over(0, 1), 1);
    let decodes = [classed(free(0, 0), 1)];
    prefill.has_capacity = true;
    let paired = decide_pair(&engine, &[prefill], &decodes);
    assert_eq!(pair_of(&paired), (0, 0));
    assert_eq!(paired.trace().lifted, LiftedVeto::Overload);
    prefill.has_capacity = false;
    let full = decide_pair(&engine, &[prefill], &decodes);
    assert_eq!(shed_of(&full), (ShedReason::NoEndpoints, "has-capacity"));
}

#[test]
fn the_admission_limit_has_the_last_word_on_a_pairs_default() {
    let mut filters = vetoes();
    filters.push(Box::new(HasCapacity));
    let engine = pair_engine_of(false, [filters, vetoes()]);
    let room = |mut worker: Candidate| {
        worker.has_capacity = true;
        classed(worker, 1)
    };
    let decodes = [classed(free(0, 0), 1)];
    let full = (
        (ShedReason::NoEndpoints, "has-capacity"),
        Some(PairSide::Prefill),
    );
    for vetoed in [over(1, 0), doubted(1, 0)] {
        let prefills = [classed(free(0, 4), 1), room(vetoed)];
        assert_eq!(sided(&decide_pair(&engine, &prefills, &decodes)), full);
    }
    let busy = [classed(over(0, 0), 1)];
    let prefills = [classed(free(0, 4), 1), room(over(1, 0))];
    assert_eq!(sided(&decide_pair(&engine, &prefills, &busy)), full);
    let busier = room(over(1, 5));
    let limited = decide_pair(&engine, &[classed(over(0, 4), 1), busier], &decodes);
    assert_eq!(pair_of(&limited), (1, 0));
    let both_full = [classed(over(0, 4), 1), classed(over(1, 5), 1)];
    let refused = decide_pair(&engine, &both_full, &decodes);
    assert_eq!(sided(&refused), full);
    assert_eq!(refused.trace().lifted, LiftedVeto::None);
    let paired = decide_pair(&engine, &[room(over(0, 4)), busier], &decodes);
    assert_eq!(pair_of(&paired), (0, 0));
    let mut both = [vetoes(), vetoes()];
    for side in &mut both {
        side.push(Box::new(HasCapacity));
    }
    let both_limited = pair_engine_of(false, both);
    let alone = [room(over(0, 4))];
    let refused = decide_pair(&both_limited, &alone, &decodes);
    assert_eq!(shed_of(&refused), (ShedReason::NoEndpoints, PARTNERED));
    let at_limit = [classed(over(0, 4), 1)];
    let refused = decide_pair(&both_limited, &at_limit, &decodes);
    assert_eq!(shed_of(&refused), (ShedReason::NoEndpoints, PARTNERED));
}

#[test]
fn a_pairs_shed_with_no_endpoint_is_named_by_the_first_worker_with_room() {
    let shedding = pair_engine_of(true, [vetoes(), vetoes()]);
    let prefills = [classed(free(0, 0), 1)];
    let said = |engine: &Engine, prefills: &[Candidate], decodes: &[Candidate]| {
        shed_of(&decide_pair(engine, prefills, decodes))
    };
    let (doubt, apart) = (
        (ShedReason::NoEndpoints, "healthy"),
        (ShedReason::NoEndpoints, PARTNERED),
    );
    let partner = classed(over(0, 0), 1);
    let decodes = [partner, classed(doubted(1, 0), 2), classed(free(2, 0), 2)];
    assert_eq!(said(&shedding, &prefills, &decodes), doubt);
    let decodes = [partner, classed(free(1, 0), 2), classed(doubted(2, 0), 2)];
    assert_eq!(said(&shedding, &prefills, &decodes), apart);
    let mut filters = vetoes();
    filters.push(Box::new(HasCapacity));
    let limited = pair_engine_of(true, [vetoes(), filters]);
    let decodes = [partner, classed(doubted(1, 0), 2)];
    assert_eq!(said(&limited, &prefills, &decodes), doubt);
    let decodes = [partner, classed(free(1, 0), 2)];
    assert_eq!(said(&limited, &prefills, &decodes), apart);
    let mut slotted = partner;
    slotted.has_capacity = true;
    for at in [0, 1] {
        let mut listed = vetoes();
        listed.insert(at, Box::new(HasCapacity));
        let limit_at = pair_engine_of(true, [vetoes(), listed]);
        let decodes = [slotted, classed(free(1, 0), 2)];
        assert_eq!(said(&limit_at, &prefills, &decodes), apart, "{at}");
    }
    let full = (ShedReason::NoEndpoints, "has-capacity");
    let decodes = [classed(free(0, 0), 1)];
    let at_limit = decide_pair(&limited, &prefills, &decodes);
    assert_eq!(sided(&at_limit), (full, Some(PairSide::Decode)));
    let decodes = [slotted, classed(free(1, 0), 1)];
    let at_limit = decide_pair(&limited, &prefills, &decodes);
    assert_eq!(sided(&at_limit), (full, Some(PairSide::Decode)));
    let mut twice = vetoes();
    twice.push(Box::new(Refuses(Arc::default())));
    let refused_twice = pair_engine_of(true, [vetoes(), twice]);
    let decodes = [partner, classed(doubted(1, 0), 2)];
    assert_eq!(said(&refused_twice, &prefills, &decodes), doubt);
    let turned: Vec<Box<dyn Filter>> = vec![
        Box::new(NotOverloaded),
        Box::new(Refuses(Arc::default())),
        Box::new(Healthy),
    ];
    let refuses_first = pair_engine_of(true, [vetoes(), turned]);
    let refused = (ShedReason::NoEndpoints, "refuses");
    let named = decide_pair(&refuses_first, &prefills, &decodes);
    assert_eq!(sided(&named), (refused, Some(PairSide::Decode)));
    let steering = pair_engine_of(false, [vetoes(), vetoes()]);
    let mut down = classed(free(0, 0), 1);
    down.health.healthy = false;
    let prefills = [classed(doubted_over(0, 0), 1), classed(over(1, 0), 1)];
    assert_eq!(said(&steering, &prefills, &[down]), doubt);
    let prefills = [classed(over(0, 0), 1), classed(doubted_over(1, 0), 1)];
    assert_eq!(said(&steering, &prefills, &[down]), apart);
}

fn decide_first(engine: &Engine, prefills: &[Candidate], decodes: &[Candidate]) -> Decision {
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let pools = first_pools(prefills, decodes);
    engine.decide_pair(&facts(1), &pool, pools, &cx, &cx, &mut Scratch::new())
}

#[test]
fn a_pair_is_made_among_first_partners_while_one_is_open() {
    let mut filters = vetoes();
    filters.push(Box::new(HasCapacity));
    let engine = pair_engine_of(false, [filters, vetoes()]);
    let room = |mut worker: Candidate, class: u32| {
        worker.has_capacity = true;
        classed(worker, class)
    };
    let decodes = [classed(free(0, 0), 2), classed(free(1, 0), 1)];
    let prefills = [room(free(0, 0), 2), room(free(1, 0), 1)];
    assert_eq!(pair_of(&decide_first(&engine, &prefills, &decodes)), (1, 1));
    let (req, pool, cx) = (facts(1), PoolFacts::default(), Constraints::default());
    let (pools, scratch) = (first_pools(&prefills, &decodes), &mut Scratch::new());
    let plain = PairPools {
        first: FirstPartners::default(),
        ..pools
    };
    let unordered = engine.decide_pair(&req, &pool, plain, &cx, &cx, scratch);
    assert_eq!(pair_of(&unordered), (0, 1));
    let turned = [classed(free(0, 0), 1), classed(free(1, 0), 2)];
    let pools = first_pools(&prefills, &turned);
    let live = engine.decide_pair(&req, &pool, pools, &cx, &cx, scratch);
    assert_eq!(pair_of(&live), (1, 0));
    let pick = live.pick().expect("a pair");
    for (side, shown) in [(PairSide::Prefill, 1), (PairSide::Decode, 0)] {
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
        assert_eq!(
            twin.map(|shadow| order(&shadow)[0]),
            Some(shown),
            "{side:?}"
        );
    }
    let bare = PairPools {
        table: PairTable::default(),
        ..first_pools(&prefills, &decodes)
    };
    let numbered = engine.decide_pair(&req, &pool, bare, &cx, &cx, scratch);
    assert_eq!(pair_of(&numbered), (0, 0));
    let full = [room(free(0, 0), 2), classed(free(1, 0), 1)];
    let limit = (ShedReason::NoEndpoints, "has-capacity");
    assert_eq!(
        sided(&decide_first(&engine, &full, &decodes)),
        (limit, Some(PairSide::Prefill))
    );
    let mut down = free(1, 0);
    down.health.healthy = false;
    for refused in [over(1, 0), down] {
        for prefill in [room(refused, 1), classed(refused, 1)] {
            let next = decide_first(&engine, &[room(free(0, 0), 2), prefill], &decodes);
            assert_eq!(pair_of(&next).0, 0);
        }
    }
    let closed = [classed(free(0, 0), 2), classed(over(1, 0), 1)];
    let alone = [classed(free(0, 0), 2), room(free(1, 0), 1)];
    assert_eq!(pair_of(&decide_first(&engine, &alone, &closed)), (1, 0));
}

#[test]
fn a_first_pairs_decode_is_a_first_partner_under_the_rule() {
    let engine = pair_engine(false);
    let prefills = [classed(free(0, 0), 2), classed(free(1, 0), 1)];
    let busy = [classed(over(0, 0), 2), classed(over(1, 5), 1)];
    let steered = decide_first(&engine, &prefills, &busy);
    assert_eq!(pair_of(&steered), (1, 1));
    assert_eq!(steered.trace().lifted, LiftedVeto::Overload);
    let refused = [classed(over(0, 5), 2), classed(over(1, 0), 1)];
    let decodes = [classed(free(0, 0), 2), classed(free(1, 3), 1)];
    let paired = decide_first(&engine, &refused, &decodes);
    assert_eq!(pair_of(&paired), (1, 0));
    assert_eq!(paired.trace().lifted, LiftedVeto::Overload);
}

#[test]
fn a_decode_asked_again_is_a_first_partner_while_one_is_open() {
    let engine = pair_engine(false);
    let prefills = [classed(free(0, 0), 2), classed(free(1, 0), 1)];
    let asked = |held: usize, decodes: &[Candidate]| {
        let (pool, cx) = (PoolFacts::default(), Constraints::default());
        let (pools, id) = (
            first_pools(&prefills, decodes),
            (prefills[held].id, prefills[held].position),
        );
        engine.decide_decode(&facts(1), &pool, pools, id, None, &cx, &mut Scratch::new())
    };
    let open = [classed(free(0, 0), 2), classed(free(1, 0), 1)];
    assert_eq!(pair_of(&asked(1, &open)), (1, 1));
    let busy = [classed(free(0, 0), 2), classed(over(1, 0), 1)];
    let other = asked(1, &busy);
    assert_eq!(pair_of(&other), (1, 0));
    assert_eq!(other.trace().lifted, LiftedVeto::None);
    let over_all = [classed(over(0, 0), 2), classed(over(1, 5), 1)];
    let steered = asked(1, &over_all);
    assert_eq!(pair_of(&steered), (1, 1));
    assert_eq!(steered.trace().lifted, LiftedVeto::Overload);
    let mut down = over(1, 5);
    down.health.healthy = false;
    let steered = asked(1, &[classed(over(0, 0), 2), classed(down, 1)]);
    assert_eq!(pair_of(&steered), (1, 0));
    let steered = asked(0, &over_all);
    assert_eq!(pair_of(&steered), (0, 0));
    assert_eq!(steered.trace().lifted, LiftedVeto::Overload);
    let turned = [classed(free(0, 0), 1), classed(free(1, 0), 2)];
    let (req, pool, cx) = (facts(1), PoolFacts::default(), Constraints::default());
    for (decodes, first) in [(&open, 1), (&turned, 0)] {
        let (pools, held) = (
            first_pools(&prefills, decodes),
            (prefills[1].id, prefills[1].position),
        );
        let scratch = &mut Scratch::new();
        let again = engine.decide_decode(&req, &pool, pools, held, None, &cx, scratch);
        assert_eq!(pair_of(&again), (1, first));
        let later =
            engine.shadow_decode_later(0, &req, &pool, pools, held, None, &cx, scratch, &|_| None);
        assert_eq!(later.map(|shadow| order(&shadow)[0]), Some(first));
    }
}

#[cfg(debug_assertions)]
fn stray_pools<'a>(prefills: &'a [Candidate], decodes: &'a [Candidate]) -> PairPools<'a> {
    PairPools {
        prefills,
        decodes,
        table: PairTable::new(&[1], &[1]),
        first: FirstPartners::new(&[1], &[2]),
        ..PairPools::default()
    }
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "the first partners do not stand within the pair table: Err(NoPartner)")]
fn first_partners_outside_the_table_stop_a_debug_build_at_a_pairs_decision() {
    let engine = pair_engine(false);
    let (prefills, decodes) = ([classed(free(0, 0), 1)], [classed(free(0, 0), 1)]);
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let pools = stray_pools(&prefills, &decodes);
    let pair = engine.decide_pair(&facts(1), &pool, pools, &cx, &cx, &mut Scratch::new());
    panic!("first partners outside the table answered {pair:?}");
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "the first partners do not stand within the pair table: Err(NoPartner)")]
fn first_partners_outside_the_table_stop_a_debug_build_at_a_decode_asked_again() {
    let engine = pair_engine(false);
    let (prefills, decodes) = ([classed(free(0, 0), 1)], [classed(free(0, 0), 1)]);
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let (pools, held) = (
        stray_pools(&prefills, &decodes),
        (prefills[0].id, prefills[0].position),
    );
    let scratch = &mut Scratch::new();
    let again = engine.decide_decode(&facts(1), &pool, pools, held, None, &cx, scratch);
    panic!("first partners outside the table answered {again:?}");
}

#[test]
fn a_pairs_default_asks_no_soft_filter() {
    let mut roomed = vetoes();
    roomed.push(Box::new(HasRoom));
    let engine = pair_engine_of(false, [vetoes(), roomed]);
    let paired = decide_pair(
        &engine,
        &[classed(over(0, 1), 1)],
        &[classed(free(0, 0), 1)],
    );
    assert_eq!(pair_of(&paired), (0, 0));
    assert_eq!(paired.trace().lifted, LiftedVeto::Overload);
}

#[test]
fn a_pairs_default_steers_each_side_by_its_own_facts() {
    let (engine, alone) = (pair_engine(false), by_load(false));
    let prefills = [classed(over(0, 2), 1), classed(over(1, 2), 1)];
    let decodes = [classed(over(0, 3), 1), classed(over(1, 3), 1)];
    let first = |seed: u64, pool: &[Candidate]| order(&decide(&alone, &facts(seed), pool))[0];
    let mut parted = 0;
    for seed in 1..=64 {
        let pools = PairPools {
            prefills: &prefills,
            decodes: &decodes,
            ..PairPools::default()
        };
        let (pool, cx) = (PoolFacts::default(), Constraints::default());
        let scratch = &mut Scratch::new();
        let paired = engine.decide_pair(&facts(seed), &pool, pools, &cx, &cx, scratch);
        let own = crate::Draw::new(seed).next_u64();
        let drawn = (first(seed, &prefills), first(own, &decodes));
        assert_eq!(pair_of(&paired), drawn, "seed {seed}");
        assert_eq!(paired.trace().seed, seed);
        assert_eq!(paired.trace().made_under(), Some(0));
        parted += u32::from(first(seed, &decodes) != drawn.1);
    }
    assert!(parted > 0, "the two sides drew alike under every seed");
}

#[test]
fn a_free_decode_keeps_its_pool_from_the_rule() {
    let engine = pair_engine(false);
    let refused = |prefills: &[Candidate], decodes: &[Candidate]| {
        shed_of(&decide_pair(&engine, prefills, decodes))
    };
    let apart = (ShedReason::NoEndpoints, PARTNERED);
    let outside = [classed(over(0, 0), 1), free(1, 0)];
    assert_eq!(refused(&[classed(free(0, 0), 1)], &outside), apart);
    let mut prefills = [classed(free(0, 0), 1), classed(free(1, 0), 2)];
    prefills[1].health.healthy = false;
    let decodes = [classed(over(0, 0), 1), classed(free(1, 0), 2)];
    assert_eq!(refused(&prefills, &decodes), apart);
}

#[test]
fn a_room_narrows_a_prefills_partners_and_hides_no_prefill() {
    let (mut limit, mut room) = (vetoes(), vetoes());
    limit.push(Box::new(HasCapacity));
    room.push(Box::new(HasRoom));
    let engine = pair_engine_of(false, [limit, room]);
    let placed = |under: usize| {
        let mut prefills = [classed(free(0, 0), 1), classed(free(1, 0), 2)];
        prefills[under].has_capacity = true;
        let mut decodes = [classed(over(0, 0), 1), classed(over(1, 0), 2)];
        decodes[1 - under].has_room = true;
        let decision = decide_pair(&engine, &prefills, &decodes);
        (pair_of(&decision), decision.trace().lifted)
    };
    assert_eq!(placed(0), ((0, 0), LiftedVeto::Overload));
    assert_eq!(placed(1), ((1, 1), LiftedVeto::Overload));
    let mut prefill = classed(free(0, 0), 1);
    prefill.has_capacity = true;
    let mut partners = [classed(over(0, 0), 1), classed(over(1, 3), 1)];
    partners[1].has_room = true;
    let decision = decide_pair(&engine, &[prefill], &partners);
    assert_eq!(pair_of(&decision), (0, 1));
}

fn partners(in_flight: [u32; 3]) -> ([Candidate; 3], [WorkerId; 3]) {
    let mut decodes = [0, 1, 2].map(|at| classed(over(at, in_flight[at as usize]), 1));
    for decode in &mut decodes {
        decode.id = WorkerId(200 + u64::from(decode.position));
    }
    (decodes, decodes.map(|decode| decode.id))
}

fn given(
    engine: &Engine,
    decodes: &[Candidate],
    tried: &[WorkerId],
    gone: &[WorkerId],
) -> Vec<u32> {
    let prefills = [classed(free(0, 0), 1)];
    let pools = PairPools {
        prefills: &prefills,
        decodes,
        ..PairPools::default()
    };
    let req = RequestFacts {
        tried,
        attempt: u8::from(!tried.is_empty()),
        ..facts(1)
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let reached = Constraints {
        excluded: gone,
        ..Constraints::default()
    };
    let first = engine.decide_pair(&req, &pool, pools, &cx, &reached, &mut Scratch::new());
    let (held, fresh) = ((prefills[0].id, prefills[0].position), &mut Scratch::new());
    let again = engine.decide_decode(&req, &pool, pools, held, None, &reached, fresh);
    let named = |decision: &Decision| {
        assert_eq!(decision.trace().lifted, LiftedVeto::Overload);
        let targets = decision.pick().expect("a pick").targets.iter();
        let decodes = targets.map(|target| target.pair.expect("a pair").decode_position);
        decodes.collect::<Vec<_>>()
    };
    assert_eq!(named(&first), named(&again));
    named(&first)
}

#[test]
fn a_tried_decode_still_opens_its_prefill() {
    #[derive(Debug)]
    struct Untried;
    impl Filter for Untried {
        fn name(&self) -> &'static str {
            "untried"
        }
        fn keep(&self, req: &RequestFacts<'_>, row: &Candidate, _: &Constraints<'_>) -> bool {
            !req.tried.contains(&row.id)
        }
    }
    let mut reads_tried = vetoes();
    reads_tried.push(Box::new(Untried));
    let engine = pair_engine_of(false, [vetoes(), reads_tried]);
    let (prefills, mut decodes) = ([classed(free(0, 0), 1)], [classed(over(0, 1), 1)]);
    decodes[0].id = WorkerId(200);
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        ..PairPools::default()
    };
    let tried = [decodes[0].id];
    let req = RequestFacts {
        tried: &tried,
        ..facts(1)
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let decision = engine.decide_pair(&req, &pool, pools, &cx, &cx, &mut Scratch::new());
    assert_eq!(pair_of(&decision), (0, 0));
    assert_eq!(decision.trace().lifted, LiftedVeto::Overload);
    let mut idle = decodes;
    idle[0].health.overloaded = false;
    let pools = PairPools {
        decodes: &idle,
        ..pools
    };
    let decision = engine.decide_pair(&req, &pool, pools, &cx, &cx, &mut Scratch::new());
    assert_eq!(shed_of(&decision), (ShedReason::NoEndpoints, "untried"));
    let (decodes, ids) = partners([0, 1, 2]);
    let mut listed = vetoes();
    listed.push(Box::new(Untried));
    listed.push(Box::new(NotTried));
    let listed = pair_engine_of(false, [vetoes(), listed]);
    assert_eq!(given(&listed, &decodes, &ids[..2], &ids[2..]), [0, 1]);
    let gone = [ids[0], ids[2]];
    assert_eq!(given(&engine, &decodes, &ids[..1], &gone), [1, 2]);
    assert_eq!(given(&engine, &decodes, &ids[..1], &ids[1..2]), [1, 2]);
}

#[test]
fn a_retry_keeps_to_the_untried_partners_while_one_is_left() {
    let mut reads_tried = vetoes();
    reads_tried.push(Box::new(HasRoom));
    reads_tried.push(Box::new(NotTried));
    let engine = pair_engine_of(false, [vetoes(), reads_tried]);
    let (decodes, ids) = partners([0, 2, 1]);
    let mut roomy = decodes;
    roomy[0].has_room = true;
    assert_eq!(given(&engine, &decodes, &[], &[]), [0, 2, 1]);
    assert_eq!(given(&engine, &decodes, &ids, &[]), [0, 2, 1]);
    assert_eq!(given(&engine, &decodes, &ids[1..], &ids[..1]), [2, 1]);
    assert_eq!(given(&engine, &roomy, &ids[..1], &[]), [0]);
    assert_eq!(given(&engine, &decodes, &ids[..1], &[]), [2, 1]);
    assert_eq!(given(&engine, &decodes, &ids[..2], &[]), [2]);
    let mut reversed = vetoes();
    reversed.push(Box::new(NotTried));
    reversed.push(Box::new(HasRoom));
    let reversed = pair_engine_of(false, [vetoes(), reversed]);
    assert_eq!(given(&reversed, &roomy, &ids[1..], &ids[..1]), [2, 1]);
    assert_eq!(given(&engine, &roomy, &ids[1..], &ids[..1]), [0]);
}

#[test]
fn a_hosts_filter_that_keeps_a_tried_partner_stands_on_a_retry() {
    #[derive(Debug)]
    struct Again;
    impl Filter for Again {
        fn name(&self) -> &'static str {
            "again"
        }
        fn keep(&self, req: &RequestFacts<'_>, row: &Candidate, _: &Constraints<'_>) -> bool {
            req.tried.is_empty() || req.tried.contains(&row.id)
        }
    }
    let mut sticky = vetoes();
    sticky.push(Box::new(Again));
    let engine = pair_engine_of(false, [vetoes(), sticky]);
    let (decodes, ids) = partners([0, 1, 2]);
    assert_eq!(given(&engine, &decodes, &[], &[]), [0, 1, 2]);
    assert_eq!(given(&engine, &decodes, &ids[2..], &[]), [2]);
}

#[test]
fn a_decode_asked_for_a_held_prefill_is_put_to_the_rule() {
    let prefills = [classed(free(0, 0), 1)];
    let asked = |engine: &Engine, decodes: &[Candidate]| {
        let pools = PairPools {
            prefills: &prefills,
            decodes,
            ..PairPools::default()
        };
        engine.decide_decode(
            &facts(1),
            &PoolFacts::default(),
            pools,
            (prefills[0].id, prefills[0].position),
            None,
            &Constraints::default(),
            &mut Scratch::new(),
        )
    };
    let busy = [over(0, 2), over(1, 1)].map(|worker| classed(worker, 1));
    let steered = asked(&pair_engine(false), &busy);
    assert_eq!(pair_of(&steered), (0, 1));
    assert_eq!(steered.trace().lifted, LiftedVeto::Overload);
    assert_eq!(
        shed_of(&asked(&pair_engine(true), &busy)),
        (ShedReason::Saturated, "not-overloaded")
    );
    let count = Arc::new(AtomicUsize::new(0));
    let mut refused = vetoes();
    refused.push(Box::new(Refuses(Arc::clone(&count))));
    let shed = asked(&pair_engine_of(false, [vetoes(), refused]), &busy);
    assert_eq!(shed_of(&shed), (ShedReason::NoEndpoints, "refuses"));
    assert_eq!(count.load(Ordering::Relaxed), busy.len());
    let mut suspect = [doubted(0, 2), doubted(1, 1), doubted(2, 0)];
    suspect[2].health.breaker_open = true;
    let suspect = suspect.map(|worker| classed(worker, 1));
    for shed in [false, true] {
        let steered = asked(&pair_engine(shed), &suspect);
        assert_eq!(pair_of(&steered), (0, 1), "shedding: {shed}");
        assert_eq!(steered.trace().lifted, LiftedVeto::Liveness);
    }
}

#[test]
fn a_held_prefills_partners_over_their_limits_are_saturated() {
    let prefills = [classed(free(0, 0), 1)];
    let saturated = (ShedReason::Saturated, "not-overloaded");
    let full = (ShedReason::NoEndpoints, "has-capacity");
    let healthy = vec![Box::new(Healthy) as Box<dyn Filter>];
    for mut filters in [healthy, vetoes()] {
        filters.push(Box::new(HasCapacity));
        let engine = pair_engine_of(true, [vetoes(), filters]);
        for (slots, class, stalled, masked, expected) in [
            ([true, true], 1, false, false, saturated),
            ([false, false], 1, false, false, full),
            ([true, false], 1, true, false, saturated),
            ([false, true], 1, true, false, saturated),
            ([false, true], 1, false, true, saturated),
            ([false, false], 1, true, false, full),
            ([false, true], 2, true, false, full),
            ([true, false], 2, true, false, saturated),
        ] {
            let mut decodes = [classed(over(0, 2), 1), classed(over(1, 1), class)];
            decodes[0].has_capacity = slots[0];
            decodes[1].has_capacity = slots[1];
            decodes[1].health.stalled = stalled;
            let cx = Constraints {
                stalled: if masked { &[1] } else { &[] },
                ..Constraints::default()
            };
            let pools = PairPools::of(&prefills, &decodes);
            let decision = engine.decide_decode(
                &facts(1),
                &PoolFacts::default(),
                pools,
                (prefills[0].id, prefills[0].position),
                None,
                &cx,
                &mut Scratch::new(),
            );
            assert_eq!(
                sided(&decision),
                (expected, Some(PairSide::Decode)),
                "{slots:?} {class} {stalled} {masked}"
            );
        }
    }
}

#[test]
fn an_overloaded_pair_uses_both_profiles() {
    let holds = Holds {
        holder: 1,
        reads: false,
        weighs: false,
    };
    let engine = pair_engine_holding(false, [vetoes(), vetoes()], [Some(holds), None]);
    let prefills = [classed(over(0, 0), 1), classed(over(1, 5), 1)];
    let decodes = [classed(free(0, 4), 1), classed(free(1, 1), 1)];
    let decision = decide_pair(&engine, &prefills, &decodes);
    assert_eq!(pair_of(&decision), (1, 1));
    assert_eq!(decision.trace().lifted, LiftedVeto::Overload);
}

#[test]
fn a_vetoed_side_needs_only_the_decodes_kept_for_pairing() {
    let engine = pair_engine(false);
    let (req, pool, cx) = (facts(1), PoolFacts::default(), Constraints::default());
    let scratch = &mut Scratch::new();
    for table in [
        PairTable::default(),
        PairTable::new(&[1, 3, 4], &[1, 1, 2, 3]),
    ] {
        for lifted in [LiftedVeto::Overload, LiftedVeto::Liveness] {
            let worker = if lifted == LiftedVeto::Overload {
                over
            } else {
                doubted
            };
            let mut prefills: Vec<_> = (0..32).map(|i| classed(worker(i, 4), 3)).collect();
            let mut decodes: Vec<_> = (0..32).map(|i| classed(free(i, 9), 1)).collect();
            prefills[0] = classed(worker(0, 1), 1);
            prefills[1] = classed(worker(1, u32::from(lifted == LiftedVeto::Liveness)), 2);
            prefills[2] = classed(worker(2, 0), 4);
            decodes[1] = classed(free(1, 2), 2);
            decodes[2] = classed(free(2, 0), 3);
            let pools = PairPools {
                prefills: &prefills,
                decodes: &decodes,
                table,
                ..PairPools::default()
            };
            PAIR_ROW_READS.set(0);
            PARTNER_ROWS.set(0);
            let decision = engine.decide_pair(&req, &pool, pools, &cx, &cx, scratch);
            let reads = PAIR_ROW_READS.get();
            assert_eq!(pair_of(&decision), (1, 1));
            assert_eq!(decision.trace().lifted, lifted);
            assert_eq!(PARTNER_ROWS.get(), 0, "{lifted:?}");
            let bound = 8 * (prefills.len() + decodes.len());
            assert!((1..=bound).contains(&reads), "{lifted:?}: {reads}");

            let decodes: Vec<_> = (0..32).map(|i| classed(worker(i, i), 1)).collect();
            let pools = PairPools {
                prefills: &[classed(free(0, 0), 1)],
                decodes: &decodes,
                table,
                ..PairPools::default()
            };
            PARTNER_ROWS.set(0);
            let decision = engine.decide_pair(&req, &pool, pools, &cx, &cx, scratch);
            assert_eq!(pair_of(&decision), (0, 0));
            assert_eq!(decision.trace().lifted, lifted);
            assert_eq!(PARTNER_ROWS.get(), 0, "decode {lifted:?}");
        }
    }
}

fn pair_engine_picking(
    filters: Vec<Box<dyn Filter>>,
    prefill: Box<dyn Picker>,
    decode: Box<dyn Picker>,
    sessions: Option<SessionRule>,
) -> Engine {
    let side = |name: &str, filters, picker| Profile {
        name: name.into(),
        filters,
        scorers: vec![],
        picker,
    };
    Engine::new(
        vec![
            side("prefill", filters, prefill),
            side("decode", vetoes(), decode),
        ],
        vec![Binding {
            model: "*".into(),
            plan: Plan::PdPair,
            profile: 0,
            decode_profile: Some(1),
            shadow: None,
            decode_shadow: None,
            sessions,
        }],
        1,
        Needs::default(),
    )
}

#[test]
fn every_alternate_prefill_starts_with_the_same_usable_decodes() {
    use super::super::{paired_decode, Buffers, Half};

    let profile = Profile {
        name: "decode".into(),
        filters: vetoes(),
        scorers: vec![],
        picker: Box::new(Best),
    };
    let rows = [
        classed(over(0, 0), 1),
        classed(free(1, 3), 1),
        classed(over(2, 1), 2),
    ];
    use crate::engine::framework::{stage_plan::StagePlan, Planned};
    let (req, pool, cx) = (facts(1), PoolFacts::default(), Constraints::default());
    let plan = StagePlan::of(&profile);
    let decode = Half::new(Planned::new(&profile, &plan), 0, &req, &rows, &cx);
    let mut buf = Buffers::default();
    buf.reserve(rows.len());
    for (tier, first) in [(LiftedVeto::Overload, 1), (LiftedVeto::Liveness, 0)] {
        decode.usable(tier, true, &mut buf);
        let attempts = [(1, Some(first)), (3, None), (2, Some(2)), (1, Some(first))];
        for (at, (class, expected)) in attempts.into_iter().enumerate() {
            let answer = paired_decode(&decode, &[class], &pool, &mut buf, at != 0);
            let target = answer.pick().and_then(|pick| pick.targets.first());
            assert_eq!(target.map(|t| t.position), expected, "{tier:?} at {at}");
        }
    }
}

#[test]
fn full_overloaded_prefills_wait_before_a_picker_can_decline_or_turn() {
    let engine = |picker: Box<dyn Picker>| {
        let filters: Vec<Box<dyn Filter>> = vec![Box::new(Healthy), Box::new(HasCapacity)];
        pair_engine_picking(filters, picker, Box::new(Best), None)
    };
    let full = [classed(over(0, 1), 1), classed(over(1, 2), 1)];
    let open = full.map(|row| Candidate {
        has_capacity: true,
        ..row
    });
    let declines = engine(Box::new(pair_shadows::Declines));
    let turns = engine(Box::<RoundRobin>::default());
    let fresh = engine(Box::<RoundRobin>::default());
    for decode in [free(0, 0), over(0, 1)] {
        let decodes = [classed(decode, 1)];
        for picker in [&declines, &turns] {
            let waiting = decide_pair(picker, &full, &decodes);
            assert_eq!(
                sided(&waiting),
                (
                    (ShedReason::NoEndpoints, "has-capacity"),
                    Some(PairSide::Prefill)
                )
            );
            assert_eq!(waiting.trace().lifted, LiftedVeto::None);
        }
        assert_eq!(
            shed_of(&decide_pair(&declines, &open, &decodes)),
            (ShedReason::PolicyDeclined, "declines")
        );
        let next = |engine| pair_of(&decide_pair(engine, &open, &decodes));
        assert_eq!(next(&turns), next(&fresh));
    }
}

#[test]
fn an_overloaded_pair_under_an_assigned_prefill_profile_is_placed() {
    let engine = pair_engine_picking(vetoes(), Box::new(Manual), Box::new(Best), None);
    let prefills = [classed(over(0, 3), 1), classed(over(1, 1), 1)];
    let decodes = [classed(free(0, 4), 1), classed(free(1, 1), 1)];
    let decision = decide_pair(&engine, &prefills, &decodes);
    assert_eq!(
        decision.pick().map(|pick| pick.targets.is_empty()),
        Some(false)
    );
    assert_eq!(pair_of(&decision).0, 1);
    assert_eq!(decision.trace().lifted, LiftedVeto::Overload);
}

#[test]
fn an_overloaded_decode_asked_again_keeps_its_first_decode() {
    let engine = pair_engine_picking(vetoes(), Box::new(Best), Box::<RoundRobin>::default(), None);
    let prefills = [classed(free(0, 0), 1)];
    let decodes = [classed(over(0, 0), 1), classed(over(1, 0), 1)];
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    for named in [0, 1, 1, 0] {
        let pools = PairPools {
            prefills: &prefills,
            decodes: &decodes,
            ..PairPools::default()
        };
        let first = Some((decodes[named].id, decodes[named].dp_rank));
        let held = (prefills[0].id, prefills[0].position);
        let again = engine.decide_decode(
            &facts(1),
            &pool,
            pools,
            held,
            first,
            &cx,
            &mut Scratch::new(),
        );
        assert_eq!(pair_of(&again), (0, named as u32), "named {named}");
        assert_eq!(again.trace().lifted, LiftedVeto::Overload);
    }
}

#[test]
fn a_keyed_pair_takes_the_least_busy_worker_only_on_sides_the_rule_places() {
    let rows = [classed(over(0, 5), 1), classed(over(1, 1), 1)];
    let pools = PairPools {
        prefills: &rows,
        decodes: &rows,
        ..PairPools::default()
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    for (sides, request, expected) in [
        (SessionSides::Any, facts(1), [(0, 0), (1, 1)]),
        (SessionSides::Prefill, keyed("k"), [(1, 0), (1, 1)]),
        (SessionSides::Decode, keyed("k"), [(0, 1), (1, 1)]),
        (SessionSides::Any, keyed("k"), [(1, 1), (1, 1)]),
    ] {
        let rule = SessionRule {
            assignment: Assignment::MinLoad,
            inflight_cap: 0,
            ttl_micros: None,
            sweep_micros: 0,
            recovery: Recovery::Original,
            rule_placed: RulePlaced::Told,
            sides,
        };
        let engine = pair_engine_picking(
            vetoes(),
            Box::<RoundRobin>::default(),
            Box::<RoundRobin>::default(),
            Some(rule),
        );
        let mut pairs = expected.map(|_| {
            let decision =
                engine.decide_pair(&request, &pool, pools, &cx, &cx, &mut Scratch::new());
            let pick = decision.pick().expect("a pair past the overload veto");
            assert_eq!(pick.session_verdict, SessionVerdict::None);
            let first = pick
                .targets
                .first()
                .expect("a target")
                .pair
                .expect("a pair");
            assert_eq!(first.decode_verdict, DecodeVerdict::NONE);
            pair_of(&decision)
        });
        pairs.sort_unstable();
        assert_eq!(pairs, expected, "{sides:?}");
    }
}

#[cfg(feature = "in-process")]
#[test]
fn a_rejected_pair_never_spends_a_live_turn_on_either_side_of_the_overload_veto() {
    let places = [0, 1, 2];
    let cx = Constraints {
        places: Some(&places),
        ..Constraints::default()
    };
    let (request, pool) = (facts(1), PoolFacts::default());
    let rows = |busy: bool| {
        let worker = if busy { over } else { free };
        places.map(|i| classed(worker(i, 0), 1))
    };
    for [prefill, decode] in [[false, false], [false, true], [true, false], [true, true]] {
        let engine = pair_engine_picking(
            vetoes(),
            Box::<RoundRobin>::default(),
            Box::<RoundRobin>::default(),
            None,
        );
        let pools = PairPools {
            prefills: &rows(prefill),
            decodes: &rows(decode),
            ..PairPools::default()
        };
        let mut scratch = Scratch::new();
        let mut counts = [[[0; 3]; 2]; 2];
        for _ in 0..3 {
            for rejected in [false, false, true] {
                scratch.turnless([rejected; 2]);
                let decision = engine.decide_pair(&request, &pool, pools, &cx, &cx, &mut scratch);
                let (p, d) = pair_of(&decision);
                let turns = &mut counts[usize::from(rejected)];
                turns[0][p as usize] += 1;
                turns[1][d as usize] += 1;
            }
        }
        assert_eq!(counts, [[[2; 3]; 2], [[1; 3]; 2]]);
    }
}

#[test]
fn the_pair_fallback_preserves_a_picker_decline_and_names_its_side() {
    let rows = [classed(over(0, 1), 1), classed(over(1, 0), 1)];
    for side in PairSide::BOTH {
        let picker = |which| -> Box<dyn Picker> {
            if side == which {
                Box::new(pair_shadows::Declines)
            } else {
                Box::new(Best)
            }
        };
        let engine = pair_engine_picking(
            vetoes(),
            picker(PairSide::Prefill),
            picker(PairSide::Decode),
            None,
        );
        let decision = decide_pair(&engine, &rows, &rows);
        assert_eq!(
            sided(&decision),
            ((ShedReason::PolicyDeclined, "declines"), Some(side))
        );
    }
}

#[test]
fn a_pair_can_shed_for_overload_only_on_a_side_that_tests_it() {
    let mut down = classed(free(0, 0), 1);
    down.health.healthy = false;
    let mut busy = classed(over(1, 1), 2);
    busy.has_capacity = true;
    let decodes = [down, busy];
    let prefills = [classed(free(0, 0), 1)];
    for (filters, expected) in [
        (
            vec![Box::new(Healthy) as Box<dyn Filter>],
            (ShedReason::NoEndpoints, "healthy"),
        ),
        (vetoes(), (ShedReason::Saturated, "not-overloaded")),
        (
            vec![Box::new(Healthy) as Box<dyn Filter>, Box::new(HasCapacity)],
            (ShedReason::Saturated, "not-overloaded"),
        ),
    ] {
        let engine = pair_engine_of(true, [vetoes(), filters]);
        let decision = decide_pair(&engine, &prefills, &decodes);
        assert_eq!(sided(&decision), (expected, Some(PairSide::Decode)));
    }
}

#[test]
fn pair_recovery_keeps_one_fence_snapshot_across_mid_recovery_removal_and_readmission() {
    use std::time::Instant;

    use crate::{
        engine::framework::{
            stage_plan::{Planned, StagePlan},
            vetoed::{paired, Half},
        },
        stages::RetiredFence,
    };

    #[derive(Debug)]
    struct SwapFence {
        fence: Arc<RetiredFence>,
        old: WorkerId,
        new: WorkerId,
        fired: Arc<AtomicBool>,
    }

    impl Filter for SwapFence {
        fn name(&self) -> &'static str {
            "swap-fence"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            if !self.fired.swap(true, Ordering::AcqRel) {
                self.fence.edit(true, |w| {
                    w.retire(self.old, Instant::now());
                    w.admit(self.new);
                });
            }
            true
        }
    }

    let mut unpaired = classed(free(0, 0), 9);
    unpaired.id = WorkerId(1_001);
    let mut p = classed(free(1, 0), 1);
    p.id = WorkerId(1_002);
    let mut p_over = classed(over(2, 0), 2);
    p_over.id = WorkerId(1_003);
    let prefills = [unpaired, p, p_over];

    let mut d = classed(free(0, 0), 1);
    d.id = WorkerId(2_001);
    let mut d_ok = classed(free(1, 0), 2);
    d_ok.id = WorkerId(2_002);
    let decodes = [d, d_ok];

    let fence = Arc::new(RetiredFence::default());
    fence.retire(d.id, Instant::now());
    let fired = Arc::new(AtomicBool::new(false));

    let prefill_profile = Profile {
        name: "prefill".into(),
        filters: vec![Box::new(Healthy), Box::new(NotOverloaded)],
        scorers: vec![WeightedScorer {
            scorer: Box::new(ConsistentHash::new(None).with_fence(Arc::clone(&fence))),
            weight: 1.0,
        }],
        picker: Box::new(Best),
    };
    let decode_profile = Profile {
        name: "decode".into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(SwapFence {
                fence: Arc::clone(&fence),
                old: p.id,
                new: d.id,
                fired: Arc::clone(&fired),
            }),
        ],
        scorers: vec![WeightedScorer {
            scorer: Box::new(ConsistentHash::new(None).with_fence(Arc::clone(&fence))),
            weight: 1.0,
        }],
        picker: Box::new(Best),
    };
    let prefill_plan = StagePlan::of(&prefill_profile);
    let decode_plan = StagePlan::of(&decode_profile);

    let req = facts(1);
    let pool = PoolFacts::default();
    let cx = Constraints::default();
    let table = PairTable::default();
    let mut scratch = Scratch::new();
    let sides = [
        Half::new(
            Planned::new(&prefill_profile, &prefill_plan),
            0,
            &req,
            &prefills,
            &cx,
        ),
        Half::new(
            Planned::new(&decode_profile, &decode_plan),
            1,
            &req,
            &decodes,
            &cx,
        ),
    ];
    let decision = paired::<false>(sides, &table, true, &pool, &mut scratch);
    assert!(fired.load(Ordering::Acquire), "mid-recovery swap fired");
    let Some(Decision::Pick(pick)) = decision else {
        panic!("mid-recovery P-removed + D-readmitted must not suppress overload steering, got {decision:?}");
    };
    assert_eq!(pick.targets.first().expect("target").id, p_over.id);
    assert_eq!(pick.trace.lifted, LiftedVeto::Overload);
}
