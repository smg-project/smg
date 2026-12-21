use super::*;

#[test]
fn the_decode_asked_again_is_decided_over_the_held_prefills_partners() {
    let pair = decided(2);
    let facts = keyed();
    let issued = issue(pair.spec.engine(), &facts, &pair.decision, LeaseId(9), true);
    let (lease, session) = issued.expect("a pair's lease");
    pair.words();
    let (mut prefills, mut decodes) = lists(1, 2);
    let classes = every(1, 2);
    stamp(
        &mut prefills,
        &mut decodes,
        &classes,
        &Gates(|_| true, |at| at == 1),
    );
    let again = decode_stated(
        pair.spec.engine(),
        &facts,
        (&Constraints::default(), unvetoed(None)),
        &pool(&decodes),
        pools(&prefills, &decodes, &classes),
        &prefill_alone(WorkerId(1)),
        &mut Scratch::default(),
    );
    assert_eq!(picked(&again), (1, 102));
    let engine = pair.spec.engine();
    let decode = issue_decode(engine, engine, &facts, &again, (&lease, None), 9_500);
    let decode = decode.expect("the decode side's lease");
    assert_eq!(
        (decode.id, decode.side, decode.booked, decode.session),
        (LeaseId(9), Side::Decode, WorkerId(102), session)
    );
    assert_eq!(
        decode.issued_micros, 7_000,
        "the lease keeps its first instant"
    );
    assert_eq!(
        pair.words(),
        [("issued", Side::Decode, 102, 0, session, 9_500, 1)]
    );
}

#[test]
fn a_prefill_that_left_its_list_sheds_the_second_ask() {
    let pair = decided(1);
    let (mut prefills, mut decodes) = lists(1, 1);
    let classes = every(1, 1);
    stamp(&mut prefills, &mut decodes, &classes, &OPEN);
    let again = decode_stated(
        pair.spec.engine(),
        &facts(),
        (&Constraints::default(), unvetoed(None)),
        &pool(&decodes),
        pools(&prefills, &decodes, &classes),
        &prefill_alone(WorkerId(5)),
        &mut Scratch::default(),
    );
    match again {
        Decision::Shed(shed) => assert_eq!(shed.emptied_by, "prefill-gone"),
        other => panic!("not shed: {other:?}"),
    }
}

#[test]
fn the_decode_asked_again_is_held_to_the_places_that_partner_its_prefill() {
    let pair = decided(2);
    let (mut prefills, mut decodes) = lists(2, 2);
    let own: Vec<[u32; 1]> = (0..2).map(|at| [at]).collect();
    let classes = PartnerClasses::number(2, own.iter().map(|one| one.as_slice()));
    stamp(&mut prefills, &mut decodes, &classes, &OPEN);
    let free = Constraints::default();
    let again = |seed: u64, places: &[u32]| {
        let facts = RequestFacts { seed, ..facts() };
        decode_stated(
            pair.spec.engine(),
            &facts,
            (&free, unvetoed(Some(places))),
            &pool(&decodes),
            pools(&prefills, &decodes, &classes),
            &prefill_alone(WorkerId(2)),
            &mut Scratch::default(),
        )
    };
    for seed in 0..24 {
        assert_eq!(picked(&again(seed, &[0, 1])), (2, 102), "seed {seed}");
        assert_eq!(picked(&again(seed, &[1])), (2, 102), "seed {seed}");
    }
    let nobody = (ShedReason::NoEndpoints, "partners");
    assert_eq!(shed_for(&again(1, &[0])), nobody);
    assert_eq!(shed_for(&again(1, &[])), nobody);
}

#[test]
fn the_decode_asked_again_keeps_its_first_decode_among_the_places() {
    let host = Host::under(presets("round_robin"), 1, 3);
    for seed in 0..12 {
        let held = first_target(&host.decide(&OPEN, seed, None));
        let named = held.pair.expect("a decode").decode_position;
        let other = (named + 1) % 3;
        let (with, without) = ([named.min(other), named.max(other)], [other]);
        let among = [None, Some(&with[..])];
        let again = host.decide_among(&OPEN, seed, Some(&held), Constraints::default(), among);
        assert_eq!(host.picked(&again).1, named as usize, "seed {seed}");
        let outside = [None, Some(&without[..])];
        let again = host.decide_among(&OPEN, seed, Some(&held), Constraints::default(), outside);
        assert_eq!(host.picked(&again).1, other as usize, "seed {seed}");
    }
}

#[test]
fn the_decode_asked_again_reads_the_hosts_lists_of_its_own_instant() {
    let host = Host::of(2, 2);
    let (sent, chosen) = host.picked(&host.decide(&OPEN, 3, None));
    let held = worker_id(host.prefills[sent].as_ref());
    host.decodes[chosen].set_status(WorkerStatus::NotReady);
    let again = host.decide(&OPEN, 4, Some(held));
    assert_eq!(host.picked(&again), (sent, 1 - chosen));
    match host.decide(&OPEN, 5, Some(WorkerId(held.0 ^ 1))) {
        Decision::Shed(shed) => assert_eq!(shed.emptied_by, "prefill-gone"),
        other => panic!("not shed: {other:?}"),
    }
}

/// A target matches a new registration by ID. A placement requires the original prefill object.
#[test]
fn the_decode_asked_again_by_a_target_alone_finds_a_prefill_registered_again() {
    let first = Host::of(1, 2);
    let held = worker_id(first.prefills[0].as_ref());
    let again = worker(first.prefills[0].url().to_owned(), WorkerType::Prefill);
    assert!(!Arc::ptr_eq(&again, &first.prefills[0]));
    let host = Host::over(hearing(), [again].into(), Arc::clone(&first.decodes));
    let picked = host.decide(&OPEN, 4, Some(held));
    assert_eq!(host.picked(&picked).0, 0);
}

#[derive(Debug, Default)]
struct Asked(RefCell<Vec<usize>>);

impl PairAdmission for Asked {
    fn has_capacity(&self, prefill: usize) -> bool {
        self.0.borrow_mut().push(prefill);
        true
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
}

#[test]
fn the_decode_asked_again_asks_the_limit_of_its_held_prefill_alone() {
    let (host, asked) = (Host::of(3, 2), Asked::default());
    let held = worker_id(host.prefills[1].as_ref());
    let again = host.decide(&asked, 4, Some(held));
    assert_eq!(host.picked(&again).0, 1);
    assert_eq!(asked.0.take(), [1]);
    let written = BUFFERS.with(|buffers| buffers.borrow().rows[0].rows().len());
    assert_eq!(written, 1);
    let gone = host.decide(&asked, 5, Some(WorkerId(held.0 ^ 1)));
    assert_eq!(shed_for(&gone), (ShedReason::NoEndpoints, "prefill-gone"));
    assert_eq!(asked.0.take(), Vec::<usize>::new());
    let written = BUFFERS.with(|buffers| buffers.borrow().rows[0].rows().len());
    assert_eq!(written, 0);
}

#[test]
fn the_decode_asked_again_reads_the_held_prefill_at_its_position() {
    let url = "grpc://prefill-dup:9000".to_owned();
    let prefills: Arc<[Arc<dyn Worker>]> = Arc::from([
        worker(url.clone(), WorkerType::Prefill),
        worker("grpc://prefill-mid:9000".to_owned(), WorkerType::Prefill),
        worker(url, WorkerType::Prefill),
    ]);
    let decodes: Arc<[Arc<dyn Worker>]> = Arc::from([
        worker("grpc://decode-0:9000".to_owned(), WorkerType::Decode),
        worker("grpc://decode-1:9000".to_owned(), WorkerType::Decode),
    ]);
    let host = Host::over(hearing(), prefills, decodes);
    let classes = PartnerClasses::number(2, [&[0u32][..], &[0u32][..], &[1u32][..]]);
    let held = Target {
        position: 2,
        id: worker_id(host.prefills[2].as_ref()),
        ..Target::default()
    };
    let asked = Asked::default();
    let mut request = host.asks(&classes, true);
    let lists = PairLists::of(host.lists[0].lent(), host.lists[1].lent(), &classes, &asked);
    let again = lists.decide(
        &host.engine,
        None,
        Instant::now(),
        &mut request.0,
        Some(&held),
    );
    assert_eq!(host.picked(&again), (2, 1));
    assert_eq!(asked.0.take(), [2]);
    assert_eq!(BUFFERS.with(|b| b.borrow().rows[0].rows().len()), 1);
}

#[test]
fn the_decode_asked_again_handles_duplicate_ids_without_a_full_write() {
    let url = "grpc://prefill-dup:9000".to_owned();
    let prefills: Arc<[Arc<dyn Worker>]> = Arc::from([
        worker(url.clone(), WorkerType::Prefill),
        worker("grpc://prefill-mid:9000".to_owned(), WorkerType::Prefill),
        worker(url, WorkerType::Prefill),
        worker("grpc://prefill-tail:9000".to_owned(), WorkerType::Prefill),
    ]);
    let decodes: Arc<[Arc<dyn Worker>]> = Arc::from([
        worker("grpc://decode-0:9000".to_owned(), WorkerType::Decode),
        worker("grpc://decode-1:9000".to_owned(), WorkerType::Decode),
    ]);
    let host = Host::over(hearing(), prefills, decodes);
    let classes = PartnerClasses::number(2, [&[0u32][..], &[1u32][..], &[1u32][..], &[1u32][..]]);
    let dup_id = worker_id(host.prefills[0].as_ref());
    let stale = Target {
        position: 3,
        id: dup_id,
        ..Target::default()
    };
    let asked = Asked::default();
    let mut request = host.asks(&classes, true);
    let lists = PairLists::of(host.lists[0].lent(), host.lists[1].lent(), &classes, &asked);
    let again = lists.decide(
        &host.engine,
        None,
        Instant::now(),
        &mut request.0,
        Some(&stale),
    );
    assert_eq!(host.picked(&again), (0, 0));
    assert_eq!(asked.0.take(), [0]);
    assert_eq!(BUFFERS.with(|b| b.borrow().rows[0].rows().len()), 1);

    let missing = Target {
        position: 3,
        id: WorkerId(dup_id.0 ^ 1),
        ..Target::default()
    };
    let mut request = host.asks(&classes, true);
    let gone = lists.decide(
        &host.engine,
        None,
        Instant::now(),
        &mut request.0,
        Some(&missing),
    );
    assert_eq!(shed_for(&gone), (ShedReason::NoEndpoints, "prefill-gone"));
    assert_eq!(asked.0.take(), Vec::<usize>::new());
    assert_eq!(BUFFERS.with(|b| b.borrow().rows[0].rows().len()), 0);
}

#[test]
fn the_decode_asked_again_handles_a_stale_prefill_position() {
    let p0 = worker("grpc://prefill-0:9000".to_owned(), WorkerType::Prefill);
    let p1 = worker("grpc://prefill-1:9000".to_owned(), WorkerType::Prefill);
    let p2 = worker("grpc://prefill-2:9000".to_owned(), WorkerType::Prefill);
    let decodes: Arc<[Arc<dyn Worker>]> = Arc::from([
        worker("grpc://decode-0:9000".to_owned(), WorkerType::Decode),
        worker("grpc://decode-1:9000".to_owned(), WorkerType::Decode),
    ]);
    let held_id = worker_id(p1.as_ref());

    let shifted: Arc<[Arc<dyn Worker>]> =
        Arc::from([Arc::clone(&p2), Arc::clone(&p0), Arc::clone(&p1)]);
    let host = Host::over(hearing(), shifted, Arc::clone(&decodes));
    let classes = PartnerClasses::number(2, [&[0u32][..], &[0u32][..], &[1u32][..]]);
    let stale = Target {
        position: 1,
        id: held_id,
        ..Target::default()
    };
    let asked = Asked::default();
    let mut request = host.asks(&classes, true);
    let lists = PairLists::of(host.lists[0].lent(), host.lists[1].lent(), &classes, &asked);
    let again = lists.decide(
        &host.engine,
        None,
        Instant::now(),
        &mut request.0,
        Some(&stale),
    );
    assert_eq!(host.picked(&again), (2, 1));
    assert_eq!(asked.0.take(), [2]);
    assert_eq!(BUFFERS.with(|b| b.borrow().rows[0].rows().len()), 1);

    let shrunk: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p1)]);
    let host = Host::over(hearing(), shrunk, Arc::clone(&decodes));
    let classes = PartnerClasses::number(2, [&[1u32][..]]);
    let mut request = host.asks(&classes, true);
    let lists = PairLists::of(host.lists[0].lent(), host.lists[1].lent(), &classes, &asked);
    let again = lists.decide(
        &host.engine,
        None,
        Instant::now(),
        &mut request.0,
        Some(&stale),
    );
    assert_eq!(host.picked(&again), (0, 1));
    assert_eq!(asked.0.take(), [0]);
    assert_eq!(BUFFERS.with(|b| b.borrow().rows[0].rows().len()), 1);

    // `p1` left while `p2` took slot 1: must shed `prefill-gone` without reading any row.
    let replaced: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0), Arc::clone(&p2)]);
    let host = Host::over(hearing(), replaced, decodes);
    let classes = PartnerClasses::number(2, [&[0u32][..], &[1u32][..]]);
    let mut request = host.asks(&classes, true);
    let lists = PairLists::of(host.lists[0].lent(), host.lists[1].lent(), &classes, &asked);
    let again = lists.decide(
        &host.engine,
        None,
        Instant::now(),
        &mut request.0,
        Some(&stale),
    );
    assert_eq!(shed_for(&again), (ShedReason::NoEndpoints, "prefill-gone"));
    assert_eq!(asked.0.take(), Vec::<usize>::new());
    assert_eq!(BUFFERS.with(|b| b.borrow().rows[0].rows().len()), 0);
}

/// With no decodes, a missing prefill takes precedence over missing partners.
#[test]
fn a_decode_asked_again_over_no_decode_is_not_shed_as_a_prefill_that_left() {
    let shed_under = |host: &Host, held: &Target| match host.decide_held(&OPEN, 4, Some(held)) {
        Decision::Shed(shed) => (shed.reason, shed.emptied_by, shed.side),
        other => panic!("not shed: {other:?}"),
    };
    let host = Host::of(1, 0);
    let held = worker_id(host.prefills[0].as_ref());
    let no_partner = (ShedReason::NoEndpoints, "partners", Some(PairSide::Decode));
    assert_eq!(shed_under(&host, &prefill_alone(held)), no_partner);
    let first = first_target(&Host::of(1, 1).decide(&OPEN, 3, None));
    assert_eq!((first.id, first.pair.is_some()), (held, true));
    assert_eq!(shed_under(&host, &first), no_partner);
    let gone = (
        ShedReason::NoEndpoints,
        "prefill-gone",
        Some(PairSide::Prefill),
    );
    let left = prefill_alone(WorkerId(held.0 ^ 1));
    assert_eq!(shed_under(&host, &left), gone);
    assert_eq!(shed_under(&Host::of(0, 1), &prefill_alone(held)), gone);
}

#[test]
fn a_decode_asked_again_over_no_decode_sheds_a_stated_demand_under_its_stage() {
    let pair = decided(1);
    let demanded = Constraints {
        demands: Demands {
            vision: true,
            ..Demands::default()
        },
        ..Constraints::default()
    };
    let shed_under = |prefills: u8, decodes: u8| {
        let classes = every(usize::from(prefills), u32::from(decodes));
        let (mut prefills, mut decodes) = lists(u64::from(prefills), u64::from(decodes));
        stamp(&mut prefills, &mut decodes, &classes, &OPEN);
        let again = decode_stated(
            pair.spec.engine(),
            &facts(),
            (&demanded, unvetoed(None)),
            &pool(&decodes),
            pools(&prefills, &decodes, &classes),
            &prefill_alone(WorkerId(1)),
            &mut Scratch::default(),
        );
        match again {
            Decision::Shed(shed) => (shed.reason, shed.emptied_by),
            other => panic!("not shed: {other:?}"),
        }
    };
    assert_eq!(shed_under(1, 0), (ShedReason::NoEndpoints, WIRES));
    assert_eq!(shed_under(0, 1), (ShedReason::NoEndpoints, "prefill-gone"));
}

#[test]
fn a_decode_asked_again_is_held_to_the_decodes_that_meet_the_demand() {
    let pixels = demanding(Demands {
        vision: true,
        ..Demands::default()
    });
    let host = stating(1, 2, |side, at| FixedFacts {
        vision: (side, at) == (1, 1),
        ..FixedFacts::default()
    });
    let held = prefill_alone(worker_id(host.prefills[0].as_ref()));
    for seed in 0..6 {
        let again = host.decide_among(&OPEN, seed, Some(&held), pixels, [None, None]);
        assert_eq!(host.picked(&again), (0, 1));
    }
    let first = host.decide_among(&OPEN, 0, None, pixels, [None, None]);
    assert_eq!(shed_of(&first), (ShedReason::NoEndpoints, "vision"));
    assert_eq!(side_of(&first), Some(PairSide::Prefill));
    let blind = stating(1, 2, |_, _| FixedFacts::default());
    let held = prefill_alone(worker_id(blind.prefills[0].as_ref()));
    let again = blind.decide_among(&OPEN, 0, Some(&held), pixels, [None, None]);
    assert_eq!(shed_of(&again), (ShedReason::NoEndpoints, "vision"));
    assert_eq!(
        side_of(&again),
        Some(PairSide::Decode),
        "no prefill is judged"
    );
}

#[test]
fn the_decode_asked_again_keeps_its_first_decode_under_round_robin() {
    let host = Host::under(presets("round_robin"), 1, 2);
    let mut sent = [0; 2];
    for seed in 0..8 {
        let held = first_target(&host.decide(&OPEN, seed, None));
        let named = held.pair.expect("a decode").decode_position as usize;
        let again = host.decide_held(&OPEN, seed, Some(&held));
        assert_eq!(host.picked(&again).1, named, "seed {seed}");
        sent[named] += 1;
    }
    assert_eq!(sent, [4; 2]);
    let held = first_target(&host.decide(&OPEN, 8, None));
    let named = held.pair.expect("a decode").decode_position as usize;
    let alone = host.decide(&OPEN, 8, Some(held.id));
    assert_eq!(host.picked(&alone).1, 1 - named, "no decode handed");
    let held = first_target(&host.decide(&OPEN, 9, None));
    let named = held.pair.expect("a decode").decode_position as usize;
    host.decodes[named].set_status(WorkerStatus::NotReady);
    let again = host.decide_held(&OPEN, 9, Some(&held));
    assert_eq!(host.picked(&again).1, 1 - named);
}

#[test]
fn the_guards_decode_call_keeps_its_first_decode() {
    let host = Host::under(presets("round_robin"), 1, 2);
    let classes = every(1, 2);
    let mut sent = [0; 2];
    for _ in 0..4 {
        let (asks, now) = (host.asks(&classes, true), Instant::now());
        let guard = DecisionGuard::decide_under(&host.engine, GatewayId::LOCAL, &asks, now);
        let mut guard = guard.expect("a decision");
        let named = host.picked(guard.decision()).1;
        guard.dispatched(now);
        let again = *guard.decide_decode_under(&asks, now).expect("a decision");
        assert!(!guard.decode_chosen(), "the call picked");
        assert_eq!(host.picked(&again).1, named);
        sent[named] += 1;
    }
    assert_eq!(sent, [2; 2]);
}

#[test]
fn the_guards_decode_call_keeps_the_decode_its_host_took() {
    let host = Host::under(presets("round_robin"), 1, 3);
    let classes = every(1, 3);
    for behind_the_prefill in [false, true] {
        let (asks, now) = (host.asks(&classes, true), Instant::now());
        let guard = DecisionGuard::decide_under(&host.engine, GatewayId::LOCAL, &asks, now);
        let mut guard = guard.expect("a decision");
        let first = host.picked(guard.decision()).1;
        let taken = if behind_the_prefill {
            guard.dispatched(now);
            guard.take_decode(2)
        } else {
            let taken = guard.take(2);
            guard.dispatched(now);
            taken
        };
        let taken = taken.and_then(|target| target.pair);
        let taken = taken.expect("a third target").decode_position as usize;
        assert_ne!(taken, first, "another decode than the first target's");
        let again = *guard.decide_decode_under(&asks, now).expect("a decision");
        assert_eq!(host.picked(&again).1, taken, "{behind_the_prefill}");
    }
}

#[test]
fn a_ranked_decode_is_kept_by_its_rank() {
    let rank = |rank: usize| -> Arc<dyn Worker> {
        let spec = WorkerSpec {
            worker_type: WorkerType::Decode,
            ..WorkerSpec::new("grpc://decode:9000".to_string())
        };
        let worker = <BasicWorkerBuilder>::from_spec(spec)
            .dp_config(rank, 2)
            .health_config(no_health_check())
            .build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker)
    };
    let prefill = worker("grpc://prefill:9000".to_string(), WorkerType::Prefill);
    let ranks = Arc::from(vec![rank(0), rank(1)]);
    let host = Host::over(presets("round_robin"), Arc::from(vec![prefill]), ranks);
    let mut named_ranks = [0; 2];
    for seed in 0..4 {
        let held = first_target(&host.decide(&OPEN, seed, None));
        let named = held.pair.expect("a decode");
        let again = first_target(&host.decide_held(&OPEN, seed, Some(&held)));
        assert_eq!(again.pair, Some(named), "seed {seed}");
        named_ranks[usize::from(named.decode_dp_rank)] += 1;
    }
    assert_eq!(named_ranks, [2; 2], "both ranks are named");
}

#[test]
fn an_excluded_first_decode_is_kept_only_where_it_is_alone() {
    for (decodes, kept) in [(2, false), (1, true)] {
        let host = Host::under(presets("round_robin"), 1, decodes);
        let held = first_target(&host.decide(&OPEN, 0, None));
        let first = held.pair.expect("a decode");
        let excluded = [first.decode_id];
        let again = host.decide_excluding(&OPEN, 0, Some(&held), &excluded);
        let named = first.decode_position as usize;
        assert_eq!(host.picked(&again).1 == named, kept, "{decodes}");
    }
}

#[test]
fn the_decode_asked_again_under_passthrough_is_the_lists_first() {
    let host = Host::under(presets("passthrough"), 1, 3);
    let no_room_ahead = Gates(|_| true, |at| at != 0);
    let held = first_target(&host.decide(&no_room_ahead, 0, None));
    assert_eq!(held.pair.expect("a decode").decode_position, 1);
    let again = host.decide_held(&OPEN, 0, Some(&held));
    assert_eq!(host.picked(&again).1, 0);
    let alone = host.decide(&OPEN, 0, Some(held.id));
    assert_eq!(host.picked(&alone).1, 0, "no decode handed");
}

#[test]
fn a_decode_asked_for_a_prefill_that_left_reads_prefill_gone_whatever_it_states() {
    let pair = decided(2);
    let (mut prefills, mut decodes) = lists(1, 2);
    let classes = every(1, 2);
    stamp(&mut prefills, &mut decodes, &classes, &OPEN);
    let again = |held: u64, cx: &Constraints<'_>, places: Option<&[u32]>| {
        decode_stated(
            pair.spec.engine(),
            &facts(),
            (cx, unvetoed(places)),
            &pool(&decodes),
            pools(&prefills, &decodes, &classes),
            &prefill_alone(WorkerId(held)),
            &mut Scratch::default(),
        )
    };
    let shed_of = |decision: Decision| match decision {
        Decision::Shed(shed) => (shed.reason, shed.emptied_by),
        other => panic!("not shed: {other:?}"),
    };
    let free = Constraints::default();
    let demanded = Constraints {
        demands: Demands {
            vision: true,
            ..Demands::default()
        },
        ..free
    };
    let hinted = Constraints {
        subset_hint: Some(2),
        ..free
    };
    let held_to = Constraints {
        places: Some(&[0]),
        ..free
    };
    let gone = (ShedReason::NoEndpoints, "prefill-gone");
    for (cx, own) in [
        (&demanded, (ShedReason::NoEndpoints, WIRES)),
        (&hinted, (ShedReason::PolicyDeclined, SUBSET_HINT)),
        (&held_to, (ShedReason::PolicyDeclined, single::PLACES)),
    ] {
        assert_eq!(shed_of(again(5, cx, None)), gone);
        assert_eq!(shed_of(again(1, cx, None)), own);
    }
    assert_eq!(shed_of(again(5, &free, Some(&[1]))), gone);
    assert_eq!(picked(&again(1, &free, Some(&[1]))), (1, 102));
}

#[test]
fn a_decode_call_shows_its_profile_the_decode_pools_facts() {
    use crate::engine::framework::DecisionScope;

    #[derive(Debug)]
    struct ObservePool(Arc<Mutex<Vec<(u32, usize)>>>);

    impl Filter for ObservePool {
        fn name(&self) -> &'static str {
            "observe-pool"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }

        fn scope(&self) -> Option<&dyn DecisionScope> {
            Some(self)
        }
    }

    impl DecisionScope for ObservePool {
        fn open(&self, _: &RequestFacts<'_>, rows: &[Candidate], pool: &PoolFacts<'_>) {
            self.0.lock().push((pool.pool_size, rows.len()));
        }

        fn close(&self) {}
    }

    let seen = Arc::new(Mutex::new(Vec::new()));
    let opens = Arc::clone(&seen);
    let mut catalog = StageRegistry::builtin();
    catalog
        .filter("observe-pool", move || {
            Box::new(ObservePool(Arc::clone(&opens)))
        })
        .expect("a free filter name");
    let mut document =
        PolicySpec::pair_presets("least_load", "least_load").expect("the pair presets");
    document
        .profiles
        .get_mut("decode")
        .expect("the decode profile")
        .filter
        .push("observe-pool".into());
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("a valid document");
    let host = Host::under((spec, Arc::default()), 1, 2);
    let classes = every(1, 2);
    let asks = host.asks(&classes, true);
    let now = Instant::now();
    let mut guard = DecisionGuard::decide_under(&host.engine, Default::default(), &asks, now)
        .expect("a pair decision");
    guard.dispatched(now);
    seen.lock().clear();

    let later = guard
        .decide_decode_under(&asks, now)
        .expect("a decode decision");
    assert!(later.pick().is_some(), "{later:?}");
    assert!(!guard.decode_chosen(), "the later call issued its pick");
    assert_eq!(seen.lock().as_slice(), [(2, 2)]);
}

#[test]
fn a_shed_at_the_call_leaves_the_side_chosen() {
    let host = Host::of(1, 1);
    let classes = every(1, 1);
    let mut asks = host.asks(&classes, true);
    let now = Instant::now();
    let local = Default::default();
    let mut guard =
        DecisionGuard::decide_under(&host.engine, local, &asks, now).expect("a pair decision");
    let original = *guard.decision();
    let target = first_target(&original);
    let decode = target.pair.expect("the chosen decode").decode_id;
    let before = *guard.lease().expect("the prefill lease");
    guard.dispatched(now);

    let call = now + Duration::from_millis(1);
    for (hint, reason) in [
        (0, ShedReason::NoEndpoints),
        (1, ShedReason::PolicyDeclined),
    ] {
        asks.0.constraints.subset_hint = Some(hint);

        let held = HeldDecision {
            decision: guard.decision(),
            lease: &before.lease,
            index: 0,
            target: guard.target(),
            decode: HeldDecode {
                session: decode_session(&asks.0.facts),
                tokens: before.lease.tokens,
                chars: before.lease.chars,
                bytes: before.lease.bytes,
                chosen: guard.decode_chosen(),
            },
        };
        let answer = host
            .engine
            .decide_decode_under(local, &asks, &held, call)
            .expect("a decode decision");
        assert_eq!(
            shed_for(&answer.decision),
            (reason, "subset-hint"),
            "hint {hint}"
        );
        assert!(answer.lease.is_none(), "hint {hint}");

        let standing = guard
            .decide_decode_under(&asks, call)
            .expect("the held pick");
        assert_eq!(standing, &original);
        assert_eq!(guard.target(), &target);
        assert!(guard.decode_chosen());
    }

    let after = guard.lease().expect("the held prefill lease");
    assert_eq!((after.lease, after.due), (before.lease, before.due));
    let at = before.lease.issued_micros;
    assert_eq!(
        host.words(),
        [
            ("issued", Side::Prefill, target.id, at),
            ("dispatched", Side::Prefill, target.id, at),
        ]
    );

    guard.dispatched_decode(call);
    assert!(!guard.decode_chosen());
    assert_eq!(
        host.words(),
        [
            ("issued", Side::Decode, decode, at + 1_000),
            ("dispatched", Side::Decode, decode, at),
        ]
    );
}

#[test]
fn a_decode_calls_request_is_made_from_the_document_the_call_decides_under() {
    struct FromDocument<'a> {
        asks: Asks<'a>,
        document: &'a AppliedSpec,
    }

    impl RequestMaker for FromDocument<'_> {
        fn model(&self) -> &str {
            self.asks.model()
        }

        fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w> {
            assert!(
                std::ptr::eq(spec, self.document),
                "the maker receives the deciding document"
            );
            let mut request = self.asks.make(spec);
            request.facts.seed = spec.generation();
            request
        }
    }

    impl LendsLists for FromDocument<'_> {
        fn workers(&self) -> WorkerLists<'_> {
            self.asks.workers()
        }
    }

    let host = Host::of(1, 1);
    let classes = every(1, 1);
    let asks = host.asks(&classes, true);
    let first = leased(&host, &asks, Instant::now());
    let target = first_target(&first.decision);
    let lease = first.lease.expect("the prefill lease").lease;
    let held = HeldDecision {
        decision: &first.decision,
        lease: &lease,
        index: 0,
        target: &target,
        decode: HeldDecode {
            session: first.decode_session,
            tokens: lease.tokens,
            chars: lease.chars,
            bytes: lease.bytes,
            chosen: true,
        },
    };
    let local = Default::default();
    host.engine
        .say(local, &held, dispatched(Side::Prefill, 0), Instant::now());

    let maker = FromDocument {
        asks,
        document: host.engine.standing_spec(),
    };
    let answer = host
        .engine
        .decide_decode_under(local, &maker, &held, Instant::now())
        .expect("a decode decision");
    assert_eq!(
        answer.lease.expect("a decode lease").lease.side,
        Side::Decode
    );
    let trace = answer.decision.trace();
    assert_eq!(
        trace.seed,
        maker.document.generation(),
        "the call uses the seed its maker set"
    );
    assert_eq!(
        trace.generation, trace.seed,
        "the trace names the generation handed to the maker"
    );
}

#[test]
fn the_decode_asked_again_leaves_every_rank_of_the_engine_it_tried() {
    use std::collections::BTreeSet;

    let (prefills, _) = ranked("prefill", WorkerType::Prefill, &[1]);
    let (decodes, decode_engine) = ranked("decode", WorkerType::Decode, &[2, 2]);
    let classes = every(prefills.len(), decodes.len() as u32);
    let held = prefill_alone(worker_id(prefills[0].as_ref()));
    let tried = [worker_id(decodes[1].as_ref())];
    let host = Host::over(hearing(), prefills, decodes);
    let landed = |tried: &[WorkerId]| {
        let mut on_decodes = BTreeSet::new();
        for seed in 0..32 {
            let Asks(mut request, lists, _) = host.asks(&classes, true);
            request.facts.seed = seed;
            request.facts.attempt = 1;
            request.facts.tried = tried;
            let now = Instant::now();
            let again = lists.decide(&host.engine, None, now, &mut request, Some(&held));
            for target in named(&again) {
                let pair = target.pair.expect("a pair");
                on_decodes.insert(decode_engine[pair.decode_position as usize]);
            }
        }
        on_decodes
    };
    assert_eq!(landed(&[]), BTreeSet::from([0, 1]), "nobody tried");
    assert_eq!(
        landed(&tried),
        BTreeSet::from([1]),
        "the tried decode's engine"
    );
}

#[test]
fn decode_again_subtracts_counted_guard_from_sampled_baseline_when_counted_at_sample() {
    use std::collections::HashMap;

    use smg_worker::worker::SchedulerLoadSnapshot;

    let document = PolicySpec::pair_presets("round_robin", "cache_aware").expect("pair presets");
    let spec = AppliedSpec::validate(&document).expect("valid spec");
    let host = Host::under((spec, Arc::default()), 1, 4);
    affinity::index_decodes(&host);
    for w in host.decodes.iter() {
        w.enable_load_timeline();
    }
    let classes = every(1, 4);
    let hashes = [1u64];
    let mut channel = None;
    let feed = TestFeed::attached_to(|loads| channel = loads);
    let rx = channel.expect("attached feed");

    let publish_reports = |sampled_at: Instant| {
        let loads: HashMap<String, WorkerLoadResponse> = host
            .decodes
            .iter()
            .zip([7, 2, 2, 2])
            .map(|(w, running)| {
                (
                    w.url().to_owned(),
                    WorkerLoadResponse {
                        dp_rank_count: 1,
                        sampled_at: Some(sampled_at),
                        loads: vec![SchedulerLoadSnapshot {
                            dp_rank: 0,
                            num_running_reqs: running,
                            sampled_at: Some(sampled_at),
                            ..Default::default()
                        }],
                        ..Default::default()
                    },
                )
            })
            .collect();
        feed.publish_with_workers(&host.decodes, &loads);
        rx.borrow().clone()
    };

    let make_asks = |snap: Option<Arc<LoadSnapshot>>, counted_on_decode: bool| {
        let mut asks = host.asks(&classes, true);
        asks.0.facts.block_hashes = &hashes;
        asks.0.facts.prompt_tokens = 16;
        asks.0.facts.block_size = 16;
        asks.0.constraints.counted_on_decode = counted_on_decode;
        asks.2 = snap;
        asks
    };

    // Case 1: requesting guard is already counted at sampling, then one subsequent arrival lands.
    let t_first = Instant::now();
    let first_asks = make_asks(None, false);
    let mut guard =
        DecisionGuard::decide_under(&host.engine, GatewayId::LOCAL, &first_asks, t_first)
            .expect("first pair decision");
    assert_eq!(host.picked(guard.decision()).1, 0, "holder 0 picked first");
    host.decodes[0].increment_load();
    guard.dispatched(t_first);

    thread::sleep(Duration::from_millis(5));
    let t_sample = Instant::now();
    let snap = publish_reports(t_sample);
    thread::sleep(Duration::from_millis(5));
    host.decodes[0].increment_load();

    let again_asks = make_asks(Some(snap), true);
    let again = guard
        .decide_decode_under(&again_asks, Instant::now())
        .expect("decode_again decision");
    assert_ne!(
        host.picked(again).1,
        0,
        "guard counted at sample + 1 arrival must raise effective load from 7 to 8 and spill"
    );

    // Reset decode 0 load back to 0, then verify converse: sample predating first decision
    // must not subtract the requesting guard from baseline (no double-count of pre-existing request).
    host.decodes[0].decrement_load();
    host.decodes[0].decrement_load();
    host.decodes[0].increment_load();
    thread::sleep(Duration::from_millis(5));
    let t_before = Instant::now();
    let pre_snap = publish_reports(t_before);
    thread::sleep(Duration::from_millis(5));
    let t_second = Instant::now();
    let second_asks = make_asks(Some(Arc::clone(&pre_snap)), false);
    let mut guard2 =
        DecisionGuard::decide_under(&host.engine, GatewayId::LOCAL, &second_asks, t_second)
            .expect("second pair decision");
    assert_eq!(host.picked(guard2.decision()).1, 0, "holder 0 picked at 7");
    host.decodes[0].increment_load();
    guard2.dispatched(t_second);

    let again2_asks = make_asks(Some(pre_snap), true);
    let again2 = guard2
        .decide_decode_under(&again2_asks, Instant::now())
        .expect("converse decode_again decision");
    assert_eq!(
        host.picked(again2).1,
        0,
        "sample before guard creation must keep baseline 1 so holder stays at 7"
    );
}
