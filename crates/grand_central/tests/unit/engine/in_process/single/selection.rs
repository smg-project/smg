//! A plain pick can avoid building the request even when lease events require a whole decision.
//! For first attempts over the full list, round robin shares one counter between both paths.

use super::*;

fn unfiltered(name: &str) -> InProcess {
    let mut document = PolicySpec::preset(name).expect("a built-in preset");
    document.generation = 1;
    for profile in document.profiles.values_mut() {
        profile.filter.clear();
    }
    InProcess::new(AppliedSpec::validate(&document).expect("the document validates"))
}

/// The round-robin preset has no lease listeners, so a plain pick needs no lease ID.
#[test]
fn round_robin_is_one_turn_of_the_list_answered_as_a_place() {
    let engine = preset("round_robin");
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let mut sized = request();
    sized.facts.prompt_tokens = 321;
    sized.facts.session_key = Identity::plain("a-key");
    let asks = Asks::of(sized, Some(&members));
    let mut seen = [0_u32; 4];
    for _ in 0..8 {
        let pick = placed(&engine, &asks);
        assert_eq!(pick.generation, 1);
        seen[pick.place as usize] += 1;
        let id = worker_id(list[pick.place as usize].as_ref());
        let decision = pick.decision(id, 3);
        let named = decision.pick().expect("a pick");
        assert_eq!(named.targets.len(), 1);
        assert!(named.trace.drew_first(), "no pass over the pool ran");
        assert_eq!(named.trace.seed, 0, "no seed was drawn");
        let target = named.targets.first().expect("the target");
        assert_eq!(
            (target.position, target.id, target.dp_rank),
            (pick.place, id, 3)
        );
    }
    assert_eq!(seen, [2; 4], "every worker takes its turn");
    assert_eq!(asks.made.get(), 0, "the pick read no fact of a request");
    assert_eq!(
        engine.leases.0.load(Ordering::Relaxed),
        LeaseId::OWN,
        "no id taken"
    );
}

/// On a nonempty list, even a miss costs one turn, as in classic round robin. If nobody passes,
/// the shortcut returns its turn before the full pass draws one.
#[test]
fn a_request_no_worker_can_take_takes_one_turn_of_its_list() {
    let kinds = [false, true]
        .into_iter()
        .flat_map(|over| (1..=3_u64).map(move |misses| (over, misses)));
    for (workers, (over, misses)) in [1, 4, DRAW_FROM, 64]
        .into_iter()
        .flat_map(|workers| kinds.clone().map(move |kind| (workers, kind)))
    {
        let engine = preset("round_robin");
        let list = pool(workers);
        let members = PublishedList::new(Arc::clone(&list));
        let asks = Asks::of(request(), Some(&members));
        let word = &engine.members_of(members.lent()).rotation.0;
        let first = word.load(Ordering::Relaxed);
        let said = format!(
            "{workers} workers, {misses} requests, every worker over its thresholds: {over}"
        );
        for worker in list.iter() {
            if over {
                worker.set_overloaded(true);
            } else {
                worker.set_status(WorkerStatus::NotReady);
            }
        }
        for _ in 0..misses {
            let answer = decided(&engine, &asks).decision;
            if over {
                let lifted = answer.pick().map(|pick| pick.trace.lifted);
                assert_eq!(lifted, Some(LiftedVeto::Overload), "{said}");
            } else {
                let Decision::Shed(shed) = answer else {
                    panic!("{said}: no worker is ready");
                };
                assert_eq!(shed.emptied_by, "healthy", "{said}");
            }
        }
        assert_eq!(
            word.load(Ordering::Relaxed) - first,
            misses,
            "{said}: a turn a request"
        );
        for worker in list.iter() {
            worker.set_overloaded(false);
            worker.set_status(WorkerStatus::Ready);
        }
        let next: Vec<u64> = (0..4)
            .map(|_| u64::from(placed(&engine, &asks).place))
            .collect();
        let in_turn: Vec<u64> = (0..4)
            .map(|turn| (first + misses + turn) % workers as u64)
            .collect();
        assert_eq!(next, in_turn, "{said}");
    }
}

/// If the first worker fails but the pick's pass finds another, the request keeps its turn.
#[test]
fn a_turn_the_pass_answers_is_not_handed_back() {
    let engine = preset("round_robin");
    let list = pool(3);
    list[1].set_status(WorkerStatus::NotReady);
    let members = PublishedList::new(Arc::clone(&list));
    let asks = Asks::of(request(), Some(&members));
    let word = &engine.members_of(members.lent()).rotation.0;
    let first = word.load(Ordering::Relaxed);
    let places: Vec<u32> = (0..6).map(|_| placed(&engine, &asks).place).collect();
    assert!(places.iter().all(|&place| place != 1), "{places:?}");
    let turns = word.load(Ordering::Relaxed) - first;
    assert_eq!(turns, 6, "a turn a request: {places:?}");
}

/// Random and passthrough take no turns. Neither does round robin on an empty list.
#[test]
fn no_turn_is_handed_back_where_none_was_taken() {
    for name in ["random", "passthrough"] {
        let engine = preset(name);
        let list = pool(4);
        for worker in list.iter() {
            worker.set_status(WorkerStatus::NotReady);
        }
        let members = PublishedList::new(Arc::clone(&list));
        let asks = Asks::of(request(), Some(&members));
        let word = &engine.members_of(members.lent()).rotation.0;
        let before = word.load(Ordering::Relaxed);
        let shed = matches!(decided(&engine, &asks).decision, Decision::Shed(_));
        assert!(shed, "{name}: no worker is ready");
        assert_eq!(word.load(Ordering::Relaxed), before, "{name}");
    }
    let engine = preset("round_robin");
    let members = PublishedList::new(pool(0));
    let asks = Asks::of(request(), Some(&members));
    let word = &engine.members_of(members.lent()).rotation.0;
    let before = word.load(Ordering::Relaxed);
    let shed = matches!(decided(&engine, &asks).decision, Decision::Shed(_));
    assert!(shed, "a list of no worker");
    assert_eq!(word.load(Ordering::Relaxed), before, "a list of no worker");
}

/// The full pass takes no turn for this picker, so even a failed direct pick keeps its turn.
#[derive(Debug)]
struct TurnsAlone;

impl Lifecycle for TurnsAlone {}

impl Picker for TurnsAlone {
    fn name(&self) -> &'static str {
        "turns-alone"
    }

    // A picker that places by itself refuses by no report.
    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn picks_alone(&self) -> bool {
        true
    }

    fn takes_turns(&self) -> bool {
        true
    }

    fn pick_alone(
        &self,
        pool: &PoolWord<'_>,
        keep: &mut dyn FnMut(usize) -> bool,
    ) -> Option<usize> {
        let turn = pool.word.fetch_add(1, Ordering::Relaxed) as usize % pool.rows.max(1);
        keep(turn).then_some(turn)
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
        Random.pick(facts, candidates, kept, scores, band, out);
    }
}

#[test]
fn a_picker_that_draws_no_turn_keeps_the_turn_of_its_pick() {
    let engine = picked_by("turns-alone", || Box::new(TurnsAlone));
    let list = pool(4);
    for worker in list.iter() {
        worker.set_status(WorkerStatus::NotReady);
    }
    let members = PublishedList::new(Arc::clone(&list));
    let asks = Asks::of(request(), Some(&members));
    let word = &engine.members_of(members.lent()).rotation.0;
    let before = word.load(Ordering::Relaxed);
    let shed = matches!(decided(&engine, &asks).decision, Decision::Shed(_));
    assert!(shed, "no worker is ready");
    let turns = word.load(Ordering::Relaxed) - before;
    assert_eq!(turns, 1, "the pick's own turn");
}

/// Classic passthrough chooses the first worker whose routing state is eligible.
#[test]
fn passthrough_is_the_first_admitted_worker_answered_as_a_place() {
    let engine = preset("passthrough");
    for workers in [1, 2, 8, 64] {
        let list = pool(workers);
        let members = PublishedList::new(Arc::clone(&list));
        let asks = Asks::of(request(), Some(&members));
        for refused in 0..workers.min(12) {
            let classic = list.iter().position(|w| w.routing_state().eligible());
            assert_eq!(classic, Some(refused));
            let place = placed(&engine, &asks).place;
            assert_eq!(place as usize, refused, "{workers} workers");
            // The first is refused by its status alone, the others by overload.
            list[refused].set_overloaded(refused > 0);
            list[0].set_status(WorkerStatus::NotReady);
        }
        assert_eq!(asks.made.get(), 0, "the pick read no fact of a request");
        if workers <= 12 {
            // Here fallback lifts overload for otherwise eligible workers. Worker zero stays out.
            match decided(&engine, &asks).decision {
                Decision::Shed(shed) => assert_eq!((workers, shed.emptied_by), (1, "healthy")),
                Decision::Pick(pick) => {
                    assert_eq!(pick.trace.lifted, LiftedVeto::Overload);
                    assert!(pick.targets.iter().all(|target| target.position > 0));
                }
                Decision::Queue(_) => panic!("no queue is planned"),
            }
            assert_eq!(asks.made.get(), 1, "no worker is admitted: made once");
        }
    }
    assert_eq!(
        engine.leases.0.load(Ordering::Relaxed),
        LeaseId::OWN,
        "no id taken"
    );
}

#[test]
fn a_place_picked_under_a_document_that_takes_a_word_is_noted() {
    let (engine, heard) = hearing_as(false, true, EventSet::LEASE);
    let document = engine.spec();
    let place = document.place_for(MODEL, Phase::Single);
    assert!(matches!(place, Place::Alone(_)), "{place:?}");
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let mut sized = request();
    (sized.facts.prompt_tokens, sized.facts.prompt_chars) = (321, 77);
    sized.facts.prompt_bytes = 154;
    sized.facts.session_key = Identity::plain("a-key");
    let asks = Asks::of(sized, Some(&members));
    let (mut seen, mut last) = ([0_u32; 4], 0);
    for _ in 0..8 {
        let decided = decided(&engine, &asks);
        let pick = decided.decision.pick().expect("a pick");
        assert_eq!(pick.targets.len(), 1);
        assert!(pick.trace.drew_first(), "no pass over the pool ran");
        assert_eq!(pick.trace.seed, 0, "no seed was drawn");
        let target = pick.targets.first().expect("the target");
        let worker = &list[target.position as usize];
        assert_eq!(target.id, worker_id(worker.as_ref()));
        seen[target.position as usize] += 1;
        let lease = decided.lease.expect("a lease").lease;
        assert_eq!(
            (lease.side, lease.booked, lease.target_index),
            (Side::Single, target.id, 0)
        );
        assert_eq!((lease.tokens, lease.chars, lease.bytes), (321, 77, 154));
        assert_eq!(lease.session, Session::NONE);
        assert_eq!(lease.session_verdict, SessionVerdict::None);
        assert!(lease.id.0 > last, "each pick takes the next id");
        last = lease.id.0;
        assert_eq!(decided.decode_session, Session::NONE);
        assert_eq!(heard.lock().last(), Some(&("issued", target.id, 0)));
    }
    assert_eq!(seen, [2; 4], "every worker takes its turn");
    assert_eq!(heard.lock().len(), 8, "one issue a pick");
    let taken = engine.leases.0.load(Ordering::Relaxed);
    assert_eq!(
        taken,
        LeaseId::OWN + ID_RUN,
        "eight ids, one write of the shared word"
    );
    assert_eq!(asks.made.get(), 0, "the pick read no fact of a request");
}

/// The session table is the only listener and this binding has no rule, even for a keyed request.
#[test]
fn a_place_picked_under_a_table_that_alone_takes_a_word_is_the_whole_answer() {
    let document = PolicySpec::preset("round_robin").expect("a built-in preset");
    let spec = AppliedSpec::validate(&ruled_ahead(document)).expect("the document validates");
    let engine = InProcess::new(spec);
    let hears = engine.in_force().hears_leases();
    let beside = engine.in_force().hears_leases_of(SessionVerdict::None);
    assert!(hears && !beside, "the session table alone takes a word");
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let mut plain = request();
    plain.facts.session_key = Identity::plain("a-key");
    let asks = Asks::of(plain, Some(&members));
    placed(&engine, &asks);
    assert_eq!(asks.made.get(), 0, "the pick read no fact of a request");
    assert_eq!(
        engine.leases.0.load(Ordering::Relaxed),
        LeaseId::OWN,
        "no id taken"
    );
}

/// A signal subscription alone requires no lease events, even for a pinned verdict here.
#[test]
fn a_place_picked_under_a_document_that_names_a_signal_alone_is_the_whole_answer() {
    let (engine, heard) = hearing_as(false, true, EventSet::NONE.with(EventKind::Signal));
    let document = engine.in_force();
    let taken = EventKind::ALL.iter().filter(|&&kind| document.takes(kind));
    assert_eq!(taken.collect::<Vec<_>>(), [&EventKind::Signal]);
    let said = [SessionVerdict::None, SessionVerdict::Pinned];
    let of_a_pick = said.map(|verdict| document.hears_leases_of(verdict));
    assert_eq!((document.hears_leases(), of_a_pick), (false, [false; 2]));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let asks = Asks::of(request(), Some(&members));
    placed(&engine, &asks);
    assert_eq!(asks.made.get(), 0, "the pick read no fact of a request");
    assert_eq!(
        engine.leases.0.load(Ordering::Relaxed),
        LeaseId::OWN,
        "no id taken"
    );
    assert!(heard.lock().is_empty(), "no word told");
}

#[test]
fn a_request_the_one_pick_does_not_decide_is_made_once() {
    let engine = preset("round_robin");
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));

    let tried = [worker_id(list[0].as_ref())];
    let mut retry = request();
    retry.facts.tried = &tried;
    let asks = Asks::of(retry, Some(&members));
    let whole = decided(&engine, &asks);
    assert!(whole.decision.pick().is_some());
    assert!(whole.lease.is_none(), "no stage takes a word of it");
    assert_eq!(asks.made.get(), 1);
    assert_eq!(
        engine.leases.0.load(Ordering::Relaxed),
        LeaseId::OWN,
        "no id taken"
    );

    for worker in list.iter() {
        worker.set_overloaded(true);
    }
    let asks = Asks::of(request(), Some(&members));
    let _ = decided(&engine, &asks);
    assert_eq!(asks.made.get(), 1);
}

/// Targets and retries use full nonzero host IDs. Record keys use the address hash's low 32 bits.
#[test]
fn a_list_names_each_worker_by_the_id_its_host_states() {
    use crate::engine::view::FixedFacts;

    let wide = |at: u64| WorkerId((1 << 40) + at);
    let engine = preset("round_robin");
    let list = pool(4);
    let place = |worker: &Arc<dyn Worker>| list.iter().position(|one| Arc::ptr_eq(one, worker));
    let members = PublishedList::with_facts(Arc::clone(&list), |worker| FixedFacts {
        id: place(worker).map(|at| wide(at as u64)),
        ..FixedFacts::default()
    });
    let own = engine.members_of(members.lent());
    let records = own.records(engine.standing_spec(), &engine.clock);
    let stated: Vec<WorkerId> = (0..4).map(wide).collect();
    assert_eq!(records.ids(), stated);
    for (row, worker) in records.fixed().iter().zip(list.iter()) {
        assert_eq!(row.key, worker_id(worker.as_ref()).0 as u32);
    }

    let tried = [stated[1]];
    let mut retry = request();
    retry.facts.tried = &tried;
    let asks = Asks::of(retry, Some(&members));
    let mut seen = [false; 4];
    for _ in 0..12 {
        let whole = decided(&engine, &asks);
        let pick = whole.decision.pick().expect("a pick");
        for target in pick.targets.iter() {
            assert_eq!(target.id, stated[target.position as usize]);
            assert_ne!(target.id, tried[0], "the tried one is no alternate");
        }
        let target = pick.targets.first().expect("a target");
        seen[target.position as usize] = true;
    }
    assert_eq!(seen, [true, false, true, true], "the tried one is passed");

    let unsaid = PublishedList::new(Arc::clone(&list));
    let prints: Vec<WorkerId> = list
        .iter()
        .map(|worker| worker_id(worker.as_ref()))
        .collect();
    let unsaid = engine.members_of(unsaid.lent());
    let records = unsaid.records(engine.standing_spec(), &engine.clock);
    assert_eq!(records.ids(), prints);
}

/// Zero means absent and cannot hold a pin. Missing IDs default to the address fingerprint.
#[test]
fn a_list_names_a_worker_by_its_address_where_its_host_states_zero() {
    use crate::engine::view::FixedFacts;

    let engine = preset("manual");
    let list = pool(4);
    let members = PublishedList::with_facts(Arc::clone(&list), |_| FixedFacts {
        id: Some(WorkerId(0)),
        ..FixedFacts::default()
    });
    let prints: Vec<WorkerId> = list
        .iter()
        .map(|worker| worker_id(worker.as_ref()))
        .collect();
    let own = engine.members_of(members.lent());
    let records = own.records(engine.standing_spec(), &engine.clock);
    assert_eq!(records.ids(), prints);

    // Dispatch establishes the pin.
    let mut keyed = request();
    keyed.facts.session_key = Identity::hashed(41);
    let asks = Asks::of(keyed, Some(&members));
    let placed = served(&engine, &asks, Instant::now());
    assert_eq!(placed.id, prints[placed.position as usize]);
    let followed = decided(&engine, &asks).decision;
    let pick = followed.pick().expect("a pick");
    assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
    let again = pick.targets.first().expect("a target");
    assert_eq!(again.id, placed.id);
}

#[test]
fn a_plain_request_and_a_new_session_share_one_rotation_under_delegate() {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    let manual = PolicySpec::preset("manual").expect("a built-in preset");
    document.view.headers.clone_from(&manual.view.headers);
    let mut rule = manual.rule(0).cloned().expect("its rule");
    rule.assignment = Assignment::Delegate;
    document.set_rule(0, Some(rule));
    let keys = ["key-a", "key-b", "key-c", "key-d", "key-e", "key-f"];
    for workers in [DRAW_FROM - 1, DRAW_FROM, 64] {
        let spec = AppliedSpec::validate(&document).expect("the document validates");
        let engine = InProcess::new(spec);
        let list = pool(workers);
        let members = PublishedList::new(Arc::clone(&list));
        let mut places = Vec::new();
        for turn in 0..12_usize {
            let mut ask = request();
            if turn % 2 == 1 {
                ask.facts.session_key = Identity::plain(keys[turn / 2]);
            }
            let asks = Asks::of(ask, Some(&members));
            let decided = decided(&engine, &asks);
            let pick = decided.decision.pick().expect("a pick");
            places.push(pick.targets.first().expect("the target").position as usize);
        }
        let in_turn: Vec<usize> = (0..12).map(|turn| (places[0] + turn) % workers).collect();
        assert_eq!(places, in_turn, "{workers} workers");
    }
}

/// As in classic round robin, two full lists rotate independently even at equal size for one model.
/// The unruled binding exercises a direct pick on the same list as a new session's full pass.
#[test]
fn each_list_turns_its_own_rotation_for_every_request() {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    let manual = PolicySpec::preset("manual").expect("a built-in preset");
    document.view.headers.clone_from(&manual.view.headers);
    let mut rule = manual.rule(0).cloned().expect("its rule");
    rule.assignment = Assignment::Delegate;
    let mut unruled = document.bindings[0].clone();
    unruled.matcher.model = "unruled-*".to_owned();
    document.bindings.insert(0, unruled);
    document.set_rule(1, Some(rule));
    let keys: Vec<String> = (0..48).map(|key| format!("key-{key}")).collect();
    let mut keys = keys.iter();
    for workers in [3, DRAW_FROM - 1, DRAW_FROM, 64] {
        let spec = AppliedSpec::validate(&document).expect("the document validates");
        let engine = InProcess::new(spec);
        let Place::Alone(profile) = engine.spec().place_for("unruled-1", Phase::Single) else {
            panic!("one pick of round robin decides the place");
        };
        let (one, other) = (pool(workers), pool(workers));
        let lists = [
            PublishedList::new(Arc::clone(&one)),
            PublishedList::new(Arc::clone(&other)),
        ];
        let mut whole = |members: &PublishedList, keyed: bool| {
            let mut ask = request();
            if keyed {
                ask.facts.session_key = Identity::plain(keys.next().expect("a key"));
            }
            let asks = Asks::of(ask, Some(members));
            let decided = decided(&engine, &asks);
            let pick = decided.decision.pick().expect("a pick");
            pick.targets.first().expect("the target").position as usize
        };
        let mut places = [Vec::new(), Vec::new()];
        for turn in 0..8 {
            for (list, members) in lists.iter().enumerate() {
                places[list].push(whole(members, turn % 2 == 1));
            }
        }
        for places in &places {
            let in_turn: Vec<usize> = (0..8).map(|turn| (places[0] + turn) % workers).collect();
            assert_eq!(*places, in_turn, "{workers} workers, two lists");
        }
        let mut shared = Vec::new();
        for turn in 0..8 {
            shared.push(if turn % 2 == 0 {
                let alone = engine.pick(
                    &engine.spec(),
                    profile,
                    lists[0].lent(),
                    RoutingState::eligible,
                );
                alone.expect("a worker")
            } else {
                whole(&lists[0], true)
            });
        }
        let in_turn: Vec<usize> = (8..16)
            .map(|turn| (places[0][0] + turn) % workers)
            .collect();
        assert_eq!(shared, in_turn, "{workers} workers, one list");
    }
}

/// Exclude one position of each parity per caller so strict alternation cannot hide a restriction.
#[test]
fn two_callers_in_strict_turn_leave_each_others_held_records_their_share() {
    let away: [[u32; 2]; 2] = [[0, 1], [2, 3]];
    let places = away.map(|held| {
        (0..16)
            .filter(|at| !held.contains(at))
            .collect::<Vec<u32>>()
    });
    let engine = preset("round_robin");
    let list = pool(16);
    let members = PublishedList::new(Arc::clone(&list));
    let mut picked = [[0_u32; 16]; 2];
    for turn in 0..224_usize {
        let mut ask = request();
        ask.constraints.places = Some(&places[turn % 2]);
        let asks = Asks::of(ask, Some(&members));
        let decided = decided(&engine, &asks);
        let pick = decided.decision.pick().expect("a ready record");
        picked[turn % 2][pick.targets.first().expect("a target").position as usize] += 1;
    }
    for (caller, held) in away.iter().enumerate() {
        let mut want = [8_u32; 16];
        for &at in held {
            want[at as usize] = 0;
        }
        assert_eq!(picked[caller], want, "caller {caller}");
    }
}

#[test]
fn what_no_stage_runs_is_answered_by_name() {
    let engine = preset("round_robin");
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let shed = |request: Request<'_>, members: Option<&PublishedList>| {
        let asks = Asks::of(request, members);
        match decided(&engine, &asks).decision {
            Decision::Shed(shed) => (shed.reason, shed.emptied_by),
            other => panic!("a shed, not {other:?}"),
        }
    };
    assert_eq!(shed(request(), None), (ShedReason::NoEndpoints, NO_STAGE));
    let mut hinted = request();
    hinted.constraints.subset_hint = Some(1);
    assert_eq!(
        shed(hinted, Some(&members)),
        (ShedReason::PolicyDeclined, SUBSET_HINT)
    );
    // The list's workers are dialed over HTTP.
    let mut dialed = request();
    dialed.constraints.wire_modes = WireModes::GRPC;
    assert_eq!(
        shed(dialed, Some(&members)),
        (ShedReason::PolicyDeclined, WIRES)
    );
    dialed.constraints.wire_modes = WireModes::HTTP.union(WireModes::GRPC);
    let asks = Asks::of(dialed, Some(&members));
    assert!(matches!(answered(&engine, &asks), Decided::Alone(_)));
}

/// Refusing a pair's lone decode needs no list cell. If a plain pick fails, use the list lent
/// after `make`, even if the pick filled another list's cell.
#[test]
fn a_cell_is_asked_where_its_list_is_decided_over() {
    struct Late<'a>(Request<'a>, &'a PublishedList, Cell<bool>);

    impl RequestMaker for Late<'_> {
        fn model(&self) -> &str {
            self.0.facts.model
        }

        fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
            self.2.set(true);
            self.0
        }
    }

    impl LendsLists for Late<'_> {
        fn workers(&self) -> WorkerLists<'_> {
            if self.2.get() {
                WorkerLists::Single(self.1.lent())
            } else {
                WorkerLists::None
            }
        }
    }

    struct Moved<'a>(Request<'a>, [&'a PublishedList; 2], Cell<bool>);

    impl RequestMaker for Moved<'_> {
        fn model(&self) -> &str {
            self.0.facts.model
        }

        fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
            self.2.set(true);
            self.0
        }

        fn plain(&self) -> Option<Plain> {
            self.0.plain()
        }
    }

    impl LendsLists for Moved<'_> {
        fn workers(&self) -> WorkerLists<'_> {
            WorkerLists::Single(self.1[usize::from(self.2.get())].lent())
        }
    }

    let engine = preset("round_robin");
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let now = Instant::now();
    let document =
        PolicySpec::pair_presets("round_robin", "round_robin").expect("the pair presets");
    let paired = InProcess::new(AppliedSpec::validate(&document).expect("a valid document"));
    let mut side = request();
    side.facts.phase = Phase::Decode;
    let plain = Asks::of(side, Some(&members));
    assert!(plain.plain().is_some());
    let leased = paired.decide_under(GatewayId::LOCAL, &plain, now);
    assert_eq!(leased.err(), Some(DecisionRefused::PairSide));
    let whole = Whole(Asks::of(side, Some(&members)));
    let leased = paired.decide_under(GatewayId::LOCAL, &whole, now);
    assert_eq!(leased.err(), Some(DecisionRefused::PairSide));
    let bare = paired.decide_without_lease(&whole, now);
    assert_eq!(bare.err(), Some(DecisionRefused::PairSide));
    assert_eq!(paired.values_made(), 0, "no cell was asked");
    assert!(!members.filled(), "the list's cell stays empty");

    let late = Late(request(), &members, Cell::new(false));
    let leased = engine.decide_under(GatewayId::LOCAL, &late, now);
    let (whole, _) = leased.expect("an answer").whole().expect("no place");
    assert!(whole.decision.pick().is_some(), "over the list it named");
    let late = Late(request(), &members, Cell::new(false));
    let (bare, _) = engine.decide_without_lease(&late, now).expect("an answer");
    assert!(bare.pick().is_some(), "over the list it named");
    assert_eq!(engine.values_made(), 1, "one value of the one list");

    let idle = pool(2);
    for worker in idle.iter() {
        worker.set_status(WorkerStatus::NotReady);
    }
    let ahead = PublishedList::new(Arc::clone(&idle));
    let moved = Moved(request(), [&ahead, &members], Cell::new(false));
    assert!(moved.plain().is_some());
    let leased = engine.decide_under(GatewayId::LOCAL, &moved, now);
    let (whole, _) = leased.expect("an answer").whole().expect("no place");
    assert!(whole.decision.pick().is_some(), "over the list lent behind");
    assert!(moved.2.get() && ahead.filled(), "the pick asked the first");
}

/// Place restrictions apply to alternates too, even without profile filters.
#[test]
fn a_request_held_to_places_is_handed_no_other_place_under_any_document() {
    for name in ["round_robin", "random", "power_of_two", "least_load"] {
        for bare in [false, true] {
            let engine = if bare { unfiltered(name) } else { preset(name) };
            for workers in [8, 32] {
                let list = pool(workers);
                let members = PublishedList::new(Arc::clone(&list));
                let mut asks = Asks::of(request(), Some(&members));
                asks.request.constraints.places = Some(&[3, 6]);
                let mut first = [0_u32; 8];
                for seed in 0..32 {
                    asks.request.facts.seed = seed;
                    let decided = decided(&engine, &asks);
                    let pick = decided.decision.pick().expect("a pick");
                    let mut places = pick.targets.iter().map(|target| target.position);
                    assert!(places.all(|place| place == 3 || place == 6), "{name}");
                    let lead = pick.targets.first().expect("a target").position;
                    first[lead as usize] += 1;
                }
                assert!(first[3] > 0 && first[6] > 0, "{name}: {first:?}");
                assert_eq!(first[3] + first[6], 32, "{name}: {first:?}");
                assert_eq!(asks.made.get(), 32, "{name}: such a request is made");
            }
        }
    }
}

/// With only the owner excluded here, the ring must preserve successor order and refill the pick.
#[test]
fn a_keyed_request_held_to_places_takes_the_rings_next_members() {
    for engine in [
        preset("consistent_hashing"),
        unfiltered("consistent_hashing"),
    ] {
        let list = pool(16);
        let members = PublishedList::new(Arc::clone(&list));
        let places = |decided: &DecideOutcome| -> Vec<u32> {
            let pick = decided.decision.pick().expect("a pick");
            pick.targets.iter().map(|target| target.position).collect()
        };
        for key in 1..=40 {
            let mut keyed = request();
            keyed.facts.seed = key;
            keyed.facts.session_key = Identity::hashed(key);
            let whole = places(&decided(&engine, &Asks::of(keyed, Some(&members))));
            assert_eq!(whole.len(), MAX_TARGETS, "key {key}");
            let others: Vec<u32> = (0..16).filter(|&place| place != whole[0]).collect();
            let mut held = Asks::of(keyed, Some(&members));
            held.request.constraints.places = Some(&others);
            let part = places(&decided(&engine, &held));
            assert_eq!(part.len(), MAX_TARGETS, "key {key}");
            assert_eq!(part[..MAX_TARGETS - 1], whole[1..], "key {key}");
            assert!(!part.contains(&whole[0]), "key {key}: the owner is handed");
        }
    }
}

/// These pickers ignore scores. `least-cost` only scores, so plain picks can skip it.
fn costed(name: &str) -> InProcess {
    let mut document = PolicySpec::preset(name).expect("a built-in preset");
    document.generation = 1;
    let cost = r#"{"least-cost":{"terms":{"load.waiting_uncached_tokens":1},
        "unreported":"missing-as-zero"}}"#;
    let profile = document.profiles.get_mut(name);
    let profile = profile.expect("the preset's profile");
    profile.score = vec![serde_json::from_str(cost).expect("a scorer")];
    InProcess::new(AppliedSpec::validate(&document).expect("the document validates"))
}

/// On plain picks, `random` draws from the thread's stream, so one seed can reach every worker.
#[test]
fn a_scorer_its_picker_does_not_read_is_left_unasked_for_a_plain_request() {
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let asks = Asks::of(request(), Some(&members));
    let places = |name: &str, requests: usize| {
        let engine = costed(name);
        let mut seen = [0_u32; 4];
        for _ in 0..requests {
            seen[placed(&engine, &asks).place as usize] += 1;
        }
        seen
    };
    assert_eq!(places("round_robin", 8), [2; 4], "a turn each");
    let drawn = places("random", 256);
    assert!(drawn.iter().all(|&picks| picks > 0), "{drawn:?}");
    list[0].set_status(WorkerStatus::NotReady);
    assert_eq!(
        places("passthrough", 8),
        [0, 8, 0, 0],
        "the first that passes"
    );
    assert_eq!(asks.made.get(), 0, "no pick read a fact of a request");
}

#[test]
fn a_turn_nobody_takes_is_spent_once_under_a_scorer_left_unasked() {
    for misses in 1..=3_u64 {
        let engine = costed("round_robin");
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let asks = Asks::of(request(), Some(&members));
        let word = &engine.members_of(members.lent()).rotation.0;
        let first = word.load(Ordering::Relaxed);
        for worker in list.iter() {
            worker.set_status(WorkerStatus::NotReady);
        }
        for _ in 0..misses {
            let answer = decided(&engine, &asks).decision;
            let Decision::Shed(shed) = answer else {
                panic!("{misses} requests: no worker is ready");
            };
            assert_eq!(shed.emptied_by, "healthy", "{misses} requests");
        }
        let turns = word.load(Ordering::Relaxed) - first;
        assert_eq!(turns, misses, "{misses} requests: a turn a request");
        for worker in list.iter() {
            worker.set_status(WorkerStatus::Ready);
        }
        let next: Vec<u64> = (0..4)
            .map(|_| u64::from(placed(&engine, &asks).place))
            .collect();
        let in_turn: Vec<u64> = (0..4).map(|turn| (first + misses + turn) % 4).collect();
        assert_eq!(next, in_turn, "{misses} requests");
    }
}

/// Lifting overload makes the request non-plain, so the full pass consults the scorer.
#[test]
fn a_place_and_a_whole_decision_share_one_rotation_under_a_scorer_left_unasked() {
    for workers in [3, DRAW_FROM - 1, DRAW_FROM, 64] {
        let engine = costed("round_robin");
        let list = pool(workers);
        let members = PublishedList::new(Arc::clone(&list));
        let plain = Asks::of(request(), Some(&members));
        let mut lifted = request();
        lifted.constraints.overload_lifted = true;
        let whole = Asks::of(lifted, Some(&members));
        let mut seen = Vec::new();
        for turn in 0..8 {
            seen.push(if turn % 2 == 0 {
                placed(&engine, &plain).place as usize
            } else {
                let decided = decided(&engine, &whole);
                let pick = decided.decision.pick().expect("a pick");
                pick.targets.first().expect("the target").position as usize
            });
        }
        let in_turn: Vec<usize> = (0..8).map(|turn| (seen[0] + turn) % workers).collect();
        assert_eq!(seen, in_turn, "{workers} workers");
        assert_eq!(plain.made.get(), 0, "no place made its request");
        assert_eq!(whole.made.get(), 4, "each whole decision made its own");
    }
}
