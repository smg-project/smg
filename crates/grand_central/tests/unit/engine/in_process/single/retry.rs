//! While an untried candidate remains, retries skip the entire engine of a listed tried rank,
//! even for alternates. As in the classic gateway, the filter yields if all candidates were tried.
//! If the registry removes the tried rank first, its siblings stay candidates here. The classic
//! gateway still excludes them by base address while another candidate is available.

use super::*;

/// When all workers are overloaded, the binding determines whether to lift the veto or shed.
#[test]
fn a_retry_and_a_pool_no_turn_admits_are_put_to_the_whole_pass() {
    let engine = preset("round_robin");
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let tried = [worker_id(list[0].as_ref())];
    let mut retry = request();
    retry.facts.tried = &tried;
    retry.facts.attempt = 1;
    let asks = Asks::of(retry, Some(&members));
    for _ in 0..8 {
        let decided = decided(&engine, &asks);
        let pick = decided.decision.pick().expect("a pick");
        assert!(pick.targets.iter().all(|target| target.id != tried[0]));
    }
    for worker in list.iter() {
        worker.set_overloaded(true);
    }
    let asks = Asks::of(request(), Some(&members));
    match decided(&engine, &asks).decision {
        Decision::Pick(pick) => assert_eq!(pick.trace.lifted, LiftedVeto::Overload),
        Decision::Shed(shed) => assert_eq!(shed.emptied_by, "not-overloaded"),
        Decision::Queue(_) => panic!("no queue is planned"),
    }
}

/// A tried worker marks a retry even at attempt zero. Classic round robin rotates the unnamed
/// subset of untried workers separately from the named list.
#[test]
fn a_retry_turns_the_untried_workers_rotation_and_no_turn_of_the_list() {
    let sizes = [4, DRAW_FROM, 64];
    for (workers, attempt) in sizes.into_iter().flat_map(|n| [(n, 1), (n, 0)]) {
        let engine = preset("round_robin");
        let list = pool(workers);
        let members = PublishedList::new(Arc::clone(&list));
        let tried = [worker_id(list[0].as_ref())];
        let mut retry = request();
        retry.facts.tried = &tried;
        retry.facts.attempt = attempt;
        let (first, retry) = (
            Asks::of(request(), Some(&members)),
            Asks::of(retry, Some(&members)),
        );
        // Complete both rotations so equal shares are exact.
        let requests = workers * (workers - 1);
        let (mut firsts, mut retries) = (Vec::new(), vec![0_usize; workers]);
        for _ in 0..requests {
            firsts.push(placed(&engine, &first).place as usize);
            let decided = decided(&engine, &retry);
            let pick = decided.decision.pick().expect("a pick");
            retries[pick.targets.first().expect("the target").position as usize] += 1;
        }
        let in_turn: Vec<usize> = (0..requests)
            .map(|turn| (firsts[0] + turn) % workers)
            .collect();
        let said = format!("{workers} workers, a retry that states attempt {attempt}");
        assert_eq!(firsts, in_turn, "{said}: the first attempts");
        let mut shares = vec![workers; workers];
        shares[0] = 0;
        assert_eq!(retries, shares, "{said}: the retries");
    }
}

/// If the tried worker left, a nonzero attempt alone makes the request non-plain.
/// The retry rotates over all remaining workers separately, as in the placement call.
#[test]
fn a_retry_stated_by_its_number_alone_takes_no_turn_of_the_list() {
    for workers in [4, DRAW_FROM, 64] {
        let engine = preset("round_robin");
        let list = pool(workers);
        let members = PublishedList::new(Arc::clone(&list));
        let mut retry = request();
        retry.facts.attempt = 1;
        let (first, retry) = (
            Asks::of(request(), Some(&members)),
            Asks::of(retry, Some(&members)),
        );
        let requests = workers * (workers - 1);
        let (mut firsts, mut retries) = (Vec::new(), vec![0_usize; workers]);
        for _ in 0..requests {
            firsts.push(placed(&engine, &first).place as usize);
            let decided = decided(&engine, &retry);
            let pick = decided.decision.pick().expect("a pick");
            retries[pick.targets.first().expect("the target").position as usize] += 1;
        }
        let in_turn: Vec<usize> = (0..requests)
            .map(|turn| (firsts[0] + turn) % workers)
            .collect();
        assert_eq!(firsts, in_turn, "{workers} workers: the first attempts");
        let shares = vec![workers - 1; workers];
        assert_eq!(retries, shares, "{workers} workers: the retries");
    }
}

#[test]
fn a_retry_leaves_every_rank_of_the_engine_it_tried() {
    for shape in [&[4, 1, 2, 1][..], &[8, 8, 8]] {
        let (list, engine_of) = engines(shape);
        let tried = [worker_id(list[shape[0] - 1].as_ref())];
        for name in [
            "round_robin",
            "random",
            "passthrough",
            "power_of_two",
            "least_load",
            "bucket",
            "cache_aware",
            "consistent_hashing",
            "prefix_hash",
            "manual",
        ] {
            let engine = preset(name);
            let members = PublishedList::new(Arc::clone(&list));
            let mut landed = BTreeSet::new();
            for seed in 0..64 {
                let mut retry = request();
                retry.facts.seed = seed;
                retry.facts.attempt = 1;
                retry.facts.tried = &tried;
                // A ring and a sessions rule place a request by its key.
                retry.facts.session_key = Identity::hashed(seed + 1);
                let asks = Asks::of(retry, Some(&members));
                let outcome = decided(&engine, &asks);
                let pick = outcome.decision.pick().expect("a pick");
                landed.extend(pick.targets.iter().map(|target| target.position));
            }
            let tried_engine: Vec<_> = landed
                .iter()
                .filter(|&&place| engine_of[place as usize] == 0)
                .collect();
            assert!(
                tried_engine.is_empty(),
                "{name} over {shape:?}: places {tried_engine:?} are ranks of the tried engine"
            );
            assert!(!landed.is_empty(), "{name} over {shape:?}");
        }
    }
}

#[test]
fn a_retry_over_one_engine_is_handed_its_ranks_again() {
    let engine = preset("random");
    let (list, _) = engines(&[4]);
    let members = PublishedList::new(Arc::clone(&list));
    let tried = [worker_id(list[1].as_ref())];
    let mut firsts = BTreeSet::new();
    for seed in 0..64 {
        let mut retry = request();
        retry.facts.seed = seed;
        retry.facts.tried = &tried;
        let asks = Asks::of(retry, Some(&members));
        let outcome = decided(&engine, &asks);
        let pick = outcome.decision.pick().expect("a pick");
        firsts.insert(pick.targets.first().expect("a target").position);
    }
    assert_eq!(firsts, BTreeSet::from([0, 1, 2, 3]), "the engine whole");
}

/// With another engine available, pin lookup skips the tried engine as in classic sticky routing.
#[test]
fn a_keyed_retry_leaves_the_engine_its_key_is_pinned_on() {
    let engine = preset("manual");
    let (list, engine_of) = engines(&[4, 4]);
    let members = PublishedList::new(Arc::clone(&list));
    let sent = |key: u64, tried: &[WorkerId]| {
        let mut keyed = request();
        keyed.facts.seed = key;
        keyed.facts.session_key = Identity::hashed(key);
        keyed.facts.tried = tried;
        let asks = Asks::of(keyed, Some(&members));
        served(&engine, &asks, Instant::now()).position as usize
    };
    for key in 1..=16 {
        let pin = sent(key, &[]);
        assert_eq!(sent(key, &[]), pin, "key {key}: its pin");
        // Another rank of the pin's engine was tried.
        let other = (pin & !3) | ((pin + 1) & 3);
        let tried = [worker_id(list[other].as_ref())];
        let went = sent(key, &tried);
        assert_ne!(
            engine_of[went], engine_of[pin],
            "key {key}: place {went} is a rank of the tried engine"
        );
    }
}

/// The thread reuses the expanded list's allocation on a repeat retry.
#[test]
fn only_a_retry_over_ranks_takes_the_threads_list_and_it_grows_once() {
    let engine = preset("power_of_two");
    let (ranks, _) = engines(&[4, 4]);
    let ranked = PublishedList::new(Arc::clone(&ranks));
    let alone = pool(8);
    let unranked = PublishedList::new(Arc::clone(&alone));
    let kept = || {
        let list = TRIED.take();
        let stands = (list.as_ptr(), list.capacity());
        TRIED.set(list);
        stands
    };
    let asked = |members: &PublishedList, tried: &[WorkerId]| {
        let mut asked = request();
        asked.facts.tried = tried;
        let asks = Asks::of(asked, Some(members));
        assert!(decided(&engine, &asks).decision.pick().is_some());
    };
    asked(&ranked, &[]);
    assert_eq!(kept().1, 0, "a first attempt takes no list");
    asked(&unranked, &[worker_id(alone[0].as_ref())]);
    assert_eq!(kept().1, 0, "nor a retry over workers that stand alone");
    let tried = [worker_id(ranks[1].as_ref())];
    asked(&ranked, &tried);
    let grown = kept();
    assert!(grown.1 >= 4, "the engine's four ranks stand in it");
    asked(&ranked, &tried);
    assert_eq!(kept(), grown, "the list is kept as it grew");
}

/// Without ranks, `tried_engines` supplies no expanded list. Call `retried` directly here
/// because the normal entry bypasses it for this list.
#[test]
fn a_retry_decided_over_workers_that_stand_alone_reads_the_requests_own_list() {
    let engine = preset("round_robin");
    let list = pool(3);
    let members = engine.pool_members(&list);
    let own = engine.loaded();
    let spec = &own.document.spec;
    let records = members.records(spec, &own.clock);
    assert!(!records.has_ranks(), "each worker stands alone");
    let tried = [worker_id(list[1].as_ref())];
    for seed in 0..16 {
        let mut retry = request();
        retry.facts.seed = seed;
        retry.facts.attempt = 1;
        retry.facts.tried = &tried;
        // One instant: the records' and the decision's.
        let now = Instant::now();
        let live = records::Live::at(spec.engine(), &own.clock, now, None, None)
            .turning(&members.rotation.0);
        let mut facts = retry.facts;
        let cx = Constraints::default();
        let decision = retried(
            own,
            &members,
            records,
            &live,
            &mut facts,
            &cx,
            &retry,
            None,
            now,
            WithoutShadow,
        );
        let pick = decision.pick().expect("a pick");
        let places: Vec<u32> = pick.targets.iter().map(|target| target.position).collect();
        assert!(!places.is_empty(), "seed {seed}");
        assert!(!places.contains(&1), "seed {seed}: {places:?}");
    }
}

/// The retry copies the decision time back to the request in microseconds on the engine's clock.
#[test]
fn a_retry_over_ranks_is_leased_at_its_decisions_instant() {
    let engine = preset("manual");
    let (list, _) = engines(&[4, 4]);
    let members = PublishedList::new(Arc::clone(&list));
    let now = Instant::now() + Duration::from_secs(2);
    let dated = |tried: &[WorkerId]| {
        let mut keyed = request();
        keyed.facts.session_key = Identity::hashed(9);
        keyed.facts.tried = tried;
        let asks = Asks::of(keyed, Some(&members));
        let decided = engine.decide_under(GatewayId::LOCAL, &asks, now);
        let whole = decided.expect("an answer").whole().expect("whole").0;
        whole.lease.expect("a lease").lease.issued_micros
    };
    let first = dated(&[]);
    assert!(first >= 2_000_000, "the engine's clock at `now`: {first}");
    let tried = [worker_id(list[1].as_ref())];
    assert_eq!(dated(&tried), first, "the retry's lease is dated alike");
}

#[test]
fn a_tried_worker_its_list_no_longer_holds_names_itself_alone() {
    let engine = preset("random");
    let (whole, engine_of) = engines(&[4, 4]);
    let tried = [worker_id(whole[0].as_ref())];
    let list: Arc<[Arc<dyn Worker>]> = whole[1..].iter().cloned().collect();
    let members = PublishedList::new(Arc::clone(&list));
    let mut firsts = BTreeSet::new();
    for seed in 0..64 {
        let mut retry = request();
        retry.facts.seed = seed;
        retry.facts.tried = &tried;
        let asks = Asks::of(retry, Some(&members));
        let outcome = decided(&engine, &asks);
        let pick = outcome.decision.pick().expect("a pick");
        firsts.insert(pick.targets.first().expect("a target").position);
    }
    let stayed = firsts
        .iter()
        .any(|&place| engine_of[place as usize + 1] == 0);
    assert!(
        stayed,
        "{firsts:?}: the tried engine's ranks stay candidates"
    );
}

/// The tree lookup must receive the copied facts with expanded ranks and the original maker.
#[test]
fn a_retry_over_ranks_is_decided_inside_the_lent_tree() {
    let (engine, _tree) = lent("cache_aware", Also::Nothing);
    let (list, engine_of) = engines(&[2, 2]);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens: Vec<u32> = (0..256).collect();
    let sent = |tried: &[WorkerId]| {
        let hashes = engine.prompt_hashes(MODEL, Some(&tokens), None, HashSeeds::PLAIN);
        let mut asked = request();
        hashes.write_to(&mut asked.facts);
        asked.facts.tried = tried;
        let asks = Asks {
            key: Some(&tokens),
            ..Asks::of(asked, Some(&members))
        };
        let decided = decided(&engine, &asks);
        assert_eq!(asks.keyed.get(), 1, "the entry is asked for once");
        let pick = decided.decision.pick().expect("a pick");
        pick.targets.first().expect("a target").position as usize
    };
    let first = sent(&[]);
    let again = sent(&[worker_id(list[first].as_ref())]);
    assert_ne!(engine_of[again], engine_of[first]);
}

/// At rest, a rotation-only spec can use fixed rows without reading worker objects.
/// Marking one worker overloaded here forces the next retry through the full pass.
#[test]
fn a_retry_over_a_list_at_rest_writes_no_record() {
    use crate::engine::records::RECORDS_WRITTEN;
    for workers in [4, DRAW_FROM, 64] {
        let engine = preset("round_robin");
        let list = pool(workers);
        let members = PublishedList::with_summary(
            Arc::clone(&list),
            smg_worker::runtime::PoolRoutingSummary::from_workers(&list),
        );
        let tried = [worker_id(list[0].as_ref())];
        let mut retry = request();
        retry.facts.tried = &tried;
        retry.facts.attempt = 1;
        let retry = Asks::of(retry, Some(&members));
        let written = || {
            RECORDS_WRITTEN.with(|written| written.set(0));
            let decided = decided(&engine, &retry);
            let pick = decided.decision.pick().expect("a pick");
            assert!(pick.targets.iter().all(|target| target.id != tried[0]));
            RECORDS_WRITTEN.with(Cell::get)
        };
        assert_eq!([written(), written()], [0, 0], "{workers} workers at rest");
        assert!(list[1].set_overloaded(true));
        assert_eq!(written(), workers as u32, "{workers} workers, one moved");
        assert!(list[1].set_overloaded(false));
        assert_eq!(written(), 0, "{workers} workers at rest again");
    }
}

/// Limiting the shortcut to rotation-only specs spares other profiles the retry turn check.
#[test]
fn a_retry_under_a_document_of_two_kinds_is_decided_as_it_was() {
    use crate::engine::records::RECORDS_WRITTEN;
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    document.generation = 1;
    let two = PolicySpec::preset("power_of_two").expect("a built-in preset");
    let two = two.profiles.into_values().next().expect("its profile");
    document.profiles.insert("two".to_owned(), two);
    let mut other = document.bindings[0].clone();
    other.profile = Some("two".into());
    "another-model".clone_into(&mut other.matcher.model);
    document.bindings.insert(0, other);
    let engine = InProcess::new(AppliedSpec::validate(&document).expect("the document validates"));
    for workers in [4, DRAW_FROM, 64] {
        let list = pool(workers);
        let members = PublishedList::new(Arc::clone(&list));
        let tried = [worker_id(list[0].as_ref())];
        let mut retry = request();
        retry.facts.tried = &tried;
        retry.facts.attempt = 1;
        let retry = Asks::of(retry, Some(&members));
        RECORDS_WRITTEN.with(|written| written.set(0));
        let decided = decided(&engine, &retry);
        let pick = decided.decision.pick().expect("a pick");
        assert!(pick.targets.iter().all(|target| target.id != tried[0]));
        let written = RECORDS_WRITTEN.with(Cell::get);
        assert_eq!(written, workers as u32, "{workers} workers at rest");
    }
}
