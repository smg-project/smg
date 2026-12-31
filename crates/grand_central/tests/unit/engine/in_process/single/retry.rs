//! While an untried candidate remains, retries skip the entire engine of a listed tried rank, even
//! for alternates. The filter yields if all candidates were tried.

use super::*;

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

/// A tried worker marks a retry even at attempt zero.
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
        let other = (pin & !3) | ((pin + 1) & 3);
        let tried = [worker_id(list[other].as_ref())];
        let went = sent(key, &tried);
        assert_ne!(
            engine_of[went], engine_of[pin],
            "key {key}: place {went} is a rank of the tried engine"
        );
    }
}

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

#[test]
fn decide_under_enforces_native_exact_rank_hard_exclusions() {
    use smg_worker::realtime::{
        NativeRealtimeCapabilities, RealtimeAudioEncoding, RealtimeAudioFormat, RealtimeOperation,
        RealtimeSessionLimits, RealtimeTurnDetection, REALTIME_NATIVE_CAPABILITIES_LABEL,
        REALTIME_PROTOCOL_VERSION,
    };

    use crate::{
        document::{PolicySpec, API_VERSION},
        engine::demands::Demands,
    };

    let yaml = format!(
        "apiVersion: {API_VERSION}
profiles:
  healthy_only:
    filter:
      - healthy
    pick: round-robin
bindings:
  - match: {{ model: \"*\" }}
    profile: healthy_only
"
    );
    let doc: PolicySpec = serde_yaml::from_str(&yaml).expect("healthy-only spec parses");
    let engine = InProcess::new(AppliedSpec::validate(&doc).expect("valid spec"));
    let pcm = RealtimeAudioFormat {
        encoding: RealtimeAudioEncoding::PcmS16le,
        sample_rate_hz: 16_000,
        channels: 1,
    };
    let encoded = NativeRealtimeCapabilities {
        protocol_version: REALTIME_PROTOCOL_VERSION,
        min_protocol_version: REALTIME_PROTOCOL_VERSION,
        max_protocol_version: REALTIME_PROTOCOL_VERSION,
        engine: "vllm".to_owned(),
        model_id: MODEL.to_owned(),
        model_revision: String::new(),
        operations: vec![RealtimeOperation::Transcription],
        supported_input_formats: vec![pcm],
        native_input_format: pcm,
        supported_turn_detection: vec![RealtimeTurnDetection::Manual],
        max_sessions: 4,
        data_parallel_size: 1,
        available_dp_ranks: vec![0],
        limits: RealtimeSessionLimits::default(),
        emits_provisional_partials: false,
        supports_language_hint: false,
        supports_prompt_hint: false,
        emits_pre_commit_partials: false,
        segment_duration_ms: None,
    }
    .encode_label()
    .expect("encode caps");
    let list: Arc<[Arc<dyn Worker>]> = (0..3)
        .map(|i| {
            let w: Arc<dyn Worker> = Arc::new(
                smg_worker::test_support::BasicWorkerBuilder::new(format!(
                    "grpc://native-under-{i}:50051"
                ))
                .connection_mode(smg_worker::worker::ConnectionMode::Grpc)
                .status(WorkerStatus::Ready)
                .label(REALTIME_NATIVE_CAPABILITIES_LABEL, encoded.clone())
                .build(),
            );
            w
        })
        .collect();
    let mut fact = FixedFacts::default();
    fact.demands.support.native_realtime = true;
    let members =
        PublishedList::stating(Arc::clone(&list), vec![fact; list.len()].into_boxed_slice());
    let tried = [worker_id(list[0].as_ref())];
    for seed in 0..16 {
        let mut req = request();
        req.facts.seed = seed;
        req.facts.attempt = 1;
        req.facts.tried = &tried;
        req.constraints.demands = Demands {
            native_realtime: true,
            ..Demands::default()
        };
        let asks = Asks::of(req, Some(&members));
        let decided = engine
            .decide_under(GatewayId::LOCAL, &asks, Instant::now())
            .expect("decides");
        let whole = decided.whole().expect("whole");
        let pick = whole.0.decision.pick().expect("pick");
        assert!(
            pick.targets.iter().all(|t| t.id != tried[0]),
            "decide_under must hard-exclude tried rank even without a NotTried stage"
        );
    }
}

#[test]
fn decide_under_with_stalls_separates_round_robin_cursors() {
    use crate::engine::demands::Demands;

    let engine = preset("round_robin");
    let list = pool(16);
    let mut fact = FixedFacts::default();
    fact.demands.support.native_realtime = true;
    let members =
        PublishedList::stating(Arc::clone(&list), vec![fact; list.len()].into_boxed_slice());
    let tried = [worker_id(list[0].as_ref())];
    let mask_a: Vec<u32> = (0..16u32).filter(|&i| i != 1 && i != 2).collect();
    let mask_b: Vec<u32> = (0..16u32).filter(|&i| i != 8 && i != 9).collect();
    let mut seen_a = BTreeSet::new();
    let mut seen_b = BTreeSet::new();
    for _ in 0..4 {
        for (stalled, seen) in [(&mask_a[..], &mut seen_a), (&mask_b[..], &mut seen_b)] {
            let mut req = request();
            req.facts.attempt = 1;
            req.facts.tried = &tried;
            req.constraints.stalled = stalled;
            req.constraints.demands = Demands {
                native_realtime: true,
                ..Demands::default()
            };
            let asks = Asks::of(req, Some(&members));
            let decided = engine
                .decide_under(GatewayId::LOCAL, &asks, Instant::now())
                .expect("decides");
            let whole = decided.whole().expect("whole");
            let pick = whole.0.decision.pick().expect("pick");
            seen.insert(pick.targets.first().expect("target").position);
        }
    }
    assert_eq!(seen_a, BTreeSet::from([1, 2]));
    assert_eq!(seen_b, BTreeSet::from([8, 9]));
}

#[test]
fn decide_under_multi_kind_native_retries_reuse_cached_subset_keys() {
    use std::cell::Cell;

    use crate::{
        engine::{
            demands::Demands,
            framework::{DRAWN_FALLBACK_SCANS, HARD_CANDIDATE_READS},
            records::RECORDS_WRITTEN,
        },
        policies::round_robin::SET_KEY_READS,
    };

    let engine = preset("round_robin");
    for size in [18usize, 66, 258] {
        let list = pool(size);
        let facts: Box<[FixedFacts]> = (0..size)
            .map(|i| {
                let mut fact = FixedFacts::default();
                match i % 3 {
                    0 => {
                        fact.vision = true;
                        fact.demands.support.native_realtime = true;
                    }
                    1 => {
                        fact.vision = false;
                        fact.demands.support.native_realtime = true;
                    }
                    _ => {}
                }
                fact
            })
            .collect();
        let members = PublishedList::stating(Arc::clone(&list), facts);
        let tried = [worker_id(list[0].as_ref())];
        let run_once = || {
            let mut req = request();
            req.facts.attempt = 1;
            req.facts.tried = &tried;
            req.constraints.demands = Demands {
                native_realtime: true,
                ..Demands::default()
            };
            let asks = Asks::of(req, Some(&members));
            let decided = engine
                .decide_under(GatewayId::LOCAL, &asks, Instant::now())
                .expect("decides");
            decided
                .whole()
                .expect("whole")
                .0
                .decision
                .pick()
                .expect("pick")
                .targets
                .first()
                .expect("target")
                .position
        };
        // First retry populates the multi-kind cut cache; subsequent retries stay O(1).
        let _ = run_once();
        SET_KEY_READS.with(|r| r.set(0));
        HARD_CANDIDATE_READS.with(|r| r.set(0));
        RECORDS_WRITTEN.with(|w| w.set(0));
        DRAWN_FALLBACK_SCANS.with(|s| s.set(0));
        let picked = run_once();
        assert_ne!(picked, 0);
        assert_ne!(picked % 3, 2);
        assert_eq!(SET_KEY_READS.with(Cell::get), 0, "size={size}");
        assert!(HARD_CANDIDATE_READS.with(Cell::get) <= 10, "size={size}");
        assert!(RECORDS_WRITTEN.with(Cell::get) <= 4, "size={size}");
        assert_eq!(DRAWN_FALLBACK_SCANS.with(Cell::get), 0, "size={size}");
    }
}

#[test]
fn decide_under_stalled_mask_stays_o1_as_vetoed_fleet_grows() {
    use std::cell::Cell;

    use crate::engine::{
        demands::Demands,
        framework::{DRAWN_FALLBACK_SCANS, HARD_CANDIDATE_READS},
        records::{StalledMask, RECORDS_WRITTEN},
        PlaceRequest,
    };

    struct MaskedAsks<'a> {
        request: Request<'a>,
        members: &'a PublishedList,
        mask: &'a StalledMask,
    }

    impl RequestMaker for MaskedAsks<'_> {
        fn model(&self) -> &str {
            self.request.facts.model
        }

        fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
            self.request
        }

        fn stalled_mask(&self) -> Option<&StalledMask> {
            Some(self.mask)
        }
    }

    impl LendsLists for MaskedAsks<'_> {
        fn workers(&self) -> WorkerLists<'_> {
            WorkerLists::Single(self.members.lent())
        }
    }

    let engine = preset("round_robin");
    let mut masked_reads = Vec::new();
    for size in [16usize, 64, 256] {
        let list = pool(size);
        let mut fact = FixedFacts::default();
        fact.demands.support.native_realtime = true;
        let members =
            PublishedList::stating(Arc::clone(&list), vec![fact; list.len()].into_boxed_slice());
        // Half the fleet is stalled (every odd index).
        let stalled: Vec<u32> = (1..size as u32).step_by(2).collect();
        let mask = engine
            .stalled_mask(members.lent(), &stalled)
            .expect("stalled mask builds");
        let tried = [worker_id(list[0].as_ref())];
        HARD_CANDIDATE_READS.with(|r| r.set(0));
        RECORDS_WRITTEN.with(|w| w.set(0));
        DRAWN_FALLBACK_SCANS.with(|s| s.set(0));
        let mut req = request();
        req.facts.attempt = 1;
        req.facts.tried = &tried;
        req.constraints.stalled = mask.stalled();
        req.constraints.demands = Demands {
            native_realtime: true,
            ..Demands::default()
        };
        let asks = MaskedAsks {
            request: req,
            members: &members,
            mask: &mask,
        };
        let decided = engine
            .decide_under(GatewayId::LOCAL, &asks, Instant::now())
            .expect("decides");
        let picked = decided
            .whole()
            .expect("whole")
            .0
            .decision
            .pick()
            .expect("pick")
            .targets
            .first()
            .expect("target")
            .position;
        assert_ne!(picked, 0);
        assert_eq!(picked % 2, 0, "must avoid odd stalled workers");
        let cand_reads = HARD_CANDIDATE_READS.with(Cell::get);
        masked_reads.push(cand_reads);
        assert!(
            cand_reads <= 14,
            "size={size} read {cand_reads} candidates (expected O(1) with StalledMask)"
        );
        assert!(RECORDS_WRITTEN.with(Cell::get) <= 8, "size={size}");
        assert_eq!(DRAWN_FALLBACK_SCANS.with(Cell::get), 0, "size={size}");
    }
    assert!(
        masked_reads[1] <= masked_reads[0] && masked_reads[2] <= masked_reads[0],
        "candidate reads must not grow from size=16 to size=256: {masked_reads:?}"
    );

    // Precomputed StalledMask must share the exact same retry cursor as an uncached stalled slice.
    {
        let engine_mixed = preset("round_robin");
        let engine_base = preset("round_robin");
        let list = pool(16);
        let mut fact = FixedFacts::default();
        fact.demands.support.native_realtime = true;
        let members =
            PublishedList::stating(Arc::clone(&list), vec![fact; list.len()].into_boxed_slice());
        // Row 0 tried; rows 1..12 and 14..16 stalled so only rows 12 and 13 remain eligible.
        let stalled: Vec<u32> = (1..12).chain(14..16).collect();
        let mask_mixed = engine_mixed
            .stalled_mask(members.lent(), &stalled)
            .expect("mask builds");
        let tried = [worker_id(list[0].as_ref())];
        let pick_pos = |engine: &InProcess, mask: Option<&StalledMask>| {
            let mut req = request();
            req.facts.attempt = 1;
            req.facts.tried = &tried;
            req.constraints.stalled = mask.map_or(stalled.as_slice(), StalledMask::stalled);
            req.constraints.demands = Demands {
                native_realtime: true,
                ..Demands::default()
            };
            let decided = if let Some(mask) = mask {
                let asks = MaskedAsks {
                    request: req,
                    members: &members,
                    mask,
                };
                engine.decide_under(GatewayId::LOCAL, &asks, Instant::now())
            } else {
                let asks = Asks::of(req, Some(&members));
                engine.decide_under(GatewayId::LOCAL, &asks, Instant::now())
            }
            .expect("decides");
            decided
                .whole()
                .expect("whole")
                .0
                .decision
                .pick()
                .expect("pick")
                .targets
                .first()
                .expect("target")
                .position
        };
        let mixed_seq = [
            pick_pos(&engine_mixed, None),
            pick_pos(&engine_mixed, Some(&mask_mixed)),
            pick_pos(&engine_mixed, None),
        ];
        let base_seq = [
            pick_pos(&engine_base, None),
            pick_pos(&engine_base, None),
            pick_pos(&engine_base, None),
        ];
        assert_eq!(
            mixed_seq, base_seq,
            "uncached and StalledMask retries must advance one shared cursor identically"
        );
        assert!(
            mixed_seq == [12, 13, 12] || mixed_seq == [13, 12, 13],
            "two surviving workers must alternate across three retries: {mixed_seq:?}"
        );

        // Empty-after-exclusion stalled mask must also match an empty stalled slice.
        let engine_mixed = preset("round_robin");
        let engine_base = preset("round_robin");
        let tried_only = engine_mixed
            .stalled_mask(members.lent(), &[0])
            .expect("single-row mask");
        let pick_empty_equiv = |engine: &InProcess, mask: Option<&StalledMask>| {
            let mut req = request();
            req.facts.attempt = 1;
            req.facts.tried = &tried;
            req.constraints.stalled = mask.map_or(&[][..], StalledMask::stalled);
            req.constraints.demands = Demands {
                native_realtime: true,
                ..Demands::default()
            };
            let decided = if let Some(mask) = mask {
                let asks = MaskedAsks {
                    request: req,
                    members: &members,
                    mask,
                };
                engine.decide_under(GatewayId::LOCAL, &asks, Instant::now())
            } else {
                let asks = Asks::of(req, Some(&members));
                engine.decide_under(GatewayId::LOCAL, &asks, Instant::now())
            }
            .expect("decides");
            decided
                .whole()
                .expect("whole")
                .0
                .decision
                .pick()
                .expect("pick")
                .targets
                .first()
                .expect("target")
                .position
        };
        let mixed_empty = [
            pick_empty_equiv(&engine_mixed, None),
            pick_empty_equiv(&engine_mixed, Some(&tried_only)),
            pick_empty_equiv(&engine_mixed, None),
        ];
        let base_empty = [
            pick_empty_equiv(&engine_base, None),
            pick_empty_equiv(&engine_base, None),
            pick_empty_equiv(&engine_base, None),
        ];
        assert_eq!(
            mixed_empty, base_empty,
            "all-excluded StalledMask must share cursor with empty stalled slice"
        );
        assert_ne!(mixed_empty[0], mixed_empty[1]);
    }

    // Cached vetoes outside a demand-narrowed projection must not split the retry rotation.
    {
        let engine_mixed = preset("round_robin");
        let engine_base = preset("round_robin");
        let list = pool(16);
        let mut facts = vec![FixedFacts::default(); 16];
        for (i, fact) in facts.iter_mut().enumerate() {
            fact.demands.support.native_realtime = true;
            fact.vision = i < 4;
        }
        let members = PublishedList::stating(Arc::clone(&list), facts.into_boxed_slice());
        let mask_in_m = engine_mixed
            .stalled_mask(members.lent(), &[2])
            .expect("mask_in");
        let mask_extra_m = engine_mixed
            .stalled_mask(members.lent(), &[2, 4])
            .expect("mask_extra");
        let mask_in_b = engine_base
            .stalled_mask(members.lent(), &[2])
            .expect("mask_in");
        let tried = [worker_id(list[0].as_ref())];
        let pick_with = |engine: &InProcess, mask: &StalledMask| {
            let mut req = request();
            req.facts.attempt = 1;
            req.facts.tried = &tried;
            req.constraints.stalled = mask.stalled();
            req.constraints.demands = Demands {
                native_realtime: true,
                vision: true,
                ..Demands::default()
            };
            let asks = MaskedAsks {
                request: req,
                members: &members,
                mask,
            };
            engine
                .decide_under(GatewayId::LOCAL, &asks, Instant::now())
                .expect("decides")
                .whole()
                .expect("whole")
                .0
                .decision
                .pick()
                .expect("pick")
                .targets
                .first()
                .expect("target")
                .position
        };
        let mixed_seq = [
            pick_with(&engine_mixed, &mask_in_m),
            pick_with(&engine_mixed, &mask_extra_m),
            pick_with(&engine_mixed, &mask_in_m),
        ];
        let base_seq = [
            pick_with(&engine_base, &mask_in_b),
            pick_with(&engine_base, &mask_in_b),
            pick_with(&engine_base, &mask_in_b),
        ];
        assert_eq!(
            mixed_seq, base_seq,
            "off-projection veto in StalledMask must not split projected cursor"
        );
        assert!(
            mixed_seq == [1, 3, 1] || mixed_seq == [3, 1, 3],
            "two surviving projected workers must alternate across three retries: {mixed_seq:?}"
        );
    }

    // Excluded engine with no projected ranks must not alter the projected retry cursor.
    {
        let engine_mixed = preset("round_robin");
        let engine_base = preset("round_robin");
        let list = pool(16);
        let mut facts = vec![FixedFacts::default(); 16];
        for (i, fact) in facts.iter_mut().enumerate() {
            fact.demands.support.native_realtime = true;
            fact.vision = i < 4;
        }
        let members = PublishedList::stating(Arc::clone(&list), facts.into_boxed_slice());
        let tried = [worker_id(list[0].as_ref())];
        let off_engine = [worker_id(list[4].as_ref())];
        let pick_projected = |engine: &InProcess, tried_engines: &[WorkerId]| {
            let own = engine.loaded();
            let pool_members = own.members_of(members.lent());
            let mut place_req = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
            place_req.tried = &tried;
            place_req.tried_engines = tried_engines;
            place_req.demands = Demands {
                native_realtime: true,
                vision: true,
                ..Demands::default()
            };
            let made = Made::new(engine, &place_req, &[]);
            let mut req = made.make(&own.document.spec);
            req.facts.attempt = 1;
            let decision = decide_lent(
                own,
                &mut req,
                pool_members,
                &made,
                Some(&made),
                None,
                Instant::now(),
                WithoutShadow,
                None,
            );
            decision
                .pick()
                .expect("pick")
                .targets
                .first()
                .expect("target")
                .position
        };
        let mixed_seq = [
            pick_projected(&engine_mixed, &[]),
            pick_projected(&engine_mixed, &off_engine),
            pick_projected(&engine_mixed, &[]),
        ];
        let base_seq = [
            pick_projected(&engine_base, &[]),
            pick_projected(&engine_base, &[]),
            pick_projected(&engine_base, &[]),
        ];
        assert_eq!(
            mixed_seq, base_seq,
            "adding an off-projection excluded engine must advance the exact same cursor"
        );
        assert_ne!(mixed_seq[0], mixed_seq[1]);
        assert!(mixed_seq.iter().all(|&p| p > 0 && p < 4));
    }

    // Demand-narrowed StalledMask keeps hard-excluded retries O(1) as pool size grows.
    {
        use crate::engine::framework::{DRAWN_FALLBACK_SCANS, HARD_CANDIDATE_READS};
        for size in [16usize, 64, 256] {
            let engine = preset("round_robin");
            let list = pool(size);
            let mut facts = vec![FixedFacts::default(); size];
            for (i, fact) in facts.iter_mut().enumerate() {
                fact.demands.support.native_realtime = true;
                fact.vision = i.is_multiple_of(2);
            }
            let members = PublishedList::stating(Arc::clone(&list), facts.into_boxed_slice());
            let demands = Demands {
                native_realtime: true,
                vision: true,
                ..Demands::default()
            };
            let stalled: Vec<u32> = (0..size as u32).step_by(4).collect();
            let mask = engine
                .stalled_mask_for_demands(members.lent(), demands, &stalled)
                .expect("demand-bound mask");
            let tried = [worker_id(list[2].as_ref())];
            let mut req = request();
            req.facts.attempt = 1;
            req.facts.tried = &tried;
            req.constraints.stalled = mask.stalled();
            req.constraints.demands = demands;
            let asks = MaskedAsks {
                request: req,
                members: &members,
                mask: &mask,
            };
            HARD_CANDIDATE_READS.with(|r| r.set(0));
            DRAWN_FALLBACK_SCANS.with(|s| s.set(0));
            let picked = engine
                .decide_under(GatewayId::LOCAL, &asks, Instant::now())
                .expect("decides")
                .whole()
                .expect("whole")
                .0
                .decision
                .pick()
                .expect("pick")
                .targets
                .first()
                .expect("target")
                .position;
            assert!(picked.is_multiple_of(2) && !picked.is_multiple_of(4) && picked != 2);
            let reads = HARD_CANDIDATE_READS.with(Cell::get);
            assert!(
                reads <= 14,
                "demand-narrowed StalledMask must stay O(1) at size={size} (reads={reads})"
            );
            assert_eq!(
                DRAWN_FALLBACK_SCANS.with(Cell::get),
                0,
                "demand-narrowed StalledMask must not fall back at size={size}"
            );
        }
    }

    // Projected multi-rank DP retries compute excluded_digest in O(1) per engine via ProjectedEngines.
    {
        use smg_worker::{test_support::BasicWorkerBuilder, worker::WorkerStatus};

        use crate::engine::records::EXCLUDED_RANK_READS;

        for dp_size in [4usize, 32, 128] {
            let engine = preset("round_robin");
            let mut workers: Vec<Arc<dyn Worker>> = Vec::with_capacity(dp_size * 3);
            let mut facts = Vec::with_capacity(dp_size * 3);
            for group in 0..3usize {
                let base = format!("grpc://dp-proj-{dp_size}-g{group}:50051");
                for rank in 0..dp_size {
                    let w: Arc<dyn Worker> = Arc::new(
                        BasicWorkerBuilder::new(base.clone())
                            .dp_config(rank, dp_size)
                            .status(WorkerStatus::Ready)
                            .build(),
                    );
                    workers.push(w);
                    let mut f = FixedFacts::default();
                    f.demands.support.native_realtime = true;
                    f.vision = rank.is_multiple_of(2);
                    facts.push(f);
                }
            }
            let list: Arc<[Arc<dyn Worker>]> = workers.into();
            let members = PublishedList::stating(Arc::clone(&list), facts.into_boxed_slice());
            let own = engine.loaded();
            let pool_members = own.members_of(members.lent());
            let tried_engines = [worker_id(list[0].as_ref())];
            let mut place_req = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
            place_req.tried_engines = &tried_engines;
            place_req.demands = Demands {
                native_realtime: true,
                vision: true,
                ..Demands::default()
            };
            let made = Made::new(&engine, &place_req, &[]);
            let mut req = made.make(&own.document.spec);
            req.facts.attempt = 1;
            EXCLUDED_RANK_READS.with(|r| r.set(0));
            let picked = decide_lent(
                own,
                &mut req,
                pool_members,
                &made,
                Some(&made),
                None,
                Instant::now(),
                WithoutShadow,
                None,
            )
            .pick()
            .expect("pick")
            .targets
            .first()
            .expect("target")
            .position;
            assert!(picked as usize >= dp_size && (picked as usize).is_multiple_of(2));
            assert_eq!(
                EXCLUDED_RANK_READS.with(Cell::get),
                0,
                "projected DP retry must use ProjectedEngines without walking ranks (dp_size={dp_size})"
            );
        }
    }

    // Empty demand cut in `stalled_mask_for_demands` preserves vetoes for standalone prefill
    // (which clears the output window bound so all workers become eligible).
    {
        use crate::engine::{demands::DemandFacts, view::Phase};

        let engine = preset("round_robin");
        let list = pool(4);
        let mut facts = vec![FixedFacts::default(); 4];
        for fact in &mut facts {
            fact.demands = DemandFacts {
                window: 8,
                ..DemandFacts::default()
            };
            fact.demands.support.native_realtime = true;
        }
        let members = PublishedList::stating(Arc::clone(&list), facts.into_boxed_slice());
        let demands = Demands {
            native_realtime: true,
            input_window: 4,
            output_window: 64,
            ..Demands::default()
        };
        let mask = engine
            .stalled_mask_for_demands(members.lent(), demands, &[0, 1])
            .expect("mask preserved on empty demand cut");
        assert_eq!(mask.stalled(), &[0, 1]);
        let tried = [worker_id(list[2].as_ref())];
        for _ in 0..4 {
            let mut req = request();
            req.facts.phase = Phase::Prefill;
            req.facts.attempt = 1;
            req.facts.tried = &tried;
            req.constraints.stalled = mask.stalled();
            req.constraints.demands = demands;
            let asks = MaskedAsks {
                request: req,
                members: &members,
                mask: &mask,
            };
            let picked = engine
                .decide_under(GatewayId::LOCAL, &asks, Instant::now())
                .expect("decides")
                .whole()
                .expect("whole")
                .0
                .decision
                .pick()
                .expect("pick")
                .targets
                .first()
                .expect("target")
                .position;
            assert_eq!(picked, 3, "standalone prefill must honor preserved vetoes");
        }
    }

    // Over-64 demand kinds produce `HeldPlaces::Own`; `StalledMask` must stay unbound so a freed
    // `Vec` address can never alias a later equal-length projection.
    {
        use crate::engine::demands::DemandFacts;

        let engine = preset("round_robin");
        let list = pool(65);
        let mut facts = Vec::with_capacity(65);
        for i in 0..65usize {
            let mut f = FixedFacts::default();
            let win = 100 + i as u32;
            f.demands = DemandFacts {
                window: win,
                ..DemandFacts::default()
            };
            f.demands.support.native_realtime = true;
            facts.push(f);
        }
        let members = PublishedList::stating(Arc::clone(&list), facts.into_boxed_slice());
        let demands = Demands {
            native_realtime: true,
            input_window: 160,
            ..Demands::default()
        };
        let mask = engine
            .stalled_mask_for_demands(members.lent(), demands, &[60, 62])
            .expect("unbound mask for >64 kinds");
        assert_eq!(mask.stalled(), &[60, 62]);
        let own = engine.loaded();
        let records = own
            .members_of(members.lent())
            .records(&own.document.spec, &own.clock);
        let other_slice = [60u32, 61, 62, 63, 64];
        assert!(!mask.matches_projection(records.serial(), Some(&other_slice), mask.stalled()));
        assert!(!mask.matches_projection(records.serial(), None, mask.stalled()));
        let tried = [worker_id(list[61].as_ref())];
        let mut req = request();
        req.facts.attempt = 1;
        req.facts.tried = &tried;
        req.constraints.stalled = mask.stalled();
        req.constraints.demands = demands;
        let asks = MaskedAsks {
            request: req,
            members: &members,
            mask: &mask,
        };
        let picked = engine
            .decide_under(GatewayId::LOCAL, &asks, Instant::now())
            .expect("decides")
            .whole()
            .expect("whole")
            .0
            .decision
            .pick()
            .expect("pick")
            .targets
            .first()
            .expect("target")
            .position;
        assert!(picked == 63 || picked == 64);
    }

    // Interleaved permutations [X, A, B] and [X, B, A] with X tried must not collide on a shared
    // slot-indexed retry cursor or starve either survivor (both with and without PoolFacts::order_key).
    {
        use crate::{
            engine::{
                framework::Scratch,
                view::{
                    Candidate, Constraints, HardExclusions, MaskDigest, PoolFacts, RequestFacts,
                },
                Role,
            },
            policies::round_robin::SET_KEY_READS,
        };

        let engine = preset("round_robin");
        let list_ab = pool(3);
        let list_ba: Arc<[Arc<dyn Worker>]> = Arc::from([
            Arc::clone(&list_ab[0]),
            Arc::clone(&list_ab[2]),
            Arc::clone(&list_ab[1]),
        ]);
        let mut fact = FixedFacts::default();
        fact.demands.support.native_realtime = true;
        let members_ab = PublishedList::stating(Arc::clone(&list_ab), vec![fact; 3].into());
        let members_ba = PublishedList::stating(Arc::clone(&list_ba), vec![fact; 3].into());
        let tried = [worker_id(list_ab[0].as_ref())];
        let id_a = worker_id(list_ab[1].as_ref());
        let id_b = worker_id(list_ab[2].as_ref());
        let pick_from = |members: &PublishedList| {
            let mut req = request();
            req.facts.attempt = 1;
            req.facts.tried = &tried;
            req.constraints.demands = Demands {
                native_realtime: true,
                ..Demands::default()
            };
            let asks = Asks::of(req, Some(members));
            engine
                .decide_under(GatewayId::LOCAL, &asks, Instant::now())
                .expect("decides")
                .whole()
                .expect("whole")
                .0
                .decision
                .pick()
                .expect("pick")
                .targets
                .first()
                .expect("target")
                .id
        };
        SET_KEY_READS.with(|r| r.set(0));
        let mut picks_ab = Vec::new();
        let mut picks_ba = Vec::new();
        for _ in 0..4 {
            picks_ab.push(pick_from(&members_ab));
            picks_ba.push(pick_from(&members_ba));
        }
        assert_eq!(SET_KEY_READS.with(Cell::get), 0);
        assert!(
            picks_ab.contains(&id_a) && picks_ab.contains(&id_b),
            "interleaved [X,A,B] retries must visit both A and B: {picks_ab:?}"
        );
        assert!(
            picks_ba.contains(&id_a) && picks_ba.contains(&id_b),
            "interleaved [X,B,A] retries must visit both A and B: {picks_ba:?}"
        );

        // Direct Engine::decide_hard with PoolFacts::order_key == None also distinguishes order.
        let raw_engine = engine.loaded().document.spec.engine();
        let row = |pos: u32, id: WorkerId, dp_rank: u16| Candidate {
            dp_rank,
            ..Candidate::ready(pos, id, Role::Single)
        };
        let rows_ab = [
            row(0, WorkerId(10), 0),
            row(1, WorkerId(11), 0),
            row(2, WorkerId(12), 0),
        ];
        let rows_ba = [
            row(0, WorkerId(10), 0),
            row(1, WorkerId(12), 0),
            row(2, WorkerId(11), 0),
        ];
        let mut scratch = Scratch::default();
        let hard = HardExclusions {
            places: &[0],
            ..HardExclusions::default()
        };
        let cx = Constraints {
            hard_excluded: Some(&hard),
            ..Constraints::default()
        };
        let facts = RequestFacts {
            model: MODEL,
            attempt: 1,
            ..RequestFacts::default()
        };
        let pool_facts = PoolFacts {
            pool_size: 3,
            ..PoolFacts::default()
        };
        let mut raw_ab = Vec::new();
        let mut raw_ba = Vec::new();
        for _ in 0..4 {
            raw_ab.push(
                raw_engine
                    .decide_hard(&facts, &pool_facts, &rows_ab, &cx, &mut scratch)
                    .pick()
                    .expect("ab")
                    .targets
                    .first()
                    .expect("target")
                    .id,
            );
            raw_ba.push(
                raw_engine
                    .decide_hard(&facts, &pool_facts, &rows_ba, &cx, &mut scratch)
                    .pick()
                    .expect("ba")
                    .targets
                    .first()
                    .expect("target")
                    .id,
            );
        }
        assert!(
            raw_ab.contains(&WorkerId(11)) && raw_ab.contains(&WorkerId(12)),
            "direct [X,A,B] must not starve either survivor: {raw_ab:?}"
        );
        assert!(
            raw_ba.contains(&WorkerId(11)) && raw_ba.contains(&WorkerId(12)),
            "direct [X,B,A] must not starve either survivor: {raw_ba:?}"
        );

        // Distinct `(WorkerId, dp_rank)` pairs whose XOR-shifted or symmetric-mix keys would
        // collide (`(1, 0)` vs `((1 << 48) | 1, 1)` and `(S, 0)` vs `(S ^ 1, 1)`) must produce
        // distinct veto digests and non-colliding retry cursors both directly and via PoolRecords.
        const SALT: u64 = 0x517C_C1B7_2722_0A95;
        for (id_lo, rank_lo, id_hi, rank_hi) in [
            (WorkerId(1), 0u16, WorkerId((1u64 << 48) | 1), 1u16),
            (WorkerId(SALT), 0u16, WorkerId(SALT ^ 1), 1u16),
        ] {
            let rows_rank = [
                row(0, WorkerId(99), 0),
                row(1, id_lo, rank_lo),
                row(2, id_hi, rank_hi),
                row(3, WorkerId(100), 0),
            ];
            let mut d_lo = MaskDigest::EMPTY;
            d_lo.add_row(&rows_rank[1]);
            let mut d_hi = MaskDigest::EMPTY;
            d_hi.add_row(&rows_rank[2]);
            assert_ne!(
                d_lo, d_hi,
                "({id_lo:?}, {rank_lo}) and ({id_hi:?}, {rank_hi}) must have distinct MaskDigest"
            );
            let mut picks_veto_lo = Vec::new();
            let mut picks_veto_hi = Vec::new();
            let pool_rank = PoolFacts {
                pool_size: 4,
                order_key: Some(MaskDigest::snapshot_ordered_all(&rows_rank)),
                ..PoolFacts::default()
            };
            for _ in 0..4 {
                let cx_lo = Constraints {
                    stalled: &[1],
                    hard_excluded: Some(&hard),
                    ..Constraints::default()
                };
                let cx_hi = Constraints {
                    stalled: &[2],
                    hard_excluded: Some(&hard),
                    ..Constraints::default()
                };
                picks_veto_lo.push(
                    raw_engine
                        .decide_hard(&facts, &pool_rank, &rows_rank, &cx_lo, &mut scratch)
                        .pick()
                        .expect("lo")
                        .targets
                        .first()
                        .expect("target")
                        .id,
                );
                picks_veto_hi.push(
                    raw_engine
                        .decide_hard(&facts, &pool_rank, &rows_rank, &cx_hi, &mut scratch)
                        .pick()
                        .expect("hi")
                        .targets
                        .first()
                        .expect("target")
                        .id,
                );
            }
            assert!(
                picks_veto_lo.contains(&id_hi) && picks_veto_lo.contains(&WorkerId(100)),
                "vetoing ({id_lo:?}, {rank_lo}) must rotate across both survivors: {picks_veto_lo:?}"
            );
            assert!(
                picks_veto_hi.contains(&id_lo) && picks_veto_hi.contains(&WorkerId(100)),
                "vetoing ({id_hi:?}, {rank_hi}) must rotate across both survivors: {picks_veto_hi:?}"
            );
        }

        // Also exercise `PoolRecords::facts` (`PoolFacts::order_key`) with `(1, 0)` vs
        // `((1 << 48) | 1, 1)` so cached snapshot order/member keys are verified end-to-end.
        {
            use smg_worker::test_support::BasicWorkerBuilder;

            let workers: Arc<[Arc<dyn Worker>]> = Arc::from([
                Arc::new(
                    BasicWorkerBuilder::new("http://rank-collision-0:8000")
                        .status(WorkerStatus::Ready)
                        .build(),
                ) as Arc<dyn Worker>,
                Arc::new(
                    BasicWorkerBuilder::new("http://rank-collision-1:8000")
                        .dp_config(0, 2)
                        .status(WorkerStatus::Ready)
                        .build(),
                ) as Arc<dyn Worker>,
                Arc::new(
                    BasicWorkerBuilder::new("http://rank-collision-2:8000")
                        .dp_config(1, 2)
                        .status(WorkerStatus::Ready)
                        .build(),
                ) as Arc<dyn Worker>,
                Arc::new(
                    BasicWorkerBuilder::new("http://rank-collision-3:8000")
                        .status(WorkerStatus::Ready)
                        .build(),
                ) as Arc<dyn Worker>,
            ]);
            let mut rank_facts = vec![FixedFacts::default(); 4];
            rank_facts[0].id = Some(WorkerId(99));
            rank_facts[1].id = Some(WorkerId(1));
            rank_facts[2].id = Some(WorkerId((1u64 << 48) | 1));
            rank_facts[3].id = Some(WorkerId(100));
            for f in &mut rank_facts {
                f.demands.support.native_realtime = true;
            }
            let members = PublishedList::stating(Arc::clone(&workers), rank_facts.into());
            let mut seen_lo = Vec::new();
            let mut seen_hi = Vec::new();
            for _ in 0..4 {
                let mut r_lo = request();
                r_lo.facts.attempt = 1;
                r_lo.facts.tried = &[WorkerId(99)];
                r_lo.constraints.stalled = &[1];
                r_lo.constraints.demands.native_realtime = true;
                seen_lo.push(
                    decided(&engine, &Asks::of(r_lo, Some(&members)))
                        .decision
                        .pick()
                        .expect("lo")
                        .targets
                        .first()
                        .expect("t")
                        .id,
                );
                let mut r_hi = request();
                r_hi.facts.attempt = 1;
                r_hi.facts.tried = &[WorkerId(99)];
                r_hi.constraints.stalled = &[2];
                r_hi.constraints.demands.native_realtime = true;
                seen_hi.push(
                    decided(&engine, &Asks::of(r_hi, Some(&members)))
                        .decision
                        .pick()
                        .expect("hi")
                        .targets
                        .first()
                        .expect("t")
                        .id,
                );
            }
            assert!(
                seen_lo.contains(&WorkerId((1u64 << 48) | 1)) && seen_lo.contains(&WorkerId(100))
            );
            assert!(seen_hi.contains(&WorkerId(1)) && seen_hi.contains(&WorkerId(100)));
        }
    }

    // Whole-pass round-robin retries behind a custom/plugin filter with alternating survivor masks
    // (`[1, 2]` vs `[3, 4]`, row 0 tried) must keep survivor-keyed rotation and not starve 2 or 4.
    {
        use std::sync::atomic::{AtomicBool, Ordering};

        use crate::{
            document::spec::Needs,
            engine::{
                framework::{Binding, Engine, Filter, Plan, Profile, Scratch},
                view::{
                    Candidate, Constraints, HardExclusions, MaskDigest, PoolFacts, RequestFacts,
                },
                Role,
            },
            policies::round_robin::RoundRobin,
            stages::filters::Healthy,
        };

        #[derive(Debug)]
        struct AlternatingMaskFilter(Arc<AtomicBool>);

        impl Filter for AlternatingMaskFilter {
            fn name(&self) -> &'static str {
                "alternating-mask"
            }

            fn keep(
                &self,
                _facts: &RequestFacts<'_>,
                candidate: &Candidate,
                _cx: &Constraints<'_>,
            ) -> bool {
                let first_pair = self.0.load(Ordering::Relaxed);
                if first_pair {
                    matches!(candidate.position, 1 | 2)
                } else {
                    matches!(candidate.position, 3 | 4)
                }
            }
        }

        let toggle = Arc::new(AtomicBool::new(true));
        let mut eng = Engine::new(
            vec![Profile {
                name: "masked-rr".to_owned(),
                filters: vec![
                    Box::new(Healthy),
                    Box::new(AlternatingMaskFilter(Arc::clone(&toggle))),
                ],
                scorers: vec![],
                picker: Box::new(RoundRobin::new()),
            }],
            vec![Binding {
                model: "*".into(),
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
        eng.made_by_a_catalog();
        let rows: Vec<Candidate> = (0..5_u32)
            .map(|p| Candidate::ready(p, WorkerId(100 + u64::from(p)), Role::Single))
            .collect();
        let hard = HardExclusions {
            places: &[0],
            ..HardExclusions::default()
        };
        let cx = Constraints {
            hard_excluded: Some(&hard),
            ..Constraints::default()
        };
        let facts = RequestFacts {
            model: MODEL,
            attempt: 1,
            ..RequestFacts::default()
        };
        let pool_facts = PoolFacts {
            pool_size: 5,
            order_key: Some(MaskDigest::snapshot_ordered_all(&rows)),
            ..PoolFacts::default()
        };
        let mut scratch = Scratch::default();
        let mut mask_a = Vec::new();
        let mut mask_b = Vec::new();
        for _ in 0..4 {
            toggle.store(true, Ordering::Relaxed);
            mask_a.push(
                eng.decide_hard(&facts, &pool_facts, &rows, &cx, &mut scratch)
                    .pick()
                    .expect("mask a")
                    .targets
                    .first()
                    .expect("t")
                    .position,
            );
            toggle.store(false, Ordering::Relaxed);
            mask_b.push(
                eng.decide_hard(&facts, &pool_facts, &rows, &cx, &mut scratch)
                    .pick()
                    .expect("mask b")
                    .targets
                    .first()
                    .expect("t")
                    .position,
            );
        }
        assert!(
            mask_a.contains(&1) && mask_a.contains(&2),
            "alternating plugin mask [1, 2] must not starve either worker: {mask_a:?}"
        );
        assert!(
            mask_b.contains(&3) && mask_b.contains(&4),
            "alternating plugin mask [3, 4] must not starve either worker: {mask_b:?}"
        );

        // Rank-zero IDs differing only by bit 63 (`[1, 2]` vs `[H+1, H+2]`) must not collide.
        const H: u64 = 1u64 << 63;
        let msb_rows = [
            Candidate::ready(0, WorkerId(0), Role::Single),
            Candidate::ready(1, WorkerId(1), Role::Single),
            Candidate::ready(2, WorkerId(2), Role::Single),
            Candidate::ready(3, WorkerId(H + 1), Role::Single),
            Candidate::ready(4, WorkerId(H + 2), Role::Single),
        ];
        assert_ne!(
            RoundRobin::set_key(&msb_rows, &[1, 2]),
            RoundRobin::set_key(&msb_rows, &[3, 4]),
            "MSB-flipped rank-zero survivor pairs must hash to distinct rotation keys"
        );
        let msb_pool_facts = PoolFacts {
            pool_size: 5,
            order_key: Some(MaskDigest::snapshot_ordered_all(&msb_rows)),
            ..PoolFacts::default()
        };
        let mut msb_a = Vec::new();
        let mut msb_b = Vec::new();
        for _ in 0..4 {
            toggle.store(true, Ordering::Relaxed);
            msb_a.push(
                eng.decide_hard(&facts, &msb_pool_facts, &msb_rows, &cx, &mut scratch)
                    .pick()
                    .expect("msb a")
                    .targets
                    .first()
                    .expect("t")
                    .position,
            );
            toggle.store(false, Ordering::Relaxed);
            msb_b.push(
                eng.decide_hard(&facts, &msb_pool_facts, &msb_rows, &cx, &mut scratch)
                    .pick()
                    .expect("msb b")
                    .targets
                    .first()
                    .expect("t")
                    .position,
            );
        }
        assert!(
            msb_a.contains(&1) && msb_a.contains(&2),
            "MSB pair [1, 2] must rotate without starving either worker: {msb_a:?}"
        );
        assert!(
            msb_b.contains(&3) && msb_b.contains(&4),
            "MSB pair [H+1, H+2] must rotate without starving either worker: {msb_b:?}"
        );
    }
}
