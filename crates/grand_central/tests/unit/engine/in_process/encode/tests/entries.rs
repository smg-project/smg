//! Both entries must agree with the lists on the pair and each key's encoder. Only the
//! leasing entry issues a lease, one per pair, and only the pair's sides get issue notifications.
//! An encode shed, wire decline or picker panic must leave no placed keys, consume no lease ID
//! and send no issue notification.

use super::*;
use crate::engine::in_process::sheds::tests::rows as shed_rows;

/// Compare engines at the same decision number so their picks line up.
#[test]
fn the_engines_entry_answers_as_the_three_lists_and_issues_the_pairs_lease_alone() {
    let ((alone, unheard), (leasing, heard)) = (hearing(2, 2, 2), hearing(2, 2, 2));
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item-a"), Identity::plain("item-b")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let (mut placed, mut theirs) = (EncodePlaced::new(), EncodePlaced::new());
    let now = Instant::now();
    let places = |placed: &EncodePlaced| -> Vec<usize> {
        let encoders = placed.encoders().iter();
        encoders.map(|target| target.position as usize).collect()
    };
    for _ in 0..3 {
        let (decision, _, encoders) = alone.decide(said, &keys, None, &mut theirs);
        let asks = leasing.asks(said);
        let entry = &leasing.engine;
        let decided = entry.decide_encode_at(&asks, items, &mut placed, || now);
        let (decided, later) = decided.expect("a decision");
        assert!(
            decided.lease.is_some() && !later,
            "the pick's pair is leased"
        );
        assert_eq!(pair_of(&decided.decision), pair_of(&decision));
        assert_eq!((places(&placed), encoders.len()), (encoders, 2));
    }
    assert_eq!(
        leasing.engine.leases.0.load(Ordering::Relaxed),
        LeaseId::OWN + 3
    );
    assert_eq!(*heard.lock(), [Side::Prefill, Side::Decode].repeat(3));
    let (decision, _, encoders) = alone.decide(said, &keys, None, &mut theirs);
    let asks = leasing.asks(said);
    let entry = &leasing.engine;
    let mut placed = EncodePlaced::new();
    let unleased = entry.decide_encode_without_lease(&asks, items, &mut placed, now);
    assert_eq!(pair_of(&unleased.expect("a decision")), pair_of(&decision));
    assert_eq!((places(&placed), encoders.len()), (encoders, 2));
    assert_eq!(
        leasing.engine.leases.0.load(Ordering::Relaxed),
        LeaseId::OWN + 3
    );
    assert_eq!((heard.lock().len(), unheard.lock().len()), (6, 0));
}

/// A request snapshot overrides the latest one read by the engine's task on all three lists.
/// The classic router's stock encode policy scores its two draws from its own snapshot.
#[tokio::test(start_paused = true)]
async fn the_engines_entries_read_the_load_reports_a_pairs_first_decision_reads() {
    let mut host = Host::of(2, 2, 2);
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let now = Instant::now();
    let named = |host: &Host| {
        let (asks, mut placed) = (host.asks(said), EncodePlaced::new());
        let leased = host
            .engine
            .decide_encode_at(&asks, items, &mut placed, || now);
        let (leased, _) = leased.expect("a decision");
        let leased = (pair_of(&leased.decision), placed.encoders()[0].position);
        let alone = host
            .engine
            .decide_encode_without_lease(&asks, items, &mut placed, now);
        let alone = pair_of(&alone.expect("a decision"));
        assert_eq!(leased, (alone, placed.encoders()[0].position));
        leased
    };
    let at = |short: usize| (Some((short, short)), short as u32);
    for short in [0, 1] {
        host.loads = Some(reports(short));
        assert_eq!(named(&host), at(short));
    }
    host.loads = None;
    let mut channel = None;
    let feed = TestFeed::attached_to(|loads| channel = loads);
    host.engine.set_loads(channel.expect("the feed's channel"));
    for short in [1, 0] {
        feed.publish(&queues(short).into_iter().collect());
        let step = Duration::from_millis(1);
        assert!(tokio::time::timeout(step, host.engine.run()).await.is_err());
        assert_eq!(named(&host), at(short));
    }
    host.loads = Some(reports(1));
    assert_eq!(named(&host), at(1));
}

/// When wires are specified, the host must restrict both pair lists to them even without items.
/// One incompatible worker causes a decline here. The classic router skips that worker.
#[test]
fn a_request_shed_or_declined_by_its_wires_issues_nothing_and_places_no_key() {
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let mut placed = EncodePlaced::new();
    let now = Instant::now();
    let (host, heard) = hearing(2, 2, 2);
    host.worker(2, 0).set_status(WorkerStatus::NotReady);
    host.worker(2, 1).set_status(WorkerStatus::NotReady);
    let asks = host.asks(said);
    let entry = &host.engine;
    let decided = entry.decide_encode_at(&asks, items, &mut placed, || now);
    let (decided, _) = decided.expect("a decision");
    assert_eq!(gap(&decided.decision), Some("encoders"));
    assert!(decided.lease.is_none() && placed.encoders().is_empty());
    assert_eq!(entry.leases.0.load(Ordering::Relaxed), LeaseId::OWN);
    assert!(heard.lock().is_empty());
    let shed = r#"smg_policy_sheds_total{reason="no-endpoints",name="encoders"} 1"#;
    assert_eq!(shed_rows(entry), [shed], "the shed handed over");
    // Only the first worker on the selected side uses gRPC. The others use HTTP.
    for list in 0..2 {
        let (mut host, heard) = hearing(2, 2, 2);
        host.lists[list] = first_dialed_over_grpc(&host, list);
        let held_to = |wires| Asks {
            wires,
            ..host.asks(said)
        };
        let entry = &host.engine;
        for wires in [WireModes::HTTP, WireModes::GRPC, WireModes::ZMQ] {
            let both = held_to(WireModes::HTTP.union(WireModes::GRPC));
            let decided = entry.decide_encode_at(&both, items, &mut placed, || now);
            let (decided, _) = decided.expect("a decision");
            assert!(decided.lease.is_some(), "list {list}");
            assert_eq!(placed.encoders().len(), 1, "list {list}");
            let asks = held_to(wires);
            let leased = entry.decide_encode_at(&asks, items, &mut placed, || now);
            let (leased, _) = leased.expect("a decision");
            let named = declined_under(&leased.decision);
            assert_eq!(named, Some(WIRES), "list {list}, {wires:?}");
            assert!(leased.lease.is_none(), "list {list}, {wires:?}");
            assert!(placed.encoders().is_empty(), "list {list}, {wires:?}");
            let unleased = entry.decide_encode_without_lease(&asks, items, &mut placed, now);
            let named = declined_under(&unleased.expect("a decision"));
            assert_eq!(named, Some(WIRES), "list {list}, {wires:?}");
        }
        let (asks, none) = (held_to(WireModes::HTTP), EncodeItems::default());
        let decided = entry.decide_encode_at(&asks, none, &mut placed, || now);
        let (decided, _) = decided.expect("a decision");
        assert_eq!(declined_under(&decided.decision), Some(WIRES));
        assert!(decided.lease.is_none(), "list {list}");
        assert_eq!(entry.leases.0.load(Ordering::Relaxed), LeaseId::OWN + 3);
        assert_eq!(*heard.lock(), [Side::Prefill, Side::Decode].repeat(3));
        // Only the leasing entry counts the sheds and declines it returns, by reason and name.
        // The caller answers for the other entry.
        let declines =
            format!("smg_policy_sheds_total{{reason=\"policy-declined\",name=\"{WIRES}\"}} 4");
        assert_eq!(shed_rows(entry), [declines], "list {list}");
    }
}

/// Encoder facts are indexed by original list position, so the engine must filter encoders
/// itself. The classic router also checks the wire alongside other encoder requirements.
#[test]
fn an_item_is_placed_on_an_encoder_dialed_on_a_wire_its_request_states() {
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let mut placed = EncodePlaced::new();
    let now = Instant::now();
    let (mut host, heard) = hearing(2, 2, 2);
    host.lists[2] = first_dialed_over_grpc(&host, 2);
    let queue = |url: &str, queued| (url.to_owned(), one_rank_load(queued, 0.1, 1_000.0));
    let queues = vec![queue(host.worker(2, 0).url(), 0), queue(&url(2, 1), 90_000)];
    host.loads = Some(LoadSnapshot::from_loads_for_test(queues));
    let held_to = |wires| Asks {
        wires,
        ..host.asks(said)
    };
    let entry = &host.engine;
    let places = |placed: &EncodePlaced| -> Vec<u32> {
        let encoders = placed.encoders().iter();
        encoders.map(|target| target.position).collect()
    };
    let both = held_to(WireModes::HTTP.union(WireModes::GRPC));
    let decided = entry.decide_encode_at(&both, items, &mut placed, || now);
    let (decided, _) = decided.expect("a decision");
    assert!(decided.lease.is_some());
    assert_eq!(places(&placed), [0], "the shorter queue");
    let http = held_to(WireModes::HTTP);
    for _ in 0..3 {
        let leased = entry.decide_encode_at(&http, items, &mut placed, || now);
        let (leased, _) = leased.expect("a decision");
        assert!(leased.lease.is_some());
        assert_eq!(places(&placed), [1]);
        let unleased = entry.decide_encode_without_lease(&http, items, &mut placed, now);
        assert!(unleased.expect("a decision").pick().is_some());
        assert_eq!(places(&placed), [1]);
    }
    for wires in [WireModes::GRPC, WireModes::ZMQ] {
        let asks = held_to(wires);
        let leased = entry.decide_encode_at(&asks, items, &mut placed, || now);
        let (leased, _) = leased.expect("a decision");
        let named = declined_under(&leased.decision);
        assert_eq!(named, Some(WIRES), "{wires:?}");
        assert!(leased.lease.is_none() && placed.encoders().is_empty());
    }
    assert_eq!(entry.leases.0.load(Ordering::Relaxed), LeaseId::OWN + 4);
    assert_eq!(*heard.lock(), [Side::Prefill, Side::Decode].repeat(4));
}

/// With items and compatible pair lists, no encoders means an `encoders` gap on any wire.
/// Classic also refuses if all encoders fail the wire check, under its own name.
#[test]
fn encoders_all_on_other_wires_decline_a_request_with_an_item_under_the_wires_name() {
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let mut placed = EncodePlaced::new();
    let now = Instant::now();
    let (mut host, heard) = hearing(2, 2, 2);
    let encoders: Arc<[Arc<dyn Worker>]> = Arc::new([over_grpc(2, 0), over_grpc(2, 1)]);
    host.lists[2] = PublishedList::new(encoders);
    let entry = &host.engine;
    let http = Asks {
        wires: WireModes::HTTP,
        ..host.asks(said)
    };
    let leased = entry.decide_encode_at(&http, items, &mut placed, || now);
    let (leased, _) = leased.expect("a decision");
    assert_eq!(declined_under(&leased.decision), Some(WIRES));
    assert!(leased.lease.is_none() && placed.encoders().is_empty());
    let unleased = entry.decide_encode_without_lease(&http, items, &mut placed, now);
    assert_eq!(declined_under(&unleased.expect("a decision")), Some(WIRES));
    assert_eq!(entry.leases.0.load(Ordering::Relaxed), LeaseId::OWN);
    assert!(heard.lock().is_empty());
    // Both routers skip encoder wire checks without items.
    let none = EncodeItems::default();
    let decided = entry.decide_encode_at(&http, none, &mut placed, || now);
    let (decided, _) = decided.expect("a decision");
    assert!(decided.lease.is_some() && placed.encoders().is_empty());
    let free = host.asks(said);
    let decided = entry.decide_encode_at(&free, items, &mut placed, || now);
    let (decided, _) = decided.expect("a decision");
    assert!(decided.lease.is_some() && placed.encoders().len() == 1);
    let (alone, _) = hearing(1, 1, 0);
    let asks = Asks {
        wires: WireModes::HTTP,
        ..alone.asks((&[], &[1]))
    };
    let decided = (alone.engine).decide_encode_at(&asks, items, &mut placed, || now);
    let (decided, _) = decided.expect("a decision");
    assert_eq!(gap(&decided.decision), Some("encoders"));
}

/// A panic on the second key must also undo the first key's placement.
#[test]
fn a_decision_that_panics_behind_a_placed_key_leaves_no_key_placed() {
    #[derive(Debug)]
    struct Falls(AtomicUsize);

    impl Lifecycle for Falls {}

    impl Picker for Falls {
        fn name(&self) -> &'static str {
            "falls"
        }

        fn pick(
            &self,
            facts: &RequestFacts<'_>,
            rows: &[Candidate],
            kept: &[u32],
            scores: &[f32],
            band: TieBand,
            out: &mut Targets,
        ) {
            let picks = self.0.fetch_add(1, Ordering::Relaxed);
            assert!(picks == 0, "the second key's pick");
            Best.pick(facts, rows, kept, scores, band, out);
        }
    }

    let mut catalog = StageRegistry::builtin();
    catalog
        .picker("falls", || Box::new(Falls(AtomicUsize::new(0))))
        .expect("a free picker name");
    let mut document = stock();
    let encode = document.profiles.get_mut("encode");
    encode.expect("the encode profile").pick = "falls".into();
    let digest = document.digest().expect("a digest");
    let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[]);
    let host = Host::under(spec.expect("a valid document"), 1, 1, 2);
    let said = (&[of(1), of(1)][..], &[1][..]);
    let keys = [Identity::plain("item-a"), Identity::plain("item-b")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let mut placed = EncodePlaced::new();
    let asks = host.asks(said);
    let now = Instant::now();
    let decided = (host.engine).decide_encode_at(&asks, items, &mut placed, || now);
    assert_eq!(decided.err(), Some(DecisionRefused::Faulted));
    assert!(placed.encoders().is_empty(), "no key stays placed");
    assert_eq!(host.engine.leases.0.load(Ordering::Relaxed), LeaseId::OWN);
}
