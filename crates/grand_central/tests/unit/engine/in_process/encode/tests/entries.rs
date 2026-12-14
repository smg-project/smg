//! Cases of the engine's entries for an encode request: what they answer
//! and issue, the load reports they read, the wires an encoder is dialed
//! on, and no key left placed by a request that is shed, declined or
//! lost to a panic.

use super::*;
use crate::engine::in_process::sheds::tests::rows as shed_rows;

/// The engine's entry answers as the three lists' own decision and issues
/// the pair's lease alone: of two engines made alike, the one asked through
/// the entry names, call by call, the pair and each key's encoder the other
/// names, takes one lease id a request and tells the prefill's issue and
/// the decode's. No word is told of an encoder. The entry that issues
/// nothing names the same and takes no id.
#[test]
fn the_engines_entry_answers_as_the_three_lists_and_issues_the_pairs_lease_alone() {
    let ((alone, unheard), (leasing, heard)) = (hearing(2, 2, 2), hearing(2, 2, 2));
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item-a"), Identity::plain("item-b")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    // Each engine's answer goes into a list of its own.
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
    // The entry that issues nothing: the fourth decision of each engine,
    // into a list that holds nothing yet.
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

/// The engine's entries read the load reports a pair's first decision
/// reads: the snapshot the request gives for the call, and for a request
/// that gives none the newest the engine's own task keeps at hand. Under
/// the stock document each of the three lists gives its worker whose queue
/// is the shorter in the reports read, whichever it is, through the entry
/// that issues the pair's lease and through the one that issues nothing. A
/// snapshot the request gives is read in place of the engine's.
///
/// The classic router asks its encode policy for an item's encoder
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2338`
/// on main 7894b7595), and the stock policy scores the two workers it draws
/// by the reports of its own snapshot
/// (`model_gateway/src/policies/power_of_two.rs:136-137`,
/// `model_gateway/src/policies/least_load.rs:918` and `:450`).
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
    // The place both entries name in each of the three lists: the pair's
    // two, and the item's encoder.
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
    // No snapshot given: the newest the engine's task read from the channel
    // its host handed, turned once behind each publication.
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

/// A request the encode side sheds, and one its wires decline, issue
/// nothing: no lease, no id, no word, and no key stays placed. The pair's
/// two lists are their host's to hand on the request's wires. With one
/// worker of either dialed over another wire than the rest, a request that
/// states one wire alone is declined through both entries, with an item
/// and with none, and one that states both is decided.
///
/// The classic router tests the wire a worker at a time on a pair's two
/// sides (`model_gateway/src/routers/common/placement.rs:1301-1302` on main
/// 384b8fd6b): it passes over the one worker and serves a request held to
/// the other workers' wire by them. The engine declines that request, as it
/// declines a pair one of whose workers is dialed on a wire the request
/// does not state.
///
/// The entry that issues a lease counts each shed and each decline it
/// hands over, by reason and name, on the engine's page. The entry that
/// issues nothing counts none: its caller answers the request.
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
    // No encoder is ready: the encode side's shed, as the lists answer it.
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
    // In each of the pair's two lists in turn, the first worker is dialed
    // over gRPC. Every other worker of the three lists is dialed over HTTP.
    for list in 0..2 {
        let (mut host, heard) = hearing(2, 2, 2);
        host.lists[list] = first_dialed_over_grpc(&host, list);
        let held_to = |wires| Asks {
            wires,
            ..host.asks(said)
        };
        let entry = &host.engine;
        for wires in [WireModes::HTTP, WireModes::GRPC, WireModes::ZMQ] {
            // A request that states both wires is decided, and its key is
            // placed.
            let both = held_to(WireModes::HTTP.union(WireModes::GRPC));
            let decided = entry.decide_encode_at(&both, items, &mut placed, || now);
            let (decided, _) = decided.expect("a decision");
            assert!(decided.lease.is_some(), "list {list}");
            assert_eq!(placed.encoders().len(), 1, "list {list}");
            // One that states one wire is declined, and the key placed
            // before it is gone.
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
        // A request with no item held to HTTP reads the same two lists.
        let (asks, none) = (held_to(WireModes::HTTP), EncodeItems::default());
        let decided = entry.decide_encode_at(&asks, none, &mut placed, || now);
        let (decided, _) = decided.expect("a decision");
        assert_eq!(declined_under(&decided.decision), Some(WIRES));
        assert!(decided.lease.is_none(), "list {list}");
        // The decided requests alone took an id and were told.
        assert_eq!(entry.leases.0.load(Ordering::Relaxed), LeaseId::OWN + 3);
        assert_eq!(*heard.lock(), [Side::Prefill, Side::Decode].repeat(3));
        // The entry that issues a lease handed four declines over: one a
        // wire, and the request with no item. The other entry's three
        // count nothing.
        let declines =
            format!("smg_policy_sheds_total{{reason=\"policy-declined\",name=\"{WIRES}\"}} 4");
        assert_eq!(shed_rows(entry), [declines], "list {list}");
    }
}

/// The encoders are narrowed by the decision, where the pair's two lists
/// are their host's to narrow: an encoder is named by its place in its
/// list, and what its host says of it is laid by that place, so the host
/// has no narrowed list to hand. Of two encoders the first is dialed over
/// gRPC and reports the shorter queue, and the second is dialed over HTTP,
/// as the pair's lists are. A request with an item that states both wires
/// takes the first. One held to HTTP is decided through both entries, and
/// its item is placed on the second at every call. One held to a wire the
/// pair's lists are not dialed on is declined by them.
///
/// The classic router tests an encoder's wire with the rest of what the
/// request asks of it, and keeps the encoders that pass
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2138`
/// and `:2147` on main 384b8fd6b).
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
    // The decided requests alone took an id and were told.
    assert_eq!(entry.leases.0.load(Ordering::Relaxed), LeaseId::OWN + 4);
    assert_eq!(*heard.lock(), [Side::Prefill, Side::Decode].repeat(4));
}

/// Where the encoders' list holds encoders and none is dialed on a wire the
/// request states, a request with an item is declined under the wires'
/// name through both entries: it issues nothing and no key is placed. A
/// request with no item reads no encoder's wire, and is decided over its
/// pair. A list of no encoder is the encode side's own gap, whatever wire
/// the request states.
///
/// The classic router refuses the request with an item too, under a name
/// of its own, since no encoder passes its test of the wire
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2149-2176`
/// on main 384b8fd6b). It holds a request with no item to no encoder
/// (`:2149`, `:2187` and `:2215`).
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
    // With no item the same request is its pair's, and takes no encoder.
    let none = EncodeItems::default();
    let decided = entry.decide_encode_at(&http, none, &mut placed, || now);
    let (decided, _) = decided.expect("a decision");
    assert!(decided.lease.is_some() && placed.encoders().is_empty());
    // A request that states no wire takes an encoder of the list.
    let free = host.asks(said);
    let decided = entry.decide_encode_at(&free, items, &mut placed, || now);
    let (decided, _) = decided.expect("a decision");
    assert!(decided.lease.is_some() && placed.encoders().len() == 1);
    // No encoder at all: the encode side's gap, by its own name.
    let (alone, _) = hearing(1, 1, 0);
    let asks = Asks {
        wires: WireModes::HTTP,
        ..alone.asks((&[], &[1]))
    };
    let decided = (alone.engine).decide_encode_at(&asks, items, &mut placed, || now);
    let (decided, _) = decided.expect("a decision");
    assert_eq!(gap(&decided.decision), Some("encoders"));
}

/// A decision that panics behind its first placed key leaves no key
/// placed: the encode side's picker places the first key and panics at the
/// second. The engine answers a fault, takes no lease id and tells no stage.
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
