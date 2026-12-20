use super::*;

fn ranked(worker: WorkerId, rank: u16) -> PickRecord {
    let mut targets = Targets::new();
    targets.push(Target {
        id: worker,
        dp_rank: rank,
        ..Target::default()
    });
    PickRecord::of(&targets)
}

#[test]
fn the_leases_slice_tells_each_side_in_flight() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let present = GatewayId(11);
    let _seat = gateways
        .welcome(present, "gateway-a", 1, t0)
        .expect("the table takes the Hello");
    let (objects, loads) = (holder(), no_report());
    let generations = Generations::new(Arc::clone(&store), Arc::new(StageRegistry::builtin()));
    let single = LeaseRecord {
        lease: Lease {
            id: LeaseId(1 << 32 | 5),
            generation: 9,
            tokens: 40,
            session: Session::from_raw(0x51),
            ..Lease::default()
        },
        request: 0x0102_0304_0506_0708,
        picked: ranked(WorkerId(7), 3),
        ..lease_on(present, 0, WorkerId(7), t0)
    };
    store.issue(single).expect("filed");
    let (nameless, pair) = (GatewayId(0xc), LeaseId(2 << 32 | 6));
    let mut prefill = lease_on(nameless, pair.0, WorkerId(8), t0 + SECOND);
    prefill.lease.side = Side::Prefill;
    let decode = DecodeSide {
        target: WorkerId(9),
        picked: PickRecord::default(),
        session: Session::NONE,
        session_verdict: SessionVerdict::None,
        state: LeaseState::ISSUED,
        tokens: 0,
        target_index: 0,
        untold: false,
    };
    store.issue_pair(prefill, decode).expect("filed");
    let on_decode = Dispatch {
        side: Side::Decode,
        ..Dispatch::default()
    };
    assert!(store.dispatched(nameless, pair, on_decode, t0 + SECOND));
    let held = Held {
        objects: &objects,
        store: &store,
        loads: &loads,
        gateways: &gateways,
        streams: &NO_STREAM,
    };
    let answer = taken(
        &leases(&[], usize::MAX),
        3,
        "controller-0",
        || -> Rows { panic!("the leases of every model read no row") },
        &held,
        &generations,
        t0 + Duration::from_millis(1_250),
    )
    .expect("the leases");
    assert!(!answer.truncated && answer.workers.is_empty());
    let lease = |id: u64, side: proto::Side, left: u32| proto::Lease {
        id,
        kind: proto::LeaseKind::Credit.into(),
        side: side.into(),
        term: id >> 32,
        dispatch_ttl_ms: left,
        origin: proto::LeaseOrigin::Controller.into(),
        ..proto::Lease::default()
    };
    let of_pair = |side: proto::Side, left: u32, worker: u64| proto::LeaseRow {
        lease: Some(lease(pair.0, side, left)),
        gateway_id: "fingerprint 000000000000000c".to_owned(),
        request_id: pair.0.to_be_bytes().to_vec(),
        worker_id: worker,
        dp_rank: 0,
        age_ms: 250,
        dispatched: left == 0,
    };
    let alone = proto::LeaseRow {
        lease: Some(proto::Lease {
            generation: 9,
            session_key: 0x51,
            tokens: 40,
            ..lease(1 << 32 | 5, proto::Side::Single, 3_750)
        }),
        gateway_id: "gateway-a".to_owned(),
        request_id: vec![1, 2, 3, 4, 5, 6, 7, 8],
        worker_id: 7,
        dp_rank: 3,
        age_ms: 1_250,
        dispatched: false,
    };
    let rows = [
        alone,
        of_pair(proto::Side::Prefill, 4_750, 8),
        of_pair(proto::Side::Decode, 0, 9),
    ];
    assert_eq!(answer.leases, rows);
}

#[test]
fn a_limit_bounds_the_leases_and_no_limit_keeps_the_answers_own_bound() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let gateway = GatewayId(11);
    for n in (1_u64..).take(LEASE_ROWS + 1) {
        let at = t0 + Duration::from_micros(n);
        let filed = store.issue(lease_on(gateway, n, WorkerId(7), at));
        filed.expect("filed");
    }
    let (objects, loads) = (holder(), no_report());
    let generations = Generations::new(Arc::clone(&store), Arc::new(StageRegistry::builtin()));
    let take = |limit: usize| {
        let held = Held {
            objects: &objects,
            store: &store,
            loads: &loads,
            gateways: &gateways,
            streams: &NO_STREAM,
        };
        let read = || -> Rows { panic!("the leases of every model read no row") };
        taken(
            &leases(&[], limit),
            3,
            "controller-0",
            read,
            &held,
            &generations,
            t0 + SECOND,
        )
        .expect("the leases")
    };
    let two = take(2);
    assert_eq!(lease_ids(&two), [1, 2], "the two longest on file");
    assert!(two.truncated);

    let bounded = take(usize::MAX);
    assert_eq!(bounded.leases.len(), LEASE_ROWS);
    assert_eq!(lease_ids(&bounded)[..3], [1, 2, 3]);
    assert!(bounded.truncated, "the youngest side is left out");

    assert!(store.released(gateway, LeaseId(1), None, ReleaseReason::ClientGone));
    let whole = take(usize::MAX);
    assert_eq!(whole.leases.len(), LEASE_ROWS);
    assert!(!whole.truncated, "every side in flight is told");
}

#[test]
fn the_leases_fit_a_frame_beside_a_page_of_worker_rows() {
    const FRAME: usize = 4 * 1024 * 1024;
    const WIDEST: usize = 346;

    let (_elector, store, gateways, t0) = leading(GRACE);
    let gateway = GatewayId(11);
    let _seat = gateways
        .welcome(gateway, &"g".repeat(253), 1, t0)
        .expect("the table takes the Hello");
    let zone = "z".repeat(256);
    let seats: Vec<_> = (1_u64..1_024)
        .map(|n| {
            let seat = gateways.welcome(GatewayId(1_000 + n), &format!("{n:0>253}"), 1, t0);
            let seat = seat.expect("under the table's ceiling");
            seat.said(u32::MAX, &zone);
            seat
        })
        .collect();
    let far = 360_000 * SECOND;
    let widest = SideOnFile {
        issued_at: t0,
        gateway,
        lease: Lease {
            id: LeaseId(u64::MAX),
            side: Side::Decode,
            target_index: u8::MAX,
            generation: u64::MAX,
            session: Session::from_raw(u64::MAX),
            tokens: u32::MAX,
            ..Lease::default()
        },
        request: u64::MAX,
        worker: WorkerId(u64::MAX),
        dp_rank: u16::MAX,
        waits_until: Some(t0 + 2 * far),
    };
    let row = lease_row(&widest, gateway_name(gateway, &gateways), t0 + far);
    assert_eq!(message::encoded_len(8, &row), WIDEST);
    const { assert!(LEASE_ROWS * WIDEST <= LEASES_BYTES) };

    for n in (1_u64..).take(LEASE_ROWS + 8) {
        let worker = WorkerId(u64::MAX - n);
        let record = LeaseRecord {
            lease: Lease {
                id: LeaseId(1 << 62 | n),
                generation: u64::MAX,
                session: Session::from_raw(u64::MAX),
                tokens: u32::MAX,
                ..Lease::default()
            },
            request: u64::MAX,
            picked: ranked(worker, u16::MAX),
            dispatch_deadline: t0 + 2 * far,
            ..lease_on(gateway, 0, worker, t0)
        };
        store.issue(record).expect("filed");
    }
    let objects = holder();
    let wide = |n: usize| format!("grpc://{n}.{}:8000", "u".repeat(8_000));
    for n in 0..100 {
        ready(&objects, &store, &wide(n), "model-a");
    }
    let reports = (0..100).map(|n| report(&wide(n), &[(0, 1, 8)], t0));
    let loads = LoadSnapshot::from_loads_for_test(reports.collect());
    let generations = Generations::new(Arc::clone(&store), Arc::new(StageRegistry::builtin()));
    generations
        .apply(LEAST_LOAD.into(), Format::Yaml)
        .expect("a valid document");
    let take = |with_health: bool| {
        let asked = SnapshotQuery {
            workers: true,
            health: with_health,
            loads: with_health,
            leases: true,
            spec: true,
            plugins: true,
            gateways: true,
            kv_index: false,
            sessions: Vec::new(),
            rows: WorkerRowsQuery {
                models: Vec::new(),
                limit: usize::MAX,
            },
        };
        let held = Held {
            objects: &objects,
            store: &store,
            loads: &loads,
            gateways: &gateways,
            streams: &NO_STREAM,
        };
        let read = || Rows::Shared(Arc::new(objects.checkpoint(&store)));
        taken(
            &asked,
            1,
            "controller-0",
            read,
            &held,
            &generations,
            t0 + far,
        )
        .expect("the slices")
    };
    for with_health in [true, false] {
        let answer = take(with_health);
        assert_eq!(answer.leases.len(), LEASE_ROWS, "{with_health}");
        assert!(answer.truncated && answer.spec.is_some());
        let leases: usize = answer
            .leases
            .iter()
            .map(|row| message::encoded_len(8, row))
            .sum();
        assert!(
            leases > LEASE_ROWS * 300 && leases <= LEASES_BYTES,
            "{leases}"
        );
        let workers: usize = answer
            .workers
            .iter()
            .map(|row| message::encoded_len(4, row))
            .sum();
        assert!(workers > PAGE_BYTES * 9 / 10, "a page of rows: {workers}");
        let told: usize = answer
            .gateways
            .iter()
            .map(|row| message::encoded_len(13, row))
            .sum();
        assert!(
            told > GATEWAYS_BYTES * 9 / 10 && told <= GATEWAYS_BYTES,
            "the gateways' share: {told}"
        );
        assert!(answer.plugins.is_empty(), "the stock catalog's slice");
        let measure = answer.encoded_len() + PLUGINS_BYTES;
        assert!(measure < FRAME, "{with_health}: {measure}");
    }
    assert_eq!(seats.len(), 1_023);
}

#[test]
fn a_name_past_a_callers_bound_stops_the_leases_at_their_bytes() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let gateway = GatewayId(11);
    let _seat = gateways
        .welcome(gateway, &"g".repeat(8_192), 1, t0)
        .expect("the table takes the Hello");
    for n in 1..=200 {
        store
            .issue(lease_on(gateway, n, WorkerId(7), t0))
            .expect("filed");
    }
    let (objects, loads) = (holder(), no_report());
    let generations = Generations::new(Arc::clone(&store), Arc::new(StageRegistry::builtin()));
    let held = Held {
        objects: &objects,
        store: &store,
        loads: &loads,
        gateways: &gateways,
        streams: &NO_STREAM,
    };
    let answer = taken(
        &leases(&[], usize::MAX),
        3,
        "controller-0",
        || -> Rows { panic!("the leases of every model read no row") },
        &held,
        &generations,
        t0,
    )
    .expect("the leases");
    let told: usize = answer
        .leases
        .iter()
        .map(|row| message::encoded_len(8, row))
        .sum();
    assert!(
        told <= LEASES_BYTES && told > LEASES_BYTES - 8_300,
        "{told}"
    );
    assert!(answer.leases.len() < 200 && answer.truncated);
    assert_eq!(
        lease_ids(&answer)[..2],
        [1, 2],
        "the rows it holds come first"
    );
}

#[test]
fn a_take_that_reads_no_lease_takes_no_turn_of_a_file() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let _seat = gateways
        .welcome(GatewayId(11), "gateway-a", 1, t0)
        .expect("the table takes the Hello");
    let objects = holder();
    let (worker, _) = ready(&objects, &store, &url(1), "model-a");
    store
        .issue(lease_on(GatewayId(11), 1, worker, t0))
        .expect("filed");
    let loads = LoadSnapshot::from_loads_for_test(vec![report(&url(1), &[(0, 1, 8)], t0)]);
    let generations = Generations::new(Arc::clone(&store), Arc::new(StageRegistry::builtin()));
    generations
        .apply(LEAST_LOAD.into(), Format::Yaml)
        .expect("a valid document");
    let take = |asked: &SnapshotQuery, gateways: &Gateways| {
        let held = Held {
            objects: &objects,
            store: &store,
            loads: &loads,
            gateways,
            streams: &NO_STREAM,
        };
        let read = || Rows::Shared(Arc::new(objects.checkpoint(&store)));
        taken(asked, 1, "controller-0", read, &held, &generations, t0).expect("the slices")
    };
    let others = SnapshotQuery {
        spec: true,
        gateways: false,
        kv_index: false,
        ..three(usize::MAX)
    };
    let every = gateways_alone(&[], usize::MAX);
    // Every file's turn, held where a take of it by its holder panics.
    let held = cfg!(debug_assertions).then(|| store.every_turn_held());
    let answer = take(&others, &gateways);
    assert_eq!(
        (
            answer.workers.len(),
            answer.health.len(),
            answer.loads.len()
        ),
        (1, 1, 1)
    );
    assert!(answer.spec.is_some() && answer.leases.is_empty());
    assert!(take(&every, &NO_GATEWAY).gateways.is_empty());
    drop(held);

    let answer = take(&leases(&["model-a"], usize::MAX), &gateways);
    assert_eq!(lease_ids(&answer), [1]);

    let answer = take(&every, &gateways);
    assert_eq!(answer.gateways[0].leases, 1);

    let both = SnapshotQuery {
        leases: true,
        ..every
    };
    let answer = take(&both, &gateways);
    assert_eq!(
        (lease_ids(&answer), answer.gateways[0].leases),
        (vec![1], 1)
    );
}
