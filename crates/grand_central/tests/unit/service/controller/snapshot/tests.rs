use std::{
    cell::Cell,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc, Arc, LazyLock,
    },
    thread,
    time::{Duration, Instant},
};

use prost::{encoding::message, Message as _};
use smg_worker::{
    health::port::{HealthSink, ProbeAnswer},
    identity::basic::Worker,
    kv_events::port::BatchOutcome,
    load::state::LoadSnapshot,
    worker::{SchedulerLoadSnapshot, WorkerLoadResponse, WorkerStatus as ObjectStatus},
};
use tokio::task::JoinSet;
use tonic::Code;

use super::{
    asked, gateway_name, health_row, in_turn, lease_row, records, served, stands, taken, Held,
    Readers, Rows, SnapshotQuery, WorkerRowsQuery, GATEWAYS_BYTES, LEASES_BYTES, LEASE_ROWS,
    SLICES, SNAPSHOTS_WAITING,
};
use crate::{
    address::UNPARSABLE,
    document::operator::snapshot::without_userinfo,
    engine::{
        decision::{Target, Targets},
        sticky_sessions::SessionVerdict,
        view::{Session, WorkerId},
    },
    service::{
        controller::{
            decide::{Streams, MAX_STREAMS},
            election::LeasePlace,
            gateways::{tests::leading, Gateways, SpecAnswer},
            generations::{tests::LEAST_LOAD, Format, Generations},
            replication::tests::journaled_from,
            watch_workers::{fill_within, PAGE_BYTES},
            worker_wire,
        },
        proto::{self, snapshot_request::Slice},
    },
    stages::registry::StageRegistry,
    store::{
        memory::SideOnFile, DecodeSide, GatewayId, HealthPolicy, LeaseRecord, LeaseState,
        MemoryStore, PickRecord, Registrant, Signals, StoreCheckpoint, WorkerFacts, WorkerRow,
    },
    tracking::lease::{Dispatch, Lease, LeaseId, ReleaseReason, Side},
    worker_host::{tests::stored_chain, KvTables, Members, Objects},
};

/// The rows slice alone: every model, no limit.
const ROWS: SnapshotQuery = SnapshotQuery {
    workers: true,
    health: false,
    loads: false,
    leases: false,
    spec: false,
    gateways: false,
    kv_index: false,
    rows: WorkerRowsQuery {
        models: Vec::new(),
        limit: usize::MAX,
    },
};

fn rows(cut: &[WorkerRow], asked: &SnapshotQuery, now: Instant) -> (Vec<proto::WorkerRow>, bool) {
    let cut = Arc::new(StoreCheckpoint {
        rows: cut.to_vec(),
        at: Default::default(),
        epoch: 0,
    });
    paged(&asked.rows, Rows::Shared(cut), now)
}

/// The worker rows `asked` selects out of `read`, the rows slice alone,
/// beside a holder with no object and a monitor with no report.
fn paged(asked: &WorkerRowsQuery, read: Rows, now: Instant) -> (Vec<proto::WorkerRow>, bool) {
    let asked = SnapshotQuery {
        rows: WorkerRowsQuery {
            models: asked.models.clone(),
            limit: asked.limit,
        },
        ..ROWS
    };
    let (objects, store, loads) = (holder(), MemoryStore::new(), no_report());
    let held = held(&objects, &store, &loads);
    let (workers, _, _, truncated) = super::rows(&asked, read, &held, now);
    (workers, truncated)
}

/// A request for `slices`.
fn naming(slices: &[Slice]) -> proto::SnapshotRequest {
    proto::SnapshotRequest {
        slices: slices.iter().map(|slice| i32::from(*slice)).collect(),
        ..proto::SnapshotRequest::default()
    }
}

/// What a row under `key` that serves `model` states.
fn stated(key: &str, model: &str) -> WorkerFacts {
    WorkerFacts {
        key: key.to_owned(),
        engine: key.to_owned(),
        incarnation: 1,
        models: vec![model.to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    }
}

/// A row under `key` that serves `model`, in a store no holder of
/// worker objects stands over: its id.
fn register(store: &MemoryStore, key: &str, model: &str) -> u64 {
    store.upsert(stated(key, model)).id().0
}

/// A holder of worker objects with none yet, as a lone call reads its
/// rows off one.
fn holder() -> Objects<Members> {
    Objects::new(Arc::default())
}

/// A row under `key` that serves `model`, written through `objects`.
fn laid(objects: &Objects<Members>, store: &MemoryStore, key: &str, model: &str) {
    let written = objects.upsert(store, stated(key, model), Registrant::Control);
    written.expect("the store takes the write");
}

/// The readers of a feed of its own, with the snapshots' bound and a
/// table of eight principals that no case of this module seats.
fn readers() -> Arc<Readers> {
    let (_, feed) = journaled_from(&LeasePlace::Process, 0);
    Arc::new(Readers::of(feed, 8, SNAPSHOTS_WAITING))
}

/// The load monitor's reports where it holds none.
fn no_report() -> Arc<LoadSnapshot> {
    LoadSnapshot::from_loads_for_test(Vec::new())
}

/// A presence table no gateway is welcomed at, over a store of its own:
/// what a take that tells no lease holds of the gateways.
static NO_GATEWAY: LazyLock<Arc<Gateways>> = LazyLock::new(|| leading(GRACE).2);

/// The open decide streams' counts of a controller no stream is open at.
static NO_STREAM: LazyLock<Arc<Streams>> = LazyLock::new(|| Arc::new(Streams::new(MAX_STREAMS)));

/// How long a gateway of these cases stays present behind its session.
const GRACE: Duration = Duration::from_secs(30);

/// What a take reads beside the rows.
fn held<'a>(
    objects: &'a Objects<Members>,
    store: &'a MemoryStore,
    loads: &'a LoadSnapshot,
) -> Held<'a> {
    Held {
        objects,
        store,
        loads,
        gateways: &NO_GATEWAY,
        streams: &NO_STREAM,
    }
}

/// The address of row `n`.
fn url(n: usize) -> String {
    format!("grpc://10.0.0.{n}:8000")
}

/// The slices of the contract, by the contract's own text: a slice
/// added there fails this until the table holds it, and is then refused
/// by name until a step serves it.
#[test]
fn the_table_holds_every_slice_of_the_contract_in_its_order() {
    const CONTRACT: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/contracts/grand_central.proto"
    ));
    let named: Vec<&str> = CONTRACT
        .lines()
        .map(str::trim_start)
        .filter(|line| line.starts_with("SLICE_") && !line.starts_with("SLICE_UNSPECIFIED"))
        .filter_map(|line| line.split(' ').next())
        .collect();
    let table: Vec<&str> = SLICES.iter().map(|slice| slice.as_str_name()).collect();
    assert_eq!(table, named);
    assert_eq!(table.len(), 9);
}

/// A slice this build does not serve is refused by its name, alone or
/// beside a served one. A request that names no slice asks for every
/// one, and is refused by the names of the two not served.
#[test]
fn a_slice_this_build_does_not_serve_is_refused_by_its_name() {
    let unserved: Vec<Slice> = SLICES.into_iter().filter(|slice| !served(*slice)).collect();
    assert_eq!(unserved.len(), 2);
    for slice in unserved {
        for request in [naming(&[slice]), naming(&[Slice::Workers, slice])] {
            let refused = asked(request).expect_err("refused");
            assert_eq!(refused.code(), Code::Unimplemented, "{slice:?}");
            assert_eq!(
                refused.message(),
                format!(
                    "slices: this build does not serve {}: it serves SLICE_WORKERS, SLICE_HEALTH, SLICE_LOADS, SLICE_LEASES, SLICE_SPEC, SLICE_KV_INDEX, SLICE_GATEWAYS",
                    slice.as_str_name()
                )
            );
        }
    }
    // Two of them, in the contract's order whatever the request's.
    let two = asked(naming(&[Slice::Plugins, Slice::Spec, Slice::Sessions])).expect_err("refused");
    assert_eq!(
        two.message(),
        "slices: this build does not serve SLICE_SESSIONS, SLICE_PLUGINS: it serves SLICE_WORKERS, SLICE_HEALTH, SLICE_LOADS, SLICE_LEASES, SLICE_SPEC, SLICE_KV_INDEX, SLICE_GATEWAYS"
    );
    let every = asked(proto::SnapshotRequest::default()).expect_err("refused");
    assert_eq!(every.code(), Code::Unimplemented);
    assert_eq!(
        every.message(),
        "slices: none named is every slice, and this build does not serve SLICE_SESSIONS, SLICE_PLUGINS: it serves SLICE_WORKERS, SLICE_HEALTH, SLICE_LOADS, SLICE_LEASES, SLICE_SPEC, SLICE_KV_INDEX, SLICE_GATEWAYS"
    );
}

/// A number that names no slice is the caller's error, by the field:
/// the slice of no kind, the reserved number of the pair rows' slice, a
/// number past the contract's, a negative one.
#[test]
fn a_number_that_names_no_slice_is_refused_by_the_field() {
    for number in [0, 6, 11, -1, i32::MAX] {
        let request = proto::SnapshotRequest {
            slices: vec![Slice::Workers.into(), number],
            ..proto::SnapshotRequest::default()
        };
        let refused = asked(request).expect_err("refused");
        assert_eq!(
            (refused.code(), refused.message()),
            (
                Code::InvalidArgument,
                format!("slices: {number} names no slice").as_str()
            )
        );
    }
}

/// The five served slices are asked alone or together, in any order, a
/// slice named twice as once. A limit of 0 is no limit.
#[test]
fn the_served_slices_are_asked_alone_or_together() {
    let both = asked(naming(&[Slice::Spec, Slice::Workers, Slice::Spec])).expect("served");
    assert!(both.workers && both.spec && !both.health && !both.loads && !both.leases);
    let leases = asked(naming(&[Slice::Leases])).expect("served");
    assert!(leases.leases && !leases.workers && !leases.health && !leases.loads && !leases.spec);
    assert!(asked(naming(&[Slice::Leases, Slice::Workers])).is_ok_and(|both| both.leases));
    assert_eq!(both.rows.limit, usize::MAX);
    assert!(both.rows.models.is_empty());

    let rows = asked(proto::SnapshotRequest {
        models: vec!["model-a".to_owned()],
        limit: 7,
        ..naming(&[Slice::Workers])
    })
    .expect("served");
    assert!(rows.workers && !rows.spec);
    assert_eq!(
        (rows.rows.models, rows.rows.limit),
        (vec!["model-a".to_owned()], 7)
    );

    let status = asked(naming(&[Slice::Spec])).expect("served");
    assert!(!status.workers && status.spec);

    let health = asked(naming(&[Slice::Health])).expect("served");
    assert!(health.health && !health.loads && !health.workers && !health.spec);
    let loads = asked(naming(&[Slice::Loads, Slice::Health, Slice::Loads])).expect("served");
    assert!(loads.health && loads.loads && !loads.workers && !loads.spec);
}

/// Identifiers in clear are refused by name: this build holds no role,
/// and the request is never answered redacted in silence.
#[test]
fn identifiers_in_clear_are_refused_by_name() {
    let request = proto::SnapshotRequest {
        plain_identifiers: true,
        ..naming(&[Slice::Workers, Slice::Spec])
    };
    let refused = asked(request).expect_err("refused");
    assert_eq!(
        (refused.code(), refused.message()),
        (
            Code::Unimplemented,
            "plain_identifiers: identifiers in clear are an admin's to ask, and this build holds no role"
        )
    );
}

/// The models of a snapshot hold a watch's bounds: the count, then each
/// id's own rules.
#[test]
fn a_snapshots_models_are_held_to_a_watchs_bounds() {
    let of = |models: Vec<String>| proto::SnapshotRequest {
        models,
        ..naming(&[Slice::Workers])
    };
    let ids = |count: usize| (0..count).map(|n| format!("model-{n}")).collect();
    let unnamed = "models: a model id is not empty and holds no blank and no control character";
    let cases: [(Vec<String>, &str); 4] = [
        (
            ids(worker_wire::MODELS + 1),
            "models: a snapshot names at most 128 model ids",
        ),
        (
            vec!["m".repeat(257)],
            "models: a model id is at most 256 bytes",
        ),
        (vec!["model a".to_owned()], unnamed),
        (vec![String::new()], unnamed),
    ];
    for (models, why) in cases {
        let refused = asked(of(models)).expect_err("refused");
        assert_eq!(
            (refused.code(), refused.message()),
            (Code::InvalidArgument, why)
        );
    }
    let most = of(ids(worker_wire::MODELS));
    assert!(asked(most).is_ok(), "the bound itself is served");
}

/// A request's fields are read in the contract's order: the slices, the
/// models, then the identifiers.
#[test]
fn a_requests_fields_are_read_in_the_contracts_order() {
    let mut request = proto::SnapshotRequest {
        slices: vec![11],
        models: vec![String::new()],
        plain_identifiers: true,
        limit: 0,
        session_keys: Vec::new(),
    };
    let refused = asked(request.clone()).expect_err("refused");
    assert_eq!(refused.message(), "slices: 11 names no slice");
    request.slices = vec![Slice::Sessions.into()];
    let refused = asked(request.clone()).expect_err("refused");
    assert!(refused.message().starts_with("slices: "), "{refused:?}");
    request.slices = vec![Slice::Workers.into()];
    let refused = asked(request.clone()).expect_err("refused");
    assert!(refused.message().starts_with("models: "), "{refused:?}");
    request.models.clear();
    let refused = asked(request.clone()).expect_err("refused");
    assert!(
        refused.message().starts_with("plain_identifiers: "),
        "{refused:?}"
    );
    request.plain_identifiers = false;
    assert!(asked(request).is_ok());
}

/// A row tells its address in three fields, each without the userinfo,
/// and no byte of the row an operator reads holds the userinfo: a field
/// that carries the key later fails this until it is redacted too. The
/// store's own row keeps its key. The row tells its age at the read.
#[test]
fn a_row_tells_its_address_without_userinfo_in_every_field() {
    let store = MemoryStore::new();
    let key = "grpc://operator-name:s3cret-word@10.0.0.5:8000";
    let id = register(&store, key, "model-a");
    let cut = store.checkpoint();
    let later = cut.rows[0].admitted_at + Duration::from_millis(1_500);
    let (told, truncated) = rows(&cut.rows, &ROWS, later);
    let [row] = told.as_slice() else {
        panic!("one row: {told:?}");
    };
    assert!(!truncated);
    let clean = "grpc://10.0.0.5:8000";
    assert_eq!(
        (
            row.url.as_str(),
            row.registration_key.as_str(),
            row.engine.as_str()
        ),
        (clean, clean, clean)
    );
    let bytes = row.encode_to_vec();
    for secret in ["s3cret-word", "operator-name"] {
        assert!(
            !bytes
                .windows(secret.len())
                .any(|window| window == secret.as_bytes()),
            "the row tells {secret}"
        );
    }
    // What a patch and a removal name the row by, and the row's age.
    assert_eq!((row.id, row.revision), (id, cut.rows[0].revision));
    assert_eq!(row.admitted_age_ms, 1_500);
    assert_eq!(row.models, ["model-a"]);
    assert_eq!(cut.rows[0].facts.key, key);
}

/// A provider's key for a worker is its own text and may hold an
/// address with a credential: a redacted row tells a key that is a URL
/// without its userinfo, and any other key that holds an `@` as the
/// marker. A key with no `@` is told as it stands, and a control
/// call's row names no maker.
#[test]
fn a_makers_key_is_told_without_its_userinfo() {
    use crate::store::Registrant;

    let store = MemoryStore::new();
    register(&store, &url(1), "model-a");
    let mut row = store.checkpoint().rows[0].clone();
    let page = |row: &WorkerRow| {
        let (mut told, _) = rows(std::slice::from_ref(row), &ROWS, Instant::now());
        told.pop().expect("one row")
    };
    let told = |row: &WorkerRow| page(row).maker.map(|maker| maker.key);
    assert_eq!(told(&row), None, "a control call's row names no maker");
    row.maker = Registrant::provider(
        "pool",
        "http://operator-name:s3cret-word@pool.example/pods/a",
    )
    .expect("a whole maker");
    assert_eq!(
        told(&row).as_deref(),
        Some("http://pool.example/pods/a"),
        "the key keeps its userinfo"
    );
    let bytes = page(&row).encode_to_vec();
    for secret in ["s3cret-word", "operator-name"] {
        assert!(
            !bytes
                .windows(secret.len())
                .any(|window| window == secret.as_bytes()),
            "the row tells {secret}"
        );
    }
    // A key with no `@` is told whole. One with an `@` and no scheme
    // is no URL to clean: it reads as the marker, never as a part of
    // itself.
    for (key, reads) in [
        ("pods/a", "pods/a"),
        ("model-a@pool/pods/a", UNPARSABLE),
        ("pods/a@node-3", UNPARSABLE),
        ("operator-name:s3cret-word@", UNPARSABLE),
        ("http://pool.example/pods/a@node-3", UNPARSABLE),
    ] {
        row.maker = Registrant::provider("pool", key).expect("a whole maker");
        assert_eq!(told(&row).as_deref(), Some(reads), "the key {key}");
    }
}

/// The caller's limit leaves rows out, and the mark says so: the rows
/// told are the first by their keys. A limit the rows are within sets
/// no mark.
#[test]
fn a_limit_that_leaves_a_row_out_is_said() {
    let store = MemoryStore::new();
    for n in 0..5 {
        register(&store, &url(n), "model-a");
    }
    let cut = store.checkpoint();
    let now = Instant::now();
    let told = |limit| {
        let (page, truncated) = rows(
            &cut.rows,
            &SnapshotQuery {
                rows: WorkerRowsQuery { limit, ..ROWS.rows },
                ..ROWS
            },
            now,
        );
        let urls: Vec<String> = page.into_iter().map(|row| row.url).collect();
        (urls, truncated)
    };
    let all: Vec<String> = (0..5).map(url).collect();
    assert_eq!(told(usize::MAX), (all.clone(), false));
    assert_eq!(told(5), (all.clone(), false));
    assert_eq!(told(4), (all[..4].to_vec(), true));
    assert_eq!(told(1), (all[..1].to_vec(), true));
}

/// Rows past a page's bytes are left out whatever the limit, and the
/// mark says so. The first row is told whatever it weighs.
#[test]
fn rows_past_a_pages_bytes_are_left_out_and_said() {
    let (store, objects) = (MemoryStore::new(), holder());
    // A row tells its address three times: each of these passes a
    // page's bytes alone.
    for n in 0..3 {
        let wide = format!("grpc://{n}.{}:8000", "u".repeat(PAGE_BYTES / 2));
        laid(&objects, &store, &wide, "model-a");
    }
    let cut = objects.checkpoint(&store);
    let (page, truncated) = rows(&cut.rows, &ROWS, Instant::now());
    assert_eq!((page.len(), truncated), (1, true));
    assert!(page[0].url.starts_with("grpc://0."));
    // A lone call's own read is held to the same bytes.
    let asked = WorkerRowsQuery {
        models: Vec::new(),
        limit: 3,
    };
    let (read, serving) = objects.rows_serving(&store, &asked.models, asked.limit);
    let (page, truncated) = paged(&asked, Rows::Told(read, serving), Instant::now());
    assert_eq!((page.len(), truncated), (1, true));
    assert!(page[0].url.starts_with("grpc://0."));
}

/// The count of a watch's page is no bound of a snapshot. A watch pages
/// at 128 rows: a snapshot tells more while a page's bytes hold them.
#[test]
fn a_snapshot_tells_more_rows_than_a_watchs_page_counts() {
    let store = MemoryStore::new();
    for n in 0..200 {
        let key = format!("grpc://10.0.{}.{}:8000", n / 100, n % 100);
        register(&store, &key, "model-a");
    }
    let cut = store.checkpoint();
    let (page, truncated) = rows(&cut.rows, &ROWS, Instant::now());
    assert_eq!((page.len(), truncated), (200, false));
}

/// A snapshot of some models tells the rows that serve one of them, and
/// its mark counts those rows alone.
#[test]
fn a_snapshot_of_some_models_tells_the_rows_that_serve_them() {
    let store = MemoryStore::new();
    let models = ["model-a", "model-b", "model-a", "model-b", "model-a"];
    for (n, model) in models.into_iter().enumerate() {
        register(&store, &url(n), model);
    }
    let cut = store.checkpoint();
    let told = |limit| {
        let asked = SnapshotQuery {
            rows: WorkerRowsQuery {
                models: vec!["model-b".to_owned(), "model-c".to_owned()],
                limit,
            },
            ..ROWS
        };
        let (page, truncated) = rows(&cut.rows, &asked, Instant::now());
        let urls: Vec<String> = page.into_iter().map(|row| row.url).collect();
        (urls, truncated)
    };
    let serving = vec![url(1), url(3)];
    assert_eq!(told(usize::MAX), (serving.clone(), false));
    assert_eq!(told(2), (serving.clone(), false));
    assert_eq!(told(1), (serving[..1].to_vec(), true));
}

/// The rows a lone call reads for itself are the rows a shared cut
/// tells, with the same word on what was left out: limit by limit, a
/// limit of zero among them, with a models filter and with none, and
/// with a list of models out of order. No more rows are copied than
/// the limit tells.
#[test]
fn the_rows_read_for_one_call_are_the_cuts_rows() {
    let (store, objects) = (MemoryStore::new(), holder());
    let models = ["model-a", "model-b", "model-a", "model-b", "model-a"];
    for (n, model) in models.into_iter().enumerate() {
        laid(&objects, &store, &url(n), model);
    }
    let cut = objects.checkpoint(&store);
    let filters = [
        Vec::new(),
        vec!["model-b".to_owned()],
        vec!["model-c".to_owned()],
        vec![
            "model-d".to_owned(),
            "model-c".to_owned(),
            "model-b".to_owned(),
        ],
    ];
    for models in filters {
        for limit in [0, 1, 2, 3, 5, 6, usize::MAX] {
            let asked = SnapshotQuery {
                rows: WorkerRowsQuery {
                    models: models.clone(),
                    limit,
                },
                ..ROWS
            };
            let now = Instant::now();
            let (read, serving) =
                objects.rows_serving(&store, &asked.rows.models, asked.rows.limit);
            assert!(read.len() <= limit, "models {models:?}, limit {limit}");
            assert_eq!(
                paged(&asked.rows, Rows::Told(read, serving), now),
                rows(&cut.rows, &asked, now),
                "models {models:?}, limit {limit}"
            );
        }
    }
}

/// A controller with no spec source serves its rows under the header
/// and refuses the spec slice by its name, in the spec calls' words.
/// The answer names no place of the log: no standby starts from it.
#[test]
fn a_controller_with_no_spec_source_serves_its_rows_and_refuses_the_spec_slice() {
    let store = Arc::new(MemoryStore::new());
    let id = register(&store, &url(5), "model-a");
    let generations = Generations::new(Arc::clone(&store), Arc::new(StageRegistry::builtin()));
    let (objects, loads) = (holder(), no_report());
    let take = |asked: &SnapshotQuery| {
        taken(
            asked,
            3,
            "controller-0",
            || Rows::Shared(Arc::new(store.checkpoint())),
            &held(&objects, &store, &loads),
            &generations,
            Instant::now(),
        )
    };

    let refused = take(&SnapshotQuery { spec: true, ..ROWS }).expect_err("refused");
    assert_eq!(
        (refused.code(), refused.message()),
        (
            Code::Unimplemented,
            "slices: SLICE_SPEC is not served by a controller started with no spec source"
        )
    );

    // The handler reads the source ahead of the turn, in the same
    // words, and asks nothing of a request for the rows alone.
    let ahead = SnapshotQuery { spec: true, ..ROWS }
        .sourced(false)
        .expect_err("refused");
    assert_eq!(
        (ahead.code(), ahead.message()),
        (refused.code(), refused.message())
    );
    assert!(ROWS.sourced(false).is_ok());
    assert!(SnapshotQuery { spec: true, ..ROWS }.sourced(true).is_ok());

    let answer = take(&ROWS).expect("the rows");
    assert_eq!(
        (
            answer.term,
            answer.generation,
            answer.controller_id.as_str()
        ),
        (3, 0, "controller-0")
    );
    let ids: Vec<u64> = answer.workers.iter().map(|row| row.id).collect();
    assert_eq!(ids, [id]);
    assert_eq!(answer.spec, None);
    assert!(!answer.truncated);
    assert_eq!(
        (
            answer.replication_seq,
            answer.replication_term,
            answer.membership_epoch
        ),
        (0, 0, 0)
    );
    assert!(answer.ids.is_none() && answer.documents.is_empty());
}

/// The header names the generation the spec slice tells, and a slice
/// that was not asked for is absent.
#[test]
fn the_header_names_the_generation_the_spec_slice_tells() {
    let store = Arc::new(MemoryStore::new());
    register(&store, &url(5), "model-a");
    let generations = Generations::new(Arc::clone(&store), Arc::new(StageRegistry::builtin()));
    generations
        .apply(LEAST_LOAD.into(), Format::Yaml)
        .expect("a valid document");
    let status = SnapshotQuery {
        workers: false,
        spec: true,
        gateways: false,
        kv_index: false,
        ..ROWS
    };
    let (objects, loads) = (holder(), no_report());
    let answer = taken(
        &status,
        1,
        "controller-0",
        || -> Rows { panic!("no row is asked: no row is read") },
        &held(&objects, &store, &loads),
        &generations,
        Instant::now(),
    )
    .expect("the status");
    let spec = answer.spec.expect("the spec slice");
    assert_eq!(
        (answer.generation, spec.generation, spec.source.as_str()),
        (1, 1, "file")
    );
    assert!(answer.workers.is_empty() && !answer.truncated);
}

/// One snapshot is taken at a time, off the runtime's workers: a second
/// call waits its turn, and a call past the ones let in is told to ask
/// again at once. The case's runtime has one thread, and each take
/// waits for the case's word: a take on that thread could not be told.
#[tokio::test]
async fn one_snapshot_is_taken_at_a_time_and_a_call_past_the_wait_is_told_to_ask_again() {
    let readers = readers();
    let turn = readers.snapshots();
    let runtime = thread::current().id();
    let (release, word) = mpsc::channel::<()>();
    let word = Arc::new(std::sync::Mutex::new(word));
    let inside = Arc::new(AtomicUsize::new(0));
    let most = Arc::new(AtomicUsize::new(0));
    let on_runtime = Arc::new(AtomicBool::new(false));
    let mut calls = JoinSet::new();
    for n in 0..=SNAPSHOTS_WAITING {
        let readers = Arc::clone(&readers);
        let (word, inside, most) = (Arc::clone(&word), Arc::clone(&inside), Arc::clone(&most));
        let on_runtime = Arc::clone(&on_runtime);
        calls.spawn(async move {
            let take = move || {
                if thread::current().id() == runtime {
                    // No word can come: the case's thread is this one.
                    on_runtime.store(true, Ordering::SeqCst);
                    return n;
                }
                let now = inside.fetch_add(1, Ordering::SeqCst) + 1;
                most.fetch_max(now, Ordering::SeqCst);
                let told = word
                    .lock()
                    .expect("the word's lock")
                    .recv_timeout(Duration::from_secs(30));
                inside.fetch_sub(1, Ordering::SeqCst);
                assert!(told.is_ok(), "the case's word came");
                n
            };
            in_turn(&readers, take).await
        });
    }
    // Every call is let in: one is taken, the others wait their turn.
    let began = Instant::now();
    while turn.let_in() <= SNAPSHOTS_WAITING && began.elapsed() < Duration::from_secs(20) {
        tokio::task::yield_now().await;
    }
    assert!(
        !on_runtime.load(Ordering::SeqCst),
        "a take ran on the runtime's thread"
    );
    assert_eq!(turn.let_in(), SNAPSHOTS_WAITING + 1);
    let past = tokio::time::timeout(Duration::from_secs(5), in_turn(&readers, || ()))
        .await
        .expect("an answer at once")
        .expect_err("no place is left");
    assert_eq!(
        (past.code(), past.message()),
        (
            Code::ResourceExhausted,
            "32 snapshots wait their turn: ask again later"
        )
    );
    for _ in 0..=SNAPSHOTS_WAITING {
        release.send(()).expect("a take waits for the word");
    }
    let mut ended = Vec::new();
    while let Some(call) = calls.join_next().await {
        ended.push(call.expect("the call's task").expect("its turn came"));
    }
    ended.sort_unstable();
    assert_eq!(ended, (0..=SNAPSHOTS_WAITING).collect::<Vec<_>>());
    assert_eq!(most.load(Ordering::SeqCst), 1, "two takes ran at once");
    assert_eq!(turn.let_in(), 0, "each place went back");
}

/// A caller that leaves frees the turn no earlier than its take ends:
/// the take holds the turn and the place, not the caller's future. The
/// first call's task is ended while its take waits for the case's word.
/// Its place stays taken, and a second call's take does not begin until
/// the word comes.
#[tokio::test]
async fn a_caller_that_leaves_frees_the_turn_no_earlier_than_its_take_ends() {
    let readers = readers();
    let turn = readers.snapshots();
    let (release, word) = mpsc::channel::<()>();
    let (started, at_work) = mpsc::channel::<()>();
    let mut calls = JoinSet::new();
    let first = calls.spawn({
        let readers = Arc::clone(&readers);
        async move {
            let take = move || {
                started.send(()).expect("the case listens");
                word.recv_timeout(Duration::from_secs(30)).is_ok()
            };
            in_turn(&readers, take).await.map(|_told| ())
        }
    });
    // The first take is at work on the blocking pool.
    let since = Instant::now();
    while at_work.try_recv().is_err() {
        assert!(since.elapsed() < Duration::from_secs(20), "the take began");
        tokio::task::yield_now().await;
    }
    // Its caller leaves.
    first.abort();
    let left = calls.join_next().await.expect("the first call");
    assert!(
        left.is_err_and(|ended| ended.is_cancelled()),
        "the caller left"
    );
    assert_eq!(turn.let_in(), 1, "the place is the take's until it ends");

    // A second call is let in and waits: its take does not begin.
    let ran = Arc::new(AtomicBool::new(false));
    calls.spawn({
        let (readers, ran) = (Arc::clone(&readers), Arc::clone(&ran));
        async move { in_turn(&readers, move || ran.store(true, Ordering::SeqCst)).await }
    });
    let since = Instant::now();
    while turn.let_in() < 2 {
        assert!(
            since.elapsed() < Duration::from_secs(20),
            "the second call took no place"
        );
        tokio::task::yield_now().await;
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(
        !ran.load(Ordering::SeqCst),
        "a second take ran beside the first"
    );

    // The word comes: the first take ends, and the second has its turn.
    release.send(()).expect("the take waits for the word");
    calls
        .join_next()
        .await
        .expect("the second call")
        .expect("its task")
        .expect("its turn came");
    assert!(ran.load(Ordering::SeqCst), "the second take ran");
    let since = Instant::now();
    while turn.let_in() > 0 {
        assert!(
            since.elapsed() < Duration::from_secs(20),
            "a place did not go back"
        );
        tokio::task::yield_now().await;
    }
}

/// The last call out is the one whose place goes back while no other
/// call is let in, whether its take ended or its caller left while it
/// waited: the readers let their feed's kept cut go there, with no
/// watch open to share it. A call that leaves another let in is not the
/// last: the cut stays for that one.
#[tokio::test]
async fn the_last_call_out_is_the_one_that_leaves_no_call_let_in() {
    let (store, feed) = journaled_from(&LeasePlace::Process, 0);
    let objects = holder();
    let readers = Arc::new(Readers::of(feed.clone(), 8, SNAPSHOTS_WAITING));
    let turn = readers.snapshots();
    // A cut kept for the calls let in, as a take of every row keeps it.
    let keep = || {
        let kept = readers.cut(true, &objects, &store);
        assert!(kept.is_some() && feed.kept().is_some(), "a cut is kept");
    };

    // A call alone is the last out.
    keep();
    in_turn(&readers, || ()).await.expect("its turn");
    assert!(feed.kept().is_none(), "the last call out let the cut go");

    // Two calls are let in: the first out leaves the second let in. The
    // second take waits until the first call's place went back, and
    // finds the cut still kept.
    keep();
    let held = turn.hold().await;
    let taken = Arc::new(AtomicUsize::new(0));
    let mut calls = JoinSet::new();
    for _ in 0..2 {
        let (readers, feed, taken) = (Arc::clone(&readers), feed.clone(), Arc::clone(&taken));
        calls.spawn(async move {
            let alone = Arc::clone(&readers);
            let take = move || {
                if taken.fetch_add(1, Ordering::SeqCst) == 1 {
                    let since = Instant::now();
                    while alone.snapshots().let_in() > 1 {
                        assert!(
                            since.elapsed() < Duration::from_secs(20),
                            "the first call's place did not go back"
                        );
                        thread::yield_now();
                    }
                }
                feed.kept().is_some()
            };
            in_turn(&readers, take).await
        });
    }
    let since = Instant::now();
    while turn.let_in() < 2 {
        assert!(
            since.elapsed() < Duration::from_secs(20),
            "the calls took no place"
        );
        tokio::task::yield_now().await;
    }
    drop(held);
    while let Some(call) = calls.join_next().await {
        let kept = call.expect("the call's task").expect("its turn came");
        assert!(kept, "a call that left another let in let the cut go");
    }
    assert!(feed.kept().is_none(), "one last call of the two");

    // A caller that leaves while it waits is the last out too.
    keep();
    let held = turn.hold().await;
    let waiting = calls.spawn({
        let readers = Arc::clone(&readers);
        async move { in_turn(&readers, || true).await }
    });
    let since = Instant::now();
    while turn.let_in() < 1 {
        assert!(
            since.elapsed() < Duration::from_secs(20),
            "the call took no place"
        );
        tokio::task::yield_now().await;
    }
    waiting.abort();
    let left = calls.join_next().await.expect("the call");
    assert!(
        left.is_err_and(|ended| ended.is_cancelled()),
        "the caller left"
    );
    assert_eq!(turn.let_in(), 0, "its place went back");
    assert!(feed.kept().is_none(), "the caller that left");
    drop(held);
}

#[test]
fn a_snapshots_rows_are_the_previous_wire_rows() {
    let (store, objects) = (MemoryStore::new(), holder());
    for (key, model) in [
        ("grpc://user:secret@host-a:8000", "a"),
        ("grpc://host-b:8000", "b"),
        ("grpc://user:se/cret@host-c:8000", "a"),
        ("grpc://host-d:8000", "b"),
    ] {
        laid(&objects, &store, key, model);
    }
    let cut = Arc::new(objects.checkpoint(&store));
    let now = Instant::now() + Duration::from_secs(1);
    for models in [Vec::new(), vec!["a".to_owned()], vec!["none".to_owned()]] {
        for limit in [0, 1, 2, 3, usize::MAX] {
            let asked = WorkerRowsQuery {
                models: models.clone(),
                limit,
            };
            let (rows, serving) = objects.rows_serving(&store, &models, limit);
            let expected = legacy_rows(&cut.rows, &models, limit, now);
            for read in [Rows::Shared(Arc::clone(&cut)), Rows::Told(rows, serving)] {
                let found = paged(&asked, read, now);
                assert_eq!(found, expected, "{models:?}, {limit}");
            }
        }
    }
}

// The wire page as a snapshot filled it before the rows' shared paging.
fn legacy_rows(
    cut: &[WorkerRow],
    models: &[String],
    limit: usize,
    now: Instant,
) -> (Vec<proto::WorkerRow>, bool) {
    let serving = || {
        cut.iter().filter(|row| {
            models.is_empty() || row.facts.models.iter().any(|model| models.contains(model))
        })
    };
    let rows = fill_within(limit, serving(), |row| {
        let mut told = worker_wire::row(row);
        told.admitted_age_ms = super::super::replication::age_ms(now, row.admitted_at);
        let maker = told.maker.as_mut().map(|maker| &mut maker.key);
        for address in [&mut told.url, &mut told.registration_key, &mut told.engine]
            .into_iter()
            .chain(maker)
        {
            if let Some(clean) = without_userinfo(address) {
                *address = clean;
            }
        }
        told
    });
    let truncated = rows.len() < serving().count();
    (rows, truncated)
}

/// A row under `key` that serves `model`, written through `objects` and
/// ready: its id and its worker object.
fn ready(
    objects: &Objects<Members>,
    store: &MemoryStore,
    key: &str,
    model: &str,
) -> (WorkerId, Arc<dyn Worker>) {
    let written = objects.upsert(store, stated(key, model), Registrant::Control);
    let id = written.expect("the store takes the write").id();
    objects.connect_row(store, id, 1);
    let object = objects.registry().get_by_url(key);
    (id, object.expect("an object"))
}

/// The load monitor's report of the worker at `url`, sampled at
/// `sampled_at`: the queue, the running requests and the window of each of
/// its ranks.
fn report(
    url: &str,
    ranks: &[(i32, i32, i32)],
    sampled_at: Instant,
) -> (String, WorkerLoadResponse) {
    let rank = |&(queued, running, window): &(i32, i32, i32)| SchedulerLoadSnapshot {
        num_waiting_reqs: queued,
        num_running_reqs: running,
        max_running_requests: window,
        ..SchedulerLoadSnapshot::default()
    };
    let report = WorkerLoadResponse {
        dp_rank_count: i32::try_from(ranks.len()).expect("a few ranks"),
        loads: ranks.iter().map(rank).collect(),
        sampled_at: Some(sampled_at),
        ..WorkerLoadResponse::default()
    };
    (url.to_owned(), report)
}

/// The slices of the workers that serve `model-a`, `limit` rows a slice:
/// the rows, their health and their loads.
fn three(limit: usize) -> SnapshotQuery {
    SnapshotQuery {
        workers: true,
        health: true,
        loads: true,
        leases: false,
        spec: false,
        gateways: false,
        kv_index: false,
        rows: WorkerRowsQuery {
            models: vec!["model-a".to_owned()],
            limit,
        },
    }
}

/// The ids an answer's three slices of rows name, a slice each.
fn named(answer: &proto::Snapshot) -> [Vec<u64>; 3] {
    [
        answer.workers.iter().map(|row| row.id).collect(),
        answer.health.iter().map(|row| row.worker_id).collect(),
        answer.loads.iter().map(|row| row.worker_id).collect(),
    ]
}

/// The health slice tells what a decision reads of each worker object at
/// the take, in the contract's bits. It tells the gateways whose veto
/// stands on the worker at the take: a veto past its instant is not
/// counted. The rows come in the worker rows' order. The slices that are
/// not asked stay empty.
///
/// No probe of these workers failed, so `probe_failures` reads zero.
/// `reporting_ok` reads zero: it is not told. Each status was dated ahead
/// of the take, so each `since_ms` reads the two seconds the take stands
/// behind `now`, and no less.
#[test]
fn the_health_slice_tells_what_a_decision_reads_of_each_worker() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder();
    let (plain, _) = ready(&objects, &store, &url(1), "model-a");
    let (loaded, object) = ready(&objects, &store, &url(2), "model-a");
    assert!(object.set_overloaded(true), "the verdict is new");
    // Registered and not ready yet.
    let written = objects.upsert(&store, stated(&url(3), "model-a"), Registrant::Control);
    let waiting = written.expect("the store takes the write").id();
    let now = Instant::now();
    for gateway in [GatewayId(1), GatewayId(2)] {
        store.gateway_veto(gateway, plain, Some(now + Duration::from_secs(60)));
    }
    store.gateway_veto(GatewayId(1), loaded, Some(now + Duration::from_secs(1)));
    let generations = Generations::new(Arc::clone(&store), Arc::new(StageRegistry::builtin()));
    let loads = no_report();
    let asked = SnapshotQuery {
        workers: false,
        health: true,
        ..ROWS
    };
    let answer = taken(
        &asked,
        3,
        "controller-0",
        || Rows::Shared(Arc::new(objects.checkpoint(&store))),
        &held(&objects, &store, &loads),
        &generations,
        now + Duration::from_secs(2),
    )
    .expect("the health");
    let healthy = proto::HealthFlag::Healthy as u32;
    let overloaded = proto::HealthFlag::Overloaded as u32;
    let told: Vec<(u64, u32, u32)> = answer
        .health
        .iter()
        .map(|row| (row.worker_id, row.health, row.vetoing_gateways))
        .collect();
    assert_eq!(
        told,
        [
            (plain.0, healthy, 2),
            (loaded.0, healthy | overloaded, 0),
            (waiting.0, 0, 0)
        ]
    );
    for row in &answer.health {
        assert_eq!((row.probe_failures, row.reporting_ok), (0, 0));
        assert!((2_000..62_000).contains(&row.since_ms), "{row:?}");
    }
    assert!(answer.workers.is_empty() && answer.loads.is_empty() && !answer.truncated);
}

/// A health row's `since_ms` is how long the worker's status has stood at
/// this replica, at least: the time since the holder dated that status,
/// behind its move. A longer time than the field holds reads its largest
/// value. A status that moved and is not dated yet reads zero, never the
/// time of the status it left. The tell behind the move starts the time
/// anew.
#[test]
fn a_health_row_tells_how_long_its_workers_status_stood_at_least() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder();
    let facts = WorkerFacts {
        health: HealthPolicy {
            failure_threshold: 1,
            success_threshold: 1,
            ..HealthPolicy::default()
        },
        ..stated(&url(1), "model-a")
    };
    let written = objects.upsert(&store, facts, Registrant::Control);
    let row = written.expect("the store takes the write").id();
    let connects = Instant::now();
    objects.connect_row(&store, row, 1);
    let connected = Instant::now();
    let id = objects.object(row).expect("the row's object");
    let registry = objects.registry().as_ref();
    let object = registry.get(&id).expect("it stands");
    let generations = Generations::new(Arc::clone(&store), Arc::new(StageRegistry::builtin()));
    let loads = no_report();
    let asked = SnapshotQuery {
        workers: false,
        health: true,
        ..ROWS
    };
    // The row's bits and its time, at a take at `now`.
    let told = |now: Instant| {
        let answer = taken(
            &asked,
            3,
            "controller-0",
            || Rows::Shared(Arc::new(objects.checkpoint(&store))),
            &held(&objects, &store, &loads),
            &generations,
            now,
        )
        .expect("the health");
        let [health] = answer.health.as_slice() else {
            panic!("one health row: {:?}", answer.health);
        };
        (health.health, health.since_ms)
    };
    // What the write between two instants adds to a time read behind the
    // second, at most.
    let within = |from: Instant, to: Instant| {
        let took = to.saturating_duration_since(from).as_millis();
        u32::try_from(took).expect("a brief write") + 1
    };
    let healthy = proto::HealthFlag::Healthy as u32;

    // Dated behind the connect signal's move: no later than `connected`.
    let (bits, stood) = told(connected + Duration::from_secs(5));
    assert_eq!(bits, healthy);
    let most = 5_000 + within(connects, connected);
    assert!((5_000..=most).contains(&stood), "{stood} of {most}");
    let (_, stood) = told(connected + Duration::from_secs(60 * 24 * 3_600));
    assert_eq!(stood, u32::MAX, "sixty days");

    // A probe's verdict moves the object, and nothing is dated yet.
    let revision = object.revision();
    let verdict = HealthSink::probe_outcome(registry, &id, false, revision, object.status());
    let ProbeAnswer::Moved { old, new } = verdict else {
        panic!("one failed probe of one moves a ready worker: {verdict:?}");
    };
    assert_eq!(told(Instant::now() + Duration::from_secs(5)), (0, 0));

    // The tell behind it dates the status the object stands in.
    let tells = Instant::now();
    let told_store = objects.tell_status(&store, &id, revision, (old, new), &|| true);
    assert!(told_store.stands().is_some(), "the store took the status");
    let dated = Instant::now();
    let (bits, stood) = told(dated + Duration::from_secs(1));
    assert_eq!(bits, 0);
    let most = 1_000 + within(tells, dated);
    assert!((1_000..=most).contains(&stood), "{stood} of {most}");
}

/// A health row never tells one status's bits with the time another
/// stood. The holder reads the status the time is of, and the row's bits
/// are read behind it, as a decision reads them. A move of the object
/// between the two reads leaves the row its bits and no time. The moves
/// are a probe's verdict either way, a verdict between two statuses that
/// state the same bits, and a drain.
#[test]
fn a_health_row_tells_no_time_where_its_worker_moved_between_the_two_reads() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder();
    let facts = WorkerFacts {
        health: HealthPolicy {
            failure_threshold: 1,
            success_threshold: 1,
            ..HealthPolicy::default()
        },
        ..stated(&url(1), "model-a")
    };
    let written = objects.upsert(&store, facts, Registrant::Control);
    let row = written.expect("the store takes the write").id();
    objects.connect_row(&store, row, 1);
    let id = objects.object(row).expect("the row's object");
    let registry = objects.registry().as_ref();
    let revision = registry.get(&id).expect("it stands").revision();
    // One probe, judged with no word to the holder yet: the object's move,
    // the status it left and the one it took, where the probe moved it.
    let probe = |passed: bool| {
        let launched = registry.get(&id).expect("it stands").status();
        match HealthSink::probe_outcome(registry, &id, passed, revision, launched) {
            ProbeAnswer::Moved { old, new } => Some((old, new)),
            ProbeAnswer::Stood(_) => None,
            stale @ ProbeAnswer::Stale => panic!("the registry judges the probe: {stale:?}"),
        }
    };
    // The tell behind a verdict dates the status the object stands in.
    let tell = |moved: Option<(ObjectStatus, ObjectStatus)>| {
        let moved = moved.expect("the probe moved the object");
        let told = objects.tell_status(&store, &id, revision, moved, &|| true);
        assert!(told.stands().is_some(), "the store took the status");
    };
    // The bits and the time of the row a take a minute on tells, where
    // `moves` moves the object between the holder's read of its status and
    // the read of the bits.
    let torn = |moves: &dyn Fn()| {
        let read = objects.read_object(row, |object, dated| {
            moves();
            let minute = Duration::from_secs(60);
            let stood = dated.map(|(status, since)| (status, since.elapsed() + minute));
            let told = health_row(row, object, 0, stood);
            (told.health, told.since_ms)
        });
        read.expect("the row's object")
    };
    let healthy = proto::HealthFlag::Healthy as u32;
    let draining = proto::HealthFlag::Draining as u32;
    let moved = Cell::new(None);

    // Ready at the holder's read, and not ready at the read of the bits.
    let fails = || moved.set(probe(false));
    assert_eq!(torn(&fails), (0, 0), "a ready worker's minute");
    tell(moved.take());
    // Not ready at the holder's read, and ready at the read of the bits.
    let passes = || moved.set(probe(true));
    assert_eq!(torn(&passes), (healthy, 0), "a minute out of rotation");
    tell(moved.take());
    // Not ready at the holder's read, and failed at the read of the bits.
    // The two statuses state the same bits: the status read again behind
    // the bits tells the move.
    tell(probe(false));
    let stood = (probe(false), probe(false));
    assert_eq!(
        stood,
        (None, None),
        "two failed probes of the three that fail it"
    );
    assert_eq!(torn(&fails), (0, 0), "a not ready worker's minute");
    let failed = Some((ObjectStatus::NotReady, ObjectStatus::Failed));
    assert_eq!(moved.get(), failed, "the third failed probe");
    tell(moved.take());
    // Failed at the holder's read, and drained at the read of the bits.
    let drains = || {
        let drained = |_: &Arc<dyn Worker>| ((), Some(ObjectStatus::Draining));
        let written = registry.apply_if_revision(&id, revision, drained);
        assert!(written.is_some(), "the object drains");
    };
    assert_eq!(torn(&drains), (draining, 0), "a minute before the drain");
}

/// The time a status has stood is told beside the bits that status states
/// alone. Bits read inside a move that went there and back are another
/// status's. The status read again behind them is the dated one, and the
/// bits still tell no time with it: by the ready bit, and by the draining
/// bit.
#[test]
fn a_time_is_not_told_beside_the_bits_of_a_move_that_went_there_and_back() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder();
    let facts = WorkerFacts {
        health: HealthPolicy {
            failure_threshold: 1,
            success_threshold: 1,
            ..HealthPolicy::default()
        },
        ..stated(&url(1), "model-a")
    };
    let written = objects.upsert(&store, facts, Registrant::Control);
    let row = written.expect("the store takes the write").id();
    objects.connect_row(&store, row, 1);
    let id = objects.object(row).expect("the row's object");
    let registry = objects.registry().as_ref();
    let object = registry.get(&id).expect("it stands");
    let revision = object.revision();
    // The bits a decision reads of the object now.
    let bits = || records::object_stated(object.as_ref()).0;
    // Whether the time of `status` is told beside `health`.
    let told = |status: ObjectStatus, health| stands(object.as_ref(), status, health);
    assert!(told(ObjectStatus::Ready, bits()), "a ready worker at rest");

    // A probe's verdict moves the ready object, its bits are read, and a
    // tell under a term that ended takes the move back.
    let verdict = HealthSink::probe_outcome(registry, &id, false, revision, object.status());
    let ProbeAnswer::Moved { old, new } = verdict else {
        panic!("one failed probe of one moves a ready worker: {verdict:?}");
    };
    let moved = bits();
    let refused = objects.tell_status(&store, &id, revision, (old, new), &|| false);
    assert!(refused.stands().is_none(), "the store took no word");
    assert_eq!(
        object.status(),
        ObjectStatus::Ready,
        "the move is taken back"
    );
    assert!(
        !told(ObjectStatus::Ready, moved),
        "the bits of a not ready worker"
    );
    assert!(told(ObjectStatus::Ready, bits()), "at rest again");

    // Another writer drains a not ready object and puts it back: the two
    // statuses differ in the draining bit alone.
    let write = |status: ObjectStatus| {
        let lays = |_: &Arc<dyn Worker>| ((), Some(status));
        let written = registry.apply_if_revision(&id, revision, lays);
        assert!(written.is_some(), "the registry's own write");
    };
    write(ObjectStatus::NotReady);
    let stood = bits();
    write(ObjectStatus::Draining);
    let drained = bits();
    write(ObjectStatus::NotReady);
    assert!(
        told(ObjectStatus::NotReady, stood),
        "a not ready worker at rest"
    );
    assert!(
        !told(ObjectStatus::NotReady, drained),
        "the bits of a drain"
    );
}

/// A health row's `probe_failures` is the count the worker's next health
/// verdict stands on. It is the failed probes in a row its object counts,
/// as the registry's state machine steps them for the health adapter. A
/// verdict the count brought sets it to zero, and so does a passed probe.
#[test]
fn a_health_row_tells_the_failed_probes_its_next_verdict_stands_on() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder();
    let facts = WorkerFacts {
        health: HealthPolicy {
            failure_threshold: 3,
            success_threshold: 1,
            ..HealthPolicy::default()
        },
        ..stated(&url(1), "model-a")
    };
    let written = objects.upsert(&store, facts, Registrant::Control);
    let row = written.expect("the store takes the write").id();
    objects.connect_row(&store, row, 1);
    let id = objects.object(row).expect("the row's object");
    let registry = objects.registry().as_ref();
    let object = registry.get(&id).expect("it stands");
    // One probe, judged by the registry's own state machine as the health
    // adapter hands it on.
    let probe = |passed: bool| {
        HealthSink::probe_outcome(registry, &id, passed, object.revision(), object.status())
    };
    let generations = Generations::new(Arc::clone(&store), Arc::new(StageRegistry::builtin()));
    let loads = no_report();
    let asked = SnapshotQuery {
        workers: false,
        health: true,
        ..ROWS
    };
    // The row's bits and its count, at a take.
    let told = || {
        let answer = taken(
            &asked,
            3,
            "controller-0",
            || Rows::Shared(Arc::new(objects.checkpoint(&store))),
            &held(&objects, &store, &loads),
            &generations,
            Instant::now(),
        )
        .expect("the health");
        let [health] = answer.health.as_slice() else {
            panic!("one health row: {:?}", answer.health);
        };
        (health.health, health.probe_failures)
    };
    let healthy = proto::HealthFlag::Healthy as u32;
    assert_eq!(told(), (healthy, 0), "no probe failed yet");
    for failed in 1..=2 {
        assert!(matches!(probe(false), ProbeAnswer::Stood(_)));
        assert_eq!(told(), (healthy, failed), "under the threshold of three");
    }
    // The third failed probe brings the verdict, and the count starts
    // again toward the next one.
    assert!(matches!(probe(false), ProbeAnswer::Moved { .. }));
    assert_eq!(told(), (0, 0), "the verdict the count brought");
    assert!(matches!(probe(false), ProbeAnswer::Stood(_)));
    assert_eq!(told(), (0, 1), "toward the verdict that fails the worker");
    assert!(matches!(probe(true), ProbeAnswer::Moved { .. }));
    assert_eq!(told(), (healthy, 0), "a passed probe");
}

/// The loads slice tells each worker's report as a decision's record
/// states it, aged at the take: one sample a worker under no rank, the
/// ranks of its report summed. A worker the load monitor holds no report
/// of has no sample.
#[test]
fn the_loads_slice_tells_each_workers_report_aged_at_the_take() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder();
    let (reporting, _) = ready(&objects, &store, &url(1), "model-a");
    ready(&objects, &store, &url(2), "model-a");
    let sampled_at = Instant::now();
    let two_ranks = report(&url(1), &[(3, 2, 8), (1, 4, 8)], sampled_at);
    let loads = LoadSnapshot::from_loads_for_test(vec![two_ranks]);
    let generations = Generations::new(Arc::clone(&store), Arc::new(StageRegistry::builtin()));
    let asked = SnapshotQuery {
        workers: false,
        loads: true,
        ..ROWS
    };
    let answer = taken(
        &asked,
        3,
        "controller-0",
        || Rows::Shared(Arc::new(objects.checkpoint(&store))),
        &held(&objects, &store, &loads),
        &generations,
        sampled_at + Duration::from_millis(250),
    )
    .expect("the loads");
    let [sample] = answer.loads.as_slice() else {
        panic!("one sample: {:?}", answer.loads);
    };
    let load = sample.load.as_ref().expect("the report's row");
    assert_eq!(
        (sample.worker_id, sample.dp_rank, sample.resident_counted),
        (reporting.0, 0, false)
    );
    assert_eq!(
        (
            load.queued,
            load.running,
            load.max_running,
            load.report_age_ms
        ),
        (4, 6, 16, 250)
    );
    assert_eq!(load.source, proto::SignalSource::Poll as i32);
    assert!(answer.workers.is_empty() && answer.health.is_empty() && !answer.truncated);
}

/// The health and the loads name the workers the worker rows name: the
/// models asked, the rows' order and the limit a slice, by either road of
/// the read. A limit that leaves a worker out is said, and no limit names
/// every worker of the model.
#[test]
fn the_health_and_the_loads_name_the_workers_the_rows_name() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder();
    let (first, _) = ready(&objects, &store, &url(1), "model-a");
    ready(&objects, &store, &url(2), "model-b");
    let (second, _) = ready(&objects, &store, &url(3), "model-a");
    let (third, _) = ready(&objects, &store, &url(4), "model-a");
    let now = Instant::now();
    let reports = (1..=4).map(|n| report(&url(n), &[(0, 1, 8)], now));
    let loads = LoadSnapshot::from_loads_for_test(reports.collect());
    let generations = Generations::new(Arc::clone(&store), Arc::new(StageRegistry::builtin()));
    let take = |asked: &SnapshotQuery, shared: bool| {
        let read = || {
            if shared {
                return Rows::Shared(Arc::new(objects.checkpoint(&store)));
            }
            let (rows, serving) =
                objects.rows_serving(&store, &asked.rows.models, asked.rows.limit);
            Rows::Told(rows, serving)
        };
        let held = held(&objects, &store, &loads);
        taken(asked, 3, "controller-0", read, &held, &generations, now).expect("the slices")
    };
    for shared in [true, false] {
        let answer = take(&three(2), shared);
        let two = vec![first.0, second.0];
        assert_eq!(named(&answer), [two.clone(), two.clone(), two], "{shared}");
        assert!(answer.truncated, "the model's third worker is left out");

        let answer = take(&three(usize::MAX), shared);
        let every = vec![first.0, second.0, third.0];
        assert_eq!(named(&answer), [every.clone(), every.clone(), every]);
        assert!(!answer.truncated, "{shared}");
    }
}

/// A row whose worker object left since the rows were read is in neither
/// slice. The worker rows are the read's, and still name it.
#[test]
fn a_row_whose_object_left_since_the_read_is_in_neither_slice() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder();
    let (stays, _) = ready(&objects, &store, &url(1), "model-a");
    let (leaves, _) = ready(&objects, &store, &url(2), "model-a");
    let now = Instant::now();
    let reports = (1..=2).map(|n| report(&url(n), &[(0, 1, 8)], now));
    let loads = LoadSnapshot::from_loads_for_test(reports.collect());
    let generations = Generations::new(Arc::clone(&store), Arc::new(StageRegistry::builtin()));
    let cut = Arc::new(objects.checkpoint(&store));
    objects
        .remove(&store, leaves, 1)
        .expect("the store takes the removal");
    let answer = taken(
        &three(usize::MAX),
        3,
        "controller-0",
        || Rows::Shared(cut),
        &held(&objects, &store, &loads),
        &generations,
        now,
    )
    .expect("the slices");
    assert_eq!(
        named(&answer),
        [vec![stays.0, leaves.0], vec![stays.0], vec![stays.0]]
    );
    assert!(!answer.truncated);
}

/// One page's bytes bound a worker's parts together. Two worker rows that
/// fill a page to within a health row's bytes are both told where the rows
/// are asked alone. Asked with their health and their loads, the second
/// worker's parts pass the page: it is cut from every slice at once, and
/// the mark says so. The answer of the three slices stays under the frame
/// a stock client reads.
#[test]
fn a_pages_bytes_cut_every_slice_at_one_worker() {
    const FRAME: usize = 4 * 1024 * 1024;

    // Every take reads at an instant ahead of each row's admission, so a
    // row tells no age and weighs the same at each take.
    let at = Instant::now();
    let wide = |n: usize, len: usize| format!("grpc://{n}.{}:8000", "u".repeat(len));
    // What one such row weighs in an answer, ready: its address three times.
    let weighed = |len: usize| {
        let (store, objects) = (MemoryStore::new(), holder());
        ready(&objects, &store, &wide(0, len), "model-a");
        let (told, _) = rows(&objects.checkpoint(&store).rows, &ROWS, at);
        message::encoded_len(4, &told[0])
    };
    let first = PAGE_BYTES / 6 - 100;
    let len = first + (PAGE_BYTES / 2 - weighed(first)) / 3;
    let two = 2 * weighed(len);
    assert!(two <= PAGE_BYTES && PAGE_BYTES - two < 6, "{two}");

    let store = Arc::new(MemoryStore::new());
    let objects = holder();
    let ids: Vec<u64> = (0..3)
        .map(|n| ready(&objects, &store, &wide(n, len), "model-a").0 .0)
        .collect();
    let reports = (0..3).map(|n| report(&wide(n, len), &[(0, 1, 8)], at));
    let loads = LoadSnapshot::from_loads_for_test(reports.collect());
    let generations = Generations::new(Arc::clone(&store), Arc::new(StageRegistry::builtin()));
    let take = |asked: &SnapshotQuery| {
        let read = || Rows::Shared(Arc::new(objects.checkpoint(&store)));
        let held = held(&objects, &store, &loads);
        taken(asked, 3, "controller-0", read, &held, &generations, at).expect("the slices")
    };

    let alone = take(&ROWS);
    assert_eq!(named(&alone), [ids[..2].to_vec(), Vec::new(), Vec::new()]);
    assert!(alone.truncated, "the third row passes the page");

    let every = take(&three(usize::MAX));
    let one = ids[..1].to_vec();
    assert_eq!(named(&every), [one.clone(), one.clone(), one]);
    assert!(every.truncated, "the second worker's parts pass the page");
    assert!(every.encoded_len() < FRAME, "{}", every.encoded_len());
}

const SECOND: Duration = Duration::from_secs(1);

/// A single's lease of `gateway` under `id` on `worker`, issued at `at`
/// with five seconds to its dispatch.
fn lease_on(gateway: GatewayId, id: u64, worker: WorkerId, at: Instant) -> LeaseRecord {
    LeaseRecord {
        lease: Lease {
            id: LeaseId(id),
            ..Lease::default()
        },
        gateway,
        request: id,
        target: worker,
        picked: PickRecord::default(),
        decode: None,
        untold: false,
        term: 0,
        issued_at: at,
        dispatch_deadline: at + 5 * SECOND,
        state: LeaseState::ISSUED,
    }
}

/// A pick of one target on `worker` at `rank`, as a record keeps it.
fn ranked(worker: WorkerId, rank: u16) -> PickRecord {
    let mut targets = Targets::new();
    targets.push(Target {
        id: worker,
        dp_rank: rank,
        ..Target::default()
    });
    PickRecord::of(&targets)
}

/// The leases slice alone: `limit` sides at most, on the workers that
/// serve `models`.
fn leases(models: &[&str], limit: usize) -> SnapshotQuery {
    SnapshotQuery {
        workers: false,
        leases: true,
        rows: WorkerRowsQuery {
            models: models.iter().map(|model| (*model).to_owned()).collect(),
            limit,
        },
        ..ROWS
    }
}

/// The lease ids an answer's rows name, in the rows' order.
fn lease_ids(answer: &proto::Snapshot) -> Vec<u64> {
    let ids = answer.leases.iter().filter_map(|row| row.lease.as_ref());
    ids.map(|lease| lease.id).collect()
}

/// The leases slice tells each side in flight, the longest on file first:
/// a single's lease as one row, a pair's as two rows of one id. A row
/// names its gateway by the subject the presence table holds, and a
/// gateway with no row there by its fingerprint, in a form no name takes.
/// It names its request by the fingerprint's eight bytes. A side that
/// waits tells what is left of its dispatch deadline, and a dispatched
/// side says so. The leases of every model read no worker row.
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
    // A pair of a gateway with no session, a second later: its decode side
    // is dispatched.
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

/// A limit bounds the leases to the longest on file and says what it left
/// out. No limit keeps the answer's own bound of rows, and says so too. An
/// answer that holds every side in flight says nothing.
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

/// With models named, the leases told are the sides on the workers that
/// serve one, by either road of the read. A worker of two models tells its
/// leases under either. The set of those workers is not cut by the limit.
/// One row a slice still tells the longest on file of the model, on a
/// worker the worker rows left out.
#[test]
fn the_leases_of_named_models_are_the_sides_on_their_workers() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let objects = holder();
    let (a, _) = ready(&objects, &store, &url(1), "model-a");
    let (b, _) = ready(&objects, &store, &url(2), "model-b");
    let two_models = WorkerFacts {
        models: vec!["model-a".to_owned(), "model-b".to_owned()],
        ..stated(&url(3), "model-a")
    };
    let written = objects.upsert(&store, two_models, Registrant::Control);
    let both = written.expect("the store takes the write").id();
    let gateway = GatewayId(11);
    // The longest on file is on the worker of two models.
    for (after, id, worker) in [(0, 3, both), (1, 1, a), (2, 2, b)] {
        let at = t0 + Duration::from_millis(after);
        store
            .issue(lease_on(gateway, id, worker, at))
            .expect("filed");
    }
    let loads = no_report();
    let generations = Generations::new(Arc::clone(&store), Arc::new(StageRegistry::builtin()));
    let readers = readers();
    let take = |asked: &SnapshotQuery, shared: bool| {
        let read = || {
            if shared {
                return Rows::Shared(Arc::new(objects.checkpoint(&store)));
            }
            super::read(asked, &readers, (&objects, &store))
        };
        let held = Held {
            objects: &objects,
            store: &store,
            loads: &loads,
            gateways: &gateways,
            streams: &NO_STREAM,
        };
        taken(
            asked,
            3,
            "controller-0",
            read,
            &held,
            &generations,
            t0 + SECOND,
        )
        .expect("the slices")
    };
    for shared in [true, false] {
        let of = |models: &[&str]| lease_ids(&take(&leases(models, usize::MAX), shared));
        assert_eq!(of(&["model-a"]), [3, 1], "{shared}");
        assert_eq!(of(&["model-b"]), [3, 2], "{shared}");
        assert_eq!(of(&["model-b", "model-a"]), [3, 1, 2], "{shared}");
        assert_eq!(of(&["model-c"]), [0_u64; 0], "{shared}");
        assert_eq!(of(&[]), [3, 1, 2], "{shared}");

        let one = SnapshotQuery {
            workers: true,
            ..leases(&["model-a"], 1)
        };
        let answer = take(&one, shared);
        let rows: Vec<u64> = answer.workers.iter().map(|row| row.id).collect();
        assert_eq!(rows, [a.0], "the model's first row, {shared}");
        assert_eq!(lease_ids(&answer), [3], "on the worker of two models");
        assert!(answer.truncated);
    }
}

/// A file of leases past the bound of one pass is read that far, and the
/// answer says `truncated`: the call did not see the rest. The leases are
/// on a worker of another model than the one asked, so no other bound
/// bites and no row is told. 4,096 sides on file are read whole. One more
/// is a record the pass does not read, on whatever worker it stands.
#[test]
fn a_file_past_the_bound_of_a_pass_is_said_truncated() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let objects = holder();
    let _asked = ready(&objects, &store, &url(1), "model-a");
    let (other, _) = ready(&objects, &store, &url(2), "model-b");
    let gateway = GatewayId(11);
    let loads = no_report();
    let generations = Generations::new(Arc::clone(&store), Arc::new(StageRegistry::builtin()));
    let readers = readers();
    let asked = leases(&["model-a"], usize::MAX);
    let take = || {
        let held = Held {
            objects: &objects,
            store: &store,
            loads: &loads,
            gateways: &gateways,
            streams: &NO_STREAM,
        };
        let read = || super::read(&asked, &readers, (&objects, &store));
        taken(
            &asked,
            3,
            "controller-0",
            read,
            &held,
            &generations,
            t0 + SECOND,
        )
        .expect("the leases")
    };
    for id in 1..=4_096 {
        let filed = store.issue(lease_on(gateway, id, other, t0));
        filed.expect("filed");
    }
    let whole = take();
    assert!(whole.leases.is_empty() && !whole.truncated, "read whole");
    let filed = store.issue(lease_on(gateway, 4_097, other, t0));
    filed.expect("filed");
    let cut = take();
    assert!(cut.leases.is_empty() && cut.truncated, "a record not read");
}

/// A lease row at its largest measures 346 bytes in the answer: a name of
/// 253 bytes and every number at its widest. The answer's bound of rows
/// holds that many under the leases' bytes. Every served slice asked
/// together stays under a frame, and so does a page of worker rows alone
/// beside the leases. The leases are as wide as a file holds them, and
/// the table of gateways is at its ceiling, each row at its largest.
#[test]
fn the_leases_fit_a_frame_beside_a_page_of_worker_rows() {
    const FRAME: usize = 4 * 1024 * 1024;
    const WIDEST: usize = 346;

    let (_elector, store, gateways, t0) = leading(GRACE);
    let gateway = GatewayId(11);
    let _seat = gateways
        .welcome(gateway, &"g".repeat(253), 1, t0)
        .expect("the table takes the Hello");
    // The table at its ceiling: each gateway with the widest name and zone.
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

    // More sides than the answer holds, each as wide as a filed one gets.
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
    // Worker rows past a page's bytes, each with its health and its load.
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
            gateways: true,
            kv_index: false,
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
        let measure = answer.encoded_len();
        assert!(measure < FRAME, "{with_health}: {measure}");
    }
    assert_eq!(seats.len(), 1_023);
}

/// A name longer than any a caller states stops the leases short of their
/// bytes, and the answer says a side was left out. The bound holds
/// whatever a name measures.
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

/// The leases and the gateways slices alone take the turn of a file of
/// leases. A take of every other served slice takes none. A take of the
/// leases takes each file's once, and so does a take of the gateways, for
/// its counts: a take of both takes it twice. Where the table holds no
/// gateway, the gateways take none.
#[test]
fn the_leases_and_the_gateways_slices_alone_take_a_files_turn() {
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
    let before = store.turn_takes();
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
    assert_eq!(
        store.turn_takes(),
        before,
        "no lease and no gateway asked, no turn taken"
    );

    let answer = take(&leases(&["model-a"], usize::MAX), &gateways);
    assert_eq!(lease_ids(&answer), [1]);
    assert_eq!(store.turn_takes(), before + 1, "the one file's turn, once");

    let every = gateways_alone(&[], usize::MAX);
    let answer = take(&every, &gateways);
    assert_eq!(answer.gateways[0].leases, 1);
    assert_eq!(store.turn_takes(), before + 2, "the one file's turn, once");

    // A table that holds no gateway: no count to read.
    assert!(take(&every, &NO_GATEWAY).gateways.is_empty());
    assert_eq!(store.turn_takes(), before + 2, "no gateway, no turn taken");

    let both = SnapshotQuery {
        leases: true,
        ..every
    };
    let answer = take(&both, &gateways);
    assert_eq!(
        (lease_ids(&answer), answer.gateways[0].leases),
        (vec![1], 1)
    );
    assert_eq!(store.turn_takes(), before + 4, "a pass a slice asked");
}

/// The gateways slice alone: `limit` rows at most, with `models` named.
fn gateways_alone(models: &[&str], limit: usize) -> SnapshotQuery {
    SnapshotQuery {
        workers: false,
        gateways: true,
        kv_index: false,
        rows: WorkerRowsQuery {
            models: models.iter().map(|model| (*model).to_owned()).collect(),
            limit,
        },
        ..ROWS
    }
}

/// The gateways slice as `gateways` and `streams` hold it at `now`: no
/// worker row is read for it.
fn gateways_at(
    asked: &SnapshotQuery,
    (store, gateways): (&Arc<MemoryStore>, &Gateways),
    streams: &Streams,
    now: Instant,
) -> proto::Snapshot {
    let (objects, loads) = (holder(), no_report());
    let generations = Generations::new(Arc::clone(store), Arc::new(StageRegistry::builtin()));
    let held = Held {
        objects: &objects,
        store,
        loads: &loads,
        gateways,
        streams,
    };
    let read = || -> Rows { panic!("the gateways read no worker row") };
    taken(asked, 3, "controller-0", read, &held, &generations, now).expect("the gateways")
}

/// A session's answer to a pushed policy spec of `generation`.
fn spec_answer(generation: u64, accepted: bool) -> SpecAnswer {
    SpecAnswer {
        generation,
        accepted,
        error: String::new(),
    }
}

/// The gateways slice tells each gateway the presence table holds, by
/// name. A gateway whose session stands reads no idle time, the decide
/// streams it holds open, and what its `Hello` said. Its generation is the
/// last its session accepted: 0 before the first, and a refusal moves
/// nothing.
///
/// A gateway whose session ended tells its idle time since that end and no
/// stream, until its grace period is over. A zone over 256 bytes reads
/// empty, and `leases` reads 0: neither gateway holds a lease.
#[test]
fn the_gateways_slice_tells_each_gateway_the_table_holds() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    // The table's keys stand in the other order than the names.
    let (stands, leaves) = (GatewayId(0xb), GatewayId(0xa));
    let seat = gateways.welcome(stands, "gateway-a", 1, t0);
    let seat = seat.expect("the table takes the Hello");
    seat.said(3, "zone-1");
    let left = gateways.welcome(leaves, "gateway-b", 1, t0);
    let left = left.expect("the table takes the Hello");
    left.said(2, &"z".repeat(257));
    let streams = Arc::new(Streams::new(MAX_STREAMS));
    let _open = (streams.opened(stands), streams.opened(stands));
    let every = gateways_alone(&[], usize::MAX);
    let take = |now: Instant| gateways_at(&every, (&store, &gateways), &streams, now);
    let standing = |accepted: u64| proto::GatewayRow {
        gateway_id: "gateway-a".to_owned(),
        acknowledged_generation: accepted,
        decide_streams: 2,
        leases: 0,
        zone: "zone-1".to_owned(),
        idle_ms: 0,
        protocol: 3,
    };
    let other = |idle_ms: u32| proto::GatewayRow {
        gateway_id: "gateway-b".to_owned(),
        acknowledged_generation: 0,
        decide_streams: 0,
        leases: 0,
        zone: String::new(),
        idle_ms,
        protocol: 2,
    };
    let first = take(t0 + SECOND);
    assert_eq!(first.gateways, [standing(0), other(0)], "no answer yet");
    assert!(!first.truncated && first.workers.is_empty());

    assert!(seat.answered(spec_answer(6, true)));
    assert_eq!(take(t0 + SECOND).gateways[0], standing(6));
    assert!(seat.answered(spec_answer(7, false)));
    let refused = take(t0 + SECOND);
    assert_eq!(refused.gateways[0], standing(6), "a refusal moves nothing");

    // The session's end is dated by the clock, between these two reads.
    let before = Instant::now();
    drop(left);
    let after = Instant::now();
    let told = take(after + 7 * SECOND);
    let idle = told.gateways[1].idle_ms;
    let slack = u32::try_from((after - before).as_millis()).expect("a short while");
    assert!((7_000..=7_000 + slack).contains(&idle), "{idle}");
    assert_eq!(told.gateways, [standing(6), other(idle)]);

    let over = take(after + GRACE);
    assert_eq!(over.gateways, [standing(6)], "a period that is over");
}

/// The gateways come by name, bytewise, whatever order their keys have. A
/// limit keeps the first of that order and says what it left out. Models
/// name no gateway: every gateway is told whatever models are asked.
#[test]
fn the_gateways_come_by_name_and_a_limit_keeps_the_first() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let named = [(1, "gateway-c"), (2, "gateway-a"), (3, "gateway-B")];
    let seats: Vec<_> = named
        .iter()
        .map(|&(key, name)| gateways.welcome(GatewayId(key), name, 1, t0))
        .collect();
    assert!(
        seats.iter().all(Result::is_ok),
        "the table takes each Hello"
    );
    let streams = Streams::new(MAX_STREAMS);
    let names = |asked: &SnapshotQuery| {
        let answer = gateways_at(asked, (&store, &gateways), &streams, t0 + SECOND);
        let rows = answer.gateways.into_iter().map(|row| row.gateway_id);
        (rows.collect::<Vec<_>>(), answer.truncated)
    };
    let by_name = ["gateway-B", "gateway-a", "gateway-c"].map(str::to_owned);
    assert_eq!(
        names(&gateways_alone(&[], usize::MAX)),
        (by_name.to_vec(), false)
    );
    assert_eq!(
        names(&gateways_alone(&[], 2)),
        (by_name[..2].to_vec(), true),
        "the first two of the order, and one left out"
    );
    assert_eq!(
        names(&gateways_alone(&["model-a"], usize::MAX)),
        (by_name.to_vec(), false),
        "a model names no gateway"
    );
}

/// A pair's decode side on `worker`, issued.
fn decode_on(worker: WorkerId) -> DecodeSide {
    DecodeSide {
        target: worker,
        picked: PickRecord::default(),
        session: Session::NONE,
        session_verdict: SessionVerdict::None,
        state: LeaseState::ISSUED,
        tokens: 0,
        target_index: 0,
        untold: false,
    }
}

/// A gateway row's `leases` counts the gateway's leases on file with a
/// side in flight. A single counts one, and so does a pair, which the
/// leases slice tells as two rows of one id. A lease that ended is not
/// counted, and a gateway with none reads 0. A lease of a gateway with no
/// row in the table is counted nowhere. Models name no gateway: the count
/// is of every worker's leases.
#[test]
fn a_gateway_row_counts_its_leases_in_flight_and_a_pair_once() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let (busy, idle, absent) = (GatewayId(0xa), GatewayId(0xb), GatewayId(0xc));
    let seats = [(busy, "gateway-a"), (idle, "gateway-b")]
        .map(|(key, name)| gateways.welcome(key, name, 1, t0));
    assert!(
        seats.iter().all(Result::is_ok),
        "the table takes each Hello"
    );
    // A single, a single that ended, and a pair.
    let filed = store.issue(lease_on(busy, 1, WorkerId(7), t0));
    filed.expect("filed");
    let filed = store.issue(lease_on(busy, 2, WorkerId(7), t0));
    filed.expect("filed");
    assert!(store.released(busy, LeaseId(2), None, ReleaseReason::ClientGone));
    let mut prefill = lease_on(busy, 3, WorkerId(8), t0);
    prefill.lease.side = Side::Prefill;
    let filed = store.issue_pair(prefill, decode_on(WorkerId(9)));
    filed.expect("filed");
    let filed = store.issue(lease_on(absent, 4, WorkerId(7), t0));
    filed.expect("filed");
    let streams = Streams::new(MAX_STREAMS);
    let take =
        |asked: &SnapshotQuery| gateways_at(asked, (&store, &gateways), &streams, t0 + SECOND);
    let counts = |answer: &proto::Snapshot| {
        let rows = answer.gateways.iter();
        let counts = rows.map(|row| (row.gateway_id.clone(), row.leases));
        counts.collect::<Vec<_>>()
    };
    let told = [("gateway-a".to_owned(), 2), ("gateway-b".to_owned(), 0)];
    let alone = take(&gateways_alone(&[], usize::MAX));
    assert_eq!((counts(&alone), alone.truncated), (told.to_vec(), false));
    let of_a_model = take(&gateways_alone(&["model-a"], usize::MAX));
    assert_eq!(counts(&of_a_model), told, "a model names no gateway");
    // Both slices of one answer: the pair is two rows of one id there.
    let both = SnapshotQuery {
        leases: true,
        ..gateways_alone(&[], usize::MAX)
    };
    let answer = take(&both);
    assert_eq!(lease_ids(&answer), [1, 3, 3, 4]);
    assert_eq!(counts(&answer), told);
}

/// A gateway's count is whole past the bound of one pass, and cuts
/// nothing: the file keeps it, and no lease is read for it. One lease more
/// than a pass reads is counted, and the answer says no `truncated`. With
/// the leases asked too, the answer says `truncated` for them, and the
/// count is whole all the same.
#[test]
fn a_gateways_count_is_whole_past_the_bound_of_a_pass_and_cuts_nothing() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let gateway = GatewayId(11);
    let _seat = gateways
        .welcome(gateway, "gateway-a", 1, t0)
        .expect("the table takes the Hello");
    let streams = Streams::new(MAX_STREAMS);
    let take = |asked: &SnapshotQuery| {
        let answer = gateways_at(asked, (&store, &gateways), &streams, t0 + SECOND);
        (answer.gateways[0].leases, answer.truncated)
    };
    for id in 1..=4_097 {
        let filed = store.issue(lease_on(gateway, id, WorkerId(7), t0));
        filed.expect("filed");
    }
    let alone = gateways_alone(&[], usize::MAX);
    assert_eq!(take(&alone), (4_097, false), "counted whole, nothing cut");
    let both = SnapshotQuery {
        leases: true,
        ..gateways_alone(&[], usize::MAX)
    };
    assert_eq!(take(&both), (4_097, true), "the leases alone are cut");
}

/// Gateway rows at their largest stop short of the slice's bytes, and the
/// answer says a gateway was left out. A row with a name of 253 bytes, a
/// zone of 256 and the widest protocol number measures 524 bytes.
#[test]
fn a_cut_under_the_gateways_bytes_is_said() {
    const WIDEST: usize = 524;

    let (_elector, store, gateways, t0) = leading(GRACE);
    let zone = "z".repeat(256);
    let seats: Vec<_> = (0_u64..1_024)
        .map(|n| {
            let seat = gateways.welcome(GatewayId(n + 1), &format!("{n:0>253}"), 1, t0);
            let seat = seat.expect("under the table's ceiling");
            seat.said(u32::MAX, &zone);
            seat
        })
        .collect();
    let streams = Streams::new(MAX_STREAMS);
    let every = gateways_alone(&[], usize::MAX);
    let answer = gateways_at(&every, (&store, &gateways), &streams, t0 + SECOND);
    let measured = |row: &proto::GatewayRow| message::encoded_len(13, row);
    assert_eq!(measured(&answer.gateways[0]), WIDEST);
    assert_eq!(answer.gateways[0].gateway_id, format!("{:0>253}", 0));
    let bytes: usize = answer.gateways.iter().map(measured).sum();
    assert!(answer.truncated && answer.gateways.len() < seats.len());
    assert!(
        bytes <= GATEWAYS_BYTES && bytes + WIDEST > GATEWAYS_BYTES,
        "{bytes}"
    );
}

/// The cache index's summary alone, with `models` named.
fn kv_index_alone(models: &[&str]) -> SnapshotQuery {
    SnapshotQuery {
        workers: false,
        kv_index: true,
        rows: WorkerRowsQuery {
            models: models.iter().map(|model| (*model).to_owned()).collect(),
            limit: usize::MAX,
        },
        ..ROWS
    }
}

/// The answer to `asked` over `objects`' KV tables. No worker row is read
/// for it, and the store it is handed holds none.
fn summed_over(asked: &SnapshotQuery, objects: &Objects<Members>) -> proto::Snapshot {
    let (store, loads) = (Arc::new(MemoryStore::new()), no_report());
    let generations = Generations::new(Arc::clone(&store), Arc::new(StageRegistry::builtin()));
    let read = || -> Rows { panic!("the summary reads no worker row") };
    let held = held(objects, &store, &loads);
    let answer = taken(
        asked,
        3,
        "controller-0",
        read,
        &held,
        &generations,
        Instant::now(),
    );
    answer.expect("the summary")
}

/// The cache index's summary tells the indexes of the models asked, and
/// every index where no model is named. It tells their blocks, the rows
/// that write them, and which of those rows were heard from. A row that
/// asks for no cache event is no row of it.
///
/// A model that no row writes an index for tells five zeros, as a holder
/// that was handed no tables does. A call that does not ask the slice is
/// told no summary, and the summary never says `truncated`.
#[test]
fn the_cache_index_is_summed_for_the_models_asked() {
    let tables = Arc::new(KvTables::default());
    let objects = holder().with_kv_tables(Arc::clone(&tables));
    let store = MemoryStore::new();
    let asking = |n: usize, model: &str| {
        let signals = Signals {
            events: true,
            ..Signals::default()
        };
        let facts = WorkerFacts {
            signals,
            ..stated(&url(n), model)
        };
        let written = objects.upsert(&store, facts, Registrant::Control);
        written.expect("the store takes the write").id()
    };
    // Two rows write the index of "m" and one that of "n". A fourth row
    // serves "m" and asks for no cache event.
    let (first, _unheard, other) = (asking(1, "m"), asking(2, "m"), asking(3, "n"));
    laid(&objects, &store, &url(4), "m");
    let heard = stored_chain(&tables, first, 1, &[1, 2, 3]);
    assert_eq!(heard, BatchOutcome::Applied);
    assert_eq!(stored_chain(&tables, other, 1, &[1]), BatchOutcome::Applied);

    let summed = |models: &[&str], objects: &Objects<Members>| {
        let answer = summed_over(&kv_index_alone(models), objects);
        assert!(!answer.truncated, "{models:?}");
        answer.kv_index.expect("the slice was asked")
    };
    let every = proto::KvIndexSummary {
        blocks: 4,
        workers: 3,
        ranks_live: 2,
        ranks_resyncing: 0,
        models: 2,
    };
    assert_eq!(summed(&[], &objects), every);
    let one = proto::KvIndexSummary {
        blocks: 3,
        workers: 2,
        ranks_live: 1,
        ranks_resyncing: 0,
        models: 1,
    };
    assert_eq!(summed(&["m"], &objects), one);
    let none = proto::KvIndexSummary::default();
    assert_eq!(summed(&["no-such-model"], &objects), none);
    assert_eq!(summed(&[], &holder()), none, "a holder handed no tables");
    // A call that does not ask the slice is told no summary.
    let unasked = SnapshotQuery {
        workers: false,
        ..ROWS
    };
    assert_eq!(summed_over(&unasked, &objects).kv_index, None);
}
