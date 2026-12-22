use super::*;
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::view::{Role, WireModes, WorkerId},
    service::{
        client::{Client, Error as ClientError, Link},
        controller::wire::Decided,
        protocol::MAX_FLUSH_WORKERS,
    },
    store::WorkerFacts,
    worker_host::EventIndexes,
};

const A: &str = "http://a:8000";
const B: &str = "http://b:8000";
const C: &str = "http://c:8000";

fn flush_req(urls: &[&str], model: &str) -> Request<proto::FlushWorkerCacheRequest> {
    from(
        "gateway-a",
        proto::FlushWorkerCacheRequest {
            worker_urls: urls.iter().map(|&u| u.to_owned()).collect(),
            model: model.to_owned(),
        },
    )
}

fn lend_trees(service: &Service) -> Arc<crate::worker_host::SentTrees> {
    let objects = &service.shared.objects;
    let tables = objects.kv_tables().expect("the holder keeps tables");
    let trees = objects.sent_trees().expect("the holder keeps trees");
    let indexes = EventIndexes::new(tables, objects, Arc::clone(&trees));
    service.shared.store.lend_cache_indexes(Arc::new(indexes));
    trees
}

fn register_ready(service: &Service, url: &str, models: &[&str]) -> WorkerId {
    let facts = WorkerFacts {
        key: url.to_owned(),
        engine: url.to_owned(),
        incarnation: 1,
        role: Role::Single,
        wire_modes: WireModes::HTTP,
        models: models.iter().map(|&m| m.to_owned()).collect(),
        dp_size: 1,
        max_running: Some(4),
        ..WorkerFacts::default()
    };
    bed::written_ready(&service.shared.store, &service.shared.objects, facts)
}

fn held_prefixes(service: &Service, model: &str) -> Vec<WorkerId> {
    let held = service
        .shared
        .store
        .deciding(|world| world.front().affinity().held());
    let mut ids = held
        .into_iter()
        .find(|(m, _)| m.as_ref() == model)
        .map(|(_, workers)| workers)
        .unwrap_or_default();
    ids.sort_unstable();
    ids
}

async fn decide_on(service: &Service, model: &str, hashes: &[u64], id: u8) -> WorkerId {
    let mut frame = bed::hashed(id, 100 + u64::from(id));
    let facts = frame.facts.as_mut().expect("facts");
    facts.model = model.to_owned();
    facts.block_hashes = hashes.to_vec();
    facts.prompt_tokens = u32::try_from(hashes.len() * 16).expect("tokens");
    let checked = Checked::new(frame).expect("checked");
    let (answers, mut rx) = mpsc::channel(4);
    let job = Job {
        request: checked,
        gateway: gateway_id("gateway-a"),
        received: Instant::now(),
        answers,
    };
    assert!(service.shared.deciders.submit(job).is_none(), "queued");
    match rx.recv().await.expect("answered") {
        Decided::Decision { decision, .. } => {
            decision
                .pick()
                .expect("expected Pick")
                .targets
                .first()
                .expect("target")
                .id
        }
        other @ Decided::Frame(_) => panic!("expected Decision, got {other:?}"),
    }
}

#[tokio::test]
async fn flush_worker_cache_checks_scope_principal_lead_and_bounds() {
    let (_elector, _standing, replication) = service(&[Scope::Replication]);
    let denied = replication
        .flush_worker_cache(flush_req(&[A], ""))
        .await
        .expect_err("refused");
    assert_eq!(denied.code(), Code::PermissionDenied);

    for scopes in [&[Scope::Gateway][..], &[Scope::Control][..]] {
        let (_elector, standing, standby) = service(scopes);
        standing.send_replace(saw("controller-1@10.0.0.8:30100", 2));

        let unauth = standby
            .flush_worker_cache(Request::new(proto::FlushWorkerCacheRequest::default()))
            .await
            .expect_err("missing principal");
        assert_eq!(unauth.code(), Code::Unauthenticated);

        let not_lead = standby
            .flush_worker_cache(flush_req(&[A], ""))
            .await
            .expect_err("standby refuses flush");
        assert_eq!(
            (not_lead.code(), not_lead.message()),
            (Code::FailedPrecondition, "this replica does not lead")
        );
        assert_eq!(holder(&not_lead), "10.0.0.8:30100");
    }

    let (mut elector, _standing, leader) = service_alone(&[Scope::Gateway]);
    elector.lead_at(Instant::now());
    leader.shared.store.set_term(1);

    let too_many = proto::FlushWorkerCacheRequest {
        worker_urls: (0..=MAX_FLUSH_WORKERS)
            .map(|i| format!("http://w{i}:8000"))
            .collect(),
        model: String::new(),
    };
    let err = leader
        .flush_worker_cache(from("gateway-a", too_many))
        .await
        .expect_err("over bound");
    assert_eq!(err.code(), Code::InvalidArgument);
    assert!(
        err.message().starts_with("worker_urls:"),
        "{}",
        err.message()
    );

    let over_url = format!("http://{}:8000", "a".repeat(WorkerFacts::URL_BYTES));
    for bad in ["", "http://a :8000", "http://secret:pw@a:8000\n", &over_url] {
        let err = leader
            .flush_worker_cache(flush_req(&[bad], ""))
            .await
            .expect_err("malformed url");
        assert_eq!(err.code(), Code::InvalidArgument);
        assert!(
            err.message().starts_with("worker_urls:"),
            "{}",
            err.message()
        );
        assert!(!err.message().contains("secret"), "{}", err.message());
    }

    let over_model = "m".repeat(WorkerFacts::NAME_BYTES + 1);
    for bad in ["bad model", "bad\nmodel", &over_model] {
        let err = leader
            .flush_worker_cache(flush_req(&[A], bad))
            .await
            .expect_err("malformed model");
        assert_eq!(err.code(), Code::InvalidArgument);
        assert!(err.message().starts_with("model:"), "{}", err.message());
        assert!(!err.message().contains("bad"), "{}", err.message());
    }
}

#[tokio::test]
async fn flush_worker_cache_purges_sent_trees_and_prefix_records_for_flushed_workers_only() {
    let (mut elector, _standing, leader) = service_alone(&[Scope::Gateway, Scope::Control]);
    elector.lead_at(Instant::now());
    leader.shared.store.set_term(1);
    let trees = lend_trees(&leader);
    leader
        .shared
        .store
        .apply(bed::keyed_cache_aware(1))
        .expect("applied");

    let id_a = register_ready(&leader, A, &["m"]);
    let id_b = register_ready(&leader, B, &["m"]);
    assert_ne!(id_a, WorkerId::from_address(A));

    let tree = trees.token_tree("m");
    tree.insert_tokens(&[1, 2, 3, 4], A);
    tree.insert_tokens(&[5, 6, 7, 8], B);

    let first = decide_on(&leader, "m", &[11, 12, 13, 14], 1).await;
    let second = decide_on(&leader, "m", &[21, 22, 23, 24], 2).await;
    assert_ne!(first, second, "active lease steers second prompt to peer");
    let mut expected_both = vec![id_a, id_b];
    expected_both.sort_unstable();
    assert_eq!(held_prefixes(&leader, "m"), expected_both);

    let (flushed_url, flushed_id, kept_url, kept_id) = if first == id_a {
        (A, id_a, B, id_b)
    } else {
        (B, id_b, A, id_a)
    };
    let reply = leader
        .flush_worker_cache(flush_req(&[flushed_url, flushed_url], ""))
        .await
        .expect("flushed")
        .into_inner();
    assert_eq!(reply.workers_flushed, 1, "duplicate URLs count once");
    assert_eq!(tree.tenant_token_size(&flushed_url.into()), 0);
    assert_eq!(tree.tenant_token_size(&kept_url.into()), 4);
    assert_eq!(held_prefixes(&leader, "m"), vec![kept_id]);
    assert_ne!(flushed_id, kept_id);

    let unknown = leader
        .flush_worker_cache(flush_req(&["http://unknown:9999"], ""))
        .await
        .expect("unknown url is a no-op")
        .into_inner();
    assert_eq!(unknown.workers_flushed, 0);
    assert_eq!(tree.tenant_token_size(&kept_url.into()), 4);
    assert_eq!(held_prefixes(&leader, "m"), vec![kept_id]);

    let all = leader
        .flush_worker_cache(flush_req(&[], ""))
        .await
        .expect("empty list flushes all workers")
        .into_inner();
    assert_eq!(all.workers_flushed, 2);
    assert_eq!(tree.total_token_size(), 0);
    assert!(held_prefixes(&leader, "m").is_empty());
}

#[tokio::test]
async fn flush_worker_cache_model_filter_scopes_purge_to_named_model_and_workers() {
    let (mut elector, _standing, leader) = service_alone(&[Scope::Control]);
    elector.lead_at(Instant::now());
    leader.shared.store.set_term(1);
    let trees = lend_trees(&leader);
    leader
        .shared
        .store
        .apply(bed::keyed_cache_aware(1))
        .expect("applied");

    let id_a = register_ready(&leader, A, &["m1"]);
    let id_b = register_ready(&leader, B, &["m2"]);
    let id_c = register_ready(&leader, C, &["m1", "m2"]);

    let t1 = trees.token_tree("m1");
    t1.insert_tokens(&[1, 2, 3, 4], A);
    t1.insert_tokens(&[5, 6, 7, 8], C);
    let t2 = trees.token_tree("m2");
    t2.insert_tokens(&[1, 2, 3, 4], B);
    t2.insert_tokens(&[5, 6, 7, 8], C);

    let p1_first = decide_on(&leader, "m1", &[101, 102, 103, 104], 1).await;
    let p1_second = decide_on(&leader, "m1", &[111, 112, 113, 114], 2).await;
    assert_ne!(p1_first, p1_second);
    let p2_first = decide_on(&leader, "m2", &[201, 202, 203, 204], 3).await;
    let p2_second = decide_on(&leader, "m2", &[211, 212, 213, 214], 4).await;
    assert_ne!(p2_first, p2_second);

    let mut expected_m2 = vec![id_b, id_c];
    expected_m2.sort_unstable();
    assert_eq!(held_prefixes(&leader, "m2"), expected_m2);

    let reply = leader
        .flush_worker_cache(flush_req(&[A, B, C], "m1"))
        .await
        .expect("scoped flush")
        .into_inner();
    assert_eq!(reply.workers_flushed, 2, "only m1 workers A and C match");
    assert_eq!(t1.total_token_size(), 0);
    assert!(held_prefixes(&leader, "m1").is_empty());
    assert_eq!(t2.tenant_token_size(&B.into()), 4);
    assert_eq!(t2.tenant_token_size(&C.into()), 4);
    assert_eq!(held_prefixes(&leader, "m2"), expected_m2);

    t1.insert_tokens(&[9, 10], A);
    let _ = decide_on(&leader, "m1", &[121, 122, 123, 124], 5).await;
    assert!(!held_prefixes(&leader, "m1").is_empty());
    let reply = leader
        .flush_worker_cache(flush_req(&[], "m1"))
        .await
        .expect("empty urls scoped to m1")
        .into_inner();
    assert_eq!(reply.workers_flushed, 2);
    assert_eq!(t1.total_token_size(), 0);
    assert!(held_prefixes(&leader, "m1").is_empty());
    assert_eq!(t2.tenant_token_size(&B.into()), 4);
    assert_eq!(t2.tenant_token_size(&C.into()), 4);
    assert_eq!(held_prefixes(&leader, "m2"), expected_m2);
    assert_ne!(id_a, id_b);
}

#[tokio::test]
async fn flush_worker_cache_over_client_and_link() {
    let err = Link::idle()
        .flush_worker_cache(
            proto::FlushWorkerCacheRequest::default(),
            Duration::from_secs(1),
        )
        .await
        .expect_err("idle link fails");
    assert!(matches!(err, ClientError::LinkEnded), "{err:?}");

    let (mut elector, _standing, leader) = service_alone(&[Scope::Gateway]);
    elector.lead_at(Instant::now());
    leader.shared.store.set_term(1);
    let trees = lend_trees(&leader);

    let mut doc = PolicySpec::preset("cache_aware").expect("preset");
    doc.generation = 1;
    let spec = AppliedSpec::validate(&doc).expect("valid");
    leader.shared.store.apply(spec).expect("applied");

    let _id_a = register_ready(&leader, A, &["m"]);
    let _id_b = register_ready(&leader, B, &["m"]);
    let tree = trees.token_tree("m");
    tree.insert_tokens(&[1, 2, 3, 4], A);
    tree.insert_tokens(&[5, 6, 7, 8], B);

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let mut serving = JoinSet::new();
    serving.spawn(
        Server::builder()
            .add_routes(leader.routes(Layer::AsTold))
            .serve_with_incoming(TcpIncoming::from(listener)),
    );

    let uri = format!("http://{addr}");
    let endpoint = tonic::transport::Endpoint::from_shared(uri.clone()).expect("uri");
    let link = Link::connect(endpoint, "gw-link").await.expect("link");
    let reply = link
        .flush_worker_cache(
            proto::FlushWorkerCacheRequest {
                worker_urls: vec![A.to_owned()],
                model: String::new(),
            },
            Duration::from_secs(5),
        )
        .await
        .expect("link flush");
    assert_eq!(reply.workers_flushed, 1);
    assert_eq!(tree.tenant_token_size(&A.into()), 0);
    assert_eq!(tree.tenant_token_size(&B.into()), 4);

    let mut client = Client::connect(&uri, "gw-client").await.expect("client");
    let reply = client
        .flush_worker_cache(proto::FlushWorkerCacheRequest::default())
        .await
        .expect("client flush all");
    assert_eq!(reply.workers_flushed, 2);
    assert_eq!(tree.total_token_size(), 0);
}
