use std::collections::BTreeMap;

use super::*;
use crate::{
    engine::view::{Role, WireModes, WorkerId},
    service::{controller::wire::Decided, protocol::MAX_FLUSH_WORKERS},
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
        err.message().starts_with("worker_urls:")
            && err.message().contains(&MAX_FLUSH_WORKERS.to_string()),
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
            err.message().starts_with("worker_urls:")
                && err.message().contains(&WorkerFacts::URL_BYTES.to_string()),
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
        assert!(
            err.message().starts_with("model:")
                && err.message().contains(&WorkerFacts::NAME_BYTES.to_string()),
            "{}",
            err.message()
        );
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

    let (flushed_url, kept_url, kept_id) = if first == id_a {
        (A, B, id_b)
    } else {
        (B, A, id_a)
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

    let mut expected_m1 = vec![id_a, id_c];
    expected_m1.sort_unstable();
    assert_eq!(held_prefixes(&leader, "m1"), expected_m1);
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
}

#[tokio::test]
async fn flush_worker_cache_requires_exact_registration_key_and_dedups_once() {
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
    let tree = trees.token_tree("m");
    tree.insert_tokens(&[1, 2, 3, 4], A);
    assert_eq!(decide_on(&leader, "m", &[11, 12, 13, 14], 1).await, id_a);
    assert_eq!(held_prefixes(&leader, "m"), vec![id_a]);

    let bare = A.strip_prefix("http://").expect("scheme");
    let reply = leader
        .flush_worker_cache(flush_req(&[bare], ""))
        .await
        .expect("bare url call")
        .into_inner();
    assert_eq!(
        reply.workers_flushed, 0,
        "bare address must not match scheme-qualified registration key"
    );
    assert_eq!(tree.tenant_token_size(&A.into()), 4);
    assert_eq!(held_prefixes(&leader, "m"), vec![id_a]);

    let reply = leader
        .flush_worker_cache(flush_req(&[bare, A], ""))
        .await
        .expect("bare and canonical url call")
        .into_inner();
    assert_eq!(
        reply.workers_flushed, 1,
        "bare plus canonical URL must count registered worker once"
    );
    assert_eq!(tree.tenant_token_size(&A.into()), 0);
    assert!(held_prefixes(&leader, "m").is_empty());
}

#[tokio::test]
async fn flush_worker_cache_model_filter_matches_cardless_worker_label() {
    let (mut elector, _standing, leader) = service_alone(&[Scope::Control]);
    elector.lead_at(Instant::now());
    leader.shared.store.set_term(1);
    let trees = lend_trees(&leader);
    leader
        .shared
        .store
        .apply(bed::keyed_cache_aware(1))
        .expect("applied");

    let register_cardless = |url: &str, label_model: &str| {
        let facts = WorkerFacts {
            key: url.to_owned(),
            engine: url.to_owned(),
            incarnation: 1,
            role: Role::Single,
            wire_modes: WireModes::HTTP,
            models: Vec::new(),
            labels: BTreeMap::from([("model_id".to_owned(), label_model.to_owned())]),
            dp_size: 1,
            max_running: Some(4),
            ..WorkerFacts::default()
        };
        bed::written_ready(&leader.shared.store, &leader.shared.objects, facts)
    };
    let id_a = register_cardless(A, "m1");
    let id_b = register_cardless(B, "m2");

    let t1 = trees.token_tree("m1");
    t1.insert_tokens(&[1, 2, 3, 4], A);
    let t2 = trees.token_tree("m2");
    t2.insert_tokens(&[5, 6, 7, 8], B);

    assert_eq!(
        decide_on(&leader, "m1", &[101, 102, 103, 104], 1).await,
        id_a
    );
    assert_eq!(
        decide_on(&leader, "m2", &[201, 202, 203, 204], 2).await,
        id_b
    );
    assert_eq!(held_prefixes(&leader, "m1"), vec![id_a]);
    assert_eq!(held_prefixes(&leader, "m2"), vec![id_b]);

    let reply = leader
        .flush_worker_cache(flush_req(&[A, B], "m1"))
        .await
        .expect("named cardless flush")
        .into_inner();
    assert_eq!(
        reply.workers_flushed, 1,
        "cardless worker with model_id=m1 must match m1 filter"
    );
    assert_eq!(t1.tenant_token_size(&A.into()), 0);
    assert!(held_prefixes(&leader, "m1").is_empty());
    assert_eq!(t2.tenant_token_size(&B.into()), 4);
    assert_eq!(held_prefixes(&leader, "m2"), vec![id_b]);

    t1.insert_tokens(&[9, 10], A);
    assert_eq!(
        decide_on(&leader, "m1", &[111, 112, 113, 114], 3).await,
        id_a
    );
    let reply = leader
        .flush_worker_cache(flush_req(&[], "m1"))
        .await
        .expect("all-workers cardless flush")
        .into_inner();
    assert_eq!(reply.workers_flushed, 1);
    assert_eq!(t1.total_token_size(), 0);
    assert!(held_prefixes(&leader, "m1").is_empty());
    assert_eq!(t2.tenant_token_size(&B.into()), 4);
    assert_eq!(held_prefixes(&leader, "m2"), vec![id_b]);
}

#[tokio::test]
async fn cardless_worker_relabeling_retires_obsolete_scoped_flush_epochs() {
    use crate::store::{MembershipChange, Registrant};

    let (mut elector, _standing, leader) = service_alone(&[Scope::Gateway, Scope::Control]);
    elector.lead_at(Instant::now());
    leader.shared.store.set_term(1);
    let _trees = lend_trees(&leader);
    leader
        .shared
        .store
        .apply(bed::keyed_cache_aware(1))
        .expect("applied");

    let cardless = |label_model: &str| WorkerFacts {
        key: A.to_owned(),
        engine: A.to_owned(),
        incarnation: 1,
        role: Role::Single,
        wire_modes: WireModes::HTTP,
        models: Vec::new(),
        labels: BTreeMap::from([("model_id".to_owned(), label_model.to_owned())]),
        dp_size: 1,
        max_running: Some(4),
        ..WorkerFacts::default()
    };
    let id_a = bed::written_ready(&leader.shared.store, &leader.shared.objects, cardless("m0"));
    let flushed_models = || {
        leader
            .shared
            .store
            .deciding(|world| world.front().affinity().flushed_models_len())
    };

    for (step, label) in ["m0", "m1", "m2", "m3"].into_iter().enumerate() {
        if step > 0 {
            let change = leader
                .shared
                .objects
                .upsert(&leader.shared.store, cardless(label), Registrant::Control)
                .expect("upsert");
            assert_eq!(change, MembershipChange::Relabelled { id: id_a });
            assert_eq!(
                flushed_models(),
                0,
                "relabeling cardless worker to {label} must retire prior scoped flush epochs"
            );
        }
        let reply = leader
            .flush_worker_cache(flush_req(&[A], label))
            .await
            .expect("model-scoped flush")
            .into_inner();
        assert_eq!(reply.workers_flushed, 1, "model {label}");
        assert_eq!(
            flushed_models(),
            1,
            "scoped flush history must stay bounded across cardless relabeling ({label})"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn returning_leader_clears_retained_trees_and_affinity_on_new_term() {
    let lease = MemoryLease::new();
    let settings = ElectionSettings {
        duration: Duration::from_millis(600),
        renew_period: Duration::from_millis(20),
        renew_deadline: Duration::from_millis(400),
    };
    let elector = Elector::new(Box::new(lease.clone()), IDENTITY, settings)
        .expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let (store, log, feed) = journaled_at(&LeasePlace::Process, 0, 2);
    let shared = Arc::new(
        Shared::new(
            ID.to_owned(),
            ADDRESS.to_owned(),
            &elector,
            bed::unserved(stood),
            bed::followed((Arc::clone(&store), log, feed)),
            (Arc::new(StageRegistry::builtin()), &LeasePlace::Process),
            2,
        )
        .expect("the deciders start"),
    );
    let leader = Service::new(vec![Scope::Gateway, Scope::Control], Arc::clone(&shared));
    let trees = lend_trees(&leader);
    store.apply(bed::keyed_cache_aware(1)).expect("applied");
    let id_a = register_ready(&leader, A, &["m"]);

    let mut running = shared.elect(elector, standing).expect("election thread");
    let wait = Duration::from_secs(10);
    let begun = Instant::now();
    while shared.leading(Instant::now()) != Some(1) {
        assert!(begun.elapsed() < wait, "replica did not acquire term 1");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    let before_tree = trees.token_tree("m");
    before_tree.insert_tokens(&[1, 2, 3, 4], A);
    assert_eq!(decide_on(&leader, "m", &[11, 12, 13, 14], 1).await, id_a);
    assert_eq!(before_tree.tenant_token_size(&A.into()), 4);
    assert_eq!(held_prefixes(&leader, "m"), vec![id_a]);

    lease.lose();
    let retake = Instant::now();
    while !shared.leading(Instant::now()).is_some_and(|t| t >= 2) {
        assert!(retake.elapsed() < wait, "replica did not acquire term >= 2");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    let after_tree = trees.token_tree("m");
    assert!(
        !Arc::ptr_eq(&before_tree, &after_tree),
        "returning leader must swap SentTrees generation in O(1) instead of walking old trees on the election thread"
    );
    assert_eq!(
        before_tree.total_token_size(),
        4,
        "election thread must not synchronously walk/evict the old generation's tree"
    );
    assert_eq!(
        after_tree.total_token_size(),
        0,
        "returning leader must serve a fresh empty SentTrees generation on the new term"
    );
    assert!(
        held_prefixes(&leader, "m").is_empty(),
        "returning leader must clear Affinity predictor records before serving a new term"
    );

    assert_eq!(decide_on(&leader, "m", &[21, 22, 23, 24], 2).await, id_a);
    let old_weak = Arc::downgrade(&before_tree);
    drop(before_tree);
    let (stop, stopped) = watch::channel(false);
    let mut sweep = JoinSet::new();
    sweep.spawn(shared.presence_task(stopped));
    let reclaimed = Instant::now();
    while old_weak.strong_count() > 0 {
        assert!(
            reclaimed.elapsed() < wait,
            "old SentTrees generation must be reclaimed off-thread"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    stop.send_replace(true);
    tokio::time::timeout(Duration::from_secs(20), sweep.join_next())
        .await
        .expect("sweep task ends")
        .expect("one sweep task")
        .expect("sweep task ok");
    running.stop();
    tokio::time::timeout(Duration::from_secs(20), running.ended())
        .await
        .expect("election thread ends");
}

#[cfg(feature = "follower")]
#[tokio::test]
async fn flush_worker_cache_over_client_and_link() {
    use crate::{
        document::spec::{AppliedSpec, PolicySpec},
        service::client::{Client, Error as ClientError, Link},
    };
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

#[tokio::test]
async fn table_rejects_detached_tree_cached_between_lead_taken_and_tree_reset() {
    use crate::document::spec::{AppliedSpec, PolicySpec};

    let (mut elector, _standing, leader) = service_alone(&[Scope::Gateway, Scope::Control]);
    elector.lead_at(Instant::now());
    leader.shared.store.set_term(1);
    let trees = lend_trees(&leader);

    let mut doc = PolicySpec::preset("cache_aware").expect("preset");
    doc.generation = 1;
    let spec = AppliedSpec::validate(&doc).expect("valid");
    leader.shared.store.apply(spec).expect("applied");

    let _id_a = register_ready(&leader, A, &["m"]);
    let before_tree = trees.token_tree("m");

    // Simulate a decision running in the gap after lead_taken retires records and before reset().
    leader
        .shared
        .store
        .with_snapshot(|world| world.front().lead_taken(1 << 16));
    let _ = decide_on(&leader, "m", &[11, 12, 13, 14], 1).await;
    assert!(
        before_tree.total_token_size() > 0,
        "gap decision cached a fresh record beside the pre-reset tree"
    );

    trees.reset();
    let after_tree = trees.token_tree("m");
    assert!(!Arc::ptr_eq(&before_tree, &after_tree));
    assert_eq!(after_tree.total_token_size(), 0);
    let old_weak = Arc::downgrade(&before_tree);
    drop(before_tree);

    let _ = decide_on(&leader, "m", &[21, 22, 23, 24], 2).await;
    assert!(
        after_tree.total_token_size() > 0,
        "post-reset decision must reject detached tree generation and write to the current tree"
    );
    assert_eq!(
        old_weak.strong_count(),
        1,
        "replacing the stale table on the deciding thread must leave the detached tree pinned for the sweep worker"
    );
    let pass = leader
        .shared
        .store
        .deciding(|world| trees.due(world.spec(), Instant::now()))
        .expect("retired tree schedules a sweep pass");
    thread::spawn(move || pass.run())
        .join()
        .expect("sweep pass finishes");
    assert_eq!(old_weak.strong_count(), 0);

    let reply = leader
        .flush_worker_cache(flush_req(&[A], "m"))
        .await
        .expect("flush")
        .into_inner();
    assert_eq!(reply.workers_flushed, 1);
    assert_eq!(
        after_tree.total_token_size(),
        0,
        "subsequent flush must reach and clear the current generation tree"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn returning_leader_reclaims_cached_tree_contents_before_next_tree_decision() {
    use crate::document::spec::{AppliedSpec, PolicySpec};

    let lease = MemoryLease::new();
    let settings = ElectionSettings {
        duration: Duration::from_millis(600),
        renew_period: Duration::from_millis(20),
        renew_deadline: Duration::from_millis(400),
    };
    let elector = Elector::new(Box::new(lease.clone()), IDENTITY, settings)
        .expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let (store, log, feed) = journaled_at(&LeasePlace::Process, 0, 2);
    let shared = Arc::new(
        Shared::new(
            ID.to_owned(),
            ADDRESS.to_owned(),
            &elector,
            bed::unserved(stood),
            bed::followed((Arc::clone(&store), log, feed)),
            (Arc::new(StageRegistry::builtin()), &LeasePlace::Process),
            2,
        )
        .expect("the deciders start"),
    );
    let leader = Service::new(vec![Scope::Gateway, Scope::Control], Arc::clone(&shared));
    let trees = lend_trees(&leader);

    let mut doc = PolicySpec::preset("cache_aware").expect("preset");
    doc.generation = 1;
    let spec = AppliedSpec::validate(&doc).expect("valid");
    store.apply(spec).expect("applied");
    let id_a = register_ready(&leader, A, &["m"]);

    let mut running = shared.elect(elector, standing).expect("election thread");
    let wait = Duration::from_secs(10);
    let begun = Instant::now();
    while shared.leading(Instant::now()) != Some(1) {
        assert!(begun.elapsed() < wait, "replica did not acquire term 1");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    assert_eq!(decide_on(&leader, "m", &[11, 12, 13, 14], 1).await, id_a);
    let before_tree = trees.token_tree("m");
    assert!(
        before_tree.total_token_size() > 0,
        "tree-backed decision populated SentTrees"
    );
    assert!(
        Arc::strong_count(&before_tree) >= 4,
        "cached Table::sent retains strong refs beside SentTrees and local handle"
    );

    lease.lose();
    let retake = Instant::now();
    while !shared.leading(Instant::now()).is_some_and(|t| t >= 2) {
        assert!(retake.elapsed() < wait, "replica did not acquire term >= 2");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    let after_tree = trees.token_tree("m");
    assert!(!Arc::ptr_eq(&before_tree, &after_tree));
    assert_eq!(after_tree.total_token_size(), 0);
    assert!(
        before_tree.total_token_size() > 0,
        "election thread must not walk old tree inline"
    );

    let (stop, stopped) = watch::channel(false);
    let mut sweep = JoinSet::new();
    sweep.spawn(shared.presence_task(stopped));
    let reclaimed = Instant::now();
    while before_tree.total_token_size() > 0 {
        assert!(
            reclaimed.elapsed() < Duration::from_secs(5),
            "detached tree contents were not reclaimed off-thread before another tree-backed decision"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    let old_weak = Arc::downgrade(&before_tree);
    drop(before_tree);
    assert_eq!(decide_on(&leader, "m", &[21, 22, 23, 24], 2).await, id_a);
    assert!(after_tree.total_token_size() > 0);
    let dropped = Instant::now();
    while old_weak.strong_count() > 0 {
        assert!(
            dropped.elapsed() < Duration::from_secs(5),
            "detached tree Arc was not released after sweep finished"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    stop.send_replace(true);
    tokio::time::timeout(Duration::from_secs(20), sweep.join_next())
        .await
        .expect("sweep task ends")
        .expect("one sweep task")
        .expect("sweep task ok");
    running.stop();
    tokio::time::timeout(Duration::from_secs(20), running.ended())
        .await
        .expect("election thread ends");
}

#[tokio::test]
async fn removing_explicit_unknown_model_id_on_cardless_worker_keeps_affinity() {
    use crate::store::{MembershipChange, Registrant};

    let (mut elector, _standing, leader) = service_alone(&[Scope::Gateway, Scope::Control]);
    elector.lead_at(Instant::now());
    leader.shared.store.set_term(1);
    let _trees = lend_trees(&leader);
    leader
        .shared
        .store
        .apply(bed::keyed_cache_aware(1))
        .expect("applied");

    let cardless = |label: Option<&str>| {
        let mut labels = BTreeMap::new();
        if let Some(m) = label {
            labels.insert("model_id".to_owned(), m.to_owned());
        }
        WorkerFacts {
            key: A.to_owned(),
            engine: A.to_owned(),
            incarnation: 1,
            role: Role::Single,
            wire_modes: WireModes::HTTP,
            models: Vec::new(),
            labels,
            dp_size: 1,
            max_running: Some(4),
            ..WorkerFacts::default()
        }
    };
    let id_a = bed::written_ready(
        &leader.shared.store,
        &leader.shared.objects,
        cardless(Some("unknown")),
    );
    assert_eq!(
        decide_on(&leader, "unknown", &[101, 102, 103, 104], 1).await,
        id_a
    );
    assert_eq!(held_prefixes(&leader, "unknown"), vec![id_a]);

    let change = leader
        .shared
        .objects
        .upsert(&leader.shared.store, cardless(None), Registrant::Control)
        .expect("upsert");
    assert_eq!(change, MembershipChange::Relabelled { id: id_a });
    assert_eq!(
        held_prefixes(&leader, "unknown"),
        vec![id_a],
        "removing explicit model_id=unknown must not trigger Affinity::forget"
    );
}

#[tokio::test]
async fn flush_worker_cache_purges_copies_sent_trees_and_prefix_records() {
    use smg_worker::load::state::LoadSnapshot;

    use crate::{
        document::spec::{AppliedSpec, CopySpec, IndexKind, PolicySpec},
        service::controller::{
            decision_slots::{DecisionCall, Part},
            frame_decision::{self, FrameBuffers},
        },
    };

    let (mut elector, _standing, leader) = service_alone(&[Scope::Control]);
    elector.lead_at(Instant::now());
    leader.shared.store.set_term(1);
    let trees = lend_trees(&leader);
    let objects = &leader.shared.objects;
    let tables = objects.kv_tables().expect("tables");
    let copy_indexes = EventIndexes::for_copies(tables, objects, &trees);
    leader
        .shared
        .store
        .lend_copy_cache_indexes(Arc::new(copy_indexes));

    let catalog = StageRegistry::builtin()
        .holding_labels()
        .sending_copies()
        .stating_places_by_frames();
    let mut doc = PolicySpec::preset("cache_aware").expect("cache_aware preset");
    doc.generation = 1;
    doc.view.labels = vec!["lane=live".into(), "lane=trial".into()];
    doc.view.boundaries = vec![16, 32, 48, 64];
    doc.index.entry("*".into()).or_default();
    for index in doc.index.values_mut() {
        index.kind = IndexKind::Hash;
    }
    doc.bindings[0].labels = vec!["lane=live".into()];
    doc.bindings[0].shadow = Some(CopySpec {
        labels: vec!["lane=trial".into()],
        percent: Some(100),
        live_workers: None,
    });
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid shadow spec");
    leader.shared.store.apply(spec).expect("applied");

    let mut trial_facts = WorkerFacts {
        key: A.to_owned(),
        engine: A.to_owned(),
        incarnation: 1,
        role: Role::Single,
        wire_modes: WireModes::HTTP,
        models: vec!["m".to_owned()],
        dp_size: 1,
        max_running: Some(4),
        ..WorkerFacts::default()
    };
    trial_facts
        .labels
        .insert("lane".to_owned(), "trial".to_owned());
    let id_a = bed::written_ready(&leader.shared.store, &leader.shared.objects, trial_facts);

    let copy_tree = trees.for_copies().token_tree("m");
    copy_tree.insert_tokens(&[1, 2, 3, 4], A);

    // Populate the copies engine's Affinity prefix record by deciding on copies_world().
    let mut frame = bed::hashed(1, 101);
    let facts = frame.facts.as_mut().expect("facts");
    facts.model = "m".to_owned();
    facts.block_hashes = vec![11, 12, 13, 14];
    facts.prompt_tokens = 64;
    let checked = Checked::new(frame).expect("checked");
    let taken = DecisionCall {
        request: checked.as_ref(),
        gateway: gateway_id("gateway-a"),
        now: Instant::now(),
        left: Duration::from_secs(5),
        place: None,
        term: 1,
    };
    let mut buffers = FrameBuffers::default();
    let own = Part::default();
    let loads = Arc::new(LoadSnapshot::default());
    let _ = leader.shared.store.deciding(|world| {
        let copies = world.copies_world().expect("copies world stands");
        frame_decision::decide(
            &leader.shared.store,
            copies,
            &leader.shared.objects,
            &taken,
            &mut buffers,
            &loads,
            &own,
        )
    });

    let copies_held = || -> Vec<WorkerId> {
        let held = leader.shared.store.deciding(|world| {
            world
                .copies_world()
                .expect("copies world")
                .front()
                .affinity()
                .held()
        });
        let mut ids = held
            .into_iter()
            .find(|(m, _)| m.as_ref() == "m")
            .map(|(_, workers)| workers)
            .unwrap_or_default();
        ids.sort_unstable();
        ids
    };
    assert_eq!(copies_held(), vec![id_a]);

    let reply = leader
        .flush_worker_cache(flush_req(&[A], "m"))
        .await
        .expect("flush")
        .into_inner();
    assert_eq!(reply.workers_flushed, 1);
    assert_eq!(copy_tree.tenant_token_size(&A.into()), 0);
    assert!(
        copies_held().is_empty(),
        "FlushWorkerCache must clear copies engine Affinity prefix records too"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn returning_leader_clears_copies_trees_and_affinity_on_new_term() {
    use smg_worker::load::state::LoadSnapshot;

    use crate::{
        document::spec::{AppliedSpec, CopySpec, IndexKind, PolicySpec},
        service::controller::{
            decision_slots::{DecisionCall, Part},
            frame_decision::{self, FrameBuffers},
        },
    };

    let lease = MemoryLease::new();
    let settings = ElectionSettings {
        duration: Duration::from_millis(600),
        renew_period: Duration::from_millis(20),
        renew_deadline: Duration::from_millis(400),
    };
    let elector = Elector::new(Box::new(lease.clone()), IDENTITY, settings)
        .expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let (store, log, feed) = journaled_at(&LeasePlace::Process, 0, 2);
    let shared = Arc::new(
        Shared::new(
            ID.to_owned(),
            ADDRESS.to_owned(),
            &elector,
            bed::unserved(stood),
            bed::followed((Arc::clone(&store), log, feed)),
            (Arc::new(StageRegistry::builtin()), &LeasePlace::Process),
            2,
        )
        .expect("the deciders start"),
    );
    let leader = Service::new(vec![Scope::Gateway, Scope::Control], Arc::clone(&shared));
    let trees = lend_trees(&leader);
    let objects = &leader.shared.objects;
    let tables = objects.kv_tables().expect("tables");
    let copy_indexes = EventIndexes::for_copies(tables, objects, &trees);
    store.lend_copy_cache_indexes(Arc::new(copy_indexes));

    let catalog = StageRegistry::builtin()
        .holding_labels()
        .sending_copies()
        .stating_places_by_frames();
    let mut doc = PolicySpec::preset("cache_aware").expect("cache_aware preset");
    doc.generation = 1;
    doc.view.labels = vec!["lane=live".into(), "lane=trial".into()];
    doc.view.boundaries = vec![16, 32, 48, 64];
    doc.index.entry("*".into()).or_default();
    for index in doc.index.values_mut() {
        index.kind = IndexKind::Hash;
    }
    doc.bindings[0].labels = vec!["lane=live".into()];
    doc.bindings[0].shadow = Some(CopySpec {
        labels: vec!["lane=trial".into()],
        percent: Some(100),
        live_workers: None,
    });
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid shadow spec");
    store.apply(spec).expect("applied");

    let mut trial_facts = WorkerFacts {
        key: A.to_owned(),
        engine: A.to_owned(),
        incarnation: 1,
        role: Role::Single,
        wire_modes: WireModes::HTTP,
        models: vec!["m".to_owned()],
        dp_size: 1,
        max_running: Some(4),
        ..WorkerFacts::default()
    };
    trial_facts
        .labels
        .insert("lane".to_owned(), "trial".to_owned());
    let id_a = bed::written_ready(&leader.shared.store, &leader.shared.objects, trial_facts);

    let mut running = shared.elect(elector, standing).expect("election thread");
    let wait = Duration::from_secs(10);
    let begun = Instant::now();
    while shared.leading(Instant::now()) != Some(1) {
        assert!(begun.elapsed() < wait, "replica did not acquire term 1");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    let before_copy_tree = trees.for_copies().token_tree("m");
    before_copy_tree.insert_tokens(&[1, 2, 3, 4], A);

    let mut frame = bed::hashed(1, 101);
    let facts = frame.facts.as_mut().expect("facts");
    facts.model = "m".to_owned();
    facts.block_hashes = vec![11, 12, 13, 14];
    facts.prompt_tokens = 64;
    let checked = Checked::new(frame).expect("checked");
    let taken = DecisionCall {
        request: checked.as_ref(),
        gateway: gateway_id("gateway-a"),
        now: Instant::now(),
        left: Duration::from_secs(5),
        place: None,
        term: 1,
    };
    let mut buffers = FrameBuffers::default();
    let own = Part::default();
    let loads = Arc::new(LoadSnapshot::default());
    let _ = store.deciding(|world| {
        let copies = world.copies_world().expect("copies world stands");
        frame_decision::decide(
            &store,
            copies,
            &leader.shared.objects,
            &taken,
            &mut buffers,
            &loads,
            &own,
        )
    });

    let copies_held = || -> Vec<WorkerId> {
        let held = store.deciding(|world| {
            world
                .copies_world()
                .expect("copies world")
                .front()
                .affinity()
                .held()
        });
        let mut ids = held
            .into_iter()
            .find(|(m, _)| m.as_ref() == "m")
            .map(|(_, workers)| workers)
            .unwrap_or_default();
        ids.sort_unstable();
        ids
    };
    assert_eq!(copies_held(), vec![id_a]);

    lease.lose();
    let retake = Instant::now();
    while !shared.leading(Instant::now()).is_some_and(|t| t >= 2) {
        assert!(retake.elapsed() < wait, "replica did not acquire term >= 2");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    let after_copy_tree = trees.for_copies().token_tree("m");
    assert!(!Arc::ptr_eq(&before_copy_tree, &after_copy_tree));
    assert_eq!(after_copy_tree.total_token_size(), 0);
    assert!(
        copies_held().is_empty(),
        "returning leader must clear copies engine Affinity predictor records on new term"
    );

    running.stop();
    tokio::time::timeout(Duration::from_secs(20), running.ended())
        .await
        .expect("election thread ends");
}

#[tokio::test]
async fn flush_worker_cache_purges_copies_tree_decisions_without_touching_live_tree() {
    use smg_worker::load::state::LoadSnapshot;

    use crate::{
        document::spec::{AppliedSpec, CopySpec, IndexKind, PolicySpec},
        service::controller::{
            decision_slots::{DecisionCall, Part},
            frame_decision::{self, FrameBuffers},
        },
    };

    let (mut elector, _standing, leader) = service_alone(&[Scope::Control]);
    elector.lead_at(Instant::now());
    leader.shared.store.set_term(1);
    let trees = lend_trees(&leader);
    let objects = &leader.shared.objects;
    let tables = objects.kv_tables().expect("tables");
    let copy_indexes = EventIndexes::for_copies(tables, objects, &trees);
    leader
        .shared
        .store
        .lend_copy_cache_indexes(Arc::new(copy_indexes));

    let catalog = StageRegistry::builtin()
        .holding_labels()
        .sending_copies()
        .stating_places_by_frames();
    let mut doc = PolicySpec::preset("cache_aware").expect("cache_aware preset");
    doc.generation = 1;
    doc.view.labels = vec!["lane=live".into(), "lane=trial".into()];
    doc.index.entry("*".into()).or_default();
    for index in doc.index.values_mut() {
        index.kind = IndexKind::Tree;
    }
    doc.bindings[0].labels = vec!["lane=live".into()];
    doc.bindings[0].shadow = Some(CopySpec {
        labels: vec!["lane=trial".into()],
        percent: Some(100),
        live_workers: None,
    });
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid shadow tree spec");
    leader.shared.store.apply(spec).expect("applied");

    let mut trial_facts = WorkerFacts {
        key: A.to_owned(),
        engine: A.to_owned(),
        incarnation: 1,
        role: Role::Single,
        wire_modes: WireModes::HTTP,
        models: vec!["m".to_owned()],
        dp_size: 1,
        max_running: Some(4),
        ..WorkerFacts::default()
    };
    trial_facts
        .labels
        .insert("lane".to_owned(), "trial".to_owned());
    let _id_a = bed::written_ready(&leader.shared.store, &leader.shared.objects, trial_facts);

    let mut frame = bed::hashed(1, 101);
    let facts = frame.facts.as_mut().expect("facts");
    facts.model = "m".to_owned();
    facts.block_hashes = vec![11, 12, 13, 14];
    facts.prompt_tokens = 64;
    let checked = Checked::new(frame).expect("checked");
    let taken = DecisionCall {
        request: checked.as_ref(),
        gateway: gateway_id("gateway-a"),
        now: Instant::now(),
        left: Duration::from_secs(5),
        place: None,
        term: 1,
    };
    let mut buffers = FrameBuffers::default();
    let own = Part::default();
    let loads = Arc::new(LoadSnapshot::default());
    let _ = leader.shared.store.deciding(|world| {
        let copies = world.copies_world().expect("copies world stands");
        frame_decision::decide(
            &leader.shared.store,
            copies,
            &leader.shared.objects,
            &taken,
            &mut buffers,
            &loads,
            &own,
        )
    });

    let copy_tree = trees.for_copies().token_tree("m");
    let live_tree = trees.token_tree("m");
    assert!(
        copy_tree.tenant_token_size(&A.into()) > 0,
        "Tree-mode copy decision must populate the copies sent-prefix tree"
    );
    assert_eq!(
        live_tree.total_token_size(),
        0,
        "Tree-mode copy decision must not write into the live sent-prefix tree"
    );

    let reply = leader
        .flush_worker_cache(flush_req(&[A], "m"))
        .await
        .expect("flush")
        .into_inner();
    assert_eq!(reply.workers_flushed, 1);
    assert_eq!(copy_tree.tenant_token_size(&A.into()), 0);
}

#[tokio::test]
async fn election_taken_without_prior_loss_clears_copies_affinity() {
    use smg_worker::load::state::LoadSnapshot;

    use crate::{
        document::spec::{AppliedSpec, CopySpec, IndexKind, PolicySpec},
        service::controller::{
            decision_slots::{DecisionCall, Part},
            frame_decision::{self, FrameBuffers},
            replication::election,
        },
    };

    let (_elector, _standing, leader) = service_alone(&[Scope::Control]);
    leader.shared.store.set_term(1);
    let trees = lend_trees(&leader);
    let objects = &leader.shared.objects;
    let tables = objects.kv_tables().expect("tables");
    let copy_indexes = EventIndexes::for_copies(tables, objects, &trees);
    leader
        .shared
        .store
        .lend_copy_cache_indexes(Arc::new(copy_indexes));

    let catalog = StageRegistry::builtin()
        .holding_labels()
        .sending_copies()
        .stating_places_by_frames();
    let mut doc = PolicySpec::preset("cache_aware").expect("cache_aware preset");
    doc.generation = 1;
    doc.view.labels = vec!["lane=live".into(), "lane=trial".into()];
    doc.view.boundaries = vec![16, 32, 48, 64];
    doc.index.entry("*".into()).or_default();
    for index in doc.index.values_mut() {
        index.kind = IndexKind::Hash;
    }
    doc.bindings[0].labels = vec!["lane=live".into()];
    doc.bindings[0].shadow = Some(CopySpec {
        labels: vec!["lane=trial".into()],
        percent: Some(100),
        live_workers: None,
    });
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid shadow spec");
    leader.shared.store.apply(spec).expect("applied");

    let mut trial_facts = WorkerFacts {
        key: A.to_owned(),
        engine: A.to_owned(),
        incarnation: 1,
        role: Role::Single,
        wire_modes: WireModes::HTTP,
        models: vec!["m".to_owned()],
        dp_size: 1,
        max_running: Some(4),
        ..WorkerFacts::default()
    };
    trial_facts
        .labels
        .insert("lane".to_owned(), "trial".to_owned());
    let id_a = bed::written_ready(&leader.shared.store, &leader.shared.objects, trial_facts);

    let mut frame = bed::hashed(1, 101);
    let facts = frame.facts.as_mut().expect("facts");
    facts.model = "m".to_owned();
    facts.block_hashes = vec![11, 12, 13, 14];
    facts.prompt_tokens = 64;
    let checked = Checked::new(frame).expect("checked");
    let taken = DecisionCall {
        request: checked.as_ref(),
        gateway: gateway_id("gateway-a"),
        now: Instant::now(),
        left: Duration::from_secs(5),
        place: None,
        term: 1,
    };
    let mut buffers = FrameBuffers::default();
    let own = Part::default();
    let loads = Arc::new(LoadSnapshot::default());
    let _ = leader.shared.store.deciding(|world| {
        let copies = world.copies_world().expect("copies world stands");
        frame_decision::decide(
            &leader.shared.store,
            copies,
            &leader.shared.objects,
            &taken,
            &mut buffers,
            &loads,
            &own,
        )
    });

    let copies_held = || -> Vec<WorkerId> {
        let held = leader.shared.store.deciding(|world| {
            world
                .copies_world()
                .expect("copies world")
                .front()
                .affinity()
                .held()
        });
        let mut ids = held
            .into_iter()
            .find(|(m, _)| m.as_ref() == "m")
            .map(|(_, workers)| workers)
            .unwrap_or_default();
        ids.sort_unstable();
        ids
    };
    assert_eq!(copies_held(), vec![id_a]);

    // Call election::taken directly with no preceding lead_left/loss.
    assert!(election::taken(&leader.shared.store, 2, true));
    assert!(
        copies_held().is_empty(),
        "election::taken must clear copies engine Affinity predictor records without a prior loss"
    );
}

#[tokio::test]
async fn gateways_sweep_after_fence_close_clears_copies_affinity() {
    use smg_worker::load::state::LoadSnapshot;

    use crate::{
        document::spec::{AppliedSpec, CopySpec, IndexKind, PolicySpec},
        service::controller::{
            decision_slots::{DecisionCall, Part},
            frame_decision::{self, FrameBuffers},
        },
    };

    let (mut elector, _standing, leader) = service_alone(&[Scope::Control]);
    let start = Instant::now();
    elector.lead_at(start);
    leader.shared.store.set_term(1);
    let _ = leader.shared.gateways.sweep(start);
    let trees = lend_trees(&leader);
    let objects = &leader.shared.objects;
    let tables = objects.kv_tables().expect("tables");
    let copy_indexes = EventIndexes::for_copies(tables, objects, &trees);
    leader
        .shared
        .store
        .lend_copy_cache_indexes(Arc::new(copy_indexes));

    let catalog = StageRegistry::builtin()
        .holding_labels()
        .sending_copies()
        .stating_places_by_frames();
    let mut doc = PolicySpec::preset("cache_aware").expect("cache_aware preset");
    doc.generation = 1;
    doc.view.labels = vec!["lane=live".into(), "lane=trial".into()];
    doc.view.boundaries = vec![16, 32, 48, 64];
    doc.index.entry("*".into()).or_default();
    for index in doc.index.values_mut() {
        index.kind = IndexKind::Hash;
    }
    doc.bindings[0].labels = vec!["lane=live".into()];
    doc.bindings[0].shadow = Some(CopySpec {
        labels: vec!["lane=trial".into()],
        percent: Some(100),
        live_workers: None,
    });
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid shadow spec");
    leader.shared.store.apply(spec).expect("applied");

    let mut trial_facts = WorkerFacts {
        key: A.to_owned(),
        engine: A.to_owned(),
        incarnation: 1,
        role: Role::Single,
        wire_modes: WireModes::HTTP,
        models: vec!["m".to_owned()],
        dp_size: 1,
        max_running: Some(4),
        ..WorkerFacts::default()
    };
    trial_facts
        .labels
        .insert("lane".to_owned(), "trial".to_owned());
    let id_a = bed::written_ready(&leader.shared.store, &leader.shared.objects, trial_facts);

    let mut frame = bed::hashed(1, 101);
    let facts = frame.facts.as_mut().expect("facts");
    facts.model = "m".to_owned();
    facts.block_hashes = vec![11, 12, 13, 14];
    facts.prompt_tokens = 64;
    let checked = Checked::new(frame).expect("checked");
    let taken = DecisionCall {
        request: checked.as_ref(),
        gateway: gateway_id("gateway-a"),
        now: Instant::now(),
        left: Duration::from_secs(5),
        place: None,
        term: 1,
    };
    let mut buffers = FrameBuffers::default();
    let own = Part::default();
    let loads = Arc::new(LoadSnapshot::default());
    let _ = leader.shared.store.deciding(|world| {
        let copies = world.copies_world().expect("copies world stands");
        frame_decision::decide(
            &leader.shared.store,
            copies,
            &leader.shared.objects,
            &taken,
            &mut buffers,
            &loads,
            &own,
        )
    });

    let copies_held = || -> Vec<WorkerId> {
        let held = leader.shared.store.deciding(|world| {
            world
                .copies_world()
                .expect("copies world")
                .front()
                .affinity()
                .held()
        });
        let mut ids = held
            .into_iter()
            .find(|(m, _)| m.as_ref() == "m")
            .map(|(_, workers)| workers)
            .unwrap_or_default();
        ids.sort_unstable();
        ids
    };
    assert_eq!(copies_held(), vec![id_a]);

    // Closing the fence without running election::lead_left must still clear copy affinity on sweep.
    elector.release().expect("release");
    let _ = leader.shared.gateways.sweep(Instant::now());
    assert!(
        copies_held().is_empty(),
        "Gateways::sweep after fence close must clear copies engine Affinity predictor records"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn election_loss_without_retake_clears_copies_affinity() {
    use smg_worker::load::state::LoadSnapshot;

    use crate::{
        document::spec::{AppliedSpec, CopySpec, IndexKind, PolicySpec},
        service::{
            controller::{
                decision_slots::{DecisionCall, Part},
                frame_decision::{self, FrameBuffers},
            },
            elector::TickOutcome,
        },
    };

    let lease = MemoryLease::new();
    let settings = ElectionSettings {
        duration: Duration::from_secs(60),
        renew_period: Duration::from_millis(20),
        renew_deadline: Duration::from_millis(400),
    };
    let elector = Elector::new(Box::new(lease.clone()), IDENTITY, settings)
        .expect("the settings are in order");
    let mut rival =
        Elector::new(Box::new(lease.clone()), "other@host:9999", settings).expect("rival elector");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let mut observed = stood.clone();
    let (store, log, feed) = journaled_at(&LeasePlace::Process, 0, 2);
    let shared = Arc::new(
        Shared::new(
            ID.to_owned(),
            ADDRESS.to_owned(),
            &elector,
            bed::unserved(stood),
            bed::followed((Arc::clone(&store), log, feed)),
            (Arc::new(StageRegistry::builtin()), &LeasePlace::Process),
            2,
        )
        .expect("the deciders start"),
    );
    let leader = Service::new(vec![Scope::Gateway, Scope::Control], Arc::clone(&shared));
    let trees = lend_trees(&leader);
    let objects = &leader.shared.objects;
    let tables = objects.kv_tables().expect("tables");
    let copy_indexes = EventIndexes::for_copies(tables, objects, &trees);
    store.lend_copy_cache_indexes(Arc::new(copy_indexes));

    let catalog = StageRegistry::builtin()
        .holding_labels()
        .sending_copies()
        .stating_places_by_frames();
    let mut doc = PolicySpec::preset("cache_aware").expect("cache_aware preset");
    doc.generation = 1;
    doc.view.labels = vec!["lane=live".into(), "lane=trial".into()];
    doc.view.boundaries = vec![16, 32, 48, 64];
    doc.index.entry("*".into()).or_default();
    for index in doc.index.values_mut() {
        index.kind = IndexKind::Hash;
    }
    doc.bindings[0].labels = vec!["lane=live".into()];
    doc.bindings[0].shadow = Some(CopySpec {
        labels: vec!["lane=trial".into()],
        percent: Some(100),
        live_workers: None,
    });
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid shadow spec");
    store.apply(spec).expect("applied");

    let mut trial_facts = WorkerFacts {
        key: A.to_owned(),
        engine: A.to_owned(),
        incarnation: 1,
        role: Role::Single,
        wire_modes: WireModes::HTTP,
        models: vec!["m".to_owned()],
        dp_size: 1,
        max_running: Some(4),
        ..WorkerFacts::default()
    };
    trial_facts
        .labels
        .insert("lane".to_owned(), "trial".to_owned());
    let id_a = bed::written_ready(&leader.shared.store, &leader.shared.objects, trial_facts);

    let mut running = shared.elect(elector, standing).expect("election thread");
    let wait = Duration::from_secs(10);
    let begun = Instant::now();
    while shared.leading(Instant::now()) != Some(1) {
        assert!(begun.elapsed() < wait, "replica did not acquire term 1");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    let mut frame = bed::hashed(1, 101);
    let facts = frame.facts.as_mut().expect("facts");
    facts.model = "m".to_owned();
    facts.block_hashes = vec![11, 12, 13, 14];
    facts.prompt_tokens = 64;
    let checked = Checked::new(frame).expect("checked");
    let taken = DecisionCall {
        request: checked.as_ref(),
        gateway: gateway_id("gateway-a"),
        now: Instant::now(),
        left: Duration::from_secs(5),
        place: None,
        term: 1,
    };
    let mut buffers = FrameBuffers::default();
    let own = Part::default();
    let loads = Arc::new(LoadSnapshot::default());
    let _ = store.deciding(|world| {
        let copies = world.copies_world().expect("copies world stands");
        frame_decision::decide(
            &store,
            copies,
            &leader.shared.objects,
            &taken,
            &mut buffers,
            &loads,
            &own,
        )
    });

    let copies_held = || -> Vec<WorkerId> {
        let held = store.deciding(|world| {
            world
                .copies_world()
                .expect("copies world")
                .front()
                .affinity()
                .held()
        });
        let mut ids = held
            .into_iter()
            .find(|(m, _)| m.as_ref() == "m")
            .map(|(_, workers)| workers)
            .unwrap_or_default();
        ids.sort_unstable();
        ids
    };
    assert_eq!(copies_held(), vec![id_a]);

    // A rival claims the lease for 60s so this replica loses term 1 via election::lead_left
    // without retaking leadership. Wait on `standing`, which `run_loop` publishes after
    // `lead_left`, not on the fence, which `Elector::lose` closes inside the tick.
    lease.lose();
    assert!(matches!(
        rival.tick(Instant::now() + Duration::from_secs(120)),
        Ok(TickOutcome::Acquired { .. })
    ));
    tokio::time::timeout(
        wait,
        observed.wait_for(|obs| obs.holder == "other@host:9999"),
    )
    .await
    .expect("election thread published rival holder after lead_left cleanup")
    .expect("observation channel open");
    assert!(shared.leading(Instant::now()).is_none());
    assert_eq!(store.term(), 1, "replica must not have retaken leadership");
    assert!(
        copies_held().is_empty(),
        "election::lead_left on leadership loss without retake must clear copies engine Affinity"
    );

    running.stop();
    tokio::time::timeout(Duration::from_secs(20), running.ended())
        .await
        .expect("election thread ends");
}
