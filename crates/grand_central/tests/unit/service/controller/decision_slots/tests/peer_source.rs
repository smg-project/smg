use std::collections::BTreeMap;

use smg_worker::worker::WorkerStatus as ObjectStatus;

use super::*;
use crate::{service::controller::Controller, worker_host::EventIndexes};

const PEER_MODEL: &str = "peer-model";
const BLOCK: u32 = 16;

fn peer_spec(generation: u64, peer_reads: serde_json::Value, paired: bool) -> AppliedSpec {
    let binding = if paired {
        serde_json::json!({
            "match": { "model": "*" },
            "plan": "pd-pair",
            "profile": { "prefill": "p", "decode": "p" }
        })
    } else {
        serde_json::json!({
            "match": { "model": "*" },
            "plan": "single",
            "profile": "p"
        })
    };
    let doc = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": generation,
        "view": { "block_size": BLOCK },
        "index": { "*": { "peer_reads": peer_reads } },
        "profiles": {
            "p": { "filter": ["healthy", "not-tried"], "score": ["prefix-affinity"], "pick": "best" }
        },
        "bindings": [binding]
    });
    let doc: PolicySpec = serde_json::from_value(doc).expect("valid policy json");
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    AppliedSpec::validate_in(&doc, &catalog, &[]).expect("controller validates peer_reads")
}

fn peer_facts(name: &str, role: Role, extra: &[(&str, &str)]) -> WorkerFacts {
    let url = format!("grpc://{name}:9000");
    let mut labels = BTreeMap::from([
        (
            "peer_prefix_endpoints".to_owned(),
            format!(r#"["{name}:7100"]"#),
        ),
        ("peer_prefix_identity".to_owned(), "aa".to_owned()),
    ]);
    for (k, v) in extra {
        labels.insert((*k).to_owned(), (*v).to_owned());
    }
    WorkerFacts {
        key: url.clone(),
        engine: url,
        incarnation: 1,
        role,
        wire_modes: WireModes::GRPC,
        models: vec![PEER_MODEL.to_owned()],
        dp_size: 1,
        labels,
        signals: Signals {
            events: true,
            ..Signals::default()
        },
        ..WorkerFacts::default()
    }
}

fn setup_bed(spec: AppliedSpec) -> (Bed, Arc<KvTables>) {
    let journaled = journaled_at(&LeasePlace::Process, 0, 1);
    let (store, log, _) = journaled;
    let workers = WorkerObjects::new(Arc::clone(&store));
    store.lend_cache_indexes(workers.cache_indexes());
    let (objects, tables) = (workers.holder(), workers.kv_tables());
    store.apply(spec).expect("apply spec");
    let mut elector =
        Elector::alone("controller-0@10.0.0.7:30100", PATIENT).expect("elector settings");
    let taken = Instant::now();
    assert_eq!(
        elector.tick(taken).expect("tick"),
        TickOutcome::Acquired { term: 1 }
    );
    store.set_term(1);
    let script = Arc::new(Script {
        taken,
        steps: Mutex::new(VecDeque::new()),
        shown: Mutex::new(Duration::ZERO),
        readers: Mutex::default(),
    });
    let clock: Clock = {
        let script = Arc::clone(&script);
        Arc::new(move || script.taken)
    };
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let (loads, published) = watch::channel(Arc::new(LoadSnapshot::default()));
    let reads = Reads {
        store: Arc::clone(&store),
        objects: Arc::clone(&objects),
        loads: published,
        lead: Leadership::new(
            "controller-0".to_owned(),
            "10.0.0.7:30100".to_owned(),
            &elector,
            stood,
            log,
        ),
        clock,
        counts: Arc::default(),
    };
    let deciders = DecisionSlots::start(1, 8, &reads).expect("start slots");
    let (sender, answers) = mpsc::channel(8);
    let bed = Bed {
        counts: Arc::clone(&reads.counts),
        reads,
        elector,
        standing,
        store,
        script,
        deciders,
        workers: Vec::new(),
        loads,
        sender,
        answers,
    };
    let indexes = EventIndexes::new(
        Arc::clone(&tables),
        &objects,
        objects.sent_trees().expect("trees"),
    );
    bed.store.lend_cache_indexes(Arc::new(indexes));
    (bed, tables)
}

fn peer_ask(
    id: u8,
    phase: proto::Phase,
    blocks: &[u64],
    excluded: &[WorkerId],
    decode_of: Option<u64>,
) -> proto::DecideRequest {
    proto::DecideRequest {
        request_id: vec![id],
        facts: Some(proto::RequestFacts {
            model: PEER_MODEL.to_owned(),
            block_hashes: blocks.to_vec(),
            hash_kind: proto::HashKind::Token.into(),
            block_size: BLOCK,
            prompt_tokens: (blocks.len() as u32) * BLOCK,
            phase: phase.into(),
            budget_micros: u32::try_from(BUDGET.as_micros()).expect("budget fits"),
            seed: u64::from(id),
            ..proto::RequestFacts::default()
        }),
        constraints: Some(proto::Constraints {
            excluded: excluded.iter().map(|w| w.0).collect(),
            ..proto::Constraints::default()
        }),
        decode_of,
        ..proto::DecideRequest::default()
    }
}

fn peer_of(answer: &proto::DecideAnswer) -> Option<(String, u32)> {
    match answer.answer.as_ref()? {
        Answer::Decision(d) => d
            .peer_source
            .as_deref()
            .map(|p| (p.endpoint.clone(), p.tokens)),
        _ => None,
    }
}

fn lease_of(answer: &proto::DecideAnswer) -> u64 {
    match answer.answer.as_ref().expect("answer") {
        Answer::Decision(d) => d.leases[0].id,
        other => panic!("expected decision: {other:?}"),
    }
}

#[tokio::test]
async fn controller_returns_peer_source_for_deeper_peer_and_tracks_status_and_reloads() {
    let (mut bed, tables) = setup_bed(peer_spec(1, serde_json::json!({ "min_tokens": 64 }), false));
    let reader = written_ready(
        &bed.store,
        &bed.reads.objects,
        peer_facts("reader", Role::Single, &[("rack", "r1")]),
    );
    let holder = written_ready(
        &bed.store,
        &bed.reads.objects,
        peer_facts("holder", Role::Single, &[("rack", "r1")]),
    );
    let chain: Vec<u64> = (1..=8).collect();
    assert_eq!(
        stored_chain(&tables, holder, 1, &chain),
        BatchOutcome::Applied
    );

    let hit = bed
        .ask(peer_ask(1, proto::Phase::Single, &chain, &[holder], None))
        .await;
    assert_eq!(peer_of(&hit), Some(("holder:7100".to_owned(), 8 * BLOCK)));

    let short = bed
        .ask(peer_ask(
            2,
            proto::Phase::Single,
            &chain[..3],
            &[holder],
            None,
        ))
        .await;
    assert_eq!(peer_of(&short), None, "below min_tokens omits peer_source");

    let on_holder = bed
        .ask(peer_ask(3, proto::Phase::Single, &chain, &[reader], None))
        .await;
    assert_eq!(peer_of(&on_holder), None, "holder does not name itself");

    // NotReady peer is excluded; recovering to Ready and moving to Draining stay readable.
    let holder_oid = bed
        .reads
        .objects
        .registry()
        .get_id_by_url("grpc://holder:9000")
        .expect("holder object");
    let holder_obj = bed.reads.objects.object_of(holder).expect("holder");
    holder_obj.set_status(ObjectStatus::NotReady);
    bed.reads.objects.tell_status(
        &bed.store,
        &holder_oid,
        holder_obj.revision(),
        (ObjectStatus::Ready, ObjectStatus::NotReady),
        &|| true,
    );
    assert_eq!(holder_obj.status(), ObjectStatus::NotReady);
    let while_down = bed
        .ask(peer_ask(4, proto::Phase::Single, &chain, &[holder], None))
        .await;
    assert_eq!(peer_of(&while_down), None, "NotReady peer is omitted");

    holder_obj.set_status(ObjectStatus::Ready);
    bed.reads.objects.tell_status(
        &bed.store,
        &holder_oid,
        holder_obj.revision(),
        (ObjectStatus::NotReady, ObjectStatus::Ready),
        &|| true,
    );
    assert_eq!(holder_obj.status(), ObjectStatus::Ready);
    let recovered = bed
        .ask(peer_ask(5, proto::Phase::Single, &chain, &[holder], None))
        .await;
    assert_eq!(
        peer_of(&recovered),
        Some(("holder:7100".to_owned(), 8 * BLOCK))
    );

    let holder_row = bed.reads.objects.read_row(holder).expect("holder row");
    assert!(bed
        .reads
        .objects
        .drain_row(&bed.store, holder, holder_row.revision));
    assert_eq!(holder_obj.status(), ObjectStatus::Draining);
    let while_draining = bed
        .ask(peer_ask(6, proto::Phase::Single, &chain, &[holder], None))
        .await;
    assert_eq!(
        peer_of(&while_draining),
        Some(("holder:7100".to_owned(), 8 * BLOCK))
    );

    // Live spec reload disabling peer_reads clears PeerGroups and omits peer_source.
    bed.store
        .apply(peer_spec(2, serde_json::json!({ "enabled": false }), false))
        .expect("apply disabled");
    bed.reads.objects.sync_peers(None);
    let disabled = bed
        .ask(peer_ask(7, proto::Phase::Single, &chain, &[holder], None))
        .await;
    assert_eq!(peer_of(&disabled), None);

    // Live spec reload requiring a domain_label isolates mismatched workers.
    bed.store
        .apply(peer_spec(
            3,
            serde_json::json!({ "min_tokens": 64, "domain_label": "zone" }),
            false,
        ))
        .expect("apply domain");
    bed.reads.objects.sync_peers(None);
    let wrong_domain = bed
        .ask(peer_ask(8, proto::Phase::Single, &chain, &[holder], None))
        .await;
    assert_eq!(peer_of(&wrong_domain), None);
}

#[tokio::test]
async fn controller_pd_pair_returns_decode_peer_on_prefill_and_omits_on_decode_of() {
    let (mut bed, tables) = setup_bed(peer_spec(1, serde_json::json!({ "min_tokens": 64 }), true));
    let _prefill = written_ready(
        &bed.store,
        &bed.reads.objects,
        peer_facts("prefill", Role::Prefill, &[]),
    );
    let decode = written_ready(
        &bed.store,
        &bed.reads.objects,
        peer_facts("decode", Role::Decode, &[]),
    );
    let chain: Vec<u64> = (11..=18).collect();
    assert_eq!(
        stored_chain(&tables, decode, 1, &chain),
        BatchOutcome::Applied
    );

    let mut req = peer_ask(1, proto::Phase::Prefill, &chain, &[], None);
    req.decode_later = true;
    let first = bed.ask(req).await;
    assert_eq!(
        peer_of(&first),
        Some(("decode:7100".to_owned(), 8 * BLOCK)),
        "pair prefill names decode peer"
    );

    let lease = lease_of(&first);
    let sent = Dispatch {
        side: Side::Prefill,
        ..Dispatch::default()
    };
    assert!(bed
        .store
        .dispatched(GATEWAY, LeaseId(lease), sent, bed.script.taken));

    let second = bed
        .ask(peer_ask(2, proto::Phase::Decode, &chain, &[], Some(lease)))
        .await;
    assert_eq!(peer_of(&second), None, "decode_of omits peer_source");
}
