use openai_protocol::{model_card::ModelCard, worker::WorkerStatus};
use smg_grand_central::{document::PolicySpec, engine::InProcess};
use smg_grpc_client::tokenspeed_proto as ts;
use smg_worker::test_support::no_health_check;

use super::{
    pair_callers::{index_handed_to, stores_blocks, BLOCK},
    *,
};
use crate::{
    config::{PolicyConfig, RouterConfig},
    kv_events::event_monitor::KvEventMonitor,
    routers::grpc::{
        backend_client::BasicWorkerBuilder,
        context::ExecutionPlanKind,
        proto_wrapper::{ProtoGenerateRequest, ProtoRequest},
    },
};

const MODEL: &str = "test-model";
/// What the default spec asks a peer to hold past the worker's own share.
const LEAST: usize = 2048;

fn worker(name: &str, role: WorkerType, wire: ConnectionMode) -> Arc<dyn Worker> {
    let worker = BasicWorkerBuilder::new(format!("grpc://{name}:9000"))
        .model(ModelCard::new(MODEL))
        .worker_type(role)
        .runtime_type(RuntimeType::TokenSpeed)
        .connection_mode(wire)
        .health_config(no_health_check())
        .label("peer_prefix_endpoints", format!(r#"["{name}:7100"]"#))
        .label("peer_prefix_identity", "0a")
        .build();
    Arc::new(worker)
}

/// A stage under a spec that writes nothing of peer reads, over `workers`, of which `holder` holds
/// `LEAST` tokens of a prompt of token 7.
fn stage(
    workers: &[Arc<dyn Worker>],
    holder: &Arc<dyn Worker>,
) -> (WorkerSelectionStage, KvEventMonitor) {
    let registry = Arc::new(WorkerRegistry::new());
    for worker in workers {
        registry.register(Arc::clone(worker)).expect("registered");
    }
    let config = RouterConfig {
        grand_central: true,
        ..RouterConfig::default()
    };
    let document = PolicySpec::preset("passthrough").expect("a stock preset");
    let spec = config.hosted_policy(&document, &config.stage_table(None));
    let engine = InProcess::new(spec.expect("the gateway takes the document"));
    let policies = Arc::new(PolicyRegistry::for_engine(
        PolicyConfig::RoundRobin,
        config.routing_key_override,
    ));
    let index = index_handed_to(&engine, &policies, MODEL);
    stores_blocks(&index, holder.url(), (LEAST / BLOCK) as i64);
    policies.set_engine(Box::leak(Box::new(engine)));
    let events = KvEventMonitor::new();
    events.set_index(MODEL, Arc::clone(&index));
    events.follow_peers(&policies);
    for worker in workers {
        index.intern_worker(worker.url()).expect("a free number");
        events.regroup_peer(&registry, worker);
    }
    let stage = WorkerSelectionStage::new(registry, policies, WorkerSelectionMode::Regular, None);
    (stage, events)
}

fn request(token: u32, tokens: usize) -> ProtoGenerateRequest {
    let input = ts::TokenizedInput {
        input_ids: vec![token; tokens],
        ..Default::default()
    };
    ProtoGenerateRequest::TokenSpeed(Box::new(ts::GenerateRequest {
        tokenized: Some(input),
        ..Default::default()
    }))
}

fn named(plan: &mut ExecutionPlan) -> Vec<Option<(String, u64)>> {
    let hint = |request: &mut ProtoGenerateRequest| match request {
        ProtoGenerateRequest::TokenSpeed(request) => {
            let hint = request.peer_prefix_hint.as_ref()?;
            Some((hint.holder.clone(), hint.expected_tokens))
        }
        _ => panic!("a TokenSpeed request"),
    };
    plan.generate_requests_mut().map(hint).collect()
}

#[test]
fn each_prompt_of_a_batch_names_a_peer_of_its_own_while_there_is_time() {
    let [reader, holder] =
        ["reader", "holder"].map(|name| worker(name, WorkerType::Regular, ConnectionMode::Grpc));
    let (stage, _) = stage(&[Arc::clone(&reader), Arc::clone(&holder)], &holder);
    let to = |worker: &Arc<dyn Worker>| WorkerSelection::Single {
        worker: Arc::clone(worker).into(),
    };
    let peer = || Some(("holder:7100".to_owned(), LEAST as u64));
    for (within, last) in [(Duration::MAX, peer()), (Duration::ZERO, None)] {
        let prompts = [(7, LEAST + 5), (9, LEAST), (7, LEAST - 1), (7, LEAST)];
        let mut plan = ExecutionPlan::Batch {
            kind: ExecutionPlanKind::Single,
            requests: prompts.map(|(token, tokens)| request(token, tokens)).into(),
            shared_request_id: "batch".to_owned(),
        };
        stage.name_peers(&mut plan, &to(&reader), MODEL, None, within);
        assert_eq!(named(&mut plan), [peer(), None, None, last], "{within:?}");
    }

    let mut plan = ExecutionPlan::Single(ProtoRequest::Generate(request(7, LEAST)));
    stage.name_peers(&mut plan, &to(&holder), MODEL, None, Duration::MAX);
    assert_eq!(named(&mut plan), [None], "the holder reads from no peer");
}

#[test]
fn a_worker_that_was_replaced_no_longer_moves_its_successors_groups() {
    let grpc = |name| worker(name, WorkerType::Regular, ConnectionMode::Grpc);
    let [reader, before, after] = ["reader", "holder", "holder"].map(grpc);
    let (stage, events) = stage(&[Arc::clone(&reader), Arc::clone(&before)], &before);
    let workers = &stage.worker_registry;
    let id = workers.get_id_by_url(before.url()).expect("registered");
    assert!(workers.replace(&id, Arc::clone(&after)));
    let to = WorkerSelection::Single {
        worker: reader.into(),
    };
    let peers = || {
        let mut plan = ExecutionPlan::Single(ProtoRequest::Generate(request(7, LEAST)));
        stage.name_peers(&mut plan, &to, MODEL, None, Duration::MAX);
        named(&mut plan)
    };
    let holder = Some(("holder:7100".to_owned(), LEAST as u64));
    for (told, down, peer) in [(&before, &before, holder), (&after, &after, None)] {
        down.set_status(WorkerStatus::NotReady);
        events.regroup_peer(workers, told);
        after.set_status(WorkerStatus::Ready);
        assert_eq!(peers(), [peer]);
    }
}

#[test]
fn a_pairs_prefill_reads_from_a_decode_worker_and_a_zmq_worker_from_none() {
    let decode = worker("decode", WorkerType::Decode, ConnectionMode::Grpc);
    for (wire, peer) in [
        (
            ConnectionMode::Grpc,
            Some(("decode:7100".to_owned(), LEAST as u64)),
        ),
        (ConnectionMode::Zmq, None),
    ] {
        let prefill = worker("prefill", WorkerType::Prefill, wire);
        let (stage, _) = stage(&[Arc::clone(&prefill), Arc::clone(&decode)], &decode);
        let pair = WorkerSelection::Disaggregated {
            encode_assignments: None,
            prefill,
            decode: Arc::clone(&decode).into(),
            runtime_type: RuntimeType::TokenSpeed,
        };
        let mut plan = ExecutionPlan::PrefillDecode(request(7, LEAST));
        stage.name_peers(&mut plan, &pair, MODEL, None, Duration::MAX);
        assert_eq!(named(&mut plan), [peer], "over {wire:?}");
    }
}

#[test]
fn a_controller_peer_source_attaches_hint_on_single_pd_and_batch_and_ignores_self_or_absent() {
    use metrics_exporter_prometheus::PrometheusBuilder;
    use smg_grand_central::{engine::PeerSource, tracking::Placed};

    let reader = worker("reader", WorkerType::Regular, ConnectionMode::Grpc);
    let prefill = worker("prefill", WorkerType::Prefill, ConnectionMode::Grpc);
    let decode = worker("decode", WorkerType::Decode, ConnectionMode::Grpc);
    let registry = Arc::new(WorkerRegistry::new());
    for w in [&reader, &prefill, &decode] {
        registry.register(Arc::clone(w)).expect("registered");
    }
    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    let stage = WorkerSelectionStage::new(registry, policies, WorkerSelectionMode::Regular, None);
    let recorder = PrometheusBuilder::new().build_recorder();

    // 1. Single selection with controller PeerSource attaches to prompt 0 only in a batch.
    let single = WorkerSelection::Single {
        worker: Placed::from(Arc::clone(&reader))
            .with_peer_source(Some(PeerSource::new("holder:7100".into(), 2048))),
    };
    let mut batch = ExecutionPlan::Batch {
        kind: ExecutionPlanKind::Single,
        requests: vec![request(7, LEAST), request(7, LEAST)],
        shared_request_id: "ctrl-batch".to_owned(),
    };
    metrics::with_local_recorder(&recorder, || {
        stage.name_peers(&mut batch, &single, MODEL, None, Duration::MAX);
    });
    assert_eq!(
        named(&mut batch),
        [Some(("holder:7100".to_owned(), 2048)), None]
    );

    // 2. PD pair carries controller PeerSource on decode and attaches to the prefill request.
    let pair = WorkerSelection::Disaggregated {
        encode_assignments: None,
        prefill: Arc::clone(&prefill),
        decode: Placed::from(Arc::clone(&decode))
            .with_peer_source(Some(PeerSource::new("decode:7100".into(), 4096))),
        runtime_type: RuntimeType::TokenSpeed,
    };
    let mut pd_plan = ExecutionPlan::PrefillDecode(request(7, LEAST));
    metrics::with_local_recorder(&recorder, || {
        stage.name_peers(&mut pd_plan, &pair, MODEL, None, Duration::MAX);
    });
    assert_eq!(
        named(&mut pd_plan),
        [Some(("decode:7100".to_owned(), 4096))]
    );

    // 3. Self-endpoint guard and absent peer_source (older controller) attach nothing.
    for source in [Some(PeerSource::new("reader:7100".into(), 2048)), None] {
        let sel = WorkerSelection::Single {
            worker: Placed::from(Arc::clone(&reader)).with_peer_source(source),
        };
        let mut plan = ExecutionPlan::Single(ProtoRequest::Generate(request(7, LEAST)));
        metrics::with_local_recorder(&recorder, || {
            stage.name_peers(&mut plan, &sel, MODEL, None, Duration::MAX);
        });
        assert_eq!(named(&mut plan), [None]);
    }

    let rendered = recorder.handle().render();
    assert!(
        rendered
            .lines()
            .any(|l| l == "smg_peer_prefix_sources_total 2"),
        "{rendered}"
    );
}
