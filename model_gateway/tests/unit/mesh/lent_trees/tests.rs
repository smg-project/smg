use std::{cell::RefCell, collections::BTreeMap};

use openai_protocol::model_card::ModelCard;
use parking_lot::RwLock;
use smg_grand_central::stages::StageRegistry;
use smg_mesh::MeshKV;
use smg_worker::{identity::basic::Worker, test_support::no_health_check};
use uuid::Uuid;

use super::*;
use crate::{
    app_context::AppContext,
    config::{CacheIndexKind, PolicyConfig, RouterConfig},
    mesh::MeshAdapters,
    observability::logging::test_support::every_line,
    routers::{
        common::{
            placement::{select_single, PlacementInputs, Stated},
            snapshot::RoutingPool,
        },
        grpc::backend_client::BasicWorkerBuilder,
    },
};

const MODEL: &str = "m";
const HELD: &str = "http://held:8000";
const LATE: &str = "http://late:8000";
const PREFILL: &str = "http://prefill:8000";
const SAID: &str = "The mesh shares which worker was sent a prompt only for";

fn cache_aware() -> PolicyConfig {
    PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 1 << 20)
}

async fn gateway(policy: PolicyConfig, grand_central: bool) -> AppContext {
    let mut config = RouterConfig {
        policy,
        grand_central,
        ..RouterConfig::default()
    };
    config.health_check.disable_health_check = true;
    let context = AppContext::from_config(config, 30, None, None).await;
    let context = context.expect("a context");
    register(&context, HELD, WorkerType::Regular);
    register(&context, PREFILL, WorkerType::Prefill);
    context
}

fn register(context: &AppContext, url: &str, worker_type: WorkerType) {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new(MODEL))
            .worker_type(worker_type)
            .health_config(no_health_check())
            .build(),
    );
    context.worker_registry.register(worker).expect("a worker");
}

fn handle_of(context: &AppContext) -> LentTreeHandle {
    LentTreeHandle {
        policies: Arc::clone(&context.policy_registry),
        workers: Arc::clone(&context.worker_registry),
    }
}

fn adapters_of(context: &AppContext) -> Arc<MeshAdapters> {
    MeshAdapters::start(
        &MeshKV::new("a".to_owned()),
        "a".to_owned(),
        Arc::clone(&context.worker_registry),
        Arc::new(RwLock::default()),
        Arc::clone(&context.policy_registry),
    )
}

fn send(context: &AppContext, text: &str) {
    let inputs = PlacementInputs {
        text: Some(text),
        ..PlacementInputs::default()
    };
    let placed = select_single(
        &context.worker_registry,
        &context.policy_registry,
        MODEL,
        RoutingPool::HttpRegular,
        None,
        inputs,
        Stated::nothing,
    );
    placed.expect("a worker");
}

fn heard(handle: &LentTreeHandle, kind: TreeKind, text: &str, worker: &str) -> bool {
    let node_hash = kv_index::hash_node_path(text);
    handle.apply_known_remote_insert(MODEL, kind, node_hash, worker)
}

fn repaired(handle: &LentTreeHandle, text: &str, workers: &[&str]) -> usize {
    let tenants = workers.iter().map(|&worker| (TenantId::from(worker), 1));
    handle.apply_repair_page(&TreeRepairPage {
        session_id: Uuid::nil(),
        model_id: MODEL.to_owned(),
        tree_kind: TreeKind::String,
        page_index: 0,
        entries: vec![RepairEntry::String {
            path: text.to_owned(),
            tenants: tenants.collect(),
        }],
        next_cursor: None,
        is_last: true,
    })
}

/// The workers the tree names at the end of `text`, none where it holds a part of it alone.
fn holders(context: &AppContext, text: &str) -> Vec<String> {
    let trees = context.policy_registry.lent_trees().expect("lent trees");
    let found = trees.string_tree(MODEL).match_prefix_with_counts(text);
    if found.matched_char_count < text.len() {
        return Vec::new();
    }
    let mut holders: Vec<String> = found
        .matched_tenants
        .iter()
        .map(ToString::to_string)
        .collect();
    holders.sort();
    holders
}

#[tokio::test]
async fn a_worker_that_registers_behind_its_prompts_gets_them_by_the_next_delta_or_repair() {
    let context = gateway(cache_aware(), true).await;
    let handle = handle_of(&context);
    let (known, unknown) = ("a prompt this gateway holds", "one it never saw");
    assert_eq!(repaired(&handle, known, &[HELD, LATE]), 1);
    assert_eq!(holders(&context, known), [HELD]);
    assert!(heard(&handle, TreeKind::String, known, LATE));
    assert!(heard(&handle, TreeKind::String, unknown, LATE));
    assert_eq!(repaired(&handle, unknown, &[LATE]), 0);
    assert_eq!(
        holders(&context, known),
        [HELD],
        "no unknown worker beside it"
    );
    assert!(holders(&context, unknown).is_empty());

    register(&context, LATE, WorkerType::Regular);
    assert!(heard(&handle, TreeKind::String, known, LATE));
    assert_eq!(holders(&context, known), [HELD, LATE], "by the next delta");
    let asks = !heard(&handle, TreeKind::String, unknown, LATE);
    assert!(asks, "a prompt this gateway never saw asks for a repair");
    assert_eq!(repaired(&handle, unknown, &[LATE]), 1);
    assert_eq!(holders(&context, unknown), [LATE], "by the repair");
}

#[tokio::test]
async fn a_worker_that_leaves_beside_a_write_is_not_kept() {
    let context = gateway(cache_aware(), true).await;
    let handle = handle_of(&context);
    register(&context, LATE, WorkerType::Regular);
    let tree = handle.tree(MODEL, TreeKind::String).expect("a tree");
    let text = "a prompt of a worker that leaves";
    handle.write(&tree, LATE, || {
        context
            .worker_registry
            .remove_by_url(LATE)
            .expect("the removal");
        tree.insert_text(text, LATE);
    });
    assert!(holders(&context, text).is_empty());
    handle.write(&tree, HELD, || tree.insert_text(text, HELD));
    assert_eq!(holders(&context, text), [HELD]);
}

#[tokio::test]
async fn a_prompt_of_no_use_to_this_gateway_asks_for_no_repair() {
    let text = "a prompt no decision here reads";
    let context = gateway(cache_aware(), true).await;
    let handle = handle_of(&context);
    assert!(heard(&handle, TreeKind::Token, text, HELD), "a token tree");
    assert!(heard(&handle, TreeKind::String, text, PREFILL), "a pair");
    assert_eq!(repaired(&handle, text, &[PREFILL]), 0);
    assert!(handle.open_repair_stream(MODEL, TreeKind::Token).is_none());
    assert!(!heard(&handle, TreeKind::String, text, HELD), "one of use");

    let mut hashed = cache_aware();
    if let PolicyConfig::CacheAware {
        cache_index,
        cache_boundaries,
        ..
    } = &mut hashed
    {
        (*cache_index, *cache_boundaries) = (CacheIndexKind::Hash, vec![128]);
    }
    for policy in [hashed, PolicyConfig::RoundRobin] {
        let name = format!("{policy:?}");
        let context = gateway(policy, true).await;
        let handle = handle_of(&context);
        assert!(heard(&handle, TreeKind::String, text, HELD), "{name}");
        assert_eq!(repaired(&handle, text, &[HELD]), 0, "{name}");
        let stream = handle.open_repair_stream(MODEL, TreeKind::String);
        assert!(stream.is_none(), "{name}");
    }
}

/// The trees stand behind such a reload, and no decision reads them.
#[tokio::test]
async fn a_reload_to_a_spec_that_reads_no_sent_prefix_ends_the_writes() {
    let context = gateway(cache_aware(), true).await;
    let handle = handle_of(&context);
    let (before, behind) = ("a prompt ahead of the reload", "one behind it");
    assert_eq!(repaired(&handle, before, &[HELD]), 1);
    let policies = &context.policy_registry;
    let engine = policies.engine().expect("the engine");
    let next = engine.spec().generation() + 1;
    let settings = RouterConfig {
        policy: PolicyConfig::RoundRobin,
        ..RouterConfig::default()
    };
    let stages = StageRegistry::builtin();
    let spec = settings.hosted_policy_with_labels(&BTreeMap::new(), next, &stages);
    let (document, spec) = spec.expect("the settings' own spec");
    let put = policies.put_pushed(engine, &context.worker_registry, document, spec);
    assert!(put.is_ok(), "the engine's next number");

    assert!(policies.lent_trees().is_some(), "the trees stand");
    assert!(heard(&handle, TreeKind::String, behind, HELD));
    assert_eq!(repaired(&handle, behind, &[HELD]), 0);
    let stream = handle.open_repair_stream(MODEL, TreeKind::String);
    assert!(stream.is_none());
}

#[tokio::test]
async fn a_pass_that_panics_costs_one_prompt() {
    let logs = every_line();
    let context = gateway(cache_aware(), true).await;
    let trees = context.policy_registry.lent_trees().expect("lent trees");
    let shared = RefCell::new(Vec::new());
    let publish = |model: &str, delta: TreeDelta| {
        shared
            .borrow_mut()
            .push((model.to_owned(), delta.node_hash));
    };
    pass(&trees, publish);
    for text in ["first", "second", "third"] {
        send(&context, text);
    }
    outlived(|| pass(&trees, |_, _| panic!("a case's publish that panics")));
    assert!(shared.borrow().is_empty());
    assert!(logs.contain("Sharing sent prompts with the mesh panicked"));
    outlived(|| pass(&trees, publish));
    let left = ["second", "third"].map(|text| (MODEL.to_owned(), kv_index::hash_node_path(text)));
    assert_eq!(*shared.borrow(), left);
}

#[tokio::test]
async fn prompts_a_full_log_left_out_are_said_with_their_count() {
    let logs = every_line();
    let context = gateway(cache_aware(), true).await;
    let trees = context.policy_registry.lent_trees().expect("lent trees");
    pass(&trees, |_, _| ());
    let tree = trees.string_tree(MODEL);
    tree.keep_ends(2);
    for text in ["first", "second", "third", "fourth", "fifth"] {
        tree.match_and_insert_with(text, |_| Some(HELD));
    }
    let shared = RefCell::new(0);
    pass(&trees, |_, _| *shared.borrow_mut() += 1);
    assert_eq!(*shared.borrow(), 2);
    assert!(logs.contain("than are kept for the mesh") && logs.contain("left_out=3"));
}

#[tokio::test]
async fn the_start_says_once_what_the_mesh_does_not_share() {
    let logs = every_line();
    let said = |count: usize, of: &str| {
        logs.assert(|lines: &[&str]| {
            let read = lines.iter().filter(|line| line.contains(SAID)).count();
            (read == count)
                .then_some(())
                .ok_or_else(|| format!("{of}: {read} lines, not {count}"))
        });
    };
    let _classic = adapters_of(&gateway(cache_aware(), false).await);
    said(0, "the classic policies");
    let _unread = adapters_of(&gateway(PolicyConfig::RoundRobin, true).await);
    said(0, "a spec that reads no sent prefix");
    let context = gateway(cache_aware(), true).await;
    let _adapters = adapters_of(&context);
    said(1, "the start");
    pass(
        &context.policy_registry.lent_trees().expect("lent trees"),
        |_, _| (),
    );
    said(1, "a later pass");
}

#[tokio::test]
async fn the_thread_ends_with_the_adapters() {
    let context = gateway(cache_aware(), true).await;
    let cell = context.policy_registry.lent_cell();
    let before = Arc::strong_count(&cell);
    let adapters = adapters_of(&context);
    assert_eq!(Arc::strong_count(&cell), before + 1, "the thread's");
    let ended = Arc::downgrade(&adapters);
    drop(adapters);
    assert!(ended.upgrade().is_none());
    assert_eq!(Arc::strong_count(&cell), before);
}
