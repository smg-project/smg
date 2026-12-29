use std::{
    cell::RefCell,
    time::{Duration, Instant},
};

use kv_index::TenantId;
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
const OTHER: &str = "http://other:8000";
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

fn worker(url: &str, worker_type: WorkerType, cards: Vec<ModelCard>) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .models(cards)
            .worker_type(worker_type)
            .health_config(no_health_check())
            .build(),
    )
}

fn register(context: &AppContext, url: &str, worker_type: WorkerType) {
    let worker = worker(url, worker_type, vec![ModelCard::new(MODEL)]);
    context.worker_registry.register(worker).expect("a worker");
}

fn register_with(context: &AppContext, url: &str, cards: Vec<ModelCard>) {
    let worker = worker(url, WorkerType::Regular, cards);
    context.worker_registry.register(worker).expect("a worker");
}

fn handle_of(context: &AppContext) -> Arc<dyn TreeHandle> {
    handle(&context.policy_registry, &context.worker_registry).expect("the engine's handle")
}

/// Puts the spec of `policy` in force, with a policy of its own for each model of `labels`.
fn put(context: &AppContext, policy: PolicyConfig, labels: &[(&str, &str)]) {
    let policies = &context.policy_registry;
    let engine = policies.engine().expect("the engine");
    let settings = RouterConfig {
        policy,
        ..RouterConfig::default()
    };
    let labels = labels
        .iter()
        .map(|&(model, policy)| (model.to_owned(), policy.to_owned()));
    let next = engine.spec().generation() + 1;
    let stages = StageRegistry::builtin();
    let spec = settings.hosted_policy_with_labels(&labels.collect(), next, &stages);
    let (document, spec) = spec.expect("the settings' own spec");
    let put = policies.put_pushed(engine, &context.worker_registry, document, spec);
    assert!(put.is_ok(), "the engine's next number");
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

fn send(context: &AppContext, text: &str) -> String {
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
    placed.expect("a worker").into_worker().url().to_owned()
}

fn heard_for(handle: &dyn TreeHandle, model: &str, text: &str, worker: &str) -> bool {
    let node_hash = kv_index::hash_node_path(text);
    handle.apply_known_remote_insert(model, TreeKind::String, node_hash, worker)
}

fn heard(handle: &dyn TreeHandle, text: &str, worker: &str) -> bool {
    heard_for(handle, MODEL, text, worker)
}

fn page_of(entries: impl Iterator<Item = AgedRepairEntry>) -> TreeRepairPage {
    let (entries, idle_secs) = entries.unzip();
    TreeRepairPage {
        session_id: Uuid::nil(),
        model_id: MODEL.to_owned(),
        tree_kind: TreeKind::String,
        page_index: 0,
        entries,
        next_cursor: None,
        is_last: true,
        idle_secs,
    }
}

/// A peer's page of `text` alone, which the peer knows of `workers`.
fn repaired(handle: &dyn TreeHandle, text: &str, workers: &[&str]) -> usize {
    let tenants = workers.iter().map(|&worker| (TenantId::from(worker), 1));
    let entry = RepairEntry::String {
        path: text.to_owned(),
        tenants: tenants.collect(),
    };
    let aged = (entry, vec![1; workers.len()]);
    handle.apply_repair_page(&page_of(std::iter::once(aged)))
}

/// A peer sent `text` to `worker`, and a repair brought its text.
fn learns(handle: &dyn TreeHandle, text: &str, worker: &str) {
    assert!(!heard(handle, text, worker), "it asks for the text");
    assert_eq!(repaired(handle, text, &[worker]), 1);
}

/// All that `peer` answers a repair with.
fn whole(peer: &dyn TreeHandle) -> TreeRepairPage {
    let stream = peer.open_repair_stream(MODEL, TreeKind::String);
    page_of(stream.expect("a tree"))
}

async fn until(what: &str, mut holds: impl FnMut() -> bool) {
    let end = Instant::now() + Duration::from_secs(10);
    while !holds() {
        assert!(Instant::now() < end, "{what}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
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
async fn a_repair_names_the_worker_of_the_delta_and_no_other() {
    let context = gateway(cache_aware(), true).await;
    let handle = handle_of(&context);
    register(&context, LATE, WorkerType::Regular);
    let (sent, old) = ("a prompt a peer just sent", "one that it sent long ago");
    assert!(!heard(&*handle, sent, LATE), "it asks for the text");
    assert!(holders(&context, sent).is_empty(), "no text, no name");
    assert_eq!(repaired(&*handle, old, &[HELD]), 0, "no delta told of it");
    assert_eq!(repaired(&*handle, sent, &[HELD, LATE]), 1);
    assert_eq!(holders(&context, sent), [LATE], "HELD is older knowledge");
    assert!(holders(&context, old).is_empty());

    assert!(heard(&*handle, sent, HELD), "the text is known now");
    assert_eq!(holders(&context, sent), [HELD, LATE]);
    assert_eq!(repaired(&*handle, sent, &[HELD, LATE]), 0, "none waits");
}

#[tokio::test]
async fn a_flush_is_not_undone_by_a_peers_repair() {
    let (a, b) = (
        gateway(cache_aware(), true).await,
        gateway(cache_aware(), true).await,
    );
    let (ha, hb) = (handle_of(&a), handle_of(&b));
    let (known, waits) = (
        "a prompt both gateways know",
        "one whose text is on its way",
    );
    for handle in [&ha, &hb] {
        learns(&**handle, known, HELD);
    }
    learns(&*hb, waits, HELD);
    assert!(!heard(&*ha, waits, HELD), "it asks for the text");
    let flushed = [HELD.to_owned()];
    a.policy_registry.clear_cache_for_workers(&flushed);
    ha.apply_repair_page(&whole(&*hb));
    for text in [known, waits] {
        assert!(holders(&a, text).is_empty(), "{text}: its blocks are gone");
    }

    assert!(!heard(&*ha, known, HELD), "the peer sent it once more");
    ha.apply_repair_page(&whole(&*hb));
    assert_eq!(holders(&a, known), [HELD]);
}

/// The worker restarts at its address, and one gateway sees it ahead of the other.
#[tokio::test]
async fn a_replaced_worker_gets_no_prompt_of_the_old_one_from_a_peer() {
    let (a, b) = (
        gateway(cache_aware(), true).await,
        gateway(cache_aware(), true).await,
    );
    let (ha, hb) = (handle_of(&a), handle_of(&b));
    let text = "a prompt the worker that left was sent";
    for (context, handle) in [(&a, &ha), (&b, &hb)] {
        register(context, LATE, WorkerType::Regular);
        learns(&**handle, text, LATE);
    }
    for (context, handle, peer) in [(&a, &ha, &hb), (&b, &hb, &ha)] {
        let registry = &context.worker_registry;
        registry.remove_by_url(LATE).expect("it leaves");
        until("the purge", || holders(context, text).is_empty()).await;
        register(context, LATE, WorkerType::Regular);
        handle.apply_repair_page(&whole(&**peer));
        assert!(holders(context, text).is_empty(), "it never saw the prompt");
    }
}

/// The tree names the workers of its deepest match alone, so one that the request cannot go to
/// would hide the worker that holds the prompt's start.
#[tokio::test]
async fn a_worker_of_another_model_is_not_named() {
    let context = gateway(cache_aware(), true).await;
    let handle = handle_of(&context);
    register(&context, LATE, WorkerType::Regular);
    register_with(&context, OTHER, vec![ModelCard::new("n")]);
    for at in 0..8 {
        let start = format!("{at} {}", "a system prompt. ".repeat(12));
        let turn = format!("{start} and a turn");
        learns(&*handle, &start, HELD);
        assert!(heard(&*handle, &turn, OTHER), "no use, so no repair");
        assert_eq!(repaired(&*handle, &turn, &[OTHER]), 0);
        assert_eq!(send(&context, &turn), HELD, "the holder of its start");
    }

    let text = "a prompt whose text is on its way";
    assert!(!heard(&*handle, text, LATE), "LATE serves the model yet");
    let registry = &context.worker_registry;
    let id = registry.get_id_by_url(LATE).expect("its id");
    let turned = worker(LATE, WorkerType::Regular, vec![ModelCard::new("n")]);
    assert!(registry.replace(&id, turned));
    assert_eq!(repaired(&*handle, text, &[LATE]), 0);
    assert!(holders(&context, text).is_empty());
}

#[tokio::test]
async fn a_worker_of_two_models_is_named_under_the_one_that_was_asked() {
    let context = gateway(cache_aware(), true).await;
    let handle = handle_of(&context);
    register_with(
        &context,
        OTHER,
        vec![ModelCard::new("first"), ModelCard::new("second")],
    );
    let text = "a prompt for the second model";
    assert!(!heard_for(&*handle, "second", text, OTHER));
    assert_eq!(repaired(&*handle, text, &[]), 1);
    let trees = context.policy_registry.lent_trees().expect("lent trees");
    let named = |model| {
        let held = trees.string_tree(model).get_tenant_char_count();
        held.contains_key(OTHER)
    };
    assert!(named("second") && !named("first"));
}

/// A request may name a model by an alias, which a binding of its own can route.
#[tokio::test]
async fn a_model_whose_requests_read_no_sent_prefix_asks_for_no_repair() {
    let context = gateway(cache_aware(), true).await;
    let handle = handle_of(&context);
    register_with(&context, OTHER, vec![ModelCard::new("n")]);
    let aliased = ModelCard::new("long").with_alias("short");
    register_with(&context, LATE, vec![aliased]);
    let labels = [("n", "round_robin"), ("long", "round_robin")];
    put(&context, cache_aware(), &labels);
    let text = "a prompt for a model of its own policy";
    assert!(heard_for(&*handle, "n", text, OTHER), "no use, no repair");
    assert!(handle.open_repair_stream("n", TreeKind::String).is_none());
    assert!(!heard_for(&*handle, MODEL, text, HELD), "cache_aware");
    assert!(!heard_for(&*handle, "long", text, LATE), "by its alias");
    assert!(handle
        .open_repair_stream("long", TreeKind::String)
        .is_some());
}

/// Ahead of the thread's next pass: nothing but the reload itself can have turned the log on.
#[tokio::test]
async fn the_first_request_behind_a_reload_to_cache_aware_is_shared() {
    let context = gateway(PolicyConfig::RoundRobin, true).await;
    let adapters = adapters_of(&context);
    put(&context, cache_aware(), &[]);
    send(&context, "the first prompt of the new spec");
    let shared = || adapters.tree().pending_delta_count_for_test(MODEL) == 1;
    until("the prompt is shared", shared).await;
}

#[tokio::test]
async fn a_worker_that_registers_behind_its_prompts_gets_them_by_their_next_send() {
    let context = gateway(cache_aware(), true).await;
    let handle = handle_of(&context);
    let (known, unknown) = ("a prompt this gateway holds", "one it never saw");
    learns(&*handle, known, HELD);
    for text in [known, unknown] {
        assert!(heard(&*handle, text, LATE), "an unknown worker: no repair");
        assert_eq!(repaired(&*handle, text, &[LATE]), 0);
    }
    assert_eq!(holders(&context, known), [HELD], "no unknown worker");
    assert!(holders(&context, unknown).is_empty());

    register(&context, LATE, WorkerType::Regular);
    assert!(heard(&*handle, known, LATE));
    assert_eq!(holders(&context, known), [HELD, LATE]);
    learns(&*handle, unknown, LATE);
    assert_eq!(holders(&context, unknown), [LATE]);
}

#[tokio::test]
async fn a_prompt_of_no_use_to_this_gateway_asks_for_no_repair() {
    let text = "a prompt no decision here reads";
    let context = gateway(cache_aware(), true).await;
    let handle = handle_of(&context);
    let token = handle.apply_known_remote_insert(MODEL, TreeKind::Token, 7, HELD);
    assert!(token, "a token tree");
    assert!(heard(&*handle, text, PREFILL), "a pair");
    assert_eq!(repaired(&*handle, text, &[PREFILL]), 0);
    assert!(handle.open_repair_stream(MODEL, TreeKind::Token).is_none());
    assert!(!heard(&*handle, text, HELD), "one of use");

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
        assert!(heard(&*handle, text, HELD), "{name}");
        assert_eq!(repaired(&*handle, text, &[HELD]), 0, "{name}");
        let stream = handle.open_repair_stream(MODEL, TreeKind::String);
        assert!(stream.is_none(), "{name}");
    }
}

/// A peer under the classic policies ages the prompt from there.
#[tokio::test]
async fn an_answer_tells_how_long_each_prompt_was_idle() {
    let context = gateway(cache_aware(), true).await;
    let handle = handle_of(&context);
    let trees = context.policy_registry.lent_trees().expect("lent trees");
    let (clock, tree) = trees.dated_text_tree(MODEL).expect("a tree");
    let old = clock.stamp(StampKind::String, 3_600, Instant::now());
    let text = "an old prompt";
    tree.insert_text_with_hash_unless_named(text, HELD, kv_index::hash_node_path(text), Some(old));
    send(&context, "a prompt of now");
    let page = whole(&*handle);
    let idle = |text: &str| {
        let is =
            |entry: &RepairEntry| matches!(entry, RepairEntry::String { path, .. } if path == text);
        let at = page.entries.iter().position(is).expect("an entry");
        page.idle_secs[at].clone()
    };
    assert!(
        matches!(idle(text)[..], [3_600..=3_630]),
        "{:?}",
        idle(text)
    );
    assert!(matches!(idle("a prompt of now")[..], [0..=30]));
}

/// The trees stand behind such a reload, and no decision reads them.
#[tokio::test]
async fn a_reload_to_a_spec_that_reads_no_sent_prefix_ends_the_writes() {
    let context = gateway(cache_aware(), true).await;
    let handle = handle_of(&context);
    let (waits, behind) = ("a prompt ahead of the reload", "one behind it");
    assert!(!heard(&*handle, waits, HELD), "it asks for the text");
    put(&context, PolicyConfig::RoundRobin, &[]);
    assert!(heard(&*handle, behind, HELD));
    for text in [waits, behind] {
        assert_eq!(repaired(&*handle, text, &[HELD]), 0);
    }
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
    trees.keep_sent();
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
    trees.keep_sent();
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
}

#[tokio::test]
async fn the_thread_ends_with_the_adapters() {
    let context = gateway(cache_aware(), true).await;
    let trees = context.policy_registry.lent_trees().expect("lent trees");
    let before = Arc::strong_count(&trees);
    let adapters = adapters_of(&context);
    assert!(Arc::strong_count(&trees) > before, "the thread's");
    let ended = Arc::downgrade(&adapters);
    drop(adapters);
    assert!(ended.upgrade().is_none());
    until("the thread and the handle end", || {
        Arc::strong_count(&trees) == before
    })
    .await;
}
