use std::time::Instant;

use smg_worker::{identity::basic::ConnectionMode, model_card::ModelCard};

use super::*;
use crate::{
    document::spec::Bounds,
    engine::{
        decision::ShedReason,
        in_process::{request::Prompt, unplaced::Unplaced},
    },
};

fn gold(mut document: PolicySpec) -> PolicySpec {
    document.view.labels = vec!["tier=gold".to_owned()];
    document.bindings[0].labels = vec!["tier=gold".to_owned()];
    document
}

fn holding(document: &PolicySpec) -> &'static InProcess {
    let catalog = StageRegistry::builtin().holding_labels();
    let applied = AppliedSpec::validate_in(document, &catalog, &[]);
    let applied = applied.expect("the document validates");
    Box::leak(Box::new(InProcess::new(applied)))
}

fn tiered(place: usize, carries: bool) -> Arc<dyn Worker> {
    let tier = if carries { "gold" } else { "silver" };
    let worker = <BasicWorkerBuilder>::new(url(place))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .model(ModelCard::new(MODEL))
        .health_config(no_health_check())
        .label("tier", tier)
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

/// In both list helpers, `true` marks a worker registered with `tier=gold`.
fn tiers(carry: &[bool]) -> Arc<[Arc<dyn Worker>]> {
    let made = |(place, &carries): (usize, &bool)| tiered(place, carries);
    carry.iter().enumerate().map(made).collect()
}

#[test]
fn a_load_limit_counts_the_workers_that_its_bindings_labels_keep() {
    // The fifth request would fit if all four workers contributed capacity.
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = holding(&gold(admitting(stock("round_robin"), 1, load_limits)));
    let list = tiers(&[true, false, true, false]);
    let members = PublishedList::new(Arc::clone(&list));
    let sent = || {
        let request = request(-100, 0, WorkerLists::Single(members.lent()));
        let mut placement = engine.place(&request).expect("a placement");
        placement.sent(Side::Single);
        let taken = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
        (list.iter().position(taken), placement)
    };
    let first: Vec<_> = (0..4).map(|_| sent()).collect();
    let mut places: Vec<_> = first.iter().map(|(place, _)| *place).collect();
    places.sort_unstable();
    assert_eq!(places, [Some(0), Some(0), Some(2), Some(2)]);
    assert_eq!(counted(engine, Some(-100)), (4, 0));
    assert_eq!(
        load_limits_of(engine),
        [(4.0, 4.0, 2)],
        "the two that carry it"
    );
    let fifth = sent();
    assert_eq!(
        counted(engine, Some(-100)),
        (4, 1),
        "at the limit of the two"
    );
    assert_eq!(
        load_limits_of(engine),
        [(5.0, 4.0, 2)],
        "placed all the same"
    );
    drop((first, fifth));
}

#[tokio::test(start_paused = true)]
async fn a_report_of_a_worker_outside_the_cut_restates_no_load_limit() {
    let load_limits = json!({ "single": [{ "limit": 10, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }] });
    let document = gold(admitting(stock("round_robin"), 1, load_limits));
    let engine = holding(&document);
    let list = tiers(&[true, false, true]);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&queued(&[3, 4, 5]));
    engine.set_loads(channel);
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(engine.run());
    settle().await;
    let request = request(-100, 0, WorkerLists::Single(members.lent()));
    drop(engine.place(&request).expect("a placement"));
    assert_eq!(
        load_limits_of(engine),
        [(8.0, 20.0, 2)],
        "the first and third"
    );

    feed.publish(&queued(&[3, 9, 5]));
    settle().await;
    assert_eq!(
        load_limits_of(engine),
        [(8.0, 20.0, 2)],
        "the second's report"
    );
    feed.publish(&queued(&[3, 9, 6]));
    settle().await;
    assert_eq!(
        load_limits_of(engine),
        [(9.0, 20.0, 2)],
        "the third's report"
    );
    task.abort();
}

fn long_held(load_limits: Value) -> PolicySpec {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"labels":["tier=gold"]},
        "profiles":{
          "long":{"filter":["healthy","not-tried"],"pick":"round-robin"},
          "short":{"filter":["healthy","not-tried"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"*","prompt_tokens":{"min":8}},"labels":["tier=gold"],
           "profile":"long"},
          {"match":{"model":"*"},"profile":"short"}]}"#;
    let document = serde_json::from_str(text).expect("a well-formed document");
    admitting(document, 1, load_limits)
}

#[test]
fn a_send_of_a_binding_that_names_no_admission_counts_on_a_worker_of_the_cut() {
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = holding(&long_held(load_limits));
    let list = tiers(&[true, false, true, false]);
    let members = PublishedList::new(Arc::clone(&list));
    let sent = |tokens: &'static [u32]| {
        let prompt = Prompt {
            tokens: Some(tokens),
            ..Prompt::NONE
        };
        let request = PlaceRequest {
            prompt,
            ..request(-100, 0, WorkerLists::Single(members.lent()))
        };
        let mut placement = engine.place(&request).expect("a placement");
        placement.sent(Side::Single);
        (placement.profile, placement)
    };
    let short: Vec<_> = (0..4).map(|_| sent(&[7; 7])).collect();
    assert!(short.iter().all(|(profile, _)| *profile == "short"));
    assert_eq!(counted(engine, Some(-100)), (0, 0), "judged by nobody");
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 4.0, 2)],
        "two sends of the four"
    );
    engine.admitted_swept(Instant::now());
    assert_eq!(load_limits_of(engine), [(2.0, 4.0, 2)], "behind a restate");
    let long = sent(&[7; 8]);
    assert_eq!(long.0, "long");
    assert_eq!(counted(engine, Some(-100)), (1, 0));
    assert_eq!(load_limits_of(engine), [(3.0, 4.0, 2)]);
    drop((short, long));
}

#[test]
fn a_worker_registered_again_without_the_label_leaves_the_load_limit_at_the_next_pass() {
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = holding(&gold(admitting(stock("round_robin"), 1, load_limits)));
    let ask = |members: &PublishedList| {
        let request = request(-100, 0, WorkerLists::Single(members.lent()));
        drop(engine.place(&request).expect("a placement"));
    };
    let list = tiers(&[true, true]);
    let before = PublishedList::new(Arc::clone(&list));
    ask(&before);
    assert_eq!(load_limits_of(engine), [(0.0, 4.0, 2)]);
    let again: Arc<[Arc<dyn Worker>]> = [Arc::clone(&list[0]), tiered(1, false)].into();
    let after = PublishedList::new(again);
    ask(&after);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 4.0, 2)],
        "the list before stands"
    );
    drop((before, list));
    engine.admitted_swept(Instant::now());
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 2.0, 1)],
        "the one that carries it"
    );
}

#[tokio::test(start_paused = true)]
async fn a_send_to_a_worker_ahead_of_its_labels_is_stated_by_its_report() {
    let load_limits = json!({ "single": [{ "limit": 10, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }] });
    let mut document = beside_a_plain_model(gold(admitting(stock("round_robin"), 1, load_limits)));
    document.bindings[0].labels.clear();
    let engine = holding(&document);
    assert!(engine.loaded().document.first_ask.sends_serve_load_limits);
    let (feed, channel) = monitor(&queued(&[0, 0]));
    engine.set_loads(channel);
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(engine.run());
    settle().await;
    let (carries, bare) = (tiered(0, true), tiered(1, false));
    let pooled = PublishedList::new([Arc::clone(&carries), Arc::clone(&bare)].into());
    let plain = PublishedList::new([bare].into());
    judged_over(engine, &pooled);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 10.0, 1)],
        "the one that carries it"
    );
    let early = [plain_sent(engine, &plain), plain_sent(engine, &plain)];
    assert_eq!(early, [false; 2], "no pool named the list's worker");
    let again = PublishedList::new([carries, tiered(1, true)].into());
    judged_over(engine, &again);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 20.0, 2)],
        "short by the two sends"
    );
    sleep(Duration::from_secs(2)).await;
    feed.publish(&queued(&[0, 2]));
    settle().await;
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 20.0, 2)],
        "its report states them"
    );
    assert!(plain_sent(engine, &plain), "a pool names the list's worker");
    task.abort();
}

#[test]
fn a_cut_that_keeps_no_worker_is_a_pool_with_no_worker() {
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = holding(&gold(admitting(stock("round_robin"), 1, load_limits)));
    let members = PublishedList::new(tiers(&[false, false]));
    let request = request(-100, 0, WorkerLists::Single(members.lent()));
    let shed = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "binding-labels",
        retry_after_secs: 1,
        side: None,
    };
    assert_eq!(engine.place(&request).err(), Some(shed));
    assert_eq!(load_limits_of(engine), [(0.0, 0.0, 0)]);
    assert_eq!(counted(engine, Some(-100)), (1, 0), "no worker: it passes");
    let spec = engine.spec();
    let admitted = spec.engine().admitted().expect("an admission is on");
    let load_limits = admitted
        .load_limits(0, MODEL)
        .expect("the admission's load limits");
    assert!(load_limits.unstaffed(), "as a list that stands empty reads");
}

fn tiered_side(name: &str, worker_type: WorkerType, carry: &[bool]) -> Arc<[Arc<dyn Worker>]> {
    let made = |(at, &carries): (usize, &bool)| {
        let spec = WorkerSpec {
            worker_type,
            ..WorkerSpec::new(format!("grpc://{name}-{at}:9000"))
        };
        let tier = if carries { "gold" } else { "silver" };
        let worker = <BasicWorkerBuilder>::from_spec(spec)
            .health_config(no_health_check())
            .label("tier", tier)
            .build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker) as Arc<dyn Worker>
    };
    carry.iter().enumerate().map(made).collect()
}

#[test]
fn a_pairs_load_limits_count_the_workers_of_each_side_that_carry_the_labels() {
    let load_limits = json!({
        "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = holding(&gold(admitting(presets, 1, load_limits)));
    let prefills = tiered_side("prefill", WorkerType::Prefill, &[true, false, true]);
    let decodes = tiered_side("decode", WorkerType::Decode, &[false, true]);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..]; 3]);
    let sent = || {
        let lists = PairLists {
            prefill: published[0].lent(),
            decode: published[1].lent(),
            classes: &classes,
            admission: &Open,
            prefill_places: None,
            decode_places: None,
            prefill_stalled: &[],
            prefill_held: &[],
            decode_stalled: &[],
            decode_held: &[],
        };
        let request = request(-100, 0, WorkerLists::Pair(lists));
        let mut placement = engine.place(&request).expect("a placement");
        placement.sent(Side::Prefill);
        placement.sent(Side::Decode);
        placement
    };
    let first = [sent(), sent()];
    assert_eq!(counted(engine, Some(-100)), (2, 0));
    assert_eq!(load_limits_of(engine), [(2.0, 2.0, 2), (2.0, 2.0, 1)]);
    let third = sent();
    assert_eq!(
        counted(engine, Some(-100)),
        (2, 1),
        "both load limits are full"
    );
    assert_eq!(load_limits_of(engine), [(3.0, 2.0, 2), (3.0, 2.0, 1)]);
    drop((first, third));
}

fn long_held_pairs(load_limits: Value) -> PolicySpec {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = gold(admitting(presets, 1, load_limits));
    let mut rest = document.bindings[0].clone();
    rest.labels.clear();
    rest.admission = None;
    document.bindings[0].matcher.prompt_tokens = Some(Bounds {
        min: Some(8),
        max: None,
    });
    document.bindings.push(rest);
    document
}

#[test]
fn a_pair_of_a_binding_that_names_no_admission_goes_by_its_own_labels() {
    let load_limits = json!({
        "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
    });
    let engine = holding(&long_held_pairs(load_limits));
    let prefills = tiered_side("prefill", WorkerType::Prefill, &[true, false]);
    let decodes = tiered_side("decode", WorkerType::Decode, &[false, true]);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..]; 2]);
    let place = |list: &[Arc<dyn Worker>], worker: &Arc<dyn Worker>| {
        let mut listed = list.iter();
        listed.position(|listed| Arc::ptr_eq(listed, worker))
    };
    let sent = |tokens: &'static [u32]| {
        let lists = PairLists {
            prefill: published[0].lent(),
            decode: published[1].lent(),
            classes: &classes,
            admission: &Open,
            prefill_places: None,
            decode_places: None,
            prefill_stalled: &[],
            prefill_held: &[],
            decode_stalled: &[],
            decode_held: &[],
        };
        let prompt = Prompt {
            tokens: Some(tokens),
            ..Prompt::NONE
        };
        let request = PlaceRequest {
            prompt,
            ..request(-100, 0, WorkerLists::Pair(lists))
        };
        let mut placement = engine.place(&request).expect("a placement");
        placement.sent(Side::Prefill);
        placement.sent(Side::Decode);
        let decode = placement.decode.as_ref();
        let pair = (
            place(&prefills, &placement.worker),
            decode.and_then(|decode| place(&decodes, decode)),
        );
        (pair, placement)
    };
    let short: Vec<_> = (0..2).map(|_| sent(&[7; 7])).collect();
    for side in [0, 1] {
        let of_side = |pair: &(Option<usize>, Option<usize>)| [pair.0, pair.1][side];
        let mut took: Vec<_> = short.iter().map(|(pair, _)| of_side(pair)).collect();
        took.sort_unstable();
        assert_eq!(took, [Some(0), Some(1)], "side {side}");
    }
    assert_eq!(counted(engine, Some(-100)), (0, 0), "judged by nobody");
    assert_eq!(load_limits_of(engine), [(1.0, 4.0, 1), (1.0, 4.0, 1)]);
    let long = sent(&[7; 8]);
    assert_eq!(long.0, (Some(0), Some(1)));
    assert_eq!(counted(engine, Some(-100)), (1, 0));
    assert_eq!(load_limits_of(engine), [(2.0, 4.0, 1), (2.0, 4.0, 1)]);
    drop((short, long));
}

#[test]
fn stating_colliding_worker_id_mappings_keep_distinct_admission_accounting() {
    use crate::engine::{in_process::made::Made, FixedFacts, WorkerId};

    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = holding(&admitting(stock("round_robin"), 1, load_limits));
    let list = tiers(&[true, true]);
    let half = 1u64 << 63;
    let stating = |ids: [u64; 2]| {
        let facts: Box<[FixedFacts]> = ids
            .into_iter()
            .map(|id| FixedFacts {
                id: Some(WorkerId(id)),
                ..FixedFacts::default()
            })
            .collect();
        PublishedList::stating(Arc::clone(&list), facts)
    };
    let first = stating([1, 2]);
    let second = stating([half + 1, half + 2]);
    let req1 = request(-100, 0, WorkerLists::Single(first.lent()));
    let req2 = request(-100, 0, WorkerLists::Single(second.lent()));
    assert!(engine
        .decide_at(&Made::new(engine, &req1, &[]), Instant::now)
        .is_ok());
    assert!(engine
        .decide_at(&Made::new(engine, &req2, &[]), Instant::now)
        .is_ok());
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 8.0, 4)],
        "distinct stated worker ID mappings over one pool Arc must both stay counted"
    );
}

#[test]
fn dropped_published_list_over_shared_pool_arc_prunes_admission_entry() {
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = holding(&admitting(stock("round_robin"), 1, load_limits));
    let list = tiers(&[true, true]);
    let weak_before = Arc::weak_count(&list);
    {
        let published = PublishedList::new(Arc::clone(&list));
        let req = request(-100, 0, WorkerLists::Single(published.lent()));
        drop(engine.place(&req).expect("a placement"));
        assert_eq!(load_limits_of(engine), [(0.0, 4.0, 2)]);
        assert_eq!(Arc::weak_count(&list), weak_before + 1);
    }
    engine.admitted_swept(Instant::now());
    assert_eq!(
        Arc::weak_count(&list),
        weak_before,
        "dropping PublishedList must prune its admission entry even while the pool Arc stays alive"
    );
}
