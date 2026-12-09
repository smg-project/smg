//! The cases of an admission whose bindings hold their workers to labels
//! (`labels`): its load limits count the workers of a list that carry the
//! labels, and no other worker of it.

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

/// `document` with its first binding held to the workers that carry
/// `tier=gold`.
fn gold(mut document: PolicySpec) -> PolicySpec {
    document.view.labels = vec!["tier=gold".to_owned()];
    document.bindings[0].labels = vec!["tier=gold".to_owned()];
    document
}

/// The engine of `document` under a host that states each request's
/// priority band and holds a binding's labels, as its catalog says.
fn holding(document: &PolicySpec) -> &'static InProcess {
    let catalog = StageRegistry::builtin()
        .stating_priorities()
        .holding_labels();
    let applied = AppliedSpec::validate_in(document, &catalog, &[]);
    let applied = applied.expect("the document validates");
    Box::leak(Box::new(InProcess::new(applied)))
}

/// A ready worker at `place` of a case's list, whose registration carries
/// `tier=gold` where `carries`.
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

/// A list of one worker a place, which carries `tier=gold` where `carry`
/// says so.
fn tiers(carry: &[bool]) -> Arc<[Arc<dyn Worker>]> {
    let made = |(place, &carries): (usize, &bool)| tiered(place, carries);
    carry.iter().enumerate().map(made).collect()
}

/// The load limits of an admission whose binding holds its workers to labels
/// count the workers of the list that carry them, and no other. A request
/// that the whole list's limit would pass has no room under the limit of
/// those workers, and is counted as one the admission would hold.
#[test]
fn a_load_limit_counts_the_workers_that_its_bindings_labels_keep() {
    // Four workers of two sends each, and two of them carry the label:
    // the limit is four, where the whole list's would be eight.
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

/// A worker of the list that does not carry the labels stands in no pool:
/// its report restates no load limit, at the list's first ask and at each later
/// snapshot.
#[tokio::test(start_paused = true)]
async fn a_report_of_a_worker_outside_the_cut_restates_no_load_limit() {
    let load_limits = json!({ "single": [{ "limit": 10, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }] });
    let mut document = gold(admitting(stock("round_robin"), 1, load_limits));
    document.view.max_report_age_ms = Some(15_000);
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

/// Two bindings of every model. The first asks a prompt of eight tokens or
/// more, holds its workers to `tier=gold` and names the admission `batch`,
/// with `load_limits`. The second takes every other request: it lists no label
/// and names no admission.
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

/// A binding of the model that lists no label and names no admission
/// decides over the whole list, and its request is judged by nobody. A
/// load limit reads what its workers hold: such a binding's send to a worker of
/// the cut is in the load limit, and its send to another worker is in none.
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
    // Four short requests take one turn round the whole list: two of
    // their sends go to the workers that carry the label.
    let short: Vec<_> = (0..4).map(|_| sent(&[7; 7])).collect();
    assert!(short.iter().all(|(profile, _)| *profile == "short"));
    assert_eq!(counted(engine, Some(-100)), (0, 0), "judged by nobody");
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 4.0, 2)],
        "two sends of the four"
    );
    // The upkeep reads those sends in the count the load limit reads.
    engine.admitted_swept(Instant::now());
    assert_eq!(load_limits_of(engine), [(2.0, 4.0, 2)], "behind a restate");
    // A long request is the labelled binding's: it is judged against the
    // load limit that the short ones moved.
    let long = sent(&[7; 8]);
    assert_eq!(long.0, "long");
    assert_eq!(counted(engine, Some(-100)), (1, 0));
    assert_eq!(load_limits_of(engine), [(3.0, 4.0, 2)]);
    drop((short, long));
}

/// A worker's labels are its registration's, so one that registers again
/// with other labels comes in its host's next list. That list's first ask
/// enters its own cut. Once the list before it falls, the upkeep's pass
/// lets go the worker that carries the label no more: the load limit counts it
/// no more.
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
    // The second address registers again with another tier: the next list
    // holds the first worker and the new object.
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

/// The bound of a place that owes no send, at a worker's new labels. A
/// worker of the admission's list that does not carry the labels stands in
/// no pool, so a plain place over a list of that worker alone owes no
/// send: no pool named a worker of the list. Once the worker registers
/// again with the labels, its host's next list of the admission's model
/// enters it in the pool, and the load limit that takes it is short by its
/// sends, until its report states them.
#[tokio::test(start_paused = true)]
async fn a_send_to_a_worker_ahead_of_its_labels_is_stated_by_its_report() {
    let load_limits = json!({ "single": [{ "limit": 10, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }] });
    let mut document = beside_a_plain_model(gold(admitting(stock("round_robin"), 1, load_limits)));
    document.view.max_report_age_ms = Some(15_000);
    // The plain model's binding lists no label: it decides over its list.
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
    // The second address registers again with the label: the next list of
    // the admission's model holds the new object, and its cut takes it.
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

/// A list none of whose workers carries the labels is a pool with no
/// worker, as a list that stands empty is, and not a pool whose workers
/// are not counted. Its load limit has no room, and a request of a held band
/// passes with nothing booked, as at any pool with no worker: it is
/// counted as passed, ahead of the shed that its binding's labels make.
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

/// A side's list of one ready worker of `worker_type` a place, which
/// carries `tier=gold` where `carry` says so.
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

/// A pair's load limits count the workers of each side's own list that
/// carry the labels: its prefills' load limit those prefills, and its
/// decodes' load limit those decodes. Each side's send goes to one of them,
/// and the pair is judged under their limits.
#[test]
fn a_pairs_load_limits_count_the_workers_of_each_side_that_carry_the_labels() {
    let load_limits = json!({
        "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = holding(&gold(admitting(presets, 1, load_limits)));
    // The prefills at 0 and 2 carry the label, and the decode at 1: two
    // sends a side, where the whole lists would take three and four.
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
    // A send to a worker outside a side's cut would be in no load limit.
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

/// The pair twin of [`long_held`]: the stock pair of two rotations, stated
/// by two bindings. The first asks a prompt of eight tokens or more, holds
/// its workers to `tier=gold` and names the admission `batch`, with
/// `load_limits`. The second takes every other pair: it lists no label and
/// names no admission.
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

/// A fact of the request chooses a pair's labels beside an admission too,
/// where one of the model's two pair bindings names the admission and the
/// other names none. A short pair is the second binding's: it is judged by
/// nobody and takes each worker of its two lists in its turn, and its send
/// to a worker of the cut is in that side's load limit. A long pair is the
/// labelled binding's: it is judged over the labelled cut of each side,
/// and held to it.
#[test]
fn a_pair_of_a_binding_that_names_no_admission_goes_by_its_own_labels() {
    let load_limits = json!({
        "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
    });
    let engine = holding(&long_held_pairs(load_limits));
    // The prefill at 0 carries the label, and the decode at 1.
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
    // Two short pairs take one turn round each list: one send a side goes
    // to the worker that carries the label.
    let short: Vec<_> = (0..2).map(|_| sent(&[7; 7])).collect();
    for side in [0, 1] {
        let of_side = |pair: &(Option<usize>, Option<usize>)| [pair.0, pair.1][side];
        let mut took: Vec<_> = short.iter().map(|(pair, _)| of_side(pair)).collect();
        took.sort_unstable();
        assert_eq!(took, [Some(0), Some(1)], "side {side}");
    }
    assert_eq!(counted(engine, Some(-100)), (0, 0), "judged by nobody");
    assert_eq!(load_limits_of(engine), [(1.0, 4.0, 1), (1.0, 4.0, 1)]);
    // A long pair is the labelled binding's: it is judged against the
    // load limits the short ones moved, and held to the cut of each side.
    let long = sent(&[7; 8]);
    assert_eq!(long.0, (Some(0), Some(1)));
    assert_eq!(counted(engine, Some(-100)), (1, 0));
    assert_eq!(load_limits_of(engine), [(2.0, 4.0, 1), (2.0, 4.0, 1)]);
    drop((short, long));
}
