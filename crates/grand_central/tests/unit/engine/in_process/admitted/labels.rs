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

fn enforcing_gold_in_flight_engine() -> &'static InProcess {
    let written = json!({
        "load_limits": {
            "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }]
        },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    });
    let admission: Admission =
        serde_json::from_value(written).expect("a well-formed enforcing admission");
    let mut doc = gold(stock("round_robin"));
    doc.generation = 1;
    doc.admissions.insert("batch".to_owned(), admission);
    doc.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin()
        .holding_labels()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("document validates");
    Box::leak(Box::new(InProcess::new(applied)))
}

fn warm_published_list(engine: &InProcess, list: &Arc<PublishedList>) {
    use std::sync::Weak;

    use parking_lot::Mutex;
    use smg_worker::registry::{event::WorkerEvent, WorkerId as ObjectId};
    use tokio::sync::broadcast;

    use crate::engine::in_process::{
        lists::{LentList, ModelLists},
        membership::Members,
    };

    #[derive(Debug)]
    struct Host {
        list: Mutex<Weak<PublishedList>>,
        tx: broadcast::Sender<WorkerEvent>,
    }

    impl Members for Host {
        fn events(&self) -> broadcast::Receiver<WorkerEvent> {
            self.tx.subscribe()
        }

        fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)> {
            let list = self.list.lock().upgrade();
            let Some(list) = list else {
                return Vec::new();
            };
            list.workers()
                .iter()
                .enumerate()
                .map(|(at, worker)| (ObjectId::from_string(format!("w-{at}")), Arc::clone(worker)))
                .collect()
        }
    }

    impl ModelLists for Host {
        fn lists_of(&self, model: &str, hand: &mut dyn FnMut(LentList<'_>)) {
            if model != MODEL {
                return;
            }
            let list = self.list.lock().upgrade();
            if let Some(list) = list {
                hand(list.lent());
            }
        }
    }

    let (tx, _) = broadcast::channel(4);
    let host = Arc::new(Host {
        list: Mutex::new(Arc::downgrade(list)),
        tx,
    });
    engine.set_registry(Arc::clone(&host) as Arc<dyn Members>);
    engine.set_lists(host as Arc<dyn ModelLists>);
    let mut follow = None;
    engine.follow_registry(&mut follow);
}

#[test]
fn duplicate_worker_id_outside_label_cut_joins_without_locked_dedup() {
    use crate::engine::records::take_winning_position_runs;

    let engine = enforcing_gold_in_flight_engine();
    let silver_dup_1 = tiered(90, false);
    let silver_dup_2 = tiered(90, false);
    let gold_a = tiered(91, true);
    let gold_b = tiered(92, true);
    let outside_list = Arc::new(PublishedList::new(Arc::from([
        silver_dup_1,
        silver_dup_2,
        Arc::clone(&gold_a),
        Arc::clone(&gold_b),
    ])));
    let req_outside = request(-100, 0, WorkerLists::Single(outside_list.lent()));
    let _ = take_winning_position_runs();
    warm_published_list(engine, &outside_list);
    assert_eq!(
        take_winning_position_runs(),
        1,
        "ModelLists publication warming computes winning positions once for the admitted label cut"
    );
    drop(
        engine
            .place(&req_outside)
            .expect("duplicate outside label cut places"),
    );
    assert_eq!(
        take_winning_position_runs(),
        0,
        "first engine.place on a publication-warmed list must run winning_positions zero times"
    );
    assert_eq!(load_limits_of(engine), [(0.0, 2.0, 2)]);
    drop(outside_list);
}

#[test]
fn duplicate_worker_id_inside_label_cut_joins_winning_last_worker_without_locked_dedup() {
    use std::{
        panic::panic_any,
        sync::atomic::{AtomicBool, Ordering::SeqCst},
        time::Duration,
    };

    use crate::engine::{
        framework::admission::{on_worker_metadata, on_worker_runtime_state},
        records::take_winning_position_runs,
    };

    let engine = enforcing_gold_in_flight_engine();
    let gold_first = tiered(95, true);
    let gold_second = tiered(95, true);
    let gold_other = tiered(96, true);
    let silver_shadow = tiered(96, false);
    let first_ptr = Arc::as_ptr(&gold_first).cast::<()>() as usize;
    let armed = Arc::new(AtomicBool::new(true));
    let armed_meta = Arc::clone(&armed);
    let _meta_hook = on_worker_metadata(move |w| {
        if armed_meta.load(SeqCst) && (w as *const dyn Worker).cast::<()>() as usize == first_ptr {
            panic_any("skipped duplicate inside label cut must not have metadata read in join");
        }
    });
    let armed_rt = Arc::clone(&armed);
    let _rt_hook = on_worker_runtime_state(move |w| {
        if armed_rt.load(SeqCst) && (w as *const dyn Worker).cast::<()>() as usize == first_ptr {
            panic_any("skipped duplicate inside label cut must not have runtime_state read");
        }
    });

    let inside_list = Arc::new(PublishedList::new(Arc::from([
        Arc::clone(&gold_first),
        Arc::clone(&gold_second),
        Arc::clone(&gold_other),
        silver_shadow,
    ])));
    let req_inside = request(-100, 0, WorkerLists::Single(inside_list.lent()));
    let _ = take_winning_position_runs();
    warm_published_list(engine, &inside_list);
    assert_eq!(
        take_winning_position_runs(),
        1,
        "ModelLists publication warming computes winning positions once for the admitted label cut"
    );
    drop(
        engine
            .place(&req_inside)
            .expect("duplicate inside label cut places via winning last worker"),
    );
    assert_eq!(
        take_winning_position_runs(),
        0,
        "first engine.place on a publication-warmed list must run winning_positions zero times"
    );
    assert_eq!(load_limits_of(engine), [(0.0, 2.0, 2)]);

    let temp_list = PublishedList::new(Arc::from([tiered(95, true)]));
    let req_temp = request(-100, 0, WorkerLists::Single(temp_list.lent()));
    drop(
        engine
            .place(&req_temp)
            .expect("temporary replacement places"),
    );
    drop(temp_list);
    engine.upkeep(Instant::now() + Duration::from_secs(1));
    assert_eq!(
        engine.upkeep_faults(),
        0,
        "sweep must restore last duplicate inside cut without reading skipped first duplicate"
    );

    gold_second.increment_load();
    gold_other.increment_load();
    let held = engine.place(&req_inside);
    gold_second.decrement_load();
    gold_other.decrement_load();
    assert!(
        matches!(held, Err(Unplaced::Held(_))),
        "restored last duplicate and gold worker shadowed outside cut must enforce candidate.in_flight"
    );
    armed.store(false, SeqCst);
    drop(inside_list);
}

#[test]
fn duplicate_worker_id_without_load_limited_admission_skips_winning_positions() {
    use crate::engine::records::take_winning_position_runs;

    let workers = Arc::from([
        tiered(97, true),
        tiered(97, true),
        tiered(98, false),
        tiered(98, false),
    ]);

    // 1. Policy with no admissions at all: cold place skips winning_positions.
    let plain = holding(&gold(stock("round_robin")));
    let plain_list = PublishedList::new(Arc::clone(&workers));
    let req_plain = request(-100, 0, WorkerLists::Single(plain_list.lent()));
    let _ = take_winning_position_runs();
    drop(plain.place(&req_plain).expect("plain policy places"));
    assert_eq!(
        take_winning_position_runs(),
        0,
        "policy without admission must not run winning_positions on cold placement"
    );
    drop(plain_list);

    // 2. Policy with only a rate-limit admission (no load limits): cold place skips winning_positions.
    let mut rate_doc = gold(stock("round_robin"));
    rate_doc.generation = 1;
    let rate_only: Admission = serde_json::from_value(json!({
        "rate_limits": [{ "by": "admission", "requests_per_minute": 600 }]
    }))
    .expect("well-formed rate-limit admission");
    rate_doc.admissions.insert("batch".to_owned(), rate_only);
    rate_doc.bindings[0].admission = Some("batch".to_owned());
    let rate_engine = holding(&rate_doc);
    let rate_list = PublishedList::new(workers);
    let req_rate = request(-100, 0, WorkerLists::Single(rate_list.lent()));
    let _ = take_winning_position_runs();
    drop(
        rate_engine
            .place(&req_rate)
            .expect("rate-limit-only policy places"),
    );
    assert_eq!(
        take_winning_position_runs(),
        0,
        "policy with only rate limits and no load limits must not run winning_positions"
    );
    drop(rate_list);
}
