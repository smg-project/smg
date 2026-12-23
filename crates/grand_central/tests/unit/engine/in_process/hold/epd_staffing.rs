use std::{
    sync::{
        atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering::SeqCst},
        mpsc,
    },
    thread,
    time::Duration,
};

use smg_worker::{
    identity::basic::RequestCompletionSink,
    load::state::{one_rank_load_reqs_only, LoadSnapshot},
    test_support::{panicking_reads, PANIC_ROUTING_STATE, PANIC_URL},
    worker::NamedValue,
};

use super::*;
use crate::{
    document::spec::ProfileNames,
    engine::{
        decision::ADMISSION_LIMIT,
        decision_engine::{Request, RequestMaker},
        framework::{
            admission::{self, LoadLimits},
            EncodeItems, EncodePlaced,
        },
        in_process::{hold::take_unfiled, tickets::tests::at_the_file, LendsLists},
        view::{Constraints, FixedFacts, Identity, WorkerId},
        EncodeLists, EncoderFacts,
    },
    store::EncodeHandoff,
    tracking::DecisionGuard,
};

const KEYS: [Identity<'static>; 1] = [Identity::hashed(1)];

const ENCODER_FACT: EncoderFacts = EncoderFacts {
    class: 1,
    handoff: EncodeHandoff::Rendezvous,
    references: false,
};

fn epd_stock() -> PolicySpec {
    PolicySpec::epd_presets("round_robin", "round_robin", "round_robin").expect("epd presets")
}

fn epd_lists<'a>(
    prefill: &'a PublishedList,
    decode: &'a PublishedList,
    encoders: &'a PublishedList,
    classes: &'a PartnerClasses,
) -> EncodeLists<'a> {
    EncodeLists {
        pair: PairLists {
            prefill: prefill.lent(),
            decode: decode.lent(),
            classes,
            admission: &Open,
            prefill_places: None,
            decode_places: None,
            prefill_stalled: &[],
            prefill_held: &[],
            decode_stalled: &[],
            decode_held: &[],
        },
        encoders: encoders.lent(),
        encoders_places: None,
        encoders_stalled: &[],
        encoders_held: &[],
        facts: &[ENCODER_FACT],
        prefill_classes: &[1, 1, 1][..prefill.lent().workers.len()],
        prepared_input: false,
    }
}

fn make_worker(url: &str, kind: WorkerType) -> Arc<dyn Worker> {
    let spec = WorkerSpec {
        worker_type: kind,
        ..WorkerSpec::new(url)
    };
    let worker = <BasicWorkerBuilder>::from_spec(spec)
        .health_config(no_health_check())
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

fn pool_asked(engine: &InProcess, list: &PublishedList, pool: usize) -> bool {
    engine
        .loaded()
        .members_kept(list.lent())
        .is_some_and(|m| m.load_limits[pool].get().is_some())
}

fn list_kept(engine: &InProcess, list: &PublishedList) -> bool {
    engine.loaded().members_kept(list.lent()).is_some()
}

fn arm_rebind_panic_on(target_url: String) -> Arc<AtomicBool> {
    let panicked = Arc::new(AtomicBool::new(false));
    fn rearm(target_url: String, panicked: Arc<AtomicBool>) {
        admission::on_rebind(move |worker| {
            if worker.url() == target_url {
                panicked.store(true, SeqCst);
                panic!("simulated decode rebind metadata panic");
            }
            rearm(target_url, panicked);
        });
    }
    rearm(target_url, Arc::clone(&panicked));
    panicked
}

fn two_model_epd(batch_a: Admission, batch_b: Admission) -> PolicySpec {
    let mut document = epd_stock();
    let mut other = document.bindings[0].clone();
    "model-b".clone_into(&mut other.matcher.model);
    let Some(ProfileNames::Sides(sides)) = &mut other.profile else {
        panic!("expected sides profile");
    };
    for (side, live) in sides {
        let copy = format!("{side}-model-b");
        let profile = document.profiles[&*live].clone();
        document.profiles.insert(copy.clone(), profile);
        *live = copy;
    }
    other.admission = Some("batch_b".to_owned());
    document.bindings.insert(0, other);
    document.generation = 1;
    document.admissions.insert("batch_a".to_owned(), batch_a);
    document.admissions.insert("batch_b".to_owned(), batch_b);
    document.bindings[1].admission = Some("batch_a".to_owned());
    document
}

fn arm_file_counter(count: &Arc<AtomicUsize>) {
    fn rearm(count: Arc<AtomicUsize>) {
        at_the_file(move || {
            count.fetch_add(1, SeqCst);
            rearm(count);
        });
    }
    rearm(Arc::clone(count));
}

fn disarm_file_counter() {
    at_the_file(|| {});
}

#[derive(Debug)]
struct DropsLoudly {
    armed: Arc<AtomicBool>,
    fired: Arc<AtomicBool>,
    unwinding: Option<Arc<AtomicBool>>,
}

impl RequestCompletionSink for DropsLoudly {
    fn request_completed(&self, _worker: &dyn Worker) {}
}

impl Drop for DropsLoudly {
    fn drop(&mut self) {
        if self.armed.load(SeqCst) {
            self.fired.store(true, SeqCst);
            if let Some(unwinding) = &self.unwinding {
                unwinding.store(thread::panicking(), SeqCst);
            }
            panic!("retired encoder drop");
        }
    }
}

struct EncodeAsks<'a> {
    model: &'a str,
    priority: i32,
    prompt_tokens: u32,
    lists: EncodeLists<'a>,
    loads: Option<Arc<LoadSnapshot>>,
}

impl RequestMaker for EncodeAsks<'_> {
    fn model(&self) -> &str {
        self.model
    }

    fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
        Request {
            id: b"",
            facts: RequestFacts {
                model: self.model,
                phase: Phase::Prefill,
                priority: self.priority,
                prompt_tokens: self.prompt_tokens,
                ..RequestFacts::default()
            },
            constraints: Constraints::default(),
        }
    }

    fn loads(&self) -> Option<&Arc<LoadSnapshot>> {
        self.loads.as_ref()
    }
}

impl LendsLists for EncodeAsks<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        WorkerLists::Encode(self.lists)
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn masked_epd_batches_encoder_and_pair_staffing_with_overlapping_empty_decode() {
    let load_limits = json!({
        "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
        "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
    });
    let engine = hosted(&holding(epd_stock(), 1, load_limits, 8));
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let prefill = make_worker("http://masked-p0:8000", WorkerType::Prefill);
    let decode = make_worker("http://masked-d0:8000", WorkerType::Decode);
    let encoder = make_worker("http://masked-e0:8000", WorkerType::Regular);

    let snap = |enc_queued: i32| {
        LoadSnapshot::from_loads_for_test(vec![
            (
                decode.url().to_owned(),
                one_rank_load_reqs_only(0, 0.0, 0.0),
            ),
            (
                encoder.url().to_owned(),
                one_rank_load_reqs_only(enc_queued, 0.0, 0.0),
            ),
        ])
    };
    let now = || tokio::time::Instant::now().into_std();
    engine.admitted_loads(&snap(9), now());

    let empty_decode = PublishedList::new(Arc::from([]));
    let prefill1 = PublishedList::new(Arc::from([Arc::clone(&prefill)]));
    let pop_decode1 = PublishedList::new(Arc::from([Arc::clone(&decode)]));
    let enc1 = PublishedList::new(Arc::from([Arc::clone(&encoder)]));

    let req_empty = request(
        0,
        0,
        None,
        WorkerLists::Encode(epd_lists(&prefill1, &empty_decode, &enc1, &classes)),
    );
    let _ = engine.place(&req_empty);

    let req1 = request(
        -100,
        0,
        None,
        WorkerLists::Encode(epd_lists(&prefill1, &pop_decode1, &enc1, &classes)),
    );
    let _p1 = engine.place(&req1).expect("fills prefill");

    let req2 = request(
        -100,
        0,
        None,
        WorkerLists::Encode(epd_lists(&prefill1, &pop_decode1, &enc1, &classes)),
    );
    let Err(Unplaced::Held(ticket)) = engine.place(&req2) else {
        panic!("second request must wait while prefill is full");
    };

    drop(pop_decode1);

    let prefill2 = PublishedList::new(Arc::from([Arc::clone(&prefill)]));
    let pop_decode2 = PublishedList::new(Arc::from([Arc::clone(&decode)]));
    let enc2 = PublishedList::new(Arc::from([Arc::clone(&encoder)]));
    let lists2 = epd_lists(&prefill2, &pop_decode2, &enc2, &classes);
    let mut masked = Request {
        id: b"",
        facts: RequestFacts {
            model: MODEL,
            phase: Phase::Prefill,
            priority: -100,
            ..RequestFacts::default()
        },
        constraints: Constraints {
            stalled: &[0],
            ..Constraints::default()
        },
    };
    let mut placed = EncodePlaced::new();
    tokio::time::advance(Duration::from_millis(1)).await;
    let clear = snap(0);
    let _ = lists2.decide(
        engine,
        Some(&clear),
        now(),
        &mut masked,
        EncodeItems {
            keys: &KEYS,
            ..EncodeItems::default()
        },
        &mut placed,
    );
    assert!(
        pool_asked(engine, &enc2, LoadLimits::ENCODERS),
        "masked EPD must still register the fresh encoder list"
    );
    let turn = engine.turn(ticket);
    tokio::pin!(turn);
    tokio::select! {
        biased;
        turn = &mut turn => {
            panic!("masked EPD woke held pair {turn:?} before fresh decode registered");
        }
        () = tokio::task::yield_now() => {}
    }

    drop(pop_decode2);
    let enc3 = PublishedList::new(Arc::from([Arc::clone(&encoder)]));
    let lists3 = epd_lists(&prefill2, &empty_decode, &enc3, &classes);
    let mut masked2 = Request {
        id: b"",
        facts: RequestFacts {
            model: MODEL,
            phase: Phase::Prefill,
            priority: -100,
            ..RequestFacts::default()
        },
        constraints: Constraints {
            stalled: &[0],
            ..Constraints::default()
        },
    };
    let _ = lists3.decide(
        engine,
        Some(&clear),
        now(),
        &mut masked2,
        EncodeItems::default(),
        &mut placed,
    );
    tokio::select! {
        biased;
        turn = &mut turn => assert_eq!(turn, Turn::Now),
        () = tokio::task::yield_now() => {
            panic!("truly empty decode pool must wake held pair immediately");
        }
    }
    let retry = request(
        -100,
        0,
        Some(ticket),
        WorkerLists::Encode(epd_lists(&prefill2, &empty_decode, &enc3, &classes)),
    );
    assert!(
        matches!(
            engine.place(&retry),
            Err(Unplaced::Shed {
                reason: ShedReason::NoEndpoints,
                ..
            })
        ),
        "woken pair retries into NoEndpoints"
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn text_only_epd_registers_encoders_on_queue_full_and_skips_on_rate_limit() {
    let mut document = epd_stock();
    let mut other = document.bindings[0].clone();
    "model-b".clone_into(&mut other.matcher.model);
    let Some(ProfileNames::Sides(sides)) = &mut other.profile else {
        panic!("expected sides profile");
    };
    for (side, live) in sides {
        let copy = format!("{side}-model-b");
        let profile = document.profiles[&*live].clone();
        document.profiles.insert(copy.clone(), profile);
        *live = copy;
    }
    other.admission = Some("batch_b".to_owned());
    document.bindings.insert(0, other);

    let load_limits = json!({
        "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
        "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
    });
    let batch_a: Admission = serde_json::from_value(json!({
        "load_limits": load_limits,
        "rate_limits": [{ "by": "admission", "requests_per_minute": 3, "mode": "enforce" }],
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 1, "timeout_ms": 1000 }],
        },
    }))
    .expect("batch_a admission");
    let batch_b: Admission = serde_json::from_value(json!({
        "load_limits": load_limits,
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    }))
    .expect("batch_b admission");
    document.generation = 1;
    document.admissions.insert("batch_a".to_owned(), batch_a);
    document.admissions.insert("batch_b".to_owned(), batch_b);
    document.bindings[1].admission = Some("batch_a".to_owned());

    let engine = hosted(&document);
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);

    let pa = make_worker("http://qfull-pa:8000", WorkerType::Prefill);
    let da = make_worker("http://qfull-da:8000", WorkerType::Decode);
    let ea = make_worker("http://qfull-ea:8000", WorkerType::Regular);
    let pb = make_worker("http://qfull-pb:8000", WorkerType::Prefill);
    let db = make_worker("http://qfull-db:8000", WorkerType::Decode);
    let eb = make_worker("http://qfull-eb:8000", WorkerType::Regular);

    let pa_list = PublishedList::new(Arc::from([Arc::clone(&pa)]));
    let da_list = PublishedList::new(Arc::from([Arc::clone(&da)]));
    let ea1 = PublishedList::new(Arc::from([Arc::clone(&ea)]));

    let pb_list = PublishedList::new(Arc::from([Arc::clone(&pb)]));
    let db_empty = PublishedList::new(Arc::from([]));
    let db_pop = PublishedList::new(Arc::from([Arc::clone(&db)]));
    let eb1 = PublishedList::new(Arc::from([Arc::clone(&eb)]));

    let req_b_empty = PlaceRequest {
        priority: 0,
        ..PlaceRequest::of(
            "model-b",
            WorkerLists::Encode(epd_lists(&pb_list, &db_empty, &eb1, &classes)),
        )
    };
    let _ = engine.place(&req_b_empty);

    let req_b1 = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of(
            "model-b",
            WorkerLists::Encode(epd_lists(&pb_list, &db_pop, &eb1, &classes)),
        )
    };
    let _pb1 = engine.place(&req_b1).expect("fills model-b prefill");

    let req_b2 = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of(
            "model-b",
            WorkerLists::Encode(epd_lists(&pb_list, &db_pop, &eb1, &classes)),
        )
    };
    let Err(Unplaced::Held(ticket_b)) = engine.place(&req_b2) else {
        panic!("model-b request must wait");
    };

    let req_a1 = request(
        -100,
        0,
        None,
        WorkerLists::Encode(epd_lists(&pa_list, &da_list, &ea1, &classes)),
    );
    let _pa1 = engine.place(&req_a1).expect("fills model-a prefill");

    let req_a2 = request(
        -100,
        0,
        None,
        WorkerLists::Encode(epd_lists(&pa_list, &da_list, &ea1, &classes)),
    );
    let Err(Unplaced::Held(_ticket_a)) = engine.place(&req_a2) else {
        panic!("model-a 1-slot queue must fill");
    };

    drop(db_pop);

    let ea2 = PublishedList::new(Arc::from([Arc::clone(&ea)]));
    let req_a_full = request(
        -100,
        0,
        None,
        WorkerLists::Encode(epd_lists(&pa_list, &da_list, &ea2, &classes)),
    );
    assert!(
        matches!(
            engine.place(&req_a_full),
            Err(Unplaced::Shed {
                reason: ShedReason::FlowLimit,
                emptied_by,
                ..
            }) if emptied_by == ADMISSION
        ),
        "queue-full text-only EPD must shed ADMISSION"
    );
    assert!(
        pool_asked(engine, &ea2, LoadLimits::ENCODERS),
        "queue-full text-only EPD must still register fresh encoders"
    );
    tokio::select! {
        biased;
        turn = engine.turn(ticket_b) => assert_eq!(turn, Turn::Now),
        () = tokio::task::yield_now() => {
            panic!("queue-full text-only EPD encoder join must wake model-b's empty pool");
        }
    }

    let ea3 = PublishedList::new(Arc::from([Arc::clone(&ea)]));
    let req_rate_limited = request(
        -100,
        0,
        None,
        WorkerLists::Encode(epd_lists(&pa_list, &da_list, &ea3, &classes)),
    );
    assert!(
        matches!(
            engine.place(&req_rate_limited),
            Err(Unplaced::Shed {
                reason: ShedReason::FlowLimit,
                emptied_by,
                ..
            }) if emptied_by == ADMISSION_LIMIT
        ),
        "4th model-a request must hit 3-rpm rate limit"
    );
    assert!(
        !list_kept(engine, &ea3),
        "rate-limit refusal must skip encoder list initialization"
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn panicking_retired_encoder_during_saturated_pair_is_caught_without_orphaning_ticket() {
    let load_limits = json!({
        "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
        "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
    });
    let engine = hosted(&holding(epd_stock(), 1, load_limits, 1));
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);

    let prefill = make_worker("http://panic-epd-p0:8000", WorkerType::Prefill);
    let decode = make_worker("http://panic-epd-d0:8000", WorkerType::Decode);
    let outgoing = make_worker("http://panic-epd-e0:8000", WorkerType::Regular);

    let armed = Arc::new(AtomicBool::new(false));
    let fired = Arc::new(AtomicBool::new(false));
    outgoing.set_completion_sink(Some(Arc::new(DropsLoudly {
        armed: Arc::clone(&armed),
        fired: Arc::clone(&fired),
        unwinding: None,
    })));

    let prefill1 = PublishedList::new(Arc::from([Arc::clone(&prefill)]));
    let decode1 = PublishedList::new(Arc::from([Arc::clone(&decode)]));
    let enc1 = PublishedList::new(Arc::from([Arc::clone(&outgoing)]));

    let req1 = request(
        -100,
        0,
        None,
        WorkerLists::Encode(epd_lists(&prefill1, &decode1, &enc1, &classes)),
    );
    let _p1 = engine.place(&req1).expect("fills prefill");

    drop(enc1);
    drop(outgoing);
    armed.store(true, SeqCst);

    let enc2_worker = make_worker("http://panic-epd-e0:8000", WorkerType::Regular);
    let enc2 = PublishedList::new(Arc::from([Arc::clone(&enc2_worker)]));
    let req_place = request(
        -100,
        0,
        None,
        WorkerLists::Encode(epd_lists(&prefill1, &decode1, &enc2, &classes)),
    );
    let res = engine.place(&req_place);
    armed.store(false, SeqCst);
    assert!(
        matches!(res, Err(Unplaced::Refused(DecisionRefused::Faulted))),
        "retired encoder panic on place road must be caught as Faulted: {res:?}"
    );
    assert!(fired.load(SeqCst), "retired encoder destructor must run");

    let probe = request(
        -100,
        0,
        None,
        WorkerLists::Encode(epd_lists(&prefill1, &decode1, &enc2, &classes)),
    );
    let Err(Unplaced::Held(t_probe)) = engine.place(&probe) else {
        panic!("1-slot queue must remain empty after caught encoder drop panic");
    };
    engine.give_up(t_probe, ReleaseReason::ClientGone);

    let armed2 = Arc::new(AtomicBool::new(false));
    let fired2 = Arc::new(AtomicBool::new(false));
    enc2_worker.set_completion_sink(Some(Arc::new(DropsLoudly {
        armed: Arc::clone(&armed2),
        fired: Arc::clone(&fired2),
        unwinding: None,
    })));
    drop(enc2);
    drop(enc2_worker);
    armed2.store(true, SeqCst);

    let enc3 = PublishedList::new(Arc::from([make_worker(
        "http://panic-epd-e0:8000",
        WorkerType::Regular,
    )]));
    let asks = EncodeAsks {
        model: MODEL,
        priority: -100,
        prompt_tokens: 0,
        lists: epd_lists(&prefill1, &decode1, &enc3, &classes),
        loads: None,
    };
    let mut placed = EncodePlaced::new();
    let decided = engine.decide_encode_at(&asks, EncodeItems::default(), &mut placed, Instant::now);
    armed2.store(false, SeqCst);
    assert!(
        matches!(decided, Err(DecisionRefused::Faulted)),
        "retired encoder panic on decide_encode_at must be caught as Faulted: {decided:?}"
    );
    assert!(
        fired2.load(SeqCst),
        "second retired encoder destructor must run"
    );

    let probe2 = request(
        -100,
        0,
        None,
        WorkerLists::Encode(epd_lists(&prefill1, &decode1, &enc3, &classes)),
    );
    assert!(
        matches!(engine.place(&probe2), Err(Unplaced::Held(_))),
        "decide_encode_at panic must not orphan a ticket in the 1-slot queue"
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn three_list_epd_replacement_runs_single_wake_pass_for_best_fit_and_first_fit() {
    for order in ["best-fit", "first-fit"] {
        let mut document = epd_stock();
        let written = json!({
            "load_limits": {
                "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.tokens" }] }],
                "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
                "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
            },
            "scheduler": {
                "mode": "enforce",
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [{
                    "priority": -1,
                    "size": 8,
                    "timeout_ms": 1000,
                    "starvation_threshold_ms": 500,
                    "order": order,
                }],
            },
        });
        let admission: Admission = serde_json::from_value(written).expect("admission");
        document.generation = 1;
        document.admissions.insert("batch".to_owned(), admission);
        document.bindings[0].admission = Some("batch".to_owned());

        let engine = hosted(&document);
        let classes = PartnerClasses::number(1, [&[0_u32][..]]);
        let p = make_worker("http://fit-p0:8000", WorkerType::Prefill);
        let d = make_worker("http://fit-d0:8000", WorkerType::Decode);
        let e = make_worker("http://fit-e0:8000", WorkerType::Regular);

        let p1 = PublishedList::new(Arc::from([Arc::clone(&p)]));
        let d1 = PublishedList::new(Arc::from([Arc::clone(&d)]));
        let e1 = PublishedList::new(Arc::from([Arc::clone(&e)]));

        let toks_60 = [1_u32; 60];
        let toks_40 = [1_u32; 40];
        let toks_50 = [1_u32; 50];
        let req1 = PlaceRequest {
            priority: -100,
            prompt: Prompt {
                tokens: Some(&toks_60),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(
                MODEL,
                WorkerLists::Encode(epd_lists(&p1, &d1, &e1, &classes)),
            )
        };
        let _stays = engine.place(&req1).expect("takes 60/100 tokens");

        let req_fill = PlaceRequest {
            priority: -100,
            prompt: Prompt {
                tokens: Some(&toks_40),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(
                MODEL,
                WorkerLists::Encode(epd_lists(&p1, &d1, &e1, &classes)),
            )
        };
        let ends = engine.place(&req_fill).expect("fills 100/100 tokens");

        let req2 = PlaceRequest {
            priority: -100,
            prompt: Prompt {
                tokens: Some(&toks_50),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(
                MODEL,
                WorkerLists::Encode(epd_lists(&p1, &d1, &e1, &classes)),
            )
        };
        let Err(Unplaced::Held(t_wait)) = engine.place(&req2) else {
            panic!("{order}: 50-token request must wait behind 100/100");
        };
        drop(ends);

        let p2 = PublishedList::new(Arc::from([Arc::clone(&p)]));
        let d2 = PublishedList::new(Arc::from([Arc::clone(&d)]));
        let e2 = PublishedList::new(Arc::from([Arc::clone(&e)]));
        let entries = Arc::new(AtomicUsize::new(0));
        arm_file_counter(&entries);
        let req_place = PlaceRequest {
            priority: 0,
            ..PlaceRequest::of(
                MODEL,
                WorkerLists::Encode(epd_lists(&p2, &d2, &e2, &classes)),
            )
        };
        let kept = engine.place(&req_place);
        disarm_file_counter();
        let kept = kept.expect("text-only place across 3 fresh lists must succeed");
        drop(kept);
        assert_eq!(
            entries.load(SeqCst),
            1,
            "{order}: text-only place across 3 fresh lists must run 1 wake pass"
        );
        assert!(pool_asked(engine, &e2, LoadLimits::ENCODERS));

        let p3 = PublishedList::new(Arc::from([Arc::clone(&p)]));
        let d3 = PublishedList::new(Arc::from([Arc::clone(&d)]));
        let e3 = PublishedList::new(Arc::from([Arc::clone(&e)]));
        entries.store(0, SeqCst);
        arm_file_counter(&entries);
        let req_held = PlaceRequest {
            priority: -100,
            prompt: Prompt {
                tokens: Some(&toks_50),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(
                MODEL,
                WorkerLists::Encode(epd_lists(&p3, &d3, &e3, &classes)),
            )
        };
        let held = engine.place(&req_held);
        disarm_file_counter();
        assert!(matches!(held, Err(Unplaced::Held(_))));
        assert_eq!(
            entries.load(SeqCst),
            2,
            "{order}: held text-only place across 3 fresh lists must run 1 wake pass + 1 admit"
        );
        assert!(pool_asked(engine, &e3, LoadLimits::ENCODERS));

        let p4 = PublishedList::new(Arc::from([Arc::clone(&p)]));
        let d4 = PublishedList::new(Arc::from([Arc::clone(&d)]));
        let e4 = PublishedList::new(Arc::from([Arc::clone(&e)]));
        entries.store(0, SeqCst);
        arm_file_counter(&entries);
        let asks = EncodeAsks {
            model: MODEL,
            priority: 0,
            prompt_tokens: 0,
            lists: epd_lists(&p4, &d4, &e4, &classes),
            loads: None,
        };
        let mut placed = EncodePlaced::new();
        let now = Instant::now();
        let outcome = engine.decide_encode_at(&asks, EncodeItems::default(), &mut placed, || now);
        disarm_file_counter();
        let (decided, later) = outcome.expect("decide_encode_at across 3 fresh lists must succeed");
        assert!(
            matches!(decided.decision, Decision::Pick(_)),
            "{order}: decide_encode_at must pick: {:?}",
            decided.decision
        );
        let guard = DecisionGuard::holding(engine, GatewayId::LOCAL, decided, later, now);
        drop(guard);
        assert_eq!(
            entries.load(SeqCst),
            1,
            "{order}: decide_encode_at across 3 fresh lists must run 1 wake pass"
        );
        assert!(pool_asked(engine, &e4, LoadLimits::ENCODERS));

        tokio::select! {
            biased;
            turn = engine.turn(t_wait) => {
                panic!("{order}: waiting ticket must not turn while prefill stays 60/100: {turn:?}");
            }
            () = tokio::task::yield_now() => {}
        }
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn first_fit_epd_with_overlapping_empty_decode_keeps_held_pair_waiting() {
    let mut document = epd_stock();
    let written = json!({
        "load_limits": {
            "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.tokens" }] }],
            "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
            "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
        },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{
                "priority": -1,
                "size": 8,
                "timeout_ms": 1000,
                "starvation_threshold_ms": 500,
                "order": "first-fit",
            }],
        },
    });
    let admission: Admission = serde_json::from_value(written).expect("admission");
    document.generation = 1;
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());

    let engine = hosted(&document);
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let p = make_worker("http://ff-overlap-p0:8000", WorkerType::Prefill);
    let d = make_worker("http://ff-overlap-d0:8000", WorkerType::Decode);
    let e = make_worker("http://ff-overlap-e0:8000", WorkerType::Regular);

    let p1 = PublishedList::new(Arc::from([Arc::clone(&p)]));
    let d_empty = PublishedList::new(Arc::from([]));
    let d_pop1 = PublishedList::new(Arc::from([Arc::clone(&d)]));
    let e1 = PublishedList::new(Arc::from([Arc::clone(&e)]));

    let _ = engine.place(&request(
        0,
        0,
        None,
        WorkerLists::Encode(epd_lists(&p1, &d_empty, &e1, &classes)),
    ));

    let toks_60 = [1_u32; 60];
    let toks_40 = [1_u32; 40];
    let toks_50 = [1_u32; 50];
    let _stays = engine
        .place(&PlaceRequest {
            priority: -100,
            prompt: Prompt {
                tokens: Some(&toks_60),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(
                MODEL,
                WorkerLists::Encode(epd_lists(&p1, &d_pop1, &e1, &classes)),
            )
        })
        .expect("takes 60/100 tokens");
    let ends = engine
        .place(&PlaceRequest {
            priority: -100,
            prompt: Prompt {
                tokens: Some(&toks_40),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(
                MODEL,
                WorkerLists::Encode(epd_lists(&p1, &d_pop1, &e1, &classes)),
            )
        })
        .expect("fills 100/100 tokens");

    let Err(Unplaced::Held(t_wait)) = engine.place(&PlaceRequest {
        priority: -100,
        prompt: Prompt {
            tokens: Some(&toks_50),
            ..Prompt::NONE
        },
        ..PlaceRequest::of(
            MODEL,
            WorkerLists::Encode(epd_lists(&p1, &d_pop1, &e1, &classes)),
        )
    }) else {
        panic!("50-token request must wait");
    };
    drop(ends);

    drop(d_pop1);

    let d_pop2 = PublishedList::new(Arc::from([Arc::clone(&d)]));
    let e2 = PublishedList::new(Arc::from([Arc::clone(&e)]));
    let _ = engine.place(&request(
        0,
        0,
        None,
        WorkerLists::Encode(epd_lists(&p1, &d_pop2, &e2, &classes)),
    ));
    assert!(pool_asked(engine, &e2, LoadLimits::ENCODERS));
    tokio::select! {
        biased;
        turn = engine.turn(t_wait) => {
            panic!("first-fit text-only EPD woke held pair {turn:?} before decode registered");
        }
        () = tokio::task::yield_now() => {}
    }
}

#[test]
fn sized_epd_rate_limit_refusal_skips_worker_registration() {
    let mut document =
        PolicySpec::epd_presets("round_robin", "cache_aware", "round_robin").expect("epd presets");
    let written = json!({
        "load_limits": {
            "prefill": [{ "limit": 8192, "metrics": [{ "name": "sent.uncached_tokens" }] }],
            "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
            "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
        },
        "rate_limits": [{ "by": "admission", "requests_per_minute": 1, "mode": "enforce" }],
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    });
    let admission: Admission = serde_json::from_value(written).expect("admission");
    document.generation = 1;
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());

    let engine = hosted(&document);
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let p = make_worker("http://sized-rl-p0:8000", WorkerType::Prefill);
    let d = make_worker("http://sized-rl-d0:8000", WorkerType::Decode);
    let e = make_worker("http://sized-rl-e0:8000", WorkerType::Regular);

    let p1 = PublishedList::new(Arc::from([Arc::clone(&p)]));
    let d1 = PublishedList::new(Arc::from([Arc::clone(&d)]));
    let e1 = PublishedList::new(Arc::from([Arc::clone(&e)]));
    let _p1 = engine
        .place(&request(
            0,
            0,
            None,
            WorkerLists::Encode(epd_lists(&p1, &d1, &e1, &classes)),
        ))
        .expect("consumes the 1-rpm budget");

    let p2 = PublishedList::new(Arc::from([Arc::clone(&p)]));
    let d2 = PublishedList::new(Arc::from([Arc::clone(&d)]));
    let e2 = PublishedList::new(Arc::from([Arc::clone(&e)]));
    let lists2 = epd_lists(&p2, &d2, &e2, &classes);
    let mut req = Request {
        id: b"",
        facts: RequestFacts {
            model: MODEL,
            phase: Phase::Prefill,
            priority: -100,
            prompt_tokens: 1024,
            ..RequestFacts::default()
        },
        constraints: Constraints::default(),
    };
    let mut placed = EncodePlaced::new();
    let decision = lists2.decide(
        engine,
        None,
        Instant::now(),
        &mut req,
        EncodeItems {
            keys: &KEYS,
            ..EncodeItems::default()
        },
        &mut placed,
    );
    assert!(
        matches!(decision, Decision::Shed(s) if s.emptied_by == ADMISSION_LIMIT),
        "expected ADMISSION_LIMIT shed: {decision:?}"
    );
    assert!(
        !pool_asked(engine, &p2, 0) && !pool_asked(engine, &d2, 1) && !list_kept(engine, &e2),
        "sized EncodeLists::decide rate-limit refusal must skip worker registration and encoder init"
    );

    let p3 = PublishedList::new(Arc::from([Arc::clone(&p)]));
    let d3 = PublishedList::new(Arc::from([Arc::clone(&d)]));
    let e3 = PublishedList::new(Arc::from([Arc::clone(&e)]));
    let asks = EncodeAsks {
        model: MODEL,
        priority: -100,
        prompt_tokens: 1024,
        lists: epd_lists(&p3, &d3, &e3, &classes),
        loads: None,
    };
    let (outcome, _) = engine
        .decide_encode_at(
            &asks,
            EncodeItems {
                keys: &KEYS,
                ..EncodeItems::default()
            },
            &mut placed,
            Instant::now,
        )
        .expect("a decision");
    assert!(
        matches!(outcome.decision, Decision::Shed(s) if s.emptied_by == ADMISSION_LIMIT),
        "expected ADMISSION_LIMIT shed: {:?}",
        outcome.decision
    );
    assert!(
        !pool_asked(engine, &p3, 0) && !pool_asked(engine, &d3, 1) && !list_kept(engine, &e3),
        "sized decide_encode_at rate-limit refusal must skip worker registration and encoder init"
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn concurrent_other_model_join_does_not_wake_mid_batch_pair_unstaffed() {
    let load_limits = json!({
        "prefill": [{
            "limit": 1,
            "metrics": [{ "name": "sent.requests" }, { "name": "load.queued" }],
        }],
        "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
        "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
    });
    let mk_adm = || {
        serde_json::from_value::<Admission>(json!({
            "load_limits": load_limits,
            "scheduler": {
                "mode": "enforce",
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
            },
        }))
        .expect("admission")
    };
    let engine = hosted(&two_model_epd(mk_adm(), mk_adm()));
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);

    let pa_url = "http://conc-pa:8000";
    let pa = make_worker(pa_url, WorkerType::Prefill);
    let da = make_worker("http://conc-da:8000", WorkerType::Decode);
    let ea = make_worker("http://conc-ea:8000", WorkerType::Regular);
    let pb = make_worker("http://conc-pb:8000", WorkerType::Prefill);
    let db = make_worker("http://conc-db:8000", WorkerType::Decode);
    let eb = make_worker("http://conc-eb:8000", WorkerType::Regular);

    let snap = LoadSnapshot::from_loads_for_test(vec![
        (pa_url.to_owned(), one_rank_load_reqs_only(5, 0.0, 0.0)),
        (
            "http://conc-ea:8000".to_owned(),
            one_rank_load_reqs_only(0, 0.0, 0.0),
        ),
        (
            "http://conc-pb:8000".to_owned(),
            one_rank_load_reqs_only(0, 0.0, 0.0),
        ),
        (
            "http://conc-eb:8000".to_owned(),
            one_rank_load_reqs_only(0, 0.0, 0.0),
        ),
    ]);
    engine.admitted_loads(&snap, Instant::now());

    let pa1 = PublishedList::new(Arc::from([Arc::clone(&pa)]));
    let da_empty = PublishedList::new(Arc::from([]));
    let da_pop1 = PublishedList::new(Arc::from([Arc::clone(&da)]));
    let ea1 = PublishedList::new(Arc::from([Arc::clone(&ea)]));
    let pb1 = PublishedList::new(Arc::from([Arc::clone(&pb)]));
    let db1 = PublishedList::new(Arc::from([Arc::clone(&db)]));
    let eb1 = PublishedList::new(Arc::from([Arc::clone(&eb)]));

    let _ = engine.place(&request(
        0,
        0,
        None,
        WorkerLists::Encode(epd_lists(&pa1, &da_empty, &ea1, &classes)),
    ));
    let _pa_init = engine
        .place(&request(
            0,
            0,
            None,
            WorkerLists::Encode(epd_lists(&pa1, &da_pop1, &ea1, &classes)),
        ))
        .expect("registers model-a populated decode");
    let Err(Unplaced::Held(ticket_a)) = engine.place(&request(
        -100,
        0,
        None,
        WorkerLists::Encode(epd_lists(&pa1, &da_pop1, &ea1, &classes)),
    )) else {
        panic!("model-a ticket must wait while prefill is overloaded");
    };
    let turn_a = engine.turn(ticket_a);
    tokio::pin!(turn_a);
    tokio::select! {
        biased;
        turn = &mut turn_a => panic!("model-a ticket turned early: {turn:?}"),
        () = tokio::task::yield_now() => {}
    }

    let _pb_init = engine
        .place(&PlaceRequest {
            priority: 0,
            ..PlaceRequest::of(
                "model-b",
                WorkerLists::Encode(epd_lists(&pb1, &db1, &eb1, &classes)),
            )
        })
        .expect("registers model-b");

    let pa2 = PublishedList::new(Arc::from([make_worker(pa_url, WorkerType::Prefill)]));
    let da_pop2 = PublishedList::new(Arc::from([make_worker(
        "http://conc-da:8000",
        WorkerType::Decode,
    )]));
    let ea2 = PublishedList::new(Arc::from([Arc::clone(&ea)]));
    let pb2 = PublishedList::new(Arc::from([Arc::clone(&pb)]));
    let db1_b = PublishedList::new(Arc::from([Arc::clone(&db), Arc::clone(&da)]));
    let eb1_b = PublishedList::new(Arc::from([Arc::clone(&eb)]));
    let classes_b_prime = PartnerClasses::number(1, [&[0_u32, 1][..]]);
    let _pb_prime = engine
        .place(&PlaceRequest {
            priority: 0,
            ..PlaceRequest::of(
                "model-b",
                WorkerLists::Encode(epd_lists(&pb1, &db1_b, &eb1_b, &classes_b_prime)),
            )
        })
        .expect("caches model-b decode and encoder lists");

    let (tx_a_between, rx_a_between) = mpsc::channel();
    let (tx_b_entering, rx_b_entering) = mpsc::channel();
    let (tx_b_done, rx_b_done) = mpsc::channel();

    let b_thread = thread::spawn(move || {
        rx_a_between
            .recv_timeout(Duration::from_secs(1))
            .expect("A should pause between pool 0 and pool 1");
        assert!(
            engine
                .document
                .load()
                .spec
                .engine()
                .admitted()
                .expect("admitted")
                .is_locked(),
            "A must still hold kept between pool 0 and pool 1"
        );
        let classes_b = PartnerClasses::number(1, [&[0_u32, 1][..]]);
        let req_b = PlaceRequest {
            priority: 0,
            ..PlaceRequest::of(
                "model-b",
                WorkerLists::Encode(epd_lists(&pb2, &db1_b, &eb1_b, &classes_b)),
            )
        };
        tx_b_entering.send(()).expect("signal A before parking");
        let placed = engine.place(&req_b);
        let _ = tx_b_done.send(());
        assert!(
            placed.is_ok(),
            "concurrent model-b join must succeed: {placed:?}"
        );
        assert!(pool_asked(engine, &pb2, 0));
    });

    drop(da_pop1);
    admission::on_between_pools(move |pool| {
        assert_eq!(pool, 0, "hook must fire right after pool 0 joins");
        tx_a_between.send(()).expect("wake B between pool 0 and 1");
        rx_b_entering
            .recv_timeout(Duration::from_secs(1))
            .expect("B should probe and enter place");
        assert!(
            matches!(
                rx_b_done.recv_timeout(Duration::from_millis(20)),
                Err(mpsc::RecvTimeoutError::Timeout)
            ),
            "B must remain blocked on kept until A finishes pool 1"
        );
    });

    let placed_a = engine.place(&request(
        0,
        0,
        None,
        WorkerLists::Encode(epd_lists(&pa2, &da_pop2, &ea2, &classes)),
    ));
    admission::on_between_pools(|_| {});
    b_thread.join().expect("model-b thread finished");
    assert!(
        placed_a.is_ok(),
        "model-a replacement join must succeed: {placed_a:?}"
    );
    tokio::select! {
        biased;
        turn = &mut turn_a => {
            panic!("concurrent model-b join woke mid-batch model-a ticket {turn:?}");
        }
        () = tokio::task::yield_now() => {}
    }

    drop(da_pop2);
    let ea3 = PublishedList::new(Arc::from([Arc::clone(&ea)]));
    let _ = engine.place(&request(
        0,
        0,
        None,
        WorkerLists::Encode(epd_lists(&pa2, &da_empty, &ea3, &classes)),
    ));
    tokio::select! {
        biased;
        turn = &mut turn_a => assert_eq!(turn, Turn::Now),
        () = tokio::task::yield_now() => {
            panic!("truly empty decode pool must wake held model-a ticket");
        }
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn panic_in_later_pool_rebind_still_flushes_earlier_pool_wake() {
    let load_limits = json!({
        "prefill": [{
            "limit": 4,
            "metrics": [{ "name": "sent.requests" }, { "name": "load.queued" }],
        }],
        "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
        "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
    });
    let engine = hosted(&holding(epd_stock(), 1, load_limits, 8));
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let p_url = "http://unwind-rebind-p0:8000";
    let d_url = "http://unwind-rebind-d0:8000";
    let e_url = "http://unwind-rebind-e0:8000";
    let p1_w = make_worker(p_url, WorkerType::Prefill);
    let d1_w = make_worker(d_url, WorkerType::Decode);
    let e_w = make_worker(e_url, WorkerType::Regular);

    let snap = |prefill_queued: i32| {
        LoadSnapshot::from_loads_for_test(vec![
            (
                p_url.to_owned(),
                one_rank_load_reqs_only(prefill_queued, 0.0, 0.0),
            ),
            (e_url.to_owned(), one_rank_load_reqs_only(0, 0.0, 0.0)),
        ])
    };
    let now = || tokio::time::Instant::now().into_std();
    engine.admitted_loads(&snap(9), now());

    let p1 = PublishedList::new(Arc::from([Arc::clone(&p1_w)]));
    let d1 = PublishedList::new(Arc::from([Arc::clone(&d1_w)]));
    let e1 = PublishedList::new(Arc::from([Arc::clone(&e_w)]));
    let _init = engine
        .place(&request(
            0,
            0,
            None,
            WorkerLists::Encode(epd_lists(&p1, &d1, &e1, &classes)),
        ))
        .expect("registers initial lists");
    let Err(Unplaced::Held(ticket)) = engine.place(&request(
        -100,
        0,
        None,
        WorkerLists::Encode(epd_lists(&p1, &d1, &e1, &classes)),
    )) else {
        panic!("ticket must wait while prefill is overloaded");
    };
    let turn = engine.turn(ticket);
    tokio::pin!(turn);
    tokio::select! {
        biased;
        turn = &mut turn => panic!("ticket turned before overload cleared: {turn:?}"),
        () = tokio::task::yield_now() => {}
    }

    let p2 = PublishedList::new(Arc::from([Arc::clone(&p1_w)]));
    let d2 = PublishedList::new(Arc::from([make_worker(d_url, WorkerType::Decode)]));
    let e2 = PublishedList::new(Arc::from([Arc::clone(&e_w)]));
    tokio::time::advance(Duration::from_millis(1)).await;
    let asks = EncodeAsks {
        model: MODEL,
        priority: 0,
        prompt_tokens: 0,
        lists: epd_lists(&p2, &d2, &e2, &classes),
        loads: Some(snap(0)),
    };
    let decode_panicked = arm_rebind_panic_on(d_url.to_owned());
    let mut placed = EncodePlaced::new();
    let res = engine.decide_encode_at(&asks, EncodeItems::default(), &mut placed, now);
    admission::on_rebind(|_| {});
    assert!(
        decode_panicked.load(SeqCst),
        "decode rebind panic hook must fire"
    );
    assert!(
        matches!(res, Err(DecisionRefused::Faulted)),
        "decode rebind panic must surface as Faulted: {res:?}"
    );
    tokio::select! {
        biased;
        turn = &mut turn => assert_eq!(turn, Turn::Now),
        () = tokio::task::yield_now() => {
            panic!("pool 0 reopen wake was lost when pool 1 panicked during rebind");
        }
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn panic_in_restate_still_flushes_other_worker_reopen_wake() {
    let load_limits = json!({
        "prefill": [{
            "limit": 4,
            "metrics": [{ "name": "sent.requests" }, { "name": "load.queued" }],
        }],
        "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
        "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
    });
    let engine = hosted(&holding(epd_stock(), 1, load_limits, 8));
    let classes = PartnerClasses::number(1, [&[0_u32][..], &[0_u32][..]]);
    let p0_url = "http://unwind-restate-p0:8000";
    let p1_url = "http://unwind-restate-p1:8000";
    let d0_url = "http://unwind-restate-d0:8000";
    let e0_url = "http://unwind-restate-e0:8000";
    let p0 = make_worker(p0_url, WorkerType::Prefill);
    let p1_w = make_worker(p1_url, WorkerType::Prefill);
    let d0 = make_worker(d0_url, WorkerType::Decode);
    let e0 = make_worker(e0_url, WorkerType::Regular);

    let snap = |prefill_queued: i32| {
        LoadSnapshot::from_loads_for_test(vec![
            (
                p0_url.to_owned(),
                one_rank_load_reqs_only(prefill_queued, 0.0, 0.0),
            ),
            (
                p1_url.to_owned(),
                one_rank_load_reqs_only(prefill_queued, 0.0, 0.0),
            ),
            (e0_url.to_owned(), one_rank_load_reqs_only(0, 0.0, 0.0)),
        ])
    };
    let now = || tokio::time::Instant::now().into_std();
    engine.admitted_loads(&snap(9), now());

    let p_list1 = PublishedList::new(Arc::from([Arc::clone(&p0), Arc::clone(&p1_w)]));
    let d_list1 = PublishedList::new(Arc::from([Arc::clone(&d0)]));
    let e_list1 = PublishedList::new(Arc::from([Arc::clone(&e0)]));
    let _init = engine
        .place(&request(
            0,
            0,
            None,
            WorkerLists::Encode(epd_lists(&p_list1, &d_list1, &e_list1, &classes)),
        ))
        .expect("registers initial lists");
    let Err(Unplaced::Held(ticket)) = engine.place(&request(
        -100,
        0,
        None,
        WorkerLists::Encode(epd_lists(&p_list1, &d_list1, &e_list1, &classes)),
    )) else {
        panic!("ticket must wait while both prefill workers are overloaded");
    };
    let turn = engine.turn(ticket);
    tokio::pin!(turn);
    tokio::select! {
        biased;
        turn = &mut turn => panic!("ticket turned before overload cleared: {turn:?}"),
        () = tokio::task::yield_now() => {}
    }

    let p_list2 = PublishedList::new(Arc::from([Arc::clone(&p0), Arc::clone(&p1_w)]));
    let d_list2 = PublishedList::new(Arc::from([Arc::clone(&d0)]));
    let e_list2 = PublishedList::new(Arc::from([Arc::clone(&e0)]));
    tokio::time::advance(Duration::from_millis(1)).await;
    let asks = EncodeAsks {
        model: MODEL,
        priority: 0,
        prompt_tokens: 0,
        lists: epd_lists(&p_list2, &d_list2, &e_list2, &classes),
        loads: Some(snap(0)),
    };
    admission::at_the_put_out_look(|| panic!("simulated routing_state panic"));
    let mut placed = EncodePlaced::new();
    let res = engine.decide_encode_at(&asks, EncodeItems::default(), &mut placed, now);
    admission::at_the_put_out_look(|| {});
    assert!(
        matches!(res, Err(DecisionRefused::Faulted)),
        "restate panic must surface as Faulted: {res:?}"
    );
    tokio::select! {
        biased;
        turn = &mut turn => assert_eq!(turn, Turn::Now),
        () = tokio::task::yield_now() => {
            panic!("reopen wake was lost when another worker panicked during restate");
        }
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn routing_state_panic_on_other_worker_during_fresh_epd_join_counts_upkeep_and_wakes_immediately(
) {
    let load_limits = json!({
        "prefill": [{
            "limit": 4,
            "metrics": [{ "name": "sent.requests" }, { "name": "load.queued" }],
        }],
        "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
        "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
    });
    for panicker in [0_usize, 1] {
        let other = 1 - panicker;
        let engine = hosted(&holding(epd_stock(), 1, load_limits.clone(), 8));
        let classes2 = PartnerClasses::number(1, [&[0_u32][..], &[0_u32][..]]);
        let classes1 = PartnerClasses::number(1, [&[0_u32][..]]);
        let urls = ["http://rs-panic-p0:8000", "http://rs-panic-p1:8000"];
        let d0_url = "http://rs-panic-d0:8000";
        let e0_url = "http://rs-panic-e0:8000";
        let masks = [Arc::new(AtomicU8::new(0)), Arc::new(AtomicU8::new(0))];
        let prefills = [
            panicking_reads(
                make_worker(urls[0], WorkerType::Prefill),
                Arc::clone(&masks[0]),
            ),
            panicking_reads(
                make_worker(urls[1], WorkerType::Prefill),
                Arc::clone(&masks[1]),
            ),
        ];
        let d0 = make_worker(d0_url, WorkerType::Decode);
        let e0 = make_worker(e0_url, WorkerType::Regular);

        let snap = |p0_q: i32, p1_q: i32| {
            LoadSnapshot::from_loads_for_test(vec![
                (urls[0].to_owned(), one_rank_load_reqs_only(p0_q, 0.0, 0.0)),
                (urls[1].to_owned(), one_rank_load_reqs_only(p1_q, 0.0, 0.0)),
                (e0_url.to_owned(), one_rank_load_reqs_only(0, 0.0, 0.0)),
            ])
        };
        let now = || tokio::time::Instant::now().into_std();
        engine.admitted_loads(&snap(9, 9), now());

        let p_list1 = PublishedList::new(Arc::from([
            Arc::clone(&prefills[0]),
            Arc::clone(&prefills[1]),
        ]));
        let d_list1 = PublishedList::new(Arc::from([Arc::clone(&d0)]));
        let e_list1 = PublishedList::new(Arc::from([Arc::clone(&e0)]));
        let _init = engine
            .place(&request(
                0,
                0,
                None,
                WorkerLists::Encode(epd_lists(&p_list1, &d_list1, &e_list1, &classes2)),
            ))
            .expect("registers initial lists");
        let Err(Unplaced::Held(ticket)) = engine.place(&request(
            -100,
            0,
            None,
            WorkerLists::Encode(epd_lists(&p_list1, &d_list1, &e_list1, &classes2)),
        )) else {
            panic!("ticket must wait while both prefill workers are overloaded");
        };
        let turn = engine.turn(ticket);
        tokio::pin!(turn);
        tokio::select! {
            biased;
            turn = &mut turn => panic!("ticket turned before overload cleared: {turn:?}"),
            () = tokio::task::yield_now() => {}
        }

        let p_list2 = PublishedList::new(Arc::from([Arc::clone(&prefills[other])]));
        let d_list2 = PublishedList::new(Arc::from([Arc::clone(&d0)]));
        let e_list2 = PublishedList::new(Arc::from([Arc::clone(&e0)]));
        tokio::time::advance(Duration::from_millis(1)).await;
        let idle = if other == 0 { snap(0, 9) } else { snap(9, 0) };
        let asks = EncodeAsks {
            model: MODEL,
            priority: 0,
            prompt_tokens: 0,
            lists: epd_lists(&p_list2, &d_list2, &e_list2, &classes1),
            loads: Some(idle),
        };
        let decided_at = now();
        masks[panicker].store(PANIC_ROUTING_STATE, SeqCst);
        let mut placed = EncodePlaced::new();
        let (decided, later) = engine
            .decide_encode_at(&asks, EncodeItems::default(), &mut placed, || decided_at)
            .expect("fresh EPD join isolates routing_state panic on other registered worker");
        assert!(
            matches!(decided.decision, Decision::Pick(_)),
            "panicker={panicker}: fresh EPD join must pick: {:?}",
            decided.decision
        );
        let guard = DecisionGuard::holding(engine, GatewayId::LOCAL, decided, later, decided_at);
        assert_eq!(
            engine.upkeep_faults(),
            1,
            "panicker={panicker}: routing_state panic must count one upkeep fault"
        );
        assert_eq!(
            engine.faults(),
            0,
            "panicker={panicker}: routing_state panic must record no decision fault"
        );
        assert!(pool_asked(engine, &p_list2, 0));
        assert!(pool_asked(engine, &d_list2, 1));
        assert!(pool_asked(engine, &e_list2, LoadLimits::ENCODERS));
        tokio::select! {
            biased;
            turn = &mut turn => assert_eq!(turn, Turn::Now),
            () = tokio::task::yield_now() => {
                panic!("panicker={panicker}: reopen wake was lost when another worker panicked in routing_state()");
            }
        }
        drop(guard);
        masks[panicker].store(0, SeqCst);
        engine.give_up(ticket, ReleaseReason::ClientGone);
        drop((p_list1, d_list1, e_list1));
    }
}

#[test]
fn text_only_and_masked_epd_without_encoder_limit_do_not_initialize_encoder_list() {
    let batch_a: Admission = serde_json::from_value(json!({
        "load_limits": {
            "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
        },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    }))
    .expect("batch_a admission");
    let batch_b: Admission = serde_json::from_value(json!({
        "load_limits": {
            "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
            "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
        },
        "rate_limits": [{ "by": "admission", "requests_per_minute": 1, "mode": "enforce" }],
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    }))
    .expect("batch_b admission");
    let engine = hosted(&two_model_epd(batch_a, batch_b));
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let classes2 = PartnerClasses::number(1, [&[0_u32][..], &[0_u32][..]]);

    let pa0 = make_worker("http://lazy-pa0:8000", WorkerType::Prefill);
    let pa1_w = make_worker("http://lazy-pa1:8000", WorkerType::Prefill);
    let da = make_worker("http://lazy-da:8000", WorkerType::Decode);
    let ea = make_worker("http://lazy-ea:8000", WorkerType::Regular);
    let pb = make_worker("http://lazy-pb:8000", WorkerType::Prefill);
    let db = make_worker("http://lazy-db:8000", WorkerType::Decode);
    let eb = make_worker("http://lazy-eb:8000", WorkerType::Regular);

    let pa_list1 = PublishedList::new(Arc::from([Arc::clone(&pa0), Arc::clone(&pa1_w)]));
    let da_list1 = PublishedList::new(Arc::from([Arc::clone(&da)]));
    let ea_list1 = PublishedList::new(Arc::from([Arc::clone(&ea)]));
    let _p1 = engine
        .place(&request(
            -100,
            0,
            None,
            WorkerLists::Encode(epd_lists(&pa_list1, &da_list1, &ea_list1, &classes2)),
        ))
        .expect("first text-only place for model without encode limit");
    assert!(
        !list_kept(engine, &ea_list1),
        "first text-only place without encoder load limit must not initialize encoder list"
    );

    let ea_list2 = PublishedList::new(Arc::from([Arc::clone(&ea)]));
    let _p2 = engine
        .place(&request(
            -100,
            0,
            None,
            WorkerLists::Encode(epd_lists(&pa_list1, &da_list1, &ea_list2, &classes2)),
        ))
        .expect("second text-only place for model without encode limit");
    assert!(
        !list_kept(engine, &ea_list2),
        "cached prefill text-only place without encoder load limit must not initialize encoder list"
    );

    let pa_list3 = PublishedList::new(Arc::from([Arc::clone(&pa0), Arc::clone(&pa1_w)]));
    let da_list3 = PublishedList::new(Arc::from([Arc::clone(&da)]));
    let ea_list3 = PublishedList::new(Arc::from([Arc::clone(&ea)]));
    let mut masked = Request {
        id: b"",
        facts: RequestFacts {
            model: MODEL,
            phase: Phase::Prefill,
            priority: -100,
            ..RequestFacts::default()
        },
        constraints: Constraints {
            stalled: &[0],
            ..Constraints::default()
        },
    };
    let mut placed = EncodePlaced::new();
    let masked_decision = epd_lists(&pa_list3, &da_list3, &ea_list3, &classes2).decide(
        engine,
        None,
        Instant::now(),
        &mut masked,
        EncodeItems::default(),
        &mut placed,
    );
    assert!(
        matches!(masked_decision, Decision::Shed(s) if s.emptied_by == "places"),
        "masked EPD without encode limit must decline under places: {masked_decision:?}"
    );
    assert!(
        !list_kept(engine, &ea_list3),
        "masked EPD without encoder load limit must not initialize encoder list"
    );

    let ea_list4 = PublishedList::new(Arc::from([Arc::clone(&ea)]));
    let asks_a = EncodeAsks {
        model: MODEL,
        priority: -100,
        prompt_tokens: 0,
        lists: epd_lists(&pa_list1, &da_list1, &ea_list4, &classes2),
        loads: None,
    };
    let (unleased_decision, _) = engine
        .loaded()
        .decide_without_lease(&asks_a, Instant::now())
        .expect("unleased text-only EPD without encode limit");
    assert!(
        matches!(unleased_decision, Decision::Pick(_)),
        "unleased EPD without encode limit must pick: {unleased_decision:?}"
    );
    assert!(
        !list_kept(engine, &ea_list4),
        "unleased EPD without encoder load limit must not initialize encoder list"
    );

    let pb_list1 = PublishedList::new(Arc::from([Arc::clone(&pb)]));
    let db_list1 = PublishedList::new(Arc::from([Arc::clone(&db)]));
    let eb_list1 = PublishedList::new(Arc::from([Arc::clone(&eb)]));
    let _pb_ok = engine
        .place(&PlaceRequest {
            priority: 0,
            ..PlaceRequest::of(
                "model-b",
                WorkerLists::Encode(epd_lists(&pb_list1, &db_list1, &eb_list1, &classes)),
            )
        })
        .expect("model-b consumes 1-rpm budget and registers encoders");
    assert!(
        pool_asked(engine, &eb_list1, LoadLimits::ENCODERS),
        "model-b with encode limit must register fresh encoder list"
    );

    let eb_list2 = PublishedList::new(Arc::from([Arc::clone(&eb)]));
    let rl_place = engine.place(&PlaceRequest {
        priority: 0,
        ..PlaceRequest::of(
            "model-b",
            WorkerLists::Encode(epd_lists(&pb_list1, &db_list1, &eb_list2, &classes)),
        )
    });
    assert!(
        matches!(
            rl_place,
            Err(Unplaced::Shed {
                reason: ShedReason::FlowLimit,
                emptied_by,
                ..
            }) if emptied_by == ADMISSION_LIMIT
        ),
        "second model-b place must hit rate limit: {rl_place:?}"
    );
    assert!(
        !list_kept(engine, &eb_list2),
        "rate-limited text-only EPD must not initialize fresh encoder list"
    );

    let eb_list3 = PublishedList::new(Arc::from([Arc::clone(&eb)]));
    let mut masked_b = Request {
        id: b"",
        facts: RequestFacts {
            model: "model-b",
            phase: Phase::Prefill,
            priority: 0,
            ..RequestFacts::default()
        },
        constraints: Constraints {
            stalled: &[0],
            ..Constraints::default()
        },
    };
    let rl_masked = epd_lists(&pb_list1, &db_list1, &eb_list3, &classes).decide(
        engine,
        None,
        Instant::now(),
        &mut masked_b,
        EncodeItems::default(),
        &mut placed,
    );
    assert!(
        matches!(rl_masked, Decision::Shed(s) if s.emptied_by == ADMISSION_LIMIT),
        "rate-limited masked EPD must shed ADMISSION_LIMIT: {rl_masked:?}"
    );
    assert!(
        !list_kept(engine, &eb_list3),
        "rate-limited masked EPD must not initialize fresh encoder list"
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn panic_in_later_pool_rebind_contains_retired_prefill_drop_panic_without_abort() {
    let load_limits = json!({
        "prefill": [{
            "limit": 4,
            "metrics": [{ "name": "sent.requests" }, { "name": "load.queued" }],
        }],
        "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
        "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
    });
    let engine = hosted(&holding(epd_stock(), 1, load_limits, 8));
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let p_url = "http://unwind-drop-p0:8000";
    let d_url = "http://unwind-drop-d0:8000";
    let e_url = "http://unwind-drop-e0:8000";
    let p1_w = make_worker(p_url, WorkerType::Prefill);
    let d1_w = make_worker(d_url, WorkerType::Decode);
    let e_w = make_worker(e_url, WorkerType::Regular);

    let armed = Arc::new(AtomicBool::new(false));
    let fired = Arc::new(AtomicBool::new(false));
    let unwinding = Arc::new(AtomicBool::new(false));
    p1_w.set_completion_sink(Some(Arc::new(DropsLoudly {
        armed: Arc::clone(&armed),
        fired: Arc::clone(&fired),
        unwinding: Some(Arc::clone(&unwinding)),
    })));

    let snap = |prefill_queued: i32| {
        LoadSnapshot::from_loads_for_test(vec![
            (
                p_url.to_owned(),
                one_rank_load_reqs_only(prefill_queued, 0.0, 0.0),
            ),
            (e_url.to_owned(), one_rank_load_reqs_only(0, 0.0, 0.0)),
        ])
    };
    let now = || tokio::time::Instant::now().into_std();
    engine.admitted_loads(&snap(9), now());

    let p1 = PublishedList::new(Arc::from([Arc::clone(&p1_w)]));
    let d1 = PublishedList::new(Arc::from([Arc::clone(&d1_w)]));
    let e1 = PublishedList::new(Arc::from([Arc::clone(&e_w)]));
    let init = engine
        .place(&request(
            0,
            0,
            None,
            WorkerLists::Encode(epd_lists(&p1, &d1, &e1, &classes)),
        ))
        .expect("registers initial lists");
    let Err(Unplaced::Held(ticket)) = engine.place(&request(
        -100,
        0,
        None,
        WorkerLists::Encode(epd_lists(&p1, &d1, &e1, &classes)),
    )) else {
        panic!("ticket must wait while prefill is overloaded");
    };
    let turn = engine.turn(ticket);
    tokio::pin!(turn);
    tokio::select! {
        biased;
        turn = &mut turn => panic!("ticket turned before overload cleared: {turn:?}"),
        () = tokio::task::yield_now() => {}
    }

    drop(init);
    drop(p1);
    drop(p1_w);
    armed.store(true, SeqCst);

    let p2 = PublishedList::new(Arc::from([make_worker(p_url, WorkerType::Prefill)]));
    let d2 = PublishedList::new(Arc::from([make_worker(d_url, WorkerType::Decode)]));
    let e2 = PublishedList::new(Arc::from([Arc::clone(&e_w)]));
    tokio::time::advance(Duration::from_millis(1)).await;
    let asks = EncodeAsks {
        model: MODEL,
        priority: 0,
        prompt_tokens: 0,
        lists: epd_lists(&p2, &d2, &e2, &classes),
        loads: Some(snap(0)),
    };
    let decode_panicked = arm_rebind_panic_on(d_url.to_owned());
    let mut placed = EncodePlaced::new();
    let res = engine.decide_encode_at(&asks, EncodeItems::default(), &mut placed, now);
    admission::on_rebind(|_| {});
    armed.store(false, SeqCst);

    assert!(
        decode_panicked.load(SeqCst),
        "decode rebind panic hook must fire before retired prefill drop"
    );
    assert!(
        matches!(res, Err(DecisionRefused::Faulted)),
        "decode rebind panic must surface as Faulted without abort: {res:?}"
    );
    assert!(
        fired.load(SeqCst),
        "retired prefill worker destructor must have run during unwind"
    );
    assert!(
        unwinding.load(SeqCst),
        "retired prefill worker destructor must run while thread::panicking() is true"
    );
    tokio::select! {
        biased;
        turn = &mut turn => assert_eq!(turn, Turn::Now),
        () = tokio::task::yield_now() => {
            panic!("pool 0 reopen wake was lost when pool 1 panicked with loud retired prefill drop");
        }
    }
}

fn arm_restate_panic(armed: &Arc<AtomicBool>) {
    fn rearm(armed: Arc<AtomicBool>) {
        admission::at_the_put_out_look(move || {
            let should_panic = armed.load(SeqCst);
            rearm(armed);
            assert!(!should_panic, "simulated replacement restate panic");
        });
    }
    rearm(Arc::clone(armed));
}

#[test]
fn rebind_restate_panic_does_not_zero_shared_valid_through_for_healthy_model() {
    let mk_adm = |extra_prefill_metric: Option<&str>| {
        let mut metrics = vec![json!({ "name": "sent.requests" })];
        if let Some(name) = extra_prefill_metric {
            metrics.push(json!({ "name": name }));
        }
        serde_json::from_value::<Admission>(json!({
            "load_limits": {
                "prefill": [{ "limit": 100, "metrics": metrics }],
                "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
                "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
            },
            "scheduler": {
                "mode": "enforce",
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
            },
        }))
        .expect("admission")
    };

    // Case A: no finite signal expiry (prev_through == u64::MAX).
    let engine_a = hosted(&two_model_epd(mk_adm(None), mk_adm(None)));
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let pa = make_worker("http://vt-a-p0:8000", WorkerType::Prefill);
    let da_url = "http://vt-a-d0:8000";
    let da1 = make_worker(da_url, WorkerType::Decode);
    let ea = make_worker("http://vt-a-e0:8000", WorkerType::Regular);
    let pb = make_worker("http://vt-b-p0:8000", WorkerType::Prefill);
    let db = make_worker("http://vt-b-d0:8000", WorkerType::Decode);
    let eb = make_worker("http://vt-b-e0:8000", WorkerType::Regular);

    let pa_l = PublishedList::new(Arc::from([Arc::clone(&pa)]));
    let da_l1 = PublishedList::new(Arc::from([Arc::clone(&da1)]));
    let ea_l = PublishedList::new(Arc::from([Arc::clone(&ea)]));
    let pb_l = PublishedList::new(Arc::from([Arc::clone(&pb)]));
    let db_l = PublishedList::new(Arc::from([Arc::clone(&db)]));
    let eb_l = PublishedList::new(Arc::from([Arc::clone(&eb)]));

    let _ = engine_a
        .place(&request(
            0,
            0,
            None,
            WorkerLists::Encode(epd_lists(&pa_l, &da_l1, &ea_l, &classes)),
        ))
        .expect("registers model-a");
    let _ = engine_a
        .place(&PlaceRequest {
            priority: 0,
            ..PlaceRequest::of(
                "model-b",
                WorkerLists::Encode(epd_lists(&pb_l, &db_l, &eb_l, &classes)),
            )
        })
        .expect("registers model-b");

    let da_l2 = PublishedList::new(Arc::from([make_worker(da_url, WorkerType::Decode)]));
    let panic_on_restate = Arc::new(AtomicBool::new(true));
    arm_restate_panic(&panic_on_restate);
    let mut placed = EncodePlaced::new();
    let asks_a = EncodeAsks {
        model: MODEL,
        priority: 0,
        prompt_tokens: 0,
        lists: epd_lists(&pa_l, &da_l2, &ea_l, &classes),
        loads: None,
    };
    let fault =
        engine_a.decide_encode_at(&asks_a, EncodeItems::default(), &mut placed, Instant::now);
    assert!(
        matches!(fault, Err(DecisionRefused::Faulted)),
        "replacement join restate panic must surface as Faulted: {fault:?}"
    );

    let asks_b = EncodeAsks {
        model: "model-b",
        priority: 0,
        prompt_tokens: 0,
        lists: epd_lists(&pb_l, &db_l, &eb_l, &classes),
        loads: None,
    };
    let healthy =
        engine_a.decide_encode_at(&asks_b, EncodeItems::default(), &mut placed, Instant::now);
    panic_on_restate.store(false, SeqCst);
    admission::at_the_put_out_look(|| {});
    assert!(
        matches!(healthy, Ok((ref out, _)) if matches!(out.decision, Decision::Pick(_))),
        "cached request on unrelated healthy model must not fault after replacement panic: {healthy:?}"
    );

    // Case B: model-b has a finite signal expiry; replacement panic preserves it (neither 0 nor MAX).
    let mut spec_b = two_model_epd(mk_adm(None), mk_adm(Some("signal.held")));
    let signal = serde_json::from_value(json!({ "unit": "tokens", "max_age_ms": 2_000 }))
        .expect("valid signal spec");
    spec_b.signals.insert("held".to_owned(), signal);
    let engine_b = hosted(&spec_b);

    let pa_b = make_worker("http://vtf-a-p0:8000", WorkerType::Prefill);
    let da_b_url = "http://vtf-a-d0:8000";
    let da_b1 = make_worker(da_b_url, WorkerType::Decode);
    let ea_b = make_worker("http://vtf-a-e0:8000", WorkerType::Regular);
    let pb_b_url = "http://vtf-b-p0:8000";
    let pb_b = make_worker(pb_b_url, WorkerType::Prefill);
    let db_b = make_worker("http://vtf-b-d0:8000", WorkerType::Decode);
    let eb_b = make_worker("http://vtf-b-e0:8000", WorkerType::Regular);

    let t0 = Instant::now();
    let mut report_pb = one_rank_load_reqs_only(0, 0.0, 0.0);
    report_pb.sampled_at = Some(t0);
    report_pb.loads[0].values = vec![NamedValue {
        name: "held".into(),
        unit: "tokens".into(),
        value: 1.0,
        age_ms: None,
    }];
    let snap_b = LoadSnapshot::from_loads_for_test(vec![
        (pb_b_url.to_owned(), report_pb),
        (
            "http://vtf-b-e0:8000".to_owned(),
            one_rank_load_reqs_only(0, 0.0, 0.0),
        ),
    ]);

    let pa_bl = PublishedList::new(Arc::from([Arc::clone(&pa_b)]));
    let da_bl1 = PublishedList::new(Arc::from([Arc::clone(&da_b1)]));
    let ea_bl = PublishedList::new(Arc::from([Arc::clone(&ea_b)]));
    let pb_bl = PublishedList::new(Arc::from([Arc::clone(&pb_b)]));
    let db_bl = PublishedList::new(Arc::from([Arc::clone(&db_b)]));
    let eb_bl = PublishedList::new(Arc::from([Arc::clone(&eb_b)]));

    let asks_bb = EncodeAsks {
        model: "model-b",
        priority: 0,
        prompt_tokens: 0,
        lists: epd_lists(&pb_bl, &db_bl, &eb_bl, &classes),
        loads: Some(snap_b),
    };
    let _ = engine_b
        .decide_encode_at(&asks_bb, EncodeItems::default(), &mut placed, || t0)
        .expect("registers model-b with finite expiry");
    let asks_ba1 = EncodeAsks {
        model: MODEL,
        priority: 0,
        prompt_tokens: 0,
        lists: epd_lists(&pa_bl, &da_bl1, &ea_bl, &classes),
        loads: None,
    };
    let _ = engine_b
        .decide_encode_at(&asks_ba1, EncodeItems::default(), &mut placed, || t0)
        .expect("registers model-a");

    let da_bl2 = PublishedList::new(Arc::from([make_worker(da_b_url, WorkerType::Decode)]));
    let asks_ba2 = EncodeAsks {
        model: MODEL,
        priority: 0,
        prompt_tokens: 0,
        lists: epd_lists(&pa_bl, &da_bl2, &ea_bl, &classes),
        loads: None,
    };
    let panic_b = Arc::new(AtomicBool::new(true));
    arm_restate_panic(&panic_b);
    let fault_b = engine_b.decide_encode_at(&asks_ba2, EncodeItems::default(), &mut placed, || {
        t0 + Duration::from_millis(100)
    });
    assert!(matches!(fault_b, Err(DecisionRefused::Faulted)));

    let asks_bb_cached = EncodeAsks {
        model: "model-b",
        priority: 0,
        prompt_tokens: 0,
        lists: epd_lists(&pb_bl, &db_bl, &eb_bl, &classes),
        loads: None,
    };
    let before_expiry =
        engine_b.decide_encode_at(&asks_bb_cached, EncodeItems::default(), &mut placed, || {
            t0 + Duration::from_millis(500)
        });
    panic_b.store(false, SeqCst);
    admission::at_the_put_out_look(|| {});
    assert!(
        matches!(before_expiry, Ok((ref out, _)) if matches!(out.decision, Decision::Pick(_))),
        "cached request before real expiry must not fault: {before_expiry:?}"
    );

    let refreshed = Arc::new(AtomicUsize::new(0));
    let refreshed_cb = Arc::clone(&refreshed);
    admission::at_the_put_out_look(move || {
        refreshed_cb.fetch_add(1, SeqCst);
    });
    let after_expiry =
        engine_b.decide_encode_at(&asks_bb_cached, EncodeItems::default(), &mut placed, || {
            t0 + Duration::from_secs(3)
        });
    admission::at_the_put_out_look(|| {});
    assert!(matches!(after_expiry, Ok((ref out, _)) if matches!(out.decision, Decision::Pick(_))));
    assert!(
        refreshed.load(SeqCst) > 0,
        "preserved real expiry must still trigger refresh once elapsed"
    );
}

#[test]
fn keyless_controller_rate_limit_refusal_skips_encoder_registration() {
    let mut document =
        PolicySpec::epd_presets("round_robin", "cache_aware", "round_robin").expect("epd presets");
    let written = json!({
        "load_limits": {
            "prefill": [{ "limit": 8192, "metrics": [{ "name": "sent.uncached_tokens" }] }],
            "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
            "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
        },
        "rate_limits": [{ "by": "admission", "tokens_per_minute": 100, "mode": "enforce" }],
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    });
    let admission: Admission = serde_json::from_value(written).expect("admission");
    document.generation = 1;
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());

    let engine = hosted(&document);
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let p = make_worker("http://ctrl-rl-p0:8000", WorkerType::Prefill);
    let d = make_worker("http://ctrl-rl-d0:8000", WorkerType::Decode);
    let e = make_worker("http://ctrl-rl-e0:8000", WorkerType::Regular);

    let p1 = PublishedList::new(Arc::from([Arc::clone(&p)]));
    let d1 = PublishedList::new(Arc::from([Arc::clone(&d)]));
    let e1 = PublishedList::new(Arc::from([Arc::clone(&e)]));
    let asks1 = EncodeAsks {
        model: MODEL,
        priority: 0,
        prompt_tokens: 200,
        lists: epd_lists(&p1, &d1, &e1, &classes),
        loads: None,
    };
    let asker_over = Asker {
        ticket: None,
        wait_left: None,
        minted_under: LeaseId::OWN,
        holds: true,
        gateway: GatewayId::LOCAL,
        body_tokens: 200,
    };
    let mut placed = EncodePlaced::new();
    let refused = engine
        .loaded()
        .decide_encode_without_lease(
            &asks1,
            EncodeItems::default(),
            &mut placed,
            Some(&asker_over),
            Instant::now(),
            None,
        )
        .expect("decision");
    assert!(
        matches!(refused, Decision::Shed(s) if s.emptied_by == ADMISSION_LIMIT),
        "over-budget keyless controller encode request must shed ADMISSION_LIMIT: {refused:?}"
    );
    assert!(!take_unfiled().any(), "a refusal leaves no settlement word");
    assert!(
        !list_kept(engine, &e1) && !pool_asked(engine, &p1, 0) && !pool_asked(engine, &d1, 1),
        "token-rate refusal must not register encoders or pair pools before refusing"
    );

    let p2 = PublishedList::new(Arc::from([Arc::clone(&p)]));
    let d2 = PublishedList::new(Arc::from([Arc::clone(&d)]));
    let e2 = PublishedList::new(Arc::from([Arc::clone(&e)]));
    let asks2 = EncodeAsks {
        model: MODEL,
        priority: 0,
        prompt_tokens: 200,
        lists: epd_lists(&p2, &d2, &e2, &classes),
        loads: None,
    };
    let (refused_pair, _) = engine
        .loaded()
        .decide_without_lease_beside(&asks2, Some(&asker_over), Instant::now(), None)
        .expect("decision");
    assert!(
        matches!(refused_pair, Decision::Shed(s) if s.emptied_by == ADMISSION_LIMIT),
        "over-budget controller pair/text-only EPD request must shed ADMISSION_LIMIT: {refused_pair:?}"
    );
    assert!(
        !take_unfiled().any(),
        "a pair refusal leaves no settlement word"
    );
    assert!(
        !list_kept(engine, &e2) && !pool_asked(engine, &p2, 0) && !pool_asked(engine, &d2, 1),
        "token-rate refusal on decide_without_lease_beside must not register encoders or pair pools"
    );

    // Budget is 100 tpm; 80 tokens must succeed (a double-charge of 160 would refuse).
    let asker_fit = Asker {
        body_tokens: 80,
        ..asker_over
    };
    let asks_fit = EncodeAsks {
        model: MODEL,
        priority: 0,
        prompt_tokens: 80,
        lists: epd_lists(&p1, &d1, &e1, &classes),
        loads: None,
    };
    let picked = engine
        .loaded()
        .decide_encode_without_lease(
            &asks_fit,
            EncodeItems::default(),
            &mut placed,
            Some(&asker_fit),
            Instant::now(),
            None,
        )
        .expect("decision");
    assert!(
        matches!(picked, Decision::Pick(_)),
        "in-budget priority-0 keyless request must charge once and pick: {picked:?}"
    );
    assert!(
        take_unfiled().any(),
        "in-budget keyless pick must keep its charge for controller settlement"
    );
    assert!(
        !take_unfiled().any(),
        "settlement charge must be taken once"
    );

    // Asker-less Entry::Unleased path with 1-rpm budget: first picks (no double charge), second skips encoders.
    let mut doc_rpm =
        PolicySpec::epd_presets("round_robin", "cache_aware", "round_robin").expect("epd presets");
    let rpm_adm: Admission = serde_json::from_value(json!({
        "load_limits": {
            "prefill": [{ "limit": 8192, "metrics": [{ "name": "sent.uncached_tokens" }] }],
            "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
            "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
        },
        "rate_limits": [{ "by": "admission", "requests_per_minute": 1, "mode": "enforce" }],
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    }))
    .expect("admission");
    doc_rpm.generation = 1;
    doc_rpm.admissions.insert("batch".to_owned(), rpm_adm);
    doc_rpm.bindings[0].admission = Some("batch".to_owned());
    let engine_rpm = hosted(&doc_rpm);

    let pr1 = PublishedList::new(Arc::from([Arc::clone(&p)]));
    let dr1 = PublishedList::new(Arc::from([Arc::clone(&d)]));
    let er1 = PublishedList::new(Arc::from([Arc::clone(&e)]));
    let asks_r1 = EncodeAsks {
        model: MODEL,
        priority: 0,
        prompt_tokens: 64,
        lists: epd_lists(&pr1, &dr1, &er1, &classes),
        loads: None,
    };
    let ok_unleased = engine_rpm
        .loaded()
        .decide_encode_without_lease(
            &asks_r1,
            EncodeItems::default(),
            &mut placed,
            None,
            Instant::now(),
            None,
        )
        .expect("decision");
    assert!(
        matches!(ok_unleased, Decision::Pick(_)),
        "first asker-less priority-0 request must charge once and pick: {ok_unleased:?}"
    );

    let pr2 = PublishedList::new(Arc::from([Arc::clone(&p)]));
    let dr2 = PublishedList::new(Arc::from([Arc::clone(&d)]));
    let er2 = PublishedList::new(Arc::from([Arc::clone(&e)]));
    let asks_r2 = EncodeAsks {
        model: MODEL,
        priority: 0,
        prompt_tokens: 64,
        lists: epd_lists(&pr2, &dr2, &er2, &classes),
        loads: None,
    };
    let rl_unleased = engine_rpm
        .loaded()
        .decide_encode_without_lease(
            &asks_r2,
            EncodeItems::default(),
            &mut placed,
            None,
            Instant::now(),
            None,
        )
        .expect("decision");
    assert!(
        matches!(rl_unleased, Decision::Shed(s) if s.emptied_by == ADMISSION_LIMIT),
        "second asker-less request must shed ADMISSION_LIMIT: {rl_unleased:?}"
    );
    assert!(
        !list_kept(engine_rpm, &er2)
            && !pool_asked(engine_rpm, &pr2, 0)
            && !pool_asked(engine_rpm, &dr2, 1),
        "rate-limited asker-less request must not initialize fresh encoder list"
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn republishing_same_arc_with_changed_stated_id_tracks_and_enforces_bookings() {
    let fact = |id: u64| FixedFacts {
        id: Some(WorkerId(id)),
        ..FixedFacts::default()
    };
    let labelled = |url: &str, kind: WorkerType, gold: bool| -> Arc<dyn Worker> {
        let spec = WorkerSpec {
            worker_type: kind,
            ..WorkerSpec::new(url)
        };
        let mut built = <BasicWorkerBuilder>::from_spec(spec).health_config(no_health_check());
        if gold {
            built = built.label("tier", "gold");
        }
        let worker = built.build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker)
    };

    for with_labels in [false, true] {
        let load_limits = json!({
            "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
            "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
        });
        let mut doc = holding(epd_stock(), 1, load_limits, 8);
        if with_labels {
            doc.view.labels = vec!["tier=gold".to_owned()];
            doc.bindings[0].labels = vec!["tier=gold".to_owned()];
        }
        let catalog = StageRegistry::builtin().holding_requests().holding_labels();
        let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid spec");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));

        let p_workers: Arc<[Arc<dyn Worker>]> = if with_labels {
            Arc::from([
                labelled("http://repub-id-p0:8000", WorkerType::Prefill, true),
                labelled("http://repub-id-p1:8000", WorkerType::Prefill, false),
            ])
        } else {
            Arc::from([labelled(
                "http://repub-id-p0:8000",
                WorkerType::Prefill,
                false,
            )])
        };
        let d_workers: Arc<[Arc<dyn Worker>]> = Arc::from([labelled(
            "http://repub-id-d0:8000",
            WorkerType::Decode,
            with_labels,
        )]);
        let e_workers: Arc<[Arc<dyn Worker>]> = Arc::from([labelled(
            "http://repub-id-e0:8000",
            WorkerType::Regular,
            with_labels,
        )]);
        let classes = if with_labels {
            PartnerClasses::number(1, [&[0_u32][..], &[0_u32][..]])
        } else {
            PartnerClasses::number(1, [&[0_u32][..]])
        };
        let p_facts = |id: u64| -> Box<[FixedFacts]> {
            if with_labels {
                Box::from([fact(id), fact(99)])
            } else {
                Box::from([fact(id)])
            }
        };

        let p1 = PublishedList::stating(Arc::clone(&p_workers), p_facts(11));
        let d1 = PublishedList::stating(Arc::clone(&d_workers), Box::from([fact(21)]));
        let e1 = PublishedList::stating(Arc::clone(&e_workers), Box::from([fact(31)]));
        let mut placed = EncodePlaced::new();
        let ask =
            |p: &PublishedList, d: &PublishedList, e: &PublishedList, placed: &mut EncodePlaced| {
                let asks = EncodeAsks {
                    model: MODEL,
                    priority: -100,
                    prompt_tokens: 0,
                    lists: epd_lists(p, d, e, &classes),
                    loads: None,
                };
                let now = Instant::now();
                let (decided, later) = engine
                    .decide_encode_at(&asks, EncodeItems::default(), placed, || now)
                    .expect("decide_encode_at");
                (decided, later, now)
            };

        let (dec1, later1, now1) = ask(&p1, &d1, &e1, &mut placed);
        let pick1 = dec1.decision.pick().expect("picks initial stated id 11");
        assert_eq!(
            pick1.targets.first().expect("target").id,
            WorkerId(11),
            "with_labels={with_labels}"
        );
        let g1 = DecisionGuard::holding(engine, GatewayId::LOCAL, dec1, later1, now1);
        assert_eq!(held(engine).0[0], 1.0, "with_labels={with_labels}");

        let p2 = PublishedList::stating(Arc::clone(&p_workers), p_facts(12));
        let d2 = PublishedList::stating(Arc::clone(&d_workers), Box::from([fact(21)]));
        let e2 = PublishedList::stating(Arc::clone(&e_workers), Box::from([fact(31)]));
        let (dec2, later2, now2) = ask(&p2, &d2, &e2, &mut placed);
        let Some(pick2) = dec2.decision.pick() else {
            panic!(
                "republished same Arc with id 12 must stand and pick (with_labels={with_labels}): {:?}",
                dec2.decision
            );
        };
        assert_eq!(
            pick2.targets.first().expect("target").id,
            WorkerId(12),
            "with_labels={with_labels}"
        );
        let g2 = DecisionGuard::holding(engine, GatewayId::LOCAL, dec2, later2, now2);
        assert_eq!(
            held(engine).0[0],
            2.0,
            "booking for republished id 12 must be tracked (with_labels={with_labels})"
        );

        let (dec3, _, _) = ask(&p2, &d2, &e2, &mut placed);
        let Decision::Queue(queue) = dec3.decision else {
            panic!(
                "limit 1 must be enforced once id 12 is booked (with_labels={with_labels}): {:?}",
                dec3.decision
            );
        };
        let ticket3 = Ticket {
            id: queue.ticket,
            max_wait_micros: queue.max_wait_micros,
        };
        let turn3 = engine.turn(ticket3);
        tokio::pin!(turn3);
        tokio::select! {
            biased;
            turn = &mut turn3 => panic!("ticket woke before id 12 booking ended: {turn:?}"),
            () = tokio::task::yield_now() => {}
        }

        drop(g2);
        assert_eq!(held(engine).0[0], 1.0, "with_labels={with_labels}");
        tokio::select! {
            biased;
            turn = &mut turn3 => assert_eq!(turn, Turn::Now),
            () = tokio::task::yield_now() => {
                panic!("releasing id 12 booking must wake held ticket (with_labels={with_labels})");
            }
        }
        engine.give_up(ticket3, ReleaseReason::ClientGone);

        let (dec4, later4, now4) = ask(&p2, &d2, &e2, &mut placed);
        let pick4 = dec4
            .decision
            .pick()
            .expect("id 12 accepts a new booking after release");
        assert_eq!(
            pick4.targets.first().expect("target").id,
            WorkerId(12),
            "with_labels={with_labels}"
        );
        let g2_again = DecisionGuard::holding(engine, GatewayId::LOCAL, dec4, later4, now4);
        drop(g1);
        assert_eq!(
            held(engine).0[0],
            1.0,
            "id 12 booking must remain tracked after id 11 ends (with_labels={with_labels})"
        );
        drop(g2_again);
        assert_eq!(held(engine).0[0], 0.0, "with_labels={with_labels}");
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn republishing_same_arc_with_colliding_two_worker_ids_tracks_and_enforces_bookings() {
    use crate::policies::round_robin::RoundRobin;

    const HIGH_BIT: u64 = 1_u64 << 63;
    let first_ids = [11_u64, 12_u64];
    let second_ids = [11_u64 + HIGH_BIT, 12_u64 + HIGH_BIT];
    let hash = |ids: [u64; 2]| {
        ids.into_iter()
            .fold(RoundRobin::KEY_OF_NONE, RoundRobin::key_with)
    };
    assert_eq!(hash(first_ids), 0x0851_1a07_b505_6592);
    assert_eq!(hash(second_ids), hash(first_ids));

    let fact = |id: u64| FixedFacts {
        id: Some(WorkerId(id)),
        ..FixedFacts::default()
    };
    let labelled = |url: &str, kind: WorkerType, gold: bool| -> Arc<dyn Worker> {
        let spec = WorkerSpec {
            worker_type: kind,
            ..WorkerSpec::new(url)
        };
        let mut built = <BasicWorkerBuilder>::from_spec(spec).health_config(no_health_check());
        if gold {
            built = built.label("tier", "gold");
        }
        let worker = built.build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker)
    };

    for with_labels in [false, true] {
        let load_limits = json!({
            "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
            "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
        });
        let mut doc = holding(epd_stock(), 1, load_limits, 8);
        if with_labels {
            doc.view.labels = vec!["tier=gold".to_owned()];
            doc.bindings[0].labels = vec!["tier=gold".to_owned()];
        }
        let catalog = StageRegistry::builtin().holding_requests().holding_labels();
        let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid spec");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));

        let p_workers: Arc<[Arc<dyn Worker>]> = if with_labels {
            Arc::from([
                labelled("http://collide-p0:8000", WorkerType::Prefill, true),
                labelled("http://collide-p1:8000", WorkerType::Prefill, true),
                labelled("http://collide-p2:8000", WorkerType::Prefill, false),
            ])
        } else {
            Arc::from([
                labelled("http://collide-p0:8000", WorkerType::Prefill, false),
                labelled("http://collide-p1:8000", WorkerType::Prefill, false),
            ])
        };
        let d_workers: Arc<[Arc<dyn Worker>]> = Arc::from([labelled(
            "http://collide-d0:8000",
            WorkerType::Decode,
            with_labels,
        )]);
        let e_workers: Arc<[Arc<dyn Worker>]> = Arc::from([labelled(
            "http://collide-e0:8000",
            WorkerType::Regular,
            with_labels,
        )]);
        let classes = if with_labels {
            PartnerClasses::number(1, [&[0_u32][..], &[0_u32][..], &[0_u32][..]])
        } else {
            PartnerClasses::number(1, [&[0_u32][..], &[0_u32][..]])
        };
        let p_facts = |ids: [u64; 2]| -> Box<[FixedFacts]> {
            if with_labels {
                Box::from([fact(ids[0]), fact(ids[1]), fact(99)])
            } else {
                Box::from([fact(ids[0]), fact(ids[1])])
            }
        };

        let p1 = PublishedList::stating(Arc::clone(&p_workers), p_facts(first_ids));
        let d1 = PublishedList::stating(Arc::clone(&d_workers), Box::from([fact(21)]));
        let e1 = PublishedList::stating(Arc::clone(&e_workers), Box::from([fact(31)]));
        let mut placed = EncodePlaced::new();
        let ask =
            |p: &PublishedList, d: &PublishedList, e: &PublishedList, placed: &mut EncodePlaced| {
                let asks = EncodeAsks {
                    model: MODEL,
                    priority: -100,
                    prompt_tokens: 0,
                    lists: epd_lists(p, d, e, &classes),
                    loads: None,
                };
                let now = Instant::now();
                let (decided, later) = engine
                    .decide_encode_at(&asks, EncodeItems::default(), placed, || now)
                    .expect("decide_encode_at");
                (decided, later, now)
            };

        let (dec1a, later1a, now1a) = ask(&p1, &d1, &e1, &mut placed);
        let id1a = dec1a
            .decision
            .pick()
            .expect("picks first initial worker")
            .targets
            .first()
            .expect("target")
            .id;
        assert!(
            first_ids.contains(&id1a.0),
            "with_labels={with_labels}: unexpected {id1a:?}"
        );
        let g1a = DecisionGuard::holding(engine, GatewayId::LOCAL, dec1a, later1a, now1a);
        assert_eq!(held(engine).0[0], 1.0, "with_labels={with_labels}");

        let p2 = PublishedList::stating(Arc::clone(&p_workers), p_facts(second_ids));
        let (dec2a, later2a, now2a) = ask(&p2, &d1, &e1, &mut placed);
        let id2a = dec2a
            .decision
            .pick()
            .expect("colliding republished list must stand and pick first worker")
            .targets
            .first()
            .expect("target")
            .id;
        assert!(
            second_ids.contains(&id2a.0),
            "with_labels={with_labels}: unexpected {id2a:?}"
        );
        let g2a = DecisionGuard::holding(engine, GatewayId::LOCAL, dec2a, later2a, now2a);
        assert_eq!(
            held(engine).0[0],
            2.0,
            "first colliding republished worker booking must be tracked (with_labels={with_labels})"
        );

        let (dec2b, later2b, now2b) = ask(&p2, &d1, &e1, &mut placed);
        let id2b = dec2b
            .decision
            .pick()
            .expect("colliding republished list must pick second worker")
            .targets
            .first()
            .expect("target")
            .id;
        let mut seen2 = [id2a.0, id2b.0];
        seen2.sort_unstable();
        assert_eq!(seen2, second_ids, "with_labels={with_labels}");
        let g2b = DecisionGuard::holding(engine, GatewayId::LOCAL, dec2b, later2b, now2b);
        assert_eq!(
            held(engine).0[0],
            3.0,
            "second colliding republished worker booking must be tracked (with_labels={with_labels})"
        );

        let (dec1b, later1b, now1b) = ask(&p1, &d1, &e1, &mut placed);
        let id1b = dec1b
            .decision
            .pick()
            .expect("first publication retains its second worker")
            .targets
            .first()
            .expect("target")
            .id;
        let mut seen1 = [id1a.0, id1b.0];
        seen1.sort_unstable();
        assert_eq!(seen1, first_ids, "with_labels={with_labels}");
        let g1b = DecisionGuard::holding(engine, GatewayId::LOCAL, dec1b, later1b, now1b);
        assert_eq!(held(engine).0[0], 4.0, "with_labels={with_labels}");

        let (dec3, _, _) = ask(&p2, &d1, &e1, &mut placed);
        let Decision::Queue(queue) = dec3.decision else {
            panic!(
                "limit 1 per worker must be enforced once both colliding publications are booked \
                 (with_labels={with_labels}): {:?}",
                dec3.decision
            );
        };
        let ticket3 = Ticket {
            id: queue.ticket,
            max_wait_micros: queue.max_wait_micros,
        };
        let turn3 = engine.turn(ticket3);
        tokio::pin!(turn3);
        tokio::select! {
            biased;
            turn = &mut turn3 => panic!("ticket woke before colliding worker released: {turn:?}"),
            () = tokio::task::yield_now() => {}
        }

        drop(g2a);
        assert_eq!(held(engine).0[0], 3.0, "with_labels={with_labels}");
        tokio::select! {
            biased;
            turn = &mut turn3 => assert_eq!(turn, Turn::Now),
            () = tokio::task::yield_now() => {
                panic!("releasing colliding worker must wake held ticket (with_labels={with_labels})");
            }
        }
        engine.give_up(ticket3, ReleaseReason::ClientGone);
        drop((g1a, g1b, g2b));
        assert_eq!(held(engine).0[0], 0.0, "with_labels={with_labels}");
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn dropped_stated_id_publication_retires_capacity_on_sweep_while_other_holds_arc() {
    let fact = |id: u64| FixedFacts {
        id: Some(WorkerId(id)),
        ..FixedFacts::default()
    };
    let labelled = |url: &str, kind: WorkerType, gold: bool| -> Arc<dyn Worker> {
        let spec = WorkerSpec {
            worker_type: kind,
            ..WorkerSpec::new(url)
        };
        let mut built = <BasicWorkerBuilder>::from_spec(spec).health_config(no_health_check());
        if gold {
            built = built.label("tier", "gold");
        }
        let worker = built.build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker)
    };

    for with_labels in [false, true] {
        let load_limits = json!({
            "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
            "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
        });
        let mut doc = holding(epd_stock(), 1, load_limits, 8);
        if with_labels {
            doc.view.labels = vec!["tier=gold".to_owned()];
            doc.bindings[0].labels = vec!["tier=gold".to_owned()];
        }
        let catalog = StageRegistry::builtin().holding_requests().holding_labels();
        let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid spec");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));

        let p_workers: Arc<[Arc<dyn Worker>]> = if with_labels {
            Arc::from([
                labelled("http://retire-id-p0:8000", WorkerType::Prefill, true),
                labelled("http://retire-id-p1:8000", WorkerType::Prefill, false),
            ])
        } else {
            Arc::from([labelled(
                "http://retire-id-p0:8000",
                WorkerType::Prefill,
                false,
            )])
        };
        let d_workers: Arc<[Arc<dyn Worker>]> = Arc::from([labelled(
            "http://retire-id-d0:8000",
            WorkerType::Decode,
            with_labels,
        )]);
        let e_workers: Arc<[Arc<dyn Worker>]> = Arc::from([labelled(
            "http://retire-id-e0:8000",
            WorkerType::Regular,
            with_labels,
        )]);
        let classes = if with_labels {
            PartnerClasses::number(1, [&[0_u32][..], &[0_u32][..]])
        } else {
            PartnerClasses::number(1, [&[0_u32][..]])
        };
        let p_facts = |id: u64| -> Box<[FixedFacts]> {
            if with_labels {
                Box::from([fact(id), fact(99)])
            } else {
                Box::from([fact(id)])
            }
        };

        let p1 = PublishedList::stating(Arc::clone(&p_workers), p_facts(11));
        let d1 = PublishedList::stating(Arc::clone(&d_workers), Box::from([fact(21)]));
        let e1 = PublishedList::stating(Arc::clone(&e_workers), Box::from([fact(31)]));
        let mut placed = EncodePlaced::new();
        let ask = |p: &PublishedList, placed: &mut EncodePlaced| {
            let asks = EncodeAsks {
                model: MODEL,
                priority: -100,
                prompt_tokens: 0,
                lists: epd_lists(p, &d1, &e1, &classes),
                loads: None,
            };
            let now = Instant::now();
            let (decided, later) = engine
                .decide_encode_at(&asks, EncodeItems::default(), placed, || now)
                .expect("decide_encode_at");
            (decided, later, now)
        };

        let (dec1, later1, now1) = ask(&p1, &mut placed);
        assert_eq!(
            dec1.decision
                .pick()
                .expect("picks id 11")
                .targets
                .first()
                .expect("target")
                .id,
            WorkerId(11),
            "with_labels={with_labels}"
        );
        let g1 = DecisionGuard::holding(engine, GatewayId::LOCAL, dec1, later1, now1);
        assert_eq!(held(engine).0[0], 1.0, "with_labels={with_labels}");

        let p2 = PublishedList::stating(Arc::clone(&p_workers), p_facts(12));
        let (dec2, later2, now2) = ask(&p2, &mut placed);
        assert_eq!(
            dec2.decision
                .pick()
                .expect("picks id 12")
                .targets
                .first()
                .expect("target")
                .id,
            WorkerId(12),
            "with_labels={with_labels}"
        );
        let g2 = DecisionGuard::holding(engine, GatewayId::LOCAL, dec2, later2, now2);
        assert_eq!(held(engine).0[0], 2.0, "with_labels={with_labels}");

        drop(g2);
        drop(p2);
        assert_eq!(held(engine).0[0], 1.0, "with_labels={with_labels}");

        engine.sweep(Instant::now());

        let (dec3, _, _) = ask(&p1, &mut placed);
        let Decision::Queue(queue) = dec3.decision else {
            panic!(
                "dropped id 12 publication must not contribute free capacity after sweep \
                 (with_labels={with_labels}): {:?}",
                dec3.decision
            );
        };
        let ticket3 = Ticket {
            id: queue.ticket,
            max_wait_micros: queue.max_wait_micros,
        };
        let turn3 = engine.turn(ticket3);
        tokio::pin!(turn3);
        tokio::select! {
            biased;
            turn = &mut turn3 => panic!("ticket woke while id 11 was still booked: {turn:?}"),
            () = tokio::task::yield_now() => {}
        }

        drop(g1);
        assert_eq!(held(engine).0[0], 0.0, "with_labels={with_labels}");
        tokio::select! {
            biased;
            turn = &mut turn3 => assert_eq!(turn, Turn::Now),
            () = tokio::task::yield_now() => {
                panic!("releasing id 11 must wake queued ticket (with_labels={with_labels})");
            }
        }
        engine.give_up(ticket3, ReleaseReason::ClientGone);

        let (dec4, later4, now4) = ask(&p1, &mut placed);
        assert_eq!(
            dec4.decision
                .pick()
                .expect("id 11 accepts next booking after release")
                .targets
                .first()
                .expect("target")
                .id,
            WorkerId(11),
            "with_labels={with_labels}"
        );
        drop(DecisionGuard::holding(
            engine,
            GatewayId::LOCAL,
            dec4,
            later4,
            now4,
        ));
        assert_eq!(held(engine).0[0], 0.0, "with_labels={with_labels}");
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn republishing_same_array_and_id_after_sweep_preserves_pending_booking() {
    let fact = |id: u64| FixedFacts {
        id: Some(WorkerId(id)),
        ..FixedFacts::default()
    };
    let labelled = |url: &str, kind: WorkerType, gold: bool| -> Arc<dyn Worker> {
        let spec = WorkerSpec {
            worker_type: kind,
            ..WorkerSpec::new(url)
        };
        let mut built = <BasicWorkerBuilder>::from_spec(spec).health_config(no_health_check());
        if gold {
            built = built.label("tier", "gold");
        }
        let worker = built.build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker)
    };

    for with_labels in [false, true] {
        let load_limits = json!({
            "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
            "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
        });
        let mut doc = holding(epd_stock(), 1, load_limits, 8);
        if with_labels {
            doc.view.labels = vec!["tier=gold".to_owned()];
            doc.bindings[0].labels = vec!["tier=gold".to_owned()];
        }
        let catalog = StageRegistry::builtin().holding_requests().holding_labels();
        let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid spec");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));

        let p_workers: Arc<[Arc<dyn Worker>]> = if with_labels {
            Arc::from([
                labelled("http://repub-book-p0:8000", WorkerType::Prefill, true),
                labelled("http://repub-book-p1:8000", WorkerType::Prefill, false),
            ])
        } else {
            Arc::from([labelled(
                "http://repub-book-p0:8000",
                WorkerType::Prefill,
                false,
            )])
        };
        let d_workers: Arc<[Arc<dyn Worker>]> = Arc::from([labelled(
            "http://repub-book-d0:8000",
            WorkerType::Decode,
            with_labels,
        )]);
        let e_workers: Arc<[Arc<dyn Worker>]> = Arc::from([labelled(
            "http://repub-book-e0:8000",
            WorkerType::Regular,
            with_labels,
        )]);
        let classes = if with_labels {
            PartnerClasses::number(1, [&[0_u32][..], &[0_u32][..]])
        } else {
            PartnerClasses::number(1, [&[0_u32][..]])
        };
        let p_facts = || -> Box<[FixedFacts]> {
            if with_labels {
                Box::from([fact(11), fact(99)])
            } else {
                Box::from([fact(11)])
            }
        };

        let p1 = PublishedList::stating(Arc::clone(&p_workers), p_facts());
        let d1 = PublishedList::stating(Arc::clone(&d_workers), Box::from([fact(21)]));
        let e1 = PublishedList::stating(Arc::clone(&e_workers), Box::from([fact(31)]));
        let mut placed = EncodePlaced::new();
        let ask = |p: &PublishedList, placed: &mut EncodePlaced| {
            let asks = EncodeAsks {
                model: MODEL,
                priority: -100,
                prompt_tokens: 0,
                lists: epd_lists(p, &d1, &e1, &classes),
                loads: None,
            };
            let now = Instant::now();
            let (decided, later) = engine
                .decide_encode_at(&asks, EncodeItems::default(), placed, || now)
                .expect("decide_encode_at");
            (decided, later, now)
        };

        let (dec1, later1, now1) = ask(&p1, &mut placed);
        assert_eq!(
            dec1.decision
                .pick()
                .expect("first request picks id 11")
                .targets
                .first()
                .expect("target")
                .id,
            WorkerId(11),
            "with_labels={with_labels}"
        );
        let g1 = DecisionGuard::holding(engine, GatewayId::LOCAL, dec1, later1, now1);
        assert_eq!(held(engine).0[0], 1.0, "with_labels={with_labels}");

        let p2 = PublishedList::stating(Arc::clone(&p_workers), p_facts());
        drop(p1);
        engine.sweep(Instant::now());
        assert_eq!(
            held(engine).0[0],
            0.0,
            "unasked replacement must not count retired capacity (with_labels={with_labels})"
        );

        let (dec2, _, _) = ask(&p2, &mut placed);
        let Decision::Queue(queue2) = dec2.decision else {
            panic!(
                "republishing same array and ID after sweep must preserve pending booking and queue \
                 instead of over-admitting (with_labels={with_labels}): {:?}",
                dec2.decision
            );
        };
        assert_eq!(held(engine).0[0], 1.0, "with_labels={with_labels}");
        let ticket2 = Ticket {
            id: queue2.ticket,
            max_wait_micros: queue2.max_wait_micros,
        };
        let turn2 = engine.turn(ticket2);
        tokio::pin!(turn2);
        tokio::select! {
            biased;
            turn = &mut turn2 => panic!("ticket woke while g1 remained booked: {turn:?}"),
            () = tokio::task::yield_now() => {}
        }

        drop(g1);
        assert_eq!(held(engine).0[0], 0.0, "with_labels={with_labels}");
        tokio::select! {
            biased;
            turn = &mut turn2 => assert_eq!(turn, Turn::Now),
            () = tokio::task::yield_now() => {
                panic!("releasing g1 must wake queued ticket after sweep rejoin (with_labels={with_labels})");
            }
        }
        engine.give_up(ticket2, ReleaseReason::ClientGone);

        let (dec3, later3, now3) = ask(&p2, &mut placed);
        assert_eq!(
            dec3.decision
                .pick()
                .expect("picks id 11 after g1 released")
                .targets
                .first()
                .expect("target")
                .id,
            WorkerId(11),
            "with_labels={with_labels}"
        );
        let mut g3 = DecisionGuard::holding(engine, GatewayId::LOCAL, dec3, later3, now3);
        let p3 = PublishedList::stating(Arc::clone(&p_workers), p_facts());
        drop(p2);
        engine.sweep(Instant::now());

        let (dec4, _, _) = ask(&p3, &mut placed);
        let Decision::Queue(queue4) = dec4.decision else {
            panic!(
                "second sweep rejoin must still preserve pending booking (with_labels={with_labels}): {:?}",
                dec4.decision
            );
        };
        let ticket4 = Ticket {
            id: queue4.ticket,
            max_wait_micros: queue4.max_wait_micros,
        };
        let turn4 = engine.turn(ticket4);
        tokio::pin!(turn4);
        g3.dispatched(Instant::now());
        assert_eq!(
            held(engine).0[0],
            1.0,
            "converting reactivated booking on dispatch must count once (with_labels={with_labels})"
        );
        tokio::select! {
            biased;
            turn = &mut turn4 => panic!("ticket woke while dispatched g3 was still active: {turn:?}"),
            () = tokio::task::yield_now() => {}
        }
        drop(g3);
        tokio::select! {
            biased;
            turn = &mut turn4 => assert_eq!(turn, Turn::Now),
            () = tokio::task::yield_now() => {
                panic!("ending dispatched g3 must wake queued ticket (with_labels={with_labels})");
            }
        }
        engine.give_up(ticket4, ReleaseReason::ClientGone);
        engine.sweep(Instant::now());
        assert_eq!(held(engine).0[0], 0.0, "with_labels={with_labels}");
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn replacing_published_worker_id_wakes_waiting_fifo_ticket_immediately() {
    let fact = |id: u64| FixedFacts {
        id: Some(WorkerId(id)),
        ..FixedFacts::default()
    };
    let labelled = |url: &str, kind: WorkerType, gold: bool| -> Arc<dyn Worker> {
        let spec = WorkerSpec {
            worker_type: kind,
            ..WorkerSpec::new(url)
        };
        let mut built = <BasicWorkerBuilder>::from_spec(spec).health_config(no_health_check());
        if gold {
            built = built.label("tier", "gold");
        }
        let worker = built.build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker)
    };

    for with_labels in [false, true] {
        let load_limits = json!({
            "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }, { "name": "load.queued" }] }],
            "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
            "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
        });
        let mut doc = holding(epd_stock(), 1, load_limits, 8);
        if with_labels {
            doc.view.labels = vec!["tier=gold".to_owned()];
            doc.bindings[0].labels = vec!["tier=gold".to_owned()];
        }
        let catalog = StageRegistry::builtin().holding_requests().holding_labels();
        let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid spec");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));

        let p_url = "http://replace-id-wake-p0:8000";
        let e_url = "http://replace-id-wake-e0:8000";
        let p_workers: Arc<[Arc<dyn Worker>]> = if with_labels {
            Arc::from([
                labelled(p_url, WorkerType::Prefill, true),
                labelled("http://replace-id-wake-p1:8000", WorkerType::Prefill, false),
            ])
        } else {
            Arc::from([labelled(p_url, WorkerType::Prefill, false)])
        };
        let d_workers: Arc<[Arc<dyn Worker>]> = Arc::from([labelled(
            "http://replace-id-wake-d0:8000",
            WorkerType::Decode,
            with_labels,
        )]);
        let e_workers: Arc<[Arc<dyn Worker>]> =
            Arc::from([labelled(e_url, WorkerType::Regular, with_labels)]);
        let classes = if with_labels {
            PartnerClasses::number(1, [&[0_u32][..], &[0_u32][..]])
        } else {
            PartnerClasses::number(1, [&[0_u32][..]])
        };
        let p_facts = |id: u64| -> Box<[FixedFacts]> {
            if with_labels {
                Box::from([fact(id), fact(99)])
            } else {
                Box::from([fact(id)])
            }
        };
        let snap = |queued: i32| {
            LoadSnapshot::from_loads_for_test(vec![
                (p_url.to_owned(), one_rank_load_reqs_only(queued, 0.0, 0.0)),
                (e_url.to_owned(), one_rank_load_reqs_only(0, 0.0, 0.0)),
            ])
        };

        let p1 = PublishedList::stating(Arc::clone(&p_workers), p_facts(11));
        let d1 = PublishedList::stating(Arc::clone(&d_workers), Box::from([fact(21)]));
        let e1 = PublishedList::stating(Arc::clone(&e_workers), Box::from([fact(31)]));
        let mut placed = EncodePlaced::new();

        let high = snap(1);
        let asks1 = EncodeAsks {
            model: MODEL,
            priority: -100,
            prompt_tokens: 0,
            lists: epd_lists(&p1, &d1, &e1, &classes),
            loads: Some(high),
        };
        let (dec1, _) = engine
            .decide_encode_at(&asks1, EncodeItems::default(), &mut placed, Instant::now)
            .expect("decide_encode_at on overloaded id 11");
        let Decision::Queue(queue1) = dec1.decision else {
            panic!(
                "held request must queue behind overloaded id 11 (with_labels={with_labels}): {:?}",
                dec1.decision
            );
        };
        let ticket1 = Ticket {
            id: queue1.ticket,
            max_wait_micros: queue1.max_wait_micros,
        };
        let turn1 = engine.turn(ticket1);
        tokio::pin!(turn1);
        tokio::select! {
            biased;
            turn = &mut turn1 => panic!("ticket woke before id 12 replaced id 11: {turn:?}"),
            () = tokio::task::yield_now() => {}
        }

        drop(p1);
        tokio::time::advance(Duration::from_millis(1)).await;
        let p2 = PublishedList::stating(Arc::clone(&p_workers), p_facts(12));
        let low = snap(0);
        let asks2 = EncodeAsks {
            model: MODEL,
            priority: 0,
            prompt_tokens: 0,
            lists: epd_lists(&p2, &d1, &e1, &classes),
            loads: Some(low),
        };
        let now2 = Instant::now();
        let (dec2, later2) = engine
            .decide_encode_at(&asks2, EncodeItems::default(), &mut placed, || now2)
            .expect("above-band request on id 12");
        assert_eq!(
            dec2.decision
                .pick()
                .expect("above-band request picks id 12")
                .targets
                .first()
                .expect("target")
                .id,
            WorkerId(12),
            "with_labels={with_labels}"
        );
        let g2 = DecisionGuard::holding(engine, GatewayId::LOCAL, dec2, later2, now2);

        tokio::select! {
            biased;
            turn = &mut turn1 => assert_eq!(turn, Turn::Now),
            () = tokio::task::yield_now() => {
                panic!(
                    "replacing overloaded id 11 with free id 12 must wake waiting FIFO ticket \
                     immediately without waiting for Tickets::sweep (with_labels={with_labels})"
                );
            }
        }
        engine.give_up(ticket1, ReleaseReason::ClientGone);
        drop(g2);
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn transient_url_panic_on_fresh_pair_retains_idle_request_snapshot_for_sweep() {
    for has_older_latest in [false, true] {
        let adm = || -> Admission {
            serde_json::from_value(json!({
                "load_limits": {
                    "prefill": [{
                        "limit": 4,
                        "metrics": [{ "name": "sent.requests" }, { "name": "load.queued" }],
                    }],
                    "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
                    "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
                },
            }))
            .expect("admission")
        };
        let engine = hosted(&two_model_epd(adm(), adm()));
        let classes = PartnerClasses::number(1, [&[0_u32][..]]);
        let pa_url = "http://url-retain-pa:8000";
        let ea_url = "http://url-retain-ea:8000";
        let pb_url = "http://url-retain-pb:8000";
        let eb_url = "http://url-retain-eb:8000";
        let pa_mask = Arc::new(AtomicU8::new(0));
        let pa = panicking_reads(
            make_worker(pa_url, WorkerType::Prefill),
            Arc::clone(&pa_mask),
        );
        let da = make_worker("http://url-retain-da:8000", WorkerType::Decode);
        let ea = make_worker(ea_url, WorkerType::Regular);
        let pb = make_worker(pb_url, WorkerType::Prefill);
        let db = make_worker("http://url-retain-db:8000", WorkerType::Decode);
        let eb = make_worker(eb_url, WorkerType::Regular);

        let snap = |pa_queued: i32| {
            LoadSnapshot::from_loads_for_test(vec![
                (
                    pa_url.to_owned(),
                    one_rank_load_reqs_only(pa_queued, 0.0, 0.0),
                ),
                (ea_url.to_owned(), one_rank_load_reqs_only(0, 0.0, 0.0)),
                (pb_url.to_owned(), one_rank_load_reqs_only(0, 0.0, 0.0)),
                (eb_url.to_owned(), one_rank_load_reqs_only(0, 0.0, 0.0)),
            ])
        };
        let now = || tokio::time::Instant::now().into_std();
        let busy = snap(9);
        if has_older_latest {
            engine.admitted_loads(&busy, now());
        }

        let pa_list = PublishedList::new(Arc::from([Arc::clone(&pa)]));
        let da_list = PublishedList::new(Arc::from([Arc::clone(&da)]));
        let ea_list = PublishedList::new(Arc::from([Arc::clone(&ea)]));
        let mut placed = EncodePlaced::new();
        let asks_a = EncodeAsks {
            model: MODEL,
            priority: -100,
            prompt_tokens: 0,
            lists: epd_lists(&pa_list, &da_list, &ea_list, &classes),
            loads: Some(busy),
        };
        let (dec_a, _) = engine
            .decide_encode_at(&asks_a, EncodeItems::default(), &mut placed, now)
            .expect("model-a queues behind overloaded pa");
        let Decision::Queue(queue_a) = dec_a.decision else {
            panic!(
                "ticket must wait while pa is overloaded (has_older_latest={has_older_latest}): {:?}",
                dec_a.decision
            );
        };
        let ticket_a = Ticket {
            id: queue_a.ticket,
            max_wait_micros: queue_a.max_wait_micros,
        };
        let turn_a = engine.turn(ticket_a);
        tokio::pin!(turn_a);
        tokio::select! {
            biased;
            turn = &mut turn_a => panic!("ticket woke before idle snapshot arrived: {turn:?}"),
            () = tokio::task::yield_now() => {}
        }

        tokio::time::advance(Duration::from_millis(1)).await;
        let idle = snap(0);
        let pb_list = PublishedList::new(Arc::from([Arc::clone(&pb)]));
        let db_list = PublishedList::new(Arc::from([Arc::clone(&db)]));
        let eb_list = PublishedList::new(Arc::from([Arc::clone(&eb)]));
        let asks_b = EncodeAsks {
            model: "model-b",
            priority: 0,
            prompt_tokens: 0,
            lists: epd_lists(&pb_list, &db_list, &eb_list, &classes),
            loads: Some(idle),
        };
        let now_b = now();
        pa_mask.store(PANIC_URL, SeqCst);
        let (dec_b, later_b) = engine
            .decide_encode_at(&asks_b, EncodeItems::default(), &mut placed, || now_b)
            .expect("fresh pair join isolates pa url() panic");
        assert!(
            matches!(dec_b.decision, Decision::Pick(_)),
            "fresh pair must pick (has_older_latest={has_older_latest}): {:?}",
            dec_b.decision
        );
        drop(DecisionGuard::holding(
            engine,
            GatewayId::LOCAL,
            dec_b,
            later_b,
            now_b,
        ));
        assert_eq!(engine.upkeep_faults(), 1, "one upkeep fault on join");
        assert_eq!(engine.faults(), 0, "no decision fault on join");
        assert!(pool_asked(engine, &pb_list, 0));
        assert!(pool_asked(engine, &db_list, 1));
        assert!(pool_asked(engine, &eb_list, LoadLimits::ENCODERS));

        engine.sweep(now());
        tokio::select! {
            biased;
            turn = &mut turn_a => panic!("ticket woke while pa.url() still panicked: {turn:?}"),
            () = tokio::task::yield_now() => {}
        }

        pa_mask.store(0, SeqCst);
        engine.sweep(now());
        assert_eq!(engine.faults(), 0);
        tokio::select! {
            biased;
            turn = &mut turn_a => assert_eq!(turn, Turn::Now),
            () = tokio::task::yield_now() => {
                panic!(
                    "sweep lost retained idle request snapshot after transient url() panic \
                     (has_older_latest={has_older_latest})"
                );
            }
        }
        assert_eq!(
            engine.upkeep_faults(),
            2,
            "one fault on join and one on panicking sweep (has_older_latest={has_older_latest})"
        );
        engine.give_up(ticket_a, ReleaseReason::ClientGone);
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn two_failed_joins_keep_newer_publication_over_later_timestamp() {
    for test_foreign_registration in [false, true] {
        let adm = || -> Admission {
            serde_json::from_value(json!({
                "load_limits": {
                    "prefill": [{
                        "limit": 4,
                        "metrics": [{ "name": "sent.requests" }, { "name": "load.queued" }],
                    }],
                    "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
                    "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
                },
            }))
            .expect("admission")
        };
        let engine = hosted(&two_model_epd(adm(), adm()));
        let classes = PartnerClasses::number(1, [&[0_u32][..]]);
        let pa_url = "http://pub-order-pa:8000";
        let ea_url = "http://pub-order-ea:8000";
        let pb_url = "http://pub-order-pb:8000";
        let eb_url = "http://pub-order-eb:8000";
        let pa_mask = Arc::new(AtomicU8::new(0));
        let pa = panicking_reads(
            make_worker(pa_url, WorkerType::Prefill),
            Arc::clone(&pa_mask),
        );
        let other_pa = make_worker(pa_url, WorkerType::Prefill);
        let da = make_worker("http://pub-order-da:8000", WorkerType::Decode);
        let ea = make_worker(ea_url, WorkerType::Regular);
        let pb = make_worker(pb_url, WorkerType::Prefill);
        let db = make_worker("http://pub-order-db:8000", WorkerType::Decode);
        let eb = make_worker(eb_url, WorkerType::Regular);

        let snap_at = |pa_queued: i32, pa_at: Instant, pa_src: &Arc<dyn Worker>| {
            let mut pa_load = one_rank_load_reqs_only(pa_queued, 0.0, 0.0);
            pa_load.sampled_at = Some(pa_at);
            LoadSnapshot::from_loads_with_sources_for_test(
                vec![
                    (pa_url.to_owned(), pa_load),
                    (ea_url.to_owned(), one_rank_load_reqs_only(0, 0.0, 0.0)),
                    (pb_url.to_owned(), one_rank_load_reqs_only(0, 0.0, 0.0)),
                    (eb_url.to_owned(), one_rank_load_reqs_only(0, 0.0, 0.0)),
                ],
                |url| (url == pa_url).then(|| Arc::clone(pa_src)),
            )
        };
        let t0 = Instant::now();
        let busy_initial = snap_at(9, t0, &pa);
        let idle_older = snap_at(0, t0 + Duration::from_millis(50), &pa);
        let second_snap = if test_foreign_registration {
            snap_at(9, t0 + Duration::from_millis(80), &other_pa)
        } else {
            snap_at(9, t0 + Duration::from_millis(10), &pa)
        };
        let idle_final = snap_at(0, t0 + Duration::from_millis(90), &pa);

        let pa_list = PublishedList::new(Arc::from([Arc::clone(&pa)]));
        let da_list = PublishedList::new(Arc::from([Arc::clone(&da)]));
        let ea_list = PublishedList::new(Arc::from([Arc::clone(&ea)]));
        let mut placed = EncodePlaced::new();
        let asks_a = EncodeAsks {
            model: MODEL,
            priority: -100,
            prompt_tokens: 0,
            lists: epd_lists(&pa_list, &da_list, &ea_list, &classes),
            loads: Some(busy_initial),
        };
        let (dec_a, _) = engine
            .decide_encode_at(&asks_a, EncodeItems::default(), &mut placed, || t0)
            .expect("model-a queues behind overloaded pa");
        let Decision::Queue(queue_a) = dec_a.decision else {
            panic!(
                "ticket must wait while pa is overloaded: {:?}",
                dec_a.decision
            );
        };
        let ticket_a = Ticket {
            id: queue_a.ticket,
            max_wait_micros: queue_a.max_wait_micros,
        };
        let turn_a = engine.turn(ticket_a);
        tokio::pin!(turn_a);

        pa_mask.store(PANIC_URL, SeqCst);
        for (idx, loads) in [idle_older, second_snap].into_iter().enumerate() {
            let pb_list = PublishedList::new(Arc::from([Arc::clone(&pb)]));
            let db_list = PublishedList::new(Arc::from([Arc::clone(&db)]));
            let eb_list = PublishedList::new(Arc::from([Arc::clone(&eb)]));
            let asks_b = EncodeAsks {
                model: "model-b",
                priority: 0,
                prompt_tokens: 0,
                lists: epd_lists(&pb_list, &db_list, &eb_list, &classes),
                loads: Some(loads),
            };
            let join_at = t0 + Duration::from_millis(60 + idx as u64);
            let (dec_b, later_b) = engine
                .decide_encode_at(&asks_b, EncodeItems::default(), &mut placed, || join_at)
                .expect("fresh pair join isolates pa url() panic");
            assert!(matches!(dec_b.decision, Decision::Pick(_)));
            drop(DecisionGuard::holding(
                engine,
                GatewayId::LOCAL,
                dec_b,
                later_b,
                join_at,
            ));
        }

        pa_mask.store(0, SeqCst);
        engine.sweep(t0 + Duration::from_millis(100));
        if test_foreign_registration {
            tokio::select! {
                biased;
                turn = &mut turn_a => assert_eq!(turn, Turn::Now),
                () = tokio::task::yield_now() => {
                    panic!(
                        "snapshot from a different registration at the same URL overwrote pa's \
                         retained idle report"
                    );
                }
            }
        } else {
            tokio::select! {
                biased;
                turn = &mut turn_a => {
                    panic!(
                        "recovery applied stale older idle report over newer busy publication with \
                         earlier timestamp: {turn:?}"
                    );
                }
                () = tokio::task::yield_now() => {}
            }
            engine.admitted_loads(&idle_final, t0 + Duration::from_millis(110));
            tokio::select! {
                biased;
                turn = &mut turn_a => assert_eq!(turn, Turn::Now),
                () = tokio::task::yield_now() => panic!("newer idle report must reopen the pool"),
            }
        }
        engine.give_up(ticket_a, ReleaseReason::ClientGone);
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn successful_read_clears_retained_retry_snapshot_when_restate_panics() {
    let adm = || -> Admission {
        serde_json::from_value(json!({
            "load_limits": {
                "prefill": [{
                    "limit": 4,
                    "metrics": [{ "name": "sent.requests" }, { "name": "load.queued" }],
                }],
                "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
                "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
            },
            "scheduler": {
                "mode": "enforce",
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
            },
        }))
        .expect("admission")
    };
    let engine = hosted(&two_model_epd(adm(), adm()));
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let pa_url = "http://clear-retain-pa:8000";
    let ea_url = "http://clear-retain-ea:8000";
    let pb_url = "http://clear-retain-pb:8000";
    let eb_url = "http://clear-retain-eb:8000";
    let pa_mask = Arc::new(AtomicU8::new(0));
    let pa = panicking_reads(
        make_worker(pa_url, WorkerType::Prefill),
        Arc::clone(&pa_mask),
    );
    let da = make_worker("http://clear-retain-da:8000", WorkerType::Decode);
    let ea = make_worker(ea_url, WorkerType::Regular);
    let pb = make_worker(pb_url, WorkerType::Prefill);
    let db = make_worker("http://clear-retain-db:8000", WorkerType::Decode);
    let eb = make_worker(eb_url, WorkerType::Regular);

    let snap = |pa_queued: i32| {
        LoadSnapshot::from_loads_for_test(vec![
            (
                pa_url.to_owned(),
                one_rank_load_reqs_only(pa_queued, 0.0, 0.0),
            ),
            (ea_url.to_owned(), one_rank_load_reqs_only(0, 0.0, 0.0)),
            (pb_url.to_owned(), one_rank_load_reqs_only(0, 0.0, 0.0)),
            (eb_url.to_owned(), one_rank_load_reqs_only(0, 0.0, 0.0)),
        ])
    };
    let now = || tokio::time::Instant::now().into_std();
    let pa_list = PublishedList::new(Arc::from([Arc::clone(&pa)]));
    let da_list = PublishedList::new(Arc::from([Arc::clone(&da)]));
    let ea_list = PublishedList::new(Arc::from([Arc::clone(&ea)]));
    let mut placed = EncodePlaced::new();
    let asks_a = EncodeAsks {
        model: MODEL,
        priority: -100,
        prompt_tokens: 0,
        lists: epd_lists(&pa_list, &da_list, &ea_list, &classes),
        loads: Some(snap(9)),
    };
    let (dec_a, _) = engine
        .decide_encode_at(&asks_a, EncodeItems::default(), &mut placed, now)
        .expect("model-a queues behind overloaded pa");
    let Decision::Queue(queue_a) = dec_a.decision else {
        panic!(
            "ticket must wait while pa is overloaded: {:?}",
            dec_a.decision
        );
    };
    let ticket_a = Ticket {
        id: queue_a.ticket,
        max_wait_micros: queue_a.max_wait_micros,
    };
    let turn_a = engine.turn(ticket_a);
    tokio::pin!(turn_a);

    tokio::time::advance(Duration::from_millis(1)).await;
    let idle = snap(0);
    let idle_weak = Arc::downgrade(&idle);
    let pb_list = PublishedList::new(Arc::from([Arc::clone(&pb)]));
    let db_list = PublishedList::new(Arc::from([Arc::clone(&db)]));
    let eb_list = PublishedList::new(Arc::from([Arc::clone(&eb)]));
    let asks_b = EncodeAsks {
        model: "model-b",
        priority: 0,
        prompt_tokens: 0,
        lists: epd_lists(&pb_list, &db_list, &eb_list, &classes),
        loads: Some(idle),
    };
    let now_b = now();
    pa_mask.store(PANIC_URL, SeqCst);
    let (dec_b, later_b) = engine
        .decide_encode_at(&asks_b, EncodeItems::default(), &mut placed, || now_b)
        .expect("fresh pair join isolates pa url() panic");
    assert!(matches!(dec_b.decision, Decision::Pick(_)));
    drop(asks_b);
    drop(DecisionGuard::holding(
        engine,
        GatewayId::LOCAL,
        dec_b,
        later_b,
        now_b,
    ));
    assert_eq!(
        idle_weak.strong_count(),
        1,
        "unread request snapshot must stay retained in retry after url() panic"
    );

    pa_mask.store(PANIC_ROUTING_STATE, SeqCst);
    engine.sweep(now());
    assert_eq!(
        idle_weak.strong_count(),
        0,
        "consumed retry snapshot must be cleared once Held::read succeeds even if routing_state() panics"
    );
    assert_eq!(engine.upkeep_faults(), 2);
    tokio::select! {
        biased;
        turn = &mut turn_a => panic!("ticket must not wake while routing_state() panics: {turn:?}"),
        () = tokio::task::yield_now() => {}
    }

    pa_mask.store(0, SeqCst);
    let b_only = LoadSnapshot::from_loads_for_test(vec![(
        pb_url.to_owned(),
        one_rank_load_reqs_only(0, 0.0, 0.0),
    )]);
    engine.admitted_loads(&b_only, now());
    tokio::select! {
        biased;
        turn = &mut turn_a => assert_eq!(turn, Turn::Now),
        () = tokio::task::yield_now() => {
            panic!("key must stay pending in retry and restate from stored report after routing_state() recovers");
        }
    }
    engine.give_up(ticket_a, ReleaseReason::ClientGone);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn transient_automatic_rebind_url_panic_retains_idle_snapshot_for_sweep() {
    let adm = || -> Admission {
        serde_json::from_value(json!({
            "load_limits": {
                "prefill": [{
                    "limit": 4,
                    "metrics": [{ "name": "sent.requests" }, { "name": "load.queued" }],
                }],
                "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
                "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
            },
            "scheduler": {
                "mode": "enforce",
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
            },
        }))
        .expect("admission")
    };
    let engine = hosted(&two_model_epd(adm(), adm()));
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let b_url = "http://rebind-retain-b:8000";
    let ea_url = "http://rebind-retain-ea:8000";
    let pb_url = "http://rebind-retain-pb:8000";
    let eb_url = "http://rebind-retain-eb:8000";

    let mask_b = Arc::new(AtomicU8::new(0));
    let wb = panicking_reads(make_worker(b_url, WorkerType::Prefill), Arc::clone(&mask_b));
    let da = make_worker("http://rebind-retain-da:8000", WorkerType::Decode);
    let ea = make_worker(ea_url, WorkerType::Regular);
    let pb = make_worker(pb_url, WorkerType::Prefill);
    let db = make_worker("http://rebind-retain-db:8000", WorkerType::Decode);
    let eb = make_worker(eb_url, WorkerType::Regular);

    let snap = |b_queued: i32, src: &Arc<dyn Worker>| {
        LoadSnapshot::from_loads_with_sources_for_test(
            vec![
                (
                    b_url.to_owned(),
                    one_rank_load_reqs_only(b_queued, 0.0, 0.0),
                ),
                (ea_url.to_owned(), one_rank_load_reqs_only(0, 0.0, 0.0)),
                (pb_url.to_owned(), one_rank_load_reqs_only(0, 0.0, 0.0)),
                (eb_url.to_owned(), one_rank_load_reqs_only(0, 0.0, 0.0)),
            ],
            |url| (url == b_url).then(|| Arc::clone(src)),
        )
    };

    let b_list = PublishedList::new(Arc::from([Arc::clone(&wb)]));
    let da_list = PublishedList::new(Arc::from([Arc::clone(&da)]));
    let ea_list = PublishedList::new(Arc::from([Arc::clone(&ea)]));
    let mut placed = EncodePlaced::new();
    let asks_busy = EncodeAsks {
        model: MODEL,
        priority: -100,
        prompt_tokens: 0,
        lists: epd_lists(&b_list, &da_list, &ea_list, &classes),
        loads: Some(snap(9, &wb)),
    };
    let (dec_a, _) = engine
        .decide_encode_at(
            &asks_busy,
            EncodeItems::default(),
            &mut placed,
            Instant::now,
        )
        .expect("model-a queues behind busy B");
    let Decision::Queue(queue_a) = dec_a.decision else {
        panic!("ticket must queue behind busy B: {:?}", dec_a.decision);
    };
    let ticket_a = Ticket {
        id: queue_a.ticket,
        max_wait_micros: queue_a.max_wait_micros,
    };
    let turn_a = engine.turn(ticket_a);
    tokio::pin!(turn_a);
    tokio::select! {
        biased;
        turn = &mut turn_a => panic!("ticket woke before idle snapshot arrived: {turn:?}"),
        () = tokio::task::yield_now() => {}
    }

    let wa = make_worker(b_url, WorkerType::Prefill);
    wa.set_status(WorkerStatus::NotReady);
    let a_list = PublishedList::new(Arc::from([Arc::clone(&wa)]));
    let asks_rebind = EncodeAsks {
        model: MODEL,
        priority: 0,
        prompt_tokens: 0,
        lists: epd_lists(&a_list, &da_list, &ea_list, &classes),
        loads: None,
    };
    let _ = engine
        .decide_encode_at(
            &asks_rebind,
            EncodeItems::default(),
            &mut placed,
            Instant::now,
        )
        .expect("NotReady A binds at same key");
    drop(asks_rebind);
    drop(a_list);

    let idle = snap(0, &wb);
    let idle_weak = Arc::downgrade(&idle);
    let pb_list = PublishedList::new(Arc::from([Arc::clone(&pb)]));
    let db_list = PublishedList::new(Arc::from([Arc::clone(&db)]));
    let eb_list = PublishedList::new(Arc::from([Arc::clone(&eb)]));
    let asks_b = EncodeAsks {
        model: "model-b",
        priority: 0,
        prompt_tokens: 0,
        lists: epd_lists(&pb_list, &db_list, &eb_list, &classes),
        loads: Some(idle),
    };
    let now_b = Instant::now();
    mask_b.store(PANIC_URL, SeqCst);
    let (dec_b, later_b) = engine
        .decide_encode_at(&asks_b, EncodeItems::default(), &mut placed, || now_b)
        .expect("cold pair join isolates B url() panic during automatic rebind");
    assert!(matches!(dec_b.decision, Decision::Pick(_)));
    drop(asks_b);
    drop(DecisionGuard::holding(
        engine,
        GatewayId::LOCAL,
        dec_b,
        later_b,
        now_b,
    ));
    assert_eq!(engine.upkeep_faults(), 1);
    assert_eq!(engine.faults(), 0);
    let retained_while_suspended = idle_weak.strong_count();
    tokio::select! {
        biased;
        turn = &mut turn_a => panic!("ticket must not wake while B is suspended: {turn:?}"),
        () = tokio::task::yield_now() => {}
    }

    mask_b.store(0, SeqCst);
    engine.sweep(Instant::now());
    assert_eq!(engine.upkeep_faults(), 1);
    assert_eq!(engine.faults(), 0);
    tokio::select! {
        biased;
        turn = &mut turn_a => assert_eq!(turn, Turn::Now),
        () = tokio::task::yield_now() => {
            panic!(
                "recovery sweep lost B's idle snapshot after transient automatic-rebind url() panic"
            );
        }
    }
    assert_eq!(
        retained_while_suspended, 1,
        "idle snapshot matching surviving B must stay retained through suspension"
    );
    assert_eq!(
        idle_weak.strong_count(),
        0,
        "recovery sweep must release retained idle snapshot once applied"
    );

    let mut prefill_use = None;
    engine.admission_load_limits(|u| {
        if u.admission == "batch_a" && u.role == "prefill" {
            prefill_use = Some((u.used, u.workers));
        }
    });
    assert_eq!(
        prefill_use,
        Some((0.0, 1)),
        "recovered B must restore its idle report and count a free slot without another publication"
    );

    let admit = PlaceRequest {
        priority: -100,
        ticket: Some(ticket_a),
        ..PlaceRequest::of(
            MODEL,
            WorkerLists::Encode(epd_lists(&b_list, &da_list, &ea_list, &classes)),
        )
    };
    let placed_a = engine
        .place(&admit)
        .expect("turned ticket must admit cleanly onto recovered B without another publication");
    drop(placed_a);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn moved_url_automatic_rebind_url_panic_retains_newer_busy_snapshot_without_granting_turn() {
    let adm = || -> Admission {
        serde_json::from_value(json!({
            "load_limits": {
                "prefill": [{
                    "limit": 4,
                    "metrics": [{ "name": "sent.requests" }, { "name": "load.queued" }],
                }],
                "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
                "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
            },
            "scheduler": {
                "mode": "enforce",
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [{ "priority": -1, "size": 8, "timeout_ms": 60_000 }],
            },
        }))
        .expect("admission")
    };
    let fact = |id: u64| FixedFacts {
        id: Some(WorkerId(id)),
        ..FixedFacts::default()
    };
    let engine = hosted(&two_model_epd(adm(), adm()));
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let b_url = "http://rebind-move-b:8000";
    let a_url = "http://rebind-move-a:8000";
    let ea_url = "http://rebind-move-ea:8000";
    let pb_url = "http://rebind-move-pb:8000";
    let eb_url = "http://rebind-move-eb:8000";

    let mask_b = Arc::new(AtomicU8::new(0));
    let wb = panicking_reads(make_worker(b_url, WorkerType::Prefill), Arc::clone(&mask_b));
    let wa = make_worker(a_url, WorkerType::Prefill);
    wa.set_status(WorkerStatus::NotReady);
    let da = make_worker("http://rebind-move-da:8000", WorkerType::Decode);
    let ea = make_worker(ea_url, WorkerType::Regular);
    let pb = make_worker(pb_url, WorkerType::Prefill);
    let db = make_worker("http://rebind-move-db:8000", WorkerType::Decode);
    let eb = make_worker(eb_url, WorkerType::Regular);

    let t0 = Instant::now();
    let t1 = t0 + Duration::from_millis(100);
    let t2 = t0 + Duration::from_millis(200);
    let t3 = t0 + Duration::from_millis(300);
    let t4 = t0 + Duration::from_millis(400);
    let t5 = t0 + Duration::from_millis(500);
    let snap = |b_queued: i32, at: Instant, src: &Arc<dyn Worker>| {
        let mut b_load = one_rank_load_reqs_only(b_queued, 0.0, 0.0);
        b_load.sampled_at = Some(at);
        let mut zero_load = one_rank_load_reqs_only(0, 0.0, 0.0);
        zero_load.sampled_at = Some(at);
        LoadSnapshot::from_loads_with_sources_for_test(
            vec![
                (b_url.to_owned(), b_load),
                (ea_url.to_owned(), zero_load.clone()),
                (pb_url.to_owned(), zero_load.clone()),
                (eb_url.to_owned(), zero_load),
            ],
            |url| (url == b_url).then(|| Arc::clone(src)),
        )
    };

    let b_list = PublishedList::stating(Arc::from([Arc::clone(&wb)]), Box::from([fact(42)]));
    let da_list = PublishedList::new(Arc::from([Arc::clone(&da)]));
    let ea_list = PublishedList::new(Arc::from([Arc::clone(&ea)]));
    let mut placed = EncodePlaced::new();
    let asks_initial = EncodeAsks {
        model: MODEL,
        priority: -100,
        prompt_tokens: 0,
        lists: epd_lists(&b_list, &da_list, &ea_list, &classes),
        loads: Some(snap(9, t0, &wb)),
    };
    let (dec_a, _) = engine
        .decide_encode_at(&asks_initial, EncodeItems::default(), &mut placed, || t0)
        .expect("model-a queues behind busy B");
    let Decision::Queue(queue_a) = dec_a.decision else {
        panic!("ticket must queue behind busy B: {:?}", dec_a.decision);
    };
    let ticket_a = Ticket {
        id: queue_a.ticket,
        max_wait_micros: queue_a.max_wait_micros,
    };
    let turn_a = engine.turn(ticket_a);
    tokio::pin!(turn_a);
    tokio::select! {
        biased;
        turn = &mut turn_a => panic!("ticket woke before B became idle: {turn:?}"),
        () = tokio::task::yield_now() => {}
    }

    let a_list = PublishedList::stating(Arc::from([Arc::clone(&wa)]), Box::from([fact(42)]));
    let asks_move = EncodeAsks {
        model: MODEL,
        priority: 0,
        prompt_tokens: 0,
        lists: epd_lists(&a_list, &da_list, &ea_list, &classes),
        loads: None,
    };
    let _ = engine
        .decide_encode_at(&asks_move, EncodeItems::default(), &mut placed, || t0)
        .expect("same-ID NotReady A at a_url binds the key");
    drop(asks_move);
    drop(a_list);

    let older_idle = snap(0, t1, &wb);
    engine.reported(&older_idle, t1);
    tokio::select! {
        biased;
        turn = &mut turn_a => panic!("ticket must not wake while expired A holds key: {turn:?}"),
        () = tokio::task::yield_now() => {}
    }

    let newer_busy = snap(9, t2, &wb);
    let newer_busy_weak = Arc::downgrade(&newer_busy);
    let pb_list = PublishedList::new(Arc::from([Arc::clone(&pb)]));
    let db_list = PublishedList::new(Arc::from([Arc::clone(&db)]));
    let eb_list = PublishedList::new(Arc::from([Arc::clone(&eb)]));
    let asks_b = EncodeAsks {
        model: "model-b",
        priority: 0,
        prompt_tokens: 0,
        lists: epd_lists(&pb_list, &db_list, &eb_list, &classes),
        loads: Some(newer_busy),
    };
    mask_b.store(PANIC_URL, SeqCst);
    let (dec_b, later_b) = engine
        .decide_encode_at(&asks_b, EncodeItems::default(), &mut placed, || t2)
        .expect("cold pair join isolates B url() panic during moved-URL automatic rebind");
    assert!(matches!(dec_b.decision, Decision::Pick(_)));
    drop(asks_b);
    drop(DecisionGuard::holding(
        engine,
        GatewayId::LOCAL,
        dec_b,
        later_b,
        t2,
    ));
    assert_eq!(engine.upkeep_faults(), 1);
    assert_eq!(engine.faults(), 0);

    engine.sweep(t3);
    assert_eq!(engine.upkeep_faults(), 2);
    assert_eq!(engine.faults(), 0);
    let retained_after_second_fail = newer_busy_weak.strong_count();

    mask_b.store(0, SeqCst);
    engine.sweep(t4);
    assert_eq!(engine.upkeep_faults(), 2);
    assert_eq!(engine.faults(), 0);
    tokio::select! {
        biased;
        turn = &mut turn_a => {
            panic!("recovery sweep replayed older idle B from latest and granted turn to busy B: {turn:?}");
        }
        () = tokio::task::yield_now() => {}
    }
    assert_eq!(
        retained_after_second_fail, 1,
        "newer busy snapshot for moved-URL B must stay retained across repeated suspension failures"
    );
    assert_eq!(
        newer_busy_weak.strong_count(),
        0,
        "recovery sweep must release retained busy snapshot once applied"
    );

    let mut prefill_use = None;
    engine.admission_load_limits(|u| {
        if u.admission == "batch_a" && u.role == "prefill" {
            prefill_use = Some((u.used, u.workers));
        }
    });
    assert_eq!(
        prefill_use,
        Some((9.0, 1)),
        "recovered B must apply its newer busy snapshot rather than older idle latest"
    );

    engine.reported(&snap(0, t5, &wb), t5);
    tokio::select! {
        biased;
        turn = &mut turn_a => assert_eq!(turn, Turn::Now),
        () = tokio::task::yield_now() => {
            panic!("queued ticket must still wake once a genuine newer idle report arrives");
        }
    }
    drop((b_list, da_list, ea_list, pb_list, db_list, eb_list));
}
