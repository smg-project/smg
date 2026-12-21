use std::{
    sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
    time::Duration,
};

use smg_worker::{
    identity::basic::RequestCompletionSink,
    load::state::{one_rank_load_reqs_only, LoadSnapshot},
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
        in_process::{tickets::tests::at_the_file, LendsLists},
        view::{Constraints, Identity},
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
        prefill_classes: &[1, 1][..prefill.lent().workers.len()],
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

fn arm_rebind_panic_on(target_url: String) {
    admission::on_rebind(move |worker| {
        assert_ne!(
            worker.url(),
            target_url,
            "simulated decode rebind metadata panic"
        );
        arm_rebind_panic_on(target_url);
    });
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
}

impl RequestCompletionSink for DropsLoudly {
    fn request_completed(&self, _worker: &dyn Worker) {}
}

impl Drop for DropsLoudly {
    fn drop(&mut self) {
        if self.armed.load(SeqCst) {
            self.fired.store(true, SeqCst);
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
    engine.admitted_loads(&snap(9), Instant::now());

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
    let clear = snap(0);
    let _ = lists2.decide(
        engine,
        Some(&clear),
        Instant::now(),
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
        Instant::now(),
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
#[allow(clippy::absolute_paths)]
async fn concurrent_other_model_join_does_not_wake_mid_batch_pair_unstaffed() {
    let load_limits = json!({
        "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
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

    let pa = make_worker("http://conc-pa:8000", WorkerType::Prefill);
    let da = make_worker("http://conc-da:8000", WorkerType::Decode);
    let ea = make_worker("http://conc-ea:8000", WorkerType::Regular);
    let pb = make_worker("http://conc-pb:8000", WorkerType::Prefill);
    let db = make_worker("http://conc-db:8000", WorkerType::Decode);
    let eb = make_worker("http://conc-eb:8000", WorkerType::Regular);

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
    let _pa_lease = engine
        .place(&request(
            -100,
            0,
            None,
            WorkerLists::Encode(epd_lists(&pa1, &da_pop1, &ea1, &classes)),
        ))
        .expect("fills model-a prefill");
    let Err(Unplaced::Held(ticket_a)) = engine.place(&request(
        -100,
        0,
        None,
        WorkerLists::Encode(epd_lists(&pa1, &da_pop1, &ea1, &classes)),
    )) else {
        panic!("model-a ticket must wait while prefill is full");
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

    let pa2 = PublishedList::new(Arc::from([Arc::clone(&pa)]));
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

    let b_pb2 = PublishedList::new(Arc::from([Arc::clone(&pb)]));

    let (tx_a_in_batch, rx_a_in_batch) = std::sync::mpsc::channel();
    let (tx_b_probed, rx_b_probed) = std::sync::mpsc::channel();

    let b_thread = std::thread::spawn(move || {
        rx_a_in_batch
            .recv_timeout(Duration::from_secs(1))
            .expect("A should enter batch");
        assert!(
            engine
                .document
                .load()
                .spec
                .engine()
                .admitted()
                .unwrap()
                .is_locked(),
            "A must be holding kept"
        );
        tx_b_probed.send(()).unwrap();

        let classes_b = PartnerClasses::number(1, [&[0_u32, 1][..]]);
        let req_b = PlaceRequest {
            priority: 0,
            ..PlaceRequest::of(
                "model-b",
                WorkerLists::Encode(epd_lists(&b_pb2, &db1_b, &eb1_b, &classes_b)),
            )
        };
        let placed = engine.place(&req_b);
        assert!(
            placed.is_ok(),
            "concurrent model-b join must succeed: {placed:?}"
        );
        assert!(pool_asked(engine, &b_pb2, 0));
    });

    drop(da_pop1);
    admission::on_rebind(move |worker| {
        if worker.url() == "http://conc-da:8000" {
            tx_a_in_batch.send(()).unwrap();
            rx_b_probed
                .recv_timeout(Duration::from_secs(1))
                .expect("B should probe and resume");
        }
    });

    let placed_a = engine.place(&request(
        0,
        0,
        None,
        WorkerLists::Encode(epd_lists(&pa2, &da_pop2, &ea2, &classes)),
    ));
    admission::on_rebind(|_| {});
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
    engine.admitted_loads(&snap(9), Instant::now());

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
    let asks = EncodeAsks {
        model: MODEL,
        priority: 0,
        prompt_tokens: 0,
        lists: epd_lists(&p2, &d2, &e2, &classes),
        loads: Some(snap(0)),
    };
    arm_rebind_panic_on(d_url.to_owned());
    let mut placed = EncodePlaced::new();
    let res = engine.decide_encode_at(&asks, EncodeItems::default(), &mut placed, Instant::now);
    admission::on_rebind(|_| {});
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
    engine.admitted_loads(&snap(9), Instant::now());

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
    let asks = EncodeAsks {
        model: MODEL,
        priority: 0,
        prompt_tokens: 0,
        lists: epd_lists(&p_list2, &d_list2, &e_list2, &classes),
        loads: Some(snap(0)),
    };
    admission::at_the_put_out_look(|| panic!("simulated routing_state panic"));
    let mut placed = EncodePlaced::new();
    let res = engine.decide_encode_at(&asks, EncodeItems::default(), &mut placed, Instant::now);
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
