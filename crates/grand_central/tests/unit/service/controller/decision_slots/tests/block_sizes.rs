use smg_worker::registry::WorkerRegistry;

use super::*;
use crate::{
    service::controller::frame_block_sizes::{SharedSaid, MAX_MODELS, MAX_STATED_PER_MODEL},
    tests::logs::CapturedLogs,
    worker_host::tests::block_size_of_record,
};

const MISMATCH_LINE: &str = "is not this model's block size of record";
const CAP_LINE: &str = "reached the controller's tracking bound";

fn sized_frame(
    model: &str,
    id: u8,
    hash_kind: proto::HashKind,
    block_size: u32,
) -> proto::DecideRequest {
    let mut request = frame_for(model, id, u64::from(id));
    let facts = request.facts.as_mut().expect("the case's frame has facts");
    facts.hash_kind = hash_kind.into();
    facts.block_size = block_size;
    facts.block_hashes = vec![1, 2];
    facts.prompt_tokens = 32;
    request
}

fn answer(decider: &mut Deciding, bed: &Bed, request: proto::DecideRequest, gateway: GatewayId) {
    let handed = decider.answer(checked(request), gateway, bed.script.taken);
    assert!(
        matches!(handed, wire::Decided::Decision { .. }),
        "expected a decision, got {handed:?}"
    );
}

#[test]
fn a_frame_stating_16_against_recorded_256_warns_once_and_256_warns_never() {
    let bed = bed(Some(preset("cache_aware", 1)), true, (1, 8), []);
    let tables = bed.reads.objects.kv_tables().expect("tables attached");
    block_size_of_record(&tables, MODEL, Some(256));
    let mut decider = deciding(&bed);
    let logs = CapturedLogs::start();

    answer(
        &mut decider,
        &bed,
        sized_frame(MODEL, 1, proto::HashKind::Token, 256),
        GATEWAY,
    );
    answer(
        &mut decider,
        &bed,
        sized_frame(MODEL, 2, proto::HashKind::Token, 0),
        GATEWAY,
    );
    answer(
        &mut decider,
        &bed,
        sized_frame(MODEL, 3, proto::HashKind::Text, 64),
        GATEWAY,
    );
    let before = logs.text();
    assert_eq!(before.matches(MISMATCH_LINE).count(), 0, "{before}");

    for id in 4..=9 {
        answer(
            &mut decider,
            &bed,
            sized_frame(MODEL, id, proto::HashKind::Token, 16),
            GATEWAY,
        );
    }
    answer(
        &mut decider,
        &bed,
        sized_frame(MODEL, 10, proto::HashKind::Token, 256),
        GATEWAY,
    );
    answer(
        &mut decider,
        &bed,
        sized_frame(MODEL, 11, proto::HashKind::Token, 16),
        GATEWAY,
    );

    let after = logs.text();
    assert_eq!(after.matches(MISMATCH_LINE).count(), 1, "{after}");
    assert_eq!(after.matches(" WARN ").count(), 1, "{after}");
    assert!(
        after.contains("model=model-a")
            && after.contains("frame_block_size=16")
            && after.contains("recorded_block_size=256"),
        "{after}"
    );
}

#[test]
fn two_gateways_stating_two_mismatched_sizes_warn_once_each() {
    let bed = bed(Some(preset("cache_aware", 1)), true, (1, 8), []);
    let tables = bed.reads.objects.kv_tables().expect("tables attached");
    block_size_of_record(&tables, MODEL, Some(256));
    let mut decider = deciding(&bed);
    let logs = CapturedLogs::start();

    for round in 1..=20u8 {
        answer(
            &mut decider,
            &bed,
            sized_frame(MODEL, round * 2, proto::HashKind::Token, 16),
            GATEWAY,
        );
        answer(
            &mut decider,
            &bed,
            sized_frame(MODEL, round * 2 + 1, proto::HashKind::Token, 64),
            OTHER,
        );
    }

    let text = logs.text();
    assert_eq!(text.matches(MISMATCH_LINE).count(), 2, "{text}");
    assert_eq!(
        text.matches("frame_block_size=16 recorded_block_size=256")
            .count(),
        1,
        "{text}"
    );
    assert_eq!(
        text.matches("frame_block_size=64 recorded_block_size=256")
            .count(),
        1,
        "{text}"
    );
}

#[test]
fn a_size_of_record_that_moves_or_leaves_and_returns_warns_anew() {
    let bed = bed(Some(preset("cache_aware", 1)), true, (1, 8), []);
    let tables = bed.reads.objects.kv_tables().expect("tables attached");
    let mut decider = deciding(&bed);
    let logs = CapturedLogs::start();

    answer(
        &mut decider,
        &bed,
        sized_frame(MODEL, 1, proto::HashKind::Token, 16),
        GATEWAY,
    );
    assert_eq!(logs.text().matches(MISMATCH_LINE).count(), 0);

    block_size_of_record(&tables, MODEL, Some(64));
    answer(
        &mut decider,
        &bed,
        sized_frame(MODEL, 2, proto::HashKind::Token, 16),
        GATEWAY,
    );
    assert_eq!(logs.text().matches(MISMATCH_LINE).count(), 1);

    block_size_of_record(&tables, MODEL, Some(256));
    answer(
        &mut decider,
        &bed,
        sized_frame(MODEL, 3, proto::HashKind::Token, 16),
        GATEWAY,
    );
    answer(
        &mut decider,
        &bed,
        sized_frame(MODEL, 4, proto::HashKind::Token, 16),
        GATEWAY,
    );
    assert_eq!(logs.text().matches(MISMATCH_LINE).count(), 2);

    block_size_of_record(&tables, "model-b", Some(128));
    answer(
        &mut decider,
        &bed,
        sized_frame(MODEL, 5, proto::HashKind::Token, 16),
        GATEWAY,
    );
    assert_eq!(logs.text().matches(MISMATCH_LINE).count(), 2);

    block_size_of_record(&tables, MODEL, None);
    answer(
        &mut decider,
        &bed,
        sized_frame(MODEL, 6, proto::HashKind::Token, 16),
        GATEWAY,
    );
    assert_eq!(logs.text().matches(MISMATCH_LINE).count(), 2);

    block_size_of_record(&tables, MODEL, Some(256));
    answer(
        &mut decider,
        &bed,
        sized_frame(MODEL, 7, proto::HashKind::Token, 16),
        GATEWAY,
    );
    assert_eq!(logs.text().matches(MISMATCH_LINE).count(), 3);
}

#[test]
fn distinct_mismatched_sizes_past_the_per_model_cap_stop_warning() {
    let bed = bed(Some(preset("cache_aware", 1)), true, (1, 8), []);
    let tables = bed.reads.objects.kv_tables().expect("tables attached");
    block_size_of_record(&tables, MODEL, Some(256));
    block_size_of_record(&tables, "model-b", Some(128));
    let mut decider = deciding(&bed);
    let logs = CapturedLogs::start();

    let total = u32::try_from(MAX_STATED_PER_MODEL + 10).expect("small cap");
    for pass in 0..2 {
        for size in 1..=total {
            let id = u8::try_from(pass * 64 + size).expect("fits in u8");
            answer(
                &mut decider,
                &bed,
                sized_frame(MODEL, id, proto::HashKind::Token, size),
                GATEWAY,
            );
        }
    }

    let text = logs.text();
    assert_eq!(
        text.matches(MISMATCH_LINE).count(),
        MAX_STATED_PER_MODEL,
        "{text}"
    );
    assert_eq!(text.matches(CAP_LINE).count(), 1, "{text}");

    answer(
        &mut decider,
        &bed,
        sized_frame("model-b", 200, proto::HashKind::Token, 16),
        GATEWAY,
    );
    assert_eq!(
        logs.text().matches(MISMATCH_LINE).count(),
        MAX_STATED_PER_MODEL + 1
    );

    block_size_of_record(&tables, MODEL, Some(512));
    answer(
        &mut decider,
        &bed,
        sized_frame(MODEL, 201, proto::HashKind::Token, 16),
        GATEWAY,
    );
    assert_eq!(
        logs.text().matches(MISMATCH_LINE).count(),
        MAX_STATED_PER_MODEL + 2
    );
}

#[test]
fn models_past_the_model_cap_stop_warning_until_a_model_leaves() {
    let bed = bed(Some(preset("cache_aware", 1)), true, (1, 8), []);
    let tables = bed.reads.objects.kv_tables().expect("tables attached");
    for index in 0..(MAX_MODELS + 5) {
        block_size_of_record(&tables, &format!("m-{index}"), Some(256));
    }
    let mut decider = deciding(&bed);
    let logs = CapturedLogs::start();

    for _ in 0..2 {
        for index in 0..(MAX_MODELS + 5) {
            let id = u8::try_from(index % 200 + 1).expect("fits in u8");
            answer(
                &mut decider,
                &bed,
                sized_frame(&format!("m-{index}"), id, proto::HashKind::Token, 16),
                GATEWAY,
            );
        }
    }

    let text = logs.text();
    assert_eq!(text.matches(MISMATCH_LINE).count(), MAX_MODELS, "{text}");
    assert_eq!(text.matches(CAP_LINE).count(), 1, "{text}");

    block_size_of_record(&tables, "m-0", None);
    let overflow = format!("m-{MAX_MODELS}");
    answer(
        &mut decider,
        &bed,
        sized_frame(&overflow, 210, proto::HashKind::Token, 16),
        GATEWAY,
    );
    assert_eq!(logs.text().matches(MISMATCH_LINE).count(), MAX_MODELS + 1);
}

#[test]
fn two_deciders_sharing_state_warn_only_once_for_the_same_mismatch() {
    let bed = bed(Some(preset("cache_aware", 1)), true, (1, 8), []);
    let tables = bed.reads.objects.kv_tables().expect("tables attached");
    block_size_of_record(&tables, MODEL, Some(256));
    let mut first = deciding(&bed);
    let mut second = deciding(&bed);
    second.shared = Arc::clone(&first.shared);
    let logs = CapturedLogs::start();

    answer(
        &mut first,
        &bed,
        sized_frame(MODEL, 1, proto::HashKind::Token, 16),
        GATEWAY,
    );
    answer(
        &mut second,
        &bed,
        sized_frame(MODEL, 2, proto::HashKind::Token, 16),
        GATEWAY,
    );

    let text = logs.text();
    assert_eq!(text.matches(MISMATCH_LINE).count(), 1, "{text}");
}

#[test]
fn undecided_frames_and_objects_without_kv_tables_do_not_warn() {
    let logs = CapturedLogs::start();

    let not_leader = bed(Some(preset("cache_aware", 1)), false, (1, 8), []);
    let tables = not_leader
        .reads
        .objects
        .kv_tables()
        .expect("tables attached");
    block_size_of_record(&tables, MODEL, Some(256));
    let mut decider = deciding(&not_leader);
    let handed = decider.answer(
        checked(sized_frame(MODEL, 1, proto::HashKind::Token, 16)),
        GATEWAY,
        not_leader.script.taken,
    );
    assert_eq!(busy(&handed.frame()), Reason::NotLeader);

    let no_spec = bed(None, true, (1, 8), []);
    let tables = no_spec.reads.objects.kv_tables().expect("tables attached");
    block_size_of_record(&tables, MODEL, Some(256));
    let mut decider = deciding(&no_spec);
    let handed = decider.answer(
        checked(sized_frame(MODEL, 2, proto::HashKind::Token, 16)),
        GATEWAY,
        no_spec.script.taken,
    );
    assert_eq!(busy(&handed.frame()), Reason::Unspecified);

    let leading = bed(Some(preset("cache_aware", 1)), true, (1, 8), []);
    let tables = leading.reads.objects.kv_tables().expect("tables attached");
    block_size_of_record(&tables, MODEL, Some(256));
    let mut decider = deciding(&leading);
    let encode = phased(
        sized_frame(MODEL, 3, proto::HashKind::Token, 16),
        proto::Phase::Encode,
    );
    let handed = decider.answer(checked(encode), GATEWAY, leading.script.taken);
    assert_eq!(busy(&handed.frame()), Reason::Unspecified);
    let expired = budgeted(
        sized_frame(MODEL, 4, proto::HashKind::Token, 16),
        Duration::ZERO,
    );
    let handed = decider.answer(checked(expired), GATEWAY, leading.script.taken);
    assert_eq!(busy(&handed.frame()), Reason::BudgetGoneOnArrival);

    let bare = Arc::new(Objects::new(Arc::new(WorkerRegistry::new())));
    let mut bare_decider = deciding(&leading);
    bare_decider.reads.objects = bare;
    bare_decider.block_sizes = FrameBlockSizes::of(None);
    answer(
        &mut bare_decider,
        &leading,
        sized_frame(MODEL, 5, proto::HashKind::Token, 16),
        GATEWAY,
    );

    let text = logs.text();
    assert_eq!(text.matches(MISMATCH_LINE).count(), 0, "{text}");
}

#[test]
fn a_frame_for_a_workers_secondary_model_checks_and_dedups_under_the_primary_model() {
    let bed = bed(Some(preset("cache_aware", 1)), true, (1, 8), []);
    serving(
        &bed.store,
        &bed.reads.objects,
        "multi",
        &["primary-model", "secondary-model"],
        Role::Single,
        WireModes::HTTP,
    );
    let tables = bed.reads.objects.kv_tables().expect("tables attached");
    block_size_of_record(&tables, "primary-model", Some(256));
    let mut decider = deciding(&bed);
    let logs = CapturedLogs::start();

    answer(
        &mut decider,
        &bed,
        sized_frame("secondary-model", 1, proto::HashKind::Token, 256),
        GATEWAY,
    );
    assert_eq!(logs.text().matches(MISMATCH_LINE).count(), 0);

    answer(
        &mut decider,
        &bed,
        sized_frame("secondary-model", 2, proto::HashKind::Token, 16),
        GATEWAY,
    );
    let after_secondary = logs.text();
    assert_eq!(
        after_secondary.matches(MISMATCH_LINE).count(),
        1,
        "{after_secondary}"
    );
    assert!(
        after_secondary.contains("model=primary-model")
            && after_secondary.contains("frame_block_size=16")
            && after_secondary.contains("recorded_block_size=256"),
        "{after_secondary}"
    );

    answer(
        &mut decider,
        &bed,
        sized_frame("primary-model", 3, proto::HashKind::Token, 16),
        GATEWAY,
    );
    answer(
        &mut decider,
        &bed,
        sized_frame("secondary-model", 4, proto::HashKind::Token, 16),
        GATEWAY,
    );
    let text = logs.text();
    assert_eq!(text.matches(MISMATCH_LINE).count(), 1, "{text}");
}

#[test]
fn forgetting_and_restoring_the_same_size_without_an_intervening_decision_warns_anew() {
    let bed = bed(Some(preset("cache_aware", 1)), true, (1, 8), []);
    let tables = bed.reads.objects.kv_tables().expect("tables attached");
    block_size_of_record(&tables, MODEL, Some(256));
    let mut decider = deciding(&bed);
    let logs = CapturedLogs::start();

    answer(
        &mut decider,
        &bed,
        sized_frame(MODEL, 1, proto::HashKind::Token, 16),
        GATEWAY,
    );
    assert_eq!(logs.text().matches(MISMATCH_LINE).count(), 1);

    block_size_of_record(&tables, MODEL, None);
    block_size_of_record(&tables, MODEL, Some(256));
    answer(
        &mut decider,
        &bed,
        sized_frame(MODEL, 2, proto::HashKind::Token, 16),
        GATEWAY,
    );
    assert_eq!(logs.text().matches(MISMATCH_LINE).count(), 2);

    let cap = u32::try_from(MAX_STATED_PER_MODEL + 1).expect("small cap");
    for size in 1..=cap {
        let id = u8::try_from(10 + size).expect("fits in u8");
        answer(
            &mut decider,
            &bed,
            sized_frame(MODEL, id, proto::HashKind::Token, size),
            GATEWAY,
        );
    }
    let before = logs.text().matches(MISMATCH_LINE).count();
    assert_eq!(logs.text().matches(CAP_LINE).count(), 1);

    block_size_of_record(&tables, MODEL, None);
    block_size_of_record(&tables, MODEL, Some(256));
    answer(
        &mut decider,
        &bed,
        sized_frame(MODEL, 99, proto::HashKind::Token, 99),
        GATEWAY,
    );
    assert_eq!(logs.text().matches(MISMATCH_LINE).count(), before + 1);
}

#[test]
fn a_repeated_mismatch_takes_no_shared_lock() {
    let bed = bed(Some(preset("cache_aware", 1)), true, (1, 8), []);
    let tables = bed.reads.objects.kv_tables().expect("tables attached");
    block_size_of_record(&tables, MODEL, Some(256));
    let mut decider = deciding(&bed);
    let logs = CapturedLogs::start();

    answer(
        &mut decider,
        &bed,
        sized_frame(MODEL, 1, proto::HashKind::Token, 16),
        GATEWAY,
    );
    assert_eq!(logs.text().matches(MISMATCH_LINE).count(), 1);

    let shared = Arc::clone(&decider.shared);
    let taken = bed.script.taken;
    let held = shared.block_sizes.lock_for_test();
    let (tx, rx) = std_mpsc::channel();
    let completed = thread::scope(|scope| {
        scope.spawn(|| {
            let handed = decider.answer(
                checked(sized_frame(MODEL, 2, proto::HashKind::Token, 16)),
                GATEWAY,
                taken,
            );
            assert!(matches!(handed, wire::Decided::Decision { .. }));
            let _ = tx.send(());
        });
        let completed = rx.recv_timeout(Duration::from_secs(60));
        drop(held);
        completed
    });
    assert_eq!(
        completed,
        Ok(()),
        "repeated mismatch must not take SharedSaid lock"
    );
}

#[test]
fn a_paired_decision_checks_both_prefill_and_decode_primary_models() {
    let doc = r#"{
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "rr": { "filter": ["healthy"], "pick": "round-robin" },
            "ca": { "filter": ["healthy"], "score": ["prefix-affinity"], "pick": "best" }
        },
        "bindings": [
            { "plan": "pd-pair", "profile": { "prefill": "rr", "decode": "ca" } }
        ]
    }"#;
    let document: PolicySpec = serde_json::from_str(doc).expect("valid pd policy");
    let digest = document.digest().expect("digest");
    let spec = AppliedSpec::validate_digested(&document, digest, &StageRegistry::builtin(), &[])
        .expect("validates");
    let bed = bed(Some(spec), true, (1, 8), []);
    serving(
        &bed.store,
        &bed.reads.objects,
        "prefill-ab",
        &["model-a", "model-b"],
        Role::Prefill,
        WireModes::HTTP,
    );
    serving(
        &bed.store,
        &bed.reads.objects,
        "decode-b",
        &["model-b"],
        Role::Decode,
        WireModes::HTTP,
    );
    let tables = bed.reads.objects.kv_tables().expect("tables attached");
    block_size_of_record(&tables, "model-b", Some(256));
    let mut decider = deciding(&bed);
    let logs = CapturedLogs::start();

    let mut req = phased(
        sized_frame("model-b", 1, proto::HashKind::Token, 16),
        proto::Phase::Prefill,
    );
    answer(&mut decider, &bed, req.clone(), GATEWAY);
    req.request_id = vec![2];
    answer(&mut decider, &bed, req, GATEWAY);

    let text = logs.text();
    assert_eq!(text.matches(MISMATCH_LINE).count(), 1, "{text}");
    assert!(
        text.contains("model=model-b")
            && text.contains("frame_block_size=16")
            && text.contains("recorded_block_size=256"),
        "{text}"
    );

    serving(
        &bed.store,
        &bed.reads.objects,
        "prefill-ps",
        &["prefill-primary", "shared-secondary"],
        Role::Prefill,
        WireModes::HTTP,
    );
    serving(
        &bed.store,
        &bed.reads.objects,
        "decode-ds",
        &["decode-primary", "shared-secondary"],
        Role::Decode,
        WireModes::HTTP,
    );
    block_size_of_record(&tables, "prefill-primary", Some(256));
    block_size_of_record(&tables, "decode-primary", Some(128));

    let mut shared_req = phased(
        sized_frame("shared-secondary", 3, proto::HashKind::Token, 16),
        proto::Phase::Prefill,
    );
    answer(&mut decider, &bed, shared_req.clone(), GATEWAY);
    shared_req.request_id = vec![4];
    answer(&mut decider, &bed, shared_req, GATEWAY);

    let text = logs.text();
    assert_eq!(text.matches(MISMATCH_LINE).count(), 3, "{text}");
    assert_eq!(
        text.matches("model=prefill-primary frame_block_size=16 recorded_block_size=256")
            .count(),
        1,
        "{text}"
    );
    assert_eq!(
        text.matches("model=decode-primary frame_block_size=16 recorded_block_size=128")
            .count(),
        1,
        "{text}"
    );
}

#[test]
fn models_cap_overflow_does_not_suppress_new_sizes_for_tracked_models() {
    let bed = bed(Some(preset("cache_aware", 1)), true, (1, 8), []);
    let tables = bed.reads.objects.kv_tables().expect("tables attached");
    for index in 0..MAX_MODELS {
        block_size_of_record(&tables, &format!("m-{index}"), Some(256));
    }
    let mut decider = deciding(&bed);
    let logs = CapturedLogs::start();

    for index in 0..MAX_MODELS {
        let id = u8::try_from(index % 200 + 1).expect("fits in u8");
        answer(
            &mut decider,
            &bed,
            sized_frame(&format!("m-{index}"), id, proto::HashKind::Token, 16),
            GATEWAY,
        );
    }
    assert_eq!(logs.text().matches(MISMATCH_LINE).count(), MAX_MODELS);

    let overflow = format!("m-{MAX_MODELS}");
    block_size_of_record(&tables, &overflow, Some(256));
    answer(
        &mut decider,
        &bed,
        sized_frame(&overflow, 210, proto::HashKind::Token, 16),
        GATEWAY,
    );
    assert_eq!(logs.text().matches(CAP_LINE).count(), 1);

    answer(
        &mut decider,
        &bed,
        sized_frame("m-0", 211, proto::HashKind::Token, 64),
        GATEWAY,
    );
    let text = logs.text();
    assert_eq!(
        text.matches("model=m-0 frame_block_size=64 recorded_block_size=256")
            .count(),
        1,
        "{text}"
    );

    let shared = Arc::clone(&decider.shared);
    let taken = bed.script.taken;
    let held = shared.block_sizes.lock_for_test();
    let (tx, rx) = std_mpsc::channel();
    let completed = thread::scope(|scope| {
        scope.spawn(|| {
            let handed = decider.answer(
                checked(sized_frame(&overflow, 212, proto::HashKind::Token, 16)),
                GATEWAY,
                taken,
            );
            assert!(matches!(handed, wire::Decided::Decision { .. }));
            let _ = tx.send(());
        });
        let completed = rx.recv_timeout(Duration::from_secs(60));
        drop(held);
        completed
    });
    assert_eq!(
        completed,
        Ok(()),
        "repeated rejected overflow model must not take SharedSaid lock"
    );
}

#[test]
fn a_candidate_removed_before_prune_cannot_occupy_the_freed_slot() {
    let tables = KvTables::default();
    for index in 0..MAX_MODELS {
        block_size_of_record(&tables, &format!("m-{index}"), Some(256));
    }
    block_size_of_record(&tables, "m-cand", Some(256));
    block_size_of_record(&tables, "m-next", Some(256));
    let shared = SharedSaid::default();
    let logs = CapturedLogs::start();

    for index in 0..MAX_MODELS {
        shared.warn_mismatch_for_test(&format!("m-{index}"), 16, &tables, || {});
    }
    assert_eq!(logs.text().matches(MISMATCH_LINE).count(), MAX_MODELS);

    block_size_of_record(&tables, "m-0", None);
    shared.warn_mismatch_for_test("m-cand", 16, &tables, || {
        block_size_of_record(&tables, "m-cand", None);
    });
    shared.warn_mismatch_for_test("m-next", 16, &tables, || {});

    let text = logs.text();
    assert_eq!(
        text.matches("model=m-next frame_block_size=16 recorded_block_size=256")
            .count(),
        1,
        "{text}"
    );
    assert_eq!(text.matches(CAP_LINE).count(), 0, "{text}");
}

#[test]
fn repeated_overflow_mismatch_stays_lock_free_when_local_cache_is_full() {
    let bed = bed(Some(preset("cache_aware", 1)), true, (1, 8), []);
    let tables = bed.reads.objects.kv_tables().expect("tables attached");
    for index in 0..=MAX_MODELS {
        block_size_of_record(&tables, &format!("m-{index}"), Some(256));
    }
    let mut decider = deciding(&bed);
    let logs = CapturedLogs::start();

    for index in 0..=MAX_MODELS {
        let id = u8::try_from(index % 200 + 1).expect("fits in u8");
        answer(
            &mut decider,
            &bed,
            sized_frame(&format!("m-{index}"), id, proto::HashKind::Token, 16),
            GATEWAY,
        );
    }
    assert_eq!(logs.text().matches(MISMATCH_LINE).count(), MAX_MODELS);
    assert_eq!(logs.text().matches(CAP_LINE).count(), 1);

    let overflow = format!("m-{MAX_MODELS}");
    let shared = Arc::clone(&decider.shared);
    let taken = bed.script.taken;
    let held = shared.block_sizes.lock_for_test();
    let (tx, rx) = std_mpsc::channel();
    let completed = thread::scope(|scope| {
        scope.spawn(|| {
            let handed = decider.answer(
                checked(sized_frame(&overflow, 220, proto::HashKind::Token, 16)),
                GATEWAY,
                taken,
            );
            assert!(matches!(handed, wire::Decided::Decision { .. }));
            let _ = tx.send(());
        });
        let completed = rx.recv_timeout(Duration::from_secs(60));
        drop(held);
        completed
    });
    assert_eq!(
        completed,
        Ok(()),
        "repeated overflow mismatch must stay lock-free when local handed map is full"
    );

    answer(
        &mut decider,
        &bed,
        sized_frame("m-0", 221, proto::HashKind::Token, 64),
        GATEWAY,
    );
    let text = logs.text();
    assert_eq!(
        text.matches("model=m-0 frame_block_size=64 recorded_block_size=256")
            .count(),
        1,
        "{text}"
    );
}

#[test]
fn a_decode_of_frame_checks_only_decode_primary_model_and_not_prefill() {
    let doc = r#"{
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "rr": { "filter": ["healthy"], "pick": "round-robin" },
            "ca": { "filter": ["healthy"], "score": ["prefix-affinity"], "pick": "best" }
        },
        "bindings": [
            { "plan": "pd-pair", "profile": { "prefill": "rr", "decode": "ca" } },
            { "profile": "ca" }
        ]
    }"#;
    let document: PolicySpec = serde_json::from_str(doc).expect("valid pd policy");
    let digest = document.digest().expect("digest");
    let spec = AppliedSpec::validate_digested(&document, digest, &StageRegistry::builtin(), &[])
        .expect("validates");
    let bed = bed(Some(spec), true, (1, 8), []);
    serving(
        &bed.store,
        &bed.reads.objects,
        "prefill-ps",
        &["prefill-primary", "shared-model"],
        Role::Prefill,
        WireModes::HTTP,
    );
    serving(
        &bed.store,
        &bed.reads.objects,
        "decode-ds",
        &["decode-primary", "shared-model"],
        Role::Decode,
        WireModes::HTTP,
    );
    let tables = bed.reads.objects.kv_tables().expect("tables attached");
    block_size_of_record(&tables, "prefill-primary", Some(256));
    block_size_of_record(&tables, "decode-primary", Some(128));
    let mut decider = deciding(&bed);
    let logs = CapturedLogs::start();

    let mut prefill = phased(
        sized_frame("shared-model", 1, proto::HashKind::Token, 0),
        proto::Phase::Prefill,
    );
    prefill.decode_later = true;
    let issued = decider.answer(checked(prefill), GATEWAY, bed.script.taken);
    let lease_id = match issued {
        wire::Decided::Decision {
            lease: Some(leased),
            ..
        } => leased.lease.id,
        other => panic!("expected issued prefill lease, got {other:?}"),
    };
    let sent = Dispatch {
        side: Side::Prefill,
        ..Dispatch::default()
    };
    assert!(bed
        .store
        .dispatched(GATEWAY, lease_id, sent, bed.script.taken));

    let mut decode = phased(
        sized_frame("shared-model", 2, proto::HashKind::Token, 16),
        proto::Phase::Decode,
    );
    decode.decode_of = Some(lease_id.0);
    answer(&mut decider, &bed, decode, GATEWAY);

    let after_decode = logs.text();
    assert_eq!(
        after_decode.matches(MISMATCH_LINE).count(),
        1,
        "decode_of must check only the decode primary model: {after_decode}"
    );
    assert_eq!(
        after_decode
            .matches("model=decode-primary frame_block_size=16 recorded_block_size=128")
            .count(),
        1,
        "{after_decode}"
    );
    assert_eq!(
        after_decode.matches("model=prefill-primary").count(),
        0,
        "{after_decode}"
    );

    let genuine = phased(
        sized_frame("prefill-primary", 3, proto::HashKind::Token, 16),
        proto::Phase::Prefill,
    );
    answer(&mut decider, &bed, genuine, GATEWAY);
    let after_genuine = logs.text();
    assert_eq!(
        after_genuine
            .matches("model=prefill-primary frame_block_size=16 recorded_block_size=256")
            .count(),
        1,
        "{after_genuine}"
    );
}

#[test]
fn repeated_overflow_past_twice_the_model_cap_stays_lock_free_across_deciders() {
    let bed = bed(Some(preset("cache_aware", 1)), true, (1, 8), []);
    let tables = bed.reads.objects.kv_tables().expect("tables attached");
    let total = 2 * MAX_MODELS + 1;
    for index in 0..total {
        block_size_of_record(&tables, &format!("m-{index}"), Some(256));
    }
    let mut first = deciding(&bed);
    let mut second = deciding(&bed);
    second.shared = Arc::clone(&first.shared);
    let logs = CapturedLogs::start();

    for index in 0..MAX_MODELS {
        let id = u8::try_from(index % 200 + 1).expect("fits in u8");
        answer(
            &mut first,
            &bed,
            sized_frame(&format!("m-{index}"), id, proto::HashKind::Token, 16),
            GATEWAY,
        );
    }
    for index in MAX_MODELS..total {
        let id = u8::try_from(index % 200 + 1).expect("fits in u8");
        answer(
            &mut second,
            &bed,
            sized_frame(&format!("m-{index}"), id, proto::HashKind::Token, 16),
            GATEWAY,
        );
    }
    assert_eq!(logs.text().matches(MISMATCH_LINE).count(), MAX_MODELS);
    assert_eq!(logs.text().matches(CAP_LINE).count(), 1);

    let last = format!("m-{}", total - 1);
    let shared = Arc::clone(&second.shared);
    let taken = bed.script.taken;
    let held = shared.block_sizes.lock_for_test();
    let (tx, rx) = std_mpsc::channel();
    let completed = thread::scope(|scope| {
        scope.spawn(|| {
            let handed = second.answer(
                checked(sized_frame(&last, 230, proto::HashKind::Token, 16)),
                GATEWAY,
                taken,
            );
            assert!(matches!(handed, wire::Decided::Decision { .. }));
            let _ = tx.send(());
        });
        let completed = rx.recv_timeout(Duration::from_secs(60));
        drop(held);
        completed
    });
    assert_eq!(
        completed,
        Ok(()),
        "an overflow model must not take SharedSaid lock"
    );

    answer(
        &mut second,
        &bed,
        sized_frame("m-0", 231, proto::HashKind::Token, 64),
        GATEWAY,
    );
    let text = logs.text();
    assert_eq!(
        text.matches("model=m-0 frame_block_size=64 recorded_block_size=256")
            .count(),
        1,
        "{text}"
    );

    block_size_of_record(&tables, "m-0", None);
    answer(
        &mut second,
        &bed,
        sized_frame(&last, 232, proto::HashKind::Token, 16),
        GATEWAY,
    );
    let after_free = logs.text();
    assert_eq!(
        after_free
            .matches(&format!(
                "model={last} frame_block_size=16 recorded_block_size=256"
            ))
            .count(),
        1,
        "{after_free}"
    );
}

#[test]
fn a_removed_model_does_not_free_a_shared_slot_before_the_epoch_moves() {
    let bed = bed(Some(preset("cache_aware", 1)), true, (1, 8), []);
    let tables = bed.reads.objects.kv_tables().expect("tables attached");
    for index in 0..=MAX_MODELS {
        block_size_of_record(&tables, &format!("m-{index}"), Some(256));
    }
    let mut decider_a = deciding(&bed);
    let mut decider_b = deciding(&bed);
    decider_b.shared = Arc::clone(&decider_a.shared);
    let logs = CapturedLogs::start();

    for index in 0..MAX_MODELS {
        let id = u8::try_from(index % 200 + 1).expect("fits in u8");
        answer(
            &mut decider_b,
            &bed,
            sized_frame(&format!("m-{index}"), id, proto::HashKind::Token, 16),
            GATEWAY,
        );
    }
    let overflow = format!("m-{MAX_MODELS}");
    answer(
        &mut decider_a,
        &bed,
        sized_frame(&overflow, 210, proto::HashKind::Token, 16),
        GATEWAY,
    );
    assert_eq!(logs.text().matches(MISMATCH_LINE).count(), MAX_MODELS);
    assert_eq!(logs.text().matches(CAP_LINE).count(), 1);

    tables.drop_block_size_shard_before_epoch_bump("m-0");
    answer(
        &mut decider_b,
        &bed,
        sized_frame("m-0", 211, proto::HashKind::Token, 32),
        GATEWAY,
    );
    answer(
        &mut decider_b,
        &bed,
        sized_frame(&overflow, 212, proto::HashKind::Token, 32),
        GATEWAY,
    );
    answer(
        &mut decider_a,
        &bed,
        sized_frame(&overflow, 213, proto::HashKind::Token, 64),
        GATEWAY,
    );

    let y_32 = format!("model={overflow} frame_block_size=32 recorded_block_size=256");
    let y_64 = format!("model={overflow} frame_block_size=64 recorded_block_size=256");
    let before_bump = logs.text();
    assert_eq!(
        (
            before_bump.matches(&y_32).count(),
            before_bump.matches(&y_64).count(),
        ),
        (0, 0),
        "slot must stay held until block_sizes_epoch moves so decider A cannot miss an admitted model: {before_bump}"
    );

    tables.finish_block_size_epoch_bump();
    answer(
        &mut decider_b,
        &bed,
        sized_frame(&overflow, 214, proto::HashKind::Token, 32),
        GATEWAY,
    );
    answer(
        &mut decider_a,
        &bed,
        sized_frame(&overflow, 215, proto::HashKind::Token, 64),
        GATEWAY,
    );
    let after_bump = logs.text();
    assert_eq!(
        (
            after_bump.matches(&y_32).count(),
            after_bump.matches(&y_64).count(),
        ),
        (1, 1),
        "{after_bump}"
    );
}
