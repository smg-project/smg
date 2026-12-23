use super::*;

#[test]
fn an_item_asked_again_behind_a_dead_prefill_takes_one_decode_turn() {
    let preset = "round_robin";
    let mut document = PolicySpec::epd_presets(preset, preset, preset).expect("the presets");
    document.generation = 1;
    for profile in document.profiles.values_mut() {
        profile.filter.clear();
    }
    let engine = hosted(engine_of(&document));
    let mut out_of_turn = Vec::new();
    for (prefills, decodes) in [(2, 2), (3, 3), (2, 4)] {
        let three = Three::of([prefills, decodes, 1], |_, _| true);
        three.workers[0][1].set_status(WorkerStatus::NotReady);
        let (facts, classes) = ([PLAIN], vec![1_u32; prefills]);
        let keys = [Identity::plain("01")];
        let items = EncodeItems {
            keys: &keys,
            ..EncodeItems::default()
        };
        let request = asking(three.lists((&facts, &classes)), items);
        let placed = || three.places(&engine.place(&request).expect("a placement"));
        let taken: Vec<usize> = (0..12).map(|_| placed().1).collect();
        let turns = (0..12).map(|turn| (taken[0] + turn) % decodes);
        if !turns.eq(taken.iter().copied()) {
            out_of_turn.push(format!("{prefills} prefills, {decodes} decodes: {taken:?}"));
        }
    }
    assert!(out_of_turn.is_empty(), "{out_of_turn:#?}");
}

#[test]
fn an_item_asked_again_behind_dead_decodes_takes_one_prefill_turn() {
    let preset = "round_robin";
    let mut document = PolicySpec::epd_presets(preset, preset, preset).expect("the presets");
    document.generation = 1;
    for profile in document.profiles.values_mut() {
        profile.filter.clear();
    }
    let engine = hosted(engine_of(&document));
    let mut defects = Vec::new();
    for (prefills, decodes) in [(2, 5), (2, 6), (3, 5), (2, 8)] {
        let three = Three::of([prefills, decodes, 1], |_, _| true);
        for decode in three.workers[1].iter().take(4) {
            decode.set_status(WorkerStatus::NotReady);
        }
        let (facts, classes) = ([PLAIN], vec![1_u32; prefills]);
        let keys = [Identity::plain("01")];
        let items = EncodeItems {
            keys: &keys,
            ..EncodeItems::default()
        };
        let request = asking(three.lists((&facts, &classes)), items);
        let placed = || three.places(&engine.place(&request).expect("a placement"));
        let total = 12 * decodes;
        let taken: Vec<usize> = (0..total).map(|_| placed().0).collect();
        let mut counts = vec![0; prefills];
        for &prefill in &taken {
            counts[prefill] += 1;
        }
        let expected = vec![total / prefills; prefills];
        let turns = (0..total).map(|turn| (taken[0] + turn) % prefills);
        if counts != expected || !turns.eq(taken.iter().copied()) {
            defects.push(format!(
                "{prefills}x{decodes}: shares {counts:?}, first {:?}",
                &taken[..12]
            ));
        }
    }
    assert!(defects.is_empty(), "{defects:#?}");
}

#[test]
fn a_synchronous_ticket_wake_during_an_encode_decision_keeps_the_prefill_turn() {
    use std::{
        future::Future,
        pin::pin,
        sync::atomic::{AtomicUsize, Ordering},
        task::{Context, Wake, Waker},
    };

    use serde_json::json;

    use crate::{document::spec::Admission, engine::framework::admission::booked::tests::released};

    struct ShedOnWake {
        other: &'static InProcess,
        three: &'static Three,
        wakes: AtomicUsize,
    }

    impl Wake for ShedOnWake {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            self.wakes.fetch_add(1, Ordering::SeqCst);
            let (facts, classes) = ([PLAIN], [1_u32]);
            let keys = [Identity::plain("01")];
            let items = EncodeItems {
                keys: &keys,
                ..EncodeItems::default()
            };
            let req = asking(self.three.lists((&facts, &classes)), items);
            let _ = self.other.place(&req);
        }
    }

    let preset = "round_robin";
    let mut document = PolicySpec::epd_presets(preset, preset, preset).expect("the presets");
    document.generation = 1;
    for profile in document.profiles.values_mut() {
        profile.filter.clear();
    }
    let admission: Admission = serde_json::from_value(json!({
        "load_limits": {
            "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }],
        },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    }))
    .expect("valid admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]).expect("valid document");
    let engine = hosted(InProcess::new(applied));

    let other_doc = PolicySpec::epd_presets(preset, preset, preset).expect("presets");
    let other = hosted(engine_of(&other_doc));
    let other_three: &'static Three = Box::leak(Box::new(Three::of([1, 1, 1], |_, _| true)));
    other_three.workers[0][0].set_status(WorkerStatus::NotReady);

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .expect("runtime");
    let _rt = rt.enter();

    let (facts, classes) = ([PLAIN], vec![1_u32; 3]);
    let keys = [Identity::plain("01")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let three = Three::of([3, 5, 1], |_, _| true);
    let held_req = || PlaceRequest {
        priority: -100,
        ..asking(three.lists((&facts, &classes)), items)
    };
    let mut last = (0, 0);
    for _ in 0..3 {
        let p = engine.place(&held_req()).expect("fill prefill");
        let (pf, dc, _) = three.places(&p);
        last = (pf, dc);
        std::mem::forget(p);
    }
    let Err(Unplaced::Held(ticket)) = engine.place(&held_req()) else {
        panic!("fourth held encode must wait");
    };
    let on_wake = Arc::new(ShedOnWake {
        other,
        three: other_three,
        wakes: AtomicUsize::new(0),
    });
    let waker = Waker::from(Arc::clone(&on_wake));
    let mut cx = Context::from_waker(&waker);
    let mut wait = pin!(engine.turn(ticket));
    assert!(wait.as_mut().poll(&mut cx).is_pending());
    for (i, decode) in three.workers[1].iter().enumerate() {
        if i != last.1 {
            decode.set_status(WorkerStatus::NotReady);
        }
    }
    {
        let doc = engine.in_force();
        let admitted = doc.spec.engine().admitted().expect("admission");
        released(admitted, 0);
    }
    assert_eq!(on_wake.wakes.load(Ordering::SeqCst), 0);
    let unheld = asking(three.lists((&facts, &classes)), items);
    let second = engine.place(&unheld).expect("unheld encode placement");
    assert_eq!(on_wake.wakes.load(Ordering::SeqCst), 1);
    let third = engine.place(&unheld).expect("third encode placement");
    let taken = [last.0, three.places(&second).0, three.places(&third).0];
    let expected = [last.0, (last.0 + 1) % 3, (last.0 + 2) % 3];
    assert_eq!(taken, expected, "encode wake_owed broke prefill turn");
    drop((wait, second, third));
}

#[test]
fn a_later_decode_dedups_overload_against_encoder_overload_lift() {
    use std::cell::Cell;

    use smg_worker::identity::basic::StallReason;

    use crate::{document::DecodePick, engine::LiftedVeto, tracking::lease::Side};

    let mut document =
        PolicySpec::epd_presets("round_robin", "round_robin", "round_robin").expect("presets");
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    for encode_overload in [false, true] {
        let engine = hosted(engine_of(&document));
        let three = Three::of([1, 1, 1], |_, _| true);
        three.workers[1][0].set_stall(Some(StallReason::Wedged));
        three.workers[2][0].set_overloaded(encode_overload);
        let (facts, classes) = ([PLAIN], [1_u32]);
        let keys = [Identity::plain("01")];
        let items = EncodeItems {
            keys: &keys,
            ..EncodeItems::default()
        };
        let lifted = Cell::default();
        let first = PlaceRequest {
            decode_again: true,
            lifted_veto_kept: Some(&lifted),
            ..asking(three.lists((&facts, &classes)), items)
        };
        let mut placement = engine.place(&first).expect("an encode pair");
        assert_eq!(lifted.take(), LiftedVeto::Liveness);
        assert_eq!(placement.encoders.overload_lifted(), encode_overload);
        placement.sent(Side::Prefill);

        three.workers[1][0].set_stall(None);
        three.workers[1][0].set_overloaded(true);
        let again = PlaceRequest {
            decode_again: true,
            lifted_veto_kept: Some(&lifted),
            ..PlaceRequest::of(
                MODEL,
                WorkerLists::Pair(three.lists((&facts, &classes)).pair),
            )
        };
        placement.decode_again(&again).expect("a decode");
        let want = if encode_overload {
            LiftedVeto::None
        } else {
            LiftedVeto::Overload
        };
        assert_eq!(lifted.get(), want, "encode_overload={encode_overload}");
    }
}
