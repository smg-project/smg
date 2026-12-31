use super::{put_out::putting_out, *};

#[tokio::test]
async fn a_listed_pair_frees_the_tokens_of_its_decode_call_as_soon_as_they_count() {
    for (kept, dispatched) in [(false, false), (false, true), (true, true)] {
        let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        let limits = json!({
            "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{ "limit": 256, "metrics": [{ "name": "sent.tokens" }] }],
        });
        let mut document = putting_out(holding(presets, 1, limits, 8));
        document.plans.pd_pair.decode = DecodePick::AfterPrefill;
        if kept {
            document.view.headers = vec!["x-talk".to_owned()];
            document.view.routing_key = Some(
                serde_json::from_str(r#"{"sources":[{"header":"x-talk"}]}"#)
                    .expect("a routing key"),
            );
            let rule = serde_json::from_str(r#"{"rule_placed":"untold"}"#);
            document.set_rule(0, Some(rule.expect("a sessions rule")));
        }
        let engine = hosted(&document);
        let sides = Sides::two();
        sides.published[1].workers()[1].set_status(WorkerStatus::NotReady);
        let headers = [("x-talk", "talk-1")];
        let initial = PlaceRequest {
            headers: &headers,
            ..sides.request(true)
        };
        let _first = kept.then(|| {
            let mut first = engine.place(&initial).expect("room to establish the pins");
            first.sent(Side::Prefill);
            assert_eq!(first.decode_again(&initial), Ok(()));
            first.sent(Side::Decode);
            first
        });
        let (pair, wait) = engine.preemptible(|| engine.place(&initial));
        let mut pair = pair.expect("room for a pair with no tokens");
        let wait = wait.expect("a listed pair");
        pair.sent(Side::Prefill);
        let call = PlaceRequest {
            headers: &headers,
            prompt: Prompt {
                tokens: Some(&[7; 512]),
                ..Prompt::NONE
            },
            ..sides.request(true)
        };
        assert_eq!(pair.decode_again(&call), Ok(()));
        assert_eq!(held(engine).0[1], if kept { 0.0 } else { 512.0 });
        if dispatched {
            pair.sent(Side::Decode);
        }
        assert_eq!(held(engine).0[1], 512.0);
        let arrival = PlaceRequest {
            priority: -5,
            prompt: Prompt {
                tokens: Some(&[1]),
                ..Prompt::NONE
            },
            ..sides.request(true)
        };
        let Err(Unplaced::Held(ticket)) = engine.place(&arrival) else {
            panic!("the decode pool is full");
        };
        assert!(
            put_out::put_out(&wait).is_some(),
            "kept {kept}, dispatched {dispatched}"
        );
        drop((pair, wait));
        assert_eq!(engine.turn(ticket).await, Turn::Now);
        assert_eq!(held(engine).0[1], 0.0, "a turn puts nothing on the worker");
    }
}

async fn put_out_by(metric: &str, limit: u32, sent: bool, sizes: [usize; 2]) -> (bool, f64) {
    let [victim, filler] = sizes;
    let load_limits = json!({ "single": [{
        "limit": limit,
        "metrics": [{ "name": metric }],
        "reopen_at_percent": 100,
    }] });
    let engine = hosted(&putting_out(holding(
        stock("round_robin"),
        1,
        load_limits,
        4,
    )));
    let members = PublishedList::new(pool(1));
    let ids = vec![7_u32; victim.max(filler)];
    let place = |priority: i32, tokens: usize, ticket: Option<Ticket>| {
        let prompt = Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        };
        let lists = WorkerLists::Single(members.lent());
        let request = PlaceRequest {
            prompt,
            ..request(priority, 0, ticket, lists)
        };
        engine.preemptible(|| engine.place(&request))
    };
    let (listed, wait) = place(-100, victim, None);
    let mut listed = listed.expect("room");
    let wait = wait.expect("a band under the queue is listed");
    if sent {
        listed.sent(Side::Single);
    }
    let lists = WorkerLists::Single(members.lent());
    let filler = engine.place(&PlaceRequest {
        prompt: Prompt {
            tokens: Some(&ids[..filler]),
            ..Prompt::NONE
        },
        ..request(-100, 0, None, lists)
    });
    let filler = filler.expect("room");
    let (arrival_placed, _) = place(-5, victim, None);
    let Err(Unplaced::Held(ticket)) = arrival_placed.map(|_| ()) else {
        panic!("{metric}: the worker is over its limit, so the arrival takes a ticket");
    };
    let Some(_) = put_out::put_out(&wait) else {
        drop((listed, wait, filler));
        return (false, held(engine).0[0]);
    };
    drop((listed, wait));
    assert_eq!(
        engine.turn(ticket).await,
        Turn::Now,
        "{metric}: the end hands its room on"
    );
    let used = held(engine).0[0];
    drop(filler);
    (true, used)
}

#[tokio::test]
async fn the_look_credits_a_request_put_out_what_its_end_frees_of_each_metric() {
    let cases = [
        ("sent.requests", 2, [1, 1], Some(1.0)),
        ("sent.tokens", 8192, [4096, 8191], Some(8191.0)),
        ("sent.tokens", 8192, [4096, 8192], None),
        ("sent.uncached_tokens", 8192, [4096, 8191], Some(8191.0)),
        ("sent.uncached_tokens", 8192, [4096, 8192], None),
    ];
    for (metric, limit, sizes, after) in cases {
        for sent in [false, true] {
            let (out, used) = put_out_by(metric, limit, sent, sizes).await;
            let case = format!("{metric}, sent {sent}, sizes {sizes:?}");
            assert_eq!(out, after.is_some(), "{case}: put out");
            if let Some(after) = after {
                assert_eq!(used, after, "{case}: the load behind the turn");
            }
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_resized_ticket_frees_the_tokens_of_its_dispatch_when_put_out() {
    let limits = json!({ "single": [{
        "limit": 100, "reopen_at_percent": 50, "metrics": [{ "name": "sent.tokens" }]
    }] });
    let engine = hosted(&putting_out(holding(stock("round_robin"), 1, limits, 4)));
    let members = PublishedList::new(pool(1));
    let ids = [7; 100];
    let place = |priority, tokens: usize, ticket| {
        let lists = WorkerLists::Single(members.lent());
        let ask = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            },
            ..request(priority, 0, ticket, lists)
        };
        engine.preemptible(|| engine.place(&ask))
    };
    let (first, wait) = place(-100, 100, None);
    let first = first.expect("the worker has room");
    let Err(Unplaced::Held(ticket)) = place(-100, 10, None).0 else {
        panic!("a ticket for ten tokens");
    };
    drop((first, wait));
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let (placed, wait) = place(-100, 100, Some(ticket));
    let mut placed = placed.expect("a turn with a longer prompt");
    let wait = wait.expect("a turn can be put out");
    assert_eq!(held(engine).0, [10.0], "the ticket's estimate");
    placed.sent(Side::Single);
    assert_eq!(held(engine).0, [100.0], "the actual prompt");
    let Err(Unplaced::Held(next)) = place(-5, 1, None).0 else {
        panic!("the worker is full");
    };
    assert!(
        put_out::put_out(&wait).is_some(),
        "its end frees all 100 tokens"
    );
    drop((placed, wait));
    assert_eq!(engine.turn(next).await, Turn::Now);
    assert_eq!(held(engine).0, [0.0]);
}

#[tokio::test]
async fn request_end_then_prune_then_handle_drop_runs_waker_drop_only_on_handle_drop() {
    use std::{
        future::Future,
        panic::{catch_unwind, AssertUnwindSafe},
        pin::pin,
        sync::{
            atomic::{AtomicBool, Ordering::SeqCst},
            mpsc,
        },
        task::{Context, Wake, Waker},
        thread,
        time::Duration,
    };

    use crate::{
        engine::framework::admission::booked::tests::charged as kept_charged,
        tracking::{Outcome, TransportClass},
    };

    struct PanicOnDrop(Arc<AtomicBool>);

    #[expect(
        clippy::manual_noop_waker,
        reason = "custom Drop records and panics when the wait handle releases it"
    )]
    impl Wake for PanicOnDrop {
        fn wake(self: Arc<Self>) {}
    }

    impl Drop for PanicOnDrop {
        fn drop(&mut self) {
            self.0.store(true, SeqCst);
            panic!("host waker drop on handle drop");
        }
    }

    let load_limits = json!({ "single": [{
        "limit": 100,
        "metrics": [{ "name": "sent.tokens" }],
        "reopen_at_percent": 100,
    }] });
    let mut document = putting_out(holding(stock("round_robin"), 1, load_limits, 8));
    let rate_limits = json!([{ "by": "admission", "tokens_per_minute": 1000, "mode": "enforce" }]);
    for admission in document.admissions.values_mut() {
        admission.rate_limits =
            serde_json::from_value(rate_limits.clone()).expect("well-formed rate limits");
    }
    let engine = hosted(&document);
    let members = PublishedList::new(pool(1));
    let ids = [1_u32; 100];
    let place = |priority, tokens: usize, ticket| {
        let ask = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            },
            ..request(priority, 0, ticket, WorkerLists::Single(members.lent()))
        };
        engine.preemptible(|| engine.place(&ask))
    };

    let (first, wait) = place(-100, 100, None);
    let mut first = first.expect("room for first request");
    let wait = wait.expect("listed preemptible request");
    let dropped = Arc::new(AtomicBool::new(false));
    let waker = Waker::from(Arc::new(PanicOnDrop(Arc::clone(&dropped))));
    assert!(pin!(wait.preempted())
        .poll(&mut Context::from_waker(&waker))
        .is_pending());
    drop(waker);

    first.sent(Side::Single);
    assert_eq!(held(engine).0, [100.0]);
    let in_force = engine.in_force();
    let admitted = in_force.spec.engine().admitted().expect("admission active");
    assert!(kept_charged(admitted) > 0);
    let Err(Unplaced::Held(ticket)) = place(-100, 10, None).0 else {
        panic!("second request must wait behind full token limit");
    };

    // 1. Request ends: waker stays owned by `wait`; token charge and ticket wake settle cleanly.
    let before_unheard = engine.unheard();
    first.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    drop(first);
    assert!(
        !dropped.load(SeqCst),
        "request end must not drop the host waker while Preemptible is still held"
    );
    assert_eq!(engine.unheard(), before_unheard);
    assert_eq!(kept_charged(admitted), 0);
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(2), engine.turn(ticket))
            .await
            .expect("waiting ticket woken"),
        Turn::Now
    );

    // 2. 16 placements wrap every shard so `List::list_as` prunes the ended entry under shard.listed.
    let (second, second_wait) = place(-100, 10, Some(ticket));
    drop((second.expect("second request placed"), second_wait));
    for _ in 0..15 {
        let (next, next_wait) = place(-100, 10, None);
        drop((next.expect("pruning placement"), next_wait));
    }
    assert!(
        !dropped.load(SeqCst),
        "pruning an ended entry while Preemptible lives must not drop its host waker"
    );

    // 3. Dropping `wait` drops the waker outside every engine lock.
    let (tx, rx) = mpsc::channel();
    let handle = thread::spawn(move || {
        let raised = catch_unwind(AssertUnwindSafe(|| drop(wait)));
        let _ = tx.send(raised.is_err());
    });
    assert!(rx
        .recv_timeout(Duration::from_secs(2))
        .expect("handle drop must finish without deadlock"));
    handle.join().expect("thread finished");
    assert!(dropped.load(SeqCst));
    assert_eq!(kept_charged(admitted), 0);
}

#[test]
fn preemptible_drop_then_prune_drops_no_host_waker_under_shard_lock() {
    use std::{
        future::Future,
        pin::pin,
        sync::{
            atomic::{AtomicBool, Ordering::SeqCst},
            mpsc,
        },
        task::{Context, Wake, Waker},
        thread,
        time::Duration,
    };

    struct PlaceOnDrop {
        engine: &'static InProcess,
        members: &'static PublishedList,
        reentered: Arc<AtomicBool>,
    }

    #[expect(
        clippy::manual_noop_waker,
        reason = "custom Drop places a request, re-entering shard.listed"
    )]
    impl Wake for PlaceOnDrop {
        fn wake(self: Arc<Self>) {}
    }

    impl Drop for PlaceOnDrop {
        fn drop(&mut self) {
            // 16 placements wrap every shard and self-deadlock if any shard mutex is held.
            for _ in 0..16 {
                let ask = request(-100, 0, None, WorkerLists::Single(self.members.lent()));
                let (placed, wait) = self.engine.preemptible(|| self.engine.place(&ask));
                assert!(placed.is_ok());
                drop((placed, wait));
            }
            self.reentered.store(true, SeqCst);
        }
    }

    let load_limits = json!({ "single": [{
        "limit": 4,
        "metrics": [{ "name": "sent.requests" }],
    }] });
    let engine = hosted(&putting_out(holding(
        stock("round_robin"),
        1,
        load_limits,
        8,
    )));
    let members: &'static PublishedList = Box::leak(Box::new(PublishedList::new(pool(1))));
    let reentered = Arc::new(AtomicBool::new(false));
    let reentered_bg = Arc::clone(&reentered);

    let (tx, rx) = mpsc::channel();
    let handle = thread::spawn(move || {
        let ask = request(-100, 0, None, WorkerLists::Single(members.lent()));
        let (placed, wait) = engine.preemptible(|| engine.place(&ask));
        let placed = placed.expect("placed");
        let wait = wait.expect("listed");
        let waker = Waker::from(Arc::new(PlaceOnDrop {
            engine,
            members,
            reentered: reentered_bg,
        }));
        assert!(pin!(wait.preempted())
            .poll(&mut Context::from_waker(&waker))
            .is_pending());
        drop(waker);

        drop((wait, placed));
        // 16 placements wrap `next_shard` back onto the first entry's shard and prune `of_class`.
        for _ in 0..16 {
            let ask = request(-100, 0, None, WorkerLists::Single(members.lent()));
            let after = engine.preemptible(|| engine.place(&ask));
            assert!(after.0.is_ok());
            drop(after);
        }
        let _ = tx.send(());
    });
    rx.recv_timeout(Duration::from_secs(2))
        .expect("subsequent placement pruning shard.listed must not deadlock on a host waker");
    handle.join().expect("thread finished");
    assert!(reentered.load(SeqCst));
}

#[test]
fn ending_split_pd_placement_leaves_host_waker_to_handle_drop() {
    use std::{
        future::Future,
        pin::pin,
        sync::{
            atomic::{AtomicBool, Ordering::SeqCst},
            mpsc, Mutex,
        },
        task::{Context, Wake, Waker},
        thread,
        time::Duration,
    };

    use crate::tracking::{Outcome, PlacementSide, TransportClass};

    struct TouchSiblingOnDrop {
        sibling: Mutex<Option<PlacementSide>>,
        reentered: Arc<AtomicBool>,
    }

    #[expect(
        clippy::manual_noop_waker,
        reason = "custom Drop accesses the sibling PlacementSide"
    )]
    impl Wake for TouchSiblingOnDrop {
        fn wake(self: Arc<Self>) {}
    }

    impl Drop for TouchSiblingOnDrop {
        fn drop(&mut self) {
            if let Some(sibling) = self.sibling.lock().expect("sibling slot").take() {
                let _chosen = sibling.decode_chosen();
                drop(sibling);
                self.reentered.store(true, SeqCst);
            }
        }
    }

    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let limits = json!({
        "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
    });
    let document = putting_out(holding(presets, 1, limits, 8));
    let engine = hosted(&document);
    let sides: &'static Sides = Box::leak(Box::new(Sides::two()));
    let (pair, wait) = engine.preemptible(|| engine.place(&sides.request(false)));
    let pair = pair.expect("pair placed");
    let wait = wait.expect("pair listed");
    let (mut prefill, decode) = pair.sides();
    let decode = decode.expect("split decode side");

    let reentered = Arc::new(AtomicBool::new(false));
    let waker = Waker::from(Arc::new(TouchSiblingOnDrop {
        sibling: Mutex::new(Some(decode)),
        reentered: Arc::clone(&reentered),
    }));
    assert!(pin!(wait.preempted())
        .poll(&mut Context::from_waker(&waker))
        .is_pending());
    drop(waker);

    let (tx, rx) = mpsc::channel();
    let reentered_bg = Arc::clone(&reentered);
    let handle = thread::spawn(move || {
        let end = prefill.side_end();
        prefill.sent();
        assert!(wait.commit());
        assert!(!reentered_bg.load(SeqCst));
        end.reported(Outcome::reported(200, TransportClass::Ok));
        drop((end, prefill));
        assert!(!reentered_bg.load(SeqCst));
        drop(wait);
        let _ = tx.send(());
    });
    rx.recv_timeout(Duration::from_secs(2))
        .expect("split PD end, commit, and handle drop must not deadlock");
    handle.join().expect("thread finished");
    assert!(reentered.load(SeqCst));
}

#[test]
fn dropping_preemptible_during_unwind_contains_panicking_waker() {
    use std::{
        future::Future,
        panic::{catch_unwind, AssertUnwindSafe},
        pin::pin,
        sync::atomic::{AtomicBool, Ordering::SeqCst},
        task::{Context, Wake, Waker},
    };

    struct PanicOnDrop(Arc<AtomicBool>);

    #[expect(
        clippy::manual_noop_waker,
        reason = "custom Drop panics while a panic unwind is already active"
    )]
    impl Wake for PanicOnDrop {
        fn wake(self: Arc<Self>) {}
    }

    impl Drop for PanicOnDrop {
        fn drop(&mut self) {
            self.0.store(true, SeqCst);
            panic!("waker drop during unwind");
        }
    }

    let load_limits = json!({ "single": [{
        "limit": 4,
        "metrics": [{ "name": "sent.requests" }],
    }] });
    let engine = hosted(&putting_out(holding(
        stock("round_robin"),
        1,
        load_limits,
        8,
    )));
    let members = PublishedList::new(pool(1));
    let ask = request(-100, 0, None, WorkerLists::Single(members.lent()));
    let (placed, wait) = engine.preemptible(|| engine.place(&ask));
    let placed = placed.expect("placed");
    let wait = wait.expect("listed");
    let dropped = Arc::new(AtomicBool::new(false));
    let waker = Waker::from(Arc::new(PanicOnDrop(Arc::clone(&dropped))));
    assert!(pin!(wait.preempted())
        .poll(&mut Context::from_waker(&waker))
        .is_pending());
    drop(waker);

    let unwound = catch_unwind(AssertUnwindSafe(move || {
        let _keep = (placed, wait);
        panic!("outer unwind");
    }))
    .expect_err("outer panic propagates without double-panic abort");
    assert_eq!(unwound.downcast_ref::<&str>(), Some(&"outer unwind"));
    assert!(dropped.load(SeqCst));
}
