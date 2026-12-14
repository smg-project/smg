use super::{super::lists_workers, *};

#[test]
fn worker_churn_waits_for_the_exact_fleet_on_each_gateway() {
    let stayed = "http://127.0.0.1:12345";
    let restarted = "http://127.0.0.1:1234";
    let ready = json!({"url": stayed, "status": "ready"});
    let other = json!({"url": restarted, "status": "ready"});
    let draining = json!({"url": restarted, "status": "draining"});
    for (page, removed, registered, drained) in [
        (json!({"workers": [ready]}), true, false, false),
        (json!({"workers": [other, ready]}), false, true, false),
        (json!({"workers": [ready, draining]}), false, true, true),
        (
            json!({"workers": [ready, {"url": restarted}]}),
            false,
            true,
            false,
        ),
        (
            json!({"workers": [other, {"url": stayed, "status": "draining"}]}),
            false,
            true,
            false,
        ),
        (json!({"workers": [ready, ready]}), false, false, false),
        (json!({"error": "no list"}), false, false, false),
    ] {
        let body = page.to_string();
        assert_eq!(lists_workers(&body, &[stayed], None), removed, "{body}");
        assert_eq!(
            lists_workers(&body, &[stayed, restarted], None),
            registered,
            "{body}"
        );
        assert_eq!(
            lists_workers(&body, &[stayed], Some(restarted)),
            drained,
            "{body}"
        );
    }
}

#[test]
fn worker_churn_dates_only_departures_by_the_write_the_leader_acknowledged() {
    let entry = |term, seq, call, worker, timestamp| {
        json!({"timestamp": timestamp, "fields": {
            "message": "membership write", "call": call, "term": term, "seq": seq,
            "worker": format!("{worker:016x}")
        }})
        .to_string()
    };
    let date = "1970-01-02T00:00:00.000123Z";
    let earlier = "1970-01-01T23:59:59.999999Z";
    let leave = "DeregisterWorker";
    let join = "RegisterWorker";
    let log = [
        entry(1, 5, leave, 7, earlier),
        entry(2, 5, join, 7, earlier),
        entry(2, 4, leave, 7, earlier),
        entry(2, 5, leave, 8, earlier),
        entry(2, 5, leave, 7, date),
        entry(2, 6, join, 10, "1970-01-02T00:00:03Z"),
    ]
    .join("\n");
    for (term, seq, worker, expected) in [
        (1, 5, 7, Some(86_399_999_999)),
        (2, 5, 7, Some(86_400_000_123)),
        (2, 6, 10, None),
        (2, 5, 10, None),
        (2, 7, 7, None),
    ] {
        assert_eq!(departure_micros(&log, term, seq, worker), Ok(expected));
    }
    assert!(departure_micros(&entry(2, 5, leave, 7, "bad"), 2, 5, 7).is_err());
}

#[test]
fn worker_churn_requires_the_requested_transition_on_the_departing_worker() {
    use proto::WorkerStatus::{Draining, Ready};
    use Departure::{Drain, Remove, RemoveDrained};

    let status = |worker, state: proto::WorkerStatus| {
        let mut change = proto::StatusChanged::default();
        change.worker_id = worker;
        change.old = Ready.into();
        change.new = state.into();
        Some(WorkerEvent::Status(change))
    };
    let removal = |worker, draining| {
        let mut removed = proto::Removed::default();
        removed.worker_id = worker;
        removed.draining = draining;
        Some(WorkerEvent::Removed(removed))
    };
    for (step, event, expected) in [
        (Drain, status(7, Draining), true),
        (Drain, status(7, Ready), false),
        (Drain, status(8, Draining), false),
        (Drain, removal(7, false), false),
        (Drain, None, false),
        (Remove, removal(7, false), true),
        (Remove, removal(8, false), false),
        (Remove, status(7, Draining), false),
        (RemoveDrained, removal(7, true), true),
        (RemoveDrained, removal(7, false), false),
        (RemoveDrained, None, false),
    ] {
        assert_eq!(
            step.confirm(7, event.as_ref()).is_ok(),
            expected,
            "{step:?} acknowledged with {event:?}"
        );
    }
    for (step, state, expected) in [
        (Drain, Ready, true),
        (Remove, Ready, true),
        (RemoveDrained, Ready, false),
        (RemoveDrained, Draining, true),
    ] {
        let mut row = proto::WorkerRow::default();
        row.status = state.into();
        assert_eq!(
            step.request(&row).is_ok(),
            expected,
            "{step:?} from {state:?}"
        );
    }
}

#[test]
fn worker_churn_only_the_held_request_keeps_its_lease_during_drain() {
    use proto::WorkerStatus::{Draining, Ready};

    let lease = |worker, gateway: &str, request: &[u8], dispatched| {
        let mut lease = proto::LeaseRow::default();
        lease.worker_id = worker;
        gateway.clone_into(&mut lease.gateway_id);
        lease.request_id = fingerprint(request).to_be_bytes().to_vec();
        lease.dispatched = dispatched;
        lease
    };
    let held = lease(7, "east", b"42", true);
    let other = lease(7, "east", b"43", true);
    let wrong_gateway = lease(7, "west", b"42", true);
    let waiting = lease(7, "east", b"42", false);
    for (status, leases, truncated, expected) in [
        (Ready, vec![&held], false, false),
        (Draining, vec![], false, false),
        (Draining, vec![&other], false, false),
        (Draining, vec![&wrong_gateway], false, false),
        (Draining, vec![&waiting], false, false),
        (Draining, vec![&held, &other], false, false),
        (Draining, vec![&held, &held], false, false),
        (Draining, vec![&held], true, false),
        (Draining, vec![&held], false, true),
    ] {
        let mut view = proto::Snapshot::default();
        view.truncated = truncated;
        let mut row = proto::WorkerRow::default();
        row.id = 7;
        row.status = status.into();
        view.workers.push(row);
        view.leases.push(lease(8, "west", b"44", true));
        view.leases.extend(leases.into_iter().cloned());
        assert_eq!(
            draining_with_room(&view, 7, 42, "east"),
            expected,
            "{status:?}, {:?}",
            view.leases
        );
        assert!(!draining_with_room(&view, 9, 42, "east"));
    }
}

#[test]
fn worker_churn_every_mock_receipt_must_follow_the_start_of_registration() {
    let receipt = |id: &str, at| json!({"x_request_id": id, "arrived_unix_ns": at});
    for (first, expected) in [
        (receipt("2", 99_999), None),
        (receipt("2", 100_000), Some(100)),
        (receipt("2", 100_999), Some(100)),
        (json!({"x_request_id": "2"}), None),
        (receipt("missing", 100_001), None),
    ] {
        let records = [first, receipt("1", 101_000)];
        assert_eq!(
            dated_receipts(&records, 100).ok(),
            expected.map(|at| vec![(2, at), (1, 101)]),
            "{records:?}"
        );
    }
}

#[test]
fn worker_churn_an_early_receipt_prevents_registration_even_if_already_answered() {
    use Event::{Answer, Arrive, Change, Overload};

    for (before, expected) in [
        (vec![], true),
        (vec![Overload, Change], true),
        (vec![Arrive(42)], false),
        (vec![Arrive(42), Answer(42)], false),
    ] {
        let history = History {
            events: before,
            ..History::default()
        };
        let start = history.start_registration(|| 100);
        assert_eq!(start.ok(), expected.then_some(100), "{:?}", history.events);
    }
}

#[test]
fn worker_churn_departure_stops_fresh_controller_picks_and_idle_stops_all_arrivals() {
    use Event::{Answer, Arrive, Left};

    let completed = &[Arrive(2), Left(2), Answer(2)];
    let during = &[Arrive(2), Left(2), Arrive(3), Answer(3), Answer(2)];
    let late = &[Arrive(2), Left(2), Answer(2), Arrive(1), Answer(1)];
    let still_busy = &[Arrive(2), Arrive(1), Answer(2), Left(2), Answer(1)];
    let queued = &[Arrive(2), Left(2), Arrive(1), Answer(1), Answer(2)];
    for (case, events, local, expected) in [
        ("idle throughout", [Left(2)].as_slice(), None, false),
        (
            "finished during removal",
            &[Arrive(2), Answer(2), Left(2)],
            None,
            false,
        ),
        ("another request still held", still_busy, None, false),
        ("old request completed", completed, None, true),
        ("only a local request", completed, Some(2), false),
        ("old request abandoned", &[Arrive(2), Left(2)], None, false),
        ("queued across departure", queued, None, false),
        ("fresh pick before idle", during, None, false),
        ("local request already in flight", during, Some(3), true),
        ("queued local after idle", late, Some(1), false),
        ("old dispatch after idle", late, None, false),
        (
            "fresh local after idle",
            &[Arrive(2), Left(2), Answer(2), Arrive(3), Answer(3)],
            Some(3),
            false,
        ),
    ] {
        let life = History {
            events: events.to_vec(),
            ..History::default()
        };
        let result = life.peaks(&local.into_iter().collect());
        assert_eq!(result.is_ok(), expected, "{case}: {result:?}");
    }
}

#[test]
fn worker_churn_held_answers_wait_for_acknowledgement_even_when_the_mock_has_finished() {
    use tokio::sync::oneshot::error::TryRecvError;

    let mut life = History::default();
    life.events.push(Event::Overload);
    assert!(life.arrive(0).is_none());
    life.events.push(Event::Change);
    life.pause();
    let mut held = life.arrive(1).expect("a held controller request");
    let mut local = life.arrive(2).expect("a possible local pick");
    life.release(2).expect("a local answer");
    assert_eq!(local.try_recv(), Ok(()));
    life.finish(0, None);
    life.finish(2, None);
    assert_eq!(held.try_recv(), Err(TryRecvError::Empty));
    assert_eq!(life.running(), 1);
    life.events.push(Event::Left(1));
    life.release_except(1)
        .expect("the held answer")
        .send(())
        .expect("release after the acknowledgement");
    assert_eq!(held.try_recv(), Ok(()));
    life.finish(1, None);
    assert_eq!(life.pending(), Ok(0));
    assert_eq!(life.peaks(&HashSet::from([2])), Ok((1, 2)));
    assert!(life.arrive(3).is_none());
}

#[test]
fn worker_churn_one_reply_stays_held_while_the_other_slots_reopen() {
    use tokio::sync::oneshot::error::TryRecvError;

    for last in 0..4 {
        let mut history = History::default();
        history.pause();
        let mut replies: Vec<_> = (0..4).map(|id| history.arrive(id).expect("held")).collect();
        let release = history.release_except(last).expect("one answer stays held");
        for (id, reply) in replies.iter_mut().enumerate() {
            if id == last {
                assert_eq!(reply.try_recv(), Err(TryRecvError::Empty));
            } else {
                assert_eq!(reply.try_recv(), Ok(()));
                history.finish(id, None);
            }
        }
        assert_eq!(history.running(), 1);
        assert!(history.arrive(4).is_none());
        release.send(()).expect("the last answer");
        assert_eq!(replies[last].try_recv(), Ok(()));
    }
}

#[test]
fn worker_churn_pausing_replies_cannot_prove_saturation_or_hide_excess() {
    for (before, during) in [(1, 4), (3, 5), (4, 4), (5, 4)] {
        let mut life = History::default();
        life.events.push(Event::Overload);
        life.events.extend((0..before).map(Event::Arrive));
        life.events.extend((0..before).map(Event::Answer));
        life.events.push(Event::Change);
        life.pause();
        life.events
            .extend((before..before + during).map(Event::Arrive));
        life.events
            .extend((before..before + during).map(Event::Answer));
        assert_eq!(
            life.peaks(&HashSet::new()),
            Ok((before, before.max(during)))
        );
    }
}

#[test]
fn worker_churn_only_controller_requests_can_fill_the_limit_under_load() {
    use Event::{Answer, Arrive, Overload};

    for (case, local, expected) in [
        ("all remote", vec![], (4, 4)),
        ("local first", vec![0], (3, 3)),
        ("local last", vec![3], (3, 3)),
        ("only one remote", vec![0, 1, 2], (1, 1)),
        ("all local", vec![0, 1, 2, 3], (0, 0)),
    ] {
        let mut history = History::default();
        history.events.extend([Arrive(0), Overload]);
        history.events.extend((1..4).map(Arrive));
        history.events.extend((0..4).map(Answer));
        assert_eq!(
            history.peaks(&local.into_iter().collect()),
            Ok(expected),
            "{case}"
        );
    }
}

#[test]
fn worker_churn_live_load_needs_no_event_replay() {
    for cause in [None, Some("send"), Some("body"), Some("cancelled")] {
        let history = Mutex::new(History::default());
        let (held, _) = Forward::start(&history, 1);
        let (mut other, _) = Forward::start(&history, 2);
        match cause {
            None => other.answered(),
            Some("cancelled") => drop(other),
            Some(error) => {
                other.failed(error.to_owned());
                drop(other);
            }
        }
        let replay = std::mem::take(&mut history.lock().events);
        assert_eq!(history.lock().running(), 1, "{cause:?}");
        let failure = history.lock().pending().err();
        assert_eq!(failure.is_some(), cause.is_some(), "{cause:?}");
        history.lock().events = replay;
        held.answered();
        let history = history.lock();
        assert_eq!(history.running(), 0, "{cause:?}");
        assert_eq!(history.pending().err(), failure, "{cause:?}");
        assert_eq!(history.peaks(&HashSet::new()).err(), failure, "{cause:?}");
    }
}

#[test]
fn worker_churn_a_worker_is_idle_only_after_its_last_answer() {
    let mut life = History::default();
    for (id, arriving, pending) in [
        (1, true, 1),
        (2, true, 2),
        (1, false, 1),
        (2, false, 0),
        (3, true, 1),
        (3, false, 0),
    ] {
        if arriving {
            assert!(life.arrive(id).is_none());
        } else {
            life.finish(id, None);
        }
        assert_eq!(life.pending(), Ok(pending), "{:?}", life.events);
    }
}

#[test]
fn worker_churn_a_buffered_reply_cannot_make_a_worker_safe_to_stop() {
    for (last_released, held, delivered, ready) in [
        (false, Some(1), vec![], false),
        (false, Some(1), vec![2], true),
        (false, Some(1), vec![1, 2], false),
        (false, Some(2), vec![2], false),
        (false, Some(3), vec![1, 2], false),
        (false, None, vec![2], false),
        (true, None, vec![], false),
        (true, None, vec![2, 3], false),
        (true, None, vec![1], false),
        (true, None, vec![2, 1], true),
    ] {
        let mut life = History::default();
        assert!(life.arrive(1).is_none());
        assert!(life.arrive(2).is_none());
        life.finish(2, None);
        if last_released {
            life.finish(1, None);
        }
        assert_eq!(
            life.settled(held, |id| delivered.contains(&id)),
            Ok(ready),
            "{held:?}, {delivered:?}"
        );
    }
}

#[test]
fn worker_churn_needs_a_fresh_controller_request_after_both_gateways_list_the_worker() {
    use Event::{Answer, Arrive, Listed};

    let during = &[Arrive(1), Listed(2), Answer(1)];
    let queued = &[Listed(2), Arrive(1), Answer(1)];
    let fresh = &[Listed(2), Arrive(2), Answer(2)];
    let both = &[Listed(2), Arrive(2), Arrive(3), Answer(2), Answer(3)];
    for (case, events, local, expected) in [
        (
            "only before both gateways list it",
            during.as_slice(),
            None,
            false,
        ),
        ("already queued", queued, None, false),
        ("only local", fresh, Some(2), false),
        ("fresh controller pick", fresh, None, true),
        ("local then controller", both, Some(2), true),
    ] {
        let life = History {
            events: events.to_vec(),
            ..History::default()
        };
        let result = life.peaks(&local.into_iter().collect());
        assert_eq!(result.is_ok(), expected, "{case}: {result:?}");
    }
}

#[test]
fn worker_churn_the_controller_peak_excludes_only_overlapping_local_requests() {
    use Event::{Answer, Arrive, Overload};

    let overlap: &[Event] = &[Arrive(4), Answer(0), Answer(4)];
    let separate = &[Answer(0), Arrive(4), Answer(4)];
    let two_peaks = &[Arrive(4), Answer(0), Arrive(5), Answer(4), Answer(5)];
    let steady = &[Answer(0), Overload];
    let excess = &[Arrive(4), Answer(4), Overload, Answer(0)];
    let carried = &[Overload, Answer(0)];
    for (case, changes, local, expected) in [
        ("fifth arrives before the answer", overlap, None, (5, 5)),
        ("answer just before the fifth", separate, None, (4, 4)),
        ("local pick overlaps", overlap, Some(0), (4, 4)),
        ("local pick finished first", separate, Some(0), (4, 4)),
        ("local pick came last", overlap, Some(4), (4, 4)),
        ("local only at first peak", two_peaks, Some(0), (5, 5)),
        ("only the steady load peaked", steady, None, (3, 4)),
        ("excess before overload", excess, None, (4, 5)),
        ("held when the rate rises", carried, Some(0), (3, 3)),
    ] {
        let mut events = Vec::new();
        if !changes.contains(&Overload) {
            events.push(Overload);
        }
        events.extend((0..4).map(Arrive));
        events.extend_from_slice(changes);
        events.extend((1..4).map(Answer));
        let life = History {
            events,
            ..History::default()
        };
        assert_eq!(
            life.peaks(&local.into_iter().collect()),
            Ok(expected),
            "{case}"
        );
    }
}

#[test]
fn worker_churn_a_completed_request_proves_a_join_but_cannot_span_a_departure() {
    let mut life = History::default();
    assert!(life.arrive(0).is_none());
    life.pause();
    let _first = life.arrive(1);
    let _second = life.arrive(2);
    life.release(1).expect("the first answer");
    life.finish(1, None);
    for (id, since_listing, held) in [(0, false, false), (1, true, false), (2, true, true)] {
        assert_eq!(
            life.accepts(id, Receipt::FirstSince(1)),
            since_listing,
            "{id}"
        );
        assert_eq!(life.accepts(id, Receipt::Held(1)), held, "{id}");
    }
}

#[tokio::test(start_paused = true)]
async fn worker_churn_waits_for_a_new_receipt_even_after_a_slow_join() {
    use tokio::time::Instant;

    for (delay, expected) in [(PACE, true), (ROOM / 2, true), (ROOM + PACE, false)] {
        let listed = Instant::now();
        let next = wait_for("joining worker", async || {
            Ok((listed.elapsed() >= delay).then_some(42))
        })
        .await;
        assert_eq!(next.ok(), expected.then_some(42), "{delay:?}");
    }
}

#[tokio::test]
async fn worker_churn_reports_a_request_until_the_mock_answers_it() {
    use axum::{
        body::{to_bytes, Body},
        http::Request as HttpRequest,
        Json,
    };
    use tokio::sync::Notify;
    use tower::ServiceExt;

    let listener = Listener::bind(loopback()).await.expect("the mock listener");
    let address = listener.local_addr().expect("the mock address");
    let arrived = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let started = Arc::clone(&arrived);
    let allowed = Arc::clone(&release);
    let chat = move |headers: HeaderMap, body: Bytes| {
        let started = Arc::clone(&started);
        let allowed = Arc::clone(&allowed);
        async move {
            started.notify_one();
            allowed.notified().await;
            assert_eq!(headers["x-request-id"], "42");
            body
        }
    };
    let mock = Router::new()
        .route("/v1/chat/completions", post(chat))
        .route(
            "/v1/loads",
            get(|| async { Json(json!({"loads":[{"num_running_reqs":0}]})) }),
        );
    let mut serving = JoinSet::new();
    serving.spawn(async move { axum::serve(listener, mock).await });
    let history = Arc::new(Mutex::new(History::default()));
    let worker = counted_routes(address, &history).expect("the registered worker");
    let running = async || {
        let read = HttpRequest::get("/v1/loads")
            .body(Body::empty())
            .expect("a load poll");
        let answer = worker.clone().oneshot(read).await.expect("a load report");
        let bytes = to_bytes(answer.into_body(), 1024).await.expect("the load");
        let load: Value = serde_json::from_slice(&bytes).expect("the report");
        load["loads"][0]["num_running_reqs"].as_u64()
    };
    let request = HttpRequest::post("/v1/chat/completions")
        .header("x-request-id", "42")
        .body(Body::from("hello"))
        .expect("a numbered chat");
    let pending = async {
        arrived.notified().await;
        assert_eq!(running().await, Some(1));
        release.notify_one();
    };
    let answer = tokio::time::timeout(ROOM, async {
        let (answer, ()) = tokio::join!(worker.clone().oneshot(request), pending);
        answer.expect("the chat answer")
    })
    .await
    .expect("the request reached the mock");
    let body = to_bytes(answer.into_body(), 1024).await.expect("the body");
    assert_eq!(body, "hello");
    assert_eq!(running().await, Some(0));
    assert_eq!(
        history.lock().events,
        [Event::Arrive(42), Event::Answer(42)]
    );
}

#[tokio::test]
async fn worker_churn_a_failed_forward_ends_the_request_and_reports_why() -> std::io::Result<()> {
    use axum::{body::Body, http::Request as HttpRequest};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tower::ServiceExt;

    for (cause, response) in [
        ("send", Some("")),
        (
            "body",
            Some("HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nx"),
        ),
        ("cancelled", None),
    ] {
        let listener = Listener::bind(loopback()).await?;
        let history = Arc::new(Mutex::new(History::default()));
        history.lock().pause();
        let worker = counted_routes(listener.local_addr()?, &history).expect("a worker");
        let request = HttpRequest::post("/v1/chat/completions")
            .header("x-request-id", "42")
            .body(Body::empty())
            .expect("a numbered chat");
        let exchange = async {
            let mut reply = Box::pin(worker.oneshot(request));
            let read_request = async {
                let (mut socket, _) = listener.accept().await?;
                let mut header = Vec::new();
                while !header.ends_with(b"\r\n\r\n") {
                    header.push(socket.read_u8().await?);
                }
                Ok::<_, std::io::Error>(socket)
            };
            let mut socket = tokio::select! {
                read = read_request => read?,
                _ = &mut reply => panic!("the mock never received the request"),
            };
            assert_eq!(history.lock().running(), 1);
            if let Some(response) = response {
                socket.write_all(response.as_bytes()).await?;
                socket.shutdown().await?;
                assert_eq!(
                    reply.await.expect("an error").status(),
                    StatusCode::BAD_GATEWAY
                );
            }
            Ok::<_, std::io::Error>(())
        };
        tokio::time::timeout(ROOM, exchange)
            .await
            .expect("the forward ends")?;
        let mut history = history.lock();
        assert_eq!(history.running(), 0, "{cause}");
        assert!(!history.accepts(42, Receipt::Held(1)), "{cause}");
        let error = history.pending().expect_err("a failed request");
        assert!(error.contains("42") && error.contains(cause), "{error}");
        assert_eq!(history.release(42), Err(error.clone()));
        assert_eq!(history.release_except(42).err(), Some(error.clone()));
        assert_eq!(history.peaks(&HashSet::new()), Err(error));
    }
    Ok(())
}
