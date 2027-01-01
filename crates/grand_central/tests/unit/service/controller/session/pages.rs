use std::{sync::mpsc::channel, thread};

use tonic::codegen::tokio_stream::StreamExt as _;

use super::*;
use crate::service::controller::hello_pages::{tests::counted, Pages};

fn counting(leases: u32) -> proto::GatewayFrame {
    let Some(Frame::Hello(said)) = hello(GATEWAY).frame else {
        panic!("a Hello");
    };
    let counts = proto::Hello {
        lease_count: leases,
        ..said
    };
    frame(0, Some(Frame::Hello(counts)))
}

fn paged(floor: u64, leases: Vec<proto::LeaseAssertion>, last: bool) -> proto::GatewayFrame {
    frame(floor, Some(Frame::HelloPage(page(leases, last))))
}

#[tokio::test]
async fn a_new_leader_restores_the_leases_its_gateways_pages_list_ahead_of_its_welcome() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    // The store's term is the led one: the listed ids are of a term before it, an earlier leader's.
    bed.store.set_term(1);
    let gateway = told(GATEWAY).gateway();
    let objects = Arc::clone(&bed.shared.objects);
    let served = ready(
        &bed.store,
        &objects,
        "a",
        "m",
        Role::Single,
        WireModes::HTTP,
    );
    let said = |id: u64, dispatched: bool| proto::LeaseAssertion {
        worker_id: served.0,
        dispatched,
        ..single(id)
    };
    let load = || objects.object_of(served).expect("its object").load();
    let state =
        |id: u64| MemoryStore::get(&bed.store, gateway, LeaseId(id)).map(|record| record.state);
    assert_eq!(load(), 0);

    let mut session = open(bed.addr).await;
    session.send(counting(3)).await;
    session.send(paged(0, vec![said(1, true)], false)).await;
    let early = timeout(Duration::from_millis(200), session.answers.message()).await;
    assert!(early.is_err(), "no Welcome ahead of the last page");
    assert_eq!(state(1), None, "and no lease ahead of it");
    session
        .send(paged(0, vec![said(2, true), said(3, false)], true))
        .await;
    let answer = session.frame().await;
    let Some(controller_frame::Frame::Welcome(welcome)) = answer.frame else {
        panic!("a Welcome answers the last page: {answer:?}");
    };
    assert_eq!((answer.seq, answer.term), (1, 1));
    assert_eq!((welcome.leases_restored, welcome.pins_restored), (3, 0));
    for id in [1, 2] {
        assert!(
            matches!(state(id), Some(LeaseState::Dispatched { .. })),
            "{:?}",
            state(id)
        );
    }
    assert_eq!(state(3), None, "it waits for its dispatch");
    assert_eq!(load(), 2, "each dispatched lease books its worker");
    assert_eq!(MemoryStore::live(&bed.store, gateway), 2);

    session
        .send(frame(1, Some(Frame::Completed(a_completed(1, served)))))
        .await;
    session
        .send(frame(1, Some(Frame::Dispatched(a_dispatched(3)))))
        .await;
    // A second Hello is refused by name: the two before it were read.
    session.send(hello(GATEWAY)).await;
    assert_eq!(session.status().await.0, Code::FailedPrecondition);
    assert_eq!(state(1), None, "its end found the lease");
    assert!(matches!(state(3), Some(LeaseState::Dispatched { .. })));
    assert_eq!(load(), 2);
}

async fn leader_with_worker() -> (Bed, WorkerId) {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    bed.store.set_term(1);
    let worker = ready(
        &bed.store,
        &bed.shared.objects,
        "a",
        "m",
        Role::Single,
        WireModes::HTTP,
    );
    (bed, worker)
}

async fn waiting_for_pages(leases: u32) -> (Bed, Driven, WorkerId) {
    let (bed, worker) = leader_with_worker().await;
    let mut session = Driven::over(&bed.shared);
    session.hand(&counting(leases));
    assert!(session.poll().is_pending());
    (bed, session, worker)
}

fn dispatched_to(worker: WorkerId, id: u64) -> proto::LeaseAssertion {
    proto::LeaseAssertion {
        worker_id: worker.0,
        dispatched: true,
        ..single(id)
    }
}

async fn after_first_batch(count: u32) -> (Bed, Driven, WorkerId) {
    let (bed, mut session, worker) = waiting_for_pages(count).await;
    let gateway = told(GATEWAY).gateway();
    let listed = (1..=u64::from(count)).map(|id| dispatched_to(worker, id));
    session.hand(&paged(0, listed.collect(), true));
    let first_batch = async {
        loop {
            assert!(
                session.poll().is_pending(),
                "the first batch precedes Welcome"
            );
            if bed.store.live(gateway) > 0 {
                break;
            }
            tokio::task::yield_now().await;
        }
    };
    timeout(HELLO_DEADLINE, first_batch)
        .await
        .expect("a first batch of leases");
    (bed, session, worker)
}

fn retake(bed: &mut Bed) {
    assert!(bed.elector.release().expect("the release"));
    bed.step("", 1);
    assert!(bed.store.finish_term(|| false));
    bed.store.set_term(2);
    bed.leads(2);
}

async fn aborted_before_welcome(mut session: Driven) {
    let status = timeout(HELLO_DEADLINE, session.answers.next())
        .await
        .expect("the old session ends")
        .expect("the stream returns a status")
        .expect_err("no Welcome for an interrupted Hello");
    assert_eq!(status.code(), Code::Aborted);
}

#[tokio::test]
async fn a_new_term_interrupts_the_page_wait_even_if_no_more_frames_arrive() {
    let (mut bed, mut session, _) = waiting_for_pages(1).await;
    retake(&mut bed);
    let answer = session.poll();
    assert!(
        matches!(&answer, Poll::Ready(Some(Err(status))) if status.code() == Code::Aborted),
        "the election wake alone ends the old Hello: {answer:?}"
    );
}

#[tokio::test]
async fn a_hello_waiting_for_its_last_page_cannot_restore_a_lease_in_a_later_term() {
    let (mut bed, session, worker) = waiting_for_pages(1).await;
    retake(&mut bed);
    session.hand(&paged(1, vec![dispatched_to(worker, 1)], true));
    aborted_before_welcome(session).await;
    assert_eq!(bed.store.live(told(GATEWAY).gateway()), 0);
}

#[tokio::test]
async fn a_hello_paused_between_batches_cannot_restore_a_lease_in_a_later_term() {
    let (mut bed, session, worker) = after_first_batch(1_024).await;
    let gateway = told(GATEWAY).gateway();
    assert!(bed.store.live(gateway) < 1_024, "another batch still waits");
    retake(&mut bed);
    aborted_before_welcome(session).await;
    assert_eq!(bed.store.live(gateway), 0);
    let object = bed.shared.objects.object_of(worker).expect("the worker");
    assert_eq!(object.load(), 0);

    let mut current = open(bed.addr).await;
    current.send(counting(1)).await;
    current
        .send(paged(2, vec![dispatched_to(worker, 1)], true))
        .await;
    assert!(matches!(
        current.frame().await.frame,
        Some(controller_frame::Frame::Welcome(welcome)) if welcome.leases_restored == 1
    ));
    assert_eq!(bed.store.live(gateway), 1);
    assert_eq!(object.load(), 1);
}

#[tokio::test]
async fn a_hello_that_loses_the_lead_between_batches_names_the_successor_and_stops() {
    let (mut bed, session, _) = after_first_batch(1_024).await;
    let gateway = told(GATEWAY).gateway();
    let restored = bed.store.live(gateway);
    assert!(restored < 1_024, "another batch still waits");
    assert!(bed.elector.release().expect("the release"));
    bed.step("controller-1@10.0.0.8:30100", 2);
    let answers = session
        .answers
        .map(|answer| answer.map_err(|status| status.code()))
        .collect::<Vec<_>>();
    assert_eq!(
        timeout(HELLO_DEADLINE, answers).await.expect("a redirect"),
        [
            Ok(not_leader(1, 2, "10.0.0.8:30100")),
            Err(Code::FailedPrecondition)
        ]
    );
    assert_eq!(bed.store.live(gateway), restored);
}

#[tokio::test]
async fn a_complete_empty_hello_frees_the_worker_before_welcome_even_on_a_watched_file() {
    let (bed, previous, worker) = after_first_batch(1).await;
    let mut watch = bed.store.at_work();
    assert_eq!(watch.look(), LookOutcome::Quiet);
    let mut current = open(bed.addr).await;
    current.send(counting_nothing(true, PROTOCOL_VERSION)).await;
    assert!(matches!(
        current.frame().await.frame,
        Some(controller_frame::Frame::Welcome(welcome)) if welcome.leases_restored == 0
    ));
    assert!(bed.store.longest_on_file(1, None).0.is_empty());
    assert_eq!(
        bed.shared
            .objects
            .object_of(worker)
            .expect("the worker")
            .load(),
        0
    );
    aborted_before_welcome(previous).await;
}

#[tokio::test]
async fn an_empty_hello_reconciles_after_the_replaced_sessions_last_dispatch() {
    let (bed, worker) = leader_with_worker().await;
    let gateway = told(GATEWAY).gateway();
    let now = Instant::now();
    let seat = bed
        .shared
        .welcome(gateway, GATEWAY, 1, now)
        .expect("a seat");
    let hand = bed.shared.hand(gateway);
    let mut pages = counted(1, 0);
    pages
        .page(&page(vec![dispatched_to(worker, 1)], true))
        .expect("the last page");
    let step = pages.steps().next().expect("one batch");
    let mut replacement = Driven::over(&bed.shared);
    replacement.hand(&counting_nothing(true, PROTOCOL_VERSION));
    seat.restore_step(1, || {
        assert!(replacement.poll().is_pending(), "the old batch still runs");
        assert!(seat.replaced(), "the new session has taken the seat");
        assert_eq!(hand.restored(step, now), 1);
        assert_eq!(bed.store.live(gateway), 1);
    })
    .await
    .expect("the old batch passed its seat check");
    let answer = replacement
        .answers
        .next()
        .await
        .expect("a frame")
        .expect("Welcome");
    assert!(matches!(
        answer.frame,
        Some(controller_frame::Frame::Welcome(_))
    ));
    assert_eq!(bed.store.live(gateway), 0);
    assert_eq!(
        bed.shared
            .objects
            .object_of(worker)
            .expect("the worker")
            .load(),
        0
    );
}

#[tokio::test]
async fn an_empty_hello_releases_a_dispatch_still_queued_by_the_previous_session() {
    let (bed, mut previous, worker) = waiting_for_pages(1).await;
    let gateway = told(GATEWAY).gateway();
    let mut replacement = Driven::over(&bed.shared);
    thread::scope(|scope| {
        let (working, started) = channel();
        let (resume, paused) = channel::<()>();
        let store = &bed.store;
        scope.spawn(move || {
            let _work = store.at_work();
            working.send(()).expect("the decider starts");
            let _ = paused.recv();
        });
        started
            .recv_timeout(HELLO_DEADLINE)
            .expect("the decider is busy");
        previous.hand(&paged(1, vec![dispatched_to(worker, 1)], true));
        assert!(previous.poll().is_pending());
        assert_eq!(store.live(gateway), 0, "the dispatch is queued");
        replacement.hand(&counting_nothing(true, PROTOCOL_VERSION));
        assert!(
            replacement.poll().is_pending(),
            "the dispatch must apply first"
        );
        drop(resume);
    });
    assert_eq!(
        bed.store.live(gateway),
        1,
        "the decider applied the dispatch"
    );
    let welcome = timeout(HELLO_DEADLINE, replacement.answers.next())
        .await
        .expect("the reconnect finishes")
        .expect("a frame")
        .expect("Welcome");
    assert!(matches!(
        welcome.frame,
        Some(controller_frame::Frame::Welcome(_))
    ));
    assert_eq!(bed.store.live(gateway), 0);
    aborted_before_welcome(previous).await;
}

#[tokio::test]
async fn a_replaced_hello_ends_without_a_welcome_even_after_its_last_batch() {
    for (term, count) in [(1, 1_024), (2, 1_024), (1, 1), (2, 1)] {
        let (mut bed, old, _) = after_first_batch(count).await;
        if term == 2 {
            retake(&mut bed);
        }
        let mut current = open(bed.addr).await;
        current.send(counting_nothing(true, PROTOCOL_VERSION)).await;
        let answer = current.frame().await;
        assert_eq!(answer.term, term);
        assert!(matches!(
            answer.frame,
            Some(controller_frame::Frame::Welcome(_))
        ));
        aborted_before_welcome(old).await;
        assert_eq!(bed.store.live(told(GATEWAY).gateway()), 0);
    }
}

#[tokio::test]
async fn a_new_term_after_the_last_restore_batch_prevents_the_old_welcome() {
    let (mut bed, session, _) = after_first_batch(1).await;
    retake(&mut bed);
    aborted_before_welcome(session).await;
}

#[tokio::test]
async fn a_new_leader_restores_the_pins_its_gateways_pages_list_behind_the_leases() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    bed.store.set_term(1);
    let running = AppliedSpec::validate(&keyed_document(600, 60)).expect("a valid document");
    bed.store.apply(running).expect("above the unbound start");
    let objects = Arc::clone(&bed.shared.objects);
    let served = ready(
        &bed.store,
        &objects,
        "a",
        "m",
        Role::Single,
        WireModes::HTTP,
    );
    let Some(Frame::Hello(said)) = hello(GATEWAY).frame else {
        panic!("a Hello");
    };
    let counts = proto::Hello {
        lease_count: 1,
        pin_count: 3,
        ..said
    };
    let listed = proto::HelloPage {
        pins: vec![
            pin(41, served.0, 30),
            pin(42, served.0 + 1, 30),
            pin(43, served.0, 5),
        ],
        ..page(
            vec![proto::LeaseAssertion {
                worker_id: served.0,
                dispatched: true,
                ..single(1)
            }],
            true,
        )
    };

    let mut session = open(bed.addr).await;
    session.send(frame(0, Some(Frame::Hello(counts)))).await;
    session.send(frame(0, Some(Frame::HelloPage(listed)))).await;
    let answer = session.frame().await;
    let Some(controller_frame::Frame::Welcome(welcome)) = answer.frame else {
        panic!("a Welcome answers the last page: {answer:?}");
    };
    assert_eq!((welcome.leases_restored, welcome.pins_restored), (1, 2));
    let pinned = |key: u64| {
        let key = Session::from_raw(key);
        MemoryStore::with_snapshot(&bed.store, |world| {
            world.spec().engine().sessions().pins(key)
        })
    };
    assert_eq!(pinned(41), Some([served, WorkerId(0)]));
    assert_eq!(pinned(42), None, "on a worker that is not listed");
    assert_eq!(pinned(43), Some([served, WorkerId(0)]));
}

#[tokio::test]
async fn a_controller_started_anew_restores_a_lease_and_a_pin_by_their_workers_key() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    bed.store.set_term(1);
    let running = AppliedSpec::validate(&keyed_document(600, 60)).expect("a valid document");
    bed.store.apply(running).expect("above the unbound start");
    let gateway = told(GATEWAY).gateway();
    let objects = Arc::clone(&bed.shared.objects);
    let served = ready(
        &bed.store,
        &objects,
        "a",
        "m",
        Role::Single,
        WireModes::HTTP,
    );
    let key = "http://a:8000";
    let (was, worker_key) = (identity(key, 77), fingerprint(key.as_bytes()));
    assert!(was != served && !bed.store.holds(was));
    let Some(Frame::Hello(said)) = hello(GATEWAY).frame else {
        panic!("a Hello");
    };
    let counts = proto::Hello {
        lease_count: 2,
        pin_count: 2,
        ..said
    };
    let lease = |id: u64, worker_key: u64| proto::LeaseAssertion {
        worker_id: was.0,
        worker_key,
        dispatched: true,
        ..single(id)
    };
    let pinned = |session: u64, worker_key: u64| proto::Pin {
        worker_key,
        ..pin(session, was.0, 30)
    };
    let listed = proto::HelloPage {
        pins: vec![pinned(41, worker_key), pinned(42, 0)],
        ..page(vec![lease(1, worker_key), lease(2, 0)], true)
    };

    let mut session = open(bed.addr).await;
    session.send(frame(0, Some(Frame::Hello(counts)))).await;
    session.send(frame(0, Some(Frame::HelloPage(listed)))).await;
    let answer = session.frame().await;
    let Some(controller_frame::Frame::Welcome(welcome)) = answer.frame else {
        panic!("a Welcome answers the last page: {answer:?}");
    };
    assert_eq!((welcome.leases_restored, welcome.pins_restored), (1, 1));
    let filed = |id: u64| {
        let record = MemoryStore::get(&bed.store, gateway, LeaseId(id));
        record.map(|record| (record.target, record.state))
    };
    assert!(
        matches!(filed(1), Some((target, LeaseState::Dispatched { .. })) if target == served),
        "{:?}",
        filed(1)
    );
    assert_eq!(filed(2), None, "it states no key");
    let load = objects.object_of(served).expect("its object").load();
    assert_eq!(load, 1, "the lease books the worker of its key");
    let pins = |key: u64| {
        let key = Session::from_raw(key);
        MemoryStore::with_snapshot(&bed.store, |world| {
            world.spec().engine().sessions().pins(key)
        })
    };
    assert_eq!(pins(41), Some([served, WorkerId(0)]));
    assert_eq!(pins(42), None, "it states no key");
}

#[tokio::test]
async fn a_stream_let_go_ahead_of_its_welcome_leaves_its_restored_leases_for_the_next_hello() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    bed.store.set_term(1);
    let gateway = told(GATEWAY).gateway();
    let objects = Arc::clone(&bed.shared.objects);
    let served = ready(
        &bed.store,
        &objects,
        "a",
        "m",
        Role::Single,
        WireModes::HTTP,
    );
    let pages = || {
        let said = |id: u64| proto::LeaseAssertion {
            worker_id: served.0,
            dispatched: true,
            ..single(id)
        };
        paged(0, vec![said(1), said(2)], true)
    };
    let load = || objects.object_of(served).expect("its object").load();
    let state =
        |id: u64| MemoryStore::get(&bed.store, gateway, LeaseId(id)).map(|record| record.state);
    let on_file = || {
        [1, 2]
            .into_iter()
            .all(|id| matches!(state(id), Some(LeaseState::Dispatched { .. })))
    };

    // The first stream reads no frame: its gateway's wait for the welcome
    // ran out, and it lets the stream go behind the restore.
    let gone = open(bed.addr).await;
    gone.send(counting(2)).await;
    gone.send(pages()).await;
    let restored = async {
        while !on_file() {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    };
    timeout(Duration::from_secs(5), restored)
        .await
        .expect("the pages are restored");
    drop(gone);

    let mut session = open(bed.addr).await;
    session.send(counting(2)).await;
    session.send(pages()).await;
    let answer = session.frame().await;
    let Some(controller_frame::Frame::Welcome(welcome)) = answer.frame else {
        panic!("a Welcome answers the last page: {answer:?}");
    };
    assert_eq!((welcome.leases_restored, welcome.pins_restored), (2, 0));
    assert!(on_file(), "the leases stand as the first stream left them");
    assert_eq!(load(), 2, "each lease books its worker once");
    assert_eq!(MemoryStore::live(&bed.store, gateway), 2);
}

#[tokio::test]
async fn a_stream_that_owes_its_pages_is_ended_by_name_and_restores_nothing() {
    let mut bed = bed_with(PATIENT, None, Some(Duration::from_secs(1))).await;
    bed.leads(1);
    bed.store.set_term(1);
    let gateway = told(GATEWAY).gateway();
    let objects = Arc::clone(&bed.shared.objects);
    let served = ready(
        &bed.store,
        &objects,
        "a",
        "m",
        Role::Single,
        WireModes::HTTP,
    );
    let said = |id: u64| proto::LeaseAssertion {
        worker_id: served.0,
        dispatched: true,
        ..single(id)
    };
    let nameless = proto::LeaseAssertion {
        worker_id: 0,
        ..said(2)
    };
    let dispatched = frame(0, Some(Frame::Dispatched(a_dispatched(1))));
    let past = format!(
        "Hello counts {} leases and 0 pins: a Hello counts {LEASES_MAX} of each at most",
        LEASES_MAX + 1
    );
    let owed: [(u32, Vec<proto::GatewayFrame>, Code, &str); 5] = [
        (
            1,
            vec![dispatched],
            Code::FailedPrecondition,
            "a Hello that counts a lease or a pin is followed by its pages: Dispatched came",
        ),
        (
            2,
            vec![paged(0, vec![said(1)], false)],
            Code::DeadlineExceeded,
            "no HelloPage came within 1s of the frame before it, or within six times that of its Hello",
        ),
        (LEASES_MAX + 1, Vec::new(), Code::ResourceExhausted, &past),
        (
            2,
            vec![paged(0, vec![said(1), nameless], true)],
            Code::InvalidArgument,
            "HelloPage.leases[1].worker_id is 0, which names none",
        ),
        (
            1,
            vec![paged(7, vec![said(1)], true)],
            Code::FailedPrecondition,
            "the gateway's term floor 7 is above this controller's term 1",
        ),
    ];
    for (count, frames, code, why) in owed {
        let mut session = open(bed.addr).await;
        session.send(counting(count)).await;
        for frame in frames {
            session.send(frame).await;
        }
        assert_eq!(session.status().await, (code, why.to_owned()));
        // The page that reads wrong alone is refused in words that begin with the page's name: a
        // link tells a refusal of its pages from one behind them by that word.
        let named = why.starts_with(PAGE_NAMED);
        assert_eq!(named, code == Code::InvalidArgument, "{why}");
        assert!(!bed.present(Instant::now()), "{why}");
        assert_eq!(MemoryStore::live(&bed.store, gateway), 0, "{why}");
    }
}

#[tokio::test]
async fn a_stream_that_waits_for_its_pages_ends_at_the_step_that_finds_the_fence_closed() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let mut session = open(bed.addr).await;
    session.send(counting(1)).await;
    // The Hello is read, and the session waits for a page.
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(bed.elector.release().expect("the release"));
    bed.step("", 1);
    assert_eq!(session.frame().await, not_leader(1, 1, ""));
    assert_eq!(
        session.status().await,
        (
            Code::FailedPrecondition,
            "this controller does not lead: find the leader through Leader".to_owned()
        )
    );
}

#[tokio::test(start_paused = true)]
async fn a_stream_that_drips_its_pages_is_ended_by_their_whole_wait() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    assert_eq!(HELLO_DEADLINE * PAGES_DEADLINES, Duration::from_secs(30));
    let Some(Frame::Hello(said)) = hello(GATEWAY).frame else {
        panic!("a Hello");
    };
    let counts = proto::Hello {
        pin_count: 64,
        ..said
    };
    let one_pin = proto::HelloPage {
        pins: vec![proto::Pin::default()],
        ..proto::HelloPage::default()
    };
    let one_pin = frame(0, Some(Frame::HelloPage(one_pin)));
    let mut dripped = Driven::over(&bed.shared);
    dripped.begins(0);
    dripped.hand(&frame(0, Some(Frame::Hello(counts))));
    assert!(dripped.poll().is_pending(), "the Hello is read");
    // Seven pages, each four seconds behind the frame before it: inside
    // its own deadline, and the seventh at 28 seconds.
    for page in 1..=7 {
        tokio::time::advance(Duration::from_secs(4)).await;
        dripped.hand(&one_pin);
        assert!(dripped.poll().is_pending(), "page {page} is read");
    }
    // The eighth page's own deadline would end at 33 seconds. Its wait
    // ends at 30, with the pages' wait in all.
    tokio::time::advance(Duration::from_millis(1_999)).await;
    assert!(
        dripped.poll().is_pending(),
        "the pages' wait has a millisecond left"
    );
    tokio::time::advance(Duration::from_millis(1)).await;
    match dripped.poll() {
        Poll::Ready(Some(Err(ended))) => assert_eq!(
            (ended.code(), ended.message()),
            (
                Code::DeadlineExceeded,
                "no HelloPage came within 5s of the frame before it, or within six times that of its Hello"
            )
        ),
        other => panic!("the pages' whole wait did not end the stream: {other:?}"),
    }
    assert!(!bed.present(Instant::now()));
}

#[tokio::test]
async fn a_session_of_the_protocol_before_is_asked_for_no_page() {
    let Some(Frame::Hello(said)) = counting(4).frame else {
        panic!("a Hello");
    };
    assert!(
        Pages::counted(&said, 2)
            .expect("below paged protocol")
            .is_none(),
        "protocol 2 expects no page"
    );
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let older = proto::Hello {
        protocol_min: 2,
        protocol_max: 2,
        ..said
    };
    let mut session = open(bed.addr).await;
    session.send(frame(0, Some(Frame::Hello(older)))).await;
    assert_eq!(session.status().await.0, Code::FailedPrecondition);
}

fn counting_nothing(whole: bool, protocol: u32) -> proto::GatewayFrame {
    let Some(Frame::Hello(said)) = hello(GATEWAY).frame else {
        panic!("a Hello");
    };
    let states = proto::Hello {
        resume: whole,
        protocol_min: protocol,
        protocol_max: protocol,
        ..said
    };
    frame(0, Some(Frame::Hello(states)))
}

#[tokio::test]
async fn a_hello_that_states_all_and_counts_nothing_releases_what_its_gateway_left() {
    let forms = [
        (false, PROTOCOL_VERSION, (1, 1)),
        (true, PROTOCOL_VERSION, (0, 0)),
        (true, PROTOCOL_FLOOR, (0, 0)),
    ];
    for (whole, protocol, left) in forms {
        let mut bed = bed_with(PATIENT, Some((LONG_GRACE, PRESENT_MAX)), None).await;
        bed.leads(1);
        bed.store.set_term(1);
        let gateway = told(GATEWAY).gateway();
        let objects = Arc::clone(&bed.shared.objects);
        let served = ready(
            &bed.store,
            &objects,
            "a",
            "m",
            Role::Single,
            WireModes::HTTP,
        );
        let said = |id: u64| proto::LeaseAssertion {
            worker_id: served.0,
            dispatched: true,
            ..single(id)
        };
        let load = || objects.object_of(served).expect("its object").load();
        let live = || MemoryStore::live(&bed.store, gateway);

        let mut first = open(bed.addr).await;
        first.send(counting(1)).await;
        first.send(paged(0, vec![said(1)], true)).await;
        let answer = first.frame().await;
        assert!(
            matches!(answer.frame, Some(controller_frame::Frame::Welcome(_))),
            "{answer:?}"
        );
        assert_eq!((load(), live()), (1, 1));

        drop(first);
        let mut second = open(bed.addr).await;
        second.send(counting_nothing(whole, protocol)).await;
        let answer = second.frame().await;
        let Some(controller_frame::Frame::Welcome(welcome)) = answer.frame else {
            panic!("a Welcome answers the Hello: {answer:?}");
        };
        assert_eq!((welcome.protocol, welcome.leases_restored), (protocol, 0));
        let stated = format!("the word is said: {whole}, on protocol {protocol}");
        assert_eq!((load(), live()), left, "{stated}");
    }
}

#[tokio::test]
async fn a_lease_no_hello_lists_is_freed_by_its_end_behind_the_welcome() {
    let mut bed = bed_with(PATIENT, Some((LONG_GRACE, PRESENT_MAX)), None).await;
    bed.leads(1);
    bed.store.set_term(1);
    let gateway = told(GATEWAY).gateway();
    let objects = Arc::clone(&bed.shared.objects);
    let served = ready(
        &bed.store,
        &objects,
        "a",
        "m",
        Role::Single,
        WireModes::HTTP,
    );
    let load = || objects.object_of(served).expect("its object").load();
    let live = || MemoryStore::live(&bed.store, gateway);
    let said = proto::LeaseAssertion {
        worker_id: served.0,
        dispatched: true,
        ..single(1)
    };

    let mut first = open(bed.addr).await;
    first.send(counting(1)).await;
    first.send(paged(0, vec![said], true)).await;
    let answer = first.frame().await;
    assert!(
        matches!(answer.frame, Some(controller_frame::Frame::Welcome(_))),
        "{answer:?}"
    );
    drop(first);

    let mut second = open(bed.addr).await;
    second.send(counting_nothing(false, PROTOCOL_VERSION)).await;
    let answer = second.frame().await;
    assert!(
        matches!(answer.frame, Some(controller_frame::Frame::Welcome(_))),
        "{answer:?}"
    );
    assert_eq!((load(), live()), (1, 1), "the Hello keeps the lease");
    second
        .send(frame(1, Some(Frame::Completed(a_completed(1, served)))))
        .await;
    // A second Hello is refused by name: the end before it was read.
    second.send(hello(GATEWAY)).await;
    assert_eq!(second.status().await.0, Code::FailedPrecondition);
    assert_eq!((load(), live()), (0, 0), "its end frees it");
}

#[tokio::test]
async fn a_hello_that_states_all_behind_pages_releases_the_pair_no_page_lists() {
    use crate::service::controller::hello_pages::tests::{pin_page, sided};

    for (whole, left) in [(false, (1, 1, 1)), (true, (0, 0, 0))] {
        let mut bed = bed_with(PATIENT, Some((LONG_GRACE, PRESENT_MAX)), None).await;
        bed.leads(1);
        bed.store.set_term(1);
        let gateway = told(GATEWAY).gateway();
        let objects = Arc::clone(&bed.shared.objects);
        let (store, http) = (&bed.store, WireModes::HTTP);
        let prefill = ready(store, &objects, "a", "m", Role::Prefill, http);
        let decode = ready(store, &objects, "b", "m", Role::Decode, http);
        let side_on = |side: proto::Side, on: WorkerId| proto::LeaseAssertion {
            worker_id: on.0,
            dispatched: true,
            ..sided(1, side)
        };
        let load = |of: WorkerId| objects.object_of(of).expect("its object").load();
        let live = || MemoryStore::live(&bed.store, gateway);

        let mut first = open(bed.addr).await;
        first.send(counting(2)).await;
        let pair = vec![
            side_on(proto::Side::Prefill, prefill),
            side_on(proto::Side::Decode, decode),
        ];
        first.send(paged(0, pair, true)).await;
        let answer = first.frame().await;
        assert!(
            matches!(answer.frame, Some(controller_frame::Frame::Welcome(_))),
            "{answer:?}"
        );
        assert_eq!((load(prefill), load(decode), live()), (1, 1, 1));

        drop(first);
        let Some(Frame::Hello(said)) = hello(GATEWAY).frame else {
            panic!("a Hello");
        };
        let states = proto::Hello {
            resume: whole,
            pin_count: 1,
            ..said
        };
        let mut second = open(bed.addr).await;
        second.send(frame(0, Some(Frame::Hello(states)))).await;
        let pins = pin_page(vec![pin(41, prefill.0, 30)], true);
        second.send(frame(0, Some(Frame::HelloPage(pins)))).await;
        let answer = second.frame().await;
        let Some(controller_frame::Frame::Welcome(welcome)) = answer.frame else {
            panic!("a Welcome answers the last page: {answer:?}");
        };
        assert_eq!(welcome.leases_restored, 0);
        let stated = format!("the word is said: {whole}");
        assert_eq!((load(prefill), load(decode), live()), left, "{stated}");
    }
}

#[tokio::test]
async fn a_replaced_session_writes_no_lease_frame() {
    let (bed, _) = leader_with_worker().await;
    let gateway = told(GATEWAY).gateway();
    let now = Instant::now();
    let previous = bed
        .shared
        .welcome(gateway, GATEWAY, 1, now)
        .expect("a seat");
    let current = bed
        .shared
        .welcome(gateway, GATEWAY, 1, now)
        .expect("a second seat");
    assert_eq!(current.if_seated(|| 1).await, Some(1));
    assert_eq!(previous.if_seated(|| 1).await, None);
}

#[tokio::test]
async fn a_welcome_counts_the_listed_leases_and_pins_restored_and_not_restored() {
    use crate::{
        service::controller::{decision_slots::DecideStats, metrics::LoadTotals, readiness::State},
        store::StoreStats,
    };

    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    bed.store.set_term(1);
    let running = AppliedSpec::validate(&keyed_document(600, 60)).expect("a valid document");
    bed.store.apply(running).expect("above the unbound start");
    let objects = Arc::clone(&bed.shared.objects);
    let served = ready(
        &bed.store,
        &objects,
        "a",
        "m",
        Role::Single,
        WireModes::HTTP,
    );
    let metrics = bed.shared.metrics();
    let counted = || {
        let scrape = metrics.render(
            || State::Leader,
            &LoadTotals::default(),
            &DecideStats::default(),
            StoreStats::default,
        );
        [
            ("leases", "restored"),
            ("leases", "not_restored"),
            ("pins", "restored"),
            ("pins", "not_restored"),
        ]
        .map(|(listed, result)| {
            let series = format!("smg_grand_central_hello_{listed}_total{{result=\"{result}\"}} ");
            let line = scrape.lines().find(|line| line.starts_with(&series))?;
            line.rsplit(' ').next()?.parse::<u64>().ok()
        })
    };
    assert_eq!(counted(), [Some(0); 4], "the series stand before a Hello");

    let Some(Frame::Hello(said)) = hello(GATEWAY).frame else {
        panic!("a Hello");
    };
    let counts = proto::Hello {
        lease_count: 2,
        pin_count: 3,
        ..said
    };
    let on = |worker: u64, id: u64| proto::LeaseAssertion {
        worker_id: worker,
        dispatched: true,
        ..single(id)
    };
    let listed = proto::HelloPage {
        pins: vec![
            pin(41, served.0, 30),
            pin(42, served.0 + 1, 30),
            pin(43, served.0, 5),
        ],
        ..page(vec![on(served.0, 1), on(served.0 + 1, 2)], true)
    };
    let mut session = open(bed.addr).await;
    session.send(frame(0, Some(Frame::Hello(counts)))).await;
    session.send(frame(0, Some(Frame::HelloPage(listed)))).await;
    let answer = session.frame().await;
    let Some(controller_frame::Frame::Welcome(welcome)) = answer.frame else {
        panic!("a Welcome answers the last page: {answer:?}");
    };
    assert_eq!((welcome.leases_restored, welcome.pins_restored), (1, 2));
    assert_eq!(counted(), [Some(1), Some(1), Some(2), Some(1)]);
}

#[tokio::test]
async fn a_new_leader_restores_a_decode_dispatched_pair_with_waiting_prefill_over_session() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    bed.store.set_term(1);
    let gateway = told(GATEWAY).gateway();
    let objects = Arc::clone(&bed.shared.objects);
    let prefill = ready(
        &bed.store,
        &objects,
        "p",
        "m",
        Role::Prefill,
        WireModes::HTTP,
    );
    let decode = ready(
        &bed.store,
        &objects,
        "d",
        "m",
        Role::Decode,
        WireModes::HTTP,
    );
    let load = |id: WorkerId| objects.object_of(id).expect("its object").load();
    assert_eq!((load(prefill), load(decode)), (0, 0));

    let pair_side = |worker: WorkerId, side: proto::Side, dispatched: bool| {
        let mut said = single(1);
        said.worker_id = worker.0;
        said.dispatched = dispatched;
        said.lease.as_mut().expect("a lease").side = side.into();
        said
    };
    let mut session = open(bed.addr).await;
    session.send(counting(2)).await;
    session
        .send(paged(
            0,
            vec![
                pair_side(prefill, proto::Side::Prefill, false),
                pair_side(decode, proto::Side::Decode, true),
            ],
            true,
        ))
        .await;
    let answer = session.frame().await;
    let Some(controller_frame::Frame::Welcome(welcome)) = answer.frame else {
        panic!("a Welcome answers the last page: {answer:?}");
    };
    assert_eq!(welcome.leases_restored, 2);
    assert_eq!(MemoryStore::live(&bed.store, gateway), 1);
    assert_eq!((load(prefill), load(decode)), (1, 1));
    let held = MemoryStore::sides(&bed.store, gateway, LeaseId(1)).expect("pair restored");
    assert_eq!(held.record.state, LeaseState::ISSUED);
    assert!(matches!(
        held.decode.map(|d| d.state),
        Some(LeaseState::Dispatched { .. })
    ));

    let prefill_dispatched = proto::Dispatched {
        side: proto::Side::Prefill.into(),
        ..a_dispatched(1)
    };
    let prefill_done = proto::Completed {
        side: proto::Side::Prefill.into(),
        ..a_completed(1, prefill)
    };
    let decode_done = proto::Completed {
        side: proto::Side::Decode.into(),
        ..a_completed(1, decode)
    };
    session
        .send(frame(1, Some(Frame::Dispatched(prefill_dispatched))))
        .await;
    session
        .send(frame(1, Some(Frame::Completed(prefill_done))))
        .await;
    session
        .send(frame(1, Some(Frame::Completed(decode_done))))
        .await;
    // Flush the session by sending a forbidden second Hello after the three lifecycle frames.
    session.send(hello(GATEWAY)).await;
    assert_eq!(session.status().await.0, Code::FailedPrecondition);
    assert_eq!(MemoryStore::sides(&bed.store, gateway, LeaseId(1)), None);
    assert_eq!(MemoryStore::live(&bed.store, gateway), 0);
    assert_eq!((load(prefill), load(decode)), (0, 0));
}

#[tokio::test]
async fn a_pair_listed_as_a_copy_warns_once_with_a_deduplicated_count() {
    use crate::service::controller::hello_pages::tests::sided;

    let mut bed = bed_with(PATIENT, Some((LONG_GRACE, PRESENT_MAX)), None).await;
    bed.leads(1);
    bed.store.set_term(1);
    let gateway = told(GATEWAY).gateway();
    let objects = Arc::clone(&bed.shared.objects);
    let (store, http) = (&bed.store, WireModes::HTTP);
    let prefill = ready(store, &objects, "p", "m", Role::Prefill, http);
    let decode = ready(store, &objects, "d", "m", Role::Decode, http);
    let load = |of: WorkerId| objects.object_of(of).expect("its object").load();
    let live = || MemoryStore::live(&bed.store, gateway);

    let side_on = |side: proto::Side, on: WorkerId| proto::LeaseAssertion {
        worker_id: on.0,
        dispatched: true,
        ..sided(1, side)
    };
    let mut first = open(bed.addr).await;
    first.send(counting(2)).await;
    first
        .send(paged(
            0,
            vec![
                side_on(proto::Side::Prefill, prefill),
                side_on(proto::Side::Decode, decode),
            ],
            true,
        ))
        .await;
    assert!(matches!(
        first.frame().await.frame,
        Some(controller_frame::Frame::Welcome(w)) if w.leases_restored == 2
    ));
    assert_eq!((load(prefill), load(decode), live()), (1, 1, 1));
    drop(first);

    let logs = CapturedLogs::start();
    let Some(Frame::Hello(said)) = hello(GATEWAY).frame else {
        panic!("a Hello");
    };
    let resume_hello = frame(
        0,
        Some(Frame::Hello(proto::Hello {
            lease_count: 1,
            resume: true,
            ..said
        })),
    );
    let copy_page = paged(
        0,
        vec![proto::LeaseAssertion {
            worker_id: prefill.0,
            dispatched: true,
            chosen: true,
            ..single(1)
        }],
        true,
    );
    let mut stream = Driven::over(&bed.shared);
    stream.hand(&resume_hello);
    assert!(stream.poll().is_pending());
    stream.hand(&copy_page);
    let welcome = (0..64)
        .find_map(|_| match stream.poll() {
            Poll::Ready(Some(Ok(proto::ControllerFrame {
                frame: Some(controller_frame::Frame::Welcome(w)),
                ..
            }))) => Some(w),
            Poll::Pending => None,
            other @ Poll::Ready(_) => panic!("unexpected frame: {other:?}"),
        })
        .expect("Welcome after copy-mismatch page");
    assert_eq!(welcome.leases_restored, 0);
    assert_eq!((load(prefill), load(decode), live()), (0, 0, 0));
    drop(stream);

    let text = logs.text();
    let warnings: Vec<_> = text
        .lines()
        .filter(|line| line.contains("as the other kind"))
        .collect();
    assert_eq!(warnings.len(), 1, "{text}");
    assert!(
        warnings[0].contains("WARN")
            && warnings[0].contains(GATEWAY)
            && warnings[0].contains("mismatched=1"),
        "{warnings:?}"
    );
}
