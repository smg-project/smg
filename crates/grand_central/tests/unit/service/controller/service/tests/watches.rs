//! A gateway watches worker rows on the leader or a synced standby.

use super::*;

#[tokio::test]
async fn a_watch_past_its_principals_ceiling_is_refused_by_name() {
    let (mut elector, _standing, service) = service_alone(&[Scope::Gateway]);
    elector.lead_at(Instant::now());
    service.shared.store.set_term(1);
    let watch = |by| from(by, proto::WatchWorkersRequest::default());
    // A request refused by its field takes no seat.
    let needs = proto::WatchWorkersRequest {
        with_needs: true,
        ..Default::default()
    };
    let refused = service
        .watch_workers(from("gateway-a", needs))
        .await
        .expect_err("refused");
    assert_eq!(refused.code(), Code::InvalidArgument);
    let mut held = Vec::new();
    for _ in 0..super::super::watch_workers::WATCHES_MAX {
        let opened = service.watch_workers(watch("gateway-a")).await;
        held.push(opened.expect("a seat"));
    }
    let refused = service
        .watch_workers(watch("gateway-a"))
        .await
        .expect_err("one watch past the ceiling");
    assert_eq!(
        (refused.code(), refused.message()),
        (
            Code::ResourceExhausted,
            "this principal holds its ceiling of 4 open watches: end one, then watch again"
        )
    );
    // Another principal's watches are its own.
    service
        .watch_workers(watch("gateway-b"))
        .await
        .expect("another principal's seat");
}

#[tokio::test]
async fn a_watch_is_served_by_the_leader_once_its_store_stands_in_the_term() {
    let (mut elector, _standing, service) = service_alone(&[Scope::Gateway, Scope::Control]);
    let watch = || from("gateway-a", proto::WatchWorkersRequest::default());
    let register = || {
        let spec = proto::WorkerSpec {
            url: "grpc://10.0.0.5:8000".to_owned(),
            wire: proto::WireMode::Grpc as i32,
            role: proto::Role::Single as i32,
            models: vec!["model-a".to_owned()],
            ..Default::default()
        };
        let request = proto::RegisterWorkerRequest {
            spec: Some(spec),
            ..Default::default()
        };
        from("operator-a", request)
    };
    // Before the first applied frame, the standby's watch refusal carries `NotLeader` like a write.
    let refused = service.watch_workers(watch()).await.expect_err("refused");
    assert_eq!(
        (refused.code(), refused.message()),
        (Code::Unavailable, super::super::NOT_SYNCED)
    );
    let details = RpcStatus::decode(refused.details()).expect("a google.rpc.Status");
    assert_eq!(
        (details.code, details.message.as_str()),
        (Code::Unavailable as i32, super::super::NOT_SYNCED)
    );
    let [detail] = details.details.as_slice() else {
        panic!("one detail: {details:?}");
    };
    let named = proto::NotLeader::decode(detail.value.as_slice()).expect("a NotLeader");
    assert_eq!(named, proto::NotLeader::default());

    // Refuse both calls until the store enters the term to avoid using the previous term.
    elector.lead_at(Instant::now());
    let early = service.watch_workers(watch()).await.expect_err("refused");
    assert_eq!(
        (early.code(), early.message()),
        (Code::Unavailable, super::super::NOT_IN_TERM)
    );
    let early = service
        .register_worker(register())
        .await
        .expect_err("refused");
    assert_eq!(
        (early.code(), early.message()),
        (Code::Unavailable, super::super::NOT_IN_TERM)
    );
    assert_eq!(service.shared.store.epoch(), 0);

    // The registration reply and watch event must agree on the position after the term starts.
    service.shared.store.set_term(1);
    let mut stream = service
        .watch_workers(watch())
        .await
        .expect("opened")
        .into_inner();
    let mut next = async || {
        tokio::time::timeout(Duration::from_secs(5), stream.next())
            .await
            .expect("an event within five seconds")
            .expect("the stream is open")
            .expect("an event, not a status")
    };
    let page = next().await;
    assert_eq!((page.seq, page.term, page.membership_epoch), (1, 1, 0));
    let answered = service
        .register_worker(register())
        .await
        .expect("registered")
        .into_inner();
    assert_eq!(
        (answered.seq, answered.term, answered.membership_epoch),
        (2, 1, 1)
    );
    assert_eq!(next().await, answered);

    let needs = proto::WatchWorkersRequest {
        with_needs: true,
        ..Default::default()
    };
    let refused = service
        .watch_workers(from("gateway-a", needs))
        .await
        .expect_err("refused");
    assert_eq!(refused.code(), Code::InvalidArgument);
    assert!(
        refused.message().starts_with("with_needs: "),
        "{}",
        refused.message()
    );
}

/// While the list is unproven, `Busy` persists across a gap between held watches.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_fresh_leader_decides_nothing_while_it_holds_a_watch_of_the_run_before() {
    use crate::service::proto::worker_event::Event;

    let elector = Elector::alone(IDENTITY, PATIENT).expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let (store, log, feed) = journaled_from(&LeasePlace::Process, 9_000);
    let shared = Shared::new(
        ID.to_owned(),
        ADDRESS.to_owned(),
        &elector,
        bed::unserved(stood),
        bed::followed((Arc::clone(&store), log, feed)),
        (Arc::new(StageRegistry::builtin()), &LeasePlace::Process),
        1,
    );
    let shared = Arc::new(shared.expect("the decider starts"));
    let mut running = shared.elect(elector, standing).expect("a thread");
    // Apply the spec after the store learns the take and term and the fence opens.
    let begun = Instant::now();
    while store.term() == 0 || shared.leading(Instant::now()) != Some(1) {
        assert!(begun.elapsed() < Duration::from_secs(5), "no first lead");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    let applied = store.apply(bed::preset("random", 1));
    applied.expect("above the unbound start");

    let (sender, mut answers) = mpsc::channel(64);
    let picks = |read: &[Result<u64, Reason>]| read.iter().filter(|answer| answer.is_ok()).count();
    let busy = |read: &[Result<u64, Reason>]| {
        let unspecified = |answer: &&Result<u64, Reason>| **answer == Err(Reason::Unspecified);
        read.iter().filter(unspecified).count()
    };
    // The unproven list may still gain a worker for this model, so avoid a shed.
    let unserved = bed::burst(&shared.deciders, &sender, &mut answers).await;
    assert_eq!(busy(&unserved), 16, "{unserved:?}");
    assert!(bed::sheds(&store).is_empty(), "no shed left");
    bed::fleet(&store, &shared.objects);
    let ahead = bed::burst(&shared.deciders, &sender, &mut answers).await;
    assert_eq!(picks(&ahead), 16, "{ahead:?}");

    // A watcher of the run before: this run's log starts after 9,000.
    let service = Service::new(vec![Scope::Gateway], Arc::clone(&shared));
    let resume = || {
        let after = proto::WatchWorkersRequest {
            resume_seq: 1_000,
            resume_term: 1,
            ..Default::default()
        };
        from("gateway-a", after)
    };
    let opened = service.watch_workers(resume()).await;
    let mut stream = opened.expect("opened").into_inner();
    let heard = tokio::time::timeout(Duration::from_millis(200), stream.next()).await;
    assert!(heard.is_err(), "a held watch tells nothing: {heard:?}");
    let held = bed::burst(&shared.deciders, &sender, &mut answers).await;
    assert_eq!(busy(&held), 16, "{held:?}");
    drop(stream);
    let gap = bed::burst(&shared.deciders, &sender, &mut answers).await;
    assert_eq!(busy(&gap), 16, "{gap:?}");
    let opened = service.watch_workers(resume()).await;
    let mut stream = opened.expect("opened").into_inner();

    // With ready rows and no further writes, settling starts at the leader's first look.
    let word = tokio::time::timeout(Duration::from_secs(30), stream.next())
        .await
        .expect("the word within the settle time and the case's room")
        .expect("the stream is open")
        .expect("an event, not a status");
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "{word:?}"
    );
    let behind = bed::burst(&shared.deciders, &sender, &mut answers).await;
    assert_eq!(picks(&behind), 16, "{behind:?}");

    running.stop();
    tokio::time::timeout(Duration::from_secs(20), running.ended())
        .await
        .expect("the election thread ends within 20 s of its stop");
}

/// Starting the election starts the feed task that can prove the list without a watcher.
#[tokio::test]
async fn a_list_that_settles_with_no_watch_holds_no_watch_of_the_run_before() {
    use std::{
        pin::Pin,
        task::{Context, Poll, Waker},
    };

    use tonic::codegen::tokio_stream::Stream as _;

    use crate::{
        engine::view::{Role, WireModes},
        service::{controller::workers::watch_workers::Watching, proto::worker_event::Event},
    };

    /// Require an event on the first poll without yielding to the runtime.
    fn at_once(stream: &mut Watching) -> proto::WorkerEvent {
        let step = Pin::new(stream).poll_next(&mut Context::from_waker(Waker::noop()));
        let Poll::Ready(Some(Ok(event))) = step else {
            panic!("an event at the stream's first step: {step:?}");
        };
        event
    }

    let elector = Elector::alone(IDENTITY, PATIENT).expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let (store, log, feed) = journaled_from(&LeasePlace::Process, 9_000);
    let shared = Shared::new(
        ID.to_owned(),
        ADDRESS.to_owned(),
        &elector,
        bed::unserved(stood),
        bed::followed((Arc::clone(&store), log, feed)),
        (Arc::new(StageRegistry::builtin()), &LeasePlace::Process),
        1,
    );
    let shared = Arc::new(shared.expect("the decider starts"));
    let mut running = shared.elect(elector, standing).expect("a thread");
    // The store learns the take, then its term. The fence opening dates the list's bound.
    let dated = || !store.list_unproven(Instant::now() + MemoryStore::UNPROVEN_FOR);
    let begun = Instant::now();
    while store.term() == 0 || shared.leading(Instant::now()) != Some(1) || !dated() {
        assert!(begun.elapsed() < Duration::from_secs(5), "no first lead");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    // The election uses the process clock. The feed and stream use Tokio time, so the test can
    // advance through settling well before the list's bound.
    tokio::time::pause();
    bed::fleet(&store, &shared.objects);
    assert!(store.list_proof().is_some(), "the fleet's rows are ready");
    assert!(store.list_owes_a_look(), "the first take found no row");

    tokio::time::sleep(Duration::from_secs(4)).await;
    assert!(store.list_owes_a_look(), "inside the settle time");
    tokio::time::sleep(Duration::from_secs(4)).await;
    assert!(
        !store.list_owes_a_look(),
        "the rows read proven for the settle time with no watch"
    );

    let service = Service::new(vec![Scope::Gateway], Arc::clone(&shared));
    let after = proto::WatchWorkersRequest {
        resume_seq: 1_000,
        resume_term: 1,
        ..Default::default()
    };
    let opened = service.watch_workers(from("gateway-a", after)).await;
    let word = at_once(&mut opened.expect("opened").into_inner());
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "{word:?}"
    );
    assert!(!store.decides_nothing(Instant::now()), "no watch was held");

    let again = from("gateway-a", proto::WatchWorkersRequest::default());
    let opened = service.watch_workers(again).await;
    let mut stream = opened.expect("opened").into_inner();
    let page = at_once(&mut stream);
    let Some(Event::Snapshot(rows)) = &page.event else {
        panic!("a snapshot first: {page:?}");
    };
    assert_eq!(rows.workers.len(), 6, "{rows:?}");
    let late = bed::ready(
        &store,
        &shared.objects,
        "late",
        bed::MODEL,
        Role::Single,
        WireModes::NONE,
    );
    let event = at_once(&mut stream);
    let Some(Event::Registered(row)) = &event.event else {
        panic!("the registration behind the proof: {event:?}");
    };
    assert_eq!(row.id, late.0);

    // The election's thread ends by the process's clock.
    tokio::time::resume();
    running.stop();
    tokio::time::timeout(Duration::from_secs(20), running.ended())
        .await
        .expect("the election thread ends within 20 s of its stop");
}

/// A pre-take `None` can linger. A new `None` ends the watch even with the fence open.
#[tokio::test]
async fn a_watch_ends_at_a_role_told_after_its_open_and_at_none_before() {
    let mut elector = Elector::alone(IDENTITY, PATIENT).expect("the settings are in order");
    let (_standing, stood) = watch::channel(ElectionObservation::default());
    let (told, role) = watch::channel(None);
    let (stood, stop, _untold, lag) = bed::unserved(stood);
    let shared = Shared::new(
        ID.to_owned(),
        ADDRESS.to_owned(),
        &elector,
        (stood, stop, role, lag),
        bed::followed(journaled_from(&LeasePlace::Process, 0)),
        (Arc::new(StageRegistry::builtin()), &LeasePlace::Process),
        1,
    )
    .expect("the decider starts");
    let service = Service::new(vec![Scope::Gateway], Arc::new(shared));
    told.send_replace(None);
    elector.lead_at(Instant::now());
    service.shared.store.set_term(1);
    let mut stream = service
        .watch_workers(from("gateway-a", proto::WatchWorkersRequest::default()))
        .await
        .expect("opened")
        .into_inner();
    let mut next = async || {
        tokio::time::timeout(Duration::from_secs(5), stream.next())
            .await
            .expect("a word within five seconds")
            .expect("the stream is open")
    };
    let page = next()
        .await
        .expect("a page: the word before the open ends nothing");
    assert_eq!((page.seq, page.term, page.membership_epoch), (1, 1, 0));
    told.send_replace(None);
    let ended = next().await.expect_err("the word told after the open");
    assert_eq!(ended.code(), Code::Aborted);
    assert_eq!(service.shared.leading(Instant::now()), Some(1));
}

/// Losing sync ends a watch with the same refusal as a new open, naming the last observed holder.
#[tokio::test]
async fn a_standby_serves_a_watch_while_it_is_synced_with_its_leader() {
    let (_elector, standing, service, writer) = service_written(&[Scope::Gateway]);
    standing.send_replace(saw("controller-1@10.0.0.8:30100", 4));
    let watch = || from("gateway-a", proto::WatchWorkersRequest::default());
    let not_synced = async || {
        let refused = service.watch_workers(watch()).await.expect_err("refused");
        assert_eq!(Follows::named_by(&refused), "10.0.0.8:30100");
        refused
    };
    not_synced().await;

    writer.applied(Instant::now());
    let mut stream = service
        .watch_workers(watch())
        .await
        .expect("a synced standby opens the watch")
        .into_inner();
    let page = tokio::time::timeout(Duration::from_secs(5), stream.next())
        .await
        .expect("a page within five seconds")
        .expect("the stream is open")
        .expect("a page, not a status");
    assert!(
        matches!(page.event, Some(proto::worker_event::Event::Snapshot(_))),
        "{page:?}"
    );

    // Here `forget` models a new leader term with no frame at that leader's log head.
    writer.forget();
    let refused = not_synced().await;
    let ended = tokio::time::timeout(Duration::from_secs(5), stream.next())
        .await
        .expect("a last word within five seconds")
        .expect("the stream is open")
        .expect_err("a status ends the watch");
    assert_eq!(
        (ended.code(), ended.message(), ended.details()),
        (refused.code(), refused.message(), refused.details())
    );
}

#[tokio::test]
async fn a_watch_of_two_models_is_told_the_rows_of_both() {
    let (mut elector, _standing, service) = service_alone(&[Scope::Gateway, Scope::Control]);
    elector.lead_at(Instant::now());
    service.shared.store.set_term(1);
    for (port, model) in [(8000, "model-a"), (8001, "model-b"), (8002, "model-c")] {
        let spec = proto::WorkerSpec {
            url: format!("grpc://10.0.0.5:{port}"),
            wire: proto::WireMode::Grpc as i32,
            role: proto::Role::Single as i32,
            models: vec![model.to_owned()],
            ..Default::default()
        };
        let request = proto::RegisterWorkerRequest {
            spec: Some(spec),
            ..Default::default()
        };
        service
            .register_worker(from("operator-a", request))
            .await
            .expect("registered");
    }
    let asked = proto::WatchWorkersRequest {
        models: vec!["model-a".to_owned(), "model-b".to_owned()],
        ..Default::default()
    };
    let mut stream = service
        .watch_workers(from("gateway-a", asked))
        .await
        .expect("opened")
        .into_inner();
    let page = tokio::time::timeout(Duration::from_secs(5), stream.next())
        .await
        .expect("a page within five seconds")
        .expect("the stream is open")
        .expect("a page, not a status");
    let Some(proto::worker_event::Event::Snapshot(rows)) = page.event else {
        panic!("a snapshot's page: {page:?}");
    };
    let told: BTreeSet<&str> = rows
        .workers
        .iter()
        .flat_map(|row| row.models.iter().map(String::as_str))
        .collect();
    assert_eq!(told, BTreeSet::from(["model-a", "model-b"]));
    assert!(rows.last, "one page holds the two rows");
}
