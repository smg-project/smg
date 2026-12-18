//! A gateway's floor above the term: its refusal, its word to the election, and that word's bounds.

use super::*;
use crate::tests::logs::CapturedLogs;

#[tokio::test]
async fn a_floor_above_the_term_is_refused_at_the_hello_and_at_a_frame() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let refusal = (
        Code::FailedPrecondition,
        "the gateway's term floor 2 is above this controller's term 1".to_owned(),
    );

    let mut session = open(bed.addr).await;
    let mut high = hello(GATEWAY);
    high.term_floor = 2;
    session.send(high).await;
    assert_eq!(session.status().await, refusal);
    assert!(!bed.present(Instant::now()));

    let mut session = open(bed.addr).await;
    session.welcomed(1).await;
    // A floor equal to the term leaves the session open for the next frame.
    session.send(frame(1, None)).await;
    session.send(frame(2, None)).await;
    assert_eq!(session.status().await, refusal);
}

/// For believed floors above the term, `Hello` and later frames share the last floor sent.
#[tokio::test]
async fn a_floor_above_the_term_is_said_to_the_election_once_a_rising_floor() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let (door, said) = Said::door();
    bed.shared.floors.open(door);
    let refused = |floor: u64| {
        (
            Code::FailedPrecondition,
            format!("the gateway's term floor {floor} is above this controller's term 1"),
        )
    };
    let hello_under = |floor: u64| {
        let mut hello = hello(GATEWAY);
        hello.term_floor = floor;
        hello
    };

    let mut session = open(bed.addr).await;
    session.welcomed(1).await;
    session.send(frame(1, None)).await;
    session.send(frame(3, None)).await;
    assert_eq!(session.status().await, refused(3));
    assert_eq!(said.terms(), [3]);

    let mut session = open(bed.addr).await;
    session.send(hello_under(3)).await;
    assert_eq!(session.status().await, refused(3));
    assert!(said.terms().is_empty());
    let mut session = open(bed.addr).await;
    session.send(hello_under(5)).await;
    assert_eq!(session.status().await, refused(5));
    let mut session = open(bed.addr).await;
    session.send(hello_under(4)).await;
    assert_eq!(session.status().await, refused(4));
    assert_eq!(said.terms(), [5]);

    let far = 2 + FLOOR_BELIEVED;
    let unbelieved = (
        Code::InvalidArgument,
        format!(
            "term_floor is {far}: a floor is believed up to {FLOOR_BELIEVED} above this controller's term 1"
        ),
    );
    let mut session = open(bed.addr).await;
    session.send(hello_under(far)).await;
    assert_eq!(session.status().await, unbelieved);
    let mut session = open(bed.addr).await;
    session.welcomed(1).await;
    session.send(frame(far, None)).await;
    assert_eq!(session.status().await, unbelieved);
    assert!(said.terms().is_empty());
}

#[tokio::test]
async fn the_floors_word_logs_one_line_a_rising_floor() {
    let logs = CapturedLogs::start();

    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let (door, said) = Said::door();
    bed.shared.floors.open(door);
    for _ in 0..2 {
        let mut session = open(bed.addr).await;
        let mut high = hello(GATEWAY);
        high.term_floor = 3;
        session.send(high).await;
        assert_eq!(session.status().await.0, Code::FailedPrecondition);
    }
    assert_eq!(said.terms(), [3]);

    let logged = logs.text();
    let line = "a gateway's term floor is above this controller's term";
    assert_eq!(logged.matches(line).count(), 1, "{logged}");
    assert!(
        logged.contains("gateway=gateway-a floor=3 term=1"),
        "{logged}"
    );
}

/// Retaking above the floor proves no rows. A watch resuming from the prior run is still held.
#[tokio::test]
async fn a_floor_that_makes_a_fresh_leader_take_again_leaves_its_list_unproven() {
    /// The store learns the take, then its term. The first opening dates the list's bound.
    async fn leads_under(shared: &Shared, store: &MemoryStore, term: u64) {
        let dated = || !store.list_unproven(Instant::now() + MemoryStore::UNPROVEN_FOR);
        let begun = Instant::now();
        while store.term() != term || shared.leading(Instant::now()) != Some(term) || !dated() {
            let waited = begun.elapsed();
            assert!(waited < Duration::from_secs(5), "no lead under {term}");
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }

    let Bed {
        elector,
        standing,
        shared,
        store,
        addr,
        _serving,
    } = bed(PATIENT).await;
    let mut running = shared.elect(elector, standing).expect("a thread");
    leads_under(&shared, &store, 1).await;
    let first = Instant::now();
    assert!(store.list_unproven(first), "the first take found no row");

    let mut session = open(addr).await;
    let mut high = hello(GATEWAY);
    high.term_floor = 5;
    session.send(high).await;
    let refusal = "the gateway's term floor 5 is above this controller's term 1";
    assert_eq!(
        session.status().await,
        (Code::FailedPrecondition, refusal.to_owned())
    );
    leads_under(&shared, &store, 6).await;
    // The first opening preceded `first`. A later take must not restart the interval.
    assert!(store.list_unproven(Instant::now()), "a take proved no row");
    assert!(!store.list_unproven(first + MemoryStore::UNPROVEN_FOR));

    let channel = Channel::from_shared(format!("http://{addr}"))
        .expect("a uri")
        .connect()
        .await
        .expect("the listener accepts");
    let mut resumed = Request::new(proto::WatchWorkersRequest {
        resume_seq: 1_000,
        resume_term: 5,
        ..Default::default()
    });
    resumed
        .metadata_mut()
        .insert(ENTRY, GATEWAY.parse().expect("an ASCII value"));
    let mut client = GrandCentralClient::new(channel);
    let opened = client.watch_workers(resumed).await;
    let mut watch = opened.expect("the watch opens").into_inner();
    let heard = timeout(Duration::from_millis(200), watch.message()).await;
    assert!(heard.is_err(), "a held watch tells nothing: {heard:?}");

    running.stop();
    timeout(Duration::from_secs(20), running.ended())
        .await
        .expect("the election thread ends within 20 s of its stop");
}

/// Each full jump also costs the next take's term, so only fifteen fit per process.
#[tokio::test]
async fn a_floor_past_the_budget_of_terms_is_refused_as_before_and_says_nothing() {
    let logs = CapturedLogs::start();

    let bed = bed(PATIENT).await;
    let (door, said) = Said::door();
    bed.shared.floors.open(door);
    let mut term = 1;
    for _ in 1..FLOORS_SPENT_MAX / FLOOR_BELIEVED {
        let high = term + FLOOR_BELIEVED;
        let status = floor(&bed.shared, GATEWAY, high, term).expect("refused");
        assert_eq!(status.code(), Code::FailedPrecondition);
        assert_eq!(said.terms(), [high]);
        term = high + 1;
    }
    let high = term + FLOOR_BELIEVED;
    for _ in 0..2 {
        let status = floor(&bed.shared, GATEWAY, high, term).expect("refused");
        assert_eq!(status.code(), Code::FailedPrecondition);
        assert_eq!(
            status.message(),
            format!("the gateway's term floor {high} is above this controller's term {term}")
        );
    }
    assert!(said.terms().is_empty());

    let logged = logs.text();
    let line = "this process has too few terms left for a gateway's floor";
    assert_eq!(logged.matches(line).count(), 1, "{logged}");
}

/// Across processes the take at `floor + 1` may reach `FLOOR_REACH` but may go no higher.
#[tokio::test]
async fn a_floor_past_the_reach_is_refused_as_before_and_says_nothing() {
    let logs = CapturedLogs::start();

    let bed = bed(PATIENT).await;
    let (door, said) = Said::door();
    bed.shared.floors.open(door);
    // The last floor a word moves the lease for: its take is the reach.
    let term = FLOOR_REACH - 2;
    let status = floor(&bed.shared, GATEWAY, FLOOR_REACH - 1, term).expect("refused");
    assert_eq!(status.code(), Code::FailedPrecondition);
    assert_eq!(said.terms(), [FLOOR_REACH - 1]);
    let term = FLOOR_REACH;
    for high in [term + 1, term + 2] {
        let status = floor(&bed.shared, GATEWAY, high, term).expect("refused");
        assert_eq!(status.code(), Code::FailedPrecondition);
        assert_eq!(
            status.message(),
            format!("the gateway's term floor {high} is above this controller's term {term}")
        );
    }
    assert!(said.terms().is_empty());

    let logged = logs.text();
    let line = "a gateway's term floor is past the terms a floor may move the lease to";
    assert_eq!(logged.matches(line).count(), 1, "{logged}");
}
