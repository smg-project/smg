//! Scope, leadership and field refusals send no handover request to the election.

use super::*;
use crate::service::controller::{
    replication::{election::tests::Said, standby::synced_within, tests::Stood},
    service::successor,
};

/// The test publishes role changes in place of the serving task.
struct Stepping {
    elector: Elector,
    standing: watch::Sender<ElectionObservation>,
    role: watch::Sender<Option<u64>>,
    /// The stop's teller: its word stays open while the case holds it.
    stop: watch::Sender<bool>,
    shared: Arc<Shared>,
}

fn told_by_the_case(settings: ElectionSettings) -> Stepping {
    let elector = Elector::alone(IDENTITY, settings).expect("the settings are in order");
    stepping(elector, &LeasePlace::Process)
}

/// A shared lease allows standbys to follow the log over streams at this replica.
fn told_under_a_shared_lease(settings: ElectionSettings) -> Stepping {
    let lease = Box::new(MemoryLease::new());
    let elector = Elector::new(lease, IDENTITY, settings).expect("the settings are in order");
    stepping(elector, &LeasePlace::File("shared".into()))
}

fn stepping(elector: Elector, place: &LeasePlace) -> Stepping {
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let (role, stop) = (watch::Sender::new(None), watch::Sender::new(false));
    let (_writer, lag) = Lag::new(synced_within(Duration::ZERO));
    let shared = Shared::new(
        ID.to_owned(),
        ADDRESS.to_owned(),
        &elector,
        (stood, stop.subscribe(), role.subscribe(), lag),
        bed::followed(journaled_from(place, 0)),
        (Arc::new(StageRegistry::builtin()), place),
        1,
    )
    .expect("the decider starts");
    Stepping {
        elector,
        standing,
        role,
        stop,
        shared: Arc::new(shared),
    }
}

fn step_down(successor: &str, wait_ms: u32) -> Request<proto::StepDownRequest> {
    let successor = successor.to_owned();
    from("operator-a", proto::StepDownRequest { successor, wait_ms })
}

/// A process-local lease has no standby to name as successor.
#[tokio::test]
async fn a_step_down_reads_its_scope_then_the_lead_then_its_fields() {
    let (_elector, _standing, gateway) = service(&[Scope::Gateway]);
    let denied = gateway.step_down(step_down("", 0)).await;
    assert_eq!(denied.expect_err("refused").code(), Code::PermissionDenied);

    let (_elector, _standing, standby) = service(&[Scope::Control]);
    let refused = standby.step_down(step_down("controller-1", 60_000)).await;
    let refused = refused.expect_err("refused");
    assert_eq!(
        (refused.code(), refused.message()),
        (Code::FailedPrecondition, "this replica does not lead")
    );

    let (mut elector, _standing, leader) = service_alone(&[Scope::Control]);
    elector.lead_at(Instant::now());
    leader.shared.store.set_term(1);
    let refused = leader.step_down(step_down(ID, 0)).await;
    let refused = refused.expect_err("refused");
    assert_eq!(
        (refused.code(), refused.message()),
        (
            Code::InvalidArgument,
            "successor: this replica leads; a StepDown names a standby or nobody"
        )
    );
    // No role notification will arrive here, so bound the wait for a refusal.
    let refuses = async |name: &str| {
        let call = leader.step_down(step_down(name, 0));
        let answered = tokio::time::timeout(Duration::from_secs(5), call).await;
        answered.expect("an answer").expect_err("refused")
    };
    let refused = refuses("controller-1").await;
    assert_eq!(
        (refused.code(), refused.message()),
        (
            Code::FailedPrecondition,
            "successor: the standby controller-1 has no stream standing at this leader inside the wait; this replica leads on"
        )
    );
    // Reject malformed successor names without echoing them. The principal limit is 253 bytes.
    let (longest, over) = ("c".repeat(253), "c".repeat(254));
    for name in ["controller 1", "controller-1\nterm=9", over.as_str()] {
        let refused = refuses(name).await;
        assert_eq!(
            (refused.code(), refused.message()),
            (Code::InvalidArgument, super::super::SUCCESSOR_FORM),
            "{name:?}"
        );
    }
    // The longest name a standby can state is waited for, as any name.
    let refused = refuses(&longest).await;
    assert_eq!(refused.code(), Code::FailedPrecondition);
    let refused = leader.step_down(step_down("", 30_001)).await;
    let refused = refused.expect_err("refused");
    assert_eq!(
        (refused.code(), refused.message()),
        (
            Code::InvalidArgument,
            "wait_ms: a StepDown waits 30000 ms at most for a synced standby"
        )
    );
    assert_eq!(leader.shared.leading(Instant::now()), Some(1));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_step_down_hands_the_lease_over_and_answers_when_that_lead_is_over() {
    let Stepping {
        elector,
        standing,
        role,
        stop: _stop,
        shared,
    } = told_by_the_case(brief());
    let _running = shared.elect(elector, standing).expect("a thread");
    let patience = Duration::from_secs(20);
    let begun = Instant::now();
    let term = loop {
        if let Ok(term) = shared.led(Instant::now()) {
            break term;
        }
        assert!(begun.elapsed() < patience, "no first take");
        tokio::time::sleep(Duration::from_millis(1)).await;
    };
    let mut teller = JoinSet::new();
    teller.spawn({
        let shared = Arc::clone(&shared);
        async move {
            loop {
                role.send_replace(shared.leading(Instant::now()));
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        }
    });
    let control = Service::new(vec![Scope::Control], Arc::clone(&shared));
    let answered = tokio::time::timeout(patience, control.step_down(step_down("", 0))).await;
    let answered = answered.expect("an answer within 20 s");
    assert_eq!(
        answered.expect("an ack").into_inner(),
        proto::Ack::default()
    );
    assert_ne!(shared.leading(Instant::now()), Some(term));
    let begun = Instant::now();
    while shared.leading(Instant::now()) != Some(term + 1) {
        assert!(begun.elapsed() < patience, "no take under the next term");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    teller.abort_all();
}

/// Each role update prompts a fence check. Repeating an unnamed request in one term is harmless.
#[tokio::test]
async fn a_step_down_answers_at_the_roles_word_once_the_fence_says_the_lead_is_over() {
    let Stepping {
        mut elector,
        standing: _standing,
        role,
        stop: _stop,
        shared,
    } = told_by_the_case(ElectionSettings::default());
    elector.lead_at(Instant::now());
    shared.store.set_term(1);
    let control = Service::new(vec![Scope::Control], Arc::clone(&shared));
    let mut first = std::pin::pin!(control.step_down(step_down("", 0)));
    let mut second = std::pin::pin!(control.step_down(step_down("", 0)));
    role.send_replace(Some(1));
    for call in [&mut first, &mut second] {
        let early = tokio::time::timeout(Duration::from_millis(50), call.as_mut()).await;
        assert!(
            early.is_err(),
            "an answer under a fence that holds the term"
        );
    }

    assert!(elector
        .step_down(None, Instant::now())
        .expect("the release"));
    role.send_replace(None);
    for call in [first, second] {
        let answered = tokio::time::timeout(Duration::from_secs(5), call).await;
        let answered = answered.expect("an answer within five seconds");
        assert_eq!(
            answered.expect("an ack").into_inner(),
            proto::Ack::default()
        );
    }
}

/// Stopping before leadership ends gives no proof of release.
#[tokio::test]
async fn a_step_down_whose_serve_ends_first_is_aborted() {
    let Stepping {
        mut elector,
        standing: _standing,
        role,
        stop: _stop,
        shared,
    } = told_by_the_case(ElectionSettings::default());
    elector.lead_at(Instant::now());
    shared.store.set_term(1);
    let control = Service::new(vec![Scope::Control], Arc::clone(&shared));
    let call = control.step_down(step_down("", 0));
    let ends = async {
        tokio::task::yield_now().await;
        drop(role);
    };
    let (answered, ()) = tokio::join!(call, ends);
    let refused = answered.expect_err("no ack");
    assert_eq!(
        (refused.code(), refused.message()),
        (Code::Aborted, "this replica is stopping")
    );
}

/// Keep the first name and notify the election under one lock so later calls cannot overtake it.
#[tokio::test]
async fn a_second_name_under_one_term_says_no_word_to_the_election() {
    let Stepping { shared, .. } = told_by_the_case(ElectionSettings::default());
    let (door, said) = Said::door();
    shared.told_through(door);
    shared.hand_over_to(7, "controller-1".to_owned());
    shared.hand_over_to(7, "controller-2".to_owned());
    assert_eq!(said.hand_overs(), [(7, true)]);
    shared.hand_over_to(8, "controller-2".to_owned());
    assert_eq!(said.hand_overs(), [(8, true)]);
}

/// Here the first shared take waits one renew deadline after its write before leading.
fn brief() -> ElectionSettings {
    ElectionSettings {
        duration: Duration::from_millis(600),
        renew_period: Duration::from_millis(20),
        renew_deadline: Duration::from_millis(400),
    }
}

const PATIENCE: Duration = Duration::from_secs(20);

fn led_by_its_thread(shared: &Shared) -> u64 {
    let begun = Instant::now();
    loop {
        if let Ok(term) = shared.led(Instant::now()) {
            return term;
        }
        assert!(begun.elapsed() < PATIENCE, "no first take");
        thread::sleep(Duration::from_millis(1));
    }
}

fn end_of(stream: &mut Stood) -> tonic::Status {
    let begun = Instant::now();
    loop {
        if let Some(status) = stream.ended() {
            return status;
        }
        assert!(begun.elapsed() < PATIENCE, "no end of the stream");
        thread::sleep(Duration::from_millis(1));
    }
}

/// Only the named standby can satisfy the wait. A refusal must leave no name from that call.
#[tokio::test(start_paused = true)]
async fn a_named_step_down_whose_wait_is_unmet_is_refused_and_the_leader_leads_on() {
    let Stepping {
        elector,
        standing,
        role: _role,
        stop: _stop,
        shared,
    } = told_under_a_shared_lease(brief());
    let _running = shared.elect(elector, standing).expect("a thread");
    let term = led_by_its_thread(&shared);
    let control = Service::new(vec![Scope::Control], Arc::clone(&shared));
    let refusal = |found: &str| {
        format!(
            "successor: the standby controller-1 {found} inside the wait; this replica leads on"
        )
    };

    let refused = || async {
        let call = control.step_down(step_down("controller-1", 50));
        let answered = tokio::time::timeout(Duration::from_secs(5), call).await;
        answered.expect("an answer").expect_err("refused")
    };

    let mut other = Stood::at_the_head(&shared.replication, "controller-2", term);
    for _ in 0..2 {
        let begun = tokio::time::Instant::now();
        let refused = refused().await;
        assert_eq!(refused.code(), Code::FailedPrecondition);
        assert_eq!(
            refused.message(),
            refusal("has no stream standing at this leader")
        );
        assert_eq!(begun.elapsed(), Duration::from_millis(50));
    }

    let named = Stood::behind(&shared.replication, "controller-1", term);
    let refused = refused().await;
    assert_eq!(refused.code(), Code::FailedPrecondition);
    assert_eq!(
        refused.message(),
        refusal("has not said that it holds this leader's head")
    );
    drop(named);

    assert_eq!(shared.leading(Instant::now()), Some(term));
    assert!(other.ended().is_none(), "the standby's stream stands");
    shared.hand_over(term);
    let status = end_of(&mut other);
    assert_eq!((status.code(), successor(&status)), (Code::Aborted, None));
}

/// Once the election replies, all standby streams name the chosen standby that held the head.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_named_step_down_names_the_successor_at_the_end_of_each_standbys_stream() {
    let Stepping {
        elector,
        standing,
        role,
        stop: _stop,
        shared,
    } = told_under_a_shared_lease(brief());
    let _running = shared.elect(elector, standing).expect("a thread");
    let term = led_by_its_thread(&shared);
    let mut teller = JoinSet::new();
    teller.spawn({
        let shared = Arc::clone(&shared);
        async move {
            loop {
                role.send_replace(shared.leading(Instant::now()));
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        }
    });
    let mut streams = [
        Stood::at_the_head(&shared.replication, "controller-1", term),
        Stood::at_the_head(&shared.replication, "controller-2", term),
    ];
    assert!(streams.iter_mut().all(|stream| stream.ended().is_none()));

    let control = Service::new(vec![Scope::Control], Arc::clone(&shared));
    let call = control.step_down(step_down("controller-1", 0));
    let answered = tokio::time::timeout(PATIENCE, call).await;
    let answered = answered.expect("an answer within 20 s");
    assert_eq!(
        answered.expect("an ack").into_inner(),
        proto::Ack::default()
    );
    assert_ne!(shared.leading(Instant::now()), Some(term));
    for stream in &mut streams {
        let status = end_of(stream);
        assert_eq!(status.code(), Code::Aborted);
        assert_eq!(successor(&status).as_deref(), Some("controller-1"));
    }
    teller.abort_all();
}
