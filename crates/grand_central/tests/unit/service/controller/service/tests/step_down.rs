//! `StepDown`: the order of its checks, the word it says to the election
//! and when it answers.

use super::*;
use crate::service::controller::standby::synced_within;

/// A candidate alone over its lease and the shared state over it, with a
/// role's word the case tells as the serve's task does.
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
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let (role, stop) = (watch::Sender::new(None), watch::Sender::new(false));
    let (_writer, lag) = Lag::new(synced_within(Duration::ZERO));
    let shared = Shared::new(
        ID.to_owned(),
        ADDRESS.to_owned(),
        &elector,
        (stood, stop.subscribe(), role.subscribe(), lag),
        bed::followed(journaled_from(&LeasePlace::Process, 0)),
        (Arc::new(StageRegistry::builtin()), &LeasePlace::Process),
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

/// The lead is read ahead of the fields: a replica that does not lead
/// refuses whatever they say. A leader refuses a named successor as a
/// request this build does not serve, and a wait above its bound by the
/// field's name. Neither refusal says a word to the election.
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
    let refused = leader.step_down(step_down("controller-1", 0)).await;
    let refused = refused.expect_err("refused");
    assert_eq!(
        (refused.code(), refused.message()),
        (
            Code::Unimplemented,
            "StepDown to a named successor is not served by this build"
        )
    );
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

/// The call says the planned hand-over to the election and answers once
/// the lead under its term is over. A replica alone over its lease lets
/// it go and takes it again under the next term.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_step_down_hands_the_lease_over_and_answers_when_that_lead_is_over() {
    let settings = ElectionSettings {
        duration: Duration::from_millis(600),
        renew_period: Duration::from_millis(20),
        renew_deadline: Duration::from_millis(400),
    };
    let Stepping {
        elector,
        standing,
        role,
        stop: _stop,
        shared,
    } = told_by_the_case(settings);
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
    // The role's teller of the case: the fence's word, as the serve's
    // task tells it.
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

/// The answer says that this replica leads the term no more, by the
/// fence, read at each telling of the role's word: a telling under a
/// fence that holds the term answers nothing. Two calls under one term
/// are answered alike: the second says the word again, which changes
/// nothing.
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

/// A replica whose serve ends ahead of the lead's end cannot say that the
/// lease was let go: the call is aborted, not acknowledged.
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
