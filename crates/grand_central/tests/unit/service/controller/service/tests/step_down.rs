//! `StepDown`: the order of its checks, the word it says to the election
//! and when it answers.

use super::*;
use crate::service::controller::{
    replication::{election::tests::Said, standby::synced_within, tests::Stood},
    service::successor,
};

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
    stepping(elector, &LeasePlace::Process)
}

/// The same over a lease that standbys share: a standby follows the log,
/// and its stream stands at this replica.
fn told_under_a_shared_lease(settings: ElectionSettings) -> Stepping {
    let lease = Box::new(MemoryLease::new());
    let elector = Elector::new(lease, IDENTITY, settings).expect("the settings are in order");
    stepping(elector, &LeasePlace::File("shared".into()))
}

/// The shared state over `elector`, whose lease lives at `place`.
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

/// The lead is read ahead of the fields: a replica that does not lead
/// refuses whatever they say. A leader refuses its own name as the
/// successor, a name that no standby can state, and a wait above its
/// bound, each by the field's name. A leader whose lease lives in its own
/// process has no standby: it refuses a named successor by that name. No
/// refusal says a word to the election.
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
    // A named call that is not refused waits for a word of the role, and
    // this case tells none: each is given five seconds.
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
    // A name that no standby can state is refused by the field, and is
    // not said back: a character outside a controller id's, a second
    // line, and one byte over a principal's length.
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

/// The call says the planned hand-over to the election and answers once
/// the lead under its term is over. A replica alone over its lease lets
/// it go and takes it again under the next term.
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

/// Two calls that name a successor under one term say one word to the
/// election: the first name's. The later call keeps no name and says no
/// word, so the election answers the word whose name the streams wait
/// on. Kept in one step and said in a second, the later call's word could
/// reach the election first. The election then answered it to nobody and
/// dropped the first untold, and no stream named a successor. Another
/// term's name is said.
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

/// The settings of a lead a case waits for by the clock: over a shared
/// lease a take leads one renew deadline behind its write.
fn brief() -> ElectionSettings {
    ElectionSettings {
        duration: Duration::from_millis(600),
        renew_period: Duration::from_millis(20),
        renew_deadline: Duration::from_millis(400),
    }
}

/// How long a case waits by the clock for the election's thread.
const PATIENCE: Duration = Duration::from_secs(20);

/// The term the election's thread leads under, waited for by the clock.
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

/// The status `stream` ends under, waited for by the clock.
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

/// A call that names a successor waits for that standby alone, its whole
/// wait, and refuses where the wait ends unmet: by the name, and by what
/// the wait found. The leader then leads on with nothing changed: its
/// election leads the same term, a standby's stream stands, and a second
/// call is answered as the first. No name was kept: a later leave, with no
/// name, ends the stream plainly.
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

    // A call that is not refused waits for a word of the role, and this
    // case tells none: each call is given five seconds of the case's clock.
    let refused = || async {
        let call = control.step_down(step_down("controller-1", 50));
        let answered = tokio::time::timeout(Duration::from_secs(5), call).await;
        answered.expect("an answer").expect_err("refused")
    };

    // Another standby holds the head: the one named has no stream here.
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

    // The one named stands, and has not said the head.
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

/// A call whose named standby holds the head hands the lease over. Each
/// standby's stream then ends with the successor's name, once the
/// election answered: the named standby's own stream and every other's.
/// The call answers as a call with no name does.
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
