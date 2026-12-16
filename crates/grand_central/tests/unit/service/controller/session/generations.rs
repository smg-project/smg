//! The generation a welcome states, each one that enters behind it, and a session's `SpecAck`.

use super::*;

async fn pushed(session: &mut Opened, seq: u64, generation: u64, document: &str) {
    let answer = session.frame().await;
    assert_eq!((answer.seq, answer.term), (seq, 1), "{answer:?}");
    let Some(controller_frame::Frame::Spec(push)) = answer.frame else {
        panic!("a SpecPush is the next frame: {answer:?}");
    };
    assert_eq!(push.generation, generation);
    assert_eq!(push.document, document.as_bytes());
    assert_eq!(push.format, "yaml");
    assert!(!push.digest.is_empty());
    assert_eq!(push.needs, None);
}

/// Restarts reset generation numbers, so a matching `Hello` cannot identify the document.
#[tokio::test]
async fn a_welcome_states_the_generation_in_force_and_its_document_follows() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let first = spec(false);
    applied(&bed, &first);

    let mut session = open(bed.addr).await;
    let mut said = hello(GATEWAY);
    if let Some(Frame::Hello(hello)) = said.frame.as_mut() {
        hello.generation = 1;
    }
    session.send(said).await;
    let answer = session.frame().await;
    let Some(controller_frame::Frame::Welcome(welcome)) = answer.frame else {
        panic!("a Welcome answers a Hello: {answer:?}");
    };
    assert_eq!(welcome.generation, 1);
    pushed(&mut session, 2, 1, &first).await;
}

/// With no initial spec, the pushes follow `Welcome` in generation order.
#[tokio::test]
async fn a_standing_session_is_pushed_each_generation_that_enters() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let mut session = open(bed.addr).await;
    assert_eq!(session.welcomed(1).await.generation, 0);

    let (first, second) = (spec(false), spec(true));
    applied(&bed, &first);
    pushed(&mut session, 2, 1, &first).await;
    applied(&bed, &second);
    pushed(&mut session, 3, 2, &second).await;
}

/// The gateway row keeps only the current session's latest answer, in frame order.
#[tokio::test]
async fn a_spec_ack_is_kept_with_the_seat_and_ends_nothing() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let (first, second) = (spec(false), spec(true));
    applied(&bed, &first);
    let mut session = open(bed.addr).await;
    session.welcomed(1).await;
    pushed(&mut session, 2, 1, &first).await;
    assert_eq!(bed.shared.gateways.answers(), []);

    let ack = |accepted: bool, error: &str| {
        let ack = proto::SpecAck {
            generation: 1,
            accepted,
            error: error.to_owned(),
        };
        frame(0, Some(Frame::SpecAck(ack)))
    };
    session.send(ack(true, "")).await;
    // Truncate at a UTF-8 boundary within `ANSWER_ERROR_MAX` bytes, before this two-byte character.
    let long = format!("{}\u{e9} and more", "x".repeat(ANSWER_ERROR_MAX - 1));
    session.send(ack(false, &long)).await;
    let kept = SpecAnswer {
        generation: 1,
        accepted: false,
        error: "x".repeat(ANSWER_ERROR_MAX - 1),
    };
    let shown = async {
        while bed.shared.gateways.answers() != [(GATEWAY.to_owned(), kept.clone())] {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    timeout(Duration::from_secs(20), shown)
        .await
        .expect("the row shows the session's last answer");

    applied(&bed, &second);
    pushed(&mut session, 3, 2, &second).await;

    let mut again = open(bed.addr).await;
    again.welcomed(1).await;
    assert_eq!(bed.shared.gateways.answers(), []);
}

/// On a generation wake, check the fence first. A closed fence sends `NotLeader` before the status.
#[tokio::test]
async fn a_generation_that_enters_under_a_closed_fence_ends_the_session() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let mut session = open(bed.addr).await;
    session.welcomed(1).await;

    // No election step is published, so the generation wake is the first notice of release.
    assert!(bed.elector.release().expect("the release"));
    applied(&bed, &spec(false));
    assert_eq!(session.frame().await, not_leader(2, 1, ""));
    assert_eq!(session.status().await, (Code::Aborted, ENDED.to_owned()));
}

/// Once the door has the bytes, the session gets one push even if the source repeats the spec.
#[tokio::test]
async fn a_session_welcomed_ahead_of_its_documents_bytes_is_pushed_them_when_they_arrive() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let (first, second) = (spec(false), spec(true));
    // The store takes the document by its own entry, which passes no door.
    let mut running: PolicySpec = serde_yaml::from_str(&first).expect("a document");
    running.generation = 1;
    let running = AppliedSpec::validate(&running).expect("a valid document");
    bed.store.apply(running).expect("above the unbound start");

    let mut session = open(bed.addr).await;
    assert_eq!(session.welcomed(1).await.generation, 1);

    applied(&bed, &first);
    pushed(&mut session, 2, 1, &first).await;
    applied(&bed, &first);
    applied(&bed, &second);
    pushed(&mut session, 3, 2, &second).await;
}
