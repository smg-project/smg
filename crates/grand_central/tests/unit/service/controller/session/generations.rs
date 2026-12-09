//! The generation a welcome states, each one that enters behind it, and a session's `SpecAck`.

use super::*;

/// The session's next frame is the push of `generation` over `document`,
/// numbered `seq` under term 1.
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

/// The welcome states the generation the store runs, and that generation's
/// document follows it. A hello that states the same number is pushed the
/// document all the same: a controller that starts again counts anew, so a
/// number names no document across two starts.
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

/// A session welcomed where the store runs no document is pushed nothing
/// behind its welcome. Each generation that enters while it stands is
/// pushed, in the order they entered.
#[tokio::test]
async fn a_standing_session_is_pushed_each_generation_that_enters() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let mut session = open(bed.addr).await;
    assert_eq!(session.welcomed(1).await.generation, 0);

    // The frames are numbered in a row: the first push is the session's
    // second frame, so nothing left between the welcome and it.
    let (first, second) = (spec(false), spec(true));
    applied(&bed, &first);
    pushed(&mut session, 2, 1, &first).await;
    applied(&bed, &second);
    pushed(&mut session, 3, 2, &second).await;
}

/// A `SpecAck` ends nothing, taken or refused. The gateway's row keeps the
/// last one its standing session said, its reason cut to
/// [`ANSWER_ERROR_MAX`] bytes on a character's boundary, and the gateway's
/// next session starts with none.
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
    // A reason longer than the row keeps, with a character of two bytes
    // across the cut: the kept text ends ahead of that character.
    let long = format!("{}\u{e9} and more", "x".repeat(ANSWER_ERROR_MAX - 1));
    session.send(ack(false, &long)).await;
    let kept = SpecAnswer {
        generation: 1,
        accepted: false,
        error: "x".repeat(ANSWER_ERROR_MAX - 1),
    };
    // A session's frames are read in their order: the row shows the
    // second answer once both were read.
    let shown = async {
        while bed.shared.gateways.answers() != [(GATEWAY.to_owned(), kept.clone())] {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    timeout(Duration::from_secs(20), shown)
        .await
        .expect("the row shows the session's last answer");

    // The session stands behind both answers: the next generation is its
    // next frame.
    applied(&bed, &second);
    pushed(&mut session, 3, 2, &second).await;

    // The gateway's next session has answered nothing yet.
    let mut again = open(bed.addr).await;
    again.welcomed(1).await;
    assert_eq!(bed.shared.gateways.answers(), []);
}

/// A generation that enters while the fence stands closed is not pushed:
/// the wake asks the fence first, and the session ends as at an election's
/// step, its `NotLeader` ahead of the status.
#[tokio::test]
async fn a_generation_that_enters_under_a_closed_fence_ends_the_session() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let mut session = open(bed.addr).await;
    session.welcomed(1).await;

    // The lease is given up and no step is published: the wake is the
    // session's first word of it.
    assert!(bed.elector.release().expect("the release"));
    applied(&bed, &spec(false));
    assert_eq!(session.frame().await, not_leader(2, 1, ""));
    assert_eq!(session.status().await, (Code::Aborted, ENDED.to_owned()));
}

/// A session welcomed where the store runs a generation whose bytes the
/// door does not hold is pushed nothing behind its welcome, which states
/// the generation. When a source shows the door that document, the door
/// keeps its bytes and the session is pushed them. Shown once more, the
/// document tells nothing: the session's next frame is the next
/// generation's push.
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

    // The frames are numbered in a row: the push is the session's second
    // frame, so nothing left between the welcome and it.
    applied(&bed, &first);
    pushed(&mut session, 2, 1, &first).await;
    applied(&bed, &first);
    applied(&bed, &second);
    pushed(&mut session, 3, 2, &second).await;
}
