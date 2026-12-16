//! A pick its gateway asks about again: ended only where it was not sent.

use super::*;
use crate::tracking::lease::Dispatch;

/// A request asked again after its first pick was sent keeps that pick.
#[tokio::test]
async fn a_request_asked_again_after_its_pick_was_sent_keeps_that_pick() {
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 8), None, [step]).await;
    let heard = Arc::new(Mutex::new(Vec::new()));
    let later = bed.store.apply(hearing(&heard, 2));
    later.expect("a later generation");
    let _seat = bed.welcomed(NAME, 1);
    let (_frames, _stream) = two_queued(&bed, at_read, &release).await;
    let gateway = told(NAME).gateway();
    let first = LeaseId(1 << 32 | 1);
    let store: &MemoryStore = bed.store.as_ref();
    assert!(store.dispatched(gateway, first, Dispatch::default(), bed.now()));
    let mut repeat = frame(1, 1);
    repeat.again = true;
    let (sender, mut answers) = mpsc::channel(1);
    let job = Job {
        request: Checked::new(repeat).expect("a frame the record holds"),
        gateway,
        received: bed.now(),
        answers: sender,
    };
    assert!(bed.shared.deciders.submit(job).is_none());
    let anew = timeout(PATIENCE, answers.recv()).await;
    let leased = matches!(anew, Ok(Some(Decided::Decision { lease: Some(_), .. })));
    assert!(leased, "{anew:?}");
    assert!(store.get(gateway, first).is_some(), "the sent pick stands");
    let abandoned = heard
        .lock()
        .contains(&(first.0, Some(ReleaseReason::Abandoned)));
    assert!(!abandoned, "the engine heard the sent pick end");
    let again = [0, 1].map(|ended| bed.count(DecideCounter::AskedAgain(ended)));
    assert_eq!(again, [1, 0]);
    assert_eq!(store.live(gateway), 4);
}
