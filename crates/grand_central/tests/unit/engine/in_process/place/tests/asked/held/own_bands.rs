//! The host's own ticket under an admission whose scheduler holds one band
//! in a queue of its own: the wait that queue states, in its frame and on
//! its ticket, and the queue's size beside the scheduler's cap.

use super::{kept_asks::budget_of, *};
use crate::engine::AdmissionResult;

/// The band the cases' own queue holds.
const BAND: i32 = 5;
/// The longest wait that queue states.
const OWN_WAIT: Duration = Duration::from_millis(250);

/// An engine whose host holds requests, under the document of
/// [`admitting`] with three queues: the band [`BAND`] holds two tickets,
/// each for [`OWN_WAIT`]. Every other band up to [`TOP`] waits a second
/// in a queue of eight, and the scheduler's cap is eight.
fn banded() -> InProcess {
    let mut document = admitting("enforce");
    let queues = json!([
        { "priority": BAND - 1, "size": 8, "timeout_ms": 1000 },
        { "priority": BAND, "size": 2, "timeout_ms": 250 },
        { "priority": TOP, "size": 8, "timeout_ms": 1000 },
    ]);
    let batch = document.admissions.get_mut("batch").expect("the admission");
    let scheduler = batch.scheduler.as_mut().expect("a scheduler");
    scheduler.size = Some(8);
    scheduler.queues = serde_json::from_value(queues).expect("three queues");
    holds(document)
}

/// A request of the own queue's band, as the host states it.
fn of_the_band(host: &Host) -> PlaceRequest<'_> {
    PlaceRequest {
        priority: BAND,
        ..host.request()
    }
}

/// A first ask of the own queue's band waits on the host's own ticket
/// for that queue's longest wait, and ends there with the scheduler's
/// retry hint. A band of another queue waits that queue's.
#[tokio::test(start_paused = true)]
async fn the_hosts_own_ticket_waits_its_bands_own_longest_wait() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(banded(), 2, &peer);
    let request = of_the_band(&host);
    let ticket = own_ticket(&host, &mut peer, &request).await;
    let told = Duration::from_micros(ticket.max_wait_micros.into());
    assert!(told <= OWN_WAIT, "the band's own wait: {told:?}");
    // The ticket's deadline is on the process clock: the paused clock is brought up to it,
    // so the wait reads from the ticket and not from the test's start.
    let paused = tokio::time::Instant::now().into_std();
    tokio::time::advance(Instant::now().saturating_duration_since(paused)).await;
    let began = tokio::time::Instant::now();
    let waited = Turn::Waited {
        retry_after_secs: HINT,
    };
    assert_eq!(host.engine.turn(ticket).await, waited);
    let ended = began.elapsed();
    assert!(ended < 2 * OWN_WAIT, "under the admission's: {ended:?}");

    let other = host.request();
    let ticket = own_ticket(&host, &mut peer, &other).await;
    let told = Duration::from_micros(ticket.max_wait_micros.into());
    assert!(told > 2 * OWN_WAIT, "the other queue's wait: {told:?}");
    assert!(silent(&mut peer), "no word of the host's own tickets");
}

/// The first frame of such a band states the queue's longest wait as its
/// budget, where that is longer than its host's wait. The ticket that
/// keeps the ask waits no longer than that, from the frame.
#[tokio::test(start_paused = true)]
async fn a_first_frame_states_its_bands_own_longest_wait() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(banded(), 2, &peer);
    let request = of_the_band(&host);
    let mut ask = pin!(host.ask(&request));
    assert!(poll(ask.as_mut()).is_pending(), "the ask waits");
    let sent = peer.requests.next().await.expect("the ask went out");
    assert_eq!(budget_of(&sent), OWN_WAIT, "the band's own wait");
    let asked = timeout(PATIENCE, ask).await.expect("its host's wait ends");
    let own = kept_by(asked.place(&request));
    let left = Duration::from_micros(own.max_wait_micros.into());
    assert!(left <= OWN_WAIT, "one wait from the frame: {left:?}");
}

/// What the host's own engine counted for the admission `batch` under
/// `result`: in the own queue's band, which the counts tell with every band
/// that is none of the contract's four, then in the band 0 of the cases'
/// other requests.
fn counted_as(host: &Host, result: AdmissionResult) -> (u64, u64) {
    let mut counts = (0, 0);
    host.engine.admission_counts(|row| {
        if row.admission == "batch" && row.result == result {
            match row.band {
                None => counts.0 = row.count,
                Some(0) => counts.1 = row.count,
                Some(_) => {}
            }
        }
    });
    counts
}

/// A queue's size bounds the host's own tickets of its bands, beside the
/// scheduler's cap over every queue. A request of the queue's band over
/// its size is shed under the admission's name, while a band of another
/// queue still takes a ticket. A ticket given up frees its band's place.
/// The queue's refusal is counted `band-full` while the scheduler's cap
/// has room, and `full` where both caps stand reached.
#[tokio::test(start_paused = true)]
async fn the_hosts_own_tickets_keep_a_bands_own_cap() {
    // A window for each ask of the case: an ask with no credit sends none.
    let mut peer = Peer::speaking(16, 3);
    peer.read_hello().await;
    let host = Host::of(banded(), 2, &peer);
    let request = of_the_band(&host);
    let first = own_ticket(&host, &mut peer, &request).await;
    own_ticket(&host, &mut peer, &request).await;
    let full = || Unplaced::Shed {
        reason: ShedReason::FlowLimit,
        emptied_by: ADMISSION,
        retry_after_secs: HINT,
        side: None,
    };
    let refused = unanswered(&host, &mut peer, &request).await;
    assert_eq!(refused.err(), Some(full()), "the queue's two tickets");
    assert_eq!(counted_as(&host, AdmissionResult::BandFull), (1, 0));
    assert_eq!(counted_as(&host, AdmissionResult::Full), (0, 0));

    // The admission's eight bound the tickets of every band together.
    let other = host.request();
    for _ in 2..8 {
        own_ticket(&host, &mut peer, &other).await;
    }
    let refused = unanswered(&host, &mut peer, &other).await;
    assert_eq!(refused.err(), Some(full()), "the admission's eight");
    assert_eq!(counted_as(&host, AdmissionResult::Full), (0, 1));

    host.engine.give_up(first, ReleaseReason::ClientGone);
    own_ticket(&host, &mut peer, &request).await;
    let refused = unanswered(&host, &mut peer, &request).await;
    assert_eq!(refused.err(), Some(full()), "its place was taken again");
    // Both caps stand reached there: the refusal is the admission's.
    assert_eq!(counted_as(&host, AdmissionResult::Full), (1, 1));
    assert_eq!(counted_as(&host, AdmissionResult::BandFull), (1, 0));
}
