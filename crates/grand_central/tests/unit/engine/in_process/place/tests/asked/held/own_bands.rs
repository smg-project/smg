//! The host's own ticket under an admission whose `bands` lists an entry:
//! the wait its band's entry states, in its frame and on its ticket, and
//! the entry's cap beside the admission's.

use super::{kept_asks::budget_of, *};
use crate::engine::AdmissionResult;

/// The band the cases' entry names.
const BAND: i32 = 5;
/// The longest wait that entry states.
const OWN_WAIT: Duration = Duration::from_millis(250);

/// An engine whose host holds requests, under the document of
/// [`admitting`] with one entry of `bands`: the band [`BAND`] holds two
/// tickets, each for [`OWN_WAIT`]. Every other band reads the admission's
/// second and its cap of eight.
fn banded() -> InProcess {
    let mut document = admitting("enforce");
    let entry = json!({
        "priority": { "min": BAND, "max": BAND },
        "queue_size": 2,
        "queue_timeout_ms": 250,
    });
    let batch = document.admissions.get_mut("batch");
    batch.expect("the admission").bands = vec![serde_json::from_value(entry).expect("an entry")];
    holds(document)
}

/// A request of the entry's band, as the host states it.
fn of_the_band(host: &Host) -> PlaceRequest<'_> {
    PlaceRequest {
        priority: BAND,
        ..host.request()
    }
}

/// A first ask of a band that an entry names waits on the host's own
/// ticket for the entry's longest wait, and ends there with the
/// admission's retry hint. A band that no entry names waits the
/// admission's.
#[tokio::test(start_paused = true)]
async fn the_hosts_own_ticket_waits_its_bands_own_longest_wait() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(banded(), 2, &peer);
    let request = of_the_band(&host);
    let ticket = own_ticket(&host, &mut peer, &request).await;
    let told = Duration::from_micros(ticket.max_wait_micros.into());
    assert!(told <= OWN_WAIT, "the band's own wait: {told:?}");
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
    assert!(told > 2 * OWN_WAIT, "the admission's own wait: {told:?}");
    assert!(silent(&mut peer), "no word of the host's own tickets");
}

/// The first frame of such a band states the entry's longest wait as its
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
/// `result`: in the entry's band, which the counts tell with every band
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

/// An entry's cap bounds the host's own tickets of its bands, beside the
/// admission's cap over every band. A request of the entry's band over
/// its cap is shed under the admission's name, while a band that no entry
/// names still takes a ticket. A ticket given up frees its band's place.
/// The entry's refusal is counted `band-full` while the admission's cap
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
    assert_eq!(refused.err(), Some(full()), "the entry's two tickets");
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
