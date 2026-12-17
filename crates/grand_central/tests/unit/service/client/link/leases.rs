//! The leases a link holds for its host and the pages its hello sends: a
//! single's lease from the answer its asker took to the report of its end,
//! what a page says of it, where no page is sent, the hello behind one
//! whose pages a controller refused by name, and the lease that leaves the
//! table with no report of its end. The wait that a host took for a
//! request ends with its lease. Then the pins the link keeps: where each
//! keyed single was sent last, the pages that list them, and the keys the
//! table lets go. A pair's two sides have a module of their own.

mod handed_back;
mod lost_ends;
mod pairs;

use super::*;
// The contract's pin, where the cases above this module name the standard
// library's.
use crate::service::proto::{completed, Dispatched, Pick, Pin};

/// The first protocol version whose controller reads pages.
const PAGED: u32 = 3;

/// A single request's pick of `workers` under the lease `lease`, for the
/// session `key`.
fn keyed(lease: u64, key: u64, workers: &[u64]) -> decide_answer::Answer {
    let mut decision = picked_of(lease, Side::Single, workers);
    decision.leases[0].session_key = key;
    decide_answer::Answer::Decision(decision)
}

/// A decision that picks `workers`, each at rank 1, for a request whose
/// one lease `lease` is of the side `side`.
fn picked_of(lease: u64, side: Side, workers: &[u64]) -> Decision {
    let targets = workers.iter().map(|&id| Target {
        id,
        dp_rank: 1,
        ..Target::default()
    });
    Decision {
        leases: vec![Lease {
            id: lease,
            side: side.into(),
            session_key: 9,
            ..Lease::default()
        }],
        outcome: Some(decision::Outcome::Pick(Pick {
            targets: targets.collect(),
        })),
        ..Decision::default()
    }
}

/// A single request's pick of `workers` under the lease `lease`.
fn picked(lease: u64, workers: &[u64]) -> decide_answer::Answer {
    decide_answer::Answer::Decision(picked_of(lease, Side::Single, workers))
}

/// Asks under `id` over the peer's session, answers `answer` there, and
/// returns the decision its asker took.
async fn taken(peer: &mut Peer, id: u8, answer: decide_answer::Answer) -> Decision {
    let link = peer.link.clone();
    let mut ask = Box::pin(link.ask(request(id), WAIT));
    assert!(poll(ask.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(request(id)));
    peer.answer(id, WELCOME_TERM, answer);
    within(ask).await.expect("the asker takes its decision").0
}

/// The report of a dispatch of `lease` on the target at `index` of its pick.
fn sent(lease: u64, index: u32) -> gateway_frame::Frame {
    gateway_frame::Frame::Dispatched(Dispatched {
        lease_id: lease,
        target_index: index,
        side: Side::Single.into(),
        since_decision_micros: 0,
    })
}

/// What the link's next hello says at a replica whose `Leader` answer
/// offers `offered`: the leases and the pins it counts, the leases its
/// pages list, in the order of their ids, each without its age, and the
/// pins they list, in the order of their keys. The frames are read as a
/// session sends them: the hello first, each page numbered behind the
/// frame before it, the leases' pages ahead of the pins', the last page
/// alone saying so, and no frame past a frame's bound as encoded. The
/// hello counts what its pages list.
fn paged(link: &Link, offered: u32) -> ((u32, u32), Vec<LeaseAssertion>, Vec<Pin>) {
    let mut frames = link.shared.hello(GATEWAY, LEADER_TERM, offered).into_iter();
    let first = frames.next().expect("the hello");
    let Some(gateway_frame::Frame::Hello(hello)) = first.frame else {
        panic!("the first frame is the hello: {first:?}");
    };
    assert_eq!(first.seq, 1);
    let (mut listed, mut pins) = (Vec::new(), Vec::new());
    let (mut seq, mut last) = (1, false);
    for frame in frames {
        seq += 1;
        assert!(!last, "no page stands behind the last");
        assert_eq!((frame.seq, frame.term_floor), (seq, LEADER_TERM));
        assert!(frame.encoded_len() <= MAX_FRAME, "{}", frame.encoded_len());
        let Some(gateway_frame::Frame::HelloPage(page)) = frame.frame else {
            panic!("a page stands behind the hello: {frame:?}");
        };
        assert!(page.vetoes.is_empty());
        // A page lists leases or pins, and no lease behind a pin.
        assert!(page.leases.is_empty() != page.pins.is_empty(), "{page:?}");
        assert!(page.leases.is_empty() || pins.is_empty());
        assert!(page.leases.len() <= PAGE_LEASES && page.pins.len() <= PAGE_PINS);
        last = page.last;
        listed.extend(page.leases);
        pins.extend(page.pins);
    }
    let counted = (hello.lease_count, hello.pin_count);
    assert_eq!(last, counted != (0, 0), "a hello that counts is paged");
    assert_eq!(
        (u32::try_from(listed.len()), u32::try_from(pins.len())),
        (Ok(counted.0), Ok(counted.1))
    );
    for lease in &mut listed {
        lease.age_ms = 0;
    }
    listed.sort_by_key(|said| said.lease.as_ref().map(|lease| lease.id));
    pins.sort_by_key(|pin| pin.key);
    (counted, listed, pins)
}

/// The leases that hello counts, and the leases its pages list ([`paged`]).
fn said(link: &Link, offered: u32) -> (u32, Vec<LeaseAssertion>) {
    let ((count, _), listed, _) = paged(link, offered);
    (count, listed)
}

/// The pins that hello counts, and the ones its pages list: each by its
/// key, its worker and its rank ([`paged`]).
fn pinned(link: &Link, offered: u32) -> (u32, Vec<(u64, u64, u32)>) {
    let ((_, count), _, pins) = paged(link, offered);
    let pins = pins.iter().map(|pin| (pin.key, pin.worker_id, pin.dp_rank));
    (count, pins.collect())
}

/// What a page says of the lease `lease` of the request `id`: on `worker`,
/// dispatched or not.
fn asserted(lease: u64, id: u8, worker: u64, dispatched: bool) -> LeaseAssertion {
    LeaseAssertion {
        lease: picked_of(lease, Side::Single, &[]).leases.pop(),
        request_id: vec![id],
        worker_id: worker,
        dp_rank: 1,
        dispatched,
        ..LeaseAssertion::default()
    }
}

/// The link's next session, welcomed on protocol 3 by a replica whose
/// `Leader` answer offered it, under a welcome that tells a grace period:
/// its hello pages what the link holds.
fn paged_session(link: &Link) -> Peer {
    let told = Welcome {
        protocol: PAGED,
        ..welcome(8, GRACE)
    };
    Peer::session(link.clone(), Endpoint::from_static(NOWHERE), told)
}

/// The hello a session opened with and the pages behind it, read off the
/// frames it sends: the leases the hello counts, and how many the pages
/// list. The pins' pages are read past.
async fn opened_with(peer: &mut Peer) -> (u32, usize) {
    let first = within(peer.reports.next()).await.expect("the hello");
    let Some(gateway_frame::Frame::Hello(hello)) = first.frame else {
        panic!("the first frame is the hello: {first:?}");
    };
    let (mut listed, mut last) = (0, (hello.lease_count, hello.pin_count) == (0, 0));
    while !last {
        let frame = within(peer.reports.next()).await.expect("a page");
        let Some(gateway_frame::Frame::HelloPage(page)) = frame.frame else {
            panic!("a page stands behind a hello that counts: {frame:?}");
        };
        listed += page.leases.len();
        last = page.last;
    }
    (hello.lease_count, listed)
}

/// Waits until the link's table holds `count` leases.
async fn holds(link: &Link, count: usize) {
    within(async {
        while link.shared.state().leases.len() != count {
            tokio::task::yield_now().await;
        }
    })
    .await;
}

/// A single's lease is listed from the answer its asker took. It is
/// listed waiting on the first target of its pick, and dispatched on the
/// worker its dispatch names, by the pick's own targets. The report of its end
/// takes it out where a session's queue takes that report. A replica
/// that offers no protocol 3 is sent no page of it.
#[tokio::test]
async fn a_single_lease_is_listed_from_its_answer_to_the_report_of_its_end() {
    let mut peer = Peer::speaking(4, PAGED);
    assert_eq!(opened_with(&mut peer).await, (0, 0), "nothing is held yet");
    let link = peer.link.clone();
    let decision = taken(&mut peer, 1, picked(7, &[70, 71])).await;
    assert_eq!(decision.leases[0].id, 7);
    assert_eq!(said(&link, PAGED), (1, vec![asserted(7, 1, 70, false)]));
    for older in [0, PAGED - 1] {
        assert_eq!(said(&link, older), (0, Vec::new()), "protocol {older}");
    }
    // A dispatch on a target the pick does not hold marks nothing.
    link.queue_frame(sent(7, 2));
    assert_eq!(said(&link, PAGED).1, [asserted(7, 1, 70, false)]);
    link.queue_frame(sent(7, 1));
    assert_eq!(said(&link, PAGED), (1, vec![asserted(7, 1, 71, true)]));
    link.queue_frame(completed(7));
    assert_eq!(said(&link, PAGED), (0, Vec::new()), "its end left the link");
    for (seq, report) in [(2, sent(7, 2)), (3, sent(7, 1)), (4, completed(7))] {
        let said = within(peer.reports.next()).await.expect("a report");
        assert_eq!((said.seq, said.frame), (seq, Some(report)));
    }
}

/// A request's id is kept in place to its bound and shared past it, and
/// the two serve alike. The ask under it holds the id against a second
/// ask and takes its own answer. Its lease is listed under the id's own
/// bytes to the report of its end, and the ids kept for the word of an
/// ask sent again are read by those bytes.
#[tokio::test]
async fn an_id_kept_in_place_and_one_shared_past_the_bound_serve_alike() {
    for (lease, length) in (1..).zip([1, ID_KEPT, ID_KEPT + 1, MAX_REQUEST_ID]) {
        let id = vec![9; length];
        let kept = Id::of(&id);
        assert_eq!(matches!(kept, Id::Kept { .. }), length <= ID_KEPT);
        assert_eq!(kept.as_slice(), id, "{length} bytes");
        let asked = DecideRequest {
            request_id: id.clone(),
            ..DecideRequest::default()
        };
        let mut peer = Peer::speaking(2, PAGED);
        let link = peer.link.clone();
        let mut ask = Box::pin(link.ask(asked.clone(), WAIT));
        assert!(poll(ask.as_mut()).is_pending());
        assert_eq!(within(peer.requests.next()).await, Some(asked.clone()));
        assert!(matches!(
            poll(Box::pin(link.ask(asked, WAIT)).as_mut()),
            Poll::Ready(Err(DecisionUnavailable::InFlight))
        ));
        let answer = DecideAnswer {
            request_id: id.clone(),
            term: WELCOME_TERM,
            answer: Some(picked(lease, &[70])),
            encode: None,
        };
        let decide = peer.decide.as_ref().expect("the decide stream is open");
        decide.send(Ok(answer)).expect("the reader takes the frame");
        let (taken, _) = within(ask).await.expect("the asker takes its decision");
        assert_eq!(taken.leases[0].id, lease);
        let listed = LeaseAssertion {
            request_id: id.clone(),
            ..asserted(lease, 0, 70, false)
        };
        assert_eq!(said(&link, PAGED), (1, vec![listed]), "{length} bytes");
        link.queue_frame(completed(lease));
        assert_eq!(said(&link, PAGED), (0, Vec::new()), "{length} bytes");

        let mut unanswered = Unanswered::default();
        unanswered.keep(&kept);
        unanswered.keep(&kept);
        assert!(unanswered.ids.contains(id.as_slice()));
        assert_eq!(unanswered.oldest_first.len(), 1);
        unanswered.forget(&id);
        assert!(unanswered.ids.is_empty() && unanswered.oldest_first.is_empty());
    }
}

/// A single's lease ends under any side its host names: a completion can
/// state the side its request was served under, a decode's or an encode's.
/// Such an end takes the lease out, as one that states the single's does.
/// No hello lists a request that ended as one in flight.
#[tokio::test]
async fn a_singles_lease_ends_under_any_side_its_end_names() {
    let mut peer = Peer::speaking(4, PAGED);
    let link = peer.link.clone();
    for (lease, side) in [(7, Side::Decode), (8, Side::Encode), (9, Side::Prefill)] {
        let _ = taken(&mut peer, 1, picked(lease, &[70])).await;
        link.queue_frame(sent(lease, 0));
        assert_eq!(said(&link, PAGED).0, 1);
        let ended = Completed {
            lease_id: lease,
            side: side.into(),
            ..Completed::default()
        };
        link.queue_frame(gateway_frame::Frame::Completed(ended));
        assert_eq!(said(&link, PAGED), (0, Vec::new()), "under {side:?}");
    }
}

/// The table takes a lease under a pick and nothing else: no shed, no two
/// leases that name no pair's sides, no encode's lease, no lease whose
/// pick holds no first target, and no answer its asker did not take.
#[tokio::test]
async fn the_table_takes_a_lease_under_a_pick_and_no_other_answer() {
    let mut peer = Peer::speaking(8, PAGED);
    let link = peer.link.clone();
    let _ = taken(&mut peer, 1, decision(11, &[Side::Single])).await;
    let pair = Decision {
        leases: vec![Lease::default(); 2],
        ..picked_of(12, Side::Prefill, &[70])
    };
    let _ = taken(&mut peer, 2, decide_answer::Answer::Decision(pair)).await;
    let encode = picked_of(13, Side::Encode, &[70]);
    let _ = taken(&mut peer, 3, decide_answer::Answer::Decision(encode)).await;
    // A pick that holds no target: a page has no worker to list it on.
    let bare = picked_of(14, Side::Single, &[]);
    let _ = taken(&mut peer, 4, decide_answer::Answer::Decision(bare)).await;
    // An ask whose budget ended: its answer is released as late.
    assert!(matches!(
        link.ask(request(5), Duration::ZERO).await,
        Err(DecisionUnavailable::Late)
    ));
    assert_eq!(within(peer.requests.next()).await, Some(request(5)));
    peer.answer(5, WELCOME_TERM, picked(15, &[70]));
    let _ = taken(&mut peer, 6, picked(16, &[70])).await;
    assert_eq!(said(&link, PAGED), (1, vec![asserted(16, 6, 70, false)]));
}

/// An asker can leave with no handle behind an answer it was handed: the
/// link gives the lease back by a report, and the report takes the entry
/// out. Two roads: an asker dropped with its answer in its channel, and
/// a decision its host could not read.
#[tokio::test]
async fn an_asker_that_leaves_with_no_handle_leaves_no_lease_listed() {
    let mut peer = Peer::speaking(4, PAGED);
    let link = peer.link.clone();
    let asked = link
        .shared
        .begin(request(1), None, 0)
        .expect("the ask is sent");
    assert_eq!(within(peer.requests.next()).await, Some(request(1)));
    peer.answer(1, WELCOME_TERM, picked(7, &[70]));
    // The answer stands in the asker's channel, unread: the lease is held.
    holds(&link, 1).await;
    drop(asked);
    assert_eq!(said(&link, PAGED), (0, Vec::new()), "an asker dropped");

    let unread = taken(&mut peer, 2, picked(8, &[70])).await;
    assert_eq!(said(&link, PAGED).0, 1);
    link.release_late(unread);
    assert_eq!(said(&link, PAGED), (0, Vec::new()), "a decision unread");
    assert_eq!(opened_with(&mut peer).await, (0, 0));
    for lease in [7, 8] {
        assert_eq!(
            within(peer.reports.next()).await.expect("a release").frame,
            Some(release(lease, Side::Single, released::Reason::LateDecision))
        );
    }
}

/// With no session a report waits in the line. A dispatch said there
/// marks its lease all the same: the request was sent. An end that waits
/// leaves its lease listed, so the next session's controller holds the
/// lease when the end comes behind its welcome. The session's start
/// hands the line over, and the lease is listed no more.
#[tokio::test]
async fn an_end_that_waits_in_the_line_leaves_its_lease_listed_for_the_next_hello() {
    let mut peer = paged_session(&Link::idle());
    let link = peer.link.clone();
    let _ = taken(&mut peer, 1, picked(7, &[70, 71])).await;
    peer.end_session().await;
    link.queue_frame(sent(7, 1));
    link.queue_frame(completed(7));
    assert_eq!(said(&link, PAGED), (1, vec![asserted(7, 1, 71, true)]));

    let mut next = paged_session(&link);
    assert_eq!(opened_with(&mut next).await, (1, 1));
    // The line follows the pages, numbered behind them: the lease's
    // page, and the page of the pin its dispatch left.
    for (seq, report) in [(4, sent(7, 1)), (5, completed(7))] {
        let said = within(next.reports.next()).await.expect("a report");
        assert_eq!((said.seq, said.frame), (seq, Some(report)));
    }
    assert_eq!(said(&link, PAGED), (0, Vec::new()));
}

/// A report of a lease's end that a session's queue took has left the
/// link, whatever becomes of that session: the lease is listed no more.
/// Where the next hello lists another lease its controller frees the
/// omitted one. A hello that lists none sends no page, as the last one
/// here: it says that it states all the link holds, and its controller
/// frees each dispatched side it still holds of the gateway. A line at
/// its bound drops its oldest report, and an end dropped there takes its
/// lease out the same way.
#[tokio::test]
async fn an_end_lost_with_a_queue_or_dropped_by_the_line_is_listed_no_more() {
    let mut peer = Peer::speaking(4, PAGED);
    let link = peer.link.clone();
    let _ = taken(&mut peer, 1, picked(7, &[70])).await;
    let _ = taken(&mut peer, 2, picked(8, &[70])).await;
    link.queue_frame(completed(7));
    peer.end_session().await;
    assert_eq!(said(&link, PAGED), (1, vec![asserted(8, 2, 70, false)]));

    link.queue_frame(completed(8));
    assert_eq!(said(&link, PAGED).0, 1, "its end waits in the line");
    for lease in (100..).take(LINE) {
        link.queue_frame(gone(lease));
    }
    // The single's end 7 was handed back to the line ahead of 8: both are dropped.
    assert_eq!(link.frames_dropped(), 2);
    assert_eq!(said(&link, PAGED), (0, Vec::new()));
    assert!(states_all(&link, PAGED), "the list is whole, and empty");
}

/// A report that finds the line over its bound is a fault of the link.
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "the report line holds at most LINE reports")]
fn a_report_that_finds_the_line_over_its_bound_panics() {
    let link = Link::idle();
    let mut state = link.shared.state();
    let over = (0..)
        .take(LINE + 1)
        .map(|lease| (Instant::now(), gone(lease), false));
    state.line.extend(over);
    state.wait(gone(u64::MAX), false);
}

/// Whether a frame's reader still takes the mark of the wait under `lease`
/// behind `reports`. It reads the mark ahead of them, as the reader does
/// under the link's lock, and swaps behind them.
fn taken_behind(link: &Link, lease: u64, reports: &[gateway_frame::Frame]) -> bool {
    let mark = link.waits_put_out(lease);
    let mark = mark.expect("a side of the lease stands");
    for report in reports {
        link.queue_frame(report.clone());
    }
    mark.put_out()
}

/// The wait that a host took for a request ends with the report of its
/// lease's end. A frame's reader that read the mark ahead of that end
/// swaps behind it in vain, under whichever side the end names. An end
/// that waits in the line ends the wait all the same, though its lease
/// stays listed. The mark of a lease that stands is taken.
#[tokio::test]
async fn the_end_of_a_lease_ends_the_wait_of_its_request() {
    let mut peer = Peer::speaking(8, PAGED);
    let link = peer.link.clone();
    for (id, lease) in [(1, 7), (2, 8), (3, 9), (4, 10)] {
        let _ = taken(&mut peer, id, picked(lease, &[70])).await;
    }
    assert!(taken_behind(&link, 7, &[sent(7, 0)]), "its lease stands");
    assert!(!taken_behind(&link, 8, &[completed(8)]));
    let named = release(9, Side::Decode, released::Reason::ClientGone);
    assert!(!taken_behind(&link, 9, &[named]), "under any side");

    peer.end_session().await;
    assert!(!taken_behind(&link, 10, &[completed(10)]));
    assert_eq!(said(&link, PAGED).0, 2, "the end in the line stays listed");
}

/// A cancelled end whose wait sent no byte states no time to a first token,
/// put out or not yet: its client heard none, though its host read one.
#[test]
fn a_cancelled_end_whose_answer_sent_no_byte_states_no_first_token() {
    let link = Link::idle();
    held(&link, 4, 8);
    let waits: Vec<_> = (1..=3)
        .map(|lease| link.waits_put_out(lease).expect("the lease stands"))
        .collect();
    assert!(waits[0].put_out());
    assert!(waits[1].first_byte());
    // The third's wait stands at its end: neither put out nor sent.
    for lease in 1..=4 {
        link.queue_frame(gateway_frame::Frame::Completed(Completed {
            lease_id: lease,
            side: Side::Single.into(),
            class: completed::Class::Cancelled.into(),
            ttft_micros: 1500,
            ..Completed::default()
        }));
    }
    let stated: Vec<_> = link
        .shared
        .state()
        .line
        .iter()
        .map(|(_, frame, _)| match frame {
            gateway_frame::Frame::Completed(ended) => ended.ttft_micros,
            _ => u32::MAX,
        })
        .collect();
    assert_eq!(stated, [0, 1500, 0, 1500]);
}

/// The entries of `count` leases laid in the link's table as their askers'
/// answers lay them, each of a request whose id is `id_bytes` long.
fn held(link: &Link, count: u64, id_bytes: usize) {
    let mut state = link.shared.state();
    for lease in 1..=count {
        let mut id = vec![7; id_bytes];
        id[..8].copy_from_slice(&lease.to_be_bytes());
        let request = Id::of(&id);
        let (lease, own, decode) =
            Held::of(&picked_of(lease, Side::Single, &[70]), &request).expect("a single's entry");
        state.enter(lease, own, decode);
    }
}

/// A hello counts every lease the link holds, and its pages list each
/// once: 512 a page at most, and no page past a frame's bound as encoded,
/// which a request's id of 256 bytes reaches first. An entry with every
/// field at its longest, in a frame numbered as high as a frame goes, is
/// inside the room a page keeps for one more.
#[test]
fn the_pages_list_each_lease_once_inside_both_bounds_of_a_page() {
    let short = Link::idle();
    held(&short, 513, 8);
    let frames = short.shared.hello(GATEWAY, LEADER_TERM, PAGED);
    let (count, listed) = said(&short, PAGED);
    assert_eq!((count, listed.len(), frames.len()), (513, 513, 3));

    let long = Link::idle();
    held(&long, 513, MAX_REQUEST_ID);
    let frames = long.shared.hello(GATEWAY, LEADER_TERM, PAGED);
    let (count, listed) = said(&long, PAGED);
    assert_eq!((count, listed.len()), (513, 513));
    assert!(frames.len() > 3, "the bytes' bound cuts a page first");
    let ids = listed.iter().filter_map(|said| said.lease.as_ref());
    assert_eq!(
        ids.map(|lease| lease.id).collect::<FxHashSet<_>>().len(),
        513
    );

    let longest = LeaseAssertion {
        lease: Some(Lease {
            id: u64::MAX,
            kind: -1,
            side: -1,
            target_index: u32::MAX,
            generation: u64::MAX,
            session_key: u64::MAX,
            tokens: u32::MAX,
            term: u64::MAX,
            dispatch_ttl_ms: u32::MAX,
            origin: -1,
        }),
        request_id: vec![7; MAX_REQUEST_ID],
        worker_id: u64::MAX,
        dp_rank: u32::MAX,
        dispatched: true,
        age_ms: u32::MAX,
        chosen: true,
        worker_key: u64::MAX,
    };
    let page = HelloPage {
        leases: vec![longest],
        last: true,
        ..HelloPage::default()
    };
    let frame = numbered(u64::MAX, u64::MAX, gateway_frame::Frame::HelloPage(page));
    // A page of many entries states its length in one byte more.
    assert!(frame.encoded_len() < ENTRY_MAX, "{}", frame.encoded_len());
}

/// A link that holds more leases than a hello counts lists none: a list
/// cut short would have its controller free the leases it left out. At
/// the bound it lists them all.
#[test]
fn a_link_past_the_hellos_bound_lists_no_lease() {
    let link = Link::idle();
    held(&link, u64::from(HELLO_LEASES), 8);
    let (count, listed) = said(&link, PAGED);
    assert_eq!(
        (count, u32::try_from(listed.len())),
        (HELLO_LEASES, Ok(HELLO_LEASES))
    );
    held(&link, u64::from(HELLO_LEASES) + 1, 8);
    assert_eq!(said(&link, PAGED), (0, Vec::new()));
}

/// Whether the hello made for a controller whose replica offers `offered`
/// says that it states all the link holds (`Hello.resume`).
fn states_all(link: &Link, offered: u32) -> bool {
    let mut frames = link.shared.hello(GATEWAY, LEADER_TERM, offered).into_iter();
    let first = frames.next().expect("the hello");
    let Some(gateway_frame::Frame::Hello(hello)) = first.frame else {
        panic!("the first frame is the hello: {first:?}");
    };
    hello.resume
}

/// A hello says that it states all its link holds where its list is
/// whole: for a link that holds nothing, and for one within the hello's
/// bound. Its controller releases what it holds of the gateway behind
/// such a hello that counts nothing. The hello does not say so where its
/// list is cut short: past the bound, for a controller that reads no
/// page, and behind a refusal that named the pages. Such a link may hold
/// leases that its hello does not count.
#[test]
fn a_hello_says_that_it_states_all_only_where_its_list_is_whole() {
    let link = Link::idle();
    assert!(states_all(&link, PAGED), "a link that holds nothing");
    held(&link, u64::from(HELLO_LEASES), 8);
    assert!(states_all(&link, PAGED), "at the bound, each lease listed");
    assert!(!states_all(&link, PAGED - 1), "no page is read there");
    held(&link, u64::from(HELLO_LEASES) + 1, 8);
    assert!(!states_all(&link, PAGED), "past the bound");

    let link = Link::idle();
    held(&link, 3, 8);
    assert!(states_all(&link, PAGED), "three leases, each listed");
    let refusal = Status::unimplemented(format!("{PAGE_NAMED} is not served by this build"));
    dial_ended(&link, &refusal);
    assert!(!states_all(&link, PAGED), "its pages were refused by name");
}

/// A controller's queue under the ticket `ticket`, with `wait` left.
fn queued(ticket: u64, wait: Duration) -> decide_answer::Answer {
    let queue = Queue {
        ticket,
        max_wait_micros: u32::try_from(wait.as_micros()).expect("a wait in range"),
    };
    decide_answer::Answer::Decision(Decision {
        outcome: Some(decision::Outcome::Queue(queue)),
        ..Decision::default()
    })
}

/// A request has its queue's ticket from the read of the answer. A hello
/// made behind that read does not say that it states all the link holds,
/// though no waiter is filed under the ticket yet: said there, the word
/// would have its controller drop a ticket that the request is about to
/// wait on. The hello says the word again once the host lets the ticket
/// go. For an asker that says neither word of the ticket, it says so once
/// its controller can hold the ticket no more: three dispatch deadlines
/// behind the longest wait that the answer stated, since a turn told
/// inside that wait stands behind it. A queue that no asker reads enters
/// no ticket: the link gives it up by name.
#[tokio::test(start_paused = true)]
async fn a_hello_behind_a_queue_that_its_asker_read_does_not_say_that_it_states_all() {
    let mut peer = Peer::speaking(8, PAGED);
    peer.read_hello().await;
    let link = peer.link.clone();
    let (budget, wait) = (Duration::from_secs(1), Duration::from_secs(30));
    assert!(states_all(&link, PAGED), "a link that holds nothing");

    // Read by its asker, and let go by its host.
    let mut asked = Box::pin(link.ask(request(1), budget));
    assert!(poll(asked.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(request(1)));
    peer.answer(1, 5, queued(9, wait));
    within(asked).await.expect("the queue is the ask's answer");
    assert!(!states_all(&link, PAGED), "its asker has the ticket");
    link.lets_go(9);
    assert!(states_all(&link, PAGED), "the host let the ticket go");

    // Read by an asker that says no word of it: for as long as its
    // controller can hold the ticket, three dispatch deadlines behind
    // its own wait.
    let mut asked = Box::pin(link.ask(request(2), budget));
    assert!(poll(asked.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(request(2)));
    peer.answer(2, 5, queued(10, wait));
    within(asked).await.expect("the queue is the ask's answer");
    advance(wait).await;
    assert!(!states_all(&link, PAGED), "its turn may stand still");
    advance(3 * DISPATCH_TTL - Duration::from_millis(1)).await;
    assert!(!states_all(&link, PAGED), "its controller may hold it");
    advance(Duration::from_millis(1)).await;
    assert!(states_all(&link, PAGED), "behind it no such ticket stands");

    // Read by no asker: the link gives the ticket up, and counts none.
    let late = within(link.ask(request(3), budget)).await;
    assert!(matches!(late, Err(DecisionUnavailable::Late)), "{late:?}");
    assert_eq!(within(peer.requests.next()).await, Some(request(3)));
    peer.answer(3, 5, queued(11, wait));
    let given_up = gateway_frame::Frame::Released(Released {
        what: Some(released::What::Ticket(11)),
        reason: released::Reason::LateDecision.into(),
        side: Side::Unspecified.into(),
    });
    let report = within(peer.reports.next()).await.expect("a release");
    assert_eq!(report.frame, Some(given_up));
    assert!(states_all(&link, PAGED), "no asker read that queue");
}

/// The link names [`TURNS`] such tickets at most. One read past that takes
/// the place of the oldest, whose wait still holds the word. The host lets
/// go each ticket that the list names, and a hello says the word only
/// behind the wait of the one that left the list.
#[tokio::test(start_paused = true)]
async fn a_ticket_that_left_the_links_list_holds_the_word_to_its_waits_end() {
    let link = Link::idle();
    let (wait, now) = (Duration::from_secs(30), Instant::now());
    let last = u64::try_from(TURNS).expect("the bound fits") + 1;
    {
        let mut state = link.shared.state();
        for ticket in 1..=last {
            state.answered(ticket, now + wait, now);
        }
        assert_eq!(state.unfiled.len(), TURNS, "the list's bound");
    }
    for ticket in 2..=last {
        link.lets_go(ticket);
    }
    assert!(!states_all(&link, PAGED), "the first one's wait stands");
    advance(wait).await;
    assert!(states_all(&link, PAGED), "behind it no such ticket stands");
}

/// A session's queue follows its hello's last page: a veto said ahead of
/// the welcome is numbered behind the pages, so no frame stands between
/// two of them.
#[tokio::test]
async fn a_frame_queued_ahead_of_the_welcome_follows_the_last_page() {
    let link = Link::idle();
    held(&link, 513, 8);
    let (_seat, mut frames) = opening_under(&link, PAGED);
    link.veto(WorkerId(7), BREAKER, HALF_MINUTE)
        .expect("a veto ahead of the welcome");
    let mut kinds = Vec::new();
    for seq in 1..=4 {
        let frame = within(frames.next()).await.expect("a frame");
        assert_eq!(frame.seq, seq);
        kinds.push(match frame.frame {
            Some(gateway_frame::Frame::Hello(hello)) => ("hello", hello.lease_count),
            Some(gateway_frame::Frame::HelloPage(page)) => ("page", u32::from(page.last)),
            Some(gateway_frame::Frame::Veto(_)) => ("veto", 0),
            other => panic!("neither the hello, a page nor the veto: {other:?}"),
        });
    }
    assert_eq!(
        kinds,
        [("hello", 513), ("page", 0), ("page", 1), ("veto", 0)]
    );
}

/// Ends the peer's session with `status`, as a controller that refuses a
/// frame does, and waits for the link to read it.
async fn ended_with(peer: &mut Peer, status: Status) {
    let link = peer.link.clone();
    let controller = peer.controller.take().expect("the controller's stream");
    closes(&link, || {
        controller
            .send(Err(status))
            .expect("the session reader takes the status");
    })
    .await;
}

/// The end of the hello made last, read ahead of its welcome: the dial
/// hands it to the link's state so.
fn dial_ended(link: &Link, status: &Status) {
    let why = Error::from(status.clone());
    link.shared.state().refused(&why);
}

/// A controller that refuses a hello's pages names the page: its status is
/// `UNIMPLEMENTED` or `INVALID_ARGUMENT` in words that begin `HelloPage`.
/// It would refuse the same pages at every dial. So the hello behind such
/// an end sends none, and the welcome behind that clears the word: the
/// hello after it pages again. The end of a hello that sent no page sets
/// no word.
#[tokio::test]
async fn the_hello_behind_a_refusal_that_names_its_pages_sends_none_once() {
    let refusals = [
        Status::unimplemented(format!("{PAGE_NAMED} is not served by this build")),
        Status::invalid_argument(format!("{PAGE_NAMED}.leases[0].worker_id is 0")),
    ];
    for refusal in refusals {
        let mut peer = Peer::speaking(4, PAGED);
        let link = peer.link.clone();
        // A hello that sent no page: its refusal sets no word.
        assert_eq!(said(&link, PAGED).0, 0);
        dial_ended(&link, &refusal);
        let _ = taken(&mut peer, 1, picked(7, &[70])).await;
        peer.end_session().await;
        assert_eq!(said(&link, PAGED).0, 1, "{refusal:?}");
        dial_ended(&link, &refusal);
        let mut bare = paged_session(&link);
        assert_eq!(
            opened_with(&mut bare).await,
            (0, 0),
            "{refusal:?}: none once"
        );
        // Its welcome cleared the word.
        assert_eq!(said(&link, PAGED).0, 1, "{refusal:?}");
    }
}

/// A controller reads a hello's pages whole, and can refuse the hello
/// behind them for a cause that is not theirs: a term floor above its
/// term, a floor it does not believe, a presence table at its ceiling.
/// Such a status names no page, under the very codes a page is refused by.
/// Neither does a page that came late, nor an end of any other code. The
/// hello behind such an end is often the one a new leader restores from:
/// it lists the same leases.
#[test]
fn a_refusal_behind_the_pages_that_names_none_leaves_the_next_hello_its_pages() {
    let ends = [
        Status::failed_precondition("the gateway's term floor 7 is above this controller's term 1"),
        Status::invalid_argument("term_floor is 9: a floor is believed up to 4 above the term"),
        Status::resource_exhausted("the controller holds its ceiling of 4 present gateways"),
        Status::resource_exhausted("the controller cannot start another session"),
        Status::deadline_exceeded(format!("no {PAGE_NAMED} came within 1s")),
        Status::deadline_exceeded(format!("{PAGE_NAMED} named by the case")),
        Status::unimplemented("refused by the case"),
        Status::unavailable("refused by the case"),
    ];
    for end in ends {
        let link = Link::idle();
        held(&link, 3, 8);
        let listed = said(&link, PAGED);
        assert_eq!(listed.0, 3);
        dial_ended(&link, &end);
        assert_eq!(said(&link, PAGED), listed, "{end:?}");
    }
}

/// A controller that reads no page welcomes at the hello and ends the
/// session at the first page, by the page's name: a replica of an older
/// build, behind an address whose `Leader` answer offers protocol 3. Its
/// welcome picks protocol 2, or protocol 3 where the build declares the
/// pages and reads none: the end's words tell both, where the welcome's
/// version tells the first alone. That end comes behind the welcome and
/// is a refusal of the pages: the next hello sends none, so the link
/// keeps a session there, and the hello after it pages again. An end that
/// names no page refuses none, under the codes a page is refused by: a
/// veto past the controller's count ends a session that stood so.
#[tokio::test]
async fn a_session_that_stood_refuses_its_pages_by_their_name_alone() {
    // The protocol the welcome picks, the session's end, and what the
    // next hello counts and pages.
    let unserved = format!("{PAGE_NAMED} is not served by this build");
    let ends = [
        (2, Status::unimplemented(unserved.clone()), (0, 0)),
        (PAGED, Status::unimplemented(unserved), (0, 0)),
        (
            PAGED,
            Status::resource_exhausted("refused by the case"),
            (1, 1),
        ),
        (
            PAGED,
            Status::invalid_argument("refused by the case"),
            (1, 1),
        ),
    ];
    for (protocol, end, next) in ends {
        let mut peer = Peer::speaking(4, PAGED);
        let link = peer.link.clone();
        let _ = taken(&mut peer, 1, picked(7, &[70])).await;
        peer.end_session().await;
        let told = Welcome {
            protocol,
            ..welcome(8, GRACE)
        };
        let mut paged = Peer::offered(link.clone(), Endpoint::from_static(NOWHERE), told, PAGED);
        assert_eq!(opened_with(&mut paged).await, (1, 1));
        ended_with(&mut paged, end.clone()).await;
        let mut behind = paged_session(&link);
        assert_eq!(opened_with(&mut behind).await, next, "{end:?}");
        // The welcome behind a hello that sent no page clears the word.
        assert_eq!(said(&link, PAGED).0, 1, "{end:?}");
    }
}

/// A lease no dispatch was reported of leaves the table at a hello, once
/// its controller can file nothing of it: 120 seconds past its dispatch
/// deadline, the time a file remembers a lease behind that end. The
/// table is pruned at a hello alone: the entry of a lease its host never
/// dispatched and never reported stays until the first hello past that
/// age. Inside that time the lease is listed. A dispatched lease is
/// listed at any age: its end is its host's to report.
#[test]
fn a_lease_never_dispatched_leaves_the_table_once_no_file_remembers_it() {
    let link = Link::idle();
    held(&link, 4, 8);
    let span = Duration::from_secs(5) + REMEMBERED_FOR;
    let now = Instant::now();
    let ago = |past: Duration| now.checked_sub(past).expect("a clock past two minutes");
    let (lapsed, inside) = (
        ago(span + Duration::from_secs(1)),
        ago(span - Duration::from_secs(60)),
    );
    {
        let mut state = link.shared.state();
        for (lease, made, sent) in [(1, lapsed, None), (2, lapsed, Some(0)), (3, inside, None)] {
            let held = state.leases.get_mut(&lease).expect("the lease");
            held.lease.dispatch_ttl_ms = 5_000;
            (held.made, held.sent) = (made, sent);
        }
    }
    let (count, listed) = said(&link, PAGED);
    let ids = listed.iter().filter_map(|said| said.lease.as_ref());
    assert_eq!(
        (count, ids.map(|lease| lease.id).collect()),
        (3, vec![2, 3, 4])
    );
    assert_eq!(link.shared.state().leases.len(), 3);
}

/// A replica that does not lead ends a session that sent pages behind a
/// `NotLeader` frame and a status. That end sets no word: the next dial,
/// at the replica that leads, pages again. A change of leader is what the
/// pages are for.
#[tokio::test]
async fn a_session_ended_by_a_replica_that_does_not_lead_pages_again() {
    let mut peer = Peer::speaking(4, PAGED);
    let link = peer.link.clone();
    let _ = taken(&mut peer, 1, picked(7, &[70])).await;
    peer.end_session().await;
    let mut paged = paged_session(&link);
    assert_eq!(opened_with(&mut paged).await, (1, 1));
    let told = NotLeader {
        leader_address: "elsewhere".to_owned(),
        ..NotLeader::default()
    };
    let controller = paged.controller.take().expect("the controller's stream");
    closes(&link, || {
        let frame = ControllerFrame {
            term: WELCOME_TERM,
            frame: Some(controller_frame::Frame::NotLeader(told)),
            ..ControllerFrame::default()
        };
        controller.send(Ok(frame)).expect("the frame is taken");
        controller
            .send(Err(Status::failed_precondition(
                "this controller does not lead",
            )))
            .expect("the status is taken");
    })
    .await;
    assert!(matches!(link.ended().as_deref(), Some(Error::NotLeader(_))));
    let mut next = paged_session(&link);
    assert_eq!(opened_with(&mut next).await, (1, 1));
}

/// A welcome that does not come inside the dial's wait is no refusal of
/// the pages. A welcome is late at a change of leader for causes that are
/// not the pages, and that hello is the one the pages are for. The dial
/// reads that end as it reads a refusal, and sets no word: the next hello
/// lists the same leases.
#[test]
fn a_welcome_that_comes_late_behind_a_paged_hello_sets_no_word() {
    let link = Link::idle();
    held(&link, 3, 8);
    let listed = said(&link, PAGED);
    assert_eq!(listed.0, 3);
    let why = Error::NoAnswer {
        what: "the session's welcome",
        wait: ANSWER_WAIT,
    };
    link.shared.state().refused(&why);
    assert_eq!(said(&link, PAGED), listed);
}

/// A keyed single's dispatch pins its session key on the worker and rank
/// the report names, and the next hello's pages list the pin with the time
/// since that report. The pin stays behind the request's end: a session
/// that idles is listed. A later request of the key that goes elsewhere
/// moves the pin. A lease with no key pins nothing, and neither does a
/// dispatch that names no target of its pick. No pin is listed to a
/// replica that offers no protocol 3, nor on the hello behind one whose
/// pages a controller refused by name.
#[tokio::test]
async fn a_keyed_singles_dispatch_pins_its_key_where_the_request_went() {
    let mut peer = Peer::speaking(8, PAGED);
    let link = peer.link.clone();
    let _ = taken(&mut peer, 1, keyed(7, 41, &[70, 71])).await;
    assert_eq!(pinned(&link, PAGED), (0, Vec::new()), "no dispatch yet");
    link.queue_frame(sent(7, 2));
    assert_eq!(pinned(&link, PAGED).0, 0, "no target at that index");
    link.queue_frame(sent(7, 1));
    assert_eq!(pinned(&link, PAGED), (1, vec![(41, 71, 1)]));
    link.queue_frame(completed(7));
    assert_eq!(said(&link, PAGED), (0, Vec::new()));
    assert_eq!(pinned(&link, PAGED), (1, vec![(41, 71, 1)]), "it idles");

    // The pin's idle time counts from its dispatch's report.
    {
        let mut state = link.shared.state();
        let pin = state.pins.young.get_mut(&41).expect("the key's pin");
        pin.at = pin
            .at
            .checked_sub(Duration::from_secs(90))
            .expect("a clock past ninety seconds");
    }
    let (_, _, listed) = paged(&link, PAGED);
    let [idle] = listed.as_slice() else {
        panic!("one pin: {listed:?}");
    };
    assert!((90_000..95_000).contains(&idle.idle_ms), "{idle:?}");
    assert!(idle.model.is_empty(), "the model is stated empty");

    // The key's next request goes elsewhere, and one with no key beside it.
    let _ = taken(&mut peer, 2, keyed(8, 41, &[72])).await;
    link.queue_frame(sent(8, 0));
    let _ = taken(&mut peer, 3, keyed(9, 0, &[73])).await;
    link.queue_frame(sent(9, 0));
    assert_eq!(pinned(&link, PAGED), (1, vec![(41, 72, 1)]));
    for older in [0, PAGED - 1] {
        assert_eq!(pinned(&link, older), (0, Vec::new()), "protocol {older}");
    }

    // The two requests end, and the hello pages the pin alone. It paged:
    // its controller refused the pages by name, and the next one sends
    // none.
    link.queue_frame(completed(8));
    link.queue_frame(completed(9));
    assert_eq!(paged(&link, PAGED).0, (0, 1));
    let unserved = Status::unimplemented(format!("{PAGE_NAMED} is not served by this build"));
    dial_ended(&link, &unserved);
    assert_eq!(paged(&link, PAGED).0, (0, 0));
}

/// The link's pins laid as the dispatches of `keys` lay them, each on
/// worker 70 at rank 1.
fn pins_of(link: &Link, keys: std::ops::RangeInclusive<u64>) {
    let mut state = link.shared.state();
    let now = Instant::now();
    for key in keys {
        state.pins.sent(key, (70, 1), now);
    }
}

/// A hello counts the pins beside the leases, and pages of their own list
/// them behind the leases' pages: 1,024 a page at most, the last page of
/// all saying so. A link that holds pins and no lease pages the pins
/// alone. A page of pins at their longest is inside a frame's bound as
/// encoded. A link that holds more leases than a hello counts lists no
/// pin either: pages of pins alone would have its controller free every
/// lease it holds.
#[test]
fn the_pins_pages_follow_the_leases_and_the_last_page_of_all_says_so() {
    let link = Link::idle();
    pins_of(&link, 1..=2_049);
    let frames = link.shared.hello(GATEWAY, LEADER_TERM, PAGED);
    let (counted, _, pins) = paged(&link, PAGED);
    assert_eq!((counted, pins.len(), frames.len()), ((0, 2_049), 2_049, 4));
    let keys: Vec<u64> = pins.iter().map(|pin| pin.key).collect();
    assert_eq!(keys, (1..=2_049).collect::<Vec<u64>>(), "each key once");

    held(&link, 513, 8);
    let frames = link.shared.hello(GATEWAY, LEADER_TERM, PAGED);
    let (counted, listed, pins) = paged(&link, PAGED);
    assert_eq!(
        (counted, listed.len(), pins.len()),
        ((513, 2_049), 513, 2_049)
    );
    assert_eq!(
        frames.len(),
        6,
        "the hello, two pages of leases, three of pins"
    );

    let longest = Pin {
        key: u64::MAX,
        worker_id: u64::MAX,
        dp_rank: u32::MAX,
        idle_ms: u32::MAX,
        model: String::new(),
        worker_key: u64::MAX,
    };
    let body = longest.encoded_len();
    assert_eq!(1 + length_delimiter_len(body) + body, PIN_MAX);
    let page = HelloPage {
        pins: vec![longest; PAGE_PINS],
        last: true,
        ..HelloPage::default()
    };
    let frame = numbered(u64::MAX, u64::MAX, gateway_frame::Frame::HelloPage(page));
    assert!(frame.encoded_len() <= MAX_FRAME, "{}", frame.encoded_len());

    held(&link, u64::from(HELLO_LEASES) + 1, 8);
    assert_eq!(paged(&link, PAGED).0, (0, 0));
}

/// The link keeps the keys it sent last, in two generations of 32,768:
/// 65,536 keys at the most, what a hello counts. A key sent while the
/// younger generation is full turns the generations: the keys of the older
/// one leave, those no request was sent of while a whole generation of
/// other keys was. A key sent again is the younger generation's, by its
/// newest dispatch, and stays through the next turn. A key of the full
/// generation sent again turns nothing.
#[test]
fn the_link_keeps_the_keys_it_sent_last_in_two_generations() {
    let link = Link::idle();
    let generation = u64::try_from(PIN_GENERATION).expect("a generation's size");
    let count = |link: &Link| pinned(link, PAGED).0;
    pins_of(&link, 1..=2 * generation);
    assert_eq!(u64::from(count(&link)), 2 * generation, "both are full");
    // A key of the full generation, sent again: no turn.
    pins_of(&link, 2 * generation..=2 * generation);
    assert_eq!(u64::from(count(&link)), 2 * generation);

    // A key outside it: the first generation's keys leave.
    let newer = 2 * generation + 1;
    pins_of(&link, newer..=newer);
    let (kept, pins) = pinned(&link, PAGED);
    assert_eq!(u64::from(kept), generation + 1);
    assert_eq!(pins.first().map(|pin| pin.0), Some(generation + 1));

    // A key of the older generation goes to another worker: it is listed
    // once, there, and it stays where the generations turn again.
    let again = generation + 1;
    link.shared
        .state()
        .pins
        .sent(again, (71, 2), Instant::now());
    let (kept, pins) = pinned(&link, PAGED);
    assert_eq!(u64::from(kept), generation + 1, "listed once");
    assert_eq!(pins.first(), Some(&(again, 71, 2)));
    pins_of(&link, newer + 1..=newer + generation - 1);
    let (kept, pins) = pinned(&link, PAGED);
    assert_eq!(u64::from(kept), generation + 1, "a full generation and one");
    assert_eq!(pins[..2], [(again, 71, 2), (newer, 70, 1)]);
}

/// The workers the pages of the link's next hello name, each with the key
/// stated beside it: the leases' in the order of their ids, then the pins'
/// in the order of their session keys.
fn keys_stated(link: &Link) -> [Vec<(u64, u64)>; 2] {
    let (_, leases, pins) = paged(link, PAGED);
    let leases = leases.iter().map(|said| (said.worker_id, said.worker_key));
    let pins = pins.iter().map(|pin| (pin.worker_id, pin.worker_key));
    [leases.collect(), pins.collect()]
}

/// A page states beside a worker the key its row stated, as the link's
/// keeper told it: beside the worker of a lease, the one its dispatch
/// named, and beside the worker of a pin. A worker the keeper told nothing
/// of is stated with no key. A worker that left the keeper's list keeps
/// its key, by a replacement, a removal or a snapshot that holds it no
/// more: a request in flight and a session that idles name it still.
#[tokio::test]
async fn a_page_states_the_key_its_keeper_told_of_a_worker() {
    let mut peer = Peer::speaking(8, PAGED);
    let link = peer.link.clone();
    link.key_row(None, Some((WorkerId(70), 700)));
    let _ = taken(&mut peer, 1, keyed(7, 41, &[70, 71])).await;
    assert_eq!(keys_stated(&link), [vec![(70, 700)], Vec::new()]);
    link.queue_frame(sent(7, 1));
    let untold = [vec![(71, 0)], vec![(71, 0)]];
    assert_eq!(keys_stated(&link), untold, "the keeper told no key of it");
    link.key_row(None, Some((WorkerId(71), 710)));
    let told = [vec![(71, 710)], vec![(71, 710)]];
    assert_eq!(keys_stated(&link), told);

    // The worker is registered again under another id, and that one leaves.
    link.key_row(Some(WorkerId(71)), Some((WorkerId(72), 710)));
    assert_eq!(keys_stated(&link), told, "a worker that was replaced");
    link.key_row(Some(WorkerId(72)), None);
    assert_eq!(keys_stated(&link), told);

    // A snapshot's list takes the place of the keeper's list whole: a
    // worker it holds no more left, and one it holds stands under its key.
    link.key_row(None, Some((WorkerId(73), 730)));
    let _ = taken(&mut peer, 2, keyed(8, 42, &[73, 74])).await;
    link.key_rows(vec![(WorkerId(74), 740)]);
    assert_eq!(keys_stated(&link)[0], [(71, 710), (73, 730)]);
    link.queue_frame(sent(8, 1));
    let both = vec![(71, 710), (74, 740)];
    assert_eq!(keys_stated(&link), [both.clone(), both]);
}

/// The link keeps the keys of the workers that left its keeper's list in
/// two generations of 4,096: of at least the 4,096 that left last, and of
/// 8,192 at the most. A leave past a full generation turns the two, and
/// the workers of the older one are forgotten: a page states no key of
/// theirs. A worker of the list stands apart from both, whatever leaves.
#[test]
fn the_link_keeps_the_keys_of_the_workers_that_left_last_in_two_generations() {
    let link = Link::idle();
    let generation = u64::try_from(KEYS_LEFT).expect("a generation's size");
    assert_eq!(generation, 4_096);
    let stated = |worker: u64| key_of(&link, WorkerId(worker));
    let leave = |workers: std::ops::RangeInclusive<u64>| {
        for worker in workers {
            link.key_row(None, Some((WorkerId(worker), worker + 1)));
            link.key_row(Some(WorkerId(worker)), None);
        }
    };
    link.key_row(None, Some((WorkerId(u64::MAX), 9)));
    leave(1..=2 * generation);
    let last = 2 * generation;
    assert_eq!((stated(1), stated(last)), (2, last + 1), "both are full");

    // One more leaves: the workers of the first generation are forgotten.
    leave(last + 1..=last + 1);
    assert_eq!((stated(1), stated(generation)), (0, 0));
    assert_eq!(stated(generation + 1), generation + 2);
    assert_eq!(stated(last + 1), last + 2);
    assert_eq!(stated(u64::MAX), 9, "a worker of the list");
    // A worker the keeper told no key of leaves nothing behind.
    link.key_row(Some(WorkerId(u64::MAX - 1)), None);
    assert_eq!(stated(u64::MAX - 1), 0);
}
