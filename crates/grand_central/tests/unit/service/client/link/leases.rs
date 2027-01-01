mod handed_back;
mod lost_ends;
mod pairs;

use super::*;
use crate::service::proto::{completed, Dispatched, Pick, Pin};

const PAGED: u32 = 3;

fn keyed(lease: u64, key: u64, workers: &[u64]) -> decide_answer::Answer {
    let mut decision = picked_of(lease, Side::Single, workers);
    decision.leases[0].session_key = key;
    decide_answer::Answer::Decision(decision)
}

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

fn picked(lease: u64, workers: &[u64]) -> decide_answer::Answer {
    decide_answer::Answer::Decision(picked_of(lease, Side::Single, workers))
}

async fn taken(peer: &mut Peer, id: u8, answer: decide_answer::Answer) -> Decision {
    let link = peer.link.clone();
    let mut ask = Box::pin(link.ask(request(id), WAIT));
    assert!(poll(ask.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(request(id)));
    peer.answer(id, WELCOME_TERM, answer);
    within(ask).await.expect("the asker takes its decision").0
}

fn sent(lease: u64, index: u32) -> gateway_frame::Frame {
    gateway_frame::Frame::Dispatched(Dispatched {
        lease_id: lease,
        target_index: index,
        side: Side::Single.into(),
        since_decision_micros: 0,
    })
}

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

fn said(link: &Link, offered: u32) -> (u32, Vec<LeaseAssertion>) {
    let ((count, _), listed, _) = paged(link, offered);
    (count, listed)
}

fn pinned(link: &Link, offered: u32) -> (u32, Vec<(u64, u64, u32)>) {
    let ((_, count), _, pins) = paged(link, offered);
    let pins = pins.iter().map(|pin| (pin.key, pin.worker_id, pin.dp_rank));
    (count, pins.collect())
}

#[tokio::test(start_paused = true)]
async fn a_mirror_dispatch_updates_no_live_pin_and_lists_chosen_in_hello_pages() {
    let mut peer = Peer::speaking(4, 4);
    peer.read_hello().await;

    // Live keyed pick (session_key = 42 -> worker 1, lease 10) dispatched.
    taken(&mut peer, 1, keyed(10, 42, &[1])).await;
    peer.link.queue_frame(sent(10, 0));
    let _ = within(peer.reports.next()).await;

    // Mirror keyed pick (same session_key = 42 -> worker 99, lease 20) dispatched.
    let mirror = DecideRequest {
        mirror: true,
        ..request(2)
    };
    let mut ask = Box::pin(peer.link.ask(mirror.clone(), WAIT));
    assert!(poll(ask.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(mirror));
    peer.answer(2, WELCOME_TERM, keyed(20, 42, &[99]));
    let _ = within(ask).await.expect("mirror answer");
    peer.link.queue_frame(sent(20, 0));
    let _ = within(peer.reports.next()).await;

    let ((lease_count, pin_count), leases, pins) = paged(&peer.link, 4);
    assert_eq!(
        (lease_count, pin_count),
        (2, 1),
        "HelloPage lists live and chosen mirror lease with only the live pin"
    );
    let summary: Vec<_> = leases
        .iter()
        .map(|a| {
            let l = a.lease.as_ref().expect("lease");
            (l.id, l.session_key, a.chosen, a.dispatched)
        })
        .collect();
    assert_eq!(
        summary,
        vec![(10, 42, false, true), (20, 0, true, true)],
        "mirror lease is listed as chosen with no session key"
    );
    assert_eq!(
        pins.iter()
            .map(|p| (p.key, p.worker_id))
            .collect::<Vec<_>>(),
        vec![(42, 1)],
        "mirror dispatch must not overwrite the live session pin"
    );
}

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

fn paged_session(link: &Link) -> Peer {
    let told = Welcome {
        protocol: PAGED,
        ..welcome(8, GRACE)
    };
    Peer::session(link.clone(), Endpoint::from_static(NOWHERE), told)
}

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

async fn holds(link: &Link, count: usize) {
    within(async {
        while link.shared.state().leases.len() != count {
            tokio::task::yield_now().await;
        }
    })
    .await;
}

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
        assert!(unanswered.ids.contains_key(id.as_slice()));
        assert_eq!(unanswered.oldest_first.len(), 1);
        unanswered.forget(&id);
        assert!(unanswered.ids.is_empty() && unanswered.oldest_first.is_empty());
    }
}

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
    let bare = picked_of(14, Side::Single, &[]);
    let _ = taken(&mut peer, 4, decide_answer::Answer::Decision(bare)).await;
    assert!(matches!(
        link.ask(request(5), Duration::ZERO).await,
        Err(DecisionUnavailable::Late)
    ));
    assert_eq!(within(peer.requests.next()).await, Some(request(5)));
    peer.answer(5, WELCOME_TERM, picked(15, &[70]));
    let _ = taken(&mut peer, 6, picked(16, &[70])).await;
    assert_eq!(said(&link, PAGED), (1, vec![asserted(16, 6, 70, false)]));
}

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
    for (seq, report) in [(4, sent(7, 1)), (5, completed(7))] {
        let said = within(next.reports.next()).await.expect("a report");
        assert_eq!((said.seq, said.frame), (seq, Some(report)));
    }
    assert_eq!(said(&link, PAGED), (0, Vec::new()));
}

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
    assert_eq!(link.frames_dropped(), 2);
    assert_eq!(said(&link, PAGED), (0, Vec::new()));
    // No lease listed and no page sent: the hello states all the link holds, so its controller
    // frees each dispatched side it still holds of the gateway.
    assert!(states_all(&link, PAGED), "the list is whole, and empty");
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "the report line holds at most LINE reports")]
fn a_report_that_finds_the_line_over_its_bound_panics() {
    let link = Link::idle();
    let mut retired = Marks::default();
    let mut state = link.shared.state();
    let over = (0..)
        .take(LINE + 1)
        .map(|lease| (Instant::now(), gone(lease), false));
    state.line.extend(over);
    state.wait(gone(u64::MAX), false, &mut retired);
}

fn taken_behind(link: &Link, lease: u64, reports: &[gateway_frame::Frame]) -> bool {
    let mark = link.waits_put_out(lease);
    let mark = mark.expect("a side of the lease stands");
    for report in reports {
        link.queue_frame(report.clone());
    }
    mark.put_out()
}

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

#[test]
fn a_cancelled_end_whose_answer_sent_no_byte_states_no_first_token() {
    let link = Link::idle();
    held(&link, 4, 8);
    let waits: Vec<_> = (1..=3)
        .map(|lease| link.waits_put_out(lease).expect("the lease stands"))
        .collect();
    assert!(waits[0].put_out());
    assert!(waits[1].first_byte());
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

fn held(link: &Link, count: u64, id_bytes: usize) {
    let mut retired = Marks::default();
    let mut state = link.shared.state();
    for lease in 1..=count {
        let mut id = vec![7; id_bytes];
        id[..8].copy_from_slice(&lease.to_be_bytes());
        let request = Id::of(&id);
        let (lease, own, decode) =
            Held::of(&picked_of(lease, Side::Single, &[70]), &request).expect("a single's entry");
        state.enter(lease, own, decode, &mut retired);
    }
}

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
    assert!(frame.encoded_len() < ENTRY_MAX, "{}", frame.encoded_len());
}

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

fn states_all(link: &Link, offered: u32) -> bool {
    let mut frames = link.shared.hello(GATEWAY, LEADER_TERM, offered).into_iter();
    let first = frames.next().expect("the hello");
    let Some(gateway_frame::Frame::Hello(hello)) = first.frame else {
        panic!("the first frame is the hello: {first:?}");
    };
    hello.resume
}

#[test]
fn a_hello_says_that_it_states_all_only_where_its_list_is_whole() {
    // Behind such a hello that counts nothing, its controller releases what it holds of the
    // gateway.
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

#[tokio::test(start_paused = true)]
async fn a_hello_behind_a_queue_that_its_asker_read_does_not_say_that_it_states_all() {
    let mut peer = Peer::speaking(8, PAGED);
    peer.read_hello().await;
    let link = peer.link.clone();
    let (budget, wait) = (Duration::from_secs(1), Duration::from_secs(30));
    assert!(states_all(&link, PAGED), "a link that holds nothing");

    // Read by its asker, and let go by its host. A hello said here would have its controller drop a
    // ticket that the request is about to wait on.
    let mut asked = Box::pin(link.ask(request(1), budget));
    assert!(poll(asked.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(request(1)));
    peer.answer(1, 5, queued(9, wait));
    within(asked).await.expect("the queue is the ask's answer");
    assert!(!states_all(&link, PAGED), "its asker has the ticket");
    link.lets_go(9);
    assert!(states_all(&link, PAGED), "the host let the ticket go");

    // A ticket its asker read and never let go holds for the answer's longest wait and three
    // dispatch deadlines more, since a turn told inside that wait stands behind it.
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

fn dial_ended(link: &Link, status: &Status) {
    let why = Error::from(status.clone());
    link.shared.state().refused(&why);
}

#[tokio::test]
async fn the_hello_behind_a_refusal_that_names_its_pages_sends_none_once() {
    let refusals = [
        Status::unimplemented(format!("{PAGE_NAMED} is not served by this build")),
        Status::invalid_argument(format!("{PAGE_NAMED}.leases[0].worker_id is 0")),
    ];
    for refusal in refusals {
        let mut peer = Peer::speaking(4, PAGED);
        let link = peer.link.clone();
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
        assert_eq!(said(&link, PAGED).0, 1, "{refusal:?}");
    }
}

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

#[tokio::test]
async fn a_session_that_stood_refuses_its_pages_by_their_name_alone() {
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
        assert_eq!(said(&link, PAGED).0, 1, "{end:?}");
    }
}

#[test]
fn a_lease_never_dispatched_leaves_the_table_once_no_file_remembers_it() {
    // A file remembers a lease for 120 seconds past its dispatch deadline. The table is pruned at a
    // hello alone: a lease never dispatched nor reported stays until the first hello past that age.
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

    let _ = taken(&mut peer, 2, keyed(8, 41, &[72])).await;
    link.queue_frame(sent(8, 0));
    let _ = taken(&mut peer, 3, keyed(9, 0, &[73])).await;
    link.queue_frame(sent(9, 0));
    assert_eq!(pinned(&link, PAGED), (1, vec![(41, 72, 1)]));
    for older in [0, PAGED - 1] {
        assert_eq!(pinned(&link, older), (0, Vec::new()), "protocol {older}");
    }

    link.queue_frame(completed(8));
    link.queue_frame(completed(9));
    assert_eq!(paged(&link, PAGED).0, (0, 1));
    let unserved = Status::unimplemented(format!("{PAGE_NAMED} is not served by this build"));
    dial_ended(&link, &unserved);
    assert_eq!(paged(&link, PAGED).0, (0, 0));
}

fn pins_of(link: &Link, keys: std::ops::RangeInclusive<u64>) {
    let mut state = link.shared.state();
    let now = Instant::now();
    for key in keys {
        state.pins.sent(key, (70, 1), now);
    }
}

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

    // More leases than a hello counts list no pin either: pages of pins alone would have the
    // controller free every lease the link holds.
    held(&link, u64::from(HELLO_LEASES) + 1, 8);
    assert_eq!(paged(&link, PAGED).0, (0, 0));
}

#[test]
fn the_link_keeps_the_keys_it_sent_last_in_two_generations() {
    let link = Link::idle();
    let generation = u64::try_from(PIN_GENERATION).expect("a generation's size");
    let count = |link: &Link| pinned(link, PAGED).0;
    pins_of(&link, 1..=2 * generation);
    assert_eq!(u64::from(count(&link)), 2 * generation, "both are full");
    pins_of(&link, 2 * generation..=2 * generation);
    assert_eq!(u64::from(count(&link)), 2 * generation);

    let newer = 2 * generation + 1;
    pins_of(&link, newer..=newer);
    let (kept, pins) = pinned(&link, PAGED);
    assert_eq!(u64::from(kept), generation + 1);
    assert_eq!(pins.first().map(|pin| pin.0), Some(generation + 1));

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

fn keys_stated(link: &Link) -> [Vec<(u64, u64)>; 2] {
    let (_, leases, pins) = paged(link, PAGED);
    let leases = leases.iter().map(|said| (said.worker_id, said.worker_key));
    let pins = pins.iter().map(|pin| (pin.worker_id, pin.worker_key));
    [leases.collect(), pins.collect()]
}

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

    link.key_row(Some(WorkerId(71)), Some((WorkerId(72), 710)));
    assert_eq!(keys_stated(&link), told, "a worker that was replaced");
    link.key_row(Some(WorkerId(72)), None);
    assert_eq!(keys_stated(&link), told);

    link.key_row(None, Some((WorkerId(73), 730)));
    let _ = taken(&mut peer, 2, keyed(8, 42, &[73, 74])).await;
    link.key_rows(vec![(WorkerId(74), 740)]);
    assert_eq!(keys_stated(&link)[0], [(71, 710), (73, 730)]);
    link.queue_frame(sent(8, 1));
    let both = vec![(71, 710), (74, 740)];
    assert_eq!(keys_stated(&link), [both.clone(), both]);
}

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

    leave(last + 1..=last + 1);
    assert_eq!((stated(1), stated(generation)), (0, 0));
    assert_eq!(stated(generation + 1), generation + 2);
    assert_eq!(stated(last + 1), last + 2);
    assert_eq!(stated(u64::MAX), 9, "a worker of the list");
    link.key_row(Some(WorkerId(u64::MAX - 1)), None);
    assert_eq!(stated(u64::MAX - 1), 0);
}

#[test]
fn unanswered_forgets_lazily_preserves_eviction_order_and_compacts() {
    let id_of = |n: usize| Id::of(&n.to_be_bytes());
    let mut unanswered = Unanswered::default();
    unanswered.keep(&id_of(0));
    unanswered.keep(&id_of(0));
    assert_eq!(
        (unanswered.ids.len(), unanswered.oldest_first.len()),
        (1, 1)
    );

    unanswered.keep(&id_of(1));
    unanswered.forget(id_of(0).as_slice());
    assert_eq!(
        (unanswered.ids.len(), unanswered.oldest_first.len()),
        (1, 2)
    );
    unanswered.keep(&id_of(0));
    for n in 2..UNANSWERED {
        unanswered.keep(&id_of(n));
    }
    assert_eq!(unanswered.ids.len(), UNANSWERED);
    assert!(unanswered.contains(&id_of(1)) && unanswered.contains(&id_of(0)));

    unanswered.keep(&id_of(UNANSWERED));
    assert_eq!(unanswered.ids.len(), UNANSWERED);
    assert!(!unanswered.contains(&id_of(1)));
    assert!(unanswered.contains(&id_of(0)) && unanswered.contains(&id_of(UNANSWERED)));

    unanswered.keep(&id_of(UNANSWERED + 1));
    assert!(!unanswered.contains(&id_of(0)));
    assert!(unanswered.contains(&id_of(2)));

    let mut storm = Unanswered::default();
    for n in 0..UNANSWERED {
        storm.keep(&id_of(n));
    }
    for n in (0..UNANSWERED).rev() {
        storm.forget(id_of(n).as_slice());
    }
    assert!(storm.ids.is_empty() && storm.oldest_first.is_empty());

    let mut compacted = Unanswered::default();
    compacted.keep(&id_of(0));
    for n in 1..2 * UNANSWERED {
        compacted.keep(&id_of(n));
        compacted.forget(id_of(n).as_slice());
    }
    assert_eq!(compacted.ids.len(), 1);
    assert_eq!(compacted.oldest_first.len(), 2 * UNANSWERED);
    compacted.keep(&id_of(2 * UNANSWERED));
    assert_eq!(compacted.ids.len(), 2);
    assert_eq!(compacted.oldest_first.len(), 2);
    assert!(compacted.oldest_first.capacity() <= 2 * UNANSWERED);
    assert!(compacted.contains(&id_of(0)) && compacted.contains(&id_of(2 * UNANSWERED)));
}

#[tokio::test]
async fn a_mirror_lease_is_listed_chosen_without_live_pins_and_survives_unread_completion_hand_back(
) {
    let mut peer = Peer::session(
        Link::idle(),
        Endpoint::from_static(NOWHERE),
        Welcome {
            protocol: 4,
            ..welcome(8, GRACE)
        },
    );
    assert_eq!(opened_with(&mut peer).await, (0, 0));
    let link = peer.link.clone();

    // Live keyed ask pins key 41 -> worker 70; mirror keyed ask uses key 99 -> worker 80.
    let _ = taken(&mut peer, 1, keyed(7, 41, &[70])).await;
    link.queue_frame(sent(7, 0));
    let _ = within(peer.reports.next()).await.expect("live dispatch");

    let mirror_req = DecideRequest {
        mirror: true,
        ..request(2)
    };
    let mut mirror_ask = Box::pin(link.ask(mirror_req.clone(), WAIT));
    assert!(poll(mirror_ask.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(mirror_req));
    peer.answer(2, WELCOME_TERM, keyed(8, 99, &[80, 81]));
    let _ = within(mirror_ask).await.expect("mirror decision");
    link.queue_frame(sent(8, 1));
    let _ = within(peer.reports.next()).await.expect("mirror dispatch");

    let ((lease_count, pin_count), listed, pins) = paged(&link, 4);
    assert_eq!((lease_count, pin_count), (2, 1));
    assert_eq!(
        pins.iter()
            .map(|p| (p.key, p.worker_id, p.dp_rank))
            .collect::<Vec<_>>(),
        vec![(41, 70, 1)],
        "mirror dispatch must never write a live session pin"
    );
    let mirror_listed = |listed: &[LeaseAssertion], id: u64, when: &str| {
        let matches = |a: &&LeaseAssertion| a.lease.as_ref().is_some_and(|l| l.id == id);
        let copy = listed.iter().find(matches);
        let copy = copy.unwrap_or_else(|| panic!("{when}: the copy's lease {id} is listed"));
        assert!(copy.chosen && copy.dispatched, "{when}: {copy:?}");
        assert_eq!((copy.worker_id, copy.dp_rank), (81, 1), "{when}");
        let key = copy.lease.as_ref().map(|lease| lease.session_key);
        assert_eq!(key, Some(0), "{when}: a copy states no session key");
    };
    let listed_ids = |listed: &[LeaseAssertion]| -> Vec<u64> {
        listed
            .iter()
            .filter_map(|a| a.lease.as_ref().map(|l| l.id))
            .collect()
    };
    mirror_listed(&listed, 8, "dispatched");

    // The copy's end is queued and its session closes before the transport reads it.
    link.queue_frame(completed(8));
    peer.end_session().await;
    drop(peer);
    mirror_listed(&paged(&link, 4).1, 8, "behind the first hand-back");

    // The next session's start queues the replay behind its Welcome, and the hold rides with it.
    let mut next = Peer::session(
        link.clone(),
        Endpoint::from_static(NOWHERE),
        Welcome {
            protocol: 4,
            ..welcome(8, GRACE)
        },
    );
    assert_eq!(
        said(&link, 4).0,
        1,
        "the queued replay holds the copy's lease"
    );
    assert_eq!(opened_with(&mut next).await, (2, 2));
    next.end_session().await;
    drop(next);
    mirror_listed(&paged(&link, 4).1, 8, "behind the second hand-back");

    // Reconnecting and consuming the replayed Completed leaves only live lease 7 listed after close.
    let mut consumed = Peer::session(
        link.clone(),
        Endpoint::from_static(NOWHERE),
        Welcome {
            protocol: 4,
            ..welcome(8, GRACE)
        },
    );
    assert_eq!(opened_with(&mut consumed).await, (2, 2));
    let replayed = within(consumed.reports.next()).await.expect("replayed end");
    assert_eq!(replayed.frame, Some(completed(8)));
    consumed.end_session().await;
    drop(consumed);
    assert_eq!(
        listed_ids(&paged(&link, 4).1),
        vec![7],
        "consumed copy Completed must not return to HelloPage after session close"
    );

    // Overflow eviction: a full line drops an unread copy's end and its hold with it.
    let mut overflow = Peer::session(
        link.clone(),
        Endpoint::from_static(NOWHERE),
        Welcome {
            protocol: 4,
            ..welcome(8, GRACE)
        },
    );
    assert_eq!(opened_with(&mut overflow).await, (1, 1));
    let mirror_req2 = DecideRequest {
        mirror: true,
        ..request(3)
    };
    let mut mirror_ask2 = Box::pin(link.ask(mirror_req2.clone(), WAIT));
    assert!(poll(mirror_ask2.as_mut()).is_pending());
    assert_eq!(within(overflow.requests.next()).await, Some(mirror_req2));
    overflow.answer(3, WELCOME_TERM, keyed(9, 99, &[80, 81]));
    let _ = within(mirror_ask2).await.expect("second mirror decision");
    link.queue_frame(sent(9, 1));
    let _ = within(overflow.reports.next())
        .await
        .expect("second mirror dispatch");
    link.queue_frame(completed(9));
    overflow.end_session().await;
    drop(overflow);
    mirror_listed(&paged(&link, 4).1, 9, "before line overflow");
    for lease in (100..).take(LINE) {
        link.queue_frame(gone(lease));
    }
    assert_eq!(link.frames_dropped(), 1);
    assert_eq!(
        listed_ids(&paged(&link, 4).1),
        vec![7],
        "the dropped end took the copy's lease"
    );
}
