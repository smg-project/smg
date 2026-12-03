//! The leases a link holds for its host and the pages its hello sends: a
//! single's lease from the answer its asker took to the report of its end,
//! what a page says of it, where no page is sent, the hello behind one
//! whose pages a controller refused by name, and the lease that leaves the
//! table with no report of its end.

use super::*;
use crate::service::proto::{Dispatched, Pick};

/// The first protocol version whose controller reads pages.
const PAGED: u32 = 3;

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
/// offers `offered`: the leases it counts, and the leases its pages list,
/// in the order of their ids, each without its age. The frames are read
/// as a session sends them: the hello first, each page numbered behind
/// the frame before it, the last page alone saying so, and no frame past
/// a frame's bound as encoded.
fn said(link: &Link, offered: u32) -> (u32, Vec<LeaseAssertion>) {
    let mut frames = link.shared.hello(GATEWAY, LEADER_TERM, offered).into_iter();
    let first = frames.next().expect("the hello");
    let Some(gateway_frame::Frame::Hello(hello)) = first.frame else {
        panic!("the first frame is the hello: {first:?}");
    };
    assert_eq!((first.seq, hello.pin_count), (1, 0));
    let mut listed = Vec::new();
    let (mut seq, mut last) = (1, false);
    for frame in frames {
        seq += 1;
        assert!(!last, "no page stands behind the last");
        assert_eq!((frame.seq, frame.term_floor), (seq, LEADER_TERM));
        assert!(frame.encoded_len() <= MAX_FRAME, "{}", frame.encoded_len());
        let Some(gateway_frame::Frame::HelloPage(page)) = frame.frame else {
            panic!("a page stands behind the hello: {frame:?}");
        };
        assert!(page.pins.is_empty() && page.vetoes.is_empty());
        assert!(!page.leases.is_empty() && page.leases.len() <= PAGE_LEASES);
        last = page.last;
        listed.extend(page.leases);
    }
    assert_eq!(last, hello.lease_count > 0, "a hello that counts is paged");
    for lease in &mut listed {
        lease.age_ms = 0;
    }
    listed.sort_by_key(|said| said.lease.as_ref().map(|lease| lease.id));
    (hello.lease_count, listed)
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
/// list.
async fn opened_with(peer: &mut Peer) -> (u32, usize) {
    let first = within(peer.reports.next()).await.expect("the hello");
    let Some(gateway_frame::Frame::Hello(hello)) = first.frame else {
        panic!("the first frame is the hello: {first:?}");
    };
    let (mut listed, mut last) = (0, hello.lease_count == 0);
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
        while link.shared.state.lock().leases.len() != count {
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

/// The table takes a single's lease under a pick and nothing else: no
/// shed, no pair's lease, no encode request's, no lease whose pick holds
/// no first target, and no answer its asker did not take.
#[tokio::test]
async fn the_table_takes_a_single_under_a_pick_and_no_other_answer() {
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
    // The line follows the page, numbered behind it.
    for (seq, report) in [(3, sent(7, 1)), (4, completed(7))] {
        let said = within(next.reports.next()).await.expect("a report");
        assert_eq!((said.seq, said.frame), (seq, Some(report)));
    }
    assert_eq!(said(&link, PAGED), (0, Vec::new()));
}

/// A report of a lease's end that a session's queue took has left the
/// link, whatever becomes of that session: the lease is listed no more.
/// Where the next hello lists another lease its controller frees the
/// omitted one. A hello that lists none sends no page, as the last one
/// here, and its controller frees nothing by it. A line at its bound
/// drops its oldest report, and an end dropped there takes its lease out
/// the same way.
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
    assert_eq!(link.frames_dropped(), 1);
    assert_eq!(said(&link, PAGED), (0, Vec::new()));
}

/// The entries of `count` leases laid in the link's table as their askers'
/// answers lay them, each of a request whose id is `id_bytes` long.
fn held(link: &Link, count: u64, id_bytes: usize) {
    let mut state = link.shared.state.lock();
    for lease in 1..=count {
        let mut id = vec![7; id_bytes];
        id[..8].copy_from_slice(&lease.to_be_bytes());
        let request = Arc::<[u8]>::from(id);
        let (lease, entry) =
            Held::of(&picked_of(lease, Side::Single, &[70]), &request).expect("a single's entry");
        state.leases.insert(lease, entry);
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
    link.shared.state.lock().refused(&why);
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
        let mut state = link.shared.state.lock();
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
    assert_eq!(link.shared.state.lock().leases.len(), 3);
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
    link.shared.state.lock().refused(&why);
    assert_eq!(said(&link, PAGED), listed);
}
