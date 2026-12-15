//! The sides of a pair's lease a link holds and lists: its prefill and its
//! decode under one id, each from the answer its asker took to the report
//! of its own end. A decode its first decision named and no call issued is
//! listed chosen, and leaves with its prefill while it stands so. A decode
//! call's answer takes its place, and the call asked again takes that issue
//! back. A hello counts the sides one by one, and a keyed side's dispatch
//! pins that side's own key. The wait that a pair's host took ends with
//! the pair's last side.

use super::*;
use crate::service::proto::Pair;

/// A decision under the one lease `lease`, of the side `side`, that picks
/// each prefill of `prefills` at rank 1 with the decode of `decodes` beside
/// it at rank 2. Its lease states the session key 9.
fn paired(lease: u64, side: Side, prefills: &[u64], decodes: &[u64]) -> Decision {
    let mut decision = picked_of(lease, side, prefills);
    if let Some(decision::Outcome::Pick(pick)) = &mut decision.outcome {
        for (target, &decode) in pick.targets.iter_mut().zip(decodes) {
            target.pair = Some(Pair {
                decode_id: decode,
                decode_dp_rank: 2,
            });
        }
    }
    decision
}

/// A pair's pick under the lease `lease`. Where `issued` it issues the
/// decode side beside the prefill, under the session key 10. Otherwise it
/// issues the prefill alone, and names the decodes.
fn pair(lease: u64, prefills: &[u64], decodes: &[u64], issued: bool) -> Decision {
    let mut decision = paired(lease, Side::Prefill, prefills, decodes);
    if issued {
        let decode = Lease {
            side: Side::Decode.into(),
            session_key: 10,
            ..decision.leases[0]
        };
        decision.leases.push(decode);
    }
    decision
}

/// A decode call's answer under the pair's lease `lease`: the decode side
/// alone, under the session key 10, on each decode of `decodes` beside the
/// lease's prefill.
fn called(lease: u64, prefill: u64, decodes: &[u64]) -> decide_answer::Answer {
    let prefills = vec![prefill; decodes.len()];
    let mut decision = paired(lease, Side::Decode, &prefills, decodes);
    decision.leases[0].session_key = 10;
    decide_answer::Answer::Decision(decision)
}

/// Asks under `id`, answers the pair's pick `decision` there, and returns
/// when its asker took it.
async fn took(peer: &mut Peer, id: u8, decision: Decision) {
    let _ = taken(peer, id, decide_answer::Answer::Decision(decision)).await;
}

/// The report of a dispatch of the side `side` of `lease`, on the target
/// at `index` of that side's pick.
fn sent_of(lease: u64, side: Side, index: u32) -> gateway_frame::Frame {
    gateway_frame::Frame::Dispatched(Dispatched {
        lease_id: lease,
        target_index: index,
        side: side.into(),
        since_decision_micros: 0,
    })
}

/// The report of the end of the side `side` of `lease`.
fn ended_of(lease: u64, side: Side) -> gateway_frame::Frame {
    gateway_frame::Frame::Completed(Completed {
        lease_id: lease,
        side: side.into(),
        ..Completed::default()
    })
}

/// What a page says of a side of the pair `lease`, of the request `id`,
/// that waits on `worker`: the side, and the session key its lease states.
/// A prefill stands at rank 1 and a decode at rank 2.
fn waits(lease: u64, id: u8, (side, key): (Side, u64), worker: u64) -> LeaseAssertion {
    LeaseAssertion {
        lease: Some(Lease {
            id: lease,
            side: side.into(),
            session_key: key,
            ..Lease::default()
        }),
        request_id: vec![id],
        worker_id: worker,
        dp_rank: if side == Side::Decode { 2 } else { 1 },
        ..LeaseAssertion::default()
    }
}

/// [`waits`], of a side whose dispatch was reported on `worker`.
fn went(lease: u64, id: u8, side: (Side, u64), worker: u64) -> LeaseAssertion {
    LeaseAssertion {
        dispatched: true,
        ..waits(lease, id, side, worker)
    }
}

/// [`waits`], of a decode that stands chosen on `worker`.
fn chosen(lease: u64, id: u8, key: u64, worker: u64) -> LeaseAssertion {
    LeaseAssertion {
        chosen: true,
        ..waits(lease, id, (Side::Decode, key), worker)
    }
}

const PREFILL: (Side, u64) = (Side::Prefill, 9);
const DECODE: (Side, u64) = (Side::Decode, 10);

/// The entries of `count` pairs laid in the link's table as their askers'
/// answers lay them: each a prefill and a decode issued beside it.
fn held_pairs(link: &Link, count: u64) {
    let mut state = link.shared.state();
    for lease in 1..=count {
        let request = Id::of(&lease.to_be_bytes());
        let (lease, own, decode) =
            Held::of(&pair(lease, &[70], &[80], true), &request).expect("a pair's sides");
        state.enter(lease, own, decode);
    }
}

/// A pair's lease is listed a side at a time from the answer its asker
/// took: the prefill on the pick's targets, the decode on the decode
/// beside each. Each side waits on its first target, and is dispatched on
/// the one its own report names. The report of a side's end takes that
/// side out and leaves the other: a decode behind its prefill's end is
/// listed alone, and so is a prefill behind its decode's. A release that
/// names no side takes both.
#[tokio::test]
async fn a_pairs_sides_are_listed_each_to_the_report_of_its_own_end() {
    let mut peer = Peer::speaking(4, PAGED);
    let link = peer.link.clone();
    took(&mut peer, 1, pair(7, &[70, 71], &[80, 81], true)).await;
    let both = vec![waits(7, 1, PREFILL, 70), waits(7, 1, DECODE, 80)];
    assert_eq!(said(&link, PAGED), (2, both.clone()));
    // A decode's dispatch on a target its side does not hold marks nothing.
    // Neither does a word of the lease's encode side: the table holds none.
    link.queue_frame(sent_of(7, Side::Decode, 2));
    link.queue_frame(sent_of(7, Side::Encode, 0));
    link.queue_frame(ended_of(7, Side::Encode));
    assert_eq!(said(&link, PAGED), (2, both));
    link.queue_frame(sent_of(7, Side::Prefill, 1));
    let sent = [went(7, 1, PREFILL, 71), waits(7, 1, DECODE, 80)];
    assert_eq!(said(&link, PAGED).1, sent);
    link.queue_frame(sent_of(7, Side::Decode, 1));
    let sent = [went(7, 1, PREFILL, 71), went(7, 1, DECODE, 81)];
    assert_eq!(said(&link, PAGED).1, sent);
    link.queue_frame(ended_of(7, Side::Prefill));
    assert_eq!(said(&link, PAGED), (1, vec![went(7, 1, DECODE, 81)]));
    link.queue_frame(ended_of(7, Side::Decode));
    assert_eq!(said(&link, PAGED), (0, Vec::new()), "both ends left");

    took(&mut peer, 2, pair(8, &[70], &[80], true)).await;
    link.queue_frame(release(8, Side::Decode, released::Reason::ClientGone));
    assert_eq!(said(&link, PAGED), (1, vec![waits(8, 2, PREFILL, 70)]));
    took(&mut peer, 3, pair(9, &[70], &[80], true)).await;
    assert_eq!(said(&link, PAGED).0, 3);
    link.queue_frame(release(9, Side::Unspecified, released::Reason::ClientGone));
    assert_eq!(said(&link, PAGED), (1, vec![waits(8, 2, PREFILL, 70)]));
}

/// A pick that issues the prefill alone names its decodes: that side is
/// listed chosen on the first of them, under the prefill's lease and no
/// session key, and its own dispatch books it on the one it names. A
/// decode call's answer issues the side: it waits on the call's first
/// decode, under the call's lease. The call asked again takes that issue
/// back as its frame is queued, and the side stands chosen on the first
/// decision's decodes until the frame's pick issues it anew.
#[tokio::test]
async fn a_decode_no_call_issued_is_listed_chosen_and_a_calls_answer_takes_its_place() {
    let mut peer = Peer::speaking(8, PAGED);
    let link = peer.link.clone();
    took(&mut peer, 1, pair(7, &[70, 70], &[80, 81], false)).await;
    let named = vec![waits(7, 1, PREFILL, 70), chosen(7, 1, 0, 80)];
    assert_eq!(said(&link, PAGED), (2, named));
    link.queue_frame(sent_of(7, Side::Prefill, 0));
    let prefill = went(7, 1, PREFILL, 70);

    let _ = taken(&mut peer, 1, called(7, 70, &[82, 83])).await;
    let issued = [prefill.clone(), waits(7, 1, DECODE, 82)];
    assert_eq!(said(&link, PAGED).1, issued);
    let again = DecideRequest {
        decode_of: Some(7),
        again: true,
        ..request(1)
    };
    let mut ask = Box::pin(link.ask(again.clone(), WAIT));
    assert!(poll(ask.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(again));
    let back = [prefill.clone(), chosen(7, 1, 10, 80)];
    assert_eq!(said(&link, PAGED).1, back, "the call's issue is taken back");
    peer.answer(1, WELCOME_TERM, called(7, 70, &[84]));
    let _ = within(ask).await.expect("the asker takes its decision");
    let anew = [prefill.clone(), waits(7, 1, DECODE, 84)];
    assert_eq!(said(&link, PAGED).1, anew);
    link.queue_frame(sent_of(7, Side::Decode, 0));
    let sent = [prefill, went(7, 1, DECODE, 84)];
    assert_eq!(said(&link, PAGED).1, sent);

    // A chosen decode's own dispatch names a decode of the first decision.
    took(&mut peer, 2, pair(8, &[70, 70], &[80, 81], false)).await;
    link.queue_frame(sent_of(8, Side::Decode, 1));
    let listed = said(&link, PAGED).1;
    assert_eq!(
        listed[2..],
        [waits(8, 2, PREFILL, 70), went(8, 2, (Side::Decode, 0), 81)]
    );
    // A dispatched side takes no call's answer, and neither does a lease
    // the table holds no decode of.
    let _ = taken(&mut peer, 2, called(8, 70, &[85])).await;
    let _ = taken(&mut peer, 3, called(9, 70, &[85])).await;
    assert_eq!(said(&link, PAGED).1, listed);
}

/// With no session a report waits in the line. A side's end that waits
/// there leaves that side listed, so the next session's controller holds
/// it when the end comes behind its welcome: a prefill listed no more
/// would read there as one that ended, and its end would find no side.
/// The session's start hands the line over, and the decode is listed alone.
#[tokio::test]
async fn a_sides_end_that_waits_in_the_line_leaves_the_side_listed_for_the_next_hello() {
    let mut peer = paged_session(&Link::idle());
    let link = peer.link.clone();
    took(&mut peer, 1, pair(7, &[70], &[80], true)).await;
    peer.end_session().await;
    let line = [
        sent_of(7, Side::Prefill, 0),
        ended_of(7, Side::Prefill),
        sent_of(7, Side::Decode, 0),
    ];
    for report in &line {
        link.queue_frame(report.clone());
    }
    let both = vec![went(7, 1, PREFILL, 70), went(7, 1, DECODE, 80)];
    assert_eq!(said(&link, PAGED), (2, both));

    let mut next = paged_session(&link);
    assert_eq!(opened_with(&mut next).await, (2, 2));
    for report in line {
        let said = within(next.reports.next()).await.expect("a report");
        assert_eq!(said.frame, Some(report));
    }
    assert_eq!(said(&link, PAGED), (1, vec![went(7, 1, DECODE, 80)]));
}

/// A pair's host takes one wait, and its mark stands while either side of
/// the pair does: behind the end of one side a frame's reader still takes
/// it. The mark ends with the pair's last side, whichever ends last, with
/// a release that names no side, and with a prefill whose decode still
/// stood chosen. The end of one side that waits in the line ends the
/// pair's wait too.
#[tokio::test]
async fn a_pairs_wait_ends_with_its_last_side() {
    let mut peer = Peer::speaking(8, PAGED);
    let link = peer.link.clone();
    for (id, lease) in (1..).zip(7..=12) {
        took(&mut peer, id, pair(lease, &[70], &[80], true)).await;
    }
    let (prefill, decode) = (Side::Prefill, Side::Decode);
    let one = [ended_of(7, prefill)];
    assert!(taken_behind(&link, 7, &one), "its decode stands");
    let one = [ended_of(8, decode)];
    assert!(taken_behind(&link, 8, &one), "its prefill stands");
    let both = [ended_of(9, prefill), ended_of(9, decode)];
    assert!(!taken_behind(&link, 9, &both));
    let both = [ended_of(10, decode), ended_of(10, prefill)];
    assert!(!taken_behind(&link, 10, &both));
    let whole = release(11, Side::Unspecified, released::Reason::ClientGone);
    assert!(!taken_behind(&link, 11, &[whole]));

    took(&mut peer, 7, pair(13, &[70], &[80], false)).await;
    let one = [ended_of(13, prefill)];
    assert!(!taken_behind(&link, 13, &one), "its decode stood chosen");

    peer.end_session().await;
    let one = [ended_of(12, prefill)];
    assert!(!taken_behind(&link, 12, &one), "its end waits in the line");
}

/// A hello counts a pair's lease as its two sides, and the bound of a
/// hello's leases is tested on that count: at the bound every side is
/// listed, and one pair past it none.
#[test]
fn a_hello_counts_a_pairs_lease_a_side_at_a_time_against_its_bound() {
    let link = Link::idle();
    let pairs = u64::from(HELLO_LEASES) / 2;
    held_pairs(&link, pairs);
    let (count, listed) = said(&link, PAGED);
    assert_eq!(
        (count, u32::try_from(listed.len())),
        (HELLO_LEASES, Ok(HELLO_LEASES))
    );
    held_pairs(&link, pairs + 1);
    assert_eq!(said(&link, PAGED), (0, Vec::new()));
}

/// A decode no dispatch was reported of stays in the table while its
/// prefill is listed, whatever its age: its controller holds it while that
/// prefill runs. Behind its prefill's end it counts its own span from that
/// end, and leaves once no file remembers it. A pair neither side of which
/// was dispatched leaves whole.
#[test]
fn a_decode_never_dispatched_stays_while_its_prefill_is_listed() {
    let link = Link::idle();
    held_pairs(&link, 3);
    let now = Instant::now();
    let lapsed = REMEMBERED_FOR + Duration::from_secs(1);
    let lapsed = now.checked_sub(lapsed).expect("a clock past two minutes");
    let sides = |link: &Link| {
        let listed = said(link, PAGED).1;
        let sides = listed.iter().filter_map(|said| said.lease.as_ref());
        sides
            .map(|lease| (lease.id, lease.side()))
            .collect::<Vec<_>>()
    };
    {
        let mut state = link.shared.state();
        for lease in 1..=3 {
            state.decodes.get_mut(&lease).expect("the decode").side.made = lapsed;
        }
        // The first pair's prefill runs, the second's was never sent, and
        // the report of the third's end leaves the link here.
        for lease in [1, 3] {
            state.leases.get_mut(&lease).expect("the prefill").sent = Some(0);
        }
        state.leases.get_mut(&2).expect("the prefill").made = lapsed;
        state.left(Some((3, Side::Prefill)));
    }
    let stays = [(1, Side::Prefill), (1, Side::Decode)];
    assert_eq!(sides(&link), [&stays[..], &[(3, Side::Decode)]].concat());
    let mut state = link.shared.state();
    state.decodes.get_mut(&3).expect("the decode").side.made = lapsed;
    drop(state);
    assert_eq!(sides(&link), stays);
}

/// A decode that still stands chosen leaves the table with its prefill,
/// and no hello is made for it: its host says no word of its own for that
/// side, and its controller's file lets the pair go at that end. So a pair
/// dropped ahead of its decode call leaves nothing behind. Neither does
/// one whose call's issue an ask took back, and that ask's answer enters
/// nothing. A decode a lease was issued for stays to its own end, and so
/// does a chosen one its own dispatch booked: the first is dated anew for
/// the span it lapses by, and the sent one keeps its date.
#[tokio::test]
async fn a_decode_still_chosen_leaves_the_table_with_its_prefill() {
    let mut peer = Peer::speaking(8, PAGED);
    let link = peer.link.clone();
    // The sides the table holds. No hello is made here: nothing is pruned.
    let held = |link: &Link| {
        let state = link.shared.state();
        (state.leases.len(), state.decodes.len())
    };
    took(&mut peer, 1, pair(7, &[70], &[80], false)).await;
    assert_eq!(held(&link), (1, 1));
    link.queue_frame(release(7, Side::Prefill, released::Reason::ClientGone));
    assert_eq!(held(&link), (0, 0), "dropped ahead of its decode call");
    took(&mut peer, 2, pair(8, &[70], &[80], false)).await;
    link.queue_frame(sent_of(8, Side::Prefill, 0));
    link.queue_frame(ended_of(8, Side::Prefill));
    assert_eq!(held(&link), (0, 0), "its prefill ran to its end");

    took(&mut peer, 3, pair(9, &[70], &[80], false)).await;
    let _ = taken(&mut peer, 3, called(9, 70, &[82])).await;
    let again = DecideRequest {
        decode_of: Some(9),
        again: true,
        ..request(3)
    };
    let mut ask = Box::pin(link.ask(again.clone(), WAIT));
    assert!(poll(ask.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(again));
    link.queue_frame(ended_of(9, Side::Prefill));
    assert_eq!(held(&link), (0, 0), "its call's issue was taken back");
    peer.answer(3, WELCOME_TERM, called(9, 70, &[84]));
    let _ = within(ask).await.expect("the asker takes its decision");
    assert_eq!(held(&link), (0, 0), "an answer behind that end enters none");

    took(&mut peer, 4, pair(10, &[70], &[80], true)).await;
    took(&mut peer, 5, pair(11, &[70], &[80], false)).await;
    link.queue_frame(sent_of(11, Side::Decode, 0));
    let old = Instant::now().checked_sub(Duration::from_secs(1));
    let old = old.expect("a clock past a second");
    {
        let mut state = link.shared.state();
        for lease in [10, 11] {
            state.decodes.get_mut(&lease).expect("the decode").side.made = old;
        }
    }
    for lease in [10, 11] {
        link.queue_frame(ended_of(lease, Side::Prefill));
    }
    assert_eq!(held(&link), (0, 2), "an issued side and a sent one stay");
    // The side that waits counts its span from here: the sent one's date stands.
    let made = |lease: u64| link.shared.state().decodes[&lease].side.made;
    assert_ne!(made(10), old);
    assert_eq!(made(11), old);
    for lease in [10, 11] {
        link.queue_frame(ended_of(lease, Side::Decode));
    }
    assert_eq!(held(&link), (0, 0));
}

/// A keyed side's dispatch pins that side's own key where the side went:
/// the prefill's key on the prefill's worker, and the decode's on the
/// decode's. A decode no call issued states no key, and its dispatch pins
/// none.
#[tokio::test]
async fn a_keyed_sides_dispatch_pins_its_own_key_where_the_side_went() {
    let mut peer = Peer::speaking(4, PAGED);
    let link = peer.link.clone();
    took(&mut peer, 1, pair(7, &[70, 71], &[80, 81], true)).await;
    link.queue_frame(sent_of(7, Side::Prefill, 1));
    link.queue_frame(sent_of(7, Side::Decode, 1));
    let pins = vec![(9, 71, 1), (10, 81, 2)];
    assert_eq!(pinned(&link, PAGED), (2, pins.clone()));
    took(&mut peer, 2, pair(8, &[72], &[82], false)).await;
    link.queue_frame(sent_of(8, Side::Decode, 0));
    assert_eq!(pinned(&link, PAGED), (2, pins));
}
