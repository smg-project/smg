//! The cases of a request that its controller names to be put out, by
//! the wire's `Preempt`. They cover the wait a host takes for a request
//! placed by its controller's answer, the frame that ends that wait, the
//! first byte that keeps a request, the frame read beside a request's
//! end, and how the request put out ends at its controller. They cover a
//! host whose document states no such right too. The frame goes on a
//! session of any version, so each case's peer is the plain one.
//!
//! A pair and an encode request take one wait under their lease's one id.
//! The cases cover the frame that names a pair whose prefill left the
//! link, and one whose decode a decode call's answer placed.

use serde_json::json;

use super::*;
use crate::{
    document::spec::{Admission, BindingAdmission},
    engine::decision::{ShedReason, ADMISSION_PREEMPTED},
    service::proto::controller_frame,
};

/// An engine whose document gives the bands over 0 the right to put a
/// placed request of a lower band out. Its host said that it holds
/// requests, as a gateway does.
fn with_the_right() -> InProcess {
    let document = PolicySpec::preset("round_robin").expect("a built-in preset");
    let load_limits = json!([{ "used": { "sent.requests": 1 }, "capacity_per_worker": 64 }]);
    granting(document, &load_limits)
}

/// [`with_the_right`] under a document that picks a pair's decode behind
/// its prefill: its host states the later decode of a pair that asks its
/// decode again.
fn later_with_the_right() -> InProcess {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = presets.expect("presets");
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let load_limits = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity_per_worker": 64 },
        { "pool": "decode", "used": { "sent.requests": 1 }, "capacity_per_worker": 64 },
    ]);
    granting(document, &load_limits)
}

/// The engine of `document` as generation 1, whose first binding names an
/// admission of `load_limits` that states the right ([`with_the_right`]):
/// its first queue gives the bands from 1 to 100 the right, and its
/// second holds the bands from -50 to 0. Eight requests wait at the most,
/// a second each.
fn granting(mut document: PolicySpec, load_limits: &serde_json::Value) -> InProcess {
    let written = json!({
        "load_limits": load_limits,
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "size": 8,
            "queues": [
                {
                    "priority": { "min": 1, "max": 100 },
                    "size": 8,
                    "timeout_ms": 1000,
                    "can_preempt": true,
                },
                { "priority": { "min": -50, "max": 0 }, "size": 8, "timeout_ms": 1000 },
            ],
        },
    });
    let admission: Admission = serde_json::from_value(written).expect("an admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some(BindingAdmission::Named("batch".to_owned()));
    document.generation = 1;
    let catalog = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    InProcess::new(applied.expect("the document validates"))
}

/// Names the lease `lease` on the host's session, as its controller does
/// where it puts that request out, and returns once the link's reader
/// took the frame. The frame states a term above the link's floor, which
/// the reader raises.
async fn named(host: &Host, peer: &Peer, lease: u64) {
    let term = host.link.term_floor() + 1;
    let frame = proto::Preempt {
        lease_id: lease,
        reason: String::new(),
    };
    peer.controller(term, Some(controller_frame::Frame::Preempt(frame)));
    let read = async {
        while host.link.term_floor() < term {
            tokio::task::yield_now().await;
        }
    };
    timeout(PATIENCE, read).await.expect("the reader took it");
}

/// The refusal a wait ended with, as its host answers it: the reason, the
/// name it was refused under and the retry hint.
fn refused_as(refusal: &Unplaced) -> (ShedReason, &'static str, u16) {
    let Unplaced::Shed {
        reason,
        emptied_by,
        retry_after_secs,
        ..
    } = refusal
    else {
        panic!("a request put out is refused as a shed: {refusal:?}");
    };
    (*reason, *emptied_by, *retry_after_secs)
}

/// A host that takes the wait for a request placed by its controller's
/// answer is told where its controller names the request's lease. The
/// frame of another lease tells it nothing. The wait ends with the
/// refusal of a request put out, and the first byte may go no more. The
/// request its host then gives up ahead of its send is released as
/// abandoned: no reason of its own is told.
#[tokio::test(start_paused = true)]
async fn a_request_its_controller_names_is_put_out_ahead_of_its_first_byte() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::of(with_the_right(), 2, &peer);
    let request = host.request();
    let told = pick_of(&[host.rows[1]]);
    let (_, asked) = host.asked(&mut peer, &request, told).await;
    let (placed, wait) = host.engine.preemptible(|| asked.place(&request));
    let placement = placed.expect("the pick is placed");
    assert_eq!(placement.profile, "controller");
    let wait = wait.expect("the wait of a request its controller placed");
    {
        let mut out = pin!(wait.preempted());
        assert!(poll(out.as_mut()).is_pending(), "nobody named the lease");
        named(&host, &peer, LEASE + 1).await;
        assert!(poll(out.as_mut()).is_pending(), "another lease's frame");
        named(&host, &peer, LEASE).await;
        let refusal = timeout(PATIENCE, out).await.expect("the wait ends");
        let preempted = (ShedReason::Saturated, ADMISSION_PREEMPTED, 1);
        assert_eq!(refused_as(&refusal), preempted);
    }
    assert!(!wait.first_byte(), "it was put out first");
    assert!(silent(&mut peer), "the frame is answered by no frame");

    drop(placement);
    assert_eq!(report(&mut peer).await, released(Reason::Abandoned));
    drop(wait);
    assert!(silent(&mut peer), "the wait says nothing to the controller");
}

/// A request put out behind its send ends as its host ends any request it
/// gives up there: a completion of the class cancelled, which states no
/// time to a first token. Its controller reads the request as put out by
/// that end of the lease it named.
#[tokio::test(start_paused = true)]
async fn a_request_put_out_behind_its_send_ends_as_cancelled() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::of(with_the_right(), 2, &peer);
    let request = host.request();
    let told = pick_of(&[host.rows[1]]);
    let (_, asked) = host.asked(&mut peer, &request, told).await;
    let (placed, wait) = host.engine.preemptible(|| asked.place(&request));
    let mut placement = placed.expect("the pick is placed");
    let wait = wait.expect("the wait of a request its controller placed");
    placement.sent(Side::Single);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("the dispatch is told");
    };
    assert_eq!(sent.lease_id, LEASE);

    named(&host, &peer, LEASE).await;
    let refusal = timeout(PATIENCE, wait.preempted()).await;
    let refusal = refusal.expect("the wait ends");
    assert_eq!(refused_as(&refusal).1, ADMISSION_PREEMPTED);
    assert!(!wait.first_byte(), "it was put out first");
    drop(placement);
    let Frame::Completed(end) = report(&mut peer).await else {
        panic!("a sent request that its host gives up ends");
    };
    assert_eq!(
        (end.lease_id, end.class, end.ttft_micros),
        (LEASE, Class::Cancelled.into(), 0)
    );
    drop(wait);
    assert!(silent(&mut peer));
}

/// A request whose first byte went is put out no more: the frame that
/// names its lease behind that byte tells its host nothing, and the
/// request goes on. Its host reads the same answer of the first byte
/// where it asks again.
#[tokio::test(start_paused = true)]
async fn a_request_whose_first_byte_went_is_not_put_out() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::of(with_the_right(), 2, &peer);
    let request = host.request();
    let told = pick_of(&[host.rows[1]]);
    let (_, asked) = host.asked(&mut peer, &request, told).await;
    let (placed, wait) = host.engine.preemptible(|| asked.place(&request));
    let mut placement = placed.expect("the pick is placed");
    let wait = wait.expect("the wait of a request its controller placed");
    placement.sent(Side::Single);
    assert!(wait.first_byte(), "the first byte may go");

    named(&host, &peer, LEASE).await;
    let mut out = pin!(wait.preempted());
    assert!(poll(out.as_mut()).is_pending(), "the request goes on");
    assert!(wait.first_byte(), "the same answer");
    placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("the dispatch is told");
    };
    let Frame::Completed(end) = report(&mut peer).await else {
        panic!("the end is told");
    };
    assert_eq!((end.lease_id, end.class), (LEASE, Class::Ok.into()));
}

/// A request whose wait its host let go is named in vain: the frame finds
/// no wait, and nothing is told.
#[tokio::test(start_paused = true)]
async fn a_frame_behind_the_waits_end_tells_nothing() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::of(with_the_right(), 2, &peer);
    let request = host.request();
    let told = pick_of(&[host.rows[1]]);
    let (_, asked) = host.asked(&mut peer, &request, told).await;
    let (placed, wait) = host.engine.preemptible(|| asked.place(&request));
    let mut placement = placed.expect("the pick is placed");
    drop(wait.expect("the wait of a request its controller placed"));
    placement.sent(Side::Single);
    named(&host, &peer, LEASE).await;
    placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("the dispatch is told");
    };
    let Frame::Completed(end) = report(&mut peer).await else {
        panic!("the end is told");
    };
    assert_eq!(end.class, i32::from(Class::Ok), "the request went on");
}

/// The frame's reader takes a wait's mark outside the link's lock, so the
/// end of the request can leave the link between its read of the mark and
/// its swap. The link ends the mark with the lease: the swap takes
/// nothing, nobody is put out, and a host that sends a buffered answer
/// behind the end of its placement reads that the first byte may go.
#[tokio::test(start_paused = true)]
async fn a_frame_read_beside_the_requests_end_puts_nobody_out() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::of(with_the_right(), 2, &peer);
    let request = host.request();
    let told = pick_of(&[host.rows[1]]);
    let (_, asked) = host.asked(&mut peer, &request, told).await;
    let (placed, wait) = host.engine.preemptible(|| asked.place(&request));
    let mut placement = placed.expect("the pick is placed");
    let wait = wait.expect("the wait of a request its controller placed");
    // The reader's first step: the mark, read off the link under its lock.
    let read = host.link.waits_put_out(LEASE);
    let read = read.expect("the lease's side bears the mark");
    placement.sent(Side::Single);
    placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("the dispatch is told");
    };
    let Frame::Completed(end) = report(&mut peer).await else {
        panic!("the end is told");
    };
    assert_eq!(end.class, i32::from(Class::Ok));
    // Its second step, behind the end's report.
    assert!(!read.put_out(), "the lease's end ended the mark");
    let mut out = pin!(wait.preempted());
    assert!(poll(out.as_mut()).is_pending(), "nobody is put out");
    assert!(wait.first_byte(), "the buffered answer may go");
}

/// Under a document that states no such right a host takes no wait for a
/// request placed by its controller's answer: the entry is the plain call,
/// and nothing is kept beside the request's lease. A frame that names the
/// lease all the same tells nothing, and the request goes on.
#[tokio::test(start_paused = true)]
async fn a_host_takes_no_wait_under_a_document_that_states_no_right() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let plain = Host::new(2, &peer);
    let request = plain.request();
    let told = pick_of(&[plain.rows[1]]);
    let (_, asked) = plain.asked(&mut peer, &request, told).await;
    let (placed, wait) = plain.engine.preemptible(|| asked.place(&request));
    let mut placement = placed.expect("the pick is placed");
    assert!(wait.is_none(), "no right is stated");

    placement.sent(Side::Single);
    named(&plain, &peer, LEASE).await;
    placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("the dispatch is told");
    };
    let Frame::Completed(end) = report(&mut peer).await else {
        panic!("the end is told");
    };
    assert_eq!(end.class, i32::from(Class::Ok), "the request went on");
}

/// The end of a pair's decode that its host gave up behind its send, as
/// the next report of `peer` says it: the lease, the side, the class and
/// the time to a first token.
async fn decode_given_up(peer: &mut Peer) -> (u64, i32, i32, u32) {
    let Frame::Completed(end) = report(peer).await else {
        panic!("a sent decode that its host gives up ends");
    };
    (end.lease_id, end.side, end.class, end.ttft_micros)
}

/// What [`decode_given_up`] reads of a decode put out behind its send: a
/// completion of the class cancelled, which states no time to a first
/// token.
fn cancelled_decode() -> (u64, i32, i32, u32) {
    let (side, class) = (proto::Side::Decode, Class::Cancelled);
    (LEASE, side.into(), class.into(), 0)
}

/// A pair's host takes one wait for the pair, and the link keeps its mark
/// beside both sides of the pair's lease. The prefill's end leaves the
/// link, and the decode stands there alone: the frame that names the
/// pair's lease still ends the wait. The decode its host then gives up
/// behind its send ends as cancelled, with no time to a first token.
#[tokio::test(start_paused = true)]
async fn a_pair_is_put_out_behind_its_prefills_end() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let pair = PairHost::of(with_the_right(), 2, 0, &peer);
    let host = &pair.host;
    let request = PairHost::request(ID, pair.lists(&Open));
    let told = pairs_of(&[pair.rows(1)]);
    let (_, asked) = host.asked(&mut peer, &request, told).await;
    let (placed, wait) = host.engine.preemptible(|| asked.place(&request));
    let mut placement = placed.expect("the pair is placed");
    let wait = wait.expect("the one wait of a pair its controller placed");
    placement.sent(Side::Prefill);
    placement.sent(Side::Decode);
    placement.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
    for _ in 0..2 {
        let Frame::Dispatched(_) = report(&mut peer).await else {
            panic!("each side's dispatch is told");
        };
    }
    let Frame::Completed(end) = report(&mut peer).await else {
        panic!("the prefill's end is told");
    };
    assert_eq!(end.side, i32::from(proto::Side::Prefill));

    named(host, &peer, LEASE).await;
    let refusal = timeout(PATIENCE, wait.preempted()).await;
    let refusal = refusal.expect("the wait ends behind the prefill's end");
    assert_eq!(refused_as(&refusal).1, ADMISSION_PREEMPTED);
    assert!(!wait.first_byte(), "the pair was put out first");
    drop(placement);
    assert_eq!(decode_given_up(&mut peer).await, cancelled_decode());
    drop(wait);
    assert!(silent(&mut peer));
}

/// A pair whose decode is sent later keeps its one wait where a decode
/// call's answer takes the chosen side's place at the link: the side that
/// answer books bears the mark. The frame that names the pair's lease
/// behind the prefill's end ends the wait.
#[tokio::test(start_paused = true)]
async fn a_pair_whose_decode_a_call_placed_keeps_its_wait() {
    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later_with_the_right(), 3, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let told = pairs_under(&[pair.rows(0)], &[proto::Side::Prefill]);
    let (_, asked) = host.asked_beside(&mut peer, &request, told, None).await;
    let (placed, wait) = host.engine.preemptible(|| asked.place(&request));
    let mut placement = placed.expect("the pair is placed");
    let wait = wait.expect("the one wait of a pair its controller placed");
    assert!(placement.decode_chosen());
    placement.sent(Side::Prefill);
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("the prefill's dispatch");
    };

    let ask = placement.decode_asked(&host.objects, &request, WAIT);
    let called = [(pair.rows(0).0, pair.rows(1).1)];
    let told = pairs_under(&called, &[proto::Side::Decode]);
    let (_, asked) = host.answered(&mut peer, ask, told, None).await;
    placement.decode_placed(asked, &request).expect("a decode");
    placement.sent(Side::Decode);
    placement.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("the decode's dispatch");
    };
    let Frame::Completed(_) = report(&mut peer).await else {
        panic!("the prefill's end");
    };

    named(host, &peer, LEASE).await;
    let refusal = timeout(PATIENCE, wait.preempted()).await;
    let refusal = refusal.expect("the wait ends for the side the call placed");
    assert_eq!(refused_as(&refusal).1, ADMISSION_PREEMPTED);
    drop(placement);
    assert_eq!(decode_given_up(&mut peer).await, cancelled_decode());
    drop(wait);
    assert!(silent(&mut peer));
}

/// An encode request that its controller's answer placed takes one wait
/// as its pair does: its lease states the pair's two sides under one id,
/// and no side of an encoder. The placing says that the request's items
/// went out. The frame that names the lease ends the wait, and the request
/// that its host then gives up ahead of its pair's sends is released
/// whole, as abandoned.
#[tokio::test(start_paused = true)]
async fn an_encode_request_takes_its_pairs_one_wait() {
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let pair = PairHost::of(with_the_right(), 2, 2, &peer);
    let host = &pair.host;
    let lists = pair.lists(&Open);
    let three = EncodeLists::of(lists, pair.encoders.lent(), &[HANDS; 2], &[1, 1]);
    let keys = [Identity::NONE; 2];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let request = PlaceRequest {
        request_id: Some(ID),
        encode: Some(items),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    let encoders = [pair.encoder(1).0, pair.encoder(0).0];
    let (told, beside) = (pairs_of(&[pair.rows(1)]), placed_on(&encoders, false));
    let (_, asked) = host
        .asked_beside(&mut peer, &request, told, Some(beside))
        .await;
    let (placed, wait) = host.engine.preemptible(|| asked.place(&request));
    let placement = placed.expect("the request is placed");
    assert_eq!(placement.encoders.workers().len(), 2);
    let wait = wait.expect("the one wait of an encode request");
    // The placing says that the items went out to their encoders. Its
    // controller's file keeps the lease from that word, and tells it to
    // nobody: the request is listed at its prefill's send.
    let Frame::Dispatched(out) = report(&mut peer).await else {
        panic!("the placing says the items' way out");
    };
    assert_eq!(out.side, i32::from(proto::Side::Encode));

    named(host, &peer, LEASE).await;
    let refusal = timeout(PATIENCE, wait.preempted()).await;
    let refusal = refusal.expect("the wait ends");
    assert_eq!(refused_as(&refusal).1, ADMISSION_PREEMPTED);
    drop(placement);
    assert_eq!(report(&mut peer).await, released_whole(Reason::Abandoned));
    drop(wait);
    assert!(silent(&mut peer));
}
