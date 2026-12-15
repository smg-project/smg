//! A `Preempt` frame can travel on any session version. For a controller placement, it needs a
//! live wait on the named lease to stop the first byte.
//! After eviction the host reports the ordinary lease end. Giving up before send releases the
//! lease as abandoned. After send, a cancelled completion with no time to first token tells the
//! controller that the request it named was evicted.
//! Both sides of a pair share one wait under the lease ID, including for encode requests.

use serde_json::json;

use super::*;
use crate::{
    document::spec::Admission,
    engine::decision::{ShedReason, ADMISSION_PREEMPTED},
    service::proto::controller_frame,
};

fn with_the_right() -> InProcess {
    let document = PolicySpec::preset("round_robin").expect("a built-in preset");
    let load_limits =
        json!({ "single": [{ "limit": 64, "metrics": [{ "name": "sent.requests" }] }] });
    granting(document, &load_limits)
}

fn later_with_the_right() -> InProcess {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = presets.expect("presets");
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let load_limits = json!({
        "prefill": [{ "limit": 64, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 64, "metrics": [{ "name": "sent.requests" }] }],
    });
    granting(document, &load_limits)
}

/// Priorities 1 through 100 may evict requests at priority 0 or below before the first byte. The
/// host supports holding requests as a gateway does.
fn granting(mut document: PolicySpec, load_limits: &serde_json::Value) -> InProcess {
    let written = json!({
        "load_limits": load_limits,
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "size": 8,
            "queues": [
                {
                    "priority": 100,
                    "size": 8,
                    "timeout_ms": 1000,
                    "can_preempt": true,
                },
                { "priority": 0, "size": 8, "timeout_ms": 1000, "preemptible": "before_first_byte" },
            ],
        },
    });
    let admission: Admission = serde_json::from_value(written).expect("an admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    document.generation = 1;
    let catalog = StageRegistry::builtin().holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    InProcess::new(applied.expect("the document validates"))
}

/// Use a higher term so the raised term floor tells us the link reader took the frame.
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

/// The reader gets the mark under the link lock and swaps it after unlocking. If the lease ends
/// between them, the mark expires and the buffered first byte may still go out.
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
    assert!(!read.put_out(), "the lease's end ended the mark");
    let mut out = pin!(wait.preempted());
    assert!(poll(out.as_mut()).is_pending(), "nobody is put out");
    assert!(wait.first_byte(), "the buffered answer may go");
}

/// Without eviction rights in the host spec, the link keeps no wait alongside the lease.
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

async fn decode_given_up(peer: &mut Peer) -> (u64, i32, i32, u32) {
    let Frame::Completed(end) = report(peer).await else {
        panic!("a sent decode that its host gives up ends");
    };
    (end.lease_id, end.side, end.class, end.ttft_micros)
}

fn cancelled_decode() -> (u64, i32, i32, u32) {
    let (side, class) = (proto::Side::Decode, Class::Cancelled);
    (LEASE, side.into(), class.into(), 0)
}

/// The decode retains the shared mark after the prefill leaves the link.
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

/// The replacement decode must inherit the original wait's mark.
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

/// Encoders have no side on the pair's lease. Before either pair send, eviction still releases the
/// whole lease as abandoned when the host gives up.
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
    // Placement reports encoder dispatch. The controller keeps the lease then and lists the
    // request at prefill dispatch.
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
