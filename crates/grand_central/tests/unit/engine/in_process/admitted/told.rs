//! The cases of a single request's words under a document that keeps a
//! booking: which words end a booking, and what every other word tells.
//! Each word goes by the rule every document runs, and the engine itself
//! hears where a booking ends. That road may turn no answer: each case
//! pins what a reader of the load limits and of the profile's count of
//! sends is told.

use std::sync::Arc;

use serde_json::{json, Value};
use smg_worker::identity::basic::Worker;

use super::{
    admitting,
    ended::{asked, swept},
    load_limits_of, pool, request, stock,
};
use crate::{
    document::spec::{AdmissionMode, AppliedSpec, PolicySpec},
    engine::{
        in_process::{lists::PublishedList, InProcess, WorkerLists},
        view::{Candidate, RequestFacts, WorkerId},
        PlaceRequest, Unplaced,
    },
    stages::registry::StageRegistry,
    tracking::{
        lease::{Outcome, ReleaseReason, Side, TransportClass},
        Placement,
    },
};

/// One load limit of the `single` role that counts this host's sends
/// alone, eight a worker: a worker with no report is counted too.
fn sends() -> Value {
    json!({ "single": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }] })
}

/// The stock `least_load` whose first binding names the admission
/// `batch`: on under `mode`, holding every band under zero at the `share`
/// of the load limit of [`sends`]. Its profile keeps a count of sends: a
/// dispatch that is told stands in it.
fn admitted_at(share: f64, mode: AdmissionMode) -> PolicySpec {
    let mut document = admitting(stock("least_load"), 1, sends());
    for admission in document.admissions.values_mut() {
        admission.share = share;
        admission.scheduler.as_mut().expect("a scheduler").mode = mode;
    }
    document
}

/// An engine with its list of two workers, asked once, and the list as its
/// host publishes it.
type Hosted = (&'static InProcess, Arc<[Arc<dyn Worker>]>, PublishedList);

/// The engine of `document`, whose admission is on under `mode`, as its
/// host holds it: the load limit reads 0 of 16.
fn hosting(document: &PolicySpec, mode: AdmissionMode) -> Hosted {
    let catalog = StageRegistry::builtin().stating_priorities();
    let catalog = match mode {
        AdmissionMode::Enforce => catalog.holding_requests(),
        AdmissionMode::CountOnly => catalog,
    };
    let applied = AppliedSpec::validate_in(document, &catalog, &[]);
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(
        applied.expect("the document validates"),
    )));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    asked(engine, &members);
    assert_eq!(load_limits_of(engine), [(0.0, 16.0, 2)]);
    (engine, list, members)
}

/// [`hosting`] for [`admitted_at`].
fn keeping(share: f64, mode: AdmissionMode) -> Hosted {
    hosting(&admitted_at(share, mode), mode)
}

/// What a reader is told of `engine` behind the upkeep's pass: the load
/// limit's use, and the sends the profile's count holds on `list`.
fn told(engine: &InProcess, list: &[Arc<dyn Worker>]) -> (f64, u32) {
    swept(engine);
    let used = load_limits_of(engine)[0].0;
    let document = engine.document.load_full();
    let count = &document.spec.engine().sent_credits[0];
    let held = |worker: &Arc<dyn Worker>| {
        let row = Candidate {
            id: WorkerId::from_address(worker.url()),
            ..Candidate::default()
        };
        count.read(&RequestFacts::default(), &row).requests
    };
    (used, list.iter().map(held).sum())
}

/// One request of the band `priority` over `members`, placed and not sent.
fn placed<'a>(
    engine: &'static InProcess,
    members: &'a PublishedList,
    priority: i32,
) -> Placement<'a> {
    let asks = request(priority, 0, WorkerLists::Single(members.lent()));
    engine.place(&asks).expect("room for the request")
}

/// The end of a held request beside its booking. Its part stands booked
/// from its decision, its dispatch ends that part and counts its send, and
/// its end takes that send and nothing else: the send of the request beside
/// it reads on. The end is no word of a booking, and it is told what a
/// request's end is told under any document.
#[test]
fn a_held_requests_end_beside_a_booking_takes_its_send_alone() {
    let (engine, list, members) = keeping(0.5, AdmissionMode::Enforce);
    let mut beside = placed(engine, &members, -100);
    beside.sent(Side::Single);
    assert_eq!(told(engine, &list), (1.0, 1), "the request beside it");

    let mut held = placed(engine, &members, -100);
    assert_eq!(told(engine, &list), (2.0, 1), "its part is booked");
    held.sent(Side::Single);
    assert_eq!(
        told(engine, &list),
        (2.0, 2),
        "its dispatch ends the part and counts the send"
    );
    held.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    assert_eq!(told(engine, &list).0, 1.0, "its end takes its send");
    drop(held);
    assert_eq!(told(engine, &list).0, 1.0, "and nothing else");
    drop(beside);
    assert_eq!(told(engine, &list).0, 0.0);
}

/// A word of a pick that bears a booked part ends that part. A held request
/// given up unsent leaves its worker at its release. And each dispatch
/// ends its request's part: half of a worker's eight is four requests. So
/// eight held requests pass one behind the other, by turns on the two
/// workers, each sent, and the ninth is held. A part that stood on behind
/// its dispatch would hold the fifth.
#[test]
fn a_dispatch_and_a_release_of_a_booked_request_end_its_part() {
    let (engine, list, members) = keeping(0.5, AdmissionMode::Enforce);
    let unsent = placed(engine, &members, -100);
    assert_eq!(told(engine, &list), (1.0, 0), "a part and no send");
    drop(unsent);
    assert_eq!(told(engine, &list), (0.0, 0), "its release ends the part");

    // Each request names its worker, by turns: between two workers that
    // stand alike the profile's own choice follows the request's seed.
    let mut flying = Vec::new();
    let ticket = loop {
        let worker = &list[flying.len() % 2];
        let admits = |candidate: &dyn Worker| candidate.url() == worker.url();
        let asks = PlaceRequest {
            admits: Some(&admits),
            ..request(-100, 0, WorkerLists::Single(members.lent()))
        };
        match engine.place(&asks) {
            Ok(placement) => {
                let mut placement = placement.kept();
                placement.sent(Side::Single);
                flying.push(placement);
            }
            Err(Unplaced::Held(ticket)) => break ticket,
            Err(other) => panic!("the ninth is held: {other:?}"),
        }
    };
    assert_eq!(flying.len(), 8, "half of each worker's eight");
    assert_eq!(told(engine, &list), (8.0, 8), "eight sends and no part");
    engine.give_up(ticket, ReleaseReason::ClientGone);
    drop(flying);
    assert_eq!(told(engine, &list).0, 0.0);
}

/// A request that booked no part reads the same beside a booking as beside
/// none. Its band is outside the admission's, so it books nothing under
/// either document: one whose admission keeps no booking, at the whole
/// share, and one whose admission keeps one, at half. Each word of it is
/// told alike: its dispatch counts its send, its end takes the send, and a
/// release behind no dispatch tells nothing.
#[test]
fn a_request_that_booked_no_part_is_told_alike_beside_a_booking_and_beside_none() {
    let read = |share: f64| {
        let (engine, list, members) = keeping(share, AdmissionMode::CountOnly);
        let mut steps = Vec::new();
        let mut first = placed(engine, &members, 0);
        steps.push(("placed", told(engine, &list)));
        first.sent(Side::Single);
        steps.push(("sent", told(engine, &list)));
        let mut second = placed(engine, &members, 0);
        second.sent(Side::Single);
        steps.push(("a second sent", told(engine, &list)));
        first.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
        steps.push(("ended", told(engine, &list)));
        drop(placed(engine, &members, 0));
        steps.push(("a third released unsent", told(engine, &list)));
        drop(second);
        steps.push(("the second dropped", told(engine, &list)));
        drop(first);
        steps
    };
    let (beside_none, beside_a_booking) = (read(1.0), read(0.5));
    assert_eq!(beside_a_booking, beside_none);
    let used: Vec<f64> = beside_a_booking.iter().map(|(_, told)| told.0).collect();
    assert_eq!(used, [0.0, 1.0, 2.0, 1.0, 1.0, 0.0], "the load limit's use");
}

/// A send that its sessions rule keeps from the profile reads the same
/// beside a booking as beside none, where its request booked no part. The
/// key's first request is its profile's, and each later one follows the
/// pin: the rule places it alone, no count of sends takes its send, and
/// the admissions' own count does. Its band is outside the admission's,
/// so it books nothing under either document. Each word of it is told
/// alike: its dispatch enters the own count, its end takes the send, and
/// a release behind no dispatch tells nothing.
#[test]
fn a_send_kept_from_the_profile_that_booked_no_part_is_told_alike_beside_a_booking_and_beside_none()
{
    let read = |share: f64| {
        let mut document = admitted_at(share, AdmissionMode::CountOnly);
        document.view.headers = vec!["x-talk".to_owned()];
        let rule = serde_json::from_str(r#"{"sticky_header":"x-talk","rule_placed":"untold"}"#);
        document.set_rule(0, Some(rule.expect("a sessions rule")));
        let (engine, list, members) = hosting(&document, AdmissionMode::CountOnly);
        let talks = [("x-talk", "talk-1")];
        let follows = || {
            let asks = PlaceRequest {
                headers: &talks,
                ..request(0, 0, WorkerLists::Single(members.lent()))
            };
            engine.place(&asks).expect("room for the request")
        };
        let own_count_holds = || {
            let document = engine.document.load_full();
            let admitted = document.spec.engine().admitted();
            admitted.expect("an admission is on").untold_holds()
        };
        let mut steps = Vec::new();
        // The key's first request is its profile's: a count of sends
        // takes it.
        let mut first = follows();
        first.sent(Side::Single);
        assert!(!own_count_holds(), "a send its stages hear of");
        steps.push(("the key's first sent", told(engine, &list)));
        // Its next follows the pin: the rule places it alone.
        let mut kept = follows();
        assert!(Arc::ptr_eq(&kept.worker, &first.worker), "the pin");
        steps.push(("a kept one placed", told(engine, &list)));
        kept.sent(Side::Single);
        assert!(own_count_holds(), "the admissions' own count took it");
        steps.push(("sent", told(engine, &list)));
        kept.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
        steps.push(("ended", told(engine, &list)));
        drop(follows());
        steps.push(("a kept one released unsent", told(engine, &list)));
        drop(first);
        steps.push(("the first dropped", told(engine, &list)));
        drop(kept);
        steps
    };
    let (beside_none, beside_a_booking) = (read(1.0), read(0.5));
    assert_eq!(beside_a_booking, beside_none);
    let used: Vec<f64> = beside_a_booking.iter().map(|(_, told)| told.0).collect();
    assert_eq!(used, [1.0, 1.0, 2.0, 1.0, 1.0, 0.0], "the load limit's use");
}
