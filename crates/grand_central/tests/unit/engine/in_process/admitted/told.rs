//! The engine may give no answer when a booking ends. Check both the load limit and the
//! profile's send count after upkeep. Dispatch replaces a booking with a send, while release
//! before dispatch cancels the booking.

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

/// This limit counts only local sends and includes workers without reports.
fn sends() -> Value {
    json!({ "single": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }] })
}

/// The `least_load` profile counts dispatches it hears about.
fn admitted_at(share: f64, mode: AdmissionMode) -> PolicySpec {
    let mut document = admitting(stock("least_load"), 1, sends());
    for admission in document.admissions.values_mut() {
        admission.share = share;
        admission.scheduler.as_mut().expect("a scheduler").mode = mode;
    }
    document
}

type Hosted = (&'static InProcess, Arc<[Arc<dyn Worker>]>, PublishedList);

fn hosting(document: &PolicySpec, mode: AdmissionMode) -> Hosted {
    let catalog = StageRegistry::builtin();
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

fn keeping(share: f64, mode: AdmissionMode) -> Hosted {
    hosting(&admitted_at(share, mode), mode)
}

/// Returns load limit use and the profile's send count across the list after upkeep.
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

fn placed<'a>(
    engine: &'static InProcess,
    members: &'a PublishedList,
    priority: i32,
) -> Placement<'a> {
    let asks = request(priority, 0, WorkerLists::Single(members.lent()));
    engine.place(&asks).expect("room for the request")
}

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

#[test]
fn a_dispatch_and_a_release_of_a_booked_request_end_its_part() {
    let (engine, list, members) = keeping(0.5, AdmissionMode::Enforce);
    let unsent = placed(engine, &members, -100);
    assert_eq!(told(engine, &list), (1.0, 0), "a part and no send");
    drop(unsent);
    assert_eq!(told(engine, &list), (0.0, 0), "its release ends the part");

    // Alternate explicitly because the profile breaks ties by request seed.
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

/// Priority zero books nothing at either share. Only the half-share spec keeps bookings here.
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

/// The profile counts the first send for the key. Admission alone counts sends following the pin.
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
        let mut first = follows();
        first.sent(Side::Single);
        assert!(!own_count_holds(), "a send its stages hear of");
        steps.push(("the key's first sent", told(engine, &list)));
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
