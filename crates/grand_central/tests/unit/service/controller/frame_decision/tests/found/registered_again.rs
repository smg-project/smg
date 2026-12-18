//! Changing just the card's context window preserves the worker ID and all state keyed by it.
//! The first frame after the write must see the new window without a new store snapshot.
//! The gateway reads the card per request and also preserves load and breaker state at the address.

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use smg_worker::{
    health::circuit_breaker::{CircuitBreakerConfig, CircuitState},
    identity::basic::Worker,
    worker::WorkerType,
};

use super::{
    super::{file, first, frame_for, served, shed_of, GATEWAY, MODEL, OTHER},
    address, bed_under, built, found, WINDOW,
};
use crate::{
    engine::{decision::Decision, view::WorkerId},
    service::proto,
    store::{GatewayId, MemoryStore, Registrant},
    worker_host::{
        tests::HolderDoor, Members, MembershipWriteOutcome, MembershipWriter, Objects, Precondition,
    },
};

struct Bed {
    store: Arc<MemoryStore>,
    objects: Arc<Objects<Members>>,
    door: HolderDoor,
}

impl Bed {
    fn under(policy: &str) -> Self {
        let (store, objects) = bed_under(policy);
        MemoryStore::set_term(&store, 1);
        let door = HolderDoor::new(Arc::clone(&store), Arc::clone(&objects));
        Self {
            store,
            objects,
            door,
        }
    }

    fn found(&self, name: &str, window: u32) -> WorkerId {
        let regular = (name, WorkerType::Regular);
        found(&self.store, &self.objects, regular, MODEL, window).0
    }

    fn registered_again(&self, name: &str, id: WorkerId, window: u32) {
        let stood = self.store.snapshot();
        let again = built((name, WorkerType::Regular), MODEL, window);
        let maker = Registrant::Control;
        let wrote = self
            .door
            .found_built(&maker, Precondition::Any, &again, None);
        assert_eq!(wrote, Ok(MembershipWriteOutcome::InPlace(id)));
        assert!(Arc::ptr_eq(&self.store.snapshot(), &stood));
    }

    fn object(&self, name: &str) -> Arc<dyn Worker> {
        let held = self.objects.registry().get_by_url(&address(name));
        held.expect("the row's object")
    }

    fn asked(&self, frame: proto::DecideRequest, gateway: GatewayId, now: Instant) -> Decision {
        served(&self.store, &self.objects, frame, gateway, (now, now), None)
    }
}

#[test]
fn the_first_frame_behind_a_registration_reads_the_window_it_moved() {
    let bed = Bed::under("random");
    let id = bed.found("f0", 1_024);
    let now = Instant::now();
    let asked = |n: u8| {
        let mut frame = frame_for(MODEL, n, u64::from(n));
        frame.demands = Some(proto::Demands {
            input_window: 2_048,
            ..proto::Demands::default()
        });
        bed.asked(frame, GATEWAY, now)
    };
    assert_eq!(shed_of(&asked(1)), WINDOW, "a card of 1,024");
    bed.registered_again("f0", id, 4_096);
    assert_eq!(first(&asked(2)), Some(id), "a card of 4,096");
    bed.registered_again("f0", id, 1_024);
    assert_eq!(shed_of(&asked(3)), WINDOW, "a card of 1,024 again");
}

#[test]
fn the_work_that_runs_on_a_worker_is_counted_behind_its_registration() {
    let bed = Bed::under("least_load");
    let a = bed.found("a", 1_024);
    let b = bed.found("b", 1_024);
    let now = Instant::now();
    file(&bed.store, 1, a, now);
    file(&bed.store, 2, a, now);
    file(&bed.store, 3, b, now);
    let asked = |n: u8| first(&bed.asked(frame_for(MODEL, n, u64::from(n)), GATEWAY, now));
    assert_eq!(asked(1), Some(b), "ahead of the registration");
    bed.registered_again("a", a, 4_096);
    assert_eq!(asked(2), Some(b), "A holds two requests still, and B one");
}

/// The controller excludes a tried worker by ID. The gateway uses its address.
#[test]
fn a_retry_does_not_revisit_the_worker_it_tried_behind_its_registration() {
    let bed = Bed::under("least_load");
    let a = bed.found("a", 1_024);
    let b = bed.found("b", 1_024);
    let now = Instant::now();
    file(&bed.store, 1, b, now);
    let asked = |n: u8, tried: &[WorkerId]| {
        let mut frame = frame_for(MODEL, n, u64::from(n));
        let facts = frame.facts.as_mut().expect("the frame's facts");
        facts.tried = tried.iter().map(|id| id.0).collect();
        facts.attempt = u32::try_from(tried.len()).expect("a short list");
        first(&bed.asked(frame, GATEWAY, now))
    };
    assert_eq!(asked(1, &[]), Some(a), "the first attempt");
    assert_eq!(asked(2, &[a]), Some(b), "ahead of the registration");
    bed.registered_again("a", a, 4_096);
    assert_eq!(asked(3, &[a]), Some(b), "the retry names A still");
}

#[test]
fn an_open_breaker_stays_open_behind_a_registration() {
    let bed = Bed::under("random");
    let id = bed.found("f0", 1_024);
    let now = Instant::now();
    let asked = |n: u8| first(&bed.asked(frame_for(MODEL, n, u64::from(n)), GATEWAY, now));
    assert_eq!(asked(1), Some(id), "ahead of the breaker");
    let stood = bed.object("f0");
    for _ in 0..CircuitBreakerConfig::default().failure_threshold {
        stood.record_circuit_breaker_outcome(false);
    }
    assert_eq!(stood.circuit_breaker_state(), CircuitState::Open);
    assert_eq!(asked(2), None, "under the open breaker");
    bed.registered_again("f0", id, 4_096);
    let laid = bed.object("f0");
    assert!(!Arc::ptr_eq(&stood, &laid), "a new object stands");
    assert_eq!(
        (laid.circuit_breaker_state(), asked(3)),
        (CircuitState::Open, None)
    );
}

/// A veto reflects one gateway's breaker and remains local to that gateway across replacement.
#[test]
fn a_gateways_veto_stands_behind_a_registration() {
    let bed = Bed::under("random");
    let id = bed.found("f0", 1_024);
    let now = Instant::now();
    bed.store
        .gateway_veto(GATEWAY, id, Some(now + Duration::from_secs(60)));
    let asked = |n: u8, gateway: GatewayId| {
        first(&bed.asked(frame_for(MODEL, n, u64::from(n)), gateway, now))
    };
    let held_back = (None, Some(id));
    assert_eq!((asked(1, GATEWAY), asked(2, OTHER)), held_back);
    bed.registered_again("f0", id, 4_096);
    assert_eq!((asked(3, GATEWAY), asked(4, OTHER)), held_back);
}
