//! The cases of a found worker its provider registers again with a card
//! of another context window. The registration is written in place: the
//! same worker keeps its id, the first frame behind the write's answer
//! reads the new window, and what is kept by the id stays with the
//! worker. Each case expects what a gateway's own registry and selection
//! do over a worker replaced at its address.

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

/// A store under a preset, the holder of its objects, and a door over
/// the two, as a controller's door writes through its holder.
struct Bed {
    store: Arc<MemoryStore>,
    objects: Arc<Objects<Members>>,
    door: HolderDoor,
}

impl Bed {
    /// A bed under the preset `policy`, whose store leads term 1: a case
    /// files leases of that term.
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

    /// The ready row of a regular worker found at `name`, whose card
    /// states `window`.
    fn found(&self, name: &str, window: u32) -> WorkerId {
        let regular = (name, WorkerType::Regular);
        found(&self.store, &self.objects, regular, MODEL, window).0
    }

    /// The provider registers the worker at `name` again with a card of
    /// `window`: an upsert through the door, over the row `id`. The door
    /// answers a write in place under `id`. The store publishes nothing
    /// for it: the case decides over the world that stood ahead of it.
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

    /// The object the registry holds for the worker at `name`.
    fn object(&self, name: &str) -> Arc<dyn Worker> {
        let held = self.objects.registry().get_by_url(&address(name));
        held.expect("the row's object")
    }

    /// The decision of `frame` as `gateway`'s, at `now`.
    fn asked(&self, frame: proto::DecideRequest, gateway: GatewayId, now: Instant) -> Decision {
        served(&self.store, &self.objects, frame, gateway, (now, now), None)
    }
}

/// The first frame behind a registration's answer reads the window the
/// registration moved, with no publication between the two. A
/// frame of 2,048 input tokens is shed under `context-window` while the
/// worker's card states 1,024. It is answered the worker, under the same
/// id, once the worker is registered again with a card of 4,096, and
/// shed again behind a registration that brings 1,024 back. A gateway's
/// own selection reads a worker's card at each request too.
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

/// The work that runs on a worker is counted behind a registration that
/// moves its window. A holds two requests and B one, so `least_load`
/// picks B, ahead of A's registration and behind it. A gateway's registry
/// hands a worker replaced at its address the load it carried.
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

/// A retry does not revisit the worker it tried, behind a registration
/// that moves that worker's window. B holds one request and A none, so
/// the first attempt goes to A, and a retry that tried A goes to B. It
/// goes to B still once A is registered again: the id the retry names is
/// A's. A gateway's own selection leaves out a tried worker by its
/// address.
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

/// An open breaker stays open behind a registration that moves its
/// worker's window. The breaker of the model's one worker opens, and the
/// worker is answered to no frame. The registration lays a new object in
/// the standing one's place, which takes its running state: the breaker
/// reads open on it, and the worker is answered to no frame still. A
/// gateway's registry hands a worker replaced at its address its breaker.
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

/// A gateway's veto stands behind a registration that moves the vetoed
/// worker's window. The gateway that vetoes the model's one worker is
/// answered no worker, and another gateway is answered it, ahead of the
/// registration and behind it. A gateway's veto is its own breaker's
/// word on the worker, which its registry keeps across a replacement at
/// the worker's address.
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
