//! The cases of a found worker its provider registers again as another
//! worker: at the same address, now serving a second model beside its
//! first. By the store's rule the registration starts the address's next
//! life, under a new id and pending. The next life's object is laid in the
//! place of the one that stood, with that object's running state: the
//! requests that still run on the address, and its breaker. A breaker that
//! stood open goes on trial where the next life turns ready.

use std::{iter, sync::Arc, time::Instant};

use smg_worker::{
    health::circuit_breaker::{CircuitBreakerConfig, CircuitState},
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    model_card::ModelCard,
    registry::event::WorkerEvent,
    worker::{ConnectionMode, HealthCheckConfig, WorkerStatus as ObjectStatus, WorkerType},
};

use super::{
    super::{file, first, frame_for, served, GATEWAY, MODEL},
    address, bed_under, found,
};
use crate::{
    engine::view::WorkerId,
    store::{MemoryStore, Registrant, WorkerStatus},
    worker_host::{
        tests::HolderDoor, Members, MembershipWriteOutcome, MembershipWriter, Objects, Precondition,
    },
};

/// The model a worker's next life serves beside [`MODEL`].
const SECOND: &str = "model-b";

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

    /// The ready row of a regular worker found at `name`, which serves
    /// [`MODEL`] alone.
    fn found(&self, name: &str) -> WorkerId {
        let regular = (name, WorkerType::Regular);
        found(&self.store, &self.objects, regular, MODEL, 1_024).0
    }

    /// The provider registers the worker at `name` again, now serving
    /// [`SECOND`] beside [`MODEL`]: an upsert through the door, over the
    /// row `id`. The door answers another worker, the address's next life,
    /// whose id this hands back. That life stands ready: its checks are
    /// off, so the door's connect signal readies it behind the write.
    fn next_life(&self, name: &str, id: WorkerId) -> WorkerId {
        let cards = [MODEL, SECOND].map(|model| ModelCard::new(model).with_context_length(1_024));
        let again = <BasicWorkerBuilder>::new(address(name))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .models(cards.to_vec())
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..HealthCheckConfig::default()
            })
            .build();
        let again: Arc<dyn Worker> = Arc::new(again);
        let maker = Registrant::Control;
        let wrote = self
            .door
            .found_built(&maker, Precondition::Any, &again, None);
        let Ok(MembershipWriteOutcome::Another { old, new }) = wrote else {
            panic!("the registration started no next life: {wrote:?}");
        };
        assert_eq!(old, id);
        let row = self.objects.read_row(new).expect("the next life's row");
        assert_eq!(
            row.status,
            WorkerStatus::Ready,
            "the next life stands ready"
        );
        new
    }

    /// The object the registry holds for the worker at `name`.
    fn object(&self, name: &str) -> Arc<dyn Worker> {
        let held = self.objects.registry().get_by_url(&address(name));
        held.expect("the row's object")
    }

    /// The worker the decision of the `n`th frame for [`MODEL`] names
    /// first, at `now`.
    fn asked(&self, n: u8, now: Instant) -> Option<WorkerId> {
        let frame = frame_for(MODEL, n, u64::from(n));
        let taken = (now, now);
        first(&served(
            &self.store,
            &self.objects,
            frame,
            GATEWAY,
            taken,
            None,
        ))
    }
}

/// An open breaker is kept behind its worker's next life, and goes on
/// trial where that life turns ready. The breaker of the model's one
/// worker opens, and the worker is answered to no frame. The registration
/// starts another worker's next life, which the store's rule starts
/// pending. So the registry tells the pending status first, on the object
/// that stands, then one replacement, then the turn to ready of the door's
/// connect signal: the object the replacement tells reads pending. The
/// next life's object took the breaker of the one that stood, and the turn
/// to ready puts it on trial: it reads half open, and the worker is
/// answered again. One failure of the trial opens the breaker again.
#[test]
fn an_open_breaker_is_kept_and_goes_on_trial_behind_a_next_life() {
    type Told = (&'static str, Option<(ObjectStatus, ObjectStatus)>);
    let bed = Bed::under("random");
    let id = bed.found("f0");
    let now = Instant::now();
    assert_eq!(bed.asked(1, now), Some(id), "ahead of the breaker");
    let stood = bed.object("f0");
    for _ in 0..CircuitBreakerConfig::default().failure_threshold {
        stood.record_circuit_breaker_outcome(false);
    }
    assert_eq!(stood.circuit_breaker_state(), CircuitState::Open);
    assert_eq!(bed.asked(2, now), None, "under the open breaker");
    let mut events = bed.objects.registry().subscribe_events();
    let next = bed.next_life("f0", id);
    let told: Vec<Told> = iter::from_fn(|| events.try_recv().ok())
        .map(|event| match event {
            WorkerEvent::Registered { .. } => ("registered", None),
            WorkerEvent::Removed { .. } => ("removed", None),
            WorkerEvent::Replaced { .. } => ("replaced", None),
            WorkerEvent::StatusChanged {
                old_status,
                new_status,
                ..
            } => ("status", Some((old_status, new_status))),
        })
        .collect();
    let (pending, ready) = (ObjectStatus::Pending, ObjectStatus::Ready);
    let wanted: [Told; 3] = [
        ("status", Some((ready, pending))),
        ("replaced", None),
        ("status", Some((pending, ready))),
    ];
    assert_eq!(told, wanted, "pending ahead of the replacement");
    let laid = bed.object("f0");
    assert!(!Arc::ptr_eq(&stood, &laid), "a new object stands");
    assert_eq!(
        (laid.circuit_breaker_state(), bed.asked(3, now)),
        (CircuitState::HalfOpen, Some(next)),
        "kept, and on trial"
    );
    laid.record_circuit_breaker_outcome(false);
    assert_eq!(
        (laid.circuit_breaker_state(), bed.asked(4, now)),
        (CircuitState::Open, None),
        "one failure of the trial"
    );
}

/// The requests that run on a worker are counted behind its next life. A
/// holds three requests and B one, so a rule that places by the fewest
/// running requests answers B. It answers B still behind A's next life:
/// the three requests run on at A's address, and the next life's object
/// reads them on the running state it took.
#[test]
fn the_requests_that_run_on_a_worker_are_counted_behind_its_next_life() {
    let bed = Bed::under("least_load");
    let a = bed.found("a");
    let b = bed.found("b");
    let now = Instant::now();
    for request in 1..=3 {
        file(&bed.store, request, a, now);
    }
    file(&bed.store, 4, b, now);
    assert_eq!(bed.object("a").load(), 3, "the requests that run on A");
    assert_eq!(bed.asked(1, now), Some(b), "ahead of the next life");
    let next = bed.next_life("a", a);
    assert_eq!(
        (bed.object("a").load(), bed.asked(2, now)),
        (3, Some(b)),
        "A's next life is {next:?}"
    );
}
