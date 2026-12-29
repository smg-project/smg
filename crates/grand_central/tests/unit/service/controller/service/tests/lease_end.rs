use std::sync::Arc;

use tonic::Status;

use super::*;
use crate::{
    engine::view::WorkerId,
    service::controller::workers::membership::tests::lease_end::{EndsAhead, LeaseEnd},
    store::{Journal, LeadWord, WorkerStatus},
};

const CALLS: [&str; 6] = ["register", "ranks", "relabel", "patch", "drain", "remove"];

struct Leader {
    shared: Shared,
    journal: Arc<EndsAhead>,
    stood: proto::WorkerRow,
    _standing: watch::Sender<ElectionObservation>,
}

fn ask(port: u16, tier: &str, dp_size: u32) -> proto::RegisterWorkerRequest {
    proto::RegisterWorkerRequest {
        spec: Some(proto::WorkerSpec {
            url: format!("grpc://10.0.0.5:{port}"),
            wire: proto::WireMode::Grpc as i32,
            role: proto::Role::Single as i32,
            models: vec!["model-a".to_owned()],
            labels: [("tier".to_owned(), tier.to_owned())].into(),
            dp_size,
            ..Default::default()
        }),
        mode: proto::register_worker_request::Mode::Upsert as i32,
        wait_ready: false,
    }
}

impl Leader {
    fn of(place: &LeasePlace) -> Self {
        let (_, log, feed) = journaled_at(place, 0, 1);
        let (standing, stood) = watch::channel(saw(IDENTITY, 1));
        let journal = EndsAhead::of(Arc::clone(&log), IDENTITY);
        let told: Arc<dyn Journal> = Arc::<EndsAhead>::clone(&journal);
        let store = Arc::new(MemoryStore::journaled(told).with_decision_slots(1));
        store.set_term(1);
        let shared = Shared::new(
            ID.to_owned(),
            ADDRESS.to_owned(),
            &journal.elector.lock(),
            bed::unserved(stood),
            bed::followed((store, log, feed)),
            (Arc::new(StageRegistry::builtin()), place),
            1,
        )
        .expect("the decider starts");
        let stood = shared.register_worker(&told_by(), &ask(8000, "gold", 1));
        let stood = stood.expect("registered under the lease").event;
        let Some(proto::worker_event::Event::Registered(stood)) = stood else {
            panic!("no row in {stood:?}");
        };
        Self {
            shared,
            journal,
            stood,
            _standing: standing,
        }
    }

    fn call(&self, call: &str) -> Result<proto::WorkerEvent, Status> {
        let (by, shared) = (told_by(), &self.shared);
        let (worker_id, revision) = (self.stood.id, self.stood.revision);
        match call {
            "register" => shared.register_worker(&by, &ask(8001, "gold", 1)),
            "ranks" => shared.register_worker(&by, &ask(8001, "gold", 2)),
            "relabel" => shared.register_worker(&by, &ask(8000, "iron", 1)),
            "patch" => {
                let patch = proto::PatchWorkerRequest {
                    worker_id,
                    revision,
                    labels: [("tier".to_owned(), "iron".to_owned())].into(),
                    ..Default::default()
                };
                shared.patch_worker(&by, &patch)
            }
            _ => {
                let gone = proto::DeregisterWorkerRequest {
                    worker_id,
                    revision,
                    drain: call == "drain",
                };
                shared.deregister_worker(&by, &gone)
            }
        }
    }

    fn call_as_the_lease_ends(
        &self,
        call: &str,
        ahead: usize,
        end: LeaseEnd,
    ) -> Result<proto::WorkerEvent, Status> {
        self.journal.arm(ahead, end);
        let answer = self.call(call);
        assert!(self.journal.met(), "{call} reached the log: {answer:?}");
        assert_eq!(self.shared.log.leads(1), Ok(()), "{call} {end:?}");
        answer
    }

    fn rows(&self) -> Vec<(String, u64, WorkerStatus)> {
        let rows = self.shared.objects.all_rows(&self.shared.store).1;
        let mut rows: Vec<_> = rows
            .iter()
            .map(|row| (row.facts.key.clone(), row.revision, row.status))
            .collect();
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        rows
    }
}

fn told_by() -> controller::principal::Principal {
    told("operator-a")
}

fn refused(answer: Result<proto::WorkerEvent, Status>) -> (Code, String) {
    let refusal = answer.expect_err("the lease ended");
    (refusal.code(), refusal.message().to_owned())
}

fn not_leading() -> (Code, String) {
    let why = "this replica does not lead the term the call was admitted under";
    (Code::Unavailable, why.to_owned())
}

#[test]
fn a_membership_call_whose_lease_ends_ahead_of_the_log_writes_nothing_and_says_so() {
    for call in CALLS {
        for end in [LeaseEnd::Released, LeaseEnd::RenewedLate] {
            let leader = Leader::of(&LeasePlace::File("shared".into()));
            let (head, epoch) = (leader.shared.log.head(), leader.shared.store.epoch());
            let rows = leader.rows();
            let answer = leader.call_as_the_lease_ends(call, 0, end);
            assert_eq!(refused(answer), not_leading(), "{call} {end:?}");
            assert_eq!(leader.rows(), rows, "{call} {end:?}");
            let now = (leader.shared.log.head(), leader.shared.store.epoch());
            assert_eq!(now, (head, epoch), "{call} {end:?}");
            if matches!(end, LeaseEnd::RenewedLate) {
                let again = leader.call(call);
                assert!(again.is_ok(), "{call} again: {again:?}");
            }
        }
    }
}

#[test]
fn a_lone_controllers_membership_call_is_written_past_the_end_of_its_lease() {
    for call in CALLS {
        for end in [LeaseEnd::Released, LeaseEnd::RenewedLate] {
            let leader = Leader::of(&LeasePlace::Process);
            let head = leader.shared.log.head();
            let answer = leader.call_as_the_lease_ends(call, 0, end);
            assert!(answer.is_ok(), "{call} {end:?}: {answer:?}");
            assert!(leader.shared.log.head().seq > head.seq, "{call} {end:?}");
        }
    }
}

#[test]
fn a_lease_that_ends_between_two_ranks_refuses_the_call_and_leaves_the_first() {
    for end in [LeaseEnd::Released, LeaseEnd::RenewedLate] {
        let leader = Leader::of(&LeasePlace::File("shared".into()));
        let answer = leader.call_as_the_lease_ends("ranks", 1, end);
        assert_eq!(refused(answer), not_leading(), "{end:?}");
        assert_eq!(leader.rows().len(), 2, "the first rank beside the row");
        if matches!(end, LeaseEnd::RenewedLate) {
            let again = leader.call("ranks");
            assert!(again.is_ok(), "{again:?}");
            assert_eq!(leader.rows().len(), 3, "the rest is laid");
        }
    }
}

/// Nothing sends either status again once the lease is renewed.
#[test]
fn a_status_that_follows_a_calls_row_is_not_lost_to_a_late_renewal() {
    let leader = Leader::of(&LeasePlace::File("shared".into()));
    let (by, shared) = (told_by(), &leader.shared);
    let mut request = ask(8001, "gold", 1);
    if let Some(spec) = &mut request.spec {
        spec.runtime = "external".to_owned();
        spec.overload = Some(proto::OverloadThresholds {
            queue_limit: Some(5),
            ..Default::default()
        });
        spec.health_policy = Some(proto::HealthPolicy {
            disabled: true,
            ..Default::default()
        });
    }
    leader.journal.arm(1, LeaseEnd::RenewedLate);
    let laid = shared.register_worker(&by, &request).expect("registered");
    assert!(leader.journal.met(), "a connect signal");
    let Some(proto::worker_event::Event::Registered(row)) = laid.event else {
        panic!("no row in {laid:?}");
    };
    let id = WorkerId(row.id);
    let told = |revision| shared.store.told_health(id, revision);
    assert_eq!(told(row.revision), Some((WorkerStatus::Ready, false)));

    let worker = shared.objects.object_of(id).expect("the row's worker");
    let judged = shared
        .objects
        .judge_overload(&shared.store, LeadWord::FREE, &worker, Some(true));
    assert!(judged);
    assert_eq!(told(row.revision), Some((WorkerStatus::Ready, true)));
    leader.journal.arm(1, LeaseEnd::RenewedLate);
    let patch = proto::PatchWorkerRequest {
        worker_id: row.id,
        revision: row.revision,
        overload: Some(proto::OverloadThresholds::default()),
        ..Default::default()
    };
    let patched = shared.patch_worker(&by, &patch);
    assert!(patched.is_ok(), "{patched:?}");
    assert!(leader.journal.met(), "a veto's end");
    assert_eq!(told(row.revision + 1), Some((WorkerStatus::Ready, false)));
}
