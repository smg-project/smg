mod audit;
mod dry_run;
mod enforce;
mod follow;
mod lead;
mod overload_switch;
mod read;
mod rollback;
mod start;

use std::{
    path::Path,
    sync::atomic::AtomicU64,
    thread,
    time::{Duration, Instant},
};

use super::*;
pub(crate) use crate::document::operator::test_support::{
    bound_to, faulting, long_text_under_aliases, padded, with_line, LEAST_LOAD, RANDOM,
};
use crate::{
    document::operator::{
        test_support::{stock, Validate},
        ApplyCounts,
    },
    service::elector::{ElectionSettings, Elector, MemoryLease},
};

impl Generations {
    /// Use controller validation without a worker holder hook.
    pub(in crate::service::controller) fn new(
        store: Arc<MemoryStore>,
        catalog: Arc<StageRegistry>,
    ) -> Self {
        Self::over(
            DocumentManager::validating(store, catalog, Vec::new(), one_switch),
            None,
            Lag::new(Duration::ZERO).1,
        )
    }

    /// Tests can inject a failing or stalling validator and a shared lease's fence.
    pub(crate) fn validating(
        store: Arc<MemoryStore>,
        catalog: Arc<StageRegistry>,
        validate: Validate,
        fence: Option<Arc<Fence>>,
    ) -> Self {
        let door = DocumentManager::validating(store, catalog, Vec::new(), validate);
        Self::over(door, fence, Lag::new(Duration::ZERO).1)
    }

    /// An unfenced source can always write. Under a shared lease the fence must show a term.
    pub(crate) fn source_writes(&self) -> bool {
        self.lead().is_some()
    }

    /// Assumes the caller has the turn and the replica leads with a document. No digest guard.
    pub(crate) fn audit_now(
        &self,
        document: impl Into<Vec<u8>>,
    ) -> Result<(u64, Digest), SpecRejected> {
        self.audited("", document.into(), Format::Yaml)
            .expect("no guard, a lead and a standing document")
            .ran
    }
}

fn generations() -> (Arc<MemoryStore>, Generations) {
    let store = Arc::new(MemoryStore::new());
    (Arc::clone(&store), Generations::new(store, stock()))
}

fn generations_under(fence: Arc<Fence>) -> (Arc<MemoryStore>, Generations) {
    let store = Arc::new(MemoryStore::new());
    let door = Generations::validating(Arc::clone(&store), stock(), one_switch, Some(fence));
    (store, door)
}

fn yaml(
    generations: &Generations,
    document: impl Into<Vec<u8>>,
) -> Result<ApplyOutcome, SpecRejected> {
    generations.apply(document.into(), Format::Yaml)
}

/// The hour-long deadline keeps this lone candidate's fence open from take to release in tests.
pub(crate) fn election() -> Elector {
    election_under(Duration::from_secs(3_600))
}

/// A short deadline lets the fence expire between renewals of the same term.
pub(crate) fn election_under(deadline: Duration) -> Elector {
    let settings = ElectionSettings {
        duration: 2 * deadline,
        renew_period: Duration::from_secs(1).min(deadline / 4),
        renew_deadline: deadline,
    };
    Elector::alone("controller-0@127.0.0.1:1", settings).expect("the settings are in order")
}

/// With no holder to wait out on this shared lease, the fence opens one renew deadline after take.
pub(crate) fn candidate_under(deadline: Duration) -> Elector {
    let settings = ElectionSettings {
        duration: 2 * deadline,
        renew_period: Duration::from_secs(1).min(deadline / 4),
        renew_deadline: deadline,
    };
    Elector::new(
        Box::new(MemoryLease::new()),
        "controller-0@127.0.0.1:1",
        settings,
    )
    .expect("the settings are in order")
}

/// Arming resets the count. Only the first pass through an armed gate waits for release.
pub(crate) struct Gate {
    entered: AtomicU64,
    armed: AtomicBool,
    released: AtomicBool,
}

impl Gate {
    pub(crate) const fn new() -> Self {
        Self {
            entered: AtomicU64::new(0),
            armed: AtomicBool::new(false),
            released: AtomicBool::new(false),
        }
    }

    pub(crate) fn arm(&self) {
        self.entered.store(0, Ordering::SeqCst);
        self.armed.store(true, Ordering::SeqCst);
    }

    pub(crate) fn release(&self) {
        self.released.store(true, Ordering::SeqCst);
    }

    pub(crate) fn entered(&self) -> u64 {
        self.entered.load(Ordering::SeqCst)
    }

    /// Give a concurrent pass time to enter while the first waits.
    pub(crate) async fn entered_a_pace_on(&self) -> u64 {
        let started = Instant::now();
        while self.entered() == 0 {
            assert!(
                started.elapsed() < Duration::from_secs(10),
                "no pass reached the validator"
            );
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
        self.entered()
    }
}

/// A validator is a plain function, so each test selects its gate by type.
pub(crate) trait Gated {
    fn gate() -> &'static Gate;
}

macro_rules! gate {
    ($name:ident) => {
        struct $name;
        impl Gated for $name {
            fn gate() -> &'static Gate {
                static GATE: Gate = Gate::new();
                &GATE
            }
        }
    };
}
pub(crate) use gate;

/// Limit the wait to 10,000 one-millisecond sleeps if the test never releases the gate.
fn stalling<G: Gated>(
    document: &PolicySpec,
    digest: Digest,
    catalog: &StageRegistry,
    denied_headers: &[&str],
) -> Result<AppliedSpec, SpecError> {
    let gate = G::gate();
    gate.entered.fetch_add(1, Ordering::SeqCst);
    if gate.armed.swap(false, Ordering::SeqCst) {
        for _ in 0..10_000 {
            if gate.released.load(Ordering::SeqCst) {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
    }
    AppliedSpec::validate_digested(document, digest, catalog, denied_headers)
}

pub(crate) fn gated<G: Gated>() -> Arc<Generations> {
    let store = Arc::new(MemoryStore::new());
    Arc::new(Generations::validating(store, stock(), stalling::<G>, None))
}

fn bind(generations: &Generations, dir: &Path) {
    let opened = SpecStore::open(dir.to_owned()).expect("the directory opens");
    generations.bind_store(opened).expect("the store binds");
}

fn stored() -> (tempfile::TempDir, Arc<MemoryStore>, Arc<Generations>) {
    let dir = tempfile::tempdir().expect("a temp dir");
    let (store, generations) = generations();
    bind(&generations, dir.path());
    (dir, store, Arc::new(generations))
}

fn enforce(
    generations: &Generations,
    document: impl Into<Vec<u8>>,
) -> Result<(u64, Digest), SpecRejected> {
    generations
        .enforce("", document.into(), Format::Yaml)
        .expect("no guard")
        .ran
}

fn applied(applied: u64, rejected: u64) -> ApplyCounts {
    ApplyCounts { applied, rejected }
}

fn roll_back(generations: &Generations, wanted: u64) -> Result<(u64, Digest), SpecRejected> {
    generations.roll_back(wanted).expect("on file").ran
}

fn sent(leader: &Generations) -> proto::GenerationEvent {
    leader.standing_sent().expect("a held document")
}

/// A restore follows the generation without a log position.
fn followed(standby: &Generations, told: &proto::GenerationEvent) -> Result<(), Unfollowed> {
    standby.following(told)?.land(None)
}

/// An omitted overload block defaults to enabled.
const DIFFERS: &str = "bindings[1].overload.enabled = true is not the false bindings[0] says, by its block or the block's default: a controller builds its workers with one default set of overload thresholds, so the bindings of its document say one word";

fn switched_by(pick: &str, first: Option<bool>, second: Option<bool>) -> String {
    let block = |word: Option<bool>| {
        word.map_or_else(String::new, |enabled| {
            format!("    overload:\n      enabled: {enabled}\n")
        })
    };
    let head = format!(
        "apiVersion: smg.policy/v1\nprofiles:\n  p:\n    filter: [not-overloaded]\n    pick: {pick}\nbindings:\n"
    );
    let (first, second) = (block(first), block(second));
    format!(
        "{head}  - match:\n      model: chat/*\n    profile: p\n{first}  - profile: p\n{second}"
    )
}

pub(crate) fn switched(first: Option<bool>, second: Option<bool>) -> String {
    switched_by("random", first, second)
}
