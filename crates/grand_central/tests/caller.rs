//! These integration tests use the `in_process` example unchanged through the public API.
//! Cases that drive the program supply its sends and use the worker crate's test feed
//! in place of a load monitor. Check client responses and sends without keeping leases.
//!
//! The example's `Engine` exposes only [`InProcess::place`]. A second decode ask goes
//! through the returned placement.
//!
//! [`InProcess::place`]: smg_grand_central::engine::InProcess::place

#![expect(clippy::expect_used, reason = "a case that stops on a broken setup")]

use std::{future::Future, sync::Arc};

use program::{encode_settings, pair_settings, settings, Plan, Program};
use smg_grand_central::document::{AppliedSpec, PolicySettings, RoutingSettings};
use smg_worker::{identity::basic::Worker, load::state::TestFeed, test_support::ready_worker};

#[path = "caller/demand.rs"]
mod demand;
#[path = "caller/encode.rs"]
mod encode;
#[path = "../examples/in_process/engine_load.rs"]
mod engine_load;
#[path = "caller/lent_ring.rs"]
mod lent_ring;
#[path = "caller/pair.rs"]
mod pair;
#[path = "../examples/in_process/program.rs"]
mod program;
#[path = "../examples/in_process/ring.rs"]
mod ring;
#[path = "caller/rule.rs"]
mod rule;
#[path = "caller/single.rs"]
mod single;
#[path = "caller/stage.rs"]
mod stage;
#[path = "caller/tree.rs"]
mod tree;

const MODEL: &str = "model-a";

fn url(at: usize) -> String {
    format!("http://worker-{at}:8000")
}

fn worker(at: usize) -> Arc<dyn Worker> {
    ready_worker(&url(at), MODEL)
}

fn workers(workers: usize) -> Vec<Arc<dyn Worker>> {
    (0..workers).map(worker).collect()
}

fn served(_: &dyn Worker) -> u16 {
    200
}

/// The engine holds the feed's channel. Spawn the returned task for background updates.
fn started_as(
    plan: Plan,
    spec: AppliedSpec,
    fleet: &[Arc<dyn Worker>],
    sends: impl Fn(&dyn Worker) -> u16 + Send + Sync + 'static,
) -> (Program, TestFeed, impl Future<Output = ()> + Send + 'static) {
    let mut channel = None;
    let loads = TestFeed::attached_to(|handed| channel = handed);
    let (program, task) = Program::start(plan, spec, channel, sends);
    for worker in fleet {
        assert!(program.join(Arc::clone(worker)), "a free address joins");
    }
    (program, loads, task)
}

fn started(
    spec: AppliedSpec,
    fleet: &[Arc<dyn Worker>],
    sends: impl Fn(&dyn Worker) -> u16 + Send + Sync + 'static,
) -> (Program, TestFeed, impl Future<Output = ()> + Send + 'static) {
    started_as(Plan::Single, spec, fleet, sends)
}

/// Gateway settings determine the plan and spec. The default mode routes to single workers.
fn under_settings(
    settings: &RoutingSettings,
    fleet: &[Arc<dyn Worker>],
    sends: impl Fn(&dyn Worker) -> u16 + Send + Sync + 'static,
) -> (Program, TestFeed, impl Future<Output = ()> + Send + 'static) {
    let plan = Plan::of(settings).expect("a mode the program serves");
    let document = settings.policy_document();
    let document = document.expect("the settings have a document");
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    started_as(plan, spec, fleet, sends)
}

fn under(
    policy: PolicySettings,
    fleet: &[Arc<dyn Worker>],
    sends: impl Fn(&dyn Worker) -> u16 + Send + Sync + 'static,
) -> (Program, TestFeed, impl Future<Output = ()> + Send + 'static) {
    under_settings(&settings(policy), fleet, sends)
}

/// Both sides inherit `policy`.
fn under_pairs(
    policy: PolicySettings,
    fleet: &[Arc<dyn Worker>],
    sends: impl Fn(&dyn Worker) -> u16 + Send + Sync + 'static,
) -> (Program, TestFeed, impl Future<Output = ()> + Send + 'static) {
    under_settings(&pair_settings(policy), fleet, sends)
}

/// Both sides of the pair inherit `policy`. Encoders keep their default.
fn under_encode(
    policy: PolicySettings,
    fleet: &[Arc<dyn Worker>],
    sends: impl Fn(&dyn Worker) -> u16 + Send + Sync + 'static,
) -> (Program, TestFeed, impl Future<Output = ()> + Send + 'static) {
    under_settings(&encode_settings(policy), fleet, sends)
}
