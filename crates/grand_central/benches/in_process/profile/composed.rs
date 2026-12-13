//! The `composed` cell takes `--profile` as JSON without spaces, for example
//! `{"filter":["healthy"],"score":["least-load"],"pick":"best"}`. It defaults
//! to the `random` preset. A plain request gives stages no key, ring or holder.
//!
//! To isolate framework cost, `--keep-all K` adds K host filters that keep
//! every worker and `--constant K` adds K host scorers that give each worker
//! one point, up to 16 of each. Both declare that they read each row alone
//! unless `--plain-stages 1` leaves `row_wise` at the trait default.

use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    OnceLock,
};

use smg_grand_central::{
    document::{FilterSpec, PolicySpec, ProfileSpec, ScoreSpec},
    engine::{Candidate, Constraints, Filter, RequestFacts, Scorer, TieBand},
    stages::{Lifecycle, StageRegistry},
};

use super::{preset, Run};

// An explicit zero still names a switch that only this cell accepts.
static FIRST_SWITCH: OnceLock<&'static str> = OnceLock::new();
static PROFILE: OnceLock<String> = OnceLock::new();
static KEEP_ALL: AtomicUsize = AtomicUsize::new(0);
static CONSTANT: AtomicUsize = AtomicUsize::new(0);
static PLAIN_STAGES: AtomicBool = AtomicBool::new(false);

const KEEP_ALL_NAMES: [&str; 16] = [
    "keep-all-01",
    "keep-all-02",
    "keep-all-03",
    "keep-all-04",
    "keep-all-05",
    "keep-all-06",
    "keep-all-07",
    "keep-all-08",
    "keep-all-09",
    "keep-all-10",
    "keep-all-11",
    "keep-all-12",
    "keep-all-13",
    "keep-all-14",
    "keep-all-15",
    "keep-all-16",
];

const CONSTANT_NAMES: [&str; 16] = [
    "constant-01",
    "constant-02",
    "constant-03",
    "constant-04",
    "constant-05",
    "constant-06",
    "constant-07",
    "constant-08",
    "constant-09",
    "constant-10",
    "constant-11",
    "constant-12",
    "constant-13",
    "constant-14",
    "constant-15",
    "constant-16",
];

pub(super) fn switch(name: &'static str, value: &str) {
    let _ = FIRST_SWITCH.set(name);
    let number = || value.parse::<usize>().expect("a number");
    match name {
        "--profile" => PROFILE.set(value.to_owned()).expect("one --profile"),
        "--keep-all" => KEEP_ALL.store(at_most_sixteen(number()), Ordering::Relaxed),
        "--constant" => CONSTANT.store(at_most_sixteen(number()), Ordering::Relaxed),
        "--plain-stages" => PLAIN_STAGES.store(number() != 0, Ordering::Relaxed),
        other => panic!("no switch {other}"),
    }
}

pub(super) fn fits(run: &Run) {
    if let Some(name) = FIRST_SWITCH.get() {
        assert!(
            run.cell.name == "composed",
            "{name} requires --cell composed"
        );
    }
}

fn at_most_sixteen(count: usize) -> usize {
    assert!(count <= 16, "--keep-all and --constant: at most 16");
    count
}

#[derive(Debug)]
struct KeepAll {
    name: &'static str,
    row_wise: bool,
}

impl Filter for KeepAll {
    fn name(&self) -> &'static str {
        self.name
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }

    fn row_wise(&self) -> bool {
        self.row_wise
    }
}

#[derive(Debug)]
struct Constant {
    name: &'static str,
    row_wise: bool,
}

impl Lifecycle for Constant {}

impl Scorer for Constant {
    fn name(&self) -> &'static str {
        self.name
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(1.0);
        TieBand::NORMALIZED
    }

    fn row_wise(&self) -> bool {
        self.row_wise
    }
}

/// The cell's document: the `random` preset's, its profile the one the run
/// states, with the stages the run adds behind its own.
pub(super) fn document() -> PolicySpec {
    let mut document = preset("random");
    let profile = document
        .profiles
        .values_mut()
        .next()
        .expect("the preset's profile");
    if let Some(written) = PROFILE.get() {
        *profile = serde_json::from_str::<ProfileSpec>(written).expect("--profile: a profile");
    }
    let added = KEEP_ALL_NAMES.iter().take(KEEP_ALL.load(Ordering::Relaxed));
    profile
        .filter
        .extend(added.map(|&name| FilterSpec::from(name)));
    let added = CONSTANT_NAMES.iter().take(CONSTANT.load(Ordering::Relaxed));
    profile
        .score
        .extend(added.map(|&name| ScoreSpec::Name(name.to_owned())));
    document
}

pub(super) fn catalog() -> StageRegistry {
    let mut stages = StageRegistry::builtin().holding_labels();
    let row_wise = !PLAIN_STAGES.load(Ordering::Relaxed);
    for name in KEEP_ALL_NAMES {
        let made = move || -> Box<dyn Filter> { Box::new(KeepAll { name, row_wise }) };
        stages.filter(name, made).expect("a free name");
    }
    for name in CONSTANT_NAMES {
        let made = move || -> Box<dyn Scorer> { Box::new(Constant { name, row_wise }) };
        stages.scorer(name, made).expect("a free name");
    }
    stages
}

/// The words the cell adds at the end of its line.
pub(super) fn words() -> String {
    let written = PROFILE.get().map_or("random", String::as_str);
    format!(
        " profile={written} keep_all={} constant={} plain_stages={}",
        KEEP_ALL.load(Ordering::Relaxed),
        CONSTANT.load(Ordering::Relaxed),
        u8::from(PLAIN_STAGES.load(Ordering::Relaxed)),
    )
}
