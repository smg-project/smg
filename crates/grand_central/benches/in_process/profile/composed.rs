//! A profile a user writes, in the place of a preset's: the cell `composed`.
//!
//! `--profile JSON` states the profile as a document writes it, with no
//! space in it: `{"filter":["healthy"],"score":["least-load"],"pick":"best"}`.
//! With no `--profile` the cell's profile is the `random` preset's. Each
//! request is a plain one, so a stage that reads a key, a ring or a holder
//! finds none.
//!
//! `--keep-all K` adds `K` filters of the host's own that keep every worker,
//! and `--constant K` adds `K` scorers of its own that score every worker
//! one: up to 16 of each. Each says that it reads each row alone
//! (`row_wise`), as a stage should. Under `--plain-stages 1` neither says
//! it, as a stage whose author wrote its name and its one method. A run of
//! such stages reads what the framework costs for each stage, apart from any
//! stage's own work.

use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    OnceLock,
};

use smg_grand_central::{
    document::{AppliedSpec, FilterSpec, PolicySpec, ProfileSpec, ScoreSpec},
    engine::{Candidate, Constraints, Filter, RequestFacts, Scorer, TieBand},
    stages::{Lifecycle, StageRegistry},
};

use super::preset;

/// The profile `--profile` states, as written.
static PROFILE: OnceLock<String> = OnceLock::new();
/// How many filters that keep every worker the profile adds.
static KEEP_ALL: AtomicUsize = AtomicUsize::new(0);
/// How many scorers that score a constant the profile adds.
static CONSTANT: AtomicUsize = AtomicUsize::new(0);
/// Whether those stages leave every word of their trait at its default.
static PLAIN_STAGES: AtomicBool = AtomicBool::new(false);

/// The names of the filters that keep every worker.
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

/// The names of the scorers that score a constant.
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

/// Reads one switch of this file.
pub(super) fn switch(name: &str, value: &str) {
    let number = || value.parse::<usize>().expect("a number");
    match name {
        "--profile" => PROFILE.set(value.to_owned()).expect("one --profile"),
        "--keep-all" => KEEP_ALL.store(at_most_sixteen(number()), Ordering::Relaxed),
        "--constant" => CONSTANT.store(at_most_sixteen(number()), Ordering::Relaxed),
        "--plain-stages" => PLAIN_STAGES.store(number() != 0, Ordering::Relaxed),
        other => panic!("no switch {other}"),
    }
}

fn at_most_sixteen(count: usize) -> usize {
    assert!(count <= 16, "--keep-all and --constant: at most 16");
    count
}

/// A filter that keeps every worker.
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

/// A scorer that scores every worker one.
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

/// The document validated over the stock catalog and this file's stages.
pub(super) fn validated(document: &PolicySpec) -> AppliedSpec {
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
    AppliedSpec::validate_in(document, &stages, &[]).expect("a valid document")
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
