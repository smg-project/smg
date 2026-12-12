//! A host's own stages beside the stock ones: the cells named `host_...`
//! and `pair_host_...`.
//!
//! The three stages are the ones the extending page shows
//! (`docs/extending.md`, "A stage with parameters"): a scorer, a filter and
//! a picker, each registered through the calls a host has
//! ([`StageRegistry::scorer_with`] and its two siblings) in a catalog of
//! its own ([`validated`]). A cell's document is a preset with one of them
//! added ([`scorer`], [`filter`]) or put in the picker's place
//! ([`picker`]).
//!
//! A stage tells the engine what it may be spared. A scorer or a filter
//! says that it reads each row alone (`row_wise`), and a picker that it
//! takes the best of the rows it is handed (`takes_best`). Each word is no
//! by default, and one stage that leaves it so has its whole profile read
//! every worker's row. So each stage stands here twice: as the page writes
//! it, with its words, and with no word of its own ([`Silent`]). A cell
//! whose name ends in `_hinted` holds the first, and the cell of the same
//! name without that ending holds the second. The preset's own cell is the
//! floor of both.
//!
//! The page's scorer and its picker say one word more: neither turns a
//! request away by a late report (`refuses_by_reports`). A served
//! controller reads that word, and no cell of this bench does.
//!
//! One stage more is none of that page's: a scorer that places a keyed
//! request by itself ([`OwnsHead`]), in the place of the hash ring's
//! ([`owner`]). It writes the walk with no bound, so its cell counts what
//! the engine pays to reach such a scorer.

use serde::Deserialize;
use serde_json::json;
use smg_grand_central::{
    document::{
        AppliedSpec, FilterSpec, Needs, PickSpec, PolicySpec, ProfileSpec, ScoreSpec, ScoreStage,
    },
    engine::{
        Candidate, Constraints, Filter, Picker, RequestFacts, Scorer, Targets, TieBand, WorkerId,
        MAX_TARGETS,
    },
    stages::{Best, Lifecycle, StageRegistry},
};

/// The page's scorer: the worker `preferred` names scores one, and every
/// other worker nothing.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PreferWorker {
    preferred: u64,
}

impl Lifecycle for PreferWorker {}

impl Scorer for PreferWorker {
    fn name(&self) -> &'static str {
        "prefer-worker"
    }

    fn score(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        for (&row, score) in kept.iter().zip(out) {
            *score = if candidates[row as usize].id.0 == self.preferred {
                1.0
            } else {
                0.0
            };
        }
        TieBand::NORMALIZED
    }

    /// A row's score reads that row alone.
    fn row_wise(&self) -> bool {
        true
    }

    /// It only places: it turns no request away.
    fn refuses_by_reports(&self) -> bool {
        false
    }
}

/// The page's filter: it keeps the workers with `slots` of their eight
/// request slots free.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct MinFree {
    slots: u32,
}

impl Filter for MinFree {
    fn name(&self) -> &'static str {
        "min-free"
    }

    fn keep(&self, facts: &RequestFacts<'_>, candidate: &Candidate, _: &Constraints<'_>) -> bool {
        facts.in_flight(candidate).saturating_add(self.slots) <= 8
    }

    /// Its word on a row reads that row alone.
    fn row_wise(&self) -> bool {
        true
    }
}

/// The page's picker: it passes over the first `rows` of the workers it is
/// handed and takes the best of the rest.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PastFirst {
    rows: u32,
}

impl Lifecycle for PastFirst {}

impl Picker for PastFirst {
    fn name(&self) -> &'static str {
        "past-first"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        let from = (self.rows as usize).min(kept.len());
        Best.pick(facts, candidates, &kept[from..], &scores[from..], band, out);
    }

    /// Where it passes over no row it takes the best of every row it is
    /// handed, in their order.
    fn takes_best(&self) -> bool {
        self.rows == 0
    }

    /// It declines only where it passes over every row, and reads no report.
    fn refuses_by_reports(&self) -> bool {
        false
    }
}

/// A scorer that places a keyed request by itself, as a host writes one
/// with the walk that has no bound ([`Scorer::own_by_place`]): it names
/// the list's rows from its head, until it hands out as many as a decision
/// names, and scores a row higher the nearer it stands to that head. The
/// engine reaches it through the walk held to its most, as the trait
/// provides it ([`Scorer::own_by_place_most`]).
#[derive(Debug)]
struct OwnsHead;

impl Lifecycle for OwnsHead {}

impl Scorer for OwnsHead {
    fn name(&self) -> &'static str {
        OWNER
    }

    fn score(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        for (&row, score) in kept.iter().zip(out) {
            *score = 1.0 / (1.0 + candidates[row as usize].position as f32);
        }
        TieBand::NORMALIZED
    }

    fn owns(&self) -> bool {
        true
    }

    /// The keyed entry asks a scorer that places by itself where its
    /// profile reads the ring a host lends.
    fn needs(&self) -> Needs {
        Needs::NONE.with_ring()
    }

    fn own_by_place(
        &self,
        _: &RequestFacts<'_>,
        rows: usize,
        _: &dyn Fn(WorkerId) -> Option<u32>,
        keep: &mut dyn FnMut(u32) -> bool,
    ) -> usize {
        let mut kept = 0;
        for place in 0..rows as u32 {
            kept += usize::from(keep(place));
            if kept == MAX_TARGETS {
                break;
            }
        }
        kept
    }
}

/// A stage of this file under another name and with no word of its own:
/// each declaration of its trait stands at the default, as in a stage
/// whose author wrote its name and its one method.
#[derive(Debug)]
struct Silent<S>(&'static str, S);

impl Lifecycle for Silent<PreferWorker> {}

impl Scorer for Silent<PreferWorker> {
    fn name(&self) -> &'static str {
        self.0
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        self.1.score(facts, candidates, kept, out)
    }
}

impl Filter for Silent<MinFree> {
    fn name(&self) -> &'static str {
        self.0
    }

    fn keep(&self, facts: &RequestFacts<'_>, candidate: &Candidate, cx: &Constraints<'_>) -> bool {
        self.1.keep(facts, candidate, cx)
    }
}

impl Lifecycle for Silent<PastFirst> {}

impl Picker for Silent<PastFirst> {
    fn name(&self) -> &'static str {
        self.0
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        self.1.pick(facts, candidates, kept, scores, band, out);
    }
}

/// The scorer as the page writes it.
pub(super) const SCORER: &str = "prefer-worker";
/// The scorer with no word of its own.
pub(super) const SILENT_SCORER: &str = "prefer-worker-silent";
/// The filter as the page writes it.
pub(super) const FILTER: &str = "min-free";
/// The filter with no word of its own.
pub(super) const SILENT_FILTER: &str = "min-free-silent";
/// The picker as the page writes it.
pub(super) const PICKER: &str = "past-first";
/// The picker with no word of its own.
pub(super) const SILENT_PICKER: &str = "past-first-silent";
/// The scorer that places a keyed request by itself.
const OWNER: &str = "owns-head";

/// A cell's document validated as its host validates it: over the stock
/// catalog and the seven stages of this file. The catalog holds a binding's
/// labels, as every cell's does (`--labels N`), and says a later decode's
/// word, by which a pair's cell takes a canary (`--canary N`).
pub(super) fn validated(document: &PolicySpec) -> AppliedSpec {
    let stages = StageRegistry::builtin().holding_labels();
    let mut stages = stages.following_first_decisions();
    let added = stages
        .scorer_with(SCORER, |build| {
            Ok(Box::new(build.params::<PreferWorker>()?))
        })
        .and_then(|stages| {
            stages.scorer_with(SILENT_SCORER, |build| {
                Ok(Box::new(Silent(
                    SILENT_SCORER,
                    build.params::<PreferWorker>()?,
                )))
            })
        })
        .and_then(|stages| {
            stages.filter_with(FILTER, |build| Ok(Box::new(build.params::<MinFree>()?)))
        })
        .and_then(|stages| {
            stages.filter_with(SILENT_FILTER, |build| {
                Ok(Box::new(Silent(SILENT_FILTER, build.params::<MinFree>()?)))
            })
        })
        .and_then(|stages| {
            stages.picker_with(PICKER, |build| Ok(Box::new(build.params::<PastFirst>()?)))
        })
        .and_then(|stages| {
            stages.picker_with(SILENT_PICKER, |build| {
                Ok(Box::new(Silent(
                    SILENT_PICKER,
                    build.params::<PastFirst>()?,
                )))
            })
        })
        .and_then(|stages| stages.scorer(OWNER, || Box::new(OwnsHead)));
    added.expect("seven free names");
    AppliedSpec::validate_in(document, &stages, &[]).expect("a valid document")
}

/// A host scorer or picker means the ring no longer decides the pick alone.
fn drop_session_exception(profile: &mut ProfileSpec) {
    if let [ScoreSpec::Params(ScoreStage::ConsistentHash(ring))] = &mut profile.score[..] {
        ring.session_key_keeps_overloaded_owner = false;
    }
}

/// `document` with the scorer `name` added to each of its profiles, at
/// weight one: it prefers the worker of id 89, as the page's entry does.
pub(super) fn scorer(mut document: PolicySpec, name: &str) -> PolicySpec {
    for profile in document.profiles.values_mut() {
        drop_session_exception(profile);
        profile.score.push(ScoreSpec::Added {
            name: name.to_owned(),
            written: json!({ "preferred": 89 }),
        });
    }
    document
}

/// `document` with the filter `name` added to each of its profiles: it
/// asks two free slots, as the page's entry does.
pub(super) fn filter(mut document: PolicySpec, name: &str) -> PolicySpec {
    for profile in document.profiles.values_mut() {
        profile.filter.push(FilterSpec::Added {
            name: name.to_owned(),
            written: json!({ "slots": 2 }),
        });
    }
    document
}

/// `document` with the picker `name` in the place of each profile's own:
/// it passes over no row, so it takes what `best` takes.
pub(super) fn picker(mut document: PolicySpec, name: &str) -> PolicySpec {
    for profile in document.profiles.values_mut() {
        drop_session_exception(profile);
        profile.pick = PickSpec::Added {
            name: name.to_owned(),
            written: json!({ "rows": 0 }),
        };
    }
    document
}

/// `document` with the scorer that places a keyed request by itself as
/// each profile's one scorer, in the place of its own.
pub(super) fn owner(mut document: PolicySpec) -> PolicySpec {
    for profile in document.profiles.values_mut() {
        profile.score = vec![ScoreSpec::Name(OWNER.to_owned())];
    }
    document
}
