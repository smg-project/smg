//! A plugin's pick of a kept row, whatever score a host's own scorer wrote for it.

use std::sync::Arc;

use smg_grand_central::{
    engine::{Candidate, Profile, RequestFacts, Scorer, TieBand, WeightedScorer},
    plugins::wasm::{Plugin, WasmPicker},
    stages::Lifecycle,
};

use crate::{
    decide, load, pick_ids, pool, runtime, single_engine,
    support::wasm_guest::{self as guest, mode},
};

/// A host's own scorer: `value` on the first row, one on the others.
#[derive(Debug)]
struct FirstRowScores {
    value: f32,
}

impl Lifecycle for FirstRowScores {}

impl Scorer for FirstRowScores {
    fn name(&self) -> &'static str {
        "first-row-scores"
    }

    fn score(
        &self,
        _facts: &RequestFacts<'_>,
        _candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        for (score, &position) in out.iter_mut().zip(kept) {
            *score = if position == 0 { self.value } else { 1.0 };
        }
        TieBand::NORMALIZED
    }
}

/// No filter drops a row; the guest names the first one whatever it is shown: `COUNT_MEMBERS`
/// answers its member count, and no membership is told here.
fn picking_the_first_row(plugin: &Arc<Plugin>, first_row: f32) -> Profile {
    let mut profile = Profile::of(
        "plugin".into(),
        Box::new(WasmPicker::new(plugin.bind(), None)),
    );
    profile.scorers = vec![WeightedScorer::of(
        Box::new(FirstRowScores { value: first_row }),
        1.0,
    )];
    profile
}

#[test]
fn a_kept_row_the_guest_names_leads_over_finite_scores() {
    let plugin = load(
        &runtime(),
        "names-row-0",
        guest::record_guest(),
        mode::COUNT_MEMBERS,
    );
    let engine = single_engine(picking_the_first_row(&plugin, 0.0));
    let decision = decide(&engine, &pool(4), 1);
    assert_eq!(
        pick_ids(&decision).first().copied(),
        Some(100),
        "{decision:?}"
    );
    let stats = plugin.stats();
    assert_eq!((stats.invalid, stats.traps), (0, 0));
}

/// A NaN score on a kept row reaches the guest as zero, not as the `-1.0` of a dropped row.
#[test]
fn a_kept_row_scored_not_a_number_is_still_a_permitted_pick() {
    let plugin = load(
        &runtime(),
        "names-row-0",
        guest::record_guest(),
        mode::COUNT_MEMBERS,
    );
    let engine = single_engine(picking_the_first_row(&plugin, f32::NAN));
    let mut faults = Vec::new();
    for seed in 1..=5 {
        let decision = decide(&engine, &pool(4), seed);
        faults.push((pick_ids(&decision).first().copied(), plugin.stats().invalid));
    }
    assert_eq!(
        faults,
        (1..=5).map(|_| (Some(100), 0)).collect::<Vec<_>>(),
        "the guest named a row no filter dropped: (lead, invalid answers) per decision; \
         breaker opens: {}",
        plugin.stats().breaker_opens
    );
}
