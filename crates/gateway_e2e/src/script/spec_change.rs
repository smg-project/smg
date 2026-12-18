//! The `spec` step: atomically replaces the bed's watched `spec.yaml` and
//! waits on the gateway's metrics page for the next generation or a refusal.

use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};

use anyhow::{bail, ensure, Context, Result};
use reqwest::Client;
use tokio::{
    task::JoinSet,
    time::{sleep, timeout},
};

use super::{beside_open, page_beside, SpecEdit, POLL};
use crate::{
    bed::Bed,
    cell::SpecChange,
    metrics::{self, Sample},
};

const SPEC_GENERATION: &str = "smg_policy_spec_generation";
const SPEC_APPLY: &str = "smg_policy_spec_apply_total";
const SPEC_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Debug, Clone, Copy, PartialEq)]
struct SpecState {
    generation: f64,
    applied: f64,
    rejected: f64,
}

pub(super) async fn run(
    change: &SpecChange,
    step_index: usize,
    started: Instant,
    bed: &mut Bed,
    client: &Client,
    open: &mut JoinSet<Result<()>>,
) -> Result<Option<SpecEdit>> {
    run_within(change, step_index, SPEC_TIMEOUT, started, bed, client, open).await
}

async fn run_within(
    change: &SpecChange,
    step_index: usize,
    within: Duration,
    started: Instant,
    bed: &mut Bed,
    client: &Client,
    open: &mut JoinSet<Result<()>>,
) -> Result<Option<SpecEdit>> {
    let before_page = page_beside(open, client, bed, None).await?;
    let before_at = started.elapsed();
    let before = spec_state(&before_page)?;
    bed.replace_spec(&change.file)?;
    let (after_page, after_at) =
        wait_for_change(change, before, within, started, bed, client, open).await?;
    Ok((!change.refused).then_some(SpecEdit {
        step_index,
        before_page,
        before_at,
        after_page,
        after_at,
    }))
}

async fn wait_for_change(
    change: &SpecChange,
    before: SpecState,
    within: Duration,
    started: Instant,
    bed: &mut Bed,
    client: &Client,
    open: &mut JoinSet<Result<()>>,
) -> Result<(Vec<Sample>, Duration)> {
    let deadline = Instant::now() + within;
    let mut last = before;
    let mut confirmed: Option<f64> = None;
    let reads = async {
        loop {
            let poll_started = started.elapsed();
            let page = page_beside(open, client, bed, None).await?;
            let now = spec_state(&page)?;
            last = now;
            if verdict(change, before, now)? && Instant::now() < deadline {
                if change.refused || confirmed == Some(now.generation) {
                    return Ok::<(Vec<Sample>, Duration), anyhow::Error>((page, poll_started));
                }
                // `render_series` reads admissions before the generation, so take a fresh timed
                // scrape once the new generation and `applied` count are already visible.
                confirmed = Some(now.generation);
                bed.all_alive()?;
                continue;
            }
            confirmed = None;
            bed.all_alive()?;
            beside_open(open, sleep(POLL)).await?;
        }
    };
    match timeout(within, reads).await {
        Ok(read) => read,
        Err(_) => {
            let want = if change.refused { "refuse" } else { "apply" };
            bail!(
                "within {} ms the gateway did not {want} `{}` \
                 (generation {} -> {}, applied {} -> {}, rejected {} -> {})",
                within.as_millis(),
                change.file,
                before.generation,
                last.generation,
                before.applied,
                last.applied,
                before.rejected,
                last.rejected
            )
        }
    }
}

fn verdict(change: &SpecChange, before: SpecState, now: SpecState) -> Result<bool> {
    if change.refused {
        if now.applied != before.applied || now.generation != before.generation {
            bail!(
                "the gateway applied `{}`, where the cell expects a refusal \
                 (generation {} -> {}, applied {} -> {})",
                change.file,
                before.generation,
                now.generation,
                before.applied,
                now.applied
            );
        }
        return Ok(now.rejected >= before.rejected + 1.0);
    }
    if now.rejected > before.rejected {
        bail!(
            "the gateway refused `{}` (rejected {} -> {}, generation stays {})",
            change.file,
            before.rejected,
            now.rejected,
            now.generation
        );
    }
    // The engine bumps `applied` after releasing tickets, behind the generation store.
    Ok(now.applied >= before.applied + 1.0 && now.generation >= before.generation + 1.0)
}

fn spec_state(page: &[Sample]) -> Result<SpecState> {
    let empty = BTreeMap::new();
    let applied_labels = BTreeMap::from([("result".to_string(), "applied".to_string())]);
    let rejected_labels = BTreeMap::from([("result".to_string(), "rejected".to_string())]);
    let generation = metrics::sum(page, SPEC_GENERATION, &empty)
        .with_context(|| format!("the metrics page has no sample of {SPEC_GENERATION}"))?;
    let applied = metrics::sum(page, SPEC_APPLY, &applied_labels).with_context(|| {
        format!("the metrics page has no sample of {SPEC_APPLY}{{result=\"applied\"}}")
    })?;
    let rejected = metrics::sum(page, SPEC_APPLY, &rejected_labels).with_context(|| {
        format!("the metrics page has no sample of {SPEC_APPLY}{{result=\"rejected\"}}")
    })?;
    ensure!(
        !generation.is_nan() && !applied.is_nan() && !rejected.is_nan(),
        "the gateway's spec metrics hold NaN"
    );
    Ok(SpecState {
        generation,
        applied,
        rejected,
    })
}

#[cfg(test)]
#[path = "../../tests/unit/script/spec_change/tests.rs"]
mod tests;
