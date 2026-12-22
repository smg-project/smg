//! An example policy plugin for Grand Central: a filter, a scorer and a picker in one WebAssembly
//! component of the `smg:policy` record world.

wit_bindgen::generate!({
    path: "../../../crates/grand_central/contracts/smg-policy.wit",
    world: "policy",
});

use std::sync::atomic::{AtomicU32, Ordering};

use exports::smg::policy::plugin::{
    Candidate, Decline, Guest, GuestDecision, LifecycleEvent, Pool, Request, ScoreAnswer,
};
use smg::policy::{host, types::Health};

static SESSION_BONUS_MILLIS: AtomicU32 = AtomicU32::new(200);

const COMPLETED: u32 = 0;

/// The host's log levels: 0 error, 1 warn, 2 info, 3 debug, 4 trace.
const INFO: u8 = 2;

struct Plugin;

impl Guest for Plugin {
    type Decision = Decision;

    fn init(config: Vec<u8>) -> Result<(), String> {
        match config.as_slice() {
            [] => {}
            [percent @ 0..=100] => {
                SESSION_BONUS_MILLIS.store(u32::from(*percent) * 10, Ordering::Relaxed);
                host::log(INFO, &format!("session bonus {percent}%"));
            }
            [percent] => {
                return Err(format!(
                    "the session bonus is 0 to 100 percent, got {percent}"
                ))
            }
            _ => {
                return Err(format!(
                    "the configuration is one byte, got {}",
                    config.len()
                ))
            }
        }
        Ok(())
    }

    fn observe(event: LifecycleEvent) {
        if let LifecycleEvent::Completed(_) = event {
            host::counter(COMPLETED, 1);
        }
    }
}

struct Decision {
    rows: Vec<Row>,
}

struct Row {
    usable: bool,
    in_flight: u32,
    session_hit: bool,
}

impl GuestDecision for Decision {
    fn new(_req: Request, cands: Vec<Candidate>, _pool: Pool) -> Self {
        let rows = cands
            .iter()
            .map(|candidate| Row {
                usable: candidate.health == Health::HEALTHY && candidate.has_capacity,
                in_flight: candidate.in_flight,
                session_hit: candidate.session_hit,
            })
            .collect();
        Self { rows }
    }

    fn filter(&self) -> Result<Vec<u32>, Decline> {
        let kept: Vec<u32> = self
            .rows
            .iter()
            .enumerate()
            .filter(|(_, row)| row.usable)
            .map(|(position, _)| position as u32)
            .collect();
        Ok(kept)
    }

    fn score(&self) -> Result<ScoreAnswer, Decline> {
        let bonus = SESSION_BONUS_MILLIS.load(Ordering::Relaxed) as f32 / 1000.0;
        let scores = self
            .rows
            .iter()
            .map(|row| {
                let idle = 1.0 / (1.0 + row.in_flight as f32);
                let held = if row.session_hit { bonus } else { 0.0 };
                (idle + held) / (1.0 + bonus)
            })
            .collect();
        Ok(ScoreAnswer {
            scores,
            tie_band: None,
        })
    }

    /// The host passes the combined scores back, and a row the filters removed carries a score
    /// below zero, so the highest score is a surviving row's.
    fn pick(&self, scores: Vec<f32>) -> Result<Option<u32>, Decline> {
        let mut best: Option<(u32, f32)> = None;
        for (position, score) in scores.iter().enumerate() {
            if best.is_none_or(|(_, top)| *score > top) {
                best = Some((position as u32, *score));
            }
        }
        Ok(best.map(|(position, _)| position))
    }
}

export!(Plugin);
