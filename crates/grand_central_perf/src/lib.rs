//! `grand-central-perf` compares the cost of a Grand Central decision on base and head.
//! Each cell names a bench command in the tree's [`table`]. At each pool size the harness
//! runs one process per run and alternates the order of the sides (base, head, head, base).
//! It reports medians and spread across repeats using the gateway perf library.
//!
//! [`cells::per_decision`] derives costs from pairs of runs. IDs are `<cell>/<workers>/<metric>`.
//!
//! - `user_instructions_per_decision` uses `perf stat` to count user instructions across
//!   the process, including the bench loop. If perf cannot count, this ID is absent.
//!   Valgrind has a separate ID.
//! - `allocation_calls_per_decision` covers the callers' threads.
//! - `rss_anon_peak_mb`, `hwm_mb` and `rss_file_mb` include setup. [`run`] samples the whole
//!   process via `/proc`. `rss_anon_kb_per_10k_decisions` measures growth between runs.
//! - `ns_per_decision` averages the long run's timed decisions. Load affects it, so the
//!   default gates omit it.
//! - [`cells::ADDED`] lists control differences. Default [`bars`] bound `ns_added_per_decision`.
//!
//! Default gates compare instructions, allocation calls and peak anonymous memory against
//! the base, with a wider threshold for memory. A gated ID regresses only if the
//! change is worse than its threshold and every head repeat is worse than every base repeat.
//!
//! Exit codes for `run` and `report` are 0 on success, 2 on error or a cell warning, and
//! 1 for a missed bar, a failed growth bound or a gated ID that regresses or is missing on the head.
//! `--fail-on` limits which gates can cause exit 1. Other verdicts still appear.
//! Each named metric must have a gate comparing it against a base.

#![expect(
    clippy::print_stdout,
    reason = "the driver reports its progress and its tables on the standard stream"
)]

pub mod bars;
pub mod cells;
pub mod programs;
pub mod report;
pub mod run;
pub mod scaling;
pub mod table;
