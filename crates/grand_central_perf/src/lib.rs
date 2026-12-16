//! `grand-central-perf`: what a decision of Grand Central costs, base against head, by
//! cells that are each a part of a decision's road, run at the table's pool sizes.
//!
//! The harness is a driver. A cell is a line of one of the Grand Central crate's own
//! bench programs (today the engine in process, over a host's worker objects), named
//! in a table that travels with the tree ([`table`]). The harness builds each side's
//! programs ([`programs`]), runs every cell as processes of its own with the two sides
//! interleaved ([`cells`], [`run`]), and judges the head twice: by a gate against the
//! base, and by the speed bar against numbers ([`report`], [`bars`]).
//!
//! # What a cell gives
//!
//! Ids are `<cell>/<workers>/<metric>`.
//!
//! - `user_instructions_per_decision`: the user instructions of the whole process, by
//!   `perf stat`, as the difference of two run lengths over the difference of the
//!   lengths. The setup and the untimed first decisions are in both runs, so they are
//!   not in it. The bench's own loop around a decision is. Where `perf stat` cannot
//!   count, the id is absent.
//! - `allocation_calls_per_decision`: the allocation calls of the callers' threads, as
//!   the program counts them and prints them to four decimals, by the same difference.
//! - `rss_anon_peak_mb`, `hwm_mb`, `rss_file_mb`: the long run's memory, read from
//!   `/proc` while it runs: the whole process, its setup with its decisions.
//!   `rss_anon_kb_per_10k_decisions` is what the longer run's anonymous set holds over
//!   the shorter one's, for 10,000 decisions.
//! - `ns_per_decision`: the long run's own time, its mean over its timed decisions. A
//!   time follows the machine's load: it is reported, and not gated.
//! - beside its control, `user_instructions_added_per_decision`,
//!   `allocation_calls_added_per_decision` and `ns_added_per_decision`: the cell less
//!   the control, on the same side in the same repeat. The speed bar reads the last.
//!
//! # The method
//!
//! The method is the gateway perf crate's, whose library this crate uses for it: one
//! process a run, the sides interleaved (base, head, head, base), middles over the
//! repeats with their spread, and one verdict rule. A gated id regresses only where its
//! change is worse than its threshold and every repeat of the head is worse than every
//! repeat of the base. The gate reads what does not follow the machine's load, the
//! instructions and the allocation calls, and the anonymous memory under a wide
//! threshold. Exit codes: 0; 1 where a gated id regressed or is missing on the head, or
//! a bar is missed; 2 where the run failed or a cell carries a warning. A run that names
//! the metrics it fails on (`--fail-on`) reports the verdicts of the other gates and
//! gives no 1 by them; a metric it names that no gate compares with a base is an error.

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
