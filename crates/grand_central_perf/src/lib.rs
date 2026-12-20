//! `grand-central-perf` compares the cost of a Grand Central decision on base and head.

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
