//! `grand-central-perf` compares the cost of a Grand Central decision on base and head.
//! The benchmark workflow reads the exit codes of `run` and `report`: 0 passes, 1 is a verdict
//! against the head (a gate, growth bound or bar fails), 2 is an error or a cell warning.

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
