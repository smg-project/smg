//! End-to-end cells for the policy spec.

// The harness reads files by device and file number, makes them open to their owner alone, and
// starts Unix programs, so elsewhere the library is empty.
#![cfg(unix)]

pub mod bed;
pub mod cell;
pub mod coverage;
pub mod documents;
pub mod expect;
pub mod faults;
mod files;
pub mod http;
pub mod invariants;
pub mod metrics;
pub mod mutants;
pub mod receipts;
pub mod script;
pub mod streams;
pub mod suite;
pub mod trace;
mod written;
