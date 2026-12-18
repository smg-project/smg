//! End-to-end cells for the policy spec.
//!
//! A cell starts the real gateway binary in front of mock workers
//! (`crates/mock_worker`), sends it scripted traffic and holds every answer
//! against what the cell expects. A cell is data, kept in one folder:
//!
//! - `spec.yaml`: one small policy spec, the smallest that shows the case;
//! - `cell.yaml`: the workers, the traffic script and the expected answers.
//!
//! The modules follow a cell's life:
//!
//! - [`cell`]: the cell file's words, read and checked before anything starts;
//! - [`bed`]: the programs of one cell, started on free loopback ports and
//!   stopped when the cell ends;
//! - [`script`]: the traffic script, run step by step, and what it saw;
//! - [`expect`]: what was seen, held against the expected answers;
//! - [`suite`]: every cell of a folder, several at once, with one result each.
//!
//! The crate drives programs and re-implements none of them: the gateway
//! decides, the mock workers answer, and the harness reads what both say
//! through the routes they already serve.

// The harness reads files by their device and file number, makes them
// open to their owner alone, and starts Unix programs: elsewhere the
// library, its tests included, is empty.
#![cfg(unix)]

pub mod bed;
pub mod cell;
pub mod coverage;
pub mod documents;
pub mod expect;
mod files;
pub mod http;
pub mod invariants;
pub mod metrics;
pub mod mutants;
pub mod receipts;
pub mod script;
pub mod suite;
pub mod trace;
mod written;
