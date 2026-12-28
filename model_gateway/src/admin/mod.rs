//! The control plane's typed documents, held in force with a revision and ETag and replaced only
//! against the ETag the writer read.

pub mod document;
pub(crate) mod json;
pub(crate) mod params;
pub mod worker_drains;
pub mod worker_service;
