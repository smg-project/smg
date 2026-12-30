//! The spec store's place on targets other than Linux and macOS: it has no value of [`SpecStore`],
//! so no call below ever runs.

use std::{io, time::SystemTime};

use super::Format;

/// What a look says of a path that leads to no regular file, as the store's
/// own module words it: the watch of a host's spec file reads it here.
#[cfg(feature = "in-process")]
pub(crate) const NOT_A_FILE: &str = "the path leads to no regular file";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Persisted {
    pub(crate) generation: u64,
    pub(crate) format: Format,
}

pub(crate) enum SpecStore {}

impl SpecStore {
    pub(super) fn find_generation(&self, _: u64) -> Option<Persisted> {
        match *self {}
    }

    pub(super) fn retains(&self, _: Persisted) -> bool {
        match *self {}
    }

    pub(crate) fn read(&self, _: Persisted) -> io::Result<Vec<u8>> {
        match *self {}
    }

    pub(crate) fn written(&self, _: Persisted) -> io::Result<SystemTime> {
        match *self {}
    }

    pub(crate) fn persist(&mut self, _: Persisted, _: &[u8]) -> io::Result<()> {
        match *self {}
    }

    pub(crate) fn forget(&mut self) -> io::Result<()> {
        match *self {}
    }

    pub(crate) fn prune(&mut self) -> Vec<(u64, io::Result<()>)> {
        match *self {}
    }
}
