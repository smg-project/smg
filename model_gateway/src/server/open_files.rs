//! The limit on the files the gateway may have open, each connection being one.

use rustix::process::{getrlimit, setrlimit, Resource, Rlimit};
use tracing::{info, warn};

/// No higher, because the programs the gateway starts inherit the limit, and some walk every file
/// number under it.
const MOST_OPEN_FILES: u64 = 1 << 20;

/// Raises the soft limit on open files to the hard one. The usual 1,024 is there for programs that
/// call `select()`, which the gateway does not.
pub(super) fn raise_open_file_limit() {
    let limit = getrlimit(Resource::Nofile);
    let Some(raised) = raised(limit) else {
        return;
    };
    let (from, to) = (limit.current, raised.current);
    match setrlimit(Resource::Nofile, raised) {
        Ok(()) => info!(from, to, "Open file limit raised"),
        Err(error) => warn!(limit = from, %error, "Open file limit not raised"),
    }
}

/// The limit to set in place of `limit`, if that is higher. No number means no limit.
fn raised(limit: Rlimit) -> Option<Rlimit> {
    let target = limit
        .maximum
        .map_or(MOST_OPEN_FILES, |hard| hard.min(MOST_OPEN_FILES));
    limit
        .current
        .is_some_and(|soft| soft < target)
        .then_some(Rlimit {
            current: Some(target),
            maximum: limit.maximum,
        })
}

#[cfg(test)]
#[path = "../../tests/unit/server/open_files/tests.rs"]
mod tests;
