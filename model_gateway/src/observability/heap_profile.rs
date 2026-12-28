//! Operator-triggered jemalloc heap profile; needs the `jemalloc-profiling` feature and `prof:true`
//! at start, other builds answer 501.

use std::path::{Path, PathBuf};

use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use metrics::{counter, describe_counter};
use serde::Serialize;
use smg_external_router::error;

/// Whether this binary's allocator can write a profile.
pub const BUILT: bool = cfg!(all(
    feature = "jemalloc-profiling",
    not(target_env = "msvc"),
    not(target_env = "musl")
));

/// What a dump request came to.
#[derive(Debug, PartialEq, Eq)]
pub enum HeapProfile {
    /// The profile is at `path`; `prof_active` is jemalloc's sampling state
    /// at the dump (a profile taken while sampling is off holds nothing).
    Dumped { path: PathBuf, prof_active: bool },
    /// The binary was built without the `jemalloc-profiling` feature.
    NotBuilt,
    /// `--jemalloc-prof-dir` is not set.
    NoDirectory,
    /// jemalloc runs without profiling: the process did not start with
    /// `prof:true` in `_RJEM_MALLOC_CONF`.
    Inactive,
    /// The directory could not be made or jemalloc refused the dump.
    Failed(String),
}

#[derive(Serialize)]
struct DumpedBody<'a> {
    path: &'a Path,
    prof_active: bool,
}

impl IntoResponse for HeapProfile {
    fn into_response(self) -> Response {
        match self {
            Self::Dumped { path, prof_active } => Json(DumpedBody {
                path: &path,
                prof_active,
            })
            .into_response(),
            Self::NotBuilt => error::not_implemented(
                "heap_profile_not_built",
                "this gateway was built without the jemalloc-profiling feature; a build with \
                 `--features jemalloc-profiling` writes heap profiles",
            ),
            Self::NoDirectory => error::not_found(
                "heap_profile_dir_not_configured",
                "no directory for heap profiles: start the gateway with --jemalloc-prof-dir <dir>",
            ),
            Self::Inactive => error::create_error(
                StatusCode::CONFLICT,
                "heap_profile_inactive",
                "jemalloc profiling is off in this process: start it with \
                 _RJEM_MALLOC_CONF=prof:true,prof_active:true,lg_prof_sample:19",
            ),
            Self::Failed(reason) => error::internal_error("heap_profile_dump_failed", reason),
        }
    }
}

/// Write a heap profile into `dir`, blocking the thread, and count each attempt that reaches
/// jemalloc.
pub fn dump(dir: Option<&Path>) -> HeapProfile {
    if !BUILT {
        return HeapProfile::NotBuilt;
    }
    let Some(dir) = dir else {
        return HeapProfile::NoDirectory;
    };
    let outcome = jemalloc::dump(dir);
    let result = if matches!(outcome, HeapProfile::Dumped { .. }) {
        "ok"
    } else {
        "error"
    };
    counter!("smg_allocator_prof_dumps_total", "outcome" => result).increment(1);
    outcome
}

/// Runs off the async runtime: jemalloc writes the whole profile before it returns.
pub async fn dump_blocking(dir: Option<String>) -> HeapProfile {
    tokio::task::spawn_blocking(move || dump(dir.as_deref().map(Path::new)))
        .await
        .unwrap_or_else(|join| HeapProfile::Failed(format!("dump task: {join}")))
}

/// Call once the recorder is installed.
pub fn init_series() {
    if !BUILT {
        return;
    }
    describe_counter!(
        "smg_allocator_prof_dumps_total",
        "Heap profile dumps asked of POST /heap_profile, by outcome (ok, error)"
    );
    for outcome in ["ok", "error"] {
        counter!("smg_allocator_prof_dumps_total", "outcome" => outcome).absolute(0);
    }
}

#[cfg(all(
    feature = "jemalloc-profiling",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
mod jemalloc {
    use std::{
        ffi::CString,
        path::Path,
        sync::atomic::{AtomicU64, Ordering},
    };

    use tikv_jemalloc_ctl::{profiling, raw};

    use super::HeapProfile;

    #[expect(
        unsafe_code,
        reason = "mallctl keys without a safe wrapper: the string behind the written pointer outlives the call and the read is bool-sized"
    )]
    pub(super) fn dump(dir: &Path) -> HeapProfile {
        match profiling::prof::read() {
            Ok(true) => {}
            Ok(false) => return HeapProfile::Inactive,
            Err(error) => return HeapProfile::Failed(format!("opt.prof: {error}")),
        }
        if let Err(error) = std::fs::create_dir_all(dir) {
            return HeapProfile::Failed(format!("{}: {error}", dir.display()));
        }
        // The per-process sequence number makes two dumps in the same second two files.
        static SEQUENCE: AtomicU64 = AtomicU64::new(0);
        let path = dir.join(format!(
            "smg-heap-{}-{}-{}.heap",
            chrono::Utc::now().format("%Y%m%dT%H%M%SZ"),
            std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        let Ok(c_path) = CString::new(path.as_os_str().as_encoded_bytes()) else {
            return HeapProfile::Failed(format!("{}: interior NUL", path.display()));
        };
        // SAFETY: `prof.dump` takes a `const char *`; `c_path` outlives the call.
        if let Err(error) = unsafe { raw::write(b"prof.dump\0", c_path.as_ptr()) } {
            return HeapProfile::Failed(format!("prof.dump: {error}"));
        }
        // SAFETY: `prof.active` is a bool-sized read.
        let prof_active = unsafe { raw::read::<bool>(b"prof.active\0") }.unwrap_or(false);
        HeapProfile::Dumped { path, prof_active }
    }
}

#[cfg(not(all(
    feature = "jemalloc-profiling",
    not(target_env = "msvc"),
    not(target_env = "musl")
)))]
mod jemalloc {
    use std::path::Path;

    use super::HeapProfile;

    pub(super) fn dump(_dir: &Path) -> HeapProfile {
        HeapProfile::NotBuilt
    }
}

#[cfg(test)]
#[path = "../../tests/unit/observability/heap_profile/tests.rs"]
mod tests;
