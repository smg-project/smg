use std::process::ExitCode;

use smg_grand_central::{service::controller, stages::StageRegistry};

#[cfg(all(not(target_env = "msvc"), not(target_env = "musl")))]
#[global_allocator]
static ALLOCATOR: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

/// A copy of the gateway's allocator settings; a case of this crate holds the copy to the gateway's
/// constant.
#[cfg(all(not(target_env = "msvc"), not(target_env = "musl")))]
const SETTINGS: &[u8; 100] =
    b"background_thread:true,dirty_decay_ms:10000,muzzy_decay_ms:0,narenas:16,oversize_threshold:33554432\0";

/// On Apple targets the allocator compiles no background thread and does not finish its start-up
/// where one is asked.
#[cfg(all(not(target_env = "msvc"), not(target_env = "musl")))]
const SETTINGS_WITHOUT_THREAD: &[u8; 77] = match (SETTINGS.first_chunk(), SETTINGS.last_chunk()) {
    (Some(b"background_thread:true,"), Some(rest)) => rest,
    _ => panic!("the settings do not start with the background thread's entry"),
};

#[cfg(all(not(target_env = "msvc"), not(target_env = "musl")))]
const _: () =
    assert!(SETTINGS.len() == b"background_thread:true,".len() + SETTINGS_WITHOUT_THREAD.len());

/// The symbol the allocator reads its settings from as it starts.
#[cfg(all(
    not(target_env = "msvc"),
    not(target_env = "musl"),
    not(target_vendor = "apple")
))]
#[expect(
    unsafe_code,
    reason = "the allocator reads its settings from this exported symbol; a NUL-terminated byte string nothing in Rust dereferences"
)]
#[export_name = "_rjem_malloc_conf"]
pub static MALLOC_CONF: &[u8; 100] = SETTINGS;

/// The symbol the allocator reads its settings from on an Apple target, with no background thread.
#[cfg(target_vendor = "apple")]
#[expect(
    unsafe_code,
    reason = "the allocator reads its settings from this exported symbol; a NUL-terminated byte string nothing in Rust dereferences"
)]
#[export_name = "_rjem_malloc_conf"]
pub static MALLOC_CONF: &[u8; 77] = SETTINGS_WITHOUT_THREAD;

fn main() -> ExitCode {
    controller::run(StageRegistry::builtin())
}
