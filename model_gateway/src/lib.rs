//! The model gateway: the library behind the `smg` binary, its Python bindings, and its integration
//! tests.

pub mod admin;
pub mod app_context;
mod cli;
pub mod config;
mod discovery_host;
pub mod endpoints;
pub mod engine_host;
#[cfg(feature = "gateway-api")]
pub mod gateway_api;
pub mod kv_events;
pub mod mesh;
pub mod middleware;
pub mod observability;
pub mod policies;
pub mod rate_limit;
pub mod rayon_pool;
pub mod rl_adapter;
pub mod routers;
pub mod secrets;
pub mod server;
pub(crate) mod sync_barrier;
pub mod tenant;
/// Test-only TLS certificate generator for unit and integration tests (re-exported by
/// `smg_test_harness::test_certs`).
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod test_certs;
pub mod version;
pub mod wasm;
pub mod worker_tls_reload;
pub mod workflow;

#[cfg(all(not(target_env = "msvc"), not(target_env = "musl")))]
#[doc(hidden)]
pub use tikv_jemallocator::Jemalloc as __StockAllocator;

/// Write this once at the binary's root; the expansion exports the options under an unsafe
/// attribute, so a crate that forbids unsafe code cannot take the macro.
#[macro_export]
macro_rules! stock_allocator {
    () => {
        #[cfg(all(not(target_env = "msvc"), not(target_env = "musl")))]
        const _: () = {
            #[global_allocator]
            static GLOBAL_ALLOCATOR: $crate::__StockAllocator = $crate::__StockAllocator;

            #[expect(
                unsafe_code,
                reason = "the allocator reads this NUL-terminated options string by its exported name"
            )]
            #[unsafe(export_name = "_rjem_malloc_conf")]
            static MALLOC_CONF: &[u8; 100] = $crate::observability::metrics::SERVER_MALLOC_CONF;
        };
    };
}

/// Runs the gateway from the process's command-line arguments.
///
/// The argument parser exits the process after printing help or rejecting
/// arguments. A binary that wants the stock allocator declares it at its
/// root, in one line:
///
/// ```no_run
/// smg::stock_allocator!();
///
/// fn main() -> Result<std::process::ExitCode, Box<dyn std::error::Error>> {
///     smg::main_from_args()
/// }
/// ```
///
/// The gateway finds out which allocator serves the process: one
/// allocation, with the allocator's own count of the thread's bytes read
/// before and after. On the stock allocator it publishes the allocator's
/// statistics. On another one this call says so once on stderr, and the
/// statistics are off. A binary that declares no allocator runs on Rust's
/// default, the system allocator, and the stock build does not. The check
/// needs the `jemalloc-stats` feature, which is on by default.
///
/// The call builds its own runtime and blocks its thread until the server
/// stops, so it must not be made from async code. A call that served has
/// closed the process's logging and tracing when it returns. A version
/// flag answers and returns before either starts.
/// A host whose process goes on after the server calls
/// [`server::startup_with`] instead.
pub fn main_from_args() -> Result<std::process::ExitCode, Box<dyn std::error::Error>> {
    main_with(server::Extensions::default())
}

/// [`main_from_args`] with the host's extensions.
pub fn main_with(
    extensions: server::Extensions,
) -> Result<std::process::ExitCode, Box<dyn std::error::Error>> {
    #[cfg(all(
        feature = "jemalloc-stats",
        not(target_env = "msvc"),
        not(target_env = "musl")
    ))]
    if !observability::metrics::jemalloc_is_global() {
        use std::{io::Write, sync::Once};

        static WARN: Once = Once::new();
        WARN.call_once(|| {
            let _ = writeln!(
                std::io::stderr(),
                "warning: this process does not run on the stock allocator, so allocator statistics are off. A binary takes it with smg::stock_allocator!() at its root. See smg::main_from_args."
            );
        });
    }
    cli::main_from_args(extensions)
}

/// Build `routing` with [`config::RouterConfigBuilder::build_routing`], which reads no file, as
/// the binary does. Returns whether the answer is a success, the binary's zero exit.
pub fn print_policy_spec(routing: config::ConfigResult<config::RouterConfig>) -> bool {
    cli::print_policy_spec(&cli::configure::PolicySpecPrint::of(routing))
}

/// Answers `--check-policy-spec` for a host that builds its own configuration, as
/// [`main_from_args`] answers it.
pub fn check_policy_spec(
    config: &server::ServerConfig,
    extensions: server::Extensions,
) -> Result<(), String> {
    cli::check_policy_spec(config, extensions)
}

// Tests read this allocator's per-thread counters (`bytes_allocated_during` in `routers::grpc`).
#[cfg(all(test, not(target_env = "msvc"), not(target_env = "musl")))]
#[global_allocator]
static TEST_ALLOCATOR: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;
