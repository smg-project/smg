//! The standalone Grand Central: its server, protocol and clients, leader election, replication to
//! standbys and the load monitor over its workers.

#[cfg(feature = "follower")]
pub mod client;
#[cfg(feature = "controller")]
pub mod controller;
pub mod elector;
#[cfg(feature = "protocol")]
pub mod proto;
#[cfg(feature = "protocol")]
pub mod protocol;
pub mod replication;
#[cfg(feature = "follower")]
pub mod watcher;
#[cfg(feature = "follower")]
pub mod worker_follower;
/// [`worker_follower`] under its keeper's name. The two paths are one module:
/// the older path stays readable for one release.
#[cfg(feature = "follower")]
pub use self::worker_follower as link_keeper;

#[cfg(any(feature = "controller", feature = "follower"))]
fn with_sources(error: &dyn std::error::Error) -> String {
    let mut line = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        line.push_str(": ");
        line.push_str(&cause.to_string());
        source = cause.source();
    }
    line
}
