//! The log of the store's replicated writes, which a standby follows to become the leader's twin.
//!
//! Invariant: **the log is the store's own history.** Every replicated write the store applied
//! is in it, in the order applied, each position under the term the store wrote it under. Who
//! may serve that history to a standby is the fence's judgment
//! ([`Fence::leader_term`](crate::service::elector::Fence::leader_term)), never the log's:
//! - a replica that lost its lease may write its own history a moment longer; the positions it
//!   wrote under its old term are what the rejoin rule finds nobody else holds;
//! - once it follows another leader (an applied event, a snapshot), a write of its own is under
//!   no term: the term it led already named other writes at those positions.
//!
//! The store tells its [`Journal`](crate::store::Journal), inside each write's own critical
//! section, of a membership write with its row ([`Event::Member`]), a status write with the
//! models its row serves and no row ([`Event::Status`]), an applied generation's number
//! ([`Event::Generation`]) and its own take at its position ([`Event::Term`]).
//!
//! The leader journals each changed limit ([`Event::RateLimits`]). A standby journals a term
//! start at the place of a load row an older leader tells it. Every other entry of the store is
//! on one list with what rebuilds it on a standby, which a test of this module checks against
//! the store's own file:
//! - a gateway's own facts return in its hello;
//! - each replica hears the engines' cache events itself;
//! - a decision's writes (pins, lease ends) are not journaled yet: a promoted standby starts
//!   without them.
//!
//! A generation's spec is not the log's to hold: the door that applied it keeps the bytes, and
//! the stream that sends the event joins them.
//!
//! Two readers follow the log: the controller's standby and a watcher of the rows. Both read the
//! watched kinds (membership, status, a term's start), kept in one ring in the one order of
//! positions; the log tells one listener when they grew, once the store that wrote has let its
//! locks go ([`Log::on_watched`]). The log carries no load row.
//!
//! A reader reads from its place with its term: [`Log::holds`] for a place brought from another
//! connection or replica, [`Log::read`] for batches. A standby uses [`Log::adopt`] (an applied
//! event takes the leader's position and term) and [`Log::restart`] (after a snapshot), so a
//! position and its term name one history on every replica that holds them.
//!
//! A write never waits on a reader: a reader whose place the log let go is told
//! ([`LogPositionLost`]) and starts again from a cut
//! ([`StoreCheckpoint`](crate::store::StoreCheckpoint): the rows and the log's place, as one).

#[cfg(test)]
#[path = "../../../tests/unit/service/replication/entries.rs"]
mod entries;
mod log;
#[cfg(test)]
#[path = "../../../tests/unit/service/replication/tests.rs"]
mod tests;

pub use log::{AdoptionGuard, Entry, Event, Log, LogPositionLost, NotLeading, ReadStamp};
