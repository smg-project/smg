//! The connections that live under the rules. A handshake passes the rule
//! once; a connection outlives it. So each connection is listed with its
//! peer's chain, and checked again whenever a new set of files is in use.

use std::{
    collections::HashMap,
    future::pending,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex, PoisonError,
    },
};

use rustls::pki_types::{CertificateDer, UnixTime};
use tokio::sync::watch;

use crate::{
    rule::{Peer, Refusal},
    verify::Rule,
};

struct Entry {
    chain: Vec<CertificateDer<'static>>,
    rule: Arc<Rule>,
    refused: watch::Sender<Option<Refusal>>,
}

/// The live connections of one [`PeerTrust`](crate::PeerTrust).
#[derive(Default)]
pub(crate) struct Registry {
    next: AtomicU64,
    entries: Mutex<HashMap<u64, Entry>>,
}

impl Registry {
    fn entries(&self) -> std::sync::MutexGuard<'_, HashMap<u64, Entry>> {
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn len(&self) -> usize {
        self.entries().len()
    }

    /// Checks every connection against the set in use, and closes those
    /// whose peer no longer passes. Returns how many were checked and how
    /// many of them were closed.
    pub(crate) fn recheck(&self) -> (usize, usize) {
        let now = UnixTime::now();
        let mut entries = self.entries();
        let checked = entries.len();
        entries.retain(|_, entry| {
            let Some((leaf, intermediates)) = entry.chain.split_first() else {
                return false;
            };
            match entry.rule.admit(leaf, intermediates, now) {
                Ok(_) => true,
                Err(refusal) => {
                    entry.refused.send_replace(Some(refusal));
                    false
                }
            }
        });
        (checked, checked - entries.len())
    }
}

/// A connection that lives under the rules, for as long as this is held.
///
/// The side that owns the connection awaits [`Live::refused`] beside the
/// connection's own work, and closes the connection when it resolves.
/// Dropping the value takes the connection off the list.
#[derive(Debug)]
pub struct Live {
    id: u64,
    rule: Arc<Rule>,
    peer: Peer,
    refused: watch::Receiver<Option<Refusal>>,
}

impl Live {
    /// Lists a connection to a peer with `chain` (its certificate first)
    /// under `rule`. The peer is checked once more, after the connection is
    /// on the list: a set that came into use between the handshake and now
    /// either sees the connection there, or is seen here.
    pub(crate) fn list(rule: Arc<Rule>, chain: &[CertificateDer<'_>]) -> Result<Self, Refusal> {
        let chain: Vec<CertificateDer<'static>> = chain
            .iter()
            .map(|certificate| certificate.clone().into_owned())
            .collect();
        let registry = &rule.trust.live;
        let id = registry.next.fetch_add(1, Ordering::Relaxed);
        let (sender, refused) = watch::channel(None);
        registry.entries().insert(
            id,
            Entry {
                chain: chain.clone(),
                rule: Arc::clone(&rule),
                refused: sender,
            },
        );
        let admitted = match chain.split_first() {
            Some((leaf, intermediates)) => rule.admit(leaf, intermediates, UnixTime::now()),
            None => Err(Refusal::NotChained),
        };
        match admitted {
            Ok(peer) => Ok(Self {
                id,
                rule,
                peer,
                refused,
            }),
            Err(refusal) => {
                registry.entries().remove(&id);
                Err(refusal)
            }
        }
    }

    /// The peer, as its certificate names it.
    pub fn peer(&self) -> &Peer {
        &self.peer
    }

    /// The reason the peer no longer passes, once it does not.
    pub fn refusal(&self) -> Option<Refusal> {
        *self.refused.borrow()
    }

    /// Whether the peer still passes, for a reader apart from the
    /// connection: holding the answer keeps no connection on the list.
    pub fn standing(&self) -> Standing {
        Standing(self.refused.clone())
    }

    /// Resolves when the peer no longer passes a set that came into use,
    /// with the reason. It never resolves for a peer that keeps passing.
    pub async fn refused(&self) -> Refusal {
        let mut refused = self.refused.clone();
        let seen = refused.wait_for(Option::is_some).await.map(|seen| *seen);
        match seen {
            Ok(Some(refusal)) => refusal,
            _ => pending().await,
        }
    }
}

/// Whether the peer of a listed connection still passes
/// ([`Live::standing`]). A reload writes the answer while it checks the
/// connections, before it returns: a reader that asks after the reload has
/// the reload's answer, whether or not the connection's owner has closed
/// the connection yet.
#[derive(Debug, Clone)]
pub struct Standing(watch::Receiver<Option<Refusal>>);

impl Standing {
    /// The reason the peer no longer passes, once it does not.
    pub fn refusal(&self) -> Option<Refusal> {
        *self.0.borrow()
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        self.rule.trust.live.entries().remove(&self.id);
    }
}
