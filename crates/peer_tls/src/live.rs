//! The connections that live under the rules. A handshake passes the rule
//! once; a connection outlives it. So each connection is listed with its
//! peer's chain, and checked again whenever a new set of files is in use,
//! and at an interval under that: a certificate runs out of date with no
//! file changed.

use std::{
    collections::HashMap,
    fmt,
    future::{pending, Future},
    io,
    pin::Pin,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex, PoisonError,
    },
    task::{Context, Poll},
};

use rustls::pki_types::{CertificateDer, UnixTime};
use tokio::{
    io::{AsyncRead, AsyncWrite, ReadBuf},
    sync::watch,
};

use crate::{
    rule::{Peer, Refusal},
    verify::Rule,
};

struct Entry {
    chain: Arc<[CertificateDer<'static>]>,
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
        self.recheck_at(UnixTime::now())
    }

    /// [`Self::recheck`] at a time of the caller's.
    ///
    /// The chains are checked with the list unlocked, so a connection that
    /// opens or ends meanwhile does not wait for the signatures of every
    /// other. One that is listed after the copy is not checked here: it
    /// checks itself against the set in use once it is on the list
    /// ([`Live::list`]).
    pub(crate) fn recheck_at(&self, now: UnixTime) -> (usize, usize) {
        let listed: Vec<_> = self
            .entries()
            .iter()
            .map(|(id, entry)| (*id, Arc::clone(&entry.chain), Arc::clone(&entry.rule)))
            .collect();
        let refused: Vec<(u64, Refusal)> = listed
            .iter()
            .filter_map(|(id, chain, rule)| {
                let admitted = match chain.split_first() {
                    Some((leaf, intermediates)) => rule.admit(leaf, intermediates, now).map(drop),
                    None => Err(Refusal::NotChained),
                };
                admitted.err().map(|refusal| (*id, refusal))
            })
            .collect();
        let mut entries = self.entries();
        let mut closed = 0;
        for (id, refusal) in refused {
            // A connection that ended meanwhile is no longer there to close.
            if let Some(entry) = entries.remove(&id) {
                entry.refused.send_replace(Some(refusal));
                closed += 1;
            }
        }
        (listed.len(), closed)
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
        let registry = &rule.trust.live;
        let id = registry.next.fetch_add(1, Ordering::Relaxed);
        let (sender, refused) = watch::channel(None);
        registry.entries().insert(
            id,
            Entry {
                chain: chain
                    .iter()
                    .map(|certificate| certificate.clone().into_owned())
                    .collect(),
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

    /// Resolves when the peer no longer passes, with the reason: a set came
    /// into use that refuses it, or its certificate ran out of date. It
    /// never resolves for a peer that keeps passing.
    pub async fn refused(&self) -> Refusal {
        self.standing().refused().await
    }

    /// `stream`, held to the rules for as long as it lives. Once the peer
    /// passes no more, each read and write of it fails, and a task that
    /// waits in one is woken to find that out. The connection stays on the
    /// list until the stream is dropped.
    ///
    /// It is for a connection whose stream leaves the task that awaits
    /// [`Live::refused`]: an HTTP connection that is upgraded hands its
    /// stream to the task of the upgrade.
    pub fn guard<S>(self, stream: S) -> Guarded<S> {
        let wait = || -> Wait {
            let standing = self.standing();
            Box::pin(async move { standing.refused().await })
        };
        Guarded {
            stream,
            refused: [wait(), wait()],
            live: self,
        }
    }
}

/// A wait for the refusal of a connection's peer.
type Wait = Pin<Box<dyn Future<Output = Refusal> + Send + Sync>>;

/// Which way a poll of a [`Guarded`] stream goes: the place of its wait.
#[derive(Clone, Copy)]
enum Way {
    Read = 0,
    Write = 1,
}

/// A stream of a connection that lives under the rules ([`Live::guard`]).
pub struct Guarded<S> {
    stream: S,
    live: Live,
    /// Each resolves once the peer passes no more: one for the reads, one
    /// for the writes. A read or a write polls its own, so the task that
    /// waits in it is woken by the refusal. The two halves of a stream may
    /// be held by two tasks, and a wait wakes the last task that polled
    /// it: with one wait between them, a write would take the place of a
    /// reader that waits.
    refused: [Wait; 2],
}

impl<S> Guarded<S> {
    /// The connection's place on the list.
    pub fn live(&self) -> &Live {
        &self.live
    }

    /// The stream.
    pub fn get_ref(&self) -> &S {
        &self.stream
    }

    /// The refusal as an I/O error, once the peer passes no more: the kind
    /// is [`io::ErrorKind::ConnectionAborted`], and the [`Refusal`] is the
    /// error inside.
    fn check(&mut self, way: Way, cx: &mut Context<'_>) -> io::Result<()> {
        // A wait resolves once, and the answer is written before it does:
        // it is polled only while there is no answer yet.
        let refusal = match self.live.refusal() {
            Some(refusal) => refusal,
            None => match self.refused[way as usize].as_mut().poll(cx) {
                Poll::Ready(refusal) => refusal,
                Poll::Pending => return Ok(()),
            },
        };
        Err(io::Error::new(io::ErrorKind::ConnectionAborted, refusal))
    }
}

impl<S> fmt::Debug for Guarded<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Guarded")
            .field("live", &self.live)
            .finish_non_exhaustive()
    }
}

impl<S: AsyncRead + Unpin> AsyncRead for Guarded<S> {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        this.check(Way::Read, cx)?;
        Pin::new(&mut this.stream).poll_read(cx, buf)
    }
}

impl<S: AsyncWrite + Unpin> AsyncWrite for Guarded<S> {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let this = self.get_mut();
        this.check(Way::Write, cx)?;
        Pin::new(&mut this.stream).poll_write(cx, buf)
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        this.check(Way::Write, cx)?;
        Pin::new(&mut this.stream).poll_flush(cx)
    }

    /// The close goes through whether or not the peer still passes.
    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().stream).poll_shutdown(cx)
    }

    fn poll_write_vectored(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        let this = self.get_mut();
        this.check(Way::Write, cx)?;
        Pin::new(&mut this.stream).poll_write_vectored(cx, bufs)
    }

    fn is_write_vectored(&self) -> bool {
        self.stream.is_write_vectored()
    }
}

/// Whether the peer of a listed connection still passes
/// ([`Live::standing`]). A reload writes the answer while it checks the
/// connections, before it returns: a reader that asks after the reload has
/// the reload's answer, whether or not the connection's owner has closed
/// the connection yet. The watch's check of the dates writes it the same
/// way.
#[derive(Debug, Clone)]
pub struct Standing(watch::Receiver<Option<Refusal>>);

impl Standing {
    /// The reason the peer no longer passes, once it does not.
    pub fn refusal(&self) -> Option<Refusal> {
        *self.0.borrow()
    }

    /// Resolves when the peer no longer passes, with the reason, as
    /// [`Live::refused`] does. It never resolves for a peer that keeps
    /// passing, nor once the connection is off the list with no refusal.
    pub async fn refused(&self) -> Refusal {
        let mut refused = self.0.clone();
        let seen = refused.wait_for(Option::is_some).await.map(|seen| *seen);
        match seen {
            Ok(Some(refusal)) => refusal,
            _ => pending().await,
        }
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        self.rule.trust.live.entries().remove(&self.id);
    }
}
