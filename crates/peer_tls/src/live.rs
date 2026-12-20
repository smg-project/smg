//! A handshake passes the rule once; a connection outlives it. So each connection is listed with
//! its peer's chain and checked again whenever a new set of files is in use, and at an interval. A
//! peer that is refused closes its connection at once; a connection whose certificate is no longer
//! current is retired, and closed at the end of [`RETIRE_GRACE`].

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
    time::Duration,
};

use rustls::{
    pki_types::{CertificateDer, UnixTime},
    sign::CertifiedKey,
};
use tokio::{
    io::{AsyncRead, AsyncWrite, ReadBuf},
    sync::watch,
};

use crate::{
    rule::{in_date_until, Peer, Refusal},
    verify::Rule,
};

/// How long a retired connection may stay open: the time its calls in flight have to finish.
pub const RETIRE_GRACE: Duration = Duration::from_secs(180);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Passing,
    Retired(Retired),
    Refused(Refusal),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Retired {
    /// This side dialled it and holds another certificate by now; its peer passes still.
    Renewed,
    OutOfDate,
}

struct Entry {
    chain: Arc<[CertificateDer<'static>]>,
    rule: Arc<Rule>,
    presented: Option<Arc<CertifiedKey>>,
    /// When a check first found the peer's certificate out of date, in seconds of Unix time.
    out_of_date_since: Option<u64>,
    state: watch::Sender<State>,
}

impl Entry {
    fn retire(&self, why: Retired) -> bool {
        let mut retired = false;
        self.state.send_if_modified(|state| match *state {
            State::Passing => {
                *state = State::Retired(why);
                retired = true;
                true
            }
            State::Retired(Retired::Renewed) if why == Retired::OutOfDate => {
                *state = State::Retired(why);
                true
            }
            State::Retired(_) | State::Refused(_) => false,
        });
        retired
    }
}

fn presents_another(
    presented: Option<&Arc<CertifiedKey>>,
    own: Option<&Arc<CertifiedKey>>,
) -> bool {
    match (presented, own) {
        (Some(presented), Some(own)) => presented.cert != own.cert,
        // An accepted connection, or files that do not read: the peer is refused then, which closes
        // the connection.
        _ => false,
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Rechecked {
    pub(crate) checked: usize,
    pub(crate) retired: usize,
    pub(crate) closed: usize,
}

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

    pub(crate) fn recheck(&self, own: Option<&Arc<CertifiedKey>>) -> Rechecked {
        self.recheck_at(UnixTime::now(), own)
    }

    /// The chains are checked with the list unlocked, so a connection that opens or ends meanwhile
    /// does not wait; one listed after the copy checks itself ([`Live::list`]). A peer whose
    /// certificate ran out of date is retired, not refused: one that renews in time holds another
    /// by now.
    pub(crate) fn recheck_at(&self, now: UnixTime, own: Option<&Arc<CertifiedKey>>) -> Rechecked {
        let listed: Vec<_> = self
            .entries()
            .iter()
            .map(|(id, entry)| (*id, Arc::clone(&entry.chain), Arc::clone(&entry.rule)))
            .collect();
        let judged: Vec<(u64, Result<(), Refusal>)> = listed
            .iter()
            .map(|(id, chain, rule)| {
                let admitted = match chain.split_first() {
                    Some((leaf, intermediates)) => rule
                        .admit(leaf, intermediates, now)
                        .map(drop)
                        .map_err(|refusal| match refusal {
                            // The dates are the rule's first check, so a certificate out of date
                            // was not asked the lists. A list that refuses it has no grace.
                            Refusal::NotInDate => {
                                rule.refused_by_a_list(leaf).unwrap_or(Refusal::NotInDate)
                            }
                            other => other,
                        }),
                    None => Err(Refusal::NotChained),
                };
                (*id, admitted)
            })
            .collect();
        let mut entries = self.entries();
        let mut rechecked = Rechecked {
            checked: listed.len(),
            ..Rechecked::default()
        };
        for (id, admitted) in judged {
            let Some(entry) = entries.get_mut(&id) else {
                continue;
            };
            let refusal = match admitted {
                Ok(()) => {
                    entry.out_of_date_since = None;
                    if presents_another(entry.presented.as_ref(), own)
                        && entry.retire(Retired::Renewed)
                    {
                        rechecked.retired += 1;
                    }
                    continue;
                }
                Err(Refusal::NotInDate) => {
                    let since = *entry.out_of_date_since.get_or_insert(now.as_secs());
                    if now.as_secs().saturating_sub(since) < RETIRE_GRACE.as_secs() {
                        if entry.retire(Retired::OutOfDate) {
                            rechecked.retired += 1;
                        }
                        continue;
                    }
                    Refusal::NotInDate
                }
                Err(refusal) => refusal,
            };
            if let Some(entry) = entries.remove(&id) {
                entry.state.send_replace(State::Refused(refusal));
                rechecked.closed += 1;
            }
        }
        rechecked
    }
}

/// A connection that lives under the rules, for as long as this is held. Its owner awaits
/// [`Live::refused`] beside the connection's own work and closes the connection when it resolves;
/// one that can open another connection also awaits [`Live::retired`].
#[derive(Debug)]
pub struct Live {
    id: u64,
    rule: Arc<Rule>,
    peer: Peer,
    state: watch::Receiver<State>,
    /// The last moment the certificate this side showed is in date, on a connection it dialled.
    presented_until: Option<UnixTime>,
}

impl Live {
    /// The peer is checked once more after the connection is on the list: a set that came into use
    /// between the handshake and now either sees the connection there, or is seen here. `presented`
    /// is the certificate this side showed on a connection it dialled, `None` on one it accepted.
    pub(crate) fn list(
        rule: Arc<Rule>,
        chain: &[CertificateDer<'_>],
        presented: Option<Arc<CertifiedKey>>,
    ) -> Result<Self, Refusal> {
        let registry = &rule.trust.live;
        let id = registry.next.fetch_add(1, Ordering::Relaxed);
        let (sender, state) = watch::channel(State::Passing);
        registry.entries().insert(
            id,
            Entry {
                chain: chain
                    .iter()
                    .map(|certificate| certificate.clone().into_owned())
                    .collect(),
                rule: Arc::clone(&rule),
                presented: presented.clone(),
                out_of_date_since: None,
                state: sender,
            },
        );
        let admitted = match chain.split_first() {
            Some((leaf, intermediates)) => rule.admit(leaf, intermediates, UnixTime::now()),
            None => Err(Refusal::NotChained),
        };
        match admitted {
            Ok(peer) => {
                if presents_another(presented.as_ref(), rule.trust.identity().as_ref()) {
                    if let Some(entry) = registry.entries().get(&id) {
                        entry.retire(Retired::Renewed);
                    }
                }
                let presented_until = presented
                    .as_ref()
                    .and_then(|presented| presented.cert.first())
                    .and_then(in_date_until);
                Ok(Self {
                    id,
                    rule,
                    peer,
                    state,
                    presented_until,
                })
            }
            Err(refusal) => {
                registry.entries().remove(&id);
                Err(refusal)
            }
        }
    }

    pub fn peer(&self) -> &Peer {
        &self.peer
    }

    pub fn refusal(&self) -> Option<Refusal> {
        self.standing().refusal()
    }

    pub fn is_retired(&self) -> bool {
        self.standing().is_retired()
    }

    /// For a reader apart from the connection: holding the answer keeps no connection on the list.
    pub fn standing(&self) -> Standing {
        Standing {
            state: self.state.clone(),
            presented_until: self.presented_until,
        }
    }

    /// Resolves with the reason when the peer no longer passes: a set came into use that refuses
    /// it, or its certificate ran out of date and the connection outlived [`RETIRE_GRACE`].
    pub async fn refused(&self) -> Refusal {
        self.standing().refused().await
    }

    pub async fn retired(&self) {
        self.standing().retired().await;
    }

    /// `stream`, held to the rules for as long as it lives: once the peer passes no more, each read
    /// and write of it fails, and a task that waits in one is woken. For a connection whose stream
    /// leaves the task that awaits [`Live::refused`], as an upgraded HTTP connection's does.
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

type Wait = Pin<Box<dyn Future<Output = Refusal> + Send + Sync>>;

#[derive(Clone, Copy)]
enum Way {
    Read = 0,
    Write = 1,
}

pub struct Guarded<S> {
    stream: S,
    live: Live,
    /// One wait for the reads and one for the writes; each resolves once the peer passes no more.
    /// The two halves of a stream may be held by two tasks, and a wait wakes the last task that
    /// polled it: with one wait between them, a write would take the place of a reader that waits.
    refused: [Wait; 2],
}

impl<S> Guarded<S> {
    pub fn live(&self) -> &Live {
        &self.live
    }

    pub fn get_ref(&self) -> &S {
        &self.stream
    }

    /// The kind is [`io::ErrorKind::ConnectionAborted`], and the [`Refusal`] is the error inside.
    fn check(&mut self, way: Way, cx: &mut Context<'_>) -> io::Result<()> {
        // A wait resolves once, and the answer is written before it does: it is polled only while
        // there is no answer yet.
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

/// A reload and the watch's check of the dates write the answer before they return: a reader that
/// asks afterwards has it, whether or not the connection's owner has acted yet.
#[derive(Debug, Clone)]
pub struct Standing {
    state: watch::Receiver<State>,
    presented_until: Option<UnixTime>,
}

impl Standing {
    pub fn refusal(&self) -> Option<Refusal> {
        match *self.state.borrow() {
            State::Refused(refusal) => Some(refusal),
            State::Passing | State::Retired(_) => None,
        }
    }

    pub fn is_retired(&self) -> bool {
        *self.state.borrow() != State::Passing
    }

    /// Whether the connection is retired for this side's own new certificate and nothing else: the
    /// peer serves it until the certificate it was opened with ends, so its owner may keep to it
    /// while a dial under the new one fails. The clock is asked here.
    pub fn is_retired_for_renewal_alone(&self) -> bool {
        self.is_retired_for_renewal_alone_at(UnixTime::now())
    }

    pub(crate) fn is_retired_for_renewal_alone_at(&self, now: UnixTime) -> bool {
        *self.state.borrow() == State::Retired(Retired::Renewed)
            && self
                .presented_until
                .is_none_or(|until| now.as_secs() <= until.as_secs())
    }

    /// As [`Live::refused`]; nor does it resolve once the connection is off the list.
    pub async fn refused(&self) -> Refusal {
        let mut state = self.state.clone();
        let seen = state
            .wait_for(|state| matches!(state, State::Refused(_)))
            .await
            .map(|seen| *seen);
        match seen {
            Ok(State::Refused(refusal)) => refusal,
            _ => pending().await,
        }
    }

    pub async fn retired(&self) {
        let mut state = self.state.clone();
        if state
            .wait_for(|state| *state != State::Passing)
            .await
            .is_err()
        {
            pending::<()>().await;
        }
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        self.rule.trust.live.entries().remove(&self.id);
    }
}
