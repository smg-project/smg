//! The connections that live under the rules. A handshake passes the rule
//! once; a connection outlives it. So each connection is listed with its
//! peer's chain, and checked again whenever a new set of files is in use,
//! and at an interval under that: a certificate runs out of date with no
//! file changed.
//!
//! A check ends one of three ways for a connection. Its peer passes. Its
//! peer is refused, by a list, a root or a name: the connection is closed
//! at once. Or the connection is retired: a certificate it was opened with
//! is no longer the one its side holds. A peer that renews its certificate
//! in time holds a new one by then, which only a new handshake can show.
//! So a retired connection takes no new work where its owner can open
//! another, finishes what it has in flight, and is closed at the end of
//! [`RETIRE_GRACE`] if it is still open.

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

/// How long a retired connection may stay open: the time its calls in
/// flight have to finish. A connection whose peer's certificate ran out of
/// date is closed at the first check this long after the check that found
/// it so.
pub const RETIRE_GRACE: Duration = Duration::from_secs(180);

/// How a listed connection stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// Its peer passes, and both sides hold the certificates it was opened
    /// with.
    Passing,
    /// It is retired: it takes no new work, and finishes what it has.
    Retired(Retired),
    /// Its peer is refused: it is closed.
    Refused(Refusal),
}

/// Why a connection is retired.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Retired {
    /// This side dialled it and holds another certificate by now, and
    /// nothing else: its peer passes still, with the certificate it showed.
    Renewed,
    /// Its peer's certificate ran out of date.
    OutOfDate,
}

struct Entry {
    chain: Arc<[CertificateDer<'static>]>,
    rule: Arc<Rule>,
    /// The certificate this side presented, on a connection it dialled.
    presented: Option<Arc<CertifiedKey>>,
    /// The time of the check that first found the peer's certificate out
    /// of date, in seconds of the Unix time.
    out_of_date_since: Option<u64>,
    state: watch::Sender<State>,
}

impl Entry {
    /// Retires the connection for `why`, unless it is retired already.
    /// Returns whether it did. A connection retired for this side's new
    /// certificate whose peer's then runs out of date is retired for that
    /// from there on, and is not counted a second time.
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

/// Whether a connection that presented `presented` shows another
/// certificate than the one this side holds now, `own`.
fn presents_another(
    presented: Option<&Arc<CertifiedKey>>,
    own: Option<&Arc<CertifiedKey>>,
) -> bool {
    match (presented, own) {
        (Some(presented), Some(own)) => presented.cert != own.cert,
        // An accepted connection, or files that do not read: the peer is
        // refused then, which closes the connection.
        _ => false,
    }
}

/// What one check of the live connections did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Rechecked {
    /// The connections that were live.
    pub(crate) checked: usize,
    /// Those the check retired.
    pub(crate) retired: usize,
    /// Those whose peer no longer passes, now closed.
    pub(crate) closed: usize,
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

    /// Checks every connection against the set in use: closes those whose
    /// peer no longer passes, and retires those opened with a certificate
    /// that is no longer the one its side holds.
    pub(crate) fn recheck(&self, own: Option<&Arc<CertifiedKey>>) -> Rechecked {
        self.recheck_at(UnixTime::now(), own)
    }

    /// [`Self::recheck`] at a time of the caller's. `own` is the
    /// certificate this side holds now.
    ///
    /// The chains are checked with the list unlocked, so a connection that
    /// opens or ends meanwhile does not wait for the signatures of every
    /// other. One that is listed after the copy is not checked here: it
    /// checks itself against the set in use once it is on the list
    /// ([`Live::list`]).
    ///
    /// A peer whose certificate ran out of date is not refused at once:
    /// one that renews in time holds another certificate by now. Its
    /// connection is retired, and closed at the first check
    /// [`RETIRE_GRACE`] later, should it still be open. A list that
    /// refuses that certificate closes the connection at once all the
    /// same: the grace is for its dates alone. A connection this
    /// side dialled is retired too once this side holds another
    /// certificate than it presented: the peer would come to close it when
    /// the old one runs out.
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
                            // The dates are the rule's first check, so a
                            // certificate out of date was not asked the
                            // lists. A list that refuses it is no matter
                            // of dates, and has no grace.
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
            // A connection that ended meanwhile is no longer there.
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

/// A connection that lives under the rules, for as long as this is held.
///
/// The side that owns the connection awaits [`Live::refused`] beside the
/// connection's own work, and closes the connection when it resolves. An
/// owner that can open another connection, or tell its peer to, also
/// awaits [`Live::retired`], and gives the connection no new work from
/// then on. Dropping the value takes the connection off the list.
#[derive(Debug)]
pub struct Live {
    id: u64,
    rule: Arc<Rule>,
    peer: Peer,
    state: watch::Receiver<State>,
    /// The last moment the certificate this side showed is in date, on a
    /// connection it dialled.
    presented_until: Option<UnixTime>,
}

impl Live {
    /// Lists a connection to a peer with `chain` (its certificate first)
    /// under `rule`. The peer is checked once more, after the connection is
    /// on the list: a set that came into use between the handshake and now
    /// either sees the connection there, or is seen here.
    ///
    /// `presented` is the certificate this side showed, on a connection it
    /// dialled, and `None` on one it accepted. A dialled connection is
    /// retired from the start when this side holds another certificate by
    /// now: the files changed under the handshake.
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

    /// The peer, as its certificate names it.
    pub fn peer(&self) -> &Peer {
        &self.peer
    }

    /// The reason the peer no longer passes, once it does not.
    pub fn refusal(&self) -> Option<Refusal> {
        self.standing().refusal()
    }

    /// Whether the connection is retired, or its peer refused: it takes no
    /// new work either way.
    pub fn is_retired(&self) -> bool {
        self.standing().is_retired()
    }

    /// How the connection stands, for a reader apart from the connection:
    /// holding the answer keeps no connection on the list.
    pub fn standing(&self) -> Standing {
        Standing {
            state: self.state.clone(),
            presented_until: self.presented_until,
        }
    }

    /// Resolves when the peer no longer passes, with the reason: a set came
    /// into use that refuses it, or its certificate ran out of date and the
    /// connection outlived [`RETIRE_GRACE`]. It never resolves for a peer
    /// that keeps passing.
    pub async fn refused(&self) -> Refusal {
        self.standing().refused().await
    }

    /// Resolves when the connection is retired, or its peer refused: its
    /// peer's certificate ran out of date, or this side dialled it and
    /// holds another certificate by now. It never resolves for a
    /// connection that stays as it was opened.
    pub async fn retired(&self) {
        self.standing().retired().await;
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

/// How a listed connection stands ([`Live::standing`]). A reload writes the
/// answer while it checks the connections, before it returns: a reader that
/// asks after the reload has the reload's answer, whether or not the
/// connection's owner has acted on it yet. The watch's check of the dates
/// writes it the same way.
#[derive(Debug, Clone)]
pub struct Standing {
    state: watch::Receiver<State>,
    /// The last moment the certificate this side showed is in date, on a
    /// connection it dialled.
    presented_until: Option<UnixTime>,
}

impl Standing {
    /// The reason the peer no longer passes, once it does not.
    pub fn refusal(&self) -> Option<Refusal> {
        match *self.state.borrow() {
            State::Refused(refusal) => Some(refusal),
            State::Passing | State::Retired(_) => None,
        }
    }

    /// Whether the connection is retired, or its peer refused, as
    /// [`Live::is_retired`] says.
    pub fn is_retired(&self) -> bool {
        *self.state.borrow() != State::Passing
    }

    /// Whether the connection is retired for this side's own new
    /// certificate and for nothing else: this side dialled it and holds
    /// another certificate by now, its peer passes still, with the
    /// certificate it showed, and the certificate this side showed on it
    /// is in date still.
    ///
    /// The peer serves such a connection until the certificate it was
    /// opened with runs out of date. Its owner may keep to it for as long
    /// as a dial under the new certificate fails: a peer that does not
    /// admit the new certificate yet is still served by the one before.
    /// Past that certificate's end the peer serves the connection no more,
    /// and the answer is `false` from that moment, with no check of the
    /// connections in between: the end is read from the certificate once,
    /// and the clock is asked here.
    pub fn is_retired_for_renewal_alone(&self) -> bool {
        self.is_retired_for_renewal_alone_at(UnixTime::now())
    }

    /// [`Self::is_retired_for_renewal_alone`] at a time of the caller's.
    pub(crate) fn is_retired_for_renewal_alone_at(&self, now: UnixTime) -> bool {
        *self.state.borrow() == State::Retired(Retired::Renewed)
            && self
                .presented_until
                .is_none_or(|until| now.as_secs() <= until.as_secs())
    }

    /// Resolves when the peer no longer passes, with the reason, as
    /// [`Live::refused`] does. It never resolves for a peer that keeps
    /// passing, nor once the connection is off the list with no refusal.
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

    /// Resolves when the connection is retired, or its peer refused, as
    /// [`Live::retired`] does. It never resolves for a connection that
    /// stays as it was opened, nor once the connection is off the list.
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
