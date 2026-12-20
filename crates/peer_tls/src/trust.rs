use std::{
    fmt,
    sync::{Arc, Mutex, PoisonError},
    time::{Duration, Instant},
};

use arc_swap::ArcSwap;
use rustls::{
    crypto::CryptoProvider,
    pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer, UnixTime},
    sign::CertifiedKey,
};
use tracing::{error, info, warn};

use crate::{
    files::{self, PeerTlsFiles, RawSet},
    handshake::{Acceptor, Connector},
    live::{Rechecked, Registry},
    name::Names,
    rule::Checks,
};

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum LoadError {
    #[error("the peer TLS files do not read: {0}")]
    Unreadable(String),
    #[error("the peer TLS configuration does not build: {0}")]
    Configuration(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reloaded {
    Unchanged,
    Changed {
        checked: usize,
        /// Those whose peer no longer passes; one that was retired is not among them.
        closed: usize,
    },
    /// The files do not read, and the set in use stays in use for [`UNREADABLE_GRACE`]: a writer
    /// that replaces the files one by one leaves, between two writes, a key that is not its
    /// certificate's.
    Held {
        reason: String,
    },
    /// The files have not read for [`UNREADABLE_GRACE`], or no set was in use: nobody is admitted,
    /// and every live connection was closed.
    Unreadable {
        reason: String,
        closed: usize,
    },
}

pub(crate) struct TrustSet {
    pub(crate) identity: Arc<CertifiedKey>,
    pub(crate) checks: Checks,
}

impl TrustSet {
    fn parse(
        files: &PeerTlsFiles,
        raw: &RawSet,
        provider: &CryptoProvider,
    ) -> Result<Self, String> {
        let chain = CertificateDer::pem_slice_iter(&raw.cert_chain)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("{}: not a PEM certificate: {e}", files.cert_chain.display()))?;
        if chain.is_empty() {
            return Err(format!(
                "{}: holds no certificate",
                files.cert_chain.display()
            ));
        }
        let key = PrivateKeyDer::from_pem_slice(&raw.private_key).map_err(|e| {
            format!(
                "{}: not a PEM private key: {e}",
                files.private_key.display()
            )
        })?;
        let identity = CertifiedKey::from_der(chain, key, provider).map_err(|e| {
            format!(
                "{} and {} are not a certificate and its key: {e}",
                files.cert_chain.display(),
                files.private_key.display()
            )
        })?;
        let roots: Vec<_> = files
            .roots
            .iter()
            .zip(&raw.roots)
            .map(|(path, pem)| (path.as_path(), pem.as_slice()))
            .collect();
        let checks = Checks::parse(
            &roots,
            files.deny_list.as_deref().zip(raw.deny_list.as_deref()),
            files.allow_list.as_deref().zip(raw.allow_list.as_deref()),
        )?;
        Ok(Self {
            identity: Arc::new(identity),
            checks,
        })
    }
}

/// How long the set in use stays in use after the files stopped reading: two reads of the watch
/// ([`POLL_INTERVAL`](crate::POLL_INTERVAL)).
pub const UNREADABLE_GRACE: Duration = Duration::from_secs(10);

#[derive(PartialEq, Eq)]
enum LastRead {
    Set(RawSet),
    Failed(String),
}

struct Reads {
    last: LastRead,
    /// While the set in use is held over files that do not read: when the first read failed, and
    /// why the last one did.
    held: Option<(Instant, String)>,
}

pub(crate) struct Inner {
    pub(crate) files: PeerTlsFiles,
    pub(crate) provider: Arc<CryptoProvider>,
    /// `None` while the files do not read.
    pub(crate) set: ArcSwap<Option<TrustSet>>,
    /// Held for the length of a reload, so two never interleave.
    reads: Mutex<Reads>,
    pub(crate) live: Registry,
    told: Mutex<Vec<Told>>,
}

type Told = Arc<dyn Fn() + Send + Sync>;

impl fmt::Debug for Inner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PeerTrust")
            .field("files", &self.files)
            .field("readable", &self.set.load().is_some())
            .finish_non_exhaustive()
    }
}

impl Inner {
    pub(crate) fn identity(&self) -> Option<Arc<CertifiedKey>> {
        (**self.set.load())
            .as_ref()
            .map(|set| Arc::clone(&set.identity))
    }
}

/// The rules of a process: the files, the set last read from them, and the connections that live
/// under it. One value serves every connection that uses the same files.
#[derive(Clone, Debug)]
pub struct PeerTrust {
    pub(crate) inner: Arc<Inner>,
}

impl PeerTrust {
    /// `Err` when the files do not read: a process that started so would admit nobody.
    pub fn load(files: PeerTlsFiles) -> Result<Self, LoadError> {
        let provider = Arc::new(crate::provider());
        let raw = files::read(&files).map_err(LoadError::Unreadable)?;
        let set = TrustSet::parse(&files, &raw, &provider).map_err(LoadError::Unreadable)?;
        Ok(Self {
            inner: Arc::new(Inner {
                files,
                provider,
                set: ArcSwap::from_pointee(Some(set)),
                reads: Mutex::new(Reads {
                    last: LastRead::Set(raw),
                    held: None,
                }),
                live: Registry::default(),
                told: Mutex::default(),
            }),
        })
    }

    pub fn files(&self) -> &PeerTlsFiles {
        &self.inner.files
    }

    pub fn live_connections(&self) -> usize {
        self.inner.live.len()
    }

    pub fn connector(&self, names: Names, alpn: &[&[u8]]) -> Result<Connector, LoadError> {
        Connector::new(Arc::clone(&self.inner), names, alpn)
    }

    pub fn acceptor(&self, names: Names, alpn: &[&[u8]]) -> Result<Acceptor, LoadError> {
        Acceptor::new(Arc::clone(&self.inner), names, alpn)
    }

    /// Calls `told` after each reload that changed what is in use, on that reload's thread, once
    /// every live connection is checked and before the reload returns. `told` must not reload. The
    /// watch's check of the dates calls nobody: it changes no rule.
    pub fn on_change(&self, told: impl Fn() + Send + Sync + 'static) {
        self.inner
            .told
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(Arc::new(told));
    }

    /// Reads the files again. A new set is used from the next handshake on, and a live connection
    /// whose peer no longer passes is closed. The call reads files and checks chains, so an async
    /// caller runs it off its executor threads.
    pub fn reload(&self) -> Reloaded {
        self.reload_at(Instant::now())
    }

    pub(crate) fn reload_at(&self, now: Instant) -> Reloaded {
        let reloaded = self.read_again(now);
        // A set that is held is still the set in use: nothing changed.
        if matches!(
            reloaded,
            Reloaded::Changed { .. } | Reloaded::Unreadable { .. }
        ) {
            self.tell();
        }
        reloaded
    }

    /// Checks every live connection against the set in use with no file read, since a certificate
    /// runs out of date on its own. The listeners of [`Self::on_change`] are not told. Runs off the
    /// executor threads, as [`Self::reload`].
    pub(crate) fn recheck(&self) -> Rechecked {
        self.recheck_at(UnixTime::now())
    }

    pub(crate) fn recheck_at(&self, now: UnixTime) -> Rechecked {
        let rechecked = {
            let _reads = self
                .inner
                .reads
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let own = self.inner.identity();
            self.inner.live.recheck_at(now, own.as_ref())
        };
        let Rechecked {
            checked,
            retired,
            closed,
        } = rechecked;
        if retired > 0 {
            info!(
                checked,
                retired,
                "live connections were retired: the certificates they were opened with ran out \
                 of date"
            );
        }
        if closed > 0 {
            warn!(
                checked,
                closed,
                "live connections were closed: their peers' certificates ran out of date, and \
                 the connections outlived their time to finish"
            );
        }
        rechecked
    }

    fn tell(&self) {
        // The list is copied out: a listener that adds a listener finds the lock free.
        let told = self
            .inner
            .told
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        for told in told {
            told();
        }
    }

    fn read_again(&self, now: Instant) -> Reloaded {
        let inner = &self.inner;
        let mut reads = inner.reads.lock().unwrap_or_else(PoisonError::into_inner);
        let read = match files::read(&inner.files) {
            Ok(raw) => LastRead::Set(raw),
            Err(reason) => LastRead::Failed(reason),
        };
        let over = |since: Instant| now.saturating_duration_since(since) >= UNREADABLE_GRACE;
        if read == reads.last {
            // The files hold what they held. Where that does not read and the set in use is held
            // over it, this read may be the one the hold ends at.
            return match reads.held.take() {
                Some((since, reason)) if over(since) => self.admit_nobody(reason),
                held => {
                    reads.held = held;
                    Reloaded::Unchanged
                }
            };
        }
        let parsed = match &read {
            LastRead::Set(raw) => TrustSet::parse(&inner.files, raw, &inner.provider),
            LastRead::Failed(reason) => Err(reason.clone()),
        };
        reads.last = read;
        let reason = match parsed {
            Ok(set) => {
                reads.held = None;
                let own = Arc::clone(&set.identity);
                inner.set.store(Arc::new(Some(set)));
                let Rechecked {
                    checked,
                    retired,
                    closed,
                } = inner.live.recheck(Some(&own));
                info!(
                    checked,
                    retired, closed, "the peer TLS files changed: the new set is in use"
                );
                return Reloaded::Changed { checked, closed };
            }
            Err(reason) => reason,
        };
        let since = match (inner.set.load().is_some(), reads.held.take()) {
            (false, _) => return self.admit_nobody(reason),
            (true, Some((since, _))) if over(since) => return self.admit_nobody(reason),
            (true, Some((since, _))) => since,
            (true, None) => now,
        };
        reads.held = Some((since, reason.clone()));
        warn!(
            %reason,
            grace_secs = UNREADABLE_GRACE.as_secs(),
            "the peer TLS files do not read: the set in use stays until they do, or until \
             they have not for the grace"
        );
        Reloaded::Held { reason }
    }

    fn admit_nobody(&self, reason: String) -> Reloaded {
        let inner = &self.inner;
        inner.set.store(Arc::new(None));
        let Rechecked { closed, .. } = inner.live.recheck(None);
        error!(
            %reason,
            closed,
            "the peer TLS files do not read: no peer is admitted until they do"
        );
        Reloaded::Unreadable { reason, closed }
    }
}

#[cfg(test)]
#[path = "../tests/unit/trust/tests.rs"]
mod tests;
