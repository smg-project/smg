//! The rules as a process holds them: the files, the set last read from
//! them, and the connections that live under it.

use std::{
    fmt,
    sync::{Arc, Mutex, PoisonError},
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

/// Why the rules could not be loaded.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum LoadError {
    /// A file did not read, or its content is not what the rules take.
    #[error("the peer TLS files do not read: {0}")]
    Unreadable(String),
    /// A TLS configuration could not be built.
    #[error("the peer TLS configuration does not build: {0}")]
    Configuration(String),
}

/// What one reload found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reloaded {
    /// The files hold what they held at the last read.
    Unchanged,
    /// A new set is in use. Every live connection was checked against it.
    Changed {
        /// The connections that were live.
        checked: usize,
        /// Those whose peer no longer passes, now closed. One that was
        /// retired is not among them.
        closed: usize,
    },
    /// The files do not read. Nobody is admitted, and every live connection
    /// was closed.
    Unreadable {
        /// Why they do not read.
        reason: String,
        /// The connections closed.
        closed: usize,
    },
}

/// One set of the files, ready for use.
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

/// What the files held at the last read.
#[derive(PartialEq, Eq)]
enum LastRead {
    Set(RawSet),
    Failed(String),
}

pub(crate) struct Inner {
    pub(crate) files: PeerTlsFiles,
    pub(crate) provider: Arc<CryptoProvider>,
    /// The set in use: `None` while the files do not read.
    pub(crate) set: ArcSwap<Option<TrustSet>>,
    /// Held for the length of a reload, so two never interleave.
    last_read: Mutex<LastRead>,
    pub(crate) live: Registry,
    /// Who is told of a reload that changed what is in use
    /// ([`PeerTrust::on_change`]).
    told: Mutex<Vec<Told>>,
}

/// One listener of [`PeerTrust::on_change`].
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
    /// The certificate and key this side presents, while the files read.
    pub(crate) fn identity(&self) -> Option<Arc<CertifiedKey>> {
        (**self.set.load())
            .as_ref()
            .map(|set| Arc::clone(&set.identity))
    }
}

/// The rules of a process: the files, the set last read from them, and the
/// connections that live under it.
///
/// One value serves every connection of a process that uses the same files.
/// A [`Connector`] dials under it and an [`Acceptor`] accepts under it, each
/// with the URI names its peers may carry.
#[derive(Clone, Debug)]
pub struct PeerTrust {
    pub(crate) inner: Arc<Inner>,
}

impl PeerTrust {
    /// Reads the files once. `Err` when they do not read: a process that
    /// starts with rules it cannot read would admit nobody.
    pub fn load(files: PeerTlsFiles) -> Result<Self, LoadError> {
        let provider = Arc::new(crate::provider());
        let raw = files::read(&files).map_err(LoadError::Unreadable)?;
        let set = TrustSet::parse(&files, &raw, &provider).map_err(LoadError::Unreadable)?;
        Ok(Self {
            inner: Arc::new(Inner {
                files,
                provider,
                set: ArcSwap::from_pointee(Some(set)),
                last_read: Mutex::new(LastRead::Set(raw)),
                live: Registry::default(),
                told: Mutex::default(),
            }),
        })
    }

    /// The files these rules are read from.
    pub fn files(&self) -> &PeerTlsFiles {
        &self.inner.files
    }

    /// How many connections live under these rules.
    pub fn live_connections(&self) -> usize {
        self.inner.live.len()
    }

    /// A dialer under these rules, for peers that carry one of `names`. It
    /// offers `alpn` in this order.
    pub fn connector(&self, names: Names, alpn: &[&[u8]]) -> Result<Connector, LoadError> {
        Connector::new(Arc::clone(&self.inner), names, alpn)
    }

    /// An acceptor under these rules, for peers that carry one of `names`.
    /// It takes one of `alpn`.
    pub fn acceptor(&self, names: Names, alpn: &[&[u8]]) -> Result<Acceptor, LoadError> {
        Acceptor::new(Arc::clone(&self.inner), names, alpn)
    }

    /// Calls `told` after each reload that changed what is in use: a new
    /// set, or files that stopped reading. The call comes on the thread of
    /// that reload, once every live connection is checked, and before the
    /// reload returns. So what `told` reads of a connection
    /// ([`Standing::refusal`](crate::Standing::refusal)) is the reload's
    /// answer. The call carries no reading, and `told` must not reload.
    ///
    /// The watch's check of the dates calls nobody: it changes no rule,
    /// and a connection it retires or closes says nothing of the
    /// certificate its peer holds by then.
    pub fn on_change(&self, told: impl Fn() + Send + Sync + 'static) {
        self.inner
            .told
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(Arc::new(told));
    }

    /// Reads the files again. A new set is used from the next handshake on,
    /// and every live connection is checked against it: one whose peer no
    /// longer passes is closed. Files that do not read admit nobody and
    /// close every connection, until they read again.
    ///
    /// A connection this side dialled is retired when the new set holds
    /// another certificate of this side's than the connection presented
    /// ([`Live::retired`](crate::Live::retired)): its peer would close it
    /// once the old certificate ran out of date.
    ///
    /// Files that hold what they held are not a reason to check the
    /// connections: a certificate that ran out of date meanwhile is found
    /// by the watch ([`RECHECK_INTERVAL`](crate::RECHECK_INTERVAL)).
    ///
    /// The call reads files and checks chains, so an async caller runs it
    /// off its executor threads.
    pub fn reload(&self) -> Reloaded {
        let reloaded = self.read_again();
        if reloaded != Reloaded::Unchanged {
            self.tell();
        }
        reloaded
    }

    /// Checks every live connection against the set in use, with no file
    /// read: a certificate runs out of date with no file changed. A
    /// connection whose peer's certificate ran out of date is retired, and
    /// closed [`RETIRE_GRACE`](crate::RETIRE_GRACE) later if it is still
    /// open. Returns how many were checked, retired and closed.
    ///
    /// The listeners of [`Self::on_change`] are not told: the rules are
    /// what they were. A peer that renews its certificate in time holds a
    /// new one by now, and its next handshake is what judges it.
    ///
    /// The call checks chains, so an async caller runs it off its executor
    /// threads.
    pub(crate) fn recheck(&self) -> Rechecked {
        self.recheck_at(UnixTime::now())
    }

    /// [`Self::recheck`] at a time of the caller's.
    pub(crate) fn recheck_at(&self, now: UnixTime) -> Rechecked {
        let rechecked = {
            // Kept apart from a reload, as two reloads are.
            let _last_read = self
                .inner
                .last_read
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

    /// Tells the listeners of [`Self::on_change`].
    fn tell(&self) {
        // The list is copied out: a listener that adds a listener finds the
        // lock free.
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

    /// The reload itself, under the lock that keeps two apart.
    fn read_again(&self) -> Reloaded {
        let inner = &self.inner;
        let mut last_read = inner
            .last_read
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let read = match files::read(&inner.files) {
            Ok(raw) => LastRead::Set(raw),
            Err(reason) => LastRead::Failed(reason),
        };
        if read == *last_read {
            return Reloaded::Unchanged;
        }
        let parsed = match &read {
            LastRead::Set(raw) => TrustSet::parse(&inner.files, raw, &inner.provider),
            LastRead::Failed(reason) => Err(reason.clone()),
        };
        *last_read = read;
        match parsed {
            Ok(set) => {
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
                Reloaded::Changed { checked, closed }
            }
            Err(reason) => {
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
    }
}

#[cfg(test)]
#[path = "../tests/unit/trust/tests.rs"]
mod tests;
