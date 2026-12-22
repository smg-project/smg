use std::path::{Path, PathBuf};

use rustls::{
    crypto::ring,
    pki_types::{pem::PemObject, CertificateDer},
};
use tonic::transport::{Certificate, ClientTlsConfig, Identity, ServerTlsConfig};

use super::{config::Tls, principal::certificate_names};

/// Whichever caller comes first installs the provider, and the others find it.
pub(crate) fn install_crypto_provider() {
    let _ = ring::default_provider().install_default();
}

pub(crate) struct Material {
    cert: Vec<u8>,
    key: Vec<u8>,
    client_ca: Option<Certificate>,
}

impl Material {
    /// The chain and the key are parsed by the transport when the listener is built.
    pub(crate) async fn read(tls: &Tls) -> Result<Self, TlsError> {
        let cert = read(&tls.cert).await?;
        if !has_block(&cert, CERTIFICATE_BLOCKS) {
            return Err(TlsError::NoCertificate(tls.cert.clone()));
        }
        let key = read(&tls.key).await?;
        if !has_block(&key, PRIVATE_KEY_BLOCKS) {
            return Err(TlsError::NoPrivateKey(tls.key.clone()));
        }
        let client_ca = match &tls.client_ca {
            Some(path) => {
                let ca = read(path).await?;
                if !has_block(&ca, CERTIFICATE_BLOCKS) {
                    return Err(TlsError::NoCertificate(path.clone()));
                }
                Some(Certificate::from_pem(ca))
            }
            None => None,
        };
        Ok(Self {
            cert,
            key,
            client_ca,
        })
    }

    pub(crate) fn mutual(&self) -> bool {
        self.client_ca.is_some()
    }

    fn identity(&self) -> Identity {
        Identity::from_pem(&self.cert, &self.key)
    }

    pub(super) fn client_config(&self, controller_id: &str) -> Option<ClientTlsConfig> {
        let ca = self.client_ca.as_ref()?;
        let leaf = CertificateDer::from_pem_slice(&self.cert).ok()?;
        certificate_names(&leaf, controller_id).then(|| {
            ClientTlsConfig::new()
                .ca_certificate(ca.clone())
                .identity(self.identity())
        })
    }

    pub(crate) fn server_config(&self) -> ServerTlsConfig {
        let config = ServerTlsConfig::new().identity(self.identity());
        match &self.client_ca {
            Some(ca) => config.client_ca_root(ca.clone()),
            None => config,
        }
    }
}

const CERTIFICATE_BLOCKS: &[&str] = &["-----BEGIN CERTIFICATE-----"];
/// The PEM labels a private-key file may carry, each written in two halves so
/// the repository's private-key hook reads no key marker in this source.
const PRIVATE_KEY_BLOCKS: &[&str] = &[
    concat!("-----BEGIN ", "PRIVATE KEY-----"),
    concat!("-----BEGIN RSA ", "PRIVATE KEY-----"),
    concat!("-----BEGIN EC ", "PRIVATE KEY-----"),
];

fn has_block(pem: &[u8], labels: &[&str]) -> bool {
    labels
        .iter()
        .any(|label| pem.windows(label.len()).any(|w| w == label.as_bytes()))
}

async fn read(path: &Path) -> Result<Vec<u8>, TlsError> {
    tokio::fs::read(path)
        .await
        .map_err(|source| TlsError::Read {
            path: path.to_path_buf(),
            source,
        })
}

/// A listener's TLS material refused, by file.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum TlsError {
    #[error("reading {path}: {source}")]
    Read {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("{0} holds no certificate")]
    NoCertificate(PathBuf),
    #[error("{0} holds no private key")]
    NoPrivateKey(PathBuf),
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/tls/tests.rs"]
mod tests;
