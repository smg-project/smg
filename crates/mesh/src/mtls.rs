use std::path::PathBuf;

use anyhow::Result;
use tokio::{fs, sync::OnceCell};
use tonic::transport::{Certificate, ClientTlsConfig, Identity, ServerTlsConfig};

use crate::transport::limits::TLS_HANDSHAKE_TIMEOUT;

#[derive(Debug, Clone)]
pub struct MTLSConfig {
    pub ca_cert_path: PathBuf,
    pub server_cert_path: PathBuf,
    pub server_key_path: PathBuf,
    pub require_client_cert: bool,
}

impl Default for MTLSConfig {
    fn default() -> Self {
        Self {
            ca_cert_path: PathBuf::from("/etc/ssl/certs/ca-certificates.crt"),
            server_cert_path: PathBuf::from("/etc/ssl/certs/server.crt"),
            server_key_path: PathBuf::from("/etc/ssl/private/server.key"),
            require_client_cert: true,
        }
    }
}

/// Strip URL brackets so TLS checks an IPv6 literal against the certificate's IP SAN.
pub(crate) fn tls_server_name(host: &str) -> &str {
    host.strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .unwrap_or(host)
}

/// Builds the TLS settings of the mesh listener and of outgoing connections from the node's
/// certificate, private key and CA, read from disk on first use.
#[derive(Debug)]
pub struct MTLSManager {
    config: MTLSConfig,
    material: OnceCell<Material>,
}

#[derive(Debug)]
struct Material {
    ca: Certificate,
    identity: Identity,
}

impl MTLSManager {
    pub fn new(config: MTLSConfig) -> Self {
        Self {
            config,
            material: OnceCell::new(),
        }
    }

    /// A failed read leaves the cell empty so the next call retries.
    async fn material(&self) -> Result<&Material> {
        self.material
            .get_or_try_init(|| async {
                let ca = fs::read(&self.config.ca_cert_path).await?;
                let cert = fs::read(&self.config.server_cert_path).await?;
                let key = fs::read(&self.config.server_key_path).await?;
                Ok(Material {
                    ca: Certificate::from_pem(ca),
                    identity: Identity::from_pem(cert, key),
                })
            })
            .await
    }

    /// TLS settings for the mesh listener; when the config requires client certificates, they must
    /// chain to the configured CA.
    pub async fn server_tls_config(&self) -> Result<ServerTlsConfig> {
        let material = self.material().await?;
        let mut tls = ServerTlsConfig::new()
            .identity(material.identity.clone())
            .timeout(TLS_HANDSHAKE_TIMEOUT);
        if self.config.require_client_cert {
            tls = tls.client_ca_root(material.ca.clone());
        }
        Ok(tls)
    }

    /// Trust the configured CA for `server_name` and present this node's certificate.
    pub async fn client_tls_config(&self, server_name: &str) -> Result<ClientTlsConfig> {
        let material = self.material().await?;
        Ok(ClientTlsConfig::new()
            .domain_name(server_name)
            .ca_certificate(material.ca.clone())
            .identity(material.identity.clone()))
    }
}

#[cfg(test)]
#[path = "../tests/unit/mtls/tests.rs"]
mod tests;
