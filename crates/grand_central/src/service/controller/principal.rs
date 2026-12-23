use std::{net::Ipv4Addr, sync::Arc};

use rustls::{client::verify_server_name, pki_types::CertificateDer, server::ParsedCertificate};
use smg_worker::connection::backend_tls::has_exact_dns_name;
use tonic::{Request, Status};

pub(super) use crate::service::protocol::gateway_id;
pub use crate::service::protocol::PRINCIPAL_ENTRY as ENTRY;
use crate::{
    service::{proto::principal::Method, protocol::certificate_subject},
    store::{token, GatewayId},
};

pub(crate) const NAME_MAX: usize = 253;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Layer {
    Off,
    AsTold,
    Mtls,
}

pub(super) enum ReplicaIdentity {
    Stated(String),
    Certified(Arc<Vec<CertificateDer<'static>>>),
}

impl ReplicaIdentity {
    pub(super) fn from_request<T>(request: &Request<T>) -> Result<Self, Status> {
        match request.peer_certs() {
            Some(chain) => Ok(Self::Certified(chain)),
            None => Ok(Self::Stated(principal(request)?.subject.clone())),
        }
    }

    pub(super) fn matches(&self, id: &str) -> bool {
        match self {
            Self::Stated(name) => name == id,
            Self::Certified(chain) => chain
                .first()
                .is_some_and(|leaf| certificate_names(leaf, id)),
        }
    }
}

/// One rule is read in two places: `Config::validate` holds a replica's own id to it, and a
/// `StepDown` holds the successor it names to it.
pub(super) fn id_formed(id: &str) -> bool {
    id.chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

pub(super) fn names_a_standby(id: &str) -> bool {
    !id.is_empty() && id.len() <= NAME_MAX && id_formed(id)
}

pub(super) fn certificate_names(leaf: &CertificateDer<'_>, id: &str) -> bool {
    if !names_a_standby(id) {
        return false;
    }
    if has_exact_dns_name(leaf, id) {
        return true;
    }
    let Ok(address) = id.parse::<Ipv4Addr>() else {
        return false;
    };
    ParsedCertificate::try_from(leaf)
        .is_ok_and(|cert| verify_server_name(&cert, &address.into()).is_ok())
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Principal {
    pub(crate) subject: String,
    pub(crate) method: Method,
}

impl Principal {
    /// Never `0`, which is the embedded mode's own gateway.
    pub(crate) fn gateway(&self) -> GatewayId {
        gateway_id(&self.subject)
    }

    #[cfg(feature = "discovery")]
    pub(crate) fn replica(controller_id: &str) -> Self {
        Self {
            subject: controller_id.to_owned(),
            method: Method::Unspecified,
        }
    }
}

/// The wire lets a hop join a key's entries into one value with a comma between them, so a comma is
/// two names.
pub(crate) fn as_told(mut request: Request<()>) -> Request<()> {
    let mut stated = request.metadata().get_all(ENTRY).iter();
    let subject = match (stated.next(), stated.next()) {
        (Some(name), None) => name
            .to_str()
            .ok()
            .filter(|name| name.len() <= NAME_MAX && token(name))
            .map(str::to_owned),
        _ => None,
    };
    if let Some(subject) = subject {
        request.extensions_mut().insert(Principal {
            subject,
            method: Method::AsTold,
        });
    }
    request
}

pub(crate) fn mtls(mut request: Request<()>) -> Request<()> {
    if let Some(subject) = request
        .peer_certs()
        .and_then(|c| c.first().and_then(certificate_subject))
    {
        request.extensions_mut().insert(Principal {
            subject,
            method: Method::Mtls,
        });
    }
    request
}

pub(crate) fn principal<T>(request: &Request<T>) -> Result<&Principal, Status> {
    request.extensions().get::<Principal>().ok_or_else(|| {
        if request.peer_certs().is_some() {
            return Status::unauthenticated(
                "the call has no principal: the client certificate carries no single valid subject",
            );
        }
        Status::unauthenticated(format!(
            "the call has no principal: this listener takes none as told, or the call states no single valid name in {ENTRY}"
        ))
    })
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/principal/tests.rs"]
pub(crate) mod tests;
