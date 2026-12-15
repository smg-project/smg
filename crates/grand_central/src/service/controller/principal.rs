//! Only `Replicate` uses a verified client certificate to identify its caller.

use std::{net::Ipv4Addr, sync::Arc};

use rustls::{client::verify_server_name, pki_types::CertificateDer, server::ParsedCertificate};
use smg_worker::connection::backend_tls::has_exact_dns_name;
use tonic::{Request, Status};

// The store's key for a gateway's subject stands there too: a host that
// follows a controller derives its own by it.
pub(super) use crate::service::protocol::gateway_id;
// The entry stands in `service::protocol`: the reference client states
// its name in it, in a build that holds no controller.
pub use crate::service::protocol::PRINCIPAL_ENTRY as ENTRY;
use crate::{
    service::proto::principal::Method,
    store::{token, GatewayId},
};

/// The longest name a caller states: a DNS name's bound.
pub(crate) const NAME_MAX: usize = 253;

/// How a listener's calls come by a principal: its one layer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Layer {
    Off,
    /// [`as_told`]: the name the caller states, nothing verified.
    AsTold,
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

/// Whether `id` has a controller id's form: its characters are letters,
/// digits, `.`, `_` and `-`.
///
/// One rule is read in two places. `Config::validate` holds a replica's
/// own id to it, and a `StepDown` holds the successor it names to it.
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

/// What a listener's layer placed on a call.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Principal {
    /// The subject: on the gateway scope, the gateway's id.
    pub(crate) subject: String,
    /// How the listener came by it: a verification, or as told.
    pub(crate) method: Method,
}

impl Principal {
    /// The subject as the store keys a gateway's leases, vetoes and reports:
    /// its fingerprint, never `0`, which is the embedded mode's own gateway.
    pub(crate) fn gateway(&self) -> GatewayId {
        gateway_id(&self.subject)
    }

    /// The replica itself, for a write of its own discovery: its subject
    /// is the controller's id, and no listener placed it.
    #[cfg(feature = "discovery")]
    pub(crate) fn replica(controller_id: &str) -> Self {
        Self {
            subject: controller_id.to_owned(),
            method: Method::Unspecified,
        }
    }
}

/// The layer of a listener that takes identities as told: the name the call
/// states in [`ENTRY`] becomes its principal, nothing verified. A name is
/// one [`token`] (visible ASCII, 0x21 to 0x7E, with no comma) of at most
/// [`NAME_MAX`] bytes, stated once: a call that states none, two, or one
/// that is no such token passes with no principal. The wire lets a hop
/// join a key's entries into one value with a comma between them, so a
/// comma is two names.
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

/// The principal a layer placed on `request`, or the contract's refusal of
/// a call with none.
pub(crate) fn principal<T>(request: &Request<T>) -> Result<&Principal, Status> {
    request.extensions().get::<Principal>().ok_or_else(|| {
        Status::unauthenticated(format!(
            "the call has no principal: this listener takes none as told, or the call states no single valid name in {ENTRY}"
        ))
    })
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/principal/tests.rs"]
pub(crate) mod tests;
