use tonic::{Code, Request};

use super::{as_told, mtls, principal, Principal, ENTRY, NAME_MAX};
use crate::{
    service::{proto::principal::Method, protocol::gateway_id},
    store::{token, GatewayId, Registrant},
};

pub(crate) const NO_PRINCIPAL: &str = "the call has no principal: this listener takes none as told, or the call states no single valid name in x-smg-principal";

pub(crate) fn told(subject: &str) -> Principal {
    Principal {
        subject: subject.to_owned(),
        method: Method::AsTold,
    }
}

pub(crate) fn stating(name: &str) -> Request<()> {
    let mut request = Request::new(());
    request
        .metadata_mut()
        .insert(ENTRY, name.parse().expect("an ASCII value"));
    request
}

#[test]
fn a_providers_name_is_a_token_a_principal_states() {
    for name in ["cluster", "pods/a-1", "a,b", "a b", ""] {
        let stated = principal(&as_told(stating(name))).is_ok();
        assert_eq!(stated, token(name), "{name:?}");
        assert_eq!(Registrant::provider(name, "k").is_ok(), stated, "{name:?}");
    }
}

#[test]
fn a_call_no_layer_placed_is_refused_as_unauthenticated() {
    let status = principal(&stating("gateway-a")).expect_err("no layer placed one");
    assert_eq!(status.code(), Code::Unauthenticated);
    assert_eq!(status.message(), NO_PRINCIPAL);
}

#[test]
fn the_layer_places_the_stated_name_as_told() {
    let placed = as_told(stating("gateway-a"));
    assert_eq!(
        principal(&placed).expect("the layer placed one"),
        &told("gateway-a")
    );
    // The method's number on the wire is the contract's.
    assert_eq!(i32::from(Method::AsTold), 4);
    let longest = "a".repeat(NAME_MAX);
    assert_eq!(
        principal(&as_told(stating(&longest)))
            .expect("a name at the bound")
            .subject,
        longest
    );
}

#[test]
fn a_call_that_states_no_name_or_no_usable_one_passes_with_no_principal() {
    let over = "a".repeat(NAME_MAX + 1);
    for request in [
        Request::new(()),
        stating(""),
        stating(&over),
        stating("gateway a"),
    ] {
        let passed = as_told(request);
        let status = principal(&passed).expect_err("no name to take");
        assert_eq!(status.code(), Code::Unauthenticated);
    }
    let mut request = Request::new(());
    request.metadata_mut().insert(
        ENTRY,
        tonic::metadata::MetadataValue::try_from(&b"gateway-\xc3\xa9"[..])
            .expect("an opaque value"),
    );
    assert!(principal(&as_told(request)).is_err());
}

#[test]
fn a_gateways_id_is_its_subjects_fingerprint_and_never_the_embedded_one() {
    let a = told("gateway-a").gateway();
    let b = told("gateway-b").gateway();
    assert_ne!(a, b);
    assert_ne!(a, GatewayId::LOCAL);
    assert_eq!(a, told("gateway-a").gateway());
}

#[test]
fn a_call_that_states_two_names_passes_with_no_principal() {
    let mut request = stating("gateway-a");
    request
        .metadata_mut()
        .append(ENTRY, "gateway-b".parse().expect("an ASCII value"));
    assert!(principal(&as_told(request)).is_err());
    let mut request = stating("gateway-a");
    request
        .metadata_mut()
        .append(ENTRY, "gateway-a".parse().expect("an ASCII value"));
    assert!(principal(&as_told(request)).is_err());
    for joined in ["gateway-a,gateway-b", "gateway-a,", ",gateway-a", ","] {
        assert!(principal(&as_told(stating(joined))).is_err(), "{joined}");
    }
}

#[test]
fn a_controllers_key_of_a_subject_is_the_key_a_host_makes_of_that_subject() {
    for name in ["gateway-a", "gateway-b", "a"] {
        let key = told(name).gateway();
        assert_eq!(key, gateway_id(name));
        assert_ne!(key, GatewayId::LOCAL);
    }
    assert_ne!(told("gateway-a").gateway(), told("gateway-b").gateway());
}

#[test]
fn mtls_ignores_stated_metadata_when_no_peer_certificate_is_present() {
    assert_eq!(i32::from(Method::Mtls), 1);
    let passed = mtls(stating("forged-gateway"));
    let status = principal(&passed).expect_err("no peer cert means no principal");
    assert_eq!(status.code(), Code::Unauthenticated);
}
