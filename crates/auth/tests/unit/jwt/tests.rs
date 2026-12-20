use jsonwebtoken::{encode, errors::ErrorKind, EncodingKey, Header};
use serde_json::json;

use super::{
    test_support::{now, test_jwk, token, token_for_kid, validator, validator_over, ISSUER},
    *,
};
use crate::{error::JwksError, jwks::test_support::discovery_server};

#[test]
fn test_audience_contains() {
    let single = Audience::Single("api://test".to_string());
    assert!(single.contains("api://test"));
    assert!(!single.contains("other"));

    let multiple = Audience::Multiple(vec!["api://test".to_string(), "api://other".to_string()]);
    assert!(multiple.contains("api://test"));
    assert!(multiple.contains("api://other"));
    assert!(!multiple.contains("unknown"));

    let none = Audience::None;
    assert!(!none.contains("anything"));
}

/// A token names the audience and the issuer it is checked against: one that
/// leaves either claim out is refused, as one naming another is.
#[tokio::test]
async fn a_token_without_its_audience_or_issuer_is_rejected() {
    let validator = validator().await;

    let mut taken = Vec::new();
    for claim in ["aud", "iss"] {
        let partial = test_support::token_without(claim);
        match validator.validate(&partial).await {
            Ok(_) => taken.push(claim),
            Err(err) => assert!(
                matches!(
                    &err,
                    JwtValidatorError::DecodeFailed(e)
                        if matches!(e.kind(), ErrorKind::MissingRequiredClaim(missing) if missing == claim)
                ),
                "expected MissingRequiredClaim({claim}), got {err:?}"
            ),
        }
    }
    assert!(
        taken.is_empty(),
        "tokens taken without the claims {taken:?}"
    );
}

/// A token that carries the configured audience and issuer is taken, its
/// subject, issuer and role read from its claims.
#[tokio::test]
async fn a_token_with_its_audience_and_issuer_is_taken() {
    let validator = validator().await;

    let validated = validator.validate(&token(None)).await.unwrap();

    assert_eq!(validated.subject, "alice");
    assert_eq!(validated.issuer, ISSUER);
    assert_eq!(validated.role, Role::Admin);
}

#[tokio::test]
async fn a_token_that_is_not_valid_yet_is_rejected() {
    let validator = validator().await;

    let err = validator
        .validate(&token(Some(now() + 60)))
        .await
        .unwrap_err();

    assert!(
        matches!(
            &err,
            JwtValidatorError::DecodeFailed(e)
                if matches!(e.kind(), ErrorKind::ImmatureSignature)
        ),
        "expected ImmatureSignature, got {err:?}"
    );
}

#[tokio::test]
async fn nbf_in_the_past_or_within_the_leeway_is_accepted() {
    let validator = validator().await;
    assert_eq!(validator.config().leeway_secs, 30);

    for nbf in [Some(now() - 1), Some(now() + 10), None] {
        let validated = validator
            .validate(&token(nbf))
            .await
            .unwrap_or_else(|e| panic!("nbf {nbf:?} must be accepted: {e}"));
        assert_eq!(validated.subject, "alice");
        assert_eq!(validated.role, Role::Admin);
    }
}

/// Only the configured role claim names the role: with no role mapping, an
/// admin value in any other claim leaves the token a user.
#[tokio::test]
async fn the_role_is_read_from_the_configured_claim_alone() {
    let config = JwtConfig::new(ISSUER, "smg").with_jwks_uri("http://127.0.0.1:9/jwks.json");
    let validator = JwtValidator::from_config(config).await.unwrap();
    let role = |claims: serde_json::Value| {
        validator.extract_role(&serde_json::from_value::<StandardClaims>(claims).unwrap())
    };

    assert_eq!(role(json!({ "roles": ["admin"] })), Role::Admin);
    for claims in [
        json!({ "role": "admin" }),
        json!({ "groups": ["Admin"] }),
        json!({ "group": "admin" }),
    ] {
        assert_eq!(role(claims.clone()), Role::User, "{claims}");
    }
}

/// Behind a role mapping an alternate claim counts only by the names the
/// mapping holds: an `admin` it does not hold counts for nothing.
#[tokio::test]
async fn behind_a_role_mapping_an_unmapped_alternate_name_counts_for_nothing() {
    let config = JwtConfig::new(ISSUER, "smg")
        .with_jwks_uri("http://127.0.0.1:9/jwks.json")
        .with_role_mapping("administrators", Role::Admin);
    let validator = JwtValidator::from_config(config).await.unwrap();
    let role = |claims: serde_json::Value| {
        validator.extract_role(&serde_json::from_value::<StandardClaims>(claims).unwrap())
    };

    assert_eq!(role(json!({ "groups": ["administrators"] })), Role::Admin);
    assert_eq!(role(json!({ "groups": ["admin"] })), Role::User);
}

#[tokio::test]
async fn a_token_of_another_algorithm_naming_an_unusable_key_reads_the_mismatch() {
    // An octet key declaring RS256: its algorithm converts, its material
    // does not, so the cached set keeps it without a parsed form. A token
    // of another algorithm naming it reads the mismatch (and its warning),
    // not the conversion's error: the check keeps its place before the
    // key's conversion.
    let validator = validator_over(vec![json!({
        "kty": "oct", "alg": "RS256", "kid": "oct-1", "k": "c2VjcmV0",
    })])
    .await;
    let mut header = Header::new(Algorithm::HS256);
    header.kid = Some("oct-1".to_string());
    let claims = json!({ "iss": ISSUER, "aud": "smg", "sub": "alice", "exp": now() + 3600 });
    let key = EncodingKey::from_secret(b"secret").unwrap();
    let token = encode(&header, &claims, &key).unwrap();

    let err = validator.validate(&token).await.unwrap_err();

    assert!(
        matches!(
            &err,
            JwtValidatorError::AlgorithmMismatch {
                token_alg: Algorithm::HS256,
                key_alg: Algorithm::RS256,
            }
        ),
        "expected the mismatch, got {err:?}"
    );
}

#[tokio::test]
async fn no_validator_is_built_on_a_discovery_document_for_another_issuer() {
    // The document at the configured issuer's discovery endpoint names another
    // issuer: the key set provider refuses it, so no validator comes to be.
    let origin = discovery_server(|_| ISSUER.to_string()).await;

    let Err(err) = JwtValidator::from_config(JwtConfig::new(&origin, "smg")).await else {
        panic!("no validator may be built on a discovery document for another issuer");
    };

    assert!(
        matches!(
            &err,
            JwtValidatorError::KeyError(JwksError::IssuerMismatch { configured, discovered })
                if configured == &origin && discovered == ISSUER
        ),
        "{err:?}"
    );
}

/// A JWKS containing an unknown key type still loads and validates usable
/// sibling keys, while failing closed with `ValidationFailed` on tokens naming
/// the unknown key.
#[tokio::test]
async fn a_key_set_with_an_unknown_key_type_still_validates_usable_siblings() {
    let validator = validator_over(vec![
        test_jwk(),
        json!({ "kty": "AKP", "kid": "pq-1", "alg": "RS256" }),
    ])
    .await;

    let validated = validator.validate(&token(None)).await.unwrap();
    assert_eq!(validated.subject, "alice");

    let err = validator
        .validate(&token_for_kid("pq-1", None))
        .await
        .unwrap_err();
    assert!(
        matches!(&err, JwtValidatorError::ValidationFailed(msg) if msg.contains("AKP")),
        "expected ValidationFailed naming AKP, got {err:?}"
    );
}

/// The validator reads `kid` and `alg` of a header alone: a member outside the
/// registered set is taken whatever its type.
#[tokio::test]
async fn a_header_member_that_is_not_a_string_is_taken() {
    let validator = validator().await;
    let token = test_support::token_with_header_members(
        json!({ "x-retries": 3, "x-trace": { "sampled": true } }),
    );

    let validated = validator.validate(&token).await.unwrap();

    assert_eq!(validated.subject, "alice");
}

/// The key comes from the configured set by the token's `kid`; a key the
/// header embeds is parsed with the header but never verifies, so one of a
/// type the library does not know leaves the token verifying.
#[tokio::test]
async fn an_embedded_key_of_an_unknown_type_leaves_the_token_verifying() {
    let validator = validator().await;
    let token = test_support::token_with_header_members(
        json!({ "jwk": { "kty": "AKP", "alg": "ML-DSA-44", "pub": "AAAA" } }),
    );

    let validated = validator.validate(&token).await.unwrap();

    assert_eq!(validated.subject, "alice");
}

/// A key the header embeds never verifies, even one the library can use: a
/// token signed by it, not by the configured key of its `kid`, is refused.
#[tokio::test]
async fn a_token_signed_by_the_key_its_header_embeds_is_refused() {
    let validator = validator().await;
    let token = test_support::token_signed_by_its_embedded_key();

    let err = validator.validate(&token).await.unwrap_err();

    assert!(
        matches!(
            &err,
            JwtValidatorError::DecodeFailed(e) if matches!(e.kind(), ErrorKind::InvalidSignature)
        ),
        "expected InvalidSignature, got {err:?}"
    );
}

/// A header naming a critical member the library does not support is refused
/// as an invalid token.
#[tokio::test]
async fn a_header_naming_an_unsupported_critical_member_is_refused() {
    let validator = validator().await;
    let token = test_support::token_with_header_members(json!({ "crit": ["exp"] }));

    let err = validator.validate(&token).await.unwrap_err();

    assert!(
        matches!(
            &err,
            JwtValidatorError::DecodeFailed(e) if matches!(e.kind(), ErrorKind::InvalidToken)
        ),
        "expected InvalidToken, got {err:?}"
    );
}
