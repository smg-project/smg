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
    // An octet key declaring RS256 has a convertible algorithm but unconvertible material, so a
    // token of another algorithm naming it must read the mismatch before the key's conversion is
    // tried.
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

#[tokio::test]
async fn a_header_member_that_is_not_a_string_is_taken() {
    let validator = validator().await;
    let token = test_support::token_with_header_members(
        json!({ "x-retries": 3, "x-trace": { "sampled": true } }),
    );

    let validated = validator.validate(&token).await.unwrap();

    assert_eq!(validated.subject, "alice");
}

#[tokio::test]
async fn an_embedded_key_of_an_unknown_type_leaves_the_token_verifying() {
    let validator = validator().await;
    let token = test_support::token_with_header_members(
        json!({ "jwk": { "kty": "AKP", "alg": "ML-DSA-44", "pub": "AAAA" } }),
    );

    let validated = validator.validate(&token).await.unwrap();

    assert_eq!(validated.subject, "alice");
}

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

#[tokio::test]
async fn a_far_future_exp_does_not_panic_and_still_blocks_jti_replay() {
    let validator = test_support::validator_with_jti_check().await;

    for (exp, jti) in [
        (u64::MAX, "jti-u64-max"),
        (i64::MAX as u64, "jti-i64-max"),
        (now() + 3600, "jti-normal"),
    ] {
        let tok = test_support::token_with_exp_and_jti(exp, jti);
        let validated = validator.validate(&tok).await.unwrap();
        assert_eq!(validated.subject, "alice");

        let replay = validator.validate(&tok).await.unwrap_err();
        assert!(
            matches!(&replay, JwtValidatorError::TokenReplay(seen) if seen == jti),
            "expected TokenReplay({jti}), got {replay:?}"
        );
    }
}

#[test]
fn jti_expiry_uses_checked_addition_and_preserves_boundaries() {
    let now = Instant::now();
    let now_unix = Duration::from_secs(1_700_000_000);

    assert_eq!(
        jti_expires_at(now, Some(1_700_000_120), now_unix),
        Some(now + Duration::from_secs(120))
    );
    assert_eq!(
        jti_expires_at(now, Some(1_700_000_000), now_unix),
        Some(now + Duration::from_secs(60))
    );
    assert_eq!(
        jti_expires_at(now, Some(1_699_999_990), now_unix),
        Some(now + Duration::from_secs(60))
    );
    assert_eq!(
        jti_expires_at(now, None, now_unix),
        Some(now + Duration::from_secs(3600))
    );
    assert_eq!(jti_expires_at(now, Some(u64::MAX), now_unix), None);

    assert!(is_jti_active(None, now));
    assert!(is_jti_active(Some(now + Duration::from_nanos(1)), now));
    assert!(!is_jti_active(Some(now), now));
}

#[tokio::test]
async fn an_expired_jti_cache_entry_is_replaced_and_subsequent_replay_is_blocked() {
    let validator = test_support::validator_with_jti_check().await;
    let expired_at = Instant::now()
        .checked_sub(Duration::from_secs(1))
        .unwrap_or_else(Instant::now);
    validator.jti_cache.as_ref().unwrap().lock().put(
        "reusable-jti".to_string(),
        JtiCacheEntry {
            expires_at: Some(expired_at),
        },
    );

    let tok = test_support::token_with_exp_and_jti(now() + 3600, "reusable-jti");
    assert!(validator.validate(&tok).await.is_ok());
    assert!(matches!(
        validator.validate(&tok).await,
        Err(JwtValidatorError::TokenReplay(ref seen)) if seen == "reusable-jti"
    ));
}
