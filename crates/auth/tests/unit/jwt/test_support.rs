use std::{
    sync::LazyLock,
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{routing::get, Json, Router};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use jsonwebtoken::{crypto, encode, Algorithm, EncodingKey, Header};
use rsa::{
    pkcs8::{EncodePrivateKey, LineEnding},
    traits::PublicKeyParts,
    Generate, PrivateKey,
};
use serde_json::{json, Map, Value};
use tokio::net::TcpListener;

use super::JwtValidator;
use crate::config::{JwtConfig, Role};

pub(crate) const ISSUER: &str = "https://issuer.example.com";
const AUDIENCE: &str = "smg";
const KID: &str = "test-key-1";

/// An RSA key pair: the private half signs, the public components are the
/// JWK of `kid`.
struct TestKeyPair {
    private_key_pem: String,
    jwk: Value,
}

/// The module's key pair: the private half signs the test tokens, the public
/// components are what the JWKS endpoint serves.
static TEST_KEYS: LazyLock<TestKeyPair> = LazyLock::new(|| key_pair(KID));

/// A key pair no key set of the module serves.
static OTHER_KEYS: LazyLock<TestKeyPair> = LazyLock::new(|| key_pair("other-key"));

fn key_pair(kid: &str) -> TestKeyPair {
    let private_key = PrivateKey::generate();
    let jwk = json!({
        "kty": "RSA",
        "use": "sig",
        "alg": "RS256",
        "kid": kid,
        "n": URL_SAFE_NO_PAD.encode(private_key.n_bytes()),
        "e": URL_SAFE_NO_PAD.encode(private_key.e_bytes()),
    });
    let private_key_pem = private_key
        .to_pkcs8_pem(LineEnding::LF)
        .unwrap()
        .to_string();
    TestKeyPair {
        private_key_pem,
        jwk,
    }
}

/// The module's RSA public components (`n`, `e`, base64url), for a key set
/// a test serves under its own `kid`s: a key the provider can parse.
pub(crate) fn rsa_components() -> (String, String) {
    let jwk = &TEST_KEYS.jwk;
    let field = |name: &str| jwk[name].as_str().unwrap_or_default().to_string();
    (field("n"), field("e"))
}

/// The module's test RSA JWK value, for composing multi-key JWKS responses.
pub(crate) fn test_jwk() -> Value {
    TEST_KEYS.jwk.clone()
}

/// A validator with the default leeway, reading the test key set over loopback.
pub(crate) async fn validator() -> JwtValidator {
    validator_over(vec![test_jwk()]).await
}

/// A validator with the default leeway, reading `keys` as its key set over
/// loopback.
#[expect(
    clippy::disallowed_methods,
    reason = "the JWKS server lives exactly as long as the test"
)]
pub(crate) async fn validator_over(keys: Vec<Value>) -> JwtValidator {
    let jwks = json!({ "keys": keys });
    let app = Router::new().route(
        "/jwks.json",
        get(move || {
            let jwks = jwks.clone();
            async move { Json(jwks) }
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let jwks_uri = format!(
        "http://127.0.0.1:{}/jwks.json",
        listener.local_addr().unwrap().port()
    );
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let config = JwtConfig::new(ISSUER, AUDIENCE)
        .with_jwks_uri(jwks_uri)
        .with_role_mapping("admin", Role::Admin);
    JwtValidator::from_config(config).await.unwrap()
}

pub(crate) fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
}

/// An admin token for `alice`, good for an hour, with the given `nbf`.
pub(crate) fn token(nbf: Option<u64>) -> String {
    token_for_kid(KID, nbf)
}

/// An admin token for `alice`, good for an hour, signed with the test key under `kid`.
pub(crate) fn token_for_kid(kid: &str, nbf: Option<u64>) -> String {
    let now = now();
    let mut claims = json!({
        "iss": ISSUER,
        "aud": AUDIENCE,
        "sub": "alice",
        "iat": now,
        "exp": now + 3600,
        "roles": ["admin"],
    });
    if let Some(nbf) = nbf {
        claims["nbf"] = json!(nbf);
    }
    let mut header = Header::new(Algorithm::RS256);
    header.kid = Some(kid.to_string());
    let key = EncodingKey::from_rsa_pem(TEST_KEYS.private_key_pem.as_bytes()).unwrap();
    encode(&header, &claims, &key).unwrap()
}

/// The admin token of [`token`], with no `nbf`, without the claim `name`.
pub(crate) fn token_without(name: &str) -> String {
    let now = now();
    let mut claims = json!({
        "iss": ISSUER,
        "aud": AUDIENCE,
        "sub": "alice",
        "iat": now,
        "exp": now + 3600,
        "roles": ["admin"],
    });
    if let Some(claims) = claims.as_object_mut() {
        claims.remove(name);
    }
    let mut header = Header::new(Algorithm::RS256);
    header.kid = Some(KID.to_string());
    let key = EncodingKey::from_rsa_pem(TEST_KEYS.private_key_pem.as_bytes()).unwrap();
    encode(&header, &claims, &key).unwrap()
}

/// The admin token of [`token`], with no `nbf`, its header carrying `members`
/// (a JSON object) beside `alg` and `kid`. The header goes out as that JSON,
/// exactly as given.
pub(crate) fn token_with_header_members(members: Value) -> String {
    admin_token_under_header(members, &TEST_KEYS)
}

/// The admin token of [`token_with_header_members`], signed by a key no key
/// set serves, its header embedding that key as `jwk`.
pub(crate) fn token_signed_by_its_embedded_key() -> String {
    admin_token_under_header(json!({ "jwk": OTHER_KEYS.jwk }), &OTHER_KEYS)
}

fn admin_token_under_header(members: Value, signer: &TestKeyPair) -> String {
    let Value::Object(members) = members else {
        panic!("header members must be a JSON object, got {members}");
    };
    let now = now();
    let claims = json!({
        "iss": ISSUER,
        "aud": AUDIENCE,
        "sub": "alice",
        "iat": now,
        "exp": now + 3600,
        "roles": ["admin"],
    });
    let mut header = Map::from_iter([("alg".into(), json!("RS256")), ("kid".into(), json!(KID))]);
    header.extend(members);
    let message = format!(
        "{}.{}",
        URL_SAFE_NO_PAD.encode(Value::Object(header).to_string()),
        URL_SAFE_NO_PAD.encode(claims.to_string())
    );
    let key = EncodingKey::from_rsa_pem(signer.private_key_pem.as_bytes()).unwrap();
    let signature = crypto::sign(message.as_bytes(), &key, Algorithm::RS256).unwrap();
    format!("{message}.{signature}")
}
