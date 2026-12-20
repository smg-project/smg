#![expect(
    clippy::unwrap_used,
    clippy::print_stderr,
    reason = "a test that stops on a broken setup and prints the counts it pins"
)]

mod common;

use axum::{routing::get, Json, Router};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use common::counting_alloc::{allocations_during, Counting};
use jsonwebtoken::{encode, get_current_timestamp, Algorithm, EncodingKey, Header};
use rsa::{
    pkcs8::{EncodePrivateKey, LineEnding},
    traits::PublicKeyParts,
    Generate, PrivateKey,
};
use serde_json::{json, Value};
use smg_auth::{JwtConfig, JwtValidator};
use tokio::{net::TcpListener, runtime::Runtime};

#[global_allocator]
static GLOBAL: Counting = Counting;

const ISSUER: &str = "https://issuer.example.com";
const AUDIENCE: &str = "smg";

struct KeyPair {
    private_key_pem: String,
    n: String,
    e: String,
}

fn key_pair() -> KeyPair {
    let private_key = PrivateKey::generate();
    KeyPair {
        private_key_pem: private_key
            .to_pkcs8_pem(LineEnding::LF)
            .unwrap()
            .to_string(),
        n: URL_SAFE_NO_PAD.encode(private_key.n_bytes()),
        e: URL_SAFE_NO_PAD.encode(private_key.e_bytes()),
    }
}

fn jwk(pair: &KeyPair, kid: &str) -> Value {
    json!({ "kty": "RSA", "use": "sig", "alg": "RS256", "kid": kid, "n": pair.n, "e": pair.e })
}

#[expect(
    clippy::disallowed_methods,
    reason = "the server lives exactly as long as the test"
)]
async fn serve(keys: Vec<Value>) -> String {
    let jwks = json!({ "keys": keys });
    let app = Router::new().route(
        "/jwks.json",
        get(move || {
            let jwks = jwks.clone();
            async move { Json(jwks) }
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let uri = format!(
        "http://127.0.0.1:{}/jwks.json",
        listener.local_addr().unwrap().port()
    );
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    uri
}

fn token(pair: &KeyPair, kid: &str) -> String {
    let now = get_current_timestamp();
    let claims = json!({
        "iss": ISSUER,
        "aud": AUDIENCE,
        "sub": "alice",
        "iat": now,
        "exp": now + 3600,
        "roles": ["admin"],
    });
    let mut header = Header::new(Algorithm::RS256);
    header.kid = Some(kid.to_string());
    let key = EncodingKey::from_rsa_pem(pair.private_key_pem.as_bytes()).unwrap();
    encode(&header, &claims, &key).unwrap()
}

async fn validator(jwks_uri: String) -> JwtValidator {
    let config = JwtConfig::new(ISSUER, AUDIENCE).with_jwks_uri(jwks_uri);
    JwtValidator::from_config(config).await.unwrap()
}

/// A check on a cached set awaits nothing that yields, so it runs wholly on the test's thread; the
/// runtime's threads only serve the key sets.
fn calls_per_check(rt: &Runtime, validator: &JwtValidator, token: &str) -> usize {
    let (validated, calls) = allocations_during(|| rt.block_on(validator.validate(token)).unwrap());
    assert_eq!(validated.subject, "alice");
    calls
}

#[test]
fn a_token_check_costs_the_same_on_a_set_of_one_key_and_of_four() {
    let rt = Runtime::new().unwrap();
    let pair = key_pair();
    let one = rt.block_on(serve(vec![jwk(&pair, "k1")]));
    let four = rt.block_on(serve(
        ["k1", "k2", "k3", "k4"]
            .iter()
            .map(|kid| jwk(&pair, kid))
            .collect(),
    ));
    let on_one = rt.block_on(validator(one));
    let on_four = rt.block_on(validator(four));
    let token = token(&pair, "k1");

    for validator in [&on_one, &on_four] {
        assert_eq!(
            rt.block_on(validator.validate(&token)).unwrap().subject,
            "alice"
        );
    }
    let ((), runtime_own) = allocations_during(|| rt.block_on(async {}));
    let one_calls = calls_per_check(&rt, &on_one, &token);
    let four_calls = calls_per_check(&rt, &on_four, &token);
    eprintln!(
        "allocation calls per token check on a cached set: one key {one_calls}, four keys {four_calls} (the runtime's own block_on: {runtime_own})"
    );
    assert_eq!(
        four_calls, one_calls,
        "a token's check must not grow with the cached key set: the set is borrowed per token, never copied"
    );
}
