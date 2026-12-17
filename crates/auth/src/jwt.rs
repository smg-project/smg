//! Control plane JWT validation with optional replay protection.
//! The JWKS provider checks endpoint URLs for SSRF.

use std::{
    collections::HashMap,
    num::NonZeroUsize,
    sync::Arc,
    time::{Duration, Instant},
};

use jsonwebtoken::{decode, decode_header, Algorithm, TokenData, Validation};
use lru::LruCache;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tracing::{debug, warn};

use crate::{
    config::{JwtConfig, Role},
    jwks::{self, JwksError, JwksProvider},
};

/// Default size for JTI cache (number of tokens to track)
const DEFAULT_JTI_CACHE_SIZE: usize = 10_000;

/// Decode each token with its key's algorithm alone.
const SUPPORTED_ALGORITHMS: [Algorithm; 5] = [
    Algorithm::RS256,
    Algorithm::RS384,
    Algorithm::RS512,
    Algorithm::ES256,
    Algorithm::ES384,
];

#[derive(Debug, thiserror::Error)]
pub enum JwtValidatorError {
    #[error("Invalid token format")]
    InvalidFormat,

    #[error("Token header missing 'kid' claim")]
    MissingKid,

    #[error("Failed to get signing key: {0}")]
    KeyError(#[from] JwksError),

    #[error("Unsupported algorithm: {0:?}")]
    UnsupportedAlgorithm(Algorithm),

    #[error("Token validation failed: {0}")]
    ValidationFailed(String),

    #[error("Failed to decode token: {0}")]
    DecodeFailed(#[from] jsonwebtoken::errors::Error),

    #[error("Failed to extract role from claims")]
    RoleExtractionFailed,

    #[error("No role mapping found for: {0}")]
    NoRoleMapping(String),

    #[error("Algorithm mismatch: token uses {token_alg:?} but key requires {key_alg:?}")]
    AlgorithmMismatch {
        token_alg: Algorithm,
        key_alg: Algorithm,
    },

    #[error("Token replay detected: JTI '{0}' has already been used")]
    TokenReplay(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct StandardClaims {
    /// Subject (user ID)
    pub sub: Option<String>,

    /// Issuer
    pub iss: Option<String>,

    #[serde(default)]
    pub aud: Audience,

    /// Expiration in Unix seconds.
    pub exp: Option<u64>,

    /// Issued at
    pub iat: Option<u64>,

    /// Not before
    pub nbf: Option<u64>,

    /// JWT ID
    pub jti: Option<String>,

    pub email: Option<String>,

    pub name: Option<String>,

    /// Preferred username (OIDC claim)
    pub preferred_username: Option<String>,

    #[serde(flatten)]
    pub extra: HashMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(untagged)]
pub(crate) enum Audience {
    Single(String),
    Multiple(Vec<String>),
    #[default]
    None,
}

impl Audience {
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "public API reserved for production use; currently only exercised by tests"
        )
    )]
    pub fn contains(&self, aud: &str) -> bool {
        match self {
            Audience::Single(s) => s == aud,
            Audience::Multiple(v) => v.iter().any(|s| s == aud),
            Audience::None => false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ValidatedToken {
    /// Uses `sub`, then email, then preferred username, falling back to `unknown`.
    pub subject: String,

    pub issuer: String,

    pub role: Role,

    pub email: Option<String>,

    /// Display name if present
    pub name: Option<String>,
}

struct JtiCacheEntry {
    expires_at: Instant,
}

pub struct JwtValidator {
    jwks_provider: Arc<JwksProvider>,

    config: JwtConfig,

    /// Build settings once per algorithm so validation can borrow them without copying.
    validations: Vec<(Algorithm, Validation)>,

    /// Maps JWT IDs to cache entry expiration times for replay protection.
    jti_cache: Option<Mutex<LruCache<String, JtiCacheEntry>>>,

    enable_jti_check: bool,
}

impl JwtValidator {
    pub(crate) fn new_with_options(
        config: JwtConfig,
        jwks_provider: Arc<JwksProvider>,
        enable_jti_check: bool,
    ) -> Self {
        let mut shared = Validation::default();

        // Require both `iss` and `aud` because jsonwebtoken skips the corresponding
        // check for each missing claim.
        shared.set_required_spec_claims(&["exp", "iss", "aud"]);

        shared.set_audience(&[&config.audience]);

        shared.set_issuer(&[&config.issuer]);

        shared.leeway = config.leeway_secs;

        // jsonwebtoken leaves `nbf` validation off by default. Keep the claim optional
        // but enforce it when present, with the same clock skew tolerance as `exp`.
        shared.validate_nbf = true;

        let validations = SUPPORTED_ALGORITHMS
            .iter()
            .map(|&algorithm| {
                let mut validation = shared.clone();
                validation.algorithms = vec![algorithm];
                (algorithm, validation)
            })
            .collect();

        let jti_cache = if enable_jti_check {
            let cache_size = NonZeroUsize::new(DEFAULT_JTI_CACHE_SIZE).unwrap_or(NonZeroUsize::MIN);
            Some(Mutex::new(LruCache::new(cache_size)))
        } else {
            None
        };

        Self {
            jwks_provider,
            config,
            validations,
            jti_cache,
            enable_jti_check,
        }
    }

    /// Disables replay checks. Uses OIDC discovery unless `jwks_uri` is set.
    pub async fn from_config(config: JwtConfig) -> Result<Self, JwtValidatorError> {
        Self::from_config_with_options(config, false).await
    }

    /// Enable replay protection with `enable_jti_check` for tokens carrying a `jti`.
    pub async fn from_config_with_options(
        config: JwtConfig,
        enable_jti_check: bool,
    ) -> Result<Self, JwtValidatorError> {
        let ttl = Duration::from_secs(config.jwks_cache_ttl_secs);

        let jwks_provider = if let Some(jwks_uri) = &config.jwks_uri {
            Arc::new(JwksProvider::new(jwks_uri.clone(), ttl)?)
        } else {
            Arc::new(JwksProvider::from_issuer(&config.issuer, ttl).await?)
        };

        Ok(Self::new_with_options(
            config,
            jwks_provider,
            enable_jti_check,
        ))
    }

    pub async fn validate(&self, token: &str) -> Result<ValidatedToken, JwtValidatorError> {
        let header = decode_header(token)?;
        let kid = header.kid.ok_or(JwtValidatorError::MissingKid)?;
        let token_algorithm = header.alg;

        debug!(
            "Validating JWT with kid: {}, alg: {:?}",
            kid, token_algorithm
        );

        let key = self.jwks_provider.get_key(&kid).await?;
        let key_algorithm = match &key.parsed {
            Some(parsed) => parsed.algorithm,
            None => jwks::key_algorithm(&key.jwk)?,
        };

        // Prevent algorithm confusion. Even for an unparsed key, report a mismatch
        // before attempting to build the decoding key here.
        if token_algorithm != key_algorithm {
            warn!(
                "Algorithm mismatch: token uses {:?} but key requires {:?}",
                token_algorithm, key_algorithm
            );
            return Err(JwtValidatorError::AlgorithmMismatch {
                token_alg: token_algorithm,
                key_alg: key_algorithm,
            });
        }

        let fresh;
        let decoding_key = match &key.parsed {
            Some(parsed) => &parsed.decoding_key,
            None => {
                fresh = jwks::decoding_key(&key.jwk)?;
                &fresh
            }
        };

        let validation = self
            .validations
            .iter()
            .find(|(algorithm, _)| *algorithm == key_algorithm)
            .map(|(_, validation)| validation)
            .ok_or(JwtValidatorError::UnsupportedAlgorithm(key_algorithm))?;
        let token_data: TokenData<StandardClaims> = decode(token, decoding_key, validation)?;

        let claims = token_data.claims;

        if self.enable_jti_check {
            if let Some(jti) = &claims.jti {
                self.check_jti_replay(jti, &claims)?;
            }
        }

        let subject = claims
            .sub
            .clone()
            .or_else(|| claims.email.clone())
            .or_else(|| claims.preferred_username.clone())
            .unwrap_or_else(|| "unknown".to_string());

        let issuer = claims
            .iss
            .clone()
            .unwrap_or_else(|| self.config.issuer.clone());

        let role = self.extract_role(&claims);

        debug!(
            "JWT validated: subject={}, issuer={}, role={:?}",
            subject, issuer, role
        );

        Ok(ValidatedToken {
            subject,
            issuer,
            role,
            email: claims.email.clone(),
            name: claims.name.clone(),
        })
    }

    fn check_jti_replay(
        &self,
        jti: &str,
        claims: &StandardClaims,
    ) -> Result<(), JwtValidatorError> {
        let Some(cache) = &self.jti_cache else {
            return Ok(());
        };

        let mut cache = cache.lock();

        let now = Instant::now();

        if let Some(entry) = cache.get(jti) {
            if entry.expires_at > now {
                return Err(JwtValidatorError::TokenReplay(jti.to_string()));
            }
            cache.pop(jti);
        }

        let expires_at = if let Some(exp) = claims.exp {
            let exp_duration = Duration::from_secs(exp);
            let now_unix = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default();

            if exp_duration > now_unix {
                now + (exp_duration - now_unix)
            } else {
                // Track the ID briefly even if `exp` has passed.
                now + Duration::from_secs(60)
            }
        } else {
            // Default to one hour without `exp`.
            now + Duration::from_secs(3600)
        };

        cache.put(jti.to_string(), JtiCacheEntry { expires_at });

        Ok(())
    }

    /// See [`JwtConfig::role_claim`] for when alternate claims apply.
    fn extract_role(&self, claims: &StandardClaims) -> Role {
        let role_value = claims.extra.get(&self.config.role_claim);

        let role_strings: Vec<String> = match role_value {
            Some(serde_json::Value::String(s)) => vec![s.clone()],
            Some(serde_json::Value::Array(arr)) => arr
                .iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect(),
            None if !self.config.role_mapping.is_empty() => {
                let alternates = ["role", "roles", "groups", "group"];
                let mut found = Vec::new();
                for alt in alternates {
                    if let Some(v) = claims.extra.get(alt) {
                        match v {
                            serde_json::Value::String(s) => found.push(s.clone()),
                            serde_json::Value::Array(arr) => found
                                .extend(arr.iter().filter_map(|v| v.as_str().map(String::from))),
                            _ => {}
                        }
                    }
                }
                found
            }
            _ => Vec::new(),
        };

        if self.config.role_mapping.is_empty() {
            for role_str in &role_strings {
                if let Ok(role) = role_str.parse::<Role>() {
                    return role;
                }
            }
            warn!("No role found in JWT claims, defaulting to User");
            return Role::User;
        }

        for role_str in &role_strings {
            if let Some(role) = self.config.role_mapping.get(role_str) {
                return *role;
            }
        }

        warn!(
            "No matching role mapping found for {:?}, defaulting to User",
            role_strings
        );
        Role::User
    }

    pub fn config(&self) -> &JwtConfig {
        &self.config
    }
}

/// Loopback JWKS and signed tokens shared by validator and middleware tests.
#[cfg(test)]
#[path = "../tests/unit/jwt/test_support.rs"]
pub(crate) mod test_support;

#[cfg(test)]
#[path = "../tests/unit/jwt/tests.rs"]
mod tests;
