//! A rate limit has one scope, whichever key the document uses.

use std::{collections::BTreeMap, fmt};

use schemars::{JsonSchema, Schema};
use serde::{
    de::{Error as _, MapAccess, Visitor},
    Deserialize, Deserializer, Serialize, Serializer,
};
use serde_json::{json, Value};

use super::{AdmissionMode, AdmissionRateLimit, RefusalSpec};

#[derive(JsonSchema)]
#[schemars(with = "Option<u32>", extend("minimum" = 1))]
pub(super) struct RateLimitAmount;

/// One entry of a rate limit's `tenants`: a named tenant's own amounts for
/// a minute, each as the limit's amount of that name, from 1 to 4294967295.
/// An entry states only amounts that the limit states; the limit's amount
/// stands where the entry states none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(extend("minProperties" = 1))]
#[non_exhaustive]
pub struct TenantRateLimit {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "RateLimitAmount")]
    pub requests_per_minute: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "RateLimitAmount")]
    pub tokens_per_minute: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "RateLimitAmount")]
    pub uncached_tokens_per_minute: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "RateLimitAmount")]
    pub cached_tokens_per_minute: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "RateLimitAmount")]
    pub output_tokens_per_minute: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "RateLimitAmount")]
    pub input_tokens_per_minute: Option<u32>,
}

impl TenantRateLimit {
    /// The entry's six amounts, in the order of [`AdmissionRateLimit::amounts`].
    pub(crate) const fn amounts(&self) -> [Option<u32>; 6] {
        [
            self.requests_per_minute,
            self.tokens_per_minute,
            self.output_tokens_per_minute,
            self.uncached_tokens_per_minute,
            self.cached_tokens_per_minute,
            self.input_tokens_per_minute,
        ]
    }
}

const AMOUNT_NAMES: [&str; 6] = [
    "requests_per_minute",
    "tokens_per_minute",
    "output_tokens_per_minute",
    "uncached_tokens_per_minute",
    "cached_tokens_per_minute",
    "input_tokens_per_minute",
];

#[derive(Clone, Copy, Deserialize)]
#[serde(field_identifier, rename_all = "snake_case")]
#[expect(clippy::enum_variant_names, reason = "the six spec field names")]
enum TenantField {
    RequestsPerMinute,
    TokensPerMinute,
    OutputTokensPerMinute,
    UncachedTokensPerMinute,
    CachedTokensPerMinute,
    InputTokensPerMinute,
}

impl<'de> Deserialize<'de> for TenantRateLimit {
    // By hand, from a map alone: a derived reader would take a list of amounts by position too.
    fn deserialize<D: Deserializer<'de>>(reader: D) -> Result<Self, D::Error> {
        struct Entry;
        impl<'de> Visitor<'de> for Entry {
            type Value = TenantRateLimit;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a map")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut seen = [None; 6];
                while let Some(field) = map.next_key::<TenantField>()? {
                    let at = field as usize;
                    if seen[at].is_some() {
                        let name = AMOUNT_NAMES[at];
                        let msg = format!("the key `{name}` is written twice");
                        return Err(A::Error::custom(msg));
                    }
                    seen[at] = Some(map.next_value()?);
                }
                let [r, t, o, u, c, i] = seen.map(Option::flatten);
                Ok(TenantRateLimit {
                    requests_per_minute: r,
                    tokens_per_minute: t,
                    output_tokens_per_minute: o,
                    uncached_tokens_per_minute: u,
                    cached_tokens_per_minute: c,
                    input_tokens_per_minute: i,
                })
            }
        }
        reader.deserialize_map(Entry)
    }
}

/// Whose budget a rate limit of an admission is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum RateLimitBy {
    /// Each tenant's own: one budget for each tenant a request states.
    #[default]
    Tenant,
    /// The admission's: one budget for every request of the bindings that
    /// name the admission.
    Admission,
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde passes the field by reference"
)]
pub(super) fn write_shared<S: Serializer>(
    by: &RateLimitBy,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.serialize_bool(*by == RateLimitBy::Admission)
}

pub(super) fn scope_keys(schema: &mut Schema) {
    if let Some(Value::Object(fields)) = schema.get_mut("properties") {
        let shared = json!({
            "description": "Share one budget across the admission. By default each tenant has its own budget.",
            "type": "boolean",
            "default": false
        });
        fields.insert("shared".to_owned(), shared);
    }
    schema.insert("not".to_owned(), json!({ "required": ["shared", "by"] }));
}

// A missing key takes the default. An explicit null is invalid.
fn present<'de, D: Deserializer<'de>, T: Deserialize<'de>>(read: D) -> Result<Option<T>, D::Error> {
    T::deserialize(read).map(Some)
}

impl<'de> Deserialize<'de> for AdmissionRateLimit {
    fn deserialize<D: Deserializer<'de>>(reader: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields, rename = "AdmissionRateLimit")]
        struct Fields {
            #[serde(default, deserialize_with = "present")]
            shared: Option<bool>,
            #[serde(default, deserialize_with = "present")]
            by: Option<RateLimitBy>,
            requests_per_minute: Option<u32>,
            tokens_per_minute: Option<u32>,
            uncached_tokens_per_minute: Option<u32>,
            cached_tokens_per_minute: Option<u32>,
            output_tokens_per_minute: Option<u32>,
            input_tokens_per_minute: Option<u32>,
            #[serde(default = "AdmissionRateLimit::default_burst")]
            burst_s: u32,
            #[serde(default)]
            mode: AdmissionMode,
            #[serde(default, deserialize_with = "super::keyed_once")]
            tenants: BTreeMap<String, TenantRateLimit>,
            #[serde(default)]
            refusal: RefusalSpec,
        }

        const BOTH_KEYS: &str = "a rate limit cannot set both `shared` and `by`";
        let fields = Fields::deserialize(reader)?;
        let by = match (fields.shared, fields.by) {
            (Some(_), Some(_)) => return Err(D::Error::custom(BOTH_KEYS)),
            (None, Some(by)) => by,
            (Some(true), None) => RateLimitBy::Admission,
            (Some(false) | None, None) => RateLimitBy::Tenant,
        };
        Ok(Self {
            by,
            requests_per_minute: fields.requests_per_minute,
            tokens_per_minute: fields.tokens_per_minute,
            uncached_tokens_per_minute: fields.uncached_tokens_per_minute,
            cached_tokens_per_minute: fields.cached_tokens_per_minute,
            output_tokens_per_minute: fields.output_tokens_per_minute,
            input_tokens_per_minute: fields.input_tokens_per_minute,
            burst_s: fields.burst_s,
            mode: fields.mode,
            tenants: fields.tenants,
            refusal: fields.refusal,
        })
    }
}
