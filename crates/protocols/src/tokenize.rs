//! Tokenize and Detokenize API protocol types
//!
//! These types mirror the serving engine's Python implementation for compatibility.
//! See: its srt/entrypoints/openai/protocol.py

use serde::{
    de::{self, SeqAccess, Visitor},
    ser::{SerializeSeq, SerializeStruct},
    Deserialize, Deserializer, Serialize, Serializer,
};
use validator::{Validate, ValidateArgs, ValidationErrors};

use super::{
    common::{
        cautious_capacity, deserialize_string_or_array, drain_seq, drain_seq_and_untagged_err,
        untagged_enum_err, untagged_reject_other, FromStringOrArray,
    },
    validated::Normalizable,
};

/// Request schema for the /v1/tokenize endpoint
///
/// Supports both single string and batch tokenization. It declares no
/// validation rule: the validated extractor reads it for the gateway's error
/// envelope on a body that does not parse or does not match the type.
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
pub struct TokenizeRequest {
    /// Model name for tokenizer selection
    pub model: String,

    /// Text(s) to tokenize - can be a single string or array of strings
    pub prompt: StringOrArray,
}

impl Validate for TokenizeRequest {
    #[inline]
    fn validate(&self) -> Result<(), ValidationErrors> {
        Ok(())
    }
}

impl<'v_a> ValidateArgs<'v_a> for TokenizeRequest {
    type Args = ();

    #[inline]
    fn validate_with_args(&self, (): Self::Args) -> Result<(), ValidationErrors> {
        Ok(())
    }
}

impl Normalizable for TokenizeRequest {}

#[cfg(feature = "axum")]
impl TokenizeRequest {
    #[inline(always)]
    pub(crate) fn wire_default() -> Self {
        Self {
            model: String::new(),
            prompt: StringOrArray::Single(String::new()),
        }
    }

    #[inline(never)]
    pub(crate) fn try_deserialize_fast(text: &str, req: &mut Self) -> Option<()> {
        use crate::rerank::fast_json::{
            mark, obj_next, read_key_slow, read_str, read_str_array, skip_unknown, skip_ws,
        };

        let mut s = skip_ws(skip_ws(text).strip_prefix('{')?);
        let mut seen = 0u8;
        loop {
            let (key, val_s) = if let Some(a) = s.strip_prefix(r#""model":"#) {
                (0u8, skip_ws(a))
            } else if let Some(a) = s.strip_prefix(r#""prompt":"#) {
                (1, skip_ws(a))
            } else {
                let (k, a) = read_key_slow(s)?;
                (
                    match &*k {
                        "model" => 0,
                        "prompt" => 1,
                        _ => 2,
                    },
                    a,
                )
            };
            s = match key {
                0 => {
                    mark(&mut seen, 1)?;
                    read_str(val_s, &mut req.model)?
                }
                1 => {
                    mark(&mut seen, 2)?;
                    if let (true, StringOrArray::Single(slot)) =
                        (val_s.starts_with('"'), &mut req.prompt)
                    {
                        read_str(val_s, slot)?
                    } else {
                        let (arr, rest) = read_str_array(val_s)?;
                        req.prompt = StringOrArray::Array(arr);
                        rest
                    }
                }
                _ => skip_unknown(val_s)?,
            };
            let Some(n) = obj_next(s)? else { break };
            s = n;
        }
        (seen == 3).then_some(())
    }
}

/// Response schema for the /v1/tokenize endpoint
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct TokenizeResponse {
    /// Token IDs - single list for single input, nested list for batch
    pub tokens: TokensResult,

    /// Token count(s) - single int for single input, list for batch
    pub count: CountResult,

    /// Character count(s) of input - single int for single input, list for batch
    pub char_count: CountResult,
}

/// Token IDs result - either single or batch
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum TokensResult {
    Single(Vec<u32>),
    Batch(Vec<Vec<u32>>),
}

/// Count result - either single or batch
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum CountResult {
    Single(i32),
    Batch(Vec<i32>),
}

// Distinct `SLOT` per field (0..=2 on TokenizeResponse) gives each `serialize_field`
// specialization one caller so it inlines into `to_writer`.
struct SerSlot<'a, const SLOT: u8, T: ?Sized>(&'a T);

impl<const SLOT: u8, T: Serialize + ?Sized> Serialize for SerSlot<'_, SLOT, T> {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}

#[inline(never)]
fn serialize_u32_slice<S: Serializer>(tokens: &[u32], serializer: S) -> Result<S::Ok, S::Error> {
    let mut seq = serializer.serialize_seq(Some(tokens.len()))?;
    for token in tokens {
        seq.serialize_element(token)?;
    }
    seq.end()
}

impl Serialize for TokensResult {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Single(tokens) => serialize_u32_slice(tokens, serializer),
            Self::Batch(batch) => batch.serialize(serializer),
        }
    }
}

impl Serialize for CountResult {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Single(n) => serializer.serialize_i32(*n),
            Self::Batch(counts) => counts.serialize(serializer),
        }
    }
}

impl Serialize for TokenizeResponse {
    #[inline]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self {
            tokens,
            count,
            char_count,
        } = self;
        let mut state = serializer.serialize_struct("TokenizeResponse", 3)?;
        state.serialize_field("tokens", &SerSlot::<0, _>(tokens))?;
        state.serialize_field("count", &SerSlot::<1, _>(count))?;
        state.serialize_field("char_count", &SerSlot::<2, _>(char_count))?;
        state.end()
    }
}

/// Request schema for the /v1/detokenize endpoint
///
/// Supports both single sequence and batch detokenization. It declares no
/// validation rule, as [`TokenizeRequest`] does not.
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
pub struct DetokenizeRequest {
    /// Model name for tokenizer selection
    pub model: String,

    /// Token IDs to detokenize - single list or batch (list of lists)
    pub tokens: TokensInput,

    /// Whether to skip special tokens (e.g., padding or EOS) during decoding
    #[serde(default = "default_true")]
    pub skip_special_tokens: bool,
}

impl Validate for DetokenizeRequest {
    #[inline]
    fn validate(&self) -> Result<(), ValidationErrors> {
        Ok(())
    }
}

impl<'v_a> ValidateArgs<'v_a> for DetokenizeRequest {
    type Args = ();

    #[inline]
    fn validate_with_args(&self, (): Self::Args) -> Result<(), ValidationErrors> {
        Ok(())
    }
}

impl Normalizable for DetokenizeRequest {}

/// Token input - either single sequence or batch
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum TokensInput {
    /// Single sequence of token IDs
    Single(Vec<u32>),
    /// Batch of token sequences
    Batch(Vec<Vec<u32>>),
}

macro_rules! u32_id_visitors {
    ($ok:path, $inv:path) => {
        #[inline]
        fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
            Ok(u32::try_from(v).map_or($inv, $ok))
        }
        fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
            Ok(u32::try_from(v).map_or($inv, $ok))
        }
        fn visit_u128<E: de::Error>(self, v: u128) -> Result<Self::Value, E> {
            Ok(u32::try_from(v).map_or($inv, $ok))
        }
        fn visit_i128<E: de::Error>(self, v: i128) -> Result<Self::Value, E> {
            Ok(u32::try_from(v).map_or($inv, $ok))
        }
    };
}

enum TokenIdOrInvalid {
    Id(u32),
    Invalid,
}

impl<'de> Deserialize<'de> for TokenIdOrInvalid {
    #[inline]
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct TokenIdVisitor;

        impl<'de> Visitor<'de> for TokenIdVisitor {
            type Value = TokenIdOrInvalid;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a u32 token id")
            }

            u32_id_visitors!(TokenIdOrInvalid::Id, TokenIdOrInvalid::Invalid);
            untagged_reject_other!(Ok(TokenIdOrInvalid::Invalid), str, seq);
        }

        deserializer.deserialize_any(TokenIdVisitor)
    }
}

fn read_u32_vec<'de, A: SeqAccess<'de>>(mut seq: A) -> Result<Option<Vec<u32>>, A::Error> {
    let mut ids = Vec::with_capacity(cautious_capacity::<u32>(seq.size_hint(), 0));
    while let Some(elem) = seq.next_element::<TokenIdOrInvalid>()? {
        match elem {
            TokenIdOrInvalid::Id(id) => ids.push(id),
            TokenIdOrInvalid::Invalid => {
                drain_seq(seq)?;
                return Ok(None);
            }
        }
    }
    Ok(Some(ids))
}

enum TokenInputElem {
    Id(u32),
    Ids(Vec<u32>),
    Invalid,
}

impl<'de> Deserialize<'de> for TokenInputElem {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct TokenInputElemVisitor;

        impl<'de> Visitor<'de> for TokenInputElemVisitor {
            type Value = TokenInputElem;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a token id or an array of token ids")
            }

            u32_id_visitors!(TokenInputElem::Id, TokenInputElem::Invalid);

            fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
                Ok(read_u32_vec(seq)?.map_or(TokenInputElem::Invalid, TokenInputElem::Ids))
            }

            untagged_reject_other!(Ok(TokenInputElem::Invalid), str);
        }

        deserializer.deserialize_any(TokenInputElemVisitor)
    }
}

impl<'de> Deserialize<'de> for TokensInput {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct TokensInputVisitor;

        impl<'de> Visitor<'de> for TokensInputVisitor {
            type Value = TokensInput;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("an array of token ids or an array of token id arrays")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                // Empty array matches Single first, preserving untagged variant order.
                let Some(first) = seq.next_element::<TokenInputElem>()? else {
                    return Ok(TokensInput::Single(Vec::new()));
                };
                match first {
                    TokenInputElem::Id(id) => {
                        let mut ids =
                            Vec::with_capacity(cautious_capacity::<u32>(seq.size_hint(), 1));
                        ids.push(id);
                        while let Some(elem) = seq.next_element::<TokenIdOrInvalid>()? {
                            match elem {
                                TokenIdOrInvalid::Id(v) => ids.push(v),
                                TokenIdOrInvalid::Invalid => {
                                    return drain_seq_and_untagged_err(seq, "TokensInput");
                                }
                            }
                        }
                        Ok(TokensInput::Single(ids))
                    }
                    TokenInputElem::Ids(head) => {
                        let mut seqs =
                            Vec::with_capacity(cautious_capacity::<Vec<u32>>(seq.size_hint(), 1));
                        seqs.push(head);
                        while let Some(elem) = seq.next_element::<TokenInputElem>()? {
                            match elem {
                                TokenInputElem::Ids(v) => seqs.push(v),
                                TokenInputElem::Id(_) | TokenInputElem::Invalid => {
                                    return drain_seq_and_untagged_err(seq, "TokensInput");
                                }
                            }
                        }
                        Ok(TokensInput::Batch(seqs))
                    }
                    TokenInputElem::Invalid => drain_seq_and_untagged_err(seq, "TokensInput"),
                }
            }

            untagged_reject_other!(Err(untagged_enum_err("TokensInput")), ints, str);
        }

        deserializer.deserialize_any(TokensInputVisitor)
    }
}

impl TokensInput {
    /// Check if this is a batch input
    pub fn is_batch(&self) -> bool {
        matches!(self, TokensInput::Batch(_))
    }

    /// Get the sequences (always returns a vec of vecs for uniform processing)
    pub fn sequences(&self) -> Vec<&[u32]> {
        match self {
            TokensInput::Single(seq) => vec![seq.as_slice()],
            TokensInput::Batch(seqs) => seqs.iter().map(|s| s.as_slice()).collect(),
        }
    }
}

/// Response schema for the /v1/detokenize endpoint
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DetokenizeResponse {
    /// Decoded text - single string for single input, list for batch
    pub text: TextResult,
}

/// Text result - either single or batch
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum TextResult {
    Single(String),
    Batch(Vec<String>),
}

/// Request schema for adding a tokenizer
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
pub struct AddTokenizerRequest {
    /// Name to register the tokenizer under
    pub name: String,

    /// Source: either a local path or HuggingFace model ID
    pub source: String,

    /// Optional path to chat template file
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chat_template_path: Option<String>,
}

/// Response schema for adding a tokenizer (async)
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AddTokenizerResponse {
    /// Unique identifier for the tokenizer (UUID)
    pub id: String,
    /// Status of the request: "pending", "processing", "completed", "failed"
    pub status: String,
    pub message: String,
    /// Vocabulary size of the loaded tokenizer (only set on completion)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vocab_size: Option<usize>,
}

/// Response schema for listing tokenizers
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ListTokenizersResponse {
    pub tokenizers: Vec<TokenizerInfo>,
}

/// Information about a registered tokenizer
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TokenizerInfo {
    /// Unique identifier (UUID)
    pub id: String,
    /// User-provided name
    pub name: String,
    /// Source path or HuggingFace model ID
    pub source: String,
    pub vocab_size: usize,
}

/// Request schema for removing a tokenizer
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
pub struct RemoveTokenizerRequest {
    /// Name of the tokenizer to remove
    pub name: String,
}

/// Response schema for removing a tokenizer
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RemoveTokenizerResponse {
    pub success: bool,
    pub message: String,
}

/// String or array of strings (for flexible input)
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
#[schemars(rename = "TokenizeStringOrArray")]
#[serde(untagged)]
pub enum StringOrArray {
    Single(String),
    Array(Vec<String>),
}

impl FromStringOrArray for StringOrArray {
    #[inline]
    fn from_string(s: String) -> Self {
        Self::Single(s)
    }

    #[inline]
    fn from_array(v: Vec<String>) -> Self {
        Self::Array(v)
    }
}

impl<'de> Deserialize<'de> for StringOrArray {
    #[inline]
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserialize_string_or_array(deserializer)
    }
}

impl StringOrArray {
    /// Check if this is a batch (array) input
    pub fn is_batch(&self) -> bool {
        matches!(self, StringOrArray::Array(_))
    }

    /// Get all strings as a slice (converts single to vec)
    pub fn as_strings(&self) -> Vec<&str> {
        match self {
            StringOrArray::Single(s) => vec![s.as_str()],
            StringOrArray::Array(arr) => arr.iter().map(|s| s.as_str()).collect(),
        }
    }
}

fn default_true() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tokenize_request_requires_model() {
        let json = r#"{"prompt": "Hello world"}"#;
        let result = serde_json::from_str::<TokenizeRequest>(json);
        assert!(result.is_err(), "Should fail without model field");
    }

    #[test]
    fn test_tokenize_request_batch() {
        let json = r#"{"model": "llama", "prompt": ["Hello", "World"]}"#;
        let req: TokenizeRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.model, "llama");
        assert!(matches!(req.prompt, StringOrArray::Array(_)));
    }

    #[test]
    fn test_detokenize_request_requires_model() {
        let json = r#"{"tokens": [1, 2, 3]}"#;
        let result = serde_json::from_str::<DetokenizeRequest>(json);
        assert!(result.is_err(), "Should fail without model field");
    }

    #[test]
    fn test_detokenize_request_single() {
        let json = r#"{"model": "test-model", "tokens": [1, 2, 3]}"#;
        let req: DetokenizeRequest = serde_json::from_str(json).unwrap();
        assert!(matches!(req.tokens, TokensInput::Single(_)));
        assert!(req.skip_special_tokens);
    }

    #[test]
    fn test_detokenize_request_batch() {
        let json = r#"{"model": "test-model", "tokens": [[1, 2], [3, 4, 5]], "skip_special_tokens": false}"#;
        let req: DetokenizeRequest = serde_json::from_str(json).unwrap();
        assert!(matches!(req.tokens, TokensInput::Batch(_)));
        assert!(!req.skip_special_tokens);
    }

    #[test]
    fn test_tokenize_response_single() {
        let resp = TokenizeResponse {
            tokens: TokensResult::Single(vec![1, 2, 3]),
            count: CountResult::Single(3),
            char_count: CountResult::Single(11),
        };
        let json = serde_json::to_string(&resp).unwrap();
        assert!(json.contains("[1,2,3]"));
        assert!(json.contains("\"count\":3"));
        assert!(json.contains("\"char_count\":11"));
    }

    #[test]
    fn test_tokenize_response_batch() {
        let resp = TokenizeResponse {
            tokens: TokensResult::Batch(vec![vec![1, 2], vec![3, 4, 5]]),
            count: CountResult::Batch(vec![2, 3]),
            char_count: CountResult::Batch(vec![5, 5]),
        };
        let json = serde_json::to_string(&resp).unwrap();
        assert!(json.contains("[[1,2],[3,4,5]]"));
        assert!(json.contains("[2,3]"));
    }

    #[test]
    fn test_direct_deserialize_parity_edges() {
        let rev: TokenizeRequest =
            serde_json::from_str(r#"{"extra":{"k":[1,2]},"prompt":[],"model":"m"}"#).unwrap();
        assert_eq!(rev.model, "m");
        assert!(matches!(rev.prompt, StringOrArray::Array(ref v) if v.is_empty()));

        let tuple: TokenizeRequest = serde_json::from_str(r#"["m","hi"]"#).unwrap();
        assert_eq!(tuple.model, "m");
        assert!(matches!(tuple.prompt, StringOrArray::Single(ref s) if s == "hi"));

        let escaped: TokenizeRequest =
            serde_json::from_str(r#"{"\u006dodel":"m","prompt":"a\nb"}"#).unwrap();
        assert_eq!(escaped.model, "m");
        assert!(matches!(escaped.prompt, StringOrArray::Single(ref s) if s == "a\nb"));

        for bad in [
            r#"{"model":"a","model":"b","prompt":"x"}"#,
            r#"{"model":"m","prompt":"a","prompt":"b"}"#,
            r#"{"model":"m"}"#,
            r#"{"model":"m","prompt":null}"#,
            r#"{"model":"m","prompt":123}"#,
            r#"{"model":"m","prompt":{"a":1}}"#,
            r#"{"model":"m","prompt":[123]}"#,
            r#"{"model":"m","prompt":["ok",null]}"#,
        ] {
            assert!(
                serde_json::from_str::<TokenizeRequest>(bad).is_err(),
                "{bad}"
            );
        }

        let empty_tokens: TokensInput = serde_json::from_str("[]").unwrap();
        assert!(matches!(empty_tokens, TokensInput::Single(ref v) if v.is_empty()));

        let nested_empty: TokensInput = serde_json::from_str("[[]]").unwrap();
        assert!(
            matches!(nested_empty, TokensInput::Batch(ref v) if v.len() == 1 && v[0].is_empty())
        );

        let max_u32: TokensInput = serde_json::from_str("[0,4294967295]").unwrap();
        assert!(matches!(max_u32, TokensInput::Single(ref v) if v == &[0, u32::MAX]));

        for bad in [
            "null",
            "123",
            r#""abc""#,
            "{}",
            "[-1]",
            "[4294967296]",
            "[1.5]",
            r#"["1"]"#,
            "[1,-1]",
            "[1,[2]]",
            "[[1],2]",
            "[[1],[-1]]",
            "[[[1]]]",
        ] {
            let err = serde_json::from_str::<TokensInput>(bad).unwrap_err();
            assert!(
                err.to_string()
                    .contains("data did not match any variant of untagged enum TokensInput"),
                "{bad}: {err}"
            );
        }

        let common_str: crate::common::StringOrArray = serde_json::from_str(r#""stop""#).unwrap();
        assert_eq!(
            common_str,
            crate::common::StringOrArray::String("stop".into())
        );
        let common_arr: crate::common::StringOrArray =
            serde_json::from_str(r#"["a","b"]"#).unwrap();
        assert_eq!(
            common_arr,
            crate::common::StringOrArray::Array(vec!["a".into(), "b".into()])
        );
        for bad in ["null", "1", "true", "{}", "[1]", r#"["a",false]"#] {
            let err = serde_json::from_str::<crate::common::StringOrArray>(bad).unwrap_err();
            assert!(
                err.to_string()
                    .contains("data did not match any variant of untagged enum StringOrArray"),
                "{bad}: {err}"
            );
        }

        // Draining after a mismatched element must preserve JSON syntax errors.
        for bad in [
            r#"{"model":"m","tokens":[-1,1e400]}"#,
            r#"{"model":"m","tokens":[1,"x","\udc00"]}"#,
        ] {
            let err = serde_json::from_str::<DetokenizeRequest>(bad).unwrap_err();
            assert_eq!(
                err.classify(),
                serde_json::error::Category::Syntax,
                "{bad}: {err}"
            );
        }
        for bad in [
            r#"{"model":"m","prompt":[1,1e400]}"#,
            r#"{"model":"m","prompt":["ok","\udc00"]}"#,
            r#"{"model":"m","prompt":{"a":1e400}}"#,
        ] {
            let err = serde_json::from_str::<TokenizeRequest>(bad).unwrap_err();
            assert_eq!(
                err.classify(),
                serde_json::error::Category::Syntax,
                "{bad}: {err}"
            );
        }
        for bad in ["[1,1e400]", r#"["ok","\udc00"]"#, r#"{"a":1e400}"#] {
            let err = serde_json::from_str::<crate::common::StringOrArray>(bad).unwrap_err();
            assert_eq!(
                err.classify(),
                serde_json::error::Category::Syntax,
                "{bad}: {err}"
            );
        }

        assert_eq!(cautious_capacity::<u32>(Some(1024), 1), 1024);
        assert_eq!(cautious_capacity::<u32>(Some(usize::MAX), 1), 1024);
        assert_eq!(cautious_capacity::<u32>(Some(10), 1), 11);
        assert_eq!(cautious_capacity::<u32>(None, 1), 0);
    }

    #[cfg(feature = "axum")]
    #[tokio::test]
    async fn drained_syntax_errors_keep_invalid_json_code() {
        use axum::{
            body::{to_bytes, Body},
            extract::FromRequest,
            http::{header::CONTENT_TYPE, Request, StatusCode},
        };

        use crate::validated::ValidatedJson;

        async fn rejection_code<T>(body: &'static str) -> String
        where
            T: de::DeserializeOwned + Validate + Normalizable + Send + 'static,
        {
            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(body))
                .unwrap();
            let resp = ValidatedJson::<T>::from_request(req, &())
                .await
                .err()
                .expect("malformed body must be rejected");
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
            let bytes = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
            let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            v["error"]["code"].as_str().unwrap().to_owned()
        }

        assert_eq!(
            rejection_code::<DetokenizeRequest>(r#"{"model":"m","tokens":[-1,1e400]}"#).await,
            "invalid_json"
        );
        assert_eq!(
            rejection_code::<TokenizeRequest>(r#"{"model":"m","prompt":["ok","\udc00"]}"#).await,
            "invalid_json"
        );
    }

    #[test]
    fn tokenize_and_detokenize_responses_serialize_matching_serde_model() {
        use std::fmt;

        use serde::ser;

        #[derive(Debug)]
        struct RecErr(String);
        impl fmt::Display for RecErr {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }
        impl std::error::Error for RecErr {}
        impl ser::Error for RecErr {
            fn custom<T: fmt::Display>(msg: T) -> Self {
                Self(msg.to_string())
            }
        }

        struct Rec {
            hr: bool,
            out: Vec<String>,
        }
        struct Comp<'a>(&'a mut Rec, &'static str);
        impl SerializeSeq for Comp<'_> {
            type Ok = ();
            type Error = RecErr;
            fn serialize_element<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecErr> {
                v.serialize(&mut *self.0)
            }
            fn end(self) -> Result<(), RecErr> {
                self.0.out.push(format!("end_{}", self.1));
                Ok(())
            }
        }
        impl SerializeStruct for Comp<'_> {
            type Ok = ();
            type Error = RecErr;
            fn serialize_field<T: ?Sized + Serialize>(
                &mut self,
                k: &'static str,
                v: &T,
            ) -> Result<(), RecErr> {
                self.0.out.push(format!("f({k})"));
                v.serialize(&mut *self.0)
            }
            fn skip_field(&mut self, k: &'static str) -> Result<(), RecErr> {
                self.0.out.push(format!("skip({k})"));
                Ok(())
            }
            fn end(self) -> Result<(), RecErr> {
                self.0.out.push(format!("end_{}", self.1));
                Ok(())
            }
        }
        impl<'a> Serializer for &'a mut Rec {
            type Ok = ();
            type Error = RecErr;
            type SerializeSeq = Comp<'a>;
            type SerializeTuple = ser::Impossible<(), RecErr>;
            type SerializeTupleStruct = ser::Impossible<(), RecErr>;
            type SerializeTupleVariant = ser::Impossible<(), RecErr>;
            type SerializeMap = ser::Impossible<(), RecErr>;
            type SerializeStruct = Comp<'a>;
            type SerializeStructVariant = ser::Impossible<(), RecErr>;
            fn is_human_readable(&self) -> bool {
                self.hr
            }
            fn serialize_bool(self, _: bool) -> Result<(), RecErr> {
                Err(ser::Error::custom("unexpected"))
            }
            fn serialize_i8(self, _: i8) -> Result<(), RecErr> {
                Err(ser::Error::custom("unexpected"))
            }
            fn serialize_i16(self, _: i16) -> Result<(), RecErr> {
                Err(ser::Error::custom("unexpected"))
            }
            fn serialize_i32(self, v: i32) -> Result<(), RecErr> {
                self.out.push(format!("i32({v})"));
                Ok(())
            }
            fn serialize_i64(self, _: i64) -> Result<(), RecErr> {
                Err(ser::Error::custom("unexpected"))
            }
            fn serialize_u8(self, _: u8) -> Result<(), RecErr> {
                Err(ser::Error::custom("unexpected"))
            }
            fn serialize_u16(self, _: u16) -> Result<(), RecErr> {
                Err(ser::Error::custom("unexpected"))
            }
            fn serialize_u32(self, v: u32) -> Result<(), RecErr> {
                self.out.push(format!("u32({v})"));
                Ok(())
            }
            fn serialize_u64(self, _: u64) -> Result<(), RecErr> {
                Err(ser::Error::custom("unexpected"))
            }
            fn serialize_f32(self, _: f32) -> Result<(), RecErr> {
                Err(ser::Error::custom("unexpected"))
            }
            fn serialize_f64(self, _: f64) -> Result<(), RecErr> {
                Err(ser::Error::custom("unexpected"))
            }
            fn serialize_char(self, _: char) -> Result<(), RecErr> {
                Err(ser::Error::custom("unexpected"))
            }
            fn serialize_str(self, v: &str) -> Result<(), RecErr> {
                self.out.push(format!("str({v:?})"));
                Ok(())
            }
            fn serialize_bytes(self, _: &[u8]) -> Result<(), RecErr> {
                Err(ser::Error::custom("unexpected"))
            }
            fn serialize_none(self) -> Result<(), RecErr> {
                Err(ser::Error::custom("unexpected"))
            }
            fn serialize_some<T: ?Sized + Serialize>(self, _: &T) -> Result<(), RecErr> {
                Err(ser::Error::custom("unexpected"))
            }
            fn serialize_unit(self) -> Result<(), RecErr> {
                Err(ser::Error::custom("unexpected"))
            }
            fn serialize_unit_struct(self, _: &'static str) -> Result<(), RecErr> {
                Err(ser::Error::custom("unexpected"))
            }
            fn serialize_unit_variant(
                self,
                _: &'static str,
                _: u32,
                _: &'static str,
            ) -> Result<(), RecErr> {
                Err(ser::Error::custom("unexpected"))
            }
            fn serialize_newtype_struct<T: ?Sized + Serialize>(
                self,
                _: &'static str,
                _: &T,
            ) -> Result<(), RecErr> {
                Err(ser::Error::custom("unexpected"))
            }
            fn serialize_newtype_variant<T: ?Sized + Serialize>(
                self,
                _: &'static str,
                _: u32,
                _: &'static str,
                _: &T,
            ) -> Result<(), RecErr> {
                Err(ser::Error::custom("unexpected"))
            }
            fn serialize_seq(self, len: Option<usize>) -> Result<Comp<'a>, RecErr> {
                self.out.push(format!("seq({len:?})"));
                Ok(Comp(self, "seq"))
            }
            fn serialize_tuple(self, _: usize) -> Result<Self::SerializeTuple, RecErr> {
                Err(ser::Error::custom("unexpected"))
            }
            fn serialize_tuple_struct(
                self,
                _: &'static str,
                _: usize,
            ) -> Result<Self::SerializeTupleStruct, RecErr> {
                Err(ser::Error::custom("unexpected"))
            }
            fn serialize_tuple_variant(
                self,
                _: &'static str,
                _: u32,
                _: &'static str,
                _: usize,
            ) -> Result<Self::SerializeTupleVariant, RecErr> {
                Err(ser::Error::custom("unexpected"))
            }
            fn serialize_map(self, _: Option<usize>) -> Result<Self::SerializeMap, RecErr> {
                Err(ser::Error::custom("unexpected"))
            }
            fn serialize_struct(self, name: &'static str, len: usize) -> Result<Comp<'a>, RecErr> {
                self.out.push(format!("struct({name},{len})"));
                Ok(Comp(self, "struct"))
            }
            fn serialize_struct_variant(
                self,
                _: &'static str,
                _: u32,
                _: &'static str,
                _: usize,
            ) -> Result<Self::SerializeStructVariant, RecErr> {
                Err(ser::Error::custom("unexpected"))
            }
        }

        fn events<T: Serialize>(v: &T, hr: bool) -> Vec<String> {
            let mut r = Rec {
                hr,
                out: Vec::new(),
            };
            v.serialize(&mut r).expect("records");
            r.out
        }

        #[derive(Serialize)]
        #[serde(untagged)]
        enum RefTokens {
            Single(Vec<u32>),
            Batch(Vec<Vec<u32>>),
        }
        #[derive(Serialize)]
        #[serde(untagged)]
        enum RefCount {
            Single(i32),
            Batch(Vec<i32>),
        }
        #[derive(Serialize)]
        #[serde(rename = "TokenizeResponse")]
        struct RefTokResp {
            tokens: RefTokens,
            count: RefCount,
            char_count: RefCount,
        }
        #[derive(Serialize)]
        #[serde(untagged)]
        enum RefText {
            Single(String),
            Batch(Vec<String>),
        }
        #[derive(Serialize)]
        #[serde(rename = "DetokenizeResponse")]
        struct RefDetokResp {
            text: RefText,
        }

        for (actual, expected) in [
            (
                TokenizeResponse {
                    tokens: TokensResult::Single(vec![]),
                    count: CountResult::Single(0),
                    char_count: CountResult::Single(0),
                },
                RefTokResp {
                    tokens: RefTokens::Single(vec![]),
                    count: RefCount::Single(0),
                    char_count: RefCount::Single(0),
                },
            ),
            (
                TokenizeResponse {
                    tokens: TokensResult::Single(vec![9906, 11, 1917]),
                    count: CountResult::Single(3),
                    char_count: CountResult::Single(12),
                },
                RefTokResp {
                    tokens: RefTokens::Single(vec![9906, 11, 1917]),
                    count: RefCount::Single(3),
                    char_count: RefCount::Single(12),
                },
            ),
            (
                TokenizeResponse {
                    tokens: TokensResult::Batch(vec![vec![], vec![0, u32::MAX]]),
                    count: CountResult::Batch(vec![0, 2]),
                    char_count: CountResult::Batch(vec![0, i32::MAX]),
                },
                RefTokResp {
                    tokens: RefTokens::Batch(vec![vec![], vec![0, u32::MAX]]),
                    count: RefCount::Batch(vec![0, 2]),
                    char_count: RefCount::Batch(vec![0, i32::MAX]),
                },
            ),
        ] {
            assert_eq!(
                serde_json::to_string(&actual).unwrap(),
                serde_json::to_string(&expected).unwrap()
            );
            assert_eq!(
                serde_json::to_string_pretty(&actual).unwrap(),
                serde_json::to_string_pretty(&expected).unwrap()
            );
            assert_eq!(
                serde_json::to_value(&actual).unwrap(),
                serde_json::to_value(&expected).unwrap()
            );
            for hr in [true, false] {
                assert_eq!(events(&actual, hr), events(&expected, hr));
            }
        }

        for (actual, expected) in [
            (
                DetokenizeResponse {
                    text: TextResult::Single("Hello\n\"world\"".into()),
                },
                RefDetokResp {
                    text: RefText::Single("Hello\n\"world\"".into()),
                },
            ),
            (
                DetokenizeResponse {
                    text: TextResult::Batch(vec![String::new(), "a".into(), "b".into()]),
                },
                RefDetokResp {
                    text: RefText::Batch(vec![String::new(), "a".into(), "b".into()]),
                },
            ),
        ] {
            assert_eq!(
                serde_json::to_string(&actual).unwrap(),
                serde_json::to_string(&expected).unwrap()
            );
            assert_eq!(
                serde_json::to_string_pretty(&actual).unwrap(),
                serde_json::to_string_pretty(&expected).unwrap()
            );
            assert_eq!(
                serde_json::to_value(&actual).unwrap(),
                serde_json::to_value(&expected).unwrap()
            );
            for hr in [true, false] {
                assert_eq!(events(&actual, hr), events(&expected, hr));
            }
        }
    }

    #[test]
    fn tokenize_and_detokenize_validate_and_validate_args_succeed_and_borrowed_str_matches_value() {
        for body in [
            r#"{"model":"m","prompt":"hello"}"#,
            r#"{"model":"m","prompt":"line1\nline2\"end"}"#,
            r#"{"model":"m","prompt":[]}"#,
            r#"{"model":"m","prompt":["a","b\nc"]}"#,
        ] {
            let from_str: TokenizeRequest = serde_json::from_str(body).unwrap();
            let val: serde_json::Value = serde_json::from_str(body).unwrap();
            let from_val: TokenizeRequest = serde_json::from_value(val).unwrap();
            assert_eq!(
                serde_json::to_value(&from_str).unwrap(),
                serde_json::to_value(&from_val).unwrap(),
                "{body}"
            );
            assert!(from_str.validate().is_ok());
            assert!(from_str.validate_with_args(()).is_ok());
        }

        for body in [
            r#"{"model":"m","tokens":[]}"#,
            r#"{"model":"m","tokens":[1,2,3]}"#,
            r#"{"model":"m","tokens":[[1,2],[3]],"skip_special_tokens":false}"#,
        ] {
            let req: DetokenizeRequest = serde_json::from_str(body).unwrap();
            assert!(req.validate().is_ok());
            assert!(req.validate_with_args(()).is_ok());
        }

        for body in [r#""stop""#, r#""a\nb""#, "[]", r#"["s1","s\n2"]"#] {
            let from_str: crate::common::StringOrArray = serde_json::from_str(body).unwrap();
            let val: serde_json::Value = serde_json::from_str(body).unwrap();
            let from_val: crate::common::StringOrArray = serde_json::from_value(val).unwrap();
            assert_eq!(from_str, from_val, "{body}");
        }
    }
}
