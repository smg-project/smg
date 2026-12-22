use std::{borrow::Cow, collections::HashMap, fmt};

use serde::{de, ser::SerializeStruct, Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;
use validator::{Validate, ValidateArgs, ValidationError, ValidationErrors};

use super::common::{default_true, GenerationRequest, StringOrArray, UsageInfo};

fn default_rerank_object() -> String {
    "rerank".to_string()
}

fn current_timestamp() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_else(|_| std::time::Duration::from_secs(0))
        .as_secs() as i64
}

/// A request to the rerank route: the query, the documents to rank against it,
/// the model, how many of the best to return and whether to return the
/// documents' text.
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
pub struct RerankRequest {
    /// The query text to rank documents against
    pub query: String,

    /// List of documents to be ranked
    pub documents: Vec<String>,

    /// Model to use for reranking. The gateway's wildcard (`unknown`, a
    /// `/v1/rerank` body that named none) selects any worker and is not
    /// written to the body forwarded to it, so a single-model server applies
    /// its own model instead of refusing a name it does not serve.
    #[serde(skip_serializing_if = "super::common::is_unknown_model")]
    pub model: String,

    /// Maximum number of documents to return (optional)
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1))]
    pub top_k: Option<usize>,

    /// Whether to return documents in addition to scores
    #[serde(default = "default_true")]
    pub return_documents: bool,

    /// Request ID for tracking; absent from the body when unset, so the
    /// forwarded bytes carry no `rid` key to strip.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rid: Option<StringOrArray>,

    /// User identifier; written to the forwarded body only when given, as
    /// `rid` is.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
}

const RERANK_FIELDS: &[&str] = &[
    "query",
    "documents",
    "model",
    "top_k",
    "return_documents",
    "rid",
    "user",
];

enum RerankField {
    Query,
    Documents,
    Model,
    TopK,
    ReturnDocuments,
    Rid,
    User,
    Ignore,
}

#[inline(always)]
fn match_rerank_field(bytes: &[u8]) -> RerankField {
    match bytes.len() {
        5 => match bytes {
            b"query" => RerankField::Query,
            b"model" => RerankField::Model,
            b"top_k" => RerankField::TopK,
            _ => RerankField::Ignore,
        },
        9 if bytes == b"documents" => RerankField::Documents,
        3 if bytes == b"rid" => RerankField::Rid,
        4 if bytes == b"user" => RerankField::User,
        16 if bytes == b"return_documents" => RerankField::ReturnDocuments,
        _ => RerankField::Ignore,
    }
}

impl<'de> Deserialize<'de> for RerankField {
    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct FieldVisitor;

        impl de::Visitor<'_> for FieldVisitor {
            type Value = RerankField;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("field identifier")
            }

            #[inline(always)]
            fn visit_u64<E: de::Error>(self, value: u64) -> Result<Self::Value, E> {
                Ok(match value {
                    0 => RerankField::Query,
                    1 => RerankField::Documents,
                    2 => RerankField::Model,
                    3 => RerankField::TopK,
                    4 => RerankField::ReturnDocuments,
                    5 => RerankField::Rid,
                    6 => RerankField::User,
                    _ => RerankField::Ignore,
                })
            }

            #[inline(always)]
            fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
                Ok(match_rerank_field(value.as_bytes()))
            }

            #[inline(always)]
            fn visit_bytes<E: de::Error>(self, value: &[u8]) -> Result<Self::Value, E> {
                Ok(match_rerank_field(value))
            }
        }

        deserializer.deserialize_identifier(FieldVisitor)
    }
}

const OPT_TOP_K: u8 = 1 << 0;
const OPT_RETURN_DOCUMENTS: u8 = 1 << 1;
const OPT_RID: u8 = 1 << 2;
const OPT_USER: u8 = 1 << 3;

#[cold]
#[inline(never)]
fn duplicate_rerank_field<E: de::Error>(field: &'static str) -> E {
    de::Error::duplicate_field(field)
}

#[cold]
#[inline(never)]
fn missing_rerank_field<E: de::Error>(field: &'static str) -> E {
    de::Error::missing_field(field)
}

impl<'de> Deserialize<'de> for RerankRequest {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct RerankRequestVisitor;

        impl<'de> de::Visitor<'de> for RerankRequestVisitor {
            type Value = RerankRequest;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("struct RerankRequest")
            }

            #[cold]
            #[inline(never)]
            fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                const EXPECT: &str = "struct RerankRequest with 7 elements";
                let query = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(0, &EXPECT))?;
                let documents = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(1, &EXPECT))?;
                let model = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(2, &EXPECT))?;
                let top_k = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(3, &EXPECT))?;
                let return_documents = seq.next_element()?.unwrap_or_else(default_true);
                let rid = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(5, &EXPECT))?;
                let user = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(6, &EXPECT))?;
                Ok(RerankRequest {
                    query,
                    documents,
                    model,
                    top_k,
                    return_documents,
                    rid,
                    user,
                })
            }

            fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut query: Option<String> = None;
                let mut documents: Option<Vec<String>> = None;
                let mut model: Option<String> = None;
                let mut top_k: Option<usize> = None;
                let mut return_documents = true;
                let mut rid: Option<StringOrArray> = None;
                let mut user: Option<String> = None;
                let mut seen_opt: u8 = 0;

                while let Some(field) = map.next_key::<RerankField>()? {
                    match field {
                        RerankField::Query => {
                            if query.is_some() {
                                return Err(duplicate_rerank_field("query"));
                            }
                            query = Some(map.next_value()?);
                        }
                        RerankField::Documents => {
                            if documents.is_some() {
                                return Err(duplicate_rerank_field("documents"));
                            }
                            documents = Some(map.next_value()?);
                        }
                        RerankField::Model => {
                            if model.is_some() {
                                return Err(duplicate_rerank_field("model"));
                            }
                            model = Some(map.next_value()?);
                        }
                        RerankField::TopK => {
                            if seen_opt & OPT_TOP_K != 0 {
                                return Err(duplicate_rerank_field("top_k"));
                            }
                            seen_opt |= OPT_TOP_K;
                            top_k = map.next_value()?;
                        }
                        RerankField::ReturnDocuments => {
                            if seen_opt & OPT_RETURN_DOCUMENTS != 0 {
                                return Err(duplicate_rerank_field("return_documents"));
                            }
                            seen_opt |= OPT_RETURN_DOCUMENTS;
                            return_documents = map.next_value()?;
                        }
                        RerankField::Rid => {
                            if seen_opt & OPT_RID != 0 {
                                return Err(duplicate_rerank_field("rid"));
                            }
                            seen_opt |= OPT_RID;
                            rid = map.next_value()?;
                        }
                        RerankField::User => {
                            if seen_opt & OPT_USER != 0 {
                                return Err(duplicate_rerank_field("user"));
                            }
                            seen_opt |= OPT_USER;
                            user = map.next_value()?;
                        }
                        RerankField::Ignore => {
                            let _ = map.next_value::<de::IgnoredAny>()?;
                        }
                    }
                }

                let Some(query) = query else {
                    return Err(missing_rerank_field("query"));
                };
                let Some(documents) = documents else {
                    return Err(missing_rerank_field("documents"));
                };
                let Some(model) = model else {
                    return Err(missing_rerank_field("model"));
                };

                let req = RerankRequest {
                    query,
                    documents,
                    model,
                    top_k,
                    return_documents,
                    rid,
                    user,
                };
                // Exhaustiveness guard: forces updating Deserialize if a field is added.
                let RerankRequest {
                    query: _,
                    documents: _,
                    model: _,
                    top_k: _,
                    return_documents: _,
                    rid: _,
                    user: _,
                } = &req;
                Ok(req)
            }
        }

        deserializer.deserialize_struct("RerankRequest", RERANK_FIELDS, RerankRequestVisitor)
    }
}

impl GenerationRequest for RerankRequest {
    fn rid(&self) -> Option<&str> {
        self.rid.as_ref().and_then(StringOrArray::first)
    }

    fn get_model(&self) -> Option<&str> {
        Some(&self.model)
    }

    fn is_stream(&self) -> bool {
        false // Reranking doesn't support streaming
    }

    fn extract_text_for_routing(&self) -> String {
        self.query.clone()
    }
}

impl super::validated::Normalizable for RerankRequest {
    // Use default no-op normalization
}

#[inline]
fn is_blank(text: &str) -> bool {
    for (i, &b) in text.as_bytes().iter().enumerate() {
        if b >= 0x80 {
            return text[i..].trim().is_empty();
        }
        if !matches!(b, b' ' | b'\t'..=b'\r') {
            return false;
        }
    }
    true
}

/// Validates that the query is not empty
fn validate_query(query: &str) -> Result<(), ValidationError> {
    if is_blank(query) {
        return Err(ValidationError::new("query cannot be empty"));
    }
    Ok(())
}

/// Validates that the documents list is not empty
fn validate_documents(documents: &[String]) -> Result<(), ValidationError> {
    if documents.is_empty() {
        return Err(ValidationError::new("documents list cannot be empty"));
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn warn_top_k_exceeds_documents(top_k: usize, doc_count: usize) {
    tracing::warn!(
        "top_k ({}) is greater than number of documents ({})",
        top_k,
        doc_count
    );
}

impl RerankRequest {
    #[cold]
    #[inline(never)]
    fn collect_validation_errors(&self) -> ValidationErrors {
        let mut errors = ValidationErrors::new();
        if let Err(mut err) = validate_query(&self.query) {
            err.add_param(Cow::Borrowed("value"), &self.query);
            errors.add("query", err);
        }
        if let Err(mut err) = validate_documents(&self.documents) {
            err.add_param(Cow::Borrowed("value"), &self.documents);
            errors.add("documents", err);
        }
        if let Some(top_k) = self.top_k {
            if top_k < 1 {
                let mut err = ValidationError::new("range");
                err.add_param(Cow::Borrowed("value"), &top_k);
                err.add_param(Cow::Borrowed("min"), &1usize);
                errors.add("top_k", err);
            }
        }
        errors
    }

    /// Get the effective top_k value
    pub fn effective_top_k(&self) -> usize {
        self.top_k.unwrap_or(self.documents.len())
    }
}

impl Validate for RerankRequest {
    #[inline]
    fn validate(&self) -> Result<(), ValidationErrors> {
        if is_blank(&self.query) || self.documents.is_empty() || self.top_k.is_some_and(|k| k < 1) {
            return Err(self.collect_validation_errors());
        }
        if let Some(k) = self.top_k {
            if k > self.documents.len() {
                warn_top_k_exceeds_documents(k, self.documents.len());
            }
        }
        Ok(())
    }
}

impl<'v_a> ValidateArgs<'v_a> for RerankRequest {
    type Args = ();

    #[inline]
    fn validate_with_args(&self, (): ()) -> Result<(), ValidationErrors> {
        self.validate()
    }
}

/// Individual rerank result
///
/// Written in the gateway's own spelling; read from a worker's answer in
/// every spelling the rerank contracts write: `relevance_score` for the
/// score and `text` for the document (the Cohere-style and the
/// embeddings-server contracts), and a document given as the `{text}`
/// object.
// `Serialize` is hand-written below; `skip_serializing_none` is retained for `JsonSchema`.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct RerankResult {
    /// Relevance score for the document
    #[serde(alias = "relevance_score")]
    pub score: f32,

    /// The document text (if return_documents was true)
    #[serde(default, alias = "text", deserialize_with = "deserialize_document")]
    pub document: Option<String>,

    /// Original index of the document in the request
    pub index: usize,

    /// Additional metadata about the ranking
    pub meta_info: Option<HashMap<String, Value>>,
}

/// A result's document as the contracts write it: the text itself, the
/// `{text}` object of the Cohere-style contract, or nothing. Read by a
/// visitor rather than an untagged enum, so a wrong shape is refused in
/// serde's own words and nothing is buffered first.
fn deserialize_document<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    struct DocumentVisitor;

    /// A key of the `{text}` object, told in place: no owned copy of a key.
    #[derive(Deserialize)]
    #[serde(field_identifier, rename_all = "lowercase")]
    enum DocumentKey {
        Text,
        #[serde(other)]
        Other,
    }

    impl<'de> de::Visitor<'de> for DocumentVisitor {
        type Value = Option<String>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a document as text, as an object with `text`, or null")
        }

        fn visit_str<E: de::Error>(self, text: &str) -> Result<Self::Value, E> {
            Ok(Some(text.to_owned()))
        }

        fn visit_string<E: de::Error>(self, text: String) -> Result<Self::Value, E> {
            Ok(Some(text))
        }

        fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_some<D2: Deserializer<'de>>(
            self,
            deserializer: D2,
        ) -> Result<Self::Value, D2::Error> {
            deserializer.deserialize_any(DocumentVisitor)
        }

        fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut text = None;
            while let Some(key) = map.next_key::<DocumentKey>()? {
                match key {
                    DocumentKey::Text => text = map.next_value::<Option<String>>()?,
                    DocumentKey::Other => {
                        map.next_value::<de::IgnoredAny>()?;
                    }
                }
            }
            Ok(text)
        }
    }

    deserializer.deserialize_any(DocumentVisitor)
}

/// A rerank worker's answer: the ranked results as the bare list the gateway
/// itself answers with (the embeddings-server contract writes the same list,
/// `text` for the document), or under `results` as the Cohere-style object
/// of the OpenAI-compatible rerank servers (`relevance_score`, the document
/// as text or as `{text}`), whose `usage` and `id` are read with them (its
/// `model` is not: the gateway names the model that ran). One `from_slice`
/// reads every shape; the results are in the worker's order. Read by a
/// visitor on the first token rather than an untagged enum, so a body in no
/// rerank shape is refused in serde's own words (the field a new server's
/// spelling lacks, not "no variant matched") and the body streams through
/// without being buffered first.
#[derive(Debug)]
pub struct RerankWorkerResponse {
    /// The ranked results, in the worker's order.
    pub results: Vec<RerankResult>,
    /// The usage the object form reports, in the rerank servers' spelling
    /// (`prompt_tokens` and `total_tokens`; no `completion_tokens`, which
    /// reads as none generated); a usage in another spelling is left out,
    /// the results read as before; the bare list has none.
    pub usage: Option<UsageInfo>,
    /// The id the object form reports, a string or a list of strings; an id
    /// in another shape is left out, the results read as before; the bare
    /// list has none.
    pub id: Option<StringOrArray>,
}

impl<'de> Deserialize<'de> for RerankWorkerResponse {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ResponseVisitor;

        /// A key of the object form, told in place: no owned copy of a key.
        #[derive(Deserialize)]
        #[serde(field_identifier, rename_all = "lowercase")]
        enum ResponseKey {
            Results,
            Usage,
            Id,
            #[serde(other)]
            Other,
        }

        impl<'de> de::Visitor<'de> for ResponseVisitor {
            type Value = RerankWorkerResponse;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a list of rerank results or an object with `results`")
            }

            fn visit_seq<A: de::SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
                Vec::deserialize(de::value::SeqAccessDeserializer::new(seq)).map(|results| {
                    RerankWorkerResponse {
                        results,
                        usage: None,
                        id: None,
                    }
                })
            }

            fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut results = None;
                let mut usage = None;
                let mut id = None;
                while let Some(key) = map.next_key::<ResponseKey>()? {
                    match key {
                        ResponseKey::Results => results = Some(map.next_value()?),
                        ResponseKey::Usage => {
                            usage = map
                                .next_value::<Option<Value>>()?
                                .and_then(|usage| serde_json::from_value::<UsageInfo>(usage).ok());
                        }
                        ResponseKey::Id => {
                            id = map
                                .next_value::<Option<Value>>()?
                                .and_then(|id| serde_json::from_value::<StringOrArray>(id).ok());
                        }
                        ResponseKey::Other => {
                            map.next_value::<de::IgnoredAny>()?;
                        }
                    }
                }
                results
                    .map(|results| RerankWorkerResponse { results, usage, id })
                    .ok_or_else(|| de::Error::missing_field("results"))
            }
        }

        deserializer.deserialize_any(ResponseVisitor)
    }
}

/// Rerank response containing sorted results
// `Serialize` is hand-written below.
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct RerankResponse {
    /// Ranked results sorted by score (highest first)
    pub results: Vec<RerankResult>,

    /// Model used for reranking
    pub model: String,

    /// Usage information
    pub usage: Option<UsageInfo>,

    /// Response object type
    #[serde(default = "default_rerank_object")]
    pub object: String,

    /// Response ID
    pub id: Option<StringOrArray>,

    /// Creation timestamp
    pub created: i64,
}

impl RerankResponse {
    /// A response of `results` sorted highest score first, whatever order
    /// they came in (every rerank contract promises that order; a stable
    /// sort keeps the worker's order among equal scores), with the model
    /// that ran, the usage the worker reported and the answer's `id` (the
    /// client's `rid`, or the worker's id).
    pub fn new(
        mut results: Vec<RerankResult>,
        model: String,
        usage: Option<UsageInfo>,
        id: Option<StringOrArray>,
    ) -> Self {
        results.sort_by(|a, b| b.score.total_cmp(&a.score));
        RerankResponse {
            results,
            model,
            usage,
            object: default_rerank_object(),
            id,
            created: current_timestamp(),
        }
    }

    /// Keep the `k` best results: the list is sorted highest score first.
    pub fn apply_top_k(&mut self, k: usize) {
        self.results.truncate(k);
    }

    /// Drop documents from results (when return_documents is false)
    pub fn drop_documents(&mut self) {
        for result in &mut self.results {
            result.document = None;
        }
    }
}

// A distinct `SLOT` per field (0..=5 on RerankResponse, 10..=13 on RerankResult) gives each
// `serialize_field` specialization a single caller so it inlines; reusing a slot undoes that.
struct SerSlot<'a, const SLOT: u8, T: ?Sized>(&'a T);

impl<const SLOT: u8, T: Serialize + ?Sized> Serialize for SerSlot<'_, SLOT, T> {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}

struct SomeSlot<'a, const SLOT: u8, T: ?Sized>(&'a T);

impl<const SLOT: u8, T: Serialize + ?Sized> Serialize for SomeSlot<'_, SLOT, T> {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_some(self.0)
    }
}

impl Serialize for RerankResult {
    #[inline]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self {
            score,
            document,
            index,
            meta_info,
        } = self;
        let len = 2 + usize::from(document.is_some()) + usize::from(meta_info.is_some());
        let mut state = serializer.serialize_struct("RerankResult", len)?;
        state.serialize_field("score", &SerSlot::<10, _>(score))?;
        if let Some(doc) = document {
            state.serialize_field("document", &SomeSlot::<11, str>(doc.as_str()))?;
        } else {
            state.skip_field("document")?;
        }
        state.serialize_field("index", &SerSlot::<12, _>(index))?;
        if let Some(meta) = meta_info {
            state.serialize_field("meta_info", &SomeSlot::<13, _>(meta))?;
        } else {
            state.skip_field("meta_info")?;
        }
        state.end()
    }
}

impl Serialize for RerankResponse {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self {
            results,
            model,
            usage,
            object,
            id,
            created,
        } = self;
        let mut state = serializer.serialize_struct("RerankResponse", 6)?;
        state.serialize_field("results", &SerSlot::<0, [RerankResult]>(results.as_slice()))?;
        state.serialize_field("model", &SerSlot::<1, str>(model.as_str()))?;
        state.serialize_field(
            "usage",
            &crate::common::OptUsageInfoSlot::<12>(usage.as_ref()),
        )?;
        state.serialize_field("object", &SerSlot::<3, str>(object.as_str()))?;
        state.serialize_field("id", &SerSlot::<4, _>(id))?;
        state.serialize_field("created", &SerSlot::<5, _>(created))?;
        state.end()
    }
}

/// The body of `/v1/rerank`: the request of the OpenAI-compatible rerank
/// servers, `query` and `documents` with an optional `model`, `top_n` and
/// `return_documents`. A body without `model` is routed as the unknown
/// model, to any worker, the shape a single-model server's client sends;
/// the native `/rerank` route takes [`RerankRequest`], whose `model` is
/// required. `query` and `documents` are refused empty, by the rules of the
/// native route; `top_n` has no bound, because 0 means all of them here.
#[derive(Debug, Clone, Serialize, Deserialize, Validate, schemars::JsonSchema)]
pub struct V1RerankReqInput {
    #[validate(custom(function = "validate_query"))]
    pub query: String,
    #[validate(custom(function = "validate_documents"))]
    pub documents: Vec<String>,

    /// The model to rerank with, which selects the worker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,

    /// Maximum number of documents to return; absent and 0 mean all of them,
    /// as the OpenAI-compatible servers read it. `top_k`, the native
    /// spelling, is read as well.
    #[serde(default, alias = "top_k", skip_serializing_if = "Option::is_none")]
    pub top_n: Option<usize>,

    /// Whether the documents are returned with their scores (the default).
    #[serde(default = "default_true")]
    pub return_documents: bool,

    /// Request ID for tracking, as on the native route.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rid: Option<StringOrArray>,

    /// User identifier, as on the native route.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
}

impl super::validated::Normalizable for V1RerankReqInput {}

/// Convert V1RerankReqInput to RerankRequest
impl From<V1RerankReqInput> for RerankRequest {
    fn from(v1: V1RerankReqInput) -> Self {
        RerankRequest {
            query: v1.query,
            documents: v1.documents,
            model: v1
                .model
                .unwrap_or_else(super::common::default_unknown_model),
            top_k: v1.top_n.filter(|n| *n > 0),
            return_documents: v1.return_documents,
            rid: v1.rid,
            user: v1.user,
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// A request without a `rid` writes no `rid` key, so the proxy's strip
    /// of the engine defaults finds nothing to drop and forwards the
    /// serialized bytes as they are; a set `rid` is written.
    #[test]
    fn a_rerank_request_without_rid_writes_no_rid_key() {
        let request: RerankRequest =
            serde_json::from_value(json!({"model": "m", "query": "q", "documents": ["d"]}))
                .expect("a well-formed request");
        let body = serde_json::to_value(&request).expect("a body");
        assert!(body.get("rid").is_none(), "{body}");
        let with_rid: RerankRequest = serde_json::from_value(
            json!({"model": "m", "query": "q", "documents": ["d"], "rid": "r-1"}),
        )
        .expect("a well-formed request");
        assert_eq!(
            serde_json::to_value(&with_rid).expect("a body")["rid"],
            "r-1"
        );
    }

    /// A request without a `user` writes no `user` key, as one without a
    /// `rid` writes no `rid` key; a set `user` is written.
    #[test]
    fn a_rerank_request_without_user_writes_no_user_key() {
        let request: RerankRequest =
            serde_json::from_value(json!({"model": "m", "query": "q", "documents": ["d"]}))
                .expect("a well-formed request");
        let body = serde_json::to_value(&request).expect("a body");
        assert!(body.get("user").is_none(), "{body}");
        let with_user: RerankRequest = serde_json::from_value(
            json!({"model": "m", "query": "q", "documents": ["d"], "user": "u-1"}),
        )
        .expect("a well-formed request");
        assert_eq!(
            serde_json::to_value(&with_user).expect("a body")["user"],
            "u-1"
        );
    }

    fn result(index: usize, score: f32) -> RerankResult {
        RerankResult {
            score,
            document: None,
            index,
            meta_info: None,
        }
    }

    /// The object form's `usage` (in the rerank servers' spelling, without
    /// `completion_tokens`) and `id` are read with the results; the bare list
    /// has none.
    #[test]
    fn the_worker_s_usage_and_id_are_read_from_the_object_form() {
        let object: RerankWorkerResponse = serde_json::from_str(
            r#"{"id":"rerank-up-1","model":"m","results":[{"index":0,"relevance_score":0.5}],"usage":{"prompt_tokens":11,"total_tokens":11},"meta":{"billed_units":{"search_units":1}}}"#,
        )
        .expect("the object form reads");
        assert_eq!(object.results.len(), 1);
        let usage = object.usage.expect("the object's usage is read");
        assert_eq!(
            (
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.total_tokens
            ),
            (11, 0, 11)
        );
        assert_eq!(
            object.id,
            Some(StringOrArray::String("rerank-up-1".to_string()))
        );
        let list: RerankWorkerResponse =
            serde_json::from_str(r#"[{"index":0,"score":0.5}]"#).expect("the list form reads");
        assert!(list.usage.is_none() && list.id.is_none());
    }

    /// A usage in another spelling (no `prompt_tokens`) is left out and the
    /// results still read, as they did before the usage was read at all.
    #[test]
    fn a_usage_in_another_spelling_is_left_out_and_the_results_still_read() {
        let object: RerankWorkerResponse = serde_json::from_str(
            r#"{"results":[{"index":0,"relevance_score":0.5}],"usage":{"total_tokens":9}}"#,
        )
        .expect("the results read");
        assert_eq!(object.results.len(), 1);
        assert!(
            object.usage.is_none(),
            "a usage in another spelling is left out"
        );
    }

    /// An `id` in another shape (a number, an object) is left out and the
    /// results still read, as they did before the id was read at all.
    #[test]
    fn an_id_in_another_shape_is_left_out_and_the_results_still_read() {
        for body in [
            r#"{"id":42,"results":[{"index":0,"relevance_score":0.5}]}"#,
            r#"{"id":{"req":"x"},"results":[{"index":0,"relevance_score":0.5}]}"#,
        ] {
            let object: RerankWorkerResponse =
                serde_json::from_str(body).expect("the results read");
            assert_eq!(object.results.len(), 1, "{body}");
            assert!(
                object.id.is_none(),
                "an id in another shape is left out: {body}"
            );
        }
    }

    /// The response's results are sorted highest score first whatever order
    /// they came in, the worker's order kept among equal scores, and `top_k`
    /// keeps the best of them.
    #[test]
    fn a_response_sorts_by_score_before_the_cut() {
        let mut response = RerankResponse::new(
            vec![result(0, 0.1), result(1, 0.9), result(2, 0.9)],
            "m".to_string(),
            None,
            None,
        );
        let order: Vec<usize> = response.results.iter().map(|r| r.index).collect();
        assert_eq!(order, [1, 2, 0]);
        response.apply_top_k(1);
        assert_eq!(response.results.len(), 1);
        assert_eq!(response.results[0].index, 1);
    }

    #[test]
    fn is_blank_matches_str_trim_across_all_ascii_and_unicode_whitespace() {
        for b in 0u8..=127u8 {
            let s = (b as char).to_string();
            assert_eq!(is_blank(&s), s.trim().is_empty(), "ascii byte 0x{b:02x}");
        }
        for s in [
            "",
            " \t\x0b\x0c\r\n ",
            "\u{0085}",
            "\u{00A0}",
            "\u{1680}",
            "\u{2003}",
            "\u{3000}",
            "  \u{2003}\u{00A0}  ",
            "\u{2003}a",
            "   日本語",
            "\u{FEFF}",
            "\u{200B}",
            "  \u{FEFF}  ",
        ] {
            assert_eq!(is_blank(s), s.trim().is_empty(), "case {s:?}");
        }
    }

    #[test]
    fn rerank_request_custom_deserialize_and_validate_preserve_all_fields_and_errors() {
        let full: RerankRequest = serde_json::from_str(
            r#"{"user":"u1","rid":["r1","r2"],"return_documents":false,"top_k":2,"extra":{"k":[1,true]},"model":"m","documents":["a","b"],"query":"q"}"#,
        )
        .expect("optional-first full request parses");
        assert_eq!(full.query, "q");
        assert_eq!(full.documents, vec!["a", "b"]);
        assert_eq!(full.model, "m");
        assert_eq!(full.top_k, Some(2));
        assert!(!full.return_documents);
        assert_eq!(
            full.rid,
            Some(StringOrArray::Array(vec![
                "r1".to_string(),
                "r2".to_string()
            ]))
        );
        assert_eq!(full.user.as_deref(), Some("u1"));
        full.validate().expect("full request validates");
        full.validate_with_args(())
            .expect("validate_with_args matches validate");

        let seq: RerankRequest = serde_json::from_str(r#"["q",["d"],"m",null,true,null,null]"#)
            .expect("7-element tuple form parses");
        assert_eq!(
            (seq.query.as_str(), seq.model.as_str(), seq.return_documents),
            ("q", "m", true)
        );
        assert!(serde_json::from_str::<RerankRequest>(r#"["q",["d"],"m"]"#)
            .unwrap_err()
            .to_string()
            .contains("invalid length 3, expected struct RerankRequest with 7 elements"));

        let dup_err = serde_json::from_str::<RerankRequest>(
            r#"{"query":"a","user":"u","query":"b","documents":["d"],"model":"m"}"#,
        )
        .unwrap_err();
        assert!(
            dup_err.to_string().contains("duplicate field `query`"),
            "{dup_err}"
        );

        let dup_opt_err = serde_json::from_str::<RerankRequest>(
            r#"{"query":"a","documents":["d"],"model":"m","top_k":null,"top_k":1}"#,
        )
        .unwrap_err();
        assert!(
            dup_opt_err.to_string().contains("duplicate field `top_k`"),
            "{dup_opt_err}"
        );

        let miss_err = serde_json::from_str::<RerankRequest>("{}").unwrap_err();
        assert!(
            miss_err.to_string().contains("missing field `query`"),
            "{miss_err}"
        );

        let multi: RerankRequest = serde_json::from_value(json!({
            "query": "\u{000b}",
            "documents": [],
            "model": "m",
            "top_k": 0
        }))
        .expect("invalid values still deserialize");
        let errs = multi.validate().unwrap_err();
        let fe = errs.field_errors();
        assert_eq!(fe["query"][0].code, "query cannot be empty");
        assert_eq!(fe["documents"][0].code, "documents list cannot be empty");
        assert_eq!(fe["top_k"][0].code, "range");
        assert_eq!(fe["top_k"][0].params["min"], json!(1));
        assert_eq!(fe["top_k"][0].params["value"], json!(0));
        assert_eq!(
            multi
                .validate_with_args(())
                .unwrap_err()
                .field_errors()
                .len(),
            3
        );
    }
}
