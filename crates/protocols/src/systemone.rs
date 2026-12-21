//! System One HTTP API types for `/v1/systemone`.
//!
//! State is shared by named questions, and answers retain those names. Native
//! backend extensions and the insertion order of questions and criteria are
//! preserved when proxying requests.
//!
//! Reference: <https://api.typesafe.ai/openapi.json>

use std::fmt;

use indexmap::IndexMap;
use serde::{de, ser::SerializeMap, Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};
use validator::{Validate, ValidationErrors};

use crate::{
    common::{
        insert_other, invalid, read_direct, read_once, req_field, DirectMap, FastUnion,
        GenerationRequest, TaggedFields,
    },
    kind_read::KEY as Key,
    validated::Normalizable,
};

/// Text or structured JSON used as state, instructions, or a criterion.
///
/// Objects and arrays may contain any JSON values. Top-level booleans, numbers,
/// and null are not content; nullable fields wrap this type in `Option`.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum SystemOneContent {
    Text(String),
    Object(Map<String, Value>),
    Array(Vec<Value>),
}

/// A non-streaming request containing shared state and named questions.
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
pub struct SystemOneRequest {
    /// Required on the HTTP wire, even when a client SDK supplies a default.
    pub model: String,
    pub state: SystemOneContent,
    #[schemars(
        with = "std::collections::BTreeMap<String, SystemOneQuestion>",
        extend("minProperties" = 1)
    )]
    pub questions: IndexMap<String, SystemOneQuestion>,
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

impl<'de> Deserialize<'de> for SystemOneRequest {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> de::Visitor<'de> for V {
            type Value = SystemOneRequest;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("struct SystemOneRequest")
            }
            fn visit_map<A: de::MapAccess<'de>>(self, mut m: A) -> Result<Self::Value, A::Error> {
                let (mut model, mut state, mut qs, mut other) = (None, None, None, Map::new());
                while let Some(key) = m.next_key_seed(Key)? {
                    use SystemOneContent as C;
                    let st = FastUnion(C::Text, C::Array, Some(C::Object));
                    let qs_seed = DirectMap::<QFields>::default();
                    match key.as_ref() {
                        "model" => read_once(&mut model, "model", &mut m)?,
                        "state" => read_direct(&mut state, "state", &mut m, st)?,
                        "questions" => read_direct(&mut qs, "questions", &mut m, qs_seed)?,
                        _ => insert_other(&mut other, key, &mut m)?,
                    }
                }
                Ok(SystemOneRequest {
                    model: req_field(model, "model")?,
                    state: req_field(state, "state")?,
                    questions: req_field(qs, "questions")?,
                    other,
                })
            }
        }
        d.deserialize_map(V)
    }
}

impl Normalizable for SystemOneRequest {}

impl GenerationRequest for SystemOneRequest {
    fn is_stream(&self) -> bool {
        false
    }

    fn get_model(&self) -> Option<&str> {
        Some(&self.model)
    }

    fn extract_text_for_routing(&self) -> String {
        match &self.state {
            SystemOneContent::Text(text) => text.clone(),
            state => serde_json::to_string(state).unwrap_or_default(),
        }
    }
}

/// The question key is its caller-selected name; it is not part of the question.
///
/// Optional nullable fields use two options to distinguish omission (`None`)
/// from explicit JSON null (`Some(None)`), preserving both on the wire.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SystemOneQuestion {
    Noul {
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            with = "serde_with::rust::double_option"
        )]
        #[schemars(with = "Option<SystemOneContent>")]
        instructions: Option<Option<SystemOneContent>>,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            with = "serde_with::rust::double_option"
        )]
        #[schemars(with = "Option<SystemOneNoulCriteria>")]
        criteria: Option<Option<SystemOneNoulCriteria>>,
        #[serde(flatten)]
        other: Map<String, Value>,
    },
    Choice {
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            with = "serde_with::rust::double_option"
        )]
        #[schemars(with = "Option<SystemOneContent>")]
        instructions: Option<Option<SystemOneContent>>,
        #[schemars(with = "std::collections::BTreeMap<String, Option<SystemOneContent>>")]
        criteria: IndexMap<String, Option<SystemOneContent>>,
        #[serde(flatten)]
        other: Map<String, Value>,
    },
    Score {
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            with = "serde_with::rust::double_option"
        )]
        #[schemars(with = "Option<SystemOneContent>")]
        instructions: Option<Option<SystemOneContent>>,
        #[schemars(length(min = 1))]
        criteria: Vec<SystemOneContent>,
        #[serde(flatten)]
        other: Map<String, Value>,
    },
}

#[derive(Default)]
struct QFields {
    instructions: Option<Option<SystemOneContent>>,
    noul: Option<Option<SystemOneNoulCriteria>>,
    choice: Option<IndexMap<String, Option<SystemOneContent>>>,
    score: Option<Vec<SystemOneContent>>,
    other: Map<String, Value>,
}

impl TaggedFields for QFields {
    type Output = SystemOneQuestion;
    const VARIANTS: &'static [&'static str] = &["noul", "choice", "score"];

    fn should_defer(key: &str, deferring: bool) -> bool {
        key == "criteria" || (deferring && key != "instructions")
    }

    fn apply<'de, A: de::MapAccess<'de>>(
        &mut self,
        kind: Option<usize>,
        key: std::borrow::Cow<'de, str>,
        map: &mut A,
    ) -> Result<(), A::Error> {
        match (kind, key.as_ref()) {
            (_, "instructions") => read_once(&mut self.instructions, "instructions", map)?,
            (Some(0), "criteria") => read_once(&mut self.noul, "criteria", map)?,
            (Some(1), "criteria") => read_once(&mut self.choice, "criteria", map)?,
            (Some(2), "criteria") => read_once(&mut self.score, "criteria", map)?,
            _ => insert_other(&mut self.other, key, map)?,
        }
        Ok(())
    }

    #[inline]
    fn finish<E: de::Error>(self, kind: usize) -> Result<SystemOneQuestion, E> {
        use SystemOneQuestion::{Choice, Noul, Score};
        let (instructions, other) = (self.instructions, self.other);
        Ok(match kind {
            0 => Noul {
                instructions,
                criteria: self.noul,
                other,
            },
            1 => Choice {
                instructions,
                criteria: req_field(self.choice, "criteria")?,
                other,
            },
            _ => Score {
                instructions,
                criteria: req_field(self.score, "criteria")?,
                other,
            },
        })
    }
}

/// Optional descriptions of the true and false outcomes of a noul question.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SystemOneNoulCriteria {
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "serde_with::rust::double_option"
    )]
    #[schemars(with = "Option<SystemOneContent>")]
    pub r#true: Option<Option<SystemOneContent>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "serde_with::rust::double_option"
    )]
    #[schemars(with = "Option<SystemOneContent>")]
    pub r#false: Option<Option<SystemOneContent>>,
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

#[cold]
#[inline(never)]
fn record_empty_questions_error(errors: &mut Option<ValidationErrors>) {
    errors.get_or_insert_with(ValidationErrors::new).add(
        "questions",
        invalid("length", "at least one question is required"),
    );
}

#[cold]
#[inline(never)]
fn record_empty_score_error(errors: &mut Option<ValidationErrors>, name: &str) {
    errors.get_or_insert_with(ValidationErrors::new).add(
        "questions",
        invalid(
            "length",
            format!("question {name:?} requires at least one score criterion"),
        ),
    );
}

impl Validate for SystemOneRequest {
    #[inline]
    fn validate(&self) -> Result<(), ValidationErrors> {
        let mut errors = None;
        if self.questions.is_empty() {
            record_empty_questions_error(&mut errors);
        }
        for (name, question) in &self.questions {
            if let SystemOneQuestion::Score { criteria, .. } = question {
                if criteria.is_empty() {
                    record_empty_score_error(&mut errors, name);
                }
            }
        }
        match errors {
            None => Ok(()),
            Some(errors) => Err(errors),
        }
    }
}

/// Answers keyed by the names in the request, with model and token usage.
// `Serialize` is hand-written below; serde attributes here drive only `Deserialize` and `JsonSchema` (not `///`).
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct SystemOneResponse {
    pub model: String,
    #[schemars(with = "std::collections::BTreeMap<String, SystemOneAnswer>")]
    pub answers: IndexMap<String, SystemOneAnswer>,
    pub usage: SystemOneUsage,
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

/// One answer of a System One response, tagged by its `type`: a probability
/// (`noul`), a choice with its confidence and each option's probability, or a
/// score with its confidence, legend and probabilities; the backend's extra
/// fields ride along in each.
// `Serialize` is hand-written below; serde attributes here drive only `Deserialize` and `JsonSchema` (not `///`).
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SystemOneAnswer {
    Noul {
        /// Probability of a yes answer or a true statement.
        noul: f64,
        #[serde(flatten)]
        other: Map<String, Value>,
    },
    Choice {
        choice: String,
        confidence: f64,
        #[schemars(with = "std::collections::BTreeMap<String, f64>")]
        probabilities: IndexMap<String, f64>,
        #[serde(flatten)]
        other: Map<String, Value>,
    },
    Score {
        score: f64,
        confidence: f64,
        #[schemars(with = "std::collections::BTreeMap<String, SystemOneContent>")]
        legend: IndexMap<String, SystemOneContent>,
        #[schemars(with = "std::collections::BTreeMap<String, f64>")]
        probabilities: IndexMap<String, f64>,
        #[serde(flatten)]
        other: Map<String, Value>,
    },
}

/// The token usage of a System One response: input and output tokens, with the
/// backend's extra fields kept as they came.
// `Serialize` is hand-written below; serde attributes here drive only `Deserialize` and `JsonSchema` (not `///`).
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct SystemOneUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

// Single-caller `f64` slots let LLVM inline `SerializeMap::serialize_value`
// for `noul`, `confidence`, `score`, and `probabilities` entries.
struct InlineF64<const SLOT: u8>(f64);

impl<const SLOT: u8> Serialize for InlineF64<SLOT> {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_f64(self.0)
    }
}

struct ProbabilitiesMap<'a>(&'a IndexMap<String, f64>);

impl Serialize for ProbabilitiesMap<'_> {
    #[inline]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (key, value) in self.0 {
            write_entry(&mut map, key.as_str(), &InlineF64::<4>(*value))?;
        }
        map.end()
    }
}

#[inline(always)]
fn write_entry<M: SerializeMap, V: Serialize + ?Sized>(
    map: &mut M,
    key: &str,
    value: &V,
) -> Result<(), M::Error> {
    map.serialize_key(key)?;
    map.serialize_value(value)
}

#[cold]
#[inline(never)]
fn write_other<M: SerializeMap>(map: &mut M, other: &Map<String, Value>) -> Result<(), M::Error> {
    for (key, value) in other {
        write_entry(map, key.as_str(), value)?;
    }
    Ok(())
}

impl Serialize for SystemOneResponse {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self {
            model,
            answers,
            usage,
            other,
        } = self;
        let mut map = serializer.serialize_map(Some(3 + other.len()))?;
        write_entry(&mut map, "model", model.as_str())?;
        write_entry(&mut map, "answers", answers)?;
        write_entry(&mut map, "usage", usage)?;
        if !other.is_empty() {
            write_other(&mut map, other)?;
        }
        map.end()
    }
}

impl Serialize for SystemOneAnswer {
    #[inline]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Noul { noul, other } => {
                let mut map = serializer.serialize_map(Some(2 + other.len()))?;
                write_entry(&mut map, "type", "noul")?;
                write_entry(&mut map, "noul", &InlineF64::<0>(*noul))?;
                if !other.is_empty() {
                    write_other(&mut map, other)?;
                }
                map.end()
            }
            Self::Choice {
                choice,
                confidence,
                probabilities,
                other,
            } => {
                let mut map = serializer.serialize_map(Some(4 + other.len()))?;
                write_entry(&mut map, "type", "choice")?;
                write_entry(&mut map, "choice", choice.as_str())?;
                write_entry(&mut map, "confidence", &InlineF64::<1>(*confidence))?;
                write_entry(&mut map, "probabilities", &ProbabilitiesMap(probabilities))?;
                if !other.is_empty() {
                    write_other(&mut map, other)?;
                }
                map.end()
            }
            Self::Score {
                score,
                confidence,
                legend,
                probabilities,
                other,
            } => {
                let mut map = serializer.serialize_map(Some(5 + other.len()))?;
                write_entry(&mut map, "type", "score")?;
                write_entry(&mut map, "score", &InlineF64::<2>(*score))?;
                write_entry(&mut map, "confidence", &InlineF64::<3>(*confidence))?;
                write_entry(&mut map, "legend", legend)?;
                write_entry(&mut map, "probabilities", &ProbabilitiesMap(probabilities))?;
                if !other.is_empty() {
                    write_other(&mut map, other)?;
                }
                map.end()
            }
        }
    }
}

impl Serialize for SystemOneUsage {
    #[inline]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self {
            input_tokens,
            output_tokens,
            other,
        } = self;
        let mut map = serializer.serialize_map(Some(2 + other.len()))?;
        write_entry(&mut map, "input_tokens", input_tokens)?;
        write_entry(&mut map, "output_tokens", output_tokens)?;
        if !other.is_empty() {
            write_other(&mut map, other)?;
        }
        map.end()
    }
}
