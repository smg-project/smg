//! How a shaped call's values read: the template's parser for a value's text, and the reader that
//! types it, behind one hook.

use std::{fmt, sync::Arc};

use serde_json::Value;

use super::Dialect;
use crate::tagged::value::{json, kind_of};

/// How a tagged value's text reads before it is typed: a template's `value_parser`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ValueParser {
    /// No parser: the text as it is.
    Raw,
    /// `text`: the text, stripped of Python's whitespace at both ends when `strip`.
    Text { strip: bool },
    Json {
        dialect: Dialect,
        allow_non_json: bool,
        strip: bool,
    },
    /// `int`: Python's `int` of the text.
    Int,
    /// `float`: Python's `float` of the text.
    Float,
    /// `bool`: whether the text, stripped when `strip`, is `true` or `1` in any case.
    Bool { strip: bool },
}

impl ValueParser {
    /// How a member of JSON arguments reads: as plain JSON.
    pub fn json() -> Self {
        Self::Json {
            dialect: Dialect::default(),
            allow_non_json: false,
            strip: true,
        }
    }
}

/// A parameter's schema as the request's tool declares it: the property's own schema, and the
/// tool's whole `parameters`, where a `$ref` in it points.
#[derive(Clone, Copy, Debug)]
pub struct Schema<'a> {
    pub root: &'a Value,
    pub property: &'a Value,
}

/// What a key written twice in one call means.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Duplicates {
    Last,
    First,
}

/// How a table's shaped calls read their values.
pub trait ValueRead: Send + Sync + fmt::Debug {
    /// `schema` is `None` when the request's tools declare no such parameter; the result is one
    /// JSON value.
    fn read(&self, parser: &ValueParser, text: &str, schema: Option<Schema<'_>>) -> String;

    /// A string member of top-level JSON arguments that may not stream is held until it closes; a
    /// tagged value is written whole whatever this says.
    fn streams(&self, parser: &ValueParser, schema: Option<Schema<'_>>) -> bool;

    /// `None` writes the model's bytes.
    fn member(&self, raw: &str, schema: Option<Schema<'_>>) -> Option<String>;

    /// It is asked at every parameter, and a reader gives one answer for a call.
    fn duplicates(&self) -> Duplicates;
}

/// The default reading of a shaped call's values: a declared string as written, a declared integer
/// when it is one, else the JSON or Python literal the text spells, else the string.
#[derive(Clone, Copy, Debug, Default)]
pub struct Inferred;

impl ValueRead for Inferred {
    fn read(&self, _parser: &ValueParser, text: &str, schema: Option<Schema<'_>>) -> String {
        json(
            text,
            schema.and_then(|schema| kind_of(schema.root, schema.property)),
        )
    }

    fn streams(&self, _parser: &ValueParser, _schema: Option<Schema<'_>>) -> bool {
        true
    }

    fn member(&self, _raw: &str, _schema: Option<Schema<'_>>) -> Option<String> {
        None
    }

    fn duplicates(&self) -> Duplicates {
        Duplicates::Last
    }
}

/// Two tables name the same reader when it is one value.
#[derive(Clone)]
pub(crate) enum Values {
    Inferred,
    Reader(Arc<dyn ValueRead>),
}

impl Values {
    pub(crate) fn reader(&self) -> &dyn ValueRead {
        match self {
            Self::Inferred => &Inferred,
            Self::Reader(reader) => reader.as_ref(),
        }
    }
}

impl PartialEq for Values {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Inferred, Self::Inferred) => true,
            (Self::Reader(this), Self::Reader(that)) => Arc::ptr_eq(this, that),
            _ => false,
        }
    }
}

impl Eq for Values {}

impl fmt::Debug for Values {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.reader().fmt(formatter)
    }
}

#[cfg(test)]
mod tests {
    use openai_protocol::common::{Function, Tool};
    use serde_json::json as value;

    use super::*;
    use crate::Declared;

    fn declared() -> Declared {
        Declared::of(&[Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "f".to_string(),
                description: None,
                parameters: Some(value!({
                    "type": "object",
                    "properties": {
                        "s": {"type": "string"},
                        "n": {"type": "integer"},
                        "o": {"type": "object"},
                        "r": {"$ref": "#/$defs/Count"},
                    },
                    "$defs": {"Count": {"type": "integer"}},
                })),
                strict: None,
                extra: Default::default(),
            },
            extra: Default::default(),
        }])
    }

    #[test]
    fn inferred_reads_a_value_as_the_tagged_tables_do_whatever_the_parser() {
        let declared = declared();
        let schema = |key: &str| {
            declared
                .parameter("f", key)
                .map(|(root, property)| Schema { root, property })
        };
        for key in ["s", "n", "o", "r", "x"] {
            for text in ["5", " 5 ", "True", "{'a': 1}", "Paris", "007", ""] {
                let tagged = json(text, declared.kind("f", key));
                for parser in [
                    ValueParser::Raw,
                    ValueParser::Text { strip: true },
                    ValueParser::json(),
                    ValueParser::Int,
                ] {
                    assert_eq!(
                        Inferred.read(&parser, text, schema(key)),
                        tagged,
                        "{key} {text:?} {parser:?}"
                    );
                }
            }
        }
        assert_eq!(
            Inferred.read(&ValueParser::Raw, "007", schema("r")),
            "7",
            "a reference is followed into the tool's parameters"
        );
        assert!(Inferred.streams(&ValueParser::json(), schema("n")));
        assert_eq!(Inferred.member("\"5\"", schema("n")), None);
        assert_eq!(Inferred.duplicates(), Duplicates::Last);
    }

    #[derive(Debug)]
    struct Other;

    impl ValueRead for Other {
        fn read(&self, _parser: &ValueParser, text: &str, _schema: Option<Schema<'_>>) -> String {
            text.to_string()
        }

        fn streams(&self, _parser: &ValueParser, _schema: Option<Schema<'_>>) -> bool {
            false
        }

        fn member(&self, _raw: &str, _schema: Option<Schema<'_>>) -> Option<String> {
            None
        }

        fn duplicates(&self) -> Duplicates {
            Duplicates::First
        }
    }

    #[test]
    fn a_reader_is_the_same_reader_when_it_is_one_value() {
        let other: Arc<dyn ValueRead> = Arc::new(Other);
        assert_eq!(Values::Inferred, Values::Inferred);
        assert_eq!(Values::Reader(other.clone()), Values::Reader(other.clone()));
        assert_ne!(
            Values::Reader(Arc::new(Other)),
            Values::Reader(other.clone())
        );
        assert_ne!(Values::Reader(other.clone()), Values::Inferred);
        assert_eq!(format!("{:?}", Values::Reader(other)), "Other");
    }
}
