//! Call shapes as data: the patterns a template writes around a call's parts, and a matcher that
//! runs them while the output streams.

mod call;
mod class;
mod intern;
mod layout;
mod matcher;
mod params;
mod read;

use std::fmt;

pub(crate) use call::{Assembler, Header};
pub use class::Class;
pub use intern::Interner;
pub use layout::{
    CallLayout, Layout, LayoutError, Message, Nested, Segment, Spellings, Words, Written,
};
use matcher::reads_through;
pub use matcher::{Match, Matcher, Suffix, Verdict, HOLD_CAP};
#[cfg(test)]
pub(crate) use params::STEPS;
pub(crate) use read::Values;
pub use read::{Duplicates, Inferred, Schema, ValueParser, ValueRead};

/// A linear pattern: its atoms, matched one after another from the start of the text it is run
/// over.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Pattern(pub Box<[Atom]>);

/// One step of a [`Pattern`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Atom {
    Lit(Box<str>),
    Run {
        class: Class,
        min: u16,
        max: Option<u16>,
        greedy: bool,
        capture: Option<Slot>,
    },
    /// `\b`: a word character on one side only, by the word class the pattern runs with; none lies
    /// before the text's start or after its end.
    Boundary,
    Maybe(Box<str>),
}

/// What a captured run is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Slot {
    Name,
    Key,
    Value,
}

/// `consume` is part of the match; `ahead` must follow it but is not. Either may be empty.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct End {
    pub consume: Pattern,
    pub ahead: Pattern,
}

/// Why a stream cannot run a pattern.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PatternError {
    #[error("atom {atom}: a literal with no characters")]
    EmptyLiteral { atom: usize },
    #[error("atom {atom}: a run of at least {min} and at most {max} characters")]
    Bounds { atom: usize, min: u16, max: u16 },
    /// A greedy run of every character with no bound. No text after it ends the run, so the
    /// stream would hold everything that follows until the output ends.
    #[error("atom {atom}: a greedy run of any character with no bound")]
    Undecidable { atom: usize },
    #[error("atom {atom}: a second run captured as {slot:?}")]
    CapturedTwice { atom: usize, slot: Slot },
    #[error("an end with nothing to match or to look ahead at")]
    EmptyEnd,
}

impl Pattern {
    /// Whether a stream can run the pattern: every literal has characters, every run's bounds are
    /// in order, no slot is captured twice, and every run decides before the output ends.
    pub fn check(&self) -> Result<(), PatternError> {
        let mut captured: Vec<Slot> = Vec::new();
        for (atom, step) in self.0.iter().enumerate() {
            match step {
                Atom::Lit(text) | Atom::Maybe(text) if text.is_empty() => {
                    return Err(PatternError::EmptyLiteral { atom });
                }
                Atom::Run {
                    min,
                    max: Some(max),
                    ..
                } if min > max => {
                    return Err(PatternError::Bounds {
                        atom,
                        min: *min,
                        max: *max,
                    });
                }
                Atom::Run {
                    class,
                    max: None,
                    greedy: true,
                    ..
                } if class.is_any() => return Err(PatternError::Undecidable { atom }),
                _ => {}
            }
            if let Atom::Run {
                capture: Some(slot),
                ..
            } = step
            {
                if captured.contains(slot) {
                    return Err(PatternError::CapturedTwice { atom, slot: *slot });
                }
                captured.push(*slot);
            }
        }
        Ok(())
    }
}

impl End {
    /// Whether a stream can run this end: one of its parts holds something, and each part passes
    /// [`Pattern::check`].
    pub fn check(&self) -> Result<(), PatternError> {
        if self.consume.0.is_empty() && self.ahead.0.is_empty() {
            return Err(PatternError::EmptyEnd);
        }
        self.consume.check()?;
        self.ahead.check()
    }
}

/// A terminal whose header does not match opens no call and is the text of the state it came in; a
/// closing terminal the trailer does not end at closes nothing.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CallShape {
    pub header: Pattern,
    pub name: NameSource,
    pub arguments: Arguments,
    /// Where the table lets the stream's stop close the call, it closes tagged parameters wherever
    /// the trailer stands.
    pub trailer: Pattern,
    /// The characters `\b` reads as a word's: the template dialect's `\w`, as resolved by whoever
    /// lowered the shape.
    pub word: Class,
    /// The most bytes a header or a trailer holds undecided; a longer one is no match.
    pub hold_cap: u32,
}

/// Where a shaped call's name comes from.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum NameSource {
    Header,
    Body,
    Literal(Box<str>),
}

/// How a shaped call's arguments are written.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Arguments {
    Json(Dialect),
    Envelope {
        dialect: Dialect,
        name: Path,
        arguments: Path,
    },
    Params {
        tag: Pattern,
        ends: Box<[End]>,
        values: ValueParser,
    },
}

/// Plain JSON or a dialect, as transformers' `json` parser reads with `unquoted_keys` and
/// `string_delims`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Dialect {
    pub bare_keys: bool,
    /// The delimiters around a string, each an opening and a closing one, written in place of
    /// JSON's quotes; the text between them is the string as it is.
    pub string_delims: Box<[(Box<str>, Box<str>)]>,
}

impl Dialect {
    pub fn is_plain(&self) -> bool {
        !self.bare_keys && self.string_delims.is_empty()
    }
}

/// Where a member stands in a JSON object, key by key from the top: `["name"]`, or `["call",
/// "args"]` for a dotted `{content.call.args}`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Path(pub Box<[Box<str>]>);

impl Path {
    /// The path through `keys`, from the top.
    pub fn new<'k>(keys: impl IntoIterator<Item = &'k str>) -> Self {
        Self(keys.into_iter().map(Box::from).collect())
    }
}

const NAME_KEYS: [&str; 2] = ["name", "tool_name"];
const ARGUMENTS_KEYS: [&str; 3] = ["arguments", "parameters", "args"];

/// The part of a call shape a pattern stands in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Header,
    Trailer,
    Tag,
    End(usize),
}

impl fmt::Display for Part {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Header => formatter.write_str("header"),
            Self::Trailer => formatter.write_str("trailer"),
            Self::Tag => formatter.write_str("parameter's tag"),
            Self::End(index) => write!(formatter, "value's end {index}"),
        }
    }
}

/// Why a stream cannot run a call shape.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ShapeError {
    #[error("the {part}: {error}")]
    Pattern { part: Part, error: PatternError },
    #[error("the {part} captures a {slot:?}, which it has no place for")]
    Capture { part: Part, slot: Slot },
    #[error("the name comes from the header, which captures none")]
    NoName,
    #[error("the name comes from the arguments, which are no envelope")]
    NoEnvelope,
    #[error("the envelope names the call, and the name comes from elsewhere too")]
    NamedTwice,
    #[error("JSON in a dialect other than plain JSON")]
    Dialect,
    #[error("an envelope path the envelope reader does not take: {0:?}")]
    EnvelopePath(Path),
    #[error("a parameter's tag that does not begin with a literal")]
    NoTrigger,
    #[error("a parameter's tag that does not capture its {0:?}")]
    Uncaptured(Slot),
    #[error("parameters with no end for a value")]
    NoEnds,
    #[error("value's end {0} reads past itself, where the trailer may begin")]
    ReadsPastTheText(usize),
    #[error("the trailer could read value's end {0}, where the call's text ends")]
    TrailerReadsTheEnd(usize),
}

impl CallShape {
    /// Whether a stream can run the shape; the error names the rule of its header, trailer, name
    /// source or parameter tags that it breaks.
    pub fn check(&self) -> Result<(), ShapeError> {
        for (part, pattern) in [(Part::Header, &self.header), (Part::Trailer, &self.trailer)] {
            pattern
                .check()
                .map_err(|error| ShapeError::Pattern { part, error })?;
            let allowed = |slot: Slot| part == Part::Header && slot == Slot::Name;
            if let Some(slot) = pattern.captures().find(|&slot| !allowed(slot)) {
                return Err(ShapeError::Capture { part, slot });
            }
        }
        let header_names = self.header.captures().any(|slot| slot == Slot::Name);
        match (&self.name, &self.arguments) {
            (NameSource::Header, _) if !header_names => return Err(ShapeError::NoName),
            (NameSource::Body, Arguments::Envelope { .. }) => {}
            (NameSource::Body, _) => return Err(ShapeError::NoEnvelope),
            (_, Arguments::Envelope { .. }) => return Err(ShapeError::NamedTwice),
            _ => {}
        }
        match &self.arguments {
            Arguments::Json(dialect) | Arguments::Envelope { dialect, .. }
                if !dialect.is_plain() =>
            {
                Err(ShapeError::Dialect)
            }
            Arguments::Envelope {
                name, arguments, ..
            } => {
                let top = |path: &Path, keys: &[&str]| match &*path.0 {
                    [key] => keys.contains(&key.as_ref()),
                    _ => false,
                };
                if !top(name, &NAME_KEYS) {
                    return Err(ShapeError::EnvelopePath(name.clone()));
                }
                if !top(arguments, &ARGUMENTS_KEYS) {
                    return Err(ShapeError::EnvelopePath(arguments.clone()));
                }
                Ok(())
            }
            Arguments::Json(_) => Ok(()),
            Arguments::Params { tag, ends, .. } => self.check_params(tag, ends),
        }
    }

    fn check_params(&self, tag: &Pattern, ends: &[End]) -> Result<(), ShapeError> {
        tag.check().map_err(|error| ShapeError::Pattern {
            part: Part::Tag,
            error,
        })?;
        if !matches!(tag.0.first(), Some(Atom::Lit(_))) {
            return Err(ShapeError::NoTrigger);
        }
        if let Some(slot) = tag.captures().find(|&slot| slot == Slot::Name) {
            return Err(ShapeError::Capture {
                part: Part::Tag,
                slot,
            });
        }
        for slot in [Slot::Key, Slot::Value] {
            if !tag.captures().any(|captured| captured == slot) {
                return Err(ShapeError::Uncaptured(slot));
            }
        }
        if ends.is_empty() {
            return Err(ShapeError::NoEnds);
        }
        for (index, end) in ends.iter().enumerate() {
            let part = Part::End(index);
            end.check()
                .map_err(|error| ShapeError::Pattern { part, error })?;
            let captured = end.consume.captures().chain(end.ahead.captures()).next();
            if let Some(slot) = captured {
                return Err(ShapeError::Capture { part, slot });
            }
            if !self.trailer.0.is_empty() {
                self.check_end_before_trailer(index, end)?;
            }
        }
        Ok(())
    }

    /// With a trailer, an end must be decided by its own last literal with nothing looked ahead at,
    /// and the trailer must not read that literal, or a written parameter could be trailer text.
    fn check_end_before_trailer(&self, index: usize, end: &End) -> Result<(), ShapeError> {
        let last = match end.consume.0.last() {
            Some(Atom::Lit(last)) if end.ahead.0.is_empty() => last,
            _ => return Err(ShapeError::ReadsPastTheText(index)),
        };
        let (trailer, word) = (&self.trailer, &self.word);
        let inside = last.char_indices().skip(1).any(|(at, _)| {
            let before = last[..at].chars().next_back();
            reads_through(trailer, word, before, &last[at..], false)
        });
        // Begun before it, the trailer reads the literal after a character of any kind: none, and
        // a word's, for a `\b`.
        let a_word = ['a', 'A', '0', '_'].into_iter().find(|&c| word.contains(c));
        let whole = std::iter::once(None)
            .chain(a_word.map(Some))
            .any(|before| reads_through(trailer, word, before, last, true));
        if inside || whole {
            return Err(ShapeError::TrailerReadsTheEnd(index));
        }
        Ok(())
    }

    /// Free text may not write these, so a header's and a trailer's literals (`name="`, `}`), too
    /// common in free text, are left out.
    pub fn tag_texts<'s>(&'s self) -> Vec<&'s str> {
        let Arguments::Params { tag, ends, .. } = &self.arguments else {
            return Vec::new();
        };
        let mut texts: Vec<&'s str> = Vec::new();
        let mut keep = |text: &'s str| {
            if !texts.contains(&text) {
                texts.push(text);
            }
        };
        if let Some(Atom::Lit(trigger)) = tag.0.first() {
            keep(trigger);
        }
        for end in ends {
            for atom in end.consume.0.iter().chain(end.ahead.0.iter()) {
                if let Atom::Lit(lit) = atom {
                    if lit.chars().nth(1).is_some() && !lit.chars().all(char::is_whitespace) {
                        keep(lit);
                    }
                }
            }
        }
        texts
    }

    pub(crate) fn cap(&self) -> usize {
        usize::try_from(self.hold_cap).unwrap_or(usize::MAX)
    }
}

impl Pattern {
    fn captures(&self) -> impl Iterator<Item = Slot> + '_ {
        self.0.iter().filter_map(|atom| match atom {
            Atom::Run {
                capture: Some(slot),
                ..
            } => Some(*slot),
            _ => None,
        })
    }
}

/// Kept for the life of the process, so a shape compiled at run time can be the `'static` data
/// `CallSyntax::Shaped` holds.
pub fn intern(shape: CallShape) -> &'static CallShape {
    static SHAPES: Interner<CallShape> = Interner::new();
    SHAPES.intern(shape)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(class: Class, min: u16, max: Option<u16>, greedy: bool) -> Atom {
        Atom::Run {
            class,
            min,
            max,
            greedy,
            capture: None,
        }
    }

    fn captured(atom: Atom, slot: Slot) -> Atom {
        match atom {
            Atom::Run {
                class,
                min,
                max,
                greedy,
                ..
            } => Atom::Run {
                class,
                min,
                max,
                greedy,
                capture: Some(slot),
            },
            other => other,
        }
    }

    fn pattern(atoms: impl IntoIterator<Item = Atom>) -> Pattern {
        Pattern(atoms.into_iter().collect())
    }

    #[test]
    fn a_greedy_run_of_any_character_with_no_bound_is_refused() {
        let any = Class::any();
        let word = Class::new([('a', 'z')], false);
        assert_eq!(
            pattern([Atom::Lit("<a>".into()), run(any.clone(), 0, None, true)]).check(),
            Err(PatternError::Undecidable { atom: 1 })
        );
        let spelled = Class::new([('\0', '\u{D7FF}'), ('\u{E000}', char::MAX)], false);
        assert_eq!(
            pattern([run(spelled, 1, None, true)]).check(),
            Err(PatternError::Undecidable { atom: 0 }),
            "`[\\s\\S]+` is the same run"
        );
        for decidable in [
            run(any.clone(), 0, None, false),
            run(any.clone(), 0, Some(64), true),
            run(Class::new([('>', '>')], true), 0, None, true),
            run(word, 1, None, true),
        ] {
            assert_eq!(
                pattern([decidable.clone(), Atom::Lit(">".into())]).check(),
                Ok(()),
                "{decidable:?}"
            );
        }
    }

    #[test]
    fn literals_bounds_and_captures_are_checked_by_place() {
        let word = Class::new([('a', 'z')], false);
        assert_eq!(
            pattern([Atom::Boundary, Atom::Maybe("".into())]).check(),
            Err(PatternError::EmptyLiteral { atom: 1 })
        );
        assert_eq!(
            pattern([run(word.clone(), 3, Some(2), true)]).check(),
            Err(PatternError::Bounds {
                atom: 0,
                min: 3,
                max: 2
            })
        );
        assert_eq!(
            pattern([
                captured(run(word.clone(), 1, None, true), Slot::Name),
                Atom::Lit("=".into()),
                captured(run(word.clone(), 1, None, true), Slot::Name),
            ])
            .check(),
            Err(PatternError::CapturedTwice {
                atom: 2,
                slot: Slot::Name
            })
        );
        assert_eq!(
            pattern([
                captured(run(word.clone(), 1, None, true), Slot::Key),
                Atom::Lit(">".into()),
                captured(run(Class::any(), 0, None, false), Slot::Value),
            ])
            .check(),
            Ok(())
        );
    }

    #[test]
    fn an_end_needs_something_to_match_or_to_look_ahead_at() {
        assert_eq!(End::default().check(), Err(PatternError::EmptyEnd));
        let close = pattern([Atom::Lit("</a>".into())]);
        assert_eq!(
            End {
                consume: close.clone(),
                ahead: Pattern::default()
            }
            .check(),
            Ok(())
        );
        assert_eq!(
            End {
                consume: Pattern::default(),
                ahead: close
            }
            .check(),
            Ok(())
        );
        assert_eq!(
            End {
                consume: pattern([run(Class::any(), 0, None, true)]),
                ahead: Pattern::default()
            }
            .check(),
            Err(PatternError::Undecidable { atom: 0 })
        );
    }

    fn named() -> CallShape {
        let word = Class::new([('a', 'z')], false);
        CallShape {
            header: pattern([
                Atom::Lit("<n=".into()),
                captured(run(word.clone(), 1, None, true), Slot::Name),
                Atom::Lit(">".into()),
            ]),
            name: NameSource::Header,
            arguments: Arguments::Json(Dialect::default()),
            trailer: Pattern::default(),
            word,
            hold_cap: 8,
        }
    }

    fn envelope() -> Arguments {
        Arguments::Envelope {
            dialect: Dialect::default(),
            name: Path::new(["name"]),
            arguments: Path::new(["arguments"]),
        }
    }

    #[test]
    fn a_shape_names_its_call_from_one_place() {
        assert_eq!(named().check(), Ok(()));
        let literal = CallShape {
            name: NameSource::Literal("f".into()),
            ..named()
        };
        assert_eq!(
            literal.check(),
            Ok(()),
            "a name the template writes; the header's capture is not read"
        );
        let unnamed = CallShape {
            header: Pattern::default(),
            ..named()
        };
        assert_eq!(unnamed.check(), Err(ShapeError::NoName));
        let from_the_body = CallShape {
            name: NameSource::Body,
            ..named()
        };
        assert_eq!(from_the_body.check(), Err(ShapeError::NoEnvelope));
        let enveloped = CallShape {
            header: Pattern::default(),
            name: NameSource::Body,
            arguments: envelope(),
            ..named()
        };
        assert_eq!(enveloped.check(), Ok(()));
        let twice = CallShape {
            arguments: envelope(),
            ..named()
        };
        assert_eq!(twice.check(), Err(ShapeError::NamedTwice));
    }

    #[test]
    fn a_header_captures_only_the_name_and_a_trailer_nothing() {
        let word = Class::new([('a', 'z')], false);
        let keyed = CallShape {
            header: pattern([captured(run(word.clone(), 1, None, true), Slot::Key)]),
            name: NameSource::Literal("f".into()),
            ..named()
        };
        assert_eq!(
            keyed.check(),
            Err(ShapeError::Capture {
                part: Part::Header,
                slot: Slot::Key
            })
        );
        let trailing = CallShape {
            trailer: pattern([captured(run(word, 1, None, true), Slot::Name)]),
            ..named()
        };
        assert_eq!(
            trailing.check(),
            Err(ShapeError::Capture {
                part: Part::Trailer,
                slot: Slot::Name
            })
        );
        let undecidable = CallShape {
            trailer: pattern([run(Class::any(), 0, None, true)]),
            ..named()
        };
        assert_eq!(
            undecidable.check(),
            Err(ShapeError::Pattern {
                part: Part::Trailer,
                error: PatternError::Undecidable { atom: 0 }
            })
        );
        assert_eq!(
            undecidable.check().map_err(|error| error.to_string()),
            Err("the trailer: atom 0: a greedy run of any character with no bound".to_string())
        );
    }

    #[test]
    fn json_is_plain_and_an_envelope_is_read_where_its_reader_reads() {
        let bare = CallShape {
            arguments: Arguments::Json(Dialect {
                bare_keys: true,
                string_delims: Box::default(),
            }),
            ..named()
        };
        assert_eq!(bare.check(), Err(ShapeError::Dialect));
        let enveloped = |name: &[&str], arguments: &[&str]| CallShape {
            header: Pattern::default(),
            name: NameSource::Body,
            arguments: Arguments::Envelope {
                dialect: Dialect::default(),
                name: Path::new(name.iter().copied()),
                arguments: Path::new(arguments.iter().copied()),
            },
            ..named()
        };
        assert_eq!(enveloped(&["tool_name"], &["parameters"]).check(), Ok(()));
        assert_eq!(enveloped(&["name"], &["args"]).check(), Ok(()));
        assert_eq!(
            enveloped(&["function", "name"], &["arguments"]).check(),
            Err(ShapeError::EnvelopePath(Path::new(["function", "name"])))
        );
        assert_eq!(
            enveloped(&["name"], &["input"]).check(),
            Err(ShapeError::EnvelopePath(Path::new(["input"])))
        );
    }

    #[test]
    fn an_interned_shape_is_one_copy() {
        let first = intern(named());
        let again = intern(named());
        assert!(std::ptr::eq(first, again));
        assert_eq!(*first, named());
    }
}
