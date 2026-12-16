//! The `smg:policy` package combines the interfaces and worlds in `contracts/smg-policy.wit.in`
//! with the `types` interface from `types.rs`, in descriptor order. Edit those sources.
//! `tests/plugin/wit.rs` compares the result byte for byte with `contracts/smg-policy.wit`
//! and rewrites it with `SMG_POLICY_WIT_WRITE=1`. Exhaustive Rust record probes catch
//! added, removed or renamed fields at compile time and check field types for drift.

mod probes;
mod types;

pub use probes::drift;

pub(crate) const TYPES_MARKER: &str = "{{types}}";

const GENERATED: &str =
    "  // rendered from src/plugins/wit/types.rs by smg_grand_central::plugins::wit; edit the descriptors, not this file";

/// One field of a WIT record: its name and type, both in WIT spelling.
pub(crate) struct Field {
    pub(crate) name: &'static str,
    pub(crate) ty: &'static str,
}

/// Use WIT spelling and omit the `///` prefix from `doc`. Set `blank_before` for a blank
/// separator and `inline` for a single-line record or variant.
pub(crate) enum Item {
    Flags {
        name: &'static str,
        doc: &'static [&'static str],
        cases: &'static [&'static str],
        blank_before: bool,
    },
    Enum {
        name: &'static str,
        doc: &'static [&'static str],
        cases: &'static [&'static str],
        blank_before: bool,
    },
    Variant {
        name: &'static str,
        doc: &'static [&'static str],
        cases: &'static [&'static str],
        inline: bool,
        blank_before: bool,
    },
    Record {
        name: &'static str,
        doc: &'static [&'static str],
        fields: &'static [Field],
        inline: bool,
        blank_before: bool,
    },
}

impl Item {
    fn doc(&self) -> &'static [&'static str] {
        match self {
            Item::Flags { doc, .. }
            | Item::Enum { doc, .. }
            | Item::Variant { doc, .. }
            | Item::Record { doc, .. } => doc,
        }
    }

    fn blank_before(&self) -> bool {
        match self {
            Item::Flags { blank_before, .. }
            | Item::Enum { blank_before, .. }
            | Item::Variant { blank_before, .. }
            | Item::Record { blank_before, .. } => *blank_before,
        }
    }

    pub(crate) fn fields(&self) -> &'static [Field] {
        match self {
            Item::Record { fields, .. } => fields,
            _ => &[],
        }
    }

    pub(crate) fn name(&self) -> &'static str {
        match self {
            Item::Flags { name, .. }
            | Item::Enum { name, .. }
            | Item::Variant { name, .. }
            | Item::Record { name, .. } => name,
        }
    }

    fn render(&self, out: &mut String) {
        if self.blank_before() {
            out.push('\n');
        }
        for line in self.doc() {
            out.push_str("  ///");
            out.push_str(line);
            out.push('\n');
        }
        match self {
            Item::Flags { name, cases, .. } => one_line(out, "flags", name, cases),
            Item::Enum { name, cases, .. } => one_line(out, "enum", name, cases),
            Item::Variant {
                name,
                cases,
                inline: true,
                ..
            } => one_line(out, "variant", name, cases),
            Item::Variant {
                name,
                cases,
                inline: false,
                ..
            } => many_lines(out, "variant", name, cases.iter().map(|c| (*c).to_string())),
            Item::Record {
                name,
                fields,
                inline,
                ..
            } => {
                let entries = fields.iter().map(|f| format!("{}: {}", f.name, f.ty));
                if *inline {
                    let entries: Vec<String> = entries.collect();
                    let entries: Vec<&str> = entries.iter().map(String::as_str).collect();
                    one_line(out, "record", name, &entries);
                } else {
                    many_lines(out, "record", name, entries);
                }
            }
        }
    }
}

fn one_line(out: &mut String, kind: &str, name: &str, entries: &[&str]) {
    out.push_str("  ");
    out.push_str(kind);
    out.push(' ');
    out.push_str(name);
    out.push_str(" { ");
    out.push_str(&entries.join(", "));
    out.push_str(" }\n");
}

fn many_lines(out: &mut String, kind: &str, name: &str, entries: impl Iterator<Item = String>) {
    out.push_str("  ");
    out.push_str(kind);
    out.push(' ');
    out.push_str(name);
    out.push_str(" {\n");
    for entry in entries {
        out.push_str("    ");
        out.push_str(&entry);
        out.push_str(",\n");
    }
    out.push_str("  }\n");
}

pub fn render_types() -> String {
    let mut out = String::from("interface types {\n");
    out.push_str(GENERATED);
    out.push('\n');
    for item in types::TYPES {
        item.render(&mut out);
    }
    out.push_str("}\n");
    out
}

/// The template must contain exactly one `{{types}}` on its own line ending in bare LF.
/// Check and replace the same string so a malformed marker fails the drift test.
pub fn render(template: &str) -> Result<String, String> {
    let marker_line = format!("{TYPES_MARKER}\n");
    let own_line = template
        .lines()
        .filter(|line| *line == TYPES_MARKER)
        .count()
        == 1;
    if template.matches(TYPES_MARKER).count() != 1 || !own_line || !template.contains(&marker_line)
    {
        return Err(format!(
            "the template carries {TYPES_MARKER} once, on a line of its own ending in a newline"
        ));
    }
    let types = render_types();
    Ok(template.replacen(&marker_line, &types, 1))
}

pub(crate) fn record(name: &str) -> Option<&'static Item> {
    types::TYPES
        .iter()
        .find(|item| matches!(item, Item::Record { .. }) && item.name() == name)
}

#[cfg(test)]
#[path = "../../../tests/unit/plugins/wit/tests.rs"]
mod tests;
