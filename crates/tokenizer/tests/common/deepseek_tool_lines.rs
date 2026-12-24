//! The V4.1 renderer writes tool lines as DeepSeek's API does, unlike its
//! recordings; `render_ids_api_tool_lines.json` holds a rewritten one's ids.
//! One copy, for the render integration test and, by `#[path]`, the crate.

use std::{collections::HashMap, fmt::Write as _};

use serde_json::value::RawValue;

/// `text` with each tools-section line as the API writes it (`push_tool_line`),
/// values spelled as recorded; a line that is not a JSON object stays as is.
pub fn with_the_apis_tool_lines(text: &str) -> String {
    const SECTION: &str = "### Available Tool Schemas\n\n";
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find(SECTION) {
        let (before, section) = rest.split_at(at + SECTION.len());
        out.push_str(before);
        let end = section.find("\n\n").unwrap_or(section.len());
        for (index, line) in section[..end].split('\n').enumerate() {
            if index > 0 {
                out.push('\n');
            }
            let Ok(fields) = serde_json::from_str::<HashMap<String, &RawValue>>(line) else {
                out.push_str(line);
                continue;
            };
            let field = |key: &str| {
                fields
                    .get(key)
                    .map(|raw| raw.get())
                    .filter(|raw| *raw != "null")
            };
            let _ = write!(
                out,
                "{{\"name\": {}, \"description\": {}, \"parameters\": {}}}",
                field("name").unwrap_or("null"),
                field("description").unwrap_or("\"\""),
                field("parameters").unwrap_or("{}"),
            );
        }
        rest = &section[end..];
    }
    out.push_str(rest);
    out
}
