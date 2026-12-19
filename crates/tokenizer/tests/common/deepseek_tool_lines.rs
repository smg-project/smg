//! A recorded DeepSeek V4.1 prompt with its tool lines as DeepSeek's API
//! writes them: the one place where the V4.1 renderer's text departs from
//! the checkpoint's recordings (a recorded integer budget it refuses
//! instead). One copy, shared by the render integration test (`common`)
//! and the crate's own replays (`encoders`, through `#[path]`), so a change
//! to the tool line lands once.

use std::{collections::HashMap, fmt::Write as _};

use serde_json::value::RawValue;

/// `text`, a prompt a checkpoint's `encoding.py` recorded, with each line of
/// its tools sections written as DeepSeek's API writes it: `name`,
/// `description` (`""` when absent or null) and `parameters` (`{}` when
/// absent or null), in that order and nothing else. Each value keeps its
/// recorded spelling; a line that is not a JSON object stays as recorded,
/// and the render it is compared with does not match it.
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
