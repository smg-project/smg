//! Parser selector spellings and the reasoning selectors that defer to a known checkpoint.
pub use symphony::formats::{answering_to, ALIASES};
/// Family-wide reasoning selectors whose exact checkpoint, when known, supplies a more specific format.
pub const GIVING_WAY: [&str; 3] = ["kimi", "cohere_cmd", "minimax"];

/// Whether `name` is a reasoning parser's that gives way where it stands alone
/// (`GIVING_WAY`).
pub fn gives_way(name: &str) -> bool {
    let name = name.trim();
    GIVING_WAY
        .iter()
        .any(|legacy| legacy.eq_ignore_ascii_case(name))
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/utils/aliases/tests.rs"]
mod tests;
