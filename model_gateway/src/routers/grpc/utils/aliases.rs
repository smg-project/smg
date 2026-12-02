//! The gateway's older parser names and the Symphony tables that answer to them.
//!
//! The `--tool-call-parser` and `--reasoning-parser` flags, and a worker's labels, name the older
//! parsers. Under `--parser symphony` a name whose format a table reads selects that table
//! ([`answering_to`]: `qwen` for `qwen3`, `qwen_xml` for `qwen3_tagged`), so a deployment's
//! existing flags keep a working parser when the gateway reads with Symphony; the rule is that
//! every legacy name is a table's own, one of its [`ALIASES`], a reasoning name a table reads
//! the thought for (`THOUGHT_ONLY`), or in [`UNANSWERED`] with the reason, one of them and no
//! more, which the test over both legacy registries holds
//! (`regular::symphony`). The crate knows a table by its own name only (`Table::named`): these
//! names are the gateway's, and live with its parser resolution.

use symphony::formats::Table;

/// The table that answers to `name`: the table named so ([`Table::named`]), else the one whose
/// format the legacy parser of that name reads ([`ALIASES`]); `None` for any other text.
pub fn answering_to(name: &str) -> Option<Table> {
    Table::named(name).or_else(|| {
        let name = name.trim().to_ascii_lowercase();
        let (_, table) = ALIASES.iter().find(|(alias, _)| *alias == name)?;
        Some(*table)
    })
}

/// The other names a table answers to ([`answering_to`]): the gateway's older tool and
/// reasoning parsers that read the table's format, so that a deployment that names one
/// (`--tool-call-parser qwen_xml`) reads with the table (`qwen3_tagged`) when the gateway reads
/// with Symphony. The rule, so that a deployment's existing flags keep a working parser under
/// Symphony, the gateway's default parser: every legacy tool-call or reasoning parser's name
/// whose format a table reads is an alias of that table; a legacy name no table answers to is
/// a reasoning name a table reads the thought for (`THOUGHT_ONLY`) or is
/// in [`UNANSWERED`] with the reason (what it selects then is said there), `passthrough`
/// among them, which leaves its channel as written and names no table. A row may also be
/// the name a downstream launcher passes for a model family whose table has no older parser
/// (`muse` for `muse_spark`), so that the launcher's flags read with the table, or an engine's
/// exact name for a table (`llama4_pythonic` for `llama4`, which answers to the generic legacy
/// name `pythonic` too). One row names a family, not a format:
/// `minimax` reads with the table of the family's current line (`minimax_m3`), though the
/// legacy reasoning parser of that name reads the M2 line's thought; a deployment of that line
/// names its table by the table's own name, `minimax_m2`, where the registry does not list
/// its model: alone, the name gives way to the registry ([`gives_way`]).
pub const ALIASES: [(&str, Table); 23] = [
    ("qwen", Table::Qwen3),
    ("qwen_xml", Table::Qwen3Tagged),
    ("qwen_coder", Table::Qwen3Tagged),
    ("nemotron", Table::Qwen3Tagged),
    ("glm47_moe", Table::Glm),
    ("glm45_moe", Table::Glm4),
    ("hy_v4", Table::Hy4),
    ("deepseek31", Table::DeepSeekV3_1),
    ("deepseek_v31", Table::DeepSeekV3_1),
    ("deepseek", Table::DeepSeekV3),
    ("deepseek32", Table::DeepSeekV3_2),
    ("deepseek_v41", Table::DeepSeekV4_1),
    ("llama4_pythonic", Table::Llama4),
    ("pythonic", Table::Llama4),
    ("step3", Table::Steptml),
    ("minimax", Table::MinimaxM3),
    ("muse", Table::MuseSpark),
    // Command A's and Command R v01's calls, and Command A's thought. Where the table reads
    // otherwise than the legacy parsers of the two names read: `docs/tables.md`, the
    // Command table.
    ("cohere", Table::Command),
    ("cohere_cmd", Table::Command),
    ("kimik2", Table::KimiK2),
    ("kimi_thinking", Table::KimiK2),
    ("kimi_k25", Table::KimiK2),
    // Llama 3.2's calls behind the python tag, `;` between them: the format Llama 3.1's models
    // write, which the json table reads. One shape differs: the legacy parser took the tag
    // anywhere in the text, prose before it as content; the table reads it at the output's
    // start only, as the engine's own reader of the family does, and an output with prose
    // before the tag is content whole (`docs/tables.md`, the JSON table).
    ("llama", Table::Json),
];

/// The legacy parsers' names no table answers to ([`answering_to`] gives `None`) and no table
/// reads the thought for (`thought_only`), each
/// with the reason, so that every name of the gateway's two parser registries is accounted
/// for: a legacy name is here, or is one a table answers to, or is in `THOUGHT_ONLY`, one of
/// the three and no more,
/// which the gateway's test over its registries holds; so a new legacy name cannot go
/// unmapped, and a table that takes a name here removes its row. Under Symphony no name here
/// keeps the legacy parsers. `sarashina` selects its own table for the calls, beside the
/// thought the reasoning side names. `passthrough` names no reader in either kind: the table
/// that reads the model goes without that channel, but for a table the model's cards mark,
/// which reads the model whole; alone it selects nothing, so the next source decides, and a
/// model nothing else reads is read by the plain table.
/// A model whose cards mark a table is read by that table ahead of every name, the names here
/// among them.
pub const UNANSWERED: [(&str, &str); 2] = [
    (
        "passthrough",
        "leaves its channel as written and names no table: the table that reads the model \
         hands that channel on unread, and both names leave the whole output as content",
    ),
    ("sarashina", "Sarashina's calls: no table"),
];

/// The legacy reasoning parsers' names a table reads the thought for ([`thought_only`]), each
/// with that table: a thought between `<think>` and `</think>` that is no one table's own
/// (`base` has no family; the thought of each other name is shared by families whose calls
/// differ), so no table answers to the name ([`answering_to`] gives `None`): beside a tool-call name it is not
/// asked, and alone it selects nothing while another reader is left, the registry's table for
/// a model it knows or the table a part of the served name marks for the whole output. Where
/// nothing else reads the model, the table here reads its thought and hands its calls on
/// unread, in the content as written, in the place of the legacy reasoning parser of the name,
/// which read no call either; over a served name whose longest part marks no row its thought
/// is laid on the table that reads the calls of that part (`sarashina`'s). Read alone, the
/// table begins as the name's legacy parser began, which took no prompt: inside the thought
/// under `deepseek_r1` and `qwen3_thinking`, outside it under the other names unless the
/// request's thinking switch says the output begins inside it; no text of the prompt decides
/// it (`symphony::ThoughtStart`). Laid on a table that reads the calls, the thought begins
/// where the replay of the prompt leaves the turn: there an answer with no closing marker,
/// on a prompt that opens no thought, is content, where the legacy parsers of `deepseek_r1`
/// and `qwen3_thinking` read it as the thought.
pub(crate) const THOUGHT_ONLY: [(&str, Table); 5] = [
    ("base", Table::Qwen3),
    ("qwen3_thinking", Table::Qwen3),
    ("glm45", Table::Glm4),
    ("nano_v3", Table::Qwen3Tagged),
    ("deepseek_r1", Table::DeepSeekV3),
];

/// The table that reads the thought alone under `name`, a legacy reasoning parser's
/// ([`THOUGHT_ONLY`]); `None` for any other text.
pub(crate) fn thought_only(name: &str) -> Option<Table> {
    let name = name.trim();
    THOUGHT_ONLY
        .iter()
        .find(|(legacy, _)| legacy.eq_ignore_ascii_case(name))
        .map(|(_, table)| *table)
}

/// The legacy reasoning parsers' names that give way where they stand alone ([`gives_way`]): a
/// table answers to each, and before the table came each selected nothing, its parser reading
/// the thought beside whatever read the calls. A source that names one and no tool-call parser
/// still selects nothing while another reader is left: the registry's table reads a model it
/// knows, and what the next source's names select reads the others. The name's table reads
/// where nothing else does, in the place of the legacy parsers. `minimax`, a family's name with
/// two lines, joined them so that the registry, which tells the lines apart, reads a model of
/// either line it lists; alone, it selected the M2 line's table before.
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
