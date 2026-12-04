//! Accepted parser spellings and family detection for checkpoint names outside the exact registry.
use super::Table;

/// Additional operator and engine spellings for the native format tables.
pub const ALIASES: [(&str, Table); 26] = [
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
    ("minimax", Table::MinimaxM3),
    ("muse", Table::MuseSpark),
    ("cohere", Table::Command),
    ("cohere_cmd", Table::Command),
    ("kimik2", Table::KimiK2),
    ("kimi_thinking", Table::KimiK2),
    ("kimi_k25", Table::KimiK2),
    ("llama", Table::Json),
    ("passthrough", Table::Plain),
    ("step3", Table::Steptml),
    ("glm45", Table::Base),
    ("nano_v3", Table::Base),
    ("qwen3_thinking", Table::DeepSeekR1),
];
/// A parser flag, label or endpoint's spelling, independent of case.
pub fn answering_to(name: &str) -> Option<Table> {
    Table::named(name).or_else(|| {
        ALIASES
            .iter()
            .find(|(alias, _)| alias.eq_ignore_ascii_case(name.trim()))
            .map(|(_, table)| *table)
    })
}

/// Step 3's named thought selector begins inside a preopened thought even when
/// no prompt accompanies the text. Its tool selector reads the SteptML call block.
pub fn reasoning_table(name: &str) -> Option<Table> {
    if name.trim().eq_ignore_ascii_case("step3") {
        Some(Table::DeepSeekR1)
    } else {
        answering_to(name)
    }
}

/// The native format names and their additional spellings, sorted and deduplicated.
pub fn parser_names() -> Vec<String> {
    let mut names: Vec<_> = Table::ALL
        .iter()
        .map(|table| table.name().to_owned())
        .chain(ALIASES.iter().map(|(name, _)| (*name).to_owned()))
        .collect();
    names.sort_unstable();
    names.dedup();
    names
}

/// Family spellings for unlisted checkpoints, with variants before their broader family.
const FAMILIES: &[(&str, Table)] = &[
    ("minimaxai/minimax-m3", Table::MinimaxM3),
    ("command-r-plus", Table::Command),
    ("deepseek-v3.1", Table::DeepSeekV3_1),
    ("deepseek-v3-1", Table::DeepSeekV3_1),
    ("deepseek-v3.2", Table::DeepSeekV3_2),
    ("deepseek-v4.1", Table::DeepSeekV4_1),
    ("deepseek_v41", Table::DeepSeekV4_1),
    ("deepseek-v41", Table::DeepSeekV4_1),
    ("c4ai-command", Table::Command),
    ("qwen3-coder", Table::Qwen3Tagged),
    ("deepseek-v3", Table::DeepSeekV3),
    ("deepseek-v4", Table::DeepSeekV4),
    ("deepseek_v4", Table::DeepSeekV4),
    ("deepseek-r1", Table::DeepSeekV3),
    ("cohereforai", Table::Command),
    ("nemotron-3", Table::Qwen3Tagged),
    ("nemotron-nano-8b-v1", Table::LlamaNemotron),
    ("nemotron-super-49b-v1", Table::LlamaNemotron),
    ("minimax-m3", Table::MinimaxM3),
    ("llama-3.2", Table::Json),
    ("deepseek-", Table::Pythonic),
    ("sarashina", Table::Sarashina),
    ("command-r", Table::Command),
    ("command-a", Table::Command),
    ("mistral-", Table::Mistral),
    ("mixtral-", Table::Mistral),
    ("gpt-3.5", Table::Json),
    ("claude-", Table::Json),
    ("qwen3.5", Table::Qwen3Tagged),
    ("qwen3.6", Table::Qwen3Tagged),
    ("qwen3.8", Table::Qwen3Tagged),
    ("llama-4", Table::Pythonic),
    ("glm-4.5", Table::Glm4),
    ("glm-4.6", Table::Glm4),
    ("glm-4.7", Table::Glm),
    ("kimi-k2", Table::KimiK2),
    ("kimi-k3", Table::KimiK3),
    ("kimi_k3", Table::KimiK3),
    ("inkling", Table::Inkling),
    ("minimax", Table::MinimaxM2),
    ("gemini-", Table::Json),
    ("gemma-4", Table::Gemma4),
    ("gpt-4o", Table::Json),
    ("llama-", Table::Json),
    ("step-3", Table::Steptml),
    ("cohere", Table::Command),
    ("gemma4", Table::Gemma4),
    ("gemma-", Table::Json),
    ("gpt-4", Table::Json),
    ("glm-5", Table::Glm),
    ("step3", Table::Steptml),
    ("hy_v4", Table::Hy4),
    ("mm-m3", Table::MinimaxM3),
    ("palm-", Table::Json),
    ("qwen", Table::Qwen3),
    ("glm-", Table::Json),
    ("hy4", Table::Hy4),
    ("nemotron-nano", Table::Base),
    ("nemotron-super", Table::Base),
    ("glm45", Table::Base),
    ("glm47", Table::Base),
    ("kimi", Table::Kimi),
    ("nano-v3", Table::Base),
    ("mm-m2", Table::MinimaxM2),
];

/// The response format for a checkpoint whose name matches a known family.
pub fn detected_table(model: &str) -> Option<Table> {
    let model = model.to_ascii_lowercase();
    FAMILIES
        .iter()
        .find_map(|(stem, table)| model.contains(stem).then_some(*table))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selectors_cover_the_tools_and_thought_formats_in_deployment() {
        let calls = [
            "passthrough",
            "json",
            "gemma4",
            "mistral",
            "qwen",
            "qwen_xml",
            "qwen_coder",
            "nemotron",
            "pythonic",
            "llama",
            "deepseek",
            "deepseek31",
            "deepseek32",
            "deepseek_v4",
            "deepseek_v41",
            "glm45_moe",
            "glm47_moe",
            "step3",
            "sarashina",
            "kimik2",
            "kimi_k3",
            "inkling",
            "minimax_m2",
            "minimax_m3",
            "hy_v4",
            "cohere",
        ];
        let thoughts = [
            "base",
            "passthrough",
            "deepseek_r1",
            "qwen3",
            "gemma4",
            "qwen3_thinking",
            "kimi",
            "glm45",
            "step3",
            "minimax",
            "minimax_m3",
            "hy_v4",
            "cohere_cmd",
            "nano_v3",
            "inkling",
            "deepseek_v31",
            "deepseek_v4",
            "deepseek_v41",
            "kimi_k25",
            "kimi_thinking",
            "kimi_k3",
        ];
        let offered = parser_names();
        assert!(offered.windows(2).all(|p| p[0] < p[1]));
        for name in calls.into_iter().chain(thoughts) {
            assert!(offered.iter().any(|n| n == name), "{name}");
            assert!(answering_to(name).is_some(), "{name}");
        }
    }

    #[test]
    fn model_patterns_select_one_response_format() {
        for (id, expected) in [
            ("local/DeepSeek-R1-quant", Some(Table::DeepSeekV3)),
            ("local/DeepSeek-V4.1", Some(Table::DeepSeekV4_1)),
            ("acme/Qwen3.8-quant", Some(Table::Qwen3Tagged)),
            ("local/SARASHINA-2", Some(Table::Sarashina)),
            ("local/nano-v3", Some(Table::Base)),
            ("local/mm-m2-quant", Some(Table::MinimaxM2)),
            (
                "nvidia/Llama-3.1-Nemotron-Nano-8B-v1-AWQ",
                Some(Table::LlamaNemotron),
            ),
            (
                "local/Llama-3_3-Nemotron-Super-49B-v1_5-AWQ",
                Some(Table::LlamaNemotron),
            ),
            ("acme/unknown", None),
        ] {
            assert_eq!(detected_table(id), expected, "{id}");
        }
    }
}
