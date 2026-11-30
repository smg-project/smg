use super::*;

#[test]
fn every_alias_spells_its_table_and_is_no_tables_own_name() {
    let mut seen = std::collections::HashSet::new();
    for (alias, table) in ALIASES {
        assert!(seen.insert(alias), "{alias} is listed twice");
        assert!(
            Table::ALL.iter().all(|own| own.name() != alias),
            "{alias} is a table's own name"
        );
        assert_eq!(Table::named(alias), None, "{alias} is a table's own name");
        // Every table a name can select stands in `ALL`: `Table::shared` keeps its tables
        // at their positions there.
        assert!(Table::ALL.contains(&table), "{alias}'s table is not in ALL");
        assert_eq!(answering_to(alias), Some(table), "{alias}");
        assert_eq!(
            answering_to(&alias.to_ascii_uppercase()),
            Some(table),
            "{alias}"
        );
    }
    assert_eq!(answering_to("llama"), Some(Table::Json));
    assert_eq!(answering_to("pythonic"), Some(Table::Llama4));
    assert_eq!(answering_to("step3"), Some(Table::Steptml));
    assert_eq!(answering_to("sarashina"), None);
    assert_eq!(answering_to("passthrough"), None);
    // A launcher's name for a family whose table has no older parser answers for the table.
    assert_eq!(answering_to("muse"), Some(Table::MuseSpark));
    assert_eq!(Table::named("muse"), None);
}

#[test]
fn every_unanswered_name_answers_to_no_table_and_says_why() {
    let mut seen = std::collections::HashSet::new();
    for (name, reason) in UNANSWERED {
        assert!(seen.insert(name), "{name} is listed twice");
        assert_eq!(
            name,
            name.trim().to_ascii_lowercase(),
            "{name} is not spelled as the legacy registries spell their names"
        );
        assert_eq!(Table::named(name), None, "{name} is a table's own name");
        assert_eq!(
            answering_to(name),
            None,
            "{name} answers to a table: remove its row"
        );
        assert!(!reason.trim().is_empty(), "{name} has no reason");
    }
}

#[test]
fn every_thought_name_reads_by_its_table_and_answers_to_none() {
    let mut seen = std::collections::HashSet::new();
    for (name, table) in THOUGHT_ONLY {
        assert!(seen.insert(name), "{name} is listed twice");
        assert_eq!(
            name,
            name.trim().to_ascii_lowercase(),
            "{name} is not spelled as the legacy registries spell their names"
        );
        assert_eq!(
            answering_to(name),
            None,
            "{name} answers to a table: remove its row"
        );
        assert!(
            UNANSWERED.iter().all(|(listed, _)| *listed != name),
            "{name} is listed as unanswered too"
        );
        assert!(!gives_way(name), "{name} gives way too");
        // The lookup takes the name as the flags and the labels may spell it.
        assert_eq!(thought_only(name), Some(table));
        assert_eq!(
            thought_only(&format!(" {} ", name.to_ascii_uppercase())),
            Some(table)
        );
    }
    for other in ["passthrough", "step3", "kimi", "qwen3", "deepseek", ""] {
        assert_eq!(thought_only(other), None, "{other}");
    }
}
