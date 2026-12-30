use super::*;
use crate::routers::grpc::{regular::symphony::testing::*, utils::ParserResolver};

#[test]
fn either_selector_names_a_complete_table_and_the_tool_selector_wins() {
    let model = "served";
    for (tool, reasoning, table) in [
        (Some("qwen3_tagged"), Some("kimi_k3"), Table::Qwen3Tagged),
        (Some("plain"), Some("qwen3"), Table::Plain),
        (None, Some("plain"), Table::Plain),
        (None, Some("kimi"), Table::Kimi),
    ] {
        let read = reading(&names(tool, reasoning), model, &templates()).unwrap();
        assert!(Arc::ptr_eq(&read.0, &table.shared()));
    }
}

#[test]
fn a_table_whose_marker_the_decoder_drops_keeps_the_special_tokens() {
    let tokenizer = marker_tokenizer();
    assert!(markers_hidden_by_the_decoder(
        &table_with_markers("<bos>", "<eos>"),
        &tokenizer
    ));
    assert!(!markers_hidden_by_the_decoder(
        &table_with_markers("<think>", "</think>"),
        &tokenizer
    ));
    assert!(!markers_hidden_by_the_decoder(
        &table_with_markers("<unknown>", "</unknown>"),
        &tokenizer
    ));
    let shared: Arc<dyn Tokenizer> = Arc::new(marker_tokenizer());
    assert_eq!(
        keeps_special_tokens(
            &names(Some("qwen3"), None),
            "Qwen/Qwen3-8B",
            &templates(),
            &shared,
        ),
        Some(false)
    );
    assert_eq!(
        keeps_special_tokens(
            &names(Some("plain"), None),
            "Qwen/Qwen3-8B",
            &templates(),
            &shared,
        ),
        Some(false)
    );
}

#[test]
fn a_request_past_the_end_keeps_a_special_stop_the_engine_finds_in_the_text() {
    // `<think>` is plain text to this tokenizer; `<eos>` is special and no terminal of the table.
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(marker_tokenizer());
    let table = |stop: &str| {
        table_with_markers("<think>", "</think>")
            .framing("content")
            .stop_tokens([stop])
    };
    let framed = table("<eos>");
    assert!(!markers_hidden_by_the_decoder(&framed, tokenizer.as_ref()));
    assert!(stops_hidden_by_the_decoder(&framed, tokenizer.as_ref()));
    assert!(!stops_hidden_by_the_decoder(
        &table("<unknown>"),
        tokenizer.as_ref()
    ));
    let unframed = table_with_markers("<think>", "</think>").stop_tokens(["<eos>"]);
    assert!(!stops_hidden_by_the_decoder(&unframed, tokenizer.as_ref()));

    let read = Reading(Arc::new(framed), true);
    let keeps =
        |past_the_end| keeps_special_tokens_for(&read, "m", &templates(), &tokenizer, past_the_end);
    assert!(!keeps(false));
    assert!(keeps(true));
}

#[test]
fn a_table_whose_markers_the_decoder_hides_keeps_them() {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(marker_tokenizer());
    let hidden = table_with_markers("<bos>", "<eos>");
    assert!(markers_hidden_by_the_decoder(&hidden, tokenizer.as_ref()));

    let read = |table: &str, prompt: &str| {
        reasoning_open(&names(Some(table), Some(table)), "m", &templates(), prompt)
            .expect("a table reads")
    };
    let opened = read(
        "kimi_k3",
        "<|open|>message role=\"assistant\"<|sep|><|open|>think<|sep|>",
    );
    assert!(opened.open && !opened.alone);
    let unopened = read("kimi_k3", "<|open|>message role=\"assistant\"<|sep|>");
    assert!(!unopened.open && !unopened.alone);
    assert!(unopened.or_switch(|| true));
    assert!(!unopened.or_switch(|| false));
    let closed = read("qwen3", "<|im_start|>assistant\n<think>\n\n</think>\n\n");
    assert!(closed.closed && !closed.open && !closed.alone);
    assert!(!closed.or_switch(|| true));
    assert!(!closed.or_switch(|| false));
    // Gemma 4 prefills an open thought channel only after a tool response: its table's
    // replay decides alone, and thinking enabled on a new turn does not open the thought.
    let channel = read("gemma4", "<|turn>model\n<|channel>thought\n");
    assert!(channel.open && channel.alone);
    let turn = read("gemma4", "<|turn>model\n");
    assert!(!turn.open && turn.alone);
    assert!(!turn.or_switch(|| true));
    assert!(channel.or_switch(|| false));
}

#[test]
fn a_decided_true_is_answered_as_true_without_asking_again() {
    let templates = templates();
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(marker_tokenizer());
    let asked = std::cell::Cell::new(0);
    let decide = |format: &Format| {
        templates.markers_hidden("m", format, &tokenizer, || {
            asked.set(asked.get() + 1);
            markers_hidden_by_the_decoder(format, tokenizer.as_ref())
        })
    };
    let hidden = table_with_markers("<bos>", "<eos>");
    assert!(decide(&hidden));
    assert!(decide(&hidden));
    assert_eq!(asked.get(), 1);
    let kept = table_with_markers("<think>", "</think>");
    assert!(!decide(&kept));
    assert!(!decide(&kept));
    assert_eq!(asked.get(), 2);
}

#[test]
fn the_decoders_answer_is_decided_once_per_model_tokenizer_and_markers() {
    let templates = templates();
    let (counting, tokenizer) = Counting::shared();
    let qwen3 = names(Some("qwen3"), None);
    let decide = |names: &ModelNames<'_>, tokenizer: &Arc<dyn Tokenizer>| {
        keeps_special_tokens(names, "Qwen/Qwen3-8B", &templates, tokenizer)
    };
    assert_eq!(decide(&qwen3, &tokenizer), Some(false));
    let asked = counting.encodes();
    assert_eq!(asked, Table::Qwen3.format().terminal_texts().count());
    assert_eq!(decide(&qwen3, &tokenizer), Some(false));
    assert_eq!(decide(&qwen3, &tokenizer), Some(false));
    assert_eq!(counting.encodes(), asked);
    assert_eq!(
        decide(&names(Some("qwen3_tagged"), None), &tokenizer),
        Some(false)
    );
    assert_eq!(decide(&names(Some("glm"), None), &tokenizer), Some(false));
    assert_eq!(counting.encodes(), asked);
    // The same model and markers under a replaced tokenizer are asked about again: the
    // entry holds Qwen3's markers still, so the tokenizer alone decides that.
    let (replaced, other) = Counting::shared();
    assert_eq!(decide(&qwen3, &other), Some(false));
    assert_eq!(replaced.encodes(), asked);
    assert_eq!(counting.encodes(), asked);
    assert_eq!(
        decide(&names(Some("mistral_v13"), None), &other),
        Some(false)
    );
    let mistral = Table::MistralV13.format().terminal_texts().count();
    assert_eq!(replaced.encodes(), asked + mistral);
    assert_eq!(
        keeps_special_tokens(&qwen3, "Qwen/Qwen3-4B", &templates, &other,),
        Some(false)
    );
    assert_eq!(replaced.encodes(), 2 * asked + mistral);
}

#[test]
fn the_labels_read_over_the_flags_which_read_over_the_registry() {
    let flags = pair(Some("mistral_v13"), None);
    let known = "Qwen/Qwen3-8B";
    let read = |names: &ModelNames<'_>, model: &str| {
        let Reading(format, _) = reading(names, model, &templates()).unwrap();
        format
    };
    assert_eq!(read(&ModelNames::default(), known).name(), "qwen3");
    assert_eq!(
        read(&ModelNames::flagged(&flags), known).name(),
        "mistral_v13"
    );
    let selected = ModelNames {
        labels: pair(Some("json"), None),
        flags: &flags,
        by_alias: &[],
    };
    assert_eq!(read(&selected, known).name(), "json");
    assert_eq!(read(&ModelNames::default(), "acme/unknown").name(), "plain");
    assert_eq!(
        read(&ModelNames::default(), "acme/Qwen3.5-finetune").name(),
        "plain"
    );
    assert_eq!(read(&names(Some("plain"), None), known).name(), "plain");
}

#[test]
fn an_alias_the_registry_knows_reads_a_served_name_it_does_not() {
    let served = "house-chat-01";
    let known = "house-org/Qwen3-8B";
    assert_eq!(table_for(served), None);
    assert_eq!(table_for(known), Some(Table::Qwen3));
    let by_alias = read_by_alias([
        ("a-house-name", served),
        ("by-alias/Qwen3-8B", served),
        ("by-alias/Llama-4-Scout-17B-16E-Instruct", served),
        ("another-house-name", "house-chat-02"),
        ("also-by-alias/Llama-4-Scout-17B-16E-Instruct", known),
    ]);
    let unnamed = ModelNames {
        by_alias: &by_alias,
        ..ModelNames::default()
    };
    let labeled = |labels| ModelNames {
        labels,
        ..unnamed.clone()
    };
    let flagged = |flags| ModelNames {
        flags,
        ..unnamed.clone()
    };
    let read = |names: &ModelNames<'_>, model: &str| {
        reads(names, model, &templates())
            .map(|format| format.map(|format| format.name().to_string()))
    };
    let table = |name: &str| Ok(Some(name.to_string()));

    assert_eq!(read(&unnamed, served), table("llama4"));
    let label = table_label_read(&unnamed, "meta-llama/Llama-4-Scout-17B-16E-Instruct");
    assert_eq!(label, "llama4");
    assert_eq!(table_label_read(&unnamed, served), label);
    assert_eq!(read(&unnamed, "house-chat-02"), table("plain"));
    assert_eq!(read(&unnamed, known), table("qwen3"));
    let v13 = pair(Some("mistral_v13"), None);
    assert_eq!(read(&labeled(v13.clone()), served), table("mistral_v13"));
    assert_eq!(read(&flagged(&v13), served), table("mistral_v13"));
    assert_eq!(
        read(&labeled(pair(Some("json"), None)), served),
        table("json")
    );
    let reasoning_alone = pair(None, Some("olmo3"));
    assert_eq!(read(&flagged(&reasoning_alone), served), table("olmo3"));
}

#[test]
fn an_unregistered_served_name_uses_its_registered_alias_even_if_it_contains_a_family_name() {
    let served = "acme/Qwen3.5-finetune";
    let alias = "also/Llama-4-Scout-17B-16E-Instruct";
    let by_alias = read_by_alias([(alias, served)]);
    let names = ModelNames {
        by_alias: &by_alias,
        ..ModelNames::default()
    };
    assert_eq!(table_for(served), None);
    assert_eq!(table_label_read(&ModelNames::default(), served), "plain");
    assert_eq!(table_label_read(&names, served), "llama4");
    assert_eq!(
        tables_by_alias(&names, served),
        vec![(alias.to_string(), Table::Llama4)]
    );
}

#[test]
fn a_context_reads_by_its_own_aliases_and_by_no_other_contexts() {
    let served = "house-chat-11";
    assert_eq!(table_for(served), None);
    let context = |aliases: &[(&str, &str)]| {
        ParserResolver::disabled().reading_by_alias(read_by_alias(aliases.iter().copied()).into())
    };
    let one = context(&[("by-alias/Llama-4-Scout-17B-16E-Instruct", served)]);
    let other = context(&[("by-alias/Qwen3-8B", served)]);
    let none = context(&[]);
    let read = |context: &ParserResolver| {
        let names = context.names_of(Names::default());
        let table = reads(&names, served, &templates())
            .map(|format| format.map(|format| format.name().to_string()));
        (table, tables_by_alias(&names, served).len())
    };
    assert_eq!(read(&one), (Ok(Some("llama4".to_string())), 1));
    assert_eq!(read(&other), (Ok(Some("qwen3".to_string())), 1));
    assert_eq!(read(&none), (Ok(Some("plain".to_owned())), 0));
}

#[test]
fn a_workers_reasoning_selector_precedes_the_fleet_and_checkpoint() {
    let flags = pair(Some("qwen3"), None);
    let names = ModelNames {
        labels: pair(None, Some("kimi")),
        flags: &flags,
        by_alias: &[],
    };
    for model in ["moonshotai/Kimi-K3", "unregistered"] {
        assert_eq!(table_label_read(&names, model), "kimi");
    }
}

#[test]
fn a_reasoning_name_alone_the_registry_sets_aside_is_spelled_for_the_warning() {
    let known = "Qwen/Qwen3-8B";
    let aside = |flags: Names, model: &str| set_aside_by_the_registry(&flags, model);
    assert_eq!(
        aside(pair(None, Some("ling")), known),
        Some((Table::Qwen3, Table::Ling))
    );
    assert_eq!(
        aside(pair(None, Some("qwen3")), "stepfun-ai/Step-3.5-Flash"),
        Some((Table::Qwen3Tagged, Table::Qwen3))
    );
    for flags in [
        pair(Some("mistral_v13"), None),
        pair(None, Some(TEMPLATE_PARSER)),
        pair(Some("qwen3"), Some("ling")),
        pair(None, Some("qwen3")),
        Names::default(),
    ] {
        assert_eq!(aside(flags, known), None);
    }
    assert_eq!(aside(pair(None, Some("ling")), "unregistered"), None);
}

#[test]
fn the_flags_read_a_model_the_registry_knows_with_its_own_turn_opener() {
    let step = "stepfun-ai/Step-3.5-Flash";
    let glm46 = "zai-org/GLM-4.6";
    assert_eq!(table_for(step), Some(Table::Qwen3Tagged));
    assert_eq!(table_for(glm46), Some(Table::Glm4));
    let registry = for_model_shared(step).expect("the registry knows Step 3.5 Flash");
    let decided = |flags: &Names, model: &str| match decision(&ModelNames::flagged(flags), model) {
        Decision::Table(format) => format,
        Decision::Template => panic!("a table reads {model}"),
    };

    let by_flags = decided(&pair(Some("qwen3_tagged"), None), step);
    assert!(Arc::ptr_eq(&by_flags, &registry));
    assert!(!Arc::ptr_eq(&by_flags, &Table::Qwen3Tagged.shared()));
    let glm = decided(&pair(Some("glm"), Some("glm4")), glm46);
    assert!(Arc::ptr_eq(&glm, &Table::Glm.shared()));

    let qwen3_reasoning = pair(None, Some("qwen3"));
    assert!(!flags_read_first(&qwen3_reasoning));
    assert!(Arc::ptr_eq(&decided(&qwen3_reasoning, step), &registry));
    assert!(Arc::ptr_eq(
        &decided(&qwen3_reasoning, "acme/unknown-model"),
        &Table::Qwen3.shared()
    ));
    let qwen_pair = pair(Some("qwen3"), Some("qwen3"));
    assert!(flags_read_first(&qwen_pair));
    assert!(Arc::ptr_eq(
        &decided(&qwen_pair, step),
        &Table::Qwen3.shared()
    ));

    let steptml = pair(Some("steptml"), Some("steptml"));
    assert!(matches!(
        reading(&ModelNames::flagged(&steptml), step, &templates()),
        Ok(Reading(_, false))
    ));
    let labeled = ModelNames {
        labels: pair(Some("qwen3_tagged"), None),
        flags: &steptml,
        by_alias: &[],
    };
    assert!(Arc::ptr_eq(
        &match decision(&labeled, step) {
            Decision::Table(format) => format,
            Decision::Template => panic!("the labels' table reads"),
        },
        &registry
    ));
}

#[test]
fn the_table_label_a_model_counts_under_is_known_from_its_names() {
    let no_flags = Names::default();
    let flags = pair(Some("mistral_v13"), None);
    let read = |labels: Names, flags: &Names, model: &str| {
        table_label_read(
            &ModelNames {
                labels,
                flags,
                by_alias: &[],
            },
            model,
        )
    };
    assert_eq!(read(Names::default(), &no_flags, "Qwen/Qwen3-8B"), "qwen3");
    assert_eq!(
        read(pair(Some("kimi_k2"), None), &no_flags, "Qwen/Qwen3-8B"),
        "kimi_k2"
    );
    assert_eq!(
        read(Names::default(), &flags, "acme/unknown-model"),
        "mistral_v13"
    );
    assert_eq!(
        read(
            pair(Some(TEMPLATE_PARSER), None),
            &no_flags,
            "Qwen/Qwen3-8B"
        ),
        "response_template"
    );
    assert_eq!(
        read(Names::default(), &no_flags, "acme/unknown-model"),
        "plain"
    );
    assert_eq!(
        read(pair(Some("plain"), None), &no_flags, "Qwen/Qwen3-8B"),
        "plain"
    );
}

#[test]
fn the_table_the_cards_mark_is_taken_as_a_names_table_is() {
    let step = "stepfun-ai/Step-3.5-Flash";
    assert_eq!(table_for(step), Some(Table::Qwen3Tagged));
    let registry = for_model_shared(step).expect("the registry knows Step 3.5 Flash");
    let none = Names::default();
    let read = |model: &str| {
        let names = ModelNames {
            labels: Names {
                table: Some(Table::Qwen3Tagged),
                tool: None,
                reasoning: None,
            },
            flags: &none,
            by_alias: &[],
        };
        match decision(&names, model) {
            Decision::Table(format) => format,
            Decision::Template => panic!("the mark reads {model}"),
        }
    };
    assert!(Arc::ptr_eq(&read(step), &registry));
    assert!(!Arc::ptr_eq(&read(step), &Table::Qwen3Tagged.shared()));
    assert!(Arc::ptr_eq(
        &read("acme/thinker-1"),
        &Table::Qwen3Tagged.shared()
    ));
}

#[test]
fn the_table_the_cards_mark_reads_over_the_labels_the_flags_and_the_registry() {
    let known = "Qwen/Qwen3-8B";
    let unknown = "acme/served-name";
    assert_eq!(table_for(known), Some(Table::Qwen3));
    assert_eq!(table_for(unknown), None);
    let read = |names: &ModelNames<'_>, model: &str| {
        reads(names, model, &templates())
            .map(|format| format.map(|format| format.name().to_string()))
    };
    let table = |name: &str| Ok(Some(name.to_string()));
    let marked = |tool: Option<&str>, reasoning: Option<&str>| Names {
        table: Some(Table::GptOss),
        ..pair(tool, reasoning)
    };
    let v13 = pair(Some("mistral_v13"), None);
    let no_flags = Names::default();
    fn labeled<'a>(labels: Names, flags: &'a Names) -> ModelNames<'a> {
        ModelNames {
            labels,
            flags,
            by_alias: &[],
        }
    }

    assert_eq!(
        read(&labeled(marked(None, None), &v13), unknown),
        table("gpt_oss")
    );
    assert_eq!(
        read(
            &labeled(marked(Some("mistral_v13"), None), &no_flags),
            unknown
        ),
        table("gpt_oss")
    );
    assert_eq!(
        read(&labeled(marked(Some("json"), Some("plain")), &v13), unknown),
        table("gpt_oss")
    );
    assert_eq!(
        read(&labeled(marked(None, None), &no_flags), known),
        table("gpt_oss")
    );
    assert_eq!(
        read(&labeled(v13.clone(), &no_flags), known),
        table("mistral_v13")
    );
}

#[test]
fn a_model_marks_its_table_by_its_cards_or_by_its_name_and_by_no_parser_name() {
    let known = "Qwen/Qwen3-8B";
    let unknown = "acme/served-name";
    assert_eq!(table_for(known), Some(Table::Qwen3));
    assert_eq!(table_for(unknown), None);
    let none = Names::default();
    let named = pair(Some("gpt_oss"), None);
    let same = pair(Some("qwen3"), None);
    let marked = Names {
        table: Some(Table::GptOss),
        ..Names::default()
    };
    fn labeled<'a>(labels: &Names, flags: &'a Names) -> ModelNames<'a> {
        ModelNames {
            labels: labels.clone(),
            flags,
            by_alias: &[],
        }
    }
    for (way, labels, flags, model, marks) in [
        ("the cards", &marked, &none, unknown, true),
        ("the cards over a flag", &marked, &named, unknown, true),
        ("the registry", &none, &none, known, true),
        ("a label", &named, &none, unknown, false),
        ("a label over the registry", &named, &none, known, false),
        ("a label of its table", &same, &none, known, false),
        ("a flag", &none, &named, unknown, false),
        ("a flag over the registry", &none, &named, known, false),
        ("a flag of its table", &none, &same, known, false),
        ("no table", &none, &none, unknown, false),
    ] {
        assert_eq!(
            marked_by_the_model(&labeled(labels, flags), model),
            marks,
            "{way}"
        );
    }
}

#[test]
fn step5_parser_name_and_checkpoints_resolve_to_the_step5_table() {
    for selectors in [
        pair(Some("step5"), None),
        pair(None, Some("step5")),
        pair(Some("step5"), Some("step5")),
    ] {
        assert_eq!(
            check_names(selectors.tool.as_deref(), selectors.reasoning.as_deref()),
            Ok(())
        );
        assert_eq!(
            table_label_read(&ModelNames::labeled(selectors), "served"),
            "step5"
        );
    }

    for model in [
        "stepfun-ai/Step-5-Preview",
        "stepfun-ai/Step-5-Preview-NVFP4",
        "stepfun-ai/Step-5-Preview-BF16",
    ] {
        let Reading(format, _) = reading(&ModelNames::default(), model, &templates()).unwrap();
        assert_eq!(format.name(), "step5", "{model}");
    }
}

#[test]
fn checked_names_accept_table_spellings_and_refuse_unknown_selectors() {
    for table in Table::ALL {
        let name = table.name();
        assert_eq!(check_names(Some(name), Some(name)), Ok(()));
    }
    for label in ["hf", "HF"] {
        for (tool, reason) in [
            (Some(label), None),
            (None, Some(label)),
            (Some(label), Some(label)),
        ] {
            assert_eq!(check_names(tool, reason), Ok(()));
        }
        assert!(check_names(Some(label), Some("qwen3")).is_err());
        assert!(check_names(Some("qwen3"), Some(label)).is_err());
    }
    for name in [
        "qwen",
        "qwen_xml",
        "passthrough",
        "glm45",
        "deepseek_r1",
        "pythonic",
        "base",
        "unknown",
    ] {
        for (tool, reason) in [
            (Some(name), None),
            (None, Some(name)),
            (Some("qwen3"), Some(name)),
        ] {
            assert!(check_names(tool, reason).is_err(), "{tool:?} {reason:?}");
        }
    }
}
