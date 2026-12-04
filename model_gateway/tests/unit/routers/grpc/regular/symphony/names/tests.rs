use super::*;
use crate::routers::grpc::{regular::symphony::testing::*, utils::ParserResolver};

#[test]
fn the_tool_call_name_selects_the_table_that_answers_to_it() {
    assert_eq!(named_table(&Names::default()), None);
    for (tool, reasoning, expected) in [
        (Some("qwen_xml"), Some("qwen3"), Table::Qwen3Tagged),
        (Some("kimi_k3"), None, Table::KimiK3),
        (Some("kimik2"), Some("kimi_thinking"), Table::KimiK2),
        (Some("glm45_moe"), Some("glm45"), Table::Glm4),
        (Some("glm47_moe"), Some("glm45"), Table::Glm),
        (Some("deepseek32"), None, Table::DeepSeekV3_2),
        (Some("llama"), None, Table::Json),
        (Some("pythonic"), None, Table::Pythonic),
        (Some("sarashina"), None, Table::Sarashina),
        (Some("step3"), None, Table::Steptml),
        (None, Some("deepseek_r1"), Table::DeepSeekR1),
        (None, Some("hy_v4"), Table::Hy4),
        (None, Some("kimi"), Table::Kimi),
        (Some("passthrough"), None, Table::Plain),
    ] {
        assert_eq!(named_table(&pair(tool, reasoning)), Some(expected));
    }
}

#[test]
fn a_table_whose_marker_the_decoder_drops_keeps_the_special_tokens() {
    let tokenizer = marker_tokenizer();
    // A marker the decoder drops with the special tokens: the table needs them kept.
    assert!(markers_hidden_by_the_decoder(
        &table_with_markers("<bos>", "<eos>"),
        &tokenizer
    ));
    // Markers the decoder keeps either way, and a marker the tokenizer does not know,
    // which decodes to nothing with or without them: read as before.
    assert!(!markers_hidden_by_the_decoder(
        &table_with_markers("<think>", "</think>"),
        &tokenizer
    ));
    assert!(!markers_hidden_by_the_decoder(
        &table_with_markers("<unknown>", "</unknown>"),
        &tokenizer
    ));
    // Neither Qwen3 nor the plain format needs special tokens in this vocabulary.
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
            &names(Some("passthrough"), None),
            "Qwen/Qwen3-8B",
            &templates(),
            &shared,
        ),
        Some(false)
    );
}

#[test]
fn a_table_whose_markers_the_decoder_hides_keeps_them() {
    // The Kimi K3 table's markers are special tokens of this vocabulary (`<bos>` stands for
    // them here): the table that reads the response says so itself, whatever a legacy parser
    // of the same name would require; under the legacy parsers there is no table to ask.
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(marker_tokenizer());
    let hidden = table_with_markers("<bos>", "<eos>");
    assert!(markers_hidden_by_the_decoder(&hidden, tokenizer.as_ref()));

    // Where the table reads, its replay of the prompt answers: Kimi K3's prompt opens the
    // thought, a prompt that writes no such opener does not; the request's thinking switch
    // is heard beside the replay.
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
    // A prompt that closed the thought itself is past it, whatever the switch says.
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
    // Markers this vocabulary hides: decided true once, answered true after.
    let hidden = table_with_markers("<bos>", "<eos>");
    assert!(decide(&hidden));
    assert!(decide(&hidden));
    assert_eq!(asked.get(), 1);
    // Markers it keeps, for the same model: decided again, false, once.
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
    // The first request asks the tokenizer about every marker of the table; the next ones
    // for the same model, tokenizer and markers ask nothing.
    assert_eq!(decide(&qwen3, &tokenizer), Some(false));
    let asked = counting.encodes();
    assert_eq!(asked, Table::Qwen3.format().terminal_texts().count());
    assert_eq!(decide(&qwen3, &tokenizer), Some(false));
    assert_eq!(decide(&qwen3, &tokenizer), Some(false));
    assert_eq!(counting.encodes(), asked);
    // A table with the same markers is decided: the tagged syntax over the same table, and
    // GLM's table, whose markers are Qwen3's (its tags are the call syntax's).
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
    // A table with other markers is asked about again, on the tokenizer in place.
    assert_eq!(
        decide(&names(Some("mistral_v13"), None), &other),
        Some(false)
    );
    let mistral = Table::MistralV13.format().terminal_texts().count();
    assert_eq!(replaced.encodes(), asked + mistral);
    // Another model asks for itself.
    assert_eq!(
        keeps_special_tokens(&qwen3, "Qwen/Qwen3-4B", &templates, &other,),
        Some(false)
    );
    assert_eq!(replaced.encodes(), 2 * asked + mistral);
}

/// The precedence among the parser names set for a model, which [`super::reads`] states
/// once: the labels of the model's workers read over the gateway's flags; the flags read over
/// the registry's table, for a model it knows as for one it does not, a reasoning name alone
/// that a table answers to excepted; the registry reads where neither selects anything; and
/// nothing names a table for the rest. Each rule in turn.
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
        labels: pair(Some("pythonic"), None),
        flags: &flags,
        by_alias: &[],
    };
    assert_eq!(read(&selected, known).name(), "pythonic");
    assert_eq!(read(&ModelNames::default(), "acme/unknown").name(), "plain");
    assert_eq!(
        read(&ModelNames::default(), "acme/Qwen3.5-finetune").name(),
        "qwen3"
    );
    let no_tools = read(&names(Some("passthrough"), None), known);
    assert!(no_tools.call_syntax().is_none());
    assert!(no_tools.reasoning_open("<|im_start|>assistant\n<think>"));
    let no_reasoning = read(&names(None, Some("passthrough")), known);
    assert!(no_reasoning.call_syntax().is_some());
    assert!(!no_reasoning.reasoning_open("<|im_start|>assistant\n<think>"));
}

/// A served name the registry does not know is read by the registry's table for a configured
/// alias it is served under, where no name is set for it at all: the first alias the registry
/// knows, in their sorted order; aliases the registry does not know leave the legacy parsers.
/// A name in either source reads as it does without an alias, and a served name the registry
/// knows keeps its own table whatever its aliases name. The registration check counts the
/// model under the same table.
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
        read(&labeled(pair(Some("pythonic"), None)), served),
        table("pythonic")
    );
    let reasoning_alone = pair(None, Some("deepseek_r1"));
    assert_eq!(
        read(&flagged(&reasoning_alone), served),
        table("deepseek_r1")
    );
}

/// A served name a legacy registry detects a parser for keeps the legacy parsers, as before
/// the aliases were read, whatever table an alias of it names: the parser its name selects
/// reads its tool calls or its thought, which the alias's table need not.
#[test]
fn a_recognized_served_family_is_not_read_by_its_alias() {
    let by_tools = "llama-house";
    let by_reasoning = "house-nano-v3";
    assert_eq!(detected_table(by_reasoning), Some(Table::Base));
    let aliases = [
        ("recognized/Qwen3-8B", by_tools),
        ("recognized-too/Qwen3-8B", by_reasoning),
    ];
    for (alias, served) in aliases {
        assert_eq!(table_for(alias), Some(Table::Qwen3));
        assert_eq!(table_for(served), None);
    }
    let by_alias = read_by_alias(aliases);
    for (_, served) in aliases {
        let names = ModelNames {
            by_alias: &by_alias,
            ..ModelNames::default()
        };
        assert_eq!(
            reads(&names, served, &templates())
                .map(|format| format.map(|format| format.name().to_string())),
            Ok(Some(
                if served == by_tools { "json" } else { "base" }.to_string()
            ))
        );
        assert!(tables_by_alias(&names, served).is_empty());
    }
}

/// The record of the aliases is its context's own: a served name one context reads by an
/// alias is nothing to a context that configures no alias, and two contexts that name
/// different tables for one served name read it each by its own, whichever was built last.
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

/// A reasoning name that gives way, alone in a source: the registry's table reads a model it
/// knows and the table the flags' tool-call name selects reads another, as before the name's
/// table came. The name's table reads where the legacy parsers would read with the name:
/// nothing else selects anything, and a worker's own reasoning name stands before the flag's.
#[test]
fn a_reasoning_name_that_gives_way_reads_where_no_other_table_does() {
    let unknown = "acme/ministral-3-14b-instruct-w4a16";
    let kimi = || pair(None, Some("kimi"));
    let cohere_cmd = || pair(None, Some("cohere_cmd"));
    let cases = [
        (
            kimi(),
            Names::default(),
            "moonshotai/Kimi-K3",
            Some("kimi_k3"),
        ),
        (kimi(), pair(Some("qwen"), None), unknown, Some("qwen3")),
        (kimi(), Names::default(), unknown, Some("kimi")),
        (
            Names::default(),
            kimi(),
            "moonshotai/Kimi-K3",
            Some("kimi_k3"),
        ),
        (Names::default(), kimi(), unknown, Some("kimi")),
        (
            pair(None, Some("deepseek_r1")),
            kimi(),
            unknown,
            Some("deepseek_r1"),
        ),
        (
            cohere_cmd(),
            Names::default(),
            "Qwen/Qwen3-8B",
            Some("qwen3"),
        ),
        (cohere_cmd(), kimi(), unknown, Some("command")),
    ];
    let read = cases.each_ref().map(|(labels, flags, model, _)| {
        let labels = labels.clone();
        reads(
            &ModelNames {
                labels,
                flags,
                by_alias: &[],
            },
            model,
            &templates(),
        )
        .map(|format| format.map(|format| format.name().to_string()))
    });
    assert_eq!(
        read,
        cases
            .each_ref()
            .map(|(.., table)| Ok(table.map(str::to_string)))
    );
}

/// What the gateway's flags select for a model the registry knows, set aside for a worker
/// that labels no parser, is spelled for the registration warning beside the registry's
/// table: only a table a reasoning name alone selects is set aside ([`flags_read_first`]);
/// nothing for flags that read first, flags that select nothing or the registry's own table,
/// or a model the registry does not know.
#[test]
fn a_reasoning_name_alone_the_registry_sets_aside_is_spelled_for_the_warning() {
    let known = "Qwen/Qwen3-8B";
    let spelled = |flags: Names, model: &str| {
        set_aside_by_the_registry(&flags, model).map(|(table, flags)| (table, flags.into_owned()))
    };
    assert_eq!(
        spelled(pair(None, Some("ling")), known),
        Some((Table::Qwen3, "the table 'ling'".to_string()))
    );
    assert_eq!(
        spelled(pair(None, Some("qwen3")), "stepfun-ai/Step-3.5-Flash"),
        Some((Table::Qwen3Tagged, "the table 'qwen3'".to_string()))
    );
    // The flags read first: nothing is set aside.
    for flags in [
        pair(Some("mistral_v13"), None),
        pair(Some(TEMPLATE_PARSER), None),
        pair(Some("pythonic"), None),
        pair(None, Some("passthrough")),
        pair(Some("qwen"), Some("ling")),
    ] {
        assert_eq!(spelled(flags.clone(), known), None, "{flags:?}");
    }
    // The registry's own table, nothing selected, a model the registry does not know.
    assert_eq!(spelled(pair(None, Some("qwen3")), known), None);
    assert_eq!(
        spelled(pair(None, Some("deepseek_r1")), known),
        Some((Table::Qwen3, "the table 'deepseek_r1'".into()))
    );
    assert_eq!(spelled(Names::default(), known), None);
    assert_eq!(
        spelled(
            pair(None, Some("ling")),
            "acme/ministral-3-14b-instruct-w4a16"
        ),
        None
    );
}

/// The flags read a model the registry knows the way the labels do: a table they name that
/// the registry also gives the model reads with the registry's format of it, the model's own
/// turn opener (Step 3.5 Flash's newline after it), not the table's own; another table reads
/// from its own. A reasoning name alone that a table answers to does not come first: the
/// family's usual engine flag (`--reasoning-parser qwen3`) leaves Step 3.5 Flash to the
/// registry's tagged-call format, not the JSON-call `qwen3` table, and still reads a model the
/// registry does not know with its table; a tool-call name beside it puts the flags first.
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

    let by_flags = decided(&pair(Some("qwen_xml"), None), step);
    assert!(Arc::ptr_eq(&by_flags, &registry));
    assert!(!Arc::ptr_eq(&by_flags, &Table::Qwen3Tagged.shared()));
    let glm = decided(&pair(Some("glm47_moe"), Some("glm45")), glm46);
    assert!(Arc::ptr_eq(&glm, &Table::Glm.shared()));

    let qwen3_reasoning = pair(None, Some("qwen3"));
    assert!(!flags_read_first(&qwen3_reasoning));
    assert!(Arc::ptr_eq(&decided(&qwen3_reasoning, step), &registry));
    assert!(Arc::ptr_eq(
        &decided(&qwen3_reasoning, "acme/unknown-model"),
        &Table::Qwen3.shared()
    ));
    let qwen_pair = pair(Some("qwen"), Some("qwen3"));
    assert!(flags_read_first(&qwen_pair));
    assert!(Arc::ptr_eq(
        &decided(&qwen_pair, step),
        &Table::Qwen3.shared()
    ));

    // A worker's table also overrides the reasoning selector of the fleet's table.
    let step3 = pair(Some("step3"), Some("step3"));
    assert!(matches!(
        reading(&ModelNames::flagged(&step3), step, &templates()),
        Ok(Reading(_, false))
    ));
    let labeled = ModelNames {
        labels: pair(Some("qwen_xml"), None),
        flags: &step3,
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

/// The label a model's outputs count under is known from its names at registration: the
/// registry's table for a model it knows, the labels' table over it, the flags' table for a
/// model the registry does not know, the template's name, and none for a model the legacy
/// parsers read.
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
        read(pair(Some("passthrough"), None), &no_flags, "Qwen/Qwen3-8B"),
        "qwen3"
    );
}

/// A table the cards mark is taken as a name's table is: the registry's own format of it for a
/// model the registry gives the same table, which keeps the model's turn opener, and the table's
/// shared format for another model.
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
    // The table the facts of a model's cards mark reads the model whatever names stand: over
    // the flags another model of the fleet set, over a label of the worker itself that names a
    // parser (a legacy one too), and over the registry's table for the served name. With no
    // mark every tier reads as before.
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

    // Over the flags of another model.
    assert_eq!(
        read(&labeled(marked(None, None), &v13), unknown),
        table("gpt_oss")
    );
    // Over a label that names a table, and over labels that name the legacy parsers.
    assert_eq!(
        read(
            &labeled(marked(Some("mistral_v13"), None), &no_flags),
            unknown
        ),
        table("gpt_oss")
    );
    assert_eq!(
        read(
            &labeled(marked(Some("pythonic"), Some("passthrough")), &v13),
            unknown
        ),
        table("gpt_oss")
    );
    // Over the registry's table for the served name.
    assert_eq!(
        read(&labeled(marked(None, None), &no_flags), known),
        table("gpt_oss")
    );
    // No mark: the labels read as before.
    assert_eq!(
        read(&labeled(v13.clone(), &no_flags), known),
        table("mistral_v13")
    );
}

/// A model marks its table itself by its cards or by its name in the registry, and by nothing
/// else: a name of the labels or the flags that decides, the name of the same table too, is no
/// mark of the model's.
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
        assert_eq!(check_names(&selectors), Ok(()));
        assert_eq!(named_table(&selectors), Some(Table::Step5));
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
    for name in symphony::formats::parser_names() {
        assert!(
            check_names(&pair(Some(&name), Some(&name))).is_ok(),
            "{name}"
        );
    }
    assert!(check_names(&pair(Some("hf"), Some("qwen"))).is_err());
    assert!(check_names(&pair(None, Some("unknown"))).is_err());
}
