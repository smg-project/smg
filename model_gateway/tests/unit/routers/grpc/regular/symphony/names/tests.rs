use super::*;
use crate::routers::grpc::{
    regular::symphony::testing::*,
    utils::{ParserResolver, ALIASES, THOUGHT_ONLY, UNANSWERED},
};

#[test]
fn the_tool_call_name_selects_the_table_that_answers_to_it() {
    assert_eq!(named_table(&Names::default()), None);
    assert_eq!(
        named_table(&pair(Some("kimi_k3"), Some("kimi_k3"))),
        Some(Table::KimiK3)
    );
    // The Kimi K2 line's older parsers: the tool-call name, and its thought parsers alone;
    // the `kimi` thought parser reads another pair of markers, which its own table reads.
    assert_eq!(
        named_table(&pair(Some("kimik2"), Some("kimi_thinking"))),
        Some(Table::KimiK2)
    );
    assert_eq!(
        named_table(&pair(None, Some("kimi_k25"))),
        Some(Table::KimiK2)
    );
    assert_eq!(named_table(&pair(None, Some("kimi"))), Some(Table::Kimi));
    assert_eq!(named_table(&pair(None, Some("Ling"))), Some(Table::Ling));
    assert_eq!(
        named_table(&pair(Some("qwen3_tagged"), None)),
        Some(Table::Qwen3Tagged)
    );
    // A legacy name reads with the table of the format it reads.
    assert_eq!(named_table(&pair(Some("qwen"), None)), Some(Table::Qwen3));
    assert_eq!(
        named_table(&pair(Some("qwen"), Some("qwen3"))),
        Some(Table::Qwen3)
    );
    assert_eq!(
        named_table(&pair(Some(" QWEN_XML "), Some("qwen3"))),
        Some(Table::Qwen3Tagged)
    );
    assert_eq!(
        named_table(&pair(Some("glm45_moe"), Some("glm45"))),
        Some(Table::Glm4)
    );
    assert_eq!(
        named_table(&pair(Some("glm47_moe"), Some("glm45"))),
        Some(Table::Glm)
    );
    // The older DSML parser for the V3.2 checkpoints reads with their table.
    assert_eq!(
        named_table(&names(Some("deepseek32"), None).labels),
        Some(Table::DeepSeekV3_2)
    );
    // The reasoning name counts only without a tool-call name.
    assert_eq!(named_table(&pair(None, Some("hy_v4"))), Some(Table::Hy4));
    assert_eq!(
        named_table(&pair(None, Some("minimax"))),
        Some(Table::MinimaxM3)
    );
    assert_eq!(named_table(&pair(None, Some("deepseek_r1"))), None);
    // A launcher's name for a family whose table has no older parser reads with the table:
    // in both flags, in the reasoning flag alone, or as the tool-call name beside another.
    assert_eq!(
        named_table(&pair(Some("muse"), Some("muse"))),
        Some(Table::MuseSpark)
    );
    assert_eq!(
        named_table(&pair(None, Some("muse"))),
        Some(Table::MuseSpark)
    );
    assert_eq!(
        named_table(&pair(Some("muse"), Some("passthrough"))),
        Some(Table::MuseSpark)
    );
    // The tool-call name decides; a legacy name with no alias selects none.
    assert_eq!(
        named_table(&pair(Some("kimi_k3"), Some("qwen3"))),
        Some(Table::KimiK3)
    );
    // The older `pythonic` parser's name answers to the Llama 4 table, as the table's exact
    // alias does; `sarashina` is the one legacy tool-call name no table answers to.
    assert_eq!(
        named_table(&pair(Some("pythonic"), None)),
        Some(Table::Llama4)
    );
    assert_eq!(
        named_table(&pair(Some("pythonic"), Some("qwen3"))),
        Some(Table::Llama4)
    );
    assert_eq!(named_table(&pair(Some("sarashina"), None)), None);
    assert_eq!(named_table(&pair(Some("sarashina"), Some("qwen3"))), None);
    assert_eq!(
        named_table(&pair(Some("llama4_pythonic"), None)),
        Some(Table::Llama4)
    );
    // The older `llama` parser's format is the json table's.
    assert_eq!(named_table(&pair(Some("llama"), None)), Some(Table::Json));
    // The older `mistral` parser's list has a table of that name; the v13 spelling keeps its
    // own.
    assert_eq!(
        named_table(&pair(Some("mistral"), None)),
        Some(Table::Mistral)
    );
    assert_eq!(
        named_table(&pair(Some("mistral_v13"), None)),
        Some(Table::MistralV13)
    );
    // The older DeepSeek pairings read with the tables, the thought included: the R1 line
    // behind `deepseek` + `deepseek_r1` writes V3's calls after a thought, and the V3 table
    // reads it, whether the prompt opens the thought (R1, R1-Zero and the distills: the
    // original R1's tail, below) or the model writes `<think>` itself (R1-0528,
    // R1-0528-Qwen3-8B and the bf16 mirror).
    assert_eq!(
        named_table(&pair(Some("deepseek"), Some("deepseek_r1"))),
        Some(Table::DeepSeekV3)
    );
    assert!(Table::DeepSeekV3
        .format()
        .reasoning_open("<｜Assistant｜><think>\n"));
    assert_eq!(
        named_table(&pair(Some("deepseek31"), Some("deepseek_v31"))),
        Some(Table::DeepSeekV3_1)
    );
    // `passthrough` answers to no table, alone or beside another name: as the tool-call name
    // it stands before the reasoning name here, which the decision reads without it.
    assert_eq!(
        named_table(&pair(Some("passthrough"), Some(" Passthrough "))),
        None
    );
    assert_eq!(named_table(&pair(Some("passthrough"), None)), None);
    assert_eq!(named_table(&pair(None, Some("passthrough"))), None);
    assert_eq!(named_table(&pair(Some("passthrough"), Some("qwen3"))), None);
}

#[test]
fn every_name_a_table_answers_to_besides_its_own_is_a_legacy_parsers_or_a_launchers() {
    let tools = tool_parser::ParserFactory::new();
    let reasoning = reasoning_parser::ParserFactory::new();
    let symphony = ParserChoice::Symphony;
    let mut launchers = Vec::new();
    for (alias, table) in ALIASES {
        if tools.has_parser(alias) || reasoning.registry().has_parser(alias) {
            // A legacy parser's name is checked as the legacy name it is
            // (`names_are_checked_against_both_registries_by_the_parser_in_force`).
            continue;
        }
        // A name no legacy registry has (a launcher's for a family whose table has no older
        // parser, an engine's exact name for a table) passes under Symphony in both flags, in
        // either alone, and beside the table's own name.
        launchers.push(alias);
        let doubled = names(Some(alias), Some(alias));
        assert_eq!(named_table(&doubled.labels), Some(table), "{alias}");
        assert_eq!(check(symphony, &doubled), Ok(()), "{alias}");
        assert_eq!(
            check(symphony, &names(Some(alias), None)),
            Ok(()),
            "{alias}"
        );
        assert_eq!(
            check(symphony, &names(None, Some(alias))),
            Ok(()),
            "{alias}"
        );
        let own = table.name();
        assert_eq!(
            check(symphony, &names(Some(alias), Some(own))),
            Ok(()),
            "{alias}"
        );
        assert_eq!(
            check(symphony, &names(Some(own), Some(alias))),
            Ok(()),
            "{alias}"
        );
    }
    assert_eq!(launchers, ["llama4_pythonic", "muse"]);
}

/// Every name of the two legacy registries answers to the table the flip maps it to (its
/// own, or the one whose format it reads), so that a deployment's existing flags keep a
/// working parser under Symphony, or is a reasoning name a table reads the thought for
/// (`THOUGHT_ONLY`), or is in `UNANSWERED` with its reason; one of the three, never two,
/// never neither, so a new legacy parser's name cannot appear unmapped, and a table that
/// takes a listed name removes its row. In its own kind every legacy name passes the startup
/// check under Symphony; a tool-call name decides beside any reasoning name, and a reasoning
/// name alone selects its table or none.
#[test]
fn every_legacy_parser_name_answers_to_its_table_or_is_listed_as_unanswered() {
    let tools = tool_parser::ParserFactory::new();
    let reasoning = reasoning_parser::ParserFactory::new();
    let symphony = ParserChoice::Symphony;
    let mapped = [
        ("json", "json"),
        ("llama", "json"),
        ("gemma4", "gemma4"),
        ("qwen", "qwen3"),
        ("qwen3", "qwen3"),
        ("qwen_xml", "qwen3_tagged"),
        ("qwen_coder", "qwen3_tagged"),
        ("nemotron", "qwen3_tagged"),
        ("deepseek_v4", "deepseek_v4"),
        ("deepseek_v41", "deepseek_v4.1"),
        ("deepseek32", "deepseek_v3.2"),
        ("glm45_moe", "glm4"),
        ("glm47_moe", "glm"),
        ("hy_v4", "hy4"),
        ("kimi_k3", "kimi_k3"),
        ("kimik2", "kimi_k2"),
        ("kimi_thinking", "kimi_k2"),
        ("kimi_k25", "kimi_k2"),
        ("kimi", "kimi"),
        ("inkling", "inkling"),
        ("cohere", "command"),
        ("cohere_cmd", "command"),
        ("minimax", "minimax_m3"),
        ("minimax_m2", "minimax_m2"),
        ("minimax_m3", "minimax_m3"),
        ("deepseek", "deepseek_v3"),
        ("deepseek31", "deepseek_v3.1"),
        ("deepseek_v31", "deepseek_v3.1"),
        ("mistral", "mistral"),
        ("pythonic", "llama4"),
        ("step3", "steptml"),
    ];
    let mut legacy: Vec<(String, &str)> = tools
        .list_parsers()
        .into_iter()
        .map(|name| (name, "tool-call"))
        .chain(
            reasoning
                .list_parsers()
                .into_iter()
                .map(|name| (name, "reasoning")),
        )
        .collect();
    legacy.sort();
    for (name, kind) in &legacy {
        let as_given = match *kind {
            "tool-call" => names(Some(name), Some("qwen3")),
            _ => names(None, Some(name)),
        };
        assert_eq!(check(symphony, &as_given), Ok(()), "{kind} parser {name}");
        let expected = mapped
            .iter()
            .find(|(own, _)| own == name)
            .map(|(_, table)| *table);
        let listed = UNANSWERED.iter().find(|(own, _)| own == name);
        if let Some(table) = thought_only(name) {
            // A reasoning name a table reads the thought for: no table answers to it, it
            // is not listed as unanswered, and alone it selects nothing.
            let reads = table.name();
            assert_eq!(*kind, "reasoning", "{name} reads the thought with {reads}");
            assert_eq!(answering_to(name), None, "{kind} parser {name}");
            assert!(
                listed.is_none(),
                "{kind} parser {name} is listed as unanswered"
            );
            assert_eq!(expected, None, "{kind} parser {name}");
            assert_eq!(named_table(&as_given.labels), None, "{kind} parser {name}");
            continue;
        }
        match (answering_to(name), listed) {
            (Some(table), None) => {
                assert_eq!(
                    Some(table.name()),
                    expected,
                    "{kind} parser {name} answers to {}",
                    table.name()
                );
                assert_eq!(
                    named_table(&as_given.labels),
                    Some(table),
                    "{kind} parser {name}"
                );
            }
            (None, Some((_, reason))) => {
                assert_eq!(expected, None, "{kind} parser {name} is listed: {reason}");
                assert_eq!(named_table(&as_given.labels), None, "{kind} parser {name}");
            }
            (Some(table), Some(_)) => panic!(
                "{kind} parser {name} answers to {} and is listed as unanswered: remove \
                     its row from UNANSWERED",
                table.name()
            ),
            (None, None) => panic!(
                "{kind} parser {name} answers to no table and is not listed: add it to \
                     ALIASES or to UNANSWERED with the reason"
            ),
        }
    }
    // Neither list outlives the registries.
    let is_legacy = |name: &str| legacy.iter().any(|(own, _)| own == name);
    for (name, _) in mapped {
        assert!(is_legacy(name), "{name} is no legacy parser's name");
    }
    for (name, _) in UNANSWERED {
        assert!(
            is_legacy(name),
            "{name} is no legacy parser's name: remove its row"
        );
    }
    for (name, _) in THOUGHT_ONLY {
        assert!(
            is_legacy(name),
            "{name} is no legacy parser's name: remove its row"
        );
    }
}

#[test]
fn names_are_checked_against_both_registries_by_the_parser_in_force() {
    let legacy = ParserChoice::Legacy;
    let symphony = ParserChoice::Symphony;
    assert_eq!(check(legacy, &ModelNames::default()), Ok(()));
    assert_eq!(check(legacy, &names(Some("qwen"), Some("qwen3"))), Ok(()));
    let why = check(legacy, &names(Some("nonsense"), None));
    assert_eq!(
        why.expect_err("unknown"),
        "unknown tool-call parser 'nonsense'"
    );
    let why = check(legacy, &names(None, Some("ling")));
    assert_eq!(
        why.expect_err("a table under legacy"),
        "unknown reasoning parser 'ling': the Symphony table 'ling', which --parser symphony \
             reads with"
    );
    // Under Symphony a table's name passes alone or doubled, and binds the other name.
    assert_eq!(check(symphony, &names(Some("ling"), None)), Ok(()));
    assert_eq!(check(symphony, &names(Some("ling"), Some("LING"))), Ok(()));
    // Legacy names pass as the legacy names they are, one a table's own name as well.
    assert_eq!(
        check(symphony, &names(Some("qwen"), Some("kimi_k3"))),
        Ok(())
    );
    let why = check(symphony, &names(Some("ling"), Some("qwen3")));
    assert_eq!(
        why.expect_err("bound to the table"),
        "tool-call parser 'ling' selects the Symphony table 'ling' and is no legacy \
             tool-call parser's name, so the other parser must name the same table or nothing, \
             not 'qwen3'"
    );
    let why = check(symphony, &names(None, Some("nonsense")));
    assert_eq!(
        why.expect_err("unknown"),
        "unknown reasoning parser 'nonsense': neither a legacy reasoning parser nor a \
             Symphony table"
    );
    // A legacy parser's name of the other kind that no table answers to is unknown too,
    // and the refusal names the kind whose registry lacks it.
    let why = check(symphony, &names(None, Some("sarashina")));
    assert_eq!(
        why.expect_err("unknown"),
        "unknown reasoning parser 'sarashina': neither a legacy reasoning parser nor a \
             Symphony table"
    );
    // A legacy name of the other kind that a table answers to selects that table: a tool
    // parser's given as the reasoning parser passes, one name passes in both flags where
    // only one kind has a legacy parser of it, and the name binds the other as the
    // table's own name does; under `legacy` it is unknown, as the table's own name is.
    assert_eq!(check(symphony, &names(None, Some("qwen_xml"))), Ok(()));
    assert_eq!(check(symphony, &names(None, Some("pythonic"))), Ok(()));
    assert_eq!(
        check(symphony, &names(Some("minimax"), Some("minimax"))),
        Ok(())
    );
    // Beside a table's own name, a legacy parser's name the table answers to passes.
    assert_eq!(
        check(symphony, &names(Some("qwen_xml"), Some("qwen3_tagged"))),
        Ok(())
    );
    let why = check(symphony, &names(Some("sarashina"), Some("qwen_xml")));
    assert_eq!(
        why.expect_err("bound to the table"),
        "reasoning parser 'qwen_xml' selects the Symphony table 'qwen3_tagged' and is no \
             legacy reasoning parser's name, so the other parser must name the same table or \
             nothing, not 'sarashina'"
    );
    let why = check(legacy, &names(None, Some("qwen_xml")));
    assert_eq!(
        why.expect_err("a table under legacy"),
        "unknown reasoning parser 'qwen_xml': the Symphony table 'qwen3_tagged', which \
             --parser symphony reads with"
    );
    // The legacy registries spell their names one way: a legacy parser's name in another
    // case or with spaces around it is no legacy parser's, and in its own kind selects no
    // table either (a table's own name, which reads in any case, excepted).
    let why = check(symphony, &names(Some("QWEN_XML"), None));
    assert_eq!(
        why.expect_err("not as spelled"),
        "unknown tool-call parser 'QWEN_XML': neither a legacy tool-call parser nor a \
             Symphony table"
    );
    let why = check(symphony, &names(None, Some(" hy_v4 ")));
    assert_eq!(
        why.expect_err("not as spelled"),
        "unknown reasoning parser ' hy_v4 ': neither a legacy reasoning parser nor a \
             Symphony table"
    );
    // A launcher's name for a family whose table has no older parser (`muse`) passes in
    // either flag and binds the other name as the table's own name does; under `legacy` it
    // is unknown, as the table's own name is.
    assert_eq!(check(symphony, &names(Some("muse"), Some("muse"))), Ok(()));
    assert_eq!(
        check(symphony, &names(Some("MUSE"), Some("muse_spark"))),
        Ok(())
    );
    assert_eq!(
        check(symphony, &names(Some("muse_spark"), Some("muse"))),
        Ok(())
    );
    let why = check(symphony, &names(Some("muse"), Some("qwen3")));
    assert_eq!(
        why.expect_err("bound to the table"),
        "tool-call parser 'muse' selects the Symphony table 'muse_spark' and is no legacy \
             tool-call parser's name, so the other parser must name the same table or nothing, \
             not 'qwen3'"
    );
    let why = check(symphony, &names(Some("muse"), Some("passthrough")));
    assert_eq!(
        why.expect_err("bound to the table"),
        "tool-call parser 'muse' selects the Symphony table 'muse_spark' and is no legacy \
             tool-call parser's name, so the other parser must name the same table or nothing, \
             not 'passthrough'"
    );
    let why = check(legacy, &names(None, Some("muse")));
    assert_eq!(
        why.expect_err("a table under legacy"),
        "unknown reasoning parser 'muse': the Symphony table 'muse_spark', which --parser \
             symphony reads with"
    );
    // A registry that is absent checks nothing, as before.
    assert_eq!(
        check_names(symphony, &pair(Some("nonsense"), Some("muse")), None, None),
        Ok(())
    );
    assert_eq!(
        check_names(legacy, &pair(Some("muse"), Some("nonsense")), None, None),
        Ok(())
    );
    // Beside the tool registry alone a name of the absent kind selects its table, as beside
    // both: the reasoning parser's `cohere_cmd` given as the tool-call parser.
    let tools = tool_parser::ParserFactory::new();
    let alone = checked_names(
        symphony,
        &pair(Some("cohere_cmd"), None),
        Some(&tools),
        None,
    );
    assert_eq!(alone, Ok(()));
}

#[test]
fn the_header_names_the_parser_over_the_flag_and_an_unknown_name_is_refused() {
    // The configured default is Symphony; a gateway started with `--parser legacy`
    // keeps the older parsers; either way the header decides for one request.
    assert_eq!(
        choice(ParserChoice::default(), None),
        Ok(ParserChoice::Symphony)
    );
    assert_eq!(choice(ParserChoice::Legacy, None), Ok(ParserChoice::Legacy));
    assert_eq!(
        choice(ParserChoice::Symphony, Some(&HeaderMap::new())),
        Ok(ParserChoice::Symphony)
    );
    let mut headers = HeaderMap::new();
    headers.insert(HEADER, "symphony".parse().expect("a header value"));
    assert_eq!(
        choice(ParserChoice::Legacy, Some(&headers)),
        Ok(ParserChoice::Symphony)
    );
    headers.insert(HEADER, " Legacy ".parse().expect("a header value"));
    assert_eq!(
        choice(ParserChoice::Symphony, Some(&headers)),
        Ok(ParserChoice::Legacy)
    );
    headers.insert(HEADER, "fast".parse().expect("a header value"));
    let why = choice(ParserChoice::Legacy, Some(&headers)).expect_err("refused");
    assert_eq!(
        why,
        SymphonyError::Header("x-smg-parser must be legacy or symphony, not \"fast\"".to_string())
    );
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
    // A pair, the thought of another table laid on a table: the laid markers are terminals of
    // the pair, so one the decoder drops needs the special tokens kept where the receiver
    // alone needs nothing, and laid markers the decoder keeps either way change nothing.
    assert!(markers_hidden_by_the_decoder(
        &table_with_markers("<think>", "</think>")
            .with_thought_of(&table_with_markers("<bos>", "<eos>")),
        &tokenizer
    ));
    assert!(!markers_hidden_by_the_decoder(
        &table_with_markers("<unknown>", "</unknown>")
            .with_thought_of(&table_with_markers("<think>", "</think>")),
        &tokenizer
    ));
    // Through the names: Qwen3's table over this vocabulary needs nothing, whole or without
    // the calls a `passthrough` tool-call name leaves unread, and neither does the pair a
    // tool-call name with a table of its own (`sarashina`) makes with the thought of the
    // served name's part; `--parser legacy` answers nothing: the legacy parsers decide for
    // themselves then.
    let shared: Arc<dyn Tokenizer> = Arc::new(marker_tokenizer());
    for tool in ["qwen3", "passthrough"] {
        assert_eq!(
            keeps_special_tokens(
                ParserChoice::Symphony,
                &names(Some(tool), None),
                "Qwen/Qwen3-8B",
                &templates(),
                &shared,
            ),
            Some(false),
            "{tool}"
        );
    }
    assert_eq!(
        keeps_special_tokens(
            ParserChoice::Symphony,
            &names(Some("sarashina"), None),
            "Qwen/Qwen3-8B",
            &templates(),
            &shared,
        ),
        Some(false)
    );
    assert_eq!(
        keeps_special_tokens(
            ParserChoice::Legacy,
            &names(Some("qwen3"), None),
            "Qwen/Qwen3-8B",
            &templates(),
            &shared,
        ),
        None
    );
}

#[test]
fn a_table_whose_markers_the_decoder_hides_answers_true_and_the_legacy_names_answer_nothing() {
    // The Kimi K3 table's markers are special tokens of this vocabulary (`<bos>` stands for
    // them here): the table that reads the response says so itself, whatever a legacy parser
    // of the same name would require; under the legacy parsers there is no table to ask.
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(marker_tokenizer());
    let hidden = table_with_markers("<bos>", "<eos>");
    assert!(markers_hidden_by_the_decoder(&hidden, tokenizer.as_ref()));
    assert_eq!(
        keeps_special_tokens(
            ParserChoice::Legacy,
            &names(Some("kimi_k3"), Some("kimi_k3")),
            "m",
            &templates(),
            &tokenizer,
        ),
        None
    );
    assert_eq!(
        reasoning_open(
            ParserChoice::Legacy,
            &names(Some("kimi_k3"), Some("kimi_k3")),
            "m",
            &templates(),
            "<|open|>message role=\"assistant\"<|sep|><|open|>think<|sep|>",
        ),
        None
    );
    // Where the table reads, its replay of the prompt answers: Kimi K3's prompt opens the
    // thought, a prompt that writes no such opener does not; the request's thinking switch
    // is heard beside the replay.
    let read = |table: &str, prompt: &str| {
        reasoning_open(
            ParserChoice::Symphony,
            &names(Some(table), Some(table)),
            "m",
            &templates(),
            prompt,
        )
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

/// The Gemma 4 rule of the prompt goes with the thought a pair reads, not with the name of the
/// table that reads the calls: Gemma 4's thought under another table's calls is decided by the
/// replay alone, and another thought beside Gemma 4's calls hears the thinking switch.
#[test]
fn the_gemma4_prompt_rule_follows_the_thought_of_a_pair() {
    let table = |names: &ModelNames<'_>, model: &str| {
        let read = reads(ParserChoice::Symphony, names, model, &templates());
        format!(
            "{:?}",
            read.map(|format| format.map(|format| format.name().to_string()))
        )
    };
    let thought = |names: &ModelNames<'_>, model: &str, prompt: &str| {
        reasoning_open(ParserChoice::Symphony, names, model, &templates(), prompt)
            .expect("a table reads")
    };
    for calls in ["pythonic", "step3", "sarashina"] {
        let pair = names(Some(calls), Some("gemma4"));
        assert!(
            !table(&pair, "m").contains("gemma4"),
            "{calls} reads the calls"
        );
        let turn = thought(&pair, "m", "<|turn>model\n");
        assert!(turn.alone && !turn.open, "{calls}: {turn:?}");
        assert!(!turn.or_switch(|| true), "{calls}");
        let channel = thought(&pair, "m", "<|turn>model\n<|channel>thought\n");
        assert!(channel.alone && channel.open, "{calls}: {channel:?}");
    }
    // The reverse pair: a part of the served name gives Gemma 4's calls and the reasoning name
    // another thought, whose rule hears the switch; Gemma 4's own thought is content there.
    let pair = names(None, Some("deepseek_r1"));
    assert!(table(&pair, "acme/gemma-4-x").contains("gemma4"));
    let channel = thought(&pair, "acme/gemma-4-x", "<|turn>model\n<|channel>thought\n");
    assert!(!channel.open && !channel.alone, "{channel:?}");
    assert!(channel.or_switch(|| true));
}

/// A pair is replayed from the last turn of its prompt, whichever table's model the prompt is of:
/// the opener of the calls' table and the opener of the thought's both start a turn, so a marker
/// of the thought that an earlier message quotes unmatched opens no thought, and a prompt that
/// holds neither opener is not replayed. The legacy parsers read no prompt for such a pair: the
/// request's thinking switch decided there alone, as it does here beside a replay that finds no
/// open thought.
#[test]
fn a_pair_is_replayed_from_the_last_turn_of_either_tables_prompt() {
    const QUOTED: &str = "<｜User｜>what is <think>?<｜Assistant｜>";
    const LLAMA: &str = "<|header_start|>user<|header_end|>\n\nwhat is <think>?<|eot|>\
        <|header_start|>assistant<|header_end|>\n\n";
    let thought = |names: &ModelNames<'_>, model: &str, prompt: &str| {
        reasoning_open(ParserChoice::Symphony, names, model, &templates(), prompt)
            .expect("a table reads")
    };
    // The prompt of the thought's model: a tool-call name over a served name whose part gives
    // the thought, and the same thought by its reasoning name.
    let rows = [
        (names(Some("pythonic"), None), "acme/deepseek-r1-x"),
        (names(Some("pythonic"), None), "acme/deepseek-v3.1-x"),
        (names(Some("pythonic"), Some("deepseek_r1")), "m"),
    ];
    for (pair, model) in &rows {
        let quoted = thought(pair, model, QUOTED);
        assert!(!quoted.open, "{model}: {quoted:?}");
        assert!(!quoted.or_switch(|| false), "{model}");
        let opened = thought(pair, model, &format!("{QUOTED}<think>\n"));
        assert!(opened.open, "{model}: {opened:?}");
        // Neither opener: nothing is replayed.
        let bare = thought(pair, model, "what is <think>?");
        assert!(!bare.open, "{model}: {bare:?}");
    }
    // The prompt of the model the calls are named for.
    let pair = names(Some("pythonic"), Some("deepseek_r1"));
    let quoted = thought(&pair, "meta-llama/Llama-4-x", LLAMA);
    assert!(!quoted.open, "{quoted:?}");
    let opened = thought(&pair, "meta-llama/Llama-4-x", &format!("{LLAMA}<think>\n"));
    assert!(opened.open, "{opened:?}");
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
        keeps_special_tokens(
            ParserChoice::Symphony,
            names,
            "Qwen/Qwen3-8B",
            &templates,
            tokenizer,
        )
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
        keeps_special_tokens(
            ParserChoice::Symphony,
            &qwen3,
            "Qwen/Qwen3-4B",
            &templates,
            &other,
        ),
        Some(false)
    );
    assert_eq!(replaced.encodes(), 2 * asked + mistral);
}

#[test]
fn hf_is_a_name_under_symphony_alone_and_binds_the_other_name() {
    let symphony = ParserChoice::Symphony;
    assert_eq!(check(symphony, &names(Some("hf"), None)), Ok(()));
    assert_eq!(check(symphony, &names(None, Some("hf"))), Ok(()));
    assert_eq!(check(symphony, &names(Some("HF"), Some(" hf "))), Ok(()));
    let why = check(symphony, &names(Some("hf"), Some("qwen3")));
    assert_eq!(
        why.expect_err("bound"),
        "tool-call parser 'hf' reads with the model's response template, so the other \
             parser must name 'hf' or nothing, not 'qwen3'"
    );
    let why = check(symphony, &names(Some("qwen"), Some("hf")));
    assert_eq!(
        why.expect_err("bound"),
        "reasoning parser 'hf' reads with the model's response template, so the other \
             parser must name 'hf' or nothing, not 'qwen'"
    );
    let why = check(ParserChoice::Legacy, &names(Some("hf"), None));
    assert_eq!(
        why.expect_err("legacy"),
        "unknown tool-call parser 'hf': the model's response template, which --parser \
             symphony reads with"
    );
}

/// The precedence among the parser names set for a model, which [`super::reads`] states
/// once: the labels of the model's workers read over the gateway's flags; the flags read over
/// the registry's table, for a model it knows as for one it does not, a reasoning name alone
/// that a table answers to excepted; the registry reads where neither selects anything; and
/// nothing names a table for the rest. Each rule in turn.
#[test]
fn the_labels_read_over_the_flags_which_read_over_the_registry() {
    let known = "Qwen/Qwen3-8B";
    let unknown = "acme/ministral-3-14b-instruct-w4a16";
    assert_eq!(table_for(known), Some(Table::Qwen3));
    assert_eq!(table_for(unknown), None);
    let read = |names: &ModelNames<'_>, model: &str| {
        reads(ParserChoice::Symphony, names, model, &templates())
            .map(|format| format.map(|format| format.name().to_string()))
    };
    let table = |name: &str| Ok(Some(name.to_string()));
    let v13 = pair(Some("mistral_v13"), None);
    let no_flags = Names::default();
    fn labeled<'a>(labels: Names, flags: &'a Names) -> ModelNames<'a> {
        ModelNames {
            labels,
            flags,
            by_alias: &[],
        }
    }

    // The labels over the registry: a table they name reads a model the registry reads with
    // another; a tool-call name with a table of its own (`sarashina`) reads the one model by
    // that table, over the flags' name; `passthrough` alone selects nothing, so the flags'
    // table reads, by its own name, without the thought; a reasoning name alone that a table
    // answers to selects it over a tool-call name the flags set.
    assert_eq!(
        read(&labeled(v13.clone(), &no_flags), known),
        table("mistral_v13")
    );
    assert_eq!(
        read(&labeled(pair(Some("sarashina"), None), &v13), known),
        table("sarashina")
    );
    assert_eq!(
        read(&labeled(pair(None, Some("passthrough")), &v13), known),
        table("mistral_v13")
    );
    assert_eq!(
        read(&labeled(pair(None, Some("qwen3")), &v13), unknown),
        table("qwen3")
    );

    // The flags over the registry, for a model it knows: a table they name reads it; `hf`
    // asks its response template, refused when it has none; a tool-call name with a table of
    // its own (`sarashina`) reads by that table; `passthrough` names no reader, so the
    // registry's table reads, by its own name.
    assert_eq!(
        read(&ModelNames::flagged(&v13), known),
        table("mistral_v13")
    );
    assert!(read(
        &ModelNames::flagged(&pair(Some(TEMPLATE_PARSER), Some(TEMPLATE_PARSER))),
        known
    )
    .is_err());
    assert_eq!(
        read(&ModelNames::flagged(&pair(Some("sarashina"), None)), known),
        table("sarashina")
    );
    for flags in [
        pair(Some("passthrough"), None),
        pair(None, Some("passthrough")),
    ] {
        assert_eq!(
            read(&ModelNames::flagged(&flags), known),
            table("qwen3"),
            "{flags:?}"
        );
    }
    // A reasoning name alone that a table answers to is the exception: the registry's table
    // reads a model it knows, and the name's table one it does not.
    let ling = pair(None, Some("ling"));
    assert_eq!(read(&ModelNames::flagged(&ling), known), table("qwen3"));
    assert_eq!(read(&ModelNames::flagged(&ling), unknown), table("ling"));

    // The flags for a model the registry does not know: a table's name reads it; `hf` asks
    // its response template, refused when it has none; a tool-call name with a table of its
    // own reads by that table; a reasoning name alone that a table answers to selects it.
    assert_eq!(
        read(&ModelNames::flagged(&v13), unknown),
        table("mistral_v13")
    );
    assert!(read(
        &ModelNames::flagged(&pair(Some(TEMPLATE_PARSER), None)),
        unknown
    )
    .is_err());
    assert_eq!(
        read(
            &ModelNames::flagged(&pair(Some("sarashina"), None)),
            unknown
        ),
        table("sarashina")
    );
    assert_eq!(
        read(&ModelNames::flagged(&pair(None, Some("qwen3"))), unknown),
        table("qwen3")
    );

    // A family's name reads with the table of the family's current line: `minimax` on the
    // labels of a model the registry reads with that table, and as the flag for a model the
    // registry does not know. The M2 line names its own table, and its legacy pair keeps
    // it: the tool-call name decides.
    let family = pair(None, Some("minimax"));
    assert_eq!(
        read(&labeled(family.clone(), &no_flags), "MiniMaxAI/MiniMax-M3"),
        table("minimax_m3")
    );
    assert_eq!(
        read(&ModelNames::flagged(&family), unknown),
        table("minimax_m3")
    );
    assert_eq!(
        read(
            &labeled(pair(Some("minimax_m2"), Some("minimax")), &no_flags),
            "MiniMaxAI/MiniMax-M2.7"
        ),
        table("minimax_m2")
    );
    // Alone, the name gives way: the registry reads a model of the M2 line it lists, behind
    // the label as behind the flag.
    assert_eq!(
        read(
            &labeled(family.clone(), &no_flags),
            "MiniMaxAI/MiniMax-M2.7"
        ),
        table("minimax_m2")
    );
    assert_eq!(
        read(&ModelNames::flagged(&family), "MiniMaxAI/MiniMax-M2.7"),
        table("minimax_m2")
    );
    // As the tool-call name it decides, as every tool-call name does: both flags naming
    // the family read with the table of its current line, a model of the M2 line the
    // registry lists among them, and the M2 line's own name in both reads with its table.
    let both = pair(Some("minimax"), Some("minimax"));
    assert_eq!(
        read(&ModelNames::flagged(&both), "MiniMaxAI/MiniMax-M2.7"),
        table("minimax_m3")
    );
    let own = pair(Some("minimax_m2"), Some("minimax_m2"));
    assert_eq!(
        read(&ModelNames::flagged(&own), "MiniMaxAI/MiniMax-M2.7"),
        table("minimax_m2")
    );

    // Labels that select nothing (a reasoning name alone that no table answers to) leave the
    // decision to the flags, then to the registry.
    let reasoning_only = pair(None, Some("deepseek_r1"));
    assert_eq!(
        read(&labeled(reasoning_only.clone(), &v13), known),
        table("mistral_v13")
    );
    assert_eq!(
        read(&labeled(reasoning_only.clone(), &no_flags), known),
        table("qwen3")
    );
    assert_eq!(
        read(&labeled(reasoning_only, &v13), unknown),
        table("mistral_v13")
    );

    // Nothing named: the registry's table for a model it knows, the plain table for one it
    // does not.
    assert_eq!(read(&ModelNames::default(), known), table("qwen3"));
    assert_eq!(read(&ModelNames::default(), unknown), table("plain"));
}

/// A served name the registry does not know is read by the registry's table for a configured
/// alias it is served under, where no name is set for it at all: the first alias the registry
/// knows, in their sorted order; aliases the registry does not know leave the legacy parsers.
/// A name in either source reads as it does without an alias, and a served name the registry
/// knows keeps its own table whatever its aliases name. The registration check counts the
/// model under the same table.
#[test]
fn an_alias_the_registry_knows_reads_a_served_name_it_does_not() {
    use crate::routers::grpc::regular::symphony::reader::asked;
    let served = "house-chat-01";
    let known = "house-org/Qwen3-8B";
    assert_eq!(table_for(served), None);
    assert_eq!(table_for(known), Some(Table::Qwen3));
    let by_alias = read_by_alias(
        [
            ("a-house-name", served),
            ("by-alias/Qwen3-8B", served),
            ("by-alias/Llama-4-Scout-17B-16E-Instruct", served),
            ("another-house-name", "house-chat-02"),
            ("also-by-alias/Llama-4-Scout-17B-16E-Instruct", known),
        ],
        Some(&tool_parser::ParserFactory::new()),
        Some(&reasoning_parser::ParserFactory::new()),
    );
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
        reads(ParserChoice::Symphony, names, model, &templates())
            .map(|format| format.map(|format| format.name().to_string()))
    };
    let table = |name: &str| Ok(Some(name.to_string()));

    assert_eq!(read(&unnamed, served), table("llama4"));
    let label = table_label_read(&unnamed, "meta-llama/Llama-4-Scout-17B-16E-Instruct");
    assert_eq!(table_label_read(&unnamed, served), label);
    assert_eq!(read(&unnamed, "house-chat-02"), table("plain"));
    assert_eq!(read(&unnamed, known), table("qwen3"));
    let v13 = pair(Some("mistral_v13"), None);
    assert_eq!(read(&labeled(v13.clone()), served), table("mistral_v13"));
    assert_eq!(read(&flagged(&v13), served), table("mistral_v13"));
    assert_eq!(
        read(&labeled(pair(Some("sarashina"), None)), served),
        table("sarashina")
    );
    // A reasoning name alone whose thought a table reads: that table reads the served name,
    // without its calls.
    let reasoning_alone = pair(None, Some("step3"));
    assert_eq!(read(&flagged(&reasoning_alone), served), table("steptml"));
    // `passthrough` names no reader, so the alias's table still reads the served name, in
    // the labels as in the flags: without its calls under the tool-call name (the variant
    // kept for it), whole under the reasoning name.
    let whole = reads(ParserChoice::Symphony, &unnamed, served, &templates())
        .expect("read")
        .expect("the alias's table");
    let unread = |names: &ModelNames<'_>| {
        reads(ParserChoice::Symphony, names, served, &templates())
            .expect("read")
            .expect("the alias's table")
    };
    let tool = pair(Some("passthrough"), None);
    assert!(Arc::ptr_eq(
        &unread(&labeled(tool.clone())),
        &asked(Arc::clone(&whole), true, false)
    ));
    assert!(Arc::ptr_eq(
        &unread(&flagged(&tool)),
        &asked(Arc::clone(&whole), true, false)
    ));
    assert!(Arc::ptr_eq(
        &unread(&labeled(pair(None, Some("passthrough")))),
        &whole
    ));
}

/// A served name a legacy registry detects a parser for is not read by an alias of it,
/// whatever table the alias names: the table a part of the name marks reads it, its calls or
/// its thought as the parser its name selected read them, which the alias's table need not.
#[test]
fn a_served_name_the_legacy_parsers_detect_is_not_read_by_its_alias() {
    let tools = tool_parser::ParserFactory::new();
    let reasoning = reasoning_parser::ParserFactory::new();
    let by_tools = "llama-house";
    let by_reasoning = "house-nano-v3";
    assert!(tools.registry().has_parser_for_model(by_tools));
    assert!(!tools.registry().has_parser_for_model(by_reasoning));
    assert!(reasoning.registry().has_parser_for_model(by_reasoning));
    let aliases = [
        ("legacy-detects/Qwen3-8B", by_tools),
        ("legacy-detects-too/Qwen3-8B", by_reasoning),
    ];
    for (alias, served) in aliases {
        assert_eq!(table_for(alias), Some(Table::Qwen3));
        assert_eq!(table_for(served), None);
    }
    let by_alias = read_by_alias(aliases, Some(&tools), Some(&reasoning));
    // The name a tool-call rule detects is read by the table a part of it marks, whole; the
    // name a thought rule alone detects by the table a part of it marks for the thought
    // alone, without its calls: neither by its alias.
    assert_eq!(
        table_for_name_part(by_tools),
        Some(NamePart::Whole(Table::Json))
    );
    assert_eq!(
        table_for_name_part(by_reasoning),
        Some(NamePart::Thought(Table::Qwen3Tagged))
    );
    let unnamed = ModelNames {
        by_alias: &by_alias,
        ..ModelNames::default()
    };
    assert!(
        reads(ParserChoice::Symphony, &unnamed, by_reasoning, &templates()).is_ok_and(|read| {
            read.is_some_and(|format| {
                Arc::ptr_eq(&format, &asked(Table::Qwen3Tagged.shared(), true, false))
            })
        })
    );
    for ((_, served), read) in aliases.into_iter().zip([Some("json"), Some("qwen3")]) {
        let names = ModelNames {
            by_alias: &by_alias,
            ..ModelNames::default()
        };
        assert_eq!(
            reads(ParserChoice::Symphony, &names, served, &templates())
                .map(|format| format.map(|format| format.name().to_string())),
            Ok(read.map(str::to_string))
        );
        assert!(tables_by_alias(&names, served).is_empty());
    }
}

/// The record of the aliases is its context's own: a served name one context reads by an
/// alias is read by the plain table in a context that configures no alias, and two contexts
/// that name different tables for one served name read it each by its own, whichever was
/// built last.
#[test]
fn a_context_reads_by_its_own_aliases_and_by_no_other_contexts() {
    let served = "house-chat-11";
    assert_eq!(table_for(served), None);
    let context = |aliases: &[(&str, &str)]| {
        ParserResolver::disabled()
            .reading_by_alias(read_by_alias(aliases.iter().copied(), None, None).into())
    };
    let one = context(&[("by-alias/Llama-4-Scout-17B-16E-Instruct", served)]);
    let other = context(&[("by-alias/Qwen3-8B", served)]);
    let none = context(&[]);
    let read = |context: &ParserResolver| {
        let names = context.names_of(Names::default());
        let table = reads(ParserChoice::Symphony, &names, served, &templates())
            .map(|format| format.map(|format| format.name().to_string()));
        (table, tables_by_alias(&names, served).len())
    };
    assert_eq!(read(&one), (Ok(Some("llama4".to_string())), 1));
    assert_eq!(read(&other), (Ok(Some("qwen3".to_string())), 1));
    assert_eq!(read(&none), (Ok(Some("plain".to_string())), 0));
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
        (pair(None, Some("step3")), kimi(), unknown, Some("steptml")),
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
            ParserChoice::Symphony,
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

/// A table reads where the legacy parsers read for a reason the decision named: one source's
/// tool-call name no table of the registry answers to is read by that name's own table, the
/// thought as the reasoning side names it; a model nothing reads (the registry does not know
/// it, no name names a reader: `passthrough` names none) is read by the plain table; a
/// reasoning name alone over a part that marks no row is laid on the table of that part's
/// calls. The gateway's own choice of `legacy` stays the legacy parsers.
#[test]
fn a_table_reads_where_the_legacy_parsers_read_for_a_reason() {
    let known = "Qwen/Qwen3-8B";
    let unknown = "acme/ministral-3-14b-instruct-w4a16";
    // Whether anything but a table reads: the decision names a table for every model.
    let why = |names: &ModelNames<'_>, model: &str| match decision(names, model) {
        Decision::Table(_) => None::<()>,
        Decision::Template(_) => Some(()),
    };
    let read = |names: &ModelNames<'_>, model: &str| match decision(names, model) {
        Decision::Table(format) => format,
        Decision::Template(_) => panic!("a table reads {model}"),
    };
    let beside = |thought: Option<Table>| with_thought(Arc::clone(&SARASHINA_TABLE), thought);
    fn labeled<'a>(labels: Names, flags: &'a Names) -> ModelNames<'a> {
        ModelNames {
            labels,
            flags,
            by_alias: &[],
        }
    }

    // The labels' way back, for a model the registry knows as for one it does not.
    for model in [known, unknown] {
        assert!(Arc::ptr_eq(
            &read(&names(Some("sarashina"), None), model),
            &beside(thought_table_for_name_part(model))
        ));
        assert!(Arc::ptr_eq(
            &read(&names(Some("sarashina"), Some("passthrough")), model),
            &beside(None)
        ));
        // `passthrough` beside a reasoning name a table answers to: that table reads.
        assert_eq!(why(&names(Some("passthrough"), Some("qwen3")), model), None);
    }
    // `passthrough` and no other name names no reader: the registry's table reads a model
    // it knows, and the plain table one it does not know.
    for (tool, reasoning) in [(Some("passthrough"), None), (None, Some("passthrough"))] {
        assert_eq!(why(&names(tool, reasoning), known), None);
        assert!(Arc::ptr_eq(
            &read(&names(tool, reasoning), unknown),
            &asked(Table::Plain.shared(), tool.is_some(), false)
        ));
    }

    // The flags' way back, for every model, the registry's included. The tool-call name is
    // one no table answers to (`sarashina`): a name a table answers to (`mistral`) names that
    // table instead.
    let sarashina = pair(Some("sarashina"), None);
    let passthrough = pair(None, Some("passthrough"));
    assert!(Arc::ptr_eq(
        &read(&ModelNames::flagged(&sarashina), unknown),
        &beside(thought_table_for_name_part(unknown))
    ));
    assert!(Arc::ptr_eq(
        &read(&ModelNames::flagged(&passthrough), unknown),
        &Table::Plain.shared()
    ));
    assert!(Arc::ptr_eq(
        &read(&ModelNames::flagged(&sarashina), known),
        &beside(thought_table_for_name_part(known))
    ));
    assert_eq!(why(&ModelNames::flagged(&passthrough), known), None);

    // Nothing anywhere: no name at all, or a reasoning name a table reads the thought for,
    // alone, in the labels or in the flags, over a served name whose part marks no row; the
    // flags' legacy name decides after labels that select nothing.
    let r1 = pair(None, Some("deepseek_r1"));
    let no_row = "acme/sarashina2-7b";
    assert!(Arc::ptr_eq(
        &read(&ModelNames::default(), unknown),
        &Table::Plain.shared()
    ));
    let r1_beside = beside(thought_only("deepseek_r1"));
    assert!(Arc::ptr_eq(
        &read(&ModelNames::flagged(&r1), no_row),
        &r1_beside
    ));
    assert!(Arc::ptr_eq(
        &read(&names(None, Some("deepseek_r1")), no_row),
        &r1_beside
    ));
    assert!(Arc::ptr_eq(
        &read(&labeled(r1, &sarashina), unknown),
        &r1_beside
    ));
    // A reasoning name alone whose thought a table reads: the older `step3` reasoning parser's
    // name reads by the steptml table without its calls, in the flags as in the labels.
    let step3 = pair(None, Some("step3"));
    assert_eq!(why(&ModelNames::flagged(&step3), unknown), None);
    assert_eq!(why(&names(None, Some("step3")), unknown), None);

    // A table reads: the registry's for a model it knows, or the one a reasoning name alone
    // answers to.
    assert_eq!(why(&ModelNames::default(), known), None);
    assert_eq!(why(&names(None, Some("deepseek_r1")), known), None);
    assert_eq!(why(&names(None, Some("qwen3")), unknown), None);
    // So does the one that reads the thought for a reasoning name alone no table answers to.
    assert_eq!(why(&names(None, Some("deepseek_r1")), unknown), None);
    assert!(matches!(
        reading(
            ParserChoice::Symphony,
            &ModelNames::default(),
            unknown,
            &templates()
        ),
        Ok(Reading::Table(format, false)) if Arc::ptr_eq(&format, &Table::Plain.shared())
    ));
    assert!(matches!(
        reading(
            ParserChoice::Legacy,
            &ModelNames::default(),
            unknown,
            &templates()
        ),
        Ok(Reading::Legacy)
    ));
}

/// `passthrough` names no reader: under the tool-call name the table the precedence gives
/// reads the model without its calls (the variant kept for the table), in the labels as in
/// the flags; under the reasoning name alone the table reads whole, the thought being left
/// unread at the assignment; both names leave the whole output to the plain table, for a
/// model the registry does not know too; a source that selects a reader decides alone. A
/// model no table reads is read by the plain table without its calls.
#[test]
fn passthrough_leaves_its_channel_unread_under_the_table_the_precedence_gives() {
    use crate::routers::grpc::regular::symphony::reader::asked;
    let known = "Qwen/Qwen3-8B";
    let unknown = "acme/ministral-3-14b-instruct-w4a16";
    fn labeled<'a>(labels: Names, flags: &'a Names) -> ModelNames<'a> {
        ModelNames {
            labels,
            flags,
            by_alias: &[],
        }
    }
    let read = |names: &ModelNames<'_>, model: &str| match decision(names, model) {
        Decision::Table(format) => format,
        Decision::Template(_) => panic!("no table of the registry or of a name reads {model}"),
    };
    let registry = || for_model_shared(known).expect("the registry's table");
    let named = |name: &str| answering_to(name).expect("a table").shared();
    let no_flags = Names::default();
    let tool = pair(Some("passthrough"), None);
    let reasoning = pair(None, Some("passthrough"));
    let both = pair(Some("passthrough"), Some("passthrough"));

    // One name, in the labels as in the flags: the registry's table for a model it knows,
    // without its calls under the tool-call name and whole under the reasoning name; the plain
    // table reads one it does not know, without its calls under the tool-call name.
    for (name, calls) in [(&tool, true), (&reasoning, false)] {
        for names in [labeled(name.clone(), &no_flags), ModelNames::flagged(name)] {
            assert!(
                Arc::ptr_eq(&read(&names, known), &asked(registry(), calls, false)),
                "{name:?}"
            );
            assert!(
                Arc::ptr_eq(
                    &read(&names, unknown),
                    &asked(Table::Plain.shared(), calls, false)
                ),
                "{name:?}"
            );
        }
    }
    // Both names: the plain table, whatever the registry knows of the model.
    for names in [labeled(both.clone(), &no_flags), ModelNames::flagged(&both)] {
        for model in [known, unknown] {
            assert!(Arc::ptr_eq(&read(&names, model), &Table::Plain.shared()));
        }
    }

    // Beside a reasoning name a table answers to, that table reads the thought alone: the
    // registry's own for a model it reads with it, the name's for any other, and ahead of
    // the registry in the flags, where the tool-call name is one set.
    let beside = pair(Some("passthrough"), Some("qwen3"));
    assert!(Arc::ptr_eq(
        &read(&labeled(beside.clone(), &no_flags), known),
        &asked(registry(), true, false)
    ));
    assert!(Arc::ptr_eq(
        &read(&labeled(beside, &no_flags), unknown),
        &asked(named("qwen3"), true, false)
    ));
    let ling = pair(Some("passthrough"), Some("ling"));
    assert!(Arc::ptr_eq(
        &read(&ModelNames::flagged(&ling), known),
        &asked(named("ling"), true, false)
    ));
    // Beside one that gives way the registry's table reads a model it knows, and the name's
    // table one it does not.
    let kimi = names(Some("passthrough"), Some("kimi"));
    assert!(Arc::ptr_eq(
        &read(&kimi, known),
        &asked(registry(), true, false)
    ));
    assert!(Arc::ptr_eq(
        &read(&kimi, unknown),
        &asked(named("kimi"), true, false)
    ));

    // A source that selects a reader decides alone: the labels' table reads whole over the
    // flags' `passthrough`, and the flags' table reads whole under the labels' reasoning name;
    // labels that select nothing take the flags' cut beside their own; a legacy tool-call
    // name in the flags that no table of the registry answers to reads with its own table.
    let qwen = pair(Some("qwen"), None);
    for flags in [&tool, &reasoning, &both] {
        assert!(
            Arc::ptr_eq(&read(&labeled(qwen.clone(), flags), known), &registry()),
            "{flags:?}"
        );
    }
    assert!(Arc::ptr_eq(
        &read(
            &labeled(reasoning.clone(), &pair(Some("mistral_v13"), None)),
            known
        ),
        &named("mistral_v13")
    ));
    assert!(Arc::ptr_eq(
        &read(&labeled(tool.clone(), &reasoning), known),
        &Table::Plain.shared()
    ));
    assert!(Arc::ptr_eq(
        &read(
            &labeled(reasoning.clone(), &pair(Some("sarashina"), None)),
            known
        ),
        &with_thought(Arc::clone(&SARASHINA_TABLE), None)
    ));

    // The reasoning name in force is the labels' before the flags': a name of theirs that no
    // table answers to keeps the thought read under the flags' `passthrough`; under the flags'
    // `passthrough` tool-call name that name's table reads the model without its calls: the
    // calls are handed on as written and the thought is read by that name, beginning inside
    // the thought as the legacy parser of that name began.
    let r1 = pair(None, Some("deepseek_r1"));
    assert!(Arc::ptr_eq(
        &read(&labeled(r1.clone(), &reasoning), known),
        &registry()
    ));
    assert!(Arc::ptr_eq(
        &read(&labeled(r1.clone(), &both), known),
        &thought_read_alone(
            thought_only("deepseek_r1")
                .expect("a table reads its thought")
                .shared(),
            ThoughtStart::Inside
        )
    ));
    // For a model nothing else reads, the table that reads the thought for that name reads
    // so too.
    assert!(Arc::ptr_eq(
        &read(&labeled(r1, &reasoning), unknown),
        &thought_read_alone(Table::DeepSeekV3.shared(), ThoughtStart::Inside)
    ));

    // What preparation keeps for the request: a table in each case, the plain table without
    // its calls for a model no table reads.
    assert!(matches!(
        reading(
            ParserChoice::Symphony,
            &names(Some("passthrough"), None),
            known,
            &templates()
        ),
        Ok(Reading::Table(_, false))
    ));
    assert!(matches!(
        reading(
            ParserChoice::Symphony,
            &names(Some("passthrough"), None),
            unknown,
            &templates()
        ),
        Ok(Reading::Table(format, false))
            if Arc::ptr_eq(&format, &asked(Table::Plain.shared(), true, false))
    ));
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
        pair(Some("sarashina"), None),
        pair(None, Some("passthrough")),
        pair(Some("qwen"), Some("ling")),
    ] {
        assert_eq!(spelled(flags.clone(), known), None, "{flags:?}");
    }
    // The registry's own table, nothing selected, a model the registry does not know.
    assert_eq!(spelled(pair(None, Some("qwen3")), known), None);
    assert_eq!(spelled(pair(None, Some("deepseek_r1")), known), None);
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
        Decision::Template(_) => panic!("a table reads {model}"),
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

    // The older `step3` pair answers to the steptml table: the flags read the model with it.
    let step3 = pair(Some("step3"), Some("step3"));
    assert!(flags_read_first(&step3));
    assert!(Arc::ptr_eq(
        &decided(&step3, step),
        &Table::Steptml.shared()
    ));

    // A legacy tool-call name no table answers to reads the model the registry knows by the
    // table of that name's calls, with the thought the served name's part marks laid on it,
    // and the labels still decide over the flags.
    let sarashina = pair(Some("sarashina"), None);
    assert!(matches!(
        reading(
            ParserChoice::Symphony,
            &ModelNames::flagged(&sarashina),
            step,
            &templates()
        ),
        Ok(Reading::Table(format, false))
            if Arc::ptr_eq(
                &format,
                &with_thought(Arc::clone(&SARASHINA_TABLE), thought_table_for_name_part(step))
            )
    ));
    let labeled = ModelNames {
        labels: pair(Some("qwen_xml"), None),
        flags: &sarashina,
        by_alias: &[],
    };
    assert!(Arc::ptr_eq(
        &match decision(&labeled, step) {
            Decision::Table(format) => format,
            Decision::Template(_) => panic!("the labels' table reads"),
        },
        &registry
    ));
}

/// A failure converts to the text the gateway answered before its classes were named: a
/// `String` where the drivers log it, a stream failure where a stream ends on it; a name's
/// failure is a name's.
#[test]
fn a_failure_of_the_seam_converts_to_its_text_and_says_its_class() {
    let read = SymphonyError::Read("the stop decoder refused token 7".to_string());
    assert_eq!(read.to_string(), "the stop decoder refused token 7");
    assert_eq!(
        String::from(read.clone()),
        "the stop decoder refused token 7"
    );
    assert!(matches!(
        StreamFailure::from(read),
        StreamFailure::Internal(text) if text == "the stop decoder refused token 7"
    ));
    // The refused input converts to its bare text like the others; the non-streaming Messages
    // path alone matches on the class.
    let refused = SymphonyError::InputRefused(
        "the tool_use input of call 0 (f) cannot carry the arguments the model wrote: number out of range"
            .to_string(),
    );
    assert_eq!(
        String::from(refused.clone()),
        "the tool_use input of call 0 (f) cannot carry the arguments the model wrote: number out of range"
    );
    assert!(matches!(
        StreamFailure::from(refused),
        StreamFailure::Internal(text) if text.starts_with("the tool_use input of call 0 (f)")
    ));
    let tools = tool_parser::ParserFactory::new();
    assert!(matches!(
        check_names(
            ParserChoice::Legacy,
            &pair(Some("nonsense"), None),
            Some(&tools),
            None
        ),
        Err(SymphonyError::Name(text)) if text == "unknown tool-call parser 'nonsense'"
    ));
}

/// The label a model's outputs count under is known from its names at registration: the
/// registry's table for a model it knows, the labels' table over it, the flags' table for a
/// model the registry does not know, the template's name, and the plain table's for a model
/// no rule reads.
#[test]
fn the_table_label_a_model_counts_under_is_known_from_its_names() {
    let no_flags = Names::default();
    let flags = pair(Some("mistral_v13"), None);
    let read = |labels: Names, flags: &Names, model: &str| {
        Some(table_label_read(
            &ModelNames {
                labels,
                flags,
                by_alias: &[],
            },
            model,
        ))
    };
    assert_eq!(
        read(Names::default(), &no_flags, "Qwen/Qwen3-8B"),
        Some("qwen3")
    );
    assert_eq!(
        read(pair(Some("kimi_k2"), None), &no_flags, "Qwen/Qwen3-8B"),
        Some("kimi_k2")
    );
    assert_eq!(
        read(Names::default(), &flags, "acme/unknown-model"),
        Some("mistral_v13")
    );
    assert_eq!(
        read(
            pair(Some(TEMPLATE_PARSER), None),
            &no_flags,
            "Qwen/Qwen3-8B"
        ),
        Some("response_template")
    );
    assert_eq!(
        read(Names::default(), &no_flags, "acme/unknown-model"),
        Some("plain")
    );
    assert_eq!(
        read(pair(Some("passthrough"), None), &no_flags, "Qwen/Qwen3-8B"),
        Some("qwen3")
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
            Decision::Template(_) => panic!("the mark reads {model}"),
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
        reads(ParserChoice::Symphony, names, model, &templates())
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
            &labeled(marked(Some("sarashina"), Some("passthrough")), &v13),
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

#[test]
fn under_the_legacy_parser_choice_a_table_the_cards_mark_still_reads() {
    // No legacy parser reads the format of a table the cards mark: the mark stands ahead of the
    // legacy choice as it stands ahead of every name. With no mark the choice is asked before
    // any name: the legacy parsers read the model, one the registry knows too.
    let no_flags = Names::default();
    let labels = pair(Some("mistral_v13"), None);
    let read = |table: Option<Table>, model: &str| {
        let names = ModelNames {
            labels: Names {
                table,
                ..labels.clone()
            },
            flags: &no_flags,
            by_alias: &[],
        };
        reads(ParserChoice::Legacy, &names, model, &templates())
            .map(|format| format.map(|format| format.name().to_string()))
    };
    for model in ["acme/served-name", "Qwen/Qwen3-8B"] {
        assert_eq!(
            read(Some(Table::GptOss), model),
            Ok(Some("gpt_oss".to_string())),
            "{model}"
        );
        assert_eq!(read(None, model), Ok(None), "{model}");
    }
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

/// Every name rule of both legacy registries, its stem as a sample name: what a part of the
/// name marks (`symphony::formats::table_for_name_part`) is the table [`selection`] reads of
/// the pair of legacy names the two rules detect for it, whole; where the pair selects none,
/// no row for a name a tool-call rule detects, and for a name a thought rule alone detects the
/// table that reads the thought of the rule's parser name (the one the name answers to, or
/// the one [`thought_only`] gives), for the thought alone; alone, and two rules in one name.
/// Two exceptions, named: `mm-m2` marks the table of the line it names, whose thought the
/// legacy parser of its name read, where the name itself answers to the next line's table;
/// `deepseek-` marks the table every listed checkpoint of that line reads with, where the
/// parser name its rule detects (`pythonic`) answers to the Llama 4 table.
#[test]
fn a_part_of_a_name_marks_the_table_the_legacy_name_rules_select() {
    const THOUGHT: &[(&str, &str)] = &[
        ("gemma-4", "gemma4"),
        ("gemma4", "gemma4"),
        ("hy4", "hy_v4"),
        ("hy_v4", "hy_v4"),
        ("deepseek-r1", "deepseek_r1"),
        ("deepseek-v4.1", "deepseek_v41"),
        ("deepseek_v41", "deepseek_v41"),
        ("deepseek-v41", "deepseek_v41"),
        ("deepseek-v4", "deepseek_v4"),
        ("deepseek_v4", "deepseek_v4"),
        ("deepseek-v3.1", "deepseek_v31"),
        ("deepseek-v3-1", "deepseek_v31"),
        ("qwen3-thinking", "qwen3_thinking"),
        ("qwen-thinking", "qwen3_thinking"),
        ("qwen3", "qwen3"),
        ("qwen", "qwen3"),
        ("glm45", "glm45"),
        ("glm47", "glm45"),
        ("glm-5", "glm45"),
        ("kimi-k2-thinking", "kimi_thinking"),
        ("kimi-k2.5", "kimi_k25"),
        ("kimi-k3", "kimi_k3"),
        ("kimi_k3", "kimi_k3"),
        ("kimi", "kimi"),
        ("step3", "step3"),
        ("minimax-m3", "minimax_m3"),
        ("mm-m3", "minimax_m3"),
        ("minimax", "minimax"),
        ("minimax-m2", "minimax"),
        ("mm-m2", "minimax"),
        ("command-r", "cohere_cmd"),
        ("command-a", "cohere_cmd"),
        ("c4ai-command", "cohere_cmd"),
        ("cohere", "cohere_cmd"),
        ("nemotron-nano", "nano_v3"),
        ("nemotron-super", "nano_v3"),
        ("nano-v3", "nano_v3"),
        ("nemotron-3", "nano_v3"),
        ("inkling", "inkling"),
    ];
    const SAMPLES: &[&str] = &[
        "gpt-4",
        "gpt-3.5",
        "gpt-4o",
        "claude-",
        "mistral-",
        "mixtral-",
        "qwen/qwen3.5",
        "qwen3.5",
        "qwen/qwen3.6",
        "qwen3.6",
        "qwen/qwen3.8",
        "qwen3.8",
        "qwen/qwen3-coder",
        "qwen3-coder",
        "qwen",
        "nemotron-3",
        "llama-4",
        "meta-llama-4",
        "llama-3.2",
        "meta-llama-3.2",
        "llama-",
        "meta-llama-",
        "deepseek-v3",
        "deepseek-ai/deepseek-v3",
        "deepseek-v3.1",
        "deepseek-ai/deepseek-v3.1",
        "deepseek-v3.2",
        "deepseek-ai/deepseek-v3.2",
        "deepseek-v4",
        "deepseek-ai/deepseek-v4",
        "deepseek-v4.1",
        "deepseek_v41",
        "deepseek-v41",
        "deepseek-ai/deepseek-v4.1",
        "deepseek-ai/deepseek-v41",
        "deepseek-",
        "glm-4.5",
        "glm-4.6",
        "glm-4.7",
        "glm-5",
        "glm-",
        "sarashina",
        "step3",
        "step-3",
        "kimi-k2",
        "moonshot*/kimi-k2",
        "hy4",
        "hy_v4",
        "kimi-k3",
        "moonshot*/kimi-k3",
        "kimi_k3",
        "moonshot*/kimi_k3",
        "inkling",
        "minimax",
        "minimax-m3",
        "minimaxai/minimax-m3",
        "mm-m3",
        "command-r",
        "command-r-plus",
        "command-a",
        "c4ai-command",
        "cohere",
        "cohereforai",
        "gemini-",
        "palm-",
        "gemma-4",
        "gemma4",
        "gemma-",
        "deepseek-r1",
        "deepseek_v4",
        "deepseek-v3-1",
        "qwen3-thinking",
        "qwen-thinking",
        "qwen3",
        "glm45",
        "glm47",
        "kimi-k2-thinking",
        "kimi-k2.5",
        "kimi",
        "minimax-m2",
        "mm-m2",
        "nemotron-nano",
        "nemotron-super",
        "nano-v3",
    ];
    // The samples of the tool-call rules stand first, the names a thought rule alone reads last.
    const CALL_RULES: usize = 68;
    let calls = tool_parser::ParserFactory::new();
    // The tool-call registry itself; the thought registry tells no name it detects, so its rules
    // are walked as it walks them: the first, in its order, the lowered name holds.
    let selected = |id: &str| {
        let lower = id.to_lowercase();
        let call = calls.registry().resolve_model_to_parser(id);
        let thought = THOUGHT
            .iter()
            .find(|(part, _)| lower.contains(part))
            .map(|(_, name)| *name);
        // The exception: the longest tool-call stem the name holds is `deepseek-`.
        let stem = SAMPLES[..CALL_RULES]
            .iter()
            .filter(|stem| **stem != "hy_v4" && lower.contains(**stem))
            .max_by_key(|stem| stem.len());
        if stem == Some(&"deepseek-") {
            return Some(NamePart::Whole(Table::DeepSeekV3));
        }
        match selection(&pair(call.as_deref(), thought)) {
            Selection::Table(table) => Some(NamePart::Whole(table)),
            Selection::Template | Selection::Legacy | Selection::Nothing => match (call, thought) {
                (Some(_), _) => Some(NamePart::NoRow),
                // The exception: the rule of `mm-m2` alone detects the name `minimax` with no
                // tool-call rule beside it (every other stem of that name holds one).
                (None, Some("minimax")) => Some(NamePart::Thought(Table::MinimaxM2)),
                (None, Some(name)) => Some(NamePart::Thought(
                    answering_to(name)
                        .or_else(|| thought_only(name))
                        .unwrap_or_else(|| panic!("no table reads the thought of {name}")),
                )),
                (None, None) => None,
            },
        }
    };
    for id in SAMPLES {
        assert_eq!(table_for_name_part(id), selected(id), "{id}");
    }
    let mut walked = 0;
    for first in SAMPLES {
        for second in SAMPLES {
            let id = format!("{first}+{second}");
            // A pattern with a star in its middle is read with the star as written: no name
            // holds it. Of two tool-call stems of one length the legacy registry takes either,
            // by the order of a hash map: no reading to hold a part against.
            let lengths = SAMPLES[..CALL_RULES]
                .iter()
                .filter(|stem| **stem != "hy_v4" && id.contains(**stem))
                .map(|stem| stem.len());
            let longest = lengths.clone().max();
            let tied = longest
                .is_some_and(|longest| lengths.filter(|length| *length == longest).count() > 1);
            if id.contains('*') || tied {
                continue;
            }
            assert_eq!(table_for_name_part(&id), selected(&id), "{id}");
            walked += 1;
        }
    }
    assert!(walked > 4_000, "{walked} pairs walked");
    // The seven stems a thought rule alone detects, each for the thought alone.
    let thought_alone: Vec<&str> = SAMPLES
        .iter()
        .copied()
        .filter(|id| matches!(table_for_name_part(id), Some(NamePart::Thought(_))))
        .collect();
    assert_eq!(
        thought_alone,
        [
            "glm45",
            "glm47",
            "kimi",
            "mm-m2",
            "nemotron-nano",
            "nemotron-super",
            "nano-v3"
        ]
    );
}

#[test]
fn a_part_of_a_name_is_asked_behind_every_name_set_for_the_model() {
    // A served name no group lists that holds a part of the tagged Qwen 3 row: the part reads
    // it only where neither the labels nor the flags name anything.
    let model = "acme/qwen3.5-tune";
    assert_eq!(
        table_for_name_part(model),
        Some(NamePart::Whole(Table::Qwen3Tagged))
    );
    let no_flags = Names::default();
    let read = |labels: Names, flags: &Names| {
        let names = ModelNames {
            labels,
            flags,
            by_alias: &[],
        };
        match decision(&names, model) {
            Decision::Table(format) => Ok(format),
            Decision::Template(_) => Err(()),
        }
    };
    let reads_with = |read: Result<Arc<Format>, ()>, table: Table| {
        read.is_ok_and(|format| Arc::ptr_eq(&format, &table.shared()))
    };
    assert!(reads_with(
        read(Names::default(), &no_flags),
        Table::Qwen3Tagged
    ));
    // A table's own name, in the labels or in the flags, reads the model, not the part's row.
    assert!(reads_with(
        read(pair(Some("mistral"), None), &no_flags),
        Table::Mistral
    ));
    assert!(reads_with(
        read(Names::default(), &pair(Some("mistral"), None)),
        Table::Mistral
    ));
    // A legacy tool-call name no table answers to reads the calls by its own table, the
    // thought as the part of the served name marks it.
    let sarashina = pair(Some("sarashina"), None);
    let beside = with_thought(
        Arc::clone(&SARASHINA_TABLE),
        thought_table_for_name_part(model),
    );
    assert!(read(sarashina.clone(), &no_flags).is_ok_and(|format| Arc::ptr_eq(&format, &beside)));
    assert!(read(Names::default(), &sarashina).is_ok_and(|format| Arc::ptr_eq(&format, &beside)));
    // A reasoning name a table reads the thought for, alone: the part marks a table whole, and
    // no part of the served name sets the operator's reasoning name aside, so the part's table
    // reads the calls and the name's table is laid on it for the thought.
    let Some(NamePart::Whole(part)) = table_for_name_part(model) else {
        panic!("a part of {model} marks a table whole");
    };
    // The reasoning name `step3` alone reads so too, by the steptml table's thought: its
    // legacy reasoning parser read the thought beside the part's legacy tool-call rule.
    let step3 = pair(None, Some("step3"));
    let laid = paired(part.shared(), Table::Steptml);
    assert!(read(step3.clone(), &no_flags).is_ok_and(|format| Arc::ptr_eq(&format, &laid)));
    assert!(read(Names::default(), &step3).is_ok_and(|format| Arc::ptr_eq(&format, &laid)));
    for name in ["deepseek_r1", "qwen3_thinking", "base", "glm45", "nano_v3"] {
        let alone = pair(None, Some(name));
        let beside = paired(
            part.shared(),
            thought_only(name).expect("a table reads its thought"),
        );
        assert!(
            read(alone.clone(), &no_flags).is_ok_and(|format| Arc::ptr_eq(&format, &beside)),
            "{name} in the labels"
        );
        assert!(
            read(Names::default(), &alone).is_ok_and(|format| Arc::ptr_eq(&format, &beside)),
            "{name} in the flags"
        );
    }
    // `passthrough` names no reader, so the part is asked: its row reads the model without the
    // calls the name leaves unread.
    let without_calls = asked(Table::Qwen3Tagged.shared(), true, false);
    for cut in [
        read(pair(Some("passthrough"), None), &no_flags),
        read(Names::default(), &pair(Some("passthrough"), None)),
    ] {
        assert!(cut.is_ok_and(|format| Arc::ptr_eq(&format, &without_calls)));
    }
}

#[test]
fn a_name_a_group_lists_is_read_by_its_group_whatever_part_it_holds() {
    let no_flags = Names::default();
    let unnamed = ModelNames {
        labels: Names::default(),
        flags: &no_flags,
        by_alias: &[],
    };
    let mut held = 0;
    for (primary, also, table) in symphony::formats::groups() {
        for model in std::iter::once(primary).chain(also.iter().copied()) {
            // A listed name that holds a part of another row, one that marks no row, or one
            // of the third kind.
            if !table_for_name_part(model).is_some_and(|marked| marked != NamePart::Whole(table)) {
                continue;
            }
            held += 1;
            let listed = for_model_shared(model).expect("a listed name");
            let read = match decision(&unnamed, model) {
                Decision::Table(format) => Some(format),
                Decision::Template(_) => None,
            };
            assert!(
                read.is_some_and(|format| Arc::ptr_eq(&format, &listed)),
                "{model}"
            );
        }
    }
    assert!(held > 0, "no listed name holds a part of another row");
}

/// A reasoning name a table reads the thought for (`THOUGHT_ONLY`), alone, in the labels as in
/// the flags: for a model nothing else reads, the name's table reads the thought and hands the
/// calls on unread (the variant kept for the table read for its thought alone, which begins
/// as the legacy parser of the name began: inside the thought under `deepseek_r1` and
/// `qwen3_thinking`, by the request's thinking switch under the others); a served name with a
/// part that marks a table whole, or whose longest part marks no row, is read by the table of
/// the calls with the name's thought laid on it (`paired`), as that part's legacy rule read
/// the calls beside the named reasoning parser, and the registry's table reads a model it
/// knows ahead of the name. The name in force is the labels' before the flags', one a table
/// answers to reads with that table, and beside a tool-call name the reasoning name is not
/// asked.
#[test]
fn a_reasoning_name_a_table_reads_the_thought_for_reads_a_model_nothing_else_reads() {
    let unknown = "acme/served-name";
    let marked = "acme/qwen3.5-tune";
    let known = "Qwen/Qwen3-8B";
    assert_eq!(
        (table_for(unknown), table_for_name_part(unknown)),
        (None, None)
    );
    assert_eq!(
        (table_for(marked), table_for_name_part(marked)),
        (None, Some(NamePart::Whole(Table::Qwen3Tagged)))
    );
    let read = |names: &ModelNames<'_>, model: &str| match decision(names, model) {
        Decision::Table(format) => format,
        Decision::Template(_) => panic!("a table reads {model}"),
    };
    let cut = |table: Table, starts: ThoughtStart| thought_read_alone(table.shared(), starts);
    let starts = |name: &str| match name {
        "deepseek_r1" | "qwen3_thinking" => ThoughtStart::Inside,
        _ => ThoughtStart::BySwitch,
    };
    let registry = for_model_shared(known).expect("the registry's table");
    assert_eq!(
        THOUGHT_ONLY.map(|(name, table)| (name, table.name())),
        [
            ("base", "qwen3"),
            ("qwen3_thinking", "qwen3"),
            ("glm45", "glm4"),
            ("nano_v3", "qwen3_tagged"),
            ("deepseek_r1", "deepseek_v3"),
        ]
    );
    for (name, table) in THOUGHT_ONLY {
        let alone = pair(None, Some(name));
        for names in [
            ModelNames::labeled(alone.clone()),
            ModelNames::flagged(&alone),
        ] {
            assert!(
                Arc::ptr_eq(&read(&names, unknown), &cut(table, starts(name))),
                "{name}"
            );
            let calls = match table_for_name_part(marked) {
                Some(NamePart::Whole(part)) => part.shared(),
                _ => Arc::clone(&SARASHINA_TABLE),
            };
            assert!(
                Arc::ptr_eq(&read(&names, marked), &paired(calls, table)),
                "{name}"
            );
            assert!(Arc::ptr_eq(&read(&names, known), &registry), "{name}");
            assert!(
                matches!(
                    reading(ParserChoice::Symphony, &names, unknown, &templates()),
                    Ok(Reading::Table(_, false))
                ),
                "{name}"
            );
        }
    }

    // The labels' name is in force before the flags'; one a table answers to reads with it.
    let r1 = pair(None, Some("deepseek_r1"));
    let glm = pair(None, Some("glm45"));
    let step3 = pair(None, Some("step3"));
    let labeled = |labels: &Names, flags: &Names| match decision(
        &ModelNames {
            labels: labels.clone(),
            flags,
            by_alias: &[],
        },
        unknown,
    ) {
        Decision::Table(format) => Ok(format),
        Decision::Template(_) => Err(()),
    };
    let inside = |table: Table| cut(table, ThoughtStart::Inside);
    assert!(labeled(&r1, &glm).is_ok_and(|format| Arc::ptr_eq(&format, &inside(Table::DeepSeekV3))));
    assert!(labeled(&glm, &r1)
        .is_ok_and(|format| Arc::ptr_eq(&format, &cut(Table::Glm4, ThoughtStart::BySwitch))));
    // `step3` in the labels is in force too: its table reads the thought, without its calls,
    // and begins inside it.
    assert!(labeled(&step3, &r1).is_ok_and(|format| Arc::ptr_eq(&format, &inside(Table::Steptml))));
    // Beside a tool-call name the reasoning name is not asked: that name's table reads, whole.
    assert!(Arc::ptr_eq(
        &read(&names(Some("qwen"), Some("deepseek_r1")), unknown),
        &Table::Qwen3.shared()
    ));
}

/// One table reads a model whole, and the legacy parsers chose the tool-call side and the
/// reasoning side apart. Where the table that reads the calls reads no thought and the thought
/// has a reader of its own (the reasoning name in force, the labels' before the flags'; with
/// none set, a name rule the served name holds), the table reads the calls and the thought side
/// of the other is laid on it, so the row reads under the calls' table: under the tool-call
/// name `pythonic` and under a part of the served name. `passthrough` beside a reasoning name a
/// table reads the thought for reads with that name's table, without its calls. Each row has
/// its other side: no reader of the thought, or a table main already read whole beside a
/// reasoning name, reads with the table.
#[test]
fn a_table_that_reads_no_thought_reads_the_calls_where_the_thought_has_a_reader() {
    let plain = "acme/served-name";
    let ruled = "acme/deepseek-r1-distill";
    let part = "acme/llama-3.1-tune";
    let part_ruled = "acme/llama-3.1-nemotron-nano-tune";
    let known = "Qwen/Qwen3-8B";
    assert_eq!((table_for(plain), table_for_name_part(plain)), (None, None));
    for name in [part, part_ruled] {
        assert_eq!(
            (table_for(name), table_for_name_part(name)),
            (None, Some(NamePart::Whole(Table::Json))),
            "{name}"
        );
    }
    let none = Names::default;
    let table = |table: Table| Some(table.name().to_owned());
    let thought = |name: &str| table(thought_only(name).expect("a table reads its thought"));
    // (the labels, the flags, the served name, what reads the model)
    let rows = [
        // `pythonic` beside a reasoning name that names a reader, in one source and across.
        (
            none(),
            pair(Some("pythonic"), Some("deepseek_r1")),
            plain,
            table(Table::Llama4),
        ),
        (
            pair(Some("pythonic"), Some("nano_v3")),
            none(),
            plain,
            table(Table::Llama4),
        ),
        (
            pair(None, Some("deepseek_r1")),
            pair(Some("pythonic"), None),
            plain,
            table(Table::Llama4),
        ),
        (
            pair(Some("pythonic"), None),
            pair(None, Some("qwen3")),
            plain,
            table(Table::Llama4),
        ),
        // With no reasoning name, a name rule of the legacy reasoning parsers is the reader.
        (
            none(),
            pair(Some("pythonic"), None),
            ruled,
            table(Table::Llama4),
        ),
        (
            none(),
            pair(Some("pythonic"), None),
            known,
            table(Table::Llama4),
        ),
        // The other side: no reader of the thought, so the table reads the model.
        (
            none(),
            pair(Some("pythonic"), None),
            plain,
            table(Table::Llama4),
        ),
        (
            none(),
            pair(Some("pythonic"), Some("passthrough")),
            ruled,
            table(Table::Llama4),
        ),
        (
            pair(None, Some("passthrough")),
            pair(Some("pythonic"), None),
            ruled,
            table(Table::Llama4),
        ),
        // A name main read with its table whole beside a reasoning name stays so.
        (
            none(),
            pair(Some("json"), Some("deepseek_r1")),
            plain,
            table(Table::Json),
        ),
        (
            none(),
            pair(Some("llama4_pythonic"), Some("deepseek_r1")),
            plain,
            table(Table::Llama4),
        ),
        // A part whose table reads no thought, in a name the legacy reasoning rules read.
        (none(), none(), part_ruled, table(Table::Json)),
        (
            none(),
            pair(Some("passthrough"), None),
            part_ruled,
            table(Table::Json),
        ),
        // The other side: no rule in the name, or `passthrough` as the reasoning name in force.
        (none(), none(), part, table(Table::Json)),
        (
            none(),
            pair(None, Some("passthrough")),
            part_ruled,
            table(Table::Json),
        ),
        // No part of the served name sets a reasoning name aside.
        (
            none(),
            pair(None, Some("deepseek_r1")),
            part,
            table(Table::Json),
        ),
        (
            pair(None, Some("nano_v3")),
            none(),
            part_ruled,
            table(Table::Json),
        ),
        // `passthrough` beside a reasoning name a table reads the thought for, and across.
        (
            none(),
            pair(Some("passthrough"), Some("deepseek_r1")),
            known,
            thought("deepseek_r1"),
        ),
        (
            pair(Some("passthrough"), None),
            pair(None, Some("glm45")),
            plain,
            thought("glm45"),
        ),
        // The other side: a reasoning name a table answers to reads under `passthrough`.
        (
            none(),
            pair(Some("passthrough"), Some("qwen3")),
            plain,
            table(Table::Qwen3),
        ),
    ];
    for (row, (labels, flags, model, reads)) in rows.into_iter().enumerate() {
        let read = match decision(
            &ModelNames {
                labels,
                flags: &flags,
                by_alias: &[],
            },
            model,
        ) {
            Decision::Table(format) => Some(format.name().to_owned()),
            Decision::Template(_) => None,
        };
        assert_eq!(read, reads, "row {row}, served as {model}");
    }
}

/// The legacy reasoning parser `step3` read the thought beside whatever read the calls, so the
/// reasoning name `step3` alone in a source selects nothing, though the `steptml` table
/// answers to the tool-call name: the calls keep their reader. Three kinds of rows, each with
/// the reader of its calls: beside a tool-call name of the flags, that name's table, as with
/// no label; over a model the registry knows, the registry's table; over a served name it
/// does not know, the table a part of the name marks, with the name's thought laid on it, and
/// the name's table without its calls where no part marks one.
#[test]
fn the_reasoning_name_step3_alone_leaves_the_calls_to_their_reader() {
    let step3 = || pair(None, Some("step3"));
    let none = Names::default;
    let read = |labels: Names, flags: Names, model: &str| match decision(
        &ModelNames {
            labels,
            flags: &flags,
            by_alias: &[],
        },
        model,
    ) {
        Decision::Table(format) => format,
        Decision::Template(_) => panic!("a table reads {model}"),
    };
    let known = "Qwen/Qwen3-8B";
    let parts = ["acme/qwen-x-it", "acme/llama-3.1-tune"];
    let plain = "acme/served-name";
    assert_eq!((table_for(plain), table_for_name_part(plain)), (None, None));

    // Alone in the labels beside a tool-call name of the flags that a table answers to: the
    // flags' table reads the model, as for a worker with no label. Under `pythonic` and
    // `step3` as the tool-call name the reasoning name in force is the thought's reader.
    for (tool, table) in ALIASES {
        for model in [known, parts[0], parts[1], plain] {
            let labeled = read(step3(), pair(Some(tool), None), model);
            if tool == "pythonic" || tool == "step3" {
                let beside = paired(format_of(table, model), Table::Steptml);
                assert!(Arc::ptr_eq(&labeled, &beside), "{tool} over {model}");
            } else {
                let unlabeled = read(none(), pair(Some(tool), None), model);
                assert!(Arc::ptr_eq(&labeled, &unlabeled), "{tool} over {model}");
            }
        }
    }

    // Alone over a model the registry knows, in the labels as in the flags: the registry's.
    let registry = for_model_shared(known).expect("the registry's table");
    assert!(Arc::ptr_eq(&read(step3(), none(), known), &registry));
    assert!(Arc::ptr_eq(&read(none(), step3(), known), &registry));

    // Alone over a served name the registry does not know: the part's table reads the calls
    // and the name's thought is laid on it; with no part the name's table reads the thought
    // and hands the calls on unread, beginning inside the thought as the legacy `step3`
    // reasoning parser began.
    for model in parts {
        assert_eq!(table_for(model), None, "{model}");
        let Some(NamePart::Whole(calls)) = table_for_name_part(model) else {
            panic!("a part of {model} marks a table whole");
        };
        let beside = paired(calls.shared(), Table::Steptml);
        assert!(
            Arc::ptr_eq(&read(step3(), none(), model), &beside),
            "{model}"
        );
        assert!(
            Arc::ptr_eq(&read(none(), step3(), model), &beside),
            "{model}"
        );
    }
    let cut = thought_read_alone(Table::Steptml.shared(), ThoughtStart::Inside);
    assert!(Arc::ptr_eq(&read(step3(), none(), plain), &cut));
    assert!(Arc::ptr_eq(&read(none(), step3(), plain), &cut));
}

/// Beside a `passthrough` tool-call name the reasoning name `step3` reads the thought as every
/// other name a table reads the thought for: with its own table, without its calls, for every
/// model, as the legacy `step3` reasoning parser read the thought beside calls nothing read.
/// Over a model the registry lists for a table that reads no thought, the thought stays a
/// thought and the answer is content.
#[test]
fn a_passthrough_tool_name_beside_step3_reads_the_thought_of_every_model() {
    use symphony::{adapt, Declared, Engine, EngineFinish, Events, Input, Parser as _};

    let none = Names::default;
    let both = || pair(Some("passthrough"), Some("step3"));
    let read = |labels: Names, flags: Names, model: &str| match decision(
        &ModelNames {
            labels,
            flags: &flags,
            by_alias: &[],
        },
        model,
    ) {
        Decision::Table(format) => format,
        Decision::Template(_) => panic!("a table reads {model}"),
    };
    let thoughtless = "meta-llama/Llama-4-Scout-17B-16E-Instruct";
    assert_eq!(table_for(thoughtless), Some(Table::Llama4));
    let cut = thought_read_alone(Table::Steptml.shared(), ThoughtStart::Inside);
    for model in [
        "Qwen/Qwen3-8B",
        thoughtless,
        "acme/llama-3.1-tune",
        "acme/served-name",
    ] {
        // In the flags, in the labels, and with the two names in the two sources.
        assert!(Arc::ptr_eq(&read(none(), both(), model), &cut), "{model}");
        assert!(Arc::ptr_eq(&read(both(), none(), model), &cut), "{model}");
        let across = read(
            pair(Some("passthrough"), None),
            pair(None, Some("step3")),
            model,
        );
        assert!(Arc::ptr_eq(&across, &cut), "{model}");
    }

    // The output of the listed model whose own table reads no thought.
    let format = read(none(), both(), thoughtless);
    let text = "<think>plan</think>answer";
    let prompt = format.unprompted(text);
    let mut engine = Engine::shared(Arc::clone(&format), Declared::default());
    let mut events = Events::new();
    if !prompt.is_empty() {
        let replay = Input::Prompt {
            token_ids: &[],
            text: &prompt,
        };
        engine
            .feed(replay, &mut events)
            .expect("the prompt is replayed");
    }
    let delta = Input::Delta {
        token_ids: &[],
        text,
        spans: &[],
    };
    engine.feed(delta, &mut events).expect("the text is read");
    let end = Input::End {
        finish: EngineFinish::Stop,
    };
    engine.feed(end, &mut events).expect("the turn ends");
    let message = adapt::chat::message(0, &events).message;
    assert_eq!(message.reasoning_content.as_deref(), Some("plan"));
    assert_eq!(message.content.as_deref(), Some("answer"));
}

/// `passthrough` leaves nothing unread of the table the cards mark: the mark reads the model
/// whole whatever the names, `passthrough` among them, beside the mark in the labels as in
/// the flags, which registration says of the name (`check_local_worker`).
#[test]
fn a_passthrough_name_leaves_nothing_unread_of_the_table_the_cards_mark() {
    let model = "acme/served-name";
    let none = Names::default();
    let marked = |names: Names| Names {
        table: Some(Table::GptOss),
        ..names
    };
    let read = |names: &ModelNames<'_>| match decision(names, model) {
        Decision::Table(format) => format,
        Decision::Template(_) => panic!("the mark reads {model}"),
    };
    for (tool, reasoning) in [
        (Some("passthrough"), None),
        (None, Some("passthrough")),
        (Some("passthrough"), Some("passthrough")),
    ] {
        let name = pair(tool, reasoning);
        for names in [
            ModelNames {
                labels: marked(name.clone()),
                flags: &none,
                by_alias: &[],
            },
            ModelNames {
                labels: marked(Names::default()),
                flags: &name,
                by_alias: &[],
            },
        ] {
            assert!(
                Arc::ptr_eq(&read(&names), &Table::GptOss.shared()),
                "{name:?}"
            );
            assert!(!thought_left_unread(&names), "{name:?}");
        }
    }
}

/// A reasoning name a table reads the thought for, alone, over a served name whose longest
/// part marks no row: the table of the calls the legacy tool-call rule of that part read
/// reads the model with the name's thought laid on it (`paired`), in the labels as in the
/// flags; a served name that holds no part is read by the name's table without its calls;
/// the rule's parser reads the list of calls the name's table would hand on as content.
#[tokio::test]
async fn a_thought_name_over_a_part_that_marks_no_row_is_laid_on_the_table_of_its_calls() {
    let model = "acme/sarashina2-7b";
    assert_eq!(table_for(model), None);
    assert_eq!(table_for_name_part(model), Some(NamePart::NoRow));
    let alone = pair(None, Some("deepseek_r1"));
    for names in [
        ModelNames::labeled(alone.clone()),
        ModelNames::flagged(&alone),
    ] {
        let beside = paired(
            Arc::clone(&SARASHINA_TABLE),
            thought_only("deepseek_r1").expect("a table reads its thought"),
        );
        assert!(matches!(
            decision(&names, model),
            Decision::Table(format) if Arc::ptr_eq(&format, &beside)
        ));
        assert!(matches!(
            reading(ParserChoice::Symphony, &names, model, &templates()),
            Ok(Reading::Table(format, false)) if Arc::ptr_eq(&format, &beside)
        ));
        // A served name that holds no part is read by the name's table without its calls.
        assert!(matches!(
            decision(&names, "acme/served-name"),
            Decision::Table(_)
        ));
    }
    // The legacy tool-call rule of the part, and what its parser reads of a list of calls.
    let tools = tool_parser::ParserFactory::new();
    assert_eq!(
        tools.registry().resolve_model_to_parser(model).as_deref(),
        Some("sarashina")
    );
    let parser = tools
        .registry()
        .create_for_model(model)
        .expect("the rule's parser");
    let (_, calls) = parser
        .parse_complete("[{'name': 'get_weather', 'arguments': {'city': 'Paris'}}]")
        .await
        .expect("a legacy read");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].function.name, "get_weather");
    assert!(
        calls[0].function.arguments.contains("Paris"),
        "{}",
        calls[0].function.arguments
    );
}

/// The parts of the third kind, two served names each (the name rules of the legacy reasoning
/// parsers that alone detect a name): where no name is set, the table the part marks reads the
/// thought and hands the calls on unread (the variant kept for the table without its calls),
/// and the request is no fallback; under a reasoning name a table reads the thought for,
/// alone, the name's own table reads so, not the part's; a `passthrough` tool-call name alone
/// leaves unread what the part's table hands on already, by one kept variant that reads as it.
#[test]
fn a_part_of_the_third_kind_reads_the_thought_and_hands_the_calls_on_unread() {
    let cut = |table: Table| asked(table.shared(), true, false);
    let named = thought_read_alone(Table::DeepSeekV3.shared(), ThoughtStart::Inside);
    let read = |names: &ModelNames<'_>, model: &str| match decision(names, model) {
        Decision::Table(format) => format,
        Decision::Template(_) => panic!("a table reads {model}"),
    };
    let none = Names::default();
    let r1 = pair(None, Some("deepseek_r1"));
    let passthrough = pair(Some("passthrough"), None);
    for (model, table) in [
        ("glm45-flash", Table::Glm4),
        ("zai-org/GLM45-Air", Table::Glm4),
        ("glm47-plus", Table::Glm4),
        ("zai-org/GLM47", Table::Glm4),
        ("kimi-chat", Table::Kimi),
        ("moonshotai/Kimi-Instruct", Table::Kimi),
        ("mm-m2-chat", Table::MinimaxM2),
        ("org/MM-M2.5", Table::MinimaxM2),
        ("nemotron-nano-4b", Table::Qwen3Tagged),
        ("nvidia/Nemotron-Nano-9B-v2", Table::Qwen3Tagged),
        ("nemotron-super-49b", Table::Qwen3Tagged),
        ("nvidia/Nemotron-Super-v1.5", Table::Qwen3Tagged),
        ("nano-v3-chat", Table::Qwen3Tagged),
        ("org/Nano-V3-Reasoning", Table::Qwen3Tagged),
    ] {
        assert_eq!(table_for(model), None, "{model}");
        assert_eq!(
            table_for_name_part(model),
            Some(NamePart::Thought(table)),
            "{model}"
        );
        let unnamed = ModelNames::flagged(&none);
        assert!(Arc::ptr_eq(&read(&unnamed, model), &cut(table)), "{model}");
        assert!(
            matches!(
                reading(ParserChoice::Symphony, &unnamed, model, &templates()),
                Ok(Reading::Table(_, false))
            ),
            "{model}"
        );
        assert_eq!(
            table_label_read(&unnamed, model),
            telemetry::table_label(cut(table).name()),
            "{model}"
        );
        // The name in force reads the thought by its own table, not by the part's, and
        // begins as the legacy parser of the name began.
        for names in [ModelNames::labeled(r1.clone()), ModelNames::flagged(&r1)] {
            assert!(Arc::ptr_eq(&read(&names, model), &named), "{model}");
        }
        // `passthrough` as the tool-call name leaves the calls unread, which the part's table
        // without its calls does already: the variant of that variant reads as it, kept once.
        for names in [
            ModelNames::labeled(passthrough.clone()),
            ModelNames::flagged(&passthrough),
        ] {
            let left = read(&names, model);
            assert_eq!(*left, *cut(table), "{model}");
            assert!(Arc::ptr_eq(&left, &read(&names, model)), "{model}");
        }
    }
}

/// What the reader of each row of the matrix below gave for its four texts before the tables
/// read the legacy names, one letter a row in the order the walk goes: `a` + 12 for a thought
/// between the common tags told apart, + 6 for one the text begins in, + 2 for the rule's own
/// markers left in the content or + 4 for them told apart, + 1 for the text the rule's own legacy
/// parser reads as a thought. Taken by a run of the same walk on the release before this one.
const MAIN_THOUGHT_COLUMN: &str = "\
    annffttttttttffnnaaaaxxttaattaaffnnaattttttaaaaaaffffaaaaaaataaataaatcccfaaaaaaaaaaaaccccaaa\
    taaaaaaataaaacccfaaaaaaaaaaataaaaaaaattttttuuuuttttttttttttttttuuuftttttttatttauuuutttttttat\
    tttttttuuuftttttttattttttttttttttttttuuuuttttttttttttttttuuuftttttttatttauuuutttttttattttttt\
    tuuuftttttttattttttttttttttttttuuuuttttttttttttttttuuuftttttttatttauuuutttttttattttttttuuuft\
    ttttttattttttttttttttttttuuuuttttttttttttttttuuuftttttttatttauuuutttttttattttttttuuufttttttt\
    attttttttttttttttttuuuuttttttttttttttttuuuftttttttatttauuuutttttttattttttttuuuftttttttattttt\
    tttttttaaaaaaccccaaaaaaataaataaatffffaaaaaaaaaaaaccccaaataaaaaaataaaacccfaaaaaaaaaaataaaaaaa\
    attttttuuuuttttttttttttttttuuuftttttttatttauuuutttttttattttttttuuuftttttttattttttttttttttttt\
    tuuuuttttttttttttttttuuuftttttttatttauuuutttttttattttttttuuuftttttttattttttttttttaaaaaacccca\
    aaaaaataaataaatcccfaaaaaaaaaaaaccccaaataaaaaaataaaacccfaaaaaaaaaaataaaaaaaaaaaaaaccccaaaaaaa\
    taaataaatcccfaaaaaaaaaaaaccccaaataaaaaaataaaacccfaaaaaaaaaaataaaaaaaaaaaaaaccccaaaaaaataaata\
    aatcccfaaaaaaaaaaaaccccaaataaaaaaataaaacccfaaaaaaaaaaataaaaaaaaaaaaaaccccaaaaaaataaataaatccc\
    faaaaaaaaaaaaccccaaataaaaaaataaaacccfaaaaaaaaaaataaaaaaaattttttuuuuttttttttttttttttuuufttttt\
    ttatttauuuutttttttattttttttuuuftttttttattttttttttttaaaaaaccccaaaaaaataaataaatcccfaaaaaaaaaaa\
    accccaaataaaaaaataaaacccfaaaaaaaaaaataaaaaaaattttttuuuuttttttttttttttttuuuftttttttatttauuuut\
    ttttttattttttttuuuftttttttattttttttttttaaaaaaccccaaaaaaataaataaatcccfaaaaaaaaaaaaccccaaataaa\
    aaaataaaaffffaaaaaaaaaaataaaaaaaaaaaaaaccccaaaaaaataaataaatcccfaaaaaaaaaaaaccccaaataaaaaaata\
    aaacccfaaaaaaaaaaataaaaaaaattttttuuuuttttttttttttttttuuuftttttttatttauuuutttttttattttttttuuu\
    ftttttttattttttttttttaannnnffffttttnnntnnntnnntffffnnnnnnnaaaaaffffnnntaaaattttttttffffnnnna\
    aaannntttttttttaannnnffffttttnnntnnntnnntffffnnnnnnnaaaaaffffnnntaaaattttttttffffnnnnaaaannn\
    tttttttttttttttuuuuttttttttttttttttuuuftttttttatttauuuutttttttattttttttuuuftttttttattttttttt\
    tttttttttuuuuttttttttttttttttuuuftttttttatttauuuutttttttattttttttuuuftttttttattttttttttttttt\
    tttuuuuttttttttttttttttuuuftttttttatttauuuutttttttattttttttuuuftttttttattttttttttttaannnnfff\
    fttttnnntnnntnnntffffnnnnnnnaaaaaffffnnntaaaattttttttffffnnnnaaaannntttttttttaannnnffffttttn\
    nntnnntnnntffffnnnnnnnaaaaaffffnnntaaaattttttttffffnnnnaaaannnttttttttttttuuttttttttuftttata\
    uutttattttufttaattttttaaaaaaffffaaaaaaataaataaatcccfaaaaaaaaaaaaccccaaataaaaaaataaaacccfaaaa\
    aaaaaaataaaaaaaattttttuuuuttttttttttttttttuuuftttttttatttauuuutttttttattttttttuuuftttttttatt\
    ttttttttttttttttuuuuttttttttttttttttuuuftttttttatttauuuutttttttattttttttuuuftttttttatttttttt\
    ttttttttttuuuuttttttttttttttttuuuftttttttatttauuuutttttttattttttttuuuftttttttatttttttttttttt\
    ttttuuuuttttttttttttttttuuuftttttttatttauuuutttttttattttttttuuuftttttttattttttttttttttttttuu\
    uuttttttttttttttttuuuftttttttatttauuuutttttttattttttttuuuftttttttattttttttttttaaaaaaccccaaaa\
    aaataaataaatffffaaaaaaaaaaaaccccaaataaaaaaataaaacccfaaaaaaaaaaataaaaaaaattttttuuuutttttttttt\
    ttttttuuuftttttttatttauuuutttttttattttttttuuuftttttttattttttttttttttttttuuuutttttttttttttttt\
    uuuftttttttatttauuuutttttttattttttttuuuftttttttattttttttttttaaaaaaccccaaaaaaataaataaatcccfaa\
    aaaaaaaaaaccccaaataaaaaaataaaacccfaaaaaaaaaaataaaaaaaaaaaaaaccccaaaaaaataaataaatcccfaaaaaaaa\
    aaaaccccaaataaaaaaataaaacccfaaaaaaaaaaataaaaaaaaaaaaaaccccaaaaaaataaataaatcccfaaaaaaaaaaaacc\
    ccaaataaaaaaataaaacccfaaaaaaaaaaataaaaaaaaaaaaaaccccaaaaaaataaataaatcccfaaaaaaaaaaaaccccaaat\
    aaaaaaataaaacccfaaaaaaaaaaataaaaaaaattttttuuuuttttttttttttttttuuuftttttttatttauuuutttttttatt\
    ttttttuuuftttttttattttttttttttaaaaaaccccaaaaaaataaataaatcccfaaaaaaaaaaaaccccaaataaaaaaataaaa\
    cccfaaaaaaaaaaataaaaaaaattttttuuuuttttttttttttttttuuuftttttttatttauuuutttttttattttttttuuuftt\
    tttttattttttttttttaaaaaaccccaaaaaaataaataaatcccfaaaaaaaaaaaaccccaaataaaaaaataaaaffffaaaaaaaa\
    aaataaaaaaaaaaaaaaccccaaaaaaataaataaatcccfaaaaaaaaaaaaccccaaataaaaaaataaaacccfaaaaaaaaaaataa\
    aaaaaattttttuuuuttttttttttttttttuuuftttttttatttauuuutttttttattttttttuuuftttttttatttttttttttt\
    nnnnnnffffttttnnntnnntnnntffffnnnnnnnaaaaaffffnnntaaaattttttttffffnnnnaaaannntttttttttnnnnnn\
    ffffttttnnntnnntnnntffffnnnnnnnaaaaaffffnnntaaaattttttttffffnnnnaaaannntttttttttttttttuuuutt\
    ttttttttttttttuuuftttttttatttauuuutttttttattttttttuuuftttttttattttttttttttttttttuuuutttttttt\
    ttttttttuuuftttttttatttauuuutttttttattttttttuuuftttttttattttttttttttttttttuuuutttttttttttttt\
    ttuuuftttttttatttauuuutttttttattttttttuuuftttttttattttttttttttnnnnnnffffttttnnntnnntnnntffff\
    nnnnnnnaaaaaffffnnntaaaattttttttffffnnnnaaaannntttttttttnnnnnnffffttttnnntnnntnnntffffnnnnnn\
    naaaaaffffnnntaaaattttttttffffnnnnaaaannntttttttttannffttttttttffnnaaaaxxttaattaaffnnaattttt\
    taaaaaaffffaaaaaaataaataaatcccfaaaaaaaaaaaaccccaaataaaaaaataaaacccfaaaaaaaaaaataaaaaaaattttt\
    tuuuuttttttttttttttttuuuftttttttatttauuuutttttttattttttttuuuftttttttattttttttttttttttttuuuut\
    tttttttttttttttuuuftttttttatttauuuutttttttattttttttuuuftttttttattttttttttttttttttuuuuttttttt\
    tttttttttuuuftttttttatttauuuutttttttattttttttuuuftttttttattttttttttttttttttuuuuttttttttttttt\
    tttuuuftttttttatttauuuutttttttattttttttuuuftttttttattttttttttttttttttuuuuttttttttttttttttuuu\
    ftttttttatttauuuutttttttattttttttuuuftttttttattttttttttttaaaaaaccccaaaaaaataaataaatffffaaaaa\
    aaaaaaaccccaaataaaaaaataaaacccfaaaaaaaaaaataaaaaaaattttttuuuuttttttttttttttttuuuftttttttattt\
    auuuutttttttattttttttuuuftttttttattttttttttttttttttuuuuttttttttttttttttuuuftttttttatttauuuut\
    ttttttattttttttuuuftttttttattttttttttttaaaaaaccccaaaaaaataaataaatcccfaaaaaaaaaaaaccccaaataaa\
    aaaataaaacccfaaaaaaaaaaataaaaaaaaaaaaaaccccaaaaaaataaataaatcccfaaaaaaaaaaaaccccaaataaaaaaata\
    aaacccfaaaaaaaaaaataaaaaaaaaaaaaaccccaaaaaaataaataaatcccfaaaaaaaaaaaaccccaaataaaaaaataaaaccc\
    faaaaaaaaaaataaaaaaaaaaaaaaccccaaaaaaataaataaatcccfaaaaaaaaaaaaccccaaataaaaaaataaaacccfaaaaa\
    aaaaaataaaaaaaattttttuuuuttttttttttttttttuuuftttttttatttauuuutttttttattttttttuuuftttttttattt\
    tttttttttaaaaaaccccaaaaaaataaataaatcccfaaaaaaaaaaaaccccaaataaaaaaataaaacccfaaaaaaaaaaataaaaa\
    aaattttttuuuuttttttttttttttttuuuftttttttatttauuuutttttttattttttttuuuftttttttattttttttttttaaa\
    aaaccccaaaaaaataaataaatcccfaaaaaaaaaaaaccccaaataaaaaaataaaaffffaaaaaaaaaaataaaaaaaaaaaaaaccc\
    caaaaaaataaataaatcccfaaaaaaaaaaaaccccaaataaaaaaataaaacccfaaaaaaaaaaataaaaaaaattttttuuuuttttt\
    tttttttttttuuuftttttttatttauuuutttttttattttttttuuuftttttttattttttttttttaannnnffffttttnnntnnn\
    tnnntffffnnnnnnnaaaaaffffnnntaaaattttttttffffnnnnaaaannntttttttttaannnnffffttttnnntnnntnnntf\
    fffnnnnnnnaaaaaffffnnntaaaattttttttffffnnnnaaaannntttttttttttttttuuuuttttttttttttttttuuufttt\
    ttttatttauuuutttttttattttttttuuuftttttttattttttttttttttttttuuuuttttttttttttttttuuuftttttttat\
    ttauuuutttttttattttttttuuuftttttttattttttttttttttttttuuuuttttttttttttttttuuuftttttttatttauuu\
    utttttttattttttttuuuftttttttattttttttttttaannnnffffttttnnntnnntnnntffffnnnnnnnaaaaaffffnnnta\
    aaattttttttffffnnnnaaaannntttttttttaannnnffffttttnnntnnntnnntffffnnnnnnnaaaaaffffnnntaaaattt\
    tttttffffnnnnaaaannntttttttttnnnffttttttttffnnaaaaxxttaattaaffnnaattttttaaaaaaffffaaaaaaataa\
    ataaatcccfaaaaaaaaaaaaccccaaataaaaaaataaaacccfaaaaaaaaaaataaaaaaaattttttuuuutttttttttttttttt\
    uuuftttttttatttauuuutttttttattttttttuuuftttttttattttttttttttttttttuuuuttttttttttttttttuuuftt\
    tttttatttauuuutttttttattttttttuuuftttttttattttttttttttttttttuuuuttttttttttttttttuuufttttttta\
    tttauuuutttttttattttttttuuuftttttttattttttttttttttttttuuuuttttttttttttttttuuuftttttttatttauu\
    uutttttttattttttttuuuftttttttattttttttttttttttttuuuuttttttttttttttttuuuftttttttatttauuuutttt\
    tttattttttttuuuftttttttattttttttttttaaaaaaccccaaaaaaataaataaatffffaaaaaaaaaaaaccccaaataaaaaa\
    ataaaacccfaaaaaaaaaaataaaaaaaattttttuuuuttttttttttttttttuuuftttttttatttauuuutttttttatttttttt\
    uuuftttttttattttttttttttttttttuuuuttttttttttttttttuuuftttttttatttauuuutttttttattttttttuuuftt\
    tttttattttttttttttaaaaaaccccaaaaaaataaataaatcccfaaaaaaaaaaaaccccaaataaaaaaataaaacccfaaaaaaaa\
    aaataaaaaaaaaaaaaaccccaaaaaaataaataaatcccfaaaaaaaaaaaaccccaaataaaaaaataaaacccfaaaaaaaaaaataa\
    aaaaaaaaaaaaccccaaaaaaataaataaatcccfaaaaaaaaaaaaccccaaataaaaaaataaaacccfaaaaaaaaaaataaaaaaaa\
    aaaaaaccccaaaaaaataaataaatcccfaaaaaaaaaaaaccccaaataaaaaaataaaacccfaaaaaaaaaaataaaaaaaatttttt\
    uuuuttttttttttttttttuuuftttttttatttauuuutttttttattttttttuuuftttttttattttttttttttaaaaaaccccaa\
    aaaaataaataaatcccfaaaaaaaaaaaaccccaaataaaaaaataaaacccfaaaaaaaaaaataaaaaaaattttttuuuutttttttt\
    ttttttttuuuftttttttatttauuuutttttttattttttttuuuftttttttattttttttttttaaaaaaccccaaaaaaataaataa\
    atcccfaaaaaaaaaaaaccccaaataaaaaaataaaaffffaaaaaaaaaaataaaaaaaaaaaaaaccccaaaaaaataaataaatcccf\
    aaaaaaaaaaaaccccaaataaaaaaataaaacccfaaaaaaaaaaataaaaaaaattttttuuuuttttttttttttttttuuuftttttt\
    tatttauuuutttttttattttttttuuuftttttttattttttttttttnnnnnnffffttttnnntnnntnnntffffnnnnnnnaaaaa\
    ffffnnntaaaattttttttffffnnnnaaaannntttttttttnnnnnnffffttttnnntnnntnnntffffnnnnnnnaaaaaffffnn\
    ntaaaattttttttffffnnnnaaaannntttttttttttttttuuuuttttttttttttttttuuuftttttttatttauuuuttttttta\
    ttttttttuuuftttttttattttttttttttttttttuuuuttttttttttttttttuuuftttttttatttauuuutttttttatttttt\
    ttuuuftttttttattttttttttttttttttuuuuttttttttttttttttuuuftttttttatttauuuutttttttattttttttuuuf\
    tttttttattttttttttttnnnnnnffffttttnnntnnntnnntffffnnnnnnnaaaaaffffnnntaaaattttttttffffnnnnaa\
    aannntttttttttnnnnnnffffttttnnntnnntnnntffffnnnnnnnaaaaaffffnnntaaaattttttttffffnnnnaaaannnt\
    ttttttttaffnntnnnnnnnttnnnnntnaaftfftttffffnnnnaaffnntnnnnnnnttnnnnntnaaftfftttffffnnnnaaffn\
    ntnnnnnnnttnnnnntnaaftfftttffffnnnnaaffnntnnnnnnnttnnnnntnaaftfftttffffnnnnaaffnntnnnnnnnttn\
    nnnntnaaftfftttffffnnnnaaffnntnnnnnnnttnnnnntnaaftfftttffffnnnnanffnntnnnnnnnttnnnnnnnnnnnnn\
    nnnnnnnnnnnnnffnntnnnnnnnttnnnnnnnnnnnnnnnnnnnnnnnnnnffnntnnnnnnnttnnnnnnnnnnnnnnnnnnnnnnnnn\
    nffnntnnnnnnnttnnnnnnnnnnnnnnnnnnnnnnnnnnffnntnnnnnnnttnnnnnnnnnnnnnnnnnnnnnnnnnnffnntnnnnnn\
    nttnnnnntnaaftfftttffffnnnnnaffnntnnnnnnnttnnnnntnaaftfftttffffnnnnaaffnntnnnnnnnttnnnnntnaa\
    ftfftttffffnnnnaaffnntnnnnnnnttnnnnntnaaftfftttffffnnnnaaffnntnnnnnnnttnnnnntnaaftfftttffffn\
    nnnaaffnntnnnnnnnttnnnnntnaaftfftttffffnnnnaaffnntnnnnnnnttnnnnntnaaftfftttffffnnnnaaffnntnn\
    nnnnnttnnnnntnaaftfftttffffnnnnanffnntnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnaffnntnnnnnnnttnnnnn\
    tnaaftfftttffffnnnnanffnntnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnffnntnnnnnnnnnnnnnnnnnnnnnnnnnn\
    nnnnnnnnnffnntnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnffnntnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnaffn\
    ntnnnnnnnttnnnnntnaaftfftttffffnnnnaaffnntnnnnnnnttnnnnntnaaftfftttffffnnnnaaffnntnnnnnnnttn\
    nnnntnaaftfftttffffnnnnaaffnntnnnnnnnttnnnnntnaaftfftttffffnnnnanffnntnnnnnnnttnnnnnnnnnnnnn\
    nnnnnnnnnnnnaffnntnnnnnnnttnnnnntnaaftfftttffffnnnnaaffnntnnnnnnnttnnnnntnaaftfftttffffnnnna\
    tffnntnnnnnnnttnnnnntnaaftttttttttttttttaffnntnnnnnnnttnnnnntnaaftfftttffffnnnnafffnntnnnnnn\
    nttnnnnntnaaffffffffffffffffnffnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnaffnntnnnnnnnttnnnnntnaa\
    aaaaaaaaaaaaaaaaaffnntnnnnnnnttnnnnntnaaaaaaaaaaaaaaaaaaaffnntnnnnnnnttnnnnntnaaftfftttffffn\
    nnnatffnntnnnnnnnttnnnnntnaaftffttttttttttttfffnntnnnnnnnttnnnnntnaaftfffffffffffffffffnntnn\
    nnnnnttnnnnntnaaftfffffffffffffffffnntnnnnnnnttnnnnntnaaftfftttffffffffffffnntnnnnnnnttnnnnn\
    tnaaftfftttffffffffffffnntnnnnnnnttnnnnntnaaftfftttffffffffffffnntnnnnnnnttnnnnntnaaftfftttf\
    fffffffffffnntnnnnnnnttnnnnntnaaftfftttffffffffffffnntnnnnnnnttnnnnntnaaftfftttfffffffffaffn\
    ntnnnnnnnttnnnnntnaaftfftttffffnnnnaaffnntnnnnnnnttnnnnntnaaftfftttffffnnnnaffffffffffffffff\
    ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffaffnntnnnnnnnttnnnnntnaaftff\
    tttffffnnnnaffnntnnnnnnnttnnnnntnaaftfftttffffnnnnannnaaaaatfffaaannaaa\
";

/// The rows of [`MAIN_THOUGHT_COLUMN`] that read the thought otherwise than the legacy parsers
/// did, counted by the kind of the row (`N` names, `P` parts of a served name, `X` the interim
/// lines) and by its letter before and now. A letter adds 12 for the thought between the
/// common tags, 6 for the text that begins in a thought, 2 or 4 for the rule's own markers
/// (left in the content, told apart) and 1 for the text the rule's own legacy parser reads as
/// a thought:
/// - `n->t` and `t->n`: the text that begins in a thought, read with no prompt, and no other
///   text: a table takes a closer with nothing open as the end of a thought (`n->t`), and the
///   thought of a rule whose legacy parser began inside it begins outside (`t->n`);
/// - `n->a`: the table of `hy_v4` reads no common tags;
/// - `t->a`: the reasoning name `minimax` reads by the table of its newer line, where the
///   legacy rule read the common tags;
/// - `f->r` and `f->x`: the table of `kimi` reads the common tags beside its own markers;
/// - `a->t`: `passthrough` in the labels beside a reasoning name of the flags over a model
///   the registry knows;
/// - `f->u`: `passthrough` beside a reasoning name over a model the registry knows.
const MOVED: &[(&str, usize)] = &[
    ("N a->t", 2),
    ("N f->r", 48),
    ("N f->u", 10),
    ("N f->x", 12),
    ("N n->a", 47),
    ("N n->t", 70),
    ("N t->a", 60),
    ("N t->n", 174),
    ("P f->r", 53),
    ("P f->x", 1),
    ("P n->a", 140),
    ("P n->t", 558),
    ("P t->n", 240),
    ("X n->a", 2),
    ("X n->t", 1),
];

/// One reader reads a model where two stood, so the pairs are walked as a matrix: every legacy
/// tool-call name beside every legacy reasoning name (and each alone, and none), in the flags
/// (FF), in the labels (LL) and across the two sources (LF: the tool-call name in the labels;
/// FL: in the flags), over four served names; every tool part beside every thought part of a
/// served name; and the served names of the interim lines. Each row reads the thought as
/// before the tables read these names ([`MAIN_THOUGHT_COLUMN`]): told apart where the legacy
/// parsers told it apart, left in the content where they left it, for a thought between the
/// common tags, one the text begins in, one between the rule's own markers, and the text the
/// rule's own legacy parser reads as a thought. The rows that read otherwise are [`MOVED`]'s.
#[test]
fn every_pair_of_legacy_names_and_parts_reads_the_thought_as_the_legacy_parsers_did() {
    use std::collections::BTreeMap;

    use reasoning_parser::ParserFactory as ReasoningFactory;
    use symphony::{adapt, Declared, Engine, EngineFinish, Events, Input, Parser as _};
    use tool_parser::ParserFactory as ToolFactory;

    use crate::routers::{common::snapshot::WorkerRegistry, grpc::utils::create_reasoning_parser};

    // The starred stems of the legacy tool registry and the ordered rules of the legacy
    // reasoning registry, lowercased: the first rule a name holds reads the thought.
    const TOOL_PARTS: &[&str] = &[
        "gpt-4",
        "gpt-3.5",
        "gpt-4o",
        "claude-",
        "mistral-",
        "mixtral-",
        "qwen3.5",
        "qwen3.6",
        "qwen3.8",
        "qwen3-coder",
        "qwen",
        "nemotron-3",
        "llama-4",
        "meta-llama-4",
        "llama-3.2",
        "meta-llama-3.2",
        "llama-",
        "meta-llama-",
        "deepseek-v3",
        "deepseek-v3.1",
        "deepseek-v3.2",
        "deepseek-v4",
        "deepseek-v4.1",
        "deepseek_v41",
        "deepseek-v41",
        "deepseek-",
        "glm-4.5",
        "glm-4.6",
        "glm-4.7",
        "glm-5",
        "glm-",
        "sarashina",
        "step3",
        "step-3",
        "kimi-k2",
        "hy4",
        "kimi-k3",
        "kimi_k3",
        "inkling",
        "minimax",
        "minimax-m3",
        "mm-m3",
        "command-r",
        "command-r-plus",
        "command-a",
        "c4ai-command",
        "cohere",
        "cohereforai",
        "gemini-",
        "palm-",
        "gemma-4",
        "gemma4",
        "gemma-",
    ];
    const THOUGHT_PARTS: &[(&str, &str)] = &[
        ("gemma-4", "gemma4"),
        ("gemma4", "gemma4"),
        ("hy4", "hy_v4"),
        ("hy_v4", "hy_v4"),
        ("deepseek-r1", "deepseek_r1"),
        ("deepseek-v4.1", "deepseek_v41"),
        ("deepseek_v41", "deepseek_v41"),
        ("deepseek-v41", "deepseek_v41"),
        ("deepseek-v4", "deepseek_v4"),
        ("deepseek_v4", "deepseek_v4"),
        ("deepseek-v3.1", "deepseek_v31"),
        ("deepseek-v3-1", "deepseek_v31"),
        ("qwen3-thinking", "qwen3_thinking"),
        ("qwen-thinking", "qwen3_thinking"),
        ("qwen3", "qwen3"),
        ("qwen", "qwen3"),
        ("glm45", "glm45"),
        ("glm47", "glm45"),
        ("glm-5", "glm45"),
        ("kimi-k2-thinking", "kimi_thinking"),
        ("kimi-k2.5", "kimi_k25"),
        ("kimi-k3", "kimi_k3"),
        ("kimi_k3", "kimi_k3"),
        ("kimi", "kimi"),
        ("step3", "step3"),
        ("minimax-m3", "minimax_m3"),
        ("mm-m3", "minimax_m3"),
        ("minimax", "minimax"),
        ("minimax-m2", "minimax"),
        ("mm-m2", "minimax"),
        ("command-r", "cohere_cmd"),
        ("command-a", "cohere_cmd"),
        ("c4ai-command", "cohere_cmd"),
        ("cohere", "cohere_cmd"),
        ("nemotron-nano", "nano_v3"),
        ("nemotron-super", "nano_v3"),
        ("nano-v3", "nano_v3"),
        ("nemotron-3", "nano_v3"),
        ("inkling", "inkling"),
    ];
    const TAGS: &str = "<think>alpha</think>beta";
    const OPEN: &str = "alpha</think>beta";
    const OWN: [(&str, &str); 4] = [
        ("gemma4", "<|channel>thought\nalpha<channel|>beta"),
        (
            "kimi",
            "\u{25c1}think\u{25b7}alpha\u{25c1}/think\u{25b7}beta",
        ),
        ("minimax_m3", "<mm:think>alpha</mm:think>beta"),
        ("cohere_cmd", "<|START_THINKING|>alpha<|END_THINKING|>beta"),
    ];
    const UNLISTED: &str = "acme/unlisted-model";

    fn own_text(rule: &str) -> Option<&'static str> {
        OWN.iter()
            .find(|(name, _)| *name == rule)
            .map(|(_, text)| *text)
    }

    // Whether a table tells the thought of a text apart, fed whole behind what a request with
    // its thinking switch off replays: the prompt guessed for the text, seeded as a request
    // seeds its reader, so a table that takes its start from the switch begins outside.
    fn by_table(format: &Arc<Format>, text: &str) -> bool {
        let prompt = format.seed(&format.unprompted(text), || false).to_owned();
        let mut engine = Engine::shared(Arc::clone(format), Declared::default());
        let mut events = Events::new();
        if !prompt.is_empty() {
            let replay = Input::Prompt {
                token_ids: &[],
                text: &prompt,
            };
            engine
                .feed(replay, &mut events)
                .expect("the prompt is replayed");
        }
        let delta = Input::Delta {
            token_ids: &[],
            text,
            spans: &[],
        };
        engine.feed(delta, &mut events).expect("the text is read");
        let end = Input::End {
            finish: EngineFinish::Stop,
        };
        engine.feed(end, &mut events).expect("the turn ends");
        let message = adapt::chat::message(0, &events).message;
        message
            .reasoning_content
            .unwrap_or_default()
            .contains("alpha")
    }

    // Whether a legacy reasoning parser tells it apart (a fresh parser a text).
    fn by_legacy(factory: &ReasoningFactory, name: Option<&str>, model: &str, text: &str) -> bool {
        create_reasoning_parser(factory, name, model).is_some_and(|mut parser| {
            let read = parser
                .detect_and_parse_reasoning(text)
                .expect("the text is read");
            read.reasoning_text.contains("alpha")
        })
    }

    fn rule_of_model(model: &str) -> Option<&'static str> {
        let lower = model.to_lowercase();
        THOUGHT_PARTS
            .iter()
            .find(|(part, _)| lower.contains(part))
            .map(|(_, rule)| *rule)
    }

    let tools = ToolFactory::new();
    let reasoning = ReasoningFactory::new();
    // The text a rule's own legacy parser reads as a thought: its own markers, else the tags,
    // else the text that begins in the thought.
    let natural = |rule: Option<&str>| -> &'static str {
        let Some(rule) = rule.filter(|rule| *rule != "passthrough") else {
            return TAGS;
        };
        let reads = |text: &str| by_legacy(&reasoning, Some(rule), UNLISTED, text);
        match own_text(rule) {
            Some(text) if reads(text) => text,
            _ if reads(TAGS) || !reads(OPEN) => TAGS,
            _ => OPEN,
        }
    };
    // One row: the letter of [`MAIN_THOUGHT_COLUMN`], as this tree reads the row.
    let letter =
        |model: &str, ft: Option<&str>, fr: Option<&str>, lt: Option<&str>, lr: Option<&str>| {
            let labels = pair(lt, lr);
            for names in [&pair(ft, fr), &labels] {
                check_names(
                    ParserChoice::Symphony,
                    names,
                    Some(&tools),
                    Some(&reasoning),
                )
                .expect("the names are accepted");
            }
            let resolver = ParserResolver::new(
                Arc::new(WorkerRegistry::new()),
                ft.map(str::to_string),
                fr.map(str::to_string),
                &tools,
                &reasoning,
            );
            let names = resolver.names_of(labels);
            let in_force = lr
                .or(fr)
                .filter(|name| reasoning.registry().has_parser(name));
            let rule = in_force.or_else(|| rule_of_model(model));
            let texts = [
                Some(TAGS),
                Some(OPEN),
                rule.and_then(own_text),
                Some(natural(rule)),
            ];
            let told: Vec<Option<bool>> = match decision(&names, model) {
                Decision::Template(_) => panic!("no row names the template"),
                Decision::Table(format) => {
                    let unread = thought_left_unread(&names);
                    let read = |text| !unread && by_table(&format, text);
                    texts.iter().map(|text| text.map(read)).collect()
                }
            };
            let bit = |cell: Option<bool>| u8::from(cell == Some(true));
            let own = told[2].map_or(0, |told| 1 + u8::from(told));
            char::from(b'a' + 12 * bit(told[0]) + 6 * bit(told[1]) + 2 * own + bit(told[3]))
        };

    let mut rows: Vec<(String, String)> = Vec::new();
    let mut row = |section: &str,
                   model: &str,
                   ft: Option<&str>,
                   fr: Option<&str>,
                   lt: Option<&str>,
                   lr: Option<&str>| {
        let word = |name: Option<&str>| name.unwrap_or("-").to_owned();
        let names = [ft, fr, lt, lr].map(word).join(" ");
        rows.push((
            format!("{section} {model} {names}"),
            letter(model, ft, fr, lt, lr).to_string(),
        ));
    };
    let named = |mut names: Vec<String>| -> Vec<Option<String>> {
        names.sort();
        std::iter::once(None)
            .chain(names.into_iter().map(Some))
            .collect()
    };
    let tool_names = named(tools.list_parsers());
    let thought_names = named(reasoning.list_parsers());
    assert_eq!((tool_names.len(), thought_names.len()), (27, 22));
    for model in [
        UNLISTED,
        "Qwen/Qwen3-8B",
        "acme/mistral-x-it",
        "acme/qwen-x-it",
    ] {
        for tool in &tool_names {
            for thought in &thought_names {
                let (t, r) = (tool.as_deref(), thought.as_deref());
                match (t, r) {
                    (None, None) => row("N:--", model, None, None, None, None),
                    (Some(_), Some(_)) => {
                        row("N:FF", model, t, r, None, None);
                        row("N:LL", model, None, None, t, r);
                        row("N:LF", model, None, r, t, None);
                        row("N:FL", model, t, None, None, r);
                    }
                    _ => {
                        row("N:FF", model, t, r, None, None);
                        row("N:LL", model, None, None, t, r);
                    }
                }
            }
        }
    }
    for tool in TOOL_PARTS {
        row(
            &format!("P:{tool}+-"),
            &format!("acme/{tool}x-it"),
            None,
            None,
            None,
            None,
        );
        for (thought, _) in THOUGHT_PARTS {
            let model = format!("acme/{tool}x-{thought}-it");
            row(
                &format!("P:{tool}+{thought}"),
                &model,
                None,
                None,
                None,
                None,
            );
        }
    }
    for (thought, _) in THOUGHT_PARTS {
        row(
            &format!("P:-+{thought}"),
            &format!("acme/x-{thought}-it"),
            None,
            None,
            None,
            None,
        );
    }
    for model in [
        "hy_v4",
        "acme/hy_v4-tune",
        "acme/DeepSeek_V4_flash",
        "acme/glm-4.6-awq",
        "acme/step-3-x",
        "acme/deepseek-v3-x",
        "acme/deepseek-v3.2-x",
        "acme/deepseek-chat",
        "acme/deepseek-r1-x",
        "acme/llama-cohere",
        "acme/gpt-4o-cohere",
        "acme/gemma-cohere",
        "acme/gpt-3.5-inkling",
        "acme/claude-inkling",
        "acme/gemini-inkling",
        "acme/mistral-nemotron-nano-x",
        "acme/llama-4-nemotron-super-x",
        "acme/Llama-4-Scout",
        "acme/Mistral-7B-Instruct",
        "acme/Mixtral-8x7B",
    ] {
        row("X", model, None, None, None, None);
    }
    assert_eq!(rows.len(), MAIN_THOUGHT_COLUMN.len());
    let mut moved: BTreeMap<String, (usize, Vec<String>)> = BTreeMap::new();
    for ((row, now), main) in rows.iter().zip(MAIN_THOUGHT_COLUMN.chars()) {
        if *now != main.to_string() {
            let section = row.split(' ').next().unwrap_or_default();
            let kind = section.split(':').next().unwrap_or_default();
            let group = moved.entry(format!("{kind} {main}->{now}")).or_default();
            group.0 += 1;
            group.1.push(row.clone());
        }
    }
    let counted: Vec<(&str, usize)> = moved
        .iter()
        .map(|(group, (count, _))| (group.as_str(), *count))
        .collect();
    let told: Vec<String> = moved
        .iter()
        .map(|(group, (count, rows))| format!("{group}: {count} rows\n  {}", rows.join("\n  ")))
        .collect();
    assert_eq!(
        counted,
        MOVED,
        "rows that read the thought otherwise:\n{}",
        told.join("\n")
    );
}

/// The table one source's parser names select by a name a table answers to: the tool-call
/// name's, else the reasoning name's when no tool-call name is set.
fn named_table(names: &Names) -> Option<Table> {
    names
        .tool
        .as_deref()
        .or(names.reasoning.as_deref())
        .and_then(answering_to)
}

/// A legacy reasoning name that a table reads the thought alone for, beside a `passthrough`
/// tool-call name over a listed model or alone over a served name nothing else reads, reads
/// every output as the name's legacy reasoning parser read it, which took no prompt: under
/// `step3`, `deepseek_r1` and `qwen3_thinking` the output begins inside the thought whatever
/// the request's thinking switch says; under `base`, `glm45` and `nano_v3` it begins outside
/// unless the switch marks the thought as begun, and a close with no opener is then content
/// as written; an opener the output writes inside its thought is not kept in the thought.
/// No text of the prompt decides it: a conversation that quotes the opener in an earlier
/// message, a prompt that ends on the opener and one that holds none read alike.
#[test]
fn a_reasoning_name_read_alone_begins_as_its_legacy_parser_did_whatever_the_prompt_holds() {
    use symphony::{adapt, Declared, Engine, EngineFinish, Events, Input, Parser as _};

    let listed = "meta-llama/Llama-4-Scout-17B-16E-Instruct";
    assert_eq!(table_for(listed), Some(Table::Llama4));
    let unlisted = "acme/own-model-7";
    assert_eq!(table_for(unlisted), None);
    let table_of = |tool: Option<&str>, reasoning: &str, model: &str| {
        let flags = pair(tool, Some(reasoning));
        let names = ModelNames {
            labels: Names::default(),
            flags: &flags,
            by_alias: &[],
        };
        match decision(&names, model) {
            Decision::Table(format) => format,
            Decision::Template(_) => panic!("a table reads {model}"),
        }
    };
    let prompts = [
        // Its first user message quotes an opener; the turn opens no thought.
        "<|begin_of_text|><|header_start|>user<|header_end|>\n\nWhat does <think> do?<|eot|>\
         <|header_start|>assistant<|header_end|>\n\n",
        // The template ends the prompt on the opener.
        "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n",
        // No opener at all.
        "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n",
    ];
    let read = |format: &Arc<Format>, prompt: &str, marked: bool, text: &str| {
        let mut engine = Engine::shared(Arc::clone(format), Declared::default());
        let mut events = Events::new();
        let seed = Input::Prompt {
            token_ids: &[],
            text: format.seed(prompt, || marked),
        };
        engine
            .feed(seed, &mut events)
            .expect("the seed is replayed");
        let delta = Input::Delta {
            token_ids: &[],
            text,
            spans: &[],
        };
        engine.feed(delta, &mut events).expect("the text is read");
        let end = Input::End {
            finish: EngineFinish::Stop,
        };
        engine.feed(end, &mut events).expect("the turn ends");
        let message = adapt::chat::message(0, &events).message;
        (
            message.reasoning_content.unwrap_or_default(),
            message.content.unwrap_or_default(),
        )
    };
    let told = |thought: &str, answer: &str| (thought.to_owned(), answer.to_owned());
    // The rows of the legacy reasoning parsers: (the name, whether it begins inside its
    // thought whatever the switch says).
    let names = [
        ("step3", true),
        ("deepseek_r1", true),
        ("qwen3_thinking", true),
        ("base", false),
        ("glm45", false),
        ("nano_v3", false),
    ];
    let mut wrong = Vec::new();
    for (reasoning, inside) in names {
        for (tool, model) in [(Some("passthrough"), listed), (None, unlisted)] {
            let format = table_of(tool, reasoning, model);
            for marked in [false, true] {
                let rows = if inside || marked {
                    [
                        ("answer", told("answer", "")),
                        ("<think>plan</think>answer", told("plan", "answer")),
                        ("plan</think>answer", told("plan", "answer")),
                    ]
                } else {
                    [
                        ("answer", told("", "answer")),
                        ("<think>plan</think>answer", told("plan", "answer")),
                        ("plan</think>answer", told("", "plan</think>answer")),
                    ]
                };
                for (text, reads) in rows {
                    for (at, prompt) in prompts.iter().enumerate() {
                        let read = read(&format, prompt, marked, text);
                        if read != reads {
                            wrong.push(format!(
                                "{reasoning} over {model}, marked {marked}, prompt {at}, \
                                 {text:?}: {read:?}, the legacy parser read {reads:?}"
                            ));
                        }
                    }
                }
            }
            // The prompt's text decides nothing, and the request's switch alone decides for
            // a name whose parser began outside the thought.
            for prompt in prompts {
                assert_eq!(format.replay(prompt), "", "{reasoning} over {model}");
                assert_eq!(format.reasoning_open(prompt), inside, "{reasoning}");
                // One replay for the thought and the answer says the same.
                assert_eq!(
                    format.left_inside(prompt),
                    inside.then_some(Emits::Reasoning),
                    "{reasoning}"
                );
                assert_eq!(format.thought_is_by_prompt_alone(), inside, "{reasoning}");
                assert!(!format.thought_closed(prompt), "{reasoning} over {model}");
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A reasoning name a table reads the thought for, alone, over a served name with a part that
/// marks a table whole: the pair (the part's table reads the calls, the name's thought is
/// laid on it) tells a prompt that opened the answer as the part's table alone tells it, so
/// the tag of a JSON answer takes the same region under both. Asked as a request with a JSON
/// answer asks it, over a prompt that opened the answer, one that opened the thought of the
/// part's table, and one that opened neither.
#[test]
fn a_pair_under_a_reasoning_name_tells_an_opened_answer_as_the_parts_table_alone() {
    let served = "acme/kimi-k3-tune";
    assert_eq!(table_for(served), None);
    assert_eq!(
        table_for_name_part(served),
        Some(NamePart::Whole(Table::KimiK3))
    );
    let set = names(None, Some("deepseek_r1"));
    let pair = reading(ParserChoice::Symphony, &set, served, &templates());
    let Ok(Reading::Table(format, _)) = &pair else {
        panic!("a table reads {served}");
    };
    assert!(Arc::ptr_eq(
        format,
        &paired(Table::KimiK3.shared(), Table::DeepSeekV3)
    ));
    let pair = Reading::Table(Arc::clone(format), false);
    let alone = Reading::Table(Table::KimiK3.shared(), false);
    let opener = "<|open|>message role=\"assistant\"<|sep|>";
    let answer = |read: &Reading, tail: &str| {
        reasoning_open_for(read, &format!("{opener}{tail}"), true)
            .expect("a table reads")
            .answer_opened
    };
    for (tail, opened) in [
        ("<|open|>response<|sep|>", true),
        ("<|open|>think<|sep|>", false),
        ("", false),
    ] {
        assert_eq!(answer(&alone, tail), opened, "the table alone, {tail:?}");
        assert_eq!(answer(&pair, tail), opened, "the pair, {tail:?}");
    }
}

/// Where a table reads in the place of the legacy parsers, told by the names and the served
/// name alone: a source that selected those parsers (`passthrough`, as the tool-call name or
/// alone as the reasoning name, and a tool-call name no table answered to, `pythonic` and
/// `step3` among them), the labels before the flags; else, over a served name the registry does
/// not know, a reasoning name that does not give way, and no name where no alias has a table.
/// Not where a table read beside those parsers: one the cards mark, one a name selects, the
/// response template, the registry's, the table of a name that gives way, an alias's.
#[test]
fn the_names_tell_where_a_table_stands_for_the_legacy_parsers() {
    let listed = "Qwen/Qwen3-8B";
    let unlisted = "acme/thinker-1";
    let part = "acme/minimax-text";
    let served = "house-chat-01";
    for model in [unlisted, part, served] {
        assert_eq!(table_for(model), None);
    }
    let none = Names::default();
    let stands = |labels: Names, flags: &Names, model: &str| {
        stands_for_the_legacy_parsers(
            &ModelNames {
                labels,
                flags,
                by_alias: &[],
            },
            model,
        )
    };
    for name in [
        "step3",
        "deepseek_r1",
        "qwen3_thinking",
        "base",
        "glm45",
        "nano_v3",
        "no_such_parser",
    ] {
        for model in [unlisted, part] {
            assert!(stands(pair(None, Some(name)), &none, model), "{name}");
            assert!(
                stands(Names::default(), &pair(None, Some(name)), model),
                "{name}"
            );
        }
        // The registry's table read a model it knows under a reasoning name alone.
        assert!(!stands(pair(None, Some(name)), &none, listed), "{name}");
        assert!(
            stands(pair(Some("passthrough"), Some(name)), &none, listed),
            "{name}"
        );
    }
    for names in [
        pair(Some("passthrough"), None),
        pair(None, Some("passthrough")),
        pair(Some("passthrough"), Some("passthrough")),
        pair(Some("sarashina"), None),
        pair(Some("pythonic"), None),
        pair(Some("step3"), Some("deepseek_r1")),
        pair(Some("no_such_parser"), None),
    ] {
        for model in [listed, unlisted] {
            assert!(stands(names.clone(), &none, model));
            assert!(stands(Names::default(), &names, model));
            // A reasoning name alone in the labels selects nothing: the flags decide.
            assert!(stands(pair(None, Some("base")), &names, model));
        }
    }
    for model in [unlisted, part] {
        assert!(stands(Names::default(), &none, model));
    }

    assert!(!stands(Names::default(), &none, listed));
    let passthrough = pair(Some("passthrough"), None);
    for names in [
        pair(Some("kimik2"), None),
        pair(Some("mistral_v13"), None),
        pair(Some(TEMPLATE_PARSER), None),
        Names {
            table: Some(Table::Qwen3),
            ..passthrough.clone()
        },
    ] {
        for model in [listed, unlisted] {
            assert!(!stands(names.clone(), &none, model));
            // The labels decide ahead of the flags.
            assert!(!stands(names.clone(), &passthrough, model));
        }
    }
    // A reasoning name that gives way reads with its table where nothing else reads.
    assert!(!stands(pair(None, Some("kimi")), &none, unlisted));
    assert!(!stands(
        Names::default(),
        &pair(None, Some("kimi")),
        unlisted
    ));
    // An alias with a table read a served name under no name; under a reasoning name the
    // legacy parsers read it.
    let by_alias = read_by_alias(
        [("by-alias/Qwen3-8B", served)],
        Some(&tool_parser::ParserFactory::new()),
        Some(&reasoning_parser::ParserFactory::new()),
    );
    let aliased = ModelNames {
        by_alias: &by_alias,
        ..ModelNames::default()
    };
    assert!(!stands_for_the_legacy_parsers(&aliased, served));
    assert!(stands_for_the_legacy_parsers(&aliased, unlisted));
    assert!(stands_for_the_legacy_parsers(
        &ModelNames {
            labels: pair(None, Some("deepseek_r1")),
            ..aliased.clone()
        },
        served
    ));
}

#[test]
fn step5_parser_name_and_checkpoints_resolve_to_the_step5_table() {
    let symphony = ParserChoice::Symphony;
    assert_eq!(
        named_table(&pair(Some("step5"), Some("step5"))),
        Some(Table::Step5)
    );
    assert_eq!(named_table(&pair(None, Some("step5"))), Some(Table::Step5));
    assert_eq!(
        check(symphony, &names(Some("step5"), Some("step5"))),
        Ok(())
    );
    assert_eq!(check(symphony, &names(None, Some("step5"))), Ok(()));
    assert_eq!(check(symphony, &names(Some("step5"), None)), Ok(()));

    let empty = Names::default();
    let model_names = ModelNames {
        labels: Names::default(),
        flags: &empty,
        by_alias: &[],
    };
    for model in [
        "stepfun-ai/Step-5-Preview",
        "stepfun-ai/Step-5-Preview-NVFP4",
        "stepfun-ai/Step-5-Preview-BF16",
    ] {
        let resolved = reads(symphony, &model_names, model, &templates())
            .map(|format| format.map(|format| format.name().to_string()));
        assert_eq!(resolved, Ok(Some("step5".to_string())), "{model}");
    }
}
