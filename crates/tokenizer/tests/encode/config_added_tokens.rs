//! The special tokens `tokenizer_config.json` declares beyond `tokenizer.json`.
//! `transformers` and the engines' tokenizers read the configuration's
//! `added_tokens_decoder` on top of the file's added tokens, so a special
//! token only the configuration names is a token of the model: it encodes to
//! its id, its id decodes to its text, and the id is known to the gateway's
//! bound. A token both files name is held once; one the model's table holds
//! as a plain piece becomes an added token on the table's id; a declared id
//! the pipeline cannot place, or an entry that does not read, leaves that
//! token out with a warning and the rest load (the vocab.json + merges.txt
//! path, where the configuration is the only source of the ids, refuses it
//! instead). A token declared `special: false` that the file lacks stays
//! text, and a special token declared past it is left out with a warning
//! that names it.

#![expect(clippy::expect_used, reason = "a test that stops on a broken setup")]

use std::sync::{Arc, Mutex, PoisonError};

use llm_tokenizer::{
    chat_template::ChatTemplateParams,
    traits::{Decoder as _, Encoder as _, PromptEncoding, Tokenizer as _},
    HuggingFaceTokenizer,
};
use serde_json::{json, Map, Value};
use tempfile::TempDir;

use super::native_encode_parity::pseudo_random;

/// A `tokenizer.json` whose model vocabulary holds `plain` as ordinary pieces
/// and whose added tokens mark `special` as special tokens, in order after
/// the vocabulary.
fn tokenizer_json(plain: &[&str], special: &[&str]) -> String {
    let mut vocab = Map::new();
    for (id, piece) in ["hello", "Hi"].iter().chain(plain).enumerate() {
        vocab.insert((*piece).to_string(), json!(id));
    }
    let added_tokens: Vec<Value> = special
        .iter()
        .enumerate()
        .map(|(offset, token)| {
            json!({
                "id": vocab.len() + offset,
                "content": token,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true,
            })
        })
        .collect();
    json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": null,
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    })
    .to_string()
}

/// A `tokenizer_config.json` whose `added_tokens_decoder` declares `tokens`
/// at the ids given.
fn config(tokens: &[(u32, &str)]) -> Value {
    let mut decoder = Map::new();
    for (id, token) in tokens {
        decoder.insert(
            id.to_string(),
            json!({
                "content": token,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true,
            }),
        );
    }
    json!({"added_tokens_decoder": decoder})
}

/// The directory holding `tokenizer_json` and `config`, loaded.
fn load(
    dir: &TempDir,
    tokenizer_json: &str,
    config: Value,
) -> anyhow::Result<HuggingFaceTokenizer> {
    let path = dir.path().join("tokenizer.json");
    std::fs::write(&path, tokenizer_json).expect("tokenizer.json written");
    std::fs::write(dir.path().join("tokenizer_config.json"), config.to_string())
        .expect("tokenizer_config.json written");
    HuggingFaceTokenizer::from_file(path.to_str().expect("a UTF-8 path"))
}

/// Two plain pieces (ids 0, 1), one special token in the file (id 2).
const FILE_TOKENS: [&str; 1] = ["<|im_start|>"];

/// The WARN events of the thread it is the default subscriber on, each as
/// its fields in `name=value` form.
struct Warnings(Arc<Mutex<Vec<Vec<String>>>>);

impl tracing::Subscriber for Warnings {
    fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        /// The fields of one event.
        struct Fields(Vec<String>);
        impl tracing::field::Visit for Fields {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                self.0.push(format!("{}={value:?}", field.name()));
            }
        }
        if *event.metadata().level() != tracing::Level::WARN {
            return;
        }
        let mut fields = Fields(Vec::new());
        event.record(&mut fields);
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(fields.0);
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

/// Runs `f` and returns its value with the warnings it logged.
fn warnings_during<T>(f: impl FnOnce() -> T) -> (T, Vec<Vec<String>>) {
    let warnings = Arc::new(Mutex::new(Vec::new()));
    let guard = tracing::subscriber::set_default(Warnings(Arc::clone(&warnings)));
    let out = f();
    drop(guard);
    let warnings = std::mem::take(&mut *warnings.lock().unwrap_or_else(PoisonError::into_inner));
    (out, warnings)
}

#[test]
fn a_token_only_the_configuration_declares_is_a_token_of_the_model() {
    let dir = TempDir::new().expect("a temp dir");
    let tokenizer = load(
        &dir,
        &tokenizer_json(&[], &FILE_TOKENS),
        config(&[(2, "<|im_start|>"), (3, "<|audio_start|>")]),
    )
    .expect("the tokenizer loads");

    assert_eq!(tokenizer.token_to_id("<|audio_start|>"), Some(3));
    assert_eq!(tokenizer.id_to_token(3).as_deref(), Some("<|audio_start|>"));
    let encoding = tokenizer
        .encode("<|audio_start|>", false)
        .expect("the control encodes");
    assert_eq!(encoding.token_ids(), &[3]);
    assert_eq!(
        tokenizer.decode(&[3], false).expect("the id decodes"),
        "<|audio_start|>"
    );
    // The model's table is unchanged; the count with the added tokens grew by the one token.
    assert_eq!(tokenizer.vocab_size(), 2);
    assert_eq!(tokenizer.tokenizers_pipeline().get_vocab_size(true), 4);
}

#[test]
fn a_token_both_files_declare_is_held_once_on_its_id() {
    let dir = TempDir::new().expect("a temp dir");
    let tokenizer = load(
        &dir,
        &tokenizer_json(&[], &FILE_TOKENS),
        config(&[(2, "<|im_start|>")]),
    )
    .expect("the tokenizer loads");

    assert_eq!(tokenizer.token_to_id("<|im_start|>"), Some(2));
    assert_eq!(tokenizer.tokenizers_pipeline().get_vocab_size(true), 3);
    assert_eq!(
        tokenizer
            .encode("<|im_start|>", false)
            .expect("the token encodes")
            .token_ids(),
        &[2]
    );
}

#[test]
fn a_declared_token_the_table_holds_as_a_piece_becomes_an_added_token() {
    let dir = TempDir::new().expect("a temp dir");
    // The table holds the control as a plain piece (id 2) that the file's
    // added tokens leave out, as a GPT-2 layout holds `<|endoftext|>`.
    let tokenizer = load(
        &dir,
        &tokenizer_json(&["<|endoftext|>"], &FILE_TOKENS),
        config(&[(2, "<|endoftext|>"), (3, "<|im_start|>")]),
    )
    .expect("the tokenizer loads");

    let added = tokenizer.tokenizers_pipeline().get_added_vocabulary();
    assert_eq!(added.get_vocab().get("<|endoftext|>"), Some(&2));
    assert!(added.is_special_token("<|endoftext|>"));
    // Matched whole and dropped by a skip-special decode, as a control is.
    assert_eq!(
        tokenizer
            .encode("<|endoftext|>", false)
            .expect("the control encodes")
            .token_ids(),
        &[2]
    );
    assert_eq!(tokenizer.decode(&[2], true).expect("the id decodes"), "");
    assert_eq!(
        tokenizer.decode(&[2], false).expect("the id decodes"),
        "<|endoftext|>"
    );
    // The table keeps its three pieces, and the count with the added tokens
    // counts the control once.
    assert_eq!(tokenizer.vocab_size(), 3);
    assert_eq!(tokenizer.tokenizers_pipeline().get_vocab_size(true), 4);
}

#[test]
fn a_declared_id_the_pipeline_cannot_place_leaves_that_token_out() {
    let dir = TempDir::new().expect("a temp dir");
    // Id 0 is the table's `hello`, id 7 is past the next free id (3); id 3 fits.
    let tokenizer = load(
        &dir,
        &tokenizer_json(&[], &FILE_TOKENS),
        config(&[
            (0, "<|pad|>"),
            (2, "<|im_start|>"),
            (3, "<|audio_end|>"),
            (7, "<|audio_start|>"),
        ]),
    )
    .expect("the checkpoint loads as it did without the configuration's tokens");

    assert_eq!(tokenizer.token_to_id("hello"), Some(0));
    assert_eq!(tokenizer.token_to_id("<|audio_end|>"), Some(3));
    assert_eq!(tokenizer.token_to_id("<|pad|>"), None);
    assert_eq!(tokenizer.token_to_id("<|audio_start|>"), None);
    // The left-out tokens are not in the pipeline's added vocabulary: text,
    // as tokenizer.json alone reads them; the one that fits is.
    let added = tokenizer.tokenizers_pipeline().get_added_vocabulary();
    assert!(added.get_vocab().get("<|pad|>").is_none());
    assert!(added.get_vocab().get("<|audio_start|>").is_none());
    assert_eq!(added.get_vocab().get("<|audio_end|>"), Some(&3));
    assert_eq!(tokenizer.tokenizers_pipeline().get_vocab_size(true), 4);
}

#[test]
fn a_content_declared_on_two_ids_is_held_on_the_first() {
    let dir = TempDir::new().expect("a temp dir");
    // The pipeline's add gives the second declaration the first one's id, so
    // the second is a declared id the pipeline cannot place: left out here.
    let tokenizer = load(
        &dir,
        &tokenizer_json(&[], &FILE_TOKENS),
        config(&[
            (2, "<|im_start|>"),
            (3, "<|audio_start|>"),
            (4, "<|audio_start|>"),
        ]),
    )
    .expect("the checkpoint loads");

    assert_eq!(tokenizer.token_to_id("<|audio_start|>"), Some(3));
    assert_eq!(tokenizer.tokenizers_pipeline().get_vocab_size(true), 4);
}

#[test]
fn an_entry_without_text_takes_no_id() {
    let dir = TempDir::new().expect("a temp dir");
    // The empty entry sits on the next free id (3), where a placement that
    // counted it would queue it and the check after the add would find no
    // token there. It is no token and takes no id, so `<|audio_end|>` on 4
    // would land on 3: left out, and the load goes through.
    let tokenizer = load(
        &dir,
        &tokenizer_json(&[], &FILE_TOKENS),
        config(&[(2, "<|im_start|>"), (3, ""), (4, "<|audio_end|>")]),
    )
    .expect("the checkpoint loads");

    assert_eq!(tokenizer.token_to_id("<|audio_end|>"), None);
    assert_eq!(tokenizer.tokenizers_pipeline().get_vocab_size(true), 3);

    // The same without a content key, and with a null content: the reference
    // reads both as the empty text, and so does the loader.
    for entry in [
        json!({"special": true}),
        json!({"content": null, "special": true}),
    ] {
        let dir = TempDir::new().expect("a temp dir");
        let mut config = config(&[(2, "<|im_start|>"), (4, "<|audio_end|>")]);
        config["added_tokens_decoder"]["3"] = entry;
        let tokenizer =
            load(&dir, &tokenizer_json(&[], &FILE_TOKENS), config).expect("the checkpoint loads");
        assert_eq!(tokenizer.token_to_id("<|audio_end|>"), None);
        assert_eq!(tokenizer.tokenizers_pipeline().get_vocab_size(true), 3);
    }
}

#[test]
fn an_entry_that_does_not_read_is_left_out_and_the_rest_load() {
    let well_formed = || config(&[(2, "<|im_start|>"), (3, "<|audio_start|>")]);

    // A key that is not an id: tokenizer.json holds the model's tokens, so
    // the file loads as it did before this path read the block; the entry
    // is left out and its well-placed neighbour loads on its id.
    let dir = TempDir::new().expect("a temp dir");
    let mut config = well_formed();
    config["added_tokens_decoder"]["notanumber"] = json!({"content": "<x>", "special": true});
    let tokenizer = load(&dir, &tokenizer_json(&[], &FILE_TOKENS), config)
        .expect("a key that is not an id does not refuse the load");
    assert_eq!(tokenizer.token_to_id("<|audio_start|>"), Some(3));
    assert_eq!(tokenizer.token_to_id("<x>"), None);

    // An entry whose content is not text is left out the same way.
    let dir = TempDir::new().expect("a temp dir");
    let mut config = well_formed();
    config["added_tokens_decoder"]["4"] = json!({"content": 4, "special": true});
    let tokenizer = load(&dir, &tokenizer_json(&[], &FILE_TOKENS), config)
        .expect("an entry that does not read does not refuse the load");
    assert_eq!(tokenizer.token_to_id("<|audio_start|>"), Some(3));
    assert_eq!(tokenizer.id_to_token(4), None);
}

#[test]
fn a_declared_token_that_is_not_special_stays_text() {
    // A token the configuration declares `special: false` and the file
    // lacks is not added on this path: its text encodes as it did before
    // this path read the block. The special token declared before it loads.
    let dir = TempDir::new().expect("a temp dir");
    let mut config = config(&[(2, "<|im_start|>"), (3, "<|audio_start|>"), (4, "<think>")]);
    config["added_tokens_decoder"]["4"]["special"] = json!(false);
    let tokenizer =
        load(&dir, &tokenizer_json(&[], &FILE_TOKENS), config).expect("the configuration loads");
    assert_eq!(tokenizer.token_to_id("<|audio_start|>"), Some(3));
    assert_eq!(tokenizer.token_to_id("<think>"), None);
}

#[test]
fn a_special_token_after_a_text_token_the_file_lacks_is_left_out() {
    // `<tool_call>` is declared `special: false` on the next free id (3) and
    // the file lacks it: it stays text and takes no id, so the pipeline's
    // next id stays 3 and neither special token declared past it (4, 5) can
    // be placed. Both are left out, as tokenizer.json alone reads them, and
    // the warning for each names the text token before it.
    let dir = TempDir::new().expect("a temp dir");
    let mut config = config(&[
        (2, "<|im_start|>"),
        (3, "<tool_call>"),
        (4, "<|audio_start|>"),
        (5, "<|audio_end|>"),
    ]);
    config["added_tokens_decoder"]["3"]["special"] = json!(false);
    let (tokenizer, warnings) =
        warnings_during(|| load(&dir, &tokenizer_json(&[], &FILE_TOKENS), config));
    let tokenizer = tokenizer.expect("the configuration loads");

    assert_eq!(tokenizer.token_to_id("<tool_call>"), None);
    assert_eq!(tokenizer.token_to_id("<|audio_start|>"), None);
    assert_eq!(tokenizer.token_to_id("<|audio_end|>"), None);
    assert_eq!(tokenizer.tokenizers_pipeline().get_vocab_size(true), 3);
    for token in ["<|audio_start|>", "<|audio_end|>"] {
        let left_out: Vec<&Vec<String>> = warnings
            .iter()
            .filter(|fields| fields.contains(&format!("token={token}")))
            .collect();
        assert_eq!(left_out.len(), 1, "one warning for {token}: {warnings:?}");
        assert!(
            left_out
                .iter()
                .all(|fields| fields.contains(&"text_token=<tool_call>".to_string())),
            "the warning for {token} names the text token before it: {warnings:?}"
        );
    }
}

/// A `tokenizer.json` whose model table holds `pieces` on the ids given and
/// no added token: a table with holes where the ids skip.
fn table_json(pieces: &[(&str, u32)]) -> String {
    let vocab: Map<String, Value> = pieces
        .iter()
        .map(|(piece, id)| ((*piece).to_string(), json!(id)))
        .collect();
    json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": null,
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    })
    .to_string()
}

#[test]
fn a_special_token_declared_on_an_id_the_table_holds_is_left_out() {
    // The table has a hole: two entries, `b` on id 2. The pipeline's next
    // free id is its entry count, 2, so a special token declared on 2 would
    // be added on the id of `b` and take its decode. It is left out, as
    // tokenizer.json alone reads the checkpoint, and the warning names both.
    let dir = TempDir::new().expect("a temp dir");
    let (tokenizer, warnings) = warnings_during(|| {
        load(
            &dir,
            &table_json(&[("a", 0), ("b", 2)]),
            config(&[(2, "<x>")]),
        )
    });
    let tokenizer = tokenizer.expect("the checkpoint loads");

    assert_eq!(tokenizer.token_to_id("<x>"), None);
    assert_eq!(tokenizer.id_to_token(2).as_deref(), Some("b"));
    let encoded = tokenizer.encode("b", false).expect("the piece encodes");
    assert_eq!(encoded.token_ids(), &[2]);
    assert_eq!(tokenizer.decode(&[2], true).expect("the id decodes"), "b");
    assert!(
        warnings.iter().any(|fields| {
            fields.contains(&"token=<x>".to_string())
                && fields.contains(&"table_piece=b".to_string())
        }),
        "the warning names the token and the piece: {warnings:?}"
    );
}

#[test]
fn a_special_token_declared_on_a_free_id_of_a_table_with_holes_is_added() {
    // The same hole, but the table holds nothing on its entry count: the
    // token is added there, as on a table without holes.
    let dir = TempDir::new().expect("a temp dir");
    let tokenizer = load(
        &dir,
        &table_json(&[("a", 0), ("b", 5)]),
        config(&[(2, "<x>")]),
    )
    .expect("the checkpoint loads");

    assert_eq!(tokenizer.token_to_id("<x>"), Some(2));
    assert_eq!(tokenizer.id_to_token(2).as_deref(), Some("<x>"));
    assert_eq!(tokenizer.decode(&[5], true).expect("the id decodes"), "b");
}

#[test]
fn a_configuration_without_the_block_changes_nothing() {
    let dir = TempDir::new().expect("a temp dir");
    let tokenizer = load(
        &dir,
        &tokenizer_json(&[], &FILE_TOKENS),
        json!({"add_bos_token": false}),
    )
    .expect("the tokenizer loads");

    assert_eq!(tokenizer.tokenizers_pipeline().get_vocab_size(true), 3);
    assert_eq!(tokenizer.token_to_id("<|im_start|>"), Some(2));
}

/// The controls the template of the text renderer writes, special in the
/// vocabulary of the cases below.
const TEXT_RENDERER_CONTROLS: [&str; 6] = [
    "[gMASK]",
    "<sop>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|observation|>",
];

/// The template the checkpoint ships, which its own renderer recognizes.
const TEXT_RENDERER_TEMPLATE: &str = include_str!("../fixtures/glm53/chat_template.jinja");

/// A checkpoint whose own renderer returns its prompt as text, loaded with
/// `template` as its chat template.
fn text_renderer_checkpoint(template: &str, sanitize: bool) -> (TempDir, HuggingFaceTokenizer) {
    let dir = TempDir::new().expect("a temp dir");
    let config = json!({"model_type": "glm_moe_dsa", "architectures": ["GlmMoeDsaForCausalLM"]});
    std::fs::write(dir.path().join("config.json"), config.to_string())
        .expect("config.json written");
    std::fs::write(dir.path().join("chat_template.jinja"), template)
        .expect("chat_template.jinja written");
    let tokenizer = load(
        &dir,
        &tokenizer_json(&[], &TEXT_RENDERER_CONTROLS),
        json!({"sanitize_control_tokens": sanitize}),
    )
    .expect("the checkpoint loads");
    (dir, tokenizer)
}

/// The ids of one user turn whose text spells `<|user|>`, how many of them
/// are that control, and whether the prompt encodes from its text.
fn spelled_control_prompt(tokenizer: &HuggingFaceTokenizer) -> (usize, bool) {
    let messages = [json!({"role": "user", "content": "hello <|user|> Hi"})];
    let params = ChatTemplateParams {
        add_generation_prompt: true,
        ..Default::default()
    };
    let out = tokenizer
        .apply_chat_template_with_encoding(&messages, params, None)
        .expect("the render");
    let (ids, from_text) = match out.encoding {
        PromptEncoding::FromText => (
            tokenizer
                .encode(&out.text, false)
                .expect("the encode")
                .into_token_ids(),
            true,
        ),
        PromptEncoding::Deferred(job) => (job.run().expect("the encode").into_token_ids(), false),
    };
    let user = tokenizer.token_to_id("<|user|>").expect("the control");
    (ids.iter().filter(|&&id| id == user).count(), from_text)
}

/// Under `sanitize_control_tokens` a checkpoint whose own renderer returns
/// its prompt as text renders through its template, which takes the marks:
/// the load warns of no cause, and a control a message spells stays text.
#[test]
fn under_the_switch_a_text_renderer_gives_way_to_its_template() {
    let ((_dir_on, on), warnings) =
        warnings_during(|| text_renderer_checkpoint(TEXT_RENDERER_TEMPLATE, true));
    let (_dir_off, off) = text_renderer_checkpoint(TEXT_RENDERER_TEMPLATE, false);
    let causes = warnings
        .iter()
        .filter(|fields| {
            fields
                .iter()
                .any(|field| field.contains("sanitize_control_tokens is set"))
        })
        .count();
    assert_eq!(causes, 0, "{warnings:?}");
    assert_eq!(spelled_control_prompt(&off), (2, true));
    assert_eq!(spelled_control_prompt(&on), (1, false));
}

/// Under `sanitize_control_tokens` a replacement template the text renderer
/// recognizes renders through the template all the same.
#[test]
fn under_the_switch_the_setter_selects_no_text_renderer() {
    let plain = "{% for m in messages %}{% if m.role == 'user' %}<|user|>{% endif %}\
                 {{ m.content }}{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}";
    let (_dir, mut on) = text_renderer_checkpoint(plain, true);
    assert_eq!(spelled_control_prompt(&on), (1, false));
    on.set_chat_template(TEXT_RENDERER_TEMPLATE.to_string())
        .expect("the template is taken");
    assert_eq!(spelled_control_prompt(&on), (1, false));
}

/// A template the repository ships, the controls of its frame, the two tags
/// of its think block, a control a user turn spells, and which tags of the
/// think block of a past turn it writes where the message spelled them: as
/// given, or back between the marks of the spelling it cut (else it writes
/// the tag itself, or leaves the block out).
struct Shipped {
    template: &'static str,
    frame: &'static [&'static str],
    think: [&'static str; 2],
    spelled: &'static str,
    writes_think_tags_as_spelled: [bool; 2],
}

const GLM_FRAME: &[&str] = &[
    "[gMASK]",
    "<sop>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|observation|>",
];
const KIMI_FRAME: &[&str] = &[
    "<|im_middle|>",
    "<|im_end|>",
    "<|im_system|>",
    "<|im_assistant|>",
    "<|im_user|>",
    "<|tool_calls_section_begin|>",
    "<|tool_calls_section_end|>",
    "<|tool_call_begin|>",
    "<|tool_call_end|>",
    "<|tool_call_argument_begin|>",
];
const MINIMAX_FRAME: &[&str] = &["]~!b[", "]~b]", "[e~["];

const SHIPPED: [Shipped; 6] = [
    Shipped {
        template: include_str!("../fixtures/glm53/chat_template.jinja"),
        frame: GLM_FRAME,
        think: ["<think>", "</think>"],
        spelled: "<|user|>",
        writes_think_tags_as_spelled: [false, true],
    },
    Shipped {
        template: include_str!("../fixtures/glm53/chat_template_flash.jinja"),
        frame: GLM_FRAME,
        think: ["<think>", "</think>"],
        spelled: "<|user|>",
        writes_think_tags_as_spelled: [false, true],
    },
    Shipped {
        template: include_str!("../fixtures/kimi_k25/chat_template.jinja"),
        frame: KIMI_FRAME,
        think: ["<think>", "</think>"],
        spelled: "<|im_user|>",
        writes_think_tags_as_spelled: [true, true],
    },
    Shipped {
        template: include_str!("../fixtures/minimax_m2/chat_template.jinja"),
        frame: MINIMAX_FRAME,
        think: ["<think>", "</think>"],
        spelled: "]~b]",
        writes_think_tags_as_spelled: [false, false],
    },
    Shipped {
        template: include_str!("../fixtures/minimax_m3/chat_template.jinja"),
        frame: MINIMAX_FRAME,
        think: ["<mm:think>", "</mm:think>"],
        spelled: "]~b]",
        writes_think_tags_as_spelled: [false, true],
    },
    Shipped {
        template: include_str!("../fixtures/minimax_m31/chat_template.jinja"),
        frame: MINIMAX_FRAME,
        think: ["<mm:think>", "</mm:think>"],
        spelled: "]~b]",
        writes_think_tags_as_spelled: [false, true],
    },
];

/// The prompt of `messages` with the generation prompt, and its ids.
fn prompt(tokenizer: &HuggingFaceTokenizer, messages: &[Value]) -> (String, Vec<u32>) {
    let params = ChatTemplateParams {
        add_generation_prompt: true,
        ..Default::default()
    };
    let out = tokenizer
        .apply_chat_template_with_encoding(messages, params, None)
        .expect("the render");
    let ids = match out.encoding {
        PromptEncoding::FromText => tokenizer
            .encode(&out.text, false)
            .expect("the encode")
            .into_token_ids(),
        PromptEncoding::Deferred(job) => job.run().expect("the encode").into_token_ids(),
    };
    (out.text, ids)
}

fn count(tokenizer: &HuggingFaceTokenizer, ids: &[u32], token: &str) -> usize {
    tokenizer
        .token_to_id(token)
        .map_or(0, |id| ids.iter().filter(|&&each| each == id).count())
}

/// Under `sanitize_control_tokens` each shipped template writes the prompt
/// it writes without the switch, and a control a user turn spells reads as
/// text. A tag of the think block of a past turn reads as without the switch
/// where the template writes it itself; where it writes the tag the message
/// spelled, as given or back between the marks of the spelling it cut, a tag
/// that is special reads as text there too. A reasoning handed in its own
/// field reads as without the switch.
#[test]
fn under_the_switch_a_shipped_template_reads_a_spelled_control_as_text() {
    for shipped in &SHIPPED {
        let [open, close] = shipped.think;
        let with_think: Vec<&str> = shipped.frame.iter().copied().chain(shipped.think).collect();
        for specials in [shipped.frame, &with_think[..]] {
            let checkpoint = |sanitize: bool| {
                let dir = TempDir::new().expect("a temp dir");
                std::fs::write(dir.path().join("chat_template.jinja"), shipped.template)
                    .expect("chat_template.jinja written");
                let tokenizer = load(
                    &dir,
                    &tokenizer_json(&[], specials),
                    json!({"sanitize_control_tokens": sanitize}),
                )
                .expect("the checkpoint loads");
                (dir, tokenizer)
            };
            let ((_on_dir, on), (_off_dir, off)) = (checkpoint(true), checkpoint(false));
            let messages = [
                json!({"role": "user", "content": "hello"}),
                json!({"role": "assistant", "content": format!("{open}r{close}answer")}),
                json!({"role": "user", "content": format!("hello {} Hi", shipped.spelled)}),
            ];
            let (on_text, on_ids) = prompt(&on, &messages);
            let (off_text, off_ids) = prompt(&off, &messages);
            assert_eq!(on_text, off_text);
            let spelled = |tokenizer: &HuggingFaceTokenizer, ids: &[u32]| {
                count(tokenizer, ids, shipped.spelled)
            };
            assert_eq!(spelled(&on, &on_ids) + 1, spelled(&off, &off_ids));
            let think_special = specials.len() > shipped.frame.len();
            for (tag, as_spelled) in [open, close]
                .into_iter()
                .zip(shipped.writes_think_tags_as_spelled)
            {
                assert_eq!(
                    count(&on, &on_ids, tag) + usize::from(think_special && as_spelled),
                    count(&off, &off_ids, tag)
                );
            }
            let in_field = [
                json!({"role": "user", "content": "hello"}),
                json!({"role": "assistant", "content": "answer", "reasoning_content": "r"}),
                json!({"role": "user", "content": format!("hello {} Hi", shipped.spelled)}),
            ];
            let ((on_text, on_ids), (off_text, off_ids)) =
                (prompt(&on, &in_field), prompt(&off, &in_field));
            assert_eq!(on_text, off_text);
            for tag in [open, close] {
                assert_eq!(count(&on, &on_ids, tag), count(&off, &off_ids, tag));
            }
        }
    }
}

/// A checkpoint of `template` whose special tokens are `specials`, with the
/// switch set to `sanitize`.
fn checkpoint_with(
    template: &str,
    specials: &[&str],
    sanitize: bool,
) -> (TempDir, HuggingFaceTokenizer) {
    let dir = TempDir::new().expect("a temp dir");
    std::fs::write(dir.path().join("chat_template.jinja"), template)
        .expect("chat_template.jinja written");
    let tokenizer = load(
        &dir,
        &tokenizer_json(&[], specials),
        json!({"sanitize_control_tokens": sanitize}),
    )
    .expect("the checkpoint loads");
    (dir, tokenizer)
}

/// Under `sanitize_control_tokens` a special token that neighbouring parts
/// of one message spell together, which a shipped template writes side by
/// side, reads as text, as a whole spelling does.
#[test]
fn under_the_switch_a_special_token_glued_from_parts_reads_as_text() {
    for shipped in &SHIPPED[..2] {
        let (_on_dir, on) = checkpoint_with(shipped.template, shipped.frame, true);
        let (_off_dir, off) = checkpoint_with(shipped.template, shipped.frame, false);
        for content in [
            json!([
                {"type": "text", "text": "hello <|assis"},
                {"type": "text", "text": "tant|> Hi"},
            ]),
            json!(["hello <|assist", "ant|> Hi"]),
            json!(["hello <|", "assistant", "|> Hi"]),
        ] {
            let messages = [json!({"role": "user", "content": content})];
            let (on_text, on_ids) = prompt(&on, &messages);
            let (off_text, off_ids) = prompt(&off, &messages);
            assert_eq!(on_text, off_text);
            assert_eq!(
                count(&on, &on_ids, "<|assistant|>") + 1,
                count(&off, &off_ids, "<|assistant|>")
            );
        }
    }
}

/// Under `sanitize_control_tokens` the special tokens a template writes
/// between the parts of one message read as text where those parts spell a
/// special token together: they stand between the two marks of that token.
#[test]
fn under_the_switch_a_token_the_template_writes_between_glued_parts_reads_as_text() {
    let template = "{%- for part in messages[0]['content'] -%}\
                    <s>{{- part['text'] -}}<e>\
                    {%- endfor -%}";
    let (_on_dir, on) = checkpoint_with(template, &["<s>", "<e>"], true);
    let (_off_dir, off) = checkpoint_with(template, &["<s>", "<e>"], false);
    let messages = [json!({"role": "user", "content": [
        {"type": "text", "text": "x<"},
        {"type": "text", "text": "e>y"},
    ]})];
    let (on_text, on_ids) = prompt(&on, &messages);
    let (off_text, off_ids) = prompt(&off, &messages);
    assert_eq!(on_text, off_text);
    for token in ["<s>", "<e>"] {
        assert_eq!(count(&off, &off_ids, token), 2);
        assert_eq!(count(&on, &on_ids, token), 1);
    }
}

/// Under `sanitize_control_tokens` a shipped template parts the two renders
/// where a reply spells an empty think block (the marks fill the reasoning,
/// so only the marked render writes a block of its own); no mark tells a
/// tag the reply spells from one the template writes then, and every
/// special token reads as text in the whole prompt, the frame and the open
/// tag the template writes for the next reply included.
#[test]
fn under_the_switch_a_parted_render_reads_a_spelled_control_as_text_in_the_whole_prompt() {
    let shipped = &SHIPPED[3];
    let [open, close] = shipped.think;
    let specials: Vec<&str> = shipped.frame.iter().copied().chain(shipped.think).collect();
    let (_on_dir, on) = checkpoint_with(shipped.template, &specials, true);
    let (_off_dir, off) = checkpoint_with(shipped.template, &specials, false);
    let messages = [
        json!({"role": "user", "content": "hello"}),
        json!({"role": "assistant", "content": format!("{open}{close}{open}")}),
    ];
    let (on_text, on_ids) = prompt(&on, &messages);
    let (off_text, off_ids) = prompt(&off, &messages);
    assert_eq!(on_text, off_text);
    assert_eq!(count(&off, &off_ids, open), 2);
    assert_eq!(count(&on, &on_ids, open), 0);
}

/// Under `sanitize_control_tokens` a past reply that holds a think block in
/// line breaks, on a shipped template that cuts the block away and trims
/// what follows it, reads as without the switch: the mark beside the line
/// breaks keeps them from the trim, and the compare drops them there.
#[test]
fn under_the_switch_a_think_block_in_line_breaks_keeps_the_controls_of_the_template() {
    let shipped = &SHIPPED[3];
    let [open, close] = shipped.think;
    let specials: Vec<&str> = shipped.frame.iter().copied().chain(shipped.think).collect();
    let (_on_dir, on) = checkpoint_with(shipped.template, &specials, true);
    let (_off_dir, off) = checkpoint_with(shipped.template, &specials, false);
    let messages = [
        json!({"role": "user", "content": "hello"}),
        json!({"role": "assistant", "content": format!("{open}\nhello\n{close}\n\nhello")}),
        json!({"role": "user", "content": "hello"}),
    ];
    let (on_text, on_ids) = prompt(&on, &messages);
    let (off_text, off_ids) = prompt(&off, &messages);
    assert_eq!(on_text, off_text);
    assert_eq!(on_ids, off_ids);
}

/// Under `sanitize_control_tokens` a template whose render of the marked
/// request fails renders the request as without the switch, a special token
/// it spells as text.
#[test]
fn under_the_switch_a_failed_marked_render_leaves_the_plain_render() {
    let template = "{%- if messages[0]['content'] == 'hello <|im_start|> Hi' -%}\
                    {{- messages[0]['content'] -}}\
                    {%- else -%}{{- raise_exception('not the literal') -}}{%- endif -%}";
    let (_on_dir, on) = checkpoint_with(template, &FILE_TOKENS, true);
    let (_off_dir, off) = checkpoint_with(template, &FILE_TOKENS, false);
    let messages = [json!({"role": "user", "content": "hello <|im_start|> Hi"})];
    let (on_text, on_ids) = prompt(&on, &messages);
    let (off_text, off_ids) = prompt(&off, &messages);
    assert_eq!(on_text, off_text);
    assert_eq!(
        count(&on, &on_ids, "<|im_start|>") + 1,
        count(&off, &off_ids, "<|im_start|>")
    );
}

/// A vocabulary where one special token begins another.
const BEGINS_ANOTHER: &[&str] = &["<t>", "<t><k>"];

/// How many part lists the drawn case reads for each vocabulary and layout.
const DRAWS: usize = 1_000;

/// The longest front of `token`, short of the whole, that ends `text`: the
/// bytes two special tokens share where they overlap at their edges.
fn shared_front(text: &str, token: &str) -> usize {
    (1..token.len())
        .rev()
        .find(|&front| text.ends_with(&token[..front]))
        .unwrap_or(0)
}

/// The parts of one message drawn over `specials` (of one-byte characters,
/// so that every offset falls between two): two to five items, each a
/// special token laid over the end of the text before it where its front
/// ends that text (half of them drawn among the tokens that lay so), the
/// front or the back of one, or a letter; cut into two to four parts at
/// drawn offsets.
fn drawn_parts(state: &mut u64, specials: &[&str]) -> Vec<String> {
    let mut text = String::new();
    for _ in 0..2 + pseudo_random(state) % 4 {
        let roll = pseudo_random(state);
        let mut token = specials[(roll / 4) as usize % specials.len()];
        match roll % 4 {
            0 => text.push('x'),
            1 => {
                let cut = 1 + (pseudo_random(state) % (token.len() as u64 - 1)) as usize;
                let (front, back) = token.split_at(cut);
                text.push_str(if pseudo_random(state).is_multiple_of(2) {
                    front
                } else {
                    back
                });
            }
            kind => {
                let laid: Vec<&str> = specials
                    .iter()
                    .copied()
                    .filter(|special| shared_front(&text, special) > 0)
                    .collect();
                if kind == 2 && !laid.is_empty() {
                    token = laid[(roll / 4) as usize % laid.len()];
                }
                text.push_str(&token[shared_front(&text, token)..]);
            }
        }
    }
    let mut cuts: Vec<usize> = (0..1 + pseudo_random(state) % 3)
        .map(|_| (pseudo_random(state) % (text.len() as u64 + 1)) as usize)
        .collect();
    cuts.sort_unstable();
    let mut parts = Vec::with_capacity(cuts.len() + 1);
    let mut at = 0;
    for cut in cuts {
        parts.push(text[at..cut].to_string());
        at = cut;
    }
    parts.push(text[at..].to_string());
    parts
}

/// Under `sanitize_control_tokens` no special token that holds bytes a
/// message spelled reads as a control, and a message that spells none reads
/// as without the switch: part lists drawn from one seed over the
/// vocabulary of each shipped case and one where a special token begins
/// another, written back to back and with a separator between, a line break
/// between them and the special tokens the template writes (two behind the
/// loop: the first goes with its end tag).
#[test]
fn under_the_switch_no_drawn_part_list_reads_a_spelled_control() {
    let mut vocabularies: Vec<Vec<&str>> = SHIPPED
        .iter()
        .map(|shipped| {
            shipped
                .frame
                .iter()
                .chain(&shipped.think)
                .copied()
                .collect()
        })
        .collect();
    vocabularies.dedup();
    vocabularies.push(BEGINS_ANOTHER.to_vec());
    let mut state = 0xBB67_AE85_84CA_A73B_u64;
    let mut leaks: Vec<(usize, &str, Vec<String>)> = Vec::new();
    for (vocabulary, specials) in vocabularies.iter().enumerate() {
        let frame = specials[0];
        for between in ["", "\n"] {
            let template = format!(
                "{frame}\n{{% for part in messages[0]['content'] %}}{{{{ part }}}}{between}{{% endfor %}}\n\n{frame}"
            );
            let (_on_dir, on) = checkpoint_with(&template, specials, true);
            let (_off_dir, off) = checkpoint_with(&template, specials, false);
            let frame_id = on.token_to_id(frame).expect("the frame token");
            let ids: Vec<u32> = specials
                .iter()
                .filter_map(|special| on.token_to_id(special))
                .collect();
            for _ in 0..DRAWS {
                let parts = drawn_parts(&mut state, specials);
                let messages = [json!({"role": "user", "content": parts})];
                let (on_text, on_ids) = prompt(&on, &messages);
                let (off_text, off_ids) = prompt(&off, &messages);
                assert_eq!(on_text, off_text);
                let joined = parts.concat();
                let read = if specials.iter().any(|special| joined.contains(special)) {
                    on_ids
                        .iter()
                        .filter(|id| ids.contains(id))
                        .eq([&frame_id, &frame_id])
                } else {
                    on_ids == off_ids
                };
                if !read {
                    leaks.push((vocabulary, between, parts));
                }
            }
        }
    }
    let counts: Vec<(usize, &str, usize)> = leaks
        .chunk_by(|a, b| (a.0, a.1) == (b.0, b.1))
        .map(|run| (run[0].0, run[0].1, run.len()))
        .collect();
    let shortest = leaks
        .iter()
        .min_by_key(|(_, _, parts)| parts.iter().map(String::len).sum::<usize>());
    assert!(
        leaks.is_empty(),
        "{} part lists read otherwise, by vocabulary {vocabularies:?} and separator: {counts:?}; the shortest: {shortest:?}",
        leaks.len()
    );
}

/// The letters of a drawn vocabulary: capitals, which no mark holds, so that
/// what a part list reads does not hang on the marks of the process.
const LETTERS: [char; 3] = ['A', 'B', 'C'];

/// The frame a template writes around the parts of a drawn vocabulary.
const DRAWN_FRAME: &str = "<f>";

/// Two to four special tokens of two to four letters over two or three of
/// [`LETTERS`], so that tokens overlap in every way: one inside another, at
/// its end, at its start, or over itself.
fn drawn_vocabulary(state: &mut u64) -> Vec<String> {
    let letters = 2 + pseudo_random(state) % 2;
    let count = 2 + (pseudo_random(state) % 3) as usize;
    let mut tokens: Vec<String> = Vec::with_capacity(count);
    while tokens.len() < count {
        let token: String = (0..2 + pseudo_random(state) % 3)
            .map(|_| LETTERS[(pseudo_random(state) % letters) as usize])
            .collect();
        if !tokens.contains(&token) {
            tokens.push(token);
        }
    }
    tokens
}

/// How a template writes a part: whole, or cut at a special token as the
/// shipped templates cut a think block: the text ahead of the first cut,
/// the text behind the last, the token written back behind the one, ahead
/// of the other, or between them.
#[derive(Clone, Copy, Debug)]
enum Cut {
    Whole,
    Ahead,
    Behind,
    AheadThenToken,
    TokenThenBehind,
    TokenBetween,
}

const CUTS: [Cut; 6] = [
    Cut::Whole,
    Cut::Ahead,
    Cut::Behind,
    Cut::AheadThenToken,
    Cut::TokenThenBehind,
    Cut::TokenBetween,
];

/// The template that writes each part of the first message by `cut` at
/// `token` with `between` behind it, `frame` on a line of its own around
/// them (the separator an expression: a line break right behind a block
/// tag goes with the tag).
fn cut_template(frame: &str, cut: Cut, token: &str, between: &str) -> String {
    let ahead = format!("{{{{ part.split('{token}')[0] }}}}");
    let behind = format!("{{{{ part.split('{token}')[-1] }}}}");
    let body = match cut {
        Cut::Whole => "{{ part }}".to_string(),
        Cut::Ahead => ahead,
        Cut::Behind => behind,
        Cut::AheadThenToken => format!("{ahead}{token}"),
        Cut::TokenThenBehind => format!("{token}{behind}"),
        Cut::TokenBetween => format!(
            "{{% if '{token}' in part %}}{ahead}{token}{behind}{{% else %}}{{{{ part }}}}{{% endif %}}"
        ),
    };
    let between = if between.is_empty() {
        ""
    } else {
        "{{ '\\n' }}"
    };
    format!("{frame}\n{{% for part in messages[0]['content'] %}}{body}{between}{{% endfor %}}\n\n{frame}")
}

/// The text [`cut_template`] writes of `parts`, and for each byte the part
/// and the offset in it it comes from (`None`: a byte of the template).
fn cut_render(
    frame: &str,
    cut: Cut,
    token: &str,
    between: &str,
    parts: &[String],
) -> (String, Vec<Option<(usize, usize)>>) {
    let mut text = String::new();
    let mut from = Vec::new();
    let template = |text: &mut String, from: &mut Vec<_>, piece: &str| {
        text.push_str(piece);
        from.extend(std::iter::repeat_n(None, piece.len()));
    };
    template(&mut text, &mut from, &format!("{frame}\n"));
    for (index, part) in parts.iter().enumerate() {
        let pieces: Vec<&str> = part.split(token).collect();
        let ahead = 0..pieces[0].len();
        let behind = part.len() - pieces[pieces.len() - 1].len()..part.len();
        let take = |text: &mut String, from: &mut Vec<_>, range: std::ops::Range<usize>| {
            text.push_str(&part[range.clone()]);
            from.extend(range.map(|offset| Some((index, offset))));
        };
        match cut {
            Cut::Whole => take(&mut text, &mut from, 0..part.len()),
            Cut::Ahead => take(&mut text, &mut from, ahead),
            Cut::Behind => take(&mut text, &mut from, behind),
            Cut::AheadThenToken => {
                take(&mut text, &mut from, ahead);
                template(&mut text, &mut from, token);
            }
            Cut::TokenThenBehind => {
                template(&mut text, &mut from, token);
                take(&mut text, &mut from, behind);
            }
            Cut::TokenBetween if pieces.len() > 1 => {
                take(&mut text, &mut from, ahead);
                template(&mut text, &mut from, token);
                take(&mut text, &mut from, behind);
            }
            Cut::TokenBetween => take(&mut text, &mut from, 0..part.len()),
        }
        template(&mut text, &mut from, between);
    }
    template(&mut text, &mut from, &format!("\n{frame}"));
    (text, from)
}

/// [`checkpoint_with`] whose model vocabulary holds each character of
/// `specials` and `x` as a piece of its own, so that the ids of a prompt
/// spell all of it.
fn spelled_checkpoint(
    template: &str,
    specials: &[&str],
    sanitize: bool,
) -> (TempDir, HuggingFaceTokenizer) {
    let mut letters: Vec<String> = specials
        .iter()
        .flat_map(|special| special.chars())
        .chain(['x'])
        .map(String::from)
        .collect();
    letters.sort_unstable();
    letters.dedup();
    let plain: Vec<&str> = letters.iter().map(String::as_str).collect();
    let dir = TempDir::new().expect("a temp dir");
    std::fs::write(dir.path().join("chat_template.jinja"), template)
        .expect("chat_template.jinja written");
    let tokenizer = load(
        &dir,
        &tokenizer_json(&plain, specials),
        json!({"sanitize_control_tokens": sanitize}),
    )
    .expect("the checkpoint loads");
    (dir, tokenizer)
}

/// What the ids of `parts` under the switch read otherwise than they should
/// (`None`: nothing): a control that holds a byte of a special token the
/// parts spell (inside one part, or across parts back to back), or, where
/// they spell none, ids other than without the switch. Where `cut` writes
/// the token beside the text it keeps, a control joined from bytes of that
/// token and spelled bytes beside it keeps its id, as the bounds of the
/// switch say: that is no misread here.
#[expect(clippy::too_many_arguments, reason = "one drawn case")]
fn misread(
    on: &HuggingFaceTokenizer,
    off: &HuggingFaceTokenizer,
    spelled_by: &[&str],
    frame: &str,
    cut: Cut,
    token: &str,
    between: &str,
    parts: &[String],
) -> Option<String> {
    let messages = [json!({"role": "user", "content": parts})];
    let (on_text, on_ids) = prompt(on, &messages);
    let (off_text, off_ids) = prompt(off, &messages);
    if on_text != off_text {
        return Some(format!("renders apart: {on_text:?} {off_text:?}"));
    }
    let (text, from) = cut_render(frame, cut, token, between, parts);
    if text != on_text {
        return Some(format!("drawn render apart: {text:?} {on_text:?}"));
    }
    let joined = parts.concat();
    let mut spelled = vec![false; joined.len()];
    for special in spelled_by {
        for at in 0..joined.len() {
            if joined.as_bytes()[at..].starts_with(special.as_bytes()) {
                spelled[at..at + special.len()].fill(true);
            }
        }
    }
    if !spelled.contains(&true) {
        return (on_ids != off_ids).then(|| format!("spells none and reads apart: {text:?}"));
    }
    let starts: Vec<usize> = parts
        .iter()
        .scan(0, |at, part| {
            let start = *at;
            *at += part.len();
            Some(start)
        })
        .collect();
    let mut at = 0;
    for id in on_ids {
        let piece = on.id_to_token(id).expect("a known id");
        at += text[at..].len() - text[at..].trim_start().len();
        if !text[at..].starts_with(&piece) {
            return Some(format!("ids apart at {at}: {text:?} {piece:?}"));
        }
        let range = at..at + piece.len();
        at = range.end;
        let joined = matches!(cut, Cut::AheadThenToken | Cut::TokenThenBehind)
            && from[range.clone()].contains(&None);
        if piece.len() > 1
            && !joined
            && from[range.clone()]
                .iter()
                .flatten()
                .any(|&(index, offset)| spelled[starts[index] + offset])
        {
            return Some(format!("control {range:?} {piece} in {text:?}"));
        }
    }
    None
}

/// How many vocabularies the cut case draws.
const CUT_VOCABULARIES: usize = 6;

/// How many part lists the cut case reads for each template.
const CUT_DRAWS: usize = 40;

/// Under `sanitize_control_tokens` a template that cuts each part at a
/// special token reads no special token that holds bytes a message spelled
/// as a control, and a message that spells none as without the switch: part
/// lists drawn from one seed over drawn vocabularies, under every cut at
/// every token, written back to back and with a line break between. Where
/// the cut writes the token beside the text it keeps, a control it joins
/// from that token and the spelled text keeps its id ([`misread`]).
#[test]
fn under_the_switch_no_cut_part_list_reads_a_spelled_control() {
    let mut state = 0x5C55_827D_F1D1_B1A5_u64;
    let vocabularies: Vec<Vec<String>> = (0..CUT_VOCABULARIES)
        .map(|_| drawn_vocabulary(&mut state))
        .collect();
    let mut leaks: Vec<String> = Vec::new();
    for vocabulary in &vocabularies {
        let spelled_by: Vec<&str> = vocabulary.iter().map(String::as_str).collect();
        let specials: Vec<&str> = [DRAWN_FRAME]
            .into_iter()
            .chain(spelled_by.iter().copied())
            .collect();
        for between in ["", "\n"] {
            for cut in CUTS {
                let tokens = if matches!(cut, Cut::Whole) {
                    &spelled_by[..1]
                } else {
                    &spelled_by[..]
                };
                for &token in tokens {
                    let template = cut_template(DRAWN_FRAME, cut, token, between);
                    let (_on_dir, on) = spelled_checkpoint(&template, &specials, true);
                    let (_off_dir, off) = spelled_checkpoint(&template, &specials, false);
                    for _ in 0..CUT_DRAWS {
                        let parts = drawn_parts(&mut state, &spelled_by);
                        let why = misread(
                            &on,
                            &off,
                            &spelled_by,
                            DRAWN_FRAME,
                            cut,
                            token,
                            between,
                            &parts,
                        );
                        if let Some(why) = why {
                            leaks.push(format!("{cut:?} at {token:?}, parts {parts:?}: {why}"));
                        }
                    }
                }
            }
        }
    }
    let shortest = leaks.iter().min_by_key(|leak| leak.len());
    assert!(
        leaks.is_empty(),
        "{} part lists read otherwise; the shortest: {shortest:?}",
        leaks.len()
    );
}
