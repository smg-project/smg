//! Which table reads which checkpoint.
//!
//! [`for_model`] takes a model id, the Hugging Face id or the name a server gives the model, and
//! gives the [`Format`] that reads its output: the table of the checkpoint group the model belongs
//! to, with the group's own turn opener where its template writes one the table does not expect,
//! and the text its template writes after the thought's close where that is not the table's.
//! `None` means the registry does not know the model.
//!
//! The groups are bellwether's: the checkpoints that share a tokenizer and the wire the table
//! reads (a template too, except for a checkpoint `docs/tables.md` notes as differing only
//! outside the wire), recorded once by the group's primary. Every group whose table is on main is
//! here, its primary and its other checkpoints under the primary's organisation, spelled in
//! `groups.json` beside this module (one group per line; the crate's build script writes the file
//! as the `GROUPS` constant); `tests/readme.rs` reads the README's models table and checks
//! that it and these groups agree.
//!
//! A lookup matches the repository name, the text after the last path separator (either slash),
//! exactly and without regard to case, under any organisation or path: `Qwen/Qwen3-8B`,
//! `qwen3-8b` and a local path ending in `Qwen3-8B` all read with the same table. A quantized or
//! renamed checkpoint such as `Qwen3-8B-FP8` matches only if its group lists that name.

use std::{
    collections::HashMap,
    hash::{Hash, Hasher},
    sync::{Arc, LazyLock, OnceLock},
};

use rustc_hash::FxBuildHasher;

use super::{
    beam, command, deepseek_v3, deepseek_v3_1, deepseek_v3_2, deepseek_v4, deepseek_v4_1, dots3,
    ergo, function_gemma, gemma4, glm, glm4, gpt_oss, hy4, hy_v3, inkling, inkling2, iquest, json,
    k2_horizon, kimi, kimi_k2, kimi_k3, lfm2_5, lfm2_5_quoted, lfm2_5_single_quoted, ling, llama4,
    llama_nemotron, longcat, minicpm5, minimax_m2, minimax_m3, mistral, mistral_v13, muse_spark,
    olmo3, plain, qwen2_5, qwen3, ripple, seed_oss, step5, steptml, xlam, zaya,
};
use crate::{
    format::{CallSyntax, Format},
    tagged::{Placement, Spelling},
};

/// The tables, each spelled once: the variant with its doc, the name an operator spells it by
/// and the function that builds it. [`Table`] and [`ROWS`] are written from this one list, so a
/// table cannot be added without its row, wherever in the list it goes; the rows stand in the
/// variants' order, at their discriminants, and their count is the list's.
macro_rules! tables {
    ($( $(#[$doc:meta])* $variant:ident => $name:literal, $build:expr $(, marked $marks:expr)?; )*) => {
        /// A table under [`formats`](super), by the function that builds it and, where the function
        /// takes one, its call syntax. [`Table::name`] is how an operator names one: the gateway's
        /// `--tool-call-parser` and `--reasoning-parser` flags, and a worker's labels, take a table's
        /// name in place of a legacy parser's.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Table {
            $( $(#[$doc])* $variant, )*
        }

        /// Every table's row, in the enum's order: the one place a table is spelled after its
        /// variant. [`Table::ALL`], [`Table::name`], [`Table::format`] and the lookups by name
        /// read it; a table reads its own by `self as usize`.
        const ROWS: [Row; tables!(@count $($variant)*)] = [
            $( row(Table::$variant, $name, $build, tables!(@marks $($marks)?)), )*
        ];
    };
    (@count $($variant:ident)*) => { <[()]>::len(&[$( tables!(@unit $variant) ),*]) };
    (@unit $variant:ident) => { () };
    (@marks) => { Marks::NONE };
    (@marks $marks:expr) => { $marks };
}

tables! {
    /// [`qwen3()`] with JSON calls.
    Qwen3 => "qwen3", || qwen3(CallSyntax::Json);
    /// [`qwen3()`] with tagged calls, each value on its own line: Qwen 3.5 and later, Qwen3-Coder.
    Qwen3Tagged => "qwen3_tagged", || {
        qwen3(CallSyntax::Tagged(Spelling::Json, Placement::OwnLine))
    };
    /// [`qwen3()`] with tagged calls and the value between the tags directly: MiMo.
    Qwen3TaggedDirect => "qwen3_tagged_direct", || {
        qwen3(CallSyntax::Tagged(Spelling::Json, Placement::Direct))
    };
    /// [`qwen2_5()`].
    Qwen2_5 => "qwen2.5", qwen2_5;
    /// [`deepseek_v4()`].
    DeepSeekV4 => "deepseek_v4", deepseek_v4;
    /// [`deepseek_v4_1()`].
    DeepSeekV4_1 => "deepseek_v4.1", deepseek_v4_1, marked Marks {
        architectures: &["DeepseekV41ForCausalLM"],
        model_types: &["deepseek_v41"],
        id_part: None,
    };
    /// [`seed_oss()`].
    SeedOss => "seed_oss", seed_oss;
    /// [`hy4()`].
    Hy4 => "hy4", hy4;
    /// [`hy_v3()`].
    HyV3 => "hy_v3", hy_v3;
    /// [`ling()`].
    Ling => "ling", ling;
    /// [`iquest()`].
    IQuest => "iquest", iquest;
    /// [`olmo3()`].
    Olmo3 => "olmo3", olmo3;
    /// [`lfm2_5()`].
    Lfm2_5 => "lfm2.5", lfm2_5;
    /// [`lfm2_5_quoted()`].
    Lfm2_5Quoted => "lfm2.5_quoted", lfm2_5_quoted;
    /// [`lfm2_5_single_quoted()`].
    Lfm2_5SingleQuoted => "lfm2.5_single_quoted", lfm2_5_single_quoted;
    /// [`xlam()`].
    Xlam => "xlam", xlam;
    /// [`json()`].
    Json => "json", json;
    /// [`minimax_m2()`].
    MinimaxM2 => "minimax_m2", minimax_m2;
    /// [`minimax_m3()`].
    MinimaxM3 => "minimax_m3", minimax_m3;
    /// [`steptml()`].
    Steptml => "steptml", steptml;
    /// [`mistral_v13()`].
    MistralV13 => "mistral_v13", mistral_v13;
    /// [`llama_nemotron()`].
    LlamaNemotron => "llama_nemotron", llama_nemotron;
    /// [`command()`].
    Command => "command", command;
    /// [`kimi_k3()`].
    KimiK3 => "kimi_k3", kimi_k3;
    /// [`inkling()`].
    Inkling => "inkling", inkling;
    /// [`inkling2()`].
    Inkling2 => "inkling2", inkling2;
    /// [`minicpm5()`].
    MiniCpm5 => "minicpm5", minicpm5;
    /// [`dots3()`].
    Dots3 => "dots3", dots3;
    /// [`gemma4()`].
    Gemma4 => "gemma4", gemma4;
    /// [`function_gemma()`].
    FunctionGemma => "function_gemma", function_gemma;
    /// [`glm()`].
    Glm => "glm", glm;
    /// [`glm4()`].
    Glm4 => "glm4", glm4;
    /// [`k2_horizon()`].
    K2Horizon => "k2_horizon", k2_horizon;
    /// [`longcat()`].
    LongCat => "longcat", longcat;
    /// [`muse_spark()`].
    MuseSpark => "muse_spark", muse_spark;
    /// Sarashina's Python list of function-call dictionaries.
    Sarashina => "sarashina", super::sarashina;
    /// [`plain()`].
    Plain => "plain", plain;
    /// [`deepseek_v3()`].
    DeepSeekV3 => "deepseek_v3", deepseek_v3;
    /// [`deepseek_v3_1()`].
    DeepSeekV3_1 => "deepseek_v3.1", deepseek_v3_1;
    /// [`deepseek_v3_2()`].
    DeepSeekV3_2 => "deepseek_v3.2", deepseek_v3_2;
    /// [`llama4()`].
    Llama4 => "llama4", llama4;
    /// [`mistral()`].
    Mistral => "mistral", mistral;
    /// [`kimi_k2()`].
    KimiK2 => "kimi_k2", kimi_k2;
    /// [`kimi()`].
    Kimi => "kimi", kimi;
    /// [`gpt_oss()`].
    GptOss => "gpt_oss", gpt_oss, marked Marks {
        architectures: &["GptOssForCausalLM"],
        model_types: &["gpt_oss"],
        id_part: Some("gpt-oss"),
    };
    /// [`ergo()`].
    Ergo => "ergo", ergo;
    /// [`ripple()`].
    Ripple => "ripple", ripple;
    /// [`zaya()`].
    Zaya => "zaya", zaya;
    /// [`step5()`].
    Step5 => "step5", step5;
    /// [`beam()`].
    Beam => "beam", beam;
}

/// A table's row in the registry: the table, its name and the function that builds it. The rows
/// stand at the tables' discriminants, so that a table reads its own by `self as usize`.
struct Row {
    table: Table,
    name: &'static str,
    build: fn() -> Format,
    /// What a model card says that marks its checkpoint as this table's family ([`Marks`]).
    marks: Marks,
}

/// What a model card says of a checkpoint that marks it as a table's family, whatever name it is
/// served under: an architecture or a model type of its configuration, as written, or a part its
/// id holds in any ASCII case. A row says the facts that mark its family, and no fact marks two
/// rows; most rows say none, and their checkpoints are found by repository name alone
/// ([`table_for`]).
struct Marks {
    architectures: &'static [&'static str],
    model_types: &'static [&'static str],
    id_part: Option<&'static str>,
}

impl Marks {
    /// No mark: the row's checkpoints are found by name alone.
    const NONE: Self = Self {
        architectures: &[],
        model_types: &[],
        id_part: None,
    };

    /// Whether one of `architectures` or the `model_type`, facts of the checkpoint's
    /// configuration, is a mark of the row.
    fn said_by<A: AsRef<str>>(&self, architectures: &[A], model_type: Option<&str>) -> bool {
        architectures.iter().any(|said| {
            self.architectures
                .iter()
                .any(|known| *known == said.as_ref())
        }) || model_type.is_some_and(|said| self.model_types.contains(&said))
    }
}

/// Whether `text` holds `part` in any ASCII case, without an allocation; no text holds an empty
/// part.
fn holds(text: &str, part: &str) -> bool {
    !part.is_empty()
        && text
            .as_bytes()
            .windows(part.len())
            .any(|window| window.eq_ignore_ascii_case(part.as_bytes()))
}

/// A row ([`ROWS`]).
const fn row(table: Table, name: &'static str, build: fn() -> Format, marks: Marks) -> Row {
    Row {
        table,
        name,
        build,
        marks,
    }
}

impl Table {
    /// Every table, in the rows' order, which is the enum's.
    pub const ALL: [Table; ROWS.len()] = {
        let mut all = [Table::Plain; ROWS.len()];
        let mut i = 0;
        while i < all.len() {
            all[i] = ROWS[i].table;
            i += 1;
        }
        all
    };

    /// The table's name, as an operator spells it: its format's name, with the call syntax after
    /// it where the function takes one (`qwen3`, `qwen3_tagged`, `qwen3_tagged_direct`).
    pub const fn name(self) -> &'static str {
        ROWS[self as usize].name
    }

    /// The table named `name`, a table's own name ([`Self::name`]) in any case; `None` for any
    /// other text.
    pub fn named(name: &str) -> Option<Self> {
        let name = name.trim();
        ROWS.iter()
            .find(|row| row.name.eq_ignore_ascii_case(name))
            .map(|row| row.table)
    }

    /// The table named `name` exactly, as [`Self::name`] spells it; `None` for any other text. A
    /// constant function, so that a group can name its table where the groups are evaluated.
    const fn exactly_named(name: &str) -> Option<Self> {
        let mut i = 0;
        while i < ROWS.len() {
            if same(ROWS[i].name, name) {
                return Some(ROWS[i].table);
            }
            i += 1;
        }
        None
    }

    /// The table, built once and shared: the engines that run it, and whoever asks the table
    /// for its tags, read the one copy. [`Self::format`] builds a copy of one's own to change.
    /// The copies stand at the tables' positions in [`Self::ALL`], which is the enum's order;
    /// every table a name or a group can select is in `ALL` (the tests say so).
    pub fn shared(self) -> Arc<Format> {
        static SHARED: [OnceLock<Arc<Format>>; Table::ALL.len()] =
            [const { OnceLock::new() }; Table::ALL.len()];
        Arc::clone(SHARED[self as usize].get_or_init(|| Arc::new(self.format())))
    }

    /// The table, built.
    pub fn format(self) -> Format {
        (ROWS[self as usize].build)()
    }
}

/// A checkpoint group of bellwether's: the checkpoints that share a tokenizer and a template.
struct Group {
    /// The primary's Hugging Face id, the organisation and the repository name.
    model: &'static str,
    /// The group's other checkpoints: by repository name under the primary's organisation, by
    /// full id under another.
    also: &'static [&'static str],
    /// The table that reads the group's output.
    table: Table,
    /// What the group's own template opens the model's turn with, when it is not the table's
    /// own: the prompt's replay starts at its last occurrence.
    opener: Option<&'static str>,
    /// What the group's own template writes after the thought's close before the first call,
    /// when it is not the table's own (the NVIDIA Nemotron 3 and 3.5 groups and Step 3.5 Flash write one
    /// newline where the Qwen 3.5 template writes two): the group's tags write it in the table's place
    /// ([`Format::with_thought_after`]).
    after: Option<&'static str>,
}

impl Group {
    /// The group's checkpoints, by repository name: the primary first.
    fn repositories(&self) -> impl Iterator<Item = &'static str> {
        std::iter::once(repository(self.model)).chain(self.also.iter().map(|also| repository(also)))
    }

    /// The group's table, with the group's own turn opener where its template writes one, and
    /// its own text after the thought's close where its template writes other than the table's.
    fn format(&self) -> Format {
        let format = self.table.format();
        let format = match self.opener {
            Some(opener) => format.opens_turn(opener),
            None => format,
        };
        match self.after {
            Some(after) => format.with_thought_after(after),
            None => format,
        }
    }
}

/// The repository name in `model`: the text after its last path separator, either slash, a
/// trailing one ignored.
fn repository(model: &str) -> &str {
    let model = model.trim_end_matches(['/', '\\']);
    model.rsplit(['/', '\\']).next().unwrap_or(model)
}

/// Whether `a` and `b` are the same text: `==` for a constant context.
const fn same(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// The table named `name` ([`Table::name`]) where the groups are evaluated: a name the groups
/// file spells that no table has fails the build, at the group that spells it.
#[expect(
    clippy::panic,
    reason = "a group that names a table the registry does not have is a programming error, caught when the crate builds"
)]
const fn table_named(name: &str) -> Table {
    match Table::exactly_named(name) {
        Some(table) => table,
        None => panic!("groups.json names a table the registry does not have"),
    }
}

// Every group whose table is on main, in bellwether's slug order, as `const GROUPS: &[Group]`:
// `groups.json` beside this module is the one place a group is spelled (the primary's id, its
// other checkpoints, its table by name, its own turn opener, its own text after the thought's
// close where the template writes other than the table's), one group per line, and `build.rs`
// writes it as this constant, so the compiled tables are the literals they were.
include!(concat!(env!("OUT_DIR"), "/groups.rs"));

/// Every group's checkpoints by repository name, each with its group's index, keyed without
/// regard to ASCII case ([`Caseless`]): worked out once, since a request looks its model up more
/// than once, and read in constant time whatever the registry's size; a name two groups spell
/// keeps the first in the registry's order, as the scan it replaces did.
static REPOSITORIES: LazyLock<HashMap<Caseless<'static>, usize, FxBuildHasher>> =
    LazyLock::new(|| {
        let mut map = HashMap::with_hasher(FxBuildHasher);
        for (index, group) in GROUPS.iter().enumerate() {
            for own in group.repositories() {
                map.entry(Caseless(own)).or_insert(index);
            }
        }
        map
    });

/// A repository name as a map key, equal to another spelled in any ASCII case: hashed over its
/// ASCII-lowercased bytes, compared with `eq_ignore_ascii_case`.
#[derive(Clone, Copy, Debug)]
struct Caseless<'a>(&'a str);

impl PartialEq for Caseless<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.0.eq_ignore_ascii_case(other.0)
    }
}

impl Eq for Caseless<'_> {}

impl Hash for Caseless<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        // Folded into a stack buffer and written once per piece: a hasher's per-byte writes
        // cost more than the fold; the terminator is `str`'s own.
        let mut buffer = [0u8; 64];
        for chunk in self.0.as_bytes().chunks(buffer.len()) {
            let folded = &mut buffer[..chunk.len()];
            folded.copy_from_slice(chunk);
            folded.make_ascii_lowercase();
            state.write(folded);
        }
        state.write_u8(0xff);
    }
}

/// Every group's table ([`Group::format`]), built once and shared, by the group's index.
static GROUP_FORMATS: [OnceLock<Arc<Format>>; GROUPS.len()] =
    [const { OnceLock::new() }; GROUPS.len()];

/// The group that holds `model`, by its repository name in any case: the first in the
/// registry's order, with its index.
fn group_for(model: &str) -> Option<(usize, &'static Group)> {
    let repository = repository(model);
    if repository.is_empty() {
        return None;
    }
    let repositories: &HashMap<Caseless<'_>, usize, FxBuildHasher> = &REPOSITORIES;
    repositories
        .get(&Caseless(repository))
        .map(|&index| (index, &GROUPS[index]))
}

/// The table that reads `model`'s output, with the model's own turn opener where its template has
/// one, as a copy of the caller's own; `None` for a model the registry does not know.
pub fn for_model(model: &str) -> Option<Format> {
    for_model_shared(model).map(|format| (*format).clone())
}

/// [`for_model`]'s table, built once and shared, as [`Table::shared`] shares a table: the engines
/// that read a model's output hold the one copy.
pub fn for_model_shared(model: &str) -> Option<Arc<Format>> {
    let (index, group) = group_for(model)?;
    Some(Arc::clone(
        GROUP_FORMATS[index].get_or_init(|| Arc::new(group.format())),
    ))
}

/// The table [`for_model`] builds for `model`, by name; `None` for a model the registry does not
/// know.
pub fn table_for(model: &str) -> Option<Table> {
    group_for(model).map(|(_, group)| group.table)
}

/// The table a model card marks: the first, in the tables' order, whose row names one of the
/// card's `architectures` or its `model_type` as written, and failing that the first whose row
/// names a part that `id` holds in any ASCII case; `None` where no row is marked by any of the
/// three. A fact of the configuration thus outranks another row's part of the id, whatever the
/// rows' order. It reads what a server reports of a checkpoint's configuration where
/// [`table_for`] reads a repository name, so a checkpoint served under a name no group lists is
/// still found by what its card says. An id alone is asked with no architecture and no model
/// type.
pub fn table_for_card<A: AsRef<str>>(
    architectures: &[A],
    model_type: Option<&str>,
    id: &str,
) -> Option<Table> {
    ROWS.iter()
        .find(|row| row.marks.said_by(architectures, model_type))
        .or_else(|| {
            ROWS.iter()
                .find(|row| row.marks.id_part.is_some_and(|part| holds(id, part)))
        })
        .map(|row| row.table)
}

/// Every group the registry knows: the primary's id, its other checkpoints by repository name,
/// and the table, in the registry's order. The README test checks its groups against these.
pub fn groups() -> impl Iterator<Item = (&'static str, &'static [&'static str], Table)> {
    GROUPS
        .iter()
        .map(|group| (group.model, group.also, group.table))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::Emits;

    /// `groups.json` as the registry spells it: one group per line, in the registry's order,
    /// every field written, so that a diff is a group and a tool records a group as one line.
    fn groups_json() -> String {
        fn text(text: &str) -> String {
            serde_json::to_string(text).expect("a JSON string")
        }
        let lines: Vec<String> = GROUPS
            .iter()
            .map(|group| {
                let also: Vec<String> = group.also.iter().map(|also| text(also)).collect();
                format!(
                    r#"  {{"model": {}, "also": [{}], "table": {}, "opener": {}, "after": {}}}"#,
                    text(group.model),
                    also.join(", "),
                    text(group.table.name()),
                    group.opener.map_or_else(|| "null".to_string(), text),
                    group.after.map_or_else(|| "null".to_string(), text),
                )
            })
            .collect();
        format!("[\n{}\n]\n", lines.join(",\n"))
    }

    #[test]
    fn the_groups_file_is_written_one_group_per_line_in_the_registrys_form() {
        let expected = groups_json();
        assert!(
            include_str!("groups.json") == expected,
            "groups.json is not written in the registry's form; replace it with:\n{expected}"
        );
    }

    #[test]
    fn a_table_is_named_exactly_where_the_groups_are_evaluated() {
        for table in Table::ALL {
            assert_eq!(Table::exactly_named(table.name()), Some(table));
            assert_eq!(table_named(table.name()), table);
        }
        assert_eq!(
            Table::exactly_named("Qwen3"),
            None,
            "the exact spelling only"
        );
        assert_eq!(Table::exactly_named(" qwen3"), None);
        assert_eq!(
            Table::exactly_named("qwen"),
            None,
            "a legacy parser's name is no table"
        );
        assert_eq!(Table::exactly_named(""), None);
    }

    #[test]
    fn a_primary_resolves_by_its_id_in_any_case_with_or_without_the_organisation() {
        for model in [
            "Qwen/Qwen3-8B",
            "qwen/qwen3-8b",
            "QWEN3-8B",
            "Qwen3-8B",
            "/models/Qwen/Qwen3-8B/",
            "other-org/Qwen3-8B",
            r"C:\models\Qwen3-8B",
            r"C:\models\Qwen3-8B\",
        ] {
            assert_eq!(table_for(model), Some(Table::Qwen3), "{model}");
            let format = for_model(model).unwrap_or_else(|| panic!("{model}"));
            assert_eq!(format.name(), "qwen3", "{model}");
            assert_eq!(
                format.turn_opener(),
                Some("<|im_start|>assistant"),
                "{model}"
            );
        }
    }

    #[test]
    fn another_checkpoint_of_a_group_resolves_to_the_groups_table() {
        assert_eq!(table_for("Qwen/Qwen3-0.6B"), Some(Table::Qwen3));
        assert_eq!(table_for("qwen3.5-397b-a17b"), Some(Table::Qwen3Tagged));
        assert_eq!(
            table_for("Qwen/Qwen2.5-VL-72B-Instruct"),
            Some(Table::Qwen2_5)
        );
        // The v1 Nemotron checkpoints, whose own template renders no call, read with the table
        // their vendor's tool parser reads for; the CPT checkpoint keeps Llama 3.1's syntax.
        assert_eq!(
            table_for("nvidia/Llama-3_3-Nemotron-Super-49B-v1"),
            Some(Table::LlamaNemotron)
        );
        assert_eq!(
            table_for("nvidia/Llama-3_1-Nemotron-Ultra-253B-v1"),
            Some(Table::LlamaNemotron)
        );
        assert_eq!(
            table_for("nvidia/Llama-3_1-Nemotron-Ultra-253B-CPT-v1"),
            Some(Table::Json)
        );
        // The Llama 3.1 and 3.3 Instruct checkpoints write that syntax under their own ids, the 3.3
        // template byte for byte the 3.1 one: the json table, replayed from the Llama 3 header as
        // the 3.2 rows are. The 3.1 repositories' former names, still served, are listed too.
        for llama in [
            "meta-llama/Llama-3.1-8B-Instruct",
            "meta-llama/Llama-3.1-70B-Instruct",
            "meta-llama/Llama-3.1-405B-Instruct",
            "meta-llama/Meta-Llama-3.1-8B-Instruct",
            "meta-llama/Meta-Llama-3.1-70B-Instruct",
            "meta-llama/Meta-Llama-3.1-405B-Instruct",
            "meta-llama/Llama-3.3-70B-Instruct",
            "llama-3.3-70b-instruct",
        ] {
            assert_eq!(table_for(llama), Some(Table::Json), "{llama}");
            let format = for_model(llama).unwrap_or_else(|| panic!("{llama}"));
            assert_eq!(
                format.turn_opener(),
                Some("<|start_header_id|>assistant<|end_header_id|>"),
                "{llama}"
            );
        }
        assert_eq!(
            table_for("thinkingmachines/Inkling-NVFP4"),
            Some(Table::Inkling)
        );
        assert_eq!(
            table_for("thinkingmachines/Inkling-2-Small"),
            Some(Table::Inkling2)
        );
        assert_eq!(
            table_for("thinkingmachines/Inkling-2-Small-MXFP8"),
            Some(Table::Inkling2)
        );
        for v4_1 in [
            "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        ] {
            assert_eq!(table_for(v4_1), Some(Table::DeepSeekV4_1), "{v4_1}");
        }
        // DeepSeek-V4-Pro ships the V4-Flash group's encoder, tokenizer and configuration files:
        // the V4 table, by the member's name alone as well.
        for v4 in ["deepseek-ai/DeepSeek-V4-Pro", "deepseek-v4-pro"] {
            assert_eq!(table_for(v4), Some(Table::DeepSeekV4), "{v4}");
        }
        // DeepSeek-V4-Flash-0731 is a group of its own, its encoder's effort table differing from
        // V4-Flash's, but it writes V4-Flash's output: the V4 table, by the bare name as well.
        for v4 in [
            "deepseek-ai/DeepSeek-V4-Flash-0731",
            "deepseek-v4-flash-0731",
        ] {
            assert_eq!(table_for(v4), Some(Table::DeepSeekV4), "{v4}");
        }
        // DeepSeek-V3.2-Exp ships a chat template in V3.1's spelling, but the engine renders its
        // architecture through the V3.2 encoder, as its recorded sets say: the family's table.
        for v3_2 in [
            "deepseek-ai/DeepSeek-V3.2",
            "deepseek-ai/DeepSeek-V3.2-Speciale",
            "deepseek-ai/DeepSeek-V3.2-Exp",
            "deepseek-ai/DeepSeek-V3.2-Exp-Base",
            "deepseek-v3.2-exp",
        ] {
            assert_eq!(table_for(v3_2), Some(Table::DeepSeekV3_2), "{v3_2}");
        }
        for mimo in [
            "XiaomiMiMo/MiMo-V2.6-Flash-RL",
            "XiaomiMiMo/MiMo-V2.6-Pro-RL",
            "XiaomiMiMo/MiMo-V2.6-Flash-MOPD",
            "XiaomiMiMo/MiMo-V2.6-Pro-MOPD",
            "XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B",
        ] {
            assert_eq!(table_for(mimo), Some(Table::Qwen3TaggedDirect), "{mimo}");
        }
        // The R1 line writes V3's call spelling from its history and a thought the V3 table reads.
        for r1 in [
            "deepseek-ai/DeepSeek-R1",
            "deepseek-ai/DeepSeek-R1-Zero",
            "arcee-ai/DeepSeek-R1-bf16",
            "deepseek-ai/DeepSeek-R1-0528",
            "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
            "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
            "deepseek-ai/DeepSeek-R1-Distill-Llama-70B",
        ] {
            assert_eq!(table_for(r1), Some(Table::DeepSeekV3), "{r1}");
        }
    }

    /// A checkpoint published under another name or organisation than its group's primary reads
    /// with the group's table once the group lists it under `also`: names whose template renders
    /// the same text as the primary's and whose tokenizer files are the primary's or a re-save of
    /// them.
    #[test]
    fn a_checkpoint_a_group_lists_under_also_resolves_to_the_groups_table() {
        for (model, table) in [
            ("moonshotai/Kimi-K3.1-Pro", Table::KimiK3),
            ("nvidia/Kimi-K3.1-Pro-NVFP4", Table::KimiK3),
            ("kimi-k3.1-pro", Table::KimiK3),
            ("nvidia/DeepSeek-V4.1-Flash-NVFP4", Table::DeepSeekV4_1),
            ("nvidia/DeepSeek-V4.1-Flash-1017-NVFP4", Table::DeepSeekV4_1),
            ("microsoft/UserRepGen-4B", Table::Qwen3Tagged),
            ("nvidia/Qwen3.8-Flash-Next-FP4-Local", Table::Qwen3Tagged),
            (
                "autotrust/Qwen3.8-Flash-Next-E384-FP4-Local",
                Table::Qwen3Tagged,
            ),
            ("EssentialAI/eai-distill-0.5b", Table::Qwen2_5),
            ("microsoft/AesCode-8B", Table::Qwen3),
            ("microsoft/AesCode-32B", Table::Qwen3),
            ("internlm/Visual-ERM", Table::Qwen3),
            ("tencent/WeVisOne-VL-2B", Table::Qwen3),
            ("LiquidAI/LFM2.5-24B-A2B-FP8", Table::Lfm2_5),
            ("tencent/Hy-Memory-30B-A3B-FP8", Table::HyV3),
            ("mistralai/Mistral-Large-4-1T-A52B-NVFP4", Table::MistralV13),
            (
                "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4",
                Table::Qwen3Tagged,
            ),
            (
                "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-MXFP8",
                Table::Qwen3Tagged,
            ),
            (
                "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-NVFP4",
                Table::Qwen3Tagged,
            ),
            ("inclusionAI/Ling-3.1-flash-1019", Table::Ling),
            ("inclusionAI/Ling-3.0-flash-Sante", Table::Ling),
            ("ibm-granite/granite-switch-4.1-30b", Table::Qwen2_5),
            ("h2oai/h2o-lightning-4b-nemotron-nano", Table::Qwen3Tagged),
            ("inclusionAI/ZoomGain-4B", Table::Qwen3Tagged),
            ("inclusionAI/ZwZ2-4B", Table::Qwen3Tagged),
            (
                "nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB",
                Table::Qwen3Tagged,
            ),
            ("openbmb/MiniCPM-V-4.7-1B-GPTQ", Table::Qwen3Tagged),
            ("openbmb/MiniCPM-OCR-Jev-AWQ", Table::Qwen3Tagged),
            ("openbmb/MiniCPM-OCR-Jev-GPTQ", Table::Qwen3Tagged),
            ("openbmb/MiniCPM-OCR-1.0-AWQ", Table::Qwen3Tagged),
            ("openbmb/MiniCPM-OCR-1.0-GPTQ", Table::Qwen3Tagged),
            ("XHToken/Spark-X2.6-1.7B", Table::Glm),
            ("stepfun-ai/Step-5-Preview-NVFP4", Table::Step5),
            ("stepfun-ai/Step-5-Preview-BF16", Table::Step5),
        ] {
            assert_eq!(table_for(model), Some(table), "{model}");
            assert!(for_model(model).is_some(), "{model}");
        }
    }

    /// A checkpoint that bellwether records with the parse cases or the chat template of a group
    /// the registry already reads has a row of its own on that group's table, with the group's
    /// turn opener and text after the thought's close, or stands under the group's `also`. One of
    /// each, with the group it reads like; the README test holds every row to the registry.
    #[test]
    fn a_checkpoint_recorded_like_a_group_reads_like_that_group() {
        for (model, group) in [
            (
                "RedHatAI/Llama-3.2-1B-Instruct-FP8",
                "meta-llama/Llama-3.2-1B-Instruct",
            ),
            ("arcee-ai/arcee-blitz-caller-beta", "arcee-ai/Caller"),
            ("LiquidAI/LFM3-1.7B-NVFP4", "LiquidAI/LFM3-1.7B"),
            ("LiquidAI/LFM3-Audio-2B", "LiquidAI/LFM3-1.7B"),
            ("LiquidAI/LFM2-1.2B", "LiquidAI/LFM2.5-1.2B-Instruct"),
            ("LiquidAI/LFM2-1.2B-RAG", "LiquidAI/LFM2.5-1.2B-Instruct"),
            ("LiquidAI/LFM2-2.6B", "LiquidAI/LFM2.5-1.2B-Instruct"),
            ("LiquidAI/LFM2-2.6B-Exp", "LiquidAI/LFM2.5-1.2B-Instruct"),
            (
                "LiquidAI/LFM2-2.6B-Longevity",
                "LiquidAI/LFM2.5-1.2B-Instruct",
            ),
            (
                "LiquidAI/LFM2-350M-Extract",
                "LiquidAI/LFM2.5-1.2B-Instruct",
            ),
            ("LiquidAI/LFM2-350M-Math", "LiquidAI/LFM2.5-1.2B-Instruct"),
            (
                "LiquidAI/LFM2-350M-PII-Extract-JP",
                "LiquidAI/LFM2.5-1.2B-Instruct",
            ),
            ("LiquidAI/LFM2-8B-A1B", "LiquidAI/LFM2.5-1.2B-Instruct"),
            ("LiquidAI/LFM2-VL-1.6B", "LiquidAI/LFM2.5-1.2B-Instruct"),
            ("LiquidAI/LFM2-VL-3B", "LiquidAI/LFM2.5-1.2B-Instruct"),
            ("LiquidAI/LFM2.5-1.2B-Base", "LiquidAI/LFM2.5-1.2B-Instruct"),
            ("LiquidAI/LFM2.5-1.2B-JP", "LiquidAI/LFM2.5-1.2B-Instruct"),
            (
                "LiquidAI/LFM2.5-1.2B-JP-202606",
                "LiquidAI/LFM2.5-1.2B-Instruct",
            ),
            ("LiquidAI/LFM2.5-350M-Base", "LiquidAI/LFM2.5-1.2B-Instruct"),
            ("LiquidAI/LFM2.5-VL-1.6B", "LiquidAI/LFM2.5-1.2B-Instruct"),
            (
                "LiquidAI/LFM2.5-VL-1.6B-Extract",
                "LiquidAI/LFM2.5-1.2B-Instruct",
            ),
            (
                "fixie-ai/turntaking-pretraining-it-multilingual-3c",
                "meta-llama/Llama-3.1-8B-Instruct",
            ),
            ("openbmb/MiniCPM5-1B", "openbmb/MiniCPM5-2B"),
            ("openbmb/MiniCPM5-1B-Base", "openbmb/MiniCPM5-2B-Base"),
            ("openbmb/MiniCPM5-1B-SFT", "openbmb/MiniCPM5-2B-SFT"),
        ] {
            let format = for_model(group);
            assert!(format.is_some(), "{group}: not in the registry");
            assert_eq!(for_model(model), format, "{model}: {group}");
        }
    }

    #[test]
    fn a_model_the_registry_does_not_know_resolves_to_none() {
        for model in [
            "Qwen/QwQ-32B",
            "Qwen/Qwen3-8B-FP8",
            // A base checkpoint without the Instruct template: not a name a group lists.
            "meta-llama/Llama-3.1-8B",
            "Qwen",
            "Qwen/",
            "",
            "/",
        ] {
            assert_eq!(table_for(model), None, "{model}");
            assert!(for_model(model).is_none(), "{model}");
        }
    }

    /// The index answers as the scan it replaced did: every checkpoint name of every group, as
    /// the registry spells it and in upper and lower case, finds the first group in the
    /// registry's order that spells it; a name no group spells finds nothing.
    #[test]
    fn every_checkpoint_name_is_found_by_the_index_as_the_scan_found_it_in_any_case() {
        fn scanned(repository: &str) -> Option<usize> {
            GROUPS.iter().position(|group| {
                group
                    .repositories()
                    .any(|own| own.eq_ignore_ascii_case(repository))
            })
        }
        for group in GROUPS {
            for own in group.repositories() {
                let spellings = [
                    own.to_string(),
                    own.to_ascii_uppercase(),
                    own.to_ascii_lowercase(),
                ];
                for spelling in &spellings {
                    let found = group_for(spelling).map(|(index, _)| index);
                    assert_eq!(found, scanned(own), "{spelling}");
                    assert!(found.is_some(), "{spelling}");
                }
            }
        }
        assert_eq!(
            group_for("no-such-checkpoint").map(|(index, _)| index),
            None
        );
        assert_eq!(
            group_for("NO-SUCH-CHECKPOINT").map(|(index, _)| index),
            None
        );
    }

    /// Two spellings of one name are one key: equal, and hashed the same.
    #[test]
    fn a_caseless_key_is_equal_and_hashes_equal_across_ascii_case() {
        use std::hash::{BuildHasher, RandomState};

        let state = RandomState::new();
        let (upper, lower) = (Caseless("Qwen/QWEN3-8B"), Caseless("qwen/qwen3-8b"));
        assert_eq!(upper, lower);
        assert_eq!(state.hash_one(upper), state.hash_one(lower));
        assert_ne!(Caseless("qwen3-8b"), Caseless("qwen3-8"));
    }

    #[test]
    fn a_group_with_its_own_turn_opener_replays_from_it() {
        let exaone = for_model("LGAI-EXAONE/K-EXAONE-236B-A23B").expect("K-EXAONE");
        assert_eq!(exaone.name(), "qwen3");
        assert_eq!(exaone.turn_opener(), Some("<|assistant|>"));
        let granite = for_model("granite-4.1-3b").expect("Granite 4.1");
        assert_eq!(granite.name(), "qwen2.5");
        assert_eq!(
            granite.turn_opener(),
            Some("<|start_of_role|>assistant<|end_of_role|>")
        );
    }

    /// A checkpoint whose own template is not its family's. It opens every turn with an open
    /// mark, the role, a separator, a two-character id it draws on each render and a close mark,
    /// and it writes a call as tagged JSON. Its group names the table that reads what that
    /// template writes, and the close mark as the turn opener: the last fixed text before the
    /// model's own, so the id is the template's framing and no text the answer goes on with.
    /// The first turn below is an assistant turn of that template's recorded render, fed as the
    /// prompt up to its close mark; the second answer is one such a checkpoint gave a request
    /// with tools.
    /// The ends of two more recorded renders pin where the replay starts: a generation prompt
    /// at its last close mark, a continued final message at the one before its prefill.
    #[test]
    fn a_checkpoint_with_its_own_template_reads_with_the_table_that_template_writes() {
        use crate::{
            engine::Engine,
            event::{Event, Events},
            format::Replay,
            input::{EngineFinish, Input},
            parser::Parser,
            testing::arguments_of,
            Declared,
        };
        let format = for_model("ibm-granite/granite-4.1-3b-llmon-preview").expect("a table");
        let opened = "<|open|>assistant<|:|>°ü<|close|>";
        let turns = [
            (
                concat!(
                    r#"<tool_call>{"name": "get_weather", "arguments": "#,
                    r#"{"city": "Paris", "unit": "celsius"}}</tool_call>"#
                ),
                "get_weather",
                r#"{"city": "Paris", "unit": "celsius"}"#,
            ),
            (
                concat!(
                    r#"<tool_call>{"name": "get_stock_info", "arguments": "#,
                    r#"{"company_name": "Apple Inc.", "detail_level": "detailed"}}</tool_call>"#
                ),
                "get_stock_info",
                r#"{"company_name": "Apple Inc.", "detail_level": "detailed"}"#,
            ),
        ];
        for (answer, name, arguments) in turns {
            let mut parser = Engine::new(format.clone(), Declared::default());
            let mut out = Events::new();
            parser
                .feed(
                    Input::Prompt {
                        token_ids: &[],
                        text: opened,
                    },
                    &mut out,
                )
                .expect("prompt");
            parser
                .feed(
                    Input::Delta {
                        token_ids: &[],
                        text: answer,
                        spans: &[],
                    },
                    &mut out,
                )
                .expect("delta");
            parser
                .feed(
                    Input::End {
                        finish: EngineFinish::Stop,
                    },
                    &mut out,
                )
                .expect("end");
            let events = out.into_owned().drain();
            let names: Vec<&str> = events
                .iter()
                .filter_map(|event| match event {
                    Event::ToolCallStart { name, .. } => Some(name.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(names, [name]);
            assert_eq!(arguments_of(&events, 0), arguments);
            assert!(
                !events
                    .iter()
                    .any(|event| matches!(event, Event::Content(_))),
                "{name}"
            );
            assert!(
                matches!(events.last(), Some(Event::Finish { tool_calls: 1, .. })),
                "{name}"
            );
        }
        assert_eq!(format.name(), "qwen2.5");
        assert_eq!(format.turn_opener(), Some("<|close|>"));
        assert_eq!(format.replayed(opened), Replay::default());
        // The end of a recorded generation prompt: the frame that names the answer's id holds
        // the close mark too, as every frame's header does. The replay starts at the last one.
        let generation = concat!(
            "<|open|>exec<|.|>output<|close|>assistant<|:|>¶³<|open_end|><|open_end|>",
            "<|open|>assistant<|:|>¶³<|close|>",
        );
        assert_eq!(format.replay(generation), "<|close|>");
        assert_eq!(format.replayed(generation), Replay::default());
        // The end of a recorded continued final message: the prefill after the last close mark
        // is the text the answer goes on with.
        let prefilled = concat!(
            "<|open|>exec<|.|>output<|close|>assistant<|:|>¡°<|open_end|><|open_end|>",
            "<|open|>assistant<|:|>¡°<|close|>The quick brown fox",
        );
        assert_eq!(format.replay(prefilled), "<|close|>The quick brown fox");
        assert_eq!(
            format.replayed(prefilled),
            Replay {
                begun: true,
                ..Replay::default()
            }
        );
    }

    /// MiniMax-M3.1-Flash is a checkpoint of the MiniMax-M3 group (the
    /// MiniMax M3 section of `docs/tables.md`: the same tokenizer and wire,
    /// a template that differs only outside the wire), so the `minimax_m3`
    /// table reads it by its repository name as it reads the primary's; the
    /// near-miss `MiniMax-M3.1` stays unknown.
    #[test]
    fn the_minimax_m3_1_flash_checkpoint_reads_with_the_m3_table() {
        let primary = for_model("MiniMaxAI/MiniMax-M3").expect("MiniMax-M3");
        for model in [
            "MiniMax-M3.1-Flash",
            "MiniMaxAI/MiniMax-M3.1-Flash",
            "minimaxai/minimax-m3.1-flash",
        ] {
            let flash = for_model(model).expect(model);
            assert_eq!(flash.name(), "minimax_m3", "{model}");
            assert_eq!(flash.name(), primary.name(), "{model}");
            assert_eq!(flash.turn_opener(), primary.turn_opener(), "{model}");
        }
        assert!(for_model("MiniMax-M3.1").is_none());
    }

    /// The XML syntax is the MiniMax M3 table's alone. It is the one syntax that names a stray
    /// closing tag by a reason of its own (`MalformedReason::StrayClosingTag`), inside a call
    /// and between a block's calls, so no other table counts a tag under that reason.
    #[test]
    fn only_the_minimax_m3_table_reads_its_calls_with_the_xml_syntax() {
        let xml: Vec<Table> = Table::ALL
            .into_iter()
            .filter(|table| matches!(table.format().call_syntax(), Some(CallSyntax::Xml)))
            .collect();
        assert_eq!(xml, [Table::MinimaxM3]);
    }

    #[test]
    fn every_table_has_a_name_of_its_own_that_spells_it_back() {
        let mut seen: Vec<&str> = Vec::new();
        for table in Table::ALL {
            let name = table.name();
            assert!(!seen.contains(&name), "{name} names two tables");
            seen.push(name);
            assert_eq!(Table::named(name), Some(table), "{name}");
            assert_eq!(
                Table::named(&format!(" {} ", name.to_uppercase())),
                Some(table)
            );
            // A format built once per table: the name is the format's where the function takes
            // no call syntax, and the format's with the syntax after it where it does.
            let format = table.format();
            if matches!(table, Table::Qwen3Tagged | Table::Qwen3TaggedDirect) {
                assert!(name.starts_with(&format!("{}_", format.name())), "{name}");
            } else {
                assert_eq!(name, format.name());
            }
        }
        assert_eq!(seen.len(), Table::ALL.len());
        assert_eq!(
            Table::named("qwen"),
            None,
            "a legacy parser's name is no table"
        );
        assert_eq!(Table::named(""), None);
        for group in GROUPS {
            assert!(Table::ALL.contains(&group.table), "{}", group.model);
        }
    }

    #[test]
    fn a_shared_table_is_one_copy_for_everyone_and_equal_to_a_fresh_build() {
        for table in Table::ALL {
            let shared = table.shared();
            assert!(Arc::ptr_eq(&shared, &table.shared()), "{}", table.name());
            assert_eq!(*shared, table.format(), "{}", table.name());
        }
        for (model, _, _) in groups() {
            let shared = for_model_shared(model).unwrap_or_else(|| panic!("{model}"));
            let again = for_model_shared(model).unwrap_or_else(|| panic!("{model}"));
            assert!(Arc::ptr_eq(&shared, &again), "{model}");
            assert_eq!(Some(&*shared), for_model(model).as_ref(), "{model}");
        }
    }

    #[test]
    fn every_table_stands_at_its_own_index_in_all() {
        for (index, table) in Table::ALL.into_iter().enumerate() {
            assert_eq!(table as usize, index, "{}", table.name());
        }
    }

    /// What a table writes after the thought's close, where it has a thought layout.
    fn after_the_close(format: &Format) -> Option<&str> {
        format
            .layout()
            .and_then(|layout| layout.thought.as_ref())
            .map(|thought| &*thought.after)
    }

    #[test]
    fn every_table_builds_and_takes_its_groups_opener_and_text_after_the_close() {
        for group in GROUPS {
            let format = for_model(group.model).unwrap_or_else(|| panic!("{}", group.model));
            assert_eq!(format.validate(), Ok(()), "{}", group.model);
            let own = group.table.format();
            let expected = group.opener.or_else(|| own.turn_opener());
            assert_eq!(format.turn_opener(), expected, "{}", group.model);
            // A group's own `after` replaces the table's, the close kept; a group with none keeps
            // the table's; a group that names one on a table with no thought layout is refused.
            let expected = group.after.or_else(|| after_the_close(&own));
            assert_eq!(
                after_the_close(&format),
                expected,
                "{}: the text after the thought's close",
                group.model
            );
            if group.after.is_some() {
                assert_eq!(
                    format
                        .layout()
                        .and_then(|layout| layout.thought.as_ref())
                        .and_then(|thought| thought.close.as_deref()),
                    own.layout()
                        .and_then(|layout| layout.thought.as_ref())
                        .and_then(|thought| thought.close.as_deref()),
                    "{}: the close is the table's",
                    group.model
                );
            }
        }
    }

    /// The NVIDIA Nemotron 3 groups and Step 3.5 Flash read with the Qwen 3.5 table, whose template
    /// writes two newlines after the thought's close before a call; theirs write one (bellwether's rendered
    /// `tools-call-arguments-object` for the group: `</think>\n<tool_call>`), which their entries
    /// carry. A forced call written after the close begins with the one newline, and their
    /// thinking-off prompt ends with the bare `<think></think>`, so the newline stays the tag's,
    /// as for the table.
    #[test]
    fn a_nemotron_3_group_writes_its_templates_one_newline_after_the_thoughts_close() {
        use openai_protocol::common::{Function, Tool};
        use serde_json::json;

        use crate::grammar::{GrammarStart, Options};
        let format = for_model("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16").expect("a table");
        let own = Table::Qwen3Tagged.format();
        assert_eq!(after_the_close(&format), Some("\n"));
        assert_eq!(after_the_close(&own), Some("\n\n"));
        let off = "<|im_start|>assistant\n<think></think>";
        assert!(!format.thought_closed(off));
        assert!(!format.reasoning_open(off));
        let tools = vec![Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "get_weather".to_string(),
                description: None,
                parameters: Some(
                    json!({"type": "object", "properties": {"city": {"type": "string"}}}),
                ),
                strict: None,
                extra: Default::default(),
            },
        }];
        for (format, newline) in [(&format, "\n"), (&own, "\n\n")] {
            let tag = format
                .grammar_for(
                    &tools,
                    Options {
                        at_least_one: true,
                        reasoning_open: false,
                        thought_closed: false,
                        one_call: true,
                        start: GrammarStart::AfterReasoning,
                    },
                )
                .expect("a tag")
                .payload();
            assert_eq!(tag["format"]["type"], "sequence");
            assert_eq!(tag["format"]["elements"][0]["type"], "const_string");
            assert_eq!(tag["format"]["elements"][0]["value"], newline);
        }
    }

    #[test]
    fn every_primary_has_an_organisation_and_every_repository_name_is_unique() {
        let mut seen: Vec<String> = Vec::new();
        for group in GROUPS {
            assert_eq!(
                group.model.matches('/').count(),
                1,
                "{}: not an organisation and a repository",
                group.model
            );
            for repository in group.repositories() {
                let lower = repository.to_ascii_lowercase();
                assert!(!seen.contains(&lower), "{repository} is listed twice");
                seen.push(lower);
            }
        }
    }

    #[test]
    fn every_tables_variants_without_reasoning_or_calls_still_validate() {
        for table in Table::ALL {
            let format = table.format();
            let silent = format.clone().without_reasoning();
            silent
                .validate()
                .unwrap_or_else(|e| panic!("{}: without_reasoning: {e}", table.name()));
            assert!(
                (0..silent.states()).all(|state| silent.emits(state) != Emits::Reasoning),
                "{}: a thought state remains",
                table.name()
            );
            // The frame of a message header's table (Inkling's ended message) stays a wrapper in
            // the variant: the space between two messages is not a call's.
            let frame = format.message_frame();
            let unread = format.without_calls();
            unread
                .validate()
                .unwrap_or_else(|e| panic!("{}: without_calls: {e}", table.name()));
            assert_eq!(unread.call_syntax(), None, "{}", table.name());
            assert!(
                (0..unread.states()).all(|state| unread.emits(state) != Emits::Arguments),
                "{}: an arguments state remains",
                table.name()
            );
            assert!(
                (1..unread.states())
                    .all(|state| unread.emits(state) != Emits::Wrapper || frame[state]),
                "{}: a calls wrapper remains",
                table.name()
            );
        }
    }

    #[test]
    fn a_card_marks_its_table_by_each_fact_alone() {
        let none: [&str; 0] = [];
        assert_eq!(
            table_for_card(&["GptOssForCausalLM"], None, "served-name"),
            Some(Table::GptOss)
        );
        assert_eq!(
            table_for_card(&none, Some("gpt_oss"), "served-name"),
            Some(Table::GptOss)
        );
        for id in [
            "openai/gpt-oss-20b",
            "GPT-OSS-120B",
            "/models/my-Gpt-Oss-tune",
        ] {
            assert_eq!(table_for_card(&none, None, id), Some(Table::GptOss), "{id}");
        }
        assert_eq!(
            table_for_card(&["DeepseekV41ForCausalLM"], None, "served-name"),
            Some(Table::DeepSeekV4_1)
        );
        assert_eq!(
            table_for_card(&none, Some("deepseek_v41"), "served-name"),
            Some(Table::DeepSeekV4_1)
        );
        // A fact of the configuration outranks another row's part of the id.
        assert_eq!(
            table_for_card(
                &["DeepseekV41ForCausalLM"],
                None,
                "my-org/dsv41-gpt-oss-distill"
            ),
            Some(Table::DeepSeekV4_1)
        );
    }

    #[test]
    fn a_card_no_row_is_marked_by_finds_no_table() {
        let none: [&str; 0] = [];
        // An architecture and a model type are read as written; only the id part is read in any case.
        assert_eq!(
            table_for_card(&["gptossforcausallm"], Some("GPT_OSS"), "served-name"),
            None
        );
        assert_eq!(
            table_for_card(&["Qwen3ForCausalLM"], Some("qwen3"), "Qwen/Qwen3-8B"),
            None
        );
        assert_eq!(table_for_card(&none, None, "gpt_oss"), None);
        assert_eq!(
            table_for_card(
                &["DeepseekV4ForCausalLM"],
                Some("deepseek_v4"),
                "served-name"
            ),
            None
        );
        assert_eq!(table_for_card(&none, None, ""), None);
        assert!(!holds("anything", ""));
    }

    #[test]
    fn two_rows_say_what_marks_their_families_and_no_fact_marks_both() {
        let marked: Vec<&Row> = ROWS
            .iter()
            .filter(|row| {
                !row.marks.architectures.is_empty()
                    || !row.marks.model_types.is_empty()
                    || row.marks.id_part.is_some()
            })
            .collect();
        let tables: Vec<Table> = marked.iter().map(|row| row.table).collect();
        assert_eq!(tables, [Table::DeepSeekV4_1, Table::GptOss]);
        assert_eq!(Table::named("gpt_oss"), Some(Table::GptOss));
        // The first row a card marks is the one it reads with: each fact must mark one row alone.
        let none: [&str; 0] = [];
        for row in &marked {
            for architecture in row.marks.architectures {
                assert_eq!(table_for_card(&[*architecture], None, ""), Some(row.table));
            }
            for model_type in row.marks.model_types {
                assert_eq!(table_for_card(&none, Some(model_type), ""), Some(row.table));
            }
            if let Some(part) = row.marks.id_part {
                assert_eq!(table_for_card(&none, None, part), Some(row.table));
            }
        }
    }
}
