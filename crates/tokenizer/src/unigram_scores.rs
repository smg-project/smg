//! Reads a Unigram section's scores as `serde_json` does without `float_roundtrip`, since ties
//! between equal-sum splits rest on the last bit of each score and the reference reads them so.

use std::fmt;

use serde::{
    de::{
        self, DeserializeSeed, Error as _, IgnoredAny, MapAccess, SeqAccess, Unexpected, Visitor,
    },
    Deserialize, Deserializer,
};
use serde_json::{value::RawValue, Value};
use tokenizers::models::{unigram::Unigram, ModelWrapper};

/// `map` must yield what the caller read of the section before it knew the kind, put back in front,
/// then the rest; `vocab` is the vocabulary when the caller has read it already.
pub(crate) fn section<'de, A: MapAccess<'de>>(
    mut vocab: Option<Vec<(String, Score)>>,
    mut map: A,
) -> Result<ModelWrapper, A::Error> {
    let mut unk_id: Option<usize> = None;
    let mut byte_fallback = false;
    while let Some(key) = map.next_key::<String>()? {
        match key.as_str() {
            "unk_id" => unk_id = map.next_value()?,
            "byte_fallback" => byte_fallback = map.next_value()?,
            "vocab" => vocab = Some(map.next_value()?),
            "type" => {
                let kind: String = map.next_value()?;
                if kind != "Unigram" {
                    return Err(A::Error::invalid_value(Unexpected::Str(&kind), &"Unigram"));
                }
            }
            _ => {
                map.next_value::<IgnoredAny>()?;
            }
        }
    }
    let vocab = vocab
        .ok_or_else(|| A::Error::custom("Missing vocab"))?
        .into_iter()
        .map(|(piece, Score(score))| (piece, score))
        .collect();
    Unigram::from(vocab, unk_id, byte_fallback)
        .map(ModelWrapper::Unigram)
        .map_err(A::Error::custom)
}

/// The `tokenizers` crate's reader reads scores by its own rule, so the loader reads the section
/// again from the file's text.
pub(crate) fn of_file(content: &str) -> serde_json::Result<ModelWrapper> {
    struct Model(ModelWrapper);

    impl<'de> Deserialize<'de> for Model {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            struct Reader;

            impl<'de> Visitor<'de> for Reader {
                type Value = ModelWrapper;

                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("a Unigram model section")
                }

                fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<ModelWrapper, A::Error> {
                    section(None, map)
                }
            }

            deserializer.deserialize_map(Reader).map(Model)
        }
    }

    #[derive(Deserialize)]
    struct File {
        model: Model,
    }

    serde_json::from_str::<File>(content).map(|file| file.model.0)
}

pub(crate) enum Vocab {
    Scored(Vec<(String, Score)>),
    Other(Value),
}

pub(crate) struct VocabShape;

impl<'de> DeserializeSeed<'de> for VocabShape {
    type Value = Vocab;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Vocab, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for VocabShape {
    type Value = Vocab;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a vocabulary")
    }

    fn visit_seq<S: SeqAccess<'de>>(self, seq: S) -> Result<Vocab, S::Error> {
        Vec::deserialize(de::value::SeqAccessDeserializer::new(seq)).map(Vocab::Scored)
    }

    fn visit_map<M: MapAccess<'de>>(self, map: M) -> Result<Vocab, M::Error> {
        Value::deserialize(de::value::MapAccessDeserializer::new(map)).map(Vocab::Other)
    }
}

pub(crate) struct Score(f64);

impl<'de> Deserialize<'de> for Score {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = Box::<RawValue>::deserialize(deserializer)?;
        read(text.get()).map(Score).ok_or_else(|| {
            D::Error::custom(format_args!(
                "a Unigram score that is no number in range: {}",
                text.get()
            ))
        })
    }
}

/// Mirrors `serde_json`'s parse without `float_roundtrip` step for step, rounding twice; `None` is
/// a text that parser refuses (no number, or out of an `f64`'s range).
fn read(text: &str) -> Option<f64> {
    let (negative, text) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text),
    };
    let (text, written) = match text.split_once(['e', 'E']) {
        Some((text, written)) => (text, Some(written)),
        None => (text, None),
    };
    let (whole, fraction) = match text.split_once('.') {
        Some((whole, fraction)) => (whole, Some(fraction)),
        None => (text, None),
    };
    let padded = whole.len() > 1 && whole.starts_with('0');
    if !digits_only(whole) || padded || !fraction.is_none_or(digits_only) {
        return None;
    }

    let mut significand = 0u64;
    let mut exponent = 0i32;
    for (at, digit) in whole.bytes().enumerate() {
        match gathered(significand, digit) {
            Some(more) => significand = more,
            None => {
                exponent = i32::try_from(whole.len() - at).ok()?;
                break;
            }
        }
    }
    for digit in fraction.unwrap_or_default().bytes() {
        match gathered(significand, digit) {
            Some(more) => {
                significand = more;
                exponent -= 1;
            }
            None => break,
        }
    }
    if let Some(written) = written {
        let (grows, written) = match written.strip_prefix('-') {
            Some(rest) => (false, rest),
            None => (true, written.strip_prefix('+').unwrap_or(written)),
        };
        if !digits_only(written) {
            return None;
        }
        let mut by = 0i32;
        for digit in written.bytes() {
            let more = by
                .checked_mul(10)
                .and_then(|by| by.checked_add(i32::from(digit - b'0')));
            match more {
                Some(more) => by = more,
                None if significand == 0 || !grows => return Some(signed(negative, 0.0)),
                None => return None,
            }
        }
        exponent = if grows {
            exponent.saturating_add(by)
        } else {
            exponent.saturating_sub(by)
        };
    }

    let mut value = significand as f64;
    loop {
        match POWERS_OF_TEN.get(exponent.unsigned_abs() as usize) {
            Some(&power) if exponent >= 0 => {
                value *= power;
                if value.is_infinite() {
                    return None;
                }
                break;
            }
            Some(&power) => {
                value /= power;
                break;
            }
            None if value == 0.0 => break,
            None if exponent >= 0 => return None,
            None => {
                value /= 1e308;
                exponent += 308;
            }
        }
    }
    Some(signed(negative, value))
}

fn digits_only(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit())
}

fn gathered(significand: u64, digit: u8) -> Option<u64> {
    significand
        .checked_mul(10)?
        .checked_add(u64::from(digit - b'0'))
}

fn signed(negative: bool, value: f64) -> f64 {
    if negative {
        -value
    } else {
        value
    }
}

#[rustfmt::skip]
const POWERS_OF_TEN: [f64; 309] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9,
    1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19,
    1e20, 1e21, 1e22, 1e23, 1e24, 1e25, 1e26, 1e27, 1e28, 1e29,
    1e30, 1e31, 1e32, 1e33, 1e34, 1e35, 1e36, 1e37, 1e38, 1e39,
    1e40, 1e41, 1e42, 1e43, 1e44, 1e45, 1e46, 1e47, 1e48, 1e49,
    1e50, 1e51, 1e52, 1e53, 1e54, 1e55, 1e56, 1e57, 1e58, 1e59,
    1e60, 1e61, 1e62, 1e63, 1e64, 1e65, 1e66, 1e67, 1e68, 1e69,
    1e70, 1e71, 1e72, 1e73, 1e74, 1e75, 1e76, 1e77, 1e78, 1e79,
    1e80, 1e81, 1e82, 1e83, 1e84, 1e85, 1e86, 1e87, 1e88, 1e89,
    1e90, 1e91, 1e92, 1e93, 1e94, 1e95, 1e96, 1e97, 1e98, 1e99,
    1e100, 1e101, 1e102, 1e103, 1e104, 1e105, 1e106, 1e107, 1e108, 1e109,
    1e110, 1e111, 1e112, 1e113, 1e114, 1e115, 1e116, 1e117, 1e118, 1e119,
    1e120, 1e121, 1e122, 1e123, 1e124, 1e125, 1e126, 1e127, 1e128, 1e129,
    1e130, 1e131, 1e132, 1e133, 1e134, 1e135, 1e136, 1e137, 1e138, 1e139,
    1e140, 1e141, 1e142, 1e143, 1e144, 1e145, 1e146, 1e147, 1e148, 1e149,
    1e150, 1e151, 1e152, 1e153, 1e154, 1e155, 1e156, 1e157, 1e158, 1e159,
    1e160, 1e161, 1e162, 1e163, 1e164, 1e165, 1e166, 1e167, 1e168, 1e169,
    1e170, 1e171, 1e172, 1e173, 1e174, 1e175, 1e176, 1e177, 1e178, 1e179,
    1e180, 1e181, 1e182, 1e183, 1e184, 1e185, 1e186, 1e187, 1e188, 1e189,
    1e190, 1e191, 1e192, 1e193, 1e194, 1e195, 1e196, 1e197, 1e198, 1e199,
    1e200, 1e201, 1e202, 1e203, 1e204, 1e205, 1e206, 1e207, 1e208, 1e209,
    1e210, 1e211, 1e212, 1e213, 1e214, 1e215, 1e216, 1e217, 1e218, 1e219,
    1e220, 1e221, 1e222, 1e223, 1e224, 1e225, 1e226, 1e227, 1e228, 1e229,
    1e230, 1e231, 1e232, 1e233, 1e234, 1e235, 1e236, 1e237, 1e238, 1e239,
    1e240, 1e241, 1e242, 1e243, 1e244, 1e245, 1e246, 1e247, 1e248, 1e249,
    1e250, 1e251, 1e252, 1e253, 1e254, 1e255, 1e256, 1e257, 1e258, 1e259,
    1e260, 1e261, 1e262, 1e263, 1e264, 1e265, 1e266, 1e267, 1e268, 1e269,
    1e270, 1e271, 1e272, 1e273, 1e274, 1e275, 1e276, 1e277, 1e278, 1e279,
    1e280, 1e281, 1e282, 1e283, 1e284, 1e285, 1e286, 1e287, 1e288, 1e289,
    1e290, 1e291, 1e292, 1e293, 1e294, 1e295, 1e296, 1e297, 1e298, 1e299,
    1e300, 1e301, 1e302, 1e303, 1e304, 1e305, 1e306, 1e307, 1e308,
];

#[cfg(test)]
mod tests {
    use tokenizers::models::ModelWrapper;

    use super::read;
    use crate::{huggingface::HuggingFaceTokenizer, traits::Encoder, word_cache::LateBoundModel};

    /// The twelfth is one bit beside the nearest float; the fifteenth takes a fraction digit after
    /// it dropped a whole one.
    const READ: &[(&str, Option<u64>)] = &[
        ("0", Some(0x0000_0000_0000_0000)),
        ("-0", Some(0x8000_0000_0000_0000)),
        ("7", Some(0x401c_0000_0000_0000)),
        ("-12", Some(0xc028_0000_0000_0000)),
        ("0.5", Some(0x3fe0_0000_0000_0000)),
        ("-2.5", Some(0xc004_0000_0000_0000)),
        ("123.456", Some(0x405e_dd2f_1a9f_be77)),
        ("0.000001", Some(0x3eb0_c6f7_a0b5_ed8d)),
        ("1e3", Some(0x408f_4000_0000_0000)),
        ("1E-2", Some(0x3f84_7ae1_47ae_147b)),
        ("1.5e+2", Some(0x4062_c000_0000_0000)),
        ("-1.1695698339729451", Some(0xbff2_b68e_dbb4_d4c9)),
        ("0.12345678901234567890123", Some(0x3fbf_9add_3746_f65f)),
        (
            "123456789012345678901234567890",
            Some(0x45f8_ee90_ff6c_373e),
        ),
        ("18446744073709551616.3", Some(0x43f0_0000_0000_0000)),
        ("1e22", Some(0x4480_f0cf_064d_d592)),
        ("1e23", Some(0x44b5_2d02_c7e1_4af6)),
        ("1.7976931348623157e308", Some(0x7fef_ffff_ffff_ffff)),
        ("1e-320", Some(0x0000_0000_0000_07e8)),
        ("5e-324", Some(0x0000_0000_0000_0001)),
        ("1e400", None),
        ("0e999999999999", Some(0x0000_0000_0000_0000)),
        ("1e-999999999999", Some(0x0000_0000_0000_0000)),
        ("1e999999999999", None),
        ("-1.5e-400", Some(0x8000_0000_0000_0000)),
    ];

    /// The second literal is exactly twice the first as read by the plain rule; the nearest float
    /// to the first is one bit closer to zero and would break the tie.
    const TIED: &str = r#"{"type":"Unigram","unk_id":0,"vocab":[["<unk>",0.0],["a",-1.1695698339729451],["aa",-2.3391396679458905]],"byte_fallback":false}"#;

    const TIED_OLD: &str = r#"{"unk_id":0,"vocab":[["<unk>",0.0],["a",-1.1695698339729451],["aa",-2.3391396679458905]]}"#;

    fn load(model: &str) -> Result<HuggingFaceTokenizer, String> {
        let dir = tempfile::tempdir().expect("a temporary directory");
        let path = dir.path().join("tokenizer.json");
        let file = format!(
            r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{model}}}"#
        );
        std::fs::write(&path, file).expect("the file is written");
        HuggingFaceTokenizer::from_file(path.to_str().expect("a UTF-8 path"))
            .map_err(|error| error.to_string())
    }

    fn ids(tokenizer: &HuggingFaceTokenizer, text: &str) -> Vec<u32> {
        tokenizer
            .encode(text, false)
            .expect("the text encodes")
            .token_ids()
            .to_vec()
    }

    #[test]
    fn a_number_reads_as_the_plain_parser_reads_it() {
        for &(text, bits) in READ {
            assert_eq!(read(text).map(f64::to_bits), bits, "{text}");
        }
    }

    #[test]
    fn what_is_no_number_is_refused() {
        for text in [
            "", "-", "null", "true", "\"1\"", "[1]", "1.", ".5", "1e", "1e+", "0x10", "1 ", "+1",
            "01", "-00.5",
        ] {
            assert_eq!(read(text), None, "{text:?}");
        }
    }

    #[test]
    fn the_scores_of_a_section_are_the_plain_rules() {
        for section in [TIED, TIED_OLD] {
            scores_of(section);
        }
    }

    fn scores_of(section: &str) {
        let model: LateBoundModel = serde_json::from_str(section).expect("the section reads");
        let ModelWrapper::Unigram(unigram) = ModelWrapper::from(model) else {
            panic!("the section builds a Unigram model");
        };
        let scores: Vec<u64> = unigram.iter().map(|(_, score)| score.to_bits()).collect();
        assert_eq!(
            scores,
            [0, 0xbff2_b68e_dbb4_d4c9, 0xc002_b68e_dbb4_d4c9],
            "the reference reads the second score one bit beside the nearest float"
        );
    }

    #[test]
    fn a_tie_under_the_plain_rule_stays_a_tie() {
        for section in [TIED, TIED_OLD] {
            let tokenizer = load(section).expect("the file loads");
            assert_eq!(ids(&tokenizer, "aa"), [2], "{section}");
            assert_eq!(ids(&tokenizer, "aaa"), [1, 2], "{section}");
        }
    }

    #[test]
    fn a_key_no_section_has_does_not_change_the_scores_wherever_it_stands() {
        let in_front = TIED.replacen('{', r#"{"metadata":{},"#, 1);
        let behind = TIED.replacen(
            r#""type":"Unigram","#,
            r#""type":"Unigram","metadata":{},"#,
            1,
        );
        let in_front_of_an_old_file = TIED_OLD.replacen('{', r#"{"metadata":{},"#, 1);
        for section in [in_front, behind, in_front_of_an_old_file] {
            assert!(section.contains("metadata"), "{section}");
            let tokenizer = load(&section).expect("the file loads");
            assert_eq!(ids(&tokenizer, "aa"), [2], "{section}");
            assert_eq!(ids(&tokenizer, "aaa"), [1, 2], "{section}");
        }
    }

    #[test]
    fn a_key_of_another_kind_leaves_the_scores_of_a_section_that_names_its_kind() {
        for entry in [
            r#""dropout":null"#,
            r#""unk_token":"<unk>""#,
            r#""continuing_subword_prefix":"""#,
            r#""end_of_word_suffix":"""#,
            r#""fuse_unk":false"#,
            r#""ignore_merges":false"#,
            r#""merges":[]"#,
            r#""max_input_chars_per_word":100"#,
        ] {
            let in_front = TIED.replacen('{', &format!("{{{entry},"), 1);
            let behind = TIED.replacen(
                r#""type":"Unigram","#,
                &format!(r#""type":"Unigram",{entry},"#),
                1,
            );
            for section in [in_front, behind] {
                assert!(section.contains(entry), "{section}");
                let tokenizer = load(&section).expect("the file loads");
                assert_eq!(ids(&tokenizer, "aa"), [2], "{section}");
                assert_eq!(ids(&tokenizer, "aaa"), [1, 2], "{section}");
            }
        }
    }

    #[test]
    fn merges_in_front_of_type_leave_the_scores_of_a_unigram_section() {
        for section in [
            TIED.replacen('{', r#"{"dropout":null,"merges":[],"#, 1),
            TIED.replacen('{', r#"{"merges":[["a","a"]],"#, 1),
        ] {
            let tokenizer = load(&section).expect("the file loads");
            assert_eq!(ids(&tokenizer, "aa"), [2], "{section}");
            assert_eq!(ids(&tokenizer, "aaa"), [1, 2], "{section}");
        }
    }

    #[test]
    fn a_vocabulary_in_front_of_type_leaves_the_scores_of_a_unigram_section() {
        let vocab = ENTRIES[2];
        for section in [
            format!(r#"{{"unk_token":"<unk>","unk_id":0,{vocab},"type":"Unigram"}}"#),
            format!(r#"{{"dropout":null,"unk_id":0,{vocab}}}"#),
        ] {
            let tokenizer = load(&section).expect("the file loads");
            assert_eq!(ids(&tokenizer, "aa"), [2], "{section}");
            assert_eq!(ids(&tokenizer, "aaa"), [1, 2], "{section}");
        }
    }

    const ENTRIES: [&str; 4] = [
        r#""type":"Unigram""#,
        r#""unk_id":0"#,
        r#""vocab":[["<unk>",0.0],["a",-1.1695698339729451],["aa",-2.3391396679458905]]"#,
        r#""byte_fallback":false"#,
    ];

    fn orders(entries: &[&str]) -> Vec<String> {
        fn extend(order: &mut Vec<usize>, entries: usize, all: &mut Vec<Vec<usize>>) {
            if order.len() == entries {
                all.push(order.clone());
                return;
            }
            for entry in 0..entries {
                if !order.contains(&entry) {
                    order.push(entry);
                    extend(order, entries, all);
                    order.pop();
                }
            }
        }
        let mut all = Vec::new();
        extend(&mut Vec::new(), entries.len(), &mut all);
        all.iter()
            .map(|order| {
                let section: Vec<&str> = order.iter().map(|&entry| entries[entry]).collect();
                format!("{{{}}}", section.join(","))
            })
            .collect()
    }

    #[test]
    fn a_section_in_any_key_order_has_the_same_scores() {
        let named = orders(&ENTRIES);
        let unnamed = orders(&ENTRIES[1..]);
        let oldest = orders(&ENTRIES[1..3]);
        assert_eq!((named.len(), unnamed.len(), oldest.len()), (24, 6, 2));
        for section in named.iter().chain(&unnamed).chain(&oldest) {
            scores_of(section);
            let tokenizer = load(section).expect("the file loads");
            assert_eq!(ids(&tokenizer, "aa"), [2], "{section}");
        }
    }

    #[test]
    fn a_section_that_cannot_be_read_says_why() {
        for (model, why) in [
            (r#"{"type":"Unigram","unk_id":0}"#, "Missing vocab"),
            (
                r#"{"unk_id":0,"vocab":[["<unk>",0.0]],"type":"BPE"}"#,
                "expected Unigram",
            ),
            (
                r#"{"type":"Unigram","unk_id":0,"vocab":[["<unk>","0.0"]]}"#,
                "a Unigram score that is no number in range: \"0.0\"",
            ),
            (
                r#"{"type":"Unigram","unk_id":0,"vocab":[["<unk>",1e400]]}"#,
                "a Unigram score that is no number in range: 1e400",
            ),
        ] {
            let error = load(model).err().expect("the file is refused");
            assert!(error.contains(why), "{model}: {error}");
        }
    }
}
