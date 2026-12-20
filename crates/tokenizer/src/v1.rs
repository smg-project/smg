//! Optional v1 encode acceleration. Keep model loading/configuration, decoding
//! and streaming in the existing wrapper so there is one source of semantics.

use anyhow::{anyhow, Result};
use serde::Serialize;
use serde_json::Value;
use tokenizers::{models::ModelWrapper, pre_tokenizers::PreTokenizerWrapper, Model};
use tokenizers_v1::{
    models::bpe::PipelineBPE,
    pipeline::{
        EncodeOptions, Inputs, PipelineModel, PipelineNormalizer, PipelinePostProcessor,
        PipelinePreTokenizer, PipelineTokenizer,
    },
    pre_tokenizers::split::Search,
    SplitDelimiterBehavior,
};

use crate::{
    encode_path::Declined,
    traits::{Encoder, Encoding},
    word_cache::{ModelView, TokenizerOf},
};

pub(crate) struct V1Encoder {
    pipeline: PipelineTokenizer,
    encode_special_tokens: bool,
}

fn has_metaspace(pre: Option<&PreTokenizerWrapper>) -> bool {
    match pre {
        Some(PreTokenizerWrapper::Metaspace(_)) => true,
        Some(PreTokenizerWrapper::Sequence(sequence)) => sequence
            .as_ref()
            .iter()
            .any(|step| matches!(step, PreTokenizerWrapper::Metaspace(_))),
        _ => false,
    }
}

/// Whether `after` (matched after normalization) holds `raw` (matched on the raw text) or ends with
/// a prefix of it. If so, cutting both kinds in one pass would take `after` where the reference's
/// raw pass, which runs first, takes `raw`.
fn reaches_into(after: &str, raw: &str) -> bool {
    let (after, raw) = (after.as_bytes(), raw.as_bytes());
    after.windows(raw.len()).any(|window| window == raw)
        || (1..after.len()).any(|at| raw.starts_with(&after[at..]))
}

/// The pipeline cuts raw added tokens before the normalizers and the others after, while the
/// reference cuts both first; with no normalizer and a lowered `Metaspace` the raw pass gives the
/// reference's order.
fn added_tokens_cut_raw<M: Model>(tokenizer: &TokenizerOf<M>) -> Result<bool, Declined> {
    if tokenizer.get_normalizer().is_some() || !has_metaspace(tokenizer.get_pre_tokenizer()) {
        return Ok(false);
    }
    let added = tokenizer.get_added_vocabulary().get_added_tokens_decoder();
    let after_normalization: Vec<&str> = added
        .values()
        .filter(|token| token.normalized)
        .map(|token| token.content.as_str())
        .collect();
    if after_normalization.is_empty() {
        return Ok(false);
    }
    if tokenizer.get_encode_special_tokens() {
        return Err(Declined::from(
            "encode_special_tokens is set, with added tokens matched after normalization under a \
             Metaspace pre-tokenizer (the reader lowers Metaspace into a normalizer, so the two \
             kinds would be cut in one pass, which moves past a special token the reference leaves \
             as text)",
        ));
    }
    if let Some(token) = added.values().find(|token| token.single_word) {
        return Err(Declined::from(format!(
            "the added token {:?} has single_word, with added tokens matched after normalization \
             under a Metaspace pre-tokenizer (the reader lowers Metaspace into a normalizer, so the \
             two kinds would be cut in one pass, which judges a word boundary against the token \
             after it where the reference judges it at the end of a piece)",
            token.content
        )));
    }
    let raw: Vec<&str> = added
        .values()
        .filter(|token| !token.normalized)
        .map(|token| token.content.as_str())
        .collect();
    let whitespace = |c: char| c.is_whitespace();
    let lstrip_raw = added
        .values()
        .find(|token| !token.normalized && token.lstrip);
    let rstrip_after = added
        .values()
        .find(|token| token.normalized && token.rstrip);
    let strip_and_neighbour = lstrip_raw
        .zip(
            after_normalization
                .iter()
                .find(|content| content.ends_with(whitespace)),
        )
        .or_else(|| rstrip_after.zip(raw.iter().find(|content| content.starts_with(whitespace))));
    if let Some((strip, neighbour)) = strip_and_neighbour {
        return Err(Declined::from(format!(
            "the added token {:?}'s strip could take whitespace held by the content of \
             {neighbour:?}, with added tokens matched after normalization under a Metaspace \
             pre-tokenizer (the reader lowers Metaspace into a normalizer, so the two kinds would \
             be cut in one pass, which gives the whitespace to whichever match comes first where \
             the reference cuts the raw token first)",
            strip.content
        )));
    }
    if let Some((after, raw)) = after_normalization
        .iter()
        .flat_map(|after| raw.iter().map(move |raw| (*after, *raw)))
        .find(|(after, raw)| reaches_into(after, raw))
    {
        return Err(Declined::from(format!(
            "the added token {after:?}, matched after normalization, could reach into the raw \
             one {raw:?} under a Metaspace pre-tokenizer (the reader lowers Metaspace into a \
             normalizer, so the two kinds would be cut in one pass)"
        )));
    }
    tracing::debug!(
        tokens = after_normalization.len(),
        "the added tokens matched after normalization are handed to the v1 pipeline as raw ones: \
         no normalizer, and a Metaspace pre-tokenizer the reader lowers into one"
    );
    Ok(true)
}

fn with_added_tokens_raw(json: &str) -> Result<String> {
    let mut tokenizer: Value = serde_json::from_str(json)?;
    let tokens = tokenizer
        .get_mut("added_tokens")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| anyhow!("the serialized tokenizer has no added_tokens array"))?;
    for token in tokens.iter_mut() {
        token
            .as_object_mut()
            .ok_or_else(|| anyhow!("an added token is not an object"))?
            .insert("normalized".to_owned(), Value::Bool(false));
    }
    Ok(tokenizer.to_string())
}

// The RC reader can accept a Split without a usable regex engine, so check the constructed
// pipeline, including its fused DeepSeek sequence, before selecting it.
fn supported_splits(pre: &PipelinePreTokenizer) -> bool {
    match pre {
        PipelinePreTokenizer::Split(split) => {
            !matches!(split.search, Search::Unavailable)
                || (split.grammar().is_some()
                    && split.behavior == SplitDelimiterBehavior::Isolated
                    && !split.invert)
        }
        PipelinePreTokenizer::Sequence(sequence) => {
            sequence.is_deepseek() || sequence.pre_tokenizers().iter().all(supported_splits)
        }
        _ => true,
    }
}

// The RC normalizer enum has no Clone implementation.
fn clone_normalizer(n: &PipelineNormalizer) -> PipelineNormalizer {
    match n {
        PipelineNormalizer::Metaspace(n) => PipelineNormalizer::Metaspace(n.clone()),
        PipelineNormalizer::Replace(n) => PipelineNormalizer::Replace(n.clone()),
        PipelineNormalizer::Prepend(n) => PipelineNormalizer::Prepend(n.clone()),
        PipelineNormalizer::Strip(n) => PipelineNormalizer::Strip(*n),
        PipelineNormalizer::Lowercase(n) => PipelineNormalizer::Lowercase(*n),
        PipelineNormalizer::ByteLevel(n) => PipelineNormalizer::ByteLevel(n.clone()),
        PipelineNormalizer::Bert(n) => PipelineNormalizer::Bert(*n),
        PipelineNormalizer::StripAccents(n) => PipelineNormalizer::StripAccents(n.clone()),
        PipelineNormalizer::NFC(n) => PipelineNormalizer::NFC(*n),
        PipelineNormalizer::NFD(n) => PipelineNormalizer::NFD(*n),
        PipelineNormalizer::NFKC(n) => PipelineNormalizer::NFKC(*n),
        PipelineNormalizer::NFKD(n) => PipelineNormalizer::NFKD(*n),
        PipelineNormalizer::Nmt(n) => PipelineNormalizer::Nmt(*n),
        PipelineNormalizer::Precompiled(n) => PipelineNormalizer::Precompiled(n.clone()),
    }
}

impl V1Encoder {
    pub(crate) fn from_tokenizer<M: Model + ModelView + Serialize>(
        tokenizer: &TokenizerOf<M>,
        cache_capacity: usize,
    ) -> Result<Self, Declined> {
        let ModelWrapper::BPE(bpe) = tokenizer.get_model().wrapper() else {
            return Err(Declined::from("the model is not BPE"));
        };
        if bpe.dropout.is_some_and(|p| p > 0.0) {
            return Err(Declined::from("BPE dropout is set"));
        }
        if tokenizer.get_padding().is_some() {
            return Err(Declined::from("padding is configured"));
        }
        if tokenizer.get_truncation().is_some() {
            return Err(Declined::from("truncation is configured"));
        }
        let cut_raw = added_tokens_cut_raw(tokenizer)?;
        // Serialize AFTER config.json/tokenizer_config.json overrides, including
        // BOS/EOS processing. Loading the original file here would lose them.
        let build = || -> Result<PipelineTokenizer> {
            let json = tokenizer
                .to_string(false)
                .map_err(|e| anyhow!(e.to_string()))?;
            let json = if cut_raw {
                with_added_tokens_raw(&json)?
            } else {
                json
            };
            let canonical = tokenizers_v1::canonicalize_str(&json)?;
            let pipeline =
                tokenizers_v1::from_json(&canonical).map_err(|e| anyhow!(e.to_string()))?;
            anyhow::ensure!(
                supported_splits(pipeline.get_pre_tokenizer()),
                "Split has no usable regex backend"
            );
            // A tokenizer.json carries no BPE cache bound, so the RC reader builds the model
            // without one: rebuild just the model with the wrapper's bound.
            let PipelineModel::BPE(model) = pipeline.get_model() else {
                return Err(anyhow!("expected a BPE pipeline"));
            };
            let mut config = model.to_config().map_err(|e| anyhow!(e.to_string()))?;
            config.cache_capacity = cache_capacity;
            let model = PipelineBPE::from_config(config).map_err(|e| anyhow!(e.to_string()))?;
            Ok(PipelineTokenizer::from_parts(
                pipeline.get_added_vocabulary().clone(),
                pipeline
                    .get_normalizers()
                    .iter()
                    .map(clone_normalizer)
                    .collect(),
                pipeline.get_pre_tokenizer().clone(),
                PipelineModel::BPE(model),
                PipelinePostProcessor {
                    single: pipeline.get_post_processor().single.clone(),
                    pair: pipeline.get_post_processor().pair.clone(),
                },
                pipeline.get_decoder().cloned(),
                pipeline.get_role_to_token().clone(),
                pipeline.get_padding().cloned(),
                pipeline.get_truncation().cloned(),
            ))
        };
        match build() {
            Ok(pipeline) => Ok(Self {
                pipeline,
                encode_special_tokens: tokenizer.get_encode_special_tokens(),
            }),
            Err(error) => Err(Declined::from(error.to_string())),
        }
    }

    fn run(&self, inputs: impl Into<Inputs>, add_special_tokens: bool) -> Result<Vec<Encoding>> {
        let options = EncodeOptions {
            add_special_tokens,
            encode_special_tokens: self.encode_special_tokens,
            ..Default::default()
        };
        self.pipeline
            .encode(inputs, &options)
            .wait()
            .map_err(|e| anyhow!("tokenizers v1 encoding failed: {e}"))
            .map(|encodings| {
                encodings
                    .into_iter()
                    .map(|e| Encoding::Plain(e.ids().iter().map(|token| token.id()).collect()))
                    .collect()
            })
    }
}

impl Encoder for V1Encoder {
    fn encode(&self, input: &str, add_special_tokens: bool) -> Result<Encoding> {
        // CachedTokenizer already fans out on Rayon workers, so calls there stay serial instead of
        // nesting the v1 pool.
        if input.len() < 16 * 1024
            || rayon::current_thread_index().is_some()
            || !tokenizers_v1::parallelism::get_parallelism()
            || tokenizers_v1::parallelism::num_threads() == 1
        {
            let options = EncodeOptions {
                add_special_tokens,
                encode_special_tokens: self.encode_special_tokens,
                ..Default::default()
            };
            let mut ids = Vec::with_capacity(input.len());
            self.pipeline
                .encode_into(input, &options, &mut ids)
                .map_err(|e| anyhow!("tokenizers v1 encoding failed: {e}"))?;
            return Ok(Encoding::Plain(
                ids.into_iter().map(|token| token.id()).collect(),
            ));
        }
        self.run(input, add_special_tokens)?
            .pop()
            .ok_or_else(|| anyhow!("tokenizers v1 returned no encoding for one input"))
    }

    fn encode_batch(&self, inputs: &[&str], add_special_tokens: bool) -> Result<Vec<Encoding>> {
        self.run(inputs, add_special_tokens)
    }
}
