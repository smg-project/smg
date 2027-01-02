use std::sync::atomic::{AtomicUsize, Ordering};

use llm_tokenizer::{
    traits::{Encoding, Tokenizer},
    SpecialTokens,
};

/// A tokenizer whose tokens are characters (`id = char as u32`), so an engine stream scripted as
/// text decodes with no model's vocabulary.
#[derive(Default)]
pub(crate) struct CharacterTokenizer {
    special_tokens: SpecialTokens,
    pub(crate) eager_steps: AtomicUsize,
    eos: Vec<u32>,
}

impl CharacterTokenizer {
    /// Test-only: the benchmark decodes with no stop, so the integration build leaves it out.
    #[cfg(test)]
    pub(crate) fn with_eos(eos: Vec<u32>) -> Self {
        Self {
            eos,
            ..Self::default()
        }
    }
}

impl llm_tokenizer::traits::Encoder for CharacterTokenizer {
    fn encode(&self, text: &str, _add_special_tokens: bool) -> anyhow::Result<Encoding> {
        Ok(Encoding::Plain(text.chars().map(u32::from).collect()))
    }

    fn encode_batch(
        &self,
        texts: &[&str],
        add_special_tokens: bool,
    ) -> anyhow::Result<Vec<Encoding>> {
        texts
            .iter()
            .map(|text| self.encode(text, add_special_tokens))
            .collect()
    }
}

impl llm_tokenizer::traits::Decoder for CharacterTokenizer {
    fn decoded_token_bytes(&self, id: u32, _skip_special_tokens: bool) -> Option<&[u8]> {
        const ASCII: [u8; 128] = {
            let mut bytes = [0; 128];
            let mut i = 0;
            while i < bytes.len() {
                bytes[i] = i as u8;
                i += 1;
            }
            bytes
        };
        ASCII.get(id as usize).map(std::slice::from_ref)
    }

    fn decode_step_eager(
        &self,
        token_id: u32,
        ids: &mut Vec<u32>,
        prefix: &mut String,
        prefix_index: &mut usize,
        skip_special_tokens: bool,
    ) -> anyhow::Result<Option<String>> {
        self.eager_steps.fetch_add(1, Ordering::Relaxed);
        self.decode_step(token_id, ids, prefix, prefix_index, skip_special_tokens)
    }

    fn decode(&self, ids: &[u32], _skip_special_tokens: bool) -> anyhow::Result<String> {
        ids.iter()
            .map(|id| char::from_u32(*id).ok_or_else(|| anyhow::anyhow!("invalid character token")))
            .collect()
    }
}

impl Tokenizer for CharacterTokenizer {
    fn vocab_size(&self) -> usize {
        128
    }

    fn get_special_tokens(&self) -> &SpecialTokens {
        &self.special_tokens
    }

    fn eos_token_ids(&self) -> &[u32] {
        &self.eos
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        token.chars().next().map(u32::from)
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        char::from_u32(id).map(|character| character.to_string())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// [`CharacterTokenizer`] with each of its markers as one token, as a model's vocabulary has a
/// thought's or a table's: the marker at `index` is the token `FIRST_MARKER + index`.
pub(crate) struct MarkerTokens {
    markers: Vec<String>,
    characters: CharacterTokenizer,
}

/// Past every character.
const FIRST_MARKER: u32 = 0x11_0000;

impl MarkerTokens {
    pub(crate) fn new<M: Into<String>>(markers: impl IntoIterator<Item = M>) -> Self {
        Self {
            markers: markers.into_iter().map(Into::into).collect(),
            characters: CharacterTokenizer::default(),
        }
    }

    fn marker(&self, id: u32) -> Option<&str> {
        let at = id.checked_sub(FIRST_MARKER)? as usize;
        self.markers.get(at).map(String::as_str)
    }

    fn id(&self, marker: &str) -> Option<u32> {
        let at = self.markers.iter().position(|known| known == marker)?;
        Some(FIRST_MARKER + at as u32)
    }
}

impl llm_tokenizer::traits::Encoder for MarkerTokens {
    fn encode(&self, text: &str, _add_special_tokens: bool) -> anyhow::Result<Encoding> {
        let mut ids = Vec::new();
        let mut rest = text;
        while let Some(character) = rest.chars().next() {
            let marker = self
                .markers
                .iter()
                .filter(|marker| rest.starts_with(marker.as_str()))
                .max_by_key(|marker| marker.len());
            let (id, len) = match marker.and_then(|marker| Some((self.id(marker)?, marker.len()))) {
                Some(marked) => marked,
                None => (u32::from(character), character.len_utf8()),
            };
            ids.push(id);
            rest = &rest[len..];
        }
        Ok(Encoding::Plain(ids))
    }

    fn encode_batch(
        &self,
        texts: &[&str],
        add_special_tokens: bool,
    ) -> anyhow::Result<Vec<Encoding>> {
        texts
            .iter()
            .map(|text| self.encode(text, add_special_tokens))
            .collect()
    }
}

impl llm_tokenizer::traits::Decoder for MarkerTokens {
    fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> anyhow::Result<String> {
        ids.iter()
            .map(|&id| match self.marker(id) {
                Some(marker) => Ok(marker.to_string()),
                None => self.characters.decode(&[id], skip_special_tokens),
            })
            .collect()
    }
}

impl Tokenizer for MarkerTokens {
    fn vocab_size(&self) -> usize {
        self.characters.vocab_size() + self.markers.len()
    }

    fn get_special_tokens(&self) -> &SpecialTokens {
        self.characters.get_special_tokens()
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.id(token)
            .or_else(|| self.characters.token_to_id(token))
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        llm_tokenizer::traits::Decoder::decode(self, &[id], false).ok()
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}
