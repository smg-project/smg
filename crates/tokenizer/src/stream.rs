use std::sync::Arc;

use anyhow::Result;

use crate::traits::{self, TokenIdType};

const INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET: usize = 5;

/// Turns a stream of generated token ids into text chunks, one token at a time.
pub struct DecodeStream {
    tokenizer: Arc<dyn traits::Tokenizer>,

    skip_special_tokens: bool,

    all_token_ids: Vec<TokenIdType>,

    prefix_offset: usize,
    read_offset: usize,
    prefix_text_len: Option<usize>,
}

impl DecodeStream {
    pub fn new(
        tokenizer: Arc<dyn traits::Tokenizer>,
        prompt_token_ids: &[TokenIdType],
        skip_special_tokens: bool,
    ) -> Self {
        let num_input_tokens = prompt_token_ids.len();
        let prompt_token_ids = prompt_token_ids.to_vec();
        Self {
            tokenizer,
            skip_special_tokens,
            all_token_ids: prompt_token_ids,
            prefix_offset: num_input_tokens
                .saturating_sub(INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET),
            read_offset: num_input_tokens,
            prefix_text_len: (num_input_tokens == 0).then_some(0),
        }
    }

    /// Returning `None` means the given id is not enough to produce a chunk.
    #[inline]
    pub fn step(&mut self, id: TokenIdType) -> Result<Option<String>> {
        self.all_token_ids.push(id);

        let prefix_len = if let Some(len) = self.prefix_text_len {
            len
        } else {
            let prefix = &self.all_token_ids[self.prefix_offset..self.read_offset];
            let len = self
                .tokenizer
                .decode(prefix, self.skip_special_tokens)?
                .len();
            self.prefix_text_len = Some(len);
            len
        };

        let new_text = self.tokenizer.decode(
            &self.all_token_ids[self.prefix_offset..],
            self.skip_special_tokens,
        )?;

        if new_text.len() > prefix_len && !new_text.ends_with("�") {
            // Find the nearest char boundary at or before prefix_len
            // to avoid panicking on multi-byte UTF-8 sequences
            let mut split_at = prefix_len;
            while !new_text.is_char_boundary(split_at) && split_at > 0 {
                split_at -= 1;
            }

            let new_len = new_text.len();
            let new_text = if split_at == 0 {
                new_text
            } else {
                new_text[split_at..].to_string()
            };

            self.prefix_text_len = (self.prefix_offset == self.read_offset).then_some(new_len);
            self.prefix_offset = self.read_offset;
            self.read_offset = self.all_token_ids.len();

            Ok(Some(new_text))
        } else {
            Ok(None)
        }
    }

    /// Steps through `token_ids` in order and returns the chunks they complete.
    pub fn step_batch(&mut self, token_ids: &[u32]) -> Result<Vec<String>> {
        let mut chunks = Vec::with_capacity(token_ids.len());

        for &token_id in token_ids {
            if let Some(text) = self.step(token_id)? {
                chunks.push(text);
            }
        }

        Ok(chunks)
    }

    /// End the stream, returning complete text still held by the decoder.
    pub fn flush(&mut self) -> Result<Option<String>> {
        if self.read_offset < self.all_token_ids.len() {
            let mut token_ids = self.all_token_ids[self.read_offset..].to_vec();
            let mut prefix = String::new();
            let mut prefix_index = 0;
            let remaining = self
                .tokenizer
                .finish_decode(
                    &mut token_ids,
                    &mut prefix,
                    &mut prefix_index,
                    self.skip_special_tokens,
                )?
                .into_text();

            self.read_offset = self.all_token_ids.len();
            self.prefix_text_len = None;

            if !remaining.is_empty() {
                return Ok(Some(remaining));
            }
        }

        Ok(None)
    }

    /// The prompt tokens followed by every token stepped so far.
    pub fn tokens(&self) -> &[u32] {
        &self.all_token_ids
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use anyhow::Result;
    use tokenizers::{
        decoders::byte_level::ByteLevel as ByteLevelDecoder,
        models::bpe::{Merges, Vocab, BPE},
        pre_tokenizers::byte_level::ByteLevel as ByteLevelPreTokenizer,
        AddedToken, Tokenizer as HfTokenizer,
    };

    use super::*;
    use crate::{
        huggingface::HuggingFaceTokenizer,
        traits::{Decoder, Encoder, Encoding, SpecialTokens, Tokenizer as TokenizerTrait},
    };

    type DecodeFn = Box<dyn Fn(&[TokenIdType], bool) -> String + Send + Sync>;

    struct CountingDecoder {
        special_tokens: SpecialTokens,
        calls: Mutex<Vec<Vec<TokenIdType>>>,
        decode_fn: DecodeFn,
    }

    impl CountingDecoder {
        fn new(f: impl Fn(&[TokenIdType], bool) -> String + Send + Sync + 'static) -> Arc<Self> {
            Arc::new(Self {
                special_tokens: SpecialTokens::default(),
                calls: Mutex::new(Vec::new()),
                decode_fn: Box::new(f),
            })
        }

        fn take_calls(&self) -> Vec<Vec<TokenIdType>> {
            std::mem::take(&mut *self.calls.lock().unwrap())
        }
    }

    impl Encoder for CountingDecoder {
        fn encode(&self, _input: &str, _add_special_tokens: bool) -> Result<Encoding> {
            Ok(Encoding::Plain(Vec::new()))
        }

        fn encode_batch(&self, inputs: &[&str], add_special_tokens: bool) -> Result<Vec<Encoding>> {
            inputs
                .iter()
                .map(|s| self.encode(s, add_special_tokens))
                .collect()
        }
    }

    impl Decoder for CountingDecoder {
        fn decode(&self, token_ids: &[TokenIdType], skip_special_tokens: bool) -> Result<String> {
            self.calls.lock().unwrap().push(token_ids.to_vec());
            Ok((self.decode_fn)(token_ids, skip_special_tokens))
        }
    }

    impl TokenizerTrait for CountingDecoder {
        fn vocab_size(&self) -> usize {
            256
        }

        fn get_special_tokens(&self) -> &SpecialTokens {
            &self.special_tokens
        }

        fn token_to_id(&self, _token: &str) -> Option<TokenIdType> {
            None
        }

        fn id_to_token(&self, _id: TokenIdType) -> Option<String> {
            None
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    fn bytes_lossy(ids: &[TokenIdType]) -> String {
        let raw: Vec<u8> = ids.iter().map(|&b| b as u8).collect();
        String::from_utf8_lossy(&raw).into_owned()
    }

    fn reference_step(
        tokenizer: &Arc<dyn TokenizerTrait>,
        all_token_ids: &mut Vec<TokenIdType>,
        prefix_offset: &mut usize,
        read_offset: &mut usize,
        skip_special_tokens: bool,
        id: TokenIdType,
    ) -> Option<String> {
        all_token_ids.push(id);
        let prefix_text = tokenizer
            .decode(
                &all_token_ids[*prefix_offset..*read_offset],
                skip_special_tokens,
            )
            .unwrap();
        let new_text = tokenizer
            .decode(&all_token_ids[*prefix_offset..], skip_special_tokens)
            .unwrap();
        if new_text.len() > prefix_text.len() && !new_text.ends_with("�") {
            let mut split_at = prefix_text.len();
            while !new_text.is_char_boundary(split_at) && split_at > 0 {
                split_at -= 1;
            }
            let chunk = new_text[split_at..].to_string();
            *prefix_offset = *read_offset;
            *read_offset = all_token_ids.len();
            Some(chunk)
        } else {
            None
        }
    }

    fn synthetic_byte_level_tokenizer() -> Arc<dyn TokenizerTrait> {
        let mut vocab = Vocab::default();
        for ch in ByteLevelPreTokenizer::alphabet() {
            let next = vocab.len() as u32;
            vocab.insert(ch.to_string(), next);
        }
        let pairs = [
            ("t", "h"),
            ("th", "e"),
            ("Ġ", "t"),
            ("Ġt", "h"),
            ("Ġth", "e"),
            ("Ã", "©"),
            ("ð", "Ł"),
        ];
        let mut merges = Merges::new();
        for (a, b) in pairs {
            let next = vocab.len() as u32;
            vocab.insert(format!("{a}{b}"), next);
            merges.push((a.to_string(), b.to_string()));
        }
        let model = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .build()
            .expect("bpe");
        let mut hf = HfTokenizer::new(model);
        hf.with_pre_tokenizer(Some(ByteLevelPreTokenizer::default()));
        hf.with_decoder(Some(ByteLevelDecoder::default()));
        hf.add_special_tokens([AddedToken::from("<|im_end|>", true)])
            .expect("special token");
        Arc::new(HuggingFaceTokenizer::from_tokenizer(hf))
    }

    #[test]
    fn empty_prompt_skips_prefix_decode_and_moves_new_text_at_split_zero() {
        const SENTINEL_CAP: usize = 64;
        let counting = CountingDecoder::new(|ids, _| {
            let mut out = String::with_capacity(SENTINEL_CAP);
            for &id in ids {
                match id {
                    1 => out.push_str("Hello"),
                    2 => out.push_str(" world"),
                    3 => out.push('!'),
                    _ => {}
                }
            }
            out
        });
        let tok: Arc<dyn TokenizerTrait> = counting.clone();
        let mut stream = DecodeStream::new(tok, &[], false);

        let first = stream.step(1).unwrap().expect("first chunk");
        assert_eq!(first, "Hello");
        assert!(
            first.capacity() >= SENTINEL_CAP,
            "split_at == 0 must move new_text without cloning"
        );
        assert_eq!(counting.take_calls(), vec![vec![1]]);

        let second = stream.step(2).unwrap().expect("second chunk");
        assert_eq!(second, " world");
        assert_eq!(counting.take_calls(), vec![vec![1, 2]]);

        let third = stream.step(3).unwrap().expect("third chunk");
        assert_eq!(third, "!");
        assert_eq!(counting.take_calls(), vec![vec![2], vec![2, 3]]);
        assert_eq!(stream.tokens(), &[1, 2, 3]);
    }

    #[test]
    fn buffered_none_steps_decode_unchanged_prefix_at_most_once() {
        let counting = CountingDecoder::new(|ids, _| bytes_lossy(ids));
        let tok: Arc<dyn TokenizerTrait> = counting.clone();
        let emoji = "🦀".as_bytes();
        assert_eq!(emoji.len(), 4);

        let mut empty_stream = DecodeStream::new(tok.clone(), &[], false);
        for &b in &emoji[..3] {
            assert_eq!(empty_stream.step(u32::from(b)).unwrap(), None);
        }
        assert_eq!(
            empty_stream.step(u32::from(emoji[3])).unwrap(),
            Some("🦀".to_string())
        );
        let calls = counting.take_calls();
        assert_eq!(calls.len(), 4, "zero empty-prefix decodes on empty prompt");
        assert!(calls.iter().all(|c| !c.is_empty()));

        let prompt: Vec<u32> = b"abcdefgh".iter().map(|&b| u32::from(b)).collect();
        let mut seeded = DecodeStream::new(tok, &prompt, false);
        for &b in &emoji[..3] {
            assert_eq!(seeded.step(u32::from(b)).unwrap(), None);
        }
        assert_eq!(
            seeded.step(u32::from(emoji[3])).unwrap(),
            Some("🦀".to_string())
        );
        let calls = counting.take_calls();
        let prefix_window = prompt[3..].to_vec();
        let prefix_decodes = calls.iter().filter(|c| **c == prefix_window).count();
        assert_eq!(prefix_decodes, 1, "unchanged prefix decoded once, not 4x");
        assert_eq!(calls.len(), 5);
    }

    #[test]
    fn char_boundary_walkback_to_zero_moves_new_text_without_cloning() {
        const SENTINEL_CAP: usize = 64;
        let counting = CountingDecoder::new(|ids, _| {
            let mut out = String::with_capacity(SENTINEL_CAP);
            match ids {
                [1] => out.push_str("abc"),
                [1, 2] => out.push_str("🎉x"),
                _ => {}
            }
            out
        });
        let tok: Arc<dyn TokenizerTrait> = counting.clone();
        let mut stream = DecodeStream::new(tok, &[1], false);
        let chunk = stream.step(2).unwrap().expect("walkback to 0 emits chunk");
        assert_eq!(chunk, "🎉x");
        assert!(
            chunk.capacity() >= SENTINEL_CAP,
            "walkback to split_at == 0 must return new_text directly"
        );
    }

    #[test]
    fn flush_clears_cached_prefix_len_for_following_steps() {
        let counting = CountingDecoder::new(|ids, _| bytes_lossy(ids));
        let tok: Arc<dyn TokenizerTrait> = counting.clone();
        let mut stream = DecodeStream::new(tok, &[], false);

        assert_eq!(stream.step(u32::from(b'a')).unwrap(), Some("a".to_string()));
        assert_eq!(stream.flush().unwrap(), None);

        let crab = "🦀".as_bytes();
        assert_eq!(stream.step(u32::from(crab[0])).unwrap(), None);
        assert_eq!(stream.flush().unwrap(), Some("�".to_string()));
        assert_eq!(stream.flush().unwrap(), None);

        let after = stream.step(u32::from(b'z')).unwrap();
        assert_eq!(after, Some("z".to_string()));
    }

    #[test]
    fn parity_with_uncached_decode_across_utf8_special_tokens_and_prompts() {
        let tok = synthetic_byte_level_tokenizer();
        let sample = "The quick brown fox. Café, naïve, 日本語, 😀🦀<|im_end|> done!";
        let all_ids = tok.encode(sample, false).unwrap().token_ids().to_vec();
        assert!(all_ids.len() > 20);

        for skip_special_tokens in [false, true] {
            for prompt_len in [0usize, 1, 4, 5, 8] {
                let (prompt, generated) = all_ids.split_at(prompt_len);
                let mut stream = DecodeStream::new(tok.clone(), prompt, skip_special_tokens);
                let mut ref_ids = prompt.to_vec();
                let mut ref_prefix = prompt
                    .len()
                    .saturating_sub(INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET);
                let mut ref_read = prompt.len();

                let mut got_chunks = Vec::new();
                let mut ref_chunks = Vec::new();
                for &id in generated {
                    let got = stream.step(id).unwrap();
                    let expected = reference_step(
                        &tok,
                        &mut ref_ids,
                        &mut ref_prefix,
                        &mut ref_read,
                        skip_special_tokens,
                        id,
                    );
                    assert_eq!(
                        got, expected,
                        "mismatch at prompt_len={prompt_len} skip={skip_special_tokens}"
                    );
                    if let Some(chunk) = got {
                        got_chunks.push(chunk);
                    }
                    if let Some(chunk) = expected {
                        ref_chunks.push(chunk);
                    }
                }
                assert_eq!(got_chunks, ref_chunks);
                assert_eq!(stream.tokens(), all_ids.as_slice());

                let mut batch_stream = DecodeStream::new(tok.clone(), prompt, skip_special_tokens);
                assert_eq!(batch_stream.step_batch(generated).unwrap(), ref_chunks);
            }
        }
    }
}
