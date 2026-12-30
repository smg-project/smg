//! The output layout of vLLM 0.36 (vllm-project/vllm#67506). An output no longer carries
//! `new_logprobs`, its third field, so every later field moved up by one; the batch's tenth field,
//! `packed_logprobs`, holds the rows of all its outputs.

use std::fmt;

use serde::{
    de::{
        value::{SeqAccessDeserializer, UnitDeserializer},
        DeserializeSeed, IntoDeserializer, SeqAccess, Visitor,
    },
    Deserializer,
};

use super::*;

/// [`decode_engine_core_outputs`] for an engine of vLLM 0.36 or later.
pub fn decode_packed_engine_core_outputs(frames: &[Bytes]) -> Result<EngineCoreOutputs> {
    let first_frame = frames.first().ok_or_else(|| Error::ExtValueDecode {
        message: "missing output frame".to_string(),
    })?;
    let TrailingTolerant(PackedOutputs {
        engine_index,
        outputs,
        scheduler_stats,
        timestamp,
        utility_output,
        finished_requests,
        wave_complete,
        start_wave,
        weight_version: _,
        packed_logprobs,
    }) = decode_within_frame(first_frame, || decode_msgpack(first_frame))?;
    let wire = WireEngineCoreOutputs {
        engine_index,
        outputs: outputs.into_iter().map(|output| output.0).collect(),
        scheduler_stats,
        timestamp,
        utility_output,
        finished_requests,
        wave_complete,
        start_wave,
    };
    let mut decoded = wire.into_semantic(frames)?;
    if let Some(TrailingTolerant(packed)) = packed_logprobs {
        let outputs: &mut [EngineCoreOutput] = match &mut decoded {
            EngineCoreOutputs::RequestBatch(batch) => &mut batch.outputs,
            _ => &mut [],
        };
        hand_out(packed, frames, outputs)?;
    }
    Ok(decoded)
}

/// Give each output its rows; `cu_num_generated_tokens` names each output's first one.
fn hand_out(
    mut packed: WireLogprobs,
    frames: &[Bytes],
    outputs: &mut [EngineCoreOutput],
) -> Result<()> {
    let starts = packed.cu_num_generated_tokens.take().unwrap_or_default();
    let mut rows = packed
        .resolve(frames, &LogprobsFields::PACKED_LOGPROBS)?
        .positions;
    let splits_the_rows = starts.len() == outputs.len()
        && starts.is_sorted()
        && starts.first().map_or(rows.is_empty(), |&first| first == 0)
        && starts.last().is_none_or(|&last| last <= rows.len());
    if !splits_the_rows {
        return Err(Error::ExtValueDecode {
            message: format!(
                "packed_logprobs.cu_num_generated_tokens {starts:?} does not split {} rows over \
                 {} outputs",
                rows.len(),
                outputs.len()
            ),
        });
    }
    for (output, start) in outputs.iter_mut().zip(starts).rev() {
        let positions = rows.split_off(start);
        output.new_logprobs = (!positions.is_empty()).then_some(Logprobs { positions });
    }
    Ok(())
}

/// Mirrors Python `EngineCoreOutputs` from 0.36 on.
#[derive(Deserialize_tuple)]
struct PackedOutputs {
    #[serde(default)]
    engine_index: u32,
    #[serde(default, deserialize_with = "deserialize_tolerant_seq")]
    outputs: Vec<PackedOutput>,
    #[serde(default)]
    scheduler_stats: Option<WireSchedulerStats>,
    #[serde(default)]
    timestamp: f64,
    #[serde(default)]
    utility_output: Option<TrailingTolerant<UtilityOutput>>,
    #[serde(default)]
    finished_requests: Option<BTreeSet<String>>,
    #[serde(default)]
    wave_complete: Option<u64>,
    #[serde(default)]
    start_wave: Option<u64>,
    #[serde(default)]
    #[expect(dead_code, reason = "holds the place of a field that is not read")]
    weight_version: IgnoredAny,
    #[serde(default)]
    packed_logprobs: Option<TrailingTolerant<WireLogprobs>>,
}

/// An output of 0.36, read as one of 0.35 whose `new_logprobs` is nil.
struct PackedOutput(WireEngineCoreOutput);

impl<'de> Deserialize<'de> for PackedOutput {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct OutputVisitor;

        impl<'de> Visitor<'de> for OutputVisitor {
            type Value = PackedOutput;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a positional vLLM 0.36 engine-core output")
            }

            fn visit_seq<A: SeqAccess<'de>>(
                self,
                seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let seq = WithNilLogprobs { seq, read: 0 };
                WireEngineCoreOutput::deserialize(SeqAccessDeserializer::new(seq)).map(PackedOutput)
            }
        }

        deserializer.deserialize_seq(OutputVisitor)
    }
}

/// The sequence with a nil put in where 0.35 has `new_logprobs`.
struct WithNilLogprobs<A> {
    seq: A,
    read: usize,
}

impl<'de, A: SeqAccess<'de>> SeqAccess<'de> for WithNilLogprobs<A> {
    type Error = A::Error;

    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> std::result::Result<Option<T::Value>, A::Error> {
        const NEW_LOGPROBS: usize = 2;
        self.read += 1;
        if self.read == NEW_LOGPROBS + 1 {
            let nil: UnitDeserializer<A::Error> = ().into_deserializer();
            return seed.deserialize(nil).map(Some);
        }
        self.seq.next_element_seed(seed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        codec::hex,
        protocol::{
            vllm::{VllmLayout, VllmProtocol},
            EngineProtocol,
        },
    };

    /// Three outputs, the first with two logprob rows, the second with none and the third with one.
    /// The bytes are the packed fixtures of vLLM's own Rust client, written by its
    /// `tests/python_compat.py` at 22b45754: every array inline, then every array in its own frame.
    const INLINE: &str = "9a009395a57265712d31920708c0c00195a57265712d32920708c0c00195a57265712d33920708c0c001c0cb0000000000000000c091a57265712d31c0c0c09493a33c6934920303c7240301000000020000000300000004000000050000000600000007000000080000000900000093a33c6634920303c724030000803f0000004000004040000080400000a0400000c0400000e040000000410000104193a33c69349103c70c0301000000020000000300000093000202";
    const MULTIPART: &str = "9a009395a57265712d31920708c0c00195a57265712d32920708c0c00195a57265712d33920708c0c001c0cb0000000000000000c091a57265712d31c0c0c09493a33c69349203030193a33c66349203030293a33c693491030393000202 010000000200000003000000040000000500000006000000070000000800000009000000 0000803f0000004000004040000080400000a0400000c0400000e0400000004100001041 010000000200000003000000";

    fn frames(message: &str) -> Vec<Bytes> {
        message
            .split(' ')
            .map(|frame| Bytes::from(hex(frame)))
            .collect()
    }

    #[test]
    fn each_output_gets_its_own_rows() {
        for message in [INLINE, MULTIPART] {
            let layout = VllmLayout::PackedLogprobs;
            let outputs = VllmProtocol::decode_batch(&frames(message), &layout)
                .unwrap()
                .outputs;
            for output in &outputs {
                assert_eq!(output.new_token_ids, [7, 8]);
                assert_eq!(output.finish_reason, Some(EngineCoreFinishReason::Length));
            }
            let sampled = |output: &EngineCoreOutput| -> Option<Vec<(u32, u32)>> {
                let rows = &output.new_logprobs.as_ref()?.positions;
                Some(
                    rows.iter()
                        .map(|row| (row.entries[0].token_id, row.entries[0].rank))
                        .collect(),
                )
            };
            assert_eq!(
                outputs.iter().map(sampled).collect::<Vec<_>>(),
                [Some(vec![(1, 1), (4, 2)]), None, Some(vec![(7, 3)])]
            );
        }
    }

    #[test]
    fn an_engines_full_output_keeps_every_later_field_in_its_place() {
        // As vLLM 0.36.0 packs and encodes it: all twenty fields of two outputs, one row for the first.
        const FULL: &str = "9a0092dc0014a1619105c0c00009c081a4706f727407c0c086b16e756d5f70726f6d70745f746f6b656e730bb36e756d5f636f6d70757465645f746f6b656e7300b16e756d5f6361636865645f746f6b656e7300b76e756d5f6c6f63616c5f6361636865645f746f6b656e7300ba6e756d5f65787465726e616c5f6361636865645f746f6b656e7300b96e756d5f63616368655f6372656174696f6e5f746f6b656e7300c000c0c0c0c083a4636f6465a163a76d657373616765a16da9726574727961626c65c2c0c0dc0014a16290c0c0c0c0c0c0c0c0c0c000c0c0c0c0c0c0c0c0cb3ff0000000000000c0c0c0c0c09493a33c6934920102d703050000000600000093a33c6634920102d703000080bf000000c093a33c69349101d60301000000920001";
        assert!(decode_engine_core_outputs(&frames(FULL)).is_err());

        let batch = VllmProtocol::decode_batch(&frames(FULL), &VllmLayout::PackedLogprobs).unwrap();
        let [first, second] = batch.outputs.as_slice() else {
            panic!("{} outputs", batch.outputs.len());
        };
        assert_eq!(first.new_token_ids, [5]);
        assert_eq!(first.finish_reason, Some(EngineCoreFinishReason::Stop));
        assert_eq!(first.stop_reason, Some(StopReason::TokenId(9)));
        let kv = first.kv_transfer_params.as_deref();
        assert_eq!(kv, Some(&serde_json::json!({"port": 7})));
        assert_eq!(first.prefill_stats.as_ref().unwrap().num_prompt_tokens, 11);
        let error = first.error.as_deref().unwrap();
        assert_eq!((error.code(), error.message()), ("c", "m"));
        assert_eq!(first.new_logprobs.as_ref().unwrap().len(), 1);
        assert_eq!(second.request_id.as_str(), "b");
        assert_eq!(second.new_logprobs, None);
    }

    #[test]
    fn prompt_logprobs_are_read_in_both_layouts() {
        // A tensors tuple of five, the fifth nil: vLLM sends every field of the tuple.
        const TENSORS: &str = "9593a5696e743634920201d8030500000000000000060000000000000093a7666c6f61743332920201d703000080bf000000c093a5696e7436349102d80301000000000000000100000000000000c0c0";
        let message = |fields: &str| format!("92009{fields}{TENSORS}");
        for (message, layout) in [
            (message("194a27231912ac0"), VllmLayout::TokenArray),
            (message("193a27231912a"), VllmLayout::PackedLogprobs),
        ] {
            let batch = VllmProtocol::decode_batch(&frames(&message), &layout).unwrap();
            let output = &batch.outputs[0];
            assert_eq!(output.new_logprobs, None, "{layout:?}");
            let rows = &output
                .new_prompt_logprobs_tensors
                .as_ref()
                .unwrap()
                .positions;
            let tokens: Vec<_> = rows.iter().map(|row| row.entries[0].token_id).collect();
            assert_eq!(tokens, [5, 6], "{layout:?}");
        }
    }

    #[test]
    fn starts_that_do_not_split_the_rows_are_an_error() {
        // The last two, a batch and a wave-complete message, have three rows and no output.
        let no_outputs = format!("9a0090{}", &INLINE[84..]).replace("93000202", "90");
        let wave_complete = no_outputs.replace("91a57265712d31c0", "c001");
        let messages = ["920002", "93010202", "93000201", "93000204"]
            .map(|starts| INLINE.replace("93000202", starts))
            .into_iter()
            .chain([no_outputs, wave_complete]);
        for message in messages {
            assert_ne!(message, INLINE);
            let error = decode_packed_engine_core_outputs(&frames(&message)).unwrap_err();
            assert!(error.to_string().contains("does not split"), "{error}");
        }
    }
}
