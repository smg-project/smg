use std::{
    cell::Cell,
    collections::HashMap,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

use bytes::{Buf, BufMut, Bytes, BytesMut};
use prost::{
    encoding::{bytes as prost_bytes, DecodeContext, WireType},
    DecodeError, Message,
};

use super::{
    map_entry_frames, sglang_frames, sglang_tensor_body, tensor_body, vllm_frames, Frames,
    FRAME_MIN_BYTES, PREFIX_BYTES,
};
use crate::{sglang_proto as sg, vllm_proto as vllm};

thread_local! {
    static DEFAULT_CALLS: Cell<usize> = const { Cell::new(0) };
}

#[derive(Debug)]
struct CountingMsg {
    payload: Bytes,
    len_calls: Arc<AtomicUsize>,
}

impl Default for CountingMsg {
    fn default() -> Self {
        DEFAULT_CALLS.with(|c| c.set(c.get() + 1));
        Self {
            payload: Bytes::new(),
            len_calls: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl Message for CountingMsg {
    fn encode_raw(&self, buf: &mut impl BufMut) {
        if !self.payload.is_empty() {
            prost_bytes::encode(1, &self.payload, buf);
        }
    }

    fn merge_field(
        &mut self,
        tag: u32,
        wire_type: WireType,
        buf: &mut impl Buf,
        ctx: DecodeContext,
    ) -> Result<(), DecodeError> {
        if tag == 1 {
            prost_bytes::merge(wire_type, &mut self.payload, buf, ctx)
        } else {
            prost::encoding::skip_field(wire_type, tag, buf, ctx)
        }
    }

    fn encoded_len(&self) -> usize {
        self.len_calls.fetch_add(1, Ordering::Relaxed);
        if self.payload.is_empty() {
            0
        } else {
            prost_bytes::encoded_len(1, &self.payload)
        }
    }

    fn clear(&mut self) {
        self.payload.clear();
    }
}

fn empty_frames() -> Frames {
    Frames {
        scratch: BytesMut::new(),
        frames: Vec::new(),
    }
}

fn join(frames: Vec<Bytes>) -> Vec<u8> {
    let mut joined = Vec::new();
    for frame in frames {
        joined.extend_from_slice(&frame);
    }
    joined
}

fn prost_vllm_map_entry(key: &str, value: &vllm::TensorData) -> Vec<u8> {
    let inputs = vllm::MultimodalInputs {
        model_specific_tensors: HashMap::from([(key.to_string(), value.clone())]),
        ..Default::default()
    };
    inputs.encode_to_vec()
}

fn prost_sglang_map_entry(key: &str, value: &sg::TensorData) -> Vec<u8> {
    let inputs = sg::MultimodalInputs {
        model_specific_tensors: HashMap::from([(key.to_string(), value.clone())]),
        ..Default::default()
    };
    inputs.encode_to_vec()
}

fn vllm_tensor_with_exact_inner_len(target: usize) -> vllm::TensorData {
    assert!(target >= 2);
    let payload_len = match target {
        2..=129 => target - 2,
        130..=16_386 => target - 3,
        _ => target - 4,
    };
    let tensor = vllm::TensorData {
        payload: Some(vllm::tensor_data::Payload::Inline(Bytes::from(vec![
            0x5a;
            payload_len
        ]))),
        ..Default::default()
    };
    assert_eq!(tensor.encoded_len(), target);
    tensor
}

fn sglang_tensor_with_exact_inner_len(target: usize) -> sg::TensorData {
    assert!(target >= 3);
    let payload_len = match target {
        3..=129 => target - 2,
        130..=16_386 => target - 3,
        _ => target - 4,
    };
    let tensor = sg::TensorData {
        data: Bytes::from(vec![0xa5; payload_len]),
        ..Default::default()
    };
    assert_eq!(tensor.encoded_len(), target);
    tensor
}

#[test]
fn map_entry_frames_calls_encoded_len_once_without_default_or_partial_eq() {
    for payload in [Bytes::new(), Bytes::from_static(b"tensor-bytes")] {
        let len_calls = Arc::new(AtomicUsize::new(0));
        let msg = CountingMsg {
            payload: payload.clone(),
            len_calls: Arc::clone(&len_calls),
        };
        let defaults_before = DEFAULT_CALLS.with(Cell::get);
        let mut out = empty_frames();
        map_entry_frames(3, "img".to_string(), msg, &mut out, |m, frames| {
            m.encode_raw(&mut frames.scratch);
        });
        let defaults_after = DEFAULT_CALLS.with(Cell::get);
        assert_eq!(
            defaults_after - defaults_before,
            0,
            "map_entry_frames must not construct M::default()"
        );
        assert_eq!(
            len_calls.load(Ordering::Relaxed),
            1,
            "map_entry_frames must compute value.encoded_len() once"
        );
        let wire = join(out.finish());
        let expected_vllm = vllm::TensorData {
            payload: (!payload.is_empty()).then_some(vllm::tensor_data::Payload::Inline(payload)),
            ..Default::default()
        };
        assert_eq!(wire, prost_vllm_map_entry("img", &expected_vllm));
    }
}

#[test]
fn vllm_map_entry_frames_matches_prost_across_defaults_oneofs_and_varint_borders() {
    let cases = [
        ("", vllm::TensorData::default()),
        ("empty_val", vllm::TensorData::default()),
        (
            "",
            vllm::TensorData {
                shape: vec![1, 3],
                dtype: "float16".to_string(),
                payload: None,
            },
        ),
        (
            "empty_inline_oneof",
            vllm::TensorData {
                payload: Some(vllm::tensor_data::Payload::Inline(Bytes::new())),
                ..Default::default()
            },
        ),
        (
            "empty_shm_oneof",
            vllm::TensorData {
                payload: Some(vllm::tensor_data::Payload::Shm(Default::default())),
                ..Default::default()
            },
        ),
        (
            "empty_remote_oneof",
            vllm::TensorData {
                payload: Some(vllm::tensor_data::Payload::Remote(Default::default())),
                ..Default::default()
            },
        ),
        ("len_127", vllm_tensor_with_exact_inner_len(127)),
        ("len_128", vllm_tensor_with_exact_inner_len(128)),
        ("len_16383", vllm_tensor_with_exact_inner_len(16_383)),
        ("len_16384", vllm_tensor_with_exact_inner_len(16_384)),
        (
            "framed_64k",
            vllm_tensor_with_exact_inner_len(FRAME_MIN_BYTES + 4),
        ),
    ];

    for (key, value) in cases {
        let expected = prost_vllm_map_entry(key, &value);
        let mut out = empty_frames();
        map_entry_frames(3, key.to_string(), value, &mut out, tensor_body);
        assert_eq!(
            join(out.finish()),
            expected,
            "vllm entry mismatch for {key}"
        );
    }
}

#[test]
fn sglang_map_entry_frames_matches_prost_across_defaults_and_varint_borders() {
    let cases = [
        ("", sg::TensorData::default()),
        ("empty_val", sg::TensorData::default()),
        (
            "",
            sg::TensorData {
                data: Bytes::new(),
                shape: vec![2, 4],
                dtype: "bfloat16".to_string(),
            },
        ),
        ("len_127", sglang_tensor_with_exact_inner_len(127)),
        ("len_128", sglang_tensor_with_exact_inner_len(128)),
        ("len_16383", sglang_tensor_with_exact_inner_len(16_383)),
        ("len_16384", sglang_tensor_with_exact_inner_len(16_384)),
        (
            "framed_64k",
            sglang_tensor_with_exact_inner_len(FRAME_MIN_BYTES + 4),
        ),
    ];

    for (key, value) in cases {
        let expected = prost_sglang_map_entry(key, &value);
        let mut out = empty_frames();
        map_entry_frames(9, key.to_string(), value, &mut out, sglang_tensor_body);
        assert_eq!(
            join(out.finish()),
            expected,
            "sglang entry mismatch for {key}"
        );
    }
}

#[test]
fn vllm_and_sglang_requests_preserve_framed_payloads_and_multi_entry_maps() {
    let big_vllm = Bytes::from(vec![0x11; FRAME_MIN_BYTES + 17]);
    let big_vllm_ptr = big_vllm.as_ptr();
    let vllm_req = vllm::GenerateRequest {
        request_id: "vllm-map".to_string(),
        mm_inputs: Some(vllm::MultimodalInputs {
            pixel_values: Some(vllm::TensorData {
                shape: vec![1, 3, 224, 224],
                dtype: "float16".to_string(),
                payload: Some(vllm::tensor_data::Payload::Inline(big_vllm)),
            }),
            model_specific_tensors: HashMap::from([
                (String::new(), vllm::TensorData::default()),
                ("default".to_string(), vllm::TensorData::default()),
                (
                    "empty_oneof".to_string(),
                    vllm::TensorData {
                        payload: Some(vllm::tensor_data::Payload::Inline(Bytes::new())),
                        ..Default::default()
                    },
                ),
                ("mid".to_string(), vllm_tensor_with_exact_inner_len(128)),
                (
                    "big_map".to_string(),
                    vllm_tensor_with_exact_inner_len(FRAME_MIN_BYTES + 64),
                ),
            ]),
            ..Default::default()
        }),
        ..Default::default()
    };
    let expected_vllm_len = vllm_req.encoded_len();
    let vllm_out = vllm_frames(vllm_req.clone()).expect("vllm frames");
    assert!(
        vllm_out.iter().any(|frame| frame.as_ptr() == big_vllm_ptr),
        "large pixel_values payload must stay zero-copy"
    );
    let vllm_joined = join(vllm_out);
    assert_eq!(vllm_joined.len(), PREFIX_BYTES + expected_vllm_len);
    let vllm_decoded =
        vllm::GenerateRequest::decode(&vllm_joined[PREFIX_BYTES..]).expect("decode vllm");
    assert_eq!(vllm_decoded, vllm_req);

    let big_sg = Bytes::from(vec![0x22; FRAME_MIN_BYTES + 29]);
    let big_sg_ptr = big_sg.as_ptr();
    let sg_req = sg::GenerateRequest {
        request_id: "sg-map".to_string(),
        mm_inputs: Some(Box::new(sg::MultimodalInputs {
            pixel_values: Some(sg::TensorData {
                data: big_sg,
                shape: vec![1, 3, 224, 224],
                dtype: "bfloat16".to_string(),
            }),
            model_specific_tensors: HashMap::from([
                (String::new(), sg::TensorData::default()),
                ("default".to_string(), sg::TensorData::default()),
                (
                    "mid".to_string(),
                    sglang_tensor_with_exact_inner_len(16_384),
                ),
                (
                    "big_map".to_string(),
                    sglang_tensor_with_exact_inner_len(FRAME_MIN_BYTES + 64),
                ),
            ]),
            ..Default::default()
        })),
        ..Default::default()
    };
    let expected_sg_len = sg_req.encoded_len();
    let sg_out = sglang_frames(sg_req.clone()).expect("sglang frames");
    assert!(
        sg_out.iter().any(|frame| frame.as_ptr() == big_sg_ptr),
        "large pixel_values payload must stay zero-copy"
    );
    let sg_joined = join(sg_out);
    assert_eq!(sg_joined.len(), PREFIX_BYTES + expected_sg_len);
    let sg_decoded =
        sg::GenerateRequest::decode(&sg_joined[PREFIX_BYTES..]).expect("decode sglang");
    assert_eq!(sg_decoded, sg_req);
}
