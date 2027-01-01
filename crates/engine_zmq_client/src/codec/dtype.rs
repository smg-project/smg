// Adapted from the Apache-2.0 reference `vllm-engine-core-client`
// (vllm-project/vllm): protocol/dtype.rs and protocol/logprobs/array.rs.

use half::{bf16, f16};

use crate::error::{Error, Result};

/// Effective model dtype reported by the engine after config resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ModelDtype {
    #[serde(rename = "float16")]
    Float16,
    #[serde(rename = "bfloat16")]
    BFloat16,
    #[serde(rename = "float32")]
    Float32,
}

impl ModelDtype {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Float16 => "float16",
            Self::BFloat16 => "bfloat16",
            Self::Float32 => "float32",
        }
    }
}

/// The scalar element type of a wire ndarray or tensor, parsed from its dtype string by
/// [`parse_dtype`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarType {
    I32,
    I64,
    F16,
    BF16,
    F32,
    F64,
}

impl ScalarType {
    pub fn element_size(self) -> usize {
        match self {
            Self::F16 | Self::BF16 => 2,
            Self::I32 | Self::F32 => 4,
            Self::I64 | Self::F64 => 8,
        }
    }
}

/// Byte order encoded by the numpy dtype prefix (`<`, `>`, `=`, `|`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Endianness {
    Little,
    Big,
    Native,
}

/// A decoded array borrows its dtype from here, so a known spelling costs it no string; the
/// logprobs columns come first, the common case.
const KNOWN_SPELLINGS: &[&str] = &[
    "<i8", "<f4", "<i4", "<f8", "<f2", "<u4", "<u8", "<i2", "<u2", "|u1", "|i1", "|b1", "float32",
    "float16", "bfloat16", "float64", "int64", "int32", "int16", "int8", "uint64", "uint32",
    "uint16", "uint8", "bool", ">i8", ">f4", ">i4", ">f8", ">f2", "=i8", "=f4", "=i4", "=f8",
    "=f2",
];

/// The `'static` copy of a known dtype spelling; `None` for any other spelling.
pub fn known_spelling(spelling: &str) -> Option<&'static str> {
    KNOWN_SPELLINGS
        .iter()
        .copied()
        .find(|known| *known == spelling)
}

/// Parse a numpy or torch dtype string (e.g. `"<i4"`, `"bfloat16"`) into a scalar type and byte
/// order; an unsupported dtype is an error.
pub fn parse_dtype(dtype: &str, field: &str) -> Result<(ScalarType, Endianness)> {
    let (endianness, body) = match dtype.as_bytes().first().copied() {
        Some(b'<') => (Endianness::Little, &dtype[1..]),
        Some(b'>') => (Endianness::Big, &dtype[1..]),
        Some(b'=') | Some(b'|') => (Endianness::Native, &dtype[1..]),
        _ => (Endianness::Native, dtype),
    };

    let scalar = match body {
        "i4" | "int32" => ScalarType::I32,
        "i8" | "int64" => ScalarType::I64,
        "f2" | "float16" => ScalarType::F16,
        // numpy has no bfloat16; only torch tensors carry this name.
        "bfloat16" => ScalarType::BF16,
        "f4" | "float32" => ScalarType::F32,
        "f8" | "float64" => ScalarType::F64,
        _ => {
            return Err(decode_error(
                field,
                &format!("unsupported dtype string {dtype:?}"),
            ))
        }
    };
    Ok((scalar, endianness))
}

fn decode_chunks<const N: usize>(
    bytes: &[u8],
    field: &str,
    decode: impl Fn([u8; N]) -> f32,
) -> Result<Vec<f32>> {
    let (chunks, remainder) = bytes.as_chunks::<N>();
    if !remainder.is_empty() {
        return Err(decode_error(
            field,
            &format!("byte length {} is not divisible by {N}", bytes.len()),
        ));
    }
    Ok(chunks.iter().copied().map(decode).collect())
}

/// Decode a little/big/native-endian buffer into a `Vec<f32>`.
pub fn decode_f32_vec(bytes: &[u8], endianness: Endianness, field: &str) -> Result<Vec<f32>> {
    match endianness {
        Endianness::Little => decode_chunks(bytes, field, f32::from_le_bytes),
        Endianness::Big => decode_chunks(bytes, field, f32::from_be_bytes),
        Endianness::Native => decode_chunks(bytes, field, f32::from_ne_bytes),
    }
}

/// Decode a buffer of floating-point `scalar` elements into `f32` values: half precisions widen
/// exactly, float64 narrows.
pub fn decode_float_vec(
    bytes: &[u8],
    scalar: ScalarType,
    endianness: Endianness,
    field: &str,
) -> Result<Vec<f32>> {
    match (scalar, endianness) {
        (ScalarType::F16, Endianness::Little) => {
            decode_chunks(bytes, field, |c| f16::from_le_bytes(c).to_f32())
        }
        (ScalarType::F16, Endianness::Big) => {
            decode_chunks(bytes, field, |c| f16::from_be_bytes(c).to_f32())
        }
        (ScalarType::F16, Endianness::Native) => {
            decode_chunks(bytes, field, |c| f16::from_ne_bytes(c).to_f32())
        }
        (ScalarType::BF16, Endianness::Little) => {
            decode_chunks(bytes, field, |c| bf16::from_le_bytes(c).to_f32())
        }
        (ScalarType::BF16, Endianness::Big) => {
            decode_chunks(bytes, field, |c| bf16::from_be_bytes(c).to_f32())
        }
        (ScalarType::BF16, Endianness::Native) => {
            decode_chunks(bytes, field, |c| bf16::from_ne_bytes(c).to_f32())
        }
        (ScalarType::F32, _) => decode_f32_vec(bytes, endianness, field),
        (ScalarType::F64, Endianness::Little) => {
            decode_chunks(bytes, field, |c| f64::from_le_bytes(c) as f32)
        }
        (ScalarType::F64, Endianness::Big) => {
            decode_chunks(bytes, field, |c| f64::from_be_bytes(c) as f32)
        }
        (ScalarType::F64, Endianness::Native) => {
            decode_chunks(bytes, field, |c| f64::from_ne_bytes(c) as f32)
        }
        (ScalarType::I32 | ScalarType::I64, _) => Err(decode_error(
            field,
            &format!("expected a floating-point dtype, got {scalar:?}"),
        )),
    }
}

/// Convert a signed token id / rank into `u32`, rejecting negatives and overflow.
pub fn convert_to_u32<I>(value: I, field: &str) -> Result<u32>
where
    I: TryInto<u32> + std::fmt::Display + Copy,
{
    value.try_into().map_err(|_| {
        decode_error(
            field,
            &format!("expected non-negative value that fits in u32, got {value}"),
        )
    })
}

/// Build an [`Error::ExtValueDecode`] scoped to a field name.
pub fn decode_error(field: &str, reason: &str) -> Error {
    Error::ExtValueDecode {
        message: format!("{field}: {reason}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serde_uses_protocol_dtype_strings() {
        assert_eq!(
            serde_json::to_value(ModelDtype::Float16).unwrap(),
            serde_json::json!("float16")
        );
        assert_eq!(
            serde_json::from_value::<ModelDtype>(serde_json::json!("bfloat16")).unwrap(),
            ModelDtype::BFloat16
        );
        assert_eq!(ModelDtype::Float32.as_str(), "float32");
    }

    #[test]
    fn parse_dtype_handles_endianness_and_aliases() {
        assert_eq!(
            parse_dtype("<i4", "f").unwrap(),
            (ScalarType::I32, Endianness::Little)
        );
        assert_eq!(
            parse_dtype(">i8", "f").unwrap(),
            (ScalarType::I64, Endianness::Big)
        );
        assert_eq!(
            parse_dtype("=f4", "f").unwrap(),
            (ScalarType::F32, Endianness::Native)
        );
        assert_eq!(
            parse_dtype("float32", "f").unwrap(),
            (ScalarType::F32, Endianness::Native)
        );
        assert!(parse_dtype("<c8", "f").is_err());
        assert_eq!(
            parse_dtype("bfloat16", "f").unwrap(),
            (ScalarType::BF16, Endianness::Native)
        );
        assert_eq!(
            parse_dtype("float16", "f").unwrap(),
            (ScalarType::F16, Endianness::Native)
        );
        assert_eq!(
            parse_dtype("<f8", "f").unwrap(),
            (ScalarType::F64, Endianness::Little)
        );
    }

    #[test]
    fn decode_float_vec_widens_half_precisions_and_narrows_doubles() {
        let f16_bytes: Vec<u8> = [0.25_f32, -1.5, 3.0]
            .into_iter()
            .flat_map(|v| f16::from_f32(v).to_le_bytes())
            .collect();
        assert_eq!(
            decode_float_vec(&f16_bytes, ScalarType::F16, Endianness::Little, "f").unwrap(),
            vec![0.25, -1.5, 3.0]
        );
        let bf16_bytes: Vec<u8> = [0.25_f32, -1.5, 3.0]
            .into_iter()
            .flat_map(|v| bf16::from_f32(v).to_be_bytes())
            .collect();
        assert_eq!(
            decode_float_vec(&bf16_bytes, ScalarType::BF16, Endianness::Big, "f").unwrap(),
            vec![0.25, -1.5, 3.0]
        );
        let f64_bytes: Vec<u8> = [0.25_f64, -1.5]
            .into_iter()
            .flat_map(f64::to_ne_bytes)
            .collect();
        assert_eq!(
            decode_float_vec(&f64_bytes, ScalarType::F64, Endianness::Native, "f").unwrap(),
            vec![0.25, -1.5]
        );
        assert_eq!(
            decode_float_vec(
                &2.5_f32.to_le_bytes(),
                ScalarType::F32,
                Endianness::Little,
                "f"
            )
            .unwrap(),
            vec![2.5]
        );
        assert!(decode_float_vec(&[0, 1, 2], ScalarType::F16, Endianness::Little, "f").is_err());
        assert!(decode_float_vec(&[0, 1, 2, 3], ScalarType::I32, Endianness::Little, "f").is_err());
    }

    #[test]
    fn decoders_respect_endianness() {
        let le = 2.5_f32.to_le_bytes();
        assert_eq!(
            decode_f32_vec(&le, Endianness::Little, "f").unwrap(),
            vec![2.5]
        );
        let be = 2.5_f32.to_be_bytes();
        assert_eq!(
            decode_f32_vec(&be, Endianness::Big, "f").unwrap(),
            vec![2.5]
        );
        assert!(decode_f32_vec(&[0, 1, 2], Endianness::Little, "f").is_err());
    }

    #[test]
    fn convert_to_u32_rejects_negative() {
        assert_eq!(convert_to_u32(5_i32, "f").unwrap(), 5);
        assert!(convert_to_u32(-1_i32, "f").is_err());
    }

    fn reference_decode_float_vec(
        bytes: &[u8],
        scalar: ScalarType,
        endianness: Endianness,
    ) -> Vec<f32> {
        use std::io::Cursor;

        use byteorder::{BigEndian, LittleEndian, NativeEndian, ReadBytesExt};

        let size = scalar.element_size();
        let mut cursor = Cursor::new(bytes);
        let mut out = Vec::with_capacity(bytes.len() / size);
        while (cursor.position() as usize) < bytes.len() {
            let bits = match endianness {
                Endianness::Little => cursor.read_uint::<LittleEndian>(size).unwrap(),
                Endianness::Big => cursor.read_uint::<BigEndian>(size).unwrap(),
                Endianness::Native => cursor.read_uint::<NativeEndian>(size).unwrap(),
            };
            let v = match scalar {
                ScalarType::F16 => f16::from_bits(bits as u16).to_f32(),
                ScalarType::BF16 => bf16::from_bits(bits as u16).to_f32(),
                ScalarType::F32 => f32::from_bits(bits as u32),
                ScalarType::F64 => f64::from_bits(bits) as f32,
                ScalarType::I32 | ScalarType::I64 => panic!("unexpected integer scalar {scalar:?}"),
            };
            out.push(v);
        }
        out
    }

    fn assert_bits_eq(got: &[f32], want: &[f32], ctx: &str) {
        let got_bits: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
        let want_bits: Vec<u32> = want.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got_bits, want_bits, "{ctx}");
    }

    #[test]
    fn chunked_float_decoders_match_reference_bit_for_bit_across_all_types_and_endianness() {
        use std::{f32::consts::PI as F32_PI, f64::consts::PI as F64_PI};

        let f16_patterns: [u16; 10] = [
            0x0000, // +0.0
            0x8000, // -0.0
            0x0001, // min positive subnormal
            0x8001, // min negative subnormal
            0x0400, // min positive normal
            0x3c00, // 1.0
            0x7bff, // max finite
            0x7c00, // +inf
            0xfc00, // -inf
            0x7e01, // quiet NaN with payload
        ];
        let bf16_patterns: [u16; 10] = [
            0x0000, 0x8000, 0x0001, 0x8001, 0x0080, 0x3f80, 0x7f7f, 0x7f80, 0xff80, 0x7fc5,
        ];
        let f32_patterns: [u32; 11] = [
            0.0_f32.to_bits(),
            (-0.0_f32).to_bits(),
            1,
            0x8000_0001,
            f32::MIN_POSITIVE.to_bits(),
            F32_PI.to_bits(),
            (-1234.5_f32).to_bits(),
            f32::MAX.to_bits(),
            f32::INFINITY.to_bits(),
            f32::NEG_INFINITY.to_bits(),
            0x7fc0_1234, // quiet NaN payload
        ];
        let f64_patterns: [u64; 12] = [
            0.0_f64.to_bits(),
            (-0.0_f64).to_bits(),
            1,
            0x8000_0000_0000_0001,
            f64::MIN_POSITIVE.to_bits(),
            F64_PI.to_bits(),
            (-1e20_f64).to_bits(),
            1e40_f64.to_bits(), // narrows to +inf
            f64::MAX.to_bits(),
            f64::INFINITY.to_bits(),
            f64::NEG_INFINITY.to_bits(),
            0x7ff8_0000_0000_0042, // quiet NaN payload
        ];

        for endianness in [Endianness::Little, Endianness::Big, Endianness::Native] {
            let encode_u16 = |v: u16| match endianness {
                Endianness::Little => v.to_le_bytes(),
                Endianness::Big => v.to_be_bytes(),
                Endianness::Native => v.to_ne_bytes(),
            };
            let encode_u32 = |v: u32| match endianness {
                Endianness::Little => v.to_le_bytes(),
                Endianness::Big => v.to_be_bytes(),
                Endianness::Native => v.to_ne_bytes(),
            };
            let encode_u64 = |v: u64| match endianness {
                Endianness::Little => v.to_le_bytes(),
                Endianness::Big => v.to_be_bytes(),
                Endianness::Native => v.to_ne_bytes(),
            };

            // Empty buffers decode to empty Vec across all float types.
            assert!(decode_f32_vec(&[], endianness, "empty").unwrap().is_empty());
            for scalar in [
                ScalarType::F16,
                ScalarType::BF16,
                ScalarType::F32,
                ScalarType::F64,
            ] {
                assert!(decode_float_vec(&[], scalar, endianness, "empty")
                    .unwrap()
                    .is_empty());
            }

            let f16_buf: Vec<u8> = f16_patterns.into_iter().flat_map(encode_u16).collect();
            assert_bits_eq(
                &decode_float_vec(&f16_buf, ScalarType::F16, endianness, "f16").unwrap(),
                &reference_decode_float_vec(&f16_buf, ScalarType::F16, endianness),
                &format!("F16 {endianness:?}"),
            );

            let bf16_buf: Vec<u8> = bf16_patterns.into_iter().flat_map(encode_u16).collect();
            assert_bits_eq(
                &decode_float_vec(&bf16_buf, ScalarType::BF16, endianness, "bf16").unwrap(),
                &reference_decode_float_vec(&bf16_buf, ScalarType::BF16, endianness),
                &format!("BF16 {endianness:?}"),
            );

            let f32_buf: Vec<u8> = f32_patterns.into_iter().flat_map(encode_u32).collect();
            let f32_ref = reference_decode_float_vec(&f32_buf, ScalarType::F32, endianness);
            assert_bits_eq(
                &decode_f32_vec(&f32_buf, endianness, "f32").unwrap(),
                &f32_ref,
                &format!("decode_f32_vec {endianness:?}"),
            );
            assert_bits_eq(
                &decode_float_vec(&f32_buf, ScalarType::F32, endianness, "f32").unwrap(),
                &f32_ref,
                &format!("F32 {endianness:?}"),
            );

            let f64_buf: Vec<u8> = f64_patterns.into_iter().flat_map(encode_u64).collect();
            assert_bits_eq(
                &decode_float_vec(&f64_buf, ScalarType::F64, endianness, "f64").unwrap(),
                &reference_decode_float_vec(&f64_buf, ScalarType::F64, endianness),
                &format!("F64 {endianness:?}"),
            );

            // Trailing-byte length errors preserve exact field & message format.
            for bad_len in 1..4 {
                let err = decode_f32_vec(&vec![0u8; bad_len], endianness, "emb").unwrap_err();
                assert_eq!(
                    err.to_string(),
                    format!(
                        "messagepack ext value decode failed: emb: byte length {bad_len} is not divisible by 4"
                    )
                );
            }
            for scalar in [
                ScalarType::F16,
                ScalarType::BF16,
                ScalarType::F32,
                ScalarType::F64,
            ] {
                let size = scalar.element_size();
                let bad_len = size + 1;
                let err =
                    decode_float_vec(&vec![0u8; bad_len], scalar, endianness, "pool").unwrap_err();
                assert_eq!(
                    err.to_string(),
                    format!(
                        "messagepack ext value decode failed: pool: byte length {bad_len} is not divisible by {size}"
                    )
                );
            }

            // Integer scalars are rejected with exact diagnostic.
            for int_scalar in [ScalarType::I32, ScalarType::I64] {
                let err = decode_float_vec(&[], int_scalar, endianness, "ids").unwrap_err();
                assert_eq!(
                    err.to_string(),
                    format!(
                        "messagepack ext value decode failed: ids: expected a floating-point dtype, got {int_scalar:?}"
                    )
                );
            }
        }
    }
}
