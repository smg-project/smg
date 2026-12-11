use bytes::Bytes;

use super::super::*;
use crate::error::{MediaErrorCode, MediaFault};

/// Valid 8x8 solid-red (`#e02020`) HEIC (`ftypheic`, HEVC-encoded).
const SAMPLE_HEIC: &[u8] = &[
    0x00, 0x00, 0x00, 0x1C, 0x66, 0x74, 0x79, 0x70, 0x68, 0x65, 0x69, 0x63, 0x00, 0x00, 0x00, 0x00,
    0x6D, 0x69, 0x66, 0x31, 0x68, 0x65, 0x69, 0x63, 0x6D, 0x69, 0x61, 0x66, 0x00, 0x00, 0x01, 0x7D,
    0x6D, 0x65, 0x74, 0x61, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x21, 0x68, 0x64, 0x6C, 0x72,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x70, 0x69, 0x63, 0x74, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0E, 0x70, 0x69, 0x74,
    0x6D, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x22, 0x69, 0x6C, 0x6F, 0x63, 0x00,
    0x00, 0x00, 0x00, 0x44, 0x40, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x01, 0xA1, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x37, 0x00, 0x00, 0x00, 0x23, 0x69, 0x69, 0x6E,
    0x66, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x15, 0x69, 0x6E, 0x66, 0x65, 0x02,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x68, 0x76, 0x63, 0x31, 0x00, 0x00, 0x00, 0x00, 0xFD,
    0x69, 0x70, 0x72, 0x70, 0x00, 0x00, 0x00, 0xDD, 0x69, 0x70, 0x63, 0x6F, 0x00, 0x00, 0x00, 0x76,
    0x68, 0x76, 0x63, 0x43, 0x01, 0x03, 0x70, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x1E, 0xF0, 0x00, 0xFC, 0xFD, 0xF8, 0xF8, 0x00, 0x00, 0x0F, 0x03, 0x20, 0x00, 0x01, 0x00, 0x18,
    0x40, 0x01, 0x0C, 0x01, 0xFF, 0xFF, 0x03, 0x70, 0x00, 0x00, 0x03, 0x00, 0x90, 0x00, 0x00, 0x03,
    0x00, 0x00, 0x03, 0x00, 0x1E, 0xBA, 0x02, 0x40, 0x21, 0x00, 0x01, 0x00, 0x2A, 0x42, 0x01, 0x01,
    0x03, 0x70, 0x00, 0x00, 0x03, 0x00, 0x90, 0x00, 0x00, 0x03, 0x00, 0x00, 0x03, 0x00, 0x1E, 0xA0,
    0x20, 0x81, 0x05, 0x96, 0xEA, 0xAE, 0x9A, 0xE6, 0xE0, 0x21, 0xA0, 0xC0, 0x80, 0x00, 0x00, 0x03,
    0x00, 0x80, 0x00, 0x00, 0x03, 0x00, 0x84, 0x22, 0x00, 0x01, 0x00, 0x06, 0x44, 0x01, 0xC1, 0x73,
    0xC1, 0x89, 0x00, 0x00, 0x00, 0x14, 0x69, 0x73, 0x70, 0x65, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x40, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x28, 0x63, 0x6C, 0x61, 0x70, 0x00, 0x00,
    0x00, 0x08, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x01, 0xFF, 0xFF,
    0xFF, 0xC8, 0x00, 0x00, 0x00, 0x02, 0xFF, 0xFF, 0xFF, 0xC8, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00,
    0x00, 0x13, 0x63, 0x6F, 0x6C, 0x72, 0x6E, 0x63, 0x6C, 0x78, 0x00, 0x01, 0x00, 0x0D, 0x00, 0x06,
    0x80, 0x00, 0x00, 0x00, 0x10, 0x70, 0x69, 0x78, 0x69, 0x00, 0x00, 0x00, 0x00, 0x03, 0x08, 0x08,
    0x08, 0x00, 0x00, 0x00, 0x18, 0x69, 0x70, 0x6D, 0x61, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x01, 0x05, 0x81, 0x02, 0x83, 0x04, 0x05, 0x00, 0x00, 0x00, 0x3F, 0x6D, 0x64, 0x61,
    0x74, 0x00, 0x00, 0x00, 0x33, 0x28, 0x01, 0xAF, 0x06, 0x32, 0x16, 0x87, 0x34, 0x89, 0x20, 0xF0,
    0xBF, 0xA7, 0x4F, 0xFF, 0xFF, 0xC7, 0x6F, 0xF6, 0x5F, 0xBA, 0x88, 0x8B, 0x35, 0xB2, 0x7A, 0xE1,
    0x1F, 0xA0, 0x63, 0xC7, 0xE4, 0xB7, 0x90, 0x91, 0x9E, 0xF4, 0x5F, 0x7B, 0x18, 0x52, 0xE5, 0x3C,
    0x74, 0x20, 0xF4, 0x9C, 0x53, 0xB9, 0xCD, 0x80,
];

/// Valid 8x8 solid-green (`#20c040`) HEIF (`ftypmif1`, HEVC-encoded).
const SAMPLE_HEIF: &[u8] = &[
    0x00, 0x00, 0x00, 0x1C, 0x66, 0x74, 0x79, 0x70, 0x6D, 0x69, 0x66, 0x31, 0x00, 0x00, 0x00, 0x00,
    0x6D, 0x69, 0x66, 0x31, 0x68, 0x65, 0x69, 0x63, 0x6D, 0x69, 0x61, 0x66, 0x00, 0x00, 0x01, 0x7D,
    0x6D, 0x65, 0x74, 0x61, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x21, 0x68, 0x64, 0x6C, 0x72,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x70, 0x69, 0x63, 0x74, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0E, 0x70, 0x69, 0x74,
    0x6D, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x22, 0x69, 0x6C, 0x6F, 0x63, 0x00,
    0x00, 0x00, 0x00, 0x44, 0x40, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x01, 0xA1, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x33, 0x00, 0x00, 0x00, 0x23, 0x69, 0x69, 0x6E,
    0x66, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x15, 0x69, 0x6E, 0x66, 0x65, 0x02,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x68, 0x76, 0x63, 0x31, 0x00, 0x00, 0x00, 0x00, 0xFD,
    0x69, 0x70, 0x72, 0x70, 0x00, 0x00, 0x00, 0xDD, 0x69, 0x70, 0x63, 0x6F, 0x00, 0x00, 0x00, 0x76,
    0x68, 0x76, 0x63, 0x43, 0x01, 0x03, 0x70, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x1E, 0xF0, 0x00, 0xFC, 0xFD, 0xF8, 0xF8, 0x00, 0x00, 0x0F, 0x03, 0x20, 0x00, 0x01, 0x00, 0x18,
    0x40, 0x01, 0x0C, 0x01, 0xFF, 0xFF, 0x03, 0x70, 0x00, 0x00, 0x03, 0x00, 0x90, 0x00, 0x00, 0x03,
    0x00, 0x00, 0x03, 0x00, 0x1E, 0xBA, 0x02, 0x40, 0x21, 0x00, 0x01, 0x00, 0x2A, 0x42, 0x01, 0x01,
    0x03, 0x70, 0x00, 0x00, 0x03, 0x00, 0x90, 0x00, 0x00, 0x03, 0x00, 0x00, 0x03, 0x00, 0x1E, 0xA0,
    0x20, 0x81, 0x05, 0x96, 0xEA, 0xAE, 0x9A, 0xE6, 0xE0, 0x21, 0xA0, 0xC0, 0x80, 0x00, 0x00, 0x03,
    0x00, 0x80, 0x00, 0x00, 0x03, 0x00, 0x84, 0x22, 0x00, 0x01, 0x00, 0x06, 0x44, 0x01, 0xC1, 0x73,
    0xC1, 0x89, 0x00, 0x00, 0x00, 0x14, 0x69, 0x73, 0x70, 0x65, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x40, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x28, 0x63, 0x6C, 0x61, 0x70, 0x00, 0x00,
    0x00, 0x08, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x01, 0xFF, 0xFF,
    0xFF, 0xC8, 0x00, 0x00, 0x00, 0x02, 0xFF, 0xFF, 0xFF, 0xC8, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00,
    0x00, 0x13, 0x63, 0x6F, 0x6C, 0x72, 0x6E, 0x63, 0x6C, 0x78, 0x00, 0x01, 0x00, 0x0D, 0x00, 0x06,
    0x80, 0x00, 0x00, 0x00, 0x10, 0x70, 0x69, 0x78, 0x69, 0x00, 0x00, 0x00, 0x00, 0x03, 0x08, 0x08,
    0x08, 0x00, 0x00, 0x00, 0x18, 0x69, 0x70, 0x6D, 0x61, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x01, 0x05, 0x81, 0x02, 0x83, 0x04, 0x05, 0x00, 0x00, 0x00, 0x3B, 0x6D, 0x64, 0x61,
    0x74, 0x00, 0x00, 0x00, 0x2F, 0x28, 0x01, 0xAF, 0x06, 0x32, 0x16, 0x07, 0x34, 0x89, 0x85, 0xFF,
    0xFF, 0xFE, 0x8B, 0x7F, 0xFF, 0xFC, 0xE8, 0xC9, 0x66, 0x97, 0xB7, 0x44, 0xBD, 0xE8, 0x63, 0xC7,
    0xE4, 0xB6, 0xC2, 0x5A, 0x9B, 0xE8, 0x5F, 0x7A, 0xD6, 0x76, 0xE2, 0x33, 0x28, 0x20, 0xF4, 0x9B,
    0x8B, 0x79, 0xC5, 0x80,
];

/// Valid 8x8 solid-blue (`#2080e0`) AVIF (`ftypavif`, AV1-encoded).
const SAMPLE_AVIF: &[u8] = &[
    0x00, 0x00, 0x00, 0x20, 0x66, 0x74, 0x79, 0x70, 0x61, 0x76, 0x69, 0x66, 0x00, 0x00, 0x00, 0x00,
    0x61, 0x76, 0x69, 0x66, 0x6D, 0x69, 0x66, 0x31, 0x6D, 0x69, 0x61, 0x66, 0x4D, 0x41, 0x31, 0x42,
    0x00, 0x00, 0x00, 0xF9, 0x6D, 0x65, 0x74, 0x61, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x2F,
    0x68, 0x64, 0x6C, 0x72, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x70, 0x69, 0x63, 0x74,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x50, 0x69, 0x63, 0x74,
    0x75, 0x72, 0x65, 0x48, 0x61, 0x6E, 0x64, 0x6C, 0x65, 0x72, 0x00, 0x00, 0x00, 0x00, 0x0E, 0x70,
    0x69, 0x74, 0x6D, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x1E, 0x69, 0x6C, 0x6F,
    0x63, 0x00, 0x00, 0x00, 0x00, 0x44, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00,
    0x00, 0x01, 0x21, 0x00, 0x00, 0x00, 0x1C, 0x00, 0x00, 0x00, 0x28, 0x69, 0x69, 0x6E, 0x66, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x1A, 0x69, 0x6E, 0x66, 0x65, 0x02, 0x00, 0x00,
    0x00, 0x00, 0x01, 0x00, 0x00, 0x61, 0x76, 0x30, 0x31, 0x43, 0x6F, 0x6C, 0x6F, 0x72, 0x00, 0x00,
    0x00, 0x00, 0x6A, 0x69, 0x70, 0x72, 0x70, 0x00, 0x00, 0x00, 0x4B, 0x69, 0x70, 0x63, 0x6F, 0x00,
    0x00, 0x00, 0x14, 0x69, 0x73, 0x70, 0x65, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00,
    0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x10, 0x70, 0x69, 0x78, 0x69, 0x00, 0x00, 0x00, 0x00, 0x03,
    0x08, 0x08, 0x08, 0x00, 0x00, 0x00, 0x0C, 0x61, 0x76, 0x31, 0x43, 0x81, 0x00, 0x0C, 0x00, 0x00,
    0x00, 0x00, 0x13, 0x63, 0x6F, 0x6C, 0x72, 0x6E, 0x63, 0x6C, 0x78, 0x00, 0x02, 0x00, 0x02, 0x00,
    0x02, 0x00, 0x00, 0x00, 0x00, 0x17, 0x69, 0x70, 0x6D, 0x61, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x01, 0x00, 0x01, 0x04, 0x01, 0x02, 0x83, 0x04, 0x00, 0x00, 0x00, 0x24, 0x6D, 0x64, 0x61,
    0x74, 0x0A, 0x05, 0x18, 0x08, 0xBF, 0x6C, 0x02, 0x32, 0x13, 0x12, 0x80, 0x00, 0x00, 0x40, 0x00,
    0x00, 0x40, 0x03, 0x50, 0xB6, 0xB1, 0x0D, 0x19, 0x30, 0x8A, 0x1A, 0x87, 0x10,
];

/// Valid 8x8 compact `mif3` (`mini` box, no compatible brands) solid-blue (`#2080e0`) AV1 image.
#[cfg(feature = "heif")]
const SAMPLE_MIF3_COMPACT: &[u8] = &[
    0x00, 0x00, 0x00, 0x10, 0x66, 0x74, 0x79, 0x70, 0x6D, 0x69, 0x66, 0x33, 0x61, 0x76, 0x69, 0x66,
    0x00, 0x00, 0x00, 0x37, 0x6D, 0x69, 0x6E, 0x69, 0x20, 0x08, 0x07, 0x0E, 0x18, 0x5D, 0x8C, 0x0C,
    0x58, 0x5D, 0x8C, 0x50, 0xC8, 0x00, 0x6C, 0x81, 0x00, 0x0C, 0x00, 0x0A, 0x05, 0x18, 0x08, 0xBF,
    0x6C, 0x02, 0x32, 0x13, 0x12, 0x80, 0x00, 0x00, 0x40, 0x00, 0x00, 0x40, 0x03, 0x50, 0xB6, 0xB1,
    0x0D, 0x19, 0x30, 0x8A, 0x1A, 0x87, 0x10,
];

/// Valid 8x8 10-bit bright-yellow (`#ffff20`) HEIC (`ftypheic`, 10-bit HEVC).
#[cfg(feature = "heif")]
const SAMPLE_HEIC_10BIT: &[u8] = &[
    0x00, 0x00, 0x00, 0x1C, 0x66, 0x74, 0x79, 0x70, 0x68, 0x65, 0x69, 0x63, 0x00, 0x00, 0x00, 0x00,
    0x6D, 0x69, 0x66, 0x31, 0x68, 0x65, 0x69, 0x63, 0x6D, 0x69, 0x61, 0x66, 0x00, 0x00, 0x01, 0x7C,
    0x6D, 0x65, 0x74, 0x61, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x21, 0x68, 0x64, 0x6C, 0x72,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x70, 0x69, 0x63, 0x74, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0E, 0x70, 0x69, 0x74,
    0x6D, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x22, 0x69, 0x6C, 0x6F, 0x63, 0x00,
    0x00, 0x00, 0x00, 0x44, 0x40, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x01, 0xA0, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x37, 0x00, 0x00, 0x00, 0x23, 0x69, 0x69, 0x6E,
    0x66, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x15, 0x69, 0x6E, 0x66, 0x65, 0x02,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x68, 0x76, 0x63, 0x31, 0x00, 0x00, 0x00, 0x00, 0xFC,
    0x69, 0x70, 0x72, 0x70, 0x00, 0x00, 0x00, 0xDC, 0x69, 0x70, 0x63, 0x6F, 0x00, 0x00, 0x00, 0x75,
    0x68, 0x76, 0x63, 0x43, 0x01, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x1E, 0xF0, 0x00, 0xFC, 0xFD, 0xFA, 0xFA, 0x00, 0x00, 0x0F, 0x03, 0x20, 0x00, 0x01, 0x00, 0x17,
    0x40, 0x01, 0x0C, 0x01, 0xFF, 0xFF, 0x04, 0x08, 0x00, 0x00, 0x03, 0x00, 0x9D, 0xB8, 0x00, 0x00,
    0x03, 0x00, 0x00, 0x1E, 0xBA, 0x02, 0x40, 0x21, 0x00, 0x01, 0x00, 0x2A, 0x42, 0x01, 0x01, 0x04,
    0x08, 0x00, 0x00, 0x03, 0x00, 0x9D, 0xB8, 0x00, 0x00, 0x03, 0x00, 0x00, 0x1E, 0xA0, 0x20, 0x81,
    0x04, 0xD9, 0x6E, 0xAA, 0xE9, 0xAE, 0x6E, 0x02, 0x1A, 0x0C, 0x08, 0x00, 0x00, 0x03, 0x00, 0x08,
    0x00, 0x00, 0x03, 0x00, 0x08, 0x40, 0x22, 0x00, 0x01, 0x00, 0x06, 0x44, 0x01, 0xC1, 0x73, 0xC1,
    0x89, 0x00, 0x00, 0x00, 0x14, 0x69, 0x73, 0x70, 0x65, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x40, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x28, 0x63, 0x6C, 0x61, 0x70, 0x00, 0x00, 0x00,
    0x08, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x01, 0xFF, 0xFF, 0xFF,
    0xC8, 0x00, 0x00, 0x00, 0x02, 0xFF, 0xFF, 0xFF, 0xC8, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00,
    0x13, 0x63, 0x6F, 0x6C, 0x72, 0x6E, 0x63, 0x6C, 0x78, 0x00, 0x01, 0x00, 0x0D, 0x00, 0x06, 0x80,
    0x00, 0x00, 0x00, 0x10, 0x70, 0x69, 0x78, 0x69, 0x00, 0x00, 0x00, 0x00, 0x03, 0x0A, 0x0A, 0x0A,
    0x00, 0x00, 0x00, 0x18, 0x69, 0x70, 0x6D, 0x61, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
    0x00, 0x01, 0x05, 0x81, 0x02, 0x83, 0x04, 0x05, 0x00, 0x00, 0x00, 0x3F, 0x6D, 0x64, 0x61, 0x74,
    0x00, 0x00, 0x00, 0x33, 0x28, 0x01, 0xAF, 0x06, 0x32, 0x16, 0x87, 0x34, 0x89, 0x20, 0xE5, 0xBF,
    0xD9, 0x85, 0x7F, 0xFF, 0xFE, 0xFE, 0xCF, 0xF6, 0x5E, 0x8B, 0xEA, 0xCD, 0x6C, 0x9E, 0xB8, 0x47,
    0xE8, 0x63, 0xC7, 0xE4, 0xB7, 0x90, 0x91, 0x9E, 0xF4, 0x5F, 0x7B, 0x18, 0x52, 0xE5, 0x3C, 0x74,
    0x20, 0xF4, 0x9C, 0x53, 0xB9, 0xCD, 0x80,
];

/// Valid 8x8 10-bit bright-cyan (`#20ffff`) AVIF (`ftypavif`, 10-bit AV1).
#[cfg(feature = "heif")]
const SAMPLE_AVIF_10BIT: &[u8] = &[
    0x00, 0x00, 0x00, 0x1C, 0x66, 0x74, 0x79, 0x70, 0x61, 0x76, 0x69, 0x66, 0x00, 0x00, 0x00, 0x00,
    0x61, 0x76, 0x69, 0x66, 0x6D, 0x69, 0x66, 0x31, 0x6D, 0x69, 0x61, 0x66, 0x00, 0x00, 0x00, 0xEA,
    0x6D, 0x65, 0x74, 0x61, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x21, 0x68, 0x64, 0x6C, 0x72,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x70, 0x69, 0x63, 0x74, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0E, 0x70, 0x69, 0x74,
    0x6D, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x22, 0x69, 0x6C, 0x6F, 0x63, 0x00,
    0x00, 0x00, 0x00, 0x44, 0x40, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x01, 0x0E, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x22, 0x00, 0x00, 0x00, 0x23, 0x69, 0x69, 0x6E,
    0x66, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x15, 0x69, 0x6E, 0x66, 0x65, 0x02,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x61, 0x76, 0x30, 0x31, 0x00, 0x00, 0x00, 0x00, 0x6A,
    0x69, 0x70, 0x72, 0x70, 0x00, 0x00, 0x00, 0x4B, 0x69, 0x70, 0x63, 0x6F, 0x00, 0x00, 0x00, 0x13,
    0x63, 0x6F, 0x6C, 0x72, 0x6E, 0x63, 0x6C, 0x78, 0x00, 0x01, 0x00, 0x0D, 0x00, 0x06, 0x80, 0x00,
    0x00, 0x00, 0x0C, 0x61, 0x76, 0x31, 0x43, 0x81, 0x00, 0x4C, 0x00, 0x00, 0x00, 0x00, 0x14, 0x69,
    0x73, 0x70, 0x65, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x08, 0x00,
    0x00, 0x00, 0x10, 0x70, 0x69, 0x78, 0x69, 0x00, 0x00, 0x00, 0x00, 0x03, 0x0A, 0x0A, 0x0A, 0x00,
    0x00, 0x00, 0x17, 0x69, 0x70, 0x6D, 0x61, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00,
    0x01, 0x04, 0x01, 0x82, 0x03, 0x04, 0x00, 0x00, 0x00, 0x2A, 0x6D, 0x64, 0x61, 0x74, 0x12, 0x00,
    0x0A, 0x08, 0x18, 0x08, 0xBF, 0x62, 0x80, 0x86, 0x83, 0x42, 0x32, 0x14, 0x11, 0x80, 0x02, 0x08,
    0x20, 0x84, 0x00, 0x00, 0x68, 0xD2, 0x15, 0x0B, 0x0E, 0x8F, 0x26, 0x2C, 0xE6, 0x0F, 0x29, 0xA0,
];

/// Valid 8x8 8-bit monochrome (`#b0`) AVIF (`ftypavif`, monochrome AV1).
#[cfg(feature = "heif")]
const SAMPLE_AVIF_MONOCHROME: &[u8] = &[
    0x00, 0x00, 0x00, 0x1C, 0x66, 0x74, 0x79, 0x70, 0x61, 0x76, 0x69, 0x66, 0x00, 0x00, 0x00, 0x00,
    0x61, 0x76, 0x69, 0x66, 0x6D, 0x69, 0x66, 0x31, 0x6D, 0x69, 0x61, 0x66, 0x00, 0x00, 0x00, 0xE8,
    0x6D, 0x65, 0x74, 0x61, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x21, 0x68, 0x64, 0x6C, 0x72,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x70, 0x69, 0x63, 0x74, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0E, 0x70, 0x69, 0x74,
    0x6D, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x22, 0x69, 0x6C, 0x6F, 0x63, 0x00,
    0x00, 0x00, 0x00, 0x44, 0x40, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x01, 0x0C, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x15, 0x00, 0x00, 0x00, 0x23, 0x69, 0x69, 0x6E,
    0x66, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x15, 0x69, 0x6E, 0x66, 0x65, 0x02,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x61, 0x76, 0x30, 0x31, 0x00, 0x00, 0x00, 0x00, 0x68,
    0x69, 0x70, 0x72, 0x70, 0x00, 0x00, 0x00, 0x49, 0x69, 0x70, 0x63, 0x6F, 0x00, 0x00, 0x00, 0x13,
    0x63, 0x6F, 0x6C, 0x72, 0x6E, 0x63, 0x6C, 0x78, 0x00, 0x01, 0x00, 0x0D, 0x00, 0x06, 0x80, 0x00,
    0x00, 0x00, 0x0C, 0x61, 0x76, 0x31, 0x43, 0x81, 0x00, 0x1C, 0x00, 0x00, 0x00, 0x00, 0x14, 0x69,
    0x73, 0x70, 0x65, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x08, 0x00,
    0x00, 0x00, 0x0E, 0x70, 0x69, 0x78, 0x69, 0x00, 0x00, 0x00, 0x00, 0x01, 0x08, 0x00, 0x00, 0x00,
    0x17, 0x69, 0x70, 0x6D, 0x61, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x04,
    0x01, 0x82, 0x03, 0x04, 0x00, 0x00, 0x00, 0x1D, 0x6D, 0x64, 0x61, 0x74, 0x12, 0x00, 0x0A, 0x05,
    0x18, 0x08, 0xBF, 0x61, 0x50, 0x32, 0x0A, 0x11, 0x80, 0x00, 0x01, 0x00, 0x01, 0x48, 0xE9, 0xE2,
    0x18,
];

/// Valid 8x8 8-bit monochrome (`#b0`) HEIC (`ftypheic`, monochrome HEVC).
#[cfg(feature = "heif")]
const SAMPLE_HEIC_MONOCHROME: &[u8] = &[
    0x00, 0x00, 0x00, 0x1C, 0x66, 0x74, 0x79, 0x70, 0x68, 0x65, 0x69, 0x63, 0x00, 0x00, 0x00, 0x00,
    0x6D, 0x69, 0x66, 0x31, 0x68, 0x65, 0x69, 0x63, 0x6D, 0x69, 0x61, 0x66, 0x00, 0x00, 0x01, 0x76,
    0x6D, 0x65, 0x74, 0x61, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x21, 0x68, 0x64, 0x6C, 0x72,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x70, 0x69, 0x63, 0x74, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0E, 0x70, 0x69, 0x74,
    0x6D, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x22, 0x69, 0x6C, 0x6F, 0x63, 0x00,
    0x00, 0x00, 0x00, 0x44, 0x40, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x01, 0x9A, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x24, 0x00, 0x00, 0x00, 0x23, 0x69, 0x69, 0x6E,
    0x66, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x15, 0x69, 0x6E, 0x66, 0x65, 0x02,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x68, 0x76, 0x63, 0x31, 0x00, 0x00, 0x00, 0x00, 0xF6,
    0x69, 0x70, 0x72, 0x70, 0x00, 0x00, 0x00, 0xD6, 0x69, 0x70, 0x63, 0x6F, 0x00, 0x00, 0x00, 0x71,
    0x68, 0x76, 0x63, 0x43, 0x01, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x1E, 0xF0, 0x00, 0xFC, 0xFC, 0xF8, 0xF8, 0x00, 0x00, 0x0F, 0x03, 0x20, 0x00, 0x01, 0x00, 0x17,
    0x40, 0x01, 0x0C, 0x01, 0xFF, 0xFF, 0x04, 0x08, 0x00, 0x00, 0x03, 0x00, 0x9F, 0xF8, 0x00, 0x00,
    0x03, 0x00, 0x00, 0x1E, 0xBA, 0x02, 0x40, 0x21, 0x00, 0x01, 0x00, 0x26, 0x42, 0x01, 0x01, 0x04,
    0x08, 0x00, 0x00, 0x03, 0x00, 0x9F, 0xF8, 0x00, 0x00, 0x03, 0x00, 0x00, 0x1E, 0xC0, 0x82, 0x04,
    0x16, 0x5B, 0xAA, 0xBA, 0x6B, 0x9B, 0x02, 0x00, 0x00, 0x03, 0x00, 0x02, 0x00, 0x00, 0x03, 0x00,
    0x02, 0x10, 0x22, 0x00, 0x01, 0x00, 0x06, 0x44, 0x01, 0xC1, 0x73, 0xC1, 0x89, 0x00, 0x00, 0x00,
    0x14, 0x69, 0x73, 0x70, 0x65, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00,
    0x40, 0x00, 0x00, 0x00, 0x28, 0x63, 0x6C, 0x61, 0x70, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x01, 0xFF, 0xFF, 0xFF, 0xC8, 0x00, 0x00, 0x00,
    0x02, 0xFF, 0xFF, 0xFF, 0xC8, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x13, 0x63, 0x6F, 0x6C,
    0x72, 0x6E, 0x63, 0x6C, 0x78, 0x00, 0x01, 0x00, 0x0D, 0x00, 0x06, 0x80, 0x00, 0x00, 0x00, 0x0E,
    0x70, 0x69, 0x78, 0x69, 0x00, 0x00, 0x00, 0x00, 0x01, 0x08, 0x00, 0x00, 0x00, 0x18, 0x69, 0x70,
    0x6D, 0x61, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x05, 0x81, 0x02, 0x83,
    0x04, 0x05, 0x00, 0x00, 0x00, 0x2C, 0x6D, 0x64, 0x61, 0x74, 0x00, 0x00, 0x00, 0x20, 0x28, 0x01,
    0xAE, 0x0C, 0x64, 0x24, 0xA2, 0x40, 0xB4, 0xD3, 0x2D, 0xFD, 0x84, 0xE7, 0x53, 0x86, 0xDD, 0xA0,
    0x7B, 0xED, 0xBD, 0xF6, 0x32, 0x84, 0x51, 0xA2, 0x07, 0x40, 0x2F, 0x50, 0x48, 0xD7,
];

fn assert_client_image_error(err: MediaConnectorError, context: &str) {
    assert!(
        matches!(err, MediaConnectorError::Image(_)),
        "{context}: expected MediaConnectorError::Image, got {err:?}"
    );
    assert_eq!(err.fault(), MediaFault::Client, "{context}: fault");
    assert_eq!(
        err.code(),
        MediaErrorCode::InvalidRequest,
        "{context}: error code"
    );
}

fn decode_inline(bytes: &'static [u8]) -> Result<Arc<ImageFrame>, MediaConnectorError> {
    MediaConnector::decode_image(
        Bytes::from_static(bytes),
        ImageDetail::Auto,
        None,
        TransparencyPolicy::KeepAlpha,
        ImageSource::InlineBytes,
    )
}

#[cfg(feature = "heif")]
fn available_codecs() -> (bool, bool) {
    use libheif_rs::{CompressionFormat, LibHeif};

    let lib = LibHeif::new();
    let has_hevc = !lib
        .decoder_descriptors(1, Some(CompressionFormat::Hevc))
        .is_empty();
    let has_av1 = !lib
        .decoder_descriptors(1, Some(CompressionFormat::Av1))
        .is_empty();
    if std::env::var_os("SMG_REQUIRE_HEIF_CODECS").is_some_and(|v| !v.is_empty()) {
        assert!(
            has_hevc && has_av1,
            "SMG_REQUIRE_HEIF_CODECS is set, expected both HEVC and AV1 decoders (hevc={has_hevc}, av1={has_av1})"
        );
    }
    (has_hevc, has_av1)
}

#[cfg(feature = "heif")]
fn assert_limit_kind(
    err: &image::ImageError,
    expected: image::error::LimitErrorKind,
    context: &str,
) {
    assert!(
        matches!(err, image::ImageError::Limits(limit) if limit.kind() == expected),
        "{context}: expected ImageError::Limits({expected:?}), got {err:?}"
    );
}

#[cfg(feature = "heif")]
fn assert_too_large_memory_limit(err: image::ImageError, context: &str) {
    assert_limit_kind(
        &err,
        image::error::LimitErrorKind::InsufficientMemory,
        context,
    );
    let mapped = MediaConnectorError::Image(err);
    assert_eq!(mapped.fault(), MediaFault::Client, "{context}: fault");
    assert_eq!(mapped.code(), MediaErrorCode::TooLarge, "{context}: code");
}

#[cfg(feature = "heif")]
fn record_header_reservation(
    bytes: &[u8],
    max_long_side_pixel: Option<u32>,
    context: &str,
) -> usize {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let charged = AtomicUsize::new(0);
    let record = |additional: usize| {
        charged.fetch_add(additional, Ordering::Relaxed);
        Ok(())
    };
    read_image_header(
        bytes,
        max_long_side_pixel,
        TransparencyPolicy::KeepAlpha,
        Some(&record),
    )
    .unwrap_or_else(|e| panic!("{context}: reservation recording failed: {e}"));
    charged.load(Ordering::Relaxed)
}

/// Appends a spec-valid 64 KiB AV1 `OBU_PADDING` OBU to `SAMPLE_AVIF`'s coded item so the
/// tracked `iloc` extent (65_568 B) exceeds the 49_332 B pixel-only estimate.
#[cfg(feature = "heif")]
fn build_padded_avif() -> Vec<u8> {
    const OBU_PADDING_PAYLOAD_LEN: usize = 65_536;
    const OBU_PADDING_HEADER: [u8; 4] = [0x7A, 0x80, 0x80, 0x04];
    const OBU_PADDING_ADDED: u32 = 65_540;

    let mut padded_avif =
        Vec::with_capacity(SAMPLE_AVIF.len() + OBU_PADDING_HEADER.len() + OBU_PADDING_PAYLOAD_LEN);
    padded_avif.extend_from_slice(SAMPLE_AVIF);
    padded_avif.extend_from_slice(&OBU_PADDING_HEADER);
    padded_avif.resize(padded_avif.len() + OBU_PADDING_PAYLOAD_LEN, 0);
    let new_iloc_len = (28u32 + OBU_PADDING_ADDED).to_be_bytes();
    padded_avif[131..135].copy_from_slice(&new_iloc_len);
    let new_mdat_len = (36u32 + OBU_PADDING_ADDED).to_be_bytes();
    padded_avif[281..285].copy_from_slice(&new_mdat_len);
    padded_avif
}

#[test]
fn zero_dimension_images_are_rejected_with_decoding_error() {
    for (width, height, format) in [
        (0, 8, None),
        (8, 0, Some(image::ImageFormat::Png)),
        (0, 0, None),
    ] {
        let err = reject_zero_dimensions(width, height, format)
            .expect_err("zero dimensions must be rejected");
        assert!(
            matches!(
                err,
                MediaConnectorError::Image(image::ImageError::Decoding(_))
            ),
            "expected ImageError::Decoding, got {err:?}"
        );
        assert_client_image_error(err, "zero dimension");
    }
    assert!(reject_zero_dimensions(8, 8, None).is_ok());
}

#[cfg(feature = "heif")]
#[test]
fn heif_container_detection_matches_supported_ftyp_brands_only() {
    for brand in [
        b"mif1", b"mif2", b"mif3", b"msf1", b"jpgs", b"j2ki", b"heic", b"heix", b"hevc", b"hevx",
        b"avif", b"avis",
    ] {
        let mut header = [0u8; 16];
        header[4..8].copy_from_slice(b"ftyp");
        header[8..12].copy_from_slice(brand);
        assert!(
            heif::is_heif_container(&header),
            "brand {:?} must be recognized as HEIF/HEIC/AVIF",
            std::str::from_utf8(brand)
        );
    }
    assert!(
        heif::is_heif_container(b"\x00\x00\x00\x18ftypisom\x00\x00\x00\x00isomavif"),
        "isom major brand with avif compatible brand must match"
    );
    assert!(
        !heif::is_heif_container(b"\x00\x00\x00\x14ftypisom\x00\x00\x00\x00isomavif"),
        "compatible brand past declared ftyp box end must not match"
    );
    assert!(
        !heif::is_heif_container(&[0u8; 12]),
        "short header must not match"
    );
    assert!(
        !heif::is_heif_container(b"\x00\x00\x00\x14ftypisom\x00\x00\x00\x00iso2"),
        "MP4 isom-only brand must not match"
    );
    assert!(
        !heif::is_heif_container(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"),
        "PNG signature must not match"
    );
}

#[cfg(feature = "heif")]
#[test]
fn heif_feature_decodes_heic_heif_and_avif_or_errors_cleanly_without_codec() {
    let (has_hevc, has_av1) = available_codecs();

    let cases: &[(&str, &'static [u8], bool, [u8; 3])] = &[
        ("heic", SAMPLE_HEIC, has_hevc, [0xE0, 0x20, 0x20]),
        ("heif", SAMPLE_HEIF, has_hevc, [0x20, 0xC0, 0x40]),
        ("avif", SAMPLE_AVIF, has_av1, [0x20, 0x80, 0xE0]),
    ];

    for &(label, bytes, codec_available, expected_rgb) in cases {
        let (header_size, _) =
            encoded_image_size(bytes, None).unwrap_or_else(|e| panic!("{label} header: {e}"));
        assert_eq!(header_size, ImageSize::new(8, 8), "{label} header size");

        let frame = decode_inline(bytes).unwrap_or_else(|e| panic!("{label} decode_image: {e}"));
        assert_eq!(frame.size(), ImageSize::new(8, 8), "{label} frame size");

        if codec_available {
            let img = frame
                .image()
                .unwrap_or_else(|e| panic!("{label} pixel decode with codec present: {e}"));
            assert_eq!((img.width(), img.height()), (8, 8), "{label} decoded dims");
            let rgb = img.to_rgb8();
            let px = rgb.get_pixel(4, 4).0;
            for (ch, (&actual, &expected)) in px.iter().zip(expected_rgb.iter()).enumerate() {
                assert!(
                    actual.abs_diff(expected) <= 30,
                    "{label} channel {ch}: got {px:?}, expected ~{expected_rgb:?}"
                );
            }
        } else {
            let err = frame
                .image()
                .expect_err("missing codec must return an error cleanly");
            assert_client_image_error(err, label);
        }
    }
}

#[cfg(feature = "heif")]
#[test]
fn heif_feature_decodes_ten_bit_heic_and_avif_to_full_range_8bit() {
    use libheif_rs::HeifContext;

    let (has_hevc, has_av1) = available_codecs();

    let cases: &[(&str, &'static [u8], bool, [u8; 3])] = &[
        (
            "heic-10bit",
            SAMPLE_HEIC_10BIT,
            has_hevc,
            [0xFF, 0xFF, 0x20],
        ),
        ("avif-10bit", SAMPLE_AVIF_10BIT, has_av1, [0x20, 0xFF, 0xFF]),
    ];

    for &(label, bytes, codec_available, expected_rgb) in cases {
        let ctx =
            HeifContext::read_from_bytes(bytes).unwrap_or_else(|e| panic!("{label} context: {e}"));
        let handle = ctx
            .primary_image_handle()
            .unwrap_or_else(|e| panic!("{label} handle: {e}"));
        assert_eq!(
            handle.luma_bits_per_pixel(),
            10,
            "{label} fixture must be 10-bit"
        );

        let frame = decode_inline(bytes).unwrap_or_else(|e| panic!("{label} decode_image: {e}"));
        assert_eq!(frame.size(), ImageSize::new(8, 8), "{label} frame size");

        if codec_available {
            let img = frame
                .image()
                .unwrap_or_else(|e| panic!("{label} pixel decode with codec present: {e}"));
            assert_eq!((img.width(), img.height()), (8, 8), "{label} decoded dims");
            let rgb = img.to_rgb8();
            let px = rgb.get_pixel(4, 4).0;
            for (ch, (&actual, &expected)) in px.iter().zip(expected_rgb.iter()).enumerate() {
                if expected >= 0xF0 {
                    assert!(
                        actual >= 240,
                        "{label} bright channel {ch} was crushed (expected >= 240): got {px:?}"
                    );
                } else {
                    assert!(
                        actual.abs_diff(expected) <= 30,
                        "{label} channel {ch}: got {px:?}, expected ~{expected_rgb:?}"
                    );
                }
            }
        } else {
            let err = frame
                .image()
                .expect_err("missing codec must return an error cleanly");
            assert_client_image_error(err, label);
        }
    }
}

#[cfg(feature = "heif")]
#[test]
fn heif_feature_decodes_monochrome_avif_and_heic() {
    use libheif_rs::{ColorSpace, HeifContext};

    let (has_hevc, has_av1) = available_codecs();

    let cases: &[(&str, &'static [u8], bool, u8)] = &[
        ("avif-mono", SAMPLE_AVIF_MONOCHROME, has_av1, 0xB0),
        ("heic-mono", SAMPLE_HEIC_MONOCHROME, has_hevc, 0xB0),
    ];

    for &(label, bytes, codec_available, expected_luma) in cases {
        let ctx =
            HeifContext::read_from_bytes(bytes).unwrap_or_else(|e| panic!("{label} context: {e}"));
        let handle = ctx
            .primary_image_handle()
            .unwrap_or_else(|e| panic!("{label} handle: {e}"));
        assert_eq!(
            handle
                .preferred_decoding_colorspace()
                .unwrap_or_else(|e| panic!("{label} colorspace: {e}")),
            ColorSpace::Monochrome,
            "{label} fixture must report monochrome colorspace"
        );

        let frame = decode_inline(bytes).unwrap_or_else(|e| panic!("{label} decode_image: {e}"));
        assert_eq!(frame.size(), ImageSize::new(8, 8), "{label} frame size");

        if codec_available {
            let img = frame
                .image()
                .unwrap_or_else(|e| panic!("{label} pixel decode with codec present: {e}"));
            assert_eq!(img.color(), image::ColorType::L8, "{label} color type");
            assert_eq!((img.width(), img.height()), (8, 8), "{label} decoded dims");
            let luma = img.to_luma8().get_pixel(4, 4).0[0];
            assert!(
                luma.abs_diff(expected_luma) <= 25,
                "{label} luma: got {luma}, expected ~{expected_luma}"
            );
        } else {
            let err = frame
                .image()
                .expect_err("missing codec must return an error cleanly");
            assert_client_image_error(err, label);
        }
    }
}

#[cfg(feature = "heif")]
#[test]
fn heif_feature_enforces_output_dimension_limits() {
    use image::error::LimitErrorKind;

    let (has_hevc, _) = available_codecs();

    for (label, bytes) in [("heic", SAMPLE_HEIC), ("avif", SAMPLE_AVIF)] {
        let mut dim_limits = image::Limits::default();
        dim_limits.max_image_width = Some(4);
        let err = heif::decode_into_pool_with_limits(bytes, dim_limits)
            .expect_err("width exceeding max_image_width must be rejected");
        assert_limit_kind(&err, LimitErrorKind::DimensionError, label);
    }

    // Exact output dimension bounds (`8x8`) must allow a cropped HEIC whose coded plane is larger
    // (`SAMPLE_HEIC` has a 64x64 HEVC `ispe` plane cropped via `clap` to 8x8 output).
    let mut exact_limits = image::Limits::default();
    exact_limits.max_image_width = Some(8);
    exact_limits.max_image_height = Some(8);
    if has_hevc {
        let decoded = heif::decode_into_pool_with_limits(SAMPLE_HEIC, exact_limits)
            .unwrap_or_else(|e| panic!("cropped HEIC must decode under exact 8x8 limits: {e}"));
        assert_eq!((decoded.width(), decoded.height()), (8, 8));
    } else {
        let err = heif::decode_into_pool_with_limits(SAMPLE_HEIC, exact_limits)
            .expect_err("missing HEVC codec must return an error cleanly");
        assert_client_image_error(MediaConnectorError::Image(err), "heic exact limits");
    }
}

#[cfg(feature = "heif")]
#[test]
fn heif_feature_enforces_memory_limits_across_copy_and_native_phases() {
    use image::error::LimitErrorKind;

    let (has_hevc, has_av1) = available_codecs();

    for (label, bytes, has_codec) in [
        ("heic", SAMPLE_HEIC, has_hevc),
        ("avif", SAMPLE_AVIF, has_av1),
    ] {
        // 1-byte cap fails before decoding.
        let mut tiny_limits = image::Limits::default();
        tiny_limits.max_alloc = Some(1);
        let err = heif::decode_into_pool_with_limits(bytes, tiny_limits)
            .expect_err("1-byte allocation cap must reject decode");
        assert_too_large_memory_limit(err, &format!("{label} 1-byte cap"));

        // 8_000 B clears open-time checks (including `SAMPLE_HEIC`'s 4_096-pixel `ispe` and all
        // container boxes) while staying below the copy-phase requirement (12_967 B HEIC /
        // 12_812 B AVIF), exercising the copy-phase preflight before libheif pixel decoding.
        let mut copy_budget_limits = image::Limits::default();
        copy_budget_limits.max_alloc = Some(8_000);
        let err = heif::decode_into_pool_with_limits(bytes, copy_budget_limits)
            .expect_err("budget below copy phase must reject decode");
        assert_too_large_memory_limit(err, &format!("{label} copy-phase budget"));

        if has_codec {
            // 13_000 B clears the copy-phase check and enters libheif, where live decoded planes
            // (12_333 B) + output RGB8 plane (12_303 B) exceed `max_total_memory`.
            let mut native_cap_limits = image::Limits::default();
            native_cap_limits.max_alloc = Some(13_000);
            let err = heif::decode_into_pool_with_limits(bytes, native_cap_limits)
                .expect_err("budget below live libheif planes must fail native max_total_memory");
            assert_limit_kind(
                &err,
                LimitErrorKind::InsufficientMemory,
                &format!("{label} native max_total_memory"),
            );

            // Passing the exact header peak estimate succeeds without double-charging output bytes.
            let info = heif::read_header_info(bytes)
                .unwrap_or_else(|e| panic!("{label} read_header_info failed: {e}"));
            let mut exact_peak_limits = image::Limits::default();
            exact_peak_limits.max_alloc = Some(info.peak_decode_bytes as u64);
            let decoded = heif::decode_into_pool_with_limits(bytes, exact_peak_limits)
                .unwrap_or_else(|e| panic!("{label} exact header peak must decode: {e}"));
            assert_eq!((decoded.width(), decoded.height()), (8, 8));
        }
    }
}

#[cfg(feature = "heif")]
#[test]
fn heif_feature_tracks_coded_item_data_extents_against_memory_limits() {
    use image::error::LimitErrorKind;

    let (_, has_av1) = available_codecs();
    let padded_avif = build_padded_avif();

    let small_info = heif::read_header_info(SAMPLE_AVIF).expect("small AVIF header");
    let padded_info = heif::read_header_info(&padded_avif).expect("padded AVIF header");
    assert_eq!(
        padded_info.peak_decode_bytes - small_info.peak_decode_bytes,
        padded_avif.len() - SAMPLE_AVIF.len(),
        "peak estimate must add coded-item byte length delta"
    );

    if has_av1 {
        let small_decoded =
            heif::decode_into_pool(SAMPLE_AVIF).expect("small-item AVIF control must decode");
        assert_eq!((small_decoded.width(), small_decoded.height()), (8, 8));

        let padded_decoded = heif::decode_into_pool(&padded_avif)
            .expect("AVIF with coded item larger than pixel-only estimate must decode");
        assert_eq!((padded_decoded.width(), padded_decoded.height()), (8, 8));

        let mut exact_padded_limits = image::Limits::default();
        exact_padded_limits.max_alloc = Some(padded_info.peak_decode_bytes as u64);
        let padded_limited = heif::decode_into_pool_with_limits(&padded_avif, exact_padded_limits)
            .expect("padded AVIF must decode under its exact header peak budget");
        assert_eq!((padded_limited.width(), padded_limited.height()), (8, 8));

        // 80_000 B clears the padded copy phase (78_352 B) but fails native `max_total_memory`
        // once the 65_568 B `iloc` extent and decoded planes (~90_204 B) are live together.
        let mut extent_cap_limits = image::Limits::default();
        extent_cap_limits.max_alloc = Some(80_000);
        let err = heif::decode_into_pool_with_limits(&padded_avif, extent_cap_limits)
            .expect_err("budget below extent + decoded planes must fail native max_total_memory");
        assert_limit_kind(
            &err,
            LimitErrorKind::InsufficientMemory,
            "padded AVIF extent cap",
        );
    }
}

#[cfg(feature = "heif")]
#[test]
fn libheif_plane_alloc_matches_padding_alignment_and_cache_set_rules() {
    // 8x8 and 17x13 RGB8 pad to 64x64 -> stride 192, alloc = 64 * 192 + 15 = 12_303.
    assert_eq!(heif::libheif_plane_alloc_bytes(8, 8, 3), 12_303);
    assert_eq!(heif::libheif_plane_alloc_bytes(17, 13, 3), 12_303);
    // 65x65 RGB8 rounds to 66x66 -> stride align16(198) = 208, alloc = 66 * 208 + 15 = 13_743.
    assert_eq!(heif::libheif_plane_alloc_bytes(65, 65, 3), 13_743);
    // 4096x4096 RGB8 has stride 12_288 (multiple of 512) -> +64 cache-set bump = 12_352.
    assert_eq!(
        heif::libheif_plane_alloc_bytes(4096, 4096, 3),
        4096 * (4096 * 3 + 64) + 15
    );
}

#[cfg(feature = "heif")]
#[test]
fn heif_peak_estimate_bounds_transforms_subsampling_and_alpha_layouts() {
    use libheif_rs::{Chroma, ColorSpace};

    let cases: &[(&str, heif::HeifPeakLayout, usize)] = &[
        (
            "10-bit 4:2:0 rotated before 64x64 clap",
            heif::HeifPeakLayout {
                primary: heif::HeifItemLayout {
                    coded_dims: (1281, 961),
                    out_dims: (64, 64),
                    color_space: ColorSpace::YCbCr(Chroma::C420),
                    luma_bpp: 2,
                    chroma_bpp: 2,
                },
                color_type: image::ColorType::Rgb8,
                has_alpha: false,
                alpha: None,
                coded_item_bytes: 0,
            },
            22_354_484,
        ),
        (
            "8-bit monochrome rotated 90 deg then cropped",
            heif::HeifPeakLayout {
                primary: heif::HeifItemLayout {
                    coded_dims: (1024, 1024),
                    out_dims: (512, 1024),
                    color_space: ColorSpace::Monochrome,
                    luma_bpp: 1,
                    chroma_bpp: 1,
                },
                color_type: image::ColorType::L8,
                has_alpha: false,
                alpha: None,
                coded_item_bytes: 0,
            },
            3_342_381,
        ),
        (
            "8-bit monochrome cropped before 90 deg rotation (+64 stride bump)",
            heif::HeifPeakLayout {
                primary: heif::HeifItemLayout {
                    coded_dims: (514, 1024),
                    out_dims: (1024, 512),
                    color_space: ColorSpace::Monochrome,
                    luma_bpp: 1,
                    chroma_bpp: 1,
                },
                color_type: image::ColorType::L8,
                has_alpha: false,
                alpha: None,
                coded_item_bytes: 0,
            },
            1_720_365,
        ),
        (
            "64x64 primary with oversized 16384x16384 monochrome alpha aux item",
            heif::HeifPeakLayout {
                primary: heif::HeifItemLayout {
                    coded_dims: (64, 64),
                    out_dims: (64, 64),
                    color_space: ColorSpace::YCbCr(Chroma::C420),
                    luma_bpp: 1,
                    chroma_bpp: 1,
                },
                color_type: image::ColorType::Rgba8,
                has_alpha: true,
                alpha: Some(heif::HeifItemLayout {
                    coded_dims: (16_384, 16_384),
                    out_dims: (16_384, 16_384),
                    color_space: ColorSpace::Monochrome,
                    luma_bpp: 1,
                    chroma_bpp: 1,
                }),
                coded_item_bytes: 0,
            },
            808_476_807,
        ),
        (
            "64x64 8-bit primary with 10-bit monochrome alpha aux item",
            heif::HeifPeakLayout {
                primary: heif::HeifItemLayout {
                    coded_dims: (64, 64),
                    out_dims: (64, 64),
                    color_space: ColorSpace::YCbCr(Chroma::C420),
                    luma_bpp: 1,
                    chroma_bpp: 1,
                },
                color_type: image::ColorType::Rgba8,
                has_alpha: true,
                alpha: Some(heif::HeifItemLayout {
                    coded_dims: (64, 64),
                    out_dims: (64, 64),
                    color_space: ColorSpace::Monochrome,
                    luma_bpp: 2,
                    chroma_bpp: 2,
                }),
                coded_item_bytes: 0,
            },
            86_196,
        ),
        (
            "8-bit 4:2:0 odd-origin clap crop upsampling to 4:4:4",
            heif::HeifPeakLayout {
                primary: heif::HeifItemLayout {
                    coded_dims: (1280, 960),
                    out_dims: (1279, 960),
                    color_space: ColorSpace::YCbCr(Chroma::C420),
                    luma_bpp: 1,
                    chroma_bpp: 1,
                },
                color_type: image::ColorType::Rgb8,
                has_alpha: false,
                alpha: None,
                coded_item_bytes: 0,
            },
            11_059_380,
        ),
        (
            "8-bit 4:2:2 rotated 90 deg before 64x64 clap",
            heif::HeifPeakLayout {
                primary: heif::HeifItemLayout {
                    coded_dims: (1280, 960),
                    out_dims: (64, 64),
                    color_space: ColorSpace::YCbCr(Chroma::C422),
                    luma_bpp: 1,
                    chroma_bpp: 1,
                },
                color_type: image::ColorType::Rgb8,
                has_alpha: false,
                alpha: None,
                coded_item_bytes: 0,
            },
            12_288_180,
        ),
    ];

    for &(label, layout, expected) in cases {
        let actual = heif::estimate_peak_decode_bytes_for_layout(layout).peak_bytes();
        assert_eq!(actual, expected, "{label}");
    }
}

#[cfg(feature = "heif")]
#[test]
fn heif_peak_estimate_bounds_pooled_destination_capacity() {
    use libheif_rs::ColorSpace;

    let layout = |out_dims: (u32, u32)| heif::HeifPeakLayout {
        primary: heif::HeifItemLayout {
            coded_dims: out_dims,
            out_dims,
            color_space: ColorSpace::Monochrome,
            luma_bpp: 1,
            chroma_bpp: 1,
        },
        color_type: image::ColorType::La8,
        has_alpha: true,
        alpha: None,
        coded_item_bytes: 0,
    };

    // 8192x4160 La8 is 65 MiB packed, so the pool hands out its 128 MiB class.
    let (w, h) = (8192u32, 4160u32);
    let plane = heif::libheif_plane_alloc_bytes(w, h, 2);
    let packed = w as usize * h as usize * 2;
    let class = buffer_pool::allocation_capacity(packed);
    assert!(class > packed);
    assert_eq!(
        heif::estimate_peak_decode_bytes_for_layout(layout((w, h))).copy_phase_bytes,
        plane + class
    );

    // Above the top class a waiting buffer of up to `BOUND` can be reused.
    let (w, h) = (8192u32, 8320u32);
    let plane = heif::libheif_plane_alloc_bytes(w, h, 2);
    let packed = w as usize * h as usize * 2;
    assert!(packed > buffer_pool::LARGEST);
    assert_eq!(
        heif::estimate_peak_decode_bytes_for_layout(layout((w, h))).copy_phase_bytes,
        plane + packed.max(buffer_pool::BOUND)
    );
}

#[cfg(feature = "heif")]
#[test]
fn heif_header_reservation_matches_live_libheif_planes_and_budget_bounds() {
    use libheif_rs::{ColorSpace, DecodingOptions, HeifContext, LibHeif, RgbChroma};

    let (has_hevc, has_av1) = available_codecs();
    let heif_lib = LibHeif::new();
    let dest_rgb_bytes = 8 * 8 * 3;
    let padded_rgb_plane_bytes = heif::libheif_plane_alloc_bytes(8, 8, 3);
    let min_copy_phase_bytes = padded_rgb_plane_bytes + dest_rgb_bytes;

    let mut eight_bit_peaks = Vec::new();
    for (label, bytes, has_codec) in [
        ("heic", SAMPLE_HEIC, has_hevc),
        ("heif", SAMPLE_HEIF, has_hevc),
        ("avif", SAMPLE_AVIF, has_av1),
    ] {
        let info = heif::read_header_info(bytes)
            .unwrap_or_else(|e| panic!("{label} read_header_info failed: {e}"));
        let expected_peak = info.peak_decode_bytes;
        assert!(
            expected_peak >= min_copy_phase_bytes,
            "{label} peak {expected_peak} must cover padded output plane ({padded_rgb_plane_bytes}) + destination ({dest_rgb_bytes})"
        );

        let charged = record_header_reservation(bytes, None, label);
        assert_eq!(
            charged, expected_peak,
            "{label} reservation must match estimated libheif peak"
        );

        // Zero budget refuses admission before `libheif` opens the container header.
        let zero_budget = |additional: usize| {
            if additional == 0 {
                Ok(())
            } else {
                Err("request budget exhausted".to_string())
            }
        };
        let zero_err = read_image_header(
            &bytes[..24],
            None,
            TransparencyPolicy::KeepAlpha,
            Some(&zero_budget),
        )
        .expect_err("zero budget must reject HEIF before header open");
        assert!(
            matches!(zero_err, MediaConnectorError::InputBudgetExhausted(_)),
            "{label} expected pre-open InputBudgetExhausted, got {zero_err:?}"
        );

        // Under-peak cumulative budget refuses admission.
        let under_used = AtomicUsize::new(0);
        let under_budget = |additional: usize| {
            let total = under_used.fetch_add(additional, Ordering::Relaxed) + additional;
            if total < expected_peak {
                Ok(())
            } else {
                Err("request budget exhausted".to_string())
            }
        };
        let err = read_image_header(
            bytes,
            None,
            TransparencyPolicy::KeepAlpha,
            Some(&under_budget),
        )
        .expect_err("under-peak budget must reject HEIF/AVIF decode");
        assert!(
            matches!(err, MediaConnectorError::InputBudgetExhausted(_)),
            "{label} expected InputBudgetExhausted, got {err:?}"
        );

        // Exact-peak cumulative budget admits the image.
        let exact_used = AtomicUsize::new(0);
        let exact_budget = |additional: usize| {
            let total = exact_used.fetch_add(additional, Ordering::Relaxed) + additional;
            if total <= expected_peak {
                Ok(())
            } else {
                Err("request budget exhausted".to_string())
            }
        };
        read_image_header(
            bytes,
            None,
            TransparencyPolicy::KeepAlpha,
            Some(&exact_budget),
        )
        .unwrap_or_else(|e| panic!("{label} exact-peak budget must succeed: {e}"));

        // When the codec is present, confirm the reservation covers the actual decoded libheif
        // plane allocation plus the destination buffer.
        if has_codec {
            let ctx = HeifContext::read_from_bytes(bytes)
                .unwrap_or_else(|e| panic!("{label} context: {e}"));
            let handle = ctx
                .primary_image_handle()
                .unwrap_or_else(|e| panic!("{label} handle: {e}"));
            let mut opts = DecodingOptions::new().expect("decoding options");
            opts.set_convert_hdr_to_8bit(true);
            opts.set_strict_decoding(true);
            let img = heif_lib
                .decode(&handle, ColorSpace::Rgb(RgbChroma::Rgb), Some(opts))
                .unwrap_or_else(|e| panic!("{label} decode: {e}"));
            let plane = img.planes().interleaved.expect("interleaved RGB plane");
            assert_eq!(
                plane.stride, 192,
                "{label} 8x8 RGB plane stride should match libheif 64-px rounded_size * 3"
            );
            assert!(
                expected_peak >= plane.data.len() + dest_rgb_bytes,
                "{label} reservation ({expected_peak}) must cover live libheif plane ({}) + destination ({dest_rgb_bytes})",
                plane.data.len()
            );
        }
        eight_bit_peaks.push(expected_peak);
    }

    // With downscaling, the decode-phase peak still dominates the smaller post-decode resize.
    let resized_charged = record_header_reservation(SAMPLE_HEIC, Some(4), "resized heic");
    assert_eq!(resized_charged, eight_bit_peaks[0]);

    // 10-bit inputs carry 2-byte source samples plus an HDR->8bit conversion intermediate, so
    // their reservation exceeds the 8-bit 8x8 RGB peak.
    for (label, bytes, baseline_peak) in [
        ("10-bit heic", SAMPLE_HEIC_10BIT, eight_bit_peaks[0]),
        ("10-bit avif", SAMPLE_AVIF_10BIT, eight_bit_peaks[2]),
    ] {
        let charged = record_header_reservation(bytes, None, label);
        assert!(
            charged > baseline_peak,
            "{label} reservation ({charged}) must exceed 8-bit peak ({baseline_peak})"
        );
    }

    // Monochrome 8x8 L8 covers padded libheif Y plane (64*64 + 15 = 4_111) + destination.
    let min_mono_bytes = heif::libheif_plane_alloc_bytes(8, 8, 1) + 8 * 8;
    for (label, bytes) in [
        ("mono avif", SAMPLE_AVIF_MONOCHROME),
        ("mono heic", SAMPLE_HEIC_MONOCHROME),
    ] {
        let charged = record_header_reservation(bytes, None, label);
        assert!(
            charged >= min_mono_bytes,
            "{label} reservation ({charged}) must cover padded libheif Y plane + destination ({min_mono_bytes})"
        );
    }
}

#[cfg(feature = "heif")]
#[test]
fn heif_plane_row_copy_handles_contiguous_and_strided_planes() {
    // Contiguous fast path (`stride == row_size`) with trailing slack bytes in `src`.
    let src_contiguous = [1u8, 2, 3, 4, 5, 6, 99, 99];
    let mut dst_contiguous = [0u8; 6];
    heif::copy_plane_rows(&src_contiguous, 3, &mut dst_contiguous, 3, 2);
    assert_eq!(dst_contiguous, [1, 2, 3, 4, 5, 6]);

    // Padded strided path (`stride > row_size`) skips per-row padding bytes.
    let src_strided = [10u8, 11, 12, 0xFF, 0xFF, 20, 21, 22, 0xEE, 0xEE, 0xDD];
    let mut dst_strided = [0u8; 6];
    heif::copy_plane_rows(&src_strided, 5, &mut dst_strided, 3, 2);
    assert_eq!(dst_strided, [10, 11, 12, 20, 21, 22]);
}

#[cfg(feature = "heif")]
#[test]
fn heif_unpremultiply_rgba8_converts_premultiplied_to_straight_alpha() {
    let mut pixels = [
        128, 128, 128, 128, // half-transparent white -> (255, 255, 255, 128)
        99, 150, 200, 0, // zero alpha -> (0, 0, 0, 0) without dividing by zero
        64, 128, 240, 255, // opaque -> unchanged
        255, 200, 100, 128, // out-of-gamut -> clamped to 255
    ];
    heif::unpremultiply_rgba8(&mut pixels);
    assert_eq!(
        pixels,
        [
            255, 255, 255, 128, //
            0, 0, 0, 0, //
            64, 128, 240, 255, //
            255, 255, 199, 128,
        ]
    );
}

#[cfg(feature = "heif")]
#[test]
fn heif_feature_recognizes_mif3_compact_and_extended_ftyp_containers() {
    let (_has_hevc, has_av1) = available_codecs();

    // Compact `mif3` (`mini` box) image with no compatible brands must be routed to `libheif`.
    assert!(heif::is_heif_container(SAMPLE_MIF3_COMPACT));
    let mif3_frame =
        decode_inline(SAMPLE_MIF3_COMPACT).expect("mif3 compact header inspection must succeed");
    assert_eq!(mif3_frame.size(), ImageSize::new(8, 8));
    if has_av1 {
        let img = mif3_frame
            .image()
            .expect("mif3 compact pixel decode must succeed with AV1 codec");
        assert_eq!((img.width(), img.height()), (8, 8));
        let [r, g, b] = img.to_rgb8().get_pixel(4, 4).0;
        assert!(
            r.abs_diff(0x20) <= 30 && g.abs_diff(0x80) <= 30 && b.abs_diff(0xe0) <= 30,
            "mif3 compact center pixel: got ({r}, {g}, {b}), expected ~(32, 128, 224)"
        );
    } else {
        let err = mif3_frame
            .image()
            .expect_err("missing AV1 codec must return an error cleanly");
        assert_client_image_error(err, "mif3 compact");
    }

    // Extended-size `ftyp` box (`size == 1` + 64-bit largesize -> major brand at offset 16).
    let mut extended_avif = Vec::with_capacity(SAMPLE_AVIF.len() + 8);
    extended_avif.extend_from_slice(&1u32.to_be_bytes());
    extended_avif.extend_from_slice(b"ftyp");
    extended_avif.extend_from_slice(&40u64.to_be_bytes());
    extended_avif.extend_from_slice(&SAMPLE_AVIF[8..]);
    // `iloc` extent_offset shifted forward by 8 bytes (from 0x121 to 0x129).
    extended_avif[135..139].copy_from_slice(&0x0000_0129u32.to_be_bytes());

    assert!(heif::is_heif_container(&extended_avif));
    assert!(
        !heif::is_heif_container(&extended_avif[..20]),
        "truncated extended-size ftyp without minor version must return false"
    );
    let ext_frame = MediaConnector::decode_image(
        Bytes::from(extended_avif),
        ImageDetail::Auto,
        None,
        TransparencyPolicy::KeepAlpha,
        ImageSource::InlineBytes,
    )
    .expect("extended-size ftyp header inspection must succeed");
    assert_eq!(ext_frame.size(), ImageSize::new(8, 8));
    if has_av1 {
        let img = ext_frame
            .image()
            .expect("extended-size ftyp AVIF must decode with AV1 codec");
        assert_eq!((img.width(), img.height()), (8, 8));
    } else {
        let err = ext_frame
            .image()
            .expect_err("missing AV1 codec must return an error cleanly");
        assert_client_image_error(err, "extended ftyp avif");
    }

    // 256-byte `ftyp` box starts with `00 00 01 00` (`ICO_SIGNATURE`), verifying that both
    // header inspection and pixel decoding route it to HEIF rather than the ICO decoder.
    let extra_brands_bytes = 256 - 32; // 224 bytes = 56 compatible brand slots
    let mut ico_prefix_avif = Vec::with_capacity(SAMPLE_AVIF.len() + extra_brands_bytes);
    ico_prefix_avif.extend_from_slice(&256u32.to_be_bytes());
    ico_prefix_avif.extend_from_slice(&SAMPLE_AVIF[4..32]);
    for _ in 0..(extra_brands_bytes / 4) {
        ico_prefix_avif.extend_from_slice(b"mif1");
    }
    ico_prefix_avif.extend_from_slice(&SAMPLE_AVIF[32..]);
    let shifted_offset = (0x0121u32 + extra_brands_bytes as u32).to_be_bytes();
    ico_prefix_avif[127 + extra_brands_bytes..131 + extra_brands_bytes]
        .copy_from_slice(&shifted_offset);
    assert!(ico_prefix_avif.starts_with(&[0x00, 0x00, 0x01, 0x00]));
    assert!(heif::is_heif_container(&ico_prefix_avif));
    let ico_prefix_frame = MediaConnector::decode_image(
        Bytes::from(ico_prefix_avif),
        ImageDetail::Auto,
        None,
        TransparencyPolicy::KeepAlpha,
        ImageSource::InlineBytes,
    )
    .expect("256-byte ftyp AVIF header must succeed");
    assert_eq!(ico_prefix_frame.size(), ImageSize::new(8, 8));
    if has_av1 {
        let img = ico_prefix_frame
            .image()
            .expect("256-byte ftyp AVIF must decode via HEIF, not ICO");
        assert_eq!((img.width(), img.height()), (8, 8));
    }

    // AVIF with `isom` as major brand and `avif` as compatible brand must route to HEIF.
    let mut isom_major_avif = SAMPLE_AVIF.to_vec();
    isom_major_avif[8..12].copy_from_slice(b"isom");
    assert!(heif::is_heif_container(&isom_major_avif));
    let isom_frame = MediaConnector::decode_image(
        Bytes::from(isom_major_avif),
        ImageDetail::Auto,
        None,
        TransparencyPolicy::KeepAlpha,
        ImageSource::InlineBytes,
    )
    .expect("isom-major AVIF with avif compatible brand header must succeed");
    assert_eq!(isom_frame.size(), ImageSize::new(8, 8));
    if has_av1 {
        let img = isom_frame
            .image()
            .expect("isom-major AVIF with avif compatible brand must decode");
        assert_eq!((img.width(), img.height()), (8, 8));
    }
}

#[cfg(feature = "heif")]
#[test]
fn heif_feature_rejects_corrupt_and_truncated_containers_without_panicking() {
    let header_cases: &[(&str, &[u8])] = &[
        ("truncated heic ftyp", &SAMPLE_HEIC[..24]),
        ("truncated heic meta", &SAMPLE_HEIC[..120]),
        ("truncated heif ftyp", &SAMPLE_HEIF[..24]),
        ("truncated heif meta", &SAMPLE_HEIF[..120]),
        ("truncated avif ftyp", &SAMPLE_AVIF[..24]),
        ("truncated avif meta", &SAMPLE_AVIF[..120]),
    ];

    for &(label, bytes) in header_cases {
        let err = decode_inline(bytes).expect_err("truncated container header must fail");
        assert_client_image_error(err, label);
    }

    // Intact `ftyp` + `meta` boxes with truncated `mdat` coded payloads: header inspection
    // succeeds (`decode_image` returns `Ok(frame)`), and pixel decoding fails cleanly.
    let payload_cases: &[(&str, &[u8])] = &[
        (
            "truncated heic payload",
            &SAMPLE_HEIC[..SAMPLE_HEIC.len() - 16],
        ),
        (
            "truncated heif payload",
            &SAMPLE_HEIF[..SAMPLE_HEIF.len() - 16],
        ),
        (
            "truncated avif payload",
            &SAMPLE_AVIF[..SAMPLE_AVIF.len() - 10],
        ),
    ];

    for &(label, bytes) in payload_cases {
        let frame = decode_inline(bytes)
            .unwrap_or_else(|e| panic!("{label}: intact metadata must pass decode_image: {e}"));
        let err = frame
            .image()
            .expect_err("truncated coded payload must fail pixel decoding");
        assert_client_image_error(err, label);
    }
}

#[cfg(not(feature = "heif"))]
#[test]
fn without_heif_feature_heic_heif_and_avif_return_client_image_error() {
    for (label, bytes) in [
        ("heic", SAMPLE_HEIC),
        ("heif", SAMPLE_HEIF),
        ("avif", SAMPLE_AVIF),
    ] {
        let err =
            decode_inline(bytes).expect_err("container must fail when heif feature is disabled");
        assert_client_image_error(err, label);
    }
}
