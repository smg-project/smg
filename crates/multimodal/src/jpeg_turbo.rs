//! Runtime (dlopen) binding to libjpeg-turbo's TurboJPEG, decoding with Pillow's defaults so pixels
//! match vLLM; without the library `decode_jpeg_rgb` returns `None` for the pure-Rust fallback.
#![allow(unsafe_code)]

use std::{
    fmt,
    hash::{BuildHasher, RandomState},
    os::raw::{c_int, c_uchar, c_ulong, c_void},
    str::FromStr,
    sync::OnceLock,
};

use image::{DynamicImage, RgbImage};
use libloading::{Library, Symbol};
use serde::{Deserialize, Serialize};

use crate::buffer_pool;

type TjHandle = *mut c_void;
const TJPF_RGB: c_int = 0;
const TJPF_GRAY: c_int = 6;
const TJPF_CMYK: c_int = 11;
const TJCS_GRAY: c_int = 2;
const TJCS_CMYK: c_int = 3;
const TJCS_YCCK: c_int = 4;
/// `TJFLAG_LIMITSCANS`: refuses a progressive JPEG of more than 500 scans (libjpeg-turbo 2.1 and
/// later; older libraries ignore the bit). The pure-Rust fallback holds its own scan bound.
const TJFLAG_LIMITSCANS: c_int = 32768;

type TjInitDecompress = unsafe extern "C" fn() -> TjHandle;
type TjDecompressHeader3 = unsafe extern "C" fn(
    TjHandle,
    *const c_uchar,
    c_ulong,
    *mut c_int,
    *mut c_int,
    *mut c_int,
    *mut c_int,
) -> c_int;
type TjDecompress2 = unsafe extern "C" fn(
    TjHandle,
    *const c_uchar,
    c_ulong,
    *mut c_uchar,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
) -> c_int;
type TjDestroy = unsafe extern "C" fn(TjHandle) -> c_int;
type TjGetErrorCode = unsafe extern "C" fn(TjHandle) -> c_int;
/// `tjGetErrorCode` after a -1 (`enum TJERR`): a warning was raised and a fatal error may still
/// have followed it (`TurboJpeg::warned`), or `TJERR_FATAL` (1), a fatal error with no warning.
const TJERR_WARNING: c_int = 0;

struct TurboJpeg {
    _lib: Library,
    init: TjInitDecompress,
    header: TjDecompressHeader3,
    decompress: TjDecompress2,
    destroy: TjDestroy,
    /// TurboJPEG 2.0 and later; with a 1.x library every non-zero return is a failure.
    error_code: Option<TjGetErrorCode>,
}

impl TurboJpeg {
    /// The warning flag is set at the call's first warning and never cleared, so a fatal error
    /// after it reads as warned too.
    ///
    /// # Safety
    ///
    /// `handle` is a live handle of this library, and the call read is the last one made on it.
    unsafe fn warned(&self, handle: TjHandle) -> bool {
        self.error_code
            .is_some_and(|code| unsafe { code(handle) } == TJERR_WARNING)
    }
}

// The function pointers are plain C entry points with no shared mutable state;
// the library handle is kept alive for the process and never mutated.
unsafe impl Send for TurboJpeg {}
unsafe impl Sync for TurboJpeg {}

const CANDIDATES: &[&str] = &[
    "libturbojpeg.so.0",
    "libturbojpeg.so",
    "libturbojpeg.0.dylib",
    "libturbojpeg.dylib",
];

fn load_turbojpeg() -> Option<TurboJpeg> {
    load_turbojpeg_from(CANDIDATES)
}

fn load_turbojpeg_from(candidates: &[&str]) -> Option<TurboJpeg> {
    // SAFETY: loading a system shared library by name; we only resolve the five
    // documented TurboJPEG symbols below and keep the handle for their lifetime.
    let lib = candidates
        .iter()
        .find_map(|name| unsafe { Library::new(name) }.ok())?;
    // SAFETY: each symbol has its documented TurboJPEG signature; the bare pointers are copied out
    // and `lib` stays alive in the returned struct, so they remain valid.
    let (init, header, decompress, destroy, error_code) = unsafe {
        let init: Symbol<TjInitDecompress> = lib.get(b"tjInitDecompress\0").ok()?;
        let header: Symbol<TjDecompressHeader3> = lib.get(b"tjDecompressHeader3\0").ok()?;
        let decompress: Symbol<TjDecompress2> = lib.get(b"tjDecompress2\0").ok()?;
        let destroy: Symbol<TjDestroy> = lib.get(b"tjDestroy\0").ok()?;
        let error_code: Option<Symbol<TjGetErrorCode>> = lib.get(b"tjGetErrorCode\0").ok();
        (
            *init,
            *header,
            *decompress,
            *destroy,
            error_code.map(|symbol| *symbol),
        )
    };
    Some(TurboJpeg {
        _lib: lib,
        init,
        header,
        decompress,
        destroy,
        error_code,
    })
}

fn turbojpeg() -> Option<&'static TurboJpeg> {
    static TJ: OnceLock<Option<TurboJpeg>> = OnceLock::new();
    TJ.get_or_init(load_turbojpeg).as_ref()
}

/// Cap on the decoded buffer (RGB, or CMYK for four components): the `image` crate's 512 MiB.
/// `decode_image_bytes` reserves it on the RGB size, so a CMYK JPEG refused here may decode there.
const MAX_DECODED_BYTES: usize = 512 * 1024 * 1024;

fn decoded_buffer_len(w: usize, h: usize, channels: usize) -> Option<usize> {
    w.checked_mul(h)?
        .checked_mul(channels)
        .filter(|&n| n <= MAX_DECODED_BYTES)
}

/// PIL reads every four-component JPEG as inverted `CMYK;I` and applies `cmyk2rgb`; on libjpeg's
/// bytes that equals `R = MULDIV255(C, K)` for every byte pair, so the clip never engages.
#[inline]
pub fn pil_cmyk_to_rgb(c: u8, m: u8, y: u8, k: u8) -> [u8; 3] {
    let k = u32::from(k);
    let channel = |ink: u8| {
        let t = u32::from(ink) * k + 128;
        ((t + (t >> 8)) >> 8) as u8
    };
    [channel(c), channel(m), channel(y)]
}

/// Pixel `i` is read from `4i..4i+4` before `3i..3i+3` is written, so no unread byte is
/// overwritten.
fn cmyk_to_rgb_like_pil(mut buf: Vec<u8>) -> Vec<u8> {
    let pixels = buf.len() / 4;
    #[cfg(target_arch = "aarch64")]
    let start = neon::convert_in_place(&mut buf[..4 * pixels]);
    #[cfg(target_arch = "x86_64")]
    let start = avx2::convert_in_place(&mut buf[..4 * pixels]);
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let start = 0;
    convert_pixels(&mut buf[..4 * pixels], start);
    buf.truncate(pixels * 3);
    buf
}

fn convert_pixels(buf: &mut [u8], from: usize) -> usize {
    let pixels = buf.len() / 4;
    for i in from..pixels {
        let [c, m, y, k] = [buf[4 * i], buf[4 * i + 1], buf[4 * i + 2], buf[4 * i + 3]];
        buf[3 * i..3 * i + 3].copy_from_slice(&pil_cmyk_to_rgb(c, m, y, k));
    }
    pixels
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::{
        uint16x8_t, uint8x16_t, uint8x16x3_t, vaddq_u16, vcombine_u8, vdupq_n_u16, vget_low_u8,
        vld4q_u8, vmlal_high_u8, vmlal_u8, vshrn_n_u16, vshrq_n_u16, vst3q_u8,
    };

    pub(super) fn convert_in_place(buf: &mut [u8]) -> usize {
        if !std::arch::is_aarch64_feature_detected!("neon") {
            return 0;
        }
        // SAFETY: the vector unit was detected just above.
        unsafe { convert_blocks(buf) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn muldiv255(ink: uint8x16_t, k: uint8x16_t) -> uint8x16_t {
        let bias: uint16x8_t = vdupq_n_u16(128);
        let low = vmlal_u8(bias, vget_low_u8(ink), vget_low_u8(k));
        let high = vmlal_high_u8(bias, ink, k);
        let low = vaddq_u16(low, vshrq_n_u16::<8>(low));
        let high = vaddq_u16(high, vshrq_n_u16::<8>(high));
        vcombine_u8(vshrn_n_u16::<8>(low), vshrn_n_u16::<8>(high))
    }

    #[target_feature(enable = "neon")]
    fn convert_blocks(buf: &mut [u8]) -> usize {
        let pixels = buf.len() / 4;
        let full = pixels - pixels % 16;
        let base = buf.as_mut_ptr();
        let mut i = 0;
        while i < full {
            // SAFETY: `i + 16 <= full <= pixels`, so the 64 bytes read at `4 * i` and the 48
            // written at `3 * i` lie within `buf`; the read completes before the write, so no
            // unread pixel is overwritten.
            unsafe {
                let pixel = vld4q_u8(base.add(4 * i).cast_const());
                let rgb = uint8x16x3_t(
                    muldiv255(pixel.0, pixel.3),
                    muldiv255(pixel.1, pixel.3),
                    muldiv255(pixel.2, pixel.3),
                );
                vst3q_u8(base.add(3 * i), rgb);
            }
            i += 16;
        }
        full
    }
}

#[cfg(target_arch = "x86_64")]
#[cfg_attr(
    target_feature = "avx2",
    expect(
        dead_code,
        reason = "a build with AVX2 on for all of its code calls no kernel"
    )
)]
mod avx2 {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi16, _mm_mullo_epi16, _mm_or_si128, _mm_packus_epi16, _mm_set1_epi16,
        _mm_setzero_si128, _mm_shuffle_epi8, _mm_srli_epi16, _mm_unpackhi_epi8, _mm_unpacklo_epi8,
    };

    use multiversion::multiversion;

    use crate::vision::rgb_runs::avx2::{interleave16, kernel_or_plain, place};

    pub(super) fn convert_in_place(buf: &mut [u8]) -> usize {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return 0;
        }
        convert_blocks(buf)
    }

    #[multiversion(targets("x86_64+avx2"))]
    fn convert_blocks(buf: &mut [u8]) -> usize {
        kernel_or_plain!(convert_blocks_avx2(buf), super::convert_pixels(buf, 0))
    }

    const fn plane_masks(p: usize) -> [[u8; 16]; 4] {
        let mut masks = [[0x80; 16]; 4];
        let mut word = 0;
        while word < 4 {
            let mut i = 0;
            while i < 16 {
                masks[word][i] = place(4 * i + p, word);
                i += 1;
            }
            word += 1;
        }
        masks
    }
    const PLANE_C: [[u8; 16]; 4] = plane_masks(0);
    const PLANE_M: [[u8; 16]; 4] = plane_masks(1);
    const PLANE_Y: [[u8; 16]; 4] = plane_masks(2);
    const PLANE_K: [[u8; 16]; 4] = plane_masks(3);

    #[inline]
    #[target_feature(enable = "avx2")]
    fn plane(words: [__m128i; 4], masks: &[[u8; 16]; 4]) -> __m128i {
        _mm_or_si128(
            _mm_or_si128(
                _mm_shuffle_epi8(words[0], bytemuck::must_cast(masks[0])),
                _mm_shuffle_epi8(words[1], bytemuck::must_cast(masks[1])),
            ),
            _mm_or_si128(
                _mm_shuffle_epi8(words[2], bytemuck::must_cast(masks[2])),
                _mm_shuffle_epi8(words[3], bytemuck::must_cast(masks[3])),
            ),
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn muldiv255(ink: __m128i, k: __m128i) -> __m128i {
        let zero = _mm_setzero_si128();
        let bias = _mm_set1_epi16(128);
        let low = _mm_add_epi16(
            _mm_mullo_epi16(_mm_unpacklo_epi8(ink, zero), _mm_unpacklo_epi8(k, zero)),
            bias,
        );
        let high = _mm_add_epi16(
            _mm_mullo_epi16(_mm_unpackhi_epi8(ink, zero), _mm_unpackhi_epi8(k, zero)),
            bias,
        );
        let low = _mm_add_epi16(low, _mm_srli_epi16::<8>(low));
        let high = _mm_add_epi16(high, _mm_srli_epi16::<8>(high));
        _mm_packus_epi16(_mm_srli_epi16::<8>(low), _mm_srli_epi16::<8>(high))
    }

    #[target_feature(enable = "avx2")]
    fn convert_blocks_avx2(buf: &mut [u8]) -> usize {
        let pixels = buf.len() / 4;
        let full = pixels - pixels % 16;
        let mut i = 0;
        while i < full {
            let block: [u8; 64] = bytemuck::pod_read_unaligned(&buf[4 * i..4 * i + 64]);
            let words: [__m128i; 4] = bytemuck::must_cast(block);
            let k = plane(words, &PLANE_K);
            let rgb = interleave16([
                bytemuck::must_cast(muldiv255(plane(words, &PLANE_C), k)),
                bytemuck::must_cast(muldiv255(plane(words, &PLANE_M), k)),
                bytemuck::must_cast(muldiv255(plane(words, &PLANE_Y), k)),
            ]);
            buf[3 * i..3 * i + 48].copy_from_slice(&rgb);
            i += 16;
        }
        full
    }

    pub(super) fn spread_in_place(buf: &mut [u8]) -> usize {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return 0;
        }
        spread_blocks(buf)
    }

    #[multiversion(targets("x86_64+avx2"))]
    fn spread_blocks(buf: &mut [u8]) -> usize {
        kernel_or_plain!(spread_blocks_avx2(buf), {
            super::spread_pixels(buf, 0);
            buf.len() / 3
        })
    }

    const fn spread_masks() -> [[u8; 16]; 3] {
        let mut masks = [[0; 16]; 3];
        let mut word = 0;
        while word < 3 {
            let mut i = 0;
            while i < 16 {
                masks[word][i] = ((16 * word + i) / 3) as u8;
                i += 1;
            }
            word += 1;
        }
        masks
    }
    const SPREAD: [[u8; 16]; 3] = spread_masks();

    #[target_feature(enable = "avx2")]
    fn spread_blocks_avx2(buf: &mut [u8]) -> usize {
        let pixels = buf.len() / 3;
        let full = pixels - pixels % 16;
        let mut i = 0;
        while i < full {
            let mut levels = [0_u8; 16];
            levels.copy_from_slice(&buf[2 * pixels + i..2 * pixels + i + 16]);
            let levels: __m128i = bytemuck::must_cast(levels);
            let words: [[u8; 16]; 3] = SPREAD.map(|mask| {
                bytemuck::must_cast(_mm_shuffle_epi8(levels, bytemuck::must_cast(mask)))
            });
            let rgb: [u8; 48] = bytemuck::must_cast(words);
            buf[3 * i..3 * i + 48].copy_from_slice(&rgb);
            i += 16;
        }
        full
    }
}

/// Level `p` of the `n` levels in the last third of `buf` sits at `2 n + p` and is read before
/// pixel `p` is written to `3 p..3 p + 3`, so no level still to be read is overwritten.
fn spread_levels(buf: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    let start = avx2::spread_in_place(buf);
    #[cfg(not(target_arch = "x86_64"))]
    let start = 0;
    spread_pixels(buf, start);
}

/// A block of 64 pixels from `p` writes `3 p..3 p + 192`, which ends at or before the first level
/// after the block, `2 n + p + 64`.
fn spread_pixels(buf: &mut [u8], from: usize) {
    const BLOCK: usize = 64;
    let n = buf.len() / 3;
    let mut p = from;
    while p + BLOCK <= n {
        let mut levels = [0_u8; BLOCK];
        levels.copy_from_slice(&buf[2 * n + p..2 * n + p + BLOCK]);
        // One byte more than the block's pixels: the last word spills it.
        let mut row = [0_u8; 3 * BLOCK + 1];
        for (i, level) in levels.into_iter().enumerate() {
            row[3 * i..3 * i + 4].copy_from_slice(&(u32::from(level) * 0x0001_0101).to_le_bytes());
        }
        buf[3 * p..3 * p + 3 * BLOCK].copy_from_slice(&row[..3 * BLOCK]);
        p += BLOCK;
    }
    for p in p..n {
        let level = buf[2 * n + p];
        buf[3 * p..3 * p + 3].copy_from_slice(&[level; 3]);
    }
}

/// Whether libjpeg-turbo was found, so JPEGs decode to PIL's pixels.
pub fn turbojpeg_available() -> bool {
    turbojpeg().is_some()
}

/// What the process does when libjpeg-turbo cannot be loaded: decode with pure Rust, or fail
/// [`enforce_policy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TurboJpegPolicy {
    #[default]
    Prefer,
    Require,
}

impl TurboJpegPolicy {
    /// Parse from a case-insensitive string (`prefer` | `require`).
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "prefer" => Some(Self::Prefer),
            "require" => Some(Self::Require),
            _ => None,
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Prefer => "prefer",
            Self::Require => "require",
        }
    }
}

impl fmt::Display for TurboJpegPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TurboJpegPolicy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
            .ok_or_else(|| format!("invalid TurboJPEG policy '{s}'; expected prefer|require"))
    }
}

/// libjpeg-turbo could not be loaded and the policy is [`TurboJpegPolicy::Require`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error(
    "libturbojpeg.so.0 (libjpeg-turbo's TurboJPEG library) could not be loaded and the TurboJPEG \
     policy is `require`: without it JPEGs decode with the pure-Rust decoder, whose pixels differ \
     from the reference decoder's by a few levels; install the libjpeg-turbo runtime package where \
     this process runs, or set the policy to `prefer` to serve with the fallback decoder"
)]
pub struct TurboJpegUnavailable;

/// Apply `policy` to this process: `Ok` unless the policy requires libjpeg-turbo and the loader
/// did not find it.
pub fn enforce_policy(policy: TurboJpegPolicy) -> Result<(), TurboJpegUnavailable> {
    enforce(policy, turbojpeg_available())
}

fn enforce(policy: TurboJpegPolicy, available: bool) -> Result<(), TurboJpegUnavailable> {
    match policy {
        TurboJpegPolicy::Require if !available => Err(TurboJpegUnavailable),
        TurboJpegPolicy::Prefer | TurboJpegPolicy::Require => Ok(()),
    }
}

/// True if `bytes` start with the JPEG SOI marker.
pub fn is_jpeg(bytes: &[u8]) -> bool {
    bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FrameHeader {
    pub(crate) width: i32,
    pub(crate) height: i32,
    pub(crate) components: u8,
}

fn segment(bytes: &[u8], wanted: impl Fn(u8) -> bool) -> Option<(u8, &[u8], usize)> {
    if !is_jpeg(bytes) {
        return None;
    }
    let mut at = 2;
    loop {
        at += bytes.get(at..)?.iter().position(|&byte| byte == 0xFF)?;
        let marker = *bytes.get(at + 1)?;
        match marker {
            0xFF => at += 1,
            // A stuffed zero is no marker: libjpeg discards the pair and scans on, so a marker
            // inside what a length behind the pair would span is read; the walk does the same.
            0x00 => at += 2,
            0xD0..=0xD8 | 0x01 => at += 2,
            0xD9 => return None,
            _ => {
                let length = usize::from(u16::from_be_bytes([
                    *bytes.get(at + 2)?,
                    *bytes.get(at + 3)?,
                ]));
                // The length counts its own two bytes.
                let end = at + 2 + length;
                let payload = bytes.get(at + 4..end)?;
                if wanted(marker) {
                    return Some((marker, payload, end));
                }
                if marker == 0xDA {
                    return None;
                }
                at = end;
            }
        }
    }
}

pub(crate) fn header_part(bytes: &[u8]) -> Option<&[u8]> {
    let (_, _, end) = segment(bytes, |marker| marker == 0xDA)?;
    bytes.get(..end)
}

fn is_frame_header(marker: u8) -> bool {
    matches!(marker, 0xC0..=0xCF) && !matches!(marker, 0xC4 | 0xC8 | 0xCC)
}

/// libjpeg-turbo 2.x's header call refuses a frame whose components are sampled unlike each other,
/// though its decoder takes it; this reader then supplies the component count.
pub(crate) fn frame_header(bytes: &[u8]) -> Option<FrameHeader> {
    frame_header_end(bytes).map(|(frame, _)| frame)
}

pub(crate) fn frame_header_end(bytes: &[u8]) -> Option<(FrameHeader, usize)> {
    let (_, payload, end) = segment(bytes, is_frame_header)?;
    let (&[_precision, h0, h1, w0, w1, components], _) = payload.split_first_chunk::<6>()?;
    let (height, width) = (u16::from_be_bytes([h0, h1]), u16::from_be_bytes([w0, w1]));
    (width > 0 && height > 0).then(|| {
        let frame = FrameHeader {
            width: i32::from(width),
            height: i32::from(height),
            components,
        };
        (frame, end)
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum End {
    Marker,
    Segment,
    Data,
    Refused,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ScanEnd {
    end: End,
    scan_header: bool,
    table: bool,
}

fn scan_end(bytes: &[u8]) -> ScanEnd {
    let mut tail = ScanEnd {
        end: End::Refused,
        scan_header: false,
        table: false,
    };
    let Some((_, _, mut at)) = segment(bytes, |marker| marker == 0xDA) else {
        return tail;
    };
    tail.end = End::Data;
    loop {
        let Some(next) = bytes
            .get(at..)
            .and_then(|rest| rest.iter().position(|&byte| byte == 0xFF))
        else {
            return tail;
        };
        at += next;
        let Some(&marker) = bytes.get(at + 1) else {
            return tail;
        };
        match marker {
            0xFF => at += 1,
            0x00 | 0x01 | 0xD0..=0xD7 => at += 2,
            0xD9 => {
                tail.end = End::Marker;
                return tail;
            }
            0xC4 | 0xCC | 0xDA..=0xDD | 0xE0..=0xEF | 0xFE => {
                tail.end = End::Segment;
                let (Some(&high), Some(&low)) = (bytes.get(at + 2), bytes.get(at + 3)) else {
                    return tail;
                };
                let length = usize::from(u16::from_be_bytes([high, low]));
                match marker {
                    0xDA => {
                        if length < 2 {
                            tail.end = End::Refused;
                            return tail;
                        }
                        tail.scan_header = true;
                    }
                    0xC4 | 0xCC | 0xDB | 0xDD => {
                        if length < 2 || (marker == 0xDD && length != 4) {
                            tail.end = End::Refused;
                            return tail;
                        }
                        tail.table = true;
                    }
                    _ => {}
                }
                at += 2 + length.max(2);
            }
            _ => {
                tail.end = End::Refused;
                return tail;
            }
        }
    }
}

fn single_scan(bytes: &[u8]) -> bool {
    let Some((marker, frame, _)) = segment(bytes, is_frame_header) else {
        return false;
    };
    if matches!(marker, 0xC2 | 0xC6 | 0xCA | 0xCE) {
        return false;
    }
    let Some((_, scan, _)) = segment(bytes, |marker| marker == 0xDA) else {
        return false;
    };
    frame
        .get(5)
        .is_some_and(|count| scan.first() == Some(count))
}

pub(crate) fn end_is_served(bytes: &[u8]) -> bool {
    let tail = scan_end(bytes);
    match tail.end {
        End::Marker => !((tail.scan_header || tail.table) && single_scan(bytes)),
        End::Segment => !tail.scan_header && !tail.table && single_scan(bytes),
        End::Data | End::Refused => false,
    }
}

/// A warned decode whose real last row matches the sentinel falls back to pure Rust.
const SENTINEL_ROW: [u8; 2] = [0x5A, 0xA5];

fn write_sentinel(row: &mut [u8]) {
    for (byte, pattern) in row.iter_mut().zip(SENTINEL_ROW.iter().cycle()) {
        *byte = *pattern;
    }
}

fn holds_sentinel(row: &[u8]) -> bool {
    row.iter()
        .zip(SENTINEL_ROW.iter().cycle())
        .all(|(byte, pattern)| byte == pattern)
}

/// The marker reader's frame must have the library's dimensions, else the buffer could be sized for
/// a frame the library never writes.
fn fallback_frame(w: c_int, h: c_int, frame: Option<FrameHeader>) -> Option<(c_int, c_int, bool)> {
    let frame = frame?;
    (matches!(frame.components, 3 | 4) && (frame.width, frame.height) == (w, h)).then_some((
        w,
        h,
        frame.components == 4,
    ))
}

/// Decode a JPEG to an RGB8 `DynamicImage` via libjpeg-turbo, matching PIL's pixels; `None` when
/// the bytes are not a JPEG, the library is absent, or the decode fails.
pub fn decode_jpeg_rgb(bytes: &[u8]) -> Option<DynamicImage> {
    decode_jpeg_rgb_beside(bytes, 0)
}

pub(crate) fn decode_jpeg_rgb_beside(bytes: &[u8], held: usize) -> Option<DynamicImage> {
    if !is_jpeg(bytes) {
        return None;
    }
    decode_with(turbojpeg()?, bytes, held)
}

fn decode_with(tj: &TurboJpeg, bytes: &[u8], held: usize) -> Option<DynamicImage> {
    // SAFETY: the handle is null-checked and destroyed once on every path; `bytes` is only read;
    // `buf` is exactly `w*h*channels` (checked) and the decoder writes at most that (pitch 0), or
    // `w*h` levels at `2*w*h` (pitch `w`); pixels are read only once the write is known complete:
    // `rc == 0`, or a warning with the last row's sentinel overwritten.
    unsafe {
        let handle = (tj.init)();
        if handle.is_null() {
            return None;
        }
        let (mut w, mut h, mut subsamp, mut colorspace) = (0_i32, 0_i32, 0_i32, 0_i32);
        let hdr = (tj.header)(
            handle,
            bytes.as_ptr(),
            bytes.len() as c_ulong,
            &mut w,
            &mut h,
            &mut subsamp,
            &mut colorspace,
        );
        // Read before any other call on the handle; a header refused after a warning also reads as
        // warned, and the unclassified sampling tells them apart.
        let warned_header = hdr != 0 && subsamp >= 0 && tj.warned(handle);
        // A header the library could not read leaves the dimensions at zero (3.x reports -1).
        if w <= 0 || h <= 0 {
            (tj.destroy)(handle);
            return None;
        }
        // libjpeg-turbo 2.x writes its sampling refusal into `subsamp` before it throws; only three
        // and four components take the fallback.
        let (w, h, cmyk) = if hdr == 0 || warned_header {
            (w, h, colorspace == TJCS_CMYK || colorspace == TJCS_YCCK)
        } else if subsamp < 0 {
            match fallback_frame(w, h, frame_header(bytes)) {
                Some(frame) => frame,
                None => {
                    (tj.destroy)(handle);
                    return None;
                }
            }
        } else {
            (tj.destroy)(handle);
            return None;
        };
        let (wu, hu) = (w as usize, h as usize);
        let gray = hdr == 0 && colorspace == TJCS_GRAY;
        let (pixel_format, channels) = if cmyk { (TJPF_CMYK, 4) } else { (TJPF_RGB, 3) };
        let nbytes = match decoded_buffer_len(wu, hu, channels)
            .filter(|&n| n.saturating_add(held) <= MAX_DECODED_BYTES)
        {
            Some(n) => n,
            None => {
                (tj.destroy)(handle);
                return None;
            }
        };
        // A frame under the pool's floor is kept between requests too (`take_kept`): the library
        // writes every byte of it, so nothing in it has to be zero.
        let mut buf = buffer_pool::take_kept(nbytes);
        if gray && levels_pay(w, h) {
            let last_levels = nbytes - wu;
            write_levels_sentinel(&mut buf[last_levels..]);
            let rc = (tj.decompress)(
                handle,
                bytes.as_ptr(),
                bytes.len() as c_ulong,
                buf.as_mut_ptr().add(nbytes - wu * hu),
                w,
                w,
                h,
                TJPF_GRAY,
                TJFLAG_LIMITSCANS,
            );
            let warned = rc != 0 && tj.warned(handle);
            let served = warned && end_is_served(bytes);
            let holds = served && holds_levels_sentinel(&buf[last_levels..]);
            match after_levels(rc, warned, served, holds) {
                AfterLevels::Keep => {
                    (tj.destroy)(handle);
                    return levels_to_rgb(w, h, buf);
                }
                AfterLevels::Refuse => {
                    (tj.destroy)(handle);
                    buffer_pool::recycle(buf);
                    return None;
                }
                // The second call decides a failed decode whose last row still reads as the
                // sentinel, which the levels cannot tell from real levels equal to the sentinel.
                AfterLevels::DecodeRgb => {}
            }
        }
        // The frame's last row carries a sentinel into the call: the library writes the frame top
        // to bottom, so the row is overwritten only when the write reached the end (`kept`).
        let last_row = nbytes - wu * channels;
        write_sentinel(&mut buf[last_row..]);
        let rc = (tj.decompress)(
            handle,
            bytes.as_ptr(),
            bytes.len() as c_ulong,
            buf.as_mut_ptr(),
            w,
            0, // pitch = 0 -> width * pixelsize
            h,
            pixel_format,
            TJFLAG_LIMITSCANS,
        );
        // A fatal error after a warning still reads as a warning, so the sentinel left in the last
        // row is what refuses it.
        let kept = rc == 0
            || (tj.warned(handle) && end_is_served(bytes) && !holds_sentinel(&buf[last_row..]));
        (tj.destroy)(handle);
        if !kept {
            buffer_pool::recycle(buf);
            return None;
        }
        let rgb = if cmyk { cmyk_to_rgb_like_pil(buf) } else { buf };
        RgbImage::from_raw(w as u32, h as u32, rgb).map(DynamicImage::ImageRgb8)
    }
}

fn levels_pay(w: c_int, h: c_int) -> bool {
    w >= 14 || (w >= 4 && i64::from(w) * i64::from(h) >= 96)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AfterLevels {
    Keep,
    DecodeRgb,
    Refuse,
}

/// A fact the answer does not need may be passed as false.
fn after_levels(rc: c_int, warned: bool, end_served: bool, holds_sentinel: bool) -> AfterLevels {
    if rc == 0 {
        AfterLevels::Keep
    } else if !(warned && end_served) {
        AfterLevels::Refuse
    } else if holds_sentinel {
        AfterLevels::DecodeRgb
    } else {
        AfterLevels::Keep
    }
}

/// The seed of the levels' sentinel: a value from the standard library's randomly keyed hasher,
/// drawn once a process, so no file can be made to hold the sentinel in its last row on purpose.
fn levels_sentinel_seed() -> u64 {
    static SEED: OnceLock<u64> = OnceLock::new();
    *SEED.get_or_init(|| RandomState::new().hash_one(0x6772_6179_u64))
}

fn levels_sentinel(row_len: usize, mut each: impl FnMut(usize, [u8; 8]) -> bool) -> bool {
    let mut state = levels_sentinel_seed();
    for chunk in 0..row_len.div_ceil(8) {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        if !each(chunk * 8, (z ^ (z >> 31)).to_le_bytes()) {
            return false;
        }
    }
    true
}

fn write_levels_sentinel(row: &mut [u8]) {
    let len = row.len();
    levels_sentinel(len, |at, word| {
        let end = (at + 8).min(len);
        row[at..end].copy_from_slice(&word[..end - at]);
        true
    });
}

fn holds_levels_sentinel(row: &[u8]) -> bool {
    levels_sentinel(row.len(), |at, word| {
        let end = (at + 8).min(row.len());
        row[at..end] == word[..end - at]
    })
}

#[inline(never)]
fn levels_to_rgb(w: c_int, h: c_int, mut buf: Vec<u8>) -> Option<DynamicImage> {
    spread_levels(&mut buf);
    RgbImage::from_raw(w as u32, h as u32, buf).map(DynamicImage::ImageRgb8)
}

#[cfg(test)]
pub(crate) fn turbojpeg_reads_warnings() -> bool {
    turbojpeg().is_some_and(|tj| tj.error_code.is_some())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{turbojpeg_or_skip, warned_decode_or_skip};

    #[test]
    fn decoded_buffer_len_caps_decoded_size() {
        assert_eq!(decoded_buffer_len(1024, 768, 3), Some(1024 * 768 * 3));
        assert_eq!(decoded_buffer_len(1024, 768, 4), Some(1024 * 768 * 4));
        // 65500 x 65500 is the largest size libjpeg-turbo accepts: ~12 GiB of RGB.
        assert_eq!(decoded_buffer_len(65500, 65500, 3), None);
        assert_eq!(decoded_buffer_len(usize::MAX, 2, 3), None);
    }

    #[test]
    fn the_bytes_beside_the_buffer_are_held_with_it() {
        if !turbojpeg_or_skip("the held bytes test") {
            return;
        }
        let bytes = progressive_jpeg(3);
        assert!(decode_jpeg_rgb_beside(&bytes, 0).is_some());
        assert!(decode_jpeg_rgb_beside(&bytes, MAX_DECODED_BYTES - 8 * 8 * 3 + 1).is_none());
    }

    fn progressive_jpeg(scans: usize) -> Vec<u8> {
        let mut jpeg = vec![0xFF, 0xD8];
        jpeg.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
        jpeg.extend_from_slice(&[1; 64]);
        jpeg.extend_from_slice(&[
            0xFF, 0xC2, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00, 0x08, 0x01, 0x01, 0x11, 0x00,
        ]);
        for class_and_id in [0x00, 0x10] {
            jpeg.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, class_and_id, 1]);
            jpeg.extend_from_slice(&[0; 15]);
            jpeg.push(0x00);
        }
        for scan in 0..scans {
            let (start, end) = if scan == 0 { (0, 0) } else { (1, 63) };
            jpeg.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, start, end, 0x00]);
            jpeg.push(0x7F);
        }
        jpeg.extend_from_slice(&[0xFF, 0xD9]);
        jpeg
    }

    #[test]
    fn a_progressive_jpeg_above_the_scan_bound_is_refused() {
        let fallback = |scans| {
            image::load_from_memory_with_format(&progressive_jpeg(scans), image::ImageFormat::Jpeg)
        };
        let few = fallback(3).expect("three scans decode");
        assert_eq!((few.width(), few.height()), (8, 8));
        assert!(fallback(600).is_err());
        if !turbojpeg_or_skip("the progressive scan bound test") {
            return;
        }
        let few = decode_jpeg_rgb(&progressive_jpeg(3)).expect("three scans decode");
        assert_eq!((few.width(), few.height()), (8, 8));
        assert!(decode_jpeg_rgb(&progressive_jpeg(600)).is_none());
    }

    #[test]
    fn pil_cmyk_to_rgb_matches_pils_arithmetic() {
        assert_eq!(pil_cmyk_to_rgb(0, 0, 0, 0), [0, 0, 0]);
        assert_eq!(pil_cmyk_to_rgb(255, 255, 255, 255), [255, 255, 255]);
        assert_eq!(pil_cmyk_to_rgb(255, 0, 0, 255), [255, 0, 0]);
        assert_eq!(pil_cmyk_to_rgb(245, 243, 18, 0), [0, 0, 0]);
        assert_eq!(pil_cmyk_to_rgb(29, 200, 60, 180), [20, 141, 42]);
        assert_eq!(pil_cmyk_to_rgb(21, 40, 230, 96), [8, 15, 87]);
        assert_eq!(pil_cmyk_to_rgb(200, 100, 50, 180), [141, 71, 35]);
    }

    #[test]
    fn cmyk_to_rgb_like_pil_converts_every_pixel_whatever_the_count() {
        for pixels in (0..=300).chain([511, 512, 513, 1000, 4096 + 7]) {
            let cmyk: Vec<u8> = (0..pixels * 4)
                .map(|j| ((j * 97 + 13) ^ (j >> 3)) as u8)
                .collect();
            let expected: Vec<u8> = cmyk
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|p| pil_cmyk_to_rgb(p[0], p[1], p[2], p[3]))
                .collect();
            assert_eq!(cmyk_to_rgb_like_pil(cmyk), expected, "{pixels} pixels");
        }
    }

    #[test]
    fn cmyk_to_rgb_like_pil_agrees_with_the_formula_on_every_ink_and_k() {
        let cmyk: Vec<u8> = (0..=255u8)
            .flat_map(|k| {
                (0..=255u8)
                    .flat_map(move |ink| [ink, ink.wrapping_add(85), ink.wrapping_add(170), k])
            })
            .collect();
        let expected: Vec<u8> = cmyk
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| pil_cmyk_to_rgb(p[0], p[1], p[2], p[3]))
            .collect();
        assert_eq!(cmyk_to_rgb_like_pil(cmyk), expected);
    }

    #[test]
    fn pil_cmyk_to_rgb_equals_pils_literal_formula_on_every_byte_pair() {
        fn muldiv255(a: i32, b: i32) -> i32 {
            let t = a * b + 128;
            (t + (t >> 8)) >> 8
        }
        for k in 0..=255_u8 {
            for ink in 0..=255_u8 {
                let (ink_inverted, k_inverted) = (255 - i32::from(ink), 255 - i32::from(k));
                let nk = 255 - k_inverted;
                let literal = (nk - muldiv255(ink_inverted, nk)).clamp(0, 255);
                assert_eq!(
                    i32::from(pil_cmyk_to_rgb(ink, ink, ink, k)[0]),
                    literal,
                    "ink {ink} k {k}"
                );
            }
        }
    }

    fn fixture(name: &str) -> Vec<u8> {
        std::fs::read(format!(
            "{}/tests/fixtures/images/{name}",
            env!("CARGO_MANIFEST_DIR")
        ))
        .expect("fixture")
    }

    pub(super) fn fnv1a(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf29ce484222325_u64, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
        })
    }

    #[test]
    fn cmyk_and_ycck_jpegs_decode_to_pils_pixels() {
        if !turbojpeg_or_skip("the CMYK parity test") {
            return;
        }
        type Pixel = (u32, u32, [u8; 3]);
        let cases: [(&str, u64, &[Pixel]); 3] = [
            (
                "cmyk_adobe_16x16.jpg",
                0x3aa9704dfb819025,
                &[
                    (0, 0, [220, 30, 40]),
                    (8, 0, [30, 200, 60]),
                    (0, 8, [20, 40, 230]),
                    (15, 15, [250, 240, 20]),
                ],
            ),
            (
                "ycck_adobe_16x16.jpg",
                0x0653033499c13ae5,
                &[
                    (0, 0, [220, 30, 40]),
                    (8, 0, [20, 141, 42]),
                    (0, 8, [8, 15, 87]),
                    (15, 15, [0, 0, 0]),
                ],
            ),
            (
                "ycck_adobe_16x16_420.jpg",
                0xea4a51922fe8487c,
                &[
                    (0, 0, [216, 32, 42]),
                    (7, 7, [138, 66, 67]),
                    (8, 0, [62, 119, 47]),
                    (0, 8, [23, 11, 66]),
                    (8, 7, [73, 115, 40]),
                    (15, 15, [0, 0, 0]),
                ],
            ),
        ];
        for (name, hash, pixels) in cases {
            let image = decode_jpeg_rgb(&fixture(name))
                .unwrap_or_else(|| panic!("{name}: libjpeg-turbo did not decode it"));
            let rgb = image.to_rgb8();
            assert_eq!((rgb.width(), rgb.height()), (16, 16), "{name}");
            for &(x, y, expected) in pixels {
                assert_eq!(rgb.get_pixel(x, y).0, expected, "{name} at ({x}, {y})");
            }
            assert_eq!(fnv1a(rgb.as_raw()), hash, "{name}: not PIL's pixels");
        }
    }

    fn unequal_sampling_jpeg(sampling: &[u8]) -> Vec<u8> {
        assert!(
            sampling.len() >= 2 && sampling.iter().any(|&factors| factors >> 4 >= 2),
            "one MCU of 16x8 takes two or more components, one with a horizontal \
             factor of 2 or more: not {sampling:02X?}"
        );
        let count = sampling.len();
        let mut jpeg = vec![0xFF, 0xD8];
        jpeg.extend([0xFF, 0xDB, 0x00, 0x43, 0x00]);
        jpeg.extend([1u8; 64]);
        jpeg.extend([
            0xFF,
            0xC0,
            0x00,
            8 + 3 * count as u8,
            0x08,
            0x00,
            0x08,
            0x00,
            0x10,
        ]);
        jpeg.push(count as u8);
        for (id, &factors) in (1..).zip(sampling) {
            jpeg.extend([id, factors, 0]);
        }
        for class in [0x00, 0x10] {
            jpeg.extend([0xFF, 0xC4, 0x00, 0x14, class, 1]);
            jpeg.extend([0u8; 15]);
            jpeg.push(0x00);
        }
        jpeg.extend([0xFF, 0xDA, 0x00, 6 + 2 * count as u8, count as u8]);
        for id in 1..=count as u8 {
            jpeg.extend([id, 0]);
        }
        jpeg.extend([0, 0x3F, 0]);
        let blocks: usize = sampling
            .iter()
            .map(|&factors| usize::from(factors >> 4) * usize::from(factors & 0x0F))
            .sum();
        let bits = 2 * blocks;
        let mut scan = vec![0u8; bits.div_ceil(8)];
        let padding = scan.len() * 8 - bits;
        if let Some(last) = scan.last_mut() {
            *last = (1u8 << padding) - 1;
        }
        jpeg.extend(scan);
        jpeg.extend([0xFF, 0xD9]);
        jpeg
    }

    fn unequal_sampling_cmyk_jpeg() -> Vec<u8> {
        unequal_sampling_jpeg(&[0x22, 0x11, 0x11, 0x11])
    }

    #[test]
    #[should_panic(expected = "one MCU of 16x8 takes two or more components")]
    fn the_builder_refuses_a_list_whose_mcu_is_narrower_than_the_frame() {
        unequal_sampling_jpeg(&[0x11, 0x11, 0x11]);
    }

    #[test]
    #[should_panic(expected = "one MCU of 16x8 takes two or more components")]
    fn the_builder_refuses_a_single_component() {
        unequal_sampling_jpeg(&[0x22]);
    }

    #[test]
    fn the_frame_header_reads_the_dimensions_and_the_component_count() {
        let jpeg = unequal_sampling_cmyk_jpeg();
        let frame = FrameHeader {
            width: 16,
            height: 8,
            components: 4,
        };
        assert_eq!(frame_header(&jpeg), Some(frame));
        assert_eq!(
            frame_header(&fixture("ycck_adobe_16x16_420.jpg")),
            Some(FrameHeader {
                width: 16,
                height: 16,
                components: 4
            })
        );
        // SOI and the quantization table are 71 bytes; the frame header follows.
        assert_eq!(
            frame_header(&jpeg[..71]),
            None,
            "cut before the frame header"
        );
        assert_eq!(
            frame_header(&jpeg[..80]),
            None,
            "cut inside the frame header"
        );
        assert_eq!(frame_header(b"not a jpeg"), None);
        let mut filled = jpeg.clone();
        filled.splice(2..2, [0xFF, 0xFF]);
        assert_eq!(
            frame_header(&filled),
            Some(frame),
            "fill bytes before a marker"
        );
        let mut standalone = jpeg.clone();
        standalone.splice(2..2, [0xFF, 0x01]);
        assert_eq!(
            frame_header(&standalone),
            Some(frame),
            "a standalone marker before the frame header"
        );
        let mut dnl = jpeg.clone();
        dnl[76..78].copy_from_slice(&[0, 0]);
        assert_eq!(frame_header(&dnl), None, "a zero height");
        assert_eq!(
            frame_header(&[0xFF, 0xD8, 0xFF, 0xDA, 0x00, 0x02]),
            None,
            "a scan before the frame header"
        );
    }

    #[test]
    fn a_four_component_jpeg_with_unequal_sampling_decodes_through_turbojpeg() {
        if !turbojpeg_or_skip("the unequal-sampling test") {
            return;
        }
        let image = decode_jpeg_rgb(&unequal_sampling_cmyk_jpeg())
            .expect("decoded through libjpeg-turbo, the header call notwithstanding");
        let rgb = image.to_rgb8();
        assert_eq!((rgb.width(), rgb.height()), (16, 8));
        let expected = pil_cmyk_to_rgb(128, 128, 128, 128);
        assert!(
            rgb.pixels().all(|pixel| pixel.0 == expected),
            "every sample is 128 before the inversion: {expected:?}"
        );
    }

    fn two_frame_jpeg() -> Vec<u8> {
        let plain = unequal_sampling_cmyk_jpeg();
        let (head, rest) = plain.split_at(71);
        let (frame, tail) = rest.split_at(22);
        let mut wide = frame.to_vec();
        wide[8] = 0x11;
        let mut jpeg = head.to_vec();
        jpeg.extend([0xFF, 0x00, 0x00, 0x1E]);
        jpeg.extend_from_slice(frame);
        jpeg.extend([0xFF, 0xE1, 0x00, 0x1C, 0, 0, 0, 0]);
        jpeg.extend_from_slice(&wide);
        jpeg.extend_from_slice(tail);
        jpeg
    }

    #[test]
    fn the_reader_steps_over_a_stuffed_zero_as_libjpeg_does() {
        assert_eq!(
            frame_header(&two_frame_jpeg()),
            Some(FrameHeader {
                width: 16,
                height: 8,
                components: 4
            })
        );
    }

    #[test]
    fn a_two_frame_file_decodes_the_frame_the_library_reads() {
        if !warned_decode_or_skip("the two-frame test") {
            return;
        }
        let plain = decode_jpeg_rgb(&unequal_sampling_cmyk_jpeg())
            .expect("the plain file decodes")
            .to_rgb8();
        let two = decode_jpeg_rgb(&two_frame_jpeg())
            .expect("the two-frame file decodes, as the reference decoder decodes it")
            .to_rgb8();
        assert_eq!((two.width(), two.height()), (16, 8));
        assert_eq!(two.as_raw(), plain.as_raw());
    }

    #[test]
    fn the_fallback_frame_needs_the_reader_to_see_the_library_frame() {
        let frame = |width, height, components| {
            Some(FrameHeader {
                width,
                height,
                components,
            })
        };
        assert_eq!(fallback_frame(16, 8, frame(16, 8, 4)), Some((16, 8, true)));
        assert_eq!(fallback_frame(16, 8, frame(16, 8, 3)), Some((16, 8, false)));
        assert_eq!(fallback_frame(16, 8, frame(17, 8, 4)), None);
        assert_eq!(fallback_frame(16, 8, frame(16, 9, 4)), None);
        assert_eq!(fallback_frame(16, 8, frame(16, 8, 2)), None);
        assert_eq!(fallback_frame(16, 8, frame(16, 8, 5)), None);
        assert_eq!(fallback_frame(16, 8, None), None);
    }

    #[test]
    fn a_three_component_jpeg_with_unequal_sampling_decodes_through_turbojpeg() {
        if !turbojpeg_or_skip("the three-component test") {
            return;
        }
        let jpeg = unequal_sampling_jpeg(&[0x11, 0x21, 0x11]);
        assert_eq!(
            frame_header(&jpeg),
            Some(FrameHeader {
                width: 16,
                height: 8,
                components: 3
            }),
            "the frame header reads the three-component frame"
        );
        let image = decode_jpeg_rgb(&jpeg)
            .expect("decoded through libjpeg-turbo, the header call notwithstanding");
        let rgb = image.to_rgb8();
        assert_eq!((rgb.width(), rgb.height()), (16, 8));
        assert!(
            rgb.pixels().all(|pixel| pixel.0 == [128, 128, 128]),
            "every sample is 128: grey"
        );
    }

    #[test]
    fn a_header_the_library_cannot_read_takes_no_buffer() {
        use crate::buffer_pool::{self, BufferPool};
        if !turbojpeg_or_skip("the unreadable-header test") {
            return;
        }
        let mut jpeg = unequal_sampling_cmyk_jpeg();
        jpeg[75] = 9;
        jpeg[76..80].copy_from_slice(&[0x04, 0x00, 0x04, 0x00]);
        assert_eq!(
            frame_header(&jpeg),
            Some(FrameHeader {
                width: 1024,
                height: 1024,
                components: 4
            }),
            "the frame header alone still reads the frame"
        );
        static MINE: BufferPool = BufferPool::new();
        let decoded = buffer_pool::with_pool(&MINE, || decode_jpeg_rgb(&jpeg));
        assert!(decoded.is_none(), "the library cannot read a 9-bit header");
        assert_eq!(MINE.held(), 0, "no buffer was taken for the frame");
    }

    #[test]
    fn a_header_with_a_warning_decodes_through_the_library() {
        if !warned_decode_or_skip("the warned-header test") {
            return;
        }
        let mut jpeg = fixture("ycck_adobe_16x16_420.jpg");
        assert_eq!(
            jpeg[178..180],
            [0xFF, 0xC4],
            "the fixture's first Huffman table"
        );
        jpeg.splice(178..178, [0x00, 0x00]);
        let image = decode_jpeg_rgb(&jpeg).expect("a warned header decodes through the library");
        assert_eq!(
            fnv1a(image.to_rgb8().as_raw()),
            0xea4a51922fe8487c,
            "the fixture's pixels"
        );
    }

    #[test]
    fn a_frame_the_library_finished_with_a_warning_is_kept() {
        if !warned_decode_or_skip("the warned-decode test") {
            return;
        }
        let clean = fixture("small.jpg");
        let reference = decode_jpeg_rgb(&clean)
            .expect("the clean fixture decodes")
            .to_rgb8();
        assert_eq!(
            fnv1a(reference.as_raw()),
            0x4ee5fa805d60fea5,
            "the reference decoder's pixels for the clean file"
        );
        let mut jpeg = clean;
        assert_eq!(jpeg[609..611], [0xFF, 0xDA], "the fixture's scan header");
        jpeg.splice(609..609, [0x12, 0x34]);
        let warned = decode_jpeg_rgb(&jpeg)
            .expect("the warned decode is kept")
            .to_rgb8();
        assert!(
            warned == reference,
            "the warned decode's pixels are the clean file's"
        );
    }

    #[test]
    fn a_corrupt_scan_decodes_to_the_reference_decoders_pixels() {
        if !warned_decode_or_skip("the corrupt-scan test") {
            return;
        }
        let mut jpeg = fixture("small.jpg");
        assert_eq!(jpeg[703], 0x80, "the byte flipped");
        jpeg[703] ^= 0x5A;
        let image = decode_jpeg_rgb(&jpeg).expect("the warned decode is kept");
        assert_eq!(
            fnv1a(image.to_rgb8().as_raw()),
            0x39c68f06e78f04df,
            "not the reference decoder's pixels"
        );
    }

    #[test]
    fn a_frame_cut_before_its_end_marker_is_not_kept() {
        use crate::buffer_pool::{self, BufferPool};
        if !turbojpeg_or_skip("the cut-file test") {
            return;
        }
        let jpeg = fixture("large.jpg");
        let cut = &jpeg[..jpeg.len() - 2];
        static MINE: BufferPool = BufferPool::new();
        let decoded = buffer_pool::with_pool(&MINE, || decode_jpeg_rgb(cut));
        assert!(decoded.is_none(), "a cut file is not served");
        assert_eq!(MINE.held(), 64 << 20, "the buffer went back to its class");
    }

    #[test]
    fn a_single_scan_file_ending_in_a_comment_is_kept() {
        if !warned_decode_or_skip("the comment-tail test") {
            return;
        }
        let clean = fixture("small.jpg");
        let reference = decode_jpeg_rgb(&clean)
            .expect("the clean fixture decodes")
            .to_rgb8();
        let mut jpeg = clean[..clean.len() - 2].to_vec();
        jpeg.extend([0xFF, 0xFE, 0x00, 0x04, 0xFF, 0xD9]);
        let served = decode_jpeg_rgb(&jpeg)
            .expect("the comment tail is served")
            .to_rgb8();
        assert!(
            served == reference,
            "the served pixels are the clean file's"
        );
    }

    #[test]
    fn scan_end_reads_the_data_behind_the_scan() {
        let jpeg = unequal_sampling_cmyk_jpeg();
        let plain = |end: End| ScanEnd {
            end,
            scan_header: false,
            table: false,
        };
        assert_eq!(scan_end(&jpeg), plain(End::Marker));
        let mut appended = jpeg.clone();
        appended.extend([0x00, 0x11, 0x22]);
        assert_eq!(
            scan_end(&appended),
            plain(End::Marker),
            "bytes after the marker"
        );
        assert_eq!(
            scan_end(&jpeg[..jpeg.len() - 2]),
            plain(End::Data),
            "the marker gone"
        );
        assert_eq!(
            scan_end(&jpeg[..jpeg.len() - 1]),
            plain(End::Data),
            "the marker cut in two"
        );
        let mut cut = jpeg[..jpeg.len() - 2].to_vec();
        cut.push(0x00);
        assert_eq!(scan_end(&cut), plain(End::Data), "a byte after a cut scan");
        let mut stray = appended.clone();
        let scan = stray
            .windows(2)
            .position(|pair| pair == [0xFF, 0xDA])
            .expect("the scan header");
        stray.splice(scan..scan, [0x12, 0x34]);
        assert_eq!(
            scan_end(&stray),
            plain(End::Marker),
            "stray bytes before the scan header"
        );
        assert_eq!(
            scan_end(&stray[..stray.len() - 5]),
            plain(End::Data),
            "the stray file cut before its marker"
        );
        let mut thumbnail = jpeg[..jpeg.len() - 2].to_vec();
        thumbnail.splice(2..2, [0xFF, 0xE1, 0x00, 0x04, 0xFF, 0xD9]);
        assert_eq!(
            scan_end(&thumbnail),
            plain(End::Data),
            "a marker inside a segment before the scan"
        );
        let mut comment = jpeg[..jpeg.len() - 2].to_vec();
        comment.extend([0xFF, 0xFE, 0x00, 0x04, 0xFF, 0xD9]);
        assert_eq!(
            scan_end(&comment),
            plain(End::Segment),
            "the marker bytes inside a comment's payload"
        );
        comment.push(0x00);
        assert_eq!(
            scan_end(&comment),
            plain(End::Segment),
            "the same with a trailing byte"
        );
        let mut short = jpeg[..jpeg.len() - 2].to_vec();
        short.extend([0xFF, 0xFE, 0x00]);
        assert_eq!(
            scan_end(&short),
            plain(End::Segment),
            "a comment cut inside its length"
        );
        let mut commented = jpeg[..jpeg.len() - 2].to_vec();
        commented.extend([0xFF, 0xFE, 0x00, 0x04, 0x61, 0x62, 0xFF, 0xD9]);
        assert_eq!(
            scan_end(&commented),
            plain(End::Marker),
            "a comment before the marker"
        );
        let mut nothing = jpeg[..jpeg.len() - 2].to_vec();
        nothing.extend([0xFF, 0xFE, 0x00, 0x01, 0xFF, 0xD9]);
        assert_eq!(
            scan_end(&nothing),
            plain(End::Marker),
            "a comment short of its own two bytes skips nothing"
        );
        let mut empty = jpeg[..jpeg.len() - 2].to_vec();
        empty.extend([0xFF, 0xE1, 0x00, 0x00, 0xFF, 0xD9]);
        assert_eq!(
            scan_end(&empty),
            plain(End::Marker),
            "an application segment with a zero length skips nothing"
        );
        let header = &jpeg[scan..scan + 2 + 14];
        assert_eq!(&header[..2], [0xFF, 0xDA], "the fixture's scan header");
        let mut second = jpeg[..jpeg.len() - 2].to_vec();
        second.extend_from_slice(header);
        assert_eq!(
            scan_end(&second),
            ScanEnd {
                end: End::Segment,
                scan_header: true,
                table: false
            },
            "a second scan header, nothing behind it"
        );
        second.extend([0xFF, 0xD9]);
        assert_eq!(
            scan_end(&second),
            ScanEnd {
                end: End::Marker,
                scan_header: true,
                table: false
            },
            "a second scan header before the marker"
        );
        let mut table = jpeg[..jpeg.len() - 2].to_vec();
        table.extend([0xFF, 0xDD, 0x00, 0x04, 0x00, 0x10]);
        assert_eq!(
            scan_end(&table),
            ScanEnd {
                end: End::Segment,
                scan_header: false,
                table: true
            },
            "a restart interval behind the scan"
        );
        let mut refused = jpeg[..jpeg.len() - 2].to_vec();
        refused.extend([0xFF, 0x02, 0x00, 0x04, 0x61, 0x62, 0xFF, 0xD9]);
        assert_eq!(
            scan_end(&refused),
            plain(End::Refused),
            "a marker libjpeg refuses behind the scan"
        );
        let mut bad_table = jpeg[..jpeg.len() - 2].to_vec();
        bad_table.extend([0xFF, 0xC4, 0x00, 0x01, 0xFF, 0xD9]);
        assert_eq!(
            scan_end(&bad_table).end,
            End::Refused,
            "a table length libjpeg refuses"
        );
        let mut bad_interval = jpeg[..jpeg.len() - 2].to_vec();
        bad_interval.extend([0xFF, 0xDD, 0x00, 0x03, 0x00, 0xFF, 0xD9]);
        assert_eq!(
            scan_end(&bad_interval).end,
            End::Refused,
            "a restart interval length libjpeg refuses"
        );
        assert_eq!(scan_end(b"not a jpeg"), plain(End::Refused));
    }

    #[test]
    fn single_scan_reads_the_frame_and_its_first_scan() {
        let jpeg = unequal_sampling_cmyk_jpeg();
        assert!(single_scan(&jpeg));
        let frame = jpeg
            .windows(2)
            .position(|pair| pair[0] == 0xFF && is_frame_header(pair[1]))
            .expect("the frame header");
        let mut progressive = jpeg.clone();
        progressive[frame + 1] = 0xC2;
        assert!(!single_scan(&progressive), "a progressive frame");
        let scan = jpeg
            .windows(2)
            .position(|pair| pair == [0xFF, 0xDA])
            .expect("the scan header");
        let mut partial = jpeg.clone();
        partial[scan + 4] -= 1;
        assert!(!single_scan(&partial), "a first scan short of a component");
        assert!(!single_scan(&jpeg[..scan]), "no scan header");
    }

    #[test]
    fn end_is_served_follows_the_reference_decoders_rule() {
        let jpeg = unequal_sampling_cmyk_jpeg();
        assert!(end_is_served(&jpeg));
        let scan = jpeg
            .windows(2)
            .position(|pair| pair == [0xFF, 0xDA])
            .expect("the scan header");
        let header = jpeg[scan..scan + 2 + 14].to_vec();
        let mut second = jpeg[..jpeg.len() - 2].to_vec();
        second.extend_from_slice(&header);
        assert!(
            !end_is_served(&second),
            "a second scan header behind a single-scan frame's scan"
        );
        second.extend([0xFF, 0xD9]);
        assert!(!end_is_served(&second), "the same before the marker");
        let frame = second
            .windows(2)
            .position(|pair| pair[0] == 0xFF && is_frame_header(pair[1]))
            .expect("the frame header");
        second[frame + 1] = 0xC2;
        assert!(
            end_is_served(&second),
            "a progressive frame's second scan header before the marker"
        );
        let mut table = jpeg[..jpeg.len() - 2].to_vec();
        table.extend([0xFF, 0xDD, 0x00, 0x04, 0x00, 0x10]);
        assert!(!end_is_served(&table), "a table behind the scan, no marker");
        table.extend([0xFF, 0xD9]);
        assert!(
            !end_is_served(&table),
            "a table behind a single-scan frame's scan, before the marker"
        );
        let frame = table
            .windows(2)
            .position(|pair| pair[0] == 0xFF && is_frame_header(pair[1]))
            .expect("the frame header");
        table[frame + 1] = 0xC2;
        assert!(
            end_is_served(&table),
            "a progressive frame's table before the marker"
        );
        let mut comment = jpeg[..jpeg.len() - 2].to_vec();
        comment.extend([0xFF, 0xFE, 0x00, 0x04, 0xFF, 0xD9]);
        assert!(
            end_is_served(&comment),
            "a single-scan file ending in a comment"
        );
        let frame = comment
            .windows(2)
            .position(|pair| pair[0] == 0xFF && is_frame_header(pair[1]))
            .expect("the frame header");
        comment[frame + 1] = 0xC2;
        assert!(!end_is_served(&comment), "the same file progressive");
        assert!(!end_is_served(&jpeg[..jpeg.len() - 2]), "the marker gone");
        let mut padded = jpeg[..jpeg.len() - 2].to_vec();
        padded.extend([0; 64]);
        assert!(!end_is_served(&padded), "zero bytes in place of the marker");
        let mut refused = jpeg[..jpeg.len() - 2].to_vec();
        refused.extend([0xFF, 0x02, 0x00, 0x04, 0x61, 0x62, 0xFF, 0xD9]);
        assert!(!end_is_served(&refused), "a marker libjpeg refuses");
    }

    fn two_component_jpeg() -> Vec<u8> {
        let mut jpeg = unequal_sampling_cmyk_jpeg();
        jpeg[74] = 0x0E;
        jpeg[76..80].copy_from_slice(&[0x04, 0x00, 0x04, 0x00]);
        jpeg[80] = 2;
        jpeg.drain(87..93);
        assert_eq!(jpeg[131..133], [0xFF, 0xDA], "the scan header");
        jpeg[134] = 0x0A;
        jpeg[135] = 2;
        jpeg.drain(140..144);
        jpeg
    }

    #[test]
    fn a_two_component_frame_takes_no_buffer() {
        use crate::buffer_pool::{self, BufferPool};
        if !turbojpeg_or_skip("the two-component test") {
            return;
        }
        let jpeg = two_component_jpeg();
        assert_eq!(
            frame_header(&jpeg),
            Some(FrameHeader {
                width: 1024,
                height: 1024,
                components: 2
            }),
            "the frame header reads the two-component frame"
        );
        static MINE: BufferPool = BufferPool::new();
        let decoded = buffer_pool::with_pool(&MINE, || decode_jpeg_rgb(&jpeg));
        assert!(
            decoded.is_none(),
            "two components decode through no path here"
        );
        assert_eq!(MINE.held(), 0, "no buffer was taken for the frame");
    }

    #[test]
    fn a_fatal_error_after_a_warning_in_the_decode_is_not_kept() {
        use crate::buffer_pool::{self, BufferPool};
        if !warned_decode_or_skip("the warned-then-fatal decode test") {
            return;
        }
        let mut jpeg = fixture("large.jpg");
        assert_eq!(
            jpeg[20..25],
            [0xFF, 0xDB, 0x00, 0x43, 0x00],
            "the fixture's first quantization table, number 0"
        );
        jpeg[24] = 0x03;
        assert_eq!(jpeg[609..611], [0xFF, 0xDA], "the fixture's scan header");
        jpeg.splice(609..609, [0x12, 0x34]);
        static MINE: BufferPool = BufferPool::new();
        let decoded = buffer_pool::with_pool(&MINE, || decode_jpeg_rgb(&jpeg));
        assert!(
            decoded.is_none(),
            "a frame the library never wrote is not served"
        );
        assert_eq!(MINE.held(), 64 << 20, "the buffer went back to its class");
    }

    #[test]
    fn a_warned_header_with_the_sampling_refused_takes_no_buffer() {
        use crate::buffer_pool::{self, BufferPool};
        if !turbojpeg_or_skip("the warned-then-refused header test") {
            return;
        }
        let mut jpeg = two_component_jpeg();
        assert_eq!(jpeg[87..89], [0xFF, 0xC4], "the first Huffman table");
        jpeg.splice(87..87, [0x12, 0x34]);
        static MINE: BufferPool = BufferPool::new();
        let decoded = buffer_pool::with_pool(&MINE, || decode_jpeg_rgb(&jpeg));
        assert!(
            decoded.is_none(),
            "two components decode through no path here"
        );
        assert_eq!(MINE.held(), 0, "no buffer was taken for the frame");
    }

    #[test]
    fn a_warned_file_with_an_appendage_is_kept() {
        if !warned_decode_or_skip("the warned-appendage test") {
            return;
        }
        let clean = fixture("small.jpg");
        let reference = decode_jpeg_rgb(&clean)
            .expect("the clean fixture decodes")
            .to_rgb8();
        let mut jpeg = clean;
        assert_eq!(jpeg[609..611], [0xFF, 0xDA], "the fixture's scan header");
        jpeg.splice(609..609, [0x12, 0x34]);
        jpeg.extend([0x00, 0x11, 0x22]);
        let warned = decode_jpeg_rgb(&jpeg)
            .expect("the warned file with an appendage is kept")
            .to_rgb8();
        assert!(
            warned == reference,
            "the warned decode's pixels are the clean file's"
        );
    }

    #[test]
    fn turbojpeg_policy_parses_its_two_values_and_names_an_unknown_one() {
        assert_eq!(TurboJpegPolicy::default(), TurboJpegPolicy::Prefer);
        assert_eq!(" Require ".parse(), Ok(TurboJpegPolicy::Require));
        assert_eq!("PREFER".parse(), Ok(TurboJpegPolicy::Prefer));
        assert_eq!(TurboJpegPolicy::parse("required"), None);
        assert_eq!(
            "required".parse::<TurboJpegPolicy>().unwrap_err(),
            "invalid TurboJPEG policy 'required'; expected prefer|require"
        );
        assert_eq!(TurboJpegPolicy::Require.to_string(), "require");
        assert_eq!(
            serde_json::to_string(&TurboJpegPolicy::Require).unwrap(),
            "\"require\""
        );
        assert_eq!(
            serde_json::from_str::<TurboJpegPolicy>("\"prefer\"").unwrap(),
            TurboJpegPolicy::Prefer
        );
        assert!(serde_json::from_str::<TurboJpegPolicy>("\"Require\"").is_err());
    }

    #[test]
    fn require_refuses_without_the_library_and_prefer_never_does() {
        let absent = load_turbojpeg_from(&["libturbojpeg-absent-for-this-test.so.0"]);
        assert!(absent.is_none());
        let available = absent.is_some();
        let error = enforce(TurboJpegPolicy::Require, available).unwrap_err();
        assert_eq!(error, TurboJpegUnavailable);
        let message = error.to_string();
        assert!(message.contains("libturbojpeg.so.0"), "{message}");
        assert!(message.contains("`require`"), "{message}");
        assert_eq!(enforce(TurboJpegPolicy::Prefer, available), Ok(()));
        assert_eq!(enforce(TurboJpegPolicy::Require, true), Ok(()));
        assert_eq!(enforce(TurboJpegPolicy::Prefer, true), Ok(()));
        assert_eq!(
            enforce_policy(TurboJpegPolicy::Require).is_ok(),
            turbojpeg_available()
        );
        assert_eq!(enforce_policy(TurboJpegPolicy::Prefer), Ok(()));
    }
}

#[cfg(test)]
mod buffer_pool_tests {
    use super::*;
    use crate::{
        buffer_pool::{self, BufferPool},
        test_support::turbojpeg_or_skip,
    };

    #[test]
    fn a_decode_reuses_the_returned_buffer_and_writes_the_same_pixels() {
        if !turbojpeg_or_skip("the pooled decode test") {
            return;
        }
        static MINE: BufferPool = BufferPool::new();
        buffer_pool::with_pool(&MINE, || {
            // 4000x3000: 36 MB of pixels, the 64 MiB class.
            let bytes = std::fs::read(format!(
                "{}/tests/fixtures/images/large.jpg",
                env!("CARGO_MANIFEST_DIR")
            ))
            .expect("fixture");
            let first = decode_jpeg_rgb(&bytes).expect("decoded");
            let address = first.as_bytes().as_ptr();
            let reference = first.as_bytes().to_vec();
            buffer_pool::recycle_image(first);
            assert_eq!(MINE.held(), 64 << 20);
            let second = decode_jpeg_rgb(&bytes).expect("decoded");
            assert_eq!(
                second.as_bytes().as_ptr(),
                address,
                "the second decode took the first's buffer"
            );
            assert!(
                second.as_bytes() == reference.as_slice(),
                "the pixels differ on the reused buffer"
            );
        });
    }

    #[test]
    fn a_frame_under_the_floor_is_decoded_into_a_kept_buffer_with_the_same_pixels() {
        if !turbojpeg_or_skip("the small pooled decode test") {
            return;
        }
        static MINE: BufferPool = BufferPool::new();
        buffer_pool::with_pool(&MINE, || {
            let bytes = std::fs::read(format!(
                "{}/tests/fixtures/images/small.jpg",
                env!("CARGO_MANIFEST_DIR")
            ))
            .expect("fixture");
            let first = decode_jpeg_rgb(&bytes).expect("decoded");
            assert_eq!(first.as_bytes().len(), 30_000);
            assert_eq!(tests::fnv1a(first.as_bytes()), 0x4ee5fa805d60fea5);
            let address = first.as_bytes().as_ptr();
            buffer_pool::recycle_image(first);
            assert_eq!(
                MINE.held(),
                buffer_pool::SMALLEST,
                "the small frame's buffer is back in the lowest class"
            );
            let second = decode_jpeg_rgb(&bytes).expect("decoded");
            assert_eq!(
                second.as_bytes().as_ptr(),
                address,
                "the second decode took the first's buffer"
            );
            assert_eq!(tests::fnv1a(second.as_bytes()), 0x4ee5fa805d60fea5);
        });
    }

    #[test]
    fn a_failed_decode_returns_its_buffer_to_the_pool() {
        if !turbojpeg_or_skip("the failed-decode pool test") {
            return;
        }
        static MINE: BufferPool = BufferPool::new();
        buffer_pool::with_pool(&MINE, || {
            let bytes = std::fs::read(format!(
                "{}/tests/fixtures/images/large.jpg",
                env!("CARGO_MANIFEST_DIR")
            ))
            .expect("fixture");
            let truncated = &bytes[..bytes.len() / 2];
            assert_eq!(MINE.held(), 0);
            assert!(
                decode_jpeg_rgb(truncated).is_none(),
                "a truncated file decodes to nothing"
            );
            assert_eq!(
                MINE.held(),
                64 << 20,
                "the failed decode's buffer is back in its class"
            );
        });
    }
}

#[cfg(test)]
mod gray_tests {
    use std::cell::{Cell, RefCell};

    use image::{codecs::jpeg::JpegEncoder, ExtendedColorType};

    use super::*;
    use crate::{
        buffer_pool::{self, BufferPool},
        test_support::{turbojpeg_or_skip, warned_decode_or_skip},
    };

    fn gray_jpeg(w: u32, h: u32) -> Vec<u8> {
        let levels: Vec<u8> = (0..h)
            .flat_map(|y| (0..w).map(move |x| (((x * 7 + y * 13 + (x * y) % 29) * 3) % 256) as u8))
            .collect();
        let mut jpeg = Vec::new();
        JpegEncoder::new_with_quality(&mut jpeg, 90)
            .encode(&levels, w, h, ExtendedColorType::L8)
            .expect("a gray JPEG");
        jpeg
    }

    const SIZES: [(u32, u32); 14] = [
        (1, 1),
        (1, 37),
        (37, 1),
        (2, 50),
        (3, 5),
        (15, 1),
        (16, 16),
        (17, 9),
        (31, 33),
        (64, 3),
        (65, 3),
        (333, 77),
        (1, 4096),
        (4100, 2),
    ];

    fn rgb_twin(jpeg: &[u8]) -> Vec<u8> {
        let dht = jpeg
            .windows(2)
            .position(|pair| pair == [0xFF, 0xC4])
            .expect("a Huffman table");
        let mut twin = jpeg.to_vec();
        twin.splice(dht..dht, [0x12, 0x34]);
        twin
    }

    fn rgb_road(jpeg: &[u8]) -> Option<DynamicImage> {
        let twin = rgb_twin(jpeg);
        let (asked, _) = calls(&twin, -1);
        assert_eq!(
            asked
                .iter()
                .map(|asked| asked.pixel_format)
                .collect::<Vec<_>>(),
            [TJPF_RGB],
            "the twin takes the RGB call"
        );
        decode_jpeg_rgb(&twin)
    }

    #[test]
    fn a_gray_jpeg_decodes_to_the_rgb_roads_pixels() {
        if !turbojpeg_or_skip("the gray road's pixels test") {
            return;
        }
        let twin_is_kept = warned_decode_or_skip("the gray road's twin comparison");
        for (w, h) in SIZES {
            let jpeg = gray_jpeg(w, h);
            let image = decode_jpeg_rgb(&jpeg).expect("a gray JPEG decodes");
            let rgb = image.as_rgb8().expect("an RGB8 frame");
            assert_eq!((rgb.width(), rgb.height()), (w, h));
            assert!(
                rgb.pixels()
                    .all(|pixel| pixel[0] == pixel[1] && pixel[1] == pixel[2]),
                "{w}x{h}: a pixel whose three bytes are not one level"
            );
            if twin_is_kept {
                let want = rgb_road(&jpeg).expect("the twin decodes");
                assert!(
                    image.as_bytes() == want.as_bytes(),
                    "{w}x{h}: not the RGB road's pixels"
                );
            }
        }
    }

    const RGB_SIDE: [(u32, u32); 6] = [(3, 1), (3, 1001), (13, 7), (4, 23), (5, 19), (13, 1)];
    const LEVEL_SIDE: [(u32, u32); 6] = [(14, 1), (13, 8), (4, 24), (12, 8), (6, 16), (4, 1001)];

    #[test]
    fn levels_pay_from_fourteen_wide_or_four_wide_and_96_pixels() {
        for (w, h) in RGB_SIDE {
            assert!(!levels_pay(w as c_int, h as c_int), "{w}x{h}");
        }
        for (w, h) in LEVEL_SIDE {
            assert!(levels_pay(w as c_int, h as c_int), "{w}x{h}");
        }
        assert!(levels_pay(65_535, 1), "the widest frame");
        assert!(levels_pay(4, 65_535), "the tallest frame on the level road");
        assert!(!levels_pay(3, 65_535), "the tallest narrow frame");
    }

    #[test]
    fn either_side_of_the_border_takes_its_road_with_the_rgb_roads_pixels() {
        if !warned_decode_or_skip("the border test") {
            return;
        }
        for (side, want) in [(RGB_SIDE, TJPF_RGB), (LEVEL_SIDE, TJPF_GRAY)] {
            for (w, h) in side {
                let jpeg = gray_jpeg(w, h);
                let (asked, _) = calls(&jpeg, 0);
                assert_eq!(
                    asked
                        .iter()
                        .map(|asked| asked.pixel_format)
                        .collect::<Vec<_>>(),
                    [want],
                    "{w}x{h}"
                );
                let image = decode_jpeg_rgb(&jpeg).expect("a gray JPEG decodes");
                let rgb = rgb_road(&jpeg).expect("the twin decodes");
                assert!(
                    image.as_bytes() == rgb.as_bytes(),
                    "{w}x{h}: not the RGB road's pixels"
                );
            }
        }
    }

    thread_local! {
        static ASKED: RefCell<Vec<Asked>> = const { RefCell::new(Vec::new()) };
        static ANSWER: RefCell<c_int> = const { RefCell::new(-1) };
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Asked {
        pixel_format: c_int,
        pitch: c_int,
        flags: c_int,
        dst: usize,
    }

    extern "C" fn standing_in(
        _handle: TjHandle,
        _jpeg: *const c_uchar,
        _len: c_ulong,
        dst: *mut c_uchar,
        _width: c_int,
        pitch: c_int,
        _height: c_int,
        pixel_format: c_int,
        flags: c_int,
    ) -> c_int {
        ASKED.with_borrow_mut(|asked| {
            asked.push(Asked {
                pixel_format,
                pitch,
                flags,
                dst: dst as usize,
            });
        });
        ANSWER.with_borrow(|answer| *answer)
    }

    fn calls(jpeg: &[u8], answer: c_int) -> (Vec<Asked>, Option<DynamicImage>) {
        let mut tj = load_turbojpeg_from(CANDIDATES).expect("the library loads");
        tj.decompress = standing_in;
        ASKED.with_borrow_mut(Vec::clear);
        ANSWER.with_borrow_mut(|held| *held = answer);
        let decoded = decode_with(&tj, jpeg, 0);
        (ASKED.with_borrow(Vec::clone), decoded)
    }

    #[test]
    fn a_gray_jpeg_asks_for_its_levels_and_every_other_frame_for_rgb() {
        if !turbojpeg_or_skip("the gray road's calls test") {
            return;
        }
        let rgb = |dst| Asked {
            pixel_format: TJPF_RGB,
            pitch: 0,
            flags: TJFLAG_LIMITSCANS,
            dst,
        };
        let (w, h) = (17, 9);
        let gray = gray_jpeg(w, h);
        let (asked, decoded) = calls(&gray, 0);
        let image = decoded.expect("a clean decode of the levels is kept");
        let at = image.as_bytes().as_ptr() as usize;
        assert_eq!(
            asked,
            [Asked {
                pixel_format: TJPF_GRAY,
                pitch: w as c_int,
                flags: TJFLAG_LIMITSCANS,
                dst: at + 2 * (w * h) as usize,
            }],
            "a gray JPEG asks for its levels once, in the last third"
        );
        let (asked, decoded) = {
            let mut tj = load_turbojpeg_from(CANDIDATES).expect("the library loads");
            tj.decompress = standing_in;
            tj.error_code = Some(fatal);
            ASKED.with_borrow_mut(Vec::clear);
            ANSWER.with_borrow_mut(|held| *held = -1);
            let decoded = decode_with(&tj, &gray, 0);
            (ASKED.with_borrow(Vec::clone), decoded)
        };
        assert!(decoded.is_none(), "a failed decode is not served");
        assert_eq!(
            asked
                .iter()
                .map(|asked| asked.pixel_format)
                .collect::<Vec<_>>(),
            [TJPF_GRAY],
            "a failure with no warning is refused after the one call"
        );

        let color = std::fs::read(format!(
            "{}/tests/fixtures/images/grayscale.jpg",
            env!("CARGO_MANIFEST_DIR")
        ))
        .expect("fixture");
        let (asked, decoded) = calls(&color, 0);
        let at = decoded.expect("kept").as_bytes().as_ptr() as usize;
        assert_eq!(asked, [rgb(at)], "three components of gray content");
        let (asked, _) = calls(&fixture_bytes("cmyk_adobe_16x16.jpg"), -1);
        assert_eq!(
            asked
                .iter()
                .map(|asked| asked.pixel_format)
                .collect::<Vec<_>>(),
            [TJPF_CMYK]
        );
    }

    #[test]
    fn a_warned_gray_header_goes_to_the_rgb_call_at_once() {
        if !warned_decode_or_skip("the warned gray header test") {
            return;
        }
        let (asked, _) = calls(&rgb_twin(&gray_jpeg(17, 9)), -1);
        assert_eq!(
            asked
                .iter()
                .map(|asked| asked.pixel_format)
                .collect::<Vec<_>>(),
            [TJPF_RGB],
            "a warned gray header goes to RGB at once"
        );
    }

    fn fixture_bytes(name: &str) -> Vec<u8> {
        std::fs::read(format!(
            "{}/tests/fixtures/images/{name}",
            env!("CARGO_MANIFEST_DIR")
        ))
        .expect("fixture")
    }

    thread_local! {
        static READINGS: Cell<usize> = const { Cell::new(0) };
    }

    extern "C" fn fatal(_handle: TjHandle) -> c_int {
        1
    }

    #[test]
    fn after_levels_answers_by_the_rgb_calls_rule() {
        use AfterLevels::{DecodeRgb, Keep, Refuse};
        for warned in [false, true] {
            for served in [false, true] {
                for holds in [false, true] {
                    assert_eq!(after_levels(0, warned, served, holds), Keep);
                    let want = match (warned && served, holds) {
                        (false, _) => Refuse,
                        (true, true) => DecodeRgb,
                        (true, false) => Keep,
                    };
                    assert_eq!(
                        after_levels(-1, warned, served, holds),
                        want,
                        "-1, warned {warned}, served {served}, holds {holds}"
                    );
                    let read_served = warned && served;
                    let read_holds = read_served && holds;
                    assert_eq!(
                        after_levels(-1, warned, read_served, read_holds),
                        want,
                        "unread facts: warned {warned}, served {served}, holds {holds}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_levels_sentinel_is_read_back_and_only_whole() {
        for width in [1, 2, 3, 7, 8, 9, 16, 17, 1024] {
            let mut row = vec![0; width];
            write_levels_sentinel(&mut row);
            assert!(holds_levels_sentinel(&row), "{width} wide");
            let mut again = vec![0xFF; width];
            write_levels_sentinel(&mut again);
            assert_eq!(row, again, "{width} wide: the same sentinel");
            for at in 0..width {
                let mut changed = row.clone();
                changed[at] ^= 1;
                assert!(!holds_levels_sentinel(&changed), "{width} wide, byte {at}");
            }
        }
    }

    extern "C" fn warning(_handle: TjHandle) -> c_int {
        READINGS.set(READINGS.get() + 1);
        TJERR_WARNING
    }

    fn readings(jpeg: &[u8]) -> (usize, Option<DynamicImage>) {
        let mut tj = load_turbojpeg_from(CANDIDATES).expect("the library loads");
        tj.error_code = Some(warning);
        READINGS.set(0);
        let decoded = decode_with(&tj, jpeg, 0);
        (READINGS.get(), decoded)
    }

    #[test]
    fn a_warned_gray_frame_is_kept_with_no_second_call_and_the_rgb_roads_pixels() {
        if !warned_decode_or_skip("the warned gray decode test") {
            return;
        }
        let mut jpeg = gray_jpeg(333, 77);
        let at = jpeg.len() - 200;
        jpeg[at] ^= 0x5A;
        let (calls, decoded) = readings(&jpeg);
        let image = decoded.expect("the warned decode is kept");
        assert_eq!(calls, 1, "one decompress call");
        let want = rgb_road(&jpeg).expect("the twin is kept");
        assert!(
            image.as_bytes() == want.as_bytes(),
            "not the RGB road's pixels"
        );
    }

    #[test]
    fn a_warned_gray_frame_whose_last_row_reads_as_the_sentinel_takes_the_rgb_call() {
        if !turbojpeg_or_skip("the sentinel road's calls test") {
            return;
        }
        for (w, h) in [(17, 9), (4, 24)] {
            let mut tj = load_turbojpeg_from(CANDIDATES).expect("the library loads");
            tj.decompress = standing_in;
            tj.error_code = Some(warning);
            ASKED.with_borrow_mut(Vec::clear);
            ANSWER.with_borrow_mut(|held| *held = -1);
            READINGS.set(0);
            let decoded = decode_with(&tj, &gray_jpeg(w, h), 0);
            let asked = ASKED.with_borrow(Vec::clone);
            assert!(decoded.is_none(), "neither call wrote a frame");
            assert_eq!(READINGS.get(), 2, "one reading after each call");
            assert_eq!(asked.len(), 2, "the levels, then RGB: {asked:?}");
            assert_eq!(asked[0].pixel_format, TJPF_GRAY);
            assert_eq!(
                asked[1],
                Asked {
                    pixel_format: TJPF_RGB,
                    pitch: 0,
                    flags: TJFLAG_LIMITSCANS,
                    dst: asked[0].dst - 2 * (w * h) as usize,
                },
                "{w}x{h}: RGB into the same buffer"
            );
        }
    }

    #[test]
    fn a_fatal_error_after_a_warning_in_a_gray_decode_is_not_kept() {
        if !warned_decode_or_skip("the warned-then-fatal gray decode test") {
            return;
        }
        let mut jpeg = vec![0xFF, 0xD8, 0xFF, 0xDB, 0x00, 0x43, 0x00];
        jpeg.extend([1_u8; 64]);
        jpeg.extend([
            0xFF, 0xC2, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00, 0x10, 0x01, 0x01, 0x11, 0x00,
        ]);
        jpeg.extend([0xFF, 0xC4, 0x00, 0x14, 0x00, 0x01]);
        jpeg.extend([0_u8; 15]);
        jpeg.push(0x00);
        jpeg.extend([
            0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x3F,
        ]);
        jpeg.extend([0x12; 32]);
        jpeg.extend([0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x01, 0x01, 0x3F, 0x00]);
        jpeg.extend([0xFF, 0xD9]);
        assert_eq!(
            frame_header(&jpeg).map(|frame| (frame.width, frame.height, frame.components)),
            Some((16, 8, 1))
        );
        static MINE: BufferPool = BufferPool::new();
        let (calls, decoded) = buffer_pool::with_pool(&MINE, || readings(&jpeg));
        assert!(
            decoded.is_none(),
            "a frame the library never wrote is not served"
        );
        assert_eq!(calls, 2, "the levels, then RGB");
        assert_eq!(
            MINE.held(),
            buffer_pool::SMALLEST,
            "the frame's one buffer went back to its class"
        );
    }

    #[test]
    fn a_gray_frame_cut_before_its_end_marker_is_not_kept() {
        if !turbojpeg_or_skip("the cut gray file test") {
            return;
        }
        let jpeg = gray_jpeg(333, 77);
        static MINE: BufferPool = BufferPool::new();
        let decoded = buffer_pool::with_pool(&MINE, || decode_jpeg_rgb(&jpeg[..jpeg.len() - 2]));
        assert!(decoded.is_none(), "a cut file is not served");
        assert_eq!(
            MINE.held(),
            buffer_pool::SMALLEST,
            "the frame's one buffer went back to its class"
        );
    }

    #[test]
    fn a_gray_frame_is_held_to_the_cap_on_its_rgb_size() {
        if !turbojpeg_or_skip("the gray cap test") {
            return;
        }
        let mut jpeg = gray_jpeg(64, 64);
        let sof = jpeg
            .windows(2)
            .position(|pair| pair == [0xFF, 0xC0])
            .expect("a baseline frame header");
        jpeg[sof + 5..sof + 9].copy_from_slice(&[0x34, 0x42, 0x34, 0x42]);
        assert_eq!(
            frame_header(&jpeg).map(|frame| (frame.width, frame.height, frame.components)),
            Some((13_378, 13_378, 1))
        );
        assert!(decoded_buffer_len(13_378, 13_378, 1).is_some());
        assert!(decoded_buffer_len(13_378, 13_378, 3).is_none());
        static MINE: BufferPool = BufferPool::new();
        buffer_pool::with_pool(&MINE, || {
            assert!(decode_jpeg_rgb(&jpeg).is_none(), "past the cap");
            assert_eq!(MINE.held(), 0, "no buffer was taken for the frame");
            let image = decode_jpeg_rgb(&gray_jpeg(600, 500)).expect("decoded");
            assert_eq!(image.as_bytes().len(), 600 * 500 * 3);
            buffer_pool::recycle_image(image);
            assert_eq!(
                MINE.held(),
                1 << 20,
                "one buffer of the RGB size, 900,000 bytes"
            );
        });
    }

    #[test]
    fn the_spread_writes_each_level_to_its_three_bytes() {
        for n in (0..300).chain([1023, 1024, 1025, 4095, 4096, 4097, 8191]) {
            let levels: Vec<u8> = (0..n).map(|p| (p * 151 % 251 + p / 7) as u8).collect();
            let want: Vec<u8> = levels.iter().flat_map(|&level| [level; 3]).collect();
            for spread in [spread_levels, |buf: &mut [u8]| spread_pixels(buf, 0)] {
                let mut buf = vec![0xEE; 3 * n];
                buf[2 * n..].copy_from_slice(&levels);
                spread(&mut buf);
                assert!(buf == want, "{n} pixels");
            }
        }
    }
}
