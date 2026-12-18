//! Pixel bytes to wire words: every byte of a channel maps to the bits of its
//! wire value, `PixelNorm::table_f32` (the reference processors' per-element
//! arithmetic) rounded to the wire's float width. The tables are the single
//! source of the values. This module moves them: a scalar table lookup per
//! channel block on every target, and on AArch64 and x86-64 a vector formula
//! that is used for a write only after it has reproduced that write's tables
//! for all 256 bytes of all three channels, so the bytes written are the
//! tables' whichever path runs.
//!
//! A reference processor that normalizes in `bfloat16`, rounding after every
//! step, has values no `PixelNorm` gives: [`Bf16Steps`] is that arithmetic
//! and [`StepsWriter`] moves its table the same way, with a vector formula
//! of its own on x86-64 and the lookup on every other target.
//!
//! Why not a vector table lookup: a 256-entry table is 512 bytes per output
//! byte plane, and the vector unit's byte permutes index 64 bytes at a time,
//! which leaves such a lookup slower than the scalar loop; the arithmetic is
//! a handful of lane-wise operations per 16 pixels.
//!
//! A patch layout cuts a channel into rows shorter than a vector step, read
//! from pixels that interleave the three channels. On x86-64
//! [`WireWriter::write_patches`] walks a whole [`PatchGrid`] with the formula:
//! it reads sixteen interleaved pixels once, gathers each channel of them with
//! byte shuffles and runs the same arithmetic. A writer without the formula
//! writes nothing and says so, and its processor walks the patches through
//! the tables in a loop written for its own layout, which is cheaper there
//! than a shared walk.
//!
//! The AArch64 path is the crate's only use of `core::arch` vector loads and
//! stores, hence the local override of the workspace-wide
//! `unsafe_code = "deny"`; every pointer it forms comes from an exact-size
//! chunk of a slice. The x86-64 path carries no `unsafe`: `multiversion`
//! selects its AVX2 clone at the first call, and every vector word enters and
//! leaves it through a `bytemuck` cast of an exact-size byte array.
#![cfg_attr(target_arch = "aarch64", allow(unsafe_code))]

#[cfg(all(
    target_arch = "x86_64",
    not(all(target_feature = "avx2", target_feature = "f16c"))
))]
pub(crate) use formula::F16Formula;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use formula::{Bf16Formula, F32Formula};

#[cfg(target_arch = "x86_64")]
use self::avx2 as vector;
#[cfg(target_arch = "aarch64")]
use self::neon as vector;
use crate::encoder_inputs::{f32_to_bf16_bits, f32_to_f16_bits, EncoderDtype, PixelNorm};

/// Writes `tables[channel][byte]` as a little-endian `u16` for every byte of
/// `src` (`dst` holds two bytes per source byte). Consecutive runs of `block`
/// source bytes belong to one channel, the channels cycling 0, 1, 2 from the
/// start of `src` (the layout of a `[C, temporal, patch_h, patch_w]` patch
/// row, `block` being `PixelNorm::channel_block`).
pub(crate) fn write_u16(dst: &mut [u8], src: &[u8], block: usize, tables: &[[u16; 256]; 3]) {
    debug_assert_eq!(dst.len(), src.len() * 2);
    for ((dst, src), table) in channel_blocks(dst, src, block, 2).zip(tables.iter().cycle()) {
        for (d, &v) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src) {
            *d = table[v as usize].to_le_bytes();
        }
    }
}

/// [`write_u16`] for four-byte words.
pub(crate) fn write_u32(dst: &mut [u8], src: &[u8], block: usize, tables: &[[u32; 256]; 3]) {
    debug_assert_eq!(dst.len(), src.len() * 4);
    for ((dst, src), table) in channel_blocks(dst, src, block, 4).zip(tables.iter().cycle()) {
        for (d, &v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src) {
            *d = table[v as usize].to_le_bytes();
        }
    }
}

/// [`write_u16`] for the `bfloat16` tables of `norm`: the vector formula
/// where it reproduces them, the table lookup elsewhere.
pub(crate) fn write_bf16(
    dst: &mut [u8],
    src: &[u8],
    block: usize,
    norm: &PixelNorm,
    tables: &[[u16; 256]; 3],
) {
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    if let Some(formula) = Bf16Formula::reproducing(norm, tables) {
        debug_assert_eq!(dst.len(), src.len() * 2);
        for ((dst, src), channel) in channel_blocks(dst, src, block, 2).zip((0..3).cycle()) {
            formula.write(dst, src, channel);
        }
        return;
    }
    let _ = norm;
    write_u16(dst, src, block, tables);
}

/// [`write_u32`] for the `f32` tables of `norm`: the vector formula where it
/// reproduces them, the table lookup elsewhere.
pub(crate) fn write_f32(
    dst: &mut [u8],
    src: &[u8],
    block: usize,
    norm: &PixelNorm,
    tables: &[[u32; 256]; 3],
) {
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    if let Some(formula) = F32Formula::reproducing(norm, tables) {
        debug_assert_eq!(dst.len(), src.len() * 4);
        for ((dst, src), channel) in channel_blocks(dst, src, block, 4).zip((0..3).cycle()) {
            formula.write(dst, src, channel);
        }
        return;
    }
    let _ = norm;
    write_u32(dst, src, block, tables);
}

/// Converts one 256-entry `f32` channel table into `bfloat16` bits, vectorized
/// on x86-64 AVX2.
#[cfg_attr(
    target_arch = "x86_64",
    multiversion::multiversion(targets("x86_64+avx2"))
)]
fn write_bf16_table_channel(dst: &mut [u16; 256], src: &[f32; 256]) {
    for (d, &v) in dst.iter_mut().zip(src) {
        *d = f32_to_bf16_bits(v);
    }
}

#[cfg(test)]
pub(crate) mod twin14_probe {
    #[cfg(target_arch = "x86_64")]
    use std::cell::Cell;

    #[cfg(target_arch = "x86_64")]
    thread_local! {
        static CALLS: Cell<usize> = const { Cell::new(0) };
    }

    #[cfg(target_arch = "x86_64")]
    pub(super) fn record() {
        CALLS.with(|c| c.set(c.get() + 1));
    }

    pub(crate) fn count() -> usize {
        #[cfg(target_arch = "x86_64")]
        {
            CALLS.with(Cell::get)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            0
        }
    }
}

/// The converter of one normalization to one wire dtype, decided once per
/// image for the one-pass writers (the patch layout and the normalization
/// together): the vector formula where it reproduces the tables, the tables
/// otherwise. `None` for the `uint8` wire, which has nothing to convert.
#[derive(Debug)]
pub(crate) enum WireWriter {
    Half {
        tables: Box<[[u16; 256]; 3]>,
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        formula: Option<Bf16Formula>,
    },
    Single {
        tables: Box<[[u32; 256]; 3]>,
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        formula: Option<F32Formula>,
    },
}

impl WireWriter {
    pub(crate) fn new(norm: &PixelNorm, dtype: EncoderDtype) -> Option<Self> {
        match dtype {
            EncoderDtype::Uint8 => None,
            EncoderDtype::Float32 => {
                let tables = Box::new(norm.table_f32().map(|channel| channel.map(f32::to_bits)));
                Some(Self::Single {
                    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
                    formula: F32Formula::reproducing(norm, &tables),
                    tables,
                })
            }
            EncoderDtype::BFloat16 => {
                let tables = Box::new(
                    norm.table_f32()
                        .map(|channel| channel.map(f32_to_bf16_bits)),
                );
                Some(Self::Half {
                    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
                    formula: Bf16Formula::reproducing(norm, &tables),
                    tables,
                })
            }
            EncoderDtype::Float16 => Some(Self::Half {
                tables: Box::new(norm.table_f32().map(|channel| channel.map(f32_to_f16_bits))),
                // The half-up rounding of the vector formula is the
                // bfloat16's; float16 takes the tables.
                #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
                formula: None,
            }),
        }
    }

    /// The writer of `table` narrowed to `dtype`, through the tables alone:
    /// for values no [`PixelNorm`] describes.
    pub(crate) fn of_table(table: &[[f32; 256]; 3], dtype: EncoderDtype) -> Option<Self> {
        let half = |convert: fn(f32) -> u16| Self::Half {
            tables: Box::new(table.map(|channel| channel.map(convert))),
            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
            formula: None,
        };
        match dtype {
            EncoderDtype::Uint8 => None,
            EncoderDtype::Float32 => Some(Self::Single {
                tables: Box::new(table.map(|channel| channel.map(f32::to_bits))),
                #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
                formula: None,
            }),
            EncoderDtype::BFloat16 => Some(half(f32_to_bf16_bits)),
            EncoderDtype::Float16 => Some(half(f32_to_f16_bits)),
        }
    }

    /// Bytes per written element.
    pub(crate) fn element_size(&self) -> usize {
        match self {
            Self::Half { .. } => 2,
            Self::Single { .. } => 4,
        }
    }

    /// Writes one channel's run: `src.len()` pixel bytes of `channel` as
    /// `dst` (`element_size()` bytes each).
    #[inline(always)]
    pub(crate) fn write_run(&self, dst: &mut [u8], src: &[u8], channel: usize) {
        debug_assert_eq!(dst.len(), src.len() * self.element_size());
        match self {
            Self::Half { tables, .. } => {
                #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
                if let Self::Half {
                    formula: Some(formula),
                    ..
                } = self
                {
                    formula.write(dst, src, channel);
                    return;
                }
                let table = &tables[channel];
                for (d, &v) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src) {
                    *d = table[v as usize].to_le_bytes();
                }
            }
            Self::Single { tables, .. } => {
                #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
                if let Self::Single {
                    formula: Some(formula),
                    ..
                } = self
                {
                    formula.write(dst, src, channel);
                    return;
                }
                let table = &tables[channel];
                for (d, &v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src) {
                    *d = table[v as usize].to_le_bytes();
                }
            }
        }
    }

    /// Maximum per-image wire byte size for the fused patch-14 temporal-2
    /// `bfloat16` twin writer (`16 MiB`).
    ///
    /// Core-pinned 9-pair wall-time sweeps on a 32 MiB/CCX L3 host
    /// (`glm53_flash` and `qwen_vl`, 1..=48 MiB wires plus 4K) show the twin
    /// writer winning by 6.8..12.7% through 32 MiB (still winning by >1%
    /// beyond the copy control at 32 MiB: -9.49% / -10.47%) and losing its
    /// win by 48 MiB (-1.23%, control +1.17%) and at 4K (+0.74..+4.8%) once
    /// dual unaligned 392 B-strided write streams spill L3. Halving the
    /// largest winning size (32 MiB) places the bound well inside the winning
    /// side at 16 MiB so small and 1K images take the fused road while large
    /// images stay on the streaming copy path.
    pub(crate) const BF16_AFFINE_TWIN_MAX_WIRE_BYTES: usize = 16 << 20;

    /// Whether [`Self::write_run_twin`] takes the fused two-copy `bfloat16`
    /// affine vector writer instead of writing once and copying.
    #[inline]
    #[cfg_attr(
        not(target_arch = "x86_64"),
        expect(
            clippy::unused_self,
            reason = "fused bfloat16 twin writer is x86-64 only"
        )
    )]
    pub(crate) fn has_bf16_affine_twin(&self) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            matches!(
                self,
                Self::Half {
                    formula: Some(formula),
                    ..
                } if formula.uses_affine()
            )
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    /// Whether one image's wire (`patch`, `temporal`, `wire_bytes`) takes the
    /// fused patch-14 temporal-2 `bfloat16` twin road.
    #[inline]
    pub(crate) fn uses_bf16_affine_twin(
        &self,
        patch: usize,
        temporal: usize,
        wire_bytes: usize,
    ) -> bool {
        patch == 14
            && temporal == 2
            && wire_bytes <= Self::BF16_AFFINE_TWIN_MAX_WIRE_BYTES
            && self.has_bf16_affine_twin()
    }

    /// Writes one channel's run into two identical temporal destinations
    /// (`dst0` and `dst1`, each `src.len() * element_size()` bytes).
    #[inline(always)]
    pub(crate) fn write_run_twin(
        &self,
        dst0: &mut [u8],
        dst1: &mut [u8],
        src: &[u8],
        channel: usize,
    ) {
        debug_assert_eq!(dst0.len(), src.len() * self.element_size());
        debug_assert_eq!(dst1.len(), src.len() * self.element_size());
        #[cfg(target_arch = "x86_64")]
        if let Self::Half {
            formula: Some(formula),
            ..
        } = self
        {
            if formula.write_twin(dst0, dst1, src, channel) {
                return;
            }
        }
        self.write_run(dst0, src, channel);
        dst1.copy_from_slice(dst0);
    }

    /// [`Self::write_run`] for one channel of interleaved RGB pixels: the
    /// `channel` byte of every pixel as `dst`, through the tables (the vector
    /// formula for a strided source is [`Self::write_patches`]).
    pub(crate) fn write_channel(&self, dst: &mut [u8], pixels: &[[u8; 3]], channel: usize) {
        debug_assert_eq!(dst.len(), pixels.len() * self.element_size());
        match self {
            Self::Half { tables, .. } => {
                let table = &tables[channel];
                for (d, pixel) in dst.as_chunks_mut::<2>().0.iter_mut().zip(pixels) {
                    *d = table[usize::from(pixel[channel])].to_le_bytes();
                }
            }
            Self::Single { tables, .. } => {
                let table = &tables[channel];
                for (d, pixel) in dst.as_chunks_mut::<4>().0.iter_mut().zip(pixels) {
                    *d = table[usize::from(pixel[channel])].to_le_bytes();
                }
            }
        }
    }

    /// Populates a caller-owned 16-bit wire table in place from an `f32`
    /// channel `table` for `BFloat16` or `Float16`, avoiding heap allocation
    /// and a by-value stack copy. Returns `false` for any other dtype.
    #[inline]
    pub(crate) fn fill_u16_table(
        out: &mut [[u16; 256]; 3],
        table: &[[f32; 256]; 3],
        dtype: EncoderDtype,
    ) -> bool {
        match dtype {
            EncoderDtype::BFloat16 => {
                for (dst_ch, src_ch) in out.iter_mut().zip(table) {
                    write_bf16_table_channel(dst_ch, src_ch);
                }
            }
            EncoderDtype::Float16 => {
                for (dst_ch, src_ch) in out.iter_mut().zip(table) {
                    for (d, &v) in dst_ch.iter_mut().zip(src_ch) {
                        *d = f32_to_f16_bits(v);
                    }
                }
            }
            EncoderDtype::Float32 | EncoderDtype::Uint8 => return false,
        }
        true
    }

    /// Writes all three channels of interleaved RGB `pixels` as three
    /// contiguous 16-bit planes into `dst` through `tables`.
    pub(crate) fn write_u16_planes(dst: &mut [u8], pixels: &[[u8; 3]], tables: &[[u16; 256]; 3]) {
        let plane_bytes = pixels.len() * 2;
        debug_assert_eq!(dst.len(), 3 * plane_bytes);
        let (r_dst, rest) = dst.split_at_mut(plane_bytes);
        let (g_dst, b_dst) = rest.split_at_mut(plane_bytes);
        let [red, green, blue] = tables;
        let (p_quads, p_tail) = pixels.as_chunks::<4>();
        let (r_quads, r_tail) = r_dst.as_chunks_mut::<8>();
        let (g_quads, g_tail) = g_dst.as_chunks_mut::<8>();
        let (b_quads, b_tail) = b_dst.as_chunks_mut::<8>();
        for (((p, r), g), b) in p_quads.iter().zip(r_quads).zip(g_quads).zip(b_quads) {
            let rv = u64::from(red[usize::from(p[0][0])])
                | (u64::from(red[usize::from(p[1][0])]) << 16)
                | (u64::from(red[usize::from(p[2][0])]) << 32)
                | (u64::from(red[usize::from(p[3][0])]) << 48);
            *r = rv.to_le_bytes();
            let gv = u64::from(green[usize::from(p[0][1])])
                | (u64::from(green[usize::from(p[1][1])]) << 16)
                | (u64::from(green[usize::from(p[2][1])]) << 32)
                | (u64::from(green[usize::from(p[3][1])]) << 48);
            *g = gv.to_le_bytes();
            let bv = u64::from(blue[usize::from(p[0][2])])
                | (u64::from(blue[usize::from(p[1][2])]) << 16)
                | (u64::from(blue[usize::from(p[2][2])]) << 32)
                | (u64::from(blue[usize::from(p[3][2])]) << 48);
            *b = bv.to_le_bytes();
        }
        let (r_words, _) = r_tail.as_chunks_mut::<2>();
        let (g_words, _) = g_tail.as_chunks_mut::<2>();
        let (b_words, _) = b_tail.as_chunks_mut::<2>();
        for (((pixel, r), g), b) in p_tail.iter().zip(r_words).zip(g_words).zip(b_words) {
            *r = red[usize::from(pixel[0])].to_le_bytes();
            *g = green[usize::from(pixel[1])].to_le_bytes();
            *b = blue[usize::from(pixel[2])].to_le_bytes();
        }
    }

    /// Writes all three channels of interleaved RGB `pixels` as three
    /// contiguous planes into `dst` directly from an `f32` channel `table`,
    /// converting each pixel into `dtype` without allocating or populating a
    /// 768-entry wire table. Returns `false` for `uint8`.
    pub(crate) fn write_planes_from_table(
        dst: &mut [u8],
        pixels: &[[u8; 3]],
        table: &[[f32; 256]; 3],
        dtype: EncoderDtype,
    ) -> bool {
        let plane_bytes = pixels.len() * dtype.element_size();
        debug_assert_eq!(dst.len(), 3 * plane_bytes);
        let [red, green, blue] = table;
        let (r_dst, rest) = dst.split_at_mut(plane_bytes);
        let (g_dst, b_dst) = rest.split_at_mut(plane_bytes);
        match dtype {
            EncoderDtype::Uint8 => return false,
            EncoderDtype::Float32 => {
                let (r_words, _) = r_dst.as_chunks_mut::<4>();
                let (g_words, _) = g_dst.as_chunks_mut::<4>();
                let (b_words, _) = b_dst.as_chunks_mut::<4>();
                for (((pixel, r), g), b) in pixels.iter().zip(r_words).zip(g_words).zip(b_words) {
                    *r = red[usize::from(pixel[0])].to_le_bytes();
                    *g = green[usize::from(pixel[1])].to_le_bytes();
                    *b = blue[usize::from(pixel[2])].to_le_bytes();
                }
            }
            EncoderDtype::BFloat16 => {
                let (r_words, _) = r_dst.as_chunks_mut::<2>();
                let (g_words, _) = g_dst.as_chunks_mut::<2>();
                let (b_words, _) = b_dst.as_chunks_mut::<2>();
                for (((pixel, r), g), b) in pixels.iter().zip(r_words).zip(g_words).zip(b_words) {
                    *r = f32_to_bf16_bits(red[usize::from(pixel[0])]).to_le_bytes();
                    *g = f32_to_bf16_bits(green[usize::from(pixel[1])]).to_le_bytes();
                    *b = f32_to_bf16_bits(blue[usize::from(pixel[2])]).to_le_bytes();
                }
            }
            EncoderDtype::Float16 => {
                let (r_words, _) = r_dst.as_chunks_mut::<2>();
                let (g_words, _) = g_dst.as_chunks_mut::<2>();
                let (b_words, _) = b_dst.as_chunks_mut::<2>();
                for (((pixel, r), g), b) in pixels.iter().zip(r_words).zip(g_words).zip(b_words) {
                    *r = f32_to_f16_bits(red[usize::from(pixel[0])]).to_le_bytes();
                    *g = f32_to_f16_bits(green[usize::from(pixel[1])]).to_le_bytes();
                    *b = f32_to_f16_bits(blue[usize::from(pixel[2])]).to_le_bytes();
                }
            }
        }
        true
    }

    /// [`Self::new`] for a caller that wants [`Self::write_patches`] alone:
    /// `None` where that would write nothing, said before a table is built
    /// where the dtype, the target or the core decides it.
    pub(crate) fn for_patches(norm: &PixelNorm, dtype: EncoderDtype) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        if dtype == EncoderDtype::BFloat16 && vector::detected() {
            return Self::new(norm, dtype).filter(|writer| {
                matches!(
                    writer,
                    Self::Half {
                        formula: Some(_),
                        ..
                    }
                )
            });
        }
        let _ = (norm, dtype);
        None
    }

    /// Writes the patches of `layout` over `rgb`, the image's interleaved RGB
    /// bytes, as `dst` (two bytes per cell, in the order [`PatchGrid`] names)
    /// with the vector formula, and says whether it did: a byte takes its
    /// channel's word, a cell beyond the image the word of a zero byte.
    /// `false`, with `dst` as it was, where this writer holds no formula for
    /// a patch layout; its caller then walks the patches through the tables.
    pub(crate) fn write_patches(&self, dst: &mut [u8], rgb: &[u8], layout: &PatchGrid) -> bool {
        debug_assert_eq!(Some(rgb.len()), layout.image_bytes());
        debug_assert_eq!(
            Some(dst.len()),
            layout
                .cells()
                .and_then(|cells| cells.checked_mul(self.element_size()))
        );
        #[cfg(target_arch = "x86_64")]
        if let Self::Half {
            tables,
            formula: Some(formula),
        } = self
        {
            let pad = [0, 1, 2].map(|channel: usize| tables[channel][0].to_le_bytes());
            formula.write_patches(dst, rgb, layout, pad);
            return true;
        }
        false
    }
}

/// Strip writer converting a contiguous channel run of pixel bytes into wire bytes.
pub(crate) trait StripWriter: Sync {
    fn element_size(&self) -> usize;
    fn write_run(&self, dst: &mut [u8], src: &[u8], channel: usize);
}

impl StripWriter for WireWriter {
    #[inline(always)]
    fn element_size(&self) -> usize {
        WireWriter::element_size(self)
    }

    #[inline(always)]
    fn write_run(&self, dst: &mut [u8], src: &[u8], channel: usize) {
        WireWriter::write_run(self, dst, src, channel);
    }
}

impl StripWriter for F16Formula {
    #[inline(always)]
    fn element_size(&self) -> usize {
        2
    }

    #[inline(always)]
    fn write_run(&self, dst: &mut [u8], src: &[u8], channel: usize) {
        F16Formula::write_run(*self, dst, src, channel);
    }
}

/// Plain `Copy` validated `float16` formula decided once when a processor resolves its `PixelNorm`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct F16FormulaVerdict(Option<F16Formula>);

impl F16FormulaVerdict {
    /// Validates `norm` once at processor construction.
    #[inline]
    pub(crate) fn for_norm(norm: &PixelNorm) -> Self {
        Self(F16Formula::for_norm(norm))
    }

    /// Returns the validated `float16` formula decided at construction, if any.
    #[inline]
    pub(crate) fn formula(self) -> Option<F16Formula> {
        self.0
    }
}

/// Placeholder when the runtime AVX2+F16C `float16` strip writer is disabled.
#[cfg(not(all(
    target_arch = "x86_64",
    not(all(target_feature = "avx2", target_feature = "f16c"))
)))]
#[derive(Debug, Clone, Copy)]
pub(crate) enum F16Formula {}

#[cfg(not(all(
    target_arch = "x86_64",
    not(all(target_feature = "avx2", target_feature = "f16c"))
)))]
impl F16Formula {
    #[inline]
    pub(crate) fn for_norm(_: &PixelNorm) -> Option<Self> {
        #[cfg(test)]
        tests::f16_formula_probe::record_for_norm();
        None
    }

    #[inline]
    pub(crate) fn reproducing(_: &PixelNorm, _: &[[[u8; 2]; 256]; 3]) -> Option<Self> {
        #[cfg(test)]
        tests::f16_formula_probe::record_for_norm();
        None
    }

    #[inline(always)]
    pub(crate) fn write_run(self, _: &mut [u8], _: &[u8], _: usize) {
        match self {}
    }

    #[inline(always)]
    pub(crate) fn write_patches(self, _: &mut [u8], _: &[u8], _: &PatchGrid, _: [[u8; 2]; 3]) {
        match self {}
    }
}

/// The `bfloat16` words of a byte-to-value table written straight from
/// interleaved pixels by the vector formula, for whole patches. It is made
/// only where the formula gives the table's narrowed word for every byte of
/// every channel, on x86-64 with AVX2, so what it writes is the tables'
/// words; elsewhere none is made.
#[cfg(target_arch = "x86_64")]
#[derive(Clone)]
pub(crate) struct PatchFormula {
    formula: Bf16Formula,
    /// Each channel's word for a padding cell, the word of byte 0.
    pad: [[u8; 2]; 3],
}

/// See the x86-64 form: no target but x86-64 makes one.
#[cfg(not(target_arch = "x86_64"))]
#[derive(Clone, Debug)]
pub(crate) enum PatchFormula {}

#[cfg(target_arch = "x86_64")]
impl std::fmt::Debug for PatchFormula {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PatchFormula").finish_non_exhaustive()
    }
}

impl PatchFormula {
    /// The formula of `norm`, if it reproduces `table` narrowed to
    /// `bfloat16` for all 768 bytes. A check of every entry: made once, where
    /// the table is made.
    pub(crate) fn of_table(table: &[[f32; 256]; 3], norm: &PixelNorm) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        {
            let tables = table.map(|channel| channel.map(f32_to_bf16_bits));
            let formula = Bf16Formula::reproducing(norm, &tables)?;
            let pad = [0, 1, 2].map(|channel: usize| tables[channel][0].to_le_bytes());
            Some(Self { formula, pad })
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (table, norm);
            None
        }
    }

    /// Writes `rgb`'s patches of `layout` into `dst`, two bytes a cell.
    pub(crate) fn write(&self, dst: &mut [u8], rgb: &[u8], layout: &PatchGrid) {
        debug_assert_eq!(Some(rgb.len()), layout.image_bytes());
        debug_assert_eq!(
            Some(dst.len()),
            layout.cells().and_then(|cells| cells.checked_mul(2))
        );
        #[cfg(target_arch = "x86_64")]
        self.formula.write_patches(dst, rgb, layout, self.pad);
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (dst, rgb, layout);
            match *self {}
        }
    }

    /// Writes all three channels of interleaved RGB `rgb` as three contiguous
    /// `bfloat16` planes into `dst`, two bytes per pixel per channel.
    pub(crate) fn write_planes(&self, dst: &mut [u8], rgb: &[u8]) {
        debug_assert_eq!(rgb.len() % 3, 0);
        debug_assert_eq!(dst.len(), rgb.len() * 2);
        #[cfg(target_arch = "x86_64")]
        self.formula.write_planes(dst, rgb);
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (dst, rgb);
            match *self {}
        }
    }
}

/// A grid of `[3, patch, patch]` patches laid over an image of interleaved
/// RGB bytes. On the wire the patches run row by row of the grid, each as its
/// three channels, each channel as its `patch` rows of `patch` cells; a cell
/// beyond the image is padding.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PatchGrid {
    /// Width and height of the image, in pixels.
    pub(crate) image: (usize, usize),
    /// Patches across and down.
    pub(crate) grid: (usize, usize),
    /// Side of a patch, in pixels.
    pub(crate) patch: usize,
}

impl PatchGrid {
    /// The cells of the grid: three channels of `patch` by `patch` cells per
    /// patch. `None` where the count overflows `usize`, which no buffer's
    /// length can then equal.
    fn cells(&self) -> Option<usize> {
        [self.grid.1, 3, self.patch, self.patch]
            .into_iter()
            .try_fold(self.grid.0, usize::checked_mul)
    }

    /// The image's bytes, three a pixel: `None` where they overflow `usize`.
    fn image_bytes(&self) -> Option<usize> {
        self.image.0.checked_mul(self.image.1)?.checked_mul(3)
    }

    /// Walks the patches in wire order over `dst`, `N` bytes per cell (`pad` word width), a
    /// row of pixels at a time. `run(cells, pixels)` is called once for
    /// every row of a patch that lies on the image: `cells[channel]` are the
    /// row's cells on the image in the patch's block of that channel, and
    /// `pixels` the image from the row's first pixel on, at most one image
    /// row of bytes, so it runs past the cells wherever the image does. The
    /// cells beyond the image take `pad[channel]`. One call takes a row's
    /// three blocks, so its pixels are read once, not once a channel.
    ///
    /// The rows and their pixels come from chunk iterators, not from an
    /// index computed per row: a patch row is a dozen cells, and its bounds
    /// checks would cost what its cells cost.
    ///
    /// # Panics
    ///
    /// Where `rgb` is not the image's bytes or `dst` not the grid's cells,
    /// a count of either that overflows `usize` included.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn rows<const N: usize>(
        &self,
        dst: &mut [u8],
        rgb: &[u8],
        pad: [[u8; N]; 3],
        mut run: impl FnMut([&mut [u8]; 3], &[u8]),
    ) {
        let (image_w, image_h) = self.image;
        let (grid_w, grid_h) = self.grid;
        let patch = self.patch;
        // The walk's one length check, once an image: over other lengths the
        // chunk iterators below would end early and leave cells of `dst` as
        // they were, where an index per row would stop the request. Both
        // counts are checked products, so a layout whose count overflows
        // stops here; past it, a patch's bytes are at most `dst`'s, and a
        // pixel's offset is taken only on the image, below `rgb`'s.
        assert!(
            Some(rgb.len()) == self.image_bytes()
                && Some(dst.len()) == self.cells().and_then(|cells| cells.checked_mul(N)),
            "a patch grid over slices of other lengths than its layout's"
        );
        // No cells: a side of the grid or of a patch is zero.
        if dst.is_empty() {
            return;
        }
        // An image of no rows takes no pixel, whatever its width.
        let stride = image_w.saturating_mul(3).max(1);
        let row_bytes = patch * N;
        let block_bytes = patch * row_bytes;
        let mut patches = dst.chunks_exact_mut(3 * block_bytes);
        for top in (0..grid_h).map(|row| row * patch) {
            for left in (0..grid_w).map(|column| column * patch) {
                let Some(cells) = patches.next() else {
                    return;
                };
                let inside = image_w.saturating_sub(left).min(patch);
                let rows_inside = if inside > 0 {
                    image_h.saturating_sub(top).min(patch)
                } else {
                    0
                };
                // The image from the patch's first pixel on: a row of the
                // patch starts every `stride` bytes of it.
                let pixels = if rows_inside > 0 {
                    &rgb[(top * image_w + left) * 3..]
                } else {
                    &[]
                };
                // The three channel blocks, each cut to its rows on the image;
                // the rows below take the pad.
                let (red, rest) = cells.split_at_mut(block_bytes);
                let (green, blue) = rest.split_at_mut(block_bytes);
                let [red, green, blue] = padded([red, green, blue], rows_inside * row_bytes, pad);
                let rows = red
                    .chunks_exact_mut(row_bytes)
                    .zip(green.chunks_exact_mut(row_bytes))
                    .zip(blue.chunks_exact_mut(row_bytes));
                for (((red, green), blue), line) in rows.zip(pixels.chunks(stride)) {
                    run(padded([red, green, blue], inside * N, pad), line);
                }
            }
        }
    }
}

/// The first `len` bytes of each channel's `blocks`, the cells after them
/// filled with that channel's `pad`: the cut [`PatchGrid::rows`] makes of a
/// patch's blocks at the image's bottom edge and of a patch row's at its
/// right edge.
#[cfg(target_arch = "x86_64")]
#[inline]
fn padded<const N: usize>(
    mut blocks: [&mut [u8]; 3],
    len: usize,
    pad: [[u8; N]; 3],
) -> [&mut [u8]; 3] {
    for (block, pad) in blocks.iter_mut().zip(&pad) {
        let (kept, beyond) = std::mem::take(block).split_at_mut(len);
        beyond.as_chunks_mut::<N>().0.fill(*pad);
        *block = kept;
    }
    blocks
}

/// Verified `f32` patch-wire formula using 4-byte broadcast arithmetic.
#[cfg(target_arch = "x86_64")]
#[derive(Debug)]
pub(crate) struct F32PatchFormula {
    slope: [f32; 3],
    intercept: [f32; 3],
    pad: [[u8; 4]; 3],
}

/// Uninhabited off x86-64: no non-x86 target can construct a broadcast formula.
#[cfg(not(target_arch = "x86_64"))]
#[derive(Debug)]
pub(crate) enum F32PatchFormula {}

impl F32PatchFormula {
    /// Builds a formula when every byte of every channel matches `levels`.
    pub(crate) fn reproducing(
        mean: [f64; 3],
        std: [f64; 3],
        levels: &[[[u8; 4]; 256]; 3],
    ) -> Option<Self> {
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (mean, std, levels);
        #[cfg(target_arch = "x86_64")]
        if avx2::detected() {
            let formula = Self {
                slope: std::array::from_fn(|c| (2.0_f64.powi(-30) / std[c]) as f32),
                intercept: std::array::from_fn(|c| (-mean[c] / std[c]) as f32),
                pad: std::array::from_fn(|c| levels[c][0]),
            };
            let (input, mut out): ([u8; 256], _) = (std::array::from_fn(|i| i as u8), [0u8; 1024]);
            let ok = (0..3).all(|c| {
                formula.write_run(&mut out, &input, c);
                out.as_chunks::<4>().0 == levels[c]
            });
            return ok.then_some(formula);
        }
        None
    }

    /// Converts contiguous byte run `src` for `channel` into `f32` bytes.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub(crate) fn write_run(&self, dst: &mut [u8], src: &[u8], channel: usize) {
        debug_assert_eq!(dst.len(), src.len() * 4, "f32 run length mismatch");
        avx2::write_f32_broadcast_run(dst, src, self.slope[channel], self.intercept[channel]);
    }

    /// Writes `layout`'s patches from interleaved RGB `rgb` as `f32` bytes.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub(crate) fn write_patches(&self, dst: &mut [u8], rgb: &[u8], layout: &PatchGrid) {
        avx2::write_f32_broadcast_patches(dst, rgb, layout, self.pad, (self.slope, self.intercept));
    }

    /// Unreachable off x86-64 (`Self` is uninhabited).
    #[cfg(not(target_arch = "x86_64"))]
    pub(crate) fn write_patches(&self, _: &mut [u8], _: &[u8], _: &PatchGrid) {
        match *self {}
    }
}

/// The arithmetic of a reference processor that rescales and normalizes in
/// `bfloat16`, rounding after every step: `byte * factor`, `- mean[c]`,
/// `/ std[c]`. [`PixelNorm`] fuses the three and rounds once, in `f32`, which
/// is a neighbouring `bfloat16` for many bytes (half of them at a mean and
/// std of 0.5), so such a processor's floats of every dtype are cut from
/// [`Self::table_f32`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Bf16Steps {
    /// Multiplies the byte, as an `f32` scalar.
    pub(crate) factor: f32,
    /// Subtracted next, per channel, as its nearest `bfloat16`.
    pub(crate) mean: [f32; 3],
    /// Divides last, per channel, as its nearest `bfloat16`.
    pub(crate) std: [f32; 3],
}

impl Bf16Steps {
    /// The value each byte maps to, per channel: a `bfloat16` held in an
    /// `f32`.
    pub(crate) fn table_f32(&self) -> [[f32; 256]; 3] {
        let channel = |mean: f32, std: f32| -> [f32; 256] {
            std::array::from_fn(|value| {
                to_bf16(to_bf16(to_bf16(value as f32 * self.factor) - mean) / std)
            })
        };
        let mean = self.mean.map(to_bf16);
        let std = self.std.map(to_bf16);
        let mut table = [channel(mean[0], std[0]); 3];
        for later in 1..3 {
            // A channel of the first one's mean and std has its values.
            if (mean[later].to_bits(), std[later].to_bits())
                != (mean[0].to_bits(), std[0].to_bits())
            {
                table[later] = channel(mean[later], std[later]);
            }
        }
        table
    }
}

/// `value` rounded to the nearest `bfloat16` (ties to even), still an `f32`.
fn to_bf16(value: f32) -> f32 {
    f32::from_bits(u32::from(f32_to_bf16_bits(value)) << 16)
}

/// [`WireWriter`] for [`Bf16Steps`]: on x86-64 the vector formula where it
/// reproduces the steps' values, else (and on every other target) the tables
/// of those values in the wire's dtype.
pub(crate) enum StepsWriter {
    Tables(WireWriter),
    #[cfg(target_arch = "x86_64")]
    Formula(StepsFormula),
}

impl StepsWriter {
    /// `None` for the `uint8` wire, as [`WireWriter::new`].
    pub(crate) fn new(steps: &Bf16Steps, dtype: EncoderDtype) -> Option<Self> {
        let table = steps.table_f32();
        #[cfg(target_arch = "x86_64")]
        if let Some(formula) = StepsFormula::reproducing(steps, &table, dtype) {
            return Some(Self::Formula(formula));
        }
        WireWriter::of_table(&table, dtype).map(Self::Tables)
    }

    /// Bytes per written element.
    pub(crate) fn element_size(&self) -> usize {
        match self {
            Self::Tables(tables) => tables.element_size(),
            #[cfg(target_arch = "x86_64")]
            Self::Formula(formula) => formula.element_size(),
        }
    }

    /// [`WireWriter::write_run`] with the steps' values.
    #[inline(always)]
    pub(crate) fn write_run(&self, dst: &mut [u8], src: &[u8], channel: usize) {
        debug_assert_eq!(dst.len(), src.len() * self.element_size());
        match self {
            Self::Tables(tables) => tables.write_run(dst, src, channel),
            #[cfg(target_arch = "x86_64")]
            Self::Formula(formula) => formula.write(dst, src, channel),
        }
    }

    /// The direct stepped `bfloat16` patch writer where this writer carries a
    /// reproducing x86-64 AVX2 `bfloat16` formula, or `None` for `float16`,
    /// `float32`, non-x86, and hosts without AVX2.
    #[inline]
    #[cfg_attr(
        not(target_arch = "x86_64"),
        expect(
            clippy::unused_self,
            reason = "only the x86-64 formula arm reads the writer"
        )
    )]
    pub(crate) fn patch_writer(&self) -> Option<StepsPatchWriter<'_>> {
        #[cfg(target_arch = "x86_64")]
        if let Self::Formula(formula) = self {
            if !formula.single {
                return Some(StepsPatchWriter { formula });
            }
        }
        None
    }

    /// The direct stepped `float32` patch writer where this writer carries a
    /// reproducing x86-64 AVX2 `float32` formula, or `None` otherwise.
    #[inline]
    #[cfg_attr(
        not(target_arch = "x86_64"),
        expect(
            clippy::unused_self,
            reason = "only the x86-64 formula arm reads the writer"
        )
    )]
    pub(crate) fn f32_patch_writer(&self) -> Option<StepsF32PatchWriter<'_>> {
        #[cfg(target_arch = "x86_64")]
        if let Self::Formula(formula) = self {
            if formula.single {
                return Some(StepsF32PatchWriter { formula });
            }
        }
        None
    }
}

/// An infallible stepped `float32` patch writer returned by
/// [`StepsWriter::f32_patch_writer`] when a reproducing x86-64 AVX2 formula holds.
#[derive(Clone, Copy)]
pub(crate) struct StepsF32PatchWriter<'a> {
    #[cfg(target_arch = "x86_64")]
    formula: &'a StepsFormula,
    #[cfg(not(target_arch = "x86_64"))]
    _never: std::convert::Infallible,
    #[cfg(not(target_arch = "x86_64"))]
    _marker: std::marker::PhantomData<&'a ()>,
}

impl StepsF32PatchWriter<'_> {
    /// Gathers interleaved RGB pixels directly into `[grid, 3, patch, patch]`
    /// `float32` planes without an intermediate split buffer, filling margins
    /// beyond `layout.image` with each channel's zero-byte word.
    pub(crate) fn write_patches(self, dst: &mut [u8], rgb: &[u8], layout: &PatchGrid) {
        debug_assert_eq!(Some(rgb.len()), layout.image_bytes());
        debug_assert_eq!(
            Some(dst.len()),
            layout.cells().and_then(|cells| cells.checked_mul(4))
        );
        #[cfg(target_arch = "x86_64")]
        self.formula.write_f32_patches(dst, rgb, layout);
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (dst, rgb, layout);
            match self._never {}
        }
    }
}

/// An infallible stepped `bfloat16` patch writer returned by
/// [`StepsWriter::patch_writer`] when a reproducing x86-64 AVX2 formula holds.
#[derive(Clone, Copy)]
pub(crate) struct StepsPatchWriter<'a> {
    #[cfg(target_arch = "x86_64")]
    formula: &'a StepsFormula,
    #[cfg(not(target_arch = "x86_64"))]
    _never: std::convert::Infallible,
    #[cfg(not(target_arch = "x86_64"))]
    _marker: std::marker::PhantomData<&'a ()>,
}

impl StepsPatchWriter<'_> {
    /// Gathers interleaved RGB pixels directly into `[grid, 3, patch, patch]`
    /// `bfloat16` planes without an intermediate split buffer, filling margins
    /// beyond `layout.image` with each channel's zero-byte word.
    pub(crate) fn write_patches(self, dst: &mut [u8], rgb: &[u8], layout: &PatchGrid) {
        debug_assert_eq!(Some(rgb.len()), layout.image_bytes());
        debug_assert_eq!(
            Some(dst.len()),
            layout.cells().and_then(|cells| cells.checked_mul(2))
        );
        #[cfg(target_arch = "x86_64")]
        self.formula.write_patches(dst, rgb, layout);
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (dst, rgb, layout);
            match self._never {}
        }
    }
}

/// The vector formula of [`Bf16Steps`]: `r(r(byte * (factor / std)) - mean /
/// std)`, `r` rounding to `bfloat16` half-up on the bit pattern. Where the
/// std is a power of two the division commutes with every rounding and the
/// three steps collapse to these two. Neither that nor the absence of a tie
/// is assumed: the formula is used only after it has written the table's 768
/// values, checked with the code that writes.
#[cfg(target_arch = "x86_64")]
pub(crate) struct StepsFormula {
    factor: [f32; 3],
    mean: [f32; 3],
    /// Each channel's `bfloat16` word for a black (`0`) padding pixel.
    pad: [[u8; 2]; 3],
    /// `f32` words (each `bfloat16` widened) rather than `bfloat16` words.
    single: bool,
}

#[cfg(target_arch = "x86_64")]
impl StepsFormula {
    /// The formula for `steps` in `dtype`, if it reproduces `table` for every
    /// byte of every channel.
    fn reproducing(
        steps: &Bf16Steps,
        table: &[[f32; 256]; 3],
        dtype: EncoderDtype,
    ) -> Option<Self> {
        let single = match dtype {
            EncoderDtype::BFloat16 => false,
            EncoderDtype::Float32 => true,
            // A `float16` word is not the `bfloat16`'s bits: the tables
            // write it.
            EncoderDtype::Float16 | EncoderDtype::Uint8 => return None,
        };
        if !avx2::detected() {
            return None;
        }
        let std = steps.std.map(to_bf16);
        let pad = [0, 1, 2].map(|ch| ((table[ch][0].to_bits() >> 16) as u16).to_le_bytes());
        let formula = Self {
            factor: std.map(|std| steps.factor / std),
            mean: std::array::from_fn(|channel| to_bf16(steps.mean[channel]) / std[channel]),
            pad,
            single,
        };
        let input: [u8; 256] = std::array::from_fn(|value| value as u8);
        let mut output = [0u8; 1024];
        let output = &mut output[..input.len() * formula.element_size()];
        (0..3)
            .all(|channel| {
                formula.write(output, &input, channel);
                let values = table[channel].iter().map(|value| value.to_bits());
                // Words of a width the compiler knows: a slice of a width
                // chosen here compares through a library call per value.
                if single {
                    let (written, _) = output.as_chunks::<4>();
                    written
                        .iter()
                        .zip(values)
                        .all(|(written, value)| *written == value.to_le_bytes())
                } else {
                    // A `bfloat16` word is the high half of its `f32`.
                    let (written, _) = output.as_chunks::<2>();
                    written
                        .iter()
                        .zip(values)
                        .all(|(written, value)| *written == ((value >> 16) as u16).to_le_bytes())
                }
            })
            .then_some(formula)
    }

    /// Bytes per written element.
    fn element_size(&self) -> usize {
        if self.single {
            4
        } else {
            2
        }
    }

    /// Writes `channel`'s words for `src` into `dst`.
    fn write(&self, dst: &mut [u8], src: &[u8], channel: usize) {
        let (factor, mean) = (self.factor[channel], self.mean[channel]);
        if self.single {
            avx2::write_f32_steps(dst, src, factor, mean);
        } else {
            avx2::write_bf16_steps(dst, src, factor, mean);
        }
    }

    /// Writes `layout`'s patches over interleaved `rgb` into `dst` as
    /// `bfloat16` words through the stepped formula, filling margins with
    /// `self.pad`.
    fn write_patches(&self, dst: &mut [u8], rgb: &[u8], layout: &PatchGrid) {
        debug_assert!(!self.single);
        avx2::write_bf16_steps_patches(dst, rgb, layout, self.pad, self.factor, self.mean);
    }

    /// Writes `layout`'s patches over interleaved `rgb` into `dst` as `float32`
    /// words through the stepped formula, filling margins with `self.pad`.
    fn write_f32_patches(&self, dst: &mut [u8], rgb: &[u8], layout: &PatchGrid) {
        debug_assert!(self.single);
        avx2::write_f32_steps_patches(dst, rgb, layout, self.pad, self.factor, self.mean);
    }
}

/// `(dst, src)` per channel block: `block` source bytes and their `width`
/// bytes each of output.
fn channel_blocks<'a>(
    dst: &'a mut [u8],
    src: &'a [u8],
    block: usize,
    width: usize,
) -> impl Iterator<Item = (&'a mut [u8], &'a [u8])> {
    let block = block.max(1);
    dst.chunks_mut(block * width).zip(src.chunks(block))
}

/// The vector formula of a normalization: the constants per channel and the
/// check against the tables, shared by the two architectures' paths; the
/// `vector` module runs the arithmetic.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
mod formula {
    #[cfg(target_arch = "x86_64")]
    use super::PatchGrid;
    use super::{vector, PixelNorm};

    /// The bytes 0..=255 in order: the input that produces a whole table.
    fn every_byte() -> [u8; 256] {
        std::array::from_fn(|value| value as u8)
    }

    fn matches_u16_table(output: &[u8; 512], table: &[u16; 256]) -> bool {
        #[cfg(target_endian = "little")]
        return output.as_slice() == bytemuck::cast_slice::<u16, u8>(table);
        #[cfg(not(target_endian = "little"))]
        output
            .as_chunks::<2>()
            .0
            .iter()
            .zip(table)
            .all(|(written, &value)| *written == value.to_le_bytes())
    }

    #[cfg(target_arch = "x86_64")]
    #[cold]
    #[inline(never)]
    fn write_bf16_three_op(dst: &mut [u8], src: &[u8], s: f32, o: f32, r: f32) {
        vector::write_bf16(dst, src, s, o, r);
    }

    #[cfg(target_arch = "x86_64")]
    #[derive(Debug, Clone)]
    enum Bf16Kind {
        Affine([f32; 3], [f32; 3]),
        ThreeOp(f32, [f32; 3], [f32; 3]),
    }

    /// `(byte * scale - offset) * (1 / divisor)` in `f32`, rounded to
    /// `bfloat16` half-up on the bit pattern: cheaper than a division and
    /// than round-to-nearest-even, and exactly the table's value whenever
    /// [`Self::reproducing`] says so, which is the only time it runs.
    ///
    /// On x86-64, `Bf16Kind` stores affine `(slope, intercept)` and three-op
    /// parameters as mutually exclusive variants so `Option<Self>` stays 32 B
    /// (`WireWriter` stays 48 B) and each affine vector takes one FMA (or one
    /// multiply and add) instead of three float operations.
    #[derive(Debug, Clone)]
    pub(crate) struct Bf16Formula {
        #[cfg(target_arch = "aarch64")]
        scale: f32,
        #[cfg(target_arch = "aarch64")]
        offset: [f32; 3],
        #[cfg(target_arch = "aarch64")]
        reciprocal: [f32; 3],
        #[cfg(target_arch = "x86_64")]
        kind: Bf16Kind,
    }

    impl Bf16Formula {
        /// The formula for `norm`, if it reproduces `tables` for every byte of
        /// every channel (768 values, checked with the same code that writes).
        pub(crate) fn reproducing(norm: &PixelNorm, tables: &[[u16; 256]; 3]) -> Option<Self> {
            if !vector::detected() {
                return None;
            }
            let reciprocal = norm.divisor.map(|divisor| 1.0 / divisor);
            let input = every_byte();
            let mut output = [0u8; 512];
            #[cfg(target_arch = "x86_64")]
            {
                let slope = reciprocal.map(|r| norm.scale * r);
                let intercept = std::array::from_fn(|ch| -norm.offset[ch] * reciprocal[ch]);
                if slope.iter().chain(&intercept).all(|v| v.is_finite())
                    && (0..3).all(|ch| {
                        vector::write_bf16_affine(&mut output, &input, slope[ch], intercept[ch]);
                        matches_u16_table(&output, &tables[ch])
                    })
                {
                    return Some(Self {
                        kind: Bf16Kind::Affine(slope, intercept),
                    });
                }
            }
            let formula = Self {
                #[cfg(target_arch = "aarch64")]
                scale: norm.scale,
                #[cfg(target_arch = "aarch64")]
                offset: norm.offset,
                #[cfg(target_arch = "aarch64")]
                reciprocal,
                #[cfg(target_arch = "x86_64")]
                kind: Bf16Kind::ThreeOp(norm.scale, norm.offset, reciprocal),
            };
            (0..3)
                .all(|ch| {
                    formula.write(&mut output, &input, ch);
                    matches_u16_table(&output, &tables[ch])
                })
                .then_some(formula)
        }

        /// Writes `channel`'s words for `src` into `dst` (two bytes each).
        #[inline]
        pub(crate) fn write(&self, dst: &mut [u8], src: &[u8], channel: usize) {
            #[cfg(target_arch = "aarch64")]
            // SAFETY: NEON was detected in `reproducing`, the only constructor.
            unsafe {
                vector::write_bf16(
                    dst,
                    src,
                    self.scale,
                    self.offset[channel],
                    self.reciprocal[channel],
                );
            }
            #[cfg(target_arch = "x86_64")]
            match &self.kind {
                Bf16Kind::Affine(s, i) => {
                    vector::write_bf16_affine(dst, src, s[channel], i[channel]);
                }
                Bf16Kind::ThreeOp(s, o, r) => {
                    write_bf16_three_op(dst, src, *s, o[channel], r[channel]);
                }
            }
        }

        /// Writes the patches of `layout` over `rgb` into `dst`, the cells
        /// beyond the image as `pad`: the arithmetic of [`Self::write`], which
        /// [`Self::reproducing`] checked, over each channel's bytes gathered
        /// from the interleaved pixels.
        #[cfg(target_arch = "x86_64")]
        pub(crate) fn write_patches(
            &self,
            dst: &mut [u8],
            rgb: &[u8],
            layout: &PatchGrid,
            pad: [[u8; 2]; 3],
        ) {
            match &self.kind {
                Bf16Kind::Affine(s, i) => {
                    vector::write_bf16_patches_affine(dst, rgb, layout, pad, (*s, *i));
                }
                Bf16Kind::ThreeOp(s, o, r) => {
                    vector::write_bf16_patches(dst, rgb, layout, pad, *s, *o, *r);
                }
            }
        }

        /// Writes `channel`'s `bfloat16` words for `src` into two identical
        /// temporal copies (`dst0`, `dst1`) when using the affine path; returns
        /// `false` on the three-op fallback.
        #[cfg(target_arch = "x86_64")]
        #[inline]
        pub(crate) fn write_twin(
            &self,
            dst0: &mut [u8],
            dst1: &mut [u8],
            src: &[u8],
            channel: usize,
        ) -> bool {
            match &self.kind {
                Bf16Kind::Affine(s, i) => {
                    #[cfg(test)]
                    super::twin14_probe::record();
                    vector::write_bf16_affine_twin(dst0, dst1, src, s[channel], i[channel]);
                    true
                }
                Bf16Kind::ThreeOp(..) => false,
            }
        }

        /// Whether this formula selected the affine FMA / blend path.
        #[cfg(target_arch = "x86_64")]
        pub(crate) fn uses_affine(&self) -> bool {
            matches!(self.kind, Bf16Kind::Affine(..))
        }

        /// Writes all three channels of interleaved RGB `rgb` as three
        /// contiguous `bfloat16` planes into `dst` through the vector formula.
        #[cfg(target_arch = "x86_64")]
        pub(crate) fn write_planes(&self, dst: &mut [u8], rgb: &[u8]) {
            match &self.kind {
                Bf16Kind::Affine(s, i) => vector::write_bf16_planes_affine(dst, rgb, (*s, *i)),
                Bf16Kind::ThreeOp(s, o, r) => {
                    vector::write_bf16_planes(dst, rgb, *s, *o, *r);
                }
            }
        }
    }

    /// Affine `float16` strip writer (`byte * slope + intercept`) via AVX2+F16C.
    #[cfg(all(
        target_arch = "x86_64",
        not(all(target_feature = "avx2", target_feature = "f16c"))
    ))]
    #[derive(Debug, Clone, Copy)]
    pub(crate) struct F16Formula {
        slope: [f32; 3],
        intercept: [f32; 3],
    }

    #[cfg(all(
        target_arch = "x86_64",
        not(all(target_feature = "avx2", target_feature = "f16c"))
    ))]
    impl F16Formula {
        /// Returns a validated `float16` affine writer for `norm` when the host
        /// supports AVX2+F16C and the formula reproduces all 768 table words.
        #[inline(never)]
        pub(crate) fn for_norm(norm: &PixelNorm) -> Option<Self> {
            #[cfg(test)]
            super::tests::f16_formula_probe::record_for_norm();
            vector::detected_f16c().then(|| {
                let tables = norm.table_f32().map(|ch| ch.map(super::f32_to_f16_bits));
                Self::check(norm, &tables, true)
            })?
        }

        /// Returns a validated `float16` formula when every byte matches `levels`.
        #[inline(never)]
        pub(crate) fn reproducing(norm: &PixelNorm, levels: &[[[u8; 2]; 256]; 3]) -> Option<Self> {
            #[cfg(test)]
            super::tests::f16_formula_probe::record_for_norm();
            vector::detected_f16c().then(|| {
                let tables = levels.map(|ch| ch.map(u16::from_le_bytes));
                Self::check(norm, &tables, true)
            })?
        }

        pub(super) fn check(
            norm: &PixelNorm,
            tables: &[[u16; 256]; 3],
            has_f16c: bool,
        ) -> Option<Self> {
            let inv_divisor = has_f16c.then(|| norm.divisor.map(|d| 1.0 / d))?;
            let slope = inv_divisor.map(|v| norm.scale * v);
            let intercept = std::array::from_fn(|c| -norm.offset[c] * inv_divisor[c]);
            if !slope.iter().chain(&intercept).all(|v| v.is_finite()) {
                return None;
            }
            let (input, mut output) = (every_byte(), [0u8; 512]);
            (0..3)
                .all(|c| {
                    vector::write_f16_affine(&mut output, &input, slope[c], intercept[c]);
                    matches_u16_table(&output, &tables[c])
                })
                .then_some(Self { slope, intercept })
        }

        /// Writes `src` pixel bytes of `channel` as IEEE-754 `float16` words into `dst`.
        #[inline(always)]
        pub(crate) fn write_run(self, dst: &mut [u8], src: &[u8], channel: usize) {
            debug_assert_eq!(dst.len(), src.len() * 2);
            #[cfg(test)]
            super::tests::f16_formula_probe::record();
            vector::write_f16_affine(dst, src, self.slope[channel], self.intercept[channel]);
        }

        /// Writes `layout`'s patches from interleaved RGB `rgb` as `float16` bytes.
        #[inline(always)]
        pub(crate) fn write_patches(
            self,
            dst: &mut [u8],
            rgb: &[u8],
            layout: &PatchGrid,
            pad: [[u8; 2]; 3],
        ) {
            #[cfg(test)]
            super::tests::f16_formula_probe::record();
            vector::write_f16_patches_affine(dst, rgb, layout, pad, (self.slope, self.intercept));
        }
    }

    /// `(byte * scale - offset) / divisor` in `f32` on the vector unit.
    #[derive(Debug)]
    pub(crate) struct F32Formula {
        scale: f32,
        offset: [f32; 3],
        divisor: [f32; 3],
    }

    impl F32Formula {
        /// The formula for `norm`, if it reproduces `tables` for every byte of
        /// every channel.
        pub(crate) fn reproducing(norm: &PixelNorm, tables: &[[u32; 256]; 3]) -> Option<Self> {
            if !vector::detected() {
                return None;
            }
            let formula = Self {
                scale: norm.scale,
                offset: norm.offset,
                divisor: norm.divisor,
            };
            let input = every_byte();
            let mut output = [0u8; 1024];
            (0..3)
                .all(|channel| {
                    formula.write(&mut output, &input, channel);
                    output
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(&tables[channel])
                        .all(|(written, &value)| *written == value.to_le_bytes())
                })
                .then_some(formula)
        }

        /// Writes `channel`'s words for `src` into `dst` (four bytes each).
        pub(crate) fn write(&self, dst: &mut [u8], src: &[u8], channel: usize) {
            #[cfg(target_arch = "aarch64")]
            // SAFETY: NEON was detected in `reproducing`, the only constructor.
            unsafe {
                vector::write_f32(
                    dst,
                    src,
                    self.scale,
                    self.offset[channel],
                    self.divisor[channel],
                );
            }
            #[cfg(target_arch = "x86_64")]
            vector::write_f32(
                dst,
                src,
                self.scale,
                self.offset[channel],
                self.divisor[channel],
            );
        }
    }
}

/// The AArch64 path: the formula on four `f32` lanes with NEON.
#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::{
        float32x4_t, uint32x4_t, uint8x16_t, vcvtq_f32_u32, vdivq_f32, vdupq_n_f32, vget_low_u16,
        vget_low_u8, vld1q_u8, vmovl_high_u16, vmovl_high_u8, vmovl_u16, vmovl_u8, vmulq_f32,
        vreinterpretq_u32_f32, vrshrn_high_n_u32, vrshrn_n_u32, vst1q_f32, vst1q_u16, vsubq_f32,
    };

    /// Whether this core has the vector unit the formula runs on.
    pub(super) fn detected() -> bool {
        std::arch::is_aarch64_feature_detected!("neon")
    }

    /// 16 bytes as four vectors of four `f32`s.
    #[inline]
    #[target_feature(enable = "neon")]
    fn widen(bytes: uint8x16_t) -> [float32x4_t; 4] {
        let low = vmovl_u8(vget_low_u8(bytes));
        let high = vmovl_high_u8(bytes);
        [
            vcvtq_f32_u32(vmovl_u16(vget_low_u16(low))),
            vcvtq_f32_u32(vmovl_high_u16(low)),
            vcvtq_f32_u32(vmovl_u16(vget_low_u16(high))),
            vcvtq_f32_u32(vmovl_high_u16(high)),
        ]
    }

    /// `value * scale - offset`, the multiplication skipped for a scale of 1
    /// (where it is exact anyway).
    #[inline]
    #[target_feature(enable = "neon")]
    fn scaled(value: float32x4_t, scale: Option<float32x4_t>, offset: float32x4_t) -> float32x4_t {
        match scale {
            Some(scale) => vsubq_f32(vmulq_f32(value, scale), offset),
            None => vsubq_f32(value, offset),
        }
    }

    /// `channel`'s `bfloat16` words (two bytes each) for the pixel bytes of
    /// `src` into `dst`.
    #[target_feature(enable = "neon")]
    pub(super) fn write_bf16(dst: &mut [u8], src: &[u8], scale: f32, offset: f32, reciprocal: f32) {
        let (chunks, rest) = src.as_chunks::<16>();
        let (out, out_rest) = dst.as_chunks_mut::<32>();
        let scale = (scale != 1.0).then(|| vdupq_n_f32(scale));
        let offset = vdupq_n_f32(offset);
        let reciprocal = vdupq_n_f32(reciprocal);
        let halve = |value: float32x4_t| -> uint32x4_t {
            vreinterpretq_u32_f32(vmulq_f32(scaled(value, scale, offset), reciprocal))
        };
        for (chunk, out) in chunks.iter().zip(out.iter_mut()) {
            // SAFETY: `chunk` is exactly 16 bytes.
            let [a, b, c, d] = widen(unsafe { vld1q_u8(chunk.as_ptr()) });
            let first = vrshrn_high_n_u32::<16>(vrshrn_n_u32::<16>(halve(a)), halve(b));
            let second = vrshrn_high_n_u32::<16>(vrshrn_n_u32::<16>(halve(c)), halve(d));
            // SAFETY: `out` is exactly 32 bytes: two stores of eight `u16`s.
            unsafe {
                vst1q_u16(out.as_mut_ptr().cast::<u16>(), first);
                vst1q_u16(out.as_mut_ptr().add(16).cast::<u16>(), second);
            }
        }
        // The tail: one vector pass per byte, so a tail byte takes the value
        // a chunked byte takes.
        for (out, &value) in out_rest.as_chunks_mut::<2>().0.iter_mut().zip(rest) {
            let mut chunk = [0u8; 16];
            chunk[0] = value;
            let mut word = [0u8; 32];
            write_bf16_one(&mut word, &chunk, scale, offset, reciprocal);
            *out = [word[0], word[1]];
        }
    }

    /// One vector pass over a 16-byte input, for the scalar tail: the same
    /// instructions as the main loop, so a tail byte takes the same value a
    /// chunked byte takes.
    #[inline]
    #[target_feature(enable = "neon")]
    fn write_bf16_one(
        out: &mut [u8; 32],
        chunk: &[u8; 16],
        scale: Option<float32x4_t>,
        offset: float32x4_t,
        reciprocal: float32x4_t,
    ) {
        // SAFETY: `chunk` is exactly 16 bytes.
        let [a, b, _, _] = widen(unsafe { vld1q_u8(chunk.as_ptr()) });
        let halve = |value: float32x4_t| -> uint32x4_t {
            vreinterpretq_u32_f32(vmulq_f32(scaled(value, scale, offset), reciprocal))
        };
        let first = vrshrn_high_n_u32::<16>(vrshrn_n_u32::<16>(halve(a)), halve(b));
        // SAFETY: `out` is 32 bytes; one store of eight `u16`s.
        unsafe { vst1q_u16(out.as_mut_ptr().cast::<u16>(), first) };
    }

    /// `channel`'s `f32` words (four bytes each) for the pixel bytes of `src`
    /// into `dst`.
    #[target_feature(enable = "neon")]
    pub(super) fn write_f32(dst: &mut [u8], src: &[u8], scale: f32, offset: f32, divisor: f32) {
        let (chunks, rest) = src.as_chunks::<16>();
        let (out, out_rest) = dst.as_chunks_mut::<64>();
        let scale = (scale != 1.0).then(|| vdupq_n_f32(scale));
        let offset = vdupq_n_f32(offset);
        let divisor = vdupq_n_f32(divisor);
        for (chunk, out) in chunks.iter().zip(out.iter_mut()) {
            // SAFETY: `chunk` is exactly 16 bytes.
            let values = widen(unsafe { vld1q_u8(chunk.as_ptr()) });
            for (quad, value) in values.into_iter().enumerate() {
                let quotient = vdivq_f32(scaled(value, scale, offset), divisor);
                // SAFETY: `out` is exactly 64 bytes: four stores of four `f32`s.
                unsafe { vst1q_f32(out.as_mut_ptr().add(quad * 16).cast::<f32>(), quotient) };
            }
        }
        for (out, &value) in out_rest.as_chunks_mut::<4>().0.iter_mut().zip(rest) {
            let single = [value, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            // SAFETY: `single` is exactly 16 bytes.
            let [first, _, _, _] = widen(unsafe { vld1q_u8(single.as_ptr()) });
            let quotient = vdivq_f32(scaled(first, scale, offset), divisor);
            let mut word = [0f32; 4];
            // SAFETY: `word` holds four `f32`s.
            unsafe { vst1q_f32(word.as_mut_ptr(), quotient) };
            *out = word[0].to_le_bytes();
        }
    }
}

/// The x86-64 path: the formula on eight `f32` lanes with AVX2. `multiversion`
/// compiles the three-op, `f32`, and stepped entries twice (with AVX2 and
/// without) and compiles the affine `bfloat16` entries three times (with
/// AVX2+FMA, with AVX2 without FMA, and without AVX2), selecting the host's
/// clone at the first call. The AVX2-without-FMA affine clone is a live
/// production path on AVX2 cores that lack FMA, and [`Bf16Formula::reproducing`]
/// validates whichever clone the host dispatches; the scalar default clone is
/// reached only through a formula built without detection or in a build with
/// compile-time AVX2. No `unsafe`: the words move through `bytemuck` casts of
/// exact-size arrays.
///
/// A build with AVX2 on for all of its code runs the one-value scalar
/// arithmetic in both the check and the writer and calls no kernel:
/// `kernel_or_plain!` says why.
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
        __m128i, __m256, __m256i, _mm256_add_epi32, _mm256_add_ps, _mm256_and_si256,
        _mm256_andnot_si256, _mm256_blend_epi16, _mm256_castps_si256, _mm256_castsi256_ps,
        _mm256_cvtepi32_ps, _mm256_cvtepu8_epi16, _mm256_cvtepu8_epi32, _mm256_div_ps,
        _mm256_fmadd_ps, _mm256_mul_ps, _mm256_or_si256, _mm256_packus_epi32,
        _mm256_permute4x64_epi64, _mm256_set1_epi32, _mm256_set1_ps, _mm256_set_m128i,
        _mm256_shuffle_epi8, _mm256_srli_epi32, _mm256_sub_ps, _mm_or_si128, _mm_shuffle_epi8,
        _mm_srli_si128,
    };
    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    use core::arch::x86_64::{_mm256_cvtps_ph, _MM_FROUND_TO_NEAREST_INT};

    use multiversion::multiversion;

    use super::PatchGrid;
    use crate::vision::rgb_runs::avx2::kernel_or_plain;

    /// Whether this core has the vector unit the formula runs on.
    pub(super) fn detected() -> bool {
        std::arch::is_x86_feature_detected!("avx2")
    }

    /// Whether the runtime AVX2+F16C `float16` strip kernel is enabled here.
    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    pub(super) fn detected_f16c() -> bool {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("f16c")
    }

    /// Dispatches an affine entry point to AVX2+FMA, AVX2 multiply-add, or
    /// scalar, following `kernel_or_plain!` for builds with compile-time AVX2.
    macro_rules! affine_dispatch {
        ($fma:expr, $avx2:expr, $scalar:expr) => {{
            #[cfg(target_feature = "avx2")]
            {
                $scalar
            }
            #[cfg(not(target_feature = "avx2"))]
            {
                multiversion::target::match_target! {
                    "x86_64+avx2+fma" => $fma,
                    "x86_64+avx2" => $avx2,
                    _ => $scalar,
                }
            }
        }};
    }

    /// `channel`'s `bfloat16` words (two bytes each) for the pixel bytes of
    /// `src` into `dst` through `byte * slope + intercept`.
    #[multiversion(targets("x86_64+avx2+fma", "x86_64+avx2"))]
    pub(super) fn write_bf16_affine(dst: &mut [u8], src: &[u8], slope: f32, intercept: f32) {
        affine_dispatch!(
            write_bf16_affine_fma(dst, src, slope, intercept),
            write_bf16_affine_avx2(dst, src, slope, intercept),
            write_bf16_affine_scalar(dst, src, slope, intercept)
        );
    }

    /// [`write_bf16_affine`] writing two identical temporal copies (`dst0`,
    /// `dst1`) directly so patch-14 temporal-2 planes skip a trailing `memcpy`.
    #[multiversion(targets("x86_64+avx2+fma", "x86_64+avx2"))]
    pub(super) fn write_bf16_affine_twin(
        dst0: &mut [u8],
        dst1: &mut [u8],
        src: &[u8],
        slope: f32,
        intercept: f32,
    ) {
        affine_dispatch!(
            write_bf16_affine_twin_fma(dst0, dst1, src, slope, intercept),
            write_bf16_affine_twin_avx2(dst0, dst1, src, slope, intercept),
            write_bf16_affine_twin_scalar(dst0, dst1, src, slope, intercept)
        );
    }

    /// The `bfloat16` words of the patches of `layout` over `rgb` into `dst`
    /// through `byte * slope[ch] + intercept[ch]`.
    #[multiversion(targets("x86_64+avx2+fma", "x86_64+avx2"))]
    pub(super) fn write_bf16_patches_affine(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        pad: [[u8; 2]; 3],
        affine: ([f32; 3], [f32; 3]),
    ) {
        affine_dispatch!(
            write_bf16_patches_fma(dst, rgb, layout, pad, affine),
            write_bf16_patches_avx2_affine(dst, rgb, layout, pad, affine),
            write_bf16_patches_affine_scalar(dst, rgb, layout, pad, affine)
        );
    }

    /// Copies `n = dst.len().min(src.len())` bytes (`n <= 48`) using inline
    /// overlapping moves of 32/16/8/4/2/1 bytes so short tails never call
    /// `memcpy` or emit `vzeroupper`. Callers must keep `n <= 48`; larger
    /// lengths would leave bytes between `32` and `n - 16` unwritten.
    #[inline(always)]
    fn copy_head(dst: &mut [u8], src: &[u8]) {
        let len = dst.len().min(src.len());
        debug_assert!(len <= 48, "copy_head covers at most 48 bytes, got {len}");
        if len >= 32 {
            let tail = len - 16;
            dst[..32].copy_from_slice(&src[..32]);
            dst[tail..len].copy_from_slice(&src[tail..len]);
        } else if let Some(start) = len.checked_sub(16) {
            dst[..16].copy_from_slice(&src[..16]);
            dst[start..len].copy_from_slice(&src[start..len]);
        } else if let Some(start) = len.checked_sub(8) {
            dst[..8].copy_from_slice(&src[..8]);
            dst[start..len].copy_from_slice(&src[start..len]);
        } else if let Some(start) = len.checked_sub(4) {
            dst[..4].copy_from_slice(&src[..4]);
            dst[start..len].copy_from_slice(&src[start..len]);
        } else if len >= 2 {
            dst[..2].copy_from_slice(&src[..2]);
            dst[len - 1] = src[len - 1];
        } else if len == 1 {
            dst[0] = src[0];
        }
    }

    /// Loads `src` (`len <= N <= 48`) into the start of a zeroed `[u8; N]`
    /// inline.
    #[inline(always)]
    fn load_head<const N: usize>(src: &[u8]) -> [u8; N] {
        let mut buf = [0u8; N];
        copy_head(&mut buf, src);
        buf
    }

    /// Rounds even and odd `f32` lanes through `$mul_add` and merges them
    /// into 32 `bfloat16` bytes with `vpblendw` (no pack or cross-lane permute).
    macro_rules! eo_blend {
        ($even:expr, $odd:expr, $s:expr, $i:expr, $bias:expr, $mul_add:ident) => {{
            let e = _mm256_srli_epi32::<16>(_mm256_add_epi32(
                _mm256_castps_si256($mul_add!($even, $s, $i)),
                $bias,
            ));
            let o = _mm256_add_epi32(_mm256_castps_si256($mul_add!($odd, $s, $i)), $bias);
            bytemuck::must_cast::<__m256i, [u8; 32]>(_mm256_blend_epi16::<0b1010_1010>(e, o))
        }};
    }

    /// Converts 16 bytes into 32 `bfloat16` bytes using even/odd `vpmovzxbw`.
    macro_rules! bf16_words_eo {
        ($chunk:expr, $s:expr, $i:expr, $bias:expr, $lo:expr, $mul_add:ident) => {{
            let pairs = _mm256_cvtepu8_epi16(bytemuck::must_cast($chunk));
            let even = _mm256_cvtepi32_ps(_mm256_and_si256(pairs, $lo));
            let odd = _mm256_cvtepi32_ps(_mm256_srli_epi32::<16>(pairs));
            eo_blend!(even, odd, $s, $i, $bias, $mul_add)
        }};
    }

    /// Two-times unrolled 32-byte affine `bfloat16` run loop plus 16-byte step
    /// and inline tail, parameterized over the `$mul_add` operation.
    macro_rules! write_bf16_affine_body {
        ($dst:expr, $src:expr, $slope:expr, $intercept:expr, $mul_add:ident) => {{
            let n = $src.len().min($dst.len() / 2);
            let (src, dst) = (&$src[..n], &mut $dst[..n * 2]);
            let (sl, ic) = (_mm256_set1_ps($slope), _mm256_set1_ps($intercept));
            let (bias, lo) = (_mm256_set1_epi32(0x8000), _mm256_set1_epi32(0xffff));
            let (chunks32, rest32) = src.as_chunks::<32>();
            let (out64, out_rest64) = dst.as_chunks_mut::<64>();
            for (chunk, out) in chunks32.iter().zip(out64.iter_mut()) {
                let [c0, c1]: [[u8; 16]; 2] = bytemuck::must_cast(*chunk);
                *out = bytemuck::must_cast([
                    bf16_words_eo!(c0, sl, ic, bias, lo, $mul_add),
                    bf16_words_eo!(c1, sl, ic, bias, lo, $mul_add),
                ]);
            }
            let (chunks16, rest) = rest32.as_chunks::<16>();
            let (out32, out_rest) = out_rest64.as_chunks_mut::<32>();
            for (chunk, out) in chunks16.iter().zip(out32.iter_mut()) {
                *out = bf16_words_eo!(*chunk, sl, ic, bias, lo, $mul_add);
            }
            if !rest.is_empty() {
                let w = bf16_words_eo!(load_head::<16>(rest), sl, ic, bias, lo, $mul_add);
                store_head(out_rest, &w);
            }
        }};
    }

    macro_rules! fma_op {
        ($x:expr, $s:expr, $i:expr) => {
            _mm256_fmadd_ps($x, $s, $i)
        };
    }

    macro_rules! mul_add_op {
        ($x:expr, $s:expr, $i:expr) => {
            _mm256_add_ps(_mm256_mul_ps($x, $s), $i)
        };
    }

    /// Two-times unrolled 32-byte affine `bfloat16` run loop writing two
    /// identical temporal copies (`dst0`, `dst1`) in one pass, parameterized
    /// over `$mul_add`.
    macro_rules! write_bf16_affine_twin_body {
        ($dst0:expr, $dst1:expr, $src:expr, $slope:expr, $intercept:expr, $mul_add:ident) => {{
            let n = $src.len().min($dst0.len() / 2).min($dst1.len() / 2);
            let (src, dst0, dst1) = (&$src[..n], &mut $dst0[..n * 2], &mut $dst1[..n * 2]);
            let (sl, ic) = (_mm256_set1_ps($slope), _mm256_set1_ps($intercept));
            let (bias, lo) = (_mm256_set1_epi32(0x8000), _mm256_set1_epi32(0xffff));
            let (chunks32, rest32) = src.as_chunks::<32>();
            let (out0_64, out0_rest64) = dst0.as_chunks_mut::<64>();
            let (out1_64, out1_rest64) = dst1.as_chunks_mut::<64>();
            for (chunk, (o0, o1)) in chunks32
                .iter()
                .zip(out0_64.iter_mut().zip(out1_64.iter_mut()))
            {
                let [c0, c1]: [[u8; 16]; 2] = bytemuck::must_cast(*chunk);
                let w: [u8; 64] = bytemuck::must_cast([
                    bf16_words_eo!(c0, sl, ic, bias, lo, $mul_add),
                    bf16_words_eo!(c1, sl, ic, bias, lo, $mul_add),
                ]);
                *o0 = w;
                *o1 = w;
            }
            let (chunks16, rest) = rest32.as_chunks::<16>();
            let (out0_32, out0_rest) = out0_rest64.as_chunks_mut::<32>();
            let (out1_32, out1_rest) = out1_rest64.as_chunks_mut::<32>();
            for (chunk, (o0, o1)) in chunks16
                .iter()
                .zip(out0_32.iter_mut().zip(out1_32.iter_mut()))
            {
                let w = bf16_words_eo!(*chunk, sl, ic, bias, lo, $mul_add);
                *o0 = w;
                *o1 = w;
            }
            if !rest.is_empty() {
                let w = bf16_words_eo!(load_head::<16>(rest), sl, ic, bias, lo, $mul_add);
                store_head(out0_rest, &w);
                store_head(out1_rest, &w);
            }
        }};
    }

    #[target_feature(enable = "avx2,fma")]
    fn write_bf16_affine_fma(dst: &mut [u8], src: &[u8], slope: f32, intercept: f32) {
        write_bf16_affine_body!(dst, src, slope, intercept, fma_op);
    }

    #[target_feature(enable = "avx2")]
    fn write_bf16_affine_avx2(dst: &mut [u8], src: &[u8], slope: f32, intercept: f32) {
        write_bf16_affine_body!(dst, src, slope, intercept, mul_add_op);
    }

    #[target_feature(enable = "avx2,fma")]
    fn write_bf16_affine_twin_fma(
        dst0: &mut [u8],
        dst1: &mut [u8],
        src: &[u8],
        slope: f32,
        intercept: f32,
    ) {
        write_bf16_affine_twin_body!(dst0, dst1, src, slope, intercept, fma_op);
    }

    #[target_feature(enable = "avx2")]
    fn write_bf16_affine_twin_avx2(
        dst0: &mut [u8],
        dst1: &mut [u8],
        src: &[u8],
        slope: f32,
        intercept: f32,
    ) {
        write_bf16_affine_twin_body!(dst0, dst1, src, slope, intercept, mul_add_op);
    }

    /// Entry to the AVX2-without-FMA twin affine run path for tests.
    #[cfg(test)]
    #[multiversion(targets("x86_64+avx2"))]
    pub(super) fn write_bf16_affine_twin_nofma_for_test(
        dst0: &mut [u8],
        dst1: &mut [u8],
        src: &[u8],
        slope: f32,
        intercept: f32,
    ) {
        kernel_or_plain!(
            write_bf16_affine_twin_avx2(dst0, dst1, src, slope, intercept),
            write_bf16_affine_twin_scalar(dst0, dst1, src, slope, intercept)
        );
    }

    pub(super) fn write_bf16_affine_twin_scalar(
        dst0: &mut [u8],
        dst1: &mut [u8],
        src: &[u8],
        slope: f32,
        intercept: f32,
    ) {
        for ((o0, o1), &value) in dst0
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(dst1.as_chunks_mut::<2>().0.iter_mut())
            .zip(src)
        {
            let word = bf16_affine_scalar(value, slope, intercept);
            *o0 = word;
            *o1 = word;
        }
    }

    /// Entry to the AVX2-without-FMA affine run path for tests. In a build
    /// that has AVX2 on for the whole crate (`-C target-feature=+avx2`),
    /// `multiversion` runs the default clone without dispatching, and there
    /// `kernel_or_plain!` takes the scalar writer, as the shipped entries do
    /// in such a build; the kernel is reached where AVX2 is detected at run
    /// time. Calling it directly in the former build would need an `unsafe`
    /// call, which this module does not make.
    #[cfg(test)]
    #[multiversion(targets("x86_64+avx2"))]
    pub(super) fn write_bf16_affine_nofma_for_test(
        dst: &mut [u8],
        src: &[u8],
        slope: f32,
        intercept: f32,
    ) {
        kernel_or_plain!(
            write_bf16_affine_avx2(dst, src, slope, intercept),
            write_bf16_affine_scalar(dst, src, slope, intercept)
        );
    }

    pub(super) fn write_bf16_affine_scalar(dst: &mut [u8], src: &[u8], slope: f32, intercept: f32) {
        for (out, &value) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src) {
            *out = bf16_affine_scalar(value, slope, intercept);
        }
    }

    /// Direct 256-bit byte-gather masks for `ab = [t0, t1]` and `bc = [t1, t2]`
    /// into eight zero-extended `u32` lanes: `GATHER_EO[channel][parity][0=ab,1=bc]`.
    const GATHER_EO: [[[[u8; 32]; 2]; 2]; 3] = {
        let mut masks = [[[[0x80; 32]; 2]; 2]; 3];
        let mut ch = 0;
        while ch < 3 {
            let mut par = 0;
            while par < 2 {
                let mut lane = 0;
                while lane < 4 {
                    let b_lo = 3 * (2 * lane + par) + ch;
                    masks[ch][par][b_lo / 16][4 * lane] = (b_lo % 16) as u8;
                    let b_hi = 3 * (8 + 2 * lane + par) + ch;
                    masks[ch][par][(b_hi - 16) / 16][16 + 4 * lane] = ((b_hi - 16) % 16) as u8;
                    lane += 1;
                }
                par += 1;
            }
            ch += 1;
        }
        masks
    };

    /// Sixteen interleaved RGB pixels directly into three 32-byte `bfloat16`
    /// channel planes via 256-bit `vpshufb` gather and `$mul_add`.
    macro_rules! patch_words_eo {
        ($pixels:expr, $slope:expr, $intercept:expr, $bias:expr, $mul_add:ident) => {{
            let thirds: [__m128i; 3] = bytemuck::must_cast($pixels);
            let ab = _mm256_set_m128i(thirds[1], thirds[0]);
            let bc = _mm256_set_m128i(thirds[2], thirds[1]);
            [0, 1, 2].map(|ch| {
                let even = _mm256_cvtepi32_ps(_mm256_or_si256(
                    _mm256_shuffle_epi8(ab, bytemuck::must_cast(GATHER_EO[ch][0][0])),
                    _mm256_shuffle_epi8(bc, bytemuck::must_cast(GATHER_EO[ch][0][1])),
                ));
                let odd = _mm256_cvtepi32_ps(_mm256_or_si256(
                    _mm256_shuffle_epi8(ab, bytemuck::must_cast(GATHER_EO[ch][1][0])),
                    _mm256_shuffle_epi8(bc, bytemuck::must_cast(GATHER_EO[ch][1][1])),
                ));
                eo_blend!(even, odd, $slope[ch], $intercept[ch], $bias, $mul_add)
            })
        }};
    }

    /// Writes three equal-length `bfloat16` channel runs from interleaved RGB
    /// `pixels` via `patch_words_eo!` and `$mul_add`, shared by both the patch
    /// grid writer and the flat three-plane writer.
    macro_rules! write_bf16_gathered_affine {
        ($cells:expr, $pixels:expr, $slope:expr, $intercept:expr, $bias:expr, $mul_add:ident) => {{
            'done: {
                let [red, green, blue]: [&mut [u8]; 3] = $cells;
                let (red_steps, red_tail) = red.as_chunks_mut::<32>();
                let (green_steps, green_tail) = green.as_chunks_mut::<32>();
                let (blue_steps, blue_tail) = blue.as_chunks_mut::<32>();
                let mut rest = $pixels;
                for ((r, g), b) in red_steps.iter_mut().zip(green_steps).zip(blue_steps) {
                    let Some((window, after)) = rest.split_first_chunk::<48>() else {
                        break 'done;
                    };
                    [*r, *g, *b] = patch_words_eo!(*window, $slope, $intercept, $bias, $mul_add);
                    rest = after;
                }
                if red_tail.is_empty() {
                    break 'done;
                }
                let window = match rest.first_chunk::<48>() {
                    Some(window) => *window,
                    None => load_head::<48>(rest),
                };
                let [r, g, b] = patch_words_eo!(window, $slope, $intercept, $bias, $mul_add);
                store_head(red_tail, &r);
                store_head(green_tail, &g);
                store_head(blue_tail, &b);
            }
        }};
    }

    /// Walks `layout`'s rows with `write_bf16_gathered_affine!`.
    macro_rules! write_bf16_patches_body {
        ($dst:expr, $rgb:expr, $layout:expr, $pad:expr, $slope:expr, $intercept:expr, $mul_add:ident) => {{
            let slope = $slope.map(|v| _mm256_set1_ps(v));
            let intercept = $intercept.map(|v| _mm256_set1_ps(v));
            let bias = _mm256_set1_epi32(0x8000);
            $layout.rows($dst, $rgb, $pad, |cells, pixels| {
                write_bf16_gathered_affine!(cells, pixels, slope, intercept, bias, $mul_add);
            });
        }};
    }

    /// Writes three contiguous `bfloat16` planes from interleaved RGB `rgb`
    /// through `write_bf16_gathered_affine!`.
    macro_rules! write_bf16_planes_affine_body {
        ($dst:expr, $rgb:expr, $slope:expr, $intercept:expr, $mul_add:ident) => {{
            let pixels = $rgb.len() / 3;
            let plane_bytes = pixels * 2;
            assert!(
                $rgb.len() == pixels * 3 && $dst.len() == 3 * plane_bytes,
                "bfloat16 plane slices disagree with interleaved RGB length"
            );
            if $dst.is_empty() {
                return;
            }
            let slope = $slope.map(|v| _mm256_set1_ps(v));
            let intercept = $intercept.map(|v| _mm256_set1_ps(v));
            let bias = _mm256_set1_epi32(0x8000);
            let (red, rest) = $dst.split_at_mut(plane_bytes);
            let (green, blue) = rest.split_at_mut(plane_bytes);
            write_bf16_gathered_affine!([red, green, blue], $rgb, slope, intercept, bias, $mul_add);
        }};
    }

    /// All three channels of interleaved RGB `rgb` as three contiguous
    /// `bfloat16` planes in `dst` through `byte * slope[ch] + intercept[ch]`.
    #[multiversion(targets("x86_64+avx2+fma", "x86_64+avx2"))]
    pub(super) fn write_bf16_planes_affine(
        dst: &mut [u8],
        rgb: &[u8],
        affine: ([f32; 3], [f32; 3]),
    ) {
        affine_dispatch!(
            write_bf16_planes_fma(dst, rgb, affine),
            write_bf16_planes_avx2_affine(dst, rgb, affine),
            write_bf16_planes_affine_scalar(dst, rgb, affine)
        );
    }

    #[target_feature(enable = "avx2,fma")]
    fn write_bf16_planes_fma(dst: &mut [u8], rgb: &[u8], (slope, intercept): ([f32; 3], [f32; 3])) {
        write_bf16_planes_affine_body!(dst, rgb, slope, intercept, fma_op);
    }

    #[target_feature(enable = "avx2")]
    fn write_bf16_planes_avx2_affine(
        dst: &mut [u8],
        rgb: &[u8],
        (slope, intercept): ([f32; 3], [f32; 3]),
    ) {
        write_bf16_planes_affine_body!(dst, rgb, slope, intercept, mul_add_op);
    }

    #[cfg(test)]
    #[multiversion(targets("x86_64+avx2"))]
    pub(super) fn write_bf16_planes_nofma_for_test(
        dst: &mut [u8],
        rgb: &[u8],
        affine: ([f32; 3], [f32; 3]),
    ) {
        kernel_or_plain!(
            write_bf16_planes_avx2_affine(dst, rgb, affine),
            write_bf16_planes_affine_scalar(dst, rgb, affine)
        );
    }

    pub(super) fn write_bf16_planes_affine_scalar(
        dst: &mut [u8],
        rgb: &[u8],
        (slope, intercept): ([f32; 3], [f32; 3]),
    ) {
        let (pixels, rem) = rgb.as_chunks::<3>();
        let plane_bytes = pixels.len() * 2;
        assert!(
            rem.is_empty() && dst.len() == 3 * plane_bytes,
            "bfloat16 plane slices disagree with interleaved RGB length"
        );
        let (red, rest) = dst.split_at_mut(plane_bytes);
        let (green, blue) = rest.split_at_mut(plane_bytes);
        for (channel, plane) in [red, green, blue].into_iter().enumerate() {
            let (s, i) = (slope[channel], intercept[channel]);
            for (out, pixel) in plane.as_chunks_mut::<2>().0.iter_mut().zip(pixels) {
                *out = bf16_affine_scalar(pixel[channel], s, i);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    fn write_bf16_patches_fma(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        pad: [[u8; 2]; 3],
        (slope, intercept): ([f32; 3], [f32; 3]),
    ) {
        write_bf16_patches_body!(dst, rgb, layout, pad, slope, intercept, fma_op);
    }

    #[target_feature(enable = "avx2")]
    fn write_bf16_patches_avx2_affine(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        pad: [[u8; 2]; 3],
        (slope, intercept): ([f32; 3], [f32; 3]),
    ) {
        write_bf16_patches_body!(dst, rgb, layout, pad, slope, intercept, mul_add_op);
    }

    /// Entry to the AVX2-without-FMA affine patch path for tests; in a build
    /// with AVX2 on for the whole crate it takes the scalar writer, like
    /// [`write_bf16_affine_nofma_for_test`].
    #[cfg(test)]
    #[multiversion(targets("x86_64+avx2"))]
    pub(super) fn write_bf16_patches_nofma_for_test(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        pad: [[u8; 2]; 3],
        affine: ([f32; 3], [f32; 3]),
    ) {
        kernel_or_plain!(
            write_bf16_patches_avx2_affine(dst, rgb, layout, pad, affine),
            write_bf16_patches_affine_scalar(dst, rgb, layout, pad, affine)
        );
    }

    pub(super) fn write_bf16_patches_affine_scalar(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        pad: [[u8; 2]; 3],
        (slope, intercept): ([f32; 3], [f32; 3]),
    ) {
        layout.rows(dst, rgb, pad, |cells, pixels| {
            let pixels = pixels.as_chunks::<3>().0;
            for (ch, cells) in cells.into_iter().enumerate() {
                for (out, px) in cells.as_chunks_mut::<2>().0.iter_mut().zip(pixels) {
                    *out = bf16_affine_scalar(px[ch], slope[ch], intercept[ch]);
                }
            }
        });
    }

    /// `channel`'s `bfloat16` words (two bytes each) for the pixel bytes of
    /// `src` into `dst`.
    #[multiversion(targets("x86_64+avx2"))]
    pub(super) fn write_bf16(dst: &mut [u8], src: &[u8], scale: f32, offset: f32, reciprocal: f32) {
        kernel_or_plain!(
            write_bf16_avx2(dst, src, scale, offset, reciprocal),
            write_bf16_scalar(dst, src, scale, offset, reciprocal)
        );
    }

    /// `channel`'s `f32` words (four bytes each) for the pixel bytes of `src`
    /// into `dst`.
    #[multiversion(targets("x86_64+avx2"))]
    pub(super) fn write_f32(dst: &mut [u8], src: &[u8], scale: f32, offset: f32, divisor: f32) {
        kernel_or_plain!(
            write_f32_avx2(dst, src, scale, offset, divisor),
            write_f32_scalar(dst, src, scale, offset, divisor)
        );
    }

    /// The `bfloat16` words of the patches of `layout` over `rgb`, the image's
    /// interleaved RGB bytes, into `dst`; a cell beyond the image takes its
    /// channel's `pad`.
    #[multiversion(targets("x86_64+avx2"))]
    pub(super) fn write_bf16_patches(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        pad: [[u8; 2]; 3],
        scale: f32,
        offset: [f32; 3],
        reciprocal: [f32; 3],
    ) {
        kernel_or_plain!(
            write_bf16_patches_avx2(dst, rgb, layout, pad, scale, offset, reciprocal),
            write_bf16_patches_scalar(dst, rgb, layout, pad, scale, offset, reciprocal)
        );
    }

    /// All three channels of interleaved RGB `rgb` as three contiguous
    /// `bfloat16` planes in `dst`, gathered in 16-pixel vector steps with a
    /// single tail step for the image's remaining `< 16` pixels.
    #[multiversion(targets("x86_64+avx2"))]
    pub(super) fn write_bf16_planes(
        dst: &mut [u8],
        rgb: &[u8],
        scale: f32,
        offset: [f32; 3],
        reciprocal: [f32; 3],
    ) {
        kernel_or_plain!(
            write_bf16_planes_avx2(dst, rgb, scale, offset, reciprocal),
            write_bf16_planes_scalar(dst, rgb, scale, offset, reciprocal)
        );
    }

    /// 16 bytes as two vectors of eight `f32`s.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn widen(bytes: [u8; 16]) -> [__m256; 2] {
        let bytes: __m128i = bytemuck::must_cast(bytes);
        [
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes)),
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(bytes))),
        ]
    }

    /// `value * scale - offset`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn scaled(value: __m256, scale: __m256, offset: __m256) -> __m256 {
        _mm256_sub_ps(_mm256_mul_ps(value, scale), offset)
    }

    /// Eight `f32`s to their `bfloat16` bits, half-up on the bit pattern: the
    /// bias of `0x8000` wraps the way a rounding narrowing shift's wider sum
    /// does, since only the low sixteen bits of the shifted sum are kept.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn halve(value: __m256, bias: __m256i) -> __m256i {
        _mm256_srli_epi32::<16>(_mm256_add_epi32(_mm256_castps_si256(value), bias))
    }

    /// The thirty-two bytes of sixteen `bfloat16` words for sixteen pixel
    /// bytes.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn bf16_words(
        chunk: [u8; 16],
        scale: __m256,
        offset: __m256,
        reciprocal: __m256,
        bias: __m256i,
    ) -> [u8; 32] {
        let [low, high] = widen(chunk);
        let low = halve(_mm256_mul_ps(scaled(low, scale, offset), reciprocal), bias);
        let high = halve(_mm256_mul_ps(scaled(high, scale, offset), reciprocal), bias);
        // The pack interleaves the two 128-bit halves (words 0-3, 8-11, 4-7,
        // 12-15); the permute puts them in order.
        bytemuck::must_cast(_mm256_permute4x64_epi64::<0b1101_1000>(
            _mm256_packus_epi32(low, high),
        ))
    }

    /// The sixty-four bytes of sixteen `f32` words for sixteen pixel bytes.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn f32_words(chunk: [u8; 16], scale: __m256, offset: __m256, divisor: __m256) -> [u8; 64] {
        let [low, high] = widen(chunk);
        bytemuck::must_cast([
            _mm256_div_ps(scaled(low, scale, offset), divisor),
            _mm256_div_ps(scaled(high, scale, offset), divisor),
        ])
    }

    #[target_feature(enable = "avx2")]
    fn write_bf16_avx2(dst: &mut [u8], src: &[u8], scale: f32, offset: f32, reciprocal: f32) {
        let (chunks, rest) = src.as_chunks::<16>();
        let (out, out_rest) = dst.as_chunks_mut::<32>();
        let scale = _mm256_set1_ps(scale);
        let offset = _mm256_set1_ps(offset);
        let reciprocal = _mm256_set1_ps(reciprocal);
        let bias = _mm256_set1_epi32(0x8000);
        for (chunk, out) in chunks.iter().zip(out.iter_mut()) {
            *out = bf16_words(*chunk, scale, offset, reciprocal, bias);
        }
        // The tail: the same vector pass over a zero-padded chunk, so a tail
        // byte takes the value a chunked byte takes.
        if !rest.is_empty() {
            let mut chunk = [0u8; 16];
            chunk[..rest.len()].copy_from_slice(rest);
            let words = bf16_words(chunk, scale, offset, reciprocal, bias);
            for (out, word) in out_rest
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(words.as_chunks::<2>().0)
            {
                *out = *word;
            }
        }
    }

    /// Converts 16 pixel bytes into 32 IEEE-754 `float16` bytes via F16C.
    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    macro_rules! f16_words {
        ($chunk:expr, $s:expr, $i:expr, $mul_add:ident) => {{
            let raw: __m128i = bytemuck::must_cast($chunk);
            let lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(raw));
            let hi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(raw)));
            let h0: [u8; 16] = bytemuck::must_cast(_mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(
                $mul_add!(lo, $s, $i),
            ));
            let h1: [u8; 16] = bytemuck::must_cast(_mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(
                $mul_add!(hi, $s, $i),
            ));
            bytemuck::must_cast::<[[u8; 16]; 2], [u8; 32]>([h0, h1])
        }};
    }

    /// Two-times unrolled 32-byte affine `float16` run loop with 16-byte and
    /// inline 8/16-byte tails.
    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    macro_rules! write_f16_affine_body {
        ($dst:expr, $src:expr, $slope:expr, $intercept:expr, $mul_add:ident) => {{
            let n = $src.len().min($dst.len() / 2);
            let (src, dst) = (&$src[..n], &mut $dst[..n * 2]);
            let (sl, ic) = (_mm256_set1_ps($slope), _mm256_set1_ps($intercept));
            let (chunks32, rest32) = src.as_chunks::<32>();
            let (out64, out_rest64) = dst.as_chunks_mut::<64>();
            for (chunk, out) in chunks32.iter().zip(out64.iter_mut()) {
                let [c0, c1]: [[u8; 16]; 2] = bytemuck::must_cast(*chunk);
                *out = bytemuck::must_cast([
                    f16_words!(c0, sl, ic, $mul_add),
                    f16_words!(c1, sl, ic, $mul_add),
                ]);
            }
            let (chunks16, rest) = rest32.as_chunks::<16>();
            let (out32, out_rest) = out_rest64.as_chunks_mut::<32>();
            for (chunk, out) in chunks16.iter().zip(out32.iter_mut()) {
                *out = f16_words!(*chunk, sl, ic, $mul_add);
            }
            if !rest.is_empty() {
                if rest.len() <= 8 {
                    let raw: __m128i = bytemuck::must_cast(load_head::<16>(rest));
                    let lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(raw));
                    let h0: [u8; 16] =
                        bytemuck::must_cast(_mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(
                            $mul_add!(lo, sl, ic),
                        ));
                    copy_head(out_rest, &h0);
                } else {
                    let w = f16_words!(load_head::<16>(rest), sl, ic, $mul_add);
                    store_head(out_rest, &w);
                }
            }
        }};
    }

    /// Writes `float16` words for `src` into `dst` via `byte * slope + intercept`.
    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    #[cfg_attr(
        not(target_feature = "fma"),
        multiversion(targets("x86_64+avx2+fma+f16c", "x86_64+avx2+f16c"))
    )]
    // A build with FMA on for all of its code takes the FMA arm in every clone,
    // so it keeps only the clone that lists FMA.
    #[cfg_attr(target_feature = "fma", multiversion(targets("x86_64+avx2+fma+f16c")))]
    pub(super) fn write_f16_affine(dst: &mut [u8], src: &[u8], slope: f32, intercept: f32) {
        multiversion::target::match_target! {
            "x86_64+avx2+fma+f16c" => write_f16_affine_fma_f16c(dst, src, slope, intercept),
            "x86_64+avx2+f16c" => write_f16_affine_avx2_f16c(dst, src, slope, intercept),
            _ => write_f16_affine_scalar(dst, src, slope, intercept),
        }
    }

    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn write_f16_affine_fma_f16c(dst: &mut [u8], src: &[u8], slope: f32, intercept: f32) {
        write_f16_affine_body!(dst, src, slope, intercept, fma_op);
    }

    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    #[target_feature(enable = "avx2,f16c")]
    fn write_f16_affine_avx2_f16c(dst: &mut [u8], src: &[u8], slope: f32, intercept: f32) {
        write_f16_affine_body!(dst, src, slope, intercept, mul_add_op);
    }

    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    pub(super) fn write_f16_affine_scalar(dst: &mut [u8], src: &[u8], slope: f32, intercept: f32) {
        for (out, &v) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src) {
            *out = super::f32_to_f16_bits(f32::from(v) * slope + intercept).to_le_bytes();
        }
    }

    /// Sixteen interleaved RGB pixels gathered and converted to three 32-byte `float16` runs.
    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    macro_rules! f16_patch_words {
        ($pixels:expr, $masks:expr, $slope:expr, $intercept:expr, $mul_add:ident) => {{
            [0, 1, 2].map(|ch| {
                let bytes = gathered($pixels, $masks[ch]);
                f16_words!(bytes, $slope[ch], $intercept[ch], $mul_add)
            })
        }};
    }

    /// Walks `layout`'s rows converting interleaved RGB pixels to `float16` patch words.
    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    macro_rules! write_f16_patches_body {
        (
            $dst:expr,
            $rgb:expr,
            $layout:expr,
            $pad:expr,
            $slope:expr,
            $intercept:expr,
            $mul_add:ident
        ) => {{
            let masks: [[__m128i; 3]; 3] = bytemuck::must_cast(GATHER);
            let slope = $slope.map(|v| _mm256_set1_ps(v));
            let intercept = $intercept.map(|v| _mm256_set1_ps(v));
            $layout.rows($dst, $rgb, $pad, |cells, pixels| 'done: {
                let [red, green, blue]: [&mut [u8]; 3] = cells;
                let (red_steps, red_tail) = red.as_chunks_mut::<32>();
                let (green_steps, green_tail) = green.as_chunks_mut::<32>();
                let (blue_steps, blue_tail) = blue.as_chunks_mut::<32>();
                let mut rest = pixels;
                for ((r, g), b) in red_steps.iter_mut().zip(green_steps).zip(blue_steps) {
                    let Some((window, after)) = rest.split_first_chunk::<48>() else {
                        break 'done;
                    };
                    [*r, *g, *b] = f16_patch_words!(*window, masks, slope, intercept, $mul_add);
                    rest = after;
                }
                if red_tail.is_empty() {
                    break 'done;
                }
                let window = match rest.first_chunk::<48>() {
                    Some(window) => *window,
                    None => load_head::<48>(rest),
                };
                let [r, g, b] = f16_patch_words!(window, masks, slope, intercept, $mul_add);
                store_head(red_tail, &r);
                store_head(green_tail, &g);
                store_head(blue_tail, &b);
            });
        }};
    }

    /// Writes `layout`'s patches from interleaved RGB `rgb` via AVX2+F16C affine math.
    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    #[cfg_attr(
        not(target_feature = "fma"),
        multiversion(targets("x86_64+avx2+fma+f16c", "x86_64+avx2+f16c"))
    )]
    #[cfg_attr(target_feature = "fma", multiversion(targets("x86_64+avx2+fma+f16c")))]
    pub(super) fn write_f16_patches_affine(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        pad: [[u8; 2]; 3],
        affine: ([f32; 3], [f32; 3]),
    ) {
        multiversion::target::match_target! {
            "x86_64+avx2+fma+f16c" => write_f16_patches_fma_f16c(dst, rgb, layout, pad, affine),
            "x86_64+avx2+f16c" => write_f16_patches_avx2_f16c(dst, rgb, layout, pad, affine),
            _ => write_f16_patches_scalar(dst, rgb, layout, pad, affine),
        }
    }

    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn write_f16_patches_fma_f16c(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        pad: [[u8; 2]; 3],
        (slope, intercept): ([f32; 3], [f32; 3]),
    ) {
        write_f16_patches_body!(dst, rgb, layout, pad, slope, intercept, fma_op);
    }

    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    #[target_feature(enable = "avx2,f16c")]
    fn write_f16_patches_avx2_f16c(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        pad: [[u8; 2]; 3],
        (slope, intercept): ([f32; 3], [f32; 3]),
    ) {
        write_f16_patches_body!(dst, rgb, layout, pad, slope, intercept, mul_add_op);
    }

    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    fn write_f16_patches_scalar(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        pad: [[u8; 2]; 3],
        (slope, intercept): ([f32; 3], [f32; 3]),
    ) {
        layout.rows(dst, rgb, pad, |cells, pixels| {
            let pixels = pixels.as_chunks::<3>().0;
            for (ch, cells) in cells.into_iter().enumerate() {
                for (out, px) in cells.as_chunks_mut::<2>().0.iter_mut().zip(pixels) {
                    let v = f32::from(px[ch]) * slope[ch] + intercept[ch];
                    *out = super::f32_to_f16_bits(v).to_le_bytes();
                }
            }
        });
    }

    #[cfg(all(test, not(all(target_feature = "avx2", target_feature = "f16c"))))]
    #[multiversion(targets("x86_64+avx2+f16c"))]
    pub(super) fn write_f16_affine_nofma_for_test(
        dst: &mut [u8],
        src: &[u8],
        slope: f32,
        intercept: f32,
    ) {
        multiversion::target::match_target! {
            "x86_64+avx2+f16c" => write_f16_affine_avx2_f16c(dst, src, slope, intercept),
            _ => write_f16_affine_scalar(dst, src, slope, intercept),
        }
    }

    #[target_feature(enable = "avx2")]
    fn write_f32_avx2(dst: &mut [u8], src: &[u8], scale: f32, offset: f32, divisor: f32) {
        let (chunks, rest) = src.as_chunks::<16>();
        let (out, out_rest) = dst.as_chunks_mut::<64>();
        let scale = _mm256_set1_ps(scale);
        let offset = _mm256_set1_ps(offset);
        let divisor = _mm256_set1_ps(divisor);
        for (chunk, out) in chunks.iter().zip(out.iter_mut()) {
            *out = f32_words(*chunk, scale, offset, divisor);
        }
        if !rest.is_empty() {
            let mut chunk = [0u8; 16];
            chunk[..rest.len()].copy_from_slice(rest);
            let words = f32_words(chunk, scale, offset, divisor);
            for (out, word) in out_rest
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(words.as_chunks::<4>().0)
            {
                *out = *word;
            }
        }
    }

    /// The byte shuffles that gather one channel of sixteen interleaved RGB
    /// pixels. `GATHER[channel][third]` moves the channel's bytes of the
    /// `third` sixteen of the forty-eight bytes to the lanes of their pixels
    /// and zeroes the other lanes, so the three shuffled thirds OR into the
    /// channel's sixteen bytes.
    const GATHER: [[[u8; 16]; 3]; 3] = {
        let mut masks = [[[0x80; 16]; 3]; 3];
        let mut channel = 0;
        while channel < 3 {
            let mut pixel = 0;
            while pixel < 16 {
                let byte = pixel * 3 + channel;
                masks[channel][byte / 16][pixel] = (byte % 16) as u8;
                pixel += 1;
            }
            channel += 1;
        }
        masks
    };

    /// One channel's bytes of sixteen interleaved RGB pixels, by the channel's
    /// row of [`GATHER`].
    #[inline]
    #[target_feature(enable = "avx2")]
    fn gathered(pixels: [u8; 48], masks: [__m128i; 3]) -> [u8; 16] {
        let thirds: [__m128i; 3] = bytemuck::must_cast(pixels);
        bytemuck::must_cast(_mm_or_si128(
            _mm_or_si128(
                _mm_shuffle_epi8(thirds[0], masks[0]),
                _mm_shuffle_epi8(thirds[1], masks[1]),
            ),
            _mm_shuffle_epi8(thirds[2], masks[2]),
        ))
    }

    /// The first `dst.len()` bytes of `words`, for a `dst` shorter than
    /// `words`. Inline overlapping moves compile without a `memcpy` call or
    /// `vzeroupper` for every remainder.
    #[inline]
    fn store_head(dst: &mut [u8], words: &[u8; 32]) {
        copy_head(dst, words);
    }

    /// The constants of the formula for the three channels: each channel's
    /// row of [`GATHER`], its offset and its reciprocal, and the scale and
    /// the rounding bias they share.
    #[derive(Clone, Copy)]
    struct Bf16Rgb {
        masks: [[__m128i; 3]; 3],
        scale: __m256,
        offset: [__m256; 3],
        reciprocal: [__m256; 3],
        bias: __m256i,
    }

    impl Bf16Rgb {
        /// Constants of the formula for one scale, per-channel offset, and
        /// per-channel reciprocal.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn new(scale: f32, offset: [f32; 3], reciprocal: [f32; 3]) -> Self {
            let [red, green, blue] = offset;
            let offset = [
                _mm256_set1_ps(red),
                _mm256_set1_ps(green),
                _mm256_set1_ps(blue),
            ];
            let [red, green, blue] = reciprocal;
            let reciprocal = [
                _mm256_set1_ps(red),
                _mm256_set1_ps(green),
                _mm256_set1_ps(blue),
            ];
            Self {
                masks: bytemuck::must_cast(GATHER),
                scale: _mm256_set1_ps(scale),
                offset,
                reciprocal,
                bias: _mm256_set1_epi32(0x8000),
            }
        }

        /// The three channels' words for sixteen interleaved pixels.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn words(&self, pixels: [u8; 48]) -> [[u8; 32]; 3] {
            [0, 1, 2].map(|channel| {
                bf16_words(
                    gathered(pixels, self.masks[channel]),
                    self.scale,
                    self.offset[channel],
                    self.reciprocal[channel],
                    self.bias,
                )
            })
        }
    }

    /// Each channel's `bfloat16` words for the first `cells[channel].len() /
    /// 2` pixels of `pixels`, interleaved RGB bytes that may run past them,
    /// into `cells[channel]`; the three runs are of one length. A step reads
    /// sixteen whole pixels where the slice holds them and a zero-padded
    /// copy of what is left otherwise, once for the three channels, and
    /// stores the words of the runs alone.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn write_bf16_gathered(cells: [&mut [u8]; 3], pixels: &[u8], formula: &Bf16Rgb) {
        let [red, green, blue] = cells;
        debug_assert!(red.len() == green.len() && green.len() == blue.len());
        debug_assert!(pixels.len() >= red.len() / 2 * 3);
        let (red_steps, red_tail) = red.as_chunks_mut::<32>();
        let (green_steps, green_tail) = green.as_chunks_mut::<32>();
        let (blue_steps, blue_tail) = blue.as_chunks_mut::<32>();
        let steps = red_steps.iter_mut().zip(green_steps).zip(blue_steps);
        let mut rest = pixels;
        for ((red, green), blue) in steps {
            // A whole step of cells has its sixteen pixels.
            let Some((window, after)) = rest.split_first_chunk::<48>() else {
                return;
            };
            [*red, *green, *blue] = formula.words(*window);
            rest = after;
        }
        if red_tail.is_empty() {
            return;
        }
        let window = match rest.first_chunk::<48>() {
            Some(window) => *window,
            None => {
                let mut window = [0u8; 48];
                window[..rest.len()].copy_from_slice(rest);
                window
            }
        };
        let [red, green, blue] = formula.words(window);
        store_head(red_tail, &red);
        store_head(green_tail, &green);
        store_head(blue_tail, &blue);
    }

    #[target_feature(enable = "avx2")]
    fn write_bf16_patches_avx2(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        pad: [[u8; 2]; 3],
        scale: f32,
        offset: [f32; 3],
        reciprocal: [f32; 3],
    ) {
        let formula = Bf16Rgb::new(scale, offset, reciprocal);
        layout.rows(dst, rgb, pad, |cells, pixels| {
            write_bf16_gathered(cells, pixels, &formula);
        });
    }

    #[target_feature(enable = "avx2")]
    fn write_bf16_planes_avx2(
        dst: &mut [u8],
        rgb: &[u8],
        scale: f32,
        offset: [f32; 3],
        reciprocal: [f32; 3],
    ) {
        let pixels = rgb.len() / 3;
        let plane_bytes = pixels * 2;
        assert!(
            rgb.len() == pixels * 3 && dst.len() == 3 * plane_bytes,
            "bfloat16 plane slices disagree with interleaved RGB length"
        );
        if dst.is_empty() {
            return;
        }
        let formula = Bf16Rgb::new(scale, offset, reciprocal);
        let (red, rest) = dst.split_at_mut(plane_bytes);
        let (green, blue) = rest.split_at_mut(plane_bytes);
        write_bf16_gathered([red, green, blue], rgb, &formula);
    }

    /// One byte through the formula, in the same `f32` operations and the
    /// same rounding as the vector step.
    #[inline]
    fn bf16_scalar(value: u8, scale: f32, offset: f32, reciprocal: f32) -> [u8; 2] {
        let bits = ((f32::from(value) * scale - offset) * reciprocal).to_bits();
        ((bits.wrapping_add(0x8000) >> 16) as u16).to_le_bytes()
    }

    /// One byte through the affine formula, in the same separate `f32`
    /// multiply-and-add operations and half-up rounding as the `mul_add_op`
    /// vector step (unfused, unlike `fma_op`).
    #[inline]
    fn bf16_affine_scalar(value: u8, slope: f32, intercept: f32) -> [u8; 2] {
        let bits = (f32::from(value) * slope + intercept).to_bits();
        ((bits.wrapping_add(0x8000) >> 16) as u16).to_le_bytes()
    }

    /// The formula one value at a time: the clone for a core without AVX2.
    fn write_bf16_scalar(dst: &mut [u8], src: &[u8], scale: f32, offset: f32, reciprocal: f32) {
        for (out, &value) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src) {
            *out = bf16_scalar(value, scale, offset, reciprocal);
        }
    }

    /// [`write_bf16_patches`] one value at a time: the clone for a core
    /// without AVX2.
    pub(super) fn write_bf16_patches_scalar(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        pad: [[u8; 2]; 3],
        scale: f32,
        offset: [f32; 3],
        reciprocal: [f32; 3],
    ) {
        layout.rows(dst, rgb, pad, |cells, pixels| {
            let pixels = pixels.as_chunks::<3>().0;
            for (channel, cells) in cells.into_iter().enumerate() {
                let (offset, reciprocal) = (offset[channel], reciprocal[channel]);
                for (out, pixel) in cells.as_chunks_mut::<2>().0.iter_mut().zip(pixels) {
                    *out = bf16_scalar(pixel[channel], scale, offset, reciprocal);
                }
            }
        });
    }

    fn write_bf16_planes_scalar(
        dst: &mut [u8],
        rgb: &[u8],
        scale: f32,
        offset: [f32; 3],
        reciprocal: [f32; 3],
    ) {
        let (pixels, rem) = rgb.as_chunks::<3>();
        let plane_bytes = pixels.len() * 2;
        assert!(
            rem.is_empty() && dst.len() == 3 * plane_bytes,
            "bfloat16 plane slices disagree with interleaved RGB length"
        );
        let (red, rest) = dst.split_at_mut(plane_bytes);
        let (green, blue) = rest.split_at_mut(plane_bytes);
        for (channel, plane) in [red, green, blue].into_iter().enumerate() {
            let (offset, reciprocal) = (offset[channel], reciprocal[channel]);
            for (out, pixel) in plane.as_chunks_mut::<2>().0.iter_mut().zip(pixels) {
                *out = bf16_scalar(pixel[channel], scale, offset, reciprocal);
            }
        }
    }

    fn write_f32_scalar(dst: &mut [u8], src: &[u8], scale: f32, offset: f32, divisor: f32) {
        for (out, &value) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src) {
            *out = ((f32::from(value) * scale - offset) / divisor).to_le_bytes();
        }
    }

    /// [`write_bf16_steps`] gathered directly from interleaved RGB pixels over
    /// `layout`, filling padding cells beyond the image with `pad`.
    #[multiversion(targets("x86_64+avx2"))]
    pub(super) fn write_bf16_steps_patches(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        pad: [[u8; 2]; 3],
        factor: [f32; 3],
        mean: [f32; 3],
    ) {
        kernel_or_plain!(
            write_bf16_steps_patches_avx2(dst, rgb, layout, pad, factor, mean),
            write_bf16_steps_patches_scalar(dst, rgb, layout, pad, factor, mean)
        );
    }

    macro_rules! steps_eo_ch {
        ($ch:expr, $ab:expr, $bc:expr, $f:expr, $m:expr, $bias:expr, $word:expr) => {{
            let even = _mm256_cvtepi32_ps(_mm256_or_si256(
                _mm256_shuffle_epi8($ab, bytemuck::must_cast(GATHER_EO[$ch][0][0])),
                _mm256_shuffle_epi8($bc, bytemuck::must_cast(GATHER_EO[$ch][0][1])),
            ));
            let odd = _mm256_cvtepi32_ps(_mm256_or_si256(
                _mm256_shuffle_epi8($ab, bytemuck::must_cast(GATHER_EO[$ch][1][0])),
                _mm256_shuffle_epi8($bc, bytemuck::must_cast(GATHER_EO[$ch][1][1])),
            ));
            let even = _mm256_srli_epi32::<16>(steps_bits(even, $f, $m, $bias, $word));
            let odd = steps_bits(odd, $f, $m, $bias, $word);
            bytemuck::must_cast::<__m256i, [u8; 32]>(_mm256_blend_epi16::<0b1010_1010>(even, odd))
        }};
    }

    /// Sixteen interleaved RGB pixels directly into three 32-byte stepped
    /// `bfloat16` channel runs via 256-bit `GATHER_EO`, [`steps_bits`], and
    /// `vpblendw`, with no closures so every intrinsic stays inside the
    /// `#[target_feature(enable = "avx2")]` caller without out-of-line calls
    /// or `vzeroupper`.
    macro_rules! steps_patch_words_eo {
        ($pixels:expr, $f:expr, $m:expr, $bias:expr, $word:expr) => {{
            let thirds: [__m128i; 3] = bytemuck::must_cast($pixels);
            let ab = _mm256_set_m128i(thirds[1], thirds[0]);
            let bc = _mm256_set_m128i(thirds[2], thirds[1]);
            [
                steps_eo_ch!(0, ab, bc, $f[0], $m[0], $bias, $word),
                steps_eo_ch!(1, ab, bc, $f[1], $m[1], $bias, $word),
                steps_eo_ch!(2, ab, bc, $f[2], $m[2], $bias, $word),
            ]
        }};
    }

    #[target_feature(enable = "avx2")]
    fn write_bf16_steps_patches_avx2(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        pad: [[u8; 2]; 3],
        factor: [f32; 3],
        mean: [f32; 3],
    ) {
        let factor_v = [
            _mm256_set1_ps(factor[0]),
            _mm256_set1_ps(factor[1]),
            _mm256_set1_ps(factor[2]),
        ];
        let mean_v = [
            _mm256_set1_ps(mean[0]),
            _mm256_set1_ps(mean[1]),
            _mm256_set1_ps(mean[2]),
        ];
        let bias = _mm256_set1_epi32(0x8000);
        let word = _mm256_set1_epi32(-0x1_0000);
        layout.rows(dst, rgb, pad, |[red, green, blue], pixels| {
            let (red_steps, red_tail) = red.as_chunks_mut::<32>();
            let (green_steps, green_tail) = green.as_chunks_mut::<32>();
            let (blue_steps, blue_tail) = blue.as_chunks_mut::<32>();
            let mut rest = pixels;
            for ((r, g), b) in red_steps.iter_mut().zip(green_steps).zip(blue_steps) {
                let Some((window, after)) = rest.split_first_chunk::<48>() else {
                    return;
                };
                [*r, *g, *b] = steps_patch_words_eo!(*window, factor_v, mean_v, bias, word);
                rest = after;
            }
            if red_tail.is_empty() {
                return;
            }
            let window = match rest.first_chunk::<48>() {
                Some(window) => *window,
                None => load_head::<48>(rest),
            };
            let [r, g, b] = steps_patch_words_eo!(window, factor_v, mean_v, bias, word);
            store_head(red_tail, &r);
            store_head(green_tail, &g);
            store_head(blue_tail, &b);
        });
    }

    pub(super) fn write_bf16_steps_patches_scalar(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        pad: [[u8; 2]; 3],
        factor: [f32; 3],
        mean: [f32; 3],
    ) {
        layout.rows(dst, rgb, pad, |cells, pixels| {
            let pixels = pixels.as_chunks::<3>().0;
            for (ch, cells) in cells.into_iter().enumerate() {
                let (f, m) = (factor[ch], mean[ch]);
                for (out, px) in cells.as_chunks_mut::<2>().0.iter_mut().zip(pixels) {
                    *out = ((steps_bits_scalar(px[ch], f, m) >> 16) as u16).to_le_bytes();
                }
            }
        });
    }

    /// Writes `layout`'s patches over interleaved `rgb` into `dst` as stepped
    /// `float32` words.
    #[multiversion(targets("x86_64+avx2"))]
    pub(super) fn write_f32_steps_patches(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        pad: [[u8; 2]; 3],
        factor: [f32; 3],
        mean: [f32; 3],
    ) {
        kernel_or_plain!(
            write_f32_steps_patches_avx2(dst, rgb, layout, pad, factor, mean),
            write_f32_steps_patches_scalar(dst, rgb, layout, pad, factor, mean)
        );
    }

    /// Direct 256-bit byte-gather masks for `lo_in = [bytes 0..16, bytes 12..28]`
    /// and `hi_in = [bytes 24..40, bytes 32..48]`: `GATHER_F32[channel][0=lo,1=hi]`.
    const GATHER_F32: [[[u8; 32]; 2]; 3] = {
        let mut masks = [[[0x80; 32]; 2]; 3];
        let mut ch = 0;
        while ch < 3 {
            let mut lane = 0;
            while lane < 4 {
                let b = (3 * lane + ch) as u8;
                masks[ch][0][4 * lane] = b;
                masks[ch][0][16 + 4 * lane] = b;
                masks[ch][1][4 * lane] = b;
                masks[ch][1][16 + 4 * lane] = 4 + b;
                lane += 1;
            }
            ch += 1;
        }
        masks
    };

    /// Converts 16 interleaved RGB pixels (`lo_in`, `hi_in`) for channel `$ch`
    /// into 16 contiguous stepped `float32` words.
    macro_rules! steps_f32_ch {
        ($ch:expr, $lo:expr, $hi:expr, $f:expr, $m:expr, $bias:expr, $word:expr) => {{
            let low = _mm256_cvtepi32_ps(_mm256_shuffle_epi8(
                $lo,
                bytemuck::must_cast(GATHER_F32[$ch][0]),
            ));
            let high = _mm256_cvtepi32_ps(_mm256_shuffle_epi8(
                $hi,
                bytemuck::must_cast(GATHER_F32[$ch][1]),
            ));
            bytemuck::must_cast::<[__m256i; 2], [u8; 64]>([
                _mm256_and_si256(steps_bits(low, $f, $m, $bias, $word), $word),
                _mm256_and_si256(steps_bits(high, $f, $m, $bias, $word), $word),
            ])
        }};
    }

    #[inline]
    fn store_head_64(dst: &mut [u8], words: &[u8; 64]) {
        if let Some((first, tail)) = dst.split_first_chunk_mut::<32>() {
            *first = *words.first_chunk::<32>().unwrap_or(&[0; 32]);
            copy_head(tail, &words[32..]);
        } else {
            copy_head(dst, &words[..32]);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load_f32_windows(window: &[u8; 48]) -> (__m256i, __m256i) {
        let q0: __m128i =
            bytemuck::must_cast(*window[0..16].first_chunk::<16>().unwrap_or(&[0; 16]));
        let q1: __m128i =
            bytemuck::must_cast(*window[12..28].first_chunk::<16>().unwrap_or(&[0; 16]));
        let q2: __m128i =
            bytemuck::must_cast(*window[24..40].first_chunk::<16>().unwrap_or(&[0; 16]));
        let q3: __m128i =
            bytemuck::must_cast(*window[32..48].first_chunk::<16>().unwrap_or(&[0; 16]));
        (_mm256_set_m128i(q1, q0), _mm256_set_m128i(q3, q2))
    }

    #[target_feature(enable = "avx2")]
    fn write_f32_steps_patches_avx2(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        pad: [[u8; 2]; 3],
        factor: [f32; 3],
        mean: [f32; 3],
    ) {
        let factor_v = factor.map(|v| _mm256_set1_ps(v));
        let mean_v = mean.map(|v| _mm256_set1_ps(v));
        let bias = _mm256_set1_epi32(0x8000);
        let word = _mm256_set1_epi32(-0x1_0000);
        let pad_f32 = pad.map(|w| [0, 0, w[0], w[1]]);
        layout.rows(dst, rgb, pad_f32, |[red, green, blue], pixels| {
            let (red_steps, red_tail) = red.as_chunks_mut::<64>();
            let (green_steps, green_tail) = green.as_chunks_mut::<64>();
            let (blue_steps, blue_tail) = blue.as_chunks_mut::<64>();
            let mut rest = pixels;
            for ((r, g), b) in red_steps.iter_mut().zip(green_steps).zip(blue_steps) {
                let Some((window, after)) = rest.split_first_chunk::<48>() else {
                    return;
                };
                let (lo_in, hi_in) = load_f32_windows(window);
                *r = steps_f32_ch!(0, lo_in, hi_in, factor_v[0], mean_v[0], bias, word);
                *g = steps_f32_ch!(1, lo_in, hi_in, factor_v[1], mean_v[1], bias, word);
                *b = steps_f32_ch!(2, lo_in, hi_in, factor_v[2], mean_v[2], bias, word);
                rest = after;
            }
            if red_tail.is_empty() {
                return;
            }
            let window = match rest.first_chunk::<48>() {
                Some(window) => *window,
                None => load_head::<48>(rest),
            };
            let (lo_in, hi_in) = load_f32_windows(&window);
            let r = steps_f32_ch!(0, lo_in, hi_in, factor_v[0], mean_v[0], bias, word);
            let g = steps_f32_ch!(1, lo_in, hi_in, factor_v[1], mean_v[1], bias, word);
            let b = steps_f32_ch!(2, lo_in, hi_in, factor_v[2], mean_v[2], bias, word);
            store_head_64(red_tail, &r);
            store_head_64(green_tail, &g);
            store_head_64(blue_tail, &b);
        });
    }

    pub(super) fn write_f32_steps_patches_scalar(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        pad: [[u8; 2]; 3],
        factor: [f32; 3],
        mean: [f32; 3],
    ) {
        let pad_f32 = pad.map(|w| [0, 0, w[0], w[1]]);
        layout.rows(dst, rgb, pad_f32, |cells, pixels| {
            let pixels = pixels.as_chunks::<3>().0;
            for (ch, cells) in cells.into_iter().enumerate() {
                let (f, m) = (factor[ch], mean[ch]);
                for (out, px) in cells.as_chunks_mut::<4>().0.iter_mut().zip(pixels) {
                    *out = (steps_bits_scalar(px[ch], f, m) & 0xffff_0000).to_le_bytes();
                }
            }
        });
    }

    /// [`write_bf16`] for the stepped arithmetic: the `bfloat16` words of
    /// `byte * factor - mean`, the product rounded to `bfloat16` before the
    /// mean comes off.
    #[multiversion(targets("x86_64+avx2"))]
    pub(super) fn write_bf16_steps(dst: &mut [u8], src: &[u8], factor: f32, mean: f32) {
        kernel_or_plain!(
            write_bf16_steps_avx2(dst, src, factor, mean),
            write_bf16_steps_scalar(dst, src, factor, mean)
        );
    }

    /// [`write_bf16_steps`] with each word widened to its `f32` (four bytes
    /// each).
    #[multiversion(targets("x86_64+avx2"))]
    pub(super) fn write_f32_steps(dst: &mut [u8], src: &[u8], factor: f32, mean: f32) {
        kernel_or_plain!(
            write_f32_steps_avx2(dst, src, factor, mean),
            write_f32_steps_scalar(dst, src, factor, mean)
        );
    }

    /// The bits of `value * factor - mean` for eight `f32`s with the
    /// `bfloat16` bias added, the product rounded to `bfloat16` on the way:
    /// the same bias rounds it half-up and `word` clears the half a
    /// `bfloat16` drops. The high half of each lane is the result's word.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn steps_bits(
        value: __m256,
        factor: __m256,
        mean: __m256,
        bias: __m256i,
        word: __m256i,
    ) -> __m256i {
        let product = _mm256_add_epi32(_mm256_castps_si256(_mm256_mul_ps(value, factor)), bias);
        let product = _mm256_castsi256_ps(_mm256_and_si256(product, word));
        _mm256_add_epi32(_mm256_castps_si256(_mm256_sub_ps(product, mean)), bias)
    }

    #[target_feature(enable = "avx2")]
    fn write_bf16_steps_avx2(dst: &mut [u8], src: &[u8], factor: f32, mean: f32) {
        let (chunks, rest) = src.as_chunks::<16>();
        let (out, out_rest) = dst.as_chunks_mut::<32>();
        let factor = _mm256_set1_ps(factor);
        let mean = _mm256_set1_ps(mean);
        let bias = _mm256_set1_epi32(0x8000);
        let word = _mm256_set1_epi32(-0x1_0000);
        let words = |chunk: [u8; 16]| -> [u8; 32] {
            // A 32-bit lane takes two neighbouring bytes, the even one in its
            // low half. Each is converted in its own vector; the even one's
            // word then moves down and the odd one's stands where it goes, so
            // a blend puts the sixteen in order with no pack and no permute.
            let pairs = _mm256_cvtepu8_epi16(bytemuck::must_cast(chunk));
            let even = _mm256_cvtepi32_ps(_mm256_andnot_si256(word, pairs));
            let odd = _mm256_cvtepi32_ps(_mm256_srli_epi32::<16>(pairs));
            let even = _mm256_srli_epi32::<16>(steps_bits(even, factor, mean, bias, word));
            let odd = steps_bits(odd, factor, mean, bias, word);
            bytemuck::must_cast(_mm256_blend_epi16::<0b1010_1010>(even, odd))
        };
        for (chunk, out) in chunks.iter().zip(out.iter_mut()) {
            *out = words(*chunk);
        }
        if !rest.is_empty() {
            let mut chunk = [0u8; 16];
            chunk[..rest.len()].copy_from_slice(rest);
            let tail = words(chunk);
            for (out, word) in out_rest
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(tail.as_chunks::<2>().0)
            {
                *out = *word;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    fn write_f32_steps_avx2(dst: &mut [u8], src: &[u8], factor: f32, mean: f32) {
        let (chunks, rest) = src.as_chunks::<16>();
        let (out, out_rest) = dst.as_chunks_mut::<64>();
        let factor = _mm256_set1_ps(factor);
        let mean = _mm256_set1_ps(mean);
        let bias = _mm256_set1_epi32(0x8000);
        let word = _mm256_set1_epi32(-0x1_0000);
        let words = |chunk: [u8; 16]| -> [u8; 64] {
            let [low, high] = widen(chunk);
            bytemuck::must_cast([
                _mm256_and_si256(steps_bits(low, factor, mean, bias, word), word),
                _mm256_and_si256(steps_bits(high, factor, mean, bias, word), word),
            ])
        };
        for (chunk, out) in chunks.iter().zip(out.iter_mut()) {
            *out = words(*chunk);
        }
        if !rest.is_empty() {
            let mut chunk = [0u8; 16];
            chunk[..rest.len()].copy_from_slice(rest);
            let tail = words(chunk);
            for (out, word) in out_rest
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(tail.as_chunks::<4>().0)
            {
                *out = *word;
            }
        }
    }

    /// [`steps_bits`] one value at a time, in the same `f32` operations and
    /// the same rounding: the clone for a core without AVX2.
    fn steps_bits_scalar(value: u8, factor: f32, mean: f32) -> u32 {
        let product = (f32::from(value) * factor).to_bits().wrapping_add(0x8000) & 0xffff_0000;
        (f32::from_bits(product) - mean)
            .to_bits()
            .wrapping_add(0x8000)
    }

    fn write_bf16_steps_scalar(dst: &mut [u8], src: &[u8], factor: f32, mean: f32) {
        for (out, &value) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src) {
            *out = ((steps_bits_scalar(value, factor, mean) >> 16) as u16).to_le_bytes();
        }
    }

    fn write_f32_steps_scalar(dst: &mut [u8], src: &[u8], factor: f32, mean: f32) {
        for (out, &value) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src) {
            *out = (steps_bits_scalar(value, factor, mean) & 0xffff_0000).to_le_bytes();
        }
    }

    /// Broadcast shuffle masks for bytes `0..8` and `8..16` of `(chunk, chunk)`.
    const BCAST_RUN: [[u8; 32]; 2] = {
        let (mut m, mut i) = ([[0u8; 32]; 2], 0);
        while i < 32 {
            (m[0][i], m[1][i], i) = ((i / 4) as u8, (8 + i / 4) as u8, i + 1);
        }
        m
    };

    /// Gather-broadcast masks for sequential RGB pixels 0..8 and 8..16.
    const GATHER_BCAST: [[[[u8; 32]; 2]; 2]; 3] = {
        let (mut m, mut ch) = ([[[[0x80; 32]; 2]; 2]; 3], 0);
        while ch < 3 {
            let mut i = 0;
            while i < 32 {
                let (lo, hi) = (3 * (i / 4) + ch, 3 * (8 + i / 4) + ch);
                m[ch][0][lo / 16][i] = (lo % 16) as u8;
                m[ch][1][(hi - 16) / 16][i] = ((hi - 16) % 16) as u8;
                i += 1;
            }
            ch += 1;
        }
        m
    };

    /// Copies `dst.len()` (`<= 64`) leading bytes from `src` inline inside AVX2 kernels.
    #[inline(always)]
    fn store_f32_head(dst: &mut [u8], src: &[u8; 64]) {
        debug_assert!(dst.len() <= 64);
        if let Some(rest) = dst.len().checked_sub(32) {
            dst[..32].copy_from_slice(&src[..32]);
            copy_head(&mut dst[32..], &src[32..32 + rest]);
        } else {
            copy_head(dst, &src[..dst.len()]);
        }
    }

    macro_rules! f32_bcast_8 {
        ($u:expr, $one:expr, $s:expr, $i:expr, $op:ident) => {{
            let f = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_srli_epi32::<2>($u), $one));
            bytemuck::must_cast::<__m256, [u8; 32]>($op!(f, $s, $i))
        }};
    }

    macro_rules! write_f32_broadcast_run_body {
        ($dst:expr, $src:expr, $slope:expr, $intercept:expr, $op:ident) => {{
            let n = $src.len().min($dst.len() / 4);
            let (src, dst) = (&$src[..n], &mut $dst[..n * 4]);
            let (sl, ic) = (_mm256_set1_ps($slope), _mm256_set1_ps($intercept));
            let (one, [lo_m, hi_m]): (_, [__m256i; 2]) =
                (_mm256_set1_epi32(1), bytemuck::must_cast(BCAST_RUN));
            macro_rules! run16 {
                ($c:expr) => {{
                    let c: __m128i = bytemuck::must_cast($c);
                    let v = _mm256_set_m128i(c, c);
                    bytemuck::must_cast::<[[u8; 32]; 2], [u8; 64]>([
                        f32_bcast_8!(_mm256_shuffle_epi8(v, lo_m), one, sl, ic, $op),
                        f32_bcast_8!(_mm256_shuffle_epi8(v, hi_m), one, sl, ic, $op),
                    ])
                }};
            }
            let ((c32, r32), (o128, or128)) = (src.as_chunks::<32>(), dst.as_chunks_mut::<128>());
            for (c, o) in c32.iter().zip(o128) {
                let [c0, c1]: [[u8; 16]; 2] = bytemuck::must_cast(*c);
                *o = bytemuck::must_cast([run16!(c0), run16!(c1)]);
            }
            let ((c16, rest), (o64, orest)) = (r32.as_chunks::<16>(), or128.as_chunks_mut::<64>());
            for (c, o) in c16.iter().zip(o64) {
                *o = run16!(*c);
            }
            if !rest.is_empty() {
                store_f32_head(orest, &run16!(load_head::<16>(rest)));
            }
        }};
    }

    macro_rules! write_f32_broadcast_patches_body {
        ($dst:expr, $rgb:expr, $layout:expr, $pad:expr, $slope:expr, $intercept:expr, $op:ident) => {{
            let slope = $slope.map(|v| _mm256_set1_ps(v));
            let (intercept, one) = ($intercept.map(|v| _mm256_set1_ps(v)), _mm256_set1_epi32(1));
            macro_rules! patch16 {
                ($px:expr) => {{
                    let t: [__m128i; 3] = bytemuck::must_cast($px);
                    let [aa, bb, cc] = t.map(|v| _mm256_set_m128i(v, v));
                    macro_rules! ch_out {
                        ($ch:expr) => {{
                            let m = GATHER_BCAST[$ch];
                            let u0 = _mm256_or_si256(
                                _mm256_shuffle_epi8(aa, bytemuck::must_cast(m[0][0])),
                                _mm256_shuffle_epi8(bb, bytemuck::must_cast(m[0][1])),
                            );
                            let u1 = _mm256_or_si256(
                                _mm256_shuffle_epi8(bb, bytemuck::must_cast(m[1][0])),
                                _mm256_shuffle_epi8(cc, bytemuck::must_cast(m[1][1])),
                            );
                            bytemuck::must_cast::<[[u8; 32]; 2], [u8; 64]>([
                                f32_bcast_8!(u0, one, slope[$ch], intercept[$ch], $op),
                                f32_bcast_8!(u1, one, slope[$ch], intercept[$ch], $op),
                            ])
                        }};
                    }
                    [ch_out!(0), ch_out!(1), ch_out!(2)]
                }};
            }
            $layout.rows($dst, $rgb, $pad, |[red, green, blue], mut rest| {
                let (rs, rt) = red.as_chunks_mut::<64>();
                let (gs, gt) = green.as_chunks_mut::<64>();
                let (bs, bt) = blue.as_chunks_mut::<64>();
                for ((r, g), b) in rs.iter_mut().zip(gs).zip(bs) {
                    let Some((win, after)) = rest.split_first_chunk::<48>() else {
                        return;
                    };
                    [*r, *g, *b] = patch16!(*win);
                    rest = after;
                }
                if !rt.is_empty() {
                    let win = rest
                        .first_chunk::<48>()
                        .copied()
                        .unwrap_or_else(|| load_head::<48>(rest));
                    let [r, g, b] = patch16!(win);
                    store_f32_head(rt, &r);
                    store_f32_head(gt, &g);
                    store_f32_head(bt, &b);
                }
            });
        }};
    }

    #[target_feature(enable = "avx2,fma")]
    fn f32_bcast_run_fma(d: &mut [u8], s: &[u8], sl: f32, ic: f32) {
        write_f32_broadcast_run_body!(d, s, sl, ic, fma_op);
    }

    #[target_feature(enable = "avx2")]
    fn f32_bcast_run_avx2(d: &mut [u8], s: &[u8], sl: f32, ic: f32) {
        write_f32_broadcast_run_body!(d, s, sl, ic, mul_add_op);
    }

    /// Converts contiguous byte run `src` into `f32` bytes via broadcast math.
    #[multiversion(targets("x86_64+avx2+fma", "x86_64+avx2"))]
    pub(super) fn write_f32_broadcast_run(dst: &mut [u8], src: &[u8], slope: f32, intercept: f32) {
        affine_dispatch!(
            f32_bcast_run_fma(dst, src, slope, intercept),
            f32_bcast_run_avx2(dst, src, slope, intercept),
            for (o, &v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src) {
                *o = f32_broadcast_scalar(v, slope, intercept);
            }
        );
    }

    #[inline]
    fn f32_broadcast_scalar(value: u8, slope: f32, intercept: f32) -> [u8; 4] {
        ((((u32::from(value) * 0x0101_0101) >> 2) + 1) as f32 * slope + intercept).to_le_bytes()
    }

    type F32PatchCfg<'a> = (&'a [[u8; 4]; 3], &'a [f32; 3], &'a [f32; 3]);

    #[target_feature(enable = "avx2,fma")]
    fn f32_p_fma(d: &mut [u8], r: &[u8], l: &PatchGrid, c: F32PatchCfg<'_>) {
        write_f32_broadcast_patches_body!(d, r, l, *c.0, *c.1, *c.2, fma_op);
    }

    #[target_feature(enable = "avx2")]
    fn f32_p_avx2(d: &mut [u8], r: &[u8], l: &PatchGrid, c: F32PatchCfg<'_>) {
        write_f32_broadcast_patches_body!(d, r, l, *c.0, *c.1, *c.2, mul_add_op);
    }

    /// Writes `layout`'s patches from interleaved RGB `rgb` via broadcast math.
    #[multiversion(targets("x86_64+avx2+fma", "x86_64+avx2"))]
    pub(super) fn write_f32_broadcast_patches(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        pad: [[u8; 4]; 3],
        affine: ([f32; 3], [f32; 3]),
    ) {
        affine_dispatch!(
            f32_p_fma(dst, rgb, layout, (&pad, &affine.0, &affine.1)),
            f32_p_avx2(dst, rgb, layout, (&pad, &affine.0, &affine.1)),
            layout.rows(dst, rgb, pad, |cells, pixels| {
                let pixels = pixels.as_chunks::<3>().0;
                for (ch, cells) in cells.into_iter().enumerate() {
                    for (out, px) in cells.as_chunks_mut::<4>().0.iter_mut().zip(pixels) {
                        *out = f32_broadcast_scalar(px[ch], affine.0[ch], affine.1[ch]);
                    }
                }
            })
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_arch = "x86_64")]
    use crate::test_support::lcg_bytes;

    /// Every byte of every channel through tables with 256 distinct entries,
    /// with blocks shorter and longer than a vector and an odd number of
    /// blocks: the written words are the tables' entries in the per-element
    /// order `tables[(index / block) % 3][byte]`.
    #[test]
    fn every_byte_of_every_channel_maps_through_its_table() {
        let tables: [[u16; 256]; 3] = std::array::from_fn(|channel| {
            std::array::from_fn(|value| {
                (value as u16).wrapping_mul(0x9e37) ^ ((channel as u16) << 13)
            })
        });
        let wide: [[u32; 256]; 3] = std::array::from_fn(|channel| {
            std::array::from_fn(|value| {
                (value as u32).wrapping_mul(0x9e37_79b9) ^ ((channel as u32) << 29)
            })
        });
        for block in [1usize, 7, 16, 17, 512] {
            let src: Vec<u8> = (0..3 * block * 3 + 5)
                .map(|i| (i * 131 % 256) as u8)
                .collect();
            let mut dst = vec![0u8; src.len() * 2];
            write_u16(&mut dst, &src, block, &tables);
            let expected: Vec<u8> = src
                .iter()
                .enumerate()
                .flat_map(|(i, &v)| tables[(i / block) % 3][v as usize].to_le_bytes())
                .collect();
            assert_eq!(dst, expected, "u16, block {block}");
            let mut dst = vec![0u8; src.len() * 4];
            write_u32(&mut dst, &src, block, &wide);
            let expected: Vec<u8> = src
                .iter()
                .enumerate()
                .flat_map(|(i, &v)| wide[(i / block) % 3][v as usize].to_le_bytes())
                .collect();
            assert_eq!(dst, expected, "u32, block {block}");
        }
    }

    /// One channel of interleaved pixels takes the values its bytes take as
    /// a run: every byte of every channel, in every float dtype, into a
    /// buffer that held other bytes.
    #[test]
    fn a_channel_of_interleaved_pixels_is_written_as_its_run() {
        let norm = PixelNorm {
            scale: 1.0,
            offset: [123.675, 116.28, 103.53],
            divisor: [58.395, 57.12, 57.375],
            channel_block: 16,
        };
        let pixels: Vec<[u8; 3]> = (0..=255u8)
            .map(|value| [value, value.wrapping_mul(7), 255 - value])
            .collect();
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            let writer = WireWriter::new(&norm, dtype).unwrap();
            for channel in 0..3 {
                let run: Vec<u8> = pixels.iter().map(|pixel| pixel[channel]).collect();
                let mut expected = vec![0u8; run.len() * writer.element_size()];
                writer.write_run(&mut expected, &run, channel);
                let mut written = vec![0xAAu8; expected.len()];
                writer.write_channel(&mut written, &pixels, channel);
                assert_eq!(written, expected, "{dtype}, channel {channel}");
            }
        }
    }

    /// A normalization with three distinct channels whose tables the vector
    /// formula reproduces.
    fn three_channel_norm() -> PixelNorm {
        let into_bytes = (1.0_f64 / (1.0 / 255.0)) as f32;
        PixelNorm {
            scale: 1.0,
            offset: [
                0.481_454_66_f64 as f32 * into_bytes,
                0.457_827_5_f64 as f32 * into_bytes,
                0.408_210_73_f64 as f32 * into_bytes,
            ],
            divisor: [
                0.268_629_54_f64 as f32 * into_bytes,
                0.261_302_58_f64 as f32 * into_bytes,
                0.275_777_11_f64 as f32 * into_bytes,
            ],
            channel_block: 1,
        }
    }

    /// The bytes of an image whose channels differ and that holds every byte
    /// value.
    fn image_bytes(layout: &PatchGrid) -> Vec<u8> {
        (0..layout.image.0 * layout.image.1 * 3)
            .map(|index| (index * 131 + index / 3 * 17 + 5) as u8)
            .collect()
    }

    /// The patches of `layout` cell by cell, each cell looked up on its own:
    /// `word(channel, byte)` for a cell on the image, the word of a zero byte
    /// beyond it.
    fn patches_by_cell(
        rgb: &[u8],
        layout: &PatchGrid,
        word: impl Fn(usize, u8) -> Vec<u8>,
    ) -> Vec<u8> {
        let (image_w, image_h) = layout.image;
        let patch = layout.patch;
        let mut cells = Vec::new();
        for grid_y in 0..layout.grid.1 {
            for grid_x in 0..layout.grid.0 {
                for channel in 0..3 {
                    for y in grid_y * patch..(grid_y + 1) * patch {
                        for x in grid_x * patch..(grid_x + 1) * patch {
                            let byte = if x < image_w && y < image_h {
                                rgb[(y * image_w + x) * 3 + channel]
                            } else {
                                0
                            };
                            cells.extend(word(channel, byte));
                        }
                    }
                }
            }
        }
        cells
    }

    /// Grids that cover their image exactly, that run past its right and
    /// bottom edges inside a patch, and that hold a column and a row wholly
    /// beyond it, for patch sides below, at and above a vector step.
    fn patch_layouts() -> Vec<PatchGrid> {
        [1usize, 2, 5, 7, 8, 14, 15, 16, 17, 31, 32, 33, 40]
            .into_iter()
            .flat_map(|patch| {
                [
                    PatchGrid {
                        image: (2 * patch, 2 * patch),
                        grid: (2, 2),
                        patch,
                    },
                    PatchGrid {
                        image: ((2 * patch).max(2) - 1, (2 * patch).max(2) - 1),
                        grid: (2, 2),
                        patch,
                    },
                    PatchGrid {
                        image: (patch + 1, 1),
                        grid: (3, 2),
                        patch,
                    },
                ]
            })
            .collect()
    }

    /// A grid of patches over interleaved pixels takes the tables' words on
    /// the formula's path: every cell of every layout, into a buffer that held
    /// other bytes, where the writer has a formula (`bfloat16` on a core with
    /// the vector unit). A writer without one says so and leaves the buffer as
    /// it was.
    #[test]
    fn a_grid_of_patches_takes_the_tables_words_in_every_layout() {
        let norm = three_channel_norm();
        let table = norm.table_f32();
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            let writer = WireWriter::new(&norm, dtype).unwrap();
            #[cfg(target_arch = "x86_64")]
            let by_formula = matches!(dtype, EncoderDtype::BFloat16) && vector::detected();
            #[cfg(not(target_arch = "x86_64"))]
            let by_formula = false;
            assert_eq!(
                WireWriter::for_patches(&norm, dtype).is_some(),
                by_formula,
                "{dtype}"
            );
            let word = |channel: usize, byte: u8| {
                let value = table[channel][usize::from(byte)];
                match dtype {
                    EncoderDtype::BFloat16 => f32_to_bf16_bits(value).to_le_bytes().to_vec(),
                    EncoderDtype::Float16 => f32_to_f16_bits(value).to_le_bytes().to_vec(),
                    _ => value.to_le_bytes().to_vec(),
                }
            };
            for layout in patch_layouts() {
                let rgb = image_bytes(&layout);
                let untouched = vec![0xAAu8; layout.cells().unwrap() * writer.element_size()];
                let expected = if by_formula {
                    patches_by_cell(&rgb, &layout, word)
                } else {
                    untouched.clone()
                };
                let mut written = untouched;
                let wrote = writer.write_patches(&mut written, &rgb, &layout);
                assert_eq!(wrote, by_formula, "{dtype}, {layout:?}");
                assert!(written == expected, "{dtype}, {layout:?}");
            }
        }
    }

    /// The clone of the patch formula for a core without the vector unit
    /// writes the words the vector clone writes: the tables'.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_patch_formula_one_value_at_a_time_writes_the_tables_words() {
        let norm = three_channel_norm();
        let table = norm.table_f32();
        let word = |channel: usize, byte: u8| {
            f32_to_bf16_bits(table[channel][usize::from(byte)])
                .to_le_bytes()
                .to_vec()
        };
        let pad = [0, 1, 2].map(|channel: usize| f32_to_bf16_bits(table[channel][0]).to_le_bytes());
        for layout in patch_layouts() {
            let rgb = image_bytes(&layout);
            let expected = patches_by_cell(&rgb, &layout, word);
            let mut written = vec![0xAAu8; expected.len()];
            vector::write_bf16_patches_scalar(
                &mut written,
                &rgb,
                &layout,
                pad,
                norm.scale,
                norm.offset,
                norm.divisor.map(|divisor| 1.0 / divisor),
            );
            assert!(written == expected, "{layout:?}");
        }
    }

    /// Grids several patches across and down, for patch sides below, at and
    /// above one vector step and across several. The first image of each pair
    /// ends inside its last patch on both axes (at a patch side of 3 it runs
    /// two pixels past the grid's right edge instead); the second ends one
    /// pixel inside its last patch across and fills the grid's height. A
    /// patch row's pixels run on into the rest of its image row and the next.
    #[cfg(target_arch = "x86_64")]
    fn tall_layouts() -> Vec<PatchGrid> {
        [3usize, 14, 16, 18, 33, 48]
            .into_iter()
            .flat_map(|patch| {
                [
                    PatchGrid {
                        image: (3 * patch + 5, 3 * patch + 2),
                        grid: (4, 4),
                        patch,
                    },
                    PatchGrid {
                        image: (5 * patch - 1, 3 * patch),
                        grid: (5, 3),
                        patch,
                    },
                ]
            })
            .collect()
    }

    /// Every cell of the three channel blocks of every patch of a tall grid
    /// takes its own channel's word of its own pixel, and a cell beyond the
    /// image its channel's word of a zero byte: on the vector path where the
    /// core has it, and on the clone without it. The image's bytes come from
    /// a generator, not a pattern, so they repeat with no period inside an
    /// image: a patch row or a block that took a neighbor's pixels, another
    /// row's or another channel's words writes other words in some of its
    /// cells (one cell alone can match by chance).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn each_channel_block_of_a_tall_grid_takes_the_words_of_its_own_pixels() {
        let norm = three_channel_norm();
        let table = norm.table_f32();
        let word = |channel: usize, byte: u8| {
            f32_to_bf16_bits(table[channel][usize::from(byte)])
                .to_le_bytes()
                .to_vec()
        };
        let pad = [0, 1, 2].map(|channel: usize| f32_to_bf16_bits(table[channel][0]).to_le_bytes());
        let formula = WireWriter::for_patches(&norm, EncoderDtype::BFloat16);
        assert_eq!(formula.is_some(), vector::detected());
        for (seed, layout) in (1..).zip(tall_layouts()) {
            let rgb = lcg_bytes(layout.image_bytes().unwrap(), seed);
            let expected = patches_by_cell(&rgb, &layout, word);
            if let Some(formula) = &formula {
                let mut written = vec![0xAAu8; expected.len()];
                assert!(formula.write_patches(&mut written, &rgb, &layout));
                assert!(written == expected, "vector, {layout:?}");
            }
            let mut written = vec![0xAAu8; expected.len()];
            vector::write_bf16_patches_scalar(
                &mut written,
                &rgb,
                &layout,
                pad,
                norm.scale,
                norm.offset,
                norm.divisor.map(|divisor| 1.0 / divisor),
            );
            assert!(written == expected, "one value at a time, {layout:?}");
        }
    }

    /// The patch formula over a wire buffer `wire_short` bytes and an image
    /// `image_short` bytes shorter than the layout's.
    #[cfg(target_arch = "x86_64")]
    fn walk_short_slices(wire_short: usize, image_short: usize) {
        let norm = three_channel_norm();
        let layout = PatchGrid {
            image: (5, 3),
            grid: (2, 1),
            patch: 4,
        };
        let rgb = image_bytes(&layout);
        let mut wire = vec![0xAAu8; layout.cells().unwrap() * 2 - wire_short];
        vector::write_bf16_patches_scalar(
            &mut wire,
            &rgb[..rgb.len() - image_short],
            &layout,
            [[0; 2]; 3],
            norm.scale,
            norm.offset,
            norm.divisor.map(|divisor| 1.0 / divisor),
        );
    }

    /// A wire buffer shorter than the grid's cells stops the walk at its
    /// length check; the chunk iterators alone would end in silence.
    #[cfg(target_arch = "x86_64")]
    #[test]
    #[should_panic(expected = "a patch grid over slices of other lengths")]
    fn a_patch_walk_over_a_short_wire_buffer_stops_at_its_length_check() {
        walk_short_slices(2, 0);
    }

    /// An image shorter than its size stops the walk the same way.
    #[cfg(target_arch = "x86_64")]
    #[test]
    #[should_panic(expected = "a patch grid over slices of other lengths")]
    fn a_patch_walk_over_a_short_image_stops_at_its_length_check() {
        walk_short_slices(0, 3);
    }

    /// The patch formula over empty slices, for a layout one of whose counts
    /// overflows `usize`.
    #[cfg(target_arch = "x86_64")]
    fn walk_empty_slices(layout: PatchGrid) {
        let norm = three_channel_norm();
        vector::write_bf16_patches_scalar(
            &mut [],
            &[],
            &layout,
            [[0; 2]; 3],
            norm.scale,
            norm.offset,
            norm.divisor.map(|divisor| 1.0 / divisor),
        );
    }

    /// A grid whose cells overflow `usize` stops the walk at its length
    /// check: a wrapped count (here zero) would pass it over an empty buffer.
    #[cfg(target_arch = "x86_64")]
    #[test]
    #[should_panic(expected = "a patch grid over slices of other lengths")]
    fn a_grid_whose_cells_overflow_stops_at_the_length_check() {
        let half = 1 << (usize::BITS / 2);
        walk_empty_slices(PatchGrid {
            image: (0, 0),
            grid: (half, half),
            patch: 1,
        });
    }

    /// An image whose bytes overflow `usize` stops the walk the same way.
    #[cfg(target_arch = "x86_64")]
    #[test]
    #[should_panic(expected = "a patch grid over slices of other lengths")]
    fn an_image_whose_bytes_overflow_stops_at_the_length_check() {
        let half = 1 << (usize::BITS / 2);
        walk_empty_slices(PatchGrid {
            image: (half, half),
            grid: (0, 1),
            patch: 1,
        });
    }

    /// Tables no formula reproduces (arbitrary words) still come out as the
    /// tables: the formula paths decline them.
    #[test]
    fn a_table_the_formula_cannot_reproduce_falls_back_to_the_lookup() {
        let norm = PixelNorm {
            scale: 1.0,
            offset: [127.5; 3],
            divisor: [127.5; 3],
            channel_block: 16,
        };
        let tables: [[u16; 256]; 3] = std::array::from_fn(|channel| {
            std::array::from_fn(|value| (value * 3 + channel) as u16)
        });
        let wide: [[u32; 256]; 3] = std::array::from_fn(|channel| {
            std::array::from_fn(|value| (value * 5 + channel) as u32)
        });
        let src: Vec<u8> = (0..3 * 16 * 2).map(|i| (i * 37 % 256) as u8).collect();
        let mut dst = vec![0u8; src.len() * 2];
        write_bf16(&mut dst, &src, 16, &norm, &tables);
        let expected: Vec<u8> = src
            .iter()
            .enumerate()
            .flat_map(|(i, &v)| tables[(i / 16) % 3][v as usize].to_le_bytes())
            .collect();
        assert_eq!(dst, expected);
        let mut dst = vec![0u8; src.len() * 4];
        write_f32(&mut dst, &src, 16, &norm, &wide);
        let expected: Vec<u8> = src
            .iter()
            .enumerate()
            .flat_map(|(i, &v)| wide[(i / 16) % 3][v as usize].to_le_bytes())
            .collect();
        assert_eq!(dst, expected);
    }

    /// On the target that has the vector path, the normalizations the
    /// pipelines run (mean and std 0.5 with rescale; the CLIP constants with
    /// rescale, both in byte units as the processors build them) take it: a
    /// rounding regression in the formula would not change the bytes (the
    /// table lookup is the fallback) but would lose the speed without a
    /// failing test, so this one fails instead.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[test]
    fn the_vector_formula_reproduces_the_tables_of_the_pipelines_normalizations() {
        if !vector::detected() {
            return;
        }

        let into_bytes = (1.0_f64 / (1.0 / 255.0)) as f32;
        let norms = [
            PixelNorm {
                scale: 1.0,
                offset: [0.5_f64 as f32 * into_bytes; 3],
                divisor: [0.5_f64 as f32 * into_bytes; 3],
                channel_block: 512,
            },
            PixelNorm {
                scale: 1.0,
                offset: [
                    0.481_454_66_f64 as f32 * into_bytes,
                    0.457_827_5_f64 as f32 * into_bytes,
                    0.408_210_73_f64 as f32 * into_bytes,
                ],
                divisor: [
                    0.268_629_54_f64 as f32 * into_bytes,
                    0.261_302_58_f64 as f32 * into_bytes,
                    0.275_777_11_f64 as f32 * into_bytes,
                ],
                channel_block: 392,
            },
        ];
        for norm in norms {
            let bf16 = norm
                .table_f32()
                .map(|channel| channel.map(f32_to_bf16_bits));
            assert!(
                Bf16Formula::reproducing(&norm, &bf16).is_some(),
                "bf16 formula declined {norm:?}"
            );
            let f32s = norm.table_f32().map(|channel| channel.map(f32::to_bits));
            assert!(
                F32Formula::reproducing(&norm, &f32s).is_some(),
                "f32 formula declined {norm:?}"
            );
        }
    }

    /// On the target that has the vector path, runs of every length from 0 to
    /// 40 bytes (whole vectors and every tail) through a normalization the
    /// formula reproduces write the tables' words, in both wire widths, with
    /// channel blocks shorter and longer than a vector.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[test]
    fn every_run_length_takes_the_tables_values_on_the_vector_path() {
        if !vector::detected() {
            return;
        }
        let into_bytes = (1.0_f64 / (1.0 / 255.0)) as f32;
        let norm = PixelNorm {
            scale: 1.0,
            offset: [0.5_f64 as f32 * into_bytes; 3],
            divisor: [0.5_f64 as f32 * into_bytes; 3],
            channel_block: 7,
        };
        let bf16 = norm
            .table_f32()
            .map(|channel| channel.map(f32_to_bf16_bits));
        let f32s = norm.table_f32().map(|channel| channel.map(f32::to_bits));
        assert!(Bf16Formula::reproducing(&norm, &bf16).is_some());
        assert!(F32Formula::reproducing(&norm, &f32s).is_some());
        for block in [7usize, 40] {
            for n in 0..=40 {
                let src: Vec<u8> = (0..n).map(|i| (i * 131 % 256) as u8).collect();
                let mut dst = vec![0u8; n * 2];
                write_bf16(&mut dst, &src, block, &norm, &bf16);
                let expected: Vec<u8> = src
                    .iter()
                    .enumerate()
                    .flat_map(|(i, &v)| bf16[(i / block) % 3][v as usize].to_le_bytes())
                    .collect();
                assert_eq!(dst, expected, "bf16, block {block}, {n} bytes");
                let mut dst = vec![0u8; n * 4];
                write_f32(&mut dst, &src, block, &norm, &f32s);
                let expected: Vec<u8> = src
                    .iter()
                    .enumerate()
                    .flat_map(|(i, &v)| f32s[(i / block) % 3][v as usize].to_le_bytes())
                    .collect();
                assert_eq!(dst, expected, "f32, block {block}, {n} bytes");
            }
        }
    }

    /// A rescale by 1/255, then a mean and std of 0.5.
    fn half_steps() -> Bf16Steps {
        Bf16Steps {
            factor: 1.0 / 255.0,
            mean: [0.5; 3],
            std: [0.5; 3],
        }
    }

    /// `table`'s words for `src` in `dtype`, one value at a time.
    fn table_words(table: &[f32; 256], src: &[u8], dtype: EncoderDtype) -> Vec<u8> {
        src.iter()
            .flat_map(|&byte| {
                let value = table[usize::from(byte)];
                match dtype {
                    EncoderDtype::BFloat16 => f32_to_bf16_bits(value).to_le_bytes().to_vec(),
                    EncoderDtype::Float16 => f32_to_f16_bits(value).to_le_bytes().to_vec(),
                    _ => value.to_le_bytes().to_vec(),
                }
            })
            .collect()
    }

    /// The steps round after every operation: every value is a `bfloat16`,
    /// byte 128 is one whole `bfloat16` step above zero where the fused
    /// formula gives half a byte step, and half of the 768 words differ from
    /// the fused formula's.
    #[test]
    fn the_steps_table_is_bfloat16_arithmetic_step_by_step() {
        let table = half_steps().table_f32();
        assert_eq!(table[0][0], -1.0);
        assert_eq!(table[0][128], 0.007_812_5);
        assert_eq!(table[0][255], 1.0);
        assert!(table
            .iter()
            .flatten()
            .all(|value| value.to_bits().trailing_zeros() >= 16));

        let fused = PixelNorm {
            scale: 1.0,
            offset: [127.5; 3],
            divisor: [127.5; 3],
            channel_block: 1,
        }
        .table_f32();
        assert_eq!(fused[0][128], 0.5 / 127.5);
        let differing = table
            .iter()
            .flatten()
            .zip(fused.iter().flatten())
            .filter(|(steps, fused)| f32_to_bf16_bits(**steps) != f32_to_bf16_bits(**fused))
            .count();
        assert_eq!(differing, 384);

        // A channel of the first one's mean and std holds the first one's
        // values; a channel of its own mean holds its own.
        let table = Bf16Steps {
            mean: [0.5, 0.25, 0.5],
            ..half_steps()
        }
        .table_f32();
        assert_eq!(table[2], table[0]);
        assert_eq!((table[1][0], table[1][255]), (-0.5, 1.5));
    }

    /// On x86-64 the stepped formula reproduces the table of a std that is a
    /// power of two, for the `bfloat16` and the `f32` wire, and a run of any
    /// length (whole vectors, every tail, all 256 bytes) takes the table's
    /// words through it.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_stepped_formula_writes_the_tables_words_at_every_run_length() {
        if !avx2::detected() {
            return;
        }
        let steps = half_steps();
        let table = steps.table_f32();
        for dtype in [EncoderDtype::BFloat16, EncoderDtype::Float32] {
            let writer = StepsWriter::new(&steps, dtype).unwrap();
            assert!(
                matches!(writer, StepsWriter::Formula(_)),
                "{dtype}: no formula"
            );
            for len in (0..=67).chain([256, 259]) {
                let src: Vec<u8> = (0..len).map(|i: usize| (i * 37 + len) as u8).collect();
                let mut dst = vec![0xa5; len * writer.element_size()];
                writer.write_run(&mut dst, &src, 1);
                assert_eq!(
                    dst,
                    table_words(&table[1], &src, dtype),
                    "{dtype}, {len} bytes"
                );
            }
        }
    }

    /// A block that is not its run's length is refused on either arm: the
    /// vector formula would lay its tail behind the block's last whole
    /// vector, not behind the words it wrote.
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "left == right")]
    fn the_steps_writer_refuses_a_block_that_is_not_its_runs_length() {
        let writer = StepsWriter::new(&half_steps(), EncoderDtype::BFloat16).unwrap();
        let src = [0u8; 17];
        let mut dst = vec![0; (src.len() + 16) * writer.element_size()];
        writer.write_run(&mut dst, &src, 1);
    }

    /// Steps the formula does not reproduce (a std that is no power of two)
    /// and the `float16` wire, whose words are not the `bfloat16`'s, are
    /// written through the tables; the `uint8` wire has no writer.
    #[test]
    fn steps_without_a_formula_are_written_through_the_tables() {
        let uneven = Bf16Steps {
            factor: 1.0 / 255.0,
            mean: [0.485, 0.456, 0.406],
            std: [0.229, 0.224, 0.225],
        };
        let src: Vec<u8> = (0..=255).collect();
        for (steps, dtype) in [
            (uneven, EncoderDtype::BFloat16),
            (uneven, EncoderDtype::Float32),
            (uneven, EncoderDtype::Float16),
            (half_steps(), EncoderDtype::Float16),
        ] {
            let writer = StepsWriter::new(&steps, dtype).unwrap();
            // The only form a writer has on another target.
            #[cfg(target_arch = "x86_64")]
            assert!(
                matches!(writer, StepsWriter::Tables(_)),
                "{dtype}: a formula"
            );
            let table = steps.table_f32();
            for (channel, table) in table.iter().enumerate() {
                let mut dst = vec![0xa5; src.len() * writer.element_size()];
                writer.write_run(&mut dst, &src, channel);
                assert_eq!(
                    dst,
                    table_words(table, &src, dtype),
                    "{dtype}, channel {channel}"
                );
            }
        }
        assert!(StepsWriter::new(&half_steps(), EncoderDtype::Uint8).is_none());
    }

    /// All four normalization families used by the multimodal processors
    /// (CLIP, Half/SigLIP 0.5, Gemma4, and ImageNet) reproduce all 768
    /// `bfloat16` table entries bit-for-bit on both the AVX2+FMA path and the
    /// AVX2-without-FMA path; non-finite normalizations and perturbed tables
    /// are rejected.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn bf16_affine_reproduces_every_pipeline_normalization_on_fma_and_nofma() {
        if !vector::detected() {
            return;
        }
        let into_bytes = (1.0_f64 / (1.0 / 255.0)) as f32;
        let families = [
            (
                "CLIP",
                PixelNorm {
                    channel_block: 196,
                    ..three_channel_norm()
                },
            ),
            (
                "Half-0.5",
                PixelNorm {
                    scale: 1.0,
                    offset: [0.5_f64 as f32 * into_bytes; 3],
                    divisor: [0.5_f64 as f32 * into_bytes; 3],
                    channel_block: 512,
                },
            ),
            (
                "Gemma4",
                PixelNorm {
                    scale: (1.0_f64 / 255.0) as f32,
                    offset: [0.0; 3],
                    divisor: [1.0; 3],
                    channel_block: 256,
                },
            ),
            (
                "ImageNet",
                PixelNorm {
                    scale: 1.0,
                    offset: [
                        0.485_f64 as f32 * into_bytes,
                        0.456_f64 as f32 * into_bytes,
                        0.406_f64 as f32 * into_bytes,
                    ],
                    divisor: [
                        0.229_f64 as f32 * into_bytes,
                        0.224_f64 as f32 * into_bytes,
                        0.225_f64 as f32 * into_bytes,
                    ],
                    channel_block: 256,
                },
            ),
        ];
        let all_bytes: [u8; 256] = std::array::from_fn(|i| i as u8);
        for (name, norm) in families {
            let tables = norm.table_f32().map(|ch| ch.map(f32_to_bf16_bits));
            let formula = Bf16Formula::reproducing(&norm, &tables)
                .unwrap_or_else(|| panic!("{name}: formula declined"));
            assert!(formula.uses_affine(), "{name}: affine road not selected");
            let recip = norm.divisor.map(|d| 1.0 / d);
            for ch in 0..3 {
                let expected: Vec<u8> = tables[ch].iter().flat_map(|w| w.to_le_bytes()).collect();
                let mut fma_out = vec![0xA5u8; 512];
                formula.write(&mut fma_out, &all_bytes, ch);
                assert_eq!(fma_out, expected, "{name} ch {ch}: dispatched affine");

                let mut nofma_out = vec![0xA5u8; 512];
                vector::write_bf16_affine_nofma_for_test(
                    &mut nofma_out,
                    &all_bytes,
                    norm.scale * recip[ch],
                    -norm.offset[ch] * recip[ch],
                );
                assert_eq!(nofma_out, expected, "{name} ch {ch}: no-FMA AVX2 affine");
            }
            let mut bad_tables = tables;
            bad_tables[1][128] ^= 1;
            assert!(
                Bf16Formula::reproducing(&norm, &bad_tables).is_none(),
                "{name}: accepted 1-ULP mismatch"
            );
        }

        // Non-finite parameters never select the affine road.
        for bad in [
            PixelNorm {
                scale: 1.0,
                offset: [0.0; 3],
                divisor: [0.0; 3],
                channel_block: 1,
            },
            PixelNorm {
                scale: f32::INFINITY,
                offset: [0.0; 3],
                divisor: [1.0; 3],
                channel_block: 1,
            },
            PixelNorm {
                scale: 1.0,
                offset: [f32::NAN; 3],
                divisor: [1.0; 3],
                channel_block: 1,
            },
        ] {
            let tables = bad.table_f32().map(|ch| ch.map(f32_to_bf16_bits));
            assert!(Bf16Formula::reproducing(&bad, &tables).is_none_or(|f| !f.uses_affine()));
        }
    }

    /// Expected `bfloat16` patch wire bytes built directly from `tables` via
    /// [`PatchGrid::rows`], independent of any vector or three-op formula.
    #[cfg(target_arch = "x86_64")]
    fn expected_patches_from_tables(
        layout: &PatchGrid,
        rgb: &[u8],
        tables: &[[u16; 256]; 3],
    ) -> Vec<u8> {
        let pad = [0, 1, 2].map(|c| tables[c][0].to_le_bytes());
        let mut out = vec![0u8; layout.cells().unwrap() * 2];
        layout.rows(&mut out, rgb, pad, |cells, pixels| {
            let pixels = pixels.as_chunks::<3>().0;
            for (ch, row) in cells.into_iter().enumerate() {
                for (dst, px) in row.as_chunks_mut::<2>().0.iter_mut().zip(pixels) {
                    *dst = tables[ch][usize::from(px[ch])].to_le_bytes();
                }
            }
        });
        out
    }

    /// Every run length 0..=67 plus 196, 256, 392, 512 and 8192 at aligned and
    /// unaligned output offsets (with guard canaries), and patch grids covering
    /// tiny images (1x1, 2x2, 15x15), patch sides (1..=32 including 14 and 16),
    /// and cut rows at every remainder 1..=16, match the table bit-for-bit on
    /// both dispatched FMA and AVX2-without-FMA paths.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn bf16_affine_every_length_unaligned_offset_and_patch_border_matches_table() {
        if !vector::detected() {
            return;
        }
        let norm = PixelNorm {
            channel_block: 196,
            ..three_channel_norm()
        };
        let tables = norm.table_f32().map(|ch| ch.map(f32_to_bf16_bits));
        let formula = Bf16Formula::reproducing(&norm, &tables).unwrap();
        assert!(formula.uses_affine());
        let recip = norm.divisor.map(|d| 1.0 / d);
        let slope = recip.map(|r| norm.scale * r);
        let intercept = std::array::from_fn(|c| -norm.offset[c] * recip[c]);

        let lengths: Vec<usize> = (0..=67).chain([196, 256, 392, 512, 8192]).collect();
        for len in lengths {
            let src: Vec<u8> = (0..len).map(|i| ((i * 73 + 19) % 256) as u8).collect();
            let expected: Vec<u8> = src
                .iter()
                .flat_map(|&v| tables[0][usize::from(v)].to_le_bytes())
                .collect();
            for offset in 0..4 {
                let mut guarded = vec![0xA5u8; offset + len * 2 + 16];
                formula.write(&mut guarded[offset..offset + len * 2], &src, 0);
                assert!(guarded[..offset].iter().all(|&b| b == 0xA5));
                assert_eq!(&guarded[offset..offset + len * 2], expected.as_slice());
                assert!(guarded[offset + len * 2..].iter().all(|&b| b == 0xA5));

                let mut nofma_guarded = vec![0x5Au8; offset + len * 2 + 16];
                vector::write_bf16_affine_nofma_for_test(
                    &mut nofma_guarded[offset..offset + len * 2],
                    &src,
                    slope[0],
                    intercept[0],
                );
                assert!(nofma_guarded[..offset].iter().all(|&b| b == 0x5A));
                assert_eq!(
                    &nofma_guarded[offset..offset + len * 2],
                    expected.as_slice()
                );
                assert!(nofma_guarded[offset + len * 2..].iter().all(|&b| b == 0x5A));
            }
        }

        let pad = [0, 1, 2].map(|c| tables[c][0].to_le_bytes());
        let mut layouts = vec![
            PatchGrid {
                image: (1, 1),
                grid: (1, 1),
                patch: 14,
            },
            PatchGrid {
                image: (2, 2),
                grid: (1, 1),
                patch: 14,
            },
            PatchGrid {
                image: (15, 15),
                grid: (1, 1),
                patch: 16,
            },
            PatchGrid {
                image: (15, 15),
                grid: (2, 2),
                patch: 14,
            },
            PatchGrid {
                image: (28, 28),
                grid: (2, 2),
                patch: 14,
            },
            PatchGrid {
                image: (32, 32),
                grid: (2, 2),
                patch: 16,
            },
            PatchGrid {
                image: (64, 33),
                grid: (3, 2),
                patch: 28,
            },
            PatchGrid {
                image: (65, 33),
                grid: (3, 2),
                patch: 32,
            },
        ];
        for rem in 1..=16 {
            layouts.push(PatchGrid {
                image: (rem, 3),
                grid: (1, 1),
                patch: 16,
            });
            layouts.push(PatchGrid {
                image: (16 + rem, 3),
                grid: (2, 1),
                patch: 14,
            });
        }
        for layout in layouts {
            let rgb: Vec<u8> = (0..layout.image.0 * layout.image.1 * 3)
                .map(|i| ((i * 59 + 7) % 256) as u8)
                .collect();
            let bytes = layout.cells().unwrap() * 2;
            let expected = expected_patches_from_tables(&layout, &rgb, &tables);
            let mut guarded = vec![0xA5u8; 3 + bytes + 16];
            formula.write_patches(&mut guarded[3..3 + bytes], &rgb, &layout, pad);
            assert!(guarded[..3].iter().all(|&b| b == 0xA5));
            assert_eq!(&guarded[3..3 + bytes], expected.as_slice(), "{layout:?}");
            assert!(guarded[3 + bytes..].iter().all(|&b| b == 0xA5));

            let mut nofma = vec![0x5Au8; bytes];
            vector::write_bf16_patches_nofma_for_test(
                &mut nofma,
                &rgb,
                &layout,
                pad,
                (slope, intercept),
            );
            assert_eq!(nofma, expected, "no-FMA {layout:?}");
        }
    }

    /// Reusing a 4K-sized buffer for tiny outputs leaves no stale bytes, and
    /// 8 and 32 concurrent threads writing runs and patch grids match the
    /// tables bit-for-bit.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn bf16_affine_reuse_after_4k_and_concurrent_threads_match_table() {
        if !vector::detected() {
            return;
        }
        let into_bytes = (1.0_f64 / (1.0 / 255.0)) as f32;
        let norm = PixelNorm {
            scale: 1.0,
            offset: [0.5_f64 as f32 * into_bytes; 3],
            divisor: [0.5_f64 as f32 * into_bytes; 3],
            channel_block: 196,
        };
        let tables = norm.table_f32().map(|ch| ch.map(f32_to_bf16_bits));
        let writer = WireWriter::new(&norm, EncoderDtype::BFloat16).unwrap();

        // 4K reuse: write a 3840x2160 single-channel plane, verify every word
        // of the 16.6 MB output, then reuse for 15x15 and 1x1.
        let big_len = 3840 * 2160;
        let big_src: Vec<u8> = (0..big_len).map(|i| (i % 256) as u8).collect();
        let mut buf = vec![0u8; big_len * 2];
        writer.write_run(&mut buf, &big_src, 0);
        assert!(buf
            .as_chunks::<2>()
            .0
            .iter()
            .zip(&big_src)
            .all(|(word, &v)| *word == tables[0][usize::from(v)].to_le_bytes()));
        for tiny in [225usize, 4, 1] {
            let src: Vec<u8> = (0..tiny).map(|i| ((i * 37 + 91) % 256) as u8).collect();
            let expected: Vec<u8> = src
                .iter()
                .flat_map(|&v| tables[1][usize::from(v)].to_le_bytes())
                .collect();
            let sentinel_before = buf[tiny * 2..tiny * 2 + 16].to_vec();
            writer.write_run(&mut buf[..tiny * 2], &src, 1);
            assert_eq!(&buf[..tiny * 2], expected.as_slice());
            assert_eq!(&buf[tiny * 2..tiny * 2 + 16], sentinel_before.as_slice());
        }

        // 8 and 32 concurrent threads on runs and patches.
        for threads in [8usize, 32] {
            std::thread::scope(|scope| {
                for tid in 0..threads {
                    let writer = &writer;
                    let tables = &tables;
                    scope.spawn(move || {
                        let len = [1, 4, 8, 15, 16, 17, 31, 32, 33, 67, 196][tid % 11];
                        let ch = tid % 3;
                        let src: Vec<u8> = (0..len)
                            .map(|i| ((i * 41 + tid * 13) % 256) as u8)
                            .collect();
                        let mut out = vec![0u8; len * 2];
                        writer.write_run(&mut out, &src, ch);
                        let expected: Vec<u8> = src
                            .iter()
                            .flat_map(|&v| tables[ch][usize::from(v)].to_le_bytes())
                            .collect();
                        assert_eq!(out, expected);

                        let layout = PatchGrid {
                            image: (15 + (tid % 5), 14 + (tid % 3)),
                            grid: (2, 2),
                            patch: if tid % 2 == 0 { 14 } else { 16 },
                        };
                        let rgb: Vec<u8> = (0..layout.image.0 * layout.image.1 * 3)
                            .map(|i| ((i * 29 + tid) % 256) as u8)
                            .collect();
                        let mut patch_out = vec![0u8; layout.cells().unwrap() * 2];
                        assert!(writer.write_patches(&mut patch_out, &rgb, &layout));
                        let expected_patch = expected_patches_from_tables(&layout, &rgb, tables);
                        assert_eq!(patch_out, expected_patch);
                    });
                }
            });
        }
    }

    /// Checking channels 0 and 1 alone misses a mismatch on channel 2. Verify
    /// `Bf16Formula::reproducing` rejects a 1-ULP table mismatch on each of
    /// channels 0, 1, and 2, rejects affine when only channel 2 fails exactness
    /// while channels 0 and 1 are affine-exact, and keeps `WireWriter` at 48 B.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn bf16_affine_check_rejects_mismatch_in_every_channel() {
        assert_eq!(size_of::<WireWriter>(), 48);
        assert_eq!(size_of::<Option<Bf16Formula>>(), 32);
        if !vector::detected() {
            return;
        }
        let into_bytes = (1.0_f64 / (1.0 / 255.0)) as f32;
        let clip = PixelNorm {
            channel_block: 196,
            ..three_channel_norm()
        };
        let tables = clip.table_f32().map(|ch| ch.map(f32_to_bf16_bits));
        assert!(Bf16Formula::reproducing(&clip, &tables).is_some_and(|f| f.uses_affine()));
        for bad_ch in 0..3 {
            let mut bad_tables = tables;
            bad_tables[bad_ch][128] ^= 1;
            assert!(
                Bf16Formula::reproducing(&clip, &bad_tables).is_none(),
                "channel {bad_ch}: accepted 1-ULP mismatch"
            );
        }

        let ch2_only_tie = PixelNorm {
            scale: 1.0,
            offset: [
                0.5_f64 as f32 * into_bytes,
                0.5_f64 as f32 * into_bytes,
                -f32::from_bits(0x3f80_8000),
            ],
            divisor: [
                0.5_f64 as f32 * into_bytes,
                0.5_f64 as f32 * into_bytes,
                1.0,
            ],
            channel_block: 16,
        };
        let tie_tables = ch2_only_tie.table_f32().map(|ch| ch.map(f32_to_bf16_bits));
        assert!(
            Bf16Formula::reproducing(&ch2_only_tie, &tie_tables).is_none_or(|f| !f.uses_affine()),
            "channel 2 tie must reject affine"
        );
        let writer = WireWriter::new(&ch2_only_tie, EncoderDtype::BFloat16).unwrap();
        let all_bytes: [u8; 256] = std::array::from_fn(|i| i as u8);
        let expected: Vec<u8> = tie_tables[2].iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut out = vec![0u8; 512];
        writer.write_run(&mut out, &all_bytes, 2);
        assert_eq!(out, expected);
    }

    /// The AVX2-without-FMA and scalar affine paths must round as separate
    /// multiply-then-add (`byte * slope + intercept`), not fused `mul_add`,
    /// because `reproducing` checks the host's dispatched kernel.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn bf16_affine_nofma_uses_separate_mul_add_not_fma_rounding() {
        if !vector::detected() {
            return;
        }
        let slope = f32::from_bits(0x3f80_0001);
        let intercept = f32::from_bits(0x3f80_8000) - (3.0_f32 * slope);
        let sep_word = |b: u8| {
            ((f32::from(b) * slope + intercept)
                .to_bits()
                .wrapping_add(0x8000)
                >> 16) as u16
        };
        let fma_word = |b: u8| {
            (f32::from(b)
                .mul_add(slope, intercept)
                .to_bits()
                .wrapping_add(0x8000)
                >> 16) as u16
        };
        assert_ne!(sep_word(3), fma_word(3));

        let all_bytes: [u8; 256] = std::array::from_fn(|i| i as u8);
        let expected_sep: Vec<u8> = all_bytes
            .iter()
            .flat_map(|&b| sep_word(b).to_le_bytes())
            .collect();

        let mut avx2_nofma = vec![0u8; 512];
        vector::write_bf16_affine_nofma_for_test(&mut avx2_nofma, &all_bytes, slope, intercept);
        assert_eq!(avx2_nofma, expected_sep);

        let mut scalar_nofma = vec![0u8; 512];
        vector::write_bf16_affine_scalar(&mut scalar_nofma, &all_bytes, slope, intercept);
        assert_eq!(scalar_nofma, expected_sep);

        let layout = PatchGrid {
            image: (16, 1),
            grid: (1, 1),
            patch: 16,
        };
        let mut rgb = [0u8; 48];
        for px in 0..16 {
            rgb[3 * px] = px as u8;
            rgb[3 * px + 1] = px as u8;
            rgb[3 * px + 2] = px as u8;
        }
        let pad = [sep_word(0).to_le_bytes(); 3];
        let mut patch_avx2 = vec![0u8; layout.cells().unwrap() * 2];
        vector::write_bf16_patches_nofma_for_test(
            &mut patch_avx2,
            &rgb,
            &layout,
            pad,
            ([slope; 3], [intercept; 3]),
        );
        let mut patch_scalar = vec![0u8; layout.cells().unwrap() * 2];
        vector::write_bf16_patches_affine_scalar(
            &mut patch_scalar,
            &rgb,
            &layout,
            pad,
            ([slope; 3], [intercept; 3]),
        );
        assert_eq!(patch_avx2, patch_scalar);
        assert_eq!(&patch_avx2[6..8], &sep_word(3).to_le_bytes());

        let mut dispatched = vec![0u8; 512];
        vector::write_bf16_affine(&mut dispatched, &all_bytes, slope, intercept);
        if std::arch::is_x86_feature_detected!("fma") && !cfg!(target_feature = "avx2") {
            let expected_fma: Vec<u8> = all_bytes
                .iter()
                .flat_map(|&b| fma_word(b).to_le_bytes())
                .collect();
            assert_eq!(dispatched, expected_fma);
        } else {
            assert_eq!(dispatched, expected_sep);
        }
    }

    /// When both affine variants miss the table (byte 128 gives `0x3a71`
    /// instead of `0x3a70`) while the three-operation formula matches all 768
    /// entries, `Bf16Formula::reproducing` falls back to `ThreeOp` and both
    /// runs and patch grids match the table bit-for-bit.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn bf16_affine_mismatch_falls_back_to_three_op_road() {
        if !vector::detected() {
            return;
        }
        let norm = PixelNorm {
            scale: 1.0,
            offset: [127.9; 3],
            divisor: [109.0; 3],
            channel_block: 16,
        };
        let tables = norm.table_f32().map(|ch| ch.map(f32_to_bf16_bits));
        assert_eq!(tables[0][128], 0x3a70);
        let recip = 1.0_f32 / 109.0;
        let slope = norm.scale * recip;
        let intercept = -127.9_f32 * recip;
        let sep_128 = ((128.0_f32 * slope + intercept)
            .to_bits()
            .wrapping_add(0x8000)
            >> 16) as u16;
        let fma_128 = (128.0_f32
            .mul_add(slope, intercept)
            .to_bits()
            .wrapping_add(0x8000)
            >> 16) as u16;
        assert_eq!(sep_128, 0x3a71);
        assert_eq!(fma_128, 0x3a71);

        let formula =
            Bf16Formula::reproducing(&norm, &tables).expect("three-operation fallback must accept");
        assert!(!formula.uses_affine(), "affine must reject byte 128");

        let all_bytes: [u8; 256] = std::array::from_fn(|i| i as u8);
        let writer = WireWriter::new(&norm, EncoderDtype::BFloat16).unwrap();
        for (ch, table) in tables.iter().enumerate() {
            let expected: Vec<u8> = table.iter().flat_map(|w| w.to_le_bytes()).collect();
            let mut out = vec![0u8; 512];
            writer.write_run(&mut out, &all_bytes, ch);
            assert_eq!(out, expected, "ThreeOp run ch {ch}");
        }

        let layout = PatchGrid {
            image: (17, 15),
            grid: (2, 1),
            patch: 16,
        };
        let rgb: Vec<u8> = (0..layout.image.0 * layout.image.1 * 3)
            .map(|i| ((i * 37 + 11) % 256) as u8)
            .collect();
        let expected_patch = expected_patches_from_tables(&layout, &rgb, &tables);
        let mut patch_out = vec![0u8; layout.cells().unwrap() * 2];
        assert!(writer.write_patches(&mut patch_out, &rgb, &layout));
        assert_eq!(patch_out, expected_patch);
    }

    /// Pins both `Bf16Formula::write_planes` roads (`Affine` and `ThreeOp`),
    /// table fallback, no-FMA/scalar helpers, and empty/tail writes into dirty
    /// (`0xA5`) buffers.
    ///
    /// - `scale=1/255, offset=0.81, divisor=0.016` selects `Affine` (matches
    ///   all 768 table entries on both FMA and non-FMA builds; `ThreeOp` gives
    ///   `0xc219` vs table `0xc218` at byte 51), so routing `Affine` through
    ///   `ThreeOp` fails.
    /// - `scale=1.0, offset=127.9, divisor=109.0` selects `ThreeOp` (both
    ///   affine variants give `0x3a71` vs table `0x3a70` at byte 128), so
    ///   routing `ThreeOp` through `Affine` fails.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn bf16_planes_pins_affine_three_op_nofma_scalar_and_tails() {
        if !vector::detected() {
            return;
        }
        let expected_planes = |rgb: &[u8], tables: &[[u16; 256]; 3]| -> Vec<u8> {
            let pixels = rgb.as_chunks::<3>().0;
            let mut out = Vec::with_capacity(pixels.len() * 6);
            for (ch, table) in tables.iter().enumerate() {
                for px in pixels {
                    out.extend_from_slice(&table[usize::from(px[ch])].to_le_bytes());
                }
            }
            out
        };
        let make_rgb = |n: usize| -> Vec<u8> {
            (0..n)
                .flat_map(|i| {
                    [
                        (i % 256) as u8,
                        ((i * 3 + 7) % 256) as u8,
                        ((i * 5 + 13) % 256) as u8,
                    ]
                })
                .collect()
        };

        // 1. Affine-only norm (ThreeOp misses byte 51: 0xc219 vs 0xc218).
        let affine_only = PixelNorm {
            scale: 1.0 / 255.0,
            offset: [0.81; 3],
            divisor: [0.016; 3],
            channel_block: 16,
        };
        let f32_a = affine_only.table_f32();
        let u16_a = f32_a.map(|ch| ch.map(f32_to_bf16_bits));
        assert_eq!(u16_a[0][51], 0xc218);
        let recip = 1.0_f32 / 0.016;
        let three_op_51 = ((((51.0_f32 * affine_only.scale) - 0.81_f32) * recip)
            .to_bits()
            .wrapping_add(0x8000)
            >> 16) as u16;
        assert_eq!(three_op_51, 0xc219);
        let formula_a = Bf16Formula::reproducing(&affine_only, &u16_a)
            .expect("affine-only norm must be accepted");
        assert!(formula_a.uses_affine(), "expected Affine road");
        let patch_a = PatchFormula::of_table(&f32_a, &affine_only).expect("PatchFormula::of_table");

        let slope = [affine_only.scale * recip; 3];
        let intercept = [-0.81_f32 * recip; 3];
        for n in [0_usize, 1, 2, 3, 15, 16, 17, 31, 32, 33, 256] {
            let rgb = make_rgb(n);
            let want = expected_planes(&rgb, &u16_a);
            let mut got = vec![0xA5_u8; n * 6];
            patch_a.write_planes(&mut got, &rgb);
            assert_eq!(got, want, "Affine write_planes n={n}");

            let mut nofma = vec![0xA5_u8; n * 6];
            vector::write_bf16_planes_nofma_for_test(&mut nofma, &rgb, (slope, intercept));
            assert_eq!(nofma, want, "Affine no-FMA write_planes n={n}");

            let mut scalar = vec![0xA5_u8; n * 6];
            vector::write_bf16_planes_affine_scalar(&mut scalar, &rgb, (slope, intercept));
            assert_eq!(scalar, want, "Affine scalar write_planes n={n}");
        }

        // 2. ThreeOp-only norm (Affine misses byte 128: 0x3a71 vs 0x3a70).
        let three_op_only = PixelNorm {
            scale: 1.0,
            offset: [127.9; 3],
            divisor: [109.0; 3],
            channel_block: 16,
        };
        let f32_t = three_op_only.table_f32();
        let u16_t = f32_t.map(|ch| ch.map(f32_to_bf16_bits));
        let formula_t = Bf16Formula::reproducing(&three_op_only, &u16_t)
            .expect("ThreeOp-only norm must be accepted");
        assert!(!formula_t.uses_affine(), "expected ThreeOp road");
        let patch_t =
            PatchFormula::of_table(&f32_t, &three_op_only).expect("PatchFormula::of_table");
        for n in [0_usize, 1, 2, 3, 15, 16, 17, 33, 256] {
            let rgb = make_rgb(n);
            let want = expected_planes(&rgb, &u16_t);
            let mut got = vec![0xA5_u8; n * 6];
            patch_t.write_planes(&mut got, &rgb);
            assert_eq!(got, want, "ThreeOp write_planes n={n}");
        }

        // 3. LLaVA default CLIP norm takes Affine and matches across tails.
        let clip = three_channel_norm();
        let f32_c = clip.table_f32();
        let u16_c = f32_c.map(|ch| ch.map(f32_to_bf16_bits));
        let formula_c = Bf16Formula::reproducing(&clip, &u16_c).expect("CLIP must reproduce");
        assert!(formula_c.uses_affine(), "CLIP default must take Affine");
        let patch_c = PatchFormula::of_table(&f32_c, &clip).expect("CLIP PatchFormula");
        for n in [0_usize, 1, 2, 3, 15, 16, 17, 33, 256, 337] {
            let rgb = make_rgb(n);
            let want = expected_planes(&rgb, &u16_c);
            let mut got = vec![0xA5_u8; n * 6];
            patch_c.write_planes(&mut got, &rgb);
            assert_eq!(got, want, "CLIP write_planes n={n}");
        }

        // 4. Tie norm where neither kind reproduces falls back to table (`None`).
        let mut bad = f32_c;
        bad[0][128] = 0.0;
        assert!(
            PatchFormula::of_table(&bad, &clip).is_none(),
            "mismatched table must return None"
        );

        // 5. Fused vs separate multiply-add rounding separation on plane writers:
        // for byte 3, separate mul+add yields `0x3f81` while fused FMA yields
        // `0x3f80` (checked in both the 16-pixel step at index 3 and the tail
        // at index 16 across all three channels).
        let split_slope = f32::from_bits(0x3f80_0001);
        let split_intercept = f32::from_bits(0x3f80_8000) - (3.0_f32 * split_slope);
        let split_affine = ([split_slope; 3], [split_intercept; 3]);
        let mut split_rgb = vec![0u8; 17 * 3];
        for px in 0..17 {
            let b = if px == 16 { 3 } else { px as u8 };
            split_rgb[3 * px] = b;
            split_rgb[3 * px + 1] = b;
            split_rgb[3 * px + 2] = b;
        }
        let mut split_nofma = vec![0xA5u8; 17 * 6];
        vector::write_bf16_planes_nofma_for_test(&mut split_nofma, &split_rgb, split_affine);
        let mut split_scalar = vec![0xA5u8; 17 * 6];
        vector::write_bf16_planes_affine_scalar(&mut split_scalar, &split_rgb, split_affine);
        let mut split_disp = vec![0xA5u8; 17 * 6];
        vector::write_bf16_planes_affine(&mut split_disp, &split_rgb, split_affine);

        let sep_bytes = 0x3f81_u16.to_le_bytes();
        let fma_bytes = 0x3f80_u16.to_le_bytes();
        let uses_fma = std::arch::is_x86_feature_detected!("fma") && !cfg!(target_feature = "avx2");
        let want_disp = if uses_fma { fma_bytes } else { sep_bytes };
        for ch in 0..3 {
            for px in [3usize, 16] {
                let off = (ch * 17 + px) * 2;
                assert_eq!(
                    &split_nofma[off..off + 2],
                    &sep_bytes,
                    "no-FMA plane writer must use separate mul+add (0x3f81) ch={ch} px={px}"
                );
                assert_eq!(
                    &split_scalar[off..off + 2],
                    &sep_bytes,
                    "scalar plane writer must use separate mul+add (0x3f81) ch={ch} px={px}"
                );
                assert_eq!(
                    &split_disp[off..off + 2],
                    &want_disp,
                    "dispatched plane writer rounding mismatch (uses_fma={uses_fma}) ch={ch} px={px}"
                );
            }
        }
    }

    /// [`StepsPatchWriter::write_patches`] and the scalar fallback clone
    /// (`write_bf16_steps_patches_scalar`) reproduce the stepped `bfloat16`
    /// tables bit-for-bit across all 256 byte values on both shipped
    /// (`0.5 / 0.5`) and distinct-channel step sets, full and partial tiles,
    /// narrow `< 8` and `8..=15` tails, and right/bottom padding, while
    /// [`StepsWriter::patch_writer`] declines `float16`, `float32`, and
    /// non-reproducible step sets.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn bf16_steps_patches_matches_table_across_bytes_sizes_and_padding() {
        if !avx2::detected() {
            return;
        }
        let distinct_channels = Bf16Steps {
            factor: 1.0 / 255.0,
            mean: [0.5, 0.25, 0.75],
            std: [0.5, 0.25, 1.0],
        };
        for (name, steps) in [
            ("half_steps", half_steps()),
            ("distinct", distinct_channels),
        ] {
            let table_f32 = steps.table_f32();
            let tables: [[u16; 256]; 3] =
                table_f32.map(|ch| ch.map(|v| (v.to_bits() >> 16) as u16));
            let writer = StepsWriter::new(&steps, EncoderDtype::BFloat16).unwrap();
            let patch_writer = writer
                .patch_writer()
                .expect("reproducing bfloat16 steps writer offers patch_writer");
            let formula = patch_writer.formula;

            // Every byte 0..=255 in every channel (single 16x16 full patch).
            let mut ramp_rgb = vec![0u8; 16 * 16 * 3];
            for i in 0..256 {
                ramp_rgb[3 * i] = i as u8;
                ramp_rgb[3 * i + 1] = (255 - i) as u8;
                ramp_rgb[3 * i + 2] = ((i * 7 + 13) & 255) as u8;
            }
            let ramp_layout = PatchGrid {
                image: (16, 16),
                grid: (1, 1),
                patch: 16,
            };
            let ramp_expected = expected_patches_from_tables(&ramp_layout, &ramp_rgb, &tables);
            let mut ramp_out = vec![0xA5u8; ramp_layout.cells().unwrap() * 2];
            patch_writer.write_patches(&mut ramp_out, &ramp_rgb, &ramp_layout);
            assert_eq!(ramp_out, ramp_expected, "{name}: 256-byte ramp mismatch");
            let mut ramp_scalar = vec![0xA5u8; ramp_layout.cells().unwrap() * 2];
            avx2::write_bf16_steps_patches_scalar(
                &mut ramp_scalar,
                &ramp_rgb,
                &ramp_layout,
                formula.pad,
                formula.factor,
                formula.mean,
            );
            assert_eq!(
                ramp_scalar, ramp_expected,
                "{name}: scalar 256-byte ramp mismatch"
            );

            // Full tiles, narrow tails (1..=16), right-only, bottom-only, and
            // right+bottom partial tiles (including 335, 336, 337 around tile=336).
            let mut layouts = vec![
                PatchGrid {
                    image: (1, 1),
                    grid: (1, 1),
                    patch: 16,
                },
                PatchGrid {
                    image: (2, 2),
                    grid: (1, 1),
                    patch: 16,
                },
                PatchGrid {
                    image: (17, 17),
                    grid: (2, 2),
                    patch: 16,
                },
                PatchGrid {
                    image: (32, 16),
                    grid: (2, 1),
                    patch: 16,
                },
                PatchGrid {
                    image: (33, 15),
                    grid: (3, 1),
                    patch: 16,
                },
                PatchGrid {
                    image: (16, 3),
                    grid: (1, 1),
                    patch: 16,
                },
                PatchGrid {
                    image: (335, 19),
                    grid: (1, 1),
                    patch: 336,
                },
                PatchGrid {
                    image: (336, 18),
                    grid: (1, 1),
                    patch: 336,
                },
                PatchGrid {
                    image: (337, 19),
                    grid: (2, 1),
                    patch: 336,
                },
            ];
            for width in 1..=16 {
                layouts.push(PatchGrid {
                    image: (width, 3),
                    grid: (1, 1),
                    patch: 16,
                });
                layouts.push(PatchGrid {
                    image: (16 + width, 3),
                    grid: (2, 1),
                    patch: 16,
                });
            }
            for layout in layouts {
                let rgb: Vec<u8> = (0..layout.image.0 * layout.image.1 * 3)
                    .map(|i| ((i * 53 + 17) % 256) as u8)
                    .collect();
                let bytes = layout.cells().unwrap() * 2;
                let expected = expected_patches_from_tables(&layout, &rgb, &tables);
                let mut dst = vec![0x5Au8; bytes];
                patch_writer.write_patches(&mut dst, &rgb, &layout);
                crate::test_support::assert_same_bytes(
                    &dst,
                    &expected,
                    &format!("{name}: {layout:?}"),
                );
                let mut scalar_dst = vec![0xA5u8; bytes];
                avx2::write_bf16_steps_patches_scalar(
                    &mut scalar_dst,
                    &rgb,
                    &layout,
                    formula.pad,
                    formula.factor,
                    formula.mean,
                );
                crate::test_support::assert_same_bytes(
                    &scalar_dst,
                    &expected,
                    &format!("{name}: scalar {layout:?}"),
                );
            }
        }

        // Float16, Float32, and non-reproducible steps offer no patch_writer.
        for dtype in [EncoderDtype::Float16, EncoderDtype::Float32] {
            let writer = StepsWriter::new(&half_steps(), dtype).unwrap();
            assert!(writer.patch_writer().is_none());
        }
        let uneven = Bf16Steps {
            std: [0.3; 3],
            ..half_steps()
        };
        let uneven_writer = StepsWriter::new(&uneven, EncoderDtype::BFloat16).unwrap();
        assert!(uneven_writer.patch_writer().is_none());
        assert!(StepsWriter::new(&half_steps(), EncoderDtype::Uint8).is_none());
    }

    /// Twin `bfloat16` affine writer writes both temporal copies bit-for-bit
    /// equal to `write_run` across every length `0..=67`, patch-14 (`196`),
    /// patch-16 (`256`), `392`, `512`, and `8192`, at unaligned output offsets
    /// with `0xA5` guard canaries on both destinations, across dispatched FMA,
    /// AVX2-without-FMA, scalar, `Float16`, `Float32`, table-only, and
    /// `ThreeOp` fallback roads.
    #[test]
    fn bf16_affine_twin_writes_both_copies_across_lengths_offsets_and_roads() {
        let norm = PixelNorm {
            channel_block: 196,
            ..three_channel_norm()
        };
        let bf16 = WireWriter::new(&norm, EncoderDtype::BFloat16).unwrap();
        let f16 = WireWriter::new(&norm, EncoderDtype::Float16).unwrap();
        let f32w = WireWriter::new(&norm, EncoderDtype::Float32).unwrap();
        let table_only = WireWriter::of_table(&norm.table_f32(), EncoderDtype::BFloat16).unwrap();
        assert!(!f16.has_bf16_affine_twin());
        assert!(!f32w.has_bf16_affine_twin());
        assert!(!table_only.has_bf16_affine_twin());

        let lengths: Vec<usize> = (0..=67).chain([196, 256, 392, 512, 8192]).collect();
        for len in &lengths {
            let src: Vec<u8> = (0..*len).map(|i| ((i * 73 + 19) % 256) as u8).collect();
            for (tag, writer) in [
                ("bf16", &bf16),
                ("f16", &f16),
                ("f32", &f32w),
                ("table", &table_only),
            ] {
                let bytes = len * writer.element_size();
                for ch in 0..3 {
                    let mut expected = vec![0x5Au8; bytes];
                    writer.write_run(&mut expected, &src, ch);
                    for off in 0..4 {
                        let mut g0 = vec![0xA5u8; off + bytes + 16];
                        let mut g1 = vec![0xA5u8; off + bytes + 16];
                        writer.write_run_twin(
                            &mut g0[off..off + bytes],
                            &mut g1[off..off + bytes],
                            &src,
                            ch,
                        );
                        assert!(g0[..off].iter().all(|&b| b == 0xA5), "{tag} g0 pre");
                        assert!(
                            g0[off + bytes..].iter().all(|&b| b == 0xA5),
                            "{tag} g0 post"
                        );
                        assert!(g1[..off].iter().all(|&b| b == 0xA5), "{tag} g1 pre");
                        assert!(
                            g1[off + bytes..].iter().all(|&b| b == 0xA5),
                            "{tag} g1 post"
                        );
                        assert_eq!(
                            &g0[off..off + bytes],
                            expected.as_slice(),
                            "{tag} dst0 len={len} ch={ch}"
                        );
                        assert_eq!(
                            &g1[off..off + bytes],
                            expected.as_slice(),
                            "{tag} dst1 len={len} ch={ch}"
                        );
                    }
                }
            }
        }

        #[cfg(target_arch = "x86_64")]
        if vector::detected() {
            assert!(bf16.has_bf16_affine_twin());
            let tables = norm.table_f32().map(|ch| ch.map(f32_to_bf16_bits));
            let recip = norm.divisor.map(|d| 1.0 / d);
            let slope = recip.map(|r| norm.scale * r);
            let intercept: [f32; 3] = std::array::from_fn(|c| -norm.offset[c] * recip[c]);
            for len in [0, 1, 4, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 196, 256] {
                let src: Vec<u8> = (0..len).map(|i| ((i * 53 + 7) % 256) as u8).collect();
                for ch in 0..3 {
                    let expected: Vec<u8> = src
                        .iter()
                        .flat_map(|&v| tables[ch][usize::from(v)].to_le_bytes())
                        .collect();
                    let (mut n0, mut n1) = (vec![0xA5u8; len * 2], vec![0xA5u8; len * 2]);
                    vector::write_bf16_affine_twin_nofma_for_test(
                        &mut n0,
                        &mut n1,
                        &src,
                        slope[ch],
                        intercept[ch],
                    );
                    assert_eq!(n0, expected, "nofma dst0 len={len} ch={ch}");
                    assert_eq!(n1, expected, "nofma dst1 len={len} ch={ch}");
                    let (mut s0, mut s1) = (vec![0xA5u8; len * 2], vec![0xA5u8; len * 2]);
                    vector::write_bf16_affine_twin_scalar(
                        &mut s0,
                        &mut s1,
                        &src,
                        slope[ch],
                        intercept[ch],
                    );
                    assert_eq!(s0, expected, "scalar dst0 len={len} ch={ch}");
                    assert_eq!(s1, expected, "scalar dst1 len={len} ch={ch}");
                }
            }

            // Rounding-sensitive fixture where input byte 3 separates fused FMA
            // (`0x3f80`) from separate multiply-and-add (`0x3f81`) across all
            // 256 byte values on both twin destinations.
            let split_slope = f32::from_bits(0x3f80_0001);
            let split_intercept = f32::from_bits(0x3f80_8000) - (3.0_f32 * split_slope);
            let all_bytes: [u8; 256] = std::array::from_fn(|i| i as u8);
            let mut want_sep = vec![0xA5u8; 512];
            vector::write_bf16_affine_scalar(
                &mut want_sep,
                &all_bytes,
                split_slope,
                split_intercept,
            );
            assert_eq!(&want_sep[6..8], &0x3f81_u16.to_le_bytes());
            let want_fma: Vec<u8> = all_bytes
                .iter()
                .flat_map(|&b| {
                    let bits = f32::from(b).mul_add(split_slope, split_intercept).to_bits();
                    ((bits.wrapping_add(0x8000) >> 16) as u16).to_le_bytes()
                })
                .collect();
            assert_eq!(&want_fma[6..8], &0x3f80_u16.to_le_bytes());

            let (mut n0, mut n1) = (vec![0xA5u8; 512], vec![0xA5u8; 512]);
            vector::write_bf16_affine_twin_nofma_for_test(
                &mut n0,
                &mut n1,
                &all_bytes,
                split_slope,
                split_intercept,
            );
            assert_eq!(n0, want_sep, "nofma twin dst0 must use separate mul+add");
            assert_eq!(n1, want_sep, "nofma twin dst1 must use separate mul+add");

            let (mut s0, mut s1) = (vec![0xA5u8; 512], vec![0xA5u8; 512]);
            vector::write_bf16_affine_twin_scalar(
                &mut s0,
                &mut s1,
                &all_bytes,
                split_slope,
                split_intercept,
            );
            assert_eq!(
                s0, want_sep,
                "scalar twin dst0 must match bf16_affine_scalar"
            );
            assert_eq!(
                s1, want_sep,
                "scalar twin dst1 must match bf16_affine_scalar"
            );

            let (mut d0, mut d1) = (vec![0xA5u8; 512], vec![0xA5u8; 512]);
            vector::write_bf16_affine_twin(
                &mut d0,
                &mut d1,
                &all_bytes,
                split_slope,
                split_intercept,
            );
            let uses_fma =
                std::arch::is_x86_feature_detected!("fma") && !cfg!(target_feature = "avx2");
            let want_disp = if uses_fma { &want_fma } else { &want_sep };
            assert_eq!(
                &d0, want_disp,
                "dispatched twin dst0 rounding mismatch (uses_fma={uses_fma})"
            );
            assert_eq!(
                &d1, want_disp,
                "dispatched twin dst1 rounding mismatch (uses_fma={uses_fma})"
            );

            // ThreeOp norm differs from affine at byte 128 (`0x3a70` vs `0x3a71`):
            // test all 256 bytes so byte 128 is checked on both destinations and
            // verify the affine twin probe is not incremented.
            let three_op_norm = PixelNorm {
                scale: 1.0,
                offset: [127.9; 3],
                divisor: [109.0; 3],
                channel_block: 196,
            };
            let three_op_writer = WireWriter::new(&three_op_norm, EncoderDtype::BFloat16).unwrap();
            assert!(!three_op_writer.has_bf16_affine_twin());
            let mut expected = vec![0xA5u8; 512];
            three_op_writer.write_run(&mut expected, &all_bytes, 1);
            assert_eq!(
                &expected[128 * 2..128 * 2 + 2],
                &0x3a70_u16.to_le_bytes(),
                "ThreeOp byte 128 must be 0x3a70 (affine gives 0x3a71)"
            );
            let before = twin14_probe::count();
            let (mut d0, mut d1) = (vec![0xA5u8; 512], vec![0xA5u8; 512]);
            three_op_writer.write_run_twin(&mut d0, &mut d1, &all_bytes, 1);
            assert_eq!(
                twin14_probe::count() - before,
                0,
                "ThreeOp norm must not take affine twin kernel"
            );
            assert_eq!(d0, expected, "ThreeOp twin dst0 across all 256 bytes");
            assert_eq!(d1, expected, "ThreeOp twin dst1 across all 256 bytes");

            // Scalar twin also matches scalar single-run across all 256 bytes on
            // the ThreeOp norm's affine coefficients.
            let recip_t = 1.0_f32 / 109.0;
            let mut want_t = vec![0xA5u8; 512];
            vector::write_bf16_affine_scalar(&mut want_t, &all_bytes, recip_t, -127.9 * recip_t);
            let (mut t0, mut t1) = (vec![0xA5u8; 512], vec![0xA5u8; 512]);
            vector::write_bf16_affine_twin_scalar(
                &mut t0,
                &mut t1,
                &all_bytes,
                recip_t,
                -127.9 * recip_t,
            );
            assert_eq!(t0, want_t);
            assert_eq!(t1, want_t);
        }
    }

    /// Pins `StepsWriter::f32_patch_writer` and `write_f32_steps_patches_scalar`
    /// across equal and distinct channels, sizes, and padding into `0xA5` buffers.
    #[test]
    fn f32_steps_patches_matches_table_across_sizes_and_padding() {
        let distinct_channels = Bf16Steps {
            factor: 1.0 / 255.0,
            mean: [0.5, 0.125, 0.75],
            std: [0.5, 0.25, 1.0],
        };
        for (name, steps) in [
            ("half_steps", half_steps()),
            ("distinct_channels", distinct_channels),
        ] {
            let table = steps.table_f32();
            let bf16_writer = StepsWriter::new(&steps, EncoderDtype::BFloat16).unwrap();
            let f16_writer = StepsWriter::new(&steps, EncoderDtype::Float16).unwrap();
            let f32_writer = StepsWriter::new(&steps, EncoderDtype::Float32).unwrap();
            assert!(bf16_writer.f32_patch_writer().is_none(), "{name}");
            assert!(f16_writer.f32_patch_writer().is_none(), "{name}");
            assert!(f32_writer.patch_writer().is_none(), "{name}");

            #[cfg(target_arch = "x86_64")]
            let has_avx2 = avx2::detected();
            #[cfg(not(target_arch = "x86_64"))]
            let has_avx2 = false;
            assert_eq!(f32_writer.f32_patch_writer().is_some(), has_avx2, "{name}");

            if let Some(patch_writer) = f32_writer.f32_patch_writer() {
                for (image, grid, patch) in [
                    ((0usize, 0usize), (1usize, 1usize), 16usize),
                    ((1, 1), (1, 1), 16),
                    ((15, 1), (1, 1), 16),
                    ((16, 16), (1, 1), 16),
                    ((17, 15), (2, 1), 16),
                    ((31, 17), (2, 2), 16),
                    ((32, 32), (2, 2), 16),
                    ((33, 33), (3, 3), 16),
                    ((1, 1), (2, 2), 17),
                    ((335, 335), (1, 1), 336),
                    ((336, 336), (1, 1), 336),
                    ((500, 335), (2, 2), 336),
                ] {
                    let layout = PatchGrid { image, grid, patch };
                    let rgb: Vec<u8> = (0..image.0 * image.1 * 3)
                        .map(|i| ((i * 53 + 7) % 256) as u8)
                        .collect();
                    let cells = layout.cells().unwrap();
                    let mut got = vec![0xA5u8; cells * 4];
                    patch_writer.write_patches(&mut got, &rgb, &layout);

                    let mut want = Vec::with_capacity(cells * 4);
                    for ty in 0..grid.1 {
                        for tx in 0..grid.0 {
                            for ch in 0..3 {
                                for y in 0..patch {
                                    let py = ty * patch + y;
                                    for x in 0..patch {
                                        let px = tx * patch + x;
                                        let byte = if px < image.0 && py < image.1 {
                                            rgb[(py * image.0 + px) * 3 + ch]
                                        } else {
                                            0
                                        };
                                        want.extend_from_slice(
                                            &table[ch][usize::from(byte)].to_le_bytes(),
                                        );
                                    }
                                }
                            }
                        }
                    }
                    assert_eq!(got, want, "{name}: {image:?} {grid:?} patch={patch}");

                    #[cfg(target_arch = "x86_64")]
                    {
                        let formula = patch_writer.formula;
                        let mut scalar_got = vec![0xA5u8; cells * 4];
                        avx2::write_f32_steps_patches_scalar(
                            &mut scalar_got,
                            &rgb,
                            &layout,
                            formula.pad,
                            formula.factor,
                            formula.mean,
                        );
                        assert_eq!(
                            scalar_got, want,
                            "{name}: scalar {image:?} {grid:?} patch={patch}"
                        );
                    }
                }
            }
        }
    }

    /// Verifies `F16Formula` matches table words across normalizations, FMA,
    /// no-FMA, scalar, dirty guard buffers, unaligned offsets, and all lengths.
    #[test]
    #[cfg(all(
        target_arch = "x86_64",
        not(all(target_feature = "avx2", target_feature = "f16c"))
    ))]
    fn f16_formula_matches_tables_across_normalizations_lengths_and_offsets() {
        let norms = [
            ("clip", three_channel_norm()),
            (
                "gemma4",
                PixelNorm {
                    scale: 1.0 / 255.0,
                    offset: [0.0; 3],
                    divisor: [1.0; 3],
                    channel_block: 256,
                },
            ),
            (
                "sym_half",
                PixelNorm {
                    scale: 1.0 / 255.0,
                    offset: [0.5; 3],
                    divisor: [0.5; 3],
                    channel_block: 196,
                },
            ),
            (
                "imagenet",
                PixelNorm {
                    scale: 1.0 / 255.0,
                    offset: [0.485, 0.456, 0.406],
                    divisor: [0.229, 0.224, 0.225],
                    channel_block: 196,
                },
            ),
        ];
        let all_bytes: [u8; 256] = std::array::from_fn(|i| i as u8);
        for (name, norm) in &norms {
            let tables = norm.table_f32().map(|ch| ch.map(f32_to_f16_bits));
            let formula = F16Formula::for_norm(norm);
            if vector::detected_f16c() {
                let formula = formula.expect("F16C host selects F16Formula");
                for (ch, table) in tables.iter().enumerate() {
                    let want: Vec<u8> = table.iter().flat_map(|w| w.to_le_bytes()).collect();
                    let mut got = vec![0xA5u8; 512];
                    formula.write_run(&mut got, &all_bytes, ch);
                    assert_eq!(got, want, "{name} ch {ch} write_run");

                    let recip = 1.0_f32 / norm.divisor[ch];
                    let (slope, intercept) = (norm.scale * recip, -norm.offset[ch] * recip);
                    let mut nofma = vec![0xA5u8; 512];
                    vector::write_f16_affine_nofma_for_test(
                        &mut nofma, &all_bytes, slope, intercept,
                    );
                    let mut scalar = vec![0xA5u8; 512];
                    vector::write_f16_affine_scalar(&mut scalar, &all_bytes, slope, intercept);
                    assert_eq!(nofma, scalar, "{name} ch {ch} nofma vs scalar");
                    assert_eq!(nofma, want, "{name} ch {ch} nofma vs table");
                }
            } else {
                assert!(formula.is_none());
            }
        }

        if let Some(formula) = F16Formula::for_norm(&three_channel_norm()) {
            let tables = three_channel_norm()
                .table_f32()
                .map(|ch| ch.map(f32_to_f16_bits));
            for len in (0..=67usize).chain([196, 256, 512, 8192]) {
                let src: Vec<u8> = (0..len).map(|i| ((i * 53 + 11) % 256) as u8).collect();
                for (ch, table) in tables.iter().enumerate() {
                    let want: Vec<u8> = src
                        .iter()
                        .flat_map(|&v| table[usize::from(v)].to_le_bytes())
                        .collect();
                    for off in 0..4usize {
                        let mut guard = vec![0xA5u8; off + len * 2 + 16];
                        formula.write_run(&mut guard[off..off + len * 2], &src, ch);
                        assert!(guard[..off].iter().all(|&b| b == 0xA5));
                        assert_eq!(&guard[off..off + len * 2], want.as_slice());
                        assert!(guard[off + len * 2..].iter().all(|&b| b == 0xA5));
                    }
                }
            }
        }
    }

    /// Verifies missing F16C, corrupted tables, non-reproducible norms, and NaN
    /// scales decline `F16Formula`, and processors dispatch `F16Formula` on `f16`.
    #[test]
    fn f16_formula_fallbacks_and_processor_dispatch() {
        use crate::{
            vision::{
                preprocessor_config::PreProcessorConfig,
                processors::{
                    Gemma4Processor, Glm53FlashProcessor, MiniMaxM3VisionProcessor,
                    Qwen2VLProcessor, Qwen3OmniVisionProcessor, Qwen3VLProcessor,
                },
            },
            VisionPreProcessor,
        };

        let clip = three_channel_norm();
        #[cfg(all(
            target_arch = "x86_64",
            not(all(target_feature = "avx2", target_feature = "f16c"))
        ))]
        {
            let clip_tables = clip.table_f32().map(|ch| ch.map(f32_to_f16_bits));
            assert!(
                F16Formula::check(&clip, &clip_tables, false).is_none(),
                "missing F16C must decline F16Formula"
            );
            for ch in 0..3 {
                let mut bad = clip_tables;
                bad[ch][128] ^= 1;
                assert!(
                    F16Formula::check(&clip, &bad, true).is_none(),
                    "1-ULP mismatch on channel {ch} must decline"
                );
            }
        }

        // Finite norm whose affine rounding disagrees at byte 51 on both FMA and mul+add.
        let mismatch_norm = PixelNorm {
            scale: 1.0 / 255.0,
            offset: [0.2; 3],
            divisor: [0.003; 3],
            channel_block: 256,
        };
        assert!(
            F16Formula::for_norm(&mismatch_norm).is_none(),
            "non-reproducible finite norm must decline F16Formula"
        );

        // Non-finite scale declines F16Formula and keeps main's bfloat16 bytes.
        let nan_norm = PixelNorm {
            scale: f32::NAN,
            ..clip
        };
        assert!(F16Formula::for_norm(&nan_norm).is_none());
        let nan_bf16 = WireWriter::new(&nan_norm, EncoderDtype::BFloat16).unwrap();
        let nan_tables = nan_norm.table_f32().map(|ch| ch.map(f32_to_bf16_bits));
        let all_bytes: [u8; 256] = std::array::from_fn(|i| i as u8);
        let mut got_nan = vec![0u8; 512];
        nan_bf16.write_run(&mut got_nan, &all_bytes, 0);
        let want_nan: Vec<u8> = nan_tables[0].iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(got_nan, want_nan, "NaN scale keeps main's bfloat16 bytes");

        // Pin exact validation count for every constructor (reusing the verdict
        // when `with_preprocessor_config` keeps the norm, and zero on Clone/requests).
        let img = image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(28, 28, |x, y| {
            if x == 0 && y == 0 {
                image::Rgb([112, 112, 112])
            } else {
                image::Rgb([(x * 7) as u8, (y * 9) as u8, ((x ^ y) * 5) as u8])
            }
        }));
        let min_cfg = PreProcessorConfig {
            min_pixels: Some(1),
            ..Default::default()
        };
        let img_cfg = PreProcessorConfig {
            min_pixels: Some(1),
            image_mean: Some(vec![0.485, 0.456, 0.406]),
            image_std: Some(vec![0.229, 0.224, 0.225]),
            ..Default::default()
        };
        let fb_cfg = PreProcessorConfig {
            min_pixels: Some(1),
            image_mean: Some(vec![0.5, 0.5, 0.5]),
            image_std: Some(vec![0.41, 0.41, 0.41]),
            ..Default::default()
        };
        fn check_ctor<T>(label: &str, want: usize, build: impl FnOnce() -> T) -> T {
            let before = f16_formula_probe::for_norm_count();
            let out = build();
            assert_eq!(
                f16_formula_probe::for_norm_count() - before,
                want,
                "{label} validation count"
            );
            out
        }
        let q2_new = check_ctor("q2_new", 1, Qwen2VLProcessor::new);
        let q2_def = check_ctor("q2_def", 1, Qwen2VLProcessor::default);
        let q2_cfg = check_ctor("q2_cfg", 1, || {
            Qwen2VLProcessor::from_preprocessor_config(&min_cfg)
        });
        let q2_fb = check_ctor("q2_fb", 1, || {
            Qwen2VLProcessor::from_preprocessor_config(&fb_cfg)
        });
        let q3_new = check_ctor("q3_new", 1, Qwen3VLProcessor::new);
        let q3_def = check_ctor("q3_def", 1, Qwen3VLProcessor::default);
        let q3_cfg = check_ctor("q3_cfg", 1, || {
            Qwen3VLProcessor::from_preprocessor_config(&min_cfg)
        });
        let q3_for = check_ctor("q3_for_img", 1, || {
            Qwen3VLProcessor::from_config_for(&min_cfg, crate::Modality::Image)
        });
        let q3_img = check_ctor("q3_img_custom_norm", 2, || {
            Qwen3VLProcessor::from_preprocessor_config(&img_cfg)
        });
        let q3_fb = check_ctor("q3_fb_custom_norm", 2, || {
            Qwen3VLProcessor::from_preprocessor_config(&fb_cfg)
        });
        let q3_omni_new = check_ctor("q3_omni_new", 1, Qwen3OmniVisionProcessor::new);
        let q3_omni_cfg = check_ctor("q3_omni_cfg", 1, || {
            Qwen3OmniVisionProcessor::from_config_for(&min_cfg, crate::Modality::Image)
        });
        let q3_omni_fb = check_ctor("q3_omni_fb_custom_norm", 2, || {
            Qwen3OmniVisionProcessor::from_config_for(&fb_cfg, crate::Modality::Image)
        });
        let m3_new = check_ctor("m3_new", 1, MiniMaxM3VisionProcessor::new);
        let m3_cfg = check_ctor("m3_cfg", 2, || {
            MiniMaxM3VisionProcessor::from_preprocessor_config(&min_cfg).unwrap()
        });
        let m3_fb = check_ctor("m3_fb_custom_norm", 3, || {
            MiniMaxM3VisionProcessor::from_preprocessor_config(&fb_cfg).unwrap()
        });
        let g4_new = check_ctor("g4_new", 1, Gemma4Processor::new);
        let g4_def = check_ctor("g4_def", 1, Gemma4Processor::default);
        let g4_cfg = check_ctor("g4_cfg", 1, || {
            Gemma4Processor::from_config_for(&PreProcessorConfig::default(), crate::Modality::Image)
                .unwrap()
        });
        let glm_new = check_ctor("glm_new", 1, Glm53FlashProcessor::new);
        let glm_def = check_ctor("glm_def", 1, Glm53FlashProcessor::default);
        let glm_cfg = check_ctor("glm_cfg", 1, || {
            Glm53FlashProcessor::from_config_for(
                &PreProcessorConfig::default(),
                crate::Modality::Image,
            )
            .unwrap()
        });
        let glm_fb = check_ctor("glm_fb", 1, || {
            Glm53FlashProcessor::from_config_for(&fb_cfg, crate::Modality::Image).unwrap()
        });
        // Cloning copies the plain formula verdict without re-validating.
        let q3_clone = check_ctor("q3_clone", 0, || q3_cfg.clone());
        let g4_clone = check_ctor("g4_clone", 0, || g4_new.clone());
        let glm_clone = check_ctor("glm_clone", 0, || glm_cfg.clone());
        let _ = (
            &q2_fb,
            &q3_for,
            &q3_omni_new,
            &q3_omni_cfg,
            &q3_omni_fb,
            &m3_new,
            &m3_cfg,
            &m3_fb,
        );

        #[cfg(all(
            target_arch = "x86_64",
            not(all(target_feature = "avx2", target_feature = "f16c"))
        ))]
        let expect_f16 = vector::detected_f16c();
        #[cfg(not(all(
            target_arch = "x86_64",
            not(all(target_feature = "avx2", target_feature = "f16c"))
        )))]
        let expect_f16 = false;

        assert_eq!(
            F16FormulaVerdict::for_norm(&clip).formula().is_some(),
            expect_f16,
            "reproducible norm verdict must match target capability"
        );

        let fn_req = f16_formula_probe::for_norm_count();
        for (name, proc) in [
            ("q3_new", &q3_new as &dyn VisionPreProcessor),
            ("q3_def", &q3_def),
        ] {
            let want = proc
                .preprocess(&[&img])
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::Float16);
            let got = proc
                .preprocess_wire(&[&img], EncoderDtype::Float16)
                .unwrap()
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::Float16);
            assert_eq!(got, want, "{name} f16 bytes");
        }
        let procs: [(&str, &dyn VisionPreProcessor, bool); 16] = [
            ("q2_new", &q2_new, expect_f16),
            ("q2_def", &q2_def, expect_f16),
            ("q2_cfg", &q2_cfg, expect_f16),
            ("q3_cfg", &q3_cfg, expect_f16),
            ("q3_clone", &q3_clone, expect_f16),
            ("q3_img", &q3_img, expect_f16),
            ("q3_fb", &q3_fb, false),
            ("g4_new", &g4_new, expect_f16),
            ("g4_def", &g4_def, expect_f16),
            ("g4_cfg", &g4_cfg, expect_f16),
            ("g4_clone", &g4_clone, expect_f16),
            ("glm_new", &glm_new, expect_f16),
            ("glm_def", &glm_def, expect_f16),
            ("glm_cfg", &glm_cfg, expect_f16),
            ("glm_clone", &glm_clone, expect_f16),
            ("glm_fb", &glm_fb, false),
        ];

        // No request (bfloat16, first float16, repeat float16, or fallback) validates again.
        for (name, proc, expect_formula) in procs {
            let b_bf16 = f16_formula_probe::count();
            let got_bf16 = proc
                .preprocess_wire(&[&img], EncoderDtype::BFloat16)
                .unwrap()
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::BFloat16);
            let want_bf16 = proc
                .preprocess(&[&img])
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::BFloat16);
            assert_eq!(got_bf16, want_bf16, "{name} bf16 bytes");
            assert_eq!(f16_formula_probe::count() - b_bf16, 0, "{name} bf16 hits");

            let want_f16 = proc
                .preprocess(&[&img])
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::Float16);
            for rep in 0..2 {
                let b0 = f16_formula_probe::count();
                let got = proc
                    .preprocess_wire(&[&img], EncoderDtype::Float16)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .write_as(EncoderDtype::Float16);
                assert_eq!(got, want_f16, "{name} f16 rep={rep}");
                assert_eq!(
                    f16_formula_probe::count() - b0 > 0,
                    expect_formula,
                    "{name} f16 hits rep={rep}"
                );
            }
        }
        assert_eq!(
            f16_formula_probe::for_norm_count() - fn_req,
            0,
            "requests must never re-run F16Formula::for_norm"
        );
    }

    pub(super) mod f16_formula_probe {
        use std::cell::Cell;

        #[cfg(all(
            target_arch = "x86_64",
            not(all(target_feature = "avx2", target_feature = "f16c"))
        ))]
        thread_local! {
            static CALLS: Cell<usize> = const { Cell::new(0) };
        }

        thread_local! {
            static FOR_NORM_CALLS: Cell<usize> = const { Cell::new(0) };
        }

        #[cfg(all(
            target_arch = "x86_64",
            not(all(target_feature = "avx2", target_feature = "f16c"))
        ))]
        pub(crate) fn record() {
            CALLS.with(|c| c.set(c.get() + 1));
        }

        /// `F16Formula::write_run` calls on this thread; 0 where the formula is compiled out.
        pub(super) fn count() -> usize {
            #[cfg(all(
                target_arch = "x86_64",
                not(all(target_feature = "avx2", target_feature = "f16c"))
            ))]
            {
                CALLS.with(Cell::get)
            }
            #[cfg(not(all(
                target_arch = "x86_64",
                not(all(target_feature = "avx2", target_feature = "f16c"))
            )))]
            {
                0
            }
        }

        pub(crate) fn record_for_norm() {
            FOR_NORM_CALLS.with(|c| c.set(c.get() + 1));
        }

        pub(super) fn for_norm_count() -> usize {
            FOR_NORM_CALLS.with(Cell::get)
        }
    }

    /// Pins `F32PatchFormula` reproduction (uniform, distinct-channel, FMA), rejection, and writes.
    #[test]
    fn f32_patch_formula_reproduces_every_byte_and_rejects_mismatched_tables() {
        let build_levels = |mean: [f64; 3], std: [f64; 3]| -> [[[u8; 4]; 256]; 3] {
            std::array::from_fn(|ch| {
                let inv = 1.0 / std[ch];
                std::array::from_fn(|lv| {
                    let rescaled = (lv as f64 / 255.0) as f32;
                    let centred = (f64::from(rescaled) - mean[ch]) as f32;
                    ((f64::from(centred) * inv) as f32).to_le_bytes()
                })
            })
        };
        let norms = [
            ([0.5_f64; 3], [0.5_f64; 3]),
            ([0.5_f64, 0.25, 0.75], [0.5_f64, 0.5, 0.25]),
        ];
        for (mean, std) in norms {
            let levels = build_levels(mean, std);
            let formula = F32PatchFormula::reproducing(mean, std, &levels);
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                let formula = formula.expect("norm must reproduce every f32 byte");
                for ch in 0..3 {
                    let mut bad = levels;
                    bad[ch][127][0] ^= 1;
                    assert!(
                        F32PatchFormula::reproducing(mean, std, &bad).is_none(),
                        "1-ULP mismatch on channel {ch} must be rejected"
                    );
                }
                let src = lcg_bytes(65, 19);
                for len in 0..=65 {
                    for (ch, ch_levels) in levels.iter().enumerate() {
                        let mut got = vec![0xA5u8; len * 4];
                        formula.write_run(&mut got, &src[..len], ch);
                        let want: Vec<u8> = src[..len]
                            .iter()
                            .flat_map(|&b| ch_levels[usize::from(b)])
                            .collect();
                        assert_eq!(got, want, "write_run len={len} ch={ch}");
                    }
                }
                for patch in [1usize, 3, 7, 8, 14, 15, 16, 17, 20] {
                    for (w, h) in [
                        (1, 1),
                        (1, patch + 3),
                        (patch + 3, 1),
                        (2 * patch + 5, 2 * patch + 3),
                    ] {
                        let (gw, gh) = (w.div_ceil(patch), h.div_ceil(patch));
                        let layout = PatchGrid {
                            image: (w, h),
                            grid: (gw, gh),
                            patch,
                        };
                        let rgb = lcg_bytes(w * h * 3, (patch * 31 + w) as u32);
                        let mut got = vec![0xA5u8; gw * gh * 3 * patch * patch * 4];
                        formula.write_patches(&mut got, &rgb, &layout);
                        let mut want = Vec::with_capacity(got.len());
                        for py in 0..gh {
                            for px in 0..gw {
                                for ch in 0..3 {
                                    for r in 0..patch {
                                        for c in 0..patch {
                                            let (y, x) = (py * patch + r, px * patch + c);
                                            let v = if y < h && x < w {
                                                rgb[(y * w + x) * 3 + ch]
                                            } else {
                                                0
                                            };
                                            want.extend_from_slice(&levels[ch][usize::from(v)]);
                                        }
                                    }
                                }
                            }
                        }
                        assert_eq!(got, want, "write_patches patch={patch} {w}x{h}");
                    }
                }
            } else {
                assert!(formula.is_none());
            }
            #[cfg(not(target_arch = "x86_64"))]
            assert!(formula.is_none());
        }

        // std=1/255: byte 128 is 0x3f00007f with FMA vs 0x3f000000 without.
        let (fma_mean, fma_std) = ([0.5_f64; 3], [1.0 / 255.0; 3]);
        let slope = (2.0_f64.powi(-30) / fma_std[0]) as f32;
        let intercept = (-fma_mean[0] / fma_std[0]) as f32;
        let fma_levels: [[[u8; 4]; 256]; 3] =
            [std::array::from_fn(|b| ((((b as u32) * 0x0101_0101) >> 2) + 1) as f32)
                .map(|u| u.mul_add(slope, intercept).to_le_bytes()); 3];
        let sep_levels: [[[u8; 4]; 256]; 3] =
            [std::array::from_fn(|b| ((((b as u32) * 0x0101_0101) >> 2) + 1) as f32)
                .map(|u| (u * slope + intercept).to_le_bytes()); 3];
        assert_eq!(fma_levels[0][128], 0x3f00_007f_u32.to_le_bytes());
        assert_eq!(sep_levels[0][128], 0x3f00_0000_u32.to_le_bytes());
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // A build with AVX2 on for all of its code runs the scalar mul+add (`affine_dispatch!`).
            let has_fma =
                std::arch::is_x86_feature_detected!("fma") && !cfg!(target_feature = "avx2");
            let (accepted, rejected) = if has_fma {
                (&fma_levels, &sep_levels)
            } else {
                (&sep_levels, &fma_levels)
            };
            let formula = F32PatchFormula::reproducing(fma_mean, fma_std, accepted)
                .expect("active AVX2 kernel must reproduce its own rounding table");
            assert!(
                F32PatchFormula::reproducing(fma_mean, fma_std, rejected).is_none(),
                "mismatched FMA vs separate rounding table must be rejected"
            );
            // Verify gathered write_patches matches the selected rounding on every byte 0..=255.
            let (w, h, patch) = (17usize, 15usize, 14usize);
            let (gw, gh) = (w.div_ceil(patch), h.div_ceil(patch));
            let layout = PatchGrid {
                image: (w, h),
                grid: (gw, gh),
                patch,
            };
            let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i % 256) as u8).collect();
            let mut got = vec![0xA5u8; gw * gh * 3 * patch * patch * 4];
            formula.write_patches(&mut got, &rgb, &layout);
            let mut want = Vec::with_capacity(got.len());
            for py in 0..gh {
                for px in 0..gw {
                    for ch in 0..3 {
                        for r in 0..patch {
                            for c in 0..patch {
                                let (y, x) = (py * patch + r, px * patch + c);
                                let v = if y < h && x < w {
                                    rgb[(y * w + x) * 3 + ch]
                                } else {
                                    0
                                };
                                want.extend_from_slice(&accepted[ch][usize::from(v)]);
                            }
                        }
                    }
                }
            }
            assert_eq!(got, want, "gathered write_patches must match FMA selection");
        } else {
            assert!(F32PatchFormula::reproducing(fma_mean, fma_std, &fma_levels).is_none());
            assert!(F32PatchFormula::reproducing(fma_mean, fma_std, &sep_levels).is_none());
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            assert!(F32PatchFormula::reproducing(fma_mean, fma_std, &fma_levels).is_none());
            assert!(F32PatchFormula::reproducing(fma_mean, fma_std, &sep_levels).is_none());
        }
    }

    /// Pins `F32PatchFormula::write_run`'s length debug assertion on mismatched buffers.
    #[cfg(all(debug_assertions, target_arch = "x86_64"))]
    #[test]
    #[should_panic(expected = "f32 run length mismatch")]
    fn f32_patch_formula_write_run_refuses_mismatched_lengths() {
        // Built directly: the length check precedes any kernel, so no AVX2 is needed.
        let formula = F32PatchFormula {
            slope: [1.0; 3],
            intercept: [0.0; 3],
            pad: [[0; 4]; 3],
        };
        let src = [0u8; 17];
        let mut dst = vec![0u8; (src.len() + 4) * 4];
        formula.write_run(&mut dst, &src, 0);
    }
}
