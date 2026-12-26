//! Pixel bytes to wire words: the per-channel tables are the single source of values, and a vector
//! formula writes only after it reproduces them for all 768 bytes.
#![cfg_attr(target_arch = "aarch64", allow(unsafe_code))]

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use formula::Bf16Formula;
#[cfg(all(
    target_arch = "x86_64",
    not(all(target_feature = "avx2", target_feature = "f16c"))
))]
pub(crate) use formula::F16Formula;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) use formula::F32Formula;
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
pub(crate) use formula::VerifiedBf16Affine;

#[cfg(target_arch = "x86_64")]
use self::avx2 as vector;
#[cfg(target_arch = "aarch64")]
use self::neon as vector;
use crate::encoder_inputs::{f32_to_bf16_bits, f32_to_f16_bits, EncoderDtype, PixelNorm};

pub(crate) fn write_u16(dst: &mut [u8], src: &[u8], block: usize, tables: &[[u16; 256]; 3]) {
    debug_assert_eq!(dst.len(), src.len() * 2);
    for ((dst, src), table) in channel_blocks(dst, src, block, 2).zip(tables.iter().cycle()) {
        for (d, &v) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src) {
            *d = table[v as usize].to_le_bytes();
        }
    }
}

pub(crate) fn write_u32(dst: &mut [u8], src: &[u8], block: usize, tables: &[[u32; 256]; 3]) {
    debug_assert_eq!(dst.len(), src.len() * 4);
    for ((dst, src), table) in channel_blocks(dst, src, block, 4).zip(tables.iter().cycle()) {
        for (d, &v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src) {
            *d = table[v as usize].to_le_bytes();
        }
    }
}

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

/// Resolves a validated [`F16Formula`] against `tables` when [`crate::encoder_inputs::f16c_kernel_runs`] holds.
pub(crate) fn f16_formula_for_tables(
    norm: &PixelNorm,
    tables: &[[u16; 256]; 3],
) -> Option<F16Formula> {
    #[cfg(all(
        target_arch = "x86_64",
        not(all(target_feature = "avx2", target_feature = "f16c"))
    ))]
    {
        F16Formula::check(norm, tables, crate::encoder_inputs::f16c_kernel_runs())
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        not(all(target_feature = "avx2", target_feature = "f16c"))
    )))]
    {
        let _ = (norm, tables);
        None
    }
}

/// [`write_u16`] for `float16` using a pre-validated [`F16Formula`].
pub(crate) fn write_f16_formula(dst: &mut [u8], src: &[u8], block: usize, formula: F16Formula) {
    debug_assert_eq!(dst.len(), src.len() * 2);
    for ((dst, src), channel) in channel_blocks(dst, src, block, 2).zip((0..3).cycle()) {
        formula.write_run(dst, src, channel);
    }
}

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

#[cfg(test)]
pub(crate) mod patch_grid_probe {
    #[cfg(target_arch = "x86_64")]
    use std::cell::Cell;

    #[cfg(target_arch = "x86_64")]
    thread_local! {
        #[cfg(not(target_feature = "avx2"))]
        static CALLS: Cell<usize> = const { Cell::new(0) };
        #[cfg(not(target_feature = "avx2"))]
        static F32_CALLS: Cell<usize> = const { Cell::new(0) };
        static F32_TWIN_CALLS: Cell<usize> = const { Cell::new(0) };
        static F32_COPY_CALLS: Cell<usize> = const { Cell::new(0) };
        #[cfg(not(target_feature = "avx2"))]
        static AVX2_HIDDEN: Cell<bool> = const { Cell::new(false) };
        static F32_BROADCAST_CALLS: Cell<usize> = const { Cell::new(0) };
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    pub(super) fn record() {
        CALLS.with(|c| c.set(c.get() + 1));
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    pub(super) fn record_f32() {
        F32_CALLS.with(|c| c.set(c.get() + 1));
    }

    #[cfg(target_arch = "x86_64")]
    pub(super) fn record_f32_broadcast() {
        F32_BROADCAST_CALLS.with(|c| c.set(c.get() + 1));
    }

    #[cfg(target_arch = "x86_64")]
    pub(super) fn record_f32_twin() {
        F32_TWIN_CALLS.with(|c| c.set(c.get() + 1));
    }

    #[cfg(target_arch = "x86_64")]
    pub(super) fn record_f32_copy() {
        F32_COPY_CALLS.with(|c| c.set(c.get() + 1));
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    pub(super) fn avx2_hidden() -> bool {
        AVX2_HIDDEN.with(Cell::get)
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    pub(crate) fn without_avx2<T>(run: impl FnOnce() -> T) -> T {
        struct Reset(bool);
        impl Drop for Reset {
            fn drop(&mut self) {
                AVX2_HIDDEN.with(|c| c.set(self.0));
            }
        }
        let _reset = Reset(AVX2_HIDDEN.with(|c| c.replace(true)));
        run()
    }

    pub(crate) fn count() -> usize {
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        {
            CALLS.with(Cell::get)
        }
        #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
        {
            0
        }
    }

    pub(crate) fn f32_count() -> usize {
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        {
            F32_CALLS.with(Cell::get)
        }
        #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
        {
            0
        }
    }

    pub(crate) fn f32_twin_count() -> usize {
        #[cfg(target_arch = "x86_64")]
        {
            F32_TWIN_CALLS.with(Cell::get)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            0
        }
    }

    pub(crate) fn f32_copy_count() -> usize {
        #[cfg(target_arch = "x86_64")]
        {
            F32_COPY_CALLS.with(Cell::get)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            0
        }
    }

    pub(crate) fn f32_broadcast_count() -> usize {
        #[cfg(target_arch = "x86_64")]
        {
            F32_BROADCAST_CALLS.with(Cell::get)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            0
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod kernel_probes {
    use std::cell::Cell;

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(super) struct SplitCounts {
        pub(super) fma: usize,
        pub(super) avx2: usize,
        pub(super) scalar: usize,
    }

    impl SplitCounts {
        pub(super) const fn sub(self, earlier: Self) -> Self {
            Self {
                fma: self.fma - earlier.fma,
                avx2: self.avx2 - earlier.avx2,
                scalar: self.scalar - earlier.scalar,
            }
        }

        pub(super) const fn add(self, other: Self) -> Self {
            Self {
                fma: self.fma + other.fma,
                avx2: self.avx2 + other.avx2,
                scalar: self.scalar + other.scalar,
            }
        }

        pub(super) const fn times(self, n: usize) -> Self {
            Self {
                fma: self.fma * n,
                avx2: self.avx2 * n,
                scalar: self.scalar * n,
            }
        }
    }

    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    thread_local! {
        static F16_AFFINE: Cell<SplitCounts> = const { Cell::new(SplitCounts { fma: 0, avx2: 0, scalar: 0 }) };
    }

    thread_local! {
        static F32_BCAST_RUN: Cell<SplitCounts> = const { Cell::new(SplitCounts { fma: 0, avx2: 0, scalar: 0 }) };
    }

    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    pub(super) fn record_f16_fma() {
        F16_AFFINE.with(|c| {
            let mut v = c.get();
            v.fma += 1;
            c.set(v);
        });
    }

    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    pub(super) fn record_f16_avx2() {
        F16_AFFINE.with(|c| {
            let mut v = c.get();
            v.avx2 += 1;
            c.set(v);
        });
    }

    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    pub(super) fn record_f16_scalar() {
        F16_AFFINE.with(|c| {
            let mut v = c.get();
            v.scalar += 1;
            c.set(v);
        });
    }

    #[cfg(not(target_feature = "avx2"))]
    pub(super) fn record_f32_fma() {
        F32_BCAST_RUN.with(|c| {
            let mut v = c.get();
            v.fma += 1;
            c.set(v);
        });
    }

    #[cfg(not(target_feature = "avx2"))]
    pub(super) fn record_f32_avx2() {
        F32_BCAST_RUN.with(|c| {
            let mut v = c.get();
            v.avx2 += 1;
            c.set(v);
        });
    }

    pub(super) fn record_f32_scalar() {
        F32_BCAST_RUN.with(|c| {
            let mut v = c.get();
            v.scalar += 1;
            c.set(v);
        });
    }

    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    pub(super) fn f16_counts() -> SplitCounts {
        F16_AFFINE.with(Cell::get)
    }

    pub(super) fn f32_counts() -> SplitCounts {
        F32_BCAST_RUN.with(Cell::get)
    }
}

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

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    pub(crate) fn f32_formula(&self) -> Option<F32Formula> {
        match self {
            Self::Single { formula, .. } => formula.filter(|f| {
                let (s, o, d) = f.params();
                F32Formula::finite_nonzero(s, o, d)
            }),
            Self::Half { .. } => None,
        }
    }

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

    pub(crate) fn element_size(&self) -> usize {
        match self {
            Self::Half { .. } => 2,
            Self::Single { .. } => 4,
        }
    }

    #[inline(always)]
    pub(crate) fn pad_half(&self) -> [[u8; 2]; 3] {
        match self {
            Self::Half { tables, .. } => [0, 1, 2].map(|c| tables[c][0].to_le_bytes()),
            Self::Single { .. } => [[0; 2]; 3],
        }
    }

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

    /// The fused twin writer loses its win once its dual strided write streams spill L3, so images
    /// above this, a margin below that point, take the write-then-copy path.
    pub(crate) const BF16_AFFINE_TWIN_MAX_WIRE_BYTES: usize = 16 << 20;

    #[cfg(any(test, all(target_arch = "x86_64", not(target_feature = "avx2"))))]
    pub(crate) const F32_TWIN_MAX_WIRE_BYTES: usize = Self::BF16_AFFINE_TWIN_MAX_WIRE_BYTES;

    #[cfg(any(test, all(target_arch = "x86_64", not(target_feature = "avx2"))))]
    #[inline]
    pub(crate) fn uses_f32_twin(patch: usize, temporal: usize, wire_bytes: usize) -> bool {
        patch == 14 && temporal == 2 && wire_bytes <= Self::F32_TWIN_MAX_WIRE_BYTES
    }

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

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    #[inline]
    pub(crate) fn bf16_affine_params(&self) -> Option<VerifiedBf16Affine> {
        if let Self::Half {
            formula: Some(formula),
            ..
        } = self
        {
            return formula.affine_params();
        }
        None
    }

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

    /// Returns `false` for any dtype other than `BFloat16` or `Float16`.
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

    /// Returns `false` for `uint8`.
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

    /// `false`, with `dst` as it was, where this writer holds no formula for a patch layout; its
    /// caller then walks the patches through the tables.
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

impl StripWriter for F32Formula {
    #[inline(always)]
    fn element_size(&self) -> usize {
        4
    }

    #[inline(always)]
    fn write_run(&self, dst: &mut [u8], src: &[u8], channel: usize) {
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        self.write(dst, src, channel);
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            let _ = (dst, src, channel);
            match *self {}
        }
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[derive(Debug, Clone, Copy)]
pub(crate) enum F32Formula {}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
impl F32Formula {
    #[inline]
    pub(crate) fn for_table(_: &PixelNorm, _: &[[f32; 256]; 3]) -> Option<Self> {
        None
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct F16FormulaVerdict(Option<F16Formula>);

impl F16FormulaVerdict {
    #[inline]
    pub(crate) fn for_norm(norm: &PixelNorm) -> Self {
        Self(F16Formula::for_norm(norm))
    }

    #[inline]
    pub(crate) fn formula(self) -> Option<F16Formula> {
        self.0
    }
}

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
    pad: [[u8; 2]; 3],
}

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

    /// Writes `rgb` placed at `(origin.0, origin.1)` in `layout`'s tile grid, filling borders
    /// outside the picture with `self.pad` (the `bfloat16` bytes of pixel zero).
    pub(crate) fn write_placed(
        &self,
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        origin: (usize, usize),
    ) {
        debug_assert_eq!(Some(rgb.len()), layout.image_bytes());
        debug_assert_eq!(
            Some(dst.len()),
            layout.cells().and_then(|cells| cells.checked_mul(2))
        );
        #[cfg(target_arch = "x86_64")]
        self.formula
            .write_patches_placed(dst, rgb, layout, origin, self.pad);
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (dst, rgb, layout, origin);
            match *self {}
        }
    }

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

#[derive(Debug, Clone, Copy)]
pub(crate) struct PatchGrid {
    pub(crate) image: (usize, usize),
    pub(crate) grid: (usize, usize),
    pub(crate) patch: usize,
}

impl PatchGrid {
    /// `None` where the count overflows `usize`, which no buffer's length can then equal.
    fn cells(&self) -> Option<usize> {
        [self.grid.1, 3, self.patch, self.patch]
            .into_iter()
            .try_fold(self.grid.0, usize::checked_mul)
    }

    fn image_bytes(&self) -> Option<usize> {
        self.image.0.checked_mul(self.image.1)?.checked_mul(3)
    }

    /// `run(cells, pixels)` takes one patch row on the image; `pixels` may run past its cells.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn rows<const N: usize>(
        &self,
        dst: &mut [u8],
        rgb: &[u8],
        pad: [[u8; N]; 3],
        run: impl FnMut([&mut [u8]; 3], &[u8]),
    ) {
        self.rows_at::<N, false>(dst, rgb, (0, 0), pad, run);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn rows_at<const N: usize, const PLACED: bool>(
        &self,
        dst: &mut [u8],
        rgb: &[u8],
        origin: (usize, usize),
        pad: [[u8; N]; 3],
        mut run: impl FnMut([&mut [u8]; 3], &[u8]),
    ) {
        let (image_w, image_h) = self.image;
        let (grid_w, grid_h) = self.grid;
        let (ox, oy) = if PLACED { origin } else { (0, 0) };
        let patch = self.patch;
        // The walk's one length check: with other lengths the chunk iterators would end early and
        // leave cells of `dst` unwritten; checked products also stop overflowing layouts.
        assert!(
            Some(rgb.len()) == self.image_bytes()
                && Some(dst.len()) == self.cells().and_then(|cells| cells.checked_mul(N)),
            "a patch grid over slices of other lengths than its layout's"
        );
        if dst.is_empty() {
            return;
        }
        let stride = image_w.saturating_mul(3).max(1);
        let row_bytes = patch * N;
        let block_bytes = patch * row_bytes;
        let img_x_end = ox.saturating_add(image_w);
        let img_y_end = oy.saturating_add(image_h);
        let mut patches = dst.chunks_exact_mut(3 * block_bytes);
        for top in (0..grid_h).map(|row| row * patch) {
            for left in (0..grid_w).map(|column| column * patch) {
                let Some(cells) = patches.next() else {
                    return;
                };
                let (y_start, top_pad_bytes, x_start, left_pad, inside, rows_inside) = if PLACED {
                    let ys = top.max(oy).min(top + patch);
                    let ye = (top + patch).min(img_y_end).max(ys);
                    let xs = left.max(ox).min(left + patch);
                    let xe = (left + patch).min(img_x_end).max(xs);
                    let inside = xe - xs;
                    let rows_inside = if inside > 0 { ye - ys } else { 0 };
                    (
                        ys,
                        (ys - top) * row_bytes,
                        xs,
                        (xs - left) * N,
                        inside,
                        rows_inside,
                    )
                } else {
                    let inside = image_w.saturating_sub(left).min(patch);
                    let rows_inside = if inside > 0 {
                        image_h.saturating_sub(top).min(patch)
                    } else {
                        0
                    };
                    (top, 0, left, 0, inside, rows_inside)
                };
                let pixels = if rows_inside > 0 {
                    &rgb[((y_start - oy) * image_w + (x_start - ox)) * 3..]
                } else {
                    &[]
                };
                let (red, rest) = cells.split_at_mut(block_bytes);
                let (green, blue) = rest.split_at_mut(block_bytes);
                let [red, green, blue] = padded_range::<N, PLACED>(
                    [red, green, blue],
                    top_pad_bytes,
                    rows_inside * row_bytes,
                    pad,
                );
                let rows = red
                    .chunks_exact_mut(row_bytes)
                    .zip(green.chunks_exact_mut(row_bytes))
                    .zip(blue.chunks_exact_mut(row_bytes));
                for (((red, green), blue), line) in rows.zip(pixels.chunks(stride)) {
                    run(
                        padded_range::<N, PLACED>([red, green, blue], left_pad, inside * N, pad),
                        line,
                    );
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn fill_cells<const N: usize>(slice: &mut [u8], pad: [u8; N]) {
    slice.as_chunks_mut::<N>().0.fill(pad);
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn padded_range<const N: usize, const PLACED: bool>(
    mut blocks: [&mut [u8]; 3],
    lead_len: usize,
    kept_len: usize,
    pad: [[u8; N]; 3],
) -> [&mut [u8]; 3] {
    for (block, pad) in blocks.iter_mut().zip(&pad) {
        let rest = if PLACED {
            let (lead, rest) = std::mem::take(block).split_at_mut(lead_len);
            if !lead.is_empty() {
                fill_cells(lead, *pad);
            }
            rest
        } else {
            std::mem::take(block)
        };
        let (kept, tail) = rest.split_at_mut(kept_len);
        if PLACED {
            if !tail.is_empty() {
                fill_cells(tail, *pad);
            }
        } else {
            tail.as_chunks_mut::<N>().0.fill(*pad);
        }
        *block = kept;
    }
    blocks
}

#[cfg(target_arch = "x86_64")]
#[derive(Debug)]
pub(crate) struct F32PatchFormula {
    slope: [f32; 3],
    intercept: [f32; 3],
    pad: [[u8; 4]; 3],
    mul_add_ok: bool,
}

#[cfg(not(target_arch = "x86_64"))]
#[derive(Debug)]
pub(crate) enum F32PatchFormula {}

impl F32PatchFormula {
    pub(crate) fn reproducing(
        mean: [f64; 3],
        std: [f64; 3],
        levels: &[[[u8; 4]; 256]; 3],
    ) -> Option<Self> {
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (mean, std, levels);
        #[cfg(target_arch = "x86_64")]
        if avx2::detected() {
            let slope = std::array::from_fn(|c| (2.0_f64.powi(-30) / std[c]) as f32);
            let intercept = std::array::from_fn(|c| (-mean[c] / std[c]) as f32);
            let mul_add_ok = (0..3).all(|c| {
                (0..=255u8).all(|v| {
                    avx2::f32_broadcast_scalar(v, slope[c], intercept[c])
                        == levels[c][usize::from(v)]
                })
            });
            let formula = Self {
                slope,
                intercept,
                pad: std::array::from_fn(|c| levels[c][0]),
                mul_add_ok,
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

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub(crate) fn mul_add_params(&self) -> Option<([f32; 3], [f32; 3])> {
        self.mul_add_ok.then_some((self.slope, self.intercept))
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub(crate) fn pad(&self) -> [[u8; 4]; 3] {
        self.pad
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    pub(crate) fn pad(&self) -> [[u8; 4]; 3] {
        match *self {}
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub(crate) fn write_run(&self, dst: &mut [u8], src: &[u8], channel: usize) {
        debug_assert_eq!(dst.len(), src.len() * 4, "f32 run length mismatch");
        avx2::write_f32_broadcast_run(dst, src, self.slope[channel], self.intercept[channel]);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub(crate) fn write_patches(&self, dst: &mut [u8], rgb: &[u8], layout: &PatchGrid) {
        avx2::write_f32_broadcast_patches(dst, rgb, layout, self.pad, (self.slope, self.intercept));
    }

    #[cfg(not(target_arch = "x86_64"))]
    pub(crate) fn write_patches(&self, _: &mut [u8], _: &[u8], _: &PatchGrid) {
        match *self {}
    }
}

/// A reference processor that normalizes in `bfloat16`, rounding after every step; [`PixelNorm`]
/// fuses the steps and rounds once, which gives a neighbouring `bfloat16` for many bytes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Bf16Steps {
    pub(crate) factor: f32,
    pub(crate) mean: [f32; 3],
    pub(crate) std: [f32; 3],
}

impl Bf16Steps {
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
            if (mean[later].to_bits(), std[later].to_bits())
                != (mean[0].to_bits(), std[0].to_bits())
            {
                table[later] = channel(mean[later], std[later]);
            }
        }
        table
    }
}

fn to_bf16(value: f32) -> f32 {
    f32::from_bits(u32::from(f32_to_bf16_bits(value)) << 16)
}

pub(crate) enum StepsWriter {
    Tables(WireWriter),
    #[cfg(target_arch = "x86_64")]
    Formula(StepsFormula),
}

impl StepsWriter {
    pub(crate) fn new(steps: &Bf16Steps, dtype: EncoderDtype) -> Option<Self> {
        let table = steps.table_f32();
        #[cfg(target_arch = "x86_64")]
        if let Some(formula) = StepsFormula::reproducing(steps, &table, dtype) {
            return Some(Self::Formula(formula));
        }
        WireWriter::of_table(&table, dtype).map(Self::Tables)
    }

    pub(crate) fn element_size(&self) -> usize {
        match self {
            Self::Tables(tables) => tables.element_size(),
            #[cfg(target_arch = "x86_64")]
            Self::Formula(formula) => formula.element_size(),
        }
    }

    #[inline(always)]
    pub(crate) fn write_run(&self, dst: &mut [u8], src: &[u8], channel: usize) {
        debug_assert_eq!(dst.len(), src.len() * self.element_size());
        match self {
            Self::Tables(tables) => tables.write_run(dst, src, channel),
            #[cfg(target_arch = "x86_64")]
            Self::Formula(formula) => formula.write(dst, src, channel),
        }
    }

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

#[cfg(target_arch = "x86_64")]
pub(crate) struct StepsFormula {
    factor: [f32; 3],
    mean: [f32; 3],
    pad: [[u8; 2]; 3],
    single: bool,
}

#[cfg(target_arch = "x86_64")]
impl StepsFormula {
    fn reproducing(
        steps: &Bf16Steps,
        table: &[[f32; 256]; 3],
        dtype: EncoderDtype,
    ) -> Option<Self> {
        let single = match dtype {
            EncoderDtype::BFloat16 => false,
            EncoderDtype::Float32 => true,
            // A `float16` word is not the `bfloat16`'s bits: the tables write it.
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
                    let (written, _) = output.as_chunks::<2>();
                    written
                        .iter()
                        .zip(values)
                        .all(|(written, value)| *written == ((value >> 16) as u16).to_le_bytes())
                }
            })
            .then_some(formula)
    }

    fn element_size(&self) -> usize {
        if self.single {
            4
        } else {
            2
        }
    }

    fn write(&self, dst: &mut [u8], src: &[u8], channel: usize) {
        let (factor, mean) = (self.factor[channel], self.mean[channel]);
        if self.single {
            avx2::write_f32_steps(dst, src, factor, mean);
        } else {
            avx2::write_bf16_steps(dst, src, factor, mean);
        }
    }

    fn write_patches(&self, dst: &mut [u8], rgb: &[u8], layout: &PatchGrid) {
        debug_assert!(!self.single);
        avx2::write_bf16_steps_patches(dst, rgb, layout, self.pad, self.factor, self.mean);
    }

    fn write_f32_patches(&self, dst: &mut [u8], rgb: &[u8], layout: &PatchGrid) {
        debug_assert!(self.single);
        avx2::write_f32_steps_patches(dst, rgb, layout, self.pad, self.factor, self.mean);
    }
}

/// Verified `float16` steps formula for runtime AVX2+F16C dispatch; compiled out when
/// `+avx2,+f16c` are static because `multiversion` omits clones already active at build time.
#[cfg(all(
    target_arch = "x86_64",
    not(all(target_feature = "avx2", target_feature = "f16c"))
))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct StepsF16Formula {
    factor: [f32; 3],
    mean: [f32; 3],
    pad: [[u8; 2]; 3],
}

#[cfg(all(
    target_arch = "x86_64",
    not(all(target_feature = "avx2", target_feature = "f16c"))
))]
impl StepsF16Formula {
    #[inline(never)]
    pub(crate) fn reproducing(steps: &Bf16Steps) -> Option<Self> {
        Self::check(steps, crate::encoder_inputs::f16c_kernel_runs())
    }

    fn check(steps: &Bf16Steps, has_f16c: bool) -> Option<Self> {
        if !has_f16c {
            return None;
        }
        let std = steps.std.map(to_bf16);
        let factor = std.map(|s| steps.factor / s);
        let mean = std::array::from_fn(|c| to_bf16(steps.mean[c]) / std[c]);
        if !factor.iter().chain(&mean).all(|v| v.is_finite()) {
            return None;
        }
        let table = steps.table_f32();
        let f16_tables = table.map(|ch| ch.map(f32_to_f16_bits));
        let pad = f16_tables.map(|ch| ch[0].to_le_bytes());
        let formula = Self { factor, mean, pad };
        let input: [u8; 256] = std::array::from_fn(|v| v as u8);
        let mut output = [0u8; 512];
        (0..3)
            .all(|ch| {
                avx2::write_f16_steps(&mut output, &input, formula.factor[ch], formula.mean[ch]);
                formula::matches_u16_table(&output, &f16_tables[ch])
            })
            .then_some(formula)
    }

    #[inline(always)]
    pub(crate) fn write_patches(self, dst: &mut [u8], rgb: &[u8], layout: &PatchGrid) {
        debug_assert_eq!(Some(rgb.len()), layout.image_bytes());
        debug_assert_eq!(
            Some(dst.len()),
            layout.cells().and_then(|cells| cells.checked_mul(2))
        );
        avx2::write_f16_steps_patches(dst, rgb, layout, self.pad, self.factor, self.mean);
    }

    #[cfg(test)]
    fn write_run(self, dst: &mut [u8], src: &[u8], channel: usize) {
        avx2::write_f16_steps(dst, src, self.factor[channel], self.mean[channel]);
    }
}

fn channel_blocks<'a>(
    dst: &'a mut [u8],
    src: &'a [u8],
    block: usize,
    width: usize,
) -> impl Iterator<Item = (&'a mut [u8], &'a [u8])> {
    let block = block.max(1);
    dst.chunks_mut(block * width).zip(src.chunks(block))
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
mod formula {
    #[cfg(target_arch = "x86_64")]
    use super::PatchGrid;
    use super::{vector, PixelNorm};

    fn every_byte() -> [u8; 256] {
        std::array::from_fn(|value| value as u8)
    }

    pub(super) fn matches_u16_table(output: &[u8; 512], table: &[u16; 256]) -> bool {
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

    /// Affine `bfloat16` slope and intercept verified by `Bf16Formula::reproducing` to match
    /// `f32_to_bf16_bits` for every byte value on this host's dispatched kernel.
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    #[derive(Debug, Clone, Copy)]
    pub(crate) struct VerifiedBf16Affine {
        slope: [f32; 3],
        intercept: [f32; 3],
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    impl VerifiedBf16Affine {
        #[inline(always)]
        pub(super) fn into_parts(self) -> ([f32; 3], [f32; 3]) {
            (self.slope, self.intercept)
        }

        #[cfg(test)]
        pub(super) const fn from_parts_for_test(slope: [f32; 3], intercept: [f32; 3]) -> Self {
            Self { slope, intercept }
        }
    }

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
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        pub(crate) fn affine_params(&self) -> Option<VerifiedBf16Affine> {
            match self.kind {
                Bf16Kind::Affine(slope, intercept) => Some(VerifiedBf16Affine { slope, intercept }),
                Bf16Kind::ThreeOp(..) => None,
            }
        }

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
                    vector::write_bf16_patches_affine::<false>(
                        dst,
                        rgb,
                        layout,
                        (0, 0),
                        pad,
                        (*s, *i),
                    );
                }
                Bf16Kind::ThreeOp(s, o, r) => {
                    vector::write_bf16_patches::<false>(dst, rgb, layout, (0, 0), pad, *s, *o, *r);
                }
            }
        }

        #[cfg(target_arch = "x86_64")]
        pub(crate) fn write_patches_placed(
            &self,
            dst: &mut [u8],
            rgb: &[u8],
            layout: &PatchGrid,
            origin: (usize, usize),
            pad: [[u8; 2]; 3],
        ) {
            match &self.kind {
                Bf16Kind::Affine(s, i) => {
                    vector::write_bf16_patches_affine::<true>(
                        dst,
                        rgb,
                        layout,
                        origin,
                        pad,
                        (*s, *i),
                    );
                }
                Bf16Kind::ThreeOp(s, o, r) => {
                    vector::write_bf16_patches::<true>(dst, rgb, layout, origin, pad, *s, *o, *r);
                }
            }
        }

        /// Writes two identical temporal copies when using the affine path; returns `false` on the
        /// three-op fallback.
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

        #[cfg(target_arch = "x86_64")]
        pub(crate) fn uses_affine(&self) -> bool {
            matches!(self.kind, Bf16Kind::Affine(..))
        }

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
    #[derive(Debug, Clone, Copy)]
    pub(crate) struct F32Formula {
        scale: f32,
        offset: [f32; 3],
        divisor: [f32; 3],
    }

    impl F32Formula {
        #[cfg(target_arch = "x86_64")]
        pub(crate) fn finite_nonzero(scale: f32, offset: [f32; 3], divisor: [f32; 3]) -> bool {
            scale.is_finite()
                && offset.iter().all(|v| v.is_finite())
                && divisor.iter().all(|&d| d.is_finite() && d != 0.0)
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        pub(crate) fn params(self) -> (f32, [f32; 3], [f32; 3]) {
            (self.scale, self.offset, self.divisor)
        }

        /// Verifies all 768 table words after finite and non-zero-divisor checks;
        /// deliberately x86-64-only (not measured on NEON).
        pub(crate) fn for_table(norm: &PixelNorm, table: &[[f32; 256]; 3]) -> Option<Self> {
            #[cfg(not(target_arch = "x86_64"))]
            let _ = (norm, table);
            #[cfg(target_arch = "x86_64")]
            if Self::finite_nonzero(norm.scale, norm.offset, norm.divisor) {
                return Self::reproducing(norm, &table.map(|c| c.map(f32::to_bits)));
            }
            None
        }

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

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::{
        float32x4_t, uint32x4_t, uint8x16_t, vcvtq_f32_u32, vdivq_f32, vdupq_n_f32, vget_low_u16,
        vget_low_u8, vld1q_u8, vmovl_high_u16, vmovl_high_u8, vmovl_u16, vmovl_u8, vmulq_f32,
        vreinterpretq_u32_f32, vrshrn_high_n_u32, vrshrn_n_u32, vst1q_f32, vst1q_u16, vsubq_f32,
    };

    pub(super) fn detected() -> bool {
        std::arch::is_aarch64_feature_detected!("neon")
    }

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

    #[inline]
    #[target_feature(enable = "neon")]
    fn scaled(value: float32x4_t, scale: Option<float32x4_t>, offset: float32x4_t) -> float32x4_t {
        match scale {
            Some(scale) => vsubq_f32(vmulq_f32(value, scale), offset),
            None => vsubq_f32(value, offset),
        }
    }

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

    /// Uses the same instructions as the main loop, so a tail byte takes the same value a chunked
    /// byte takes.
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

/// The AVX2-without-FMA affine clone is a live production path on AVX2 cores that lack FMA, and
/// `Bf16Formula::reproducing` validates whichever clone the host dispatches.
#[cfg(target_arch = "x86_64")]
#[cfg_attr(
    target_feature = "avx2",
    expect(
        dead_code,
        reason = "a build with AVX2 on for all of its code calls no kernel"
    )
)]
pub(crate) mod avx2 {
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

    pub(crate) fn detected() -> bool {
        #[cfg(all(test, not(target_feature = "avx2")))]
        if super::patch_grid_probe::avx2_hidden() {
            return false;
        }
        std::arch::is_x86_feature_detected!("avx2")
    }

    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    pub(super) fn detected_f16c() -> bool {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("f16c")
    }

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

    #[multiversion(targets("x86_64+avx2+fma", "x86_64+avx2"))]
    pub(super) fn write_bf16_affine(dst: &mut [u8], src: &[u8], slope: f32, intercept: f32) {
        affine_dispatch!(
            write_bf16_affine_fma(dst, src, slope, intercept),
            write_bf16_affine_avx2(dst, src, slope, intercept),
            write_bf16_affine_scalar(dst, src, slope, intercept)
        );
    }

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

    #[multiversion(targets("x86_64+avx2+fma", "x86_64+avx2"))]
    pub(super) fn write_bf16_patches_affine<const PLACED: bool>(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        origin: (usize, usize),
        pad: [[u8; 2]; 3],
        affine: ([f32; 3], [f32; 3]),
    ) {
        affine_dispatch!(
            write_bf16_patches_fma::<PLACED>(dst, rgb, layout, origin, pad, affine),
            write_bf16_patches_avx2_affine::<PLACED>(dst, rgb, layout, origin, pad, affine),
            write_bf16_patches_affine_scalar_at::<PLACED>(dst, rgb, layout, origin, pad, affine)
        );
    }

    /// Callers must keep `n <= 48`; larger lengths would leave bytes between `32` and `n - 16`
    /// unwritten.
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

    #[inline(always)]
    fn load_head<const N: usize>(src: &[u8]) -> [u8; N] {
        let mut buf = [0u8; N];
        copy_head(&mut buf, src);
        buf
    }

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

    macro_rules! bf16_words_eo {
        ($chunk:expr, $s:expr, $i:expr, $bias:expr, $lo:expr, $mul_add:ident) => {{
            let pairs = _mm256_cvtepu8_epi16(bytemuck::must_cast($chunk));
            let even = _mm256_cvtepi32_ps(_mm256_and_si256(pairs, $lo));
            let odd = _mm256_cvtepi32_ps(_mm256_srli_epi32::<16>(pairs));
            eo_blend!(even, odd, $s, $i, $bias, $mul_add)
        }};
    }

    macro_rules! write_bf16_affine_vec_body {
        ($dst:expr, $src:expr, $sl:expr, $ic:expr, $bias:expr, $lo:expr, $mul_add:ident) => {{
            let (src, dst): (&[u8], &mut [u8]) = ($src, $dst);
            let (sl, ic, bias, lo) = ($sl, $ic, $bias, $lo);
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

    macro_rules! write_bf16_affine_body {
        ($dst:expr, $src:expr, $slope:expr, $intercept:expr, $mul_add:ident) => {{
            let n = $src.len().min($dst.len() / 2);
            let (src, dst) = (&$src[..n], &mut $dst[..n * 2]);
            let (sl, ic) = (_mm256_set1_ps($slope), _mm256_set1_ps($intercept));
            let (bias, lo) = (_mm256_set1_epi32(0x8000), _mm256_set1_epi32(0xffff));
            write_bf16_affine_vec_body!(dst, src, sl, ic, bias, lo, $mul_add);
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

    macro_rules! write_bf16_affine_twin_vec_body {
        ($dst0:expr, $dst1:expr, $src:expr, $sl:expr, $ic:expr, $bias:expr, $lo:expr, $mul_add:ident) => {{
            let (src, dst0, dst1): (&[u8], &mut [u8], &mut [u8]) = ($src, $dst0, $dst1);
            let (sl, ic, bias, lo) = ($sl, $ic, $bias, $lo);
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

    macro_rules! write_bf16_affine_twin_body {
        ($dst0:expr, $dst1:expr, $src:expr, $slope:expr, $intercept:expr, $mul_add:ident) => {{
            let n = $src.len().min($dst0.len() / 2).min($dst1.len() / 2);
            let (src, dst0, dst1) = (&$src[..n], &mut $dst0[..n * 2], &mut $dst1[..n * 2]);
            let (sl, ic) = (_mm256_set1_ps($slope), _mm256_set1_ps($intercept));
            let (bias, lo) = (_mm256_set1_epi32(0x8000), _mm256_set1_epi32(0xffff));
            write_bf16_affine_twin_vec_body!(dst0, dst1, src, sl, ic, bias, lo, $mul_add);
        }};
    }

    #[cfg(not(target_feature = "avx2"))]
    macro_rules! write_bf16_patch_grid_body {
        (
            $patch:expr, $temporal:expr, $twin:expr, $raw:expr, $width:expr, $merge_size:expr,
            $pc_blocks:expr, $block_start:expr, $band:expr, $slope:expr, $intercept:expr, $mul_add:ident
        ) => {{
            const { assert!($patch == 14 || $patch == 16, "supported patch sizes are 14 and 16") };
            const { assert!($temporal == 1 || $temporal == 2, "supported temporal sizes are 1 and 2") };
            const { assert!(!$twin || $temporal == 2, "twin stores require temporal == 2") };
            use crate::vision::rgb_runs::avx2::deinterleave16;
            let sl = [
                _mm256_set1_ps($slope[0]),
                _mm256_set1_ps($slope[1]),
                _mm256_set1_ps($slope[2]),
            ];
            let ic = [
                _mm256_set1_ps($intercept[0]),
                _mm256_set1_ps($intercept[1]),
                _mm256_set1_ps($intercept[2]),
            ];
            let bias = _mm256_set1_epi32(0x8000);
            let lo = _mm256_set1_epi32(0xffff);
            let merged_patch = $merge_size * $patch;
            let plane = $patch * $patch;
            let plane_bytes = plane * 2;
            let chan_bytes = $temporal * plane_bytes;
            let sub_bytes = 3 * chan_bytes;
            let block_bytes = $merge_size * $merge_size * sub_bytes;
            let row_stride = $width * 3;
            let mut r_u8 = [0u8; 256];
            let mut g_u8 = [0u8; 256];
            let mut b_u8 = [0u8; 256];
            assert_eq!(
                $band.len() % block_bytes,
                0,
                "band length must be a multiple of block_bytes"
            );
            for (bi, chunk) in $band.chunks_exact_mut(block_bytes).enumerate() {
                let blk = $block_start + bi;
                let y0 = (blk / $pc_blocks) * merged_patch;
                let x0 = (blk % $pc_blocks) * merged_patch;
                for mh in 0..$merge_size {
                    for mw in 0..$merge_size {
                        let sub_y = y0 + mh * $patch;
                        let col_byte = (x0 + mw * $patch) * 3;
                        for dy in 0..$patch {
                            let row_start = (sub_y + dy) * row_stride;
                            let row_slice = &$raw[row_start + col_byte..row_start + row_stride];
                            let rgb48 = if let Some(c) = row_slice.first_chunk::<48>() {
                                *c
                            } else {
                                load_head::<48>(&row_slice[..$patch * 3])
                            };
                            let [pr, pg, pb] = deinterleave16(rgb48);
                            let ro = dy * $patch;
                            // 13 * 14 + 16 = 198 <= 256; each next row overwrites the 2 extra bytes.
                            r_u8[ro..ro + 16].copy_from_slice(&pr);
                            g_u8[ro..ro + 16].copy_from_slice(&pg);
                            b_u8[ro..ro + 16].copy_from_slice(&pb);
                        }
                        let sub_start = (mh * $merge_size + mw) * sub_bytes;
                        let (r_ch, rest) =
                            chunk[sub_start..sub_start + sub_bytes].split_at_mut(chan_bytes);
                        let (g_ch, b_ch) = rest.split_at_mut(chan_bytes);
                        for (ch, (src_u8, dst_ch)) in [
                            (&r_u8[..plane], r_ch),
                            (&g_u8[..plane], g_ch),
                            (&b_u8[..plane], b_ch),
                        ]
                        .into_iter()
                        .enumerate()
                        {
                            let (d0, d1) = dst_ch.split_at_mut(plane_bytes);
                            if $temporal == 2 && $twin {
                                #[cfg(test)]
                                if $patch == 14 {
                                    super::twin14_probe::record();
                                }
                                write_bf16_affine_twin_vec_body!(
                                    d0, d1, src_u8, sl[ch], ic[ch], bias, lo, $mul_add
                                );
                            } else {
                                write_bf16_affine_vec_body!(
                                    d0, src_u8, sl[ch], ic[ch], bias, lo, $mul_add
                                );
                                if $temporal == 2 {
                                    d1.copy_from_slice(d0);
                                }
                            }
                        }
                    }
                }
            }
        }};
    }

    #[cfg(not(target_feature = "avx2"))]
    #[target_feature(enable = "avx2,fma")]
    fn write_bf16_patch_grid_fma<const PATCH: usize, const TEMPORAL: usize, const TWIN: bool>(
        raw: &[u8],
        width: usize,
        merge_size: usize,
        pc_blocks: usize,
        block_start: usize,
        band: &mut [u8],
        params: super::VerifiedBf16Affine,
    ) {
        let (slope, intercept) = params.into_parts();
        write_bf16_patch_grid_body!(
            PATCH,
            TEMPORAL,
            TWIN,
            raw,
            width,
            merge_size,
            pc_blocks,
            block_start,
            band,
            slope,
            intercept,
            fma_op
        );
    }

    #[cfg(not(target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    fn write_bf16_patch_grid_avx2<const PATCH: usize, const TEMPORAL: usize, const TWIN: bool>(
        raw: &[u8],
        width: usize,
        merge_size: usize,
        pc_blocks: usize,
        block_start: usize,
        band: &mut [u8],
        params: super::VerifiedBf16Affine,
    ) {
        let (slope, intercept) = params.into_parts();
        write_bf16_patch_grid_body!(
            PATCH,
            TEMPORAL,
            TWIN,
            raw,
            width,
            merge_size,
            pc_blocks,
            block_start,
            band,
            slope,
            intercept,
            mul_add_op
        );
    }

    /// Writes a band of `merge_size × merge_size` RGB sub-patches (`PATCH` ∈ {14, 16},
    /// `TEMPORAL` ∈ {1, 2}; `TWIN` requires `TEMPORAL == 2`) directly into `bfloat16` wire bytes.
    /// `params` comes from `WireWriter::bf16_affine_params`, whose `Bf16Formula::reproducing`
    /// check ensures half-up rounding matches `f32_to_bf16_bits` for every byte value.
    /// Returns `false` (band untouched) without runtime AVX2; panics on a partial merge block.
    #[cfg(not(target_feature = "avx2"))]
    #[must_use]
    #[multiversion(targets("x86_64+avx2+fma", "x86_64+avx2"))]
    pub(crate) fn write_bf16_affine_patch_grid<
        const PATCH: usize,
        const TEMPORAL: usize,
        const TWIN: bool,
    >(
        raw: &[u8],
        width: usize,
        merge_size: usize,
        pc_blocks: usize,
        block_start: usize,
        band: &mut [u8],
        params: super::VerifiedBf16Affine,
    ) -> bool {
        multiversion::target::match_target! {
            "x86_64+avx2+fma" => {
                #[cfg(test)]
                super::patch_grid_probe::record();
                write_bf16_patch_grid_fma::<PATCH, TEMPORAL, TWIN>(
                    raw, width, merge_size, pc_blocks, block_start, band, params,
                );
                true
            }
            "x86_64+avx2" => {
                #[cfg(test)]
                super::patch_grid_probe::record();
                write_bf16_patch_grid_avx2::<PATCH, TEMPORAL, TWIN>(
                    raw, width, merge_size, pc_blocks, block_start, band, params,
                );
                true
            }
            _ => {
                let _ = (raw, width, merge_size, pc_blocks, block_start, band, params);
                false
            }
        }
    }

    #[cfg(not(target_feature = "avx2"))]
    #[inline]
    #[target_feature(enable = "avx2")]
    fn f32_bcast_words_mul_add(
        chunk: [u8; 16],
        one: __m256i,
        [lo_m, hi_m]: [__m256i; 2],
        slope: __m256,
        intercept: __m256,
    ) -> [u8; 64] {
        let c: __m128i = bytemuck::must_cast(chunk);
        let v = _mm256_set_m128i(c, c);
        let u0 = _mm256_shuffle_epi8(v, lo_m);
        let u1 = _mm256_shuffle_epi8(v, hi_m);
        let f0 = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_srli_epi32::<2>(u0), one));
        let f1 = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_srli_epi32::<2>(u1), one));
        bytemuck::must_cast([
            _mm256_add_ps(_mm256_mul_ps(f0, slope), intercept),
            _mm256_add_ps(_mm256_mul_ps(f1, slope), intercept),
        ])
    }

    #[cfg(target_feature = "avx2")]
    #[inline(always)]
    fn f32_bcast_rgb48_plain(
        rgb48: [u8; 48],
        slope: [f32; 3],
        intercept: [f32; 3],
    ) -> [[u8; 64]; 3] {
        let mut planes = [[0u8; 16]; 3];
        for (i, p) in rgb48.as_chunks::<3>().0.iter().enumerate() {
            planes[0][i] = p[0];
            planes[1][i] = p[1];
            planes[2][i] = p[2];
        }
        std::array::from_fn(|ch| {
            let out: [[u8; 4]; 16] = std::array::from_fn(|i| {
                f32_broadcast_scalar(planes[ch][i], slope[ch], intercept[ch])
            });
            bytemuck::must_cast(out)
        })
    }

    #[cfg_attr(not(target_feature = "avx2"), target_feature(enable = "avx2"))]
    fn write_f32_patch_grid_avx2<
        const PATCH: usize,
        const TEMPORAL: usize,
        const TWIN: bool,
        const BROADCAST: bool,
    >(
        raw: &[u8],
        width: usize,
        merge_size: usize,
        pc_blocks: usize,
        block_start: usize,
        band: &mut [u8],
        (scale, a, b): (f32, [f32; 3], [f32; 3]),
    ) {
        const {
            assert!(
                PATCH == 14 || PATCH == 16,
                "supported patch sizes are 14 and 16"
            );
        };
        const {
            assert!(
                TEMPORAL == 1 || TEMPORAL == 2,
                "supported temporal sizes are 1 and 2"
            );
        };
        const {
            assert!(
                !TWIN || TEMPORAL == 2,
                "twin store requires temporal size 2"
            );
        };
        #[cfg(not(target_feature = "avx2"))]
        use crate::vision::rgb_runs::avx2::deinterleave16;

        #[cfg(not(target_feature = "avx2"))]
        let sc = _mm256_set1_ps(scale);
        #[cfg(not(target_feature = "avx2"))]
        let va = [
            _mm256_set1_ps(a[0]),
            _mm256_set1_ps(a[1]),
            _mm256_set1_ps(a[2]),
        ];
        #[cfg(not(target_feature = "avx2"))]
        let vb = [
            _mm256_set1_ps(b[0]),
            _mm256_set1_ps(b[1]),
            _mm256_set1_ps(b[2]),
        ];
        #[cfg(not(target_feature = "avx2"))]
        let (one, bcast_masks): (_, [__m256i; 2]) =
            (_mm256_set1_epi32(1), bytemuck::must_cast(BCAST_RUN));
        let merged_patch = merge_size * PATCH;
        let row_bytes = PATCH * 4;
        let plane_bytes = PATCH * row_bytes;
        let chan_bytes = TEMPORAL * plane_bytes;
        let sub_bytes = 3 * chan_bytes;
        let block_bytes = merge_size * merge_size * sub_bytes;
        let row_stride = width * 3;
        assert_eq!(
            band.len() % block_bytes,
            0,
            "band length must be a multiple of block_bytes"
        );
        for (bi, chunk) in band.chunks_exact_mut(block_bytes).enumerate() {
            let blk = block_start + bi;
            let y0 = (blk / pc_blocks) * merged_patch;
            let x0 = (blk % pc_blocks) * merged_patch;
            for mh in 0..merge_size {
                for mw in 0..merge_size {
                    let sub_y = y0 + mh * PATCH;
                    let col_byte = (x0 + mw * PATCH) * 3;
                    let sub_start = (mh * merge_size + mw) * sub_bytes;
                    let (r_ch, rest) =
                        chunk[sub_start..sub_start + sub_bytes].split_at_mut(chan_bytes);
                    let (g_ch, b_ch) = rest.split_at_mut(chan_bytes);
                    let (r0, r1) = r_ch.split_at_mut(plane_bytes);
                    let (g0, g1) = g_ch.split_at_mut(plane_bytes);
                    let (b0, b1) = b_ch.split_at_mut(plane_bytes);
                    for dy in 0..PATCH {
                        let row_start = (sub_y + dy) * row_stride;
                        let row_slice = &raw[row_start + col_byte..row_start + row_stride];
                        let rgb48 = if let Some(c) = row_slice.first_chunk::<48>() {
                            *c
                        } else {
                            load_head::<48>(&row_slice[..PATCH * 3])
                        };
                        let ro = dy * row_bytes;
                        let [rw, gw, bw] = {
                            #[cfg(not(target_feature = "avx2"))]
                            {
                                let [pr, pg, pb] = deinterleave16(rgb48);
                                if BROADCAST {
                                    [
                                        f32_bcast_words_mul_add(pr, one, bcast_masks, va[0], vb[0]),
                                        f32_bcast_words_mul_add(pg, one, bcast_masks, va[1], vb[1]),
                                        f32_bcast_words_mul_add(pb, one, bcast_masks, va[2], vb[2]),
                                    ]
                                } else {
                                    [
                                        f32_words(pr, sc, va[0], vb[0]),
                                        f32_words(pg, sc, va[1], vb[1]),
                                        f32_words(pb, sc, va[2], vb[2]),
                                    ]
                                }
                            }
                            #[cfg(target_feature = "avx2")]
                            {
                                const {
                                    assert!(BROADCAST, "static AVX2 has only the broadcast form");
                                };
                                let _ = scale;
                                f32_bcast_rgb48_plain(rgb48, a, b)
                            }
                        };
                        r0[ro..ro + row_bytes].copy_from_slice(&rw[..row_bytes]);
                        g0[ro..ro + row_bytes].copy_from_slice(&gw[..row_bytes]);
                        b0[ro..ro + row_bytes].copy_from_slice(&bw[..row_bytes]);
                        if TEMPORAL == 2 && TWIN {
                            r1[ro..ro + row_bytes].copy_from_slice(&rw[..row_bytes]);
                            g1[ro..ro + row_bytes].copy_from_slice(&gw[..row_bytes]);
                            b1[ro..ro + row_bytes].copy_from_slice(&bw[..row_bytes]);
                        }
                    }
                    if TEMPORAL == 2 && !TWIN {
                        r1.copy_from_slice(r0);
                        g1.copy_from_slice(g0);
                        b1.copy_from_slice(b0);
                    }
                }
            }
        }
    }

    /// Writes `merge_size`x`merge_size` RGB sub-patches (`PATCH` 14/16, `TEMPORAL` 1/2, `TWIN`) to
    /// `f32` wire bytes; caller ensures `raw` fits `width` and `pc_blocks >= 1`, and `band.len()`
    /// is a block multiple (else panics). Returns `false` leaving `band` untouched without AVX2.
    #[cfg(not(target_feature = "avx2"))]
    #[must_use]
    #[multiversion(targets("x86_64+avx2"))]
    pub(crate) fn write_f32_patch_grid<
        const PATCH: usize,
        const TEMPORAL: usize,
        const TWIN: bool,
    >(
        raw: &[u8],
        width: usize,
        merge_size: usize,
        pc_blocks: usize,
        block_start: usize,
        band: &mut [u8],
        formula: super::F32Formula,
    ) -> bool {
        multiversion::target::match_target! {
            "x86_64+avx2" => {
                #[cfg(test)]
                if super::patch_grid_probe::avx2_hidden() {
                    return false;
                }
                #[cfg(test)]
                {
                    super::patch_grid_probe::record_f32();
                    if TEMPORAL == 2 {
                        if TWIN {
                            super::patch_grid_probe::record_f32_twin();
                        } else {
                            super::patch_grid_probe::record_f32_copy();
                        }
                    }
                }
                write_f32_patch_grid_avx2::<PATCH, TEMPORAL, TWIN, false>(
                    raw, width, merge_size, pc_blocks, block_start, band, formula.params(),
                );
                true
            }
            _ => {
                let _ = (raw, width, merge_size, pc_blocks, block_start, band, formula);
                false
            }
        }
    }

    /// Writes full `PATCH`x`PATCH` RGB patches (`TEMPORAL` 1/2, `TWIN`) to `float32` wire bytes by
    /// separate multiply then add (no FMA), so `slope`/`intercept` must come from
    /// `F32PatchFormula::mul_add_params`. Returns `false` leaving `band` untouched without AVX2;
    /// panics unless `band.len()` is a multiple of the patch block.
    #[cfg(not(target_feature = "avx2"))]
    #[must_use]
    #[multiversion(targets("x86_64+avx2"))]
    pub(crate) fn write_f32_broadcast_patch_grid<
        const PATCH: usize,
        const TEMPORAL: usize,
        const TWIN: bool,
    >(
        raw: &[u8],
        width: usize,
        pc_blocks: usize,
        block_start: usize,
        band: &mut [u8],
        slope: [f32; 3],
        intercept: [f32; 3],
    ) -> bool {
        multiversion::target::match_target! {
            "x86_64+avx2" => {
                #[cfg(test)]
                if super::patch_grid_probe::avx2_hidden() {
                    return false;
                }
                #[cfg(test)]
                {
                    super::patch_grid_probe::record_f32_broadcast();
                    if TEMPORAL == 2 {
                        if TWIN {
                            super::patch_grid_probe::record_f32_twin();
                        } else {
                            super::patch_grid_probe::record_f32_copy();
                        }
                    }
                }
                write_f32_patch_grid_avx2::<PATCH, TEMPORAL, TWIN, true>(
                    raw, width, 1, pc_blocks, block_start, band, (0.0, slope, intercept),
                );
                true
            }
            _ => {
                let _ = (raw, width, pc_blocks, block_start, band, slope, intercept);
                false
            }
        }
    }

    /// Static-AVX2 (`+avx2` / `x86-64-v3`) entry writing full `PATCH`x`PATCH` RGB patches to
    /// `float32` wire bytes by separate multiply then add (`slope`/`intercept` from
    /// `F32PatchFormula::mul_add_params`); panics unless `band.len()` is a block multiple.
    #[cfg(target_feature = "avx2")]
    #[must_use]
    #[inline(never)]
    pub(crate) fn write_f32_broadcast_patch_grid<
        const PATCH: usize,
        const TEMPORAL: usize,
        const TWIN: bool,
    >(
        raw: &[u8],
        width: usize,
        pc_blocks: usize,
        block_start: usize,
        band: &mut [u8],
        slope: [f32; 3],
        intercept: [f32; 3],
    ) -> bool {
        #[cfg(test)]
        {
            super::patch_grid_probe::record_f32_broadcast();
            if TEMPORAL == 2 {
                if TWIN {
                    super::patch_grid_probe::record_f32_twin();
                } else {
                    super::patch_grid_probe::record_f32_copy();
                }
            }
        }
        write_f32_patch_grid_avx2::<PATCH, TEMPORAL, TWIN, true>(
            raw,
            width,
            1,
            pc_blocks,
            block_start,
            band,
            (0.0, slope, intercept),
        );
        true
    }

    #[cfg(all(test, not(target_feature = "avx2")))]
    #[multiversion(targets("x86_64+avx2"))]
    pub(super) fn write_bf16_affine_patch_grid_nofma_for_test<
        const PATCH: usize,
        const TEMPORAL: usize,
        const TWIN: bool,
    >(
        raw: &[u8],
        width: usize,
        merge_size: usize,
        pc_blocks: usize,
        block_start: usize,
        band: &mut [u8],
        params: super::VerifiedBf16Affine,
    ) -> bool {
        multiversion::target::match_target! {
            "x86_64+avx2" => {
                write_bf16_patch_grid_avx2::<PATCH, TEMPORAL, TWIN>(
                    raw, width, merge_size, pc_blocks, block_start, band, params,
                );
                true
            }
            _ => {
                let _ = (raw, width, merge_size, pc_blocks, block_start, band, params);
                false
            }
        }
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

    macro_rules! write_bf16_patches_body {
        ($placed:ident, $dst:expr, $rgb:expr, $layout:expr, $origin:expr, $pad:expr, $slope:expr, $intercept:expr, $mul_add:ident) => {{
            let slope = $slope.map(|v| _mm256_set1_ps(v));
            let intercept = $intercept.map(|v| _mm256_set1_ps(v));
            let bias = _mm256_set1_epi32(0x8000);
            $layout.rows_at::<2, $placed>($dst, $rgb, $origin, $pad, |cells, pixels| {
                write_bf16_gathered_affine!(cells, pixels, slope, intercept, bias, $mul_add);
            });
        }};
    }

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
    fn write_bf16_patches_fma<const PLACED: bool>(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        origin: (usize, usize),
        pad: [[u8; 2]; 3],
        (slope, intercept): ([f32; 3], [f32; 3]),
    ) {
        write_bf16_patches_body!(PLACED, dst, rgb, layout, origin, pad, slope, intercept, fma_op);
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn write_bf16_patches_avx2_affine<const PLACED: bool>(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        origin: (usize, usize),
        pad: [[u8; 2]; 3],
        (slope, intercept): ([f32; 3], [f32; 3]),
    ) {
        write_bf16_patches_body!(
            PLACED, dst, rgb, layout, origin, pad, slope, intercept, mul_add_op
        );
    }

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
            write_bf16_patches_avx2_affine::<false>(dst, rgb, layout, (0, 0), pad, affine),
            write_bf16_patches_affine_scalar_at::<false>(dst, rgb, layout, (0, 0), pad, affine)
        );
    }

    #[cfg(test)]
    pub(super) fn write_bf16_patches_affine_scalar(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        pad: [[u8; 2]; 3],
        affine: ([f32; 3], [f32; 3]),
    ) {
        write_bf16_patches_affine_scalar_at::<false>(dst, rgb, layout, (0, 0), pad, affine);
    }

    #[inline(never)]
    pub(super) fn write_bf16_patches_affine_scalar_at<const PLACED: bool>(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        origin: (usize, usize),
        pad: [[u8; 2]; 3],
        (slope, intercept): ([f32; 3], [f32; 3]),
    ) {
        layout.rows_at::<2, PLACED>(dst, rgb, origin, pad, |cells, pixels| {
            let pixels = pixels.as_chunks::<3>().0;
            for (ch, cells) in cells.into_iter().enumerate() {
                for (out, px) in cells.as_chunks_mut::<2>().0.iter_mut().zip(pixels) {
                    *out = bf16_affine_scalar(px[ch], slope[ch], intercept[ch]);
                }
            }
        });
    }

    #[multiversion(targets("x86_64+avx2"))]
    pub(super) fn write_bf16(dst: &mut [u8], src: &[u8], scale: f32, offset: f32, reciprocal: f32) {
        kernel_or_plain!(
            write_bf16_avx2(dst, src, scale, offset, reciprocal),
            write_bf16_scalar(dst, src, scale, offset, reciprocal)
        );
    }

    #[multiversion(targets("x86_64+avx2"))]
    pub(super) fn write_f32(dst: &mut [u8], src: &[u8], scale: f32, offset: f32, divisor: f32) {
        kernel_or_plain!(
            write_f32_avx2(dst, src, scale, offset, divisor),
            write_f32_scalar(dst, src, scale, offset, divisor)
        );
    }

    #[multiversion(targets("x86_64+avx2"))]
    #[expect(
        clippy::too_many_arguments,
        reason = "placed patch grid adds origin beside scale, offset, and reciprocal"
    )]
    pub(super) fn write_bf16_patches<const PLACED: bool>(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        origin: (usize, usize),
        pad: [[u8; 2]; 3],
        scale: f32,
        offset: [f32; 3],
        reciprocal: [f32; 3],
    ) {
        kernel_or_plain!(
            write_bf16_patches_avx2::<PLACED>(
                dst, rgb, layout, origin, pad, scale, offset, reciprocal
            ),
            write_bf16_patches_scalar_at::<PLACED>(
                dst, rgb, layout, origin, pad, scale, offset, reciprocal
            )
        );
    }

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

    #[inline]
    #[target_feature(enable = "avx2")]
    fn widen(bytes: [u8; 16]) -> [__m256; 2] {
        let bytes: __m128i = bytemuck::must_cast(bytes);
        [
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes)),
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(bytes))),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn scaled(value: __m256, scale: __m256, offset: __m256) -> __m256 {
        _mm256_sub_ps(_mm256_mul_ps(value, scale), offset)
    }

    /// The bias of `0x8000` wraps the way a rounding narrowing shift's wider sum does, since only
    /// the low sixteen bits of the shifted sum are kept.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn halve(value: __m256, bias: __m256i) -> __m256i {
        _mm256_srli_epi32::<16>(_mm256_add_epi32(_mm256_castps_si256(value), bias))
    }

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

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn f32_words(
        chunk: [u8; 16],
        scale: __m256,
        offset: __m256,
        divisor: __m256,
    ) -> [u8; 64] {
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

    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    macro_rules! write_f16_affine_body {
        ($dst:expr, $src:expr, $slope:expr, $intercept:expr, $mul_add:ident) => {{
            let (dst_words, _) = $dst.as_chunks_mut::<2>();
            let n = $src.len().min(dst_words.len());
            let (src, dst_words) = (&$src[..n], &mut dst_words[..n]);
            let (sl, ic) = (_mm256_set1_ps($slope), _mm256_set1_ps($intercept));
            // Indexed over word chunks: avoids `Zip::new` loop overhead.
            let (chunks32, rest32) = src.as_chunks::<32>();
            let (out32_w, out_rest32_w) = dst_words.as_chunks_mut::<32>();
            let n32 = chunks32.len().min(out32_w.len());
            let (chunks32, out32_w) = (&chunks32[..n32], &mut out32_w[..n32]);
            for i in 0..n32 {
                let [c0, c1]: [[u8; 16]; 2] = bytemuck::must_cast(chunks32[i]);
                out32_w[i] = bytemuck::must_cast([
                    f16_words!(c0, sl, ic, $mul_add),
                    f16_words!(c1, sl, ic, $mul_add),
                ]);
            }
            let (chunks16, rest) = rest32.as_chunks::<16>();
            let (out16_w, out_rest_w) = out_rest32_w.as_chunks_mut::<16>();
            if let (Some(chunk), Some(out)) = (chunks16.first(), out16_w.first_mut()) {
                *out = bytemuck::must_cast(f16_words!(*chunk, sl, ic, $mul_add));
            }
            if !rest.is_empty() {
                let tail_in = load_head::<16>(rest);
                let words: [u8; 32] = if rest.len() <= 8 {
                    let raw: __m128i = bytemuck::must_cast(tail_in);
                    let lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(raw));
                    let h0: [u8; 16] =
                        bytemuck::must_cast(_mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(
                            $mul_add!(lo, sl, ic),
                        ));
                    bytemuck::must_cast([h0, [0u8; 16]])
                } else {
                    f16_words!(tail_in, sl, ic, $mul_add)
                };
                store_head(out_rest_w.as_flattened_mut(), &words);
            }
        }};
    }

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
        #[cfg(test)]
        super::kernel_probes::record_f16_fma();
        write_f16_affine_body!(dst, src, slope, intercept, fma_op);
    }

    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    #[target_feature(enable = "avx2,f16c")]
    fn write_f16_affine_avx2_f16c(dst: &mut [u8], src: &[u8], slope: f32, intercept: f32) {
        #[cfg(test)]
        super::kernel_probes::record_f16_avx2();
        write_f16_affine_body!(dst, src, slope, intercept, mul_add_op);
    }

    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    pub(super) fn write_f16_affine_scalar(dst: &mut [u8], src: &[u8], slope: f32, intercept: f32) {
        #[cfg(test)]
        super::kernel_probes::record_f16_scalar();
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
        let (dst_words, _) = dst.as_chunks_mut::<4>();
        let elems = src.len().min(dst_words.len());
        let (src, dst) = (&src[..elems], dst_words[..elems].as_flattened_mut());
        let (chunks, rest) = src.as_chunks::<16>();
        let (out, out_rest) = dst.as_chunks_mut::<64>();
        let scale = _mm256_set1_ps(scale);
        let offset = _mm256_set1_ps(offset);
        let divisor = _mm256_set1_ps(divisor);
        // Indexed, not zipped: without LTO, `Zip::new` stays an out-of-line call in this kernel.
        let n = chunks.len().min(out.len());
        let chunks = &chunks[..n];
        let out = &mut out[..n];
        for i in 0..n {
            out[i] = f32_words(chunks[i], scale, offset, divisor);
        }
        if !rest.is_empty() {
            let words = f32_words(load_head::<16>(rest), scale, offset, divisor);
            store_f32_head(out_rest, &words);
        }
    }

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

    #[inline]
    fn store_head(dst: &mut [u8], words: &[u8; 32]) {
        copy_head(dst, words);
    }

    #[derive(Clone, Copy)]
    struct Bf16Rgb {
        masks: [[__m128i; 3]; 3],
        scale: __m256,
        offset: [__m256; 3],
        reciprocal: [__m256; 3],
        bias: __m256i,
    }

    impl Bf16Rgb {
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
    #[expect(
        clippy::too_many_arguments,
        reason = "placed patch grid adds origin beside scale, offset, and reciprocal"
    )]
    fn write_bf16_patches_avx2<const PLACED: bool>(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        origin: (usize, usize),
        pad: [[u8; 2]; 3],
        scale: f32,
        offset: [f32; 3],
        reciprocal: [f32; 3],
    ) {
        let formula = Bf16Rgb::new(scale, offset, reciprocal);
        layout.rows_at::<2, PLACED>(dst, rgb, origin, pad, |cells, pixels| {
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

    #[inline]
    fn bf16_scalar(value: u8, scale: f32, offset: f32, reciprocal: f32) -> [u8; 2] {
        let bits = ((f32::from(value) * scale - offset) * reciprocal).to_bits();
        ((bits.wrapping_add(0x8000) >> 16) as u16).to_le_bytes()
    }

    /// Same separate multiply-and-add and half-up rounding as the `mul_add_op` vector step
    /// (unfused, unlike `fma_op`).
    #[inline]
    fn bf16_affine_scalar(value: u8, slope: f32, intercept: f32) -> [u8; 2] {
        let bits = (f32::from(value) * slope + intercept).to_bits();
        ((bits.wrapping_add(0x8000) >> 16) as u16).to_le_bytes()
    }

    fn write_bf16_scalar(dst: &mut [u8], src: &[u8], scale: f32, offset: f32, reciprocal: f32) {
        for (out, &value) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src) {
            *out = bf16_scalar(value, scale, offset, reciprocal);
        }
    }

    #[cfg(test)]
    pub(super) fn write_bf16_patches_scalar(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        pad: [[u8; 2]; 3],
        scale: f32,
        offset: [f32; 3],
        reciprocal: [f32; 3],
    ) {
        write_bf16_patches_scalar_at::<false>(
            dst,
            rgb,
            layout,
            (0, 0),
            pad,
            scale,
            offset,
            reciprocal,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "placed patch grid adds origin beside scale, offset, and reciprocal"
    )]
    #[inline(never)]
    pub(super) fn write_bf16_patches_scalar_at<const PLACED: bool>(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        origin: (usize, usize),
        pad: [[u8; 2]; 3],
        scale: f32,
        offset: [f32; 3],
        reciprocal: [f32; 3],
    ) {
        layout.rows_at::<2, PLACED>(dst, rgb, origin, pad, |cells, pixels| {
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

    #[multiversion(targets("x86_64+avx2"))]
    pub(super) fn write_bf16_steps(dst: &mut [u8], src: &[u8], factor: f32, mean: f32) {
        kernel_or_plain!(
            write_bf16_steps_avx2(dst, src, factor, mean),
            write_bf16_steps_scalar(dst, src, factor, mean)
        );
    }

    #[multiversion(targets("x86_64+avx2"))]
    pub(super) fn write_f32_steps(dst: &mut [u8], src: &[u8], factor: f32, mean: f32) {
        kernel_or_plain!(
            write_f32_steps_avx2(dst, src, factor, mean),
            write_f32_steps_scalar(dst, src, factor, mean)
        );
    }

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

    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    macro_rules! steps_f16_pair {
        ($low:expr, $high:expr, $f:expr, $m:expr, $bias:expr, $word:expr) => {{
            let lo_f = _mm256_castsi256_ps(_mm256_and_si256(
                steps_bits($low, $f, $m, $bias, $word),
                $word,
            ));
            let hi_f = _mm256_castsi256_ps(_mm256_and_si256(
                steps_bits($high, $f, $m, $bias, $word),
                $word,
            ));
            let lo_h: [u8; 16] =
                bytemuck::must_cast(_mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(lo_f));
            let hi_h: [u8; 16] =
                bytemuck::must_cast(_mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(hi_f));
            bytemuck::must_cast::<[[u8; 16]; 2], [u8; 32]>([lo_h, hi_h])
        }};
    }

    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    #[cfg_attr(not(target_feature = "fma"), multiversion(targets("x86_64+avx2+f16c")))]
    #[cfg_attr(target_feature = "fma", multiversion(targets("x86_64+avx2+fma+f16c")))]
    pub(super) fn write_f16_steps(dst: &mut [u8], src: &[u8], factor: f32, mean: f32) {
        multiversion::target::match_target! {
            "x86_64+avx2+f16c" => write_f16_steps_avx2(dst, src, factor, mean),
            _ => write_f16_steps_scalar(dst, src, factor, mean),
        }
    }

    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    #[target_feature(enable = "avx2,f16c")]
    fn write_f16_steps_avx2(dst: &mut [u8], src: &[u8], factor: f32, mean: f32) {
        #[cfg(test)]
        super::tests::steps_f16_probe::record_run();
        let n = src.len().min(dst.len() / 2);
        let (src, dst) = (&src[..n], &mut dst[..n * 2]);
        let (chunks, rest) = src.as_chunks::<16>();
        let (out, out_rest) = dst.as_chunks_mut::<32>();
        let factor = _mm256_set1_ps(factor);
        let mean = _mm256_set1_ps(mean);
        let bias = _mm256_set1_epi32(0x8000);
        let word = _mm256_set1_epi32(-0x1_0000);
        let words = |chunk: [u8; 16]| -> [u8; 32] {
            let [low, high] = widen(chunk);
            steps_f16_pair!(low, high, factor, mean, bias, word)
        };
        for (chunk, out) in chunks.iter().zip(out.iter_mut()) {
            *out = words(*chunk);
        }
        if !rest.is_empty() {
            let mut chunk = [0u8; 16];
            chunk[..rest.len()].copy_from_slice(rest);
            let tail = words(chunk);
            store_head(out_rest, &tail);
        }
    }

    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    fn write_f16_steps_scalar(dst: &mut [u8], src: &[u8], factor: f32, mean: f32) {
        let n = src.len().min(dst.len() / 2);
        for (out, &value) in dst[..n * 2]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(&src[..n])
        {
            let v = f32::from_bits(steps_bits_scalar(value, factor, mean) & 0xffff_0000);
            *out = super::f32_to_f16_bits(v).to_le_bytes();
        }
    }

    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    #[cfg_attr(not(target_feature = "fma"), multiversion(targets("x86_64+avx2+f16c")))]
    #[cfg_attr(target_feature = "fma", multiversion(targets("x86_64+avx2+fma+f16c")))]
    pub(super) fn write_f16_steps_patches(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        pad: [[u8; 2]; 3],
        factor: [f32; 3],
        mean: [f32; 3],
    ) {
        multiversion::target::match_target! {
            "x86_64+avx2+f16c" => write_f16_steps_patches_avx2(dst, rgb, layout, pad, factor, mean),
            _ => write_f16_steps_patches_scalar(dst, rgb, layout, pad, factor, mean),
        }
    }

    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    macro_rules! steps_f16_ch {
        ($ch:expr, $lo:expr, $hi:expr, $f:expr, $m:expr, $bias:expr, $word:expr) => {{
            let low = _mm256_cvtepi32_ps(_mm256_shuffle_epi8(
                $lo,
                bytemuck::must_cast(GATHER_F32[$ch][0]),
            ));
            let high = _mm256_cvtepi32_ps(_mm256_shuffle_epi8(
                $hi,
                bytemuck::must_cast(GATHER_F32[$ch][1]),
            ));
            steps_f16_pair!(low, high, $f, $m, $bias, $word)
        }};
    }

    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    #[target_feature(enable = "avx2,f16c")]
    fn write_f16_steps_patches_avx2(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        pad: [[u8; 2]; 3],
        factor: [f32; 3],
        mean: [f32; 3],
    ) {
        #[cfg(test)]
        super::tests::steps_f16_probe::record_patches();
        let factor_v = factor.map(|v| _mm256_set1_ps(v));
        let mean_v = mean.map(|v| _mm256_set1_ps(v));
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
                let (lo_in, hi_in) = load_f32_windows(window);
                *r = steps_f16_ch!(0, lo_in, hi_in, factor_v[0], mean_v[0], bias, word);
                *g = steps_f16_ch!(1, lo_in, hi_in, factor_v[1], mean_v[1], bias, word);
                *b = steps_f16_ch!(2, lo_in, hi_in, factor_v[2], mean_v[2], bias, word);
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
            let r = steps_f16_ch!(0, lo_in, hi_in, factor_v[0], mean_v[0], bias, word);
            let g = steps_f16_ch!(1, lo_in, hi_in, factor_v[1], mean_v[1], bias, word);
            let b = steps_f16_ch!(2, lo_in, hi_in, factor_v[2], mean_v[2], bias, word);
            store_head(red_tail, &r);
            store_head(green_tail, &g);
            store_head(blue_tail, &b);
        });
    }

    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    pub(super) fn write_f16_steps_patches_scalar(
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
                    let v = f32::from_bits(steps_bits_scalar(px[ch], f, m) & 0xffff_0000);
                    *out = super::f32_to_f16_bits(v).to_le_bytes();
                }
            }
        });
    }

    const BCAST_RUN: [[u8; 32]; 2] = {
        let (mut m, mut i) = ([[0u8; 32]; 2], 0);
        while i < 32 {
            (m[0][i], m[1][i], i) = ((i / 4) as u8, (8 + i / 4) as u8, i + 1);
        }
        m
    };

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
            let (dst_words, _) = $dst.as_chunks_mut::<4>();
            let n = $src.len().min(dst_words.len());
            let (src, dst_words) = (&$src[..n], &mut dst_words[..n]);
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
            // Indexed over word chunks: avoids `Zip::new` loop overhead.
            let ((c32, r32), (o32_w, or32_w)) =
                (src.as_chunks::<32>(), dst_words.as_chunks_mut::<32>());
            let n32 = c32.len().min(o32_w.len());
            let (c32, o32_w) = (&c32[..n32], &mut o32_w[..n32]);
            for i in 0..n32 {
                let [c0, c1]: [[u8; 16]; 2] = bytemuck::must_cast(c32[i]);
                o32_w[i] = bytemuck::must_cast([run16!(c0), run16!(c1)]);
            }
            let ((c16, rest), (o16_w, or_w)) =
                (r32.as_chunks::<16>(), or32_w.as_chunks_mut::<16>());
            if let (Some(c), Some(o)) = (c16.first(), o16_w.first_mut()) {
                *o = bytemuck::must_cast(run16!(*c));
            }
            if !rest.is_empty() {
                let words = run16!(load_head::<16>(rest));
                store_f32_head(or_w.as_flattened_mut(), &words);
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
        #[cfg(all(test, not(target_feature = "avx2")))]
        super::kernel_probes::record_f32_fma();
        write_f32_broadcast_run_body!(d, s, sl, ic, fma_op);
    }

    #[target_feature(enable = "avx2")]
    fn f32_bcast_run_avx2(d: &mut [u8], s: &[u8], sl: f32, ic: f32) {
        #[cfg(all(test, not(target_feature = "avx2")))]
        super::kernel_probes::record_f32_avx2();
        write_f32_broadcast_run_body!(d, s, sl, ic, mul_add_op);
    }

    #[inline(always)]
    fn write_f32_broadcast_run_scalar(dst: &mut [u8], src: &[u8], slope: f32, intercept: f32) {
        #[cfg(test)]
        super::kernel_probes::record_f32_scalar();
        for (o, &v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src) {
            *o = f32_broadcast_scalar(v, slope, intercept);
        }
    }

    #[multiversion(targets("x86_64+avx2+fma", "x86_64+avx2"))]
    pub(super) fn write_f32_broadcast_run(dst: &mut [u8], src: &[u8], slope: f32, intercept: f32) {
        affine_dispatch!(
            f32_bcast_run_fma(dst, src, slope, intercept),
            f32_bcast_run_avx2(dst, src, slope, intercept),
            write_f32_broadcast_run_scalar(dst, src, slope, intercept)
        );
    }

    #[cfg(all(test, not(target_feature = "avx2")))]
    #[multiversion(targets("x86_64+avx2"))]
    pub(super) fn write_f32_broadcast_run_nofma_for_test(
        dst: &mut [u8],
        src: &[u8],
        slope: f32,
        intercept: f32,
    ) {
        multiversion::target::match_target! {
            "x86_64+avx2" => f32_bcast_run_avx2(dst, src, slope, intercept),
            _ => write_f32_broadcast_run_scalar(dst, src, slope, intercept),
        }
    }

    #[inline]
    pub(super) fn f32_broadcast_scalar(value: u8, slope: f32, intercept: f32) -> [u8; 4] {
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
pub(crate) mod tests {
    use super::*;
    #[cfg(target_arch = "x86_64")]
    use crate::test_support::lcg_bytes;

    pub(crate) fn f16_oracle(input: &crate::encoder_inputs::EncoderInput) -> Vec<u8> {
        input
            .as_f32()
            .iter()
            .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
            .collect()
    }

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

    fn image_bytes(layout: &PatchGrid) -> Vec<u8> {
        (0..layout.image.0 * layout.image.1 * 3)
            .map(|index| (index * 131 + index / 3 * 17 + 5) as u8)
            .collect()
    }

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

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[should_panic(expected = "a patch grid over slices of other lengths")]
    fn a_patch_walk_over_a_short_wire_buffer_stops_at_its_length_check() {
        walk_short_slices(2, 0);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[should_panic(expected = "a patch grid over slices of other lengths")]
    fn a_patch_walk_over_a_short_image_stops_at_its_length_check() {
        walk_short_slices(0, 3);
    }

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

    #[test]
    fn write_f32_matches_reference_across_lengths_guards_and_mismatched_slices() {
        let norm = PixelNorm {
            scale: 1.0,
            offset: [0.48 * 255.0; 3],
            divisor: [0.27 * 255.0; 3],
            channel_block: 201,
        };
        let f32s = norm.table_f32().map(|channel| channel.map(f32::to_bits));
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        if vector::detected() {
            assert!(
                F32Formula::reproducing(&norm, &f32s).is_some(),
                "vector host must select F32Formula rather than falling back to write_u32"
            );
        }

        for n in 0..=200_usize {
            let src: Vec<u8> = (0..n).map(|i| ((i * 131 + 17) % 256) as u8).collect();
            let mut expected = vec![0u8; n * 4];
            for (i, &b) in src.iter().enumerate() {
                expected[i * 4..i * 4 + 4].copy_from_slice(&f32s[0][usize::from(b)].to_le_bytes());
            }
            for off in 0..4_usize {
                let mut guarded = vec![0x5a_u8; off + n * 4 + 68];
                write_f32(&mut guarded[off..off + n * 4], &src, 201, &norm, &f32s);
                assert!(
                    guarded[..off].iter().all(|&b| b == 0x5a),
                    "write_f32 prefix guard clobbered len={n} off={off}"
                );
                assert_eq!(
                    &guarded[off..off + n * 4],
                    expected.as_slice(),
                    "write_f32 table parity len={n} off={off}"
                );
                assert!(
                    guarded[off + n * 4..].iter().all(|&b| b == 0x5a),
                    "write_f32 suffix guard clobbered len={n} off={off}"
                );
            }

            #[cfg(target_arch = "x86_64")]
            {
                let (scale, offset, divisor) = (1.0_f32 / 255.0, 0.48_f32, 0.27_f32);
                let got_scalar: Vec<u8> = src
                    .iter()
                    .flat_map(|&b| ((f32::from(b) * scale - offset) / divisor).to_le_bytes())
                    .collect();
                for off in 0..4_usize {
                    let mut guarded = vec![0x5a_u8; off + n * 4 + 68];
                    avx2::write_f32(&mut guarded[off..off + n * 4], &src, scale, offset, divisor);
                    assert!(
                        guarded[..off].iter().all(|&b| b == 0x5a),
                        "avx2::write_f32 prefix guard clobbered len={n} off={off}"
                    );
                    assert_eq!(
                        &guarded[off..off + n * 4],
                        got_scalar.as_slice(),
                        "avx2::write_f32 parity len={n} off={off}"
                    );
                    assert!(
                        guarded[off + n * 4..].iter().all(|&b| b == 0x5a),
                        "avx2::write_f32 suffix guard clobbered len={n} off={off}"
                    );

                    let mut slack = vec![0x5a_u8; off + n * 4 + 68];
                    avx2::write_f32(&mut slack[off..], &src, scale, offset, divisor);
                    assert!(
                        slack[..off].iter().all(|&b| b == 0x5a),
                        "avx2::write_f32 slack prefix guard clobbered len={n} off={off}"
                    );
                    assert_eq!(
                        &slack[off..off + n * 4],
                        got_scalar.as_slice(),
                        "avx2::write_f32 slack parity len={n} off={off}"
                    );
                    assert!(
                        slack[off + n * 4..].iter().all(|&b| b == 0x5a),
                        "avx2::write_f32 slack suffix guard clobbered len={n} off={off}"
                    );
                }
            }
        }

        #[cfg(target_arch = "x86_64")]
        {
            let (scale, offset, divisor) = (1.0_f32 / 255.0, 0.48_f32, 0.27_f32);
            for (src_len, dst_len) in [
                (1_usize, 7_usize),
                (1, 60),
                (1, 68),
                (16, 60),
                (17, 4),
                (17, 60),
                (37, 70),
            ] {
                let src: Vec<u8> = (0..src_len).map(|i| ((i * 37 + 11) % 256) as u8).collect();
                let mut got = vec![0x5a_u8; dst_len];
                avx2::write_f32(&mut got, &src, scale, offset, divisor);
                let mut want = vec![0x5a_u8; dst_len];
                let words = src_len.min(dst_len / 4);
                for (i, &b) in src[..words].iter().enumerate() {
                    let v = (f32::from(b) * scale - offset) / divisor;
                    want[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
                assert_eq!(
                    got, want,
                    "mismatched slice parity src_len={src_len} dst_len={dst_len}"
                );
            }
        }
    }

    fn half_steps() -> Bf16Steps {
        Bf16Steps {
            factor: 1.0 / 255.0,
            mean: [0.5; 3],
            std: [0.5; 3],
        }
    }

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

        let table = Bf16Steps {
            mean: [0.5, 0.25, 0.5],
            ..half_steps()
        }
        .table_f32();
        assert_eq!(table[2], table[0]);
        assert_eq!((table[1][0], table[1][255]), (-0.5, 1.5));
    }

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

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "left == right")]
    fn the_steps_writer_refuses_a_block_that_is_not_its_runs_length() {
        let writer = StepsWriter::new(&half_steps(), EncoderDtype::BFloat16).unwrap();
        let src = [0u8; 17];
        let mut dst = vec![0; (src.len() + 16) * writer.element_size()];
        writer.write_run(&mut dst, &src, 1);
    }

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

        let mut bad = f32_c;
        bad[0][128] = 0.0;
        assert!(
            PatchFormula::of_table(&bad, &clip).is_none(),
            "mismatched table must return None"
        );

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

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    #[test]
    fn bf16_affine_patch_grid_matches_scalar_reference_at_every_subpatch_and_short_tail() {
        let clip_norm = PixelNorm {
            scale: 1.0 / 255.0,
            offset: [
                0.481_454_66_f64 as f32,
                0.457_827_5,
                0.408_210_73_f64 as f32,
            ],
            divisor: [
                0.268_629_54_f64 as f32,
                0.261_302_58_f64 as f32,
                0.275_777_11_f64 as f32,
            ],
            channel_block: 196,
        };
        let writer = WireWriter::new(&clip_norm, EncoderDtype::BFloat16).unwrap();
        let Some(params) = writer.bf16_affine_params() else {
            return;
        };
        let tables = clip_norm
            .table_f32()
            .map(|ch| ch.map(|v| f32_to_bf16_bits(v).to_le_bytes()));

        let scalar_ref = |raw: &[u8],
                          width: usize,
                          patch: usize,
                          merge_size: usize,
                          temporal: usize,
                          pc_blocks: usize,
                          block_start: usize,
                          n_blocks: usize|
         -> Vec<u8> {
            let plane = patch * patch;
            let chan = temporal * plane;
            let sub = 3 * chan;
            let block_bytes = merge_size * merge_size * sub * 2;
            let mut out = vec![0x5Au8; n_blocks * block_bytes];
            for bi in 0..n_blocks {
                let blk = block_start + bi;
                let y0 = (blk / pc_blocks) * merge_size * patch;
                let x0 = (blk % pc_blocks) * merge_size * patch;
                let chunk = &mut out[bi * block_bytes..(bi + 1) * block_bytes];
                for mh in 0..merge_size {
                    for mw in 0..merge_size {
                        let sub_off = (mh * merge_size + mw) * sub * 2;
                        for (ch, ch_table) in tables.iter().enumerate() {
                            for dy in 0..patch {
                                for dx in 0..patch {
                                    let px = ((y0 + mh * patch + dy) * width
                                        + (x0 + mw * patch + dx))
                                        * 3
                                        + ch;
                                    let w = ch_table[usize::from(raw[px])];
                                    for t in 0..temporal {
                                        let pos =
                                            sub_off + (ch * chan + t * plane + dy * patch + dx) * 2;
                                        chunk[pos..pos + 2].copy_from_slice(&w);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            out
        };

        let make_rgb = |w: usize, h: usize, seed: u32| -> Vec<u8> {
            let mut s = seed.wrapping_mul(0x9e37_79b9) ^ 0xa5a5_5a5a;
            (0..w * h * 3)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 17;
                    s ^= s << 5;
                    (s >> 24) as u8
                })
                .collect()
        };

        // Patch 14: single-patch width 14 (42 trailing bytes < 48 on every row), odd blocks, twin true & false, temporal 1 & 2.
        for (merge, pc, pr, start, count) in [
            (1usize, 1usize, 1usize, 0usize, 1usize),
            (2, 1, 1, 0, 1),
            (2, 3, 2, 1, 5),
        ] {
            let (w, h) = (pc * merge * 14, pr * merge * 14);
            let raw = make_rgb(w, h, (w * 31 + h) as u32);
            let want_t2 = scalar_ref(&raw, w, 14, merge, 2, pc, start, count);
            for use_twin in [true, false] {
                let case = format!(
                    "patch14 w={w} h={h} merge={merge} pc={pc} pr={pr} start={start} count={count} twin={use_twin}"
                );
                let mut got = vec![0xA5u8; want_t2.len()];
                let ok = if use_twin {
                    avx2::write_bf16_affine_patch_grid::<14, 2, true>(
                        &raw, w, merge, pc, start, &mut got, params,
                    )
                } else {
                    avx2::write_bf16_affine_patch_grid::<14, 2, false>(
                        &raw, w, merge, pc, start, &mut got, params,
                    )
                };
                assert!(ok, "{case}: dispatched writer declined");
                assert_eq!(got, want_t2, "{case}");

                let mut nofma = vec![0xA5u8; want_t2.len()];
                let ok_nf = if use_twin {
                    avx2::write_bf16_affine_patch_grid_nofma_for_test::<14, 2, true>(
                        &raw, w, merge, pc, start, &mut nofma, params,
                    )
                } else {
                    avx2::write_bf16_affine_patch_grid_nofma_for_test::<14, 2, false>(
                        &raw, w, merge, pc, start, &mut nofma, params,
                    )
                };
                assert!(ok_nf, "{case}: nofma test hook declined");
                assert_eq!(nofma, want_t2, "{case} nofma");
            }

            let case_t1 = format!(
                "patch14 temporal=1 w={w} h={h} merge={merge} pc={pc} pr={pr} start={start} count={count}"
            );
            let want_t1 = scalar_ref(&raw, w, 14, merge, 1, pc, start, count);
            let mut got_t1 = vec![0xA5u8; want_t1.len()];
            assert!(
                avx2::write_bf16_affine_patch_grid::<14, 1, false>(
                    &raw,
                    w,
                    merge,
                    pc,
                    start,
                    &mut got_t1,
                    params,
                ),
                "{case_t1}: dispatched writer declined"
            );
            assert_eq!(got_t1, want_t1, "{case_t1}");
            let mut nofma_t1 = vec![0xA5u8; want_t1.len()];
            assert!(
                avx2::write_bf16_affine_patch_grid_nofma_for_test::<14, 1, false>(
                    &raw,
                    w,
                    merge,
                    pc,
                    start,
                    &mut nofma_t1,
                    params,
                ),
                "{case_t1}: nofma test hook declined"
            );
            assert_eq!(nofma_t1, want_t1, "{case_t1} nofma");
        }

        for (merge, pc, pr, start, count) in
            [(2usize, 1usize, 1usize, 0usize, 1usize), (2, 3, 2, 1, 5)]
        {
            let (w, h) = (pc * merge * 16, pr * merge * 16);
            let raw = make_rgb(w, h, (w * 17 + h) as u32);
            let case = format!(
                "patch16 w={w} h={h} merge={merge} pc={pc} pr={pr} start={start} count={count}"
            );
            let want = scalar_ref(&raw, w, 16, merge, 2, pc, start, count);
            let mut got = vec![0xA5u8; want.len()];
            assert!(
                avx2::write_bf16_affine_patch_grid::<16, 2, false>(
                    &raw, w, merge, pc, start, &mut got, params,
                ),
                "{case}: dispatched writer declined"
            );
            assert_eq!(got, want, "{case}");
            let mut nofma = vec![0xA5u8; want.len()];
            assert!(
                avx2::write_bf16_affine_patch_grid_nofma_for_test::<16, 2, false>(
                    &raw, w, merge, pc, start, &mut nofma, params,
                ),
                "{case}: nofma test hook declined"
            );
            assert_eq!(nofma, want, "{case} nofma");
            let want_t1 = scalar_ref(&raw, w, 16, merge, 1, pc, start, count);
            let mut got_t1 = vec![0xA5u8; want_t1.len()];
            assert!(
                avx2::write_bf16_affine_patch_grid::<16, 1, false>(
                    &raw,
                    w,
                    merge,
                    pc,
                    start,
                    &mut got_t1,
                    params,
                ),
                "{case} temporal=1: dispatched writer declined"
            );
            assert_eq!(got_t1, want_t1, "{case} temporal=1");
        }

        // Distinguish FMA vs separate mul+add rounding on byte 3 (0x3f80 vs 0x3f81).
        let split_slope = f32::from_bits(0x3f80_0001);
        let split_intercept = f32::from_bits(0x3f80_8000) - 3.0 * split_slope;
        let split = VerifiedBf16Affine::from_parts_for_test([split_slope; 3], [split_intercept; 3]);
        let want_fma_word = 0x3f80_u16.to_le_bytes();
        let want_sep_word = 0x3f81_u16.to_le_bytes();
        let want_disp_word = if std::arch::is_x86_feature_detected!("fma") {
            want_fma_word
        } else {
            want_sep_word
        };
        let raw14 = vec![3u8; 14 * 14 * 3];
        for use_twin in [true, false] {
            let mut disp = vec![0xA5u8; 14 * 14 * 3 * 2 * 2];
            let ok = if use_twin {
                avx2::write_bf16_affine_patch_grid::<14, 2, true>(
                    &raw14, 14, 1, 1, 0, &mut disp, split,
                )
            } else {
                avx2::write_bf16_affine_patch_grid::<14, 2, false>(
                    &raw14, 14, 1, 1, 0, &mut disp, split,
                )
            };
            assert!(ok, "patch14 fma split twin={use_twin} declined");
            assert_eq!(
                &disp[..2],
                &want_disp_word,
                "patch14 fma split twin={use_twin} dispatched"
            );
            let mut nf = vec![0xA5u8; disp.len()];
            let ok_nf = if use_twin {
                avx2::write_bf16_affine_patch_grid_nofma_for_test::<14, 2, true>(
                    &raw14, 14, 1, 1, 0, &mut nf, split,
                )
            } else {
                avx2::write_bf16_affine_patch_grid_nofma_for_test::<14, 2, false>(
                    &raw14, 14, 1, 1, 0, &mut nf, split,
                )
            };
            assert!(ok_nf, "patch14 fma split twin={use_twin} nofma declined");
            assert_eq!(
                &nf[..2],
                &want_sep_word,
                "patch14 fma split twin={use_twin} nofma"
            );
        }
        let raw16 = vec![3u8; 16 * 16 * 3];
        let mut disp16 = vec![0xA5u8; 16 * 16 * 3 * 2 * 2];
        assert!(
            avx2::write_bf16_affine_patch_grid::<16, 2, false>(
                &raw16,
                16,
                1,
                1,
                0,
                &mut disp16,
                split,
            ),
            "patch16 fma split declined"
        );
        assert_eq!(
            &disp16[..2],
            &want_disp_word,
            "patch16 fma split dispatched"
        );
        let mut nf16 = vec![0xA5u8; disp16.len()];
        assert!(
            avx2::write_bf16_affine_patch_grid_nofma_for_test::<16, 2, false>(
                &raw16, 16, 1, 1, 0, &mut nf16, split,
            ),
            "patch16 fma split nofma declined"
        );
        assert_eq!(&nf16[..2], &want_sep_word, "patch16 fma split nofma");

        let bad_len = std::panic::catch_unwind(|| {
            let mut short = vec![0u8; 14 * 14 * 3 * 2 * 2 - 2];
            let _ = avx2::write_bf16_affine_patch_grid::<14, 2, false>(
                &raw14, 14, 1, 1, 0, &mut short, params,
            );
        });
        assert!(bad_len.is_err(), "partial trailing band must panic");
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    #[test]
    fn f32_patch_grid_matches_scalar_across_patch_temporal_and_rejects_partial_band() {
        let clip_norm = PixelNorm {
            scale: 1.0 / 255.0,
            offset: [
                0.481_454_66_f64 as f32,
                0.457_827_5,
                0.408_210_73_f64 as f32,
            ],
            divisor: [
                0.268_629_54_f64 as f32,
                0.261_302_58_f64 as f32,
                0.275_777_11_f64 as f32,
            ],
            channel_block: 196,
        };
        let writer = WireWriter::new(&clip_norm, EncoderDtype::Float32).unwrap();
        let Some(formula) = writer.f32_formula() else {
            return;
        };
        let tables = clip_norm.table_f32().map(|ch| ch.map(f32::to_le_bytes));

        let scalar_ref = |raw: &[u8],
                          width: usize,
                          patch: usize,
                          merge_size: usize,
                          temporal: usize,
                          pc_blocks: usize,
                          block_start: usize,
                          n_blocks: usize|
         -> Vec<u8> {
            let plane = patch * patch;
            let chan = temporal * plane;
            let sub = 3 * chan;
            let block_bytes = merge_size * merge_size * sub * 4;
            let mut out = vec![0x5Au8; n_blocks * block_bytes];
            for bi in 0..n_blocks {
                let blk = block_start + bi;
                let y0 = (blk / pc_blocks) * merge_size * patch;
                let x0 = (blk % pc_blocks) * merge_size * patch;
                let chunk = &mut out[bi * block_bytes..(bi + 1) * block_bytes];
                for mh in 0..merge_size {
                    for mw in 0..merge_size {
                        let sub_off = (mh * merge_size + mw) * sub * 4;
                        for (ch, ch_table) in tables.iter().enumerate() {
                            for dy in 0..patch {
                                for dx in 0..patch {
                                    let px = ((y0 + mh * patch + dy) * width
                                        + (x0 + mw * patch + dx))
                                        * 3
                                        + ch;
                                    let w = ch_table[usize::from(raw[px])];
                                    for t in 0..temporal {
                                        let pos =
                                            sub_off + (ch * chan + t * plane + dy * patch + dx) * 4;
                                        chunk[pos..pos + 4].copy_from_slice(&w);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            out
        };

        for (merge, pc, pr, start, count) in [
            (1usize, 1usize, 1usize, 0usize, 1usize),
            (2, 1, 1, 0, 1),
            (2, 3, 2, 1, 5),
        ] {
            let (w14, h14) = (pc * merge * 14, pr * merge * 14);
            let raw14 = lcg_bytes(w14 * h14 * 3, (w14 * 31 + h14) as u32);
            let want_14_2 = scalar_ref(&raw14, w14, 14, merge, 2, pc, start, count);
            for use_twin in [true, false] {
                let mut got = vec![0xA5u8; want_14_2.len()];
                let (b_all, b_twin, b_copy) = (
                    patch_grid_probe::f32_count(),
                    patch_grid_probe::f32_twin_count(),
                    patch_grid_probe::f32_copy_count(),
                );
                let ok = if use_twin {
                    avx2::write_f32_patch_grid::<14, 2, true>(
                        &raw14, w14, merge, pc, start, &mut got, formula,
                    )
                } else {
                    avx2::write_f32_patch_grid::<14, 2, false>(
                        &raw14, w14, merge, pc, start, &mut got, formula,
                    )
                };
                assert!(ok, "f32 <14,2,twin={use_twin}> declined");
                assert_eq!(patch_grid_probe::f32_count() - b_all, 1);
                assert_eq!(
                    patch_grid_probe::f32_twin_count() - b_twin,
                    usize::from(use_twin)
                );
                assert_eq!(
                    patch_grid_probe::f32_copy_count() - b_copy,
                    usize::from(!use_twin)
                );
                crate::test_support::assert_same_bytes(
                    &got,
                    &want_14_2,
                    &format!("f32 <14,2,{use_twin}> merge={merge} start={start}"),
                );
            }

            let want_14_1 = scalar_ref(&raw14, w14, 14, merge, 1, pc, start, count);
            let mut got_14_1 = vec![0xA5u8; want_14_1.len()];
            let before = patch_grid_probe::f32_count();
            assert!(avx2::write_f32_patch_grid::<14, 1, false>(
                &raw14,
                w14,
                merge,
                pc,
                start,
                &mut got_14_1,
                formula,
            ));
            assert_eq!(patch_grid_probe::f32_count() - before, 1);
            crate::test_support::assert_same_bytes(
                &got_14_1,
                &want_14_1,
                &format!("f32 <14,1> merge={merge} start={start}"),
            );

            let (w16, h16) = (pc * merge * 16, pr * merge * 16);
            let raw16 = lcg_bytes(w16 * h16 * 3, (w16 * 17 + h16) as u32);
            let want_16_2 = scalar_ref(&raw16, w16, 16, merge, 2, pc, start, count);
            for use_twin in [true, false] {
                let mut got = vec![0xA5u8; want_16_2.len()];
                let before = patch_grid_probe::f32_count();
                let ok = if use_twin {
                    avx2::write_f32_patch_grid::<16, 2, true>(
                        &raw16, w16, merge, pc, start, &mut got, formula,
                    )
                } else {
                    avx2::write_f32_patch_grid::<16, 2, false>(
                        &raw16, w16, merge, pc, start, &mut got, formula,
                    )
                };
                assert!(ok, "f32 <16,2,twin={use_twin}> declined");
                assert_eq!(patch_grid_probe::f32_count() - before, 1);
                crate::test_support::assert_same_bytes(
                    &got,
                    &want_16_2,
                    &format!("f32 <16,2,{use_twin}> merge={merge} start={start}"),
                );
            }

            let want_16_1 = scalar_ref(&raw16, w16, 16, merge, 1, pc, start, count);
            let mut got_16_1 = vec![0xA5u8; want_16_1.len()];
            let before = patch_grid_probe::f32_count();
            assert!(avx2::write_f32_patch_grid::<16, 1, false>(
                &raw16,
                w16,
                merge,
                pc,
                start,
                &mut got_16_1,
                formula,
            ));
            assert_eq!(patch_grid_probe::f32_count() - before, 1);
            crate::test_support::assert_same_bytes(
                &got_16_1,
                &want_16_1,
                &format!("f32 <16,1> merge={merge} start={start}"),
            );
        }

        let raw14 = lcg_bytes(14 * 14 * 3, 71);
        let mut untouched = vec![0xA5u8; 14 * 14 * 3 * 2 * 4];
        let before = patch_grid_probe::f32_count();
        let ran = patch_grid_probe::without_avx2(|| {
            avx2::write_f32_patch_grid::<14, 2, true>(&raw14, 14, 1, 1, 0, &mut untouched, formula)
        });
        assert!(!ran, "without_avx2 must decline");
        assert_eq!(patch_grid_probe::f32_count() - before, 0);
        assert!(untouched.iter().all(|&b| b == 0xA5));

        let bad_len = std::panic::catch_unwind(|| {
            let mut short = vec![0u8; 14 * 14 * 3 * 2 * 4 - 4];
            let _ =
                avx2::write_f32_patch_grid::<14, 2, true>(&raw14, 14, 1, 1, 0, &mut short, formula);
        });
        let payload = bad_len.expect_err("partial trailing band must panic");
        let msg = payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| payload.downcast_ref::<&str>().copied())
            .unwrap_or("");
        assert!(
            msg.contains("band length must be a multiple of block_bytes"),
            "unexpected panic message: {msg:?}"
        );
    }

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

    #[test]
    fn steps_f16_formula_matches_table_at_vector_boundaries_and_tiles() {
        let distinct_channels = Bf16Steps {
            factor: 1.0 / 255.0,
            mean: [0.5, 0.25, 0.75],
            std: [0.5, 0.5, 0.25],
        };
        for (name, steps) in [
            ("half_steps", half_steps()),
            ("distinct_channels", distinct_channels),
        ] {
            #[cfg(all(
                target_arch = "x86_64",
                not(all(target_feature = "avx2", target_feature = "f16c"))
            ))]
            {
                let table = steps.table_f32();
                let got_formula = StepsF16Formula::reproducing(&steps);
                assert_eq!(
                    got_formula.is_some(),
                    crate::encoder_inputs::f16c_kernel_runs(),
                    "{name}: StepsF16Formula availability must match f16c_kernel_runs()"
                );
                if let Some(formula) = got_formula {
                    for len in [0usize, 1, 15, 16, 17, 31, 32, 33, 63, 64, 67, 256, 259] {
                        let src: Vec<u8> = (0..len).map(|i| (i * 37 + len) as u8).collect();
                        for (ch, ch_table) in table.iter().enumerate() {
                            let mut dst = vec![0xA5u8; len * 2];
                            let before = steps_f16_probe::run_count();
                            formula.write_run(&mut dst, &src, ch);
                            assert_eq!(
                                steps_f16_probe::run_count() - before,
                                1,
                                "{name}: probe ch={ch} len={len}"
                            );
                            assert_eq!(
                                dst,
                                table_words(ch_table, &src, EncoderDtype::Float16),
                                "{name}: write_run ch={ch} len={len}"
                            );
                        }
                    }
                    // Mismatched slice lengths must clamp cleanly to min(src.len(), dst.len() / 2).
                    let long_src: Vec<u8> = (0..37u8).collect();
                    let mut short_dst = vec![0xA5u8; 35];
                    formula.write_run(&mut short_dst, &long_src, 0);
                    assert_eq!(
                        &short_dst[..34],
                        table_words(&table[0], &long_src[..17], EncoderDtype::Float16).as_slice(),
                        "{name}: clamped short_dst prefix"
                    );
                    assert_eq!(short_dst[34], 0xA5, "{name}: trailing odd byte untouched");
                    let mut long_dst = vec![0xA5u8; 64];
                    formula.write_run(&mut long_dst, &long_src[..17], 0);
                    assert_eq!(
                        &long_dst[..34],
                        table_words(&table[0], &long_src[..17], EncoderDtype::Float16).as_slice(),
                        "{name}: clamped short_src prefix"
                    );
                    assert!(
                        long_dst[34..].iter().all(|&b| b == 0xA5),
                        "{name}: bytes past short_src must remain untouched"
                    );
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
                        let mut got = vec![0xA5u8; cells * 2];
                        let before = steps_f16_probe::count();
                        formula.write_patches(&mut got, &rgb, &layout);
                        assert_eq!(
                            steps_f16_probe::count() - before,
                            1,
                            "{name}: probe {image:?} {grid:?} patch={patch}"
                        );
                        let mut want = Vec::with_capacity(cells * 2);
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
                                                &f32_to_f16_bits(table[ch][usize::from(byte)])
                                                    .to_le_bytes(),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        assert_eq!(
                            got, want,
                            "{name}: dirty 0xA5 f16 patches {image:?} {grid:?} patch={patch}"
                        );
                        let mut scalar_got = vec![0xA5u8; cells * 2];
                        avx2::write_f16_steps_patches_scalar(
                            &mut scalar_got,
                            &rgb,
                            &layout,
                            formula.pad,
                            formula.factor,
                            formula.mean,
                        );
                        assert_eq!(
                            scalar_got, want,
                            "{name}: scalar f16 patches {image:?} {grid:?} patch={patch}"
                        );
                    }
                }
            }
            #[cfg(not(all(
                target_arch = "x86_64",
                not(all(target_feature = "avx2", target_feature = "f16c"))
            )))]
            {
                assert!(!crate::encoder_inputs::f16c_kernel_runs());
                assert_f16_steps_table_road(&steps, &name);
            }
        }
    }

    #[cfg(not(all(
        target_arch = "x86_64",
        not(all(target_feature = "avx2", target_feature = "f16c"))
    )))]
    fn assert_f16_steps_table_road(steps: &Bf16Steps, label: &dyn std::fmt::Display) {
        let table = steps.table_f32();
        let writer = StepsWriter::new(steps, EncoderDtype::Float16)
            .unwrap_or_else(|| panic!("{label}: table fallback must accept {steps:?}"));
        assert!(
            writer.patch_writer().is_none() && writer.f32_patch_writer().is_none(),
            "{label}: Float16 must take table road for {steps:?}"
        );
        let src: Vec<u8> = (0u8..=255).collect();
        for (ch, ch_table) in table.iter().enumerate() {
            let mut dst = vec![0xA5u8; 512];
            writer.write_run(&mut dst, &src, ch);
            assert_eq!(
                dst,
                table_words(ch_table, &src, EncoderDtype::Float16),
                "{label}: table road ch={ch} {steps:?}"
            );
        }
    }

    #[test]
    fn steps_f16_formula_declines_non_reproducing_non_finite_and_no_f16c() {
        let declined = [
            Bf16Steps {
                factor: 1.0 / 255.0,
                mean: [0.485, 0.456, 0.406],
                std: [0.229, 0.224, 0.225],
            },
            Bf16Steps {
                factor: 1.0 / 255.0,
                mean: [0.5; 3],
                std: [0.3, 0.5, 0.5],
            },
            Bf16Steps {
                factor: 1.0 / 255.0,
                mean: [0.5; 3],
                std: [0.5, 0.3, 0.5],
            },
            Bf16Steps {
                factor: 1.0 / 255.0,
                mean: [0.5; 3],
                std: [0.5, 0.5, 0.3],
            },
            Bf16Steps {
                factor: 1.0 / 255.0,
                mean: [0.5; 3],
                std: [0.0, 0.5, 0.5],
            },
            Bf16Steps {
                factor: 1.0 / 255.0,
                mean: [f32::NAN, 0.5, 0.5],
                std: [0.5; 3],
            },
            Bf16Steps {
                factor: f32::INFINITY,
                mean: [0.5; 3],
                std: [0.5; 3],
            },
        ];
        #[cfg(all(
            target_arch = "x86_64",
            not(all(target_feature = "avx2", target_feature = "f16c"))
        ))]
        {
            assert!(StepsF16Formula::check(&half_steps(), false).is_none());
            for steps in declined {
                assert!(
                    StepsF16Formula::reproducing(&steps).is_none(),
                    "must decline {steps:?}"
                );
            }
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            not(all(target_feature = "avx2", target_feature = "f16c"))
        )))]
        {
            for steps in declined {
                assert_f16_steps_table_road(&steps, &"declined");
            }
        }
    }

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

    #[test]
    #[cfg(all(
        target_arch = "x86_64",
        not(all(target_feature = "avx2", target_feature = "f16c"))
    ))]
    fn write_f16_affine_matches_scalar_across_lengths_guards_and_mismatched_slices() {
        let want_word = |b: u8, slope: f32, intercept: f32, fma: bool| -> [u8; 2] {
            let val = if fma {
                f32::from(b).mul_add(slope, intercept)
            } else {
                f32::from(b) * slope + intercept
            };
            f32_to_f16_bits(val).to_le_bytes()
        };
        let cases = [
            (
                "clip_r",
                1.0_f32 / 255.0,
                0.481_454_66_f32,
                0.268_629_54_f32,
            ),
            ("clip_g", 1.0_f32 / 255.0, 0.457_827_5_f32, 0.261_302_6_f32),
            ("scaled", 0.5_f32 / 255.0, 0.37_f32, 0.61_f32),
            ("fma_split", 1.0_f32 / 255.0, 0.2_f32, 0.003_f32),
        ];
        let has_avx2_f16c = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c");
        let use_fma = has_avx2_f16c
            && (cfg!(target_feature = "fma") || std::arch::is_x86_feature_detected!("fma"));

        let mut disp_calls = 0usize;
        let mut disp_counts = kernel_probes::SplitCounts::default();
        let mut nofma_calls = 0usize;
        let mut nofma_counts = kernel_probes::SplitCounts::default();

        // Byte 51 in `fma_split` distinguishes fused from unfused in every chunk and tail lane.
        let (_, fma_scale, fma_offset, fma_divisor) = cases[3];
        let fma_recip = 1.0_f32 / fma_divisor;
        let (fma_slope, fma_intercept) = (fma_scale * fma_recip, -fma_offset * fma_recip);
        assert_eq!(
            want_word(51, fma_slope, fma_intercept, true),
            0x0034_u16.to_le_bytes(),
            "fma_split byte 51 fused word"
        );
        assert_eq!(
            want_word(51, fma_slope, fma_intercept, false),
            0x0000_u16.to_le_bytes(),
            "fma_split byte 51 unfused word"
        );
        let one_disp = if use_fma {
            kernel_probes::SplitCounts {
                fma: 1,
                avx2: 0,
                scalar: 0,
            }
        } else if has_avx2_f16c {
            kernel_probes::SplitCounts {
                fma: 0,
                avx2: 1,
                scalar: 0,
            }
        } else {
            kernel_probes::SplitCounts {
                fma: 0,
                avx2: 0,
                scalar: 1,
            }
        };
        let one_nofma = if has_avx2_f16c {
            kernel_probes::SplitCounts {
                fma: 0,
                avx2: 1,
                scalar: 0,
            }
        } else {
            kernel_probes::SplitCounts {
                fma: 0,
                avx2: 0,
                scalar: 1,
            }
        };
        {
            let src17: Vec<u8> = (0..17_usize)
                .map(|i| ((i * 131 + 17) % 256) as u8)
                .collect();
            let want17_disp: Vec<u8> = src17
                .iter()
                .flat_map(|&b| want_word(b, fma_slope, fma_intercept, use_fma))
                .collect();
            let want17_sep: Vec<u8> = src17
                .iter()
                .flat_map(|&b| want_word(b, fma_slope, fma_intercept, false))
                .collect();
            let mut exact = vec![0x5a_u8; 17 * 2];
            let before = kernel_probes::f16_counts();
            avx2::write_f16_affine(&mut exact, &src17, fma_slope, fma_intercept);
            let delta = kernel_probes::f16_counts().sub(before);
            assert_eq!(delta, one_disp, "write_f16_affine exact-size 17 dispatch");
            assert_eq!(exact, want17_disp, "write_f16_affine exact-size 17 parity");
            disp_counts = disp_counts.add(delta);
            disp_calls += 1;

            let mut exact_nofma = vec![0x5a_u8; 17 * 2];
            let before = kernel_probes::f16_counts();
            avx2::write_f16_affine_nofma_for_test(
                &mut exact_nofma,
                &src17,
                fma_slope,
                fma_intercept,
            );
            let delta = kernel_probes::f16_counts().sub(before);
            assert_eq!(
                delta, one_nofma,
                "write_f16_affine_nofma exact-size 17 dispatch"
            );
            assert_eq!(
                exact_nofma, want17_sep,
                "write_f16_affine_nofma exact-size 17 parity"
            );
            nofma_counts = nofma_counts.add(delta);
            nofma_calls += 1;
        }
        for n in 0..=63_usize {
            let src = vec![51_u8; n];
            let want_disp: Vec<u8> = src
                .iter()
                .flat_map(|&b| want_word(b, fma_slope, fma_intercept, use_fma))
                .collect();
            let want_sep: Vec<u8> = src
                .iter()
                .flat_map(|&b| want_word(b, fma_slope, fma_intercept, false))
                .collect();

            let mut got = vec![0x5a_u8; n * 2 + 16];
            let before = kernel_probes::f16_counts();
            avx2::write_f16_affine(&mut got, &src, fma_slope, fma_intercept);
            disp_counts = disp_counts.add(kernel_probes::f16_counts().sub(before));
            disp_calls += 1;
            assert_eq!(
                &got[..n * 2],
                want_disp.as_slice(),
                "write_f16_affine byte-51 disp len={n}"
            );
            assert!(
                got[n * 2..].iter().all(|&b| b == 0x5a),
                "write_f16_affine byte-51 disp suffix len={n}"
            );

            let mut nofma = vec![0x5a_u8; n * 2 + 16];
            let before = kernel_probes::f16_counts();
            avx2::write_f16_affine_nofma_for_test(&mut nofma, &src, fma_slope, fma_intercept);
            nofma_counts = nofma_counts.add(kernel_probes::f16_counts().sub(before));
            nofma_calls += 1;
            assert_eq!(
                &nofma[..n * 2],
                want_sep.as_slice(),
                "write_f16_affine byte-51 nofma len={n}"
            );
            assert!(
                nofma[n * 2..].iter().all(|&b| b == 0x5a),
                "write_f16_affine byte-51 nofma suffix len={n}"
            );
        }

        for (name, scale, offset, divisor) in cases {
            let recip = 1.0_f32 / divisor;
            let (slope, intercept) = (scale * recip, -offset * recip);
            for n in 0..=300_usize {
                let src: Vec<u8> = (0..n).map(|i| ((i * 131 + 17) % 256) as u8).collect();
                let want_disp: Vec<u8> = src
                    .iter()
                    .flat_map(|&b| want_word(b, slope, intercept, use_fma))
                    .collect();
                let mut want_sep = vec![0u8; n * 2];
                avx2::write_f16_affine_scalar(&mut want_sep, &src, slope, intercept);

                for off in 0..4_usize {
                    let mut slack = vec![0x5a_u8; off + n * 2 + 68];
                    let before = kernel_probes::f16_counts();
                    avx2::write_f16_affine(&mut slack[off..], &src, slope, intercept);
                    disp_counts = disp_counts.add(kernel_probes::f16_counts().sub(before));
                    disp_calls += 1;
                    assert_eq!(
                        &slack[off..off + n * 2],
                        want_disp.as_slice(),
                        "write_f16_affine slack parity {name} len={n} off={off}"
                    );
                    assert!(
                        slack[off + n * 2..].iter().all(|&b| b == 0x5a),
                        "write_f16_affine slack suffix {name} len={n} off={off}"
                    );

                    let mut nofma = vec![0x5a_u8; off + n * 2 + 68];
                    let before = kernel_probes::f16_counts();
                    avx2::write_f16_affine_nofma_for_test(
                        &mut nofma[off..],
                        &src,
                        slope,
                        intercept,
                    );
                    nofma_counts = nofma_counts.add(kernel_probes::f16_counts().sub(before));
                    nofma_calls += 1;
                    assert_eq!(
                        &nofma[off..off + n * 2],
                        want_sep.as_slice(),
                        "write_f16_affine_nofma parity {name} len={n} off={off}"
                    );
                    assert!(
                        nofma[off + n * 2..].iter().all(|&b| b == 0x5a),
                        "write_f16_affine_nofma suffix {name} len={n} off={off}"
                    );
                }
            }

            for (src_len, dst_len) in [
                (1_usize, 3_usize),
                (1, 60),
                (1, 68),
                (16, 30),
                (17, 1),
                (17, 2),
                (17, 30),
                (17, 31),
                (33, 62),
                (37, 70),
                (37, 71),
            ] {
                let src: Vec<u8> = (0..src_len).map(|i| ((i * 37 + 11) % 256) as u8).collect();
                let elems = src_len.min(dst_len / 2);

                let mut got = vec![0x5a_u8; dst_len];
                let before = kernel_probes::f16_counts();
                avx2::write_f16_affine(&mut got, &src, slope, intercept);
                disp_counts = disp_counts.add(kernel_probes::f16_counts().sub(before));
                disp_calls += 1;
                let mut want = vec![0x5a_u8; dst_len];
                for (i, &b) in src[..elems].iter().enumerate() {
                    want[i * 2..i * 2 + 2]
                        .copy_from_slice(&want_word(b, slope, intercept, use_fma));
                }
                assert_eq!(
                    got, want,
                    "write_f16_affine mismatched {name} src_len={src_len} dst_len={dst_len}"
                );

                let mut got_nofma = vec![0x5a_u8; dst_len];
                let before = kernel_probes::f16_counts();
                avx2::write_f16_affine_nofma_for_test(&mut got_nofma, &src, slope, intercept);
                nofma_counts = nofma_counts.add(kernel_probes::f16_counts().sub(before));
                nofma_calls += 1;
                let mut want_nofma = vec![0x5a_u8; dst_len];
                for (i, &b) in src[..elems].iter().enumerate() {
                    want_nofma[i * 2..i * 2 + 2]
                        .copy_from_slice(&want_word(b, slope, intercept, false));
                }
                assert_eq!(
                    got_nofma, want_nofma,
                    "write_f16_affine_nofma mismatched {name} src_len={src_len} dst_len={dst_len}"
                );
            }
        }

        assert!(disp_calls > 0 && nofma_calls > 0);
        assert_eq!(
            disp_counts,
            one_disp.times(disp_calls),
            "write_f16_affine dispatched road counts mismatch"
        );
        assert_eq!(
            nofma_counts,
            one_nofma.times(nofma_calls),
            "write_f16_affine_nofma_for_test road counts mismatch"
        );
        let edge_cases = [
            ("nan", f32::NAN, 0.0_f32),
            ("pos_inf", f32::INFINITY, 1.0_f32),
            ("neg_inf", f32::NEG_INFINITY, -1.0_f32),
            ("subnormal", f32::from_bits(0x3380_0000), 0.0_f32),
            ("f16_tie_norm", f32::from_bits(0x3a00_0000), 1.0_f32),
            ("f16_tie_sub", f32::from_bits(0x3300_0000), 0.0_f32),
            ("overflow_inf", 1024.0_f32, 65_500.0_f32),
        ];
        for (ename, slope, intercept) in edge_cases {
            for n in 0..=47_usize {
                let src: Vec<u8> = (0..n).map(|i| ((i * 37 + 1) % 256) as u8).collect();
                let want: Vec<u8> = src
                    .iter()
                    .flat_map(|&b| want_word(b, slope, intercept, use_fma))
                    .collect();
                let mut got = vec![0x5a_u8; n * 2 + 16];
                avx2::write_f16_affine(&mut got, &src, slope, intercept);
                assert_eq!(
                    &got[..n * 2],
                    want.as_slice(),
                    "write_f16_affine edge {ename} len={n}"
                );
                assert!(
                    got[n * 2..].iter().all(|&b| b == 0x5a),
                    "write_f16_affine edge guard {ename} len={n}"
                );
            }
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn write_f32_broadcast_run_matches_scalar_across_lengths_guards_and_mismatched_slices() {
        let want_word = |b: u8, slope: f32, intercept: f32, fma: bool| -> [u8; 4] {
            let f = (((u32::from(b) * 0x0101_0101) >> 2) + 1) as f32;
            let v = if fma {
                f.mul_add(slope, intercept)
            } else {
                f * slope + intercept
            };
            v.to_le_bytes()
        };
        let cases = [
            ("half_asym", 1.0_f64, 0.5_f64, 0.3_f64),
            ("clip_r", 1.0_f64, 0.481_454_66_f64, 0.268_629_54_f64),
            ("scaled", 0.75_f64, 0.37_f64, 0.61_f64),
        ];
        let expect_avx2 =
            cfg!(not(target_feature = "avx2")) && std::arch::is_x86_feature_detected!("avx2");
        let use_fma = expect_avx2 && std::arch::is_x86_feature_detected!("fma");
        let one_disp = if use_fma {
            kernel_probes::SplitCounts {
                fma: 1,
                avx2: 0,
                scalar: 0,
            }
        } else if expect_avx2 {
            kernel_probes::SplitCounts {
                fma: 0,
                avx2: 1,
                scalar: 0,
            }
        } else {
            kernel_probes::SplitCounts {
                fma: 0,
                avx2: 0,
                scalar: 1,
            }
        };
        #[cfg(not(target_feature = "avx2"))]
        let one_nofma = if expect_avx2 {
            kernel_probes::SplitCounts {
                fma: 0,
                avx2: 1,
                scalar: 0,
            }
        } else {
            kernel_probes::SplitCounts {
                fma: 0,
                avx2: 0,
                scalar: 1,
            }
        };

        let mut fma_diff_bytes = 0usize;
        let mut disp_calls = 0usize;
        let mut disp_counts = kernel_probes::SplitCounts::default();
        #[cfg(not(target_feature = "avx2"))]
        let mut nofma_calls = 0usize;
        #[cfg(not(target_feature = "avx2"))]
        let mut nofma_counts = kernel_probes::SplitCounts::default();

        for (name, gain, offset, divisor) in cases {
            let slope = (gain * 2.0_f64.powi(-30) / divisor) as f32;
            let intercept = (-offset / divisor) as f32;
            {
                let src17: Vec<u8> = (0..17_usize)
                    .map(|i| ((i * 131 + 17) % 256) as u8)
                    .collect();
                let want17_disp: Vec<u8> = src17
                    .iter()
                    .flat_map(|&b| want_word(b, slope, intercept, use_fma))
                    .collect();
                let mut exact = vec![0x5a_u8; 17 * 4];
                let before = kernel_probes::f32_counts();
                avx2::write_f32_broadcast_run(&mut exact, &src17, slope, intercept);
                let delta = kernel_probes::f32_counts().sub(before);
                assert_eq!(
                    delta, one_disp,
                    "write_f32_broadcast_run exact-size 17 dispatch {name}"
                );
                assert_eq!(
                    exact, want17_disp,
                    "write_f32_broadcast_run exact-size 17 parity {name}"
                );
                disp_counts = disp_counts.add(delta);
                disp_calls += 1;

                #[cfg(not(target_feature = "avx2"))]
                {
                    let want17_sep: Vec<u8> = src17
                        .iter()
                        .flat_map(|&b| want_word(b, slope, intercept, false))
                        .collect();
                    let mut exact_nofma = vec![0x5a_u8; 17 * 4];
                    let before = kernel_probes::f32_counts();
                    avx2::write_f32_broadcast_run_nofma_for_test(
                        &mut exact_nofma,
                        &src17,
                        slope,
                        intercept,
                    );
                    let delta = kernel_probes::f32_counts().sub(before);
                    assert_eq!(
                        delta, one_nofma,
                        "write_f32_broadcast_run_nofma exact-size 17 dispatch {name}"
                    );
                    assert_eq!(
                        exact_nofma, want17_sep,
                        "write_f32_broadcast_run_nofma exact-size 17 parity {name}"
                    );
                    nofma_counts = nofma_counts.add(delta);
                    nofma_calls += 1;
                }
            }
            for b in 0..=255_u8 {
                if want_word(b, slope, intercept, true) != want_word(b, slope, intercept, false) {
                    fma_diff_bytes += 1;
                }
            }
            for n in 0..=300_usize {
                let src: Vec<u8> = (0..n).map(|i| ((i * 131 + 17) % 256) as u8).collect();
                let want_disp: Vec<u8> = src
                    .iter()
                    .flat_map(|&b| want_word(b, slope, intercept, use_fma))
                    .collect();
                #[cfg(not(target_feature = "avx2"))]
                let want_sep: Vec<u8> = src
                    .iter()
                    .flat_map(|&b| want_word(b, slope, intercept, false))
                    .collect();

                for off in 0..4_usize {
                    let mut slack = vec![0x5a_u8; off + n * 4 + 68];
                    let before = kernel_probes::f32_counts();
                    avx2::write_f32_broadcast_run(&mut slack[off..], &src, slope, intercept);
                    disp_counts = disp_counts.add(kernel_probes::f32_counts().sub(before));
                    disp_calls += 1;
                    assert_eq!(
                        &slack[off..off + n * 4],
                        want_disp.as_slice(),
                        "write_f32_broadcast_run slack parity {name} len={n} off={off}"
                    );
                    assert!(
                        slack[off + n * 4..].iter().all(|&b| b == 0x5a),
                        "write_f32_broadcast_run slack suffix {name} len={n} off={off}"
                    );

                    #[cfg(not(target_feature = "avx2"))]
                    {
                        let mut nofma = vec![0x5a_u8; off + n * 4 + 68];
                        let before = kernel_probes::f32_counts();
                        avx2::write_f32_broadcast_run_nofma_for_test(
                            &mut nofma[off..],
                            &src,
                            slope,
                            intercept,
                        );
                        nofma_counts = nofma_counts.add(kernel_probes::f32_counts().sub(before));
                        nofma_calls += 1;
                        assert_eq!(
                            &nofma[off..off + n * 4],
                            want_sep.as_slice(),
                            "write_f32_broadcast_run_nofma parity {name} len={n} off={off}"
                        );
                        assert!(
                            nofma[off + n * 4..].iter().all(|&b| b == 0x5a),
                            "write_f32_broadcast_run_nofma suffix {name} len={n} off={off}"
                        );
                    }
                }
            }

            for (src_len, dst_len) in [
                (1_usize, 7_usize),
                (1, 60),
                (1, 132),
                (16, 60),
                (17, 3),
                (17, 4),
                (33, 124),
                (37, 70),
                (37, 142),
                (65, 134),
            ] {
                let src: Vec<u8> = (0..src_len).map(|i| ((i * 37 + 11) % 256) as u8).collect();
                let elems = src_len.min(dst_len / 4);

                let mut got = vec![0x5a_u8; dst_len];
                let before = kernel_probes::f32_counts();
                avx2::write_f32_broadcast_run(&mut got, &src, slope, intercept);
                disp_counts = disp_counts.add(kernel_probes::f32_counts().sub(before));
                disp_calls += 1;
                let mut want = vec![0x5a_u8; dst_len];
                for (i, &b) in src[..elems].iter().enumerate() {
                    want[i * 4..i * 4 + 4]
                        .copy_from_slice(&want_word(b, slope, intercept, use_fma));
                }
                assert_eq!(
                    got, want,
                    "write_f32_broadcast_run mismatched {name} src_len={src_len} dst_len={dst_len}"
                );

                #[cfg(not(target_feature = "avx2"))]
                {
                    let mut got_nofma = vec![0x5a_u8; dst_len];
                    let before = kernel_probes::f32_counts();
                    avx2::write_f32_broadcast_run_nofma_for_test(
                        &mut got_nofma,
                        &src,
                        slope,
                        intercept,
                    );
                    nofma_counts = nofma_counts.add(kernel_probes::f32_counts().sub(before));
                    nofma_calls += 1;
                    let mut want_nofma = vec![0x5a_u8; dst_len];
                    for (i, &b) in src[..elems].iter().enumerate() {
                        want_nofma[i * 4..i * 4 + 4]
                            .copy_from_slice(&want_word(b, slope, intercept, false));
                    }
                    assert_eq!(
                        got_nofma, want_nofma,
                        "write_f32_broadcast_run_nofma mismatched {name} src_len={src_len} dst_len={dst_len}"
                    );
                }
            }
        }
        assert!(
            fma_diff_bytes > 0,
            "write_f32_broadcast_run test cases must distinguish FMA from separate mul+add"
        );
        assert!(disp_calls > 0);
        assert_eq!(
            disp_counts,
            one_disp.times(disp_calls),
            "write_f32_broadcast_run dispatched road counts mismatch"
        );
        #[cfg(not(target_feature = "avx2"))]
        {
            assert!(nofma_calls > 0);
            assert_eq!(
                nofma_counts,
                one_nofma.times(nofma_calls),
                "write_f32_broadcast_run_nofma_for_test road counts mismatch"
            );
        }
        let edge_cases = [
            ("nan", f32::NAN, 0.0_f32),
            ("pos_inf", f32::INFINITY, 1.0_f32),
            ("neg_inf", f32::NEG_INFINITY, -1.0_f32),
            ("subnormal", f32::from_bits(1), f32::from_bits(1)),
            ("neg_zero", -0.0_f32, -0.0_f32),
        ];
        for (ename, slope, intercept) in edge_cases {
            for n in 0..=47_usize {
                let src: Vec<u8> = (0..n).map(|i| ((i * 37 + 1) % 256) as u8).collect();
                let want: Vec<u8> = src
                    .iter()
                    .flat_map(|&b| want_word(b, slope, intercept, use_fma))
                    .collect();
                let mut got = vec![0x5a_u8; n * 4 + 16];
                avx2::write_f32_broadcast_run(&mut got, &src, slope, intercept);
                assert_eq!(
                    &got[..n * 4],
                    want.as_slice(),
                    "write_f32_broadcast_run edge {ename} len={n}"
                );
                assert!(
                    got[n * 4..].iter().all(|&b| b == 0x5a),
                    "write_f32_broadcast_run edge guard {ename} len={n}"
                );
            }
        }
    }

    #[test]
    fn f16_formula_fallbacks_and_processor_dispatch() {
        use crate::{
            vision::{
                preprocessor_config::PreProcessorConfig,
                processors::{
                    Gemma4Processor, Glm53FlashProcessor, KimiK25Processor, KimiK3Processor,
                    MiniMaxM3VisionProcessor, Qwen2VLProcessor, Qwen3OmniVisionProcessor,
                    Qwen3VLProcessor,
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
        let k25_new = check_ctor("k25_new", 1, KimiK25Processor::new);
        let k25_def = check_ctor("k25_def", 1, KimiK25Processor::default);
        let k25_cfg = check_ctor("k25_cfg", 1, || {
            KimiK25Processor::from_preprocessor_config(&min_cfg)
        });
        let k3_new = check_ctor("k3_new", 1, KimiK3Processor::new);
        let k3_def = check_ctor("k3_def", 1, KimiK3Processor::default);
        let k3_cfg = check_ctor("k3_cfg", 1, || {
            KimiK3Processor::from_preprocessor_config(&min_cfg)
        });
        let q3_clone = check_ctor("q3_clone", 0, || q3_cfg.clone());
        let g4_clone = check_ctor("g4_clone", 0, || g4_new.clone());
        let glm_clone = check_ctor("glm_clone", 0, || glm_cfg.clone());
        let k25_clone = check_ctor("k25_clone", 0, || k25_cfg.clone());
        let k3_clone = check_ctor("k3_clone", 0, || k3_cfg.clone());
        let _ = (
            &q2_fb,
            &q3_for,
            &q3_omni_new,
            &q3_omni_cfg,
            &q3_omni_fb,
            &m3_new,
            &m3_cfg,
            &m3_fb,
            &k25_def,
            &k3_def,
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
            let two_pass = proc.preprocess(&[&img]).unwrap().encoder_input;
            let want = f16_oracle(&two_pass);
            assert_eq!(
                two_pass.write_as(EncoderDtype::Float16),
                want,
                "{name} two-pass write_as"
            );
            let got = proc
                .preprocess_wire(&[&img], EncoderDtype::Float16)
                .unwrap()
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::Float16);
            assert_eq!(got, want, "{name} f16 bytes");
        }
        let procs: [(&str, &dyn VisionPreProcessor, bool); 22] = [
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
            ("k25_new", &k25_new, expect_f16),
            ("k25_cfg", &k25_cfg, expect_f16),
            ("k25_clone", &k25_clone, expect_f16),
            ("k3_new", &k3_new, expect_f16),
            ("k3_cfg", &k3_cfg, expect_f16),
            ("k3_clone", &k3_clone, expect_f16),
        ];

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

            let two_pass_f16 = proc.preprocess(&[&img]).unwrap().encoder_input;
            let want_f16 = f16_oracle(&two_pass_f16);
            assert_eq!(
                two_pass_f16.write_as(EncoderDtype::Float16),
                want_f16,
                "{name} two-pass f16 write_as"
            );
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

    pub(crate) mod steps_f16_probe {
        #[cfg(all(
            target_arch = "x86_64",
            not(all(target_feature = "avx2", target_feature = "f16c"))
        ))]
        use std::cell::Cell;

        #[cfg(all(
            target_arch = "x86_64",
            not(all(target_feature = "avx2", target_feature = "f16c"))
        ))]
        thread_local! {
            static PATCH_CALLS: Cell<usize> = const { Cell::new(0) };
            static RUN_CALLS: Cell<usize> = const { Cell::new(0) };
        }

        #[cfg(all(
            target_arch = "x86_64",
            not(all(target_feature = "avx2", target_feature = "f16c"))
        ))]
        pub(crate) fn record_patches() {
            PATCH_CALLS.with(|c| c.set(c.get() + 1));
        }

        #[cfg(all(
            target_arch = "x86_64",
            not(all(target_feature = "avx2", target_feature = "f16c"))
        ))]
        pub(crate) fn record_run() {
            RUN_CALLS.with(|c| c.set(c.get() + 1));
        }

        #[cfg(all(
            target_arch = "x86_64",
            not(all(target_feature = "avx2", target_feature = "f16c"))
        ))]
        pub(crate) fn run_count() -> usize {
            RUN_CALLS.with(Cell::get)
        }

        pub(crate) fn count() -> usize {
            #[cfg(all(
                target_arch = "x86_64",
                not(all(target_feature = "avx2", target_feature = "f16c"))
            ))]
            {
                PATCH_CALLS.with(Cell::get)
            }
            #[cfg(not(all(
                target_arch = "x86_64",
                not(all(target_feature = "avx2", target_feature = "f16c"))
            )))]
            {
                0
            }
        }
    }

    pub(crate) mod f16_formula_probe {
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

        pub(crate) fn count() -> usize {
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
            assert_eq!(
                formula.mul_add_params().is_some(),
                !has_fma,
                "mul+add gate follows the separate-rounding table"
            );
            assert!(
                F32PatchFormula::reproducing(fma_mean, fma_std, rejected).is_none(),
                "mismatched FMA vs separate rounding table must be rejected"
            );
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

    #[cfg(all(debug_assertions, target_arch = "x86_64"))]
    #[test]
    #[should_panic(expected = "f32 run length mismatch")]
    fn f32_patch_formula_write_run_refuses_mismatched_lengths() {
        // Built directly: the length check precedes any kernel, so no AVX2 is needed.
        let formula = F32PatchFormula {
            slope: [1.0; 3],
            intercept: [0.0; 3],
            pad: [[0; 4]; 3],
            mul_add_ok: true,
        };
        let src = [0u8; 17];
        let mut dst = vec![0u8; (src.len() + 4) * 4];
        formula.write_run(&mut dst, &src, 0);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn f32_broadcast_patch_grid_uses_uncontracted_mul_add_across_all_patch_temporal_forms() {
        use crate::test_support::assert_same_bytes;

        const F32_TWIN_BOUND: usize = 16 << 20;

        if !avx2::detected() {
            return;
        }
        let mean = [0.481_454_66_f64, 0.457_827_5, 0.408_210_73];
        let std = [0.268_629_54_f64, 0.261_302_58, 0.275_777_11];
        let slope: [f32; 3] = std::array::from_fn(|c| (2.0_f64.powi(-30) / std[c]) as f32);
        let intercept: [f32; 3] = std::array::from_fn(|c| (-mean[c] / std[c]) as f32);

        let fma_diffs: usize = (0..3)
            .map(|c| {
                (0..=255u8)
                    .filter(|&v| {
                        let f = (((u32::from(v) * 0x0101_0101) >> 2) + 1) as f32;
                        avx2::f32_broadcast_scalar(v, slope[c], intercept[c])
                            != f.mul_add(slope[c], intercept[c]).to_le_bytes()
                    })
                    .count()
            })
            .sum();
        assert!(
            fma_diffs >= 300,
            "non-power-of-two fixture must separate mul+add from FMA, got {fma_diffs}"
        );

        fn check_form<const PATCH: usize, const TEMPORAL: usize, const TWIN: bool>(
            slope: [f32; 3],
            intercept: [f32; 3],
            expect_twin_hits: usize,
            expect_copy_hits: usize,
        ) {
            let (cols, rows, block_start) = (3usize, 2usize, 1usize);
            let width = cols * PATCH;
            let height = rows * PATCH;
            let raw = lcg_bytes(width * height * 3, (PATCH * 31 + TEMPORAL * 7) as u32);
            let plane_bytes = PATCH * PATCH * 4;
            let block_bytes = 3 * TEMPORAL * plane_bytes;
            let blocks = cols * rows - block_start;

            let mut got = vec![0xA5u8; blocks * block_bytes];
            let (before, b_twin, b_copy) = (
                patch_grid_probe::f32_broadcast_count(),
                patch_grid_probe::f32_twin_count(),
                patch_grid_probe::f32_copy_count(),
            );
            assert!(
                avx2::write_f32_broadcast_patch_grid::<PATCH, TEMPORAL, TWIN>(
                    &raw,
                    width,
                    cols,
                    block_start,
                    &mut got,
                    slope,
                    intercept,
                ),
                "broadcast grid must dispatch on AVX2 for <{PATCH}, {TEMPORAL}, {TWIN}>"
            );
            assert_eq!(
                (
                    patch_grid_probe::f32_broadcast_count() - before,
                    patch_grid_probe::f32_twin_count() - b_twin,
                    patch_grid_probe::f32_copy_count() - b_copy,
                ),
                (1, expect_twin_hits, expect_copy_hits),
                "probe counts for <{PATCH}, {TEMPORAL}, {TWIN}>"
            );

            let mut want = Vec::with_capacity(got.len());
            for blk in block_start..cols * rows {
                let (y0, x0) = ((blk / cols) * PATCH, (blk % cols) * PATCH);
                for ch in 0..3 {
                    let mut plane = Vec::with_capacity(plane_bytes);
                    for dy in 0..PATCH {
                        for dx in 0..PATCH {
                            let v = raw[((y0 + dy) * width + (x0 + dx)) * 3 + ch];
                            plane.extend_from_slice(&avx2::f32_broadcast_scalar(
                                v,
                                slope[ch],
                                intercept[ch],
                            ));
                        }
                    }
                    for _ in 0..TEMPORAL {
                        want.extend_from_slice(&plane);
                    }
                }
            }
            assert_same_bytes(
                &got,
                &want,
                &format!("mul+add parity <{PATCH}, {TEMPORAL}, {TWIN}>"),
            );

            #[cfg(not(target_feature = "avx2"))]
            patch_grid_probe::without_avx2(|| {
                let mut untouched = vec![0xA5u8; block_bytes];
                let b0 = patch_grid_probe::f32_broadcast_count();
                assert!(
                    !avx2::write_f32_broadcast_patch_grid::<PATCH, TEMPORAL, TWIN>(
                        &raw,
                        width,
                        cols,
                        0,
                        &mut untouched,
                        slope,
                        intercept,
                    )
                );
                assert_eq!(patch_grid_probe::f32_broadcast_count() - b0, 0);
                assert!(untouched.iter().all(|&b| b == 0xA5));
            });

            let bad = std::panic::catch_unwind(|| {
                let mut short = vec![0u8; block_bytes - 4];
                let _ = avx2::write_f32_broadcast_patch_grid::<PATCH, TEMPORAL, TWIN>(
                    &raw, width, cols, 0, &mut short, slope, intercept,
                );
            });
            let err = bad.expect_err("partial trailing band must panic");
            let msg = err
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| err.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("");
            assert!(
                msg.contains("band length must be a multiple of block_bytes"),
                "unexpected panic for <{PATCH}, {TEMPORAL}, {TWIN}>: {msg}"
            );
        }

        check_form::<14, 1, false>(slope, intercept, 0, 0);
        check_form::<14, 2, true>(slope, intercept, 1, 0);
        check_form::<14, 2, false>(slope, intercept, 0, 1);
        check_form::<16, 1, false>(slope, intercept, 0, 0);
        check_form::<16, 2, true>(slope, intercept, 1, 0);
        check_form::<16, 2, false>(slope, intercept, 0, 1);

        assert_eq!(WireWriter::F32_TWIN_MAX_WIRE_BYTES, F32_TWIN_BOUND);
        assert!(WireWriter::uses_f32_twin(14, 2, F32_TWIN_BOUND));
        assert!(!WireWriter::uses_f32_twin(14, 2, F32_TWIN_BOUND + 1));
        assert!(!WireWriter::uses_f32_twin(14, 1, 2_352));
        for (cols, rows, expect_wire_bytes, expect_twin, expect_twin_hits, expect_copy_hits) in [
            (60usize, 59usize, 16_652_160usize, true, 1usize, 0usize),
            (60, 60, 16_934_400, false, 0, 1),
        ] {
            let block_bytes = 3 * 2 * 14 * 14 * 4;
            let wire_bytes = cols * rows * block_bytes;
            assert_eq!(wire_bytes, expect_wire_bytes);
            assert_eq!(
                WireWriter::uses_f32_twin(14, 2, wire_bytes),
                expect_twin,
                "bound side cols={cols} rows={rows}"
            );
            let (w, h) = (cols * 14, rows * 14);
            let raw = lcg_bytes(w * h * 3, (rows * 17) as u32);
            let mut got = vec![0xA5u8; wire_bytes];
            let (b_twin, b_copy) = (
                patch_grid_probe::f32_twin_count(),
                patch_grid_probe::f32_copy_count(),
            );
            let ok = if expect_twin {
                avx2::write_f32_broadcast_patch_grid::<14, 2, true>(
                    &raw, w, cols, 0, &mut got, slope, intercept,
                )
            } else {
                avx2::write_f32_broadcast_patch_grid::<14, 2, false>(
                    &raw, w, cols, 0, &mut got, slope, intercept,
                )
            };
            assert!(ok, "bound dispatch cols={cols} rows={rows}");
            assert_eq!(
                (
                    patch_grid_probe::f32_twin_count() - b_twin,
                    patch_grid_probe::f32_copy_count() - b_copy,
                ),
                (expect_twin_hits, expect_copy_hits),
                "bound counters cols={cols} rows={rows}"
            );
            let plane_bytes = 14 * 14 * 4;
            for blk in [0usize, cols * rows / 2, cols * rows - 1] {
                let chunk = &got[blk * block_bytes..(blk + 1) * block_bytes];
                let (y0, x0) = ((blk / cols) * 14, (blk % cols) * 14);
                for (ch, ch_slice) in chunk.chunks_exact(2 * plane_bytes).enumerate() {
                    assert_same_bytes(
                        &ch_slice[..plane_bytes],
                        &ch_slice[plane_bytes..],
                        &format!("bound twins blk={blk} ch={ch} twin={expect_twin}"),
                    );
                    let mut want_plane = Vec::with_capacity(plane_bytes);
                    for dy in 0..14 {
                        for dx in 0..14 {
                            let v = raw[((y0 + dy) * w + (x0 + dx)) * 3 + ch];
                            want_plane.extend_from_slice(&avx2::f32_broadcast_scalar(
                                v,
                                slope[ch],
                                intercept[ch],
                            ));
                        }
                    }
                    assert_same_bytes(
                        &ch_slice[..plane_bytes],
                        &want_plane,
                        &format!("bound parity blk={blk} ch={ch} twin={expect_twin}"),
                    );
                }
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    #[multiversion::multiversion(targets("x86_64+avx2"))]
    fn call_placed_nofma(
        dst: &mut [u8],
        rgb: &[u8],
        layout: &PatchGrid,
        origin: (usize, usize),
        pad: [[u8; 2]; 3],
        affine: ([f32; 3], [f32; 3]),
    ) {
        multiversion::target::match_target! {
            "x86_64+avx2" => avx2::write_bf16_patches_avx2_affine::<true>(
                dst, rgb, layout, origin, pad, affine,
            ),
            _ => avx2::write_bf16_patches_affine_scalar_at::<true>(
                dst, rgb, layout, origin, pad, affine,
            ),
        }
    }

    #[test]
    fn patch_grid_placed_matches_padded_canvas_and_zero_origin_across_configurations() {
        let norms = [
            (
                "clip",
                true,
                PixelNorm {
                    scale: 1.0 / 255.0,
                    offset: [
                        0.481_454_66_f64 as f32,
                        0.457_827_5,
                        0.408_210_73_f64 as f32,
                    ],
                    divisor: [
                        0.268_629_54_f64 as f32,
                        0.261_302_58_f64 as f32,
                        0.275_777_11_f64 as f32,
                    ],
                    channel_block: 196,
                },
            ),
            (
                "half",
                true,
                PixelNorm {
                    scale: 1.0,
                    offset: [127.5, 127.5, 127.5],
                    divisor: [127.5, 127.5, 127.5],
                    channel_block: 196,
                },
            ),
            (
                "distinct",
                true,
                PixelNorm {
                    scale: 1.0 / 255.0,
                    offset: [0.1, 0.5, 0.9],
                    divisor: [0.2, 0.4, 0.8],
                    channel_block: 196,
                },
            ),
            (
                "three_op",
                false,
                PixelNorm {
                    scale: 1.0,
                    offset: [127.9, 60.0, 20.0],
                    divisor: [109.0, 100.0, 100.0],
                    channel_block: 196,
                },
            ),
        ];

        let assert_declines_and_falls_back =
            |norm_name: &str,
             table: &[[f32; 256]; 3],
             norm: &PixelNorm,
             bf16_tables: &[[[u8; 2]; 256]; 3]| {
                assert!(
                    PatchFormula::of_table(table, norm).is_none(),
                    "{norm_name}: host without vector kernel must decline PatchFormula::of_table"
                );
                let writer = WireWriter::of_table(table, EncoderDtype::BFloat16)
                    .expect("bf16 table WireWriter must exist without SIMD");
                let mut row = [0u8; 4];
                writer.write_run(&mut row, &[0, 128], 0);
                assert_eq!(&row[..2], &bf16_tables[0][0]);
                assert_eq!(&row[2..4], &bf16_tables[0][128]);
            };

        #[cfg(not(target_arch = "x86_64"))]
        for (norm_name, _, norm) in norms {
            let table = norm.table_f32();
            let bf16_tables = table.map(|ch| ch.map(|v| f32_to_bf16_bits(v).to_le_bytes()));
            assert_declines_and_falls_back(norm_name, &table, &norm, &bf16_tables);
        }

        // `PatchFormula::of_table` exists only on `x86_64` with runtime `avx2::detected()`.
        #[cfg(target_arch = "x86_64")]
        {
            let placements = [
                ("exact_fit", (2, 2), 20, (40, 40), (0, 0)),
                ("top_bottom", (2, 2), 20, (40, 26), (0, 7)),
                ("left_right", (2, 2), 20, (26, 40), (7, 0)),
                ("one_row_band", (2, 2), 20, (40, 38), (0, 1)),
                ("one_col_band", (2, 2), 20, (38, 40), (1, 0)),
                ("centered_all_sides", (3, 2), 18, (31, 21), (11, 7)),
                ("partial_last_row", (2, 2), 19, (38, 25), (0, 6)),
                ("all_border", (2, 2), 16, (0, 0), (0, 0)),
            ];

            let scalar_placed_ref = |rgb: &[u8],
                                     (w, h): (usize, usize),
                                     (ox, oy): (usize, usize),
                                     (gw, gh): (usize, usize),
                                     patch: usize,
                                     tables: &[[[u8; 2]; 256]; 3]|
             -> Vec<u8> {
                let mut out = Vec::with_capacity(gw * gh * 3 * patch * patch * 2);
                for gy in 0..gh {
                    for gx in 0..gw {
                        for (ch, ch_table) in tables.iter().enumerate() {
                            for py in 0..patch {
                                let cy = gy * patch + py;
                                for px in 0..patch {
                                    let cx = gx * patch + px;
                                    let byte = if cx >= ox && cx < ox + w && cy >= oy && cy < oy + h
                                    {
                                        rgb[((cy - oy) * w + (cx - ox)) * 3 + ch]
                                    } else {
                                        0
                                    };
                                    out.extend_from_slice(&ch_table[usize::from(byte)]);
                                }
                            }
                        }
                    }
                }
                out
            };

            let patch_formula_detected = avx2::detected();
            for (norm_name, expect_affine, norm) in norms {
                let table = norm.table_f32();
                let bf16_tables = table.map(|ch| ch.map(|v| f32_to_bf16_bits(v).to_le_bytes()));
                #[cfg(not(target_feature = "avx2"))]
                patch_grid_probe::without_avx2(|| {
                    assert!(
                        PatchFormula::of_table(&table, &norm).is_none(),
                        "{norm_name}: hidden AVX2 must decline PatchFormula::of_table"
                    );
                });
                let formula = if patch_formula_detected {
                    PatchFormula::of_table(&table, &norm).unwrap_or_else(|| {
                        panic!("{norm_name}: detected host must build PatchFormula")
                    })
                } else {
                    assert_declines_and_falls_back(norm_name, &table, &norm, &bf16_tables);
                    continue;
                };
                assert_eq!(
                    formula.formula.uses_affine(),
                    expect_affine,
                    "{norm_name}: unexpected Affine/ThreeOp selection"
                );
                if matches!(norm_name, "distinct" | "three_op") {
                    assert_ne!(formula.pad[0], formula.pad[1], "{norm_name}: r!=g pad");
                    assert_ne!(formula.pad[1], formula.pad[2], "{norm_name}: g!=b pad");
                    assert_ne!(formula.pad[0], formula.pad[2], "{norm_name}: r!=b pad");
                }

                for (label, grid, patch, (w, h), (ox, oy)) in placements {
                    let (cw, ch) = (grid.0 * patch, grid.1 * patch);
                    let rgb = crate::test_support::gradient_rgb(w, h, w * 7 + h + 3);
                    let want = scalar_placed_ref(&rgb, (w, h), (ox, oy), grid, patch, &bf16_tables);
                    let layout = PatchGrid {
                        image: (w, h),
                        grid,
                        patch,
                    };
                    let mut got = vec![0xA5u8; want.len()];
                    formula.write_placed(&mut got, &rgb, &layout, (ox, oy));
                    crate::test_support::assert_same_bytes(
                        &got,
                        &want,
                        &format!("{norm_name}/{label} write_placed"),
                    );

                    let recip = norm.divisor.map(|d| 1.0 / d);
                    if formula.formula.uses_affine() {
                        let slope = recip.map(|r| norm.scale * r);
                        let intercept = std::array::from_fn(|c| -norm.offset[c] * recip[c]);
                        #[cfg(not(target_feature = "avx2"))]
                        {
                            let mut nofma = vec![0xA5u8; want.len()];
                            call_placed_nofma(
                                &mut nofma,
                                &rgb,
                                &layout,
                                (ox, oy),
                                formula.pad,
                                (slope, intercept),
                            );
                            crate::test_support::assert_same_bytes(
                                &nofma,
                                &want,
                                &format!("{norm_name}/{label} placed_nofma"),
                            );
                        }
                        let mut scalar = vec![0xA5u8; want.len()];
                        avx2::write_bf16_patches_affine_scalar_at::<true>(
                            &mut scalar,
                            &rgb,
                            &layout,
                            (ox, oy),
                            formula.pad,
                            (slope, intercept),
                        );
                        crate::test_support::assert_same_bytes(
                            &scalar,
                            &want,
                            &format!("{norm_name}/{label} placed_affine_scalar"),
                        );
                    } else {
                        let mut scalar = vec![0xA5u8; want.len()];
                        avx2::write_bf16_patches_scalar_at::<true>(
                            &mut scalar,
                            &rgb,
                            &layout,
                            (ox, oy),
                            formula.pad,
                            norm.scale,
                            norm.offset,
                            recip,
                        );
                        crate::test_support::assert_same_bytes(
                            &scalar,
                            &want,
                            &format!("{norm_name}/{label} placed_threeop_scalar"),
                        );
                    }

                    if (ox, oy) == (0, 0) && (w, h) == (cw, ch) {
                        let mut direct = vec![0x3Cu8; want.len()];
                        formula.write(&mut direct, &rgb, &layout);
                        crate::test_support::assert_same_bytes(
                            &direct,
                            &want,
                            &format!("{norm_name}/{label} zero_origin write"),
                        );
                    }
                }
            }
        }
    }
}
