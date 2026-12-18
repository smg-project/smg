//! Vectorized finiteness check for decoded `f32` audio samples.

/// Returns `true` when every sample in `samples` is finite (`!NaN` and not `±inf`).
pub(super) fn all_finite_f32(samples: &[f32]) -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        all_finite_f32_compiled_avx2(samples)
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        all_finite_f32_dispatch(samples)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        all_finite_f32_scalar(samples)
    }
}

#[inline]
fn all_finite_f32_scalar(samples: &[f32]) -> bool {
    samples.iter().all(|sample| sample.is_finite())
}

#[cfg(all(test, target_arch = "x86_64"))]
thread_local! {
    static AVX2_SCANNED_SAMPLES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(all(target_arch = "x86_64", any(test, target_feature = "avx2")))]
fn all_finite_f32_compiled_avx2(samples: &[f32]) -> bool {
    #[cfg(test)]
    if samples.len() >= 8 {
        AVX2_SCANNED_SAMPLES.with(|count| count.set(count.get() + samples.len()));
    }
    const EXP_MASK: u32 = 0x7f80_0000;
    const EARLY_EXIT_BLOCK: usize = 4_096;

    for block in samples.chunks(EARLY_EXIT_BLOCK) {
        let mut max_exp = [0_u32; 8];
        let (vecs, rem) = block.as_chunks::<8>();
        for vec in vecs {
            let bits: [u32; 8] = bytemuck::must_cast(*vec);
            for (m, b) in max_exp.iter_mut().zip(bits) {
                *m = (*m).max(b & EXP_MASK);
            }
        }
        if max_exp.into_iter().any(|m| m == EXP_MASK) || !all_finite_f32_scalar(rem) {
            return false;
        }
    }
    true
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[multiversion::multiversion(targets("x86_64+avx2"))]
fn all_finite_f32_dispatch(samples: &[f32]) -> bool {
    multiversion::target::match_target! {
        "x86_64+avx2" => all_finite_f32_avx2(samples),
        _ => all_finite_f32_scalar(samples),
    }
}

/// Scans `samples` 32 floats per iteration by masking exponent bits (`0x7f80_0000`) and
/// taking the unsigned lane maximum; the max reaches `0x7f80_0000` iff a lane is non-finite.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
fn all_finite_f32_avx2(samples: &[f32]) -> bool {
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_cmpeq_epi32, _mm256_max_epu32, _mm256_set1_epi32,
        _mm256_setzero_si256, _mm256_testz_si256,
    };

    if samples.len() < 8 {
        return all_finite_f32_scalar(samples);
    }
    #[cfg(test)]
    AVX2_SCANNED_SAMPLES.with(|count| count.set(count.get() + samples.len()));

    const EXP_MASK_BITS: i32 = 0x7f80_0000_u32 as i32;
    const EARLY_EXIT_BLOCK: usize = 4_096;

    let exp_mask = _mm256_set1_epi32(EXP_MASK_BITS);
    for block in samples.chunks(EARLY_EXIT_BLOCK) {
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut acc2 = _mm256_setzero_si256();
        let mut acc3 = _mm256_setzero_si256();
        let (quads, rest) = block.as_chunks::<32>();
        for quad in quads {
            let [v0, v1, v2, v3]: [__m256i; 4] = bytemuck::must_cast(*quad);
            acc0 = _mm256_max_epu32(acc0, _mm256_and_si256(v0, exp_mask));
            acc1 = _mm256_max_epu32(acc1, _mm256_and_si256(v1, exp_mask));
            acc2 = _mm256_max_epu32(acc2, _mm256_and_si256(v2, exp_mask));
            acc3 = _mm256_max_epu32(acc3, _mm256_and_si256(v3, exp_mask));
        }
        let (vecs, rem) = rest.as_chunks::<8>();
        for vec in vecs {
            let v: __m256i = bytemuck::must_cast(*vec);
            acc0 = _mm256_max_epu32(acc0, _mm256_and_si256(v, exp_mask));
        }
        let max01 = _mm256_max_epu32(acc0, acc1);
        let max23 = _mm256_max_epu32(acc2, acc3);
        let eq = _mm256_cmpeq_epi32(_mm256_max_epu32(max01, max23), exp_mask);
        if _mm256_testz_si256(eq, eq) == 0 || !all_finite_f32_scalar(rem) {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    fn assert_avx2_kernel_tracks_cpu_support() {
        let samples = [
            0.0_f32,
            -0.0,
            1.0,
            -1.0,
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::MIN,
            0.5,
        ]
        .repeat(4);
        assert_eq!(samples.len(), 32);
        let before = AVX2_SCANNED_SAMPLES.with(std::cell::Cell::get);
        assert!(all_finite_f32(&samples));
        let delta = AVX2_SCANNED_SAMPLES.with(std::cell::Cell::get) - before;
        let want = if std::arch::is_x86_feature_detected!("avx2") {
            samples.len()
        } else {
            0
        };
        assert_eq!(
            delta, want,
            "production all_finite_f32 must run the AVX2 kernel iff AVX2 is supported"
        );
    }

    /// Confirms production `all_finite_f32` enters the AVX2 kernel on AVX2 hosts.
    #[test]
    fn all_finite_f32_selects_avx2_when_supported() {
        #[cfg(target_arch = "x86_64")]
        assert_avx2_kernel_tracks_cpu_support();
        assert!(all_finite_f32(&[
            0.0,
            -0.0,
            1.0,
            -1.0,
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::MIN,
            0.5
        ]));
    }

    /// Runs the static-AVX2 kernel in every x86-64 test build, not only `+avx2` ones.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn compiled_avx2_kernel_matches_is_finite() {
        let bad_values = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0xff80_0001),
        ];
        for len in 0..=70_usize {
            let mut buf = vec![1.0_f32; len];
            assert!(all_finite_f32_compiled_avx2(&buf), "len={len}");
            for idx in 0..len {
                for bad in bad_values {
                    buf[idx] = bad;
                    assert!(!all_finite_f32_compiled_avx2(&buf), "len={len} idx={idx}");
                }
                buf[idx] = 1.0;
            }
        }
        for len in [4_095_usize, 4_096, 4_097] {
            let mut buf = vec![f32::MAX; len];
            assert!(all_finite_f32_compiled_avx2(&buf), "block len={len}");
            buf[len - 1] = f32::from_bits(0x7f80_0001);
            assert!(!all_finite_f32_compiled_avx2(&buf), "block tail len={len}");
        }
    }

    /// Pins agreement with `f32::is_finite` across lengths 0..=70 and block edges,
    /// placing every non-finite kind at every lane and tail position.
    #[test]
    fn all_finite_f32_matches_is_finite_across_positions_and_tails() {
        #[cfg(target_arch = "x86_64")]
        assert_avx2_kernel_tracks_cpu_support();

        // Finite values exercising subnormals, negative zero, extremes, and every
        // single exponent bit cleared from 0x7f80_0000 (killing 7-bit mask mutants).
        let mut finite_edges = vec![
            0.0_f32,
            -0.0,
            f32::from_bits(1),
            f32::from_bits(0x8000_0001),
            f32::from_bits(0x007f_ffff),
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::MAX,
            f32::MIN,
        ];
        for bit in 0..8_u32 {
            let exp = 0x7f80_0000_u32 ^ (1_u32 << (23 + bit));
            for sign in [0_u32, 0x8000_0000] {
                for mant in [0_u32, 0x007f_ffff] {
                    let v = f32::from_bits(sign | exp | mant);
                    assert!(v.is_finite());
                    finite_edges.push(v);
                }
            }
        }
        assert!(all_finite_f32(&finite_edges));
        assert!(all_finite_f32_scalar(&finite_edges));

        let non_finites = [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0x7f80_0001), // positive signaling NaN
            f32::from_bits(0xff80_0001), // negative signaling NaN
            f32::from_bits(0x7fff_ffff), // max payload quiet NaN
            f32::from_bits(0xffff_ffff), // negative max payload quiet NaN
        ];

        for len in 0..=70_usize {
            let mut buf: Vec<f32> = (0..len)
                .map(|i| finite_edges[i % finite_edges.len()])
                .collect();
            assert!(all_finite_f32(&buf), "all-finite len={len}");
            assert!(all_finite_f32_scalar(&buf), "scalar all-finite len={len}");
            for idx in 0..len {
                let saved = buf[idx];
                for &bad in &non_finites {
                    buf[idx] = bad;
                    assert!(
                        !all_finite_f32(&buf),
                        "len={len} idx={idx} bits={:#010x}",
                        bad.to_bits()
                    );
                    assert!(!all_finite_f32_scalar(&buf));
                }
                buf[idx] = saved;
            }
        }

        // Cross the 4,096-sample early-exit block boundary (before, at, and after).
        for len in [4_095_usize, 4_096, 4_097, 4_128, 8_192, 8_193] {
            let mut buf: Vec<f32> = (0..len)
                .map(|i| finite_edges[i % finite_edges.len()])
                .collect();
            assert!(all_finite_f32(&buf), "block len={len}");
            for idx in [0, 1, 7, 8, 31, 32, 4_094, 4_095, len - 1] {
                if idx < len {
                    let saved = buf[idx];
                    buf[idx] = f32::from_bits(0x7f80_0001);
                    assert!(!all_finite_f32(&buf), "block len={len} idx={idx}");
                    buf[idx] = saved;
                }
            }
        }
    }

    /// Sweeps all 256 exponents, both signs, and boundary mantissas across every lane slot.
    #[test]
    fn all_finite_f32_agrees_with_is_finite_across_all_exponents() {
        for exp in 0..=255_u32 {
            for sign in [0_u32, 0x8000_0000] {
                for mant in [0_u32, 1, 0x003f_ffff, 0x0040_0000, 0x007f_ffff] {
                    let v = f32::from_bits(sign | (exp << 23) | mant);
                    let want = v.is_finite();
                    assert_eq!(all_finite_f32(&[v]), want);
                    for lane in 0..32_usize {
                        let mut buf = [f32::MAX; 32];
                        buf[lane] = v;
                        assert_eq!(all_finite_f32(&buf), want, "exp={exp} lane={lane}");
                        assert_eq!(all_finite_f32_scalar(&buf), want);
                        #[cfg(target_arch = "x86_64")]
                        assert_eq!(
                            all_finite_f32_compiled_avx2(&buf),
                            want,
                            "compiled exp={exp} lane={lane}"
                        );
                    }
                }
            }
        }
    }

    /// Exhaustively checks all 2^32 `f32` bit patterns against `f32::is_finite` (run in release).
    #[test]
    #[ignore = "exhaustive 2^32 sweep (~1s in --release)"]
    fn all_finite_f32_matches_is_finite_for_all_2_to_32_patterns() {
        #[cfg(target_arch = "x86_64")]
        assert_avx2_kernel_tracks_cpu_support();

        const CHUNK: usize = 4_096;
        let mut buf = [0.0_f32; CHUNK];
        // All 4,278,190,080 finite patterns (both signs, exponents 0..=254) in 4,096-float chunks.
        for base in [0x0000_0000_u32, 0x8000_0000_u32] {
            let end = base + 0x7f80_0000_u32;
            let mut bits = base;
            while bits < end {
                for slot in &mut buf {
                    let v = f32::from_bits(bits);
                    debug_assert!(v.is_finite());
                    *slot = v;
                    bits += 1;
                }
                assert!(all_finite_f32(&buf), "finite chunk ending at {bits:#010x}");
            }
        }
        // All 16,777,216 non-finite patterns (both signs, exponent 255) checked individually.
        let mut lane_buf = [f32::MAX; 8];
        for base in [0x7f80_0000_u32, 0xff80_0000_u32] {
            for offset in 0..0x0080_0000_u32 {
                let bits = base + offset;
                let v = f32::from_bits(bits);
                debug_assert!(!v.is_finite());
                let lane = (offset & 7) as usize;
                lane_buf[lane] = v;
                assert!(!all_finite_f32(&lane_buf), "non-finite {bits:#010x}");
                lane_buf[lane] = f32::MAX;
            }
        }
    }
}
