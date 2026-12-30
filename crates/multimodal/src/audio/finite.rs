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

#[cfg(target_arch = "x86_64")]
const EXP_MASK: u32 = 0x7f80_0000;
/// Bounds each lane's block sum so audio-range samples never overflow into the exact fallback.
#[cfg(target_arch = "x86_64")]
const EARLY_EXIT_BLOCK: usize = 4_096;

#[cfg(all(test, target_arch = "x86_64"))]
thread_local! {
    static AVX2_SCANNED_SAMPLES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(all(target_arch = "x86_64", any(test, target_feature = "avx2")))]
fn all_finite_f32_exact_block_compiled(block: &[f32]) -> bool {
    let mut max_exp = [0_u32; 8];
    let (vecs, rem) = block.as_chunks::<8>();
    for vec in vecs {
        let bits: [u32; 8] = bytemuck::must_cast(*vec);
        for (m, b) in max_exp.iter_mut().zip(bits) {
            *m = (*m).max(b & EXP_MASK);
        }
    }
    !max_exp.into_iter().any(|m| m == EXP_MASK) && all_finite_f32_scalar(rem)
}

#[cfg(all(target_arch = "x86_64", any(test, target_feature = "avx2")))]
fn all_finite_f32_compiled_avx2(samples: &[f32]) -> bool {
    if samples.len() < 8 {
        return all_finite_f32_scalar(samples);
    }
    #[cfg(test)]
    AVX2_SCANNED_SAMPLES.with(|count| count.set(count.get() + samples.len()));

    // Switch to exact bitwise scanning after any finite-block sum overflow so worst-case
    // near-f32::MAX inputs pay the sum pass at most once per slice.
    let mut exact_mode = false;
    for block in samples.chunks(EARLY_EXIT_BLOCK) {
        if exact_mode {
            if !all_finite_f32_exact_block_compiled(block) {
                return false;
            }
            continue;
        }
        let mut s0 = [0.0_f32; 8];
        let mut s1 = [0.0_f32; 8];
        let mut s2 = [0.0_f32; 8];
        let mut s3 = [0.0_f32; 8];
        let mut s4 = [0.0_f32; 8];
        let mut s5 = [0.0_f32; 8];
        let mut s6 = [0.0_f32; 8];
        let mut s7 = [0.0_f32; 8];
        let (octs, rest) = block.as_chunks::<64>();
        for oct in octs {
            let [v0, v1, v2, v3, v4, v5, v6, v7]: [[f32; 8]; 8] = bytemuck::must_cast(*oct);
            for i in 0..8 {
                s0[i] += v0[i];
                s1[i] += v1[i];
                s2[i] += v2[i];
                s3[i] += v3[i];
                s4[i] += v4[i];
                s5[i] += v5[i];
                s6[i] += v6[i];
                s7[i] += v7[i];
            }
        }
        let (vecs, rem) = rest.as_chunks::<8>();
        for vec in vecs {
            for i in 0..8 {
                s0[i] += vec[i];
            }
        }
        let mut sum_finite = true;
        for i in 0..8 {
            let sum = ((s0[i] + s1[i]) + (s2[i] + s3[i])) + ((s4[i] + s5[i]) + (s6[i] + s7[i]));
            sum_finite &= sum.is_finite();
        }
        if !sum_finite {
            if !all_finite_f32_exact_block_compiled(block) {
                return false;
            }
            exact_mode = true;
        } else if !all_finite_f32_scalar(rem) {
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

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
fn all_finite_f32_exact_block_avx2(block: &[f32]) -> bool {
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_cmpeq_epi32, _mm256_max_epu32, _mm256_set1_epi32,
        _mm256_setzero_si256, _mm256_testz_si256,
    };

    let exp_mask = _mm256_set1_epi32(EXP_MASK as i32);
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
    _mm256_testz_si256(eq, eq) != 0 && all_finite_f32_scalar(rem)
}

/// Scans `samples` in 4,096-sample blocks by summing 64 floats per iteration across 8 AVX2
/// accumulators; `{±inf, NaN}` absorbs IEEE-754 addition, so a finite block sum proves every
/// lane finite and a non-finite sum falls back to exact exponent-bit checking.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
fn all_finite_f32_avx2(samples: &[f32]) -> bool {
    use std::arch::x86_64::{
        __m256, _mm256_add_ps, _mm256_and_si256, _mm256_castps_si256, _mm256_cmpeq_epi32,
        _mm256_set1_epi32, _mm256_setzero_ps, _mm256_testz_si256,
    };

    if samples.len() < 8 {
        return all_finite_f32_scalar(samples);
    }
    #[cfg(test)]
    AVX2_SCANNED_SAMPLES.with(|count| count.set(count.get() + samples.len()));

    let exp_mask = _mm256_set1_epi32(EXP_MASK as i32);
    let mut exact_mode = false;
    for block in samples.chunks(EARLY_EXIT_BLOCK) {
        if exact_mode {
            if !all_finite_f32_exact_block_avx2(block) {
                return false;
            }
            continue;
        }
        let mut s0 = _mm256_setzero_ps();
        let mut s1 = _mm256_setzero_ps();
        let mut s2 = _mm256_setzero_ps();
        let mut s3 = _mm256_setzero_ps();
        let mut s4 = _mm256_setzero_ps();
        let mut s5 = _mm256_setzero_ps();
        let mut s6 = _mm256_setzero_ps();
        let mut s7 = _mm256_setzero_ps();
        let (octs, rest) = block.as_chunks::<64>();
        for oct in octs {
            let [v0, v1, v2, v3, v4, v5, v6, v7]: [__m256; 8] = bytemuck::must_cast(*oct);
            s0 = _mm256_add_ps(s0, v0);
            s1 = _mm256_add_ps(s1, v1);
            s2 = _mm256_add_ps(s2, v2);
            s3 = _mm256_add_ps(s3, v3);
            s4 = _mm256_add_ps(s4, v4);
            s5 = _mm256_add_ps(s5, v5);
            s6 = _mm256_add_ps(s6, v6);
            s7 = _mm256_add_ps(s7, v7);
        }
        let (vecs, rem) = rest.as_chunks::<8>();
        for vec in vecs {
            let v: __m256 = bytemuck::must_cast(*vec);
            s0 = _mm256_add_ps(s0, v);
        }
        let sum = _mm256_add_ps(
            _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)),
            _mm256_add_ps(_mm256_add_ps(s4, s5), _mm256_add_ps(s6, s7)),
        );
        let eq = _mm256_cmpeq_epi32(
            _mm256_and_si256(_mm256_castps_si256(sum), exp_mask),
            exp_mask,
        );
        if _mm256_testz_si256(eq, eq) == 0 {
            if !all_finite_f32_exact_block_avx2(block) {
                return false;
            }
            exact_mode = true;
        } else if !all_finite_f32_scalar(rem) {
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
                    // Finite 64-float background keeps the 8-accumulator sum path active.
                    let mut sum_buf = [0.25_f32; 64];
                    for pos in [0_usize, 7, 8, 31, 32, 56, 63] {
                        sum_buf[pos] = v;
                        assert_eq!(all_finite_f32(&sum_buf), want, "sum exp={exp} pos={pos}");
                        assert_eq!(all_finite_f32_scalar(&sum_buf), want);
                        #[cfg(target_arch = "x86_64")]
                        assert_eq!(
                            all_finite_f32_compiled_avx2(&sum_buf),
                            want,
                            "compiled sum exp={exp} pos={pos}"
                        );
                        sum_buf[pos] = 0.25;
                    }
                }
            }
        }
    }

    #[test]
    fn all_finite_f32_overflow_fallback_mixed_infinities_and_lengths_0_to_600() {
        let check_all_roads = |buf: &[f32], want: bool, tag: &str| {
            assert_eq!(all_finite_f32(buf), want, "all_finite_f32: {tag}");
            assert_eq!(all_finite_f32_scalar(buf), want, "scalar: {tag}");
            #[cfg(target_arch = "x86_64")]
            assert_eq!(
                all_finite_f32_compiled_avx2(buf),
                want,
                "compiled_avx2: {tag}"
            );
        };

        #[cfg(target_arch = "x86_64")]
        {
            for len in [7_usize, 8, 9, 63, 64, 65, 4_095, 4_096, 4_097] {
                let buf = vec![1.0_f32; len];
                let expected = if len >= 8 { len } else { 0 };
                let b1 = AVX2_SCANNED_SAMPLES.with(std::cell::Cell::get);
                assert!(all_finite_f32_compiled_avx2(&buf), "compiled len={len}");
                assert_eq!(
                    AVX2_SCANNED_SAMPLES.with(std::cell::Cell::get) - b1,
                    expected,
                    "compiled scanned count len={len}"
                );
                if std::arch::is_x86_feature_detected!("avx2") {
                    let b2 = AVX2_SCANNED_SAMPLES.with(std::cell::Cell::get);
                    assert!(all_finite_f32(&buf), "dispatch len={len}");
                    assert_eq!(
                        AVX2_SCANNED_SAMPLES.with(std::cell::Cell::get) - b2,
                        expected,
                        "dispatch scanned count len={len}"
                    );
                }
            }
        }

        // Extreme values (`f32::MAX`, `f32::MIN`, and `f32::MAX / 2.0` at len >= 64) overflow
        // the vector sum and fall back to exact true.
        for len in [16_usize, 64, 65, 4_096, 4_097, 8_192, 8_195] {
            check_all_roads(&vec![f32::MAX; len], true, &format!("max_len={len}"));
            check_all_roads(&vec![f32::MIN; len], true, &format!("min_len={len}"));
            let mut half_max = vec![f32::MAX / 2.0; len];
            check_all_roads(&half_max, true, &format!("half_max_len={len}"));
            // Non-finite in the tail (including after exact_mode flips in block 0) must still fail.
            half_max[len - 1] = f32::NAN;
            check_all_roads(&half_max, false, &format!("half_max_tail_nan={len}"));
        }

        let mut clean_then_nan = vec![0.25_f32; 4_097];
        clean_then_nan[4_096] = f32::NAN;
        check_all_roads(&clean_then_nan, false, "clean_block_then_scalar_nan");

        // A clean block 0 keeps later blocks on the sum path; late non-finite samples must fail.
        for len in [8_192_usize, 8_195] {
            let mut buf = vec![0.25_f32; len];
            check_all_roads(&buf, true, &format!("sum_path_len={len}"));
            for pos in [4_096, 4_159, 8_191, len - 1] {
                buf[pos] = f32::NAN;
                check_all_roads(&buf, false, &format!("sum_path_len={len}_pos={pos}"));
                buf[pos] = 0.25;
            }
        }
        // Overflow first reached in block 1 must exact-scan block 1, then switch to exact_mode.
        let mut late = vec![0.25_f32; 4_096];
        late.resize(8_195, f32::MAX);
        check_all_roads(&late, true, "late_overflow");
        for pos in [8_191_usize, 8_194] {
            late[pos] = f32::NAN;
            check_all_roads(&late, false, &format!("late_overflow_nan_pos={pos}"));
            late[pos] = f32::MAX;
        }

        for lane in 0..8_usize {
            let mut buf = [0.0_f32; 128];
            buf[lane] = f32::MAX;
            buf[lane + 64] = f32::MAX;
            check_all_roads(&buf, true, &format!("single_lane_overflow={lane}"));
            buf[127] = f32::INFINITY;
            check_all_roads(
                &buf,
                false,
                &format!("single_lane_overflow_plus_inf={lane}"),
            );

            // Overflow only in the final tree fold (each individual accumulator stays finite).
            let mut fold_buf = [0.0_f32; 64];
            fold_buf[lane] = f32::MAX * 0.6;
            fold_buf[56 + lane] = f32::MAX * 0.6;
            check_all_roads(&fold_buf, true, &format!("final_fold_overflow={lane}"));
            fold_buf[32 + lane] = f32::NAN;
            check_all_roads(&fold_buf, false, &format!("final_fold_overflow_nan={lane}"));

            // Stays finite on the vector-sum path while holding f32::MAX / 2.0 once.
            let mut finite_big = [0.25_f32; 64];
            finite_big[lane] = f32::MAX / 2.0;
            check_all_roads(&finite_big, true, &format!("single_half_max={lane}"));
            finite_big[63 - lane] = f32::NAN;
            check_all_roads(&finite_big, false, &format!("single_half_max_nan={lane}"));
        }

        // Opposite infinities in the same lane sum to NaN; fallback must answer false.
        for acc in 0..8_usize {
            for lane in 0..8_usize {
                let mut buf = [0.0_f32; 128];
                buf[acc * 8 + lane] = f32::INFINITY;
                buf[64 + acc * 8 + lane] = f32::NEG_INFINITY;
                check_all_roads(&buf, false, &format!("opp_inf_acc={acc}_lane={lane}"));
            }
        }

        for nan_bits in [0x7fc0_0000_u32, 0x7f80_0001, 0xff80_0001, 0xffff_ffff] {
            let mut buf = [0.0_f32; 72];
            buf[7] = f32::INFINITY;
            buf[8] = f32::from_bits(nan_bits);
            buf[9] = f32::NEG_INFINITY;
            check_all_roads(&buf, false, &format!("nan_flanked={nan_bits:#010x}"));
        }
        let subnormals: Vec<f32> = (0..135)
            .map(|i| match i % 3 {
                0 => f32::from_bits(1),
                1 => f32::from_bits(0x8000_0001),
                _ => f32::from_bits(0x007f_ffff),
            })
            .collect();
        check_all_roads(&subnormals, true, "subnormals");

        for len in 0..=600_usize {
            let mut buf = vec![0.25_f32; len];
            check_all_roads(&buf, true, &format!("len={len}_finite"));
            for pos in 0..len {
                let bad = match pos % 3 {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    _ => f32::NEG_INFINITY,
                };
                buf[pos] = bad;
                check_all_roads(&buf, false, &format!("len={len}_pos={pos}"));
                buf[pos] = 0.25;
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
