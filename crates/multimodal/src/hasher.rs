use crate::{
    media::{FrameSampling, VideoFetchConfig, VideoFrameBounds},
    types::TransparencyPolicy,
};

/// Domain tag for digests that mix media bytes with request parameters or
/// with their modality.
///
/// Together with the length prefix this makes the `(bytes, params)` encoding
/// injective, so no two distinct parameter sets share a digest. It separates
/// parameterised digests from plain byte digests only because a plain digest's
/// payload is a real image or video container, which never begins with this
/// tag; the plain digests are deliberately left untagged so existing cache
/// entries stay valid.
const MEDIA_PARAM_DOMAIN: &[u8] = b"smg.media.params.v1";

/// Absorb `bytes` behind its own length.
///
/// Without the length prefix the payload and the trailing parameters are just
/// concatenated, so a clip carrying crafted trailing bytes hashes the same as a
/// different clip with different parameters — and this digest keys both the
/// gateway's pixel cache and the backend's `mm_hashes`. The prefix makes the
/// `(bytes, params)` encoding unambiguous.
fn write_len_prefixed(hasher: &mut blake3::Hasher, bytes: &[u8]) {
    hasher.update(&(bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

/// Compute a blake3 hex-digest hash for a single image's raw bytes.
pub fn hash_image(raw_bytes: &[u8]) -> String {
    blake3::hash(raw_bytes).to_hex().to_string()
}

/// Compute a blake3 hex-digest hash for an image whose decoded pixels depend on
/// a per-request resolution cap.
///
/// The hash identifies the *decoded* image, not the encoded payload: the same
/// bytes under a different `max_long_side_pixel` preprocess to different
/// pixels, and both the gateway's pixel cache and the `mm_hashes` handed to the
/// backend key off this value. Folding the cap in keeps those caches from
/// serving one resolution tier's tensors for another.
pub fn hash_image_with_resolution_cap(
    raw_bytes: &[u8],
    max_long_side_pixel: Option<u32>,
) -> String {
    let Some(cap) = max_long_side_pixel else {
        // No cap: keep the plain byte hash so existing entries stay valid.
        return hash_image(raw_bytes);
    };
    let mut hasher = blake3::Hasher::new();
    hasher.update(MEDIA_PARAM_DOMAIN);
    write_len_prefixed(&mut hasher, raw_bytes);
    hasher.update(&cap.to_le_bytes());
    hasher.finalize().to_hex().to_string()
}

/// The hash of an image whose decoded pixels depend on the resolution cap and
/// on the [`TransparencyPolicy`] the frame decodes under. `KeepAlpha` keeps
/// [`hash_image_with_resolution_cap`]'s value (the identity before policies
/// existed, so cached entries stay valid); another policy folds its name in,
/// so the gateway's pixel cache and the `mm_hashes` the backend keys its own
/// caches on never serve one policy's tensors for another's.
pub fn hash_image_with_transparency(
    raw_bytes: &[u8],
    max_long_side_pixel: Option<u32>,
    transparency: TransparencyPolicy,
) -> String {
    let base = hash_image_with_resolution_cap(raw_bytes, max_long_side_pixel);
    if transparency == TransparencyPolicy::KeepAlpha {
        return base;
    }
    let mut hasher = blake3::Hasher::new();
    hasher.update(MEDIA_PARAM_DOMAIN);
    write_len_prefixed(&mut hasher, base.as_bytes());
    hasher.update(transparency.as_str().as_bytes());
    hasher.finalize().to_hex().to_string()
}

/// TODO(yechan): Decide whether video hashes should cover the full encoded
/// payload or a normalized representation of the sampled frames.
/// Compute a blake3 hex-digest hash for a single video's raw bytes.
pub fn hash_video(raw_bytes: &[u8]) -> String {
    blake3::hash(raw_bytes).to_hex().to_string()
}

/// Compute a blake3 hex-digest hash for a video whose decoded frames depend on
/// per-request sampling parameters.
///
/// Like [`hash_image_with_resolution_cap`], this identifies the *decoded*
/// frames rather than the encoded payload: the same clip sampled at a different
/// fps, or capped to a different long side, yields different frames, and both
/// the gateway's cache and the backend's `mm_hashes` key off this value.
/// Default sampling keeps the plain byte hash so existing entries stay valid.
/// The rate is absorbed as the 8 bytes of the double the picks are computed
/// with, so two rates that pick differently never share a digest.
pub fn hash_video_with_sampling(
    raw_bytes: &[u8],
    sample_fps: f64,
    max_long_side_pixel: Option<u32>,
    sampling: FrameSampling,
) -> String {
    hash_video_with_config(
        raw_bytes,
        &VideoFetchConfig {
            sample_fps,
            max_long_side_pixel,
            sampling,
            ..VideoFetchConfig::default()
        },
    )
}

/// [`hash_video_with_sampling`] for the frames a clip decodes to under `cfg`:
/// a rate stated for the engine's loader ([`VideoFetchConfig::loader_fps`])
/// moves the picks of [`FrameSampling::UpTo`], so its 8 bytes join the digest
/// there. Frame bounds other than the connector's move the picks of the
/// rules that read them, so they join the digest too. With neither, the
/// digest is the one [`hash_video_with_sampling`] gives.
pub(crate) fn hash_video_with_config(raw_bytes: &[u8], cfg: &VideoFetchConfig) -> String {
    const DEFAULT_SAMPLE_FPS: f64 = 2.0;
    let VideoFetchConfig {
        min_frames,
        max_frames,
        sample_fps,
        max_long_side_pixel,
        sampling,
        loader_fps,
    } = *cfg;
    let bounds = VideoFrameBounds {
        min_frames,
        max_frames,
    };
    let default_bounds = bounds == VideoFrameBounds::default();
    if default_bounds
        && max_long_side_pixel.is_none()
        && sample_fps == DEFAULT_SAMPLE_FPS
        && sampling == FrameSampling::default()
    {
        return hash_video(raw_bytes);
    }
    let mut hasher = blake3::Hasher::new();
    hasher.update(MEDIA_PARAM_DOMAIN);
    write_len_prefixed(&mut hasher, raw_bytes);
    hasher.update(&sample_fps.to_le_bytes());
    // `0` marks "no cap" so it cannot alias a real cap value.
    hasher.update(&max_long_side_pixel.unwrap_or(0).to_le_bytes());
    match sampling {
        FrameSampling::Even => {
            hasher.update(&[0]);
        }
        FrameSampling::Interval => {
            hasher.update(&[1]);
        }
        FrameSampling::UpTo { max_frames } => {
            hasher.update(&[2]);
            hasher.update(&(max_frames as u64).to_le_bytes());
            // A rate stated for the loader moves this placement's picks.
            if let Some(rate) = loader_fps {
                hasher.update(&rate.to_le_bytes());
            }
        }
        FrameSampling::EvenRounded => {
            hasher.update(&[3]);
        }
        FrameSampling::TemporalGroups {
            frame_factor,
            max_frames,
        } => {
            hasher.update(&[4]);
            hasher.update(&(frame_factor as u64).to_le_bytes());
            hasher.update(&(max_frames as u64).to_le_bytes());
        }
        FrameSampling::UpToThenRate {
            max_frames,
            rate_max_frames,
        } => {
            hasher.update(&[5]);
            hasher.update(&(max_frames as u64).to_le_bytes());
            hasher.update(&(rate_max_frames as u64).to_le_bytes());
        }
        FrameSampling::RateWalk {
            max_frames,
            temporal_patch_size,
        } => {
            hasher.update(&[6]);
            hasher.update(&(max_frames as u64).to_le_bytes());
            hasher.update(&(temporal_patch_size as u64).to_le_bytes());
        }
        FrameSampling::SteppedGroups {
            temporal_patch_size,
            max_frames,
        } => {
            hasher.update(&[7]);
            hasher.update(&(temporal_patch_size as u64).to_le_bytes());
            hasher.update(&(max_frames as u64).to_le_bytes());
        }
    }
    if !default_bounds {
        hasher.update(&[8]);
        hasher.update(&(bounds.min_frames as u64).to_le_bytes());
        hasher.update(&(bounds.max_frames as u64).to_le_bytes());
    }
    hasher.finalize().to_hex().to_string()
}

/// Compute a blake3 hex-digest hash for a single audio payload's raw bytes.
///
/// The modality is folded in under `MEDIA_PARAM_DOMAIN`, so the digest is
/// never the plain one an image or a video of the same bytes takes: the
/// `mm_hashes` the backend keys its caches on hold one modality's item apart
/// from another's.
pub fn hash_audio(raw_bytes: &[u8]) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(MEDIA_PARAM_DOMAIN);
    write_len_prefixed(&mut hasher, raw_bytes);
    hasher.update(b"audio");
    hasher.finalize().to_hex().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An audio payload's digest is apart from every image and video digest
    /// of the same bytes, so no item of one modality takes another's identity.
    #[test]
    fn an_audio_digest_is_apart_from_every_image_and_video_digest_of_its_bytes() {
        let bytes = b"one-payload-read-as-two-modalities";
        let audio = hash_audio(bytes);
        let mut others = vec![hash_image(bytes), hash_video(bytes)];
        for cap in [None, Some(504)] {
            for policy in [
                TransparencyPolicy::KeepAlpha,
                TransparencyPolicy::CompositeOverWhite,
                TransparencyPolicy::DropAlpha,
            ] {
                others.push(hash_image_with_transparency(bytes, cap, policy));
            }
        }
        let shared = others.iter().filter(|other| **other == audio).count();
        assert_eq!(shared, 0, "image and video digests equal to the audio one");
        assert_eq!(audio, hash_audio(bytes));
    }

    #[test]
    fn a_transparency_policy_is_part_of_the_hash_except_keep_alpha() {
        let bytes = b"fake-encoded-image-bytes";
        let keep = hash_image_with_transparency(bytes, Some(504), TransparencyPolicy::KeepAlpha);
        assert_eq!(keep, hash_image_with_resolution_cap(bytes, Some(504)));
        assert_eq!(
            hash_image_with_transparency(bytes, None, TransparencyPolicy::KeepAlpha),
            hash_image(bytes)
        );
        let white =
            hash_image_with_transparency(bytes, Some(504), TransparencyPolicy::CompositeOverWhite);
        let drop = hash_image_with_transparency(bytes, Some(504), TransparencyPolicy::DropAlpha);
        assert_ne!(white, keep);
        assert_ne!(drop, keep);
        assert_ne!(white, drop);
        assert_eq!(
            white,
            hash_image_with_transparency(bytes, Some(504), TransparencyPolicy::CompositeOverWhite)
        );
        assert_ne!(
            white,
            hash_image_with_transparency(bytes, Some(252), TransparencyPolicy::CompositeOverWhite)
        );
    }

    #[test]
    fn test_hash_deterministic() {
        let data = b"test image bytes";
        assert_eq!(hash_image(data), hash_image(data));
    }

    #[test]
    fn test_hash_different_inputs() {
        let a = b"image A";
        let b = b"image B";
        assert_ne!(hash_image(a), hash_image(b));
    }

    #[test]
    fn test_hash_is_hex() {
        let hash = hash_image(b"test");
        assert!(hash.chars().all(|c| c.is_ascii_hexdigit()));
        assert_eq!(hash.len(), 64); // blake3 produces 256-bit = 64 hex chars
    }
}

#[cfg(test)]
mod video_sampling_hash_tests {
    use super::*;

    const CLIP: &[u8] = b"fake-encoded-video-bytes";

    #[test]
    fn default_sampling_keeps_the_plain_byte_hash() {
        assert_eq!(
            hash_video_with_sampling(CLIP, 2.0, None, FrameSampling::Even),
            hash_video(CLIP)
        );
    }

    /// A rate stated for the loader moves the picks of the budget sampler, so
    /// it has a digest of its own there, also at the rate a clip is sampled by
    /// when none is stated; no other placement reads it.
    #[test]
    fn a_loader_rate_is_part_of_the_hash_under_the_budget_sampler() {
        let under = |sampling, loader_fps| {
            hash_video_with_config(
                CLIP,
                &VideoFetchConfig {
                    sampling,
                    loader_fps,
                    ..VideoFetchConfig::default()
                },
            )
        };
        let budget = FrameSampling::UpTo { max_frames: 32 };
        assert_eq!(
            under(budget, None),
            hash_video_with_sampling(CLIP, 2.0, None, budget)
        );
        assert_ne!(under(budget, Some(2.0)), under(budget, None));
        assert_ne!(under(budget, Some(2.0)), under(budget, Some(1.0)));
        assert_eq!(
            under(FrameSampling::Interval, Some(1.0)),
            under(FrameSampling::Interval, None)
        );
    }

    /// Frame bounds other than the connector's have a digest of their own;
    /// the connector's keep the digest a clip had before bounds were a
    /// setting.
    #[test]
    fn frame_bounds_other_than_the_connectors_are_part_of_the_hash() {
        let under = |sampling, min_frames, max_frames| {
            hash_video_with_config(
                CLIP,
                &VideoFetchConfig {
                    min_frames,
                    max_frames,
                    sampling,
                    ..VideoFetchConfig::default()
                },
            )
        };
        for sampling in [FrameSampling::Even, FrameSampling::EvenRounded] {
            assert_eq!(
                under(sampling, 4, 768),
                hash_video_with_sampling(CLIP, 2.0, None, sampling)
            );
            assert_ne!(under(sampling, 4, 384), under(sampling, 4, 768));
            assert_ne!(under(sampling, 8, 768), under(sampling, 4, 768));
            assert_ne!(under(sampling, 4, 384), under(sampling, 8, 384));
        }
    }

    #[test]
    fn different_fps_hashes_differently() {
        assert_ne!(
            hash_video_with_sampling(CLIP, 1.0, None, FrameSampling::Even),
            hash_video_with_sampling(CLIP, 5.0, None, FrameSampling::Even)
        );
    }

    #[test]
    fn frame_budgets_hash_apart_from_each_other_and_from_rate_sampling() {
        let up_to = |max_frames| {
            hash_video_with_sampling(CLIP, 2.0, None, FrameSampling::UpTo { max_frames })
        };
        assert_ne!(up_to(32), up_to(16));
        assert_ne!(up_to(32), hash_video(CLIP));
        assert_ne!(
            up_to(32),
            hash_video_with_sampling(CLIP, 2.0, None, FrameSampling::Interval)
        );
        assert_eq!(up_to(32), up_to(32));
    }

    #[test]
    fn the_rate_walk_hashes_apart_from_the_loader_budget_sharing_its_count() {
        let walk = |max_frames, temporal_patch_size| {
            hash_video_with_sampling(
                CLIP,
                2.0,
                None,
                FrameSampling::RateWalk {
                    max_frames,
                    temporal_patch_size,
                },
            )
        };
        assert_ne!(
            walk(32, 2),
            hash_video_with_sampling(CLIP, 2.0, None, FrameSampling::UpTo { max_frames: 32 })
        );
        assert_ne!(walk(2048, 2), walk(16, 2));
        assert_ne!(walk(2048, 2), walk(2048, 1));
        assert_eq!(walk(2048, 2), walk(2048, 2));
    }

    #[test]
    fn different_long_side_caps_hash_differently() {
        assert_ne!(
            hash_video_with_sampling(CLIP, 2.0, Some(504), FrameSampling::Even),
            hash_video_with_sampling(CLIP, 2.0, Some(1008), FrameSampling::Even)
        );
    }

    /// Two rates binary32 cannot tell apart pick different frames, so they are
    /// different clips to the caches.
    #[test]
    fn rates_binary32_cannot_tell_apart_hash_differently() {
        assert_ne!(
            hash_video_with_sampling(CLIP, 0.3, None, FrameSampling::Even),
            hash_video_with_sampling(CLIP, 0.300_000_011_920_928_96, None, FrameSampling::Even)
        );
    }

    /// The concatenation collision the review described: a clip carrying the
    /// parameter suffix as trailing bytes must not alias a genuine
    /// (clip, params) pair.
    #[test]
    fn crafted_trailing_bytes_do_not_collide() {
        let mut forged = CLIP.to_vec();
        forged.extend_from_slice(b"sample_fps=");
        forged.extend_from_slice(&1.0f64.to_le_bytes());

        assert_ne!(
            hash_video_with_sampling(CLIP, 1.0, None, FrameSampling::Even),
            hash_video_with_sampling(&forged, 2.0, None, FrameSampling::Even)
        );
    }

    /// The image-side counterpart, using the construction from the review:
    /// `Y = X ‖ b"max_long_side_pixel=" ‖ le32(504)`. Under plain
    /// concatenation `hash(X, Some(504))` and `hash(Y, None)` are the same
    /// digest; the length prefix and domain tag separate them.
    #[test]
    fn crafted_image_trailing_bytes_do_not_collide() {
        let x = b"fake-encoded-image-bytes";
        let mut y = x.to_vec();
        y.extend_from_slice(b"max_long_side_pixel=");
        y.extend_from_slice(&504u32.to_le_bytes());

        assert_ne!(
            hash_image_with_resolution_cap(x, Some(504)),
            hash_image_with_resolution_cap(&y, None)
        );
    }

    #[test]
    fn parameterised_digest_differs_from_the_plain_digest_of_the_same_payload() {
        // Same payload both sides, so this exercises the domain tag rather
        // than two different byte strings. It checks this one instance, not a
        // universal: see the note on `MEDIA_PARAM_DOMAIN`.
        assert_ne!(
            hash_video_with_sampling(CLIP, 1.0, None, FrameSampling::Even),
            hash_video(CLIP)
        );
        assert_ne!(
            hash_image_with_resolution_cap(CLIP, Some(504)),
            hash_image(CLIP)
        );
    }

    #[test]
    fn absent_cap_is_distinct_from_any_real_cap() {
        // "no cap" is encoded as 0, which is not a legal cap value.
        assert_ne!(
            hash_video_with_sampling(CLIP, 1.0, None, FrameSampling::Even),
            hash_video_with_sampling(CLIP, 1.0, Some(504), FrameSampling::Even)
        );
    }

    /// The two modes can pick different frames from one clip, so one digest
    /// must not stand for both.
    #[test]
    fn the_two_frame_choices_hash_differently() {
        assert_ne!(
            hash_video_with_sampling(CLIP, 2.0, None, FrameSampling::Even),
            hash_video_with_sampling(CLIP, 2.0, None, FrameSampling::Interval)
        );
        assert_ne!(
            hash_video_with_sampling(CLIP, 1.0, Some(504), FrameSampling::Even),
            hash_video_with_sampling(CLIP, 1.0, Some(504), FrameSampling::Interval)
        );
    }

    #[test]
    fn same_sampling_hashes_stably() {
        assert_eq!(
            hash_video_with_sampling(CLIP, 1.0, Some(504), FrameSampling::Even),
            hash_video_with_sampling(CLIP, 1.0, Some(504), FrameSampling::Even)
        );
    }
}
