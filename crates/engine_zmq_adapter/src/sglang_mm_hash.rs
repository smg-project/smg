use std::{num::NonZeroUsize, sync::Arc, time::Instant};

use engine_zmq_client::protocol::sglang::multimodal::SglangWireMmInputs;
use sha2::{Digest, Sha256};
use tokio::sync::Semaphore;
use tonic::Status;

/// SGLang's CPU tensor identity: SHA256 of raw feature bytes, first eight bytes big-endian; the
/// caller must keep scheduler hashing for GPU hash buffers and skip-hash mode.
pub struct SglangCpuMmHasher {
    slots: Arc<Semaphore>,
}

impl SglangCpuMmHasher {
    /// A hasher that runs at most `concurrency` CPU hashes at once, off the asynchronous runtime.
    pub fn new(concurrency: NonZeroUsize) -> Self {
        Self {
            slots: Arc::new(Semaphore::new(concurrency.get())),
        }
    }

    /// Hash `mm`'s pixel values on the bounded blocking pool into `mm.feature_hash`, unless it is
    /// already set or there are no pixel values.
    pub async fn precompute_proto(
        &self,
        mm: &mut smg_grpc_client::sglang_proto::MultimodalInputs,
        request_id: &str,
    ) -> Result<(), Status> {
        if mm.feature_hash.is_some() {
            return Ok(());
        }
        let Some(feature) = &mm.pixel_values else {
            return Ok(());
        };
        let bytes = feature.data.clone();
        let permit = Arc::clone(&self.slots)
            .acquire_owned()
            .await
            .map_err(|_| Status::internal("multimodal hash pool closed"))?;
        let request_id = request_id.to_owned();
        let hash = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let started = Instant::now();
            let hash = cpu_feature_hash(&bytes);
            tracing::debug!(target: "smg_request_timing", request_id, hash_ms = started.elapsed().as_secs_f64()*1000.0,
                "sglang_identity_hash_timing");
            hash
        }).await.map_err(|e| Status::internal(format!("media identity hash: {e}")))?;
        mm.feature_hash = Some(hash);
        Ok(())
    }

    /// The caller must keep `shared_hashes` local to one request and preserve item order.
    pub(crate) async fn precompute_shared(
        &self,
        mm: &mut SglangWireMmInputs,
        request_id: &str,
        shared_hashes: &mut Option<Vec<Option<u64>>>,
    ) -> Result<(), Status> {
        if let Some(hashes) = shared_hashes {
            for (item, hash) in mm.mm_items.iter_mut().zip(hashes) {
                item.hash = item.hash.or(*hash);
            }
        } else {
            self.precompute(mm, request_id).await?;
            *shared_hashes = Some(mm.mm_items.iter().map(|item| item.hash).collect());
        }
        Ok(())
    }

    pub(crate) async fn precompute(
        &self,
        mm: &mut SglangWireMmInputs,
        request_id: &str,
    ) -> Result<(), Status> {
        let features: Vec<_> = mm
            .mm_items
            .iter()
            .enumerate()
            .filter_map(|(index, item)| {
                if item.hash.is_some() {
                    return None;
                }
                let bytes = item.feature.as_ref()?.data.as_raw_view()?;
                (bytes.len() >= 32 * 1024).then(|| (index, bytes.clone()))
            })
            .collect();
        if features.is_empty() {
            return Ok(());
        }
        let queued = Instant::now();
        let permit = Arc::clone(&self.slots)
            .acquire_owned()
            .await
            .map_err(|_| Status::internal("multimodal hash pool closed"))?;
        let span = tracing::Span::current();
        let request_id = request_id.to_owned();
        let hashes = tokio::task::spawn_blocking(move || {
            // The task owns the permit even if its awaiting RPC is cancelled.
            let _permit = permit;
            let _entered = span.enter();
            let queue_ms = queued.elapsed().as_secs_f64() * 1000.0;
            let started = Instant::now();
            let hashes: Vec<_> = features
                .iter()
                .map(|(index, bytes)| (*index, cpu_feature_hash(bytes)))
                .collect();
            tracing::debug!(target: "smg_request_timing", request_id = %request_id, hash_queue_ms = queue_ms,
                hash_ms = started.elapsed().as_secs_f64() * 1000.0,
                items = hashes.len(), "sglang_mm_hash_timing");
            hashes
        })
        .await
        .map_err(|error| Status::internal(format!("multimodal hash task: {error}")))?;
        for (index, hash) in hashes {
            mm.mm_items[index].hash = Some(hash);
        }
        Ok(())
    }
}

fn cpu_feature_hash(bytes: &[u8]) -> u64 {
    let digest = Sha256::digest(bytes);
    u64::from_be_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn proto_hash_preserves_pixels_and_metadata() {
        use smg_grpc_client::sglang_proto::{MultimodalInputs, TensorData};
        let mut mm = MultimodalInputs {
            pixel_values: Some(TensorData {
                dtype: "uint8".into(),
                shape: vec![3],
                data: b"abc".to_vec().into(),
            }),
            ..Default::default()
        };
        let original = mm.clone();
        let hasher = SglangCpuMmHasher::new(NonZeroUsize::new(1).unwrap());
        hasher.precompute_proto(&mut mm, "small").await.unwrap();
        assert_eq!(mm.feature_hash, Some(0xba78_16bf_8f01_cfea));
        assert_eq!(mm.pixel_values, original.pixel_values);
        assert_eq!(mm.model_specific_tensors, original.model_specific_tensors);
        mm.feature_hash = Some(7);
        hasher.precompute_proto(&mut mm, "existing").await.unwrap();
        assert_eq!(mm.feature_hash, Some(7));
        let mut empty = MultimodalInputs::default();
        hasher.precompute_proto(&mut empty, "empty").await.unwrap();
        assert!(empty.feature_hash.is_none());
    }

    #[test]
    fn sha256_cpu_identity_uses_big_endian_prefix() {
        // Python: int.from_bytes(hashlib.sha256(b"abc").digest()[:8], "big")
        assert_eq!(cpu_feature_hash(b"abc"), 0xba78_16bf_8f01_cfea);
        assert_eq!(cpu_feature_hash(b""), 0xe3b0_c442_98fc_1c14);
    }
}

#[cfg(test)]
mod transport_tests {
    use std::{collections::BTreeMap, num::NonZeroUsize};

    use bytes::Bytes;
    use engine_zmq_client::protocol::sglang::multimodal::{
        SglangWireMmInputs, SglangWireMmItem, SglangWireModality, SglangWireTensor,
    };

    use super::SglangCpuMmHasher;

    #[tokio::test]
    async fn bounded_prehash_preserves_feature_storage_and_existing_identity() {
        let bytes = Bytes::from(vec![0_u8; 65536]);
        let tensor = SglangWireTensor::new("bfloat16", vec![32768], bytes.clone()).unwrap();
        let item = SglangWireMmItem {
            modality: SglangWireModality::Image,
            hash: None,
            offsets: None,
            feature: Some(tensor),
            model_specific_data: BTreeMap::new(),
        };
        let mut existing = item.clone();
        existing.hash = Some(u64::MAX);
        let mut mm = SglangWireMmInputs {
            mm_items: vec![item, existing],
            im_token_id: Some(1),
            video_token_id: None,
        };
        let hasher = SglangCpuMmHasher::new(NonZeroUsize::new(1).unwrap());
        let occupied = hasher.slots.acquire().await.unwrap();
        assert!(tokio::time::timeout(
            std::time::Duration::from_millis(10),
            hasher.precompute(&mut mm, "hash-test")
        )
        .await
        .is_err());
        assert!(mm.mm_items[0].hash.is_none());
        drop(occupied);
        hasher.precompute(&mut mm, "hash-test").await.unwrap();
        // Python hashlib.sha256(bytes(65536)), first eight bytes, big-endian.
        assert_eq!(mm.mm_items[0].hash, Some(0xde2f_2560_64a0_af79));
        assert_eq!(mm.mm_items[1].hash, Some(u64::MAX));
        let actual = mm.mm_items[0].feature.as_ref().unwrap();
        assert_eq!(actual.dtype, "bfloat16");
        assert_eq!(actual.data.as_raw_view().unwrap().as_ptr(), bytes.as_ptr());
        assert_eq!(actual.data.as_raw_view().unwrap(), &bytes);

        let mut shared_hashes = None;
        hasher
            .precompute_shared(&mut mm, "first-choice", &mut shared_hashes)
            .await
            .unwrap();
        let mut choice = mm.clone();
        choice.mm_items[0].hash = None;
        choice.mm_items[1].hash = Some(42);
        let _occupied = hasher.slots.acquire().await.unwrap();
        tokio::time::timeout(
            std::time::Duration::from_secs(1),
            hasher.precompute_shared(&mut choice, "next-choice", &mut shared_hashes),
        )
        .await
        .expect("cached choices must bypass the hash pool")
        .unwrap();
        assert_eq!(choice.mm_items[0].hash, mm.mm_items[0].hash);
        assert_eq!(choice.mm_items[1].hash, Some(42));
        assert_eq!(
            choice.mm_items[0]
                .feature
                .as_ref()
                .unwrap()
                .data
                .as_raw_view()
                .unwrap()
                .as_ptr(),
            bytes.as_ptr()
        );
    }
}
