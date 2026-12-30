//! One item per image for models that send patches with a grid. SGLang fills an item's prompt
//! positions with its hash, so a shared item changes every image's tokens when one is added.

use std::ops::Range;

use engine_zmq_client::protocol::sglang::multimodal::{
    SglangWireMmItem, SglangWireModality, SglangWireTensor,
};

use crate::sglang_v41_items::ints;

/// The keys that SGLang's own split, `get_new_expanded_mm_items`, reads and the Router sends.
const GRID_KEYS: [&str; 2] = ["image_grid_thw", "grid_thws"];

/// `None` keeps the batch whole.
pub(crate) fn grid_items(batch: &SglangWireMmItem) -> Option<Vec<SglangWireMmItem>> {
    let offsets = batch.offsets.as_deref()?;
    let images = offsets.len() as u64;
    // A prefill worker shares this hash with decode, and both must build the same item from it.
    if batch.modality != SglangWireModality::Image || images < 2 || batch.hash.is_some() {
        return None;
    }
    let tensors = &batch.model_specific_data;
    let key = GRID_KEYS
        .into_iter()
        .find(|key| tensors.contains_key(*key))?;
    if tensors[key].shape != [images, 3] {
        return None;
    }
    let mut patches = 0u64;
    let mut ranges = Vec::with_capacity(offsets.len());
    for &[frames, height, width] in ints(tensors, key).ok()?.as_chunks::<3>().0 {
        let start = patches;
        let count = frames.checked_mul(height)?.checked_mul(width)?;
        patches = start.checked_add(count)?;
        ranges.push(start as usize..patches as usize);
    }
    let feature = batch.feature.as_ref()?;
    if feature.shape.first() != Some(&patches) {
        return None;
    }
    let item = |index: usize, offset, patch_rows: Range<usize>| {
        let model_specific_data = tensors
            .iter()
            .map(|(key, tensor)| {
                let range = match *tensor.shape.first()? {
                    rows if rows == images => index..index + 1,
                    rows if rows == patches => patch_rows.clone(),
                    _ => return None,
                };
                Some((key.clone(), rows_of(tensor, range)?))
            })
            .collect::<Option<_>>()?;
        Some(SglangWireMmItem {
            modality: batch.modality,
            hash: None,
            offsets: Some(vec![offset]),
            feature: Some(rows_of(feature, patch_rows)?),
            model_specific_data,
        })
    };
    offsets
        .iter()
        .zip(ranges)
        .enumerate()
        .map(|(index, (&offset, patch_rows))| item(index, offset, patch_rows))
        .collect()
}

/// A view of the rows in `range`, which must lie inside the tensor.
fn rows_of(tensor: &SglangWireTensor, range: Range<usize>) -> Option<SglangWireTensor> {
    let (&rows, row_shape) = tensor.shape.split_first()?;
    let bytes = tensor.data.as_raw_view()?;
    let row_bytes = bytes.len().checked_div(rows as usize)?;
    let shape = std::iter::once(range.len() as u64)
        .chain(row_shape.iter().copied())
        .collect();
    let view = bytes.slice(range.start * row_bytes..range.end * row_bytes);
    SglangWireTensor::new(tensor.dtype.clone(), shape, view).ok()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use engine_zmq_client::protocol::sglang::multimodal::{
        SglangWireMmItem, SglangWireModality, SglangWireTensor,
    };

    use super::{grid_items, GRID_KEYS};

    /// Each pixel row holds four bytes of its own index.
    const GRIDS: [[i64; 3]; 3] = [[1, 2, 3], [1, 2, 2], [1, 1, 4]];

    fn tensor(dtype: &str, shape: &[u64], data: Vec<u8>) -> SglangWireTensor {
        SglangWireTensor::new(dtype, shape.to_vec(), data.into()).unwrap()
    }

    fn int64(shape: &[u64], values: &[i64]) -> SglangWireTensor {
        let data = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        tensor("int64", shape, data)
    }

    fn batch(grid_key: &str, grids: &[[i64; 3]]) -> SglangWireMmItem {
        let images = grids.len() as u64;
        let counts: Vec<i64> = grids.iter().map(|grid| grid.iter().product()).collect();
        let rows: i64 = counts.iter().sum();
        let pixels = (0..rows as u8).flat_map(|row| [row; 4]).collect();
        SglangWireMmItem {
            modality: SglangWireModality::Image,
            hash: None,
            offsets: Some((0..images).map(|i| (10 * i + 1, 10 * i + 5)).collect()),
            feature: Some(tensor("uint8", &[rows as u64, 4], pixels)),
            model_specific_data: BTreeMap::from([
                (
                    grid_key.to_string(),
                    int64(&[images, 3], grids.as_flattened()),
                ),
                ("patches_per_image".to_string(), int64(&[images], &counts)),
            ]),
        }
    }

    #[test]
    fn an_images_item_stays_the_same_when_the_conversation_gains_another() {
        for grid_key in GRID_KEYS {
            let earlier = grid_items(&batch(grid_key, &GRIDS[..2])).unwrap();
            let later = grid_items(&batch(grid_key, &GRIDS)).unwrap();
            assert_eq!(later.len(), 3);
            assert_eq!(later[..2], earlier[..]);
            let last = SglangWireMmItem {
                offsets: Some(vec![(21, 25)]),
                feature: Some(tensor(
                    "uint8",
                    &[4, 4],
                    (10..14).flat_map(|row| [row; 4]).collect(),
                )),
                ..batch(grid_key, &GRIDS[2..])
            };
            assert_eq!(later[2], last);
        }
    }

    #[test]
    fn an_items_pixels_are_viewed_not_copied() {
        let batch = batch("image_grid_thw", &GRIDS);
        let start = |item: &SglangWireMmItem| {
            let pixels = &item.feature.as_ref().unwrap().data;
            pixels.as_raw_view().unwrap().as_ptr() as usize
        };
        let items = grid_items(&batch).unwrap();
        let starts: Vec<_> = items
            .iter()
            .map(|item| start(item) - start(&batch))
            .collect();
        assert_eq!(starts, [0, 6 * 4, 10 * 4]);
    }

    #[test]
    fn a_batch_that_cannot_be_cut_safely_stays_whole() {
        let whole = |change: fn(&mut SglangWireMmItem)| {
            let mut batch = batch("image_grid_thw", &GRIDS);
            change(&mut batch);
            assert_eq!(grid_items(&batch), None);
        };
        whole(|batch| batch.hash = Some(7));
        whole(|batch| batch.modality = SglangWireModality::Video);
        whole(|batch| batch.offsets = Some(vec![(1, 5), (11, 15)]));
        whole(|batch| batch.feature = Some(tensor("uint8", &[13, 4], vec![0; 52])));
        whole(|batch| {
            let extra = int64(&[5], &[0; 5]);
            batch.model_specific_data.insert("extra".into(), extra);
        });
        whole(|batch| {
            batch.model_specific_data.remove("image_grid_thw");
        });
        assert_eq!(grid_items(&batch("image_grid_thw", &GRIDS[..1])), None);
    }
}
