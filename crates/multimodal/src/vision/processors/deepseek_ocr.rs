//! The image processor of the `deepseek_ocr` family.
//!
//! Every image gives a global view: the image fitted into a 1024 square by
//! its aspect and centred on a mid-grey fill (PIL's `ImageOps.pad`, bicubic).
//! An image with a side past 640 also gives tiles: it is resized with PIL's
//! bicubic to the grid of 2 to 6 tiles of 640 whose aspect is closest to its
//! own ([`closest_tile_grid`]) and cut row-major. Views and tiles are scaled
//! to `[0, 1]` and normalized by a mean and std of 0.5. These sizes are the
//! serving engine's own constants, which no checkpoint config changes.
//!
//! The tensors: `pixel_values` `[images, 3, 1024, 1024]`, `images_crop`
//! `[tiles, 3, 640, 640]` over all images, `images_spatial_crop`
//! `[images, 2]` (columns and rows, 1 x 1 for an untiled image) and
//! `patches_per_image` (an image's tiles, 0 untiled), which splits
//! `images_crop` per image.

use image::{DynamicImage, GenericImageView, Rgb};
use ndarray::Array4;

use super::nemotron_omni::closest_tile_grid;
use crate::{
    encoder_inputs::{ModelSpecificValue, PreprocessedEncoderInputs},
    vision::{
        processor::VisionPreProcessor,
        transforms::{self, TransformError},
    },
};

/// The side of the global view.
const BASE_SIZE: usize = 1024;
/// The side of a tile.
const TILE_SIZE: usize = 640;
/// The fewest and the most tiles of a tiled image.
const TILES: (usize, usize) = (2, 6);
const PATCH_SIZE: usize = 16;
const DOWNSAMPLE: usize = 4;
const MEAN: [f64; 3] = [0.5; 3];
const STD: [f64; 3] = [0.5; 3];
/// The fill of the global view: the mean as a byte, truncated.
const PAD_COLOR: Rgb<u8> = Rgb([127, 127, 127]);

pub(crate) const IMAGES_CROP: &str = "images_crop";
pub(crate) const IMAGES_SPATIAL_CROP: &str = "images_spatial_crop";
pub(crate) const PATCHES_PER_IMAGE: &str = "patches_per_image";

/// The token rows of a view of `side` pixels: its patches merged by the
/// downsample.
const fn queries(side: usize) -> usize {
    (side / PATCH_SIZE).div_ceil(DOWNSAMPLE)
}

/// The `(columns, rows)` tile grid of an image with a side past the tile
/// side, `None` for an image within it.
fn tile_grid(width: u32, height: u32) -> Option<(usize, usize)> {
    let side = TILE_SIZE as u32;
    (width > side || height > side).then(|| closest_tile_grid((width, height), TILE_SIZE, TILES))
}

/// An image's tokens: the global view's rows of queries, each with one
/// newline, and one separator; for a tiled image, one row of queries across
/// its columns plus a newline for every query row of its tile rows.
fn image_tokens(grid: Option<(usize, usize)>) -> usize {
    let base = queries(BASE_SIZE);
    let global = base * (base + 1) + 1;
    grid.map_or(global, |(columns, rows)| {
        let tile = queries(TILE_SIZE);
        global + (tile * columns + 1) * tile * rows
    })
}

fn reserved(values: usize, what: &str) -> Result<Vec<f32>, TransformError> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(values).map_err(|error| {
        TransformError::ReserveRefused(format!("cannot reserve {values} {what} values: {error}"))
    })?;
    Ok(buffer)
}

/// The `deepseek_ocr` image processor (see the module docs).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct DeepseekOcrProcessor;

impl VisionPreProcessor for DeepseekOcrProcessor {
    fn default_mean(&self) -> [f64; 3] {
        MEAN
    }

    fn default_std(&self) -> [f64; 3] {
        STD
    }

    fn preprocess(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        if images.is_empty() {
            return Err(TransformError::EmptyBatch);
        }
        let grids: Vec<_> = images
            .iter()
            .map(|image| tile_grid(image.width(), image.height()))
            .collect();
        let tiles: usize = grids.iter().flatten().map(|(c, r)| c * r).sum();
        let mut views = reserved(images.len() * 3 * BASE_SIZE * BASE_SIZE, "view")?;
        let mut crops = reserved(tiles * 3 * TILE_SIZE * TILE_SIZE, "tile")?;
        let table = transforms::to_tensor_then_normalize_table(&MEAN, &STD);
        let (base, side) = (BASE_SIZE as u32, TILE_SIZE as u32);
        for (image, grid) in images.iter().zip(&grids) {
            let (width, height, rgb) = transforms::rgb_bytes(image);
            let (width, height) = (width as u32, height as u32);
            let view = transforms::pad_to_size_pil_rgb(&rgb, width, height, base, base, PAD_COLOR)?;
            transforms::extend_planes_by_table(&mut views, view.as_raw(), &table);
            if let Some((columns, rows)) = *grid {
                let (columns, rows) = (columns as u32, rows as u32);
                let grid_w = columns * side;
                let grid_h = rows * side;
                let resized =
                    transforms::resize_bicubic_pil_rgb(&rgb, width, height, grid_w, grid_h)?;
                for row in 0..rows {
                    for column in 0..columns {
                        let tile =
                            transforms::crop_rgb(&resized, column * side, row * side, side, side);
                        transforms::extend_planes_by_table(&mut crops, tile.as_raw(), &table);
                    }
                }
            }
        }
        let pixel_values = Array4::from_shape_vec((images.len(), 3, BASE_SIZE, BASE_SIZE), views)
            .map_err(|error| TransformError::ShapeError(error.to_string()))?;
        let spatial = grids
            .iter()
            .flat_map(|grid| {
                let (columns, rows) = grid.unwrap_or((1, 1));
                [columns as i64, rows as i64]
            })
            .collect();
        let counts = grids
            .iter()
            .map(|grid| grid.map_or(0, |(columns, rows)| (columns * rows) as i64))
            .collect();
        let feature_token_counts = grids.iter().map(|&grid| image_tokens(grid)).collect();
        let item_sizes = images.iter().map(|image| image.dimensions()).collect();
        Ok(
            PreprocessedEncoderInputs::new(pixel_values, feature_token_counts, item_sizes)
                .with_extra(
                    IMAGES_CROP,
                    ModelSpecificValue::Tensor {
                        data: crops,
                        shape: vec![tiles, 3, TILE_SIZE, TILE_SIZE],
                    },
                )
                .with_extra(
                    IMAGES_SPATIAL_CROP,
                    ModelSpecificValue::IntTensor {
                        data: spatial,
                        shape: vec![images.len(), 2],
                    },
                )
                .with_extra(PATCHES_PER_IMAGE, ModelSpecificValue::int_1d(counts)),
        )
    }

    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        Ok(image_tokens(tile_grid(width, height)))
    }

    fn model_name(&self) -> &'static str {
        "deepseek_ocr"
    }
}

#[cfg(test)]
mod tests {
    use image::RgbImage;

    use super::*;

    fn image(width: u32, height: u32) -> DynamicImage {
        let mut image = RgbImage::new(width, height);
        for (x, y, px) in image.enumerate_pixels_mut() {
            let noise = (x.wrapping_mul(2_654_435_761) ^ y.wrapping_mul(40_503)) >> 24;
            *px = Rgb([noise as u8, (x * 3) as u8, (y * 7) as u8]);
        }
        DynamicImage::from(image)
    }

    fn ints<'a>(out: &'a PreprocessedEncoderInputs, key: &str) -> &'a [i64] {
        match out.model_specific.get(key) {
            Some(ModelSpecificValue::IntTensor { data, .. }) => data,
            other => panic!("{key} is no int tensor: {other:?}"),
        }
    }

    /// Within 640 a side an image is its global view alone; past it, the
    /// grid of 2 to 6 tiles closest to its aspect, and an equal distance goes
    /// to the larger grid only when the image covers more than half of it.
    #[test]
    fn an_image_is_tiled_only_past_the_tile_side() {
        assert_eq!(tile_grid(640, 640), None);
        assert_eq!(tile_grid(300, 200), None);
        assert_eq!(tile_grid(641, 640), Some((2, 2)));
        assert_eq!(tile_grid(1280, 640), Some((2, 1)));
        assert_eq!(tile_grid(4000, 100), Some((6, 1)));
        assert_eq!(tile_grid(100, 4000), Some((1, 6)));
        // An aspect of 1.25 lies as close to 2 x 2 as to 3 x 2: an image of
        // 1000 x 800 covers less than half of a 3 x 2 grid, one of
        // 1500 x 1200 more.
        assert_eq!(tile_grid(1000, 800), Some((2, 2)));
        assert_eq!(tile_grid(1500, 1200), Some((3, 2)));
    }

    /// 16 x 17 + 1 tokens for the global view; a 3 x 2 grid adds 31 tokens
    /// for each of its 20 query rows.
    #[test]
    fn an_image_counts_its_view_and_its_tile_rows() {
        let processor = DeepseekOcrProcessor;
        assert_eq!(processor.calculate_num_tokens(640, 480).unwrap(), 273);
        assert_eq!(
            processor.calculate_num_tokens(1500, 1200).unwrap(),
            273 + 31 * 20
        );
        assert_eq!(
            processor.calculate_num_tokens(1280, 640).unwrap(),
            273 + 21 * 10
        );
    }

    /// The tensors of a small and a tiled image: one view each, the tiles of
    /// the second alone, and the per-image grid and tile counts.
    #[test]
    fn a_batch_carries_a_view_per_image_and_the_tiles_of_the_tiled_ones() {
        let (small, wide) = (image(300, 200), image(1280, 640));
        let out = DeepseekOcrProcessor.preprocess(&[&small, &wide]).unwrap();
        assert_eq!(out.encoder_input.shape(), &[2, 3, 1024, 1024]);
        assert_eq!(out.feature_token_counts, vec![273, 273 + 210]);
        assert_eq!(out.item_sizes, vec![(300, 200), (1280, 640)]);
        assert_eq!(ints(&out, IMAGES_SPATIAL_CROP), &[1, 1, 2, 1]);
        assert_eq!(ints(&out, PATCHES_PER_IMAGE), &[0, 2]);
        match out.model_specific.get(IMAGES_CROP) {
            Some(ModelSpecificValue::Tensor { data, shape }) => {
                assert_eq!(shape, &[2, 3, 640, 640]);
                assert_eq!(data.len(), 2 * 3 * 640 * 640);
            }
            other => panic!("images_crop is no float tensor: {other:?}"),
        }
    }

    /// The view is the image fitted into the square on the grey fill; a tile
    /// is a window of the image's bicubic resize to its grid; both read as
    /// `(byte / 255 - 0.5) / 0.5`.
    #[test]
    fn views_and_tiles_read_as_the_pad_and_the_grid_resize() {
        let wide = image(1280, 640);
        let out = DeepseekOcrProcessor.preprocess(&[&wide]).unwrap();
        let (width, height, rgb) = transforms::rgb_bytes(&wide);
        let (width, height) = (width as u32, height as u32);
        let normalized = |v: u8| ((f32::from(v) / 255.0 - 0.5) / 0.5).to_bits();
        let planes = |image: &RgbImage| {
            (0..3)
                .flat_map(|c| image.pixels().map(move |px| normalized(px[c])))
                .collect::<Vec<_>>()
        };
        let view =
            transforms::pad_to_size_pil_rgb(&rgb, width, height, 1024, 1024, PAD_COLOR).unwrap();
        // The 2:1 image fills the width and is centred on 256 grey rows
        // above and below.
        assert_eq!(view.get_pixel(0, 0), &PAD_COLOR);
        assert_eq!(view.get_pixel(1023, 1023), &PAD_COLOR);
        let values = out.encoder_input.as_f32();
        let bits: Vec<u32> = values.iter().map(|v| v.to_bits()).collect();
        assert_eq!(bits, planes(&view));
        let grid = transforms::resize_bicubic_pil_rgb(&rgb, width, height, 1280, 640).unwrap();
        let mut expected = planes(&transforms::crop_rgb(&grid, 0, 0, 640, 640));
        expected.extend(planes(&transforms::crop_rgb(&grid, 640, 0, 640, 640)));
        match out.model_specific.get(IMAGES_CROP) {
            Some(ModelSpecificValue::Tensor { data, .. }) => {
                let bits: Vec<u32> = data.iter().map(|v| v.to_bits()).collect();
                assert_eq!(bits, expected);
            }
            other => panic!("images_crop is no float tensor: {other:?}"),
        }
    }
}
