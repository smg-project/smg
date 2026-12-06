//! The image processor of the `lfm2_vl` family.
//!
//! An image whose size, rounded to the patch grid, holds more pixels than its
//! token bound times the config's tolerance is split into square tiles on the
//! grid of the closest aspect ratio, and a thumbnail of the whole image follows
//! its tiles; any other image is one tile of its own. The thumbnail and an
//! unsplit image take a smart resize to multiples of the patch times the
//! downsample factor within the config's token bounds. Every tile is resized
//! bilinear with antialias on its bytes, normalized, cut into patches laid
//! channel-last, and padded with zeros to one patch count; `spatial_shapes`
//! holds each tile's patch grid and `num_patches` each image's tile count.

use image::{DynamicImage, GenericImageView};
use ndarray::Array3;

use crate::{
    buffer_pool,
    encoder_inputs::{ModelSpecificValue, PreprocessedEncoderInputs},
    vision::{
        preprocessor_config::PreProcessorConfig,
        processor::VisionPreProcessor,
        scratch,
        transforms::{self, TransformError},
    },
};

/// The model-specific key of each tile's patch grid, rows then columns.
pub(crate) const SPATIAL_SHAPES: &str = "spatial_shapes";
/// The model-specific key of each image's tile count, its thumbnail included.
pub(crate) const NUM_PATCHES: &str = "num_patches";

const DEFAULT_MEAN: [f64; 3] = [0.5; 3];
const DEFAULT_STD: [f64; 3] = [0.5; 3];

/// How one image is laid out: the tile grid of a split image and the size the
/// smart resize gives its thumbnail, or the whole image's size when unsplit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ImageLayout {
    /// Tile columns and rows of a split image; `None` for an unsplit image.
    pub(crate) grid: Option<(usize, usize)>,
    /// Height and width of the thumbnail, or of the unsplit image.
    pub(crate) resized: (usize, usize),
    /// Whether a thumbnail follows the tiles.
    pub(crate) thumbnail: bool,
}

pub(crate) struct Lfm2VlProcessor {
    patch: usize,
    downsample: usize,
    min_image_tokens: usize,
    max_image_tokens: usize,
    tile_size: usize,
    min_tiles: usize,
    max_tiles: usize,
    splitting: bool,
    use_thumbnail: bool,
    tolerance: f64,
    mean: [f64; 3],
    std: [f64; 3],
}

fn three(values: Option<&[f64]>, default: [f64; 3]) -> [f64; 3] {
    match values {
        Some(&[a, b, c]) => [a, b, c],
        _ => default,
    }
}

/// `number / factor` rounded half to even, as Python's `round`, times `factor`.
fn round_by_factor(number: usize, factor: usize) -> usize {
    transforms::round_half_to_even(number as f64 / factor as f64) as usize * factor
}

impl Lfm2VlProcessor {
    /// The sizes of `config`, each at the family's default where the config
    /// leaves it out; a size the processor cannot serve is the error.
    pub(crate) fn from_config(config: &PreProcessorConfig) -> Result<Self, String> {
        // A size that is no whole number is refused, not read as the default:
        // a silent default would change the token geometry with no trace.
        let size = |key: &str, default: usize| {
            config
                .extra_usize(key)
                .map(|value| value.unwrap_or(default))
                .map_err(|value| format!("{key} must be a non-negative integer, got {value}"))
        };
        let splitting = config
            .get_extra::<bool>("do_image_splitting")
            .unwrap_or(true);
        let (min_tiles, max_tiles) = if splitting {
            (size("min_tiles", 2)?, size("max_tiles", 10)?)
        } else {
            (1, 1)
        };
        let processor = Self {
            patch: size("encoder_patch_size", 16)?,
            downsample: size("downsample_factor", 2)?,
            min_image_tokens: size("min_image_tokens", 64)?,
            max_image_tokens: size("max_image_tokens", 256)?,
            tile_size: size("tile_size", 512)?,
            min_tiles,
            max_tiles,
            splitting,
            use_thumbnail: config.get_extra::<bool>("use_thumbnail").unwrap_or(true),
            tolerance: config
                .get_extra::<f64>("max_pixels_tolerance")
                .unwrap_or(2.0),
            mean: three(config.image_mean.as_deref(), DEFAULT_MEAN),
            std: three(config.image_std.as_deref(), DEFAULT_STD),
        };
        if processor.patch == 0
            || processor.downsample == 0
            || processor.max_image_tokens == 0
            || processor.tile_size == 0
        {
            return Err(
                "the patch, downsample factor, tile size and token bound must be positive".into(),
            );
        }
        if !processor.tile_size.is_multiple_of(processor.patch) {
            return Err(format!(
                "tile_size {} is not a multiple of encoder_patch_size {}",
                processor.tile_size, processor.patch
            ));
        }
        if processor.min_tiles == 0 || processor.min_tiles > processor.max_tiles {
            return Err(format!(
                "min_tiles {} must be at least 1 and at most max_tiles {}",
                processor.min_tiles, processor.max_tiles
            ));
        }
        Ok(processor)
    }

    fn factor(&self) -> usize {
        self.patch * self.downsample
    }

    /// Pixels of one token: a patch squared, times the downsample squared.
    fn token_pixels(&self) -> usize {
        self.factor() * self.factor()
    }

    /// Height and width within the token bounds, multiples of the factor.
    fn smart_resize(&self, height: usize, width: usize) -> (usize, usize) {
        let factor = self.factor();
        let min_pixels = self.min_image_tokens * self.token_pixels();
        let max_pixels = self.max_image_tokens * self.token_pixels();
        let h_bar = factor.max(round_by_factor(height, factor));
        let w_bar = factor.max(round_by_factor(width, factor));
        let (h, w, f) = (height as f64, width as f64, factor as f64);
        if h_bar * w_bar > max_pixels {
            let beta = (h * w / max_pixels as f64).sqrt();
            let floor = |side: f64| factor.max((side / beta / f).floor() as usize * factor);
            (floor(h), floor(w))
        } else if h_bar * w_bar < min_pixels {
            let beta = (min_pixels as f64 / (h * w)).sqrt();
            let ceil = |side: f64| (side * beta / f).ceil() as usize * factor;
            (ceil(h), ceil(w))
        } else {
            (h_bar, w_bar)
        }
    }

    fn too_large(&self, height: usize, width: usize) -> bool {
        let h_bar = self.patch.max(round_by_factor(height, self.factor()));
        let w_bar = self.patch.max(round_by_factor(width, self.factor()));
        (h_bar * w_bar) as f64
            > (self.max_image_tokens * self.token_pixels()) as f64 * self.tolerance
    }

    /// The tile grids `(columns, rows)` the config allows, fewest tiles
    /// first; grids of one tile count keep the order they are met in.
    fn grids(&self) -> Vec<(usize, usize)> {
        let mut grids = Vec::new();
        for n in self.min_tiles..=self.max_tiles {
            for columns in 1..=n {
                for rows in 1..=n {
                    let tiles = columns * rows;
                    if (self.min_tiles..=self.max_tiles).contains(&tiles)
                        && !grids.contains(&(columns, rows))
                    {
                        grids.push((columns, rows));
                    }
                }
            }
        }
        grids.sort_by_key(|&(columns, rows)| columns * rows);
        grids
    }

    /// The grid whose aspect ratio is closest to the image's; between two as
    /// close, the later where the image covers more than half its area.
    fn closest_grid(&self, height: usize, width: usize) -> (usize, usize) {
        let aspect = width as f64 / height as f64;
        let area = (width * height) as f64;
        let mut best = (1, 1);
        let mut best_diff = f64::INFINITY;
        for (columns, rows) in self.grids() {
            let diff = (aspect - columns as f64 / rows as f64).abs();
            if diff < best_diff {
                best_diff = diff;
                best = (columns, rows);
            } else if diff.total_cmp(&best_diff).is_eq()
                && area > 0.5 * (self.tile_size * self.tile_size * columns * rows) as f64
            {
                best = (columns, rows);
            }
        }
        best
    }

    /// The layout of a `width` x `height` image; a zero side has no pixels to
    /// resize and is refused ahead of the arithmetic, as the sibling
    /// processors refuse it (the gateway asks the count of a header's size).
    fn checked_layout(&self, width: u32, height: u32) -> Result<ImageLayout, TransformError> {
        if width == 0 || height == 0 {
            return Err(TransformError::ShapeError(format!(
                "a {width}x{height} image has no pixels to resize"
            )));
        }
        Ok(self.layout(height as usize, width as usize))
    }

    pub(crate) fn layout(&self, height: usize, width: usize) -> ImageLayout {
        let resized = self.smart_resize(height, width);
        let splits = !(self.min_tiles == 1 && self.max_tiles == 1);
        if splits && self.too_large(height, width) {
            let (columns, rows) = self.closest_grid(height, width);
            ImageLayout {
                grid: Some((columns, rows)),
                resized,
                thumbnail: self.use_thumbnail && columns * rows != 1,
            }
        } else {
            ImageLayout {
                grid: None,
                resized,
                thumbnail: false,
            }
        }
    }

    /// Tokens of one tile of the grid.
    pub(crate) fn tile_tokens(&self) -> usize {
        (self.tile_size / self.patch)
            .div_ceil(self.downsample)
            .pow(2)
    }

    /// Tokens of a tile of `height` by `width` pixels.
    pub(crate) fn tokens_of(&self, height: usize, width: usize) -> usize {
        (height / self.patch).div_ceil(self.downsample)
            * (width / self.patch).div_ceil(self.downsample)
    }

    /// Tokens of the thumbnail, or of the image itself when it is one tile.
    pub(crate) fn last_tile_tokens(&self, layout: &ImageLayout) -> usize {
        match layout.grid {
            Some(_) if !layout.thumbnail => self.tile_tokens(),
            _ => self.tokens_of(layout.resized.0, layout.resized.1),
        }
    }

    fn image_tokens(&self, layout: &ImageLayout) -> usize {
        match layout.grid {
            Some((columns, rows)) if columns * rows > 1 => {
                columns * rows * self.tile_tokens()
                    + if layout.thumbnail {
                        self.last_tile_tokens(layout)
                    } else {
                        0
                    }
            }
            _ => self.last_tile_tokens(layout),
        }
    }

    fn tile_count(layout: &ImageLayout) -> usize {
        match layout.grid {
            Some((columns, rows)) => columns * rows + usize::from(layout.thumbnail),
            None => 1,
        }
    }

    /// The padded patch count of every tile.
    fn max_patches(&self) -> usize {
        let thumbnail = self.max_image_tokens * self.downsample * self.downsample;
        let tile = if self.splitting {
            (self.tile_size / self.patch).pow(2)
        } else {
            0
        };
        thumbnail.max(tile)
    }

    /// The patch rows and columns of a tile of `tile_h` by `tile_w` pixels,
    /// refused where they pass [`Self::max_patches`].
    fn tile_patches(
        &self,
        (tile_h, tile_w): (usize, usize),
    ) -> Result<(usize, usize), TransformError> {
        let (rows, columns) = (tile_h / self.patch, tile_w / self.patch);
        let max_patches = self.max_patches();
        if rows * columns > max_patches {
            return Err(TransformError::ShapeError(format!(
                "a lfm2_vl tile of {rows} x {columns} patches exceeds {max_patches}"
            )));
        }
        Ok((rows, columns))
    }

    /// Appends the patches of the `tile_h` by `tile_w` region at `(top,
    /// left)` of `rgb` (`stride` bytes a row), padded to `max_patches`, and
    /// records its patch grid.
    #[expect(
        clippy::too_many_arguments,
        reason = "the region, its source and the outputs are independent inputs"
    )]
    fn push_tile(
        &self,
        rgb: &[u8],
        stride: usize,
        (top, left): (usize, usize),
        (tile_h, tile_w): (usize, usize),
        table: &[[f32; 256]; 3],
        values: &mut Vec<f32>,
        shapes: &mut Vec<i64>,
    ) -> Result<(), TransformError> {
        let (rows, columns) = self.tile_patches((tile_h, tile_w))?;
        let max_patches = self.max_patches();
        for patch_row in 0..rows {
            for patch_column in 0..columns {
                for y in 0..self.patch {
                    let start = (top + patch_row * self.patch + y) * stride
                        + (left + patch_column * self.patch) * 3;
                    for (offset, &byte) in rgb[start..start + self.patch * 3].iter().enumerate() {
                        values.push(table[offset % 3][byte as usize]);
                    }
                }
            }
        }
        let padding = (max_patches - rows * columns) * self.patch * self.patch * 3;
        values.extend(std::iter::repeat_n(0.0, padding));
        shapes.extend([rows as i64, columns as i64]);
        Ok(())
    }
}

impl VisionPreProcessor for Lfm2VlProcessor {
    fn default_mean(&self) -> [f64; 3] {
        DEFAULT_MEAN
    }

    fn default_std(&self) -> [f64; 3] {
        DEFAULT_STD
    }

    fn preprocess(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        if images.is_empty() {
            return Err(TransformError::EmptyBatch);
        }
        let layouts = images
            .iter()
            .map(|image| {
                let (width, height) = image.dimensions();
                self.checked_layout(width, height)
            })
            .collect::<Result<Vec<_>, _>>()?;
        // A whole image or thumbnail planned past the patches of a tile is
        // refused here, ahead of the reservation and every resize.
        for layout in &layouts {
            if layout.grid.is_none() || layout.thumbnail {
                self.tile_patches(layout.resized)?;
            }
        }
        let tiles: usize = layouts.iter().map(Self::tile_count).sum();
        let features = self.patch * self.patch * 3;
        // From the thread's float pool, where the tensor a sent request
        // wrote out went back.
        let mut values =
            scratch::try_take_f32_cap(tiles * self.max_patches() * features).map_err(|error| {
                TransformError::ReserveRefused(format!(
                    "cannot reserve {tiles} lfm2_vl tiles: {error}"
                ))
            })?;
        let mut shapes = Vec::with_capacity(tiles * 2);
        let table = transforms::to_tensor_and_normalize_table(&self.mean, &self.std);
        let tile = self.tile_size;
        for (image, layout) in images.iter().zip(&layouts) {
            let (width, height, rgb) = transforms::rgb_bytes(image);
            let resize = |out_w: usize, out_h: usize| {
                transforms::resize_bilinear_torch_aa_rgb_bytes(
                    &rgb,
                    width as u32,
                    height as u32,
                    out_w as u32,
                    out_h as u32,
                )
            };
            if let Some((columns, rows)) = layout.grid {
                let grid = resize(columns * tile, rows * tile);
                for row in 0..rows {
                    for column in 0..columns {
                        let at = (row * tile, column * tile);
                        let stride = columns * tile * 3;
                        self.push_tile(
                            &grid,
                            stride,
                            at,
                            (tile, tile),
                            &table,
                            &mut values,
                            &mut shapes,
                        )?;
                    }
                }
                buffer_pool::recycle(grid);
            }
            if layout.grid.is_none() || layout.thumbnail {
                let (out_h, out_w) = layout.resized;
                let whole = resize(out_w, out_h);
                self.push_tile(
                    &whole,
                    out_w * 3,
                    (0, 0),
                    (out_h, out_w),
                    &table,
                    &mut values,
                    &mut shapes,
                )?;
                buffer_pool::recycle(whole);
            }
        }
        let pixel_values = Array3::from_shape_vec((tiles, self.max_patches(), features), values)
            .map_err(|error| TransformError::ShapeError(error.to_string()))?;
        let num_patches = layouts
            .iter()
            .map(|layout| Self::tile_count(layout) as i64)
            .collect();
        let feature_token_counts = layouts
            .iter()
            .map(|layout| self.image_tokens(layout))
            .collect();
        let item_sizes = images.iter().map(|image| image.dimensions()).collect();
        Ok(
            PreprocessedEncoderInputs::new(pixel_values, feature_token_counts, item_sizes)
                .with_extra(
                    SPATIAL_SHAPES,
                    ModelSpecificValue::IntTensor {
                        data: shapes,
                        shape: vec![tiles, 2],
                    },
                )
                .with_extra(
                    NUM_PATCHES,
                    ModelSpecificValue::IntTensor {
                        data: num_patches,
                        shape: vec![images.len()],
                    },
                ),
        )
    }

    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        Ok(self.image_tokens(&self.checked_layout(width, height)?))
    }

    fn model_name(&self) -> &'static str {
        "lfm2_vl"
    }
}

#[cfg(test)]
mod tests {
    use image::{Rgb, RgbImage};

    use super::*;

    fn processor() -> Lfm2VlProcessor {
        Lfm2VlProcessor::from_config(&PreProcessorConfig::default()).unwrap()
    }

    #[test]
    fn a_small_image_is_one_tile_resized_up_to_its_token_floor() {
        let processor = processor();
        let layout = processor.layout(48, 64);
        assert_eq!(
            layout,
            ImageLayout {
                grid: None,
                resized: (224, 320),
                thumbnail: false
            }
        );
        assert_eq!(processor.calculate_num_tokens(64, 48).unwrap(), 70);
    }

    #[test]
    fn a_large_image_takes_the_closest_grid_and_a_thumbnail() {
        let processor = processor();
        let layout = processor.layout(1000, 1600);
        assert_eq!(layout.grid, Some((3, 2)));
        assert_eq!(layout.resized, (384, 640));
        assert!(layout.thumbnail);
        // Six tiles of 256 tokens, then the thumbnail's 12 x 20.
        assert_eq!(
            processor.calculate_num_tokens(1600, 1000).unwrap(),
            6 * 256 + 240
        );
        assert_eq!(processor.layout(1600, 1000).grid, Some((2, 3)));
    }

    #[test]
    fn the_patches_of_a_tile_lie_channel_last_and_pad_with_zeros() {
        let processor = processor();
        let mut image = RgbImage::from_pixel(512, 512, Rgb([255, 0, 255]));
        image.put_pixel(1, 0, Rgb([0, 255, 0]));
        let out = processor
            .preprocess(&[&DynamicImage::ImageRgb8(image)])
            .unwrap();
        let pixels = out.encoder_input.as_f32();
        assert_eq!(pixels.shape(), &[1, 1024, 768]);
        // The first patch row: pixel 0 then pixel 1, three channels each.
        let first: Vec<f32> = pixels.iter().take(6).copied().collect();
        assert_eq!(first, [1.0, -1.0, 1.0, -1.0, 1.0, -1.0]);
        assert_eq!(out.feature_token_counts, [256]);
        assert_eq!(ints(&out, SPATIAL_SHAPES), (&[32, 32][..], &[1, 2][..]));

        let small = DynamicImage::ImageRgb8(RgbImage::new(64, 48));
        let out = processor.preprocess(&[&small]).unwrap();
        let pixels: Vec<f32> = out.encoder_input.as_f32().iter().copied().collect();
        // 14 x 20 patches of the 224 x 320 resize, the rest zeros.
        assert_eq!(pixels[280 * 768 - 1], -1.0);
        assert!(pixels[280 * 768..].iter().all(|&value| value == 0.0));
    }

    fn ints<'a>(out: &'a PreprocessedEncoderInputs, key: &str) -> (&'a [i64], &'a [usize]) {
        match &out.model_specific[key] {
            ModelSpecificValue::IntTensor { data, shape } => (data, shape),
            other => panic!("{key} is an integer tensor, not {other:?}"),
        }
    }

    #[test]
    fn a_split_image_lays_its_tiles_row_major_then_the_thumbnail() {
        let processor = processor();
        // Each tile of the 3 x 2 grid takes a red shade of its own, so the tiles read in the
        // order they are laid.
        let shade = |column: u32, row: u32| (40 * (row * 3 + column)) as u8;
        let image = DynamicImage::ImageRgb8(RgbImage::from_fn(1600, 1000, |x, y| {
            Rgb([shade(x * 3 / 1600, y * 2 / 1000), 0, 0])
        }));
        let out = processor.preprocess(&[&image]).unwrap();
        assert_eq!(ints(&out, NUM_PATCHES), (&[7][..], &[1][..]));
        let (shapes, shape) = ints(&out, SPATIAL_SHAPES);
        assert_eq!(shape, [7, 2]);
        assert_eq!(shapes[..2], [32, 32]);
        assert_eq!(shapes[12..], [24, 40]);
        assert_eq!(out.feature_token_counts, [6 * 256 + 240]);
        // The red value of the middle patch of each tile, far from the edges the resize blends.
        let table = transforms::to_tensor_and_normalize_table(&processor.mean, &processor.std);
        let pixels = out.encoder_input.as_f32();
        let laid: Vec<f32> = pixels
            .slice(ndarray::s![..6, 16 * 32 + 16, 0])
            .iter()
            .copied()
            .collect();
        let row_major: Vec<f32> = [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)]
            .into_iter()
            .map(|(column, row)| table[0][usize::from(shade(column, row))])
            .collect();
        assert_eq!(laid, row_major);
    }

    #[test]
    fn a_config_the_processor_cannot_serve_is_refused() {
        for config in [
            serde_json::json!({"min_tiles": 4, "max_tiles": 2}),
            serde_json::json!({"min_tiles": 0}),
            serde_json::json!({"max_image_tokens": 0}),
            serde_json::json!({"tile_size": 500}),
        ] {
            let read: PreProcessorConfig = serde_json::from_value(config.clone()).unwrap();
            assert!(Lfm2VlProcessor::from_config(&read).is_err(), "{config}");
        }
    }

    fn configured(config: serde_json::Value) -> Lfm2VlProcessor {
        Lfm2VlProcessor::from_config(&serde_json::from_value(config).unwrap()).unwrap()
    }

    #[test]
    fn each_channel_is_normalized_by_the_mean_and_std_the_config_gives_it() {
        let processor = configured(serde_json::json!({
            "image_mean": [0.0, 0.5, 1.0],
            "image_std": [1.0, 0.5, 0.25]
        }));
        let image = RgbImage::from_pixel(512, 512, Rgb([255, 0, 255]));
        let out = processor
            .preprocess(&[&DynamicImage::ImageRgb8(image)])
            .unwrap();
        let first: Vec<f32> = out.encoder_input.as_f32().iter().take(3).copied().collect();
        // (1 - 0) / 1, (0 - 0.5) / 0.5 and (1 - 1) / 0.25.
        assert_eq!(first, [1.0, -1.0, 0.0]);
    }

    #[test]
    fn a_large_image_stays_whole_where_the_config_turns_splitting_off() {
        let processor = configured(serde_json::json!({"do_image_splitting": false}));
        assert_eq!(
            processor.layout(1000, 1600),
            ImageLayout {
                grid: None,
                resized: (384, 640),
                thumbnail: false
            }
        );
        assert_eq!(processor.calculate_num_tokens(1600, 1000).unwrap(), 12 * 20);
    }

    #[test]
    fn a_split_image_takes_no_thumbnail_where_the_config_turns_it_off() {
        let processor = configured(serde_json::json!({"use_thumbnail": false}));
        let layout = processor.layout(1000, 1600);
        assert_eq!(layout.grid, Some((3, 2)));
        assert!(!layout.thumbnail);
        assert_eq!(processor.calculate_num_tokens(1600, 1000).unwrap(), 6 * 256);
    }

    #[test]
    fn an_image_past_the_token_bound_but_within_its_tolerance_is_not_split() {
        // 640 x 480 is 300 tokens of pixels: past the bound of 256, within twice it.
        assert_eq!(processor().layout(480, 640).grid, None);
        let strict = configured(serde_json::json!({"max_pixels_tolerance": 1.0}));
        assert_eq!(strict.layout(480, 640).grid, Some((3, 2)));
    }

    #[test]
    fn a_square_image_takes_three_by_three_once_it_covers_half_of_the_nine_tiles() {
        // Two by two and three by three match a square alike: the later is taken
        // where the image covers more than half of its area.
        let processor = processor();
        assert_eq!(processor.layout(1000, 1000).grid, Some((2, 2)));
        assert_eq!(processor.layout(1100, 1100).grid, Some((3, 3)));
    }

    #[test]
    fn an_image_closest_to_one_tile_is_resized_to_one_full_tile_with_no_thumbnail() {
        let processor = configured(serde_json::json!({"min_tiles": 1, "max_tiles": 2}));
        assert_eq!(
            processor.layout(800, 960),
            ImageLayout {
                grid: Some((1, 1)),
                resized: (448, 544),
                thumbnail: false
            }
        );
        let image = DynamicImage::ImageRgb8(RgbImage::new(960, 800));
        let out = processor.preprocess(&[&image]).unwrap();
        assert_eq!(ints(&out, NUM_PATCHES), (&[1][..], &[1][..]));
        assert_eq!(ints(&out, SPATIAL_SHAPES), (&[32, 32][..], &[1, 2][..]));
        assert_eq!(out.feature_token_counts, [256]);
        assert_eq!(processor.calculate_num_tokens(960, 800).unwrap(), 256);
    }

    #[test]
    fn an_empty_batch_is_refused() {
        assert!(matches!(
            processor().preprocess(&[]),
            Err(TransformError::EmptyBatch)
        ));
    }

    #[test]
    fn a_size_that_is_no_whole_number_is_refused_not_read_as_its_default() {
        let read = |config: serde_json::Value| {
            Lfm2VlProcessor::from_config(&serde_json::from_value(config).unwrap())
        };
        let processor = read(serde_json::json!({"max_image_tokens": 128.0})).unwrap();
        assert_eq!(processor.max_image_tokens, 128);
        for config in [
            serde_json::json!({"encoder_patch_size": -16}),
            serde_json::json!({"max_image_tokens": 128.5}),
            serde_json::json!({"tile_size": "512"}),
        ] {
            assert!(read(config).is_err());
        }
    }

    #[test]
    fn an_image_with_a_zero_side_is_refused_ahead_of_the_arithmetic() {
        let processor = processor();
        for (width, height) in [(10_000, 0), (0, 100), (0, 0)] {
            assert!(processor.calculate_num_tokens(width, height).is_err());
        }
        let empty = DynamicImage::ImageRgb8(RgbImage::new(0, 10));
        assert!(processor.preprocess(&[&empty]).is_err());
    }

    #[test]
    fn the_output_takes_the_float_storage_the_thread_gave_back() {
        // On a thread of its own: the float pool is the thread's.
        std::thread::spawn(|| {
            let processor = processor();
            let image = DynamicImage::ImageRgb8(RgbImage::from_fn(64, 48, |x, y| {
                Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8])
            }));
            let len = processor
                .preprocess(&[&image])
                .unwrap()
                .encoder_input
                .as_f32()
                .len();
            // The storage a sent request gives back to the pool.
            let given = scratch::take_f32_cap(len);
            let storage = given.as_ptr();
            scratch::give_f32(given);
            let out = processor.preprocess(&[&image]).unwrap();
            assert_eq!(out.encoder_input.as_f32().as_ptr(), storage);
        })
        .join()
        .unwrap();
    }
}
