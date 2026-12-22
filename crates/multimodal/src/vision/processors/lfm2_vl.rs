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
//! A destination whose wire dtype is known before preprocessing takes the
//! tiles written once in that dtype from the resized bytes, through the
//! crate's writer of the same normalization, with no float tensor between,
//! where the three channels share one mean and std.

use image::{DynamicImage, GenericImageView};
use ndarray::Array3;

use crate::{
    buffer_pool,
    encoder_inputs::{
        EncoderDtype, EncoderInput, ModelSpecificValue, PixelNorm, PreprocessedEncoderInputs,
    },
    pixel_convert::WireWriter,
    vision::{
        preprocessor_config::PreProcessorConfig,
        processor::VisionPreProcessor,
        scratch,
        transforms::{self, PilResizeFilter, TransformError},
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

/// What both forms of the encoder input take from a batch ahead of the
/// reservation: every image's layout, the batch's tiles and their elements.
struct Plan {
    layouts: Vec<ImageLayout>,
    /// The batch's tiles, thumbnails included.
    tiles: usize,
    /// The elements of those tiles, each padded to `max_patches` patches.
    elements: usize,
}

/// The sizes of a config: everything the token geometry and the tile layout
/// read, and so everything prompt expansion needs, apart from the
/// normalization the pixels take ([`Lfm2VlProcessor`]).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Params {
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
}

pub(crate) struct Lfm2VlProcessor {
    params: Params,
    /// The normalization of the config's mean and std, which the wire's
    /// writer converts.
    norm: PixelNorm,
    /// Each byte's normalized value per channel, built once from the same
    /// mean and std: the float path's values, and the table of `norm` bit
    /// for bit (a scale of one leaves each byte's `f32` as it is).
    table: [[f32; 256]; 3],
    /// The kernel every resize takes.
    filter: PilResizeFilter,
}

/// `number / factor` rounded half to even, as Python's `round`, times `factor`.
fn round_by_factor(number: usize, factor: usize) -> usize {
    transforms::round_half_to_even(number as f64 / factor as f64) as usize * factor
}

impl Params {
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
        let params = Self {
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
        };
        if params.patch == 0
            || params.downsample == 0
            || params.max_image_tokens == 0
            || params.tile_size == 0
        {
            return Err(
                "the patch, downsample factor, tile size and token bound must be positive".into(),
            );
        }
        if !params.tile_size.is_multiple_of(params.patch) {
            return Err(format!(
                "tile_size {} is not a multiple of encoder_patch_size {}",
                params.tile_size, params.patch
            ));
        }
        if params.min_tiles == 0 || params.min_tiles > params.max_tiles {
            return Err(format!(
                "min_tiles {} must be at least 1 and at most max_tiles {}",
                params.min_tiles, params.max_tiles
            ));
        }
        if params.checked_tile_bytes().is_none() {
            return Err(
                "the patch, downsample factor, tile size, token bounds and tile count size a \
                 buffer past usize"
                    .into(),
            );
        }
        Ok(params)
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

    /// The bytes of one padded tile in `float32`, the widest element, as
    /// checked products, with the token geometry's pixel bounds and the tiles
    /// of one image (`max_tiles` and a thumbnail): `None` where one passes
    /// `usize`. Held when the processor is made, it bounds every size a
    /// request reaches short of the batch's sum: [`Self::max_patches`], the
    /// patch features, one image's tiles and their elements, the resized grid
    /// (its tiles' pixels, three bytes each, are under a quarter of these
    /// bytes a tile) and a whole image within [`Self::tile_patches`].
    fn checked_tile_bytes(&self) -> Option<usize> {
        let factor = self.patch.checked_mul(self.downsample)?;
        let token_pixels = factor.checked_mul(factor)?;
        self.min_image_tokens.checked_mul(token_pixels)?;
        self.max_image_tokens.checked_mul(token_pixels)?;
        let thumbnail = self
            .max_image_tokens
            .checked_mul(self.downsample)?
            .checked_mul(self.downsample)?;
        let tile = if self.splitting {
            (self.tile_size / self.patch).checked_pow(2)?
        } else {
            0
        };
        let features = self.patch.checked_mul(self.patch)?.checked_mul(3)?;
        let bytes = thumbnail
            .max(tile)
            .checked_mul(features)?
            .checked_mul(size_of::<f32>())?;
        self.max_tiles.checked_add(1)?.checked_mul(bytes)?;
        Some(bytes)
    }

    /// The elements of one padded tile, bounded when the processor is made,
    /// with those of an image's tiles ([`Self::checked_tile_bytes`]).
    fn tile_elements(&self) -> usize {
        self.max_patches() * self.patch * self.patch * 3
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
}

impl Lfm2VlProcessor {
    /// The sizes and the normalization of `config`: the sizes as
    /// [`Params::from_config`] reads and refuses them, then the mean and std,
    /// each at the family's default where the config leaves it out; a mean or
    /// std that gives no usable normalization is the error.
    pub(crate) fn from_config(config: &PreProcessorConfig) -> Result<Self, String> {
        let params = Params::from_config(config)?;
        // A mean or std of other than three channels is refused, not read as
        // the default, and so is one whose table holds a value that is not
        // finite: a std of zero or too near it, or a mean past `f32`.
        let channels = |key: &str, values: Option<&[f64]>, default: [f64; 3]| match values {
            None => Ok(default),
            Some(&[a, b, c]) => Ok([a, b, c]),
            Some(values) => Err(format!(
                "{key} must give three channels, got {}",
                values.len()
            )),
        };
        let mean = channels("image_mean", config.image_mean.as_deref(), DEFAULT_MEAN)?;
        let std = channels("image_std", config.image_std.as_deref(), DEFAULT_STD)?;
        let table = transforms::to_tensor_and_normalize_table(&mean, &std);
        if table.iter().flatten().any(|value| !value.is_finite()) {
            return Err(format!(
                "image_mean {mean:?} and image_std {std:?} give normalized values that are not \
                 finite"
            ));
        }
        let filter = match config.resampling {
            None | Some(2) => PilResizeFilter::Bilinear,
            Some(3) => PilResizeFilter::Bicubic,
            Some(other) => {
                return Err(format!(
                    "resample must be 2 (bilinear) or 3 (bicubic), got {other}"
                ))
            }
        };
        Ok(Self {
            params,
            norm: Self::norm(mean, std),
            table,
            filter,
        })
    }

    /// The normalization of [`transforms::to_tensor_and_normalize_table`] as
    /// a [`PixelNorm`], whose table is that table bit for bit (a scale of one
    /// leaves each byte's `f32` as it is); a patch row interleaves the three
    /// channels, one element each.
    fn norm(mean: [f64; 3], std: [f64; 3]) -> PixelNorm {
        PixelNorm {
            scale: 1.0,
            offset: mean.map(|mean| mean as f32 * 255.0),
            divisor: std.map(|std| std as f32 * 255.0),
            channel_block: 1,
        }
    }

    /// Every image's layout and the batch's tiles and elements, each whole
    /// image or thumbnail checked against the patches of a tile: what both
    /// forms of the encoder input refuse ahead of the reservation and every
    /// resize. An image's tiles are at most `max_tiles` and a thumbnail, so
    /// its elements are bounded when the processor is made; the batch's sum
    /// is checked, and the tile count is that sum over one tile's elements.
    fn plan(&self, images: &[&DynamicImage]) -> Result<Plan, TransformError> {
        if images.is_empty() {
            return Err(TransformError::EmptyBatch);
        }
        let layouts = images
            .iter()
            .map(|image| {
                let (width, height) = image.dimensions();
                self.params.checked_layout(width, height)
            })
            .collect::<Result<Vec<_>, _>>()?;
        for layout in &layouts {
            if layout.grid.is_none() || layout.thumbnail {
                self.params.tile_patches(layout.resized)?;
            }
        }
        let tile_elements = self.params.tile_elements();
        let elements = layouts
            .iter()
            .try_fold(0usize, |sum, layout| {
                sum.checked_add(Params::tile_count(layout) * tile_elements)
            })
            .ok_or_else(|| {
                TransformError::ReserveRefused(format!(
                    "cannot reserve the lfm2_vl tiles of {} images: their size overflows usize",
                    images.len()
                ))
            })?;
        Ok(Plan {
            layouts,
            tiles: elements / tile_elements,
            elements,
        })
    }

    /// Resizes every image to its tiles and hands each tile to `tile` in the
    /// order the encoder input lays them, as `(rgb, stride, at, patches)`:
    /// the resized bytes, `stride` bytes a row, the tile's top left pixel and
    /// its patch rows and columns. Each tile's patch grid goes into `shapes`.
    fn for_each_tile<F>(
        &self,
        images: &[&DynamicImage],
        layouts: &[ImageLayout],
        shapes: &mut Vec<i64>,
        mut tile: F,
    ) -> Result<(), TransformError>
    where
        F: FnMut(&[u8], usize, (usize, usize), (usize, usize)) -> Result<(), TransformError>,
    {
        let side = self.params.tile_size;
        for (image, layout) in images.iter().zip(layouts) {
            let (width, height, rgb) = transforms::rgb_bytes(image);
            let resize = |out_w: usize, out_h: usize| {
                transforms::resize_torch_aa_rgb_bytes(
                    &rgb,
                    width as u32,
                    height as u32,
                    out_w as u32,
                    out_h as u32,
                    self.filter,
                )
            };
            let mut visit = |resized: &[u8], stride: usize, at, size| {
                let (rows, columns) = self.params.tile_patches(size)?;
                tile(resized, stride, at, (rows, columns))?;
                shapes.extend([rows as i64, columns as i64]);
                Ok(())
            };
            if let Some((columns, rows)) = layout.grid {
                let grid = resize(columns * side, rows * side);
                for row in 0..rows {
                    for column in 0..columns {
                        let at = (row * side, column * side);
                        visit(&grid, columns * side * 3, at, (side, side))?;
                    }
                }
                buffer_pool::recycle(grid);
            }
            if layout.grid.is_none() || layout.thumbnail {
                let (out_h, out_w) = layout.resized;
                let whole = resize(out_w, out_h);
                visit(&whole, out_w * 3, (0, 0), (out_h, out_w))?;
                buffer_pool::recycle(whole);
            }
        }
        Ok(())
    }

    /// Hands `row` each patch row of the `rows` by `columns` patches at
    /// `(top, left)` of `rgb` (`stride` bytes a row) in the order the encoder
    /// input lays them: patch by patch, row-major, each patch as its `patch`
    /// rows of `patch` interleaved pixels.
    fn for_each_patch_row(
        &self,
        rgb: &[u8],
        stride: usize,
        (top, left): (usize, usize),
        (rows, columns): (usize, usize),
        mut row: impl FnMut(&[u8]),
    ) {
        let run = self.params.patch * 3;
        for patch_row in 0..rows {
            for patch_column in 0..columns {
                for y in 0..self.params.patch {
                    let start = (top + patch_row * self.params.patch + y) * stride
                        + (left + patch_column * self.params.patch) * 3;
                    row(&rgb[start..start + run]);
                }
            }
        }
    }

    /// Appends the `rows` by `columns` patches at `at` of `rgb` (`stride`
    /// bytes a row), padded to `max_patches`.
    fn push_tile(
        &self,
        rgb: &[u8],
        stride: usize,
        at: (usize, usize),
        (rows, columns): (usize, usize),
        table: &[[f32; 256]; 3],
        values: &mut Vec<f32>,
    ) {
        self.for_each_patch_row(rgb, stride, at, (rows, columns), |row| {
            for (offset, &byte) in row.iter().enumerate() {
                values.push(table[offset % 3][byte as usize]);
            }
        });
        let padding = (self.params.max_patches() - rows * columns)
            * self.params.patch
            * self.params.patch
            * 3;
        values.extend(std::iter::repeat_n(0.0, padding));
    }

    /// [`Self::push_tile`] written once through `writer` as `band`, the
    /// tile's slot of the wire: each patch row's interleaved bytes as one run
    /// of channel 0's words (the caller holds the channels to one table),
    /// then the padding patches as zero bytes, the word of `0.0` in every
    /// float dtype.
    fn write_tile(
        &self,
        rgb: &[u8],
        stride: usize,
        at: (usize, usize),
        patches: (usize, usize),
        writer: &WireWriter,
        band: &mut [u8],
    ) {
        let run_bytes = self.params.patch * 3 * writer.element_size();
        let mut written = 0;
        self.for_each_patch_row(rgb, stride, at, patches, |row| {
            writer.write_run(&mut band[written..written + run_bytes], row, 0);
            written += run_bytes;
        });
        band[written..].fill(0);
    }

    /// The batch's outputs around its encoder input, the same for both of
    /// its forms: the tile grids, the tile counts, the token counts and the
    /// sizes.
    fn with_layouts(
        &self,
        images: &[&DynamicImage],
        layouts: &[ImageLayout],
        shapes: Vec<i64>,
        encoder_input: EncoderInput,
    ) -> PreprocessedEncoderInputs {
        let tiles = shapes.len() / 2;
        let num_patches = layouts
            .iter()
            .map(|layout| Params::tile_count(layout) as i64)
            .collect();
        let feature_token_counts = layouts
            .iter()
            .map(|layout| self.params.image_tokens(layout))
            .collect();
        let item_sizes = images.iter().map(|image| image.dimensions()).collect();
        PreprocessedEncoderInputs::new(encoder_input, feature_token_counts, item_sizes)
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
            )
    }

    /// [`VisionPreProcessor::preprocess`] written once in `dtype` through
    /// `writer`, the writer of `self.norm` in that dtype, into a pooled wire,
    /// one band of `max_patches` patches a tile. It holds only where one
    /// table serves the three channels ([`one_table`]): [`Self::write_tile`]
    /// converts each interleaved patch row as one run of channel 0. The
    /// writer stays a parameter because the dtype decides whether there is
    /// one, and so whether this runs at all.
    fn preprocess_into_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
        writer: &WireWriter,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        debug_assert!(
            one_table(&self.norm),
            "the channels' means or stds differ: the wire would normalize channels 1 and 2 \
             with channel 0's mean and std"
        );
        let Plan {
            layouts,
            tiles,
            elements,
        } = self.plan(images)?;
        let features = self.params.patch * self.params.patch * 3;
        let refused = |reason: String| {
            TransformError::ReserveRefused(format!(
                "cannot reserve {tiles} lfm2_vl tiles: {reason}"
            ))
        };
        // One tile's bytes are bounded when the processor is made.
        let band_bytes = self.params.tile_elements() * writer.element_size();
        let len = elements
            .checked_mul(writer.element_size())
            .ok_or_else(|| refused("their size overflows usize".to_string()))?;
        // A pooled buffer: its bytes are a previous request's until the tiles
        // and their padding are written, and the two cover it.
        let mut wire = buffer_pool::try_take(len).map_err(|error| refused(error.to_string()))?;
        let mut bands = wire.chunks_exact_mut(band_bytes);
        let mut shapes = Vec::with_capacity(tiles * 2);
        self.for_each_tile(images, &layouts, &mut shapes, |rgb, stride, at, patches| {
            let band = bands.next().ok_or_else(|| {
                TransformError::ShapeError(format!("more lfm2_vl tiles than the {tiles} planned"))
            })?;
            self.write_tile(rgb, stride, at, patches, writer, band);
            Ok(())
        })?;
        // The walk visits the tiles `tile_count` plans, so no band is left
        // over; one left unwritten would hand on a previous request's bytes,
        // so the count is held exact both ways.
        if bands.next().is_some() {
            return Err(TransformError::ShapeError(format!(
                "fewer lfm2_vl tiles than the {tiles} planned"
            )));
        }
        let shape = vec![tiles, self.params.max_patches(), features];
        let encoder_input = EncoderInput::wire(wire, dtype, shape, self.norm)
            .map_err(TransformError::ShapeError)?;
        Ok(self.with_layouts(images, &layouts, shapes, encoder_input))
    }
}

/// Whether the three channels of `norm` map a byte to one value, so a patch
/// row's interleaved bytes convert as one run of one channel.
fn one_table(norm: &PixelNorm) -> bool {
    let same = |values: &[f32; 3]| {
        values[1..]
            .iter()
            .all(|v| v.to_bits() == values[0].to_bits())
    };
    same(&norm.offset) && same(&norm.divisor)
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
        let Plan {
            layouts,
            tiles,
            elements,
        } = self.plan(images)?;
        let features = self.params.patch * self.params.patch * 3;
        let mut values = scratch::try_take_f32_cap(elements).map_err(|error| {
            TransformError::ReserveRefused(format!("cannot reserve {tiles} lfm2_vl tiles: {error}"))
        })?;
        let mut shapes = Vec::with_capacity(tiles * 2);
        self.for_each_tile(images, &layouts, &mut shapes, |rgb, stride, at, patches| {
            self.push_tile(rgb, stride, at, patches, &self.table, &mut values);
            Ok(())
        })?;
        let pixel_values =
            Array3::from_shape_vec((tiles, self.params.max_patches(), features), values)
                .map_err(|error| TransformError::ShapeError(error.to_string()))?;
        Ok(self.with_layouts(images, &layouts, shapes, pixel_values.into()))
    }

    /// The batch written once in `dtype` through the crate's writer of the
    /// processor's normalization: every word is the float path's value
    /// narrowed, or its four bytes in `float32`, and no float tensor is
    /// made. `None` for `uint8` (the processor emits floats) and where the
    /// channels' means or stds differ (a patch row's interleaved bytes then
    /// convert as no one run; the float path serves).
    fn preprocess_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        if !one_table(&self.norm) {
            return None;
        }
        let writer = WireWriter::new(&self.norm, dtype)?;
        Some(self.preprocess_into_wire(images, dtype, &writer))
    }

    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        Ok(self
            .params
            .image_tokens(&self.params.checked_layout(width, height)?))
    }

    fn model_name(&self) -> &'static str {
        "lfm2_vl"
    }
}

#[cfg(test)]
mod tests {
    use image::{GrayImage, Rgb, RgbImage, RgbaImage};

    use super::*;
    use crate::test_support::{lcg_bytes, lcg_rgb_image};

    fn processor() -> Lfm2VlProcessor {
        Lfm2VlProcessor::from_config(&PreProcessorConfig::default()).unwrap()
    }

    #[test]
    fn a_small_image_is_one_tile_resized_up_to_its_token_floor() {
        let processor = processor();
        let layout = processor.params.layout(48, 64);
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
        let layout = processor.params.layout(1000, 1600);
        assert_eq!(layout.grid, Some((3, 2)));
        assert_eq!(layout.resized, (384, 640));
        assert!(layout.thumbnail);
        // Six tiles of 256 tokens, then the thumbnail's 12 x 20.
        assert_eq!(
            processor.calculate_num_tokens(1600, 1000).unwrap(),
            6 * 256 + 240
        );
        assert_eq!(processor.params.layout(1600, 1000).grid, Some((2, 3)));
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
        let table = &processor.table;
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
            serde_json::json!({"resample": 1}),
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
    fn the_resize_takes_the_kernel_the_config_gives_it() {
        // torchvision's antialiased resize of this image to 224 x 320, the first four pixels.
        let bilinear = [108, 78, 116, 108, 78, 116, 108, 78, 116, 116, 66, 100];
        let bicubic = [98, 84, 120, 100, 80, 116, 104, 74, 109, 114, 62, 97];
        let image = lcg_rgb_image(64, 48, 7);
        for (config, expected) in [
            (serde_json::json!({}), bilinear),
            (serde_json::json!({"resample": 2}), bilinear),
            (serde_json::json!({"resample": 3}), bicubic),
        ] {
            let processor = configured(config);
            let out = processor.preprocess(&[&image]).unwrap();
            let pixels = out.encoder_input.as_f32();
            let first: Vec<f32> = pixels.iter().take(12).copied().collect();
            assert_eq!(first, expected.map(|byte: usize| processor.table[0][byte]));
        }
    }

    #[test]
    fn a_large_image_stays_whole_where_the_config_turns_splitting_off() {
        let processor = configured(serde_json::json!({"do_image_splitting": false}));
        assert_eq!(
            processor.params.layout(1000, 1600),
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
        let layout = processor.params.layout(1000, 1600);
        assert_eq!(layout.grid, Some((3, 2)));
        assert!(!layout.thumbnail);
        assert_eq!(processor.calculate_num_tokens(1600, 1000).unwrap(), 6 * 256);
    }

    #[test]
    fn an_image_past_the_token_bound_but_within_its_tolerance_is_not_split() {
        // 640 x 480 is 300 tokens of pixels: past the bound of 256, within twice it.
        assert_eq!(processor().params.layout(480, 640).grid, None);
        let strict = configured(serde_json::json!({"max_pixels_tolerance": 1.0}));
        assert_eq!(strict.params.layout(480, 640).grid, Some((3, 2)));
    }

    #[test]
    fn a_square_image_takes_three_by_three_once_it_covers_half_of_the_nine_tiles() {
        // Two by two and three by three match a square alike: the later is taken
        // where the image covers more than half of its area.
        let processor = processor();
        assert_eq!(processor.params.layout(1000, 1000).grid, Some((2, 2)));
        assert_eq!(processor.params.layout(1100, 1100).grid, Some((3, 3)));
    }

    #[test]
    fn an_image_closest_to_one_tile_is_resized_to_one_full_tile_with_no_thumbnail() {
        let processor = configured(serde_json::json!({"min_tiles": 1, "max_tiles": 2}));
        assert_eq!(
            processor.params.layout(800, 960),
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
        assert_eq!(processor.params.max_image_tokens, 128);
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

    /// Writes `batch` once through `preprocess_wire` and twice through
    /// `preprocess` and the write, in every float dtype, and holds the two to
    /// the same bytes and the same outputs around them.
    fn assert_the_one_pass_wire_is_the_written_tensor(
        processor: &Lfm2VlProcessor,
        batch: &[&DynamicImage],
        case: &str,
    ) {
        let two_pass = processor.preprocess(batch).unwrap();
        assert!(
            matches!(two_pass.encoder_input, EncoderInput::F32(_)),
            "{case}"
        );
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            let one_pass = processor
                .preprocess_wire(batch, dtype)
                .expect("a float dtype is written in one pass")
                .unwrap();
            assert!(
                matches!(&one_pass.encoder_input, EncoderInput::Wire { dtype: own, .. } if *own == dtype),
                "{case} {dtype}: no wire of its dtype"
            );
            assert_eq!(
                one_pass.encoder_input.shape(),
                two_pass.encoder_input.shape(),
                "{case} {dtype}"
            );
            assert_eq!(
                one_pass.feature_token_counts, two_pass.feature_token_counts,
                "{case} {dtype}"
            );
            assert_eq!(one_pass.item_sizes, two_pass.item_sizes, "{case} {dtype}");
            assert_eq!(
                one_pass.model_specific.len(),
                two_pass.model_specific.len(),
                "{case} {dtype}"
            );
            for (key, value) in &two_pass.model_specific {
                assert_eq!(
                    format!("{:?}", one_pass.model_specific[key]),
                    format!("{value:?}"),
                    "{case} {dtype} {key}"
                );
            }
            let expected = two_pass.encoder_input.write_as(dtype);
            assert!(!expected.is_empty(), "{case} {dtype}");
            let wire = one_pass.encoder_input.into_bytes_as(dtype).unwrap();
            assert!(
                wire == expected,
                "{case} {dtype}: the one-pass wire differs from the written tensor"
            );
        }
    }

    /// The one-pass wire against the float path written out, byte for byte,
    /// in `bfloat16`, `float16` and `float32`: unsplit images of odd sizes, a
    /// thin and a tall image, a split image with and without a thumbnail, a
    /// grid of nine tiles, a gray and a translucent image, a batch of a split
    /// and an unsplit image, splitting off, a grid of one tile, a patch of
    /// 14, and a mean and std of the config's own.
    #[test]
    fn the_one_pass_wire_is_the_float_tensor_written_in_every_dtype() {
        let gray =
            DynamicImage::ImageLuma8(GrayImage::from_raw(99, 101, lcg_bytes(99 * 101, 7)).unwrap());
        let translucent = DynamicImage::ImageRgba8(
            RgbaImage::from_raw(121, 90, lcg_bytes(121 * 90 * 4, 8)).unwrap(),
        );
        let odd = lcg_rgb_image(333, 197, 1);
        let inside = lcg_rgb_image(641, 479, 2);
        let thin = lcg_rgb_image(1001, 77, 3);
        let tall = lcg_rgb_image(77, 1001, 4);
        let split = lcg_rgb_image(1601, 999, 5);
        let square = lcg_rgb_image(1100, 1100, 6);
        let default = processor();
        assert_eq!(default.params.layout(197, 333).grid, None);
        assert_eq!(default.params.layout(999, 1601).grid, Some((3, 2)));
        assert_eq!(default.params.layout(1100, 1100).grid, Some((3, 3)));
        for (case, batch) in [
            ("333x197", vec![&odd]),
            ("641x479", vec![&inside]),
            ("1001x77", vec![&thin]),
            ("77x1001", vec![&tall]),
            ("1601x999", vec![&split]),
            ("1100x1100", vec![&square]),
            ("gray 99x101", vec![&gray]),
            ("rgba 121x90", vec![&translucent]),
            (
                "a batch of a split and an unsplit image",
                vec![&split, &odd],
            ),
        ] {
            assert_the_one_pass_wire_is_the_written_tensor(&default, &batch, case);
        }

        let no_thumbnail = configured(serde_json::json!({"use_thumbnail": false}));
        assert_the_one_pass_wire_is_the_written_tensor(&no_thumbnail, &[&split], "no thumbnail");
        let whole = configured(serde_json::json!({"do_image_splitting": false}));
        assert_the_one_pass_wire_is_the_written_tensor(&whole, &[&split], "splitting off");
        let one_tile = configured(serde_json::json!({"min_tiles": 1, "max_tiles": 2}));
        let near_one = lcg_rgb_image(961, 801, 9);
        assert_eq!(one_tile.params.layout(801, 961).grid, Some((1, 1)));
        assert_the_one_pass_wire_is_the_written_tensor(&one_tile, &[&near_one], "one tile");
        let patch_14 = configured(serde_json::json!({"encoder_patch_size": 14, "tile_size": 448}));
        assert_the_one_pass_wire_is_the_written_tensor(&patch_14, &[&odd, &split], "patch 14");
        let own_norm = configured(serde_json::json!({
            "image_mean": [0.25, 0.25, 0.25],
            "image_std": [0.125, 0.125, 0.125]
        }));
        assert_the_one_pass_wire_is_the_written_tensor(&own_norm, &[&odd], "own mean and std");
    }

    #[test]
    fn the_one_pass_wire_refuses_what_the_float_path_refuses_and_leaves_the_rest_alone() {
        let processor = processor();
        let empty = DynamicImage::ImageRgb8(RgbImage::new(0, 10));
        // A thumbnail past the patches of a tile, as the allocation pin's.
        let narrow = DynamicImage::ImageRgb8(RgbImage::new(1, 10_000));
        for image in [&empty, &narrow] {
            assert!(processor.preprocess(&[image]).is_err());
            assert!(processor
                .preprocess_wire(&[image], EncoderDtype::BFloat16)
                .expect("bfloat16 is written in one pass")
                .is_err());
        }
        assert!(matches!(
            processor.preprocess_wire(&[], EncoderDtype::Float32),
            Some(Err(TransformError::EmptyBatch))
        ));
        let image = lcg_rgb_image(64, 48, 10);
        assert!(processor
            .preprocess_wire(&[&image], EncoderDtype::Uint8)
            .is_none());
        // Channels of their own mean and std leave the float path to serve.
        let per_channel = configured(serde_json::json!({
            "image_mean": [0.0, 0.5, 1.0],
            "image_std": [1.0, 0.5, 0.25]
        }));
        assert!(per_channel.preprocess(&[&image]).is_ok());
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            assert!(
                per_channel.preprocess_wire(&[&image], dtype).is_none(),
                "{dtype}"
            );
        }
    }

    #[test]
    fn a_config_whose_sizes_pass_usize_is_refused_when_the_processor_is_made() {
        for config in [
            // The patch features and the token pixels.
            serde_json::json!({"encoder_patch_size": 1u64 << 33, "tile_size": 1u64 << 33}),
            // The token pixels of the bound, and the thumbnail's patches.
            serde_json::json!({"max_image_tokens": u64::MAX / 2}),
            serde_json::json!({"downsample_factor": 1u64 << 40}),
            // One tile fits; the tiles of one image do not.
            serde_json::json!({"max_image_tokens": 450_000_000_000_000u64, "max_tiles": 100}),
        ] {
            let read: PreProcessorConfig = serde_json::from_value(config.clone()).unwrap();
            assert!(Lfm2VlProcessor::from_config(&read).is_err(), "{config}");
        }
        // The largest of these that one image's tiles still fit is made.
        configured(serde_json::json!({"max_image_tokens": 450_000_000_000_000u64, "max_tiles": 2}));
    }

    /// The batch's elements, and the wire's bytes of them, are checked sums
    /// and products: the refusal names the overflow, where a wrapped size
    /// would be refused by the allocator, or served, instead.
    #[test]
    fn a_batch_whose_tiles_pass_usize_is_refused_by_both_paths() {
        // One tile of 1.8e15 padded patches of 768 elements: a processor
        // whose image tiles fit, sixteen of whose tiles' elements do not.
        let processor = configured(serde_json::json!({
            "max_image_tokens": 450_000_000_000_000u64,
            "max_tiles": 2
        }));
        let overflows = |result: Result<PreprocessedEncoderInputs, TransformError>| {
            matches!(
                result,
                Err(TransformError::ReserveRefused(reason)) if reason.contains("overflows usize")
            )
        };
        let image = lcg_rgb_image(40, 30, 11);
        let batch = vec![&image; 16];
        assert!(overflows(processor.preprocess(&batch)));
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            let wire = processor
                .preprocess_wire(&batch, dtype)
                .expect("a float dtype is written in one pass");
            assert!(overflows(wire), "{dtype}");
        }
        // The elements of four such tiles fit; their float32 bytes do not.
        let wire = processor
            .preprocess_wire(&batch[..4], EncoderDtype::Float32)
            .expect("float32 is written in one pass");
        assert!(overflows(wire));
    }
}
