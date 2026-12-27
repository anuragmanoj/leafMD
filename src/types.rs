use std::fmt;

/// Maximum permitted total element count (`width * height * channels`).
pub const MAX_PIXELS: usize = 67_108_864;

/// Maximum permitted tile count per image.
pub const MAX_TILES_PER_IMAGE: usize = 16_384;

/// Minimum standard deviation threshold for safe channel normalization.
pub const NORM_EPSILON: f32 = 1e-6;

/// Per-channel histogram bin count stored in [`CalibrationStats`].
pub const HIST_BINS: usize = 256;

/// Supported image color representations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorSpace {
    Srgb,
    LinearRgb,
    Lab,
}

/// Boundary padding strategies for overlap-tile extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PadMode {
    Zero,
    Reflect,
    Clamp,
}

/// Owned contiguous pixel storage.
#[derive(Debug, Clone, PartialEq)]
pub enum PixelData {
    U8(Vec<u8>),
    F32(Vec<f32>),
}

impl PixelData {
    /// Returns the number of scalar elements in the buffer.
    pub fn len(&self) -> usize {
        match self {
            Self::U8(v) => v.len(),
            Self::F32(v) => v.len(),
        }
    }

    /// Returns `true` when the buffer contains no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the underlying `u8` slice when stored as bytes.
    pub fn as_u8(&self) -> Option<&[u8]> {
        match self {
            Self::U8(v) => Some(v.as_slice()),
            Self::F32(_) => None,
        }
    }

    /// Returns the underlying `f32` slice when stored as floats.
    pub fn as_f32(&self) -> Option<&[f32]> {
        match self {
            Self::U8(_) => None,
            Self::F32(v) => Some(v.as_slice()),
        }
    }
}

/// Validated owned contiguous image buffer.
///
/// Fields are private so callers must construct buffers through validated constructors.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageBuffer {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) channels: u8,
    pub(crate) color_space: ColorSpace,
    pub(crate) data: PixelData,
}

impl ImageBuffer {
    /// Image width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Image height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Number of interleaved channels (`1`, `3`, or `4`).
    pub fn channels(&self) -> u8 {
        self.channels
    }

    /// Color space of the stored pixels.
    pub fn color_space(&self) -> ColorSpace {
        self.color_space
    }

    /// Read-only view of the underlying pixel storage.
    pub fn data(&self) -> &PixelData {
        &self.data
    }

    /// Returns the underlying `u8` slice when stored as bytes.
    pub fn as_u8(&self) -> Option<&[u8]> {
        self.data.as_u8()
    }

    /// Returns the underlying `f32` slice when stored as floats.
    pub fn as_f32(&self) -> Option<&[f32]> {
        self.data.as_f32()
    }

    /// Consumes the buffer and returns its pixel storage.
    pub fn into_data(self) -> PixelData {
        self.data
    }
}

/// Tile extraction grid and boundary padding configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileSpec {
    pub tile_w: u32,
    pub tile_h: u32,
    pub stride_x: u32,
    pub stride_y: u32,
    pub pad_mode: PadMode,
}

/// Extracted tile containing row-major `f32` pixel data.
#[derive(Debug, Clone, PartialEq)]
pub struct Tile {
    pub id: u32,
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    pub valid_w: u32,
    pub valid_h: u32,
    pub data: Vec<f32>,
}

/// Per-channel summary statistics, 256-bin histograms, and INT8 quantization parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationStats {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub hist: Vec<u32>,
    pub scale: f32,
    pub zero_point: i8,
}

impl Default for CalibrationStats {
    fn default() -> Self {
        Self {
            min: [0.0; 3],
            max: [0.0; 3],
            mean: [0.0; 3],
            std: [0.0; 3],
            hist: vec![0; HIST_BINS * 3],
            scale: 1.0,
            zero_point: 0,
        }
    }
}

/// Error variants produced by validation, preprocessing, and serialization routines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LeafMdError {
    ZeroDimension(&'static str),
    UnsupportedChannels(u8),
    DimensionOverflow,
    BufferTooLarge { got: usize, max: usize },
    LengthMismatch { expected: usize, got: usize },
    NonFiniteValue(&'static str),
    InvalidNormalization(&'static str),
    InvalidColorSpace(&'static str),
    InvalidTileSpec(&'static str),
    TooManyTiles { got: usize, max: usize },
    InvalidJson(String),
    Io(String),
}

impl fmt::Display for LeafMdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension(name) => write!(f, "{name} must be greater than zero"),
            Self::UnsupportedChannels(c) => {
                write!(f, "unsupported channel count {c}; expected 1, 3, or 4")
            }
            Self::DimensionOverflow => write!(f, "dimension multiplication overflowed"),
            Self::BufferTooLarge { got, max } => {
                write!(f, "buffer length {got} exceeds maximum {max}")
            }
            Self::LengthMismatch { expected, got } => {
                write!(f, "buffer length mismatch: expected {expected}, got {got}")
            }
            Self::NonFiniteValue(ctx) => write!(f, "non-finite float encountered in {ctx}"),
            Self::InvalidNormalization(msg) => write!(f, "invalid normalization parameter: {msg}"),
            Self::InvalidColorSpace(msg) => write!(f, "invalid color space: {msg}"),
            Self::InvalidTileSpec(msg) => write!(f, "invalid tile specification: {msg}"),
            Self::TooManyTiles { got, max } => {
                write!(f, "tile count {got} exceeds maximum {max}")
            }
            Self::InvalidJson(msg) => write!(f, "invalid JSON: {msg}"),
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

impl std::error::Error for LeafMdError {}

/// Convenience result alias used across the crate.
pub type Result<T> = std::result::Result<T, LeafMdError>;
