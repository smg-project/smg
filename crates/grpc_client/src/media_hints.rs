use crate::vllm_proto::MediaRef;

/// `detail` is one of `"low"`, `"high"`, `"auto"`, `"default"`; the bounds are the pipeline's that
/// applies them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MediaItemHints {
    pub max_long_side_pixel: Option<u32>,
    pub fps: Option<f64>,
    pub detail: Option<String>,
}

impl MediaItemHints {
    pub fn has_sizing_hints(&self) -> bool {
        self.max_long_side_pixel.is_some() || self.fps.is_some()
    }

    pub fn has_detail(&self) -> bool {
        self.detail.is_some()
    }

    pub fn is_set(&self) -> bool {
        self.has_sizing_hints() || self.has_detail()
    }
}

impl MediaRef {
    pub fn item_hints(&self) -> MediaItemHints {
        MediaItemHints {
            max_long_side_pixel: self.max_long_side_pixel,
            fps: self.fps,
            detail: self.detail.clone(),
        }
    }

    pub fn set_item_hints(&mut self, hints: MediaItemHints) {
        self.max_long_side_pixel = hints.max_long_side_pixel;
        self.fps = hints.fps;
        self.detail = hints.detail;
    }

    /// Only a worker that advertises `GetServerInfoResponse.mm_item_hints` may take a sizing or
    /// sampling hint.
    pub fn has_sizing_hints(&self) -> bool {
        self.max_long_side_pixel.is_some() || self.fps.is_some()
    }

    /// Whether this reference carries a per-item `detail` hint, which only a
    /// worker that advertises `GetServerInfoResponse.mm_item_detail` may take.
    pub fn has_item_detail(&self) -> bool {
        self.detail.is_some()
    }

    pub fn has_item_hints(&self) -> bool {
        self.has_sizing_hints() || self.has_item_detail()
    }
}

#[cfg(test)]
mod tests {
    use super::{MediaItemHints, MediaRef};

    #[test]
    fn a_reference_carries_the_hints_put_on_it() {
        let mut reference = MediaRef::default();
        assert!(!reference.has_item_hints());
        assert!(!reference.has_sizing_hints());
        assert!(!reference.has_item_detail());
        for (hints, sizing, detail) in [
            (
                MediaItemHints {
                    max_long_side_pixel: Some(504),
                    fps: None,
                    detail: None,
                },
                true,
                false,
            ),
            (
                MediaItemHints {
                    max_long_side_pixel: None,
                    fps: Some(2.0),
                    detail: None,
                },
                true,
                false,
            ),
            (
                MediaItemHints {
                    max_long_side_pixel: None,
                    fps: None,
                    detail: Some("low".to_string()),
                },
                false,
                true,
            ),
            (
                MediaItemHints {
                    max_long_side_pixel: Some(504),
                    fps: None,
                    detail: Some("high".to_string()),
                },
                true,
                true,
            ),
        ] {
            reference.set_item_hints(hints.clone());
            assert_eq!(reference.item_hints(), hints);
            assert!(reference.has_item_hints());
            assert_eq!(reference.has_sizing_hints(), sizing);
            assert_eq!(reference.has_item_detail(), detail);
        }
        reference.set_item_hints(MediaItemHints::default());
        assert!(!reference.has_item_hints());
        assert!(!reference.has_sizing_hints());
        assert!(!reference.has_item_detail());
    }
}
