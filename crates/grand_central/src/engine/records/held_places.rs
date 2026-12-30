use std::{ops::Deref, sync::Arc};

#[derive(Debug)]
pub(crate) enum HeldPlaces<'l> {
    Own(Vec<u32>),
    Lent(&'l [u32]),
    Shared(Arc<[u32]>),
}

impl Deref for HeldPlaces<'_> {
    type Target = [u32];

    fn deref(&self) -> &[u32] {
        match self {
            Self::Own(places) => places,
            Self::Lent(places) => places,
            Self::Shared(places) => places,
        }
    }
}

impl From<Vec<u32>> for HeldPlaces<'_> {
    fn from(places: Vec<u32>) -> Self {
        Self::Own(places)
    }
}
