use super::RefusedPlaces;

#[path = "../../../benches/in_process/refused_places.rs"]
mod bitmap;

pub(crate) use bitmap::RefusedSet;
