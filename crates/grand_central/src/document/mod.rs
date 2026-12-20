//! The policy document: its schema and validator, where a request's routing key
//! comes from, the calls an operator makes on a document in force, and the
//! document a gateway's routing settings mean.
//!
//! A Rust caller outside this crate writes no literal of a record a policy
//! document states: the records gain fields, and a pattern of one ends with
//! `..`. No record a document states says so in its own doc, because that doc
//! is the record's description in the published schema. How such a caller
//! comes to twenty of them:
//!
//! - Ten have no start: [`ResidentWorkParams`], [`LeastCostParams`],
//!   [`BestParams`], [`BestWithTemperatureParams`], [`HasRoomParams`],
//!   [`Bounds`], [`HeaderMatch`], [`SessionsSpec`], [`CanarySpec`] and
//!   [`SignalSpec`]. Code outside this crate builds none: it deserializes
//!   one, or takes one in a spec the crate made. A [`Bounds`] of a caller's
//!   own type needs that type's read. A start comes the day a caller needs
//!   one.
//! - Eight start from their `Default`, and the caller assigns what it states
//!   otherwise: [`IndexSpec`], [`BucketParams`], [`CostMargin`], [`Match`],
//!   [`OverloadSpec`], [`KeySourceSpec`], [`HasCapacityParams`] and
//!   [`BindingSpec`].
//! - Two start from a call that takes the one field a document must write:
//!   [`ProfileSpec::of`] and [`RoutingKeySpec::of`].

use std::{collections::BTreeMap, fmt, sync::Arc};

use serde::de::{
    self, DeserializeSeed, Deserializer, EnumAccess, MapAccess, SeqAccess, VariantAccess, Visitor,
};

use self::spec::HashDepths;
use crate::load::signals::SignalColumn;

pub(crate) mod applied;
#[cfg(feature = "operator")]
pub mod operator;
pub(crate) mod routing_settings;
pub(crate) mod spec;

pub use applied::AppliedSpec;
pub use routing_settings::{
    ConnectionModeSetting, LeftOut, LoadMetricSetting, ModeSettings, PolicySettings,
    RoutingKeyOverrideSettings, RoutingSettings, RoutingSettingsError,
};
pub use spec::{
    routing_key::{strip_lineage, DerivedKey, DerivedKeys, KeySource, KeySources, ISSUED_SESSION},
    AcrossRanks, Admission, AdmissionLoadLimit, AdmissionMode, AdmissionQueue, AdmissionRateLimit,
    AdmissionScheduler, AffinitySource, Assignment, BestParams, BestWithTemperatureParams,
    BindingSpec, BoundedLoadParams, Bounds, BucketParams, CanarySpec, Capacity,
    ConsistentHashParams, CostMargin, DecodePick, Digest, ExplainSpec, FilterSpec, FilterStage,
    HasCapacityParams, HasRoomParams, HeaderMatch, IndexKind, IndexSpec, KeySourceSpec,
    KvPressureParams, LeastCostParams, LeastLoadParams, LoadLimitMetric, Match, NamedPlugin, Needs,
    OverloadSpec, OverloadSwitch, OverloadWord, OverloadWordDiffers, Override, Pairing,
    PdPairPlanSpec, PickSpec, PickStage, PlanName, PlansSpec, PluginFailure, PolicySpec,
    PrefixAffinityParams, PrioritySpec, ProfileNames, ProfileSpec, QueueOrder, QueuePreemptible,
    RateLimitBy, Recovery, RefusalSpec, ResidentWorkParams, RoutingKeySpec, RulePlaced, ScoreSpec,
    ScoreStage, SessionsSpec, ShadowSpec, ShedWordDiffers, SignalSpec, SpecError, SpillParams,
    TenantSpec, Unreported, ViewListPositions, ViewLists, ViewSpec, WarmupSliceParams, Weight,
    API_VERSION, DENIED_HEADERS, FILTERS, KEY_BYTES, MANUAL_SESSION_HEADER, MAX_ADMISSIONS,
    MAX_BLOCK_HASHES, MAX_ENGINES, MAX_HEADERS, MAX_LABELS, MAX_SIGNALS, MAX_ZONES,
    OVERLOAD_WAITING_REQUESTS, PICKERS, PRESETS, SCORERS,
};

type Build<T> = (T, HashDepths, Arc<[SignalColumn]>);

enum BuildFor<'a, T> {
    Validation,
    Application(&'a mut NamedBuilds<T>),
    Override,
}

/// An override that affects validation must be installed from that same
/// build. A declined name stays declined even if the host changes its mind.
struct NamedBuilds<T> {
    checked: BTreeMap<(usize, String), Option<Box<Build<T>>>>,
}

impl<T> NamedBuilds<T> {
    fn new() -> Self {
        Self {
            checked: BTreeMap::new(),
        }
    }

    fn check(&mut self, at: usize, name: &str, result: Option<Build<T>>) -> bool {
        let accepted = result.is_some();
        self.checked.insert((at, name.into()), result.map(Box::new));
        accepted
    }

    #[cfg(feature = "in-process")]
    fn take(
        &mut self,
        at: usize,
        name: &str,
        build: impl FnOnce() -> Option<Build<T>>,
    ) -> Option<Build<T>> {
        match self.checked.remove(&(at, name.into())) {
            Some(checked) => Some(*checked?),
            None => build(),
        }
    }
}

/// Refuses a sequence where a struct's map is required, delegating every
/// other serde shape unchanged while keeping nested reads under the same rule.
pub(crate) struct MapStructs<D>(pub(crate) D);

struct Wrap<T>(T);

macro_rules! forward_de {
    ($($method:ident($($arg:ident: $ty:ty),*);)+) => {
        $(
            fn $method<V: Visitor<'de>>(self, $($arg: $ty,)* v: V) -> Result<V::Value, D::Error> {
                self.0.$method($($arg,)* Wrap(v))
            }
        )+
    };
}

impl<'de, D: Deserializer<'de>> Deserializer<'de> for MapStructs<D> {
    type Error = D::Error;

    forward_de! {
        deserialize_any(); deserialize_bool(); deserialize_i8(); deserialize_i16();
        deserialize_i32(); deserialize_i64(); deserialize_i128(); deserialize_u8();
        deserialize_u16(); deserialize_u32(); deserialize_u64(); deserialize_u128();
        deserialize_f32(); deserialize_f64(); deserialize_char(); deserialize_str();
        deserialize_string(); deserialize_bytes(); deserialize_byte_buf(); deserialize_option();
        deserialize_unit(); deserialize_unit_struct(n: &'static str);
        deserialize_newtype_struct(n: &'static str); deserialize_seq();
        deserialize_tuple(l: usize); deserialize_tuple_struct(n: &'static str, l: usize);
        deserialize_map(); deserialize_enum(n: &'static str, vs: &'static [&'static str]);
        deserialize_identifier(); deserialize_ignored_any();
    }

    fn deserialize_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        _fields: &'static [&'static str],
        v: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_map(Wrap(v))
    }

    fn is_human_readable(&self) -> bool {
        self.0.is_human_readable()
    }
}

macro_rules! forward_visit {
    ($($method:ident($($arg:ident: $ty:ty),*);)+) => {
        $(
            fn $method<E: de::Error>(self, $($arg: $ty),*) -> Result<V::Value, E> {
                self.0.$method($($arg),*)
            }
        )+
    };
}

impl<'de, V: Visitor<'de>> Visitor<'de> for Wrap<V> {
    type Value = V::Value;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.expecting(f)
    }

    forward_visit! {
        visit_bool(v: bool); visit_i8(v: i8); visit_i16(v: i16); visit_i32(v: i32);
        visit_i64(v: i64); visit_i128(v: i128); visit_u8(v: u8); visit_u16(v: u16);
        visit_u32(v: u32); visit_u64(v: u64); visit_u128(v: u128); visit_f32(v: f32);
        visit_f64(v: f64); visit_char(v: char); visit_str(v: &str); visit_borrowed_str(v: &'de str);
        visit_string(v: String); visit_bytes(v: &[u8]); visit_borrowed_bytes(v: &'de [u8]);
        visit_byte_buf(v: Vec<u8>); visit_none(); visit_unit();
    }

    fn visit_some<D: Deserializer<'de>>(self, de: D) -> Result<Self::Value, D::Error> {
        self.0.visit_some(MapStructs(de))
    }

    fn visit_newtype_struct<D: Deserializer<'de>>(self, de: D) -> Result<Self::Value, D::Error> {
        self.0.visit_newtype_struct(MapStructs(de))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
        self.0.visit_seq(Wrap(seq))
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
        self.0.visit_map(Wrap(map))
    }

    fn visit_enum<A: EnumAccess<'de>>(self, data: A) -> Result<Self::Value, A::Error> {
        self.0.visit_enum(Wrap(data))
    }
}

impl<'de, T: DeserializeSeed<'de>> DeserializeSeed<'de> for Wrap<T> {
    type Value = T::Value;

    fn deserialize<D: Deserializer<'de>>(self, de: D) -> Result<T::Value, D::Error> {
        self.0.deserialize(MapStructs(de))
    }
}

impl<'de, A: SeqAccess<'de>> SeqAccess<'de> for Wrap<A> {
    type Error = A::Error;

    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, A::Error> {
        self.0.next_element_seed(Wrap(seed))
    }

    fn size_hint(&self) -> Option<usize> {
        self.0.size_hint()
    }
}

impl<'de, A: MapAccess<'de>> MapAccess<'de> for Wrap<A> {
    type Error = A::Error;

    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, A::Error> {
        self.0.next_key_seed(Wrap(seed))
    }

    fn next_value_seed<V: DeserializeSeed<'de>>(&mut self, seed: V) -> Result<V::Value, A::Error> {
        self.0.next_value_seed(Wrap(seed))
    }

    fn size_hint(&self) -> Option<usize> {
        self.0.size_hint()
    }
}

impl<'de, A: EnumAccess<'de>> EnumAccess<'de> for Wrap<A> {
    type Error = A::Error;
    type Variant = Wrap<A::Variant>;

    fn variant_seed<V: DeserializeSeed<'de>>(
        self,
        seed: V,
    ) -> Result<(V::Value, Self::Variant), A::Error> {
        self.0
            .variant_seed(Wrap(seed))
            .map(|(v, var)| (v, Wrap(var)))
    }
}

impl<'de, A: VariantAccess<'de>> VariantAccess<'de> for Wrap<A> {
    type Error = A::Error;

    fn unit_variant(self) -> Result<(), A::Error> {
        self.0.unit_variant()
    }

    fn newtype_variant_seed<T: DeserializeSeed<'de>>(self, seed: T) -> Result<T::Value, A::Error> {
        self.0.newtype_variant_seed(Wrap(seed))
    }

    fn tuple_variant<V: Visitor<'de>>(self, len: usize, v: V) -> Result<V::Value, A::Error> {
        self.0.tuple_variant(len, Wrap(v))
    }

    fn struct_variant<V: Visitor<'de>>(
        self,
        fields: &'static [&'static str],
        v: V,
    ) -> Result<V::Value, A::Error> {
        self.0.struct_variant(fields, Wrap(v))
    }
}
