use std::sync::Arc;

use super::*;
use crate::middleware::scheduler::Class;

#[test]
fn test_pack_unpack_round_trip() {
    let samples: [[u16; 4]; 6] = [
        [0, 0, 0, 0],
        [1, 2, 3, 4],
        [u16::MAX, 0, u16::MAX, 0],
        [0, u16::MAX, 0, u16::MAX],
        [10_000, 20_000, 30_000, 40_000],
        [u16::MAX; 4],
    ];
    for s in samples {
        assert_eq!(unpack(pack(s)), s);
    }
}

#[test]
fn test_slots_available_to_subtracts_higher_class_reservation() {
    let counts = [0, 0, 0, 0];
    let reserved = [0, 0, 0, 32];
    assert_eq!(slots_available_to(counts, reserved, 128, Class::Bulk), 96);
    assert_eq!(
        slots_available_to(counts, reserved, 128, Class::System),
        128
    );
}

#[test]
fn test_slots_available_to_ignores_same_class_reservation() {
    let counts = [0, 0, 0, 0];
    let reserved = [32, 0, 0, 0];
    assert_eq!(slots_available_to(counts, reserved, 128, Class::Bulk), 128);
}

#[test]
fn test_slots_available_to_consumed_reservation_releases_headroom() {
    let counts = [0, 0, 0, 32];
    let reserved = [0, 0, 0, 32];
    assert_eq!(slots_available_to(counts, reserved, 128, Class::Bulk), 96);
}

#[test]
fn test_slots_available_to_returns_zero_when_used_meets_capacity() {
    let counts = [10, 10, 10, 10];
    let reserved = [0, 0, 0, 0];
    assert_eq!(slots_available_to(counts, reserved, 40, Class::Default), 0);
}

#[test]
fn test_try_acquire_increments_lane_then_release_decrements() {
    let pool = SlotPool::new(8, [0, 0, 0, 0]);
    assert!(pool.try_acquire(Class::Default));
    assert_eq!(pool.inflight(Class::Default), 1);
    pool.release(Class::Default);
    assert_eq!(pool.inflight(Class::Default), 0);
}

#[test]
fn test_try_acquire_respects_higher_class_reservation() {
    let pool = SlotPool::new(4, [0, 0, 0, 2]);
    assert!(pool.try_acquire(Class::Bulk));
    assert!(pool.try_acquire(Class::Bulk));
    assert!(
        !pool.try_acquire(Class::Bulk),
        "Bulk must not consume System's reservation"
    );
    assert!(pool.try_acquire(Class::System));
    assert!(pool.try_acquire(Class::System));
    assert!(!pool.try_acquire(Class::System), "now truly full");
}

#[test]
fn test_try_acquire_returns_false_when_full_without_spinning() {
    let pool = SlotPool::new(1, [0, 0, 0, 0]);
    assert!(pool.try_acquire(Class::Default));
    assert!(!pool.try_acquire(Class::Default));
}

#[test]
fn test_try_acquire_ignoring_reservations_bypasses_guard() {
    let pool = SlotPool::new(4, [0, 0, 0, 4]);
    assert!(!pool.try_acquire(Class::Bulk), "guarded acquire is blocked");
    assert!(
        pool.try_acquire_ignoring_reservations(Class::Bulk),
        "starvation-override path bypasses the reservation guard"
    );
}

#[test]
fn test_try_acquire_honors_live_capacity_shrink() {
    let pool = SlotPool::new(100, [0, 0, 0, 0]);
    for _ in 0..50 {
        assert!(pool.try_acquire(Class::Default));
    }
    pool.set_capacity(40); // used_total (50) > new capacity (40)
    assert!(
        !pool.try_acquire(Class::Default),
        "must refuse against the new (lower) capacity"
    );
}

#[test]
fn test_try_acquire_ignoring_reservations_honors_live_capacity_shrink() {
    let pool = SlotPool::new(100, [0, 0, 0, 0]);
    for _ in 0..50 {
        assert!(pool.try_acquire_ignoring_reservations(Class::Bulk));
    }
    pool.set_capacity(40);
    assert!(
        !pool.try_acquire_ignoring_reservations(Class::Bulk),
        "starvation-override acquire must also honor the new capacity"
    );
}

#[test]
fn test_release_saturates_at_zero() {
    // Defensive: an extra release shouldn't underflow the lane.
    let pool = SlotPool::new(1, [0, 0, 0, 0]);
    pool.release(Class::Default);
    assert_eq!(pool.inflight(Class::Default), 0);
}

#[test]
fn test_concurrent_admission_admits_exactly_capacity() {
    use std::thread;

    let pool = Arc::new(SlotPool::new(64, [0, 0, 0, 0]));
    let handles: Vec<_> = (0..200)
        .map(|_| {
            let pool = pool.clone();
            thread::spawn(move || pool.try_acquire(Class::Default))
        })
        .collect();
    let successes = handles
        .into_iter()
        .filter_map(|h| h.join().ok())
        .filter(|admitted| *admitted)
        .count();
    assert_eq!(successes, 64);
    assert_eq!(pool.inflight(Class::Default), 64);
}
