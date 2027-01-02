use mock_worker::{engine::KvCacheGroup, kv_zmq::Wire};

use super::fleet::{
    block_prefix_with_tail, conversation_prompt, filler_prompt, Fleet, FleetConfig, PromptSpec,
    RegretStats, BLOCK_SIZE,
};

const SALTS: [Option<&str>; 4] = [None, Some("tenant-a"), Some("tenant-b"), Some("tenant-c")];

fn multiturn_wave_requests(
    wire: Wire,
    conv_range: std::ops::Range<u32>,
    turn: usize,
) -> Vec<PromptSpec> {
    // 3 system prompts x 4 salts = 12 distinct (system, salt) pairs, so waves 0 and 1 spread
    // across all 6 workers on both wires while wave 2 reuses wave 0's shared system prompts.
    conv_range
        .map(|conv| {
            let system_id = conv % 3;
            let salt = SALTS[(conv as usize) % SALTS.len()];
            let lora = (wire == Wire::Vllm && conv % 3 == 1).then_some((11, "adapter-a"));
            PromptSpec::new(conversation_prompt(system_id, 3, conv, turn, 2), lora, salt)
        })
        .collect()
}

#[tokio::test(start_paused = true)]
async fn steady_multiturn_workload_achieves_zero_oracle_regret_on_both_wires() {
    for wire in [Wire::Vllm, Wire::Sglang] {
        let mut fleet = Fleet::start(
            wire,
            FleetConfig {
                workers: 6,
                capacity_blocks: 20,
                ..FleetConfig::default()
            },
        )
        .await;
        let mut stats = RegretStats::default();
        let mut turn1_probes = Vec::new();

        // Three waves of 6 conversations (18 conversations x 5 turns = 90 requests) fill all 6
        // workers past capacity_blocks so later turns exercise LRU eviction and post-eviction
        // fallback to surviving shared prefixes.
        for wave in 0..3u32 {
            let start = wave * 6;
            let turn1 = multiturn_wave_requests(wire, start..start + 6, 1);
            let decisions = fleet.route_and_serve_wave(&turn1, &mut stats).await;
            if wave == 0 {
                let mut distinct: Vec<usize> = decisions.iter().map(|d| d.routed_worker).collect();
                distinct.sort_unstable();
                distinct.dedup();
                assert_eq!(
                    distinct.len(),
                    6,
                    "first cold wave must spread across all 6 workers ({wire:?})"
                );
            }
            turn1_probes.extend(turn1);

            for turn in 2..=5 {
                let followups = multiturn_wave_requests(wire, start..start + 6, turn);
                for req in &followups {
                    fleet.route_and_serve(req, &mut stats).await;
                }
            }
        }

        // Re-probe early conversations after capacity-driven evictions: every probe still achieves
        // exact oracle hit rate even where the original worker evicted part or all of the prefix.
        let mut evicted_observed = 0usize;
        let mut post_evict_shared_hits = 0usize;
        for req in &turn1_probes[..6] {
            let best_remaining = fleet
                .ground_truth_scores(req)
                .into_iter()
                .max()
                .unwrap_or(0);
            if best_remaining < req.full_blocks() {
                evicted_observed += 1;
            }
            let dec = fleet.route_and_serve(req, &mut stats).await;
            if dec.routed_cached_blocks > 0 {
                post_evict_shared_hits += 1;
            }
        }

        assert_eq!(fleet.live.learned_block_size(), Some(BLOCK_SIZE));
        assert_eq!(stats.requests, 96);
        assert_eq!(stats.total_prompt_blocks, 840);
        assert_eq!(stats.total_oracle_cached_blocks, 612);
        assert_eq!(stats.total_routed_cached_blocks, 612);
        assert_eq!(stats.total_regret_blocks, 0, "{wire:?} had non-zero regret");
        assert_eq!(stats.nonzero_regret_requests, 0);
        assert_eq!(
            evicted_observed, 6,
            "every wave-0 turn-1 prefix must experience physical LRU eviction ({wire:?})"
        );
        assert_eq!(
            post_evict_shared_hits, 6,
            "every post-eviction probe must hit the surviving shared system prompt ({wire:?})"
        );
        assert_eq!(stats.discriminative_requests, 84);
        assert_eq!(
            stats.hit_winners.len(),
            6,
            "expected cache-hit winners across all 6 workers, got {:?} ({wire:?})",
            stats.hit_winners
        );
        assert!(
            stats.true_hit_ratio() >= 0.70,
            "expected >= 70% prefix hit ratio, got {:.3} ({wire:?})",
            stats.true_hit_ratio()
        );
        assert!((stats.true_hit_ratio() - stats.oracle_hit_ratio()).abs() < f64::EPSILON);

        fleet.shutdown().await;
    }
}

#[tokio::test(start_paused = true)]
async fn lora_and_cache_salt_namespaces_achieve_zero_regret_without_cross_tenant_bleed() {
    // vLLM carries both lora_name and cache_salt; place the same token sequence under four
    // distinct partitions on four different workers so any dropped namespace causes regret > 0.
    let vllm_namespaces = [
        (None, None),
        (Some((1i64, "adapter-alpha")), None),
        (None, Some("tenant-1")),
        (Some((1i64, "adapter-alpha")), Some("tenant-1")),
    ];
    let mut fleet = Fleet::start(
        Wire::Vllm,
        FleetConfig {
            workers: 4,
            capacity_blocks: 20,
            ..FleetConfig::default()
        },
    )
    .await;
    let shared_turn1 = conversation_prompt(0, 4, 0, 1, 2);
    for (worker, &(lora, salt)) in vllm_namespaces.iter().enumerate() {
        let req = PromptSpec::new(shared_turn1.clone(), lora, salt);
        fleet.serve_on_worker(worker, &req).await;
    }

    let mut stats = RegretStats::default();
    for turn in 2..=5 {
        let tokens = conversation_prompt(0, 4, 0, turn, 2);
        for (expected_worker, &(lora, salt)) in vllm_namespaces.iter().enumerate() {
            let req = PromptSpec::new(tokens.clone(), lora, salt);
            let decision = fleet.route_and_serve(&req, &mut stats).await;
            assert_eq!(
                decision.routed_worker, expected_worker,
                "vLLM namespace ({lora:?}, {salt:?}) turn {turn} routed to wrong worker"
            );
            assert!(decision.routed_cached_blocks >= 6);
        }
    }

    // Evict worker 2 (tenant-1) with unrelated unsalted filler and verify isolation: tenant-1 drops
    // to 0 while base, adapter-alpha, and adapter-alpha+tenant-1 stay pinned on their workers.
    for filler_id in 0..5u32 {
        let filler = PromptSpec::new(filler_prompt(filler_id, 5), None, None);
        fleet.serve_on_worker(2, &filler).await;
    }
    let post_evict_tokens = conversation_prompt(0, 4, 0, 6, 2);
    for (worker, &(lora, salt)) in vllm_namespaces.iter().enumerate() {
        let req = PromptSpec::new(post_evict_tokens.clone(), lora, salt);
        let decision = fleet.probe_exact(&fleet.live, &req);
        if worker == 2 {
            assert_eq!(decision.oracle_best_cached_blocks, 0);
        } else {
            assert_eq!(decision.routed_worker, worker);
            assert!(decision.routed_cached_blocks >= 6);
        }
    }
    assert_eq!(stats.total_regret_blocks, 0);
    fleet.shutdown().await;

    // SGLang carries cache_salt on the wire; verify four distinct salts on four workers.
    let mut sglang = Fleet::start(
        Wire::Sglang,
        FleetConfig {
            workers: 4,
            capacity_blocks: 20,
            ..FleetConfig::default()
        },
    )
    .await;
    for (worker, &salt) in SALTS.iter().enumerate() {
        let req = PromptSpec::new(shared_turn1.clone(), None, salt);
        sglang.serve_on_worker(worker, &req).await;
    }
    let mut sglang_stats = RegretStats::default();
    for turn in 2..=5 {
        let tokens = conversation_prompt(0, 4, 0, turn, 2);
        for (expected_worker, &salt) in SALTS.iter().enumerate() {
            let req = PromptSpec::new(tokens.clone(), None, salt);
            let decision = sglang.route_and_serve(&req, &mut sglang_stats).await;
            assert_eq!(
                decision.routed_worker, expected_worker,
                "SGLang salt {salt:?} turn {turn} routed to wrong worker"
            );
            assert!(decision.routed_cached_blocks >= 6);
        }
    }
    assert_eq!(sglang_stats.total_regret_blocks, 0);
    sglang.shutdown().await;
}

#[tokio::test(start_paused = true)]
async fn post_eviction_routing_switches_away_from_stale_workers_with_zero_regret() {
    for wire in [Wire::Vllm, Wire::Sglang] {
        let mut fleet = Fleet::start(
            wire,
            FleetConfig {
                workers: 4,
                capacity_blocks: 12,
                ..FleetConfig::default()
            },
        )
        .await;
        let mut stats = RegretStats::default();

        // Rotate four eviction waves: deep holds 6 blocks, shallow holds 4 blocks of the same
        // prefix; evicting deep must immediately swing routing to shallow with regret == 0.
        for wave in 0..4usize {
            let deep = wave % 4;
            let shallow = (wave + 1) % 4;
            let full = conversation_prompt(wave as u32, 4, wave as u32, 1, 2);
            let deep_req = PromptSpec::new(full.clone(), None, None);
            let shallow_req = PromptSpec::new(
                block_prefix_with_tail(&full[..4 * BLOCK_SIZE], wave as u32),
                None,
                None,
            );
            let probe = PromptSpec::new(
                conversation_prompt(wave as u32, 4, wave as u32, 2, 2),
                None,
                None,
            );

            fleet.serve_on_worker(deep, &deep_req).await;
            fleet.serve_on_worker(shallow, &shallow_req).await;

            let before = fleet.probe_exact(&fleet.live, &probe);
            assert_eq!(before.routed_worker, deep);
            assert_eq!(before.routed_cached_blocks, 6);
            stats.record(&probe, &before);

            for k in 0..3u32 {
                let filler = PromptSpec::new(filler_prompt(wave as u32 * 10 + k, 5), None, None);
                fleet.serve_on_worker(deep, &filler).await;
            }
            assert_eq!(
                fleet.nodes[deep].ground_truth_overlap(&probe),
                0,
                "deep worker must have evicted the prefix ({wire:?})"
            );
            assert_eq!(fleet.nodes[shallow].ground_truth_overlap(&probe), 4);

            let after = fleet.route_and_serve(&probe, &mut stats).await;
            assert_eq!(after.routed_worker, shallow);
            assert_eq!(after.routed_cached_blocks, 4);
            assert_eq!(after.regret, 0);
        }

        assert_eq!(stats.total_regret_blocks, 0);
        fleet.shutdown().await;
    }
}

#[tokio::test(start_paused = true)]
async fn live_and_snapshot_joined_gateways_route_with_exact_parity_and_zero_regret() {
    for wire in [Wire::Vllm, Wire::Sglang] {
        let mut fleet = Fleet::start(
            wire,
            FleetConfig {
                workers: 6,
                capacity_blocks: 20,
                history_batches: 4,
                ..FleetConfig::default()
            },
        )
        .await;
        let mut live_stats = RegretStats::default();

        // Serve 10 batches per worker (60 requests) so every relay's 4-batch history rolls and
        // a newly joining gateway must rebuild via kv_state snapshot replay.
        for wave in 0..2u32 {
            let start = wave * 6;
            let turn1 = multiturn_wave_requests(wire, start..start + 6, 1);
            fleet.route_and_serve_wave(&turn1, &mut live_stats).await;
            for turn in 2..=5 {
                for req in &multiturn_wave_requests(wire, start..start + 6, turn) {
                    fleet.route_and_serve(req, &mut live_stats).await;
                }
            }
        }
        assert_eq!(live_stats.total_regret_blocks, 0);

        let snapshot_gw = fleet.join_snapshot_gateway().await;
        for (idx, node) in fleet.nodes.iter().enumerate() {
            assert_eq!(
                node.relay_counts().served_snapshots,
                1,
                "worker {idx} must serve a kv_state snapshot ({wire:?})"
            );
        }
        assert_eq!(snapshot_gw.learned_block_size(), Some(BLOCK_SIZE));
        assert_eq!(
            snapshot_gw.learned_block_size(),
            fleet.live.learned_block_size()
        );

        // Probe active conversations, evicted early turns, alternate namespaces, and cold prompts.
        let mut probes = Vec::new();
        for conv in 0..12u32 {
            let system_id = conv % 3;
            let salt = SALTS[(conv as usize) % SALTS.len()];
            let lora = (wire == Wire::Vllm && conv % 3 == 1).then_some((11, "adapter-a"));
            probes.push(PromptSpec::new(
                conversation_prompt(system_id, 3, conv, 6, 2),
                lora,
                salt,
            ));
            probes.push(PromptSpec::new(
                conversation_prompt(system_id, 3, conv, 2, 2),
                lora,
                salt,
            ));
        }
        for cold_id in 0..6u32 {
            probes.push(PromptSpec::new(filler_prompt(500 + cold_id, 4), None, None));
        }

        let mut snap_stats = RegretStats::default();
        for probe in &probes {
            let live_scores = fleet.live.predicted_scores(probe);
            let snap_scores = snapshot_gw.predicted_scores(probe);
            assert_eq!(
                snap_scores, live_scores,
                "snapshot predicted scores diverged from live gateway ({wire:?})"
            );
            let live_dec = fleet.probe_exact(&fleet.live, probe);
            let snap_dec = fleet.probe_exact(&snapshot_gw, probe);
            assert_eq!(snap_dec.routed_cached_blocks, live_dec.routed_cached_blocks);
            assert_eq!(
                snap_dec.predicted_routed_blocks,
                live_dec.predicted_routed_blocks
            );
            let best = live_scores.iter().copied().max().unwrap_or(0);
            let unique_winner = live_scores.iter().filter(|&&s| s == best).count() == 1;
            if unique_winner {
                assert_eq!(snap_dec.routed_worker, live_dec.routed_worker);
            }
            snap_stats.record(probe, &snap_dec);
        }
        assert_eq!(snap_stats.total_regret_blocks, 0);
        assert!(snap_stats.total_oracle_cached_blocks > 0);

        // Advance both gateways through post-snapshot live events and evictions; parity holds.
        let wave0_probes: Vec<PromptSpec> = (0..6u32)
            .map(|conv| {
                let system_id = conv % 3;
                let salt = SALTS[(conv as usize) % SALTS.len()];
                let lora = (wire == Wire::Vllm && conv % 3 == 1).then_some((11, "adapter-a"));
                PromptSpec::new(conversation_prompt(system_id, 3, conv, 6, 2), lora, salt)
            })
            .collect();
        for probe in &wave0_probes {
            let live_before = fleet.probe_exact(&fleet.live, probe);
            let snap_before = fleet.probe_exact(&snapshot_gw, probe);
            assert_eq!(live_before.routed_cached_blocks, 6);
            assert_eq!(snap_before.routed_cached_blocks, 6);
        }
        for conv in 6..12u32 {
            let system_id = conv % 3;
            let salt = SALTS[(conv as usize) % SALTS.len()];
            let lora = (wire == Wire::Vllm && conv % 3 == 1).then_some((11, "adapter-a"));
            let req = PromptSpec::new(conversation_prompt(system_id, 3, conv, 6, 2), lora, salt);
            let live_dec = fleet.route_and_serve(&req, &mut live_stats).await;
            snapshot_gw
                .settle_worker(&fleet.nodes[live_dec.routed_worker])
                .await;
            let probe_next =
                PromptSpec::new(conversation_prompt(system_id, 3, conv, 7, 2), lora, salt);
            assert_eq!(
                snapshot_gw.predicted_scores(&probe_next),
                fleet.live.predicted_scores(&probe_next)
            );
            fleet.probe_exact(&snapshot_gw, &probe_next);
        }
        // Re-probe wave-0 conversations whose tail blocks were evicted by turn 6: both gateways
        // must agree with ground truth that overlap dropped from 6 blocks down to 4.
        for probe in &wave0_probes {
            assert_eq!(
                snapshot_gw.predicted_scores(probe),
                fleet.live.predicted_scores(probe),
                "post-eviction snapshot predicted scores diverged from live ({wire:?})"
            );
            let live_after = fleet.probe_exact(&fleet.live, probe);
            let snap_after = fleet.probe_exact(&snapshot_gw, probe);
            assert_eq!(live_after.routed_cached_blocks, 4);
            assert_eq!(snap_after.routed_cached_blocks, 4);
            assert_eq!(snap_after.routed_worker, live_after.routed_worker);
        }

        snapshot_gw.assert_removal_frees_all(&fleet.nodes).await;
        fleet.shutdown().await;
    }
}

#[tokio::test(start_paused = true)]
async fn fault_drop_gap_and_reconnect_recover_to_zero_regret() {
    for wire in [Wire::Vllm, Wire::Sglang] {
        let mut fleet = Fleet::start(
            wire,
            FleetConfig {
                workers: 4,
                capacity_blocks: 16,
                history_batches: 4,
                ..FleetConfig::default()
            },
        )
        .await;

        let base_prompts: Vec<PromptSpec> = (0..4u32)
            .map(|w| PromptSpec::new(conversation_prompt(w, 3, w, 1, 1), None, SALTS[w as usize]))
            .collect();
        for (w, req) in base_prompts.iter().enumerate() {
            fleet.serve_on_worker(w, req).await;
        }
        // Push every worker past history_batches=4 so later snapshot syncs are forced.
        for extra in 0..5u32 {
            for (w, &salt) in SALTS.iter().enumerate() {
                let req = PromptSpec::new(
                    conversation_prompt(w as u32, 3, w as u32, 2 + extra as usize, 1),
                    None,
                    salt,
                );
                fleet.serve_on_worker(w, &req).await;
            }
        }

        // Arc A: paginated drop + gap replay on worker 0 recovers cleanly to zero regret.
        fleet.nodes[0].engine.fault_replay_page_cap(Some(2));
        fleet.nodes[0].engine.fault_drop(4);
        fleet.nodes[0].hold_replay();
        for k in 0..5u32 {
            let req = PromptSpec::new(filler_prompt(100 + k, 4), None, SALTS[0]);
            fleet.nodes[0].serve(&req).await;
        }
        fleet.nodes[0].replay_asked().await;
        fleet.nodes[0].release_replay();
        fleet.nodes[0]
            .relay_counted("gap recovered", |c| c.gap_batches_recovered, 4)
            .await;
        fleet.live.settle_worker(&fleet.nodes[0]).await;
        assert_eq!(fleet.nodes[0].relay_counts().gap_batches_lost, 0);
        for (w, &salt) in SALTS.iter().enumerate() {
            let w = w as u32;
            let probe = PromptSpec::new(conversation_prompt(w, 3, w, 7, 1), None, salt);
            fleet.probe_exact(&fleet.live, &probe);
        }
        // Verify positive cache-hit routing from replayed Stored events across both replay pages
        // (filler 101 from page 1 retains 3 blocks; filler 103 from page 2 retains all 4 blocks).
        for (filler_id, want_blocks) in [(101u32, 3u32), (103, 4)] {
            let probe = PromptSpec::new(filler_prompt(filler_id, 4), None, SALTS[0]);
            let dec = fleet.probe_exact(&fleet.live, &probe);
            assert_eq!(dec.routed_worker, 0);
            assert_eq!(dec.routed_cached_blocks, want_blocks);
        }

        // Arc B: relay stop + outage evictions + relay restart reconnects and returns to regret 0.
        fleet.nodes[2].stop_relay().await;
        for k in 0..4u32 {
            let req = PromptSpec::new(filler_prompt(200 + k, 4), None, SALTS[2]);
            fleet.nodes[2].serve(&req).await;
        }
        let post_outage_prefix =
            PromptSpec::new(conversation_prompt(2, 4, 22, 1, 2), None, SALTS[2]);
        fleet.nodes[2].serve(&post_outage_prefix).await;
        fleet.nodes[2].start_relay();
        fleet.live.settle_worker(&fleet.nodes[2]).await;
        assert_eq!(
            fleet.nodes[2].relay_counts().served_snapshots,
            1,
            "reconnecting after relay restart must sync from a snapshot ({wire:?})"
        );
        let post_outage_probe =
            PromptSpec::new(conversation_prompt(2, 4, 22, 2, 2), None, SALTS[2]);
        let reconnect_dec = fleet.probe_exact(&fleet.live, &post_outage_probe);
        assert_eq!(reconnect_dec.routed_worker, 2);
        assert_eq!(reconnect_dec.routed_cached_blocks, 6);

        // Arc C: permanent unreplayable drop on worker 1 degrades the rank and leaves stale
        // phantom blocks that cause transient routing regret; clear + snapshot restores regret 0.
        let shared = conversation_prompt(9, 4, 90, 1, 2);
        let deep_req = PromptSpec::new(shared.clone(), None, None);
        let shallow_req = PromptSpec::new(
            block_prefix_with_tail(&shared[..4 * BLOCK_SIZE], 9),
            None,
            None,
        );
        fleet.serve_on_worker(1, &deep_req).await;
        // Fill remaining 10 of 16 capacity blocks so deep_req sits at the LRU eviction head.
        let age_filler = PromptSpec::new(filler_prompt(290, 10), None, None);
        fleet.serve_on_worker(1, &age_filler).await;
        fleet.serve_on_worker(3, &shallow_req).await;

        fleet.nodes[1].engine.fault_drop_unreplayable(2);
        fleet.nodes[1].hold_replay();
        for (k, blocks) in [(0u32, 6usize), (1, 6), (2, 2)] {
            let filler = PromptSpec::new(filler_prompt(300 + k, blocks), None, None);
            fleet.nodes[1].serve(&filler).await;
        }
        fleet.nodes[1].replay_asked().await;
        fleet.nodes[1].release_replay();
        fleet.nodes[1]
            .relay_counted("permanent gap given up", |c| c.gap_batches_lost, 2)
            .await;
        fleet.live.settle_worker(&fleet.nodes[1]).await;
        assert!(fleet.live.is_degraded(&fleet.nodes[1].url));

        let stale_probe = PromptSpec::new(conversation_prompt(9, 4, 90, 2, 2), None, None);
        assert_eq!(fleet.nodes[1].ground_truth_overlap(&stale_probe), 0);
        assert_eq!(fleet.nodes[3].ground_truth_overlap(&stale_probe), 4);
        let degraded_dec = fleet.probe_gateway(&fleet.live, &stale_probe);
        assert_eq!(
            degraded_dec.routed_worker, 1,
            "stale phantom blocks on worker 1 should misroute before recovery ({wire:?})"
        );
        assert_eq!(
            degraded_dec.regret, 4,
            "lost evictions on worker 1 must cause exact 4-block transient regret ({wire:?})"
        );

        // Clear worker 1 and verify the live gateway's regret returns to 0 immediately on
        // AllBlocksCleared, then join a fresh snapshot-synced gateway to clear degraded state too.
        fleet.nodes[1].engine.reset();
        let fresh_w1 = PromptSpec::new(conversation_prompt(1, 3, 11, 1, 2), None, SALTS[1]);
        fleet.serve_on_worker(1, &fresh_w1).await;
        let fresh_probe = PromptSpec::new(conversation_prompt(1, 3, 11, 2, 2), None, SALTS[1]);
        let live_repaired = fleet.probe_exact(&fleet.live, &stale_probe);
        assert_eq!(live_repaired.routed_worker, 3);
        assert_eq!(live_repaired.routed_cached_blocks, 4);
        let live_fresh = fleet.probe_exact(&fleet.live, &fresh_probe);
        assert_eq!(live_fresh.routed_worker, 1);
        assert_eq!(live_fresh.routed_cached_blocks, 5);

        let snapshots_before: Vec<u64> = fleet
            .nodes
            .iter()
            .map(|node| node.relay_counts().served_snapshots)
            .collect();
        let recovered_gw = fleet.join_snapshot_gateway().await;
        for (idx, node) in fleet.nodes.iter().enumerate() {
            assert_eq!(
                node.relay_counts().served_snapshots,
                snapshots_before[idx] + 1,
                "worker {idx} must sync from a kv_state snapshot on recovery ({wire:?})"
            );
            assert!(
                !recovered_gw.is_degraded(&node.url),
                "worker {} still degraded after recovery ({wire:?})",
                node.url
            );
        }
        assert_eq!(recovered_gw.learned_block_size(), Some(BLOCK_SIZE));
        let repaired_dec = fleet.probe_exact(&recovered_gw, &stale_probe);
        assert_eq!(repaired_dec.routed_worker, 3);
        assert_eq!(repaired_dec.routed_cached_blocks, 4);
        let fresh_dec = fleet.probe_exact(&recovered_gw, &fresh_probe);
        assert_eq!(fresh_dec.routed_worker, 1);
        assert_eq!(fresh_dec.routed_cached_blocks, 5);

        recovered_gw.assert_removal_frees_all(&fleet.nodes).await;
        fleet.shutdown().await;
    }
}

#[tokio::test(start_paused = true)]
async fn hybrid_sliding_window_fleet_achieves_zero_regret_live_and_after_snapshot() {
    let mut fleet = Fleet::start(
        Wire::Vllm,
        FleetConfig {
            workers: 4,
            capacity_blocks: 32,
            history_batches: 4,
            kv_cache_groups: vec![
                KvCacheGroup::full_attention(),
                KvCacheGroup {
                    kind: "sliding_window".to_owned(),
                    sliding_window: (2 * BLOCK_SIZE) as u32,
                },
            ],
            ..FleetConfig::default()
        },
    )
    .await;

    // Push all 4 workers past history_batches=4 before populating the target hybrid prefix.
    for filler_id in 0..5u32 {
        for w in 0..4usize {
            let filler =
                PromptSpec::new(filler_prompt(700 + filler_id * 4 + w as u32, 3), None, None);
            fleet.serve_on_worker(w, &filler).await;
        }
    }

    // Worker 0 holds 8 full_attention blocks (sliding window retained only on blocks [6, 7]);
    // Worker 1 holds 4 full_attention blocks (sliding window retained on blocks [2, 3]).
    let long_prompt = conversation_prompt(5, 4, 50, 2, 2);
    assert_eq!(long_prompt.len() / BLOCK_SIZE, 8);
    let long_req = PromptSpec::new(long_prompt.clone(), None, None);
    let short_req = PromptSpec::new(
        block_prefix_with_tail(&long_prompt[..4 * BLOCK_SIZE], 1),
        None,
        None,
    );
    fleet.serve_on_worker(0, &long_req).await;
    fleet.serve_on_worker(1, &short_req).await;

    // A 5-block prefix matches 5 uncapped main blocks on w0 (capped to 0 by sliding_window) vs
    // 4 blocks on w1 (retained in sliding_window [2, 3] -> physical hit = 4).
    let capped_probe = PromptSpec::new(
        block_prefix_with_tail(&long_prompt[..5 * BLOCK_SIZE], 2),
        None,
        None,
    );
    let uncapped = fleet.live.uncapped_scores(&capped_probe);
    assert!(
        uncapped[0] > uncapped[1],
        "uncapped main-attention match must favor w0 ({uncapped:?})"
    );
    let live_dec = fleet.probe_exact(&fleet.live, &capped_probe);
    assert_eq!(live_dec.routed_worker, 1);
    assert_eq!(live_dec.routed_cached_blocks, 4);

    // An 8-block continuation matches w0's full 8 blocks (sliding window retained on [6, 7]).
    let deep_probe = PromptSpec::new(conversation_prompt(5, 4, 50, 3, 2), None, None);
    let deep_dec = fleet.probe_exact(&fleet.live, &deep_probe);
    assert_eq!(deep_dec.routed_worker, 0);
    assert_eq!(deep_dec.routed_cached_blocks, 8);

    // Snapshot-joined gateway must preserve WorkerGroups capping and zero regret.
    let snapshot_gw = fleet.join_snapshot_gateway().await;
    for (idx, node) in fleet.nodes.iter().enumerate() {
        assert_eq!(
            node.relay_counts().served_snapshots,
            1,
            "hybrid worker {idx} must serve a kv_state snapshot"
        );
    }
    assert_eq!(snapshot_gw.learned_block_size(), Some(BLOCK_SIZE));
    for probe in [&capped_probe, &deep_probe] {
        assert_eq!(
            snapshot_gw.predicted_scores(probe),
            fleet.live.predicted_scores(probe)
        );
        let snap_dec = fleet.probe_exact(&snapshot_gw, probe);
        let live_d = fleet.probe_exact(&fleet.live, probe);
        assert_eq!(snap_dec.routed_worker, live_d.routed_worker);
        assert_eq!(snap_dec.routed_cached_blocks, live_d.routed_cached_blocks);
    }

    snapshot_gw.assert_removal_frees_all(&fleet.nodes).await;
    fleet.shutdown().await;
}
