"""Use Python 3.11+ and set IN_PROCESS to the executable from a grand-central-perf build."""

import json
import os
import subprocess
import tomllib
import unittest
from pathlib import Path

CRATES = Path(__file__).resolve().parents[2]
BENCH = CRATES / "grand_central/benches/in_process"
CUSTOM_LOOPS = ("cache_aware", "pair_round_robin", "encode_round_robin")
CALLER_WARM = 256
COUNTER_LIMIT = 65_536


def cells():
    return tomllib.loads((CRATES / "grand_central_perf/cells.toml").read_text())


def tenant_cells():
    table = cells()
    for cell in table["cell"]:
        words = cell["args"].split()
        if "--tenants" in words:
            yield cell, dict(zip(words[::2], words[1::2], strict=True)), table["sizes"]


def mix(value):
    mask = (1 << 64) - 1
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
    return value ^ (value >> 31)


class Workloads(unittest.TestCase):
    def test_switches_are_checked_before_a_cell_can_take_over(self):
        main = BENCH.with_suffix(".rs").read_text().split("fn main() {", 1)[1]
        first_dispatch = min(main.index(f"{kind}::runs(&run)") for kind in ("pair", "encode"))
        for check in ("rebuilt::fits", "composed::fits", "admitted::met"):
            with self.subTest(check=check):
                self.assertIn(f"{check}(&run)", main[:first_dispatch])

    def test_every_run_takes_the_snapshot_before_the_first_decision(self):
        measure = BENCH.with_suffix(".rs").read_text().split("fn measure(")[1]
        setup = (BENCH / "runs/threads.rs").read_text()
        rebuild = (BENCH / "runs/rebuilt.rs").read_text()
        self.assertNotIn("|| 1, decide", rebuild)
        self.assertIn("threads::start(", measure.split("decide(mix(turn))")[0])
        self.assertIn("task.as_mut().poll(", setup)
        self.assertIn("upkeep.block_on(", setup)

    def test_rebuilds_share_list_setup_and_keep_registration_out_of_the_loop(self):
        rebuild = (BENCH / "runs/rebuilt.rs").read_text()
        main = BENCH.with_suffix(".rs").read_text().split("fn main() {", 1)[1]
        table = {cell["name"]: cell for cell in cells()["cell"]}
        for name, control in [
            ("list-new", "decide-at"),
            ("spec-validate", "list-new"),
            ("spec-apply", "spec-validate"),
        ]:
            with self.subTest(name=name):
                self.assertEqual(table[name]["control"], control)
        with self.subTest(step="document"):
            turn = rebuild.split("let decide", 1)[1].split("measure(", 1)[0]
            self.assertNotIn("document.clone()", turn)
            self.assertIn("next.generation += 1", turn)
            self.assertNotIn("next.profiles", turn)
            self.assertIn("unchanged profile", table["spec-apply"]["part"])
        with self.subTest(step="registry"):
            setup = rebuild.split("let decide", 1)[0]
            self.assertIn("set_registry(", setup)
        with self.subTest(step="list"):
            self.assertIn("published_with(workers, host.list.summary().cloned())", rebuild)
            self.assertNotIn("host.place(", rebuild)
            self.assertEqual(rebuild.count(".place("), 1)
        with self.subTest(step="catalog"):
            setup = main.split("InProcess::new(spec)", 1)[0]
            self.assertIn("catalog()", setup)
            self.assertNotIn("run.cell.validated", rebuild)
            self.assertNotIn("StageRegistry::builtin()", rebuild)

    def test_resident_work_gets_resident_token_reports_in_any_profile(self):
        cell = next(cell for cell in cells()["cell"] if cell["name"] == "score-resident-work")
        profile = json.loads(cell["args"].split("--profile ")[1])
        self.assertIn("resident-work", profile["score"][0])
        source = BENCH.with_suffix(".rs").read_text()
        reports = source.split("fn reports(", 1)[1].split("\n}", 1)[0]
        self.assertIn('"resident-work"', reports)
        self.assertIn("resident(&mut loads)", reports)

    def test_cost_terms_read_fields_the_worker_reports_vary(self):
        source = BENCH.with_suffix(".rs").read_text()
        reports = source.split("fn reports(", 1)[1].split("\n}", 1)[0]
        varied_by = {
            "load.queued": "num_waiting_reqs",
            "load.running": "num_running_reqs",
            "load.waiting_uncached_tokens": "one_rank_load(queued",
        }
        for cell in cells()["cell"]:
            if "least-cost" not in cell["args"]:
                continue
            profile = json.loads(cell["args"].split("--profile ")[1].split()[0])
            for score in profile["score"]:
                for term in score.get("least-cost", {}).get("terms", {}):
                    with self.subTest(cell=cell["name"], term=term):
                        self.assertIn(varied_by[term], reports)

    def test_tenant_runs_exclude_turns_that_leave_the_tenant_unset(self):
        threads = (BENCH / "runs/threads.rs").read_text()
        fits = threads.split("fn fits(", 1)[1].split("if run.seconds == 0", 1)[0]
        self.assertIn("waited::stated(run).is_none()", fits)

    def test_tenant_lookups_start_full_and_each_new_tenant_fits(self):
        measure = BENCH.with_suffix(".rs").read_text().split("fn measure(")[1]
        place = (BENCH / "entry/place.rs").read_text()
        for cell, flags, sizes in tenant_cells():
            with self.subTest(cell=cell["name"]):
                tenants = int(flags["--tenants"])
                self.assertEqual(flags["--upkeep-thread"], "0")
                self.assertEqual(flags["--callers"], "1")
                if cell["name"] != "tenants-new":
                    self.assertLessEqual(tenants, COUNTER_LIMIT)
                    self.assertIn("for tenant in 0..run.tenants", place)
                    self.assertIn("place::warm_tenants(", measure.split("Barrier::new")[0])
                    continue
                self.assertIn("counts", cell)
                short, long = cell["counts"]
                self.assertGreaterEqual(short + CALLER_WARM, max(4096, 8 * max(sizes)))
                self.assertLessEqual(long + CALLER_WARM, COUNTER_LIMIT)
                self.assertIn("seed % tenants", place)
                keys = [mix(turn) % tenants for turn in range(long + CALLER_WARM)]
                added = len(set(keys)) - len(set(keys[: short + CALLER_WARM]))
                self.assertEqual(added, long - short)

    def test_planted_strings_are_allocated_after_validation_and_not_while_parsing(self):
        source = BENCH.with_suffix(".rs").read_text()
        parse = source.split("fn run() -> Run {", 1)[1].split("\n}\n", 1)[0]
        main = source.split("fn main() {", 1)[1]
        first_dispatch = min(main.index(f"{kind}::runs(&run)") for kind in ("pair", "encode"))
        self.assertNotIn("plant()", parse)
        self.assertIn("plant();", main[main.index("threads::fits(&run)") : first_dispatch])

    def test_session_affinity_pinned_republishes_after_apply_and_pins_forever(self):
        source = BENCH.with_suffix(".rs").read_text()
        main = source.split("fn main() {", 1)[1]
        self.assertNotIn('"session_affinity_pinned"', main)
        self.assertIn("run.cell.seeds", main)
        seed_fn = source.split("fn seed_pinned_sessions(", 1)[1].split("\n}\n", 1)[0]
        self.assertIn("mut host: Host", seed_fn)
        after_apply = seed_fn.split(".apply(", 1)[1]
        republish = "published_with(workers, host.list.summary().cloned())"
        self.assertIn(republish, after_apply)
        self.assertIn("SessionExpiry::Never", after_apply)
        self.assertLess(after_apply.index(republish), after_apply.index(".place("))
        seed_spec = source.split("fn session_affinity_seed(", 1)[1].split("\n}\n", 1)[0]
        self.assertIn("ttl_s = u32::MAX", seed_spec)

    def test_least_load_unread_publishes_with_workers_and_seeds_within_lead_window(self):
        source = BENCH.with_suffix(".rs").read_text()
        main = source.split("fn main() {", 1)[1]
        self.assertNotIn('"least_load_unread"', main)
        self.assertIn("run.cell.unread", main)
        unread_setup = main.split("if run.cell.unread {", 1)[1].split("} else {", 1)[0]
        self.assertIn("seed_unread_sends(engine, &workers, seed_at)", unread_setup)
        self.assertIn("publish_with_workers(&workers, &loads)", unread_setup)
        self.assertIn("has_unread_for_model(MODEL)", unread_setup)
        self.assertIn("unread_table()", unread_setup)
        self.assertIn("seed_at > sampled_at && seed_at <= row_hi", unread_setup)
        wait_call = "thread::sleep((hi + Duration::from_millis(1)).saturating_duration_since(Instant::now()))"
        post_wait = "Instant::now() > hi"
        self.assertIn(wait_call, unread_setup)
        self.assertIn(post_wait, unread_setup)
        self.assertLess(unread_setup.index(wait_call), unread_setup.index(post_wait))
        unread_fn = source.split("fn unread_reports(", 1)[1].split("\n}\n", 1)[0]
        self.assertIn("LoadReportSource::Events", unread_fn)
        self.assertIn("prefill_pending_tokens", unread_fn)

    def test_bare_best_draw_exception_requires_draw_from_workers(self):
        measure = BENCH.with_suffix(".rs").read_text().split("fn measure(", 1)[1]
        draws = measure.split("let draws =", 1)[1].split("let check_list =", 1)[0]
        bare_best = draws.rsplit("||", 2)[1]
        self.assertIn("run.workers >= DRAW_FROM", bare_best)
        self.assertIn('matches!(&profile.pick, PickSpec::Name(n) if n == "best")', bare_best)
        self.assertNotIn("profile.pick.name()", bare_best)


@unittest.skipUnless("IN_PROCESS" in os.environ, "requires the in_process benchmark")
class InProcess(unittest.TestCase):
    def bench(self, *args):
        defaults = []
        for flag, value in [("--workers", "8"), ("--upkeep-thread", "0")]:
            if flag not in args:
                defaults.extend([flag, value])
        if "--seconds" not in args and "--decisions" not in args:
            defaults.extend(["--decisions", "2"])
        return subprocess.run(
            [os.environ["IN_PROCESS"], *defaults, *args],
            capture_output=True,
            text=True,
            timeout=60,
        )

    def refuses(self, switch, value, *args):
        run = self.bench(switch, value, *args)
        self.assertNotEqual(run.returncode, 0, run.stdout)
        self.assertIn(switch, run.stderr)
        self.assertNotIn("decisions=", run.stdout)

    def test_clock_runs_state_tenants_for_both_limits_and_queues(self):
        for flag, value in [("--limit", "tenant"), ("--admission", "enforced-queue")]:
            with self.subTest(mode=value):
                args = "--cell power_of_two --entry place --tenants 100000 --seconds 1"
                run = self.bench(*args.split(), flag, value)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertIn("seconds=1", run.stdout.split())
                self.assertIn("tenants=100000", run.stdout.split())

    def test_counted_tenant_cells_report_their_population_and_length(self):
        for cell, flags, sizes in tenant_cells():
            for count in cell.get("counts", [2]):
                with self.subTest(cell=cell["name"], count=count):
                    line = cell["args"].replace("{workers}", str(min(sizes)))
                    run = self.bench(*line.replace("{count}", str(count)).split())
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertRegex(
                        run.stdout,
                        r"publications=\d+ conversions=\d+ "
                        r"warmup_conversions=\d+ allocations_per_decision=",
                    )
                    self.assertIn(f"tenants={flags['--tenants']}", run.stdout.split())
                    self.assertIn(f"decisions={count}", run.stdout.split())

    def test_insertion_runs_must_get_past_warmup_and_fit_the_limit(self):
        cell, flags, _ = next(row for row in tenant_cells() if row[0]["name"] == "tenants-new")
        short, long = cell["counts"]
        for workers, turns, callers in [
            (8, 100, 1),
            (4096, short, 1),
            (8, COUNTER_LIMIT - CALLER_WARM + 1, 1),
            (8, long, 2),
        ]:
            with self.subTest(workers=workers, turns=turns, callers=callers):
                args = f"--cell power_of_two --limit tenant --entry place --workers {workers}"
                args += f" --decisions {turns} --callers {callers}"
                self.refuses("--tenants", flags["--tenants"], *args.split())

    def test_only_composed_takes_profile_switches_even_before_the_cell_name(self):
        for switch, value in [
            ("--profile", '{"pick":"random"}'),
            ("--keep-all", "16"),
            ("--constant", "1"),
            ("--plain-stages", "1"),
            ("--keep-all", "0"),
            ("--constant", "0"),
            ("--plain-stages", "0"),
        ]:
            with self.subTest(switch=switch, value=value):
                for name in ("power_of_two", *CUSTOM_LOOPS):
                    self.refuses(switch, value, "--cell", name)
                profile = [] if switch == "--profile" else ["--profile", '{"pick":"best"}']
                run = self.bench(switch, value, "--cell", "composed", *profile)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertIn(f"{switch[2:].replace('-', '_')}={value}", run.stdout)

    def test_rebuild_requires_one_caller_that_runs_the_counted_turn(self):
        for mode in ("validate", "apply", "list"):
            for switch, value in [
                ("--entry", "place"),
                *(("--cell", name) for name in CUSTOM_LOOPS),
                ("--callers", "2"),
                ("--seconds", "1"),
                ("--lists", "2"),
                ("--engines", "2"),
                ("--admission", "held"),
                ("--limit", "tenant"),
            ]:
                with self.subTest(mode=mode, switch=switch, value=value):
                    self.refuses("--rebuild", mode, switch, value)
            for args in [
                ["--cell", "power_of_two"],
                ["--cell", "host_scorer"],
                ["--cell", "composed", "--profile", '{"pick":"best"}', "--constant", "1"],
            ]:
                with self.subTest(mode=mode, args=args):
                    run = self.bench(*args, "--rebuild", mode)
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertIn(f"rebuild={mode}", run.stdout.split())
                    self.assertIn("decisions=2", run.stdout.split())
                    self.assertNotIn("conversions=", run.stdout)

    def test_tenant_limit_requires_requests_that_charge_their_tenant(self):
        for by in ("tenant", "both"):
            args = ["--entry", "place", "--limit", by, "--admission", "enforced"]
            for value in ("0", "1", "2", "3"):
                with self.subTest(limit=by, put_out=value):
                    line = [*args, "--put-out", value]
                    if value in ("2", "3"):
                        self.refuses("--tenants", "1000", *line)
                    else:
                        run = self.bench("--tenants", "1000", *line)
                        self.assertEqual(run.returncode, 0, run.stderr)
                        self.assertIn("tenants=1000", run.stdout.split())
            for extra in [
                ["--limit-elsewhere", "1"],
                ["--admission", "elsewhere"],
                ["--limit-mode", "refused"],
            ]:
                with self.subTest(limit=by, extra=extra):
                    self.refuses("--tenants", "1000", "--entry", "place", "--limit", by, *extra)

    def test_every_switch_and_limit_a_run_names_is_met_by_each_timed_turn(self):
        place = "--cell power_of_two --entry place"
        estimated = "--cell pair_round_robin_by_estimate --entry place"
        elsewhere = "--limit admission --limit-elsewhere 1"
        refused = [
            ("--put-out", "2", "--cell cache_aware --entry place --admission enforced"),
            ("--put-out", "3", "--cell pair_round_robin --entry place --admission enforced"),
            ("--admission", "enforced-turn", "--cell cache_aware --entry place"),
            ("--limit", "tenant", "--cell host_scorer --entry place_text --limit-mode refused"),
            ("--limit", "tenant", "--cell power_of_two --entry place_text"),
            ("--limit", "both", "--cell power_of_two --entry place_handed"),
            ("--limit", "tenant", "--cell power_of_two --entry place_by"),
            ("--limit", "tenant", "--cell power_of_two --entry decide_at"),
            ("--limit", "tenant", "--cell pair_round_robin --entry place"),
            ("--limit", "tenant", f"{place} --admission enforced-turn"),
            ("--limit", "admission", estimated),
            ("--labels", "2", f"{estimated} {elsewhere}"),
            ("--labels", "2", "--cell encode_round_robin_by_size --entry place"),
            ("--labels", "2", "--cell power_of_two_by_tenant --entry place --admission elsewhere"),
            ("--shadow", "twin", f"{estimated} {elsewhere}"),
            ("--canary", "50", "--cell power_of_two_by_tenant --entry place"),
            ("--canary", "50", "--cell encode_round_robin --entry place"),
            ("--canary", "50", f"{place} --shadow other"),
            ("--admission", "held", "--cell cache_aware_by_size --entry place"),
            ("--limit", "admission", "--cell power_of_two_by_size_beside_a_ring --entry place"),
            ("--admission", "enforced", "--cell power_of_two_by_tenant --entry place"),
        ]
        for switch, value, line in refused:
            with self.subTest(switch=switch, value=value, line=line):
                self.refuses(switch, value, *line.split())
        for line in [
            f"{place} --admission enforced --put-out 2",
            "--cell cache_aware --entry place --admission enforced --put-out 1",
            f"{place} --limit tenant --limit-mode refused",
            "--cell host_scorer --entry place --limit tenant",
            "--cell power_of_two --entry place_text --limit admission",
            "--cell pair_round_robin --entry place --limit admission",
            "--cell power_of_two_by_size --entry place --limit admission",
            "--cell power_of_two_by_size --entry place --admission enforced",
            "--cell power_of_two_by_tenant --entry place --admission elsewhere",
            f"--cell power_of_two_by_tenant --entry place {elsewhere}",
            f"--cell power_of_two_by_tenant --entry place {elsewhere} --limit-mode refused",
            f"{estimated} {elsewhere}",
            f"--cell power_of_two_by_size --entry place {elsewhere} --labels 2",
            "--cell power_of_two_by_tenant --entry place --labels 2 --labels-at 0",
            "--cell pair_round_robin --entry place --labels 2",
            "--cell encode_round_robin --entry place --labels 2",
            "--cell power_of_two_by_size --canary 50",
            "--cell pair_round_robin --canary 50",
            "--cell pair_round_robin --entry place --shadow twin",
            "--cell power_of_two_by_tenant --shadow other",
        ]:
            with self.subTest(line=line):
                run = self.bench(*line.split())
                self.assertEqual(run.returncode, 0, run.stderr)

    def test_conversions_count_every_reused_list(self):
        for line, expected in [
            ("--cell least_load --lists 1", 1),
            ("--cell least_load --lists 2", 2),
            ("--cell round_robin --lists 2", 0),
            ("--cell pair_least_load", 2),
            ("--cell encode_least_load", 3),
        ]:
            with self.subTest(line=line):
                run = self.bench(*line.split())
                self.assertEqual(run.returncode, 0, run.stderr)
                words = run.stdout.split()
                self.assertIn("decisions=2", words)
                self.assertIn(f"warmup_conversions={expected}", words)
                self.assertIn("conversions=0", words)

    def test_two_runs_of_a_drawing_cell_make_the_same_allocator_calls(self):
        plain = next(cell for cell in cells()["cell"] if cell["name"] == "plain")
        # At 10,000 decisions the rate's four decimals are the count itself.
        line = plain["args"].replace("{workers}", "64").replace("{count}", "10000")
        rates = set()
        for _ in range(8):
            run = self.bench(*line.split())
            self.assertEqual(run.returncode, 0, run.stderr)
            rates.update(w for w in run.stdout.split() if w.startswith("allocations_per_decision="))
        self.assertEqual(len(rates), 1, rates)

    def test_refusals_before_a_pick_can_leave_the_list_partly_read(self):
        for limit, workers, mode, converted in [
            ("admission", 8, "enforce", 0),
            ("admission", 8, "refused", 0),
            ("both", 512, "refused", 0),
            ("tenant", 4096, "refused", 0),
            ("no-tenant", 8, "refused", 0),
        ]:
            with self.subTest(limit=limit, workers=workers, mode=mode):
                args = f"--cell power_of_two --entry place --workers {workers}"
                run = self.bench(*args.split(), "--limit", limit, "--limit-mode", mode)
                self.assertEqual(run.returncode, 0, run.stderr)
                words = run.stdout.split()
                self.assertIn("decisions=2", words)
                self.assertIn(f"warmup_conversions={converted}", words)
                self.assertIn("conversions=0", words)
                self.assertIn(f"limit_mode={mode}", words)

    def test_composed_drawing_pickers_with_loads_do_not_require_warmup_conversion(self):
        for workers, profile, extra, converted in [
            ("64", '{"score":["least-load"],"pick":"random"}', (), 0),
            ("64", '{"score":["least-load"],"pick":"passthrough"}', (), 0),
            ("64", '{"score":["least-load"],"pick":"round-robin"}', (), 0),
            ("64", '{"score":["least-load"],"pick":{"best":{"sample":4}}}', (), 0),
            (
                "8",
                '{"filter":["healthy","not-overloaded"],"score":["least-load"],"pick":{"best":{"sample":16}}}',
                (),
                1,
            ),
            (
                "32",
                '{"pick":{"best":{"sample":16}}}',
                ("--other-models", "1", "--other-profile", "least_load"),
                1,
            ),
            (
                "33",
                '{"pick":{"best":{"sample":16}}}',
                ("--other-models", "1", "--other-profile", "least_load"),
                0,
            ),
            ("64", '{"score":["least-load"],"pick":"best"}', (), 1),
            (
                "15",
                '{"pick":"best"}',
                ("--other-models", "1", "--other-profile", "least_load"),
                1,
            ),
            (
                "16",
                '{"pick":"best"}',
                ("--other-models", "1", "--other-profile", "least_load"),
                0,
            ),
            (
                "64",
                '{"pick":"best"}',
                ("--other-models", "1", "--other-profile", "least_load"),
                0,
            ),
        ]:
            with self.subTest(workers=workers, profile=profile, extra=extra):
                run = self.bench(
                    "--cell",
                    "composed",
                    "--workers",
                    workers,
                    "--profile",
                    profile,
                    *extra,
                )
                self.assertEqual(run.returncode, 0, run.stderr)
                words = run.stdout.split()
                self.assertIn(f"warmup_conversions={converted}", words)
                self.assertIn("conversions=0", words)

    def test_only_turns_that_read_a_refusal_block_can_request_one(self):
        refused = "--limit admission --limit-mode refused"
        elsewhere = f"{refused} --limit-elsewhere 1"
        for block in ("lent", "written"):
            for cell, switches in [
                ("power_of_two_by_tenant", elsewhere),
                ("power_of_two", f"--admission held {elsewhere}"),
                ("power_of_two", f"--admission elsewhere {refused}"),
                ("power_of_two", "--limit both --limit-mode refused --limit-elsewhere 1"),
                ("power_of_two", "--limit no-tenant --limit-mode refused"),
                ("power_of_two", "--limit admission --limit-mode enforce"),
            ]:
                with self.subTest(block=block, cell=cell, switches=switches):
                    args = f"--cell {cell} --entry place {switches}"
                    self.refuses("--refusal-block", block, *args.split())
            for switches in [
                refused,
                "--limit tenant --limit-mode refused",
                "--limit both --limit-mode refused",
                "--admission enforced-issue",
                "--admission enforced-full",
            ]:
                with self.subTest(block=block, switches=switches):
                    args = f"--cell power_of_two --entry place --refusal-block {block}"
                    run = self.bench(*args.split(), *switches.split())
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertIn(f"refusal_block={block}", run.stdout.split())

    def test_clock_and_tenant_runs_also_require_the_standard_loop(self):
        for name in CUSTOM_LOOPS:
            with self.subTest(cell=name):
                self.refuses("--seconds", "1", "--cell", name)
                self.refuses(
                    "--tenants", "1", "--entry", "place", "--limit", "tenant", "--cell", name
                )

    def test_planted_strings_leave_a_counted_run_as_it_is_and_a_clock_run_refuses_them(self):
        for name in ("power_of_two", *CUSTOM_LOOPS):
            with self.subTest(cell=name):
                run = self.bench("--planted", "13", "--cell", name)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertIn("planted=13", run.stdout.split())
                self.assertIn("decisions=2", run.stdout.split())
        self.refuses("--planted", "13", "--cell", "power_of_two", "--seconds", "1")
        cleared = self.bench(
            "--planted", "13", "--planted", "0", "--cell", "power_of_two", "--seconds", "1"
        )
        self.assertEqual(cleared.returncode, 0, cleared.stderr)
        self.assertIn("seconds=1", cleared.stdout.split())
        self.assertFalse(any(word.startswith("planted=") for word in cleared.stdout.split()))

    def test_pair_decode_later_rejects_unexercised_switches(self):
        for switch, value, extra in [
            ("--admission", "held", ""),
            ("--limit", "admission", ""),
            ("--publish-ms", "10", "--upkeep-thread 1"),
            ("--hosts", "2", ""),
            ("--engines", "2", ""),
            ("--no-capacity", "half", ""),
        ]:
            with self.subTest(switch=switch, value=value):
                self.refuses(switch, value, "--cell", "pair_decode_later", *extra.split())
        run = self.bench("--cell", "pair_decode_later")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("entry=decide_decode", run.stdout.split())

    def test_pair_capacity_and_room_shares_run_and_reject_out_of_range_or_conflicting_flags(self):
        for share in ("none", "one-in-eight", "half", "all-but-one", "all"):
            for line in [
                f"--cell pair_round_robin --entry place --live-gates 1 --no-capacity {share}",
                f"--cell pair_power_of_two --entry place --live-gates 1 --refused-set 1 --no-capacity {share}",
                f"--cell pair_power_of_two --entry place --live-gates 1 --refused-set 1 --no-room {share}",
                f"--cell pair_round_robin --entry decide_at --live-gates 1 --no-capacity {share}",
                f"--cell pair_power_of_two --entry decide_at --no-room {share}",
                f"--cell pair_power_of_two --entry decide_at --no-capacity {share}",
            ]:
                with self.subTest(share=share, line=line):
                    run = self.bench(*line.split())
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertIn("decisions=2", run.stdout.split())
        for switch, value, line in [
            ("--no-capacity", "9", "--cell pair_round_robin --entry place --live-gates 1"),
            ("--no-room", "9", "--cell pair_power_of_two --entry place --live-gates 1"),
            ("--no-capacity", "half", "--cell power_of_two --entry place"),
            (
                "--no-capacity",
                "half",
                "--cell pair_round_robin --entry place --refused limit",
            ),
            (
                "--no-room",
                "all",
                "--cell pair_power_of_two --entry place --refused limit",
            ),
            (
                "--no-room",
                "1",
                "--cell pair_power_of_two --entry place --refused limit",
            ),
            (
                "--live-gates",
                "1",
                "--cell pair_round_robin --entry place --refused limit",
            ),
            (
                "--no-capacity",
                "1",
                "--cell pair_round_robin --entry place_held",
            ),
            (
                "--no-capacity",
                "all-but-one",
                "--cell pair_round_robin --entry place_but_first",
            ),
            (
                "--no-capacity",
                "all-but-one",
                "--cell pair_round_robin --entry place_but_first_kept",
            ),
            (
                "--no-capacity",
                "half",
                "--cell pair_round_robin --entry place_but_first --labels 4",
            ),
            (
                "--no-capacity",
                "half",
                "--cell pair_round_robin_on_runtime --entry place_but_first --labels 3",
            ),
            (
                "--no-capacity",
                "all",
                "--cell pair_power_of_two --entry place --live-gates 1 --refused-set 1 --flips 1",
            ),
        ]:
            with self.subTest(switch=switch, value=value, line=line):
                self.refuses(switch, value, *line.split())

    def test_prepared_takes_a_conversation_cell_and_the_runs_decisions_at_the_least(self):
        for name in ("power_of_two", "pair_round_robin", "encode_round_robin"):
            with self.subTest(cell=name):
                self.refuses("--prepared", "60", "--cell", name)
        self.refuses("--prepared", "1", "--cell", "cache_aware")

    def test_a_count_past_the_token_ids_is_refused_before_a_caller_starts(self):
        # The bench is built with no overflow checks: a count that wrapped would pass,
        # and the caller that then stops alone leaves the run waiting for it.
        for switch in ("--prepared", "--decisions", "--callers"):
            with self.subTest(switch=switch):
                self.refuses(switch, str(2**64 - 1), "--cell", "cache_aware")

    def test_runs_of_two_lengths_prepare_the_same_conversations_under_one_prepared(self):
        # A caller's 256 untimed turns and the 60 prepared, at 17 turns a conversation: 19.
        # With no `--prepared`, a run of 2 decisions prepares its own 258 turns: 16.
        for name in ("cache_aware", "cache_aware_held", "pair_cache_aware_conversations"):
            for switches, length, built in [
                # The bench reads switches in order, so each order catches its own slip:
                # `--decisions` first, a raise to the prepared count where `--prepared` is read;
                # `--prepared` first, a check made there against the default 1,000,000.
                ("--decisions 2 --prepared 60", 2, 19),
                ("--prepared 60 --decisions 2", 2, 19),
                ("--decisions 60 --prepared 60", 60, 19),
                ("--decisions 2", 2, 16),
            ]:
                with self.subTest(cell=name, switches=switches):
                    run = self.bench("--cell", name, *switches.split())
                    self.assertEqual(run.returncode, 0, run.stderr)
                    counts = ("decisions=", "conversations=", "indexed=")
                    index = [f"indexed={built}"] if name == "cache_aware_held" else []
                    self.assertEqual(
                        [word for word in run.stdout.split() if word.startswith(counts)],
                        [f"decisions={length}", f"conversations={built}", *index],
                    )

    def test_a_cell_runs_at_the_sizes_it_states_and_is_refused_one_past_them(self):
        table = cells()
        stated = [
            (cell, cell[key], past)
            for cell in table["cell"]
            for key, past in [("smallest_size", -1), ("largest_size", 1)]
            if key in cell
        ]
        self.assertTrue(stated)
        for cell, bound, past in stated:
            short = cell.get("counts", table["counts"])[0]
            for size in (bound, bound + past):
                with self.subTest(cell=cell["name"], size=size):
                    line = cell["args"].replace("{workers}", str(size))
                    run = self.bench(*line.replace("{count}", str(short)).split())
                    if size == bound:
                        self.assertEqual(run.returncode, 0, run.stderr)
                        self.assertIn(f"decisions={short}", run.stdout.split())
                    else:
                        self.assertNotEqual(run.returncode, 0, run.stdout)
                        self.assertNotIn("decisions=", run.stdout)

    def test_session_affinity_pinned_scores_seeded_pins_and_refuses_new_keys(self):
        run = self.bench("--cell", "session_affinity_pinned", "--entry", "place_keyed")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("decisions=2", run.stdout.split())
        self.assertIn("entry=place_keyed", run.stdout.split())
        self.refuses(
            "--new-keys", "1", "--cell", "session_affinity_pinned", "--entry", "place_keyed"
        )

    def test_least_load_unread_runs_stating_fleet_and_refuses_incompatible_switches(self):
        run = self.bench("--cell", "least_load_unread", "--entry", "place")
        self.assertEqual(run.returncode, 0, run.stderr)
        words = run.stdout.split()
        self.assertIn("cell=least_load_unread", words)
        self.assertIn("decisions=2", words)
        self.assertIn("warmup_conversions=1", words)
        self.assertIn("conversions=0", words)
        self.assertIn("entry=place", words)
        for switch, value in [
            ("--unready", "1"),
            ("--labels", "2"),
            ("--window", "1"),
            ("--overloaded", "1"),
            ("--rebuild", "list"),
            ("--engines", "2"),
            ("--admission", "held"),
            ("--limit", "tenant"),
        ]:
            with self.subTest(switch=switch, value=value):
                self.refuses(switch, value, "--cell", "least_load_unread", "--entry", "place")


if __name__ == "__main__":
    unittest.main()
