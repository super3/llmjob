# Tests for bench.py's parsing and table, with no Salad calls, and for bench.sh: its helpers on their own, and the
# whole script in a dry run with every box command stubbed.
# Run: python3 -m unittest discover -s earn/tuning/salad
import importlib.util, json, os, re, shutil, signal, subprocess, sys, tempfile, unittest
from unittest import mock

# Never an exported folder: these tests write status and log files, and a lane's live ones may be there.
TMP = tempfile.mkdtemp()
os.environ["SALAD_MINE_DIR"] = TMP
HERE = os.path.dirname(os.path.abspath(__file__))


def no_network(method, url, *a, **k):
    """Every bench module here gets this as its Salad client until a test puts in a stand-in: the proxy adds
    the Salad key, so a test that reached the real client could create a group."""
    raise AssertionError(f"a test reached the network: {method} {url}")


spec = importlib.util.spec_from_file_location("bench", os.path.join(HERE, "bench.py"))
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)
b.w.http = no_network


def read(path):
    with open(path) as f:
        return f.read()


def load_bench(**env):
    """bench.py loaded afresh with these BENCH_ variables set (and every other one unset), its files in TMP
    whatever another test module set SALAD_MINE_DIR to."""
    keys = ("BENCH_SET", "BENCH_LANE", "BENCH_COMMIT", "BENCH_BASE_SHA", "BENCH_VERIFY_SECS", "BENCH_CLASSES", "BENCH_HOSTS",
            "BENCH_TAP", "BENCH_OURS_SRC", "BENCH_FOLD", "BENCH_NOFOLD", "BENCH_PART", "BENCH_TAG", "BENCH_WANT", "BENCH_WANT_ONLY",
            "BENCH_VER", "BENCH_VPOOL", "BENCH_SECS", "BENCH_PREFIX", "BENCH_SECOND", "SALAD_MINE_DIR")
    old = {k: os.environ.get(k) for k in keys}
    for k in keys:
        os.environ.pop(k, None)
    os.environ.update(env, SALAD_MINE_DIR=TMP)
    try:
        s = importlib.util.spec_from_file_location("bench_" + "_".join(env.values()), os.path.join(HERE, "bench.py"))
        m = importlib.util.module_from_spec(s)
        s.loader.exec_module(m)
        m.w.http = no_network
        return m
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

LINES = [
    "[bench] 19:40:01 card NVIDIA GeForce GTX 1080 Ti, 550.54, 250.00 W, 250.00 W, 11264 MiB, 6.1",
    "[bench] 19:42:00 ready PeakMiner 2.17.6, SRBMiner 3.7.1, ours v0.6.0",
    "[bench] 19:43:15 start peak 300s",
    "[bench] 19:43:30 sample peak t=15 hs=40000000000000 acc=0 rej=0 gpu=240,1800,70",
    "[bench] 19:48:15 sample peak t=300 hs=42500000000000 acc=3 rej=0 gpu=248,1810,74",
    "[bench] 19:48:30 sample srb t=15 hs=? acc=? rej=? gpu=0,139,40",
    "[bench] 19:48:45 exited srb t=30: unsupported GPU",
    "[bench] 19:49:00 exited ours t=15: no code for compute 6.1",
    "[bench] 19:49:10 all done",
]


class TestBench(unittest.TestCase):
    def test_row_for_prefers_the_longest_name(self):
        rows = ["GTX 1080 Ti", "GTX 1080", "GTX 1070"]
        self.assertEqual(b.row_for("NVIDIA GeForce GTX 1080 Ti", rows), "GTX 1080 Ti")
        self.assertEqual(b.row_for("NVIDIA GeForce GTX 1080", rows), "GTX 1080")
        self.assertEqual(b.row_for("NVIDIA GeForce GTX 1660 SUPER", ["GTX 1660 Super", "GTX 1660"]), "GTX 1660 Super")
        self.assertEqual(b.row_for("NVIDIA GeForce GTX 1660", ["GTX 1660 Super", "GTX 1660"]), "GTX 1660")
        self.assertIsNone(b.row_for("NVIDIA GeForce GTX 1050 Ti", rows))
        self.assertIsNone(b.row_for("NVIDIA GeForce GTX 1660 Ti", ["GTX 1660"]))   # a different card
        self.assertEqual(b.row_for("NVIDIA GeForce GTX 1660 Ti", ["GTX 1660", "GTX 1660 Ti"]), "GTX 1660 Ti")
        self.assertIsNone(b.row_for("NVIDIA GeForce GTX 1080 Ti", ["GTX 1080"]))

    def test_parse_reads_card_samples_exits_and_done(self):
        r = b.parse(LINES)
        self.assertEqual(r["card"]["name"], "NVIDIA GeForce GTX 1080 Ti")
        self.assertEqual(r["card"]["power"], "250.00 W")
        self.assertTrue(r["done"])
        self.assertEqual(b.figure(r["miners"]["peak"]), (41.25, None))      # the mean of 40.0 and 42.5
        self.assertEqual(b.figure(r["miners"]["srb"]), (None, "no rate"))
        self.assertEqual(b.figure(r["miners"].get("ours")), (None, "didn't start"))

    def test_a_rate_only_in_the_first_seconds_is_no_rate(self):
        # SRBMiner on a GTX 1660 whose PC lost the pool: 1.15 TH/s at t=15, then 0 for the rest of the run.
        m = {"samples": [{"t": 15, "th": 1.15}] + [{"t": t, "th": 0.0} for t in range(60, 301, 15)]}
        self.assertEqual(b.figure(m), (None, "no rate"))
        m = {"samples": [{"t": t, "th": 1.1 if t < 200 else 0.0} for t in range(15, 301, 15)]}
        v, why = b.figure(m)                             # most of the run had a rate: its 0s count in the mean
        self.assertIsNone(why)
        self.assertAlmostEqual(v, 1.1 * 13 / 20)

    def test_every_miner_is_the_mean_of_its_whole_run_startup_included(self):
        # The same samples give the same figure whoever the miner is: no first minute cut, no last reading.
        m = {"samples": [{"t": 15, "th": 10.0}, {"t": 60, "th": 20.0}, {"t": 75, "th": 21.0}]}
        self.assertEqual(b.figure(m), (17.0, None))
        self.assertEqual(b.late_mean(m), 20.5)          # the old rule for ours, kept beside it

    def test_a_competitor_s_last_reading_is_not_its_figure(self):
        # OneZeroMiner on an RTX 5060 (goal-nv50s): a last sample of 83.0 above its run's mean.
        ths = [0.0, 78.0, 80.0, 80.5, 80.0, 79.5, 80.0, 81.0, 80.5, 83.0]
        m = {"samples": [{"t": 15 * (i + 1), "th": th} for i, th in enumerate(ths)]}
        v, why = b.figure(m)
        self.assertIsNone(why)
        self.assertAlmostEqual(v, sum(ths) / len(ths))
        self.assertNotEqual(round(v, 1), 83.0)

    def test_no_reading_is_left_out_in_the_first_minute_and_after_the_first_rate(self):
        # A displayed 0 still counts; a missing reading doesn't.
        m = {"samples": [{"t": 15, "th": None}, {"t": 30, "th": 0.0}, {"t": 45, "th": 30.0}, {"t": 60, "th": None},
                         {"t": 75, "th": 30.0}]}
        self.assertEqual(b.whole_run(m["samples"]), [0.0, 30.0, 30.0])
        self.assertEqual(b.figure(m), (20.0, None))

    def test_a_missing_first_reading_costs_a_miner_nothing(self):
        # SRBMiner 3.9.4 on the RX 9070 XT 56664781: no reading at t=15 took its mean from 141.5 to 134.5 TH/s and
        # put ours at 102.2%.
        m = {"samples": [{"t": 15, "th": None}] + [{"t": t, "th": 142.0} for t in range(30, 301, 15)]}
        self.assertEqual(b.figure(m), (142.0, None))

    def test_a_miner_with_no_rate_after_a_minute_gets_0_for_it(self):
        m = {"samples": [{"t": 15 * i, "th": None if i < 7 else 40.0} for i in range(1, 21)]}
        self.assertEqual(b.whole_run(m["samples"]), [0.0] * 3 + [40.0] * 14)   # t=60, 75 and 90
        self.assertAlmostEqual(b.figure(m)[0], 40.0 * 14 / 17)

    def test_render_adds_each_pc_s_rates_after_the_first_minute(self):
        h = {"machine": "9318a331-xx", "power": "250.00 W", "ours": (41.0, None), "peak": (42.5, None),
             "srb": (39.0, None), "means": {"ours": 41.2, "peak": 42.0, "srb": 43.0}}
        text = b.render({"results": {"GTX 1080 Ti": [h]}})
        self.assertIn("- GTX 1080 Ti `9318a331` after the first minute: ours 41.2, PeakMiner 42.0, SRBMiner 43.0: "
                      "95.8% of SRBMiner.", text)
        for means in (None, {"ours": None, "peak": 42.0}, {"ours": 41.2, "peak": None}):
            self.assertIsNone(b.steady_note("GTX 1080 Ti", {**h, "means": means}))

    def test_render_fills_rows_in_order_and_leaves_the_rest_empty(self):
        st = {"results": {"GTX 1080 Ti": [{"machine": "9318a331-xx", "power": "250.00 W", "ours": (None, "no build"),
                                            "peak": (42.5, None), "srb": (40.1, None)}]}}
        text = b.render(st)
        self.assertIn("| GTX 1080 Ti | Salad (250 W) | 9318a331 | no build | 42.5 | 40.1 | — |", text)
        self.assertIn("| GTX 1080 Ti | Salad (— W) | — | not run | not run | not run | — |", text)
        self.assertIn("| GTX 1650 | Salad (— W, 4 GB) | — | not run | not run | not run | — |", text)
        st["results"]["GTX 1660"] = [{"machine": "abcd1234", "power": "120.00 W", "ours": (30.0, None),
                                      "peak": (40.0, None), "srb": (38.0, None)}]
        self.assertIn("| GTX 1660 | Salad (120 W, 6 GB) | abcd1234 | 30.0 | 40.0 | 38.0 | 75% |", b.render(st))
        self.assertNotIn("GTX 1660 Ti", b.render(st))     # a card no class is for shows only when it turned up
        st["results"]["GTX 1660 Ti"] = [{"machine": "741f9c56", "power": "120.00 W", "ours": (1.2, None),
                                         "peak": (1.2, None), "srb": (1.2, None)}]
        self.assertEqual(b.render(st).count("| GTX 1660 Ti |"), 1)
        st["results"]["GTX 1660 Ti"][0]["power"] = "[N/A]"
        self.assertIn("| GTX 1660 Ti | Salad (— W, 6 GB) | 741f9c56 |", b.render(st))

    def test_a_group_stopped_before_a_pc_is_started_again_every_minute(self):
        calls, now = [], [10_000]
        def http(method, url, body=None, timeout=None):
            calls.append((method, url))
            if url.endswith("/instances"):
                return 200, {"instances": []}
            if method == "GET":
                return 200, {"current_state": {"status": "stopped"}}
            return 202, None
        old = (b.w.http, b.w.now)
        b.w.http, b.w.now = http, lambda: now[0]
        try:
            bench = b.Bench()
            bench.st.update(cls=0, group="bench-x-1", created=now[0], pc_t=None, machine=None)
            bench.tick()
            self.assertIn(("POST", f"{b.w.CB}/bench-x-1/start"), calls)
            calls.clear(); now[0] += 30
            bench.tick()
            self.assertNotIn(("POST", f"{b.w.CB}/bench-x-1/start"), calls)
            calls.clear(); now[0] += 30
            bench.tick()
            self.assertIn(("POST", f"{b.w.CB}/bench-x-1/start"), calls)
        finally:
            b.w.http, b.w.now = old

    def test_a_pc_where_no_miner_gets_work_is_not_recorded(self):
        calls, now = [], [20_000]
        def http(method, url, body=None, timeout=None):
            calls.append((method, url))
            if url.endswith("/instances"):
                return 200, {"instances": [{"machine_id": "e3babbec-xx", "id": "i1", "state": "running"}]}
            if url.endswith("/log-entries"):
                return 200, {"items": []}
            return 202, None
        lines = ["[bench] 21:27:00 card NVIDIA GeForce GTX 1660, 617.42, 130.00 W, 130.00 W, 6144 MiB, 7.5"]
        for name in ("peak", "srb", "ours"):
            lines += [f"[bench] 21:30:00 sample {name} t={t} hs=0 acc=0 rej=0 gpu=22,1530,46" for t in range(15, 301, 15)]
        lines.append("[bench] 21:43:41 all done")
        old = (b.w.http, b.w.now)
        b.w.http, b.w.now = http, lambda: now[0]
        try:
            bench = b.Bench()
            cls = next(i for i, p in enumerate(b.PLAN) if p[0].startswith("GTX 1660 ("))
            bench.st.update(cls=cls, tries=0, group="bench-gtxgtx1660-1", created=now[0] - 900, machine="e3babbec-xx",
                            instance="i1", pc_t=now[0] - 900, log_t=now[0] - 60, lines=[f"t|{x}" for x in lines],
                            results={}, notes=[])
            bench.tick()
            self.assertNotIn("GTX 1660", bench.st["results"])
            self.assertIn("e3babbec-xx", bench.st["seen"])
            self.assertIn("no miner got work", bench.st["notes"][-1])
            self.assertIn(("POST", f"{b.w.CB}/bench-gtxgtx1660-1/instances/i1/reallocate"), calls)
        finally:
            b.w.http, b.w.now = old

    def test_the_tests_leave_an_exported_salad_mine_dir_alone(self):
        # The README has the operator export SALAD_MINE_DIR for the lanes. Tests run in that shell must not write
        # their status and log lines into the live files there.
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "bench-amd-a.log"), "w") as f:
            f.write("live\n")
        r = subprocess.run([sys.executable, "-m", "unittest",
                            "test_bench.TestBenchAMD.test_a_result_keeps_the_copy_rate_hit_check_core_and_order",
                            "test_bench.TestBench.test_a_pc_where_no_miner_gets_work_is_not_recorded"],
                           cwd=HERE, env=dict(os.environ, SALAD_MINE_DIR=d), capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(os.listdir(d), ["bench-amd-a.log"])
        self.assertEqual(read(os.path.join(d, "bench-amd-a.log")), "live\n")


# An AMD box's lines: our core passes its hit check, then ours (first, with the warm-up) and SRBMiner.
AMD_LINES = [
    "[bench] 10:00:01 card AMD Radeon RX 9070 XT, ?, , , ? MiB, gfx1201",
    "[bench] 10:01:05 fetch ok 0123456789ab",
    "[bench] 10:01:10 hip | copy: 564 GB/s (read + write)",
    "[bench] 10:01:10 copy 564 GB/s",
    "[bench] 10:01:11 start build gfx1201",
    "[bench] 10:01:22 start hitcheck 600s",
    "[bench] 10:11:30 hitcheck PASS secs=600 hits=2202 verified=400 failed=0 salts=277",
    "[bench] 10:11:31 ready SRBMiner 3.7.1, ours HIP core 0123456789ab for gfx1201",
    "[bench] 10:12:00 start ours 60s",
    "[bench] 10:13:10 start ours 300s",
] + [f"[bench] 10:14:00 sample ours t={t} hs={90 if t < 60 else 94}000000000000 acc=1 rej=0 gpu=" for t in range(15, 301, 15)] \
  + ["[bench] 10:18:20 start srb 300s"] \
  + [f"[bench] 10:20:00 sample srb t={t} hs=80000000000000 acc=2 rej=0 gpu=" for t in range(15, 301, 15)] \
  + ["[bench] 10:23:40 all done"]
FULL_SHA = "002deae58de57e7311cd07031380aa4281601247"
FAILED_CHECK = ["[bench] 10:11:30 hitcheck FAIL secs=600 hits=410 verified=400 failed=2 salts=60 "
                "why=jackpot hash mismatch (fold/transcript)", "[bench] 10:11:30 skip ours: hit check failed"]


def salad(calls, instances=None, classes=None, logs=None):
    """A stand-in for watcher.http: records each call and answers like Salad. logs: (machine, line) pairs."""
    def http(method, url, body=None, timeout=None):
        calls.append((method, url, body))
        if url.endswith("/gpu-classes"):
            return 200, {"items": [{"name": n, "id": f"c{i}"} for i, n in enumerate(classes or [])]}
        if url.endswith("/instances"):
            return 200, {"instances": instances or []}
        if url.endswith("/log-entries"):
            return 200, {"items": [{"time": f"2026-10-22T{line.split()[1]}.{i:03d}Z", "text_log": line,
                                    "resource": {"labels": {"machine_id": mach}}}
                                   for i, (mach, line) in enumerate(logs or [])]}
        return 201, {}
    return http


class TestBenchRTX(unittest.TestCase):
    """The RTX 20- and 30-series rerun (BENCH_SET=rtx): its lanes, classes, box, miner order and table."""
    @classmethod
    def setUpClass(cls):
        cls.r = load_bench(BENCH_SET="rtx", BENCH_COMMIT="c0ffee")
        cls.l20 = load_bench(BENCH_SET="rtx", BENCH_LANE="20", BENCH_COMMIT="c0ffee")
        cls.l30 = load_bench(BENCH_SET="rtx", BENCH_LANE="30", BENCH_COMMIT="c0ffee")

    def bench(self, m, calls=None, classes=None, **st):
        old = m.w.http
        m.w.http = salad(calls if calls is not None else [], classes=classes)
        self.addCleanup(lambda: setattr(m.w, "http", old))
        x = m.Bench()
        x.wallet = "prl1x"
        x.st.update(**st)
        return x

    def test_each_lane_takes_one_series_with_its_own_files(self):
        self.assertEqual([os.path.basename(f) for f in (self.l20.STATE, self.l30.STATE)],
                         ["bench-rtx-20.json", "bench-rtx-30.json"])
        self.assertEqual([p[0] for p in self.l20.PLAN],
                         ["RTX 2080 Ti (11 GB)", "RTX 2080 (8 GB)", "RTX 2070 (8 GB)", "RTX 2060 (6 GB)"])
        self.assertEqual([p[0] for p in self.l30.PLAN][0], "RTX 3090 Ti (24 GB)")
        self.assertEqual(len(self.l30.PLAN), 8)
        self.assertEqual({p[2] for p in self.r.PLAN}, {300})
        # Each lane writes its own series only, and every class is in exactly one lane.
        self.assertEqual([t for t, _ in self.l20.SECTIONS], ["RTX 20-series (on Salad)"])
        self.assertEqual([t for t, _ in self.l30.SECTIONS], ["RTX 30-series (on Salad)"])
        lanes = [load_bench(BENCH_SET="rtx", BENCH_LANE=x, BENCH_COMMIT="c0ffee") for x in ("20", "30", "40", "50")]
        self.assertEqual(sum(len(m.PLAN) for m in lanes), len(self.r.PLAN))

    def test_the_40_and_50_lanes_run_the_salad_classes_of_benchmark_md_s_rows(self):
        l40 = load_bench(BENCH_SET="rtx", BENCH_LANE="40", BENCH_COMMIT="c0ffee")
        l50 = load_bench(BENCH_SET="rtx", BENCH_LANE="50", BENCH_COMMIT="c0ffee")
        self.assertEqual([p[0] for p in l40.PLAN],
                         ["RTX 4090 (24 GB)", "RTX 4080 (16 GB)", "RTX 4070 Ti Super (16 GB)", "RTX 4070 Ti (12 GB)",
                          "RTX 4070 (12 GB)", "RTX 4060 Ti (16 GB)", "RTX 4060 (8 GB)"])
        self.assertEqual([p[0] for p in l50.PLAN],
                         ["RTX 5090 (32 GB)", "RTX 5080 (16 GB)", "RTX 5070 Ti (16 GB)", "RTX 5070 (12 GB)",
                          "RTX 5060 Ti (16 GB)", "RTX 5060 (8 GB)"])
        self.assertEqual([t for t, _ in l40.SECTIONS], ["RTX 40-series (on Salad)"])
        self.assertEqual(os.path.basename(l50.STATE), "bench-rtx-50.json")
        # nvidia-smi's "RTX 4090 D" is the 4090D row, and a Super from the 4080 class gets its own.
        self.assertEqual(l40.row_for("NVIDIA GeForce RTX 4090 D", ["RTX 4090"] + l40.EXTRA["RTX 4090 (24 GB)"]),
                         "RTX 4090D")
        self.assertEqual(l40.row_for("NVIDIA GeForce RTX 4080 SUPER", ["RTX 4080"] + l40.EXTRA["RTX 4080 (16 GB)"]),
                         "RTX 4080 Super")
        self.assertIn("| RTX 4060 Ti | Salad (— W, 16 GB) |", l40.render({"results": {}}))

    def test_a_lane_from_another_set_is_refused(self):
        for env in ({"BENCH_SET": "rtx", "BENCH_LANE": "a"}, {"BENCH_LANE": "20"}):
            m = load_bench(BENCH_COMMIT="c0ffee", **env)
            with mock.patch.dict(os.environ, {"PRL_WALLET": "prl1x"}), self.assertRaises(SystemExit) as e:
                m.Bench().run()
            self.assertIn("BENCH_LANE", str(e.exception))

    def test_a_probe_runs_only_the_classes_asked_for_with_the_pcs_asked_for(self):
        m = load_bench(BENCH_SET="rtx", BENCH_LANE="30", BENCH_CLASSES="RTX 3080 (10 GB); RTX 3090 (24 GB)",
                       BENCH_HOSTS="1")
        self.assertEqual([p[0] for p in m.PLAN], ["RTX 3090 (24 GB)", "RTX 3080 (10 GB)"])   # the set's own order
        self.assertEqual(m.HOSTS, 1)
        self.assertEqual(load_bench(BENCH_SET="rtx").HOSTS, 2)
        gtx = load_bench(BENCH_CLASSES="GTX 1070, 1080, 1080Ti (8 GB)")   # a name with commas in it
        self.assertEqual([p[0] for p in gtx.PLAN], ["GTX 1070, 1080, 1080Ti (8 GB)"])

    def test_a_probe_after_a_card_its_class_only_sometimes_gives_goes_on_until_it_has_one(self):
        # 16 November: the 4070 Super has no Salad class; the 4070 class hands one out now and then.
        m = load_bench(BENCH_SET="rtx", BENCH_LANE="40", BENCH_CLASSES="RTX 4070 (12 GB)", BENCH_HOSTS="1",
                       BENCH_WANT="RTX 4070 Super")
        with mock.patch.dict(os.environ, {"PRL_WALLET": "prl1x"}):
            b = m.Bench()
        b.st["results"] = {"RTX 4070": [{"machine": "m1"}]}
        self.assertFalse(b.full(m.PLAN[0][1]))              # a plain 4070 doesn't end it
        b.st["results"]["RTX 4070 Super"] = [{"machine": "m2"}]
        self.assertTrue(b.full(m.PLAN[0][1]))
        plain = load_bench(BENCH_SET="rtx", BENCH_LANE="40", BENCH_CLASSES="RTX 4070 (12 GB)", BENCH_HOSTS="1")
        with mock.patch.dict(os.environ, {"PRL_WALLET": "prl1x"}):
            p = plain.Bench()
        p.st["results"] = {"RTX 4070": [{"machine": "m1"}]}
        self.assertTrue(p.full(plain.PLAN[0][1]))          # without BENCH_WANT, as before

    def test_want_only_moves_a_card_that_isn_t_wanted_on_before_it_is_raced(self):
        # 26 November: a 2060 Super hunt in the 2060 class shouldn't race every plain 2060 it gets.
        env = dict(BENCH_SET="rtx", BENCH_LANE="20", BENCH_COMMIT="c0ffee", BENCH_CLASSES="RTX 2060 (6 GB)",
                   BENCH_WANT="RTX 2060 Super")
        card = "[bench] 10:00:00 card NVIDIA GeForce RTX 2060, 621.24, 160.00 W, 160.00 W, 6144 MiB, 7.5"
        for only, moved in (("1", True), ("", False)):
            m = load_bench(BENCH_WANT_ONLY=only, **env) if only else load_bench(**env)
            calls = []
            x = self.bench(m, calls, classes=["RTX 2060 (6 GB)"], cls=0, tries=0, group="t", created=m.w.now(),
                           machine="m1", instance="i1", pc_t=m.w.now(), log_t=m.w.now(), lines=[f"x|{card}"])
            m.w.http = salad(calls, instances=[{"machine_id": "m1", "instance_id": "i1", "state": "running"}],
                             logs=[("m1", card)])
            x.st["results"] = {}
            x.st["seen"] = []
            x.tick()
            self.assertEqual("m1" in x.st["seen"], moved, only)
            self.assertEqual(any(u.endswith("/reallocate") for _, u, _ in calls), moved, only)

    def test_a_pc_with_two_cards_is_left_for_another_and_never_recorded(self):
        # 22 December: an RTX 2060 PC and an RTX 3070 Ti PC with a second card each gave both cards' speed as one's.
        card = "[bench] 10:00:00 card NVIDIA GeForce RTX 2060, 610.88, 160.00 W, 160.00 W, 6144 MiB, 7.5"
        rates = [f"[bench] 10:05:00 sample {k} t={s} hs=50000000000000 acc=1 rej=0 gpu=150.0,1700,70,6800,100,1,900"
                 for k in ("ours", "srb", "peak", "ozm") for s in range(15, 301, 15)]
        done = "[bench] 10:30:00 all done"
        for extra, moved in (
                (["[bench] 10:00:00 FAIL 2 cards on this PC, and a row is one card"], True),
                (['[bench] 10:02:00 hitcheck pearl_core.node {"device":{"index":1,"name":"NVIDIA GeForce RTX 2060"}}'], True),
                (["[bench] 10:07:00 end srb: \x1b[32mGPU0[t0] share accepted [  121ms] \x1b[32mGPU1[t0] share accepted"], True),
                (["[bench] 10:12:00 end peak: accepted   GPU 1  lat 141ms  diff 281.47 TH"], True),
                (["[bench] 10:17:00 end ozm: [pearlhash] GPU 1 Share accepted (138 ms)"], True),
                (['[bench] 10:02:00 hitcheck pearl_core.node {"device":{"index":0,"name":"NVIDIA GeForce RTX 2060"}}',
                  "[bench] 10:07:00 end srb: GPU0[t0] share accepted [  110ms]",
                  "[bench] 10:12:00 end peak: accepted   GPU 0  lat 120ms  diff 281.47 TH  GPU 100%  GPU 1710 MHz",
                  "[bench] 10:17:00 end ozm: [pearlhash] GPU 0 Share accepted (123 ms)"], False)):
            m = load_bench(BENCH_SET="rtx", BENCH_LANE="20", BENCH_COMMIT="c0ffee", BENCH_CLASSES="RTX 2060 (6 GB)")
            calls, logs = [], [card, *extra, *rates, done]
            x = self.bench(m, calls, classes=["RTX 2060 (6 GB)"], cls=0, tries=0, group="t", created=m.w.now(),
                           machine="m1", instance="i1", pc_t=m.w.now(), log_t=m.w.now(),
                           lines=[f"x|{l}" for l in logs])
            m.w.http = salad(calls, instances=[{"machine_id": "m1", "instance_id": "i1", "state": "running"}], logs=[])
            x.st["results"], x.st["seen"] = {}, []
            x.tick()
            self.assertEqual(any(u.endswith("/reallocate") for _, u, _ in calls), moved, extra)
            self.assertEqual(list(x.st["results"]), [] if moved else ["RTX 2060"], extra)
            self.assertIn("m1", x.st["seen"])

    def test_each_result_keeps_every_miner_s_mean_power_draw(self):
        lines = ["[bench] 10:00:00 sample ours t=15 hs=40000000000000 acc=0 rej=0 gpu=150.5,1800,60,7000,100,90,3000",
                 "[bench] 10:00:15 sample ours t=30 hs=41000000000000 acc=1 rej=0 gpu=152.5,1800,61,7000,100,90,3000",
                 "[bench] 10:00:30 sample srb t=15 hs=42000000000000 acc=0 rej=0 gpu=[N/A],1800,60",
                 "[bench] 10:00:45 sample peak t=15 hs=42000000000000 acc=0 rej=0"]
        r = b.parse(lines)
        self.assertEqual(b.mean_watts(r["miners"]["ours"]), 151.5)
        self.assertIsNone(b.mean_watts(r["miners"]["srb"]))     # a driver that reports no draw
        self.assertIsNone(b.mean_watts(r["miners"]["peak"]))    # an old box with no gpu= at all
        self.assertEqual(b.figure(r["miners"]["peak"]), (42.0, None))

    def test_a_box_runs_the_release_on_salad_s_cuda_image(self):
        calls = []
        self.bench(self.l20, calls, classes=["RTX 2080 Ti (11 GB)"], cls=0, tries=0, group=None).create()
        body = next(c[2] for c in calls if c[0] == "POST")
        self.assertEqual(body["name"], "bench-20-rtx2080ti-1")      # not "biz-": the watcher leaves it alone
        self.assertEqual(body["container"]["image"], self.l20.w.IMAGE)
        self.assertEqual(body["container"]["priority"], "high")
        cmd = body["container"]["command"][2]
        self.assertIn("ORDER=ours,peak,srb,ozm OURS_SECS=300 bash /root/bench.sh", cmd)
        self.assertNotIn("amdtest.sh", cmd)

    def test_the_two_pcs_of_a_class_take_turns_going_first_each_in_a_group_of_its_own(self):
        res = {"machine": "m1" * 8, "card": "NVIDIA GeForce RTX 2080 Ti", "power": "250.00 W", "ours": (90.0, None),
               "peak": (92.0, None), "srb": (91.0, None)}
        x = self.bench(self.l20, cls=0, tries=0, group="bench-20-rtx2080ti-1")
        self.assertEqual(x.order(), "ours,peak,srb,ozm")
        x.st["results"] = {"RTX 2080 Ti": [res]}
        self.assertEqual(x.order(), "srb,peak,ozm,ours")
        # A second PC that is a run of its own (BENCH_HOSTS=1, at the same time as the first) takes the same turn.
        two = load_bench(BENCH_SET="rtx", BENCH_LANE="20", BENCH_PART="b", BENCH_HOSTS="1", BENCH_SECOND="1")
        self.assertEqual(self.bench(two, cls=0, tries=0, group=None, results={}).order(), "srb,peak,ozm,ours")
        x.move_on("done")                       # a moved PC would keep the first group's order
        self.assertIsNone(x.st["group"])

    def test_a_super_card_from_a_class_gets_a_row_of_its_own(self):
        self.assertEqual(self.r.row_for("NVIDIA GeForce RTX 2070 SUPER",
                                        ["RTX 2070"] + self.r.EXTRA["RTX 2070 (8 GB)"]), "RTX 2070 Super")
        st = {"results": {"RTX 2070": [{"machine": "abcdef1234", "power": "175.00 W", "ours": (50.0, None),
                                         "peak": (52.0, None), "srb": (51.0, None)}]}}
        text = self.l20.render(st)
        self.assertIn("| RTX 2070 | Salad (175 W) | abcdef12 | 50.0 | 52.0 | 51.0 | not run | 96% |", text)
        self.assertNotIn("RTX 2070 Super", text)          # not waited for: no empty rows for it
        self.assertIn("| RTX 2060 | Salad (— W, 6 GB) | — | not run | not run | not run | not run | — |", text)

    def lane_with(self, m, answers, now=50_000):
        """A lane whose Salad answers POSTs from `answers` (a list of (status, body)), and a clock at `now`. Its and
        every lane's waiting flags are cleared before and after."""
        calls = []
        def http(method, url, body=None, timeout=None):
            calls.append((method, url, body))
            if method == "POST" and answers:
                return answers.pop(0)
            return salad([], classes=["RTX 2080 Ti (11 GB)", "RTX 3090 Ti (24 GB)"])(method, url, body, timeout)
        old = (m.w.http, m.w.now)
        m.w.http, m.w.now = http, (lambda: now)
        def clear():
            m.w.http, m.w.now = old
            for lane in m.LANES:
                p = os.path.join(m.w.D, f"bench-rtx-{lane}.waiting.json")
                if os.path.exists(p):
                    os.remove(p)
        clear()
        m.w.http, m.w.now = http, (lambda: now)
        self.addCleanup(clear)
        x = m.Bench()
        x.wallet = "prl1x"
        x.st.update(cls=0, tries=0, group=None, results={}, seen=[], waiting=False, yielded=None)
        return x, calls

    def test_a_lane_the_quota_turns_away_gets_the_next_replica_before_the_other_lane(self):
        full = (400, {"type": "created_replicas_quota_exceeded", "status": 400})
        x20, _ = self.lane_with(self.l20, [full])
        x20.tick()                                          # turned away: it says so
        self.assertIsNone(x20.st["group"])
        self.assertTrue(os.path.exists(os.path.join(self.l20.w.D, "bench-rtx-20.waiting.json")))
        x30, calls30 = self.lane_with_shared(self.l30)
        x30.tick()                                          # lane 30 just freed a replica: it leaves it to lane 20
        self.assertFalse([c for c in calls30 if c[0] == "POST"])
        self.assertEqual(x30.st["yielded"], "20")
        self.assertIn("once lane 20 has its box", x30.now_line())
        x20.tick()                                          # lane 20's create goes through
        self.assertEqual(x20.st["group"], "bench-20-rtx2080ti-1")
        flag = os.path.join(self.l20.w.D, "bench-rtx-20.waiting.json")
        self.assertTrue(os.path.exists(flag))               # but a box can still find no replica to start on
        x30.tick()
        self.assertIsNone(x30.st["group"])                  # so lane 30 still waits
        old = self.l20.w.http                               # until lane 20's box gets a PC
        self.l20.w.http = lambda m, u, b=None, timeout=None: (
            (200, {"instances": [{"machine_id": "abcdef0123", "state": "running", "instance_id": "i1"}]})
            if u.endswith("/instances") else (200, {"items": []}) if u.endswith("/log-entries") else old(m, u, b, timeout))
        x20.tick()
        self.l20.w.http = old
        self.assertEqual(x20.st["machine"], "abcdef0123")
        self.assertFalse(os.path.exists(flag))
        x30.tick()                                          # and lane 30 goes next
        self.assertTrue(x30.st["group"].startswith("bench-30-"))

    def test_the_lane_that_has_waited_longest_goes_first(self):
        x20, _ = self.lane_with(self.l20, [])
        x30, _ = self.lane_with_shared(self.l30)
        with open(os.path.join(self.l20.w.D, "bench-rtx-20.waiting.json"), "w") as f:
            json.dump({"since": 49_000, "last": 50_000}, f)
        with open(os.path.join(self.l30.w.D, "bench-rtx-30.waiting.json"), "w") as f:
            json.dump({"since": 49_500, "last": 50_000}, f)
        self.assertIsNone(x20.ahead())                      # lane 20 has waited longer: it goes
        self.assertEqual(x30.ahead(), "20")                 # and lane 30, waiting too, still leaves it to 20

    def lane_with_shared(self, m):
        """Lane m with Salad answering creates, sharing the waiting flags lane_with left in place."""
        calls = []
        def http(method, url, body=None, timeout=None):
            calls.append((method, url, body))
            return salad([], classes=["RTX 3090 Ti (24 GB)"])(method, url, body, timeout)
        old = (m.w.http, m.w.now)
        m.w.http, m.w.now = http, (lambda: 50_030)
        self.addCleanup(lambda: (setattr(m.w, "http", old[0]), setattr(m.w, "now", old[1])))
        x = m.Bench()
        x.wallet = "prl1x"
        x.st.update(cls=0, tries=0, group=None, results={}, seen=[], waiting=False, yielded=None)
        return x, calls

    def test_a_name_salad_already_has_is_adopted_if_visible_and_passed_over_if_not(self):
        conflict = (400, {"type": "name_conflict", "status": 400})
        x, calls = self.lane_with(self.l20, [conflict])
        x.tick()                     # the stub's GET of the group answers 201, as for a group Salad shows
        self.assertEqual(x.st["group"], "bench-20-rtx2080ti-1")
        self.assertEqual(sum(1 for c in calls if c[0] == "POST"), 1)
        y, calls = self.lane_with(self.l20, [conflict])
        old = self.l20.w.http
        self.l20.w.http = lambda m, u, b=None, timeout=None: (404, None) if m == "GET" and u.endswith("-1") else old(m, u, b, timeout)
        y.tick()                     # hidden: passed over
        self.assertIsNone(y.st["group"])
        self.assertIn("can't show or delete", y.st["notes"][-1])
        self.l20.w.http = old
        y.tick()
        self.assertEqual(y.st["group"], "bench-20-rtx2080ti-1r1")

    def test_a_stale_flag_holds_no_lane_back(self):
        x20, _ = self.lane_with(self.l20, [(400, {"type": "created_replicas_quota_exceeded"})], now=50_000)
        x20.tick()
        x30, _ = self.lane_with_shared(self.l30)
        self.l30.w.now = lambda: 50_000 + self.l30.TURN_MIN * 60 + 1     # lane 20 stopped trying
        x30.tick()
        self.assertTrue(x30.st["group"].startswith("bench-30-"))

    def test_a_stopped_box_the_quota_holds_back_is_tried_every_minute_and_keeps_its_class(self):
        full = (400, {"type": "replicas_quota_exceeded", "status": 400})
        x, calls = self.lane_with(self.l20, [full], now=60_000)
        x.st.update(group="bench-20-rtx2080ti-1", created=60_000 - 29 * 60, start_t=60_000 - 61, pc_t=None)
        x.stopped = lambda: True
        x.tick()
        self.assertEqual([c[1].rsplit("/", 1)[1] for c in calls if c[0] == "POST"], ["start"])
        self.assertEqual(x.st["created"], 60_000)          # the quota's wait isn't the class having no PC
        self.assertEqual(x.st["cls"], 0)
        self.assertTrue(x.st["waiting"])
        x.st["start_t"] = 60_000 - 30
        calls.clear()
        x.tick()                                           # not again within the minute
        self.assertFalse([c for c in calls if c[0] == "POST"])

    def test_table_puts_the_two_lanes_together(self):
        d = tempfile.mkdtemp()
        for lane, row in (("20", "RTX 2080"), ("30", "RTX 3070")):
            with open(f"{d}/{lane}.json", "w") as f:
                json.dump({"results": {row: [{"machine": "0123456789", "power": "200.00 W", "ours": (70.0, None),
                                              "peak": (69.0, None), "srb": (71.5, None)}]}}, f)
        text = self.r.table([f"{d}/20.json", f"{d}/30.json"])
        self.assertLess(text.index("## RTX 20-series"), text.index("## RTX 30-series"))
        self.assertIn("| RTX 2080 | Salad (200 W) | 01234567 | 70.0 | 69.0 | 71.5 | not run | 98% |", text)
        self.assertIn("| RTX 3070 | Salad (200 W) | 01234567 | 70.0 | 69.0 | 71.5 | not run | 98% |", text)

    def test_a_tap_run_fetches_sharetap_and_sets_tap_and_a_plain_run_does_not(self):
        t = load_bench(BENCH_SET="rtx", BENCH_LANE="30", BENCH_COMMIT="c0ffee", BENCH_TAP="1")
        raw = "https://raw.githubusercontent.com/super3/llmjob/c0ffee/earn/tuning/salad"
        cmd = self.bench(t).command(300, "ours,peak,srb")
        self.assertIn(f"curl -fsSL {raw}/bench.sh -o /root/bench.sh && curl -fsSL {raw}/sharetap.py -o "
                      "/root/sharetap.py && W=prl1x ORDER=ours,peak,srb OURS_SECS=300 TAP=1 bash /root/bench.sh", cmd)
        plain = self.bench(self.l30).command(300, "ours,peak,srb")
        self.assertNotIn("sharetap", plain)
        self.assertNotIn("TAP=1", plain)
        self.assertNotIn("OURS_SRC", plain)
        self.assertNotIn("nvtest.sh", plain)

    SHA = "0123456789abcdef0123456789abcdef01234567"

    def src_lane(self, **env):
        return load_bench(BENCH_SET="rtx", BENCH_LANE="30", BENCH_COMMIT="c0ffee", BENCH_BASE_SHA=self.SHA,
                          BENCH_OURS_SRC="1", BENCH_FOLD="1", BENCH_NOFOLD="1", **env)

    def test_a_source_build_run_builds_base_sha_on_the_box_and_runs_ours_with_and_without_the_fold(self):
        m = self.src_lane()
        calls = []
        x = self.bench(m, calls, classes=["RTX 3090 Ti (24 GB)"], cls=0, tries=0, group=None)
        self.assertEqual(x.order(), "ours,ours0,peak,srb,ozm")
        x.create()
        body = next(c[2] for c in calls if c[0] == "POST")
        self.assertEqual(body["container"]["resources"]["cpu"], 4)    # nvcc on the box
        self.assertEqual(body["container"]["resources"]["memory"], 8192)
        cmd = body["container"]["command"][2]
        raw = "https://raw.githubusercontent.com/super3/llmjob/c0ffee/earn/tuning/salad"
        self.assertIn(f"curl -fsSL {raw}/bench.sh -o /root/bench.sh && curl -fsSL {raw}/nvtest.sh -o /root/nvtest.sh && "
                      f"W=prl1x ORDER=ours,ours0,peak,srb,ozm OURS_SECS=300 OURS_SRC=1 BASE_SHA={self.SHA} FOLD=1 "
                      "bash /root/bench.sh", cmd)
        self.assertEqual(m.RUN_MIN, 90)
        x.st["results"] = {"RTX 3090 Ti": [{"machine": "m1"}]}
        self.assertEqual(x.order(), "srb,peak,ozm,ours0,ours")
        # Without the leg that has no fold (RTX 20): the usual order, and no FOLD.
        m20 = load_bench(BENCH_SET="rtx", BENCH_LANE="20", BENCH_COMMIT="c0ffee", BENCH_BASE_SHA=self.SHA,
                         BENCH_OURS_SRC="1")
        y = self.bench(m20, cls=0, tries=0, group=None)
        self.assertEqual(y.order(), "ours,peak,srb,ozm")
        self.assertIn(f"OURS_SRC=1 BASE_SHA={self.SHA} bash", y.command(300, y.order()))
        self.assertEqual(m20.RUN_MIN, 80)

    def test_an_audit_run_mines_on_the_stand_in_pool_with_longer_legs(self):
        # 16 Nov: displayed against proved rates. VPOOL and SECS reach bench.sh, and the box gets time for the hit
        # check (10 min) and four 15-minute legs (4 x 10 min more than 5-minute ones).
        m = load_bench(BENCH_SET="rtx", BENCH_LANE="20", BENCH_COMMIT="c0ffee", BENCH_BASE_SHA=self.SHA,
                       BENCH_OURS_SRC="1", BENCH_VPOOL="203", BENCH_SECS="900")
        y = self.bench(m, cls=0, tries=0, group=None)
        cmd = y.command(300, y.order())
        self.assertIn("OURS_SECS=900 ", cmd)
        self.assertIn(f"OURS_SRC=1 BASE_SHA={self.SHA} VPOOL=203 SECS=900 bash", cmd)
        self.assertEqual(m.RUN_MIN, 80 + 10 + 40)

    def test_a_release_run_on_the_stand_in_pool_checks_the_release_cores_first(self):
        # 21 Nov: the v0.7.8 rerun races the published release, on the stand-in pool, with bench.sh's hit check on
        # the release's cores. VER, BASE_SHA, VPOOL and VERIFY_SECS reach bench.sh; no build, so no nvtest.sh.
        m = load_bench(BENCH_SET="rtx", BENCH_LANE="30", BENCH_COMMIT="c0ffee", BENCH_BASE_SHA=self.SHA,
                       BENCH_VER="v0.7.8", BENCH_VPOOL="208", BENCH_VERIFY_SECS="120")
        y = self.bench(m, cls=0, tries=0, group=None)
        cmd = y.command(300, y.order())
        self.assertIn(f"OURS_SECS=300 BASE_SHA={self.SHA} VPOOL=208 VERIFY_SECS=120 VER=v0.7.8 bash", cmd)
        self.assertNotIn("nvtest.sh", cmd)
        self.assertEqual(m.RUN_MIN, 60 + 2 * 2 + 2)
        # Without the stand-in pool: only the release's version, and no hit check.
        n = load_bench(BENCH_SET="rtx", BENCH_LANE="30", BENCH_COMMIT="c0ffee", BENCH_VER="v0.7.8",
                       BENCH_VERIFY_SECS="120")
        cmd = self.bench(n, cls=0, tries=0, group=None).command(300, "ours,peak,srb,ozm")
        self.assertIn("OURS_SECS=300 VER=v0.7.8 bash", cmd)
        self.assertNotIn("VERIFY_SECS", cmd)
        self.assertEqual(n.RUN_MIN, 60)

    def test_a_release_box_keeps_both_cores_hit_checks(self):
        m = load_bench(BENCH_SET="rtx", BENCH_LANE="30", BENCH_COMMIT="c0ffee")
        r = m.parse(["[bench] 10:00:00 hitcheck PASS secs=120 hits=300 verified=300 failed=0 salts=40",
                     "[bench] 10:02:00 hitcheck pearl_core.node {}",
                     "[bench] 10:03:00 hitcheck pearl_core_cu13.node skipped: no code for compute 7.5",
                     "[bench] 10:05:00 hitcheck FAIL secs=120 hits=3 verified=3 failed=1 salts=2 why=bad"])
        self.assertEqual([h["pass"] for h in r["hitchecks"]], [True, False])
        self.assertFalse(r["hitcheck"]["pass"])

    def test_a_source_build_run_needs_a_full_base_sha(self):
        m = load_bench(BENCH_SET="rtx", BENCH_LANE="30", BENCH_COMMIT="c0ffee", BENCH_OURS_SRC="1")
        with mock.patch.dict(os.environ, {"PRL_WALLET": "prl1x"}), self.assertRaises(SystemExit) as e:
            m.Bench().run()
        self.assertIn("40-character", str(e.exception))

    def test_a_result_keeps_both_legs_and_what_the_cli_said_about_the_fold(self):
        m = self.src_lane()
        lines = ["[bench] 12:00:00 card NVIDIA GeForce RTX 3090 Ti, 580.88, 450.00 W, 450.00 W, 24564 MiB, 8.6",
                 "[bench] 12:09:00 built pearl_core.node for sm_86 with CUDA 12.8 in 540s",
                 "[bench] 12:09:30 built pearl_rot_sm86.cubin cb50068c5f8d"]
        for leg, th in (("ours", 140.0), ("ours0", 130.0)):
            lines += [f"[bench] 12:10:00 sample {leg} t={t} hs={th * 1e12:.0f} acc=1 rej=0 gpu=1" for t in (75, 90)]
            lines.append(f"[bench] 12:15:00 fold {leg} " + ("rotation fold passed its check (24 of 24 hits)"
                                                             if leg == "ours" else "none"))
        for k, th in (("peak", 147.0), ("srb", 147.5), ("ozm", 150.0)):
            lines.append(f"[bench] 12:20:00 sample {k} t=90 hs={th * 1e12:.0f} acc=1 rej=0 gpu=1")
        lines.append("[bench] 12:40:00 all done")
        r = m.parse(lines)
        self.assertEqual(r["fold"], {"ours": "rotation fold passed its check (24 of 24 hits)", "ours0": "none"})
        self.assertEqual(r["built"], ["pearl_core.node for sm_86 with CUDA 12.8 in 540s",
                                      "pearl_rot_sm86.cubin cb50068c5f8d"])
        x = self.bench(m, cls=0, tries=0, group="bench-30-rtx3090ti-1", machine="abcdef0123", pc_t=1,
                       lines=[f"{i}|{l}" for i, l in enumerate(lines)], results={}, seen=[])
        x.read = lambda: None
        x.status = lambda force=False: None
        x.move_on = lambda why: None
        old = m.w.http
        m.w.http = lambda *a, **k: (200, {"instances": [{"machine_id": "abcdef0123", "state": "running"}]})
        self.addCleanup(lambda: setattr(m.w, "http", old))
        x.tick()
        h = x.st["results"]["RTX 3090 Ti"][0]
        self.assertEqual((h["ours"], h["ours0"]), ((140.0, None), (130.0, None)))
        self.assertEqual(h["base_sha"], self.SHA)
        self.assertEqual(h["fold"]["ours"], "rotation fold passed its check (24 of 24 hits)")
        text = m.render(x.st)
        self.assertIn("| Card | Host | Machine ID | Ours | Ours, no fold | PeakMiner | SRBMiner | OneZeroMiner | "
                      "% of best | Fold gain |", text)
        self.assertIn("| RTX 3090 Ti | Salad (450 W) | abcdef01 | 140.0 | 130.0 | 147.0 | 147.5 | 150.0 | 93% | +7.7% |",
                      text)
        self.assertIn("| RTX 3090 | Salad (— W) | — | not run | not run | not run | not run | not run | — | — |", text)

    def tick_result(self, lines):
        m = self.src_lane()
        cls = [p[0] for p in m.PLAN].index("RTX 3080 (10 GB)")
        x = self.bench(m, cls=cls, tries=0, group="bench-30-rtx3080-1", machine="1dc212e0ab", pc_t=1,
                       lines=[f"{i}|{l}" for i, l in enumerate(lines)], results={}, seen=[], notes=[])
        x.read = lambda: None
        x.status = lambda force=False: None
        x.move_on = lambda why: None
        old = m.w.http
        m.w.http = lambda *a, **k: (200, {"instances": [{"machine_id": "1dc212e0ab", "state": "running"}]})
        self.addCleanup(lambda: setattr(m.w, "http", old))
        x.tick()
        return x.st["results"]["RTX 3080"][0], x.st["notes"]

    def retry_lines(self, second):
        lines = ["[bench] 12:00:00 card NVIDIA GeForce RTX 3080, 580.88, 320.00 W, 320.00 W, 10240 MiB, 8.6"]
        for leg in ("ours", "ours0", "peak", "srb"):
            lines += [f"[bench] 12:10:00 sample {leg} t={t} hs=100000000000000 acc=1 rej=0 gpu=1" for t in (15, 30)]
        lines += [f"[bench] 12:20:00 sample ozm t={t} hs=0 acc=0 rej=0 gpu=1" for t in (15, 30)]
        lines.append("[bench] 12:25:00 retry ozm: no rate in 300s, restarting it")
        lines += [f"[bench] 12:30:00 sample ozm t={t} hs={second} acc=0 rej=0 gpu=1" for t in (15, 30)]
        return lines + ["[bench] 12:40:00 all done"]

    def test_a_result_keeps_the_retried_leg_s_rate_and_its_first_leg(self):
        h, notes = self.tick_result(self.retry_lines(110000000000000))
        self.assertEqual(h["ozm"], (110.0, None))
        self.assertEqual(h["retries"], {"ozm": {"why": "no rate in 300s, restarting it", "first": [[15, 0.0], [30, 0.0]]}})
        self.assertEqual(h["samples"]["ozm"], [[15, 110.0], [30, 110.0]])
        self.assertFalse([n for n in notes if "retry" in n])

    def test_a_retry_with_no_rate_either_is_no_rate_with_a_note(self):
        h, notes = self.tick_result(self.retry_lines(0))
        self.assertEqual(h["ozm"], (None, "no rate"))
        self.assertIn("ozm", h["retries"])
        self.assertTrue([n for n in notes if n.endswith("1dc212e0 (NVIDIA GeForce RTX 3080): OneZeroMiner showed no "
                                                          "rate in its leg or in its retry")], notes)

    def test_a_result_with_no_retry_has_none(self):
        lines = [l for l in self.retry_lines(0) if " ozm" not in l]
        h, _ = self.tick_result(lines)
        self.assertIsNone(h["retries"])

    def test_a_table_without_the_second_leg_keeps_its_columns(self):
        st = {"results": {"RTX 2080": [{"machine": "0123456789", "power": "200.00 W", "ours": (70.0, None),
                                        "peak": (69.0, None), "srb": (71.5, None)}]}}
        text = self.r.render(st, self.r.ALL_SECTIONS)
        self.assertNotIn("no fold", text)
        self.assertNotIn("Fold gain", text)

    def test_a_part_of_a_lane_has_its_own_files_and_group_names(self):
        m = self.src_lane(BENCH_PART="b", BENCH_CLASSES="RTX 3060 Ti (8 GB);RTX 3060 (12 GB)")
        self.assertEqual(os.path.basename(m.STATE), "bench-rtx-30b.json")
        self.assertEqual([p[0] for p in m.PLAN], ["RTX 3060 Ti (8 GB)", "RTX 3060 (12 GB)"])
        calls = []
        self.bench(m, calls, classes=["RTX 3060 Ti (8 GB)"], cls=0, tries=0, group=None).create()
        self.assertEqual(next(c[2] for c in calls if c[0] == "POST")["name"], "bench-30b-rtx3060ti-1")
        # BENCH_TAG: names an earlier run never used (Salad keeps a deleted group's name).
        t = self.src_lane(BENCH_TAG="n12-")
        calls = []
        self.bench(t, calls, classes=["RTX 3090 Ti (24 GB)"], cls=0, tries=0, group=None).create()
        self.assertEqual(next(c[2] for c in calls if c[0] == "POST")["name"], "bench-n12-30-rtx3090ti-1")


class TestBenchLease(unittest.TestCase):
    """A run with a t<slot>-<agent>- prefix: its groups are recorded in the agent's lease (testlease.py), the
    heartbeat is refreshed every poll, and deletes wait for Salad's 404. Fake Salad, locks in a temp folder."""
    G = "t6-bnv2030-20-rtx2080ti-1"

    def setUp(self):
        self.locks = tempfile.mkdtemp()
        old = os.environ.get("SALAD_LOCKS_DIR")
        os.environ["SALAD_LOCKS_DIR"] = self.locks
        self.addCleanup(lambda: os.environ.pop("SALAD_LOCKS_DIR") if old is None
                        else os.environ.__setitem__("SALAD_LOCKS_DIR", old))
        self.m = load_bench(BENCH_SET="rtx", BENCH_LANE="20", BENCH_COMMIT="c0ffee", BENCH_PREFIX="t6-bnv2030-")
        d = tempfile.mkdtemp()
        p = mock.patch.multiple(self.m, STATE=f"{d}/s.json", STATUS=f"{d}/s.md", LOG=f"{d}/s.log")
        p.start()
        self.addCleanup(p.stop)
        w = mock.patch.object(self.m.lease, "RACEWATCH_DIR", os.path.join(d, "no-watch-here"))
        w.start()
        self.addCleanup(w.stop)
        self.calls = []
        self.answers = {}            # (method, name) -> list of statuses used up front to back
        self.m.w.http = self.http
        self.m.w.ORG = "llmjob2"
        s = mock.patch.object(self.m.time, "sleep", lambda s: None)
        s.start()
        self.addCleanup(s.stop)

    def http(self, method, url, body=None, timeout=None):
        name = url.rsplit("/", 1)[-1]
        self.calls.append((method, name, body))
        if url.endswith("/gpu-classes"):
            return 200, {"items": [{"name": "RTX 2080 Ti (11 GB)", "id": "c0"}]}
        if method == "POST" and url == self.m.w.CB:
            self.at_post = self.m.lease.read_lease(6)          # what the lease said when the POST went out
        q = self.answers.get((method, body["name"] if method == "POST" and body else name))
        if q:
            return q.pop(0)
        return (201, {}) if method == "POST" else (202, None) if method == "DELETE" else (200, {})

    def bench(self, **st):
        x = self.m.Bench()
        x.wallet = "prl1x"
        x.st.update({"cls": 0, "tries": 0, "group": None, **st})
        return x

    def groups(self):
        return [(g["name"], g["state"]) for g in self.m.lease.read_lease(6)["groups"]]

    def test_the_prefix_makes_a_leased_run_and_bench_prefixes_do_not(self):
        self.assertEqual(self.m.LEASED, (6, "bnv2030"))
        for p in ("bench-", "b1114-", "t6-bnv2030"):
            self.assertIsNone(load_bench(BENCH_SET="rtx", BENCH_COMMIT="c0ffee", BENCH_PREFIX=p).LEASED, p)

    def test_create_records_the_group_as_creating_before_the_post_and_live_after(self):
        self.m.lease.take("bnv2030", 6)
        x = self.bench()
        x.create()
        post = next(c[2] for c in self.calls if c[0] == "POST")
        self.assertEqual(post["name"], self.G)
        self.assertEqual(self.at_post["groups"], [{"name": self.G, "state": "creating"}])
        self.assertEqual(self.groups(), [(self.G, "live")])
        self.assertEqual(x.st["group"], self.G)

    def test_no_box_while_the_race_watch_is_off(self):
        self.m.lease.take("bnv2030", 6)
        x = self.bench()
        with mock.patch.object(self.m.lease, "RACEWATCH_DIR", tempfile.mkdtemp()):    # a watch that never ran
            x.create()
        self.assertFalse([c for c in self.calls if c[0] == "POST"])
        self.assertEqual(self.groups(), [])
        self.assertIn("race watch isn't running", read(self.m.LOG))
        x.create()                                                   # the lane goes on once the watch is back
        self.assertEqual(self.groups(), [(self.G, "live")])

    def test_no_box_without_the_agent_s_lease(self):
        self.m.lease.take("someone", 6)
        x = self.bench()
        x.create()
        self.assertFalse([c for c in self.calls if c[0] == "POST"])
        self.assertIsNone(x.st["group"])
        self.assertIn("NO LEASE salad-6 is 'someone''s", read(self.m.LOG))
        self.assertEqual(self.groups(), [])

    def test_a_failed_create_leaves_the_lease_only_when_salad_says_404(self):
        self.m.lease.take("bnv2030", 6)
        x = self.bench()
        self.answers = {("POST", self.G): [(500, {"error": "x"})], ("GET", self.G): [(404, None)]}
        x.create()
        self.assertEqual(self.groups(), [])
        self.answers = {("POST", self.G): [(504, {"error": "gateway"})], ("GET", self.G): [(200, {})]}
        x.create()                                       # it may have been made: kept, adopted by the next create
        self.assertEqual(self.groups(), [(self.G, "creating")])
        self.answers = {("POST", self.G): [(400, {"error": "name_conflict"})], ("GET", self.G): [(200, {})]}
        x.create()
        self.assertEqual(self.groups(), [(self.G, "live")])
        self.assertEqual(x.st["group"], self.G)

    def test_a_name_salad_holds_but_cannot_show_is_not_listed(self):
        self.m.lease.take("bnv2030", 6)
        x = self.bench()
        self.answers = {("POST", self.G): [(400, {"error": "name_conflict"})], ("GET", self.G): [(404, None)]}
        x.create()
        self.assertEqual(self.groups(), [])
        x.create()                                       # the next name, with r1 after it
        self.assertEqual(self.groups(), [(self.G + "r1", "live")])

    def test_a_tag_that_breaks_the_name_is_refused(self):
        m = load_bench(BENCH_SET="rtx", BENCH_LANE="20", BENCH_COMMIT="c0ffee", BENCH_PREFIX="t6-bnv2030-",
                       BENCH_TAG="n12-")
        m.w.http = self.http
        m.lease.take("bnv2030", 6)
        x = m.Bench()
        x.st.update(cls=0, tries=0, group=None)
        with mock.patch.object(m, "STATE", self.m.STATE), self.assertRaises(SystemExit):
            x.create()
        self.assertFalse([c for c in self.calls if c[0] == "POST"])

    def test_delete_waits_for_404_and_only_then_takes_the_group_out(self):
        self.m.lease.take("bnv2030", 6)
        self.m.lease.set_state(6, self.G, "live")
        x = self.bench(group=self.G, gone={})
        seen = []
        self.answers = {("DELETE", self.G): [(429, None), (202, None)], ("GET", self.G): [(200, {}), (404, None)]}
        real = self.http

        def http(method, url, body=None, timeout=None):
            seen.append(self.groups())
            return real(method, url, body, timeout)
        self.m.w.http = http
        x.delete()
        self.assertEqual([c[0] for c in self.calls], ["DELETE", "DELETE", "GET", "GET"])
        self.assertTrue(all(s == [(self.G, "deleting")] for s in seen))
        self.assertEqual(self.groups(), [])
        self.assertEqual(x.st["gone"], {})
        self.assertIsNone(x.st["group"])

    def test_a_delete_salad_never_confirms_stays_listed_as_deleting_until_check_gone_sees_404(self):
        self.m.lease.take("bnv2030", 6)
        self.m.lease.set_state(6, self.G, "live")
        now = [100_000]
        self.m.w.now = lambda: now[0]
        x = self.bench(group=self.G, gone={})
        with mock.patch.object(self.m.time, "sleep", lambda s: now.__setitem__(0, now[0] + s)):
            x.delete()                                   # 202, but the group never answers 404
        self.assertEqual(list(x.st["gone"]), [self.G])
        self.assertEqual(self.groups(), [(self.G, "deleting")])
        self.answers = {("GET", self.G): [(404, None)]}
        now[0] += 5 * 60
        x.check_gone()
        self.assertEqual(x.st["gone"], {})
        self.assertEqual(self.groups(), [])

    def test_every_poll_refreshes_the_heartbeat(self):
        self.m.lease.take("bnv2030", 6, now=1000.0)
        x = self.bench()
        x.beat()
        hb = self.m.lease.parse_iso(self.m.lease.read_lease(6)["heartbeat_utc"])
        self.assertGreater(hb, 1000.0 + 3600)
        # The loop calls it before each tick.
        self.m.lease.write_json(self.m.lease.lease_path(6), {**self.m.lease.read_lease(6),
                                                             "heartbeat_utc": "2026-01-01T00:00:00Z"})
        x.st["cls"] = len(self.m.PLAN)                   # nothing left to do: one pass, then FINISHED
        with mock.patch.dict(os.environ, PRL_WALLET="prl1x"):
            x.run()
        self.assertNotEqual(self.m.lease.read_lease(6)["heartbeat_utc"], "2026-01-01T00:00:00Z")
        # Another agent's lease is never refreshed.
        self.m.lease.write_json(self.m.lease.lease_path(6), {**self.m.lease.read_lease(6), "agent": "other",
                                                             "heartbeat_utc": "2026-01-01T00:00:00Z"})
        x.beat()
        self.assertEqual(self.m.lease.read_lease(6)["heartbeat_utc"], "2026-01-01T00:00:00Z")

    def test_run_needs_llmjob2_the_agent_s_lease_and_a_well_formed_prefix(self):
        x = self.bench(cls=len(self.m.PLAN))
        with mock.patch.dict(os.environ, PRL_WALLET="prl1x"):
            with self.assertRaises(SystemExit):
                x.run()                                  # no lease
            self.m.lease.take("other", 6)
            with self.assertRaises(SystemExit):
                x.run()                                  # someone else's
            self.m.lease.free_lock(6)
            self.m.lease.take("bnv2030", 6)
            self.m.w.ORG = "llmjob"
            with self.assertRaises(SystemExit):
                x.run()                                  # the fleet's org
            bad = load_bench(BENCH_SET="rtx", BENCH_COMMIT="c0ffee", BENCH_PREFIX="t6-Bad-")
            y = bad.Bench()
            with mock.patch.object(bad, "STATE", self.m.STATE), self.assertRaises(SystemExit):
                y.run()
        self.assertFalse(self.calls)

    def test_a_restart_lists_the_group_its_state_file_already_has(self):
        self.m.lease.take("bnv2030", 6)
        x = self.bench(cls=len(self.m.PLAN), group=self.G, gone={"t6-bnv2030-20-rtx2080-1": {"t": 0, "try": 0,
                                                                                             "said": False}})
        x.adopt_lease()
        self.assertEqual(self.groups(), [(self.G, "live"), ("t6-bnv2030-20-rtx2080-1", "deleting")])
        x.adopt_lease()                                  # once only
        self.assertEqual(len(self.groups()), 2)

    def test_a_bench_prefix_run_does_not_touch_any_lease(self):
        m = load_bench(BENCH_SET="rtx", BENCH_LANE="20", BENCH_COMMIT="c0ffee")
        m.w.http = self.http
        x = m.Bench()
        x.wallet = "prl1x"
        x.st.update(cls=0, tries=0, group=None)
        with mock.patch.object(m, "STATE", self.m.STATE):
            x.create()
            x.beat()
        self.assertEqual(next(c[2] for c in self.calls if c[0] == "POST")["name"], "bench-20-rtx2080ti-1")
        self.assertEqual(os.listdir(self.locks), [])


class TestBenchAMD(unittest.TestCase):
    """The Radeon set (BENCH_SET=amd): its plan, files, lanes, box command, lines, results and table."""
    @classmethod
    def setUpClass(cls):
        cls.a = load_bench(BENCH_SET="amd", BENCH_COMMIT="c0ffee")
        cls.la = load_bench(BENCH_SET="amd", BENCH_LANE="a", BENCH_COMMIT="c0ffee", BENCH_BASE_SHA="beef",
                            BENCH_VERIFY_SECS="900")
        cls.lb = load_bench(BENCH_SET="amd", BENCH_LANE="b", BENCH_COMMIT="c0ffee")
        cls.lc = load_bench(BENCH_SET="amd", BENCH_LANE="c", BENCH_COMMIT="c0ffee")

    def with_salad(self, m, calls, now=30_000, **kw):
        old = (m.w.http, m.w.now)
        m.w.http, m.w.now = salad(calls, **kw), (lambda: now)
        self.addCleanup(lambda: setattr(m.w, "http", old[0]) or setattr(m.w, "now", old[1]))

    def bench(self, m, **st):
        x = m.Bench()
        x.wallet = "prl1x"
        x.st.update(**st)
        return x

    def run_alone(self, m, clock=None):
        """For a test that calls run(): its state, status and log files in a folder of their own (run() saves its
        state, which the other tests' Bench() would load), a wallet, and sleep moving clock on, or stopping a
        loop that doesn't end."""
        d, start = tempfile.mkdtemp(), clock[0] if clock else 0
        def sleep(s):
            if clock is None or clock[0] - start > 2 * 3600:
                raise RuntimeError("run() didn't finish")
            clock[0] += s
        stack = mock.patch.multiple(m, STATE=f"{d}/s.json", STATUS=f"{d}/s.md", LOG=f"{d}/s.log")
        stack.start()
        self.addCleanup(stack.stop)
        for p in (mock.patch.dict(os.environ, {"PRL_WALLET": "prl1x"}), mock.patch.object(m.time, "sleep", sleep)):
            p.start()
            self.addCleanup(p.stop)

    def test_its_own_files_and_salad_s_class_names(self):
        self.assertTrue(self.a.STATE.endswith("bench-amd.json"))
        self.assertTrue(b.STATE.endswith("bench.json"))           # the GTX set keeps its files
        self.assertEqual([p[0] for p in self.a.PLAN][0], "AMD RX 9070 XT (16GB)")
        self.assertEqual(len(self.a.PLAN), 5)
        self.assertEqual({p[2] for p in self.a.PLAN}, {300})     # ours runs 5 minutes, like SRBMiner
        self.assertEqual(self.a.RUN_MIN, 50)
        self.assertEqual(b.RUN_MIN, 45)

    def test_each_lane_has_its_own_files_and_classes(self):
        for m, lane in ((self.la, "a"), (self.lb, "b"), (self.lc, "c")):
            self.assertEqual([os.path.basename(f) for f in (m.STATE, m.STATUS, m.LOG)],
                             [f"bench-amd-{lane}.json", f"bench-amd-{lane}_status.md", f"bench-amd-{lane}.log"])
        # Lane a keeps its first two classes in the same places, so a run already on them carries on.
        self.assertEqual([p[0] for p in self.la.PLAN], ["AMD RX 9070 XT (16GB)", "AMD RX 9060 XT (16GB)"])
        self.assertEqual([p[0] for p in self.lb.PLAN], ["AMD RX 7900 XTX (24GB)", "AMD RX 7900 XT (20GB)"])
        self.assertEqual([p[0] for p in self.lc.PLAN], ["AMD RX 7800 XT (16GB)"])
        self.assertEqual(self.la.SECTIONS[0][1], ["RX 9070 XT", "RX 9060 XT"])
        # Every card is in exactly one lane.
        self.assertEqual(sorted(c for cs in self.la.LANES.values() for c in cs), sorted(self.a.SECTIONS[0][1]))
        self.assertEqual(len(self.la.ALL_SECTIONS[0][1]), 5)
        gtx_a = load_bench(BENCH_LANE="a")            # a lane means nothing to the GTX set
        self.assertEqual(len(gtx_a.PLAN), len(b.PLAN))

    def test_a_lane_outside_the_amd_set_is_refused(self):
        m = load_bench(BENCH_LANE="a", BENCH_COMMIT="c0ffee")
        with mock.patch.dict(os.environ, {"PRL_WALLET": "prl1x"}), self.assertRaises(SystemExit) as e:
            m.Bench().run()
        self.assertIn("BENCH_LANE", str(e.exception))

    def test_the_box_builds_ours_and_runs_it_with_srbminer_on_the_rocm_image(self):
        calls = []
        self.with_salad(self.la, calls, classes=["AMD RX 9070 XT (16GB)"])
        self.bench(self.la, cls=0, tries=0, group=None).create()
        body = next(c[2] for c in calls if c[0] == "POST")
        self.assertEqual(body["name"], "bench-a-rx9070xt-1")
        c = body["container"]
        self.assertEqual(c["image"], "rocm/dev-ubuntu-24.04:7.2")
        self.assertEqual(c["resources"], {"cpu": 4, "memory": 8192, "gpu_classes": ["c0"],
                                          "storage_amount": 10737418240})
        cmd = c["command"][2]
        raw = "https://raw.githubusercontent.com/super3/llmjob/c0ffee/earn/tuning/salad"
        self.assertIn(f"curl -fsSL {raw}/bench.sh -o /root/bench.sh && curl -fsSL {raw}/amdtest.sh -o "
                      "/root/amdtest.sh && W=prl1x ORDER=ours,srb OURS_SECS=300 BASE_SHA=beef VERIFY_SECS=900 "
                      "bash /root/bench.sh", cmd)
        self.assertNotIn("peak", cmd)
        self.assertNotIn("; curl", cmd)          # Salad refuses it

    def test_base_sha_and_hit_check_length_default_to_the_commit_and_600_s(self):
        calls = []
        self.with_salad(self.lb, calls, classes=["AMD RX 7900 XTX (24GB)"])
        self.bench(self.lb, cls=0, tries=0, group=None).create()
        body = next(c[2] for c in calls if c[0] == "POST")
        self.assertEqual(body["name"], "bench-b-rx7900xtx-1")
        self.assertIn("BASE_SHA=c0ffee VERIFY_SECS=600 ", body["container"]["command"][2])

    def test_the_two_pcs_of_a_class_take_turns_going_first(self):
        x = self.bench(self.la, cls=0, tries=0, group=None, results={})
        self.assertEqual(x.order(), "ours,srb")
        x.st["tries"] = 3                       # PCs skipped don't count
        self.assertEqual(x.order(), "ours,srb")
        x.st["results"] = {"RX 9070 XT": [{"machine": "m1"}]}
        self.assertEqual(x.order(), "srb,ours")

    def test_a_run_of_one_pc_knows_the_pcs_the_runs_beside_it_raced(self):
        m = load_bench(BENCH_SET="amd", BENCH_LANE="b", BENCH_PART="2", BENCH_HOSTS="1", BENCH_COMMIT="c0ffee")
        d = tempfile.mkdtemp()
        with mock.patch.object(m.w, "D", d), mock.patch.object(m, "STATE", os.path.join(d, "bench-amd-b2.json")):
            x = self.bench(m)
            for f, pc in (("bench-amd-b3.json", "m1"), ("bench-amd-b2.json", "own"), ("bench-rtx-40a.json", "m2")):
                m.w.save(os.path.join(d, f), {"results": {"RX 7900 XT": [{"machine": pc}]}})
            self.assertEqual([x.raced_beside(p) for p in ("m1", "own", "m2", "m3")], [True, False, False, False])
            with mock.patch.object(m, "HOSTS", 2):          # a run of two PCs keeps its own list
                self.assertFalse(x.raced_beside("m1"))

    def test_a_finished_box_with_no_card_line_has_its_log_read_again_once(self):
        calls = []
        self.with_salad(self.la, calls, now=30_000)
        x = self.bench(self.la, cls=0, tries=0, group="bench-a-rx9070xt-1", machine="m1", instance="i1",
                       pc_t=28_000, log_t=29_900, lines=["2026-12-22T18:33:19Z|[bench] 18:33:19 all done"])
        with mock.patch.object(x, "read"), mock.patch.object(self.la, "log"), \
                mock.patch.object(self.la.w, "http", lambda *a, **k: (200, {"instances": [
                    {"machine_id": "m1", "instance_id": "i1", "state": "running"}]})):
            x.tick()
            self.assertEqual((x.st["lines"], x.st["log_t"], x.st["reread"]), ([], 28_000 - 1800, "m1"))
            x.st.update(lines=["2026-12-22T18:33:19Z|[bench] 18:33:19 all done"], log_t=29_900)
            x.tick()                                         # once a PC: it doesn't read the same log for ever
            self.assertEqual(x.st["log_t"], 29_900)

    def test_a_box_whose_card_line_salad_lost_is_named_by_its_hit_check(self):
        r = b.parse(['[bench] 18:21:23 hitcheck PASS secs=120 hits=1158 verified=400 failed=0 salts=149',
                     '[bench] 18:21:23 hitcheck pearl_core_cu13.node {"device":{"index":0,"name":"NVIDIA GeForce RTX '
                     '4060 Ti","fold":"tall"},"k":2048}'])
        self.assertEqual((r["card"], r["checked"], len(r["hitchecks"])), (None, "NVIDIA GeForce RTX 4060 Ti", 1))
        calls = []
        self.with_salad(self.la, calls, now=30_000)
        x = self.bench(self.la, cls=0, tries=0, group="bench-a-rx9070xt-1", machine="m1", instance="i1",
                       pc_t=28_000, log_t=29_900, reread="m1", lines=[
                           '2026-12-22T18:21:23Z|[bench] 18:21:23 hitcheck core.node {"device":{"index":0,"name":'
                           '"AMD Radeon RX 9070 XT"}}',
                           "2026-12-22T18:22:00Z|[bench] 18:22:00 sample srb t=60 hs=140e12 acc=3 rej=0",
                           "2026-12-22T18:33:19Z|[bench] 18:33:19 all done"])
        with mock.patch.object(x, "read"), mock.patch.object(self.la, "log"), mock.patch.object(x, "move_on"), \
                mock.patch.object(self.la.w, "http", lambda *a, **k: (200, {"instances": [
                    {"machine_id": "m1", "instance_id": "i1", "state": "running"}]})):
            x.tick()
        got = x.st["results"]["RX 9070 XT"][0]
        self.assertEqual((got["machine"], got["card"], got["power"], got["driver"]), ("m1", "AMD Radeon RX 9070 XT", "", ""))

    def test_after_a_recorded_pc_the_next_one_gets_a_new_group_with_the_other_order(self):
        calls = []
        self.with_salad(self.la, calls, classes=["AMD RX 9070 XT (16GB)"])
        x = self.bench(self.la, cls=0, tries=0, group="bench-a-rx9070xt-1", instance="i1",
                       results={"RX 9070 XT": [{"machine": "m1"}]})
        x.move_on("done")
        self.assertIn(("DELETE", f"{self.la.w.CB}/bench-a-rx9070xt-1", None), calls)
        self.assertFalse(any(u.endswith("/reallocate") for _, u, _ in calls))
        self.assertIsNone(x.st["group"])
        x.create()
        body = [c[2] for c in calls if c[0] == "POST"][-1]
        self.assertEqual(body["name"], "bench-a-rx9070xt-2")
        self.assertIn("ORDER=srb,ours ", body["container"]["command"][2])
        # A PC that wasn't recorded is moved as before, keeping the group and its order.
        calls.clear()
        x.st.update(group="bench-a-rx9070xt-2", instance="i2")
        x.move_on("PC 1234abcd was benchmarked already")
        self.assertIn(("POST", f"{self.la.w.CB}/bench-a-rx9070xt-2/instances/i2/reallocate", None), calls)

    def test_amd_card_names_match_their_rows_and_xt_is_not_xtx(self):
        rows = ["RX 9070 XT", "RX 9060 XT", "RX 7900 XTX", "RX 7900 XT", "RX 7800 XT"]
        self.assertEqual(self.a.row_for("Radeon RX 7900 XTX", rows), "RX 7900 XTX")
        self.assertEqual(self.a.row_for("AMD Radeon RX 7900 XT", rows), "RX 7900 XT")
        self.assertIsNone(self.a.row_for("AMD Radeon RX 7900 GRE", rows))

    def test_parse_reads_the_copy_rate_hit_check_and_core(self):
        r = self.a.parse(AMD_LINES)
        self.assertEqual(r["copy"], 564.0)
        self.assertEqual(r["core"], "0123456789ab")
        self.assertEqual(r["hitcheck"], {"pass": True, "secs": 600, "hits": 2202, "verified": 400, "failed": 0,
                                         "salts": 277})
        self.assertEqual(r["skipped"], {})
        self.assertIsNone(r["fail"])
        self.assertEqual(self.a.figure(r["miners"]["ours"]), (93.4, None))
        self.assertEqual(self.a.figure(r["miners"]["srb"]), (80.0, None))
        self.assertIsNone(r["miners"].get("peak"))

    def test_parse_reads_a_failed_hit_check_without_failing_the_box(self):
        r = self.a.parse(FAILED_CHECK)
        self.assertEqual(r["hitcheck"], {"pass": False, "secs": 600, "hits": 410, "verified": 400, "failed": 2,
                                         "salts": 60, "why": "jackpot hash mismatch (fold/transcript)"})
        self.assertEqual(r["skipped"], {"ours": "hit check failed"})
        self.assertIsNone(r["fail"])            # not the box's FAIL: SRBMiner still runs
        r = self.a.parse(["[bench] 10:11:30 hitcheck FAIL secs=600 error=no result: Error: no HIP device"])
        self.assertEqual(r["hitcheck"], {"pass": False, "secs": 600, "error": "no result: Error: no HIP device"})
        self.assertEqual(self.a.parse(["[bench] 10:01:10 copy ? GB/s"])["copy"], None)

    def done(self, m, lines, order="ours,srb"):
        """One tick on a box whose lines are all in: what it recorded."""
        calls = []
        self.with_salad(m, calls, now=50_000, instances=[{"machine_id": "83151dba-xx", "id": "i1",
                                                          "state": "running"}])
        x = self.bench(m, cls=0, tries=0, group="bench-a-rx9070xt-1", created=48_000, machine="83151dba-xx",
                       instance="i1", pc_t=48_000, log_t=49_900, lines=[f"t|{l}" for l in lines], results={},
                       notes=[], order=order)
        x.tick()
        return x, calls

    def test_a_result_keeps_the_copy_rate_hit_check_core_and_order(self):
        x, calls = self.done(self.la, AMD_LINES)
        h = x.st["results"]["RX 9070 XT"][0]
        self.assertEqual(h["ours"], (93.4, None))         # 90 for the first minute, then 94: the whole run
        self.assertEqual(h["peak"], (None, "not run"))
        self.assertEqual(h["srb"], (80.0, None))
        self.assertEqual(h["copy"], 564.0)
        self.assertEqual(h["hitcheck"]["hits"], 2202)
        self.assertEqual((h["core"], h["order"]), ("0123456789ab", "ours,srb"))
        self.assertIn(("DELETE", f"{self.la.w.CB}/bench-a-rx9070xt-1", None), calls)   # next PC: a new group

    def test_a_result_keeps_every_miner_s_samples_and_mean(self):
        """So a row can be scored again another way: the table scores every miner by its whole run."""
        x, _ = self.done(self.la, AMD_LINES)
        h = x.st["results"]["RX 9070 XT"][0]
        self.assertEqual(sorted(h["samples"]), ["ours", "srb"])
        for k in ("ours", "srb"):
            self.assertTrue(all(len(s) == 2 for s in h["samples"][k]) and len(h["samples"][k]) > 1)
            late = [th for t, th in h["samples"][k] if t >= 60 and th]
            self.assertAlmostEqual(h["means"][k], sum(late) / len(late))
        self.assertEqual(h["means"]["ours"], 94.0)       # the old rule, after the first minute
        self.assertAlmostEqual(h["ours"][0], 93.4)       # the table's, the whole run

    def test_a_failed_hit_check_records_srbminer_and_says_why_ours_is_missing(self):
        lines = [l for l in AMD_LINES if " ours " not in l and "hitcheck" not in l] + FAILED_CHECK
        x, _ = self.done(self.la, lines)
        h = x.st["results"]["RX 9070 XT"][0]
        self.assertEqual(h["ours"], (None, "hit check failed"))
        self.assertEqual(h["srb"], (80.0, None))
        self.assertFalse(h["hitcheck"]["pass"])
        self.assertNotIn("83151dba", " ".join(x.st["notes"]))   # a result, not a failed PC

    def test_render_has_peakminer_and_onezerominer_at_0_percent_of_srbminer_and_a_line_for_each_pc(self):
        x, _ = self.done(self.la, AMD_LINES)
        lines = [l for l in AMD_LINES if " ours " not in l and "hitcheck" not in l] + FAILED_CHECK
        x2, _ = self.done(self.la, lines, order="srb,ours")
        x.st["results"]["RX 9070 XT"].append(dict(x2.st["results"]["RX 9070 XT"][0], machine="3d6cb276-yy"))
        text = self.la.render(x.st)
        self.assertIn("| RX 9070 XT | Salad (— W, 16 GB) | 83151dba | 93.4 | 0 | 80.0 | 0 | 117% |", text)
        self.assertIn("| RX 9070 XT | Salad (— W, 16 GB) | 3d6cb276 | hit check failed | 0 | 80.0 | 0 | — |", text)
        self.assertIn("- `83151dba` (RX 9070 XT): copy 564 GB/s; hit check PASS, 400 of 2202 hits verified, 0 failed, "
                      "277 salts in 600 s, 7.95 hits a salt; ours ran first.", text)
        self.assertIn("- `3d6cb276` (RX 9070 XT): copy 564 GB/s; hit check FAIL, 400 of 410 hits verified, 2 failed, "
                      "60 salts in 600 s, 6.83 hits a salt (jackpot hash mismatch (fold/transcript)); "
                      "SRBMiner ran first.", text)
        self.assertIn("| RX 9060 XT | Salad (— W, 16 GB) | — | not run | 0 | not run | 0 | — |", text)
        self.assertNotIn("RX 7900", text)                 # lane b's rows
        self.assertNotIn("RX 7800", text)                 # lane c's
        self.assertNotIn("hits a salt", b.render({"results": {}}))

    def test_table_puts_the_two_lanes_together_in_benchmark_md_s_order(self):
        d = tempfile.mkdtemp()
        ha = {"machine": "aaaa1111", "power": "", "ours": [93.8, None], "peak": [None, "not run"],
              "srb": [79.4, None], "copy": 564, "hitcheck": None}
        hb = dict(ha, machine="bbbb2222", ours=[50.4, None], srb=[52.8, None])
        b.w.save(os.path.join(d, "a.json"), {"results": {"RX 9070 XT": [ha]}})
        b.w.save(os.path.join(d, "b.json"), {"results": {"RX 7900 XTX": [hb]}})
        text = self.la.table([os.path.join(d, "a.json"), os.path.join(d, "b.json"), os.path.join(d, "none.json")])
        rows = [l for l in text.splitlines() if l.startswith("| RX")]
        self.assertEqual(len(rows), 10)
        self.assertEqual(rows[0], "| RX 9070 XT | Salad (— W, 16 GB) | aaaa1111 | 93.8 | 0 | 79.4 | 0 | 118% |")
        self.assertEqual(rows[4], "| RX 7900 XTX | Salad (— W, 24 GB) | bbbb2222 | 50.4 | 0 | 52.8 | 0 | 95% |")
        self.assertIn("- `aaaa1111` (RX 9070 XT): copy 564 GB/s; no hit check.", text)

    def test_a_failed_check_on_the_pc_meant_to_go_first_says_srbminer_went_first(self):
        # ORDER=ours,srb, but bench.sh drops ours after the failed check, so SRBMiner takes the warm-up.
        lines = [l for l in AMD_LINES if " ours " not in l and "hitcheck" not in l] + FAILED_CHECK
        x, _ = self.done(self.la, lines, order="ours,srb")
        h = x.st["results"]["RX 9070 XT"][0]
        self.assertEqual(h["order"], "srb")
        self.assertIn("(fold/transcript)); SRBMiner ran first.", self.la.render(x.st))
        x, _ = self.done(self.la, AMD_LINES, order="ours,srb")      # one that passed keeps its order
        self.assertEqual(x.st["results"]["RX 9070 XT"][0]["order"], "ours,srb")

    def test_a_pc_salad_moves_the_box_to_by_itself_gets_a_row_of_its_own_lines(self):
        # PC aaaaaaaa printed some lines, then Salad moved the instance to bbbbbbbb with no word from us, and B
        # printed a whole passing run. B's row must not keep A's skip or average in A's samples.
        a_fail = ["[bench] 09:30:01 card AMD Radeon RX 9070 XT, ?, , , ? MiB, gfx1201",
                  "[bench] 09:31:10 copy 120 GB/s"] + FAILED_CHECK \
            + [f"[bench] 09:42:00 sample srb t={t} hs=70000000000000 acc=1 rej=0 gpu=" for t in (15, 30)]
        a_ours = AMD_LINES[:7] + [f"[bench] 09:45:00 sample ours t={t} hs=50000000000000 acc=1 rej=0 gpu="
                                  for t in range(15, 301, 15)]
        for a_lines in (a_fail, a_ours):
            calls = []
            logs = [("aaaaaaaa-pc", l) for l in a_lines[-3:]] + [("bbbbbbbb-pc", l) for l in AMD_LINES]
            self.with_salad(self.la, calls, now=50_000, logs=logs,
                            instances=[{"machine_id": "bbbbbbbb-pc", "id": "i2", "state": "running"}])
            x = self.bench(self.la, cls=0, tries=0, group="bench-a-rx9070xt-1", created=40_000,
                           machine="aaaaaaaa-pc", instance="i1", pc_t=40_000, log_t=49_000,
                           lines=[f"t|{l}" for l in a_lines], results={}, notes=[], seen=[], order="ours,srb")
            x.tick()
            h = x.st["results"]["RX 9070 XT"][0]
            self.assertEqual((h["machine"], h["ours"], h["srb"], h["copy"]),
                             ("bbbbbbbb-pc", (93.4, None), (80.0, None), 564.0))
            self.assertTrue(h["hitcheck"]["pass"])
            self.assertEqual(h["order"], "ours,srb")
            self.assertIn("PC bench-a-rx9070xt-1: bbbbbbbb (was aaaaaaaa)", read(self.la.LOG))
            body = next(c[2] for c in calls if c[1].endswith("/log-entries"))
            self.assertEqual(body["start_time"], self.la.w.iso(50_000 - 120))    # B's first lines, read again

    def test_an_amd_run_needs_a_full_base_sha(self):
        # A short one makes git fetch fail on every box ("couldn't find remote ref"), so the run is refused.
        for env in ({"BENCH_COMMIT": "002deae"}, {"BENCH_COMMIT": FULL_SHA, "BENCH_BASE_SHA": "5aa0069"}):
            m = load_bench(BENCH_SET="amd", BENCH_LANE="a", **env)
            self.run_alone(m)
            with self.assertRaises(SystemExit) as e:
                m.Bench().run()
            self.assertIn("full 40-character commit", str(e.exception))
        for set_, env in (("amd", {"BENCH_COMMIT": "002deae", "BENCH_BASE_SHA": FULL_SHA}),
                          ("amd", {"BENCH_COMMIT": FULL_SHA}),
                          ("gtx", {"BENCH_COMMIT": "002deae"})):       # the GTX set only puts it in the URL
            m = load_bench(BENCH_SET=set_, **env)
            self.run_alone(m)
            x = m.Bench()
            with mock.patch.object(x, "tick", return_value=False):
                x.run()
            self.assertIn("FINISHED", read(m.LOG))

    def test_the_time_given_a_box_grows_with_the_hit_check(self):
        self.assertEqual(self.a.RUN_MIN, 50)
        self.assertEqual(self.la.RUN_MIN, 55)                    # BENCH_VERIFY_SECS=900
        self.assertEqual(load_bench(BENCH_SET="amd", BENCH_VERIFY_SECS="1800").RUN_MIN, 70)
        self.assertEqual(load_bench(BENCH_SET="amd", BENCH_VERIFY_SECS="601").RUN_MIN, 51)
        self.assertEqual(load_bench(BENCH_VERIFY_SECS="1800").RUN_MIN, 45)     # the GTX set runs no check

    def test_a_deleted_group_is_looked_at_until_salad_says_it_is_gone(self):
        now, calls, gone_at = [60_000], [], [None]
        def http(method, url, body=None, timeout=None):
            calls.append((method, url))
            if method == "GET":
                return (404, None) if gone_at[0] and now[0] >= gone_at[0] else (200, {"name": "x"})
            return (202, None) if method == "DELETE" else (201, {})
        old = (self.la.w.http, self.la.w.now)
        self.la.w.http, self.la.w.now = http, (lambda: now[0])
        self.addCleanup(lambda: setattr(self.la.w, "http", old[0]) or setattr(self.la.w, "now", old[1]))
        g = "bench-a-rx9070xt-1"
        x = self.bench(self.la, group=g, notes=[], gone={})
        x.delete()                                # Salad says 202 and keeps it
        self.assertEqual(list(x.st["gone"]), [g])
        seen = []
        for _ in range(16):                       # a minute a tick
            calls.clear()
            now[0] += 60
            x.check_gone()
            seen.append([m for m, _ in calls])
        self.assertEqual(seen[:5], [[], [], [], [], ["GET", "DELETE"]])        # 5 min after each delete
        self.assertEqual(seen[9], ["GET", "DELETE"])
        self.assertEqual(len([n for n in x.st["notes"] if g in n]), 1)        # said once, at 10 min
        self.assertIn("still on Salad 10 min after its delete", x.st["notes"][-1])
        gone_at[0] = now[0] + 60
        now[0] += 5 * 60
        x.check_gone()
        self.assertEqual(x.st["gone"], {})
        self.assertIn(f"GONE {g}", read(self.la.LOG))
        # One Salad has already removed (404) isn't looked at again.
        self.la.w.http = lambda method, url, body=None, timeout=None: (404, None)
        x.st["group"] = "bench-a-rx9070xt-2"
        x.delete()
        self.assertEqual(x.st["gone"], {})

    def test_the_run_ends_only_once_salad_has_removed_its_last_group(self):
        now, calls = [70_000], []
        def http(method, url, body=None, timeout=None):
            calls.append((method, url))
            if method == "GET":
                return (404, None) if now[0] >= 70_000 + 11 * 60 else (200, {})
            return 0, {"error": "timed out"}       # a delete that didn't get through
        m = load_bench(BENCH_SET="amd", BENCH_LANE="a", BENCH_COMMIT=FULL_SHA)
        m.w.http, m.w.now = http, (lambda: now[0])
        self.run_alone(m, clock=now)
        x = self.bench(m, cls=len(m.PLAN), group="bench-a-rx7800xt-2")
        x.delete()
        self.assertEqual(x.now_line(), "All classes done. Waiting for Salad to remove bench-a-rx7800xt-2.")
        x.run()
        self.assertGreaterEqual(now[0], 70_000 + 11 * 60)
        self.assertEqual(x.st["gone"], {})
        self.assertEqual(x.now_line(), "All classes done.")
        self.assertEqual(calls.count(("DELETE", f"{m.w.CB}/bench-a-rx7800xt-2")), 3)   # at 0, 5 and 10 min
        self.assertIn("FINISHED", read(m.LOG))

    def test_the_gtx_command_is_unchanged(self):
        calls = []
        old = (b.w.http, b.w.now)
        b.w.http, b.w.now = salad(calls, classes=["GTX 1660 (6 GB)"]), (lambda: 30_000)
        try:
            x = b.Bench()
            x.wallet = "prl1x"
            x.st.update(cls=next(i for i, p in enumerate(b.PLAN) if p[0] == "GTX 1660 (6 GB)"), tries=1, group=None)
            x.create()
        finally:
            b.w.http, b.w.now = old
        body = next(c[2] for c in calls if c[0] == "POST")
        self.assertEqual(body["name"], "bench-gtxgtx1660-2")
        self.assertEqual(body["container"]["resources"]["cpu"], 2)
        self.assertEqual(body["container"]["resources"]["memory"], 4096)
        self.assertEqual(body["container"]["command"][2],
                         "apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq curl ca-certificates >/dev/null "
                         f"2>&1 && curl -fsSL https://raw.githubusercontent.com/super3/llmjob/{b.COMMIT}/earn/tuning/salad/"
                         "bench.sh -o /root/bench.sh && W=prl1x ORDER=srb,peak,ours OURS_SECS=300 bash /root/bench.sh "
                         "2>&1 | tee -a /root/bench.log")


def bench_sh_part(start, end):
    """bench.sh's text from the line starting `start` up to the one starting `end`."""
    src = read(os.path.join(HERE, "bench.sh"))
    i = src.index("\n" + start) + 1
    return src[i:src.index("\n" + end, i) + 1]


def bash(script, cwd=None, env=None):
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, cwd=cwd,
                          env=dict(os.environ, **(env or {})))


@unittest.skipUnless(shutil.which("jq"), "needs jq, as the box has")
class TestBenchShPieces(unittest.TestCase):
    """bench.sh's AMD helpers, cut out of the script and run here."""
    HELPERS = None

    @classmethod
    def setUpClass(cls):
        cls.HELPERS = bench_sh_part("say() {", "fail() {") + bench_sh_part("# drop NAME", "# Our miner on AMD")

    def test_syntax(self):
        r = subprocess.run(["bash", "-n", os.path.join(HERE, "bench.sh")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_drop_leaves_a_miner_out_of_order(self):
        r = bash(self.HELPERS + 'ORDER=ours,srb; drop ours "hit check failed"; echo "ORDER=$ORDER"\n'
                 'unset ORDER; drop peak; echo "ORDER=$ORDER"\nORDER=srb,ours; drop peak; echo "ORDER=$ORDER"')
        out = r.stdout.splitlines()
        self.assertRegex(out[0], r"^\[bench\] \d\d:\d\d:\d\d skip ours: hit check failed$")
        self.assertEqual(out[1:], ["ORDER=srb", "ORDER=srb,ours", "ORDER=srb,ours"])

    def test_copy_rate_reads_the_hip_test_s_copy_line(self):
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "hip.log"), "w") as f:
            f.write("devices 1 (no error)\nmadd: 0 of 16777216 wrong\ncopy: 564 GB/s (read + write)\nPASS\n")
        self.assertEqual(bash(self.HELPERS + f"copy_rate {d}/hip.log").stdout, "564\n")
        self.assertEqual(bash(self.HELPERS + f"copy_rate {d}/none.log").stdout, "")

    def hitcheck(self, log_text):
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "verify.log"), "w") as f:
            f.write(log_text)
        r = bash(self.HELPERS + f"hitcheck {d}/verify.log; echo rc=$?", env={"VERIFY_SECS": "600"})
        line, rc = r.stdout.splitlines()
        self.assertLess(len(line), 400)          # Salad's log service drops long lines
        return line.split(" ", 2)[2], rc

    def test_hitcheck_line_from_verify_hits_json(self):
        res = {"file": "build", "hits": 2202, "verified": 400, "failed": 0, "salts": 277, "fails": [], "PASS": True,
               "device": {"fold": "x" * 300}, "saltSeenS": list(range(277))}
        self.assertEqual(self.hitcheck("warning: x\n" + json.dumps(res) + "\n"),
                         ("hitcheck PASS secs=600 hits=2202 verified=400 failed=0 salts=277", "rc=0"))
        res.update(failed=2, PASS=False, fails=[{"nonce": 1, "salt": 2, "why": "jackpot hash mismatch (fold/transcript)"}])
        line, rc = self.hitcheck(json.dumps(res))
        self.assertEqual(line, "hitcheck FAIL secs=600 hits=2202 verified=400 failed=2 salts=277 "
                               "why=jackpot hash mismatch (fold/transcript)")
        self.assertEqual(rc, "rc=1")
        self.assertEqual(b.hit_check(line)["why"], "jackpot hash mismatch (fold/transcript)")
        # PASS needs at least 20 verified and 3 salts too: verify-hits says so, and that's what counts.
        res.update(failed=0, PASS=False, fails=[], verified=5, hits=5, salts=1)
        self.assertEqual(self.hitcheck(json.dumps(res))[0],
                         "hitcheck FAIL secs=600 hits=5 verified=5 failed=0 salts=1")

    def test_hitcheck_says_why_there_is_no_result(self):
        self.assertEqual(self.hitcheck('{"error":"Error: hipErrorNoDevice"}\n'),
                         ("hitcheck FAIL secs=600 error=Error: hipErrorNoDevice", "rc=1"))
        self.assertEqual(self.hitcheck("Error: Cannot find module 'x'\n  at y\n" + "z" * 500 + "\n")[0],
                         "hitcheck FAIL secs=600 error=no result: " + "z" * 160)

    def test_sample_reads_the_cli_s_rate_line(self):
        # The line as the CLI prints it (earn/test/earnCli.test.js), with a thousands comma.
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "ours.log"), "w") as f:
            f.write("LLMJob Earn CLI v0.6.7\n⛏  93.8 TH/s · 1,234 accepted · 1 rejected · up 05m 00s\n")
        r = bash(bench_sh_part("say() {", "fail() {") + bench_sh_part("# One sample:", "run() {") +
                 "AMD=1; SMI=true; sample ours 75", cwd=d, env={"LC_ALL": "C"})
        self.assertRegex(r.stdout, r"sample ours t=75 hs=93800000000000 acc=1234 rej=1 gpu=$")


class TestBenchShStopAll(unittest.TestCase):
    """stop_all must match the command line each miner is started with. On 15 November PeakMiner was started as
    /opt/b/peak while stop_all looked for "./peak -o", so it kept mining through the SRBMiner and OneZeroMiner legs
    and they read a third to a half of normal (an RTX 4070 Ti Super and an RTX 5090)."""

    def test_each_pkill_pattern_matches_its_miner(self):
        src = read(os.path.join(HERE, "bench.sh"))
        stop = re.search(r"^stop_all\(\) \{(.*)\}$", src, re.M).group(1)
        pats = re.findall(r"pkill -f '([^']+)'|pkill -f (\S+);", stop)
        pats = [a or b for a, b in pats]
        peak = re.search(r"^peak\(\) \{(.*)\}$", src, re.M).group(1)
        self.assertTrue(any(re.search(p, peak) for p in pats), (pats, peak))
        for fn, exe in (("srb", "SRBMiner-MULTI"), ("wild", "wildrig-multi"), ("ozm", "onezerominer")):
            self.assertIn(exe, pats, fn)


class TestBenchShLoaded(unittest.TestCase):
    """bench.sh's "loaded" line: which core our CLI says it loaded. Needs only bash, sed and tr."""

    def loaded(self, log_text):
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "ours.log"), "w", encoding="utf-8", newline="") as f:
            f.write(log_text)
        part = bench_sh_part("say() {", "fail() {") + bench_sh_part("# Which core our CLI loaded", "run() {")
        r = bash(part.replace("/opt/b/", d.replace(os.sep, "/") + "/") + "loaded", env={"LC_ALL": "C"})
        shutil.rmtree(d, ignore_errors=True)
        line = r.stdout.strip()
        self.assertRegex(line, r"^\[bench\] \d\d:\d\d:\d\d loaded")
        return line.split(" ", 2)[2]

    def test_the_cuda_13_build(self):
        # The lines as the CLI prints them (earn/test/earnCli.test.js), the rate line with a carriage return.
        line = self.loaded("LLMJob Earn CLI v0.6.13\nPearl core: CUDA 13 build · driver 621, mining card is compute 12.0\n"
                           "\r⛏  371.3 TH/s · 4 accepted · 0 rejected · up 01m 00s")
        self.assertEqual(line, "loaded CUDA 13 build; driver 621, mining card is compute 12.0")
        self.assertEqual(b.parse(["[bench] 12:00:00 " + line])["loaded"], "CUDA 13 build")

    def test_a_cuda_13_build_that_could_not_start_counts_as_the_12_8_build(self):
        line = self.loaded("Pearl core: CUDA 13 build · driver 610, mining card is compute 12.0\n"
                           "Pearl core: CUDA 12.8 build · the CUDA 13 build could not start (x)\n")
        self.assertEqual(line, "loaded CUDA 12.8 build; the CUDA 13 build could not start (x)")
        self.assertEqual(b.parse(["[bench] 12:00:00 " + line])["loaded"], "CUDA 12.8 build")

    def test_an_old_driver_and_a_log_with_no_core_line(self):
        self.assertEqual(self.loaded("Pearl core: CUDA 12.8 build · driver 575 (the CUDA 13 build needs 580+)\n"),
                         "loaded CUDA 12.8 build; driver 575 (the CUDA 13 build needs 580+)")
        self.assertEqual(self.loaded("LLMJob Earn CLI v0.6.13\n"), "loaded")
        self.assertIsNone(b.parse(["[bench] 12:00:00 loaded"])["loaded"])

    def fold(self, leg, log_text):
        d = tempfile.mkdtemp()
        with open(os.path.join(d, f"{leg}.log"), "w", encoding="utf-8", newline="") as f:
            f.write(log_text)
        part = bench_sh_part("say() {", "fail() {") + bench_sh_part("# OURS_SRC=1: what the CLI said", "run() {")
        r = bash(part.replace("/opt/b/", d.replace(os.sep, "/") + "/") + f"foldline {leg}", env={"LC_ALL": "C"})
        shutil.rmtree(d, ignore_errors=True)
        return r.stdout.strip().split(" ", 2)[2]

    def test_the_fold_line_says_what_the_cli_said_about_the_fold(self):
        self.assertEqual(self.fold("ours", "[12:00:01] GPU 0 (NVIDIA GeForce RTX 3090): rotation fold on (experimental). "
                                           "Checking 24 hits\n\r⛏  1.0 TH/s · 0 accepted · 0 rejected · up 00m 01s\n"
                                           "[12:00:20] GPU 0 (NVIDIA GeForce RTX 3090): rotation fold passed its check "
                                           "(24 of 24 hits)\n"),
                         "fold ours rotation fold passed its check (24 of 24 hits)")
        self.assertEqual(self.fold("ours", "GPU 0: rotation fold asked for but not used: its file, "
                                           "pearl_rot_sm86.cubin, is not beside the Pearl core\n"),
                         "fold ours rotation fold asked for but not used: its file, pearl_rot_sm86.cubin, is not "
                         "beside the Pearl core")
        self.assertEqual(self.fold("ours0", "LLMJob Earn CLI v0.7.0\n"), "fold ours0 none")


# A dry run of bench.sh: every command it runs on a box is a stub here (apt-get, curl, the miners, nvidia-smi or
# rocminfo and amd-smi, git, npm, node, hip-clang), the box's folders are moved into a temporary one, and date
# and sleep share a fake clock, so a whole run takes a few seconds. The stubs log what they were asked to CALLS.
STUBS = {
    "apt-get": "exit 0",
    "md5sum": "cat >/dev/null",
    "sha256sum": "cat >/dev/null",
    "pkill": 'echo "pkill $*" >> "$CALLS"',
    "date": 'case "$*" in "+%s") cat "$CLOCK" ;; *%T*) "$REAL_DATE" -u -d "@$(cat "$CLOCK")" +%T ;; '
            '*) exec "$REAL_DATE" "$@" ;; esac',
    "sleep": '[ "$1" = infinity ] && { kill -TERM $PPID; exit 0; }\n'
             'echo $(( $(cat "$CLOCK") + ${1%.*} )) > "$CLOCK"; "$REAL_SLEEP" "${FAKE_REAL_SLEEP:-0.02}"',
    "curl": r'''out=; url=
while [ $# -gt 0 ]; do case "$1" in -o) out=$2; shift ;; -m|--retry) shift ;; -*) ;; *) url=$1 ;; esac; shift; done
case "$url" in http://127.0.0.1*) ;; *) echo "curl $url${out:+ -> $out}" >> "$CALLS" ;; esac
case "$url" in
  *127.0.0.1:21550*) echo '{"algorithms":[{"hashrate":{"gpu":{"total":80000000000000}},"shares":{"accepted":3,"rejected":0}}]}' ;;
  *127.0.0.1:4068*) echo '{"hashrate":40000000000000,"accepted":1,"rejected":0}' ;;
  *127.0.0.1:21551*) echo '{"hashrate":{"total":[60000000000000,0,0]},"results":{"shares_good":5,"shares_total":6}}' ;;
  *127.0.0.1:21552*) n=$(grep -c '^onezerominer ' "$CALLS"); [ "$n" -ge 1 ] || n=1; hs=$(echo "${FAKE_OZM_HS:-70000000000000}" | cut -d, -f"$n")
    [ -n "$hs" ] || hs=${FAKE_OZM_HS##*,}
    echo '{"algos":[{"total_hashrate":'"$hs"',"total_accepted_shares":4,"total_rejected_shares":1,"total_invalid_shares":1}]}' ;;
  *wildrig-multi-linux*) cp "$STUBS/miner" wildrig-multi && tar czf "$out" wildrig-multi && rm wildrig-multi ;;
  *onezerominer-linux*) mkdir -p onezerominer-linux && cp "$STUBS/miner" onezerominer-linux/onezerominer                 && tar czf "$out" onezerominer-linux && rm -rf onezerominer-linux ;;
  *SRBMiner*) mkdir -p SRBMiner-Multi-3-7-1 && cp "$STUBS/srbminer" SRBMiner-Multi-3-7-1/SRBMiner-MULTI \
                && tar czf "$out" SRBMiner-Multi-3-7-1 && rm -rf SRBMiner-Multi-3-7-1 ;;
  *peakminer*|*llmjob-earn-cli-linux) cp "$STUBS/miner" "$out" ;;
  *) : > "$out" ;;
esac''',
    "miner": 'echo "$(basename "$0") $*" >> "$CALLS"\n'
             '[ "$(basename "$0")" = onezerominer ] && [ -n "${FAKE_OZM_EXIT:-}" ] && { echo "CUDA error"; exit 3; }\n'
             '[ "$(basename "$0")" = cli ] && echo "[12:00:00] Pearl core: CUDA 13 build · driver 621, mining card is compute 12.0"\n'
             'echo "⛏  30.0 TH/s · 1 accepted · 0 rejected · up 00m 05s"\n'
             'exec "$REAL_SLEEP" 30',
    "srbminer": 'echo "srbminer $*" >> "$CALLS"\ncase " $* " in *" --list-devices "*) echo "GPU0 Radeon"; exit 0 ;; esac\n'
                'echo "SRBMiner-MULTI mining"; exec "$REAL_SLEEP" 30',
    "rocminfo": "printf 'Agent 1\\n  Name: AMD Ryzen 7\\n  Marketing Name: AMD Ryzen 7\\n  Device Type: CPU\\n"
                "Agent 2\\n  Name: gfx1201\\n  Marketing Name: AMD Radeon RX 9070 XT\\n  Device Type: GPU\\n'",
    "amd-smi": 'case "$1" in monitor) echo "GPU,POWER,GPU_TEMP" ;; esac',
    "clinfo": 'echo "Platform #0: AMD Accelerated Parallel Processing"',
    "git": r'''[ "$1" = -C ] && { cd "$2"; shift 2; }
echo "git $*" >> "$CALLS"
case "$1" in
  checkout) mkdir -p earn/native/amd earn/tuning/salad && : > earn/tuning/salad/amdtest_hip.cpp
    printf '#!/bin/bash\necho "build-amd.sh $*"\n[ "${FAKE_BUILD_RC:-0}" = 0 ] || { echo "error: fake"; exit 1; }\nmkdir -p build && : > build/pearl_core_hip.node\n' > earn/native/amd/build-amd.sh
    chmod +x earn/native/amd/build-amd.sh ;;
  rev-parse) echo 0123456789ab ;;
esac''',
    "npm": 'mkdir -p "$AMDTEST_NM/node_modules/node-addon-api" && : > "$AMDTEST_NM/node_modules/node-addon-api/napi.h"',
    "node": r'''case "$1" in
  -v) echo v22.22.0 ;;
  ../probes/verify-hits.js) echo "node $*" >> "$CALLS"; cat "$FAKE_VERIFY" ;;
  src/cli/earn-cli.js) echo "node $* | PEARL_CORE_VARIANT=$PEARL_CORE_VARIANT PEARL_CORE_PATH=$PEARL_CORE_PATH NODE_PATH=$NODE_PATH" >> "$CALLS"
    echo "LLMJob Earn CLI v0.6.7"; echo "⛏  93.8 TH/s · 4 accepted · 0 rejected · up 00m 05s"; exec "$REAL_SLEEP" 30 ;;
esac''',
    "clang++": r'''while [ $# -gt 0 ]; do [ "$1" = -o ] && out=$2; shift; done
printf '#!/bin/bash\necho "devices 1 (no error)"\necho "copy: 564 GB/s (read + write)"\necho PASS\n' > "$out"; chmod +x "$out"''',
    "ldd": 'echo "libamdhip64.so.7 => /opt/rocm/lib/libamdhip64.so.7 (0x0)"',
    "nvidia-smi": 'case "$*" in *power.draw*memory.used*) echo "100.5, 1800, 60, 9501, 100, 21, 1366" ;; '
                  '*power.draw*) echo "100.5, 1800, 60" ;; '
                  '*) echo "NVIDIA GeForce GTX 1660, 550.54, 120.00 W, 120.00 W, 6144 MiB, 7.5" ;; esac',
}
VERIFY_PASS = {"file": "build", "hits": 2202, "verified": 400, "failed": 0, "salts": 277, "fails": [], "PASS": True}


def dry_run(src, amd, env=None, verify=None, amdtest_src=None):
    """Runs bench.sh's text src with the stubs, as an AMD box or an NVIDIA one. Returns its output and the stubs'
    log, with the temporary folder shown as <T>."""
    t = tempfile.mkdtemp()
    stubs = os.path.join(t, "stubs")
    os.makedirs(stubs)
    for d in ("root", "b"):
        os.makedirs(os.path.join(t, d))
    for name, body in STUBS.items():
        if name == "nvidia-smi" and amd:
            continue
        with open(os.path.join(stubs, name), "w") as f:
            f.write("#!/bin/bash\n" + body + "\n")
        os.chmod(os.path.join(stubs, name), 0o755)
    src = (src.replace("/opt/b", f"{t}/b").replace("/root/", f"{t}/root/").replace("test -c /dev/dxg", "true")
           .replace("/opt/rocm-wsl/bin/amd-smi", f"{stubs}/amd-smi"))
    with open(os.path.join(t, "bench.sh"), "w") as f:
        f.write(src)
    amdtest = amdtest_src or read(os.path.join(HERE, "amdtest.sh"))
    with open(os.path.join(t, "amdtest.sh"), "w") as f:
        f.write(amdtest.replace("/root/", f"{t}/root/").replace("/opt/rocm/lib/llvm/bin/clang++", f"{stubs}/clang++")
                .replace("/opt/node", f"{t}/node"))
    with open(os.path.join(t, "verify.json"), "w") as f:
        f.write(json.dumps(verify or VERIFY_PASS) + "\n")
    with open(os.path.join(t, "clock"), "w") as f:
        f.write("1000000\n")
    e = {"PATH": f"{stubs}:/usr/bin:/bin", "HOME": f"{t}/root", "CALLS": f"{t}/calls", "CLOCK": f"{t}/clock",
         "STUBS": stubs, "REAL_DATE": shutil.which("date"), "REAL_SLEEP": shutil.which("sleep"),
         "AMDTEST_ROOT": f"{t}/llmjob", "AMDTEST_NM": f"{t}/nm", "FAKE_VERIFY": f"{t}/verify.json", "W": "prl1test"}
    e.update(env or {})
    p = subprocess.Popen(["bash", f"{t}/bench.sh"], cwd=t, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, start_new_session=True)
    try:
        out = p.communicate(timeout=120)[0]
    finally:
        try:
            os.killpg(p.pid, signal.SIGKILL)       # the miners' stubs, still waiting
        except ProcessLookupError:
            pass
    calls = read(f"{t}/calls") if os.path.exists(f"{t}/calls") else ""
    shutil.rmtree(t, ignore_errors=True)
    return out.replace(t, "<T>"), calls.replace(t, "<T>")


@unittest.skipUnless(shutil.which("jq") and shutil.which("timeout") and shutil.which("tar"), "needs jq, timeout, tar")
@unittest.skipIf(shutil.which("nvidia-smi", path="/usr/bin:/bin") or shutil.which("rocminfo", path="/usr/bin:/bin"),
                 "a real GPU tool would be found before the stubs")
class TestBenchShDryRun(unittest.TestCase):
    """bench.sh from start to end with stubs: what an NVIDIA box and an AMD box run, in order."""
    SRC = None

    @classmethod
    def setUpClass(cls):
        cls.SRC = read(os.path.join(HERE, "bench.sh"))

    def bench_lines(self, out):
        return [l for l in out.splitlines() if l.startswith("[bench] ")]

    def test_an_nvidia_box_runs_the_three_miners_as_before(self):
        out, calls = dry_run(self.SRC, amd=False, env={"ORDER": "peak,srb,ours", "OURS_SECS": "300"})
        rel = "https://github.com/super3/llmjob/releases/download/v0.6.13"
        self.assertEqual([l for l in calls.splitlines() if not l.startswith("pkill")], [
            "curl https://github.com/peakminer/peakminer/releases/download/v2.23.0/peakminer-2.23.0-linux-x86_64 -> peak",
            "curl https://github.com/doktor83/SRBMiner-Multi/releases/download/3.9.9/SRBMiner-Multi-3-9-9-Linux.tar.gz"
            " -> srb.tgz",
            f"curl {rel}/llmjob-earn-cli-linux -> llmjob-earn-cli-linux",
            f"curl {rel}/pearl_core.node -> pearl_core.node",
            f"curl {rel}/pearl_core_cu13.node -> pearl_core_cu13.node",
            # The rotation fold's cubins come with the release (eb0183ef, 16 Nov).
            *[f"curl {rel}/pearl_rot_sm{a}.cubin -> pearl_rot_sm{a}.cubin" for a in ("86", "89", "120", "120w")],
            "peak -o stratum+tcp://prl-us.kryptex.network:7048 -u prl1test.bench-peak -p x -c pearl",
            "peak -o stratum+tcp://prl-us.kryptex.network:7048 -u prl1test.bench-peak -p x -c pearl",
            "srbminer --algorithm-gpu pearlhash --pool prl-us.kryptex.network:7048 --wallet prl1test/bench-srb --worker "
            "bench-srb --disable-cpu --api-enable --api-port 21550",
            "cli -a prl1test --mode mining -w bench-ours --no-report --no-serve --no-update --pool prl-us.kryptex.network:7048"])
        self.assertNotIn("src/cli/earn-cli.js", calls)
        lines = self.bench_lines(out)
        self.assertIn("card NVIDIA GeForce GTX 1660, 550.54, 120.00 W, 120.00 W, 6144 MiB, 7.5", lines[0])
        self.assertIn("ready PeakMiner 2.23.0, SRBMiner 3.9.9, ours v0.6.13", lines[1])
        # Each sample's gpu= has the memory readings after power, clock and temperature, memory in use last.
        samples = [l for l in lines if " sample " in l]
        self.assertTrue(samples)
        self.assertTrue(all(l.endswith(" gpu=100.5,1800,60,9501,100,21,1366") for l in samples), samples[:2])
        self.assertEqual([l.split(" ", 2)[2] for l in lines if " start " in l],
                         ["start peak 60s", "start peak 300s", "start srb 300s", "start ours 300s"])
        r = b.parse(lines)
        self.assertTrue(r["done"])
        self.assertEqual(b.figure(r["miners"]["peak"]), (40.0, None))
        self.assertEqual(b.figure(r["miners"]["srb"]), (80.0, None))
        self.assertEqual(b.figure(r["miners"]["ours"]), (30.0, None))
        # Which core our CLI loaded, from its own log, once ours has run.
        self.assertIn("loaded CUDA 13 build; driver 621, mining card is compute 12.0", [l.split(" ", 2)[2] for l in lines])
        self.assertEqual(r["loaded"], "CUDA 13 build")

    def test_an_amd_box_builds_and_checks_our_core_then_runs_it_and_srbminer(self):
        out, calls = dry_run(self.SRC, amd=True, env={"ORDER": "ours,srb", "OURS_SECS": "300",
                                                      "BASE_SHA": "0123456789abcdef", "VERIFY_SECS": "600"})
        self.assertNotIn("peakminer", calls)         # PeakMiner isn't downloaded or run
        self.assertFalse([l for l in calls.splitlines() if l.startswith("peak ")])
        self.assertIn("git fetch -q --depth 1 origin 0123456789abcdef", calls)
        self.assertIn("node ../probes/verify-hits.js build/pearl_core_hip.node 600", calls)
        self.assertIn("node src/cli/earn-cli.js --address prl1test --mode mining --pool prl-us.kryptex.network:7048 "
                      "-w bench-ours --no-report --no-serve --no-update | PEARL_CORE_VARIANT=amd PEARL_CORE_PATH="
                      "<T>/llmjob/earn/native/amd/build/pearl_core_hip.node NODE_PATH=<T>/nm/node_modules", calls)
        self.assertIn("srbminer --algorithm-gpu pearlhash --pool prl-us.kryptex.network:7048 --wallet prl1test/bench-srb "
                      "--worker bench-srb --disable-cpu --api-enable --api-port 21550 --disable-gpu-nvidia "
                      "--disable-gpu-intel", calls)
        self.assertIn("pkill -f src/cli/earn-cli\\.js", calls)
        lines = self.bench_lines(out)
        bodies = [l.split(" ", 2)[2] for l in lines]
        self.assertIn("card AMD Radeon RX 9070 XT, ?, , , ? MiB, gfx1201", bodies)
        self.assertIn("copy 564 GB/s", bodies)
        self.assertIn("hitcheck PASS secs=600 hits=2202 verified=400 failed=0 salts=277", bodies)
        self.assertIn("ready SRBMiner 3.9.9, ours HIP core 0123456789ab for gfx1201", bodies)
        self.assertEqual([x for x in bodies if x.startswith("start ")],
                         ["start build gfx1201", "start hitcheck 600s", "start ours 60s", "start ours 300s",
                          "start srb 300s"])
        self.assertTrue(all(len(l) < 400 for l in lines))
        r = self.parse_amd(lines)
        self.assertEqual(r["hitcheck"]["salts"], 277)
        self.assertEqual(TestBenchAMD.a.figure(r["miners"]["ours"]), (93.8, None))
        self.assertEqual(TestBenchAMD.a.figure(r["miners"]["srb"]), (80.0, None))

    # Where the driver's OpenCL library is (here /bin/sh stands in for it), WildRig runs.
    OPENCL = "/usr/lib/wsl/lib/libnvidia-opencl.so*"
    NO_OPENCL = [("/usr/lib/x86_64-linux-gnu/libnvidia-opencl.so*", "/nonexistent/a"),
                 ("/usr/lib64/libnvidia-opencl.so*", "/nonexistent/b"), (OPENCL, "/nonexistent/c")]

    def without_opencl(self):
        src = self.SRC
        for a, b in self.NO_OPENCL:
            src = src.replace(a, b)
        return src

    def test_an_nvidia_pc_with_two_cards_stops_before_a_miner_is_fetched(self):
        real = STUBS["nvidia-smi"]
        self.addCleanup(STUBS.__setitem__, "nvidia-smi", real)
        STUBS["nvidia-smi"] = real + "\n" + real
        out, calls = dry_run(self.SRC, amd=False)
        bodies = [l.split(" ", 2)[2] for l in self.bench_lines(out)]
        self.assertEqual(bodies[-2:], ["FAIL 2 cards on this PC, and a row is one card", "all done"])
        self.assertNotIn("SRBMiner", calls)

    def test_an_nvidia_box_without_opencl_leaves_wildrig_out(self):
        # Salad's PCs run containers in WSL2, whose NVIDIA driver has no OpenCL (a 3090 Ti, 9 November).
        out, calls = dry_run(self.without_opencl(), amd=False, env={"ORDER": "ours,peak,srb,wild,ozm"})
        # Not downloaded or run. stop_all still pkills it, as it does every miner.
        self.assertNotIn("wild.tgz", calls)
        self.assertEqual([l for l in calls.splitlines() if l.startswith("wildrig-multi ")], [])
        bodies = [l.split(" ", 2)[2] for l in self.bench_lines(out)]
        self.assertIn("skip wild: no OpenCL", bodies)
        self.assertNotIn("start wild 300s", bodies)
        self.assertEqual(b.parse(self.bench_lines(out))["skipped"], {"wild": "no OpenCL"})

    # The library in any one of the three places is enough. The check used to be one ls over
    # all three, which fails when any is missing, so every NVIDIA box read as "no OpenCL".
    def test_the_opencl_library_in_any_one_place_is_enough(self):
        for i, (path, _) in enumerate(self.NO_OPENCL):
            with self.subTest(path=path):
                src = self.SRC
                for j, (a, b) in enumerate(self.NO_OPENCL):
                    src = src.replace(a, "/bin/sh" if i == j else b)
                out, calls = dry_run(src, amd=False, env={"ORDER": "ours,wild"})
                bodies = [l.split(" ", 2)[2] for l in self.bench_lines(out)]
                self.assertNotIn("skip wild: no OpenCL", bodies)
                self.assertIn("wildrig-multi --algo pearlhash", calls)

    def test_an_nvidia_box_runs_wildrig_and_onezerominer_when_the_order_names_them(self):
        src = self.without_opencl().replace("/nonexistent/c", "/bin/sh")
        out, calls = dry_run(src, amd=False, env={"ORDER": "ours,peak,srb,wild,ozm", "OURS_SECS": "300"})
        self.assertIn("curl https://github.com/andru-kun/wildrig-multi/releases/download/0.52.3/"
                      "wildrig-multi-linux-0.52.3.tar.gz -> wild.tgz", calls)
        self.assertIn("curl https://github.com/OneZeroMiner/onezerominer/releases/download/v1.8.7/"
                      "onezerominer-linux-1.8.7.tar.gz -> ozm.tgz", calls)
        self.assertIn("wildrig-multi --algo pearlhash --url stratum+tcp://prl-us.kryptex.network:7048 "
                      "--user prl1test.bench-wild --pass x --api-port 21551", calls)
        self.assertIn("onezerominer -a pearl -w prl1test --worker bench-ozm "
                      "-o stratum+tcp://prl-us.kryptex.network:7048 --api-port 21552", calls)
        lines = self.bench_lines(out)
        self.assertIn("ready PeakMiner 2.23.0, SRBMiner 3.9.9, WildRig 0.52.3, OneZeroMiner 1.8.7, ours v0.6.13", lines[1])
        self.assertEqual([l.split(" ", 2)[2] for l in lines if " start " in l],
                         ["start ours 60s", "start ours 300s", "start peak 300s", "start srb 300s", "start wild 300s",
                          "start ozm 300s"])
        self.assertIn("pkill -f wildrig-multi", calls)
        self.assertIn("pkill -f onezerominer", calls)
        r = b.parse(lines)
        self.assertTrue(r["done"])
        self.assertEqual(b.figure(r["miners"]["wild"]), (60.0, None))
        self.assertEqual(b.figure(r["miners"]["ozm"]), (70.0, None))
        # Rejected is WildRig's total less its good shares, and OneZeroMiner's rejected plus invalid.
        self.assertEqual(r["miners"]["wild"]["samples"][-1]["rej"], "1")
        self.assertEqual(r["miners"]["ozm"]["samples"][-1]["rej"], "2")

    def ozm_run(self, **env):
        out, calls = dry_run(self.SRC, amd=False, env=dict({"ORDER": "ours,ozm", "OURS_SECS": "300"}, **env))
        lines = self.bench_lines(out)
        bodies = [l.split(" ", 2)[2] for l in lines]
        return lines, bodies, [l for l in calls.splitlines() if l.startswith("onezerominer ")]

    # OneZeroMiner at 0 H/s for a whole leg (RTX 3080, 3070 Ti and 4080, 10 December): it runs once more, and the
    # second leg's rate is its figure.
    def test_a_competitor_leg_with_no_rate_at_all_runs_again_and_its_rate_counts(self):
        lines, bodies, starts = self.ozm_run(FAKE_OZM_HS="0,70000000000000")
        self.assertEqual([x for x in bodies if x.startswith("start ")],
                         ["start ours 60s", "start ours 300s", "start ozm 300s", "start ozm 300s"])
        self.assertIn("retry ozm: no rate in 300s, restarting it", bodies)
        self.assertEqual(len(starts), 2)
        self.assertEqual(bodies[-1], "all done")
        r = b.parse(lines)
        self.assertEqual(b.figure(r["miners"]["ozm"]), (70.0, None))
        first = r["miners"]["ozm"]["retry"]["first"]
        self.assertTrue(first and all(x["th"] == 0.0 for x in first))
        self.assertEqual(r["miners"]["ozm"]["retry"]["why"], "no rate in 300s, restarting it")

    def test_a_retry_that_also_shows_no_rate_is_no_rate_and_is_not_retried_again(self):
        lines, bodies, starts = self.ozm_run(FAKE_OZM_HS="0")
        self.assertEqual([x for x in bodies if x.startswith("retry ")], ["retry ozm: no rate in 300s, restarting it"])
        self.assertEqual(len(starts), 2)
        r = b.parse(lines)
        self.assertEqual(b.figure(r["miners"]["ozm"]), (None, "no rate"))
        self.assertIn("retry", r["miners"]["ozm"])

    def test_a_leg_with_a_rate_is_not_retried(self):
        lines, bodies, starts = self.ozm_run()
        self.assertFalse([x for x in bodies if x.startswith("retry ")])
        self.assertEqual(len(starts), 1)
        self.assertEqual(b.figure(b.parse(lines)["miners"]["ozm"]), (70.0, None))

    def test_a_miner_that_exits_is_not_retried_and_did_not_start(self):
        # A slower clock here, so the stub has exited before the leg's first sample at t=15.
        lines, bodies, starts = self.ozm_run(FAKE_OZM_EXIT="1", FAKE_REAL_SLEEP="0.3", OURS_SECS="30")
        self.assertFalse([x for x in bodies if x.startswith("retry ")])
        self.assertEqual(len(starts), 1)
        self.assertTrue([x for x in bodies if x.startswith("exited ozm t=15: rc=3")])
        r = b.parse(lines)
        self.assertEqual(b.figure(r["miners"]["ozm"]), (None, "didn't start"))
        self.assertNotIn("retry", r["miners"]["ozm"])

    def test_an_amd_box_runs_wildrig_but_not_onezerominer(self):
        out, calls = dry_run(self.SRC, amd=True, env={"ORDER": "ours,srb,wild,ozm", "OURS_SECS": "300",
                                                      "BASE_SHA": "0123456789abcdef"})
        # NVIDIA only: not downloaded or run. stop_all still pkills it, as it does every miner.
        self.assertNotIn("ozm.tgz", calls)
        self.assertEqual([l for l in calls.splitlines() if l.startswith("onezerominer ")], [])
        self.assertIn("wildrig-multi --algo pearlhash", calls)
        bodies = [l.split(" ", 2)[2] for l in self.bench_lines(out)]
        self.assertIn("ready SRBMiner 3.9.9, WildRig 0.52.3, ours HIP core 0123456789ab for gfx1201", bodies)
        self.assertEqual([x for x in bodies if x.startswith("start ") and "s" == x[-1]][-3:],
                         ["start ours 300s", "start srb 300s", "start wild 300s"])

    def parse_amd(self, lines):
        if not hasattr(TestBenchAMD, "a"):
            TestBenchAMD.setUpClass()
        return TestBenchAMD.a.parse(lines)

    def test_an_amd_box_whose_hit_check_fails_runs_srbminer_only(self):
        bad = dict(VERIFY_PASS, failed=1, PASS=False, fails=[{"why": "seed chain mismatch"}])
        out, calls = dry_run(self.SRC, amd=True, verify=bad, env={"ORDER": "ours,srb", "BASE_SHA": "abc"})
        self.assertNotIn("earn-cli.js --address", calls)
        bodies = [l.split(" ", 2)[2] for l in self.bench_lines(out)]
        self.assertIn("hitcheck FAIL secs=600 hits=2202 verified=400 failed=1 salts=277 why=seed chain mismatch", bodies)
        self.assertIn("skip ours: hit check failed", bodies)
        self.assertIn("ready SRBMiner 3.9.9", bodies)
        self.assertEqual([x for x in bodies if x.startswith("start srb")], ["start srb 60s", "start srb 300s"])
        self.assertEqual(bodies[-1], "all done")
        r = self.parse_amd(self.bench_lines(out))
        self.assertIsNone(r["fail"])
        self.assertEqual(r["skipped"], {"ours": "hit check failed"})

    def test_an_amd_box_whose_core_does_not_build_runs_srbminer_only(self):
        out, calls = dry_run(self.SRC, amd=True, env={"ORDER": "srb,ours", "BASE_SHA": "abc", "FAKE_BUILD_RC": "1"})
        self.assertNotIn("verify-hits", calls)
        bodies = [l.split(" ", 2)[2] for l in self.bench_lines(out)]
        self.assertIn("skip ours: build failed", bodies)
        self.assertEqual([x for x in bodies if x.startswith("start ")],
                         ["start build gfx1201", "start srb 60s", "start srb 300s"])

    def test_an_amd_box_with_no_base_sha_fails(self):
        out, _ = dry_run(self.SRC, amd=True, env={"ORDER": "ours,srb"})
        bodies = [l.split(" ", 2)[2] for l in self.bench_lines(out)]
        self.assertEqual(bodies[-2:], ["FAIL no BASE_SHA", "all done"])


class TestBenchToolsMoved(unittest.TestCase):
    """The tools moved from tuning/salad to earn/tuning/salad on 7 November; a BENCH_COMMIT from before then is
    fetched from the old folder."""

    def test_a_miner_that_quits_with_no_output_counts_as_not_starting(self):
        # SRBMiner 3.8.6 on a 2080 Ti, 9 November: "exited srb t=15:" and nothing after it, which read as "not run".
        b = load_bench(BENCH_SET="rtx")
        r = b.parse(["[bench] 18:21:13 start srb 300s", "[bench] 18:21:28 exited srb t=15:"])
        self.assertEqual(b.figure(r["miners"]["srb"]), (None, "didn't start"))
        r = b.parse(["[bench] 18:21:28 exited srb t=15: rc=1 "])
        self.assertEqual(r["miners"]["srb"]["exited"], "rc=1")

    def test_salad_dir(self):
        b = load_bench(BENCH_COMMIT="c0ffee")
        self.assertEqual(b.salad_dir(""), "earn/tuning/salad")
        self.assertEqual(b.salad_dir("0" * 40), "earn/tuning/salad")      # a commit this checkout doesn't have
        repo = os.path.join(HERE, "..", "..", "..")
        has = lambda rev: subprocess.run(["git", "-C", repo, "rev-parse", "--verify", "-q", rev + "^{commit}"],
                                         capture_output=True).returncode == 0
        if has("HEAD"):
            self.assertEqual(b.salad_dir("HEAD"), "earn/tuning/salad")
        if has("v0.6.13"):                                                   # the last release before the move
            self.assertEqual(b.salad_dir("v0.6.13"), "tuning/salad")


if __name__ == "__main__":
    unittest.main()
