# Tests for watcher.py's rules, with Salad, the pool and the clock faked.
# Run: python3 -m unittest discover -s earn/tuning/salad
import importlib.util, io, json, os, re, shutil, subprocess, tempfile, time, unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = tempfile.mkdtemp()
os.environ["SALAD_MINE_DIR"] = TMP
os.environ["PRL_WALLET"] = "prl1" + "q" * 59
spec = importlib.util.spec_from_file_location("watcher", os.path.join(os.path.dirname(os.path.abspath(__file__)), "watcher.py"))
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)

T0 = 1_800_000_000.0
USD_TH_HR = 0.00117
PRICE = 1.39
CLASSES = {
    "RTX 4080 (16 GB)": {"id": "c4080", "prices": {"batch": 0.11, "low": 0.15, "medium": 0.19, "high": 0.23}},
    "RTX 2060 (6 GB)": {"id": "c2060", "prices": {"batch": 0.02, "low": 0.03, "medium": 0.04, "high": 0.05}},
    "RTX 4070 (12 GB)": {"id": "c4070", "prices": {"batch": 0.07, "low": 0.09, "medium": 0.123, "high": 0.15}},
    "RTX 3060 Ti (8 GB)": {"id": "c3060ti", "prices": {"batch": 0.035, "low": 0.047, "medium": 0.06, "high": 0.07}},
}


class Fake:
    """Answers HTTP calls by (method, URL regex); the last route added wins."""
    def __init__(self):
        self.calls, self.routes = [], []

    def on(self, method, frag, resp):
        self.routes.insert(0, (method, frag, resp))

    def __call__(self, method, url, body=None, ctype="application/json", timeout=60, headers=None):
        self.calls.append((method, url, body))
        self.headers = headers
        for m, frag, resp in self.routes:
            if m == method and re.search(frag, url):
                return resp(body) if callable(resp) else resp
        return 200, {}

    def made(self, method, frag):
        return [c for c in self.calls if c[0] == method and re.search(frag, c[1])]


# The box command's sed and shell run on Salad's Linux boxes; a host without sh (Windows) skips the tests that run them.
HAS_SH = bool(shutil.which("sh")) and os.path.exists("/bin/sh")
needs_sh = unittest.skipUnless(HAS_SH, "needs sh, as the boxes have")


def shown(row):
    """A Markdown table row as a chat window shows it: without bold marks or the backslashes before stars, and a
    link as its text."""
    return re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", row.replace("**", "").replace("\\*", "*"))


class Base(unittest.TestCase):
    def setUp(self):
        for f in os.listdir(TMP):
            os.remove(os.path.join(TMP, f))
        self.clock = [T0]
        w.now = lambda: self.clock[0]
        self.http = Fake()
        w.http = self.http
        self.x = w.W()
        self.x.cfg = dict(w.DEFAULT_CFG)
        st = self.x.st
        st["classes"], st["classes_t"] = CLASSES, T0 + 10 ** 6
        st["mkt"], st["mkt_t"] = {"price": PRICE, "prl_th_hr": USD_TH_HR / PRICE, "usd_th_hr": USD_TH_HR}, T0 + 10 ** 6
        self.http.on("POST", "/containers$", (201, {}))

    def group(self, cls="RTX 4080 (16 GB)", pri="batch", status="running"):
        self.assertTrue(self.x.create(cls, pri))
        g = list(self.x.st["groups"].values())[-1]
        g["status"] = status
        return g

    def step(self, g, minutes, machine=None):
        """Advance the clock and run the rules with the group on `machine` (None: no PC)."""
        self.clock[0] += minutes * 60
        g["has_pc"], g["_machine"] = machine is not None, machine
        if machine:
            g["instance"] = "inst-" + machine
        self.x.rules(g, self.clock[0])

    def mine(self, g, machine, ths, minutes, shares=True):
        """Mine on `machine` at `ths`: one reading (and a share, unless shares=False) and one round a minute."""
        for _ in range(minutes):
            self.clock[0] += 60
            g["readings"].append([self.clock[0], machine, float(ths), 0])
            if shares:
                g["last_share"] = self.clock[0]
            g["has_pc"], g["_machine"], g["instance"] = True, machine, "inst-" + machine
            self.x.rules(g, self.clock[0])
            if g["ended"] or g["machine"] is None:
                return

    def events(self):
        try:
            with open(os.path.join(TMP, "events.log"), encoding="utf-8") as f:
                return f.read()
        except FileNotFoundError:
            return ""


class TestCommand(Base):
    def test_command_sets_worker_wallet_and_version(self):
        cmd = w.cmd_for("biz-rtx4080", "prl1abc", "v0.5.13")
        self.assertIn("s/^WORKER=__WORKER__$/WORKER=biz-rtx4080/", cmd)
        self.assertIn("s/^W=prl1.*$/W=prl1abc/", cmd)
        self.assertNotIn("; curl", cmd)  # Salad refuses "; curl"
        self.assertNotIn("VER=", cmd)
        self.assertIn("s/^VER=v0.5.13;/VER=v0.5.14;/", w.cmd_for("biz-rtx4080", "prl1abc", "v0.5.14"))

    def test_slug(self):
        self.assertEqual(w.slug("RTX 4080 (16 GB)"), "rtx4080")
        self.assertEqual(w.slug("RTX 4070 Ti (12 GB)"), "rtx4070ti")

    def test_create_body(self):
        self.group()
        body = self.http.made("POST", "/containers$")[0][2]
        self.assertEqual(body["name"], "biz-rtx4080")
        self.assertEqual(body["container"]["image"], "nvidia/cuda:12.2.2-base-ubuntu22.04")
        self.assertEqual(body["container"]["priority"], "batch")
        self.assertEqual(body["container"]["resources"]["gpu_classes"], ["c4080"])
        self.assertEqual((body["restart_policy"], body["autostart_policy"], body["replicas"]), ("always", True, 1))

    # The lines of box.sh (at BOX's commit) that an AMD box's command changes.
    AMD_LINES = "  nvidia-smi --query-gpu=index,name,driver_version,power.limit,clocks.max.sm,compute_cap --format=csv,noheader | sed 's/^/[card] /'\n  declare -A dl; for f in llmjob-earn-cli-linux pearl_core.node pearl_core_cu13.node; do   # all three at once\nif [ ! -f $D/tools ]; then\nN=$(nvidia-smi -L | wc -l)\nCC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' .')\n    release) cp $D/rel/pearl_core.node $D/rel/pearl_core_cu13.node $R/ ;;\n  [ $((tick % 5)) = 0 ] && nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,utilization.gpu --format=csv,noheader,nounits |\n"

    def amd_box(self, cmd):
        if not HAS_SH:
            self.skipTest("needs sh, as the boxes have")
        import subprocess
        sed = re.search(r"(sed .*?) > /root/box\.sh", cmd).group(1)
        out = subprocess.run(["sh", "-c", sed], input=self.AMD_LINES, capture_output=True, encoding="utf-8")
        self.assertEqual(out.returncode, 0, out.stderr)
        return out.stdout

    def test_downloads_retry_20_times_10_s_apart(self):
        if not HAS_SH:
            self.skipTest("needs sh, as the boxes have")
        import subprocess
        line = '    curl -fsSL --retry 3 -o $D/rel/$f "$REL/$f" & dl[$f]=$!\n'
        for amd in (False, True):
            cmd = w.cmd_for("biz-rtx4080", "prl1abc", "v0.6.13", XMR, 0, "prl-us.kryptex.network:7048", amd=amd)
            sed = re.search(r"(sed .*?) > /root/box\.sh", cmd).group(1)
            out = subprocess.run(["sh", "-c", sed], input=line, capture_output=True, encoding="utf-8").stdout
            self.assertEqual(out, '    curl -fsSL --retry 20 --retry-delay 10 -o $D/rel/$f "$REL/$f" & dl[$f]=$!\n')

    def test_slug_and_is_amd(self):
        self.assertEqual(w.slug("AMD RX 9070 XT (16GB)"), "rx9070xt")
        self.assertEqual(w.slug("AMD RX 7900 XT (20GB)"), "rx7900xt")
        self.assertTrue(w.is_amd("biz-rx9070xt-2"))
        self.assertFalse(w.is_amd("biz-rtx4080"))

    def test_an_amd_box_runs_the_amd_core_and_needs_no_nvidia_smi(self):
        out = self.amd_box(w.cmd_for("biz-rx9070xt", "prl1abc", "v0.6.8", XMR, 0, "prl-us.kryptex.network:7048", amd=True))
        self.assertNotIn("nvidia-smi", out)
        self.assertIn('echo "[card] 0, $(rocminfo 2>/dev/null | grep -m1 -oE "AMD Radeon[ A-Za-z0-9]+")', out)
        self.assertIn("for f in pearl_core_hip.node llmjob-earn-cli-linux ", out)
        self.assertIn("release) cp $D/rel/pearl_core_hip.node $D/rel/pearl_core.node ", out)
        self.assertIn("\nN=1\n", out)
        self.assertIn("if false; then", out)   # no CUDA build tools
        self.assertIn("&& true --query-gpu=index,clocks.sm", out)
        self.assertIn("--core amd", w.cmd_for("biz-rx9070xt", "prl1abc", "v0.6.8", amd=True))
        # An NVIDIA box's command leaves these lines alone.
        self.assertEqual(self.amd_box(w.cmd_for("biz-rtx4080", "prl1abc", "v0.6.6", kryptex="prl-us.kryptex.network:7048")), self.AMD_LINES)

    def test_an_amd_group_gets_the_rocm_image_v0_6_8_and_no_gemma(self):
        self.x.cfg["llm"] = True
        self.x.st["classes"]["AMD RX 9070 XT (16GB)"] = {"id": "c9070", "prices": {"batch": 0.07, "low": 0.11,
                                                                                   "medium": 0.155, "high": 0.196}}
        self.assertTrue(self.x.create("AMD RX 9070 XT (16GB)", "batch"))
        body = self.http.made("POST", "/containers$")[-1][2]
        self.assertEqual(body["name"], "biz-rx9070xt")
        self.assertEqual(body["container"]["image"], "rocm/dev-ubuntu-24.04:7.2")
        cmd = body["container"]["command"][2]
        self.assertIn("--core amd", cmd)
        self.assertIn("s/^VER=v0.5.13;/VER=v0.6.8;/", cmd)
        self.assertNotIn("--mode auto", cmd)
        g = list(self.x.st["groups"].values())[-1]
        self.assertEqual((g["ver"], g["llm"]), ("v0.6.8", False))
        # Gemma stays off it: llm_sync doesn't keep trying to turn it on.
        self.x.llm_sync([g], w.now() + 3600)
        self.assertEqual(len(self.http.made("PATCH", "/containers/biz-rx9070xt")), 0)
        # An NVIDIA group still gets Gemma and its own image.
        self.assertTrue(self.x.create("RTX 4080 (16 GB)", "batch"))
        nv = self.http.made("POST", "/containers$")[-1][2]
        self.assertEqual(nv["container"]["image"], "nvidia/cuda:12.2.2-base-ubuntu22.04")
        self.assertIn("--mode auto", nv["container"]["command"][2])

    def test_a_name_salad_still_holds_is_skipped(self):
        self.http.on("POST", "/containers$", lambda b: (400, {"type": "name_conflict"}) if b["name"] == "biz-rtx4080"
                     else (201, {}))
        self.assertTrue(self.x.create("RTX 4080 (16 GB)", "low"))
        names = [c[2]["name"] for c in self.http.made("POST", "/containers$")]
        self.assertEqual(names, ["biz-rtx4080", "biz-rtx4080-2"])
        body = self.http.made("POST", "/containers$")[1][2]
        self.assertIn("WORKER=biz-rtx4080-2/", body["container"]["command"][2])

    def test_live_groups_dont_use_up_the_name_retries(self):
        # 9 live groups and Salad still holding biz-rtx4080 to biz-rtx4080-12, as on 2026-10-11
        for i in range(9):
            self.x.st["groups"][f"g{i}"] = {"name": f"biz-other-{i}", "ended": None}
        held = {"biz-rtx4080"} | {f"biz-rtx4080-{i}" for i in range(2, 13)}
        self.http.on("POST", "/containers$", lambda b: (400, {"type": "name_conflict"}) if b["name"] in held
                     else (201, {}))
        self.assertTrue(self.x.create("RTX 4080 (16 GB)", "low"))
        self.assertEqual(self.http.made("POST", "/containers$")[-1][2]["name"], "biz-rtx4080-13")

    def test_names_of_deleted_groups_are_skipped_too(self):
        # 21 deleted 4080 groups, all names still held by Salad, as on 2026-10-12
        names = ["biz-rtx4080"] + [f"biz-rtx4080-{i}" for i in range(2, 22)]
        for n in names:
            self.x.st["groups"][n] = {"name": n, "ended": T0}
        self.http.on("POST", "/containers$", lambda b: (400, {"type": "name_conflict"}) if b["name"] in names
                     else (201, {}))
        self.assertTrue(self.x.create("RTX 4080 (16 GB)", "low"))
        self.assertEqual([c[2]["name"] for c in self.http.made("POST", "/containers$")], ["biz-rtx4080-22"])

    def test_name_retries_stop_after_20(self):
        self.http.on("POST", "/containers$", (400, {"type": "name_conflict"}))
        self.assertFalse(self.x.create("RTX 4080 (16 GB)", "low"))
        self.assertEqual(len(self.http.made("POST", "/containers$")), 21)

    def test_second_group_of_a_class_gets_its_own_name(self):
        self.group()
        self.group()
        self.assertEqual(self.http.made("POST", "/containers$")[1][2]["name"], "biz-rtx4080-2")


class TestMargin(Base):
    def test_margin_is_profit_over_earnings(self):
        earn = 199 * USD_TH_HR
        self.assertAlmostEqual(self.x.margin("RTX 4080 (16 GB)", "medium"), (earn - 0.19) / earn)


class TestRule2NoPc(Base):
    def test_moves_up_after_10_min(self):
        g = self.group(status="deploying")
        self.step(g, 9)
        self.assertFalse(self.http.made("PATCH", ""))
        self.step(g, 2)
        patch = self.http.made("PATCH", "/containers/biz-rtx4080")
        self.assertEqual(patch[0][2], {"container": {"priority": "low"}})
        self.assertEqual((g["pri"], g["price"]), ("low", 0.15))

    def test_waits_while_pending(self):
        g = self.group(status="pending")
        self.step(g, 15)
        self.assertFalse(self.http.made("PATCH", ""))

    def test_the_10_minutes_start_when_the_image_is_ready(self):
        g = self.group(status="pending")
        self.step(g, 15)
        g["status"] = "deploying"
        self.step(g, 9)
        self.assertFalse(self.http.made("PATCH", ""))
        self.step(g, 2)
        self.assertTrue(self.http.made("PATCH", ""))

    def test_deletes_when_no_higher_priority_clears_10_percent(self):
        g = self.group(pri="medium", status="deploying")  # high is +2% for a 4080
        self.step(g, 11)
        self.assertTrue(self.http.made("DELETE", "/containers/biz-rtx4080"))
        self.assertEqual(g["end_kind"], "released")


class TestRestartAfterTopUp(Base):
    def test_a_restarted_group_gets_20_fresh_minutes_to_find_a_pc(self):
        g = self.group(pri="medium")  # high is +2% for a 4080: 20 minutes with no PC deletes it
        self.step(g, 1, "m1")
        self.step(g, 5, None)          # lost its PC; credit runs out and Salad stops it
        g["status"] = "stopped"
        self.x.st["credits_out"].append(w.ORG)
        self.step(g, 600, None)        # 10 hours stopped
        self.assertIsNone(g["ended"])
        self.x.restart_stopped([g], self.clock[0])
        self.assertTrue(self.http.made("POST", "/containers/biz-rtx4080/start"))
        self.assertEqual(self.x.st["credits_out"], [])
        g["status"] = "running"
        self.step(g, 1, None)
        self.assertIsNone(g["ended"])  # until 31 October this deleted it at once
        self.step(g, 20, None)
        self.assertEqual(g["end_kind"], "released")


class TestRule3LostPc(Base):
    def test_moves_up_20_min_after_losing_its_pc_then_deletes_when_nothing_higher_clears(self):
        g = self.group()  # batch; low clears 10% for a 4080, medium too, high doesn't
        self.step(g, 1, "m1")
        self.step(g, 5, None)
        self.step(g, 21, None)
        self.assertEqual(self.http.made("PATCH", "/containers/biz-rtx4080")[0][2], {"container": {"priority": "low"}})
        self.assertIsNone(g["ended"])
        self.step(g, 19, None)  # 20 more minutes at low before the next step
        self.assertEqual(len(self.http.made("PATCH", "")), 1)
        self.step(g, 2, None)
        self.assertEqual(g["pri"], "medium")
        self.step(g, 21, None)
        self.assertEqual(g["end_kind"], "released")
        self.assertIn("no PC since losing one 20 min ago, moved to low", self.events())

    def test_a_refused_priority_change_waits_for_the_next_round(self):
        g = self.group()
        self.step(g, 1, "m1")
        self.step(g, 5, None)
        self.http.on("PATCH", "/containers/biz-rtx4080", (400, {}))
        self.step(g, 21, None)
        self.assertIsNone(g["ended"])
        self.assertEqual(g["pri"], "batch")

    def test_deletes_20_min_after_losing_its_pc(self):
        g = self.group(pri="medium")  # high is +2% for a 4080
        self.step(g, 1, "m1")
        self.step(g, 5, None)
        self.step(g, 19, None)
        self.assertFalse(self.http.made("DELETE", ""))
        self.step(g, 2, "m2")  # got another PC in time
        self.assertIsNone(g["ended"])
        self.step(g, 1, None)
        self.step(g, 21, None)
        self.assertEqual(g["end_kind"], "released")


class TestRule4NoShare(Base):
    def test_paid_class_is_reallocated(self):
        g = self.group()
        self.step(g, 1, "m1")
        self.mine(g, "m1", 199, 19, shares=False)
        self.assertFalse(self.http.made("POST", "/reallocate"))
        self.mine(g, "m1", 199, 2, shares=False)
        self.assertTrue(self.http.made("POST", "/instances/inst-m1/reallocate"))
        self.assertEqual(g["reallocs"], 1)

    def test_shares_keep_it(self):
        g = self.group()
        self.step(g, 1, "m1")
        self.mine(g, "m1", 199, 30)
        self.assertFalse(self.http.made("POST", "/reallocate"))

    def test_class_that_never_paid_is_deleted(self):
        g = self.group(cls="RTX 4070 (12 GB)", pri="low")
        self.step(g, 1, "m1")
        self.mine(g, "m1", 120, 21, shares=False)
        self.assertEqual(g["end_kind"], "failed")
        self.assertNotIn("RTX 4070 (12 GB)", self.x.st.get("paid_classes", []))  # a good rate with no shares isn't paying

    def test_slow_card_waits_8_share_gaps(self):
        g = self.group(cls="RTX 2060 (6 GB)", pri="low")  # 40 TH/s: a share every ~4 min, 8 gaps ~31 min
        self.step(g, 1, "m1")
        self.mine(g, "m1", 40, 25, shares=False)
        self.assertFalse(self.http.made("POST", "/reallocate"))
        self.mine(g, "m1", 40, 8, shares=False)
        self.assertTrue(self.http.made("POST", "/reallocate"))


class TestNotMining(Base):
    def test_a_pc_with_no_reading_after_10_min_is_left(self):
        g = self.group()
        self.step(g, 1, "m1")
        self.step(g, 9, "m1")
        self.assertFalse(self.http.made("POST", "/reallocate"))
        self.step(g, 1, "m1")
        self.assertTrue(self.http.made("POST", "/instances/inst-m1/reallocate"))

    def test_a_box_still_printing_setup_lines_gets_10_min_from_the_newest(self):
        # 10 November: 5060ti-370 was left 12 min after getting cb7dd73c with no reading; its card and "release
        # v0.6.14 ready" lines came 3 min later. A box still setting up isn't a dead PC.
        g = self.group()
        self.step(g, 1, "m1")
        self.step(g, 8, "m1")
        g["setup"] = ["m1", self.clock[0]]                      # "[run] release v0.6.14 ready" at minute 8
        self.step(g, 2, "m1")
        self.step(g, 7, "m1")
        self.assertFalse(self.http.made("POST", "/reallocate"))
        self.step(g, 1, "m1")                                   # 10 min after that line
        self.assertTrue(self.http.made("POST", "/instances/inst-m1/reallocate"))

    def test_setup_lines_hold_a_pc_30_min_at_most(self):
        g = self.group()
        self.step(g, 1, "m1")
        for _ in range(28):
            g["setup"] = ["m1", self.clock[0]]                  # still printing setup lines every minute
            self.step(g, 1, "m1")
        self.assertFalse(self.http.made("POST", "/reallocate"))
        self.step(g, 1, "m1")
        self.step(g, 1, "m1")                                   # 30 min on the PC
        self.assertTrue(self.http.made("POST", "/instances/inst-m1/reallocate"))

    def test_setup_lines_from_another_pc_dont_hold_this_one(self):
        g = self.group()
        self.step(g, 1, "m1")
        g["setup"] = ["m0", self.clock[0] + 9 * 60]             # the PC it had before
        self.step(g, 9, "m1")
        self.step(g, 1, "m1")
        self.assertTrue(self.http.made("POST", "/instances/inst-m1/reallocate"))

    def test_the_round_reads_a_boxs_setup_lines(self):
        g = self.group()
        self.http.on("GET", "/containers/biz-rtx4080", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": "m2", "state": "running"}]}))
        items = [{"text_log": "[run] release v0.6.14 ready", "time": "2027-01-15T08:01:00Z",
                  "resource": {"labels": {"container_group_name": "biz-rtx4080", "machine_id": "m2"}}},
                 {"text_log": "[run] FAIL: outbound port 7048 blocked", "time": "2027-01-15T08:01:30Z",
                  "resource": {"labels": {"container_group_name": "biz-rtx4080", "machine_id": "m2"}}}]
        self.http.on("POST", "/log-entries", (200, {"items": items}))
        self.clock[0] += 120
        self.x.round()
        self.assertEqual(g["setup"][0], "m2")
        self.assertEqual(w.hm(g["setup"][1]), "08:01")           # the release line; a FAIL line isn't progress

    def test_the_reading_clock_starts_when_the_container_runs(self):
        # 28 October: rx9060xt was left 10 minutes after getting a PC that was still downloading the 1.16 GB AMD image,
        # with no container output at all, and its class barred for a day as failed.
        g = self.group(cls="RTX 4070 (12 GB)", pri="low")       # a class that never paid: leaving deletes it
        g["_run"] = False                                       # Salad shows the PC, downloading the image
        self.step(g, 1, "m1")
        self.step(g, 14, "m1")
        self.assertIsNone(g["ended"])
        self.assertFalse(self.http.made("POST", "/reallocate"))
        g["_run"] = True                                        # running from minute 15
        self.step(g, 1, "m1")
        self.step(g, 9, "m1")
        self.assertIsNone(g["ended"])
        self.step(g, 1, "m1")                                   # 10 min after it started: judged as usual
        self.assertEqual(g["end_kind"], "failed")
        self.assertIn("no mining reading 10 min after it started on PC m1 (15 min loading first)", self.events())

    def test_a_pc_that_never_starts_the_container_is_left_after_30_min(self):
        g = self.group(cls="RTX 4070 (12 GB)", pri="low")
        g["_run"] = False
        self.step(g, 1, "m1")
        self.step(g, 29, "m1")
        self.assertFalse(self.http.made("POST", "/reallocate"))
        self.step(g, 1, "m1")
        self.assertTrue(self.http.made("POST", "/instances/inst-m1/reallocate"))
        self.assertIsNone(g["ended"])                           # the PC's fault: not deleted, class not barred
        self.assertEqual(g["reallocs"], 0)
        self.assertIn("not running 30 min after getting PC m1 (image still loading)", self.x.st["bad_pcs"]["m1"]["why"])

    def test_a_container_that_ran_counts_its_30_min_from_when_it_stopped(self):
        # 29 October: 2070-88 had mined 1 h 53 m on a889b452 when one round read its instance not running, and the
        # loading rule left the PC and bad-listed it as if the image had never loaded.
        g = self.group()
        self.step(g, 1, "m1")
        self.mine(g, "m1", 199, 60)                             # mining an hour
        self.assertIsNone(g["ended"])
        g["_run"] = False                                       # Salad stops showing it running
        self.step(g, 1, "m1")
        self.step(g, 28, "m1")
        self.assertFalse(self.http.made("POST", "/reallocate"))
        self.assertNotIn("m1", self.x.st.get("bad_pcs", {}))
        self.step(g, 1, "m1")                                   # 30 min since it last ran
        self.assertTrue(self.http.made("POST", "/instances/inst-m1/reallocate"))
        self.assertIn("not running for 30 min on PC m1, after running there", self.x.st["bad_pcs"]["m1"]["why"])

    def test_a_group_on_its_pc_before_the_run_clock_keeps_its_clock(self):
        g = self.group()
        self.step(g, 1, "m1")
        del g["run_since"]                                      # as saved by the watcher before this rule
        self.step(g, 9, "m1")
        self.assertEqual(g["run_since"], g["pc_since"])
        self.step(g, 1, "m1")
        self.assertTrue(self.http.made("POST", "/instances/inst-m1/reallocate"))


class TestPCsLeftBefore(Base):
    def test_the_pc_just_left_is_skipped_for_10_minutes_only(self):
        g = self.group()
        self.step(g, 1, "m1")
        self.step(g, 10, "m1")                       # no reading for 10 minutes: left
        self.assertTrue(self.http.made("POST", "/instances/inst-m1/reallocate"))
        n = len(self.http.calls)
        self.step(g, 1, "m1")                        # Salad still shows the old PC: not a new PC, nothing done
        self.assertEqual(len(self.http.calls), n)
        self.assertNotIn("NEW PC biz-rtx4080", self.events())
        self.step(g, 10, "m1")                       # still there 11 minutes on: judged like any PC
        self.assertIn("NEW PC biz-rtx4080 (RTX 4080 (16 GB), batch): PC m1", self.events())

    def test_a_pc_left_hours_ago_is_a_new_pc(self):
        # 22 October: 2070-3 was moved off 452ceb99, then handed 6091f458, a bad-listed PC it had left hours before.
        # Every PC it had ever left was skipped, so no rule ran on it and it billed at 0 TH/s for 4.5 hours.
        g = self.group()
        self.step(g, 1, "m1")
        self.step(g, 10, "m1")
        self.assertIn("REALLOCATED biz-rtx4080 off PC m1", self.events())
        self.step(g, 1, "m2")
        self.mine(g, "m2", 199, 3)
        self.x.reallocate(g, "slow")                 # moved off m2; m1 is its last PC but one
        self.clock[0] += 3 * 3600
        self.x.st["bad_pcs"]["m1"] = {"t": self.clock[0] - 600, "group": "biz-rtx4080-2", "why": "slow"}
        n = len(self.http.made("POST", "/reallocate"))
        self.step(g, 1, "m1")                        # handed m1 again: a new PC, and on the bad list
        self.assertIn("NEW PC biz-rtx4080 (RTX 4080 (16 GB), batch): PC m1", self.events())
        self.assertEqual(len(self.http.made("POST", "/reallocate")), n + 1)
        self.assertIn("(biz-rtx4080-2 left this PC at", self.events())


class TestMinerStops(Base):
    def test_a_pc_whose_miner_stops_is_left(self):
        g = self.group(pri="medium")
        self.step(g, 1, "m1")
        self.mine(g, "m1", 199, 10)
        self.step(g, 5, "m1")  # no readings since
        self.assertFalse(self.http.made("POST", "/reallocate"))
        self.step(g, 1, "m1")
        self.assertTrue(self.http.made("POST", "/instances/inst-m1/reallocate"))
        self.assertIn("no mining reading for 6 min", self.events())

    def test_a_pc_handed_back_gets_its_warm_up_before_old_readings_count(self):
        # 7 November: 3060ti-90 lost f231b72b, got it back 3 min later and was deleted 2 min after that, while
        # box.sh was still installing, because its last reading there was 6 min old.
        g = self.group(pri="medium")
        self.step(g, 1, "m1")
        self.mine(g, "m1", 199, 10)
        self.step(g, 1)                                  # lost the PC
        self.step(g, 3, "m1")                            # handed the same PC back
        self.step(g, 3, "m1")                            # newest reading 7 min old, but only 3 min on the PC
        self.assertFalse(self.http.made("POST", "/reallocate"))
        self.assertNotIn("DELETED", self.events())
        self.step(g, 7, "m1")                            # 10 min on it and still no reading: left
        self.assertTrue(self.http.made("POST", "/instances/inst-m1/reallocate"))


class TestRestartOnTheSamePC(Base):
    def test_a_restart_on_the_same_pc_starts_the_reading_clock_again(self):
        # 12 days to 22 October: 4 of the 39 "no mining reading for 6 min" moves came just after box.sh started
        # again on the same PC, a good PC given up while the box was starting (3090ti-19, 5060-46, 3060-54).
        g = self.group(pri="medium")
        self.step(g, 1, "m1")
        self.mine(g, "m1", 199, 12)                              # (so the 20-minute share rule runs below)
        g["restart_t"], g["restart_pc"] = self.clock[0], "m1"   # box.sh started again on m1 (see the round test)
        g["last_share"] = self.clock[0] - 5 * 60                 # and its last share came 5 minutes before that
        self.step(g, 9, "m1")                                    # 9 quiet minutes: past the 6-minute rule
        self.assertFalse(self.http.made("POST", "/reallocate"))
        self.step(g, 2, "m1")                                    # 11: no reading 10 min after it, as on a new PC
        self.assertTrue(self.http.made("POST", "/instances/inst-m1/reallocate"))
        self.assertIn("no mining reading 11 min after its restart on PC m1", self.events())
        self.step(g, 1, "m2")                                    # a new PC: its own clock, not the restart's
        self.step(g, 10, "m2")
        self.assertIn("no mining reading 10 min after getting PC m2", self.events())

    def test_readings_after_a_restart_are_judged_from_a_fresh_warm_up(self):
        g = self.group(pri="medium")
        self.step(g, 1, "m1")
        self.mine(g, "m1", 199, 10)
        g["restart_t"], g["restart_pc"] = self.clock[0], "m1"
        self.mine(g, "m1", 100, 2)                               # warm-up readings after the restart: low, not judged
        self.assertFalse(self.http.made("POST", "/reallocate"))
        self.mine(g, "m1", 199, 5)
        self.assertFalse(self.http.made("POST", "/reallocate"))

    def test_the_same_pc_handed_back_gets_a_fresh_warm_up(self):
        # 14 November: 2080ti-85 lost 2efd1a37 to its v0.7.2 restart, got it back a minute later, and was moved off it
        # 3 min on for 26 TH/s warm-up readings, judged together with its old ones from before the restart.
        g = self.group(pri="medium")
        self.step(g, 1, "m1")
        self.mine(g, "m1", 199, 10)
        self.step(g, 1, None)                                    # Salad restarts the box: the PC drops out...
        self.step(g, 1, "m1")                                    # ...and comes back
        self.mine(g, "m1", 30, 2)                                # warm-up readings: low, not judged
        self.assertFalse(self.http.made("POST", "/reallocate"))
        self.mine(g, "m1", 199, 5)
        self.assertFalse(self.http.made("POST", "/reallocate"))
        self.assertEqual(g["machine"], "m1")

    def test_a_slow_pc_handed_back_is_still_left_after_its_warm_up(self):
        g = self.group(pri="medium")
        self.step(g, 1, "m1")
        self.mine(g, "m1", 199, 10)
        self.step(g, 1, None)
        self.step(g, 1, "m1")
        self.mine(g, "m1", 30, 6)
        self.assertTrue(self.http.made("POST", "/instances/inst-m1/reallocate"))

    def round_with(self, lines, readings=True):
        """One round with the group on m1 (mining there before, if `readings`) and these log lines from m1."""
        self.x.cfg["search"] = False
        g = self.group()
        g.update(created=T0 - 3600, machine="m1", pc_since=T0 - 3000, had_pc=True, has_pc=True, last_share=T0 - 60)
        if readings:
            g["readings"] = [[T0 - 600 + 60 * i, "m1", 199.0, i, f"up 0h {i}m"] for i in range(5)]
        self.http.on("GET", "/containers/biz-rtx4080", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": "m1", "state": "running"}]}))
        self.http.on("POST", "/log-entries", (200, {"items": [
            {"text_log": txt, "time": tm, "resource": {"labels": {"container_group_name": "biz-rtx4080", "machine_id": "m1"}}}
            for tm, txt in lines]}))
        self.x.round()
        return g

    def test_the_round_notices_a_restart_once_a_pc(self):
        g = self.round_with([("2027-01-15T07:57:00Z", "[run] release v0.6.6 ready"),
                             ("2027-01-15T07:59:00Z", "[run] release v0.6.6 ready")])
        self.assertEqual((g["restart_t"], g["restart_pc"]), (T0 - 180, "m1"))
        self.assertEqual(self.events().count("RESTARTED biz-rtx4080 on PC m1"), 1)

    def test_a_second_running_instance_is_reported_once(self):
        self.x.cfg["search"] = False
        g = self.group()
        g.update(created=T0 - 3600, machine="m1", pc_since=T0 - 3000, had_pc=True, has_pc=True, last_share=T0 - 60)
        self.http.on("GET", "/containers/biz-rtx4080", (200, {"current_state": {"status": "running"}}))
        two = [{"id": "i1", "machine_id": "m1", "state": "running"}, {"id": "i2", "machine_id": "m2", "state": "running"}]
        self.http.on("GET", "/instances", (200, {"instances": two}))
        for _ in range(2):
            self.clock[0] += 60
            self.x.round()
        self.assertEqual(self.events().count("WARN biz-rtx4080: Salad runs 2 instances of it, on PCs m1, m2; only m1 is "
                                             "judged"), 1)
        self.assertEqual(g["machine"], "m1")

    def two_pc_round(self, pc_since, rows):
        """One round with the group listed on m2 since `pc_since`, and these (time, PC, group, line) log lines."""
        self.x.cfg["search"] = False
        g = self.group()
        g.update(created=T0 - 7200, machine="m2", pc_since=pc_since, had_pc=True, has_pc=True, last_share=T0 - 60)
        self.http.on("GET", "/containers/biz-rtx4080", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i2", "machine_id": "m2", "state": "running"}]}))
        self.http.on("POST", "/log-entries", (200, {"items": [
            {"text_log": txt, "time": tm, "resource": {"labels": {"container_group_name": name, "machine_id": m}}}
            for tm, m, name, txt in rows]}))
        self.x.round()
        return g

    # 3060-71 on 23 Oct: Salad listed a new copy on a new PC while the first mined on, on its own PC, unlisted.
    def test_a_first_copy_still_mining_beside_the_listed_one_is_reported_once(self):
        rows = [("2027-01-15T07:58:00Z", "m1", "biz-rtx4080", "[mining g0] 07:58:00 199.0 TH/s · 29 accepted · 0 rejected · up 1h 15m"),
                ("2027-01-15T07:58:10Z", "m2", "biz-rtx4080", "[mining g0] 07:58:10 150.0 TH/s · 2 accepted · 0 rejected · up 08m 01s"),
                ("2027-01-15T07:59:00Z", "m1", "biz-rtx4080", "[mining g0] 07:59:00 199.0 TH/s · 30 accepted · 0 rejected · up 1h 16m")]
        g = self.two_pc_round(T0 - 600, rows)
        self.clock[0] += 60
        self.x.round()   # the same lines again
        self.assertEqual(self.events().count("WARN biz-rtx4080: PC m1 still mines for it (199 TH/s, up 1h 15m), though "
                                             "Salad lists it on PC m2: two copies, and only m2 is judged"), 1)
        self.assertEqual(g["machine"], "m2")

    # A move's old PC can log for a minute or two while Salad stops it there.
    def test_the_old_pc_logging_just_after_a_move_is_not_a_second_copy(self):
        rows = [("2027-01-15T07:58:00Z", "m1", "biz-rtx4080", "[mining g0] 07:58:00 199.0 TH/s · 29 accepted · 0 rejected · up 1h 15m")]
        self.two_pc_round(T0 - 200, rows)
        self.assertNotIn("still mines", self.events())

    # 3060-50 on 21 Oct mined 16 min after its delete, and 3060-71 on 23 Oct over 10 min.
    def test_a_box_mining_after_its_group_was_deleted_is_reported_once(self):
        self.x.cfg["search"] = False
        old = self.group()
        old.update(ended=T0 - 600, end_kind="released", had_pc=True)
        mining = lambda tm, up: (tm, "m9", "biz-rtx4080", f"[mining g0] {tm[11:19]} 199.0 TH/s · 31 accepted · 0 rejected · up {up}")
        rows = [mining("2027-01-15T07:52:00Z", "1h 15m"),     # 2 min after the delete: Salad may still be stopping it
                mining("2027-01-15T07:57:00Z", "1h 20m"),
                mining("2027-01-15T07:58:00Z", "1h 21m")]
        # The round reads logs only while some group is live: biz-rtx4080-2, on m2.
        self.x.cfg["search"] = False
        g = self.group()
        g.update(created=T0 - 3600, machine="m2", pc_since=T0 - 3000, had_pc=True, has_pc=True, last_share=T0 - 60)
        self.http.on("GET", "/containers/biz-rtx4080-2", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i2", "machine_id": "m2", "state": "running"}]}))
        self.http.on("POST", "/log-entries", (200, {"items": [
            {"text_log": txt, "time": tm, "resource": {"labels": {"container_group_name": name, "machine_id": m}}}
            for tm, m, name, txt in rows]}))
        self.x.round()
        self.clock[0] += 60
        self.x.round()
        self.assertEqual(self.events().count("WARN biz-rtx4080: deleted at 07:50Z, but PC m9 still mines for it (199 TH/s, "
                                             "up 1h 21m); Salad no longer lists it, so it can't be stopped from here"), 1)

    # box.sh repeats a dead miner's last line, uptime and all: that is not a box mining.
    def test_a_deleted_groups_repeated_last_line_is_not_mining(self):
        self.x.cfg["search"] = False
        old = self.group()
        old.update(ended=T0 - 900, end_kind="released", had_pc=True)
        line = "[mining g0] 07:44:00 199.0 TH/s · 31 accepted · 0 rejected · up 1h 15m"
        rows = [("2027-01-15T07:57:00Z", "m9", "biz-rtx4080", line), ("2027-01-15T07:58:00Z", "m9", "biz-rtx4080", line)]
        g = self.group()
        g.update(created=T0 - 3600, machine="m2", pc_since=T0 - 3000, had_pc=True, has_pc=True, last_share=T0 - 60)
        self.http.on("GET", "/containers/biz-rtx4080-2", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i2", "machine_id": "m2", "state": "running"}]}))
        self.http.on("POST", "/log-entries", (200, {"items": [
            {"text_log": txt, "time": tm, "resource": {"labels": {"container_group_name": name, "machine_id": m}}}
            for tm, m, name, txt in rows]}))
        self.x.round()
        self.assertNotIn("still mines", self.events())

    def test_a_return_to_a_pc_mined_on_hours_ago_is_not_a_restart(self):
        self.x.cfg["search"] = False
        g = self.group()
        g.update(created=T0 - 30000, machine="m1", pc_since=T0 - 120, had_pc=True, has_pc=True, last_share=None)
        g["readings"] = [[T0 - 20000 + 60 * i, "m1", 199.0, i, f"up 0h {i}m"] for i in range(5)]   # an earlier stint
        self.http.on("GET", "/containers/biz-rtx4080", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": "m1", "state": "running"}]}))
        self.http.on("POST", "/log-entries", (200, {"items": [
            {"text_log": "[run] release v0.6.6 ready", "time": "2027-01-15T07:59:00Z",
             "resource": {"labels": {"container_group_name": "biz-rtx4080", "machine_id": "m1"}}}]}))
        self.x.round()
        self.assertIsNone(g.get("restart_t"))
        self.assertNotIn("RESTARTED", self.events())

    def test_a_pause_s_warm_up_reading_isn_t_kept_as_the_pc_s_rate(self):
        # 23 October: 3060-70 read 0.1 TH/s on 60b629b5 right after a pause; had the PC gone then, 32 TH/s would
        # have stood as its rate for 7 days, and the 7-day check would have moved good groups off it.
        g = self.group(pri="low")
        self.step(g, 1, "m1")
        self.mine(g, "m1", 199, 6)
        self.x.record_rates(self.clock[0])
        g["pause_since"] = g["paused_t"] = self.clock[0] + 30
        self.mine(g, "m1", 0.1, 1)
        self.x.record_rates(self.clock[0])
        self.mine(g, "m1", 199, 1)
        self.x.record_rates(self.clock[0])
        self.assertAlmostEqual(self.x.st["pc_rates"]["RTX 4080 (16 GB)"]["m1"][0], 199)

    def test_the_first_start_on_a_pc_is_not_a_restart(self):
        g = self.round_with([("2027-01-15T07:57:00Z", "[run] release v0.6.6 ready")], readings=False)
        self.assertIsNone(g.get("restart_t"))
        self.assertNotIn("RESTARTED", self.events())


class TestRepeatedLine(Base):
    def test_a_repeated_line_from_a_dead_miner_is_not_a_reading(self):
        self.x.cfg["search"] = False
        g = self.group()
        g["created"] = T0 - 3600
        self.http.on("GET", "/containers/biz-rtx4080", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": "m1", "state": "running"}]}))
        lines = [("2027-01-15T07:5%d:00Z" % i, "[mining g0] 07:5%d:00 112.1 TH/s · 326 accepted · 0 rejected · up 1h 02m" % i)
                 for i in range(5)]  # the same line five times, uptime frozen
        self.http.on("POST", "/log-entries", (200, {"items": [
            {"text_log": txt, "time": tm, "resource": {"labels": {"container_group_name": "biz-rtx4080", "machine_id": "m1"}}}
            for tm, txt in lines]}))
        self.x.round()
        self.assertEqual(len(g["readings"]), 1)
        self.assertAlmostEqual(g["prl"], 112.1 / 60 * USD_TH_HR / PRICE)

    def test_a_steady_live_miner_still_counts(self):
        self.x.cfg["search"] = False
        g = self.group()
        g["created"] = T0 - 3600
        self.http.on("GET", "/containers/biz-rtx4080", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": "m1", "state": "running"}]}))
        lines = [("2027-01-15T07:5%d:00Z" % i, "[mining g0] 07:5%d:00 45.0 TH/s · 12 accepted · 0 rejected · up 1h 0%dm" % (i, i))
                 for i in range(5)]  # same rate and shares, but the uptime moves
        self.http.on("POST", "/log-entries", (200, {"items": [
            {"text_log": txt, "time": tm, "resource": {"labels": {"container_group_name": "biz-rtx4080", "machine_id": "m1"}}}
            for tm, txt in lines]}))
        self.x.round()
        self.assertEqual(len(g["readings"]), 5)

    def test_a_pc_with_two_cards_is_read_as_the_sum_of_both(self):
        self.x.cfg["search"] = False
        g = self.group()
        g["created"] = T0 - 3600
        self.http.on("GET", "/containers/biz-rtx4080", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": "m1", "state": "running"}]}))
        lines = []
        for i in range(3):
            lines.append(("2027-01-15T07:5%d:17Z" % i, "[mining g0] 07:5%d:17 351.0 TH/s · %d accepted · 0 rejected · up 1%dm 02s" % (i, 20 + i, i)))
            lines.append(("2027-01-15T07:5%d:17Z" % i, "[mining g1] 07:5%d:17 75.0 TH/s · %d accepted · 0 rejected · up 1%dm 01s" % (i, 3 + i, i)))
        self.http.on("POST", "/log-entries", (200, {"items": [
            {"text_log": txt, "time": tm, "resource": {"labels": {"container_group_name": "biz-rtx4080", "machine_id": "m1"}}}
            for tm, txt in lines]}))
        self.x.round()
        self.assertEqual([r[2] for r in g["readings"]], [426.0] * 3)
        self.assertEqual(g["mined_min"], 3)
        self.assertAlmostEqual(g["prl"], 3 * 426.0 / 60 * USD_TH_HR / PRICE)

    def test_a_repeat_from_one_card_is_dropped_while_the_other_still_counts(self):
        self.x.cfg["search"] = False
        g = self.group()
        g["created"] = T0 - 3600
        self.http.on("GET", "/containers/biz-rtx4080", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": "m1", "state": "running"}]}))
        lines = []
        for i in range(3):
            lines.append(("2027-01-15T07:5%d:17Z" % i, "[mining g0] 07:5%d:17 351.0 TH/s · %d accepted · 0 rejected · up 1%dm 02s" % (i, 20 + i, i)))
            lines.append(("2027-01-15T07:5%d:18Z" % i, "[mining g1] 07:5%d:18 75.0 TH/s · 3 accepted · 0 rejected · up 9m 00s" % i))  # g1 died
        self.http.on("POST", "/log-entries", (200, {"items": [
            {"text_log": txt, "time": tm, "resource": {"labels": {"container_group_name": "biz-rtx4080", "machine_id": "m1"}}}
            for tm, txt in lines]}))
        self.x.round()
        self.assertEqual([r[2] for r in g["readings"]], [426.0, 351.0, 351.0])


class TestReplace(unittest.TestCase):
    def test_a_replace_windows_refuses_for_a_moment_is_tried_again(self):
        calls = []
        def flaky(a, b):
            calls.append((a, b))
            if len(calls) < 3:
                raise PermissionError("in use")
        with mock.patch.object(w.os, "replace", flaky), mock.patch.object(w.time, "sleep"):
            w.replace("x.tmp", "x")
        self.assertEqual(len(calls), 3)

    def test_one_refused_every_time_still_fails(self):
        with mock.patch.object(w.os, "replace", side_effect=PermissionError("in use")), \
                mock.patch.object(w.time, "sleep"):
            with self.assertRaises(PermissionError):
                w.replace("x.tmp", "x")


class TestRule5Profit(Base):
    def test_an_unprofitable_pc_is_left_at_once(self):
        g = self.group(pri="medium")  # $0.19/hr; 100 TH/s earns $0.117
        self.step(g, 1, "m1")
        self.mine(g, "m1", 100, 4)  # 2 min of warm-up, then 2 readings: not enough yet
        self.assertFalse(self.http.made("POST", "/reallocate"))
        self.mine(g, "m1", 100, 1)  # the 3rd reading after warm-up
        self.assertTrue(self.http.made("POST", "/reallocate"))
        self.assertIn("against its $0.190/hr (-62%, under 10%)", self.events())

    def test_a_margin_just_under_the_bar_isn_t_shown_as_the_bar(self):
        # 22 October: 3060-69 was moved off a PC as "+10%, under 10%".
        self.assertEqual(w.under(0.0996, 0.10), "+9.9%")
        self.assertEqual(w.under(0.096, 0.10), "+9.6%")
        self.assertEqual(w.under(0.094, 0.10), "+9%")
        self.assertEqual(w.under(-0.62, 0.10), "-62%")
        g = self.group(pri="medium")                 # $0.19/hr: 180 TH/s earns $0.2106, +9.78%
        self.step(g, 1, "m1")
        self.mine(g, "m1", 180, 5)
        self.assertIn("against its $0.190/hr (+9.7%, under 10%)", self.events())

    def test_a_box_stays_on_a_pc_that_clears_keep_margin_though_not_min_margin(self):
        # 2 November: one 5% line moved working 4070 Tis off PCs paying +4% until 4070ti-135 was deleted.
        self.x.cfg["keep_margin"] = 0.02
        g = self.group(pri="medium")  # $0.19/hr; 170 TH/s earns $0.199: +4.5%, under 10% but over 2%
        self.step(g, 1, "m1")
        self.mine(g, "m1", 170, 5)
        self.assertFalse(self.http.made("POST", "/reallocate"))
        self.mine(g, "m1", 100, 3)   # $0.117: -62%, under 2% too
        self.assertTrue(self.http.made("POST", "/reallocate"))
        self.assertIn("under 2%", self.events())

    def test_keep_margin_never_raises_the_bar_over_min_margin(self):
        self.x.cfg["keep_margin"] = 0.50
        self.assertEqual(self.x.keep_bar(), self.x.cfg["min_margin"])
        self.x.cfg["keep_margin"] = None
        self.assertEqual(self.x.keep_bar(), self.x.cfg["min_margin"])

    def test_a_pc_whose_measured_rate_clears_keep_margin_is_kept(self):
        self.x.cfg["keep_margin"] = 0.02
        self.x.st["pc_rates"] = {"RTX 4080 (16 GB)": {"m1": [170.0, self.clock[0] - 2 * 86400]}}
        g = self.group(pri="medium")                # $0.19/hr: 170 TH/s is +4.5%
        self.step(g, 1, "m1")
        self.assertFalse(self.http.made("POST", "/reallocate"))

    def test_a_pc_that_pays_under_10_percent_is_left(self):
        g = self.group(pri="medium")  # $0.19/hr; 170 TH/s earns $0.199: +4.5%
        self.step(g, 1, "m1")
        self.mine(g, "m1", 170, 5)
        self.assertTrue(self.http.made("POST", "/reallocate"))

    def pools(self, hm=0.90, kx=0.97):
        """HeroMiners crediting `hm` of its estimate (in 20 blocks) and Kryptex `kx`, from an ended group's PRL."""
        old = self.group(cls="RTX 2060 (6 GB)")
        old.update(ended=True, prl=20.0, prl_kx=10.0)
        self.x.st["pool_tot"] = {"t": self.clock[0], "paid": 10 * hm, "balance": 0.0, "unconfirmed": 0.0,
                                 "blocks": 20, "hashes": 0, "ths_1h": 0}
        self.x.st["kx_tot"] = {"t": self.clock[0], "total": 0.0, "confirmed": 0.0, "unconfirmed": 0.0, "paid": 10 * kx}
        self.assertAlmostEqual((self.x.credit_ratio(), self.x.kx_ratio()), (hm, kx))

    def test_each_box_is_judged_at_its_own_pool_s_credit_ratio(self):
        # 22 October: the rules valued every box at HeroMiners' 0.93 while every box mined on Kryptex at 0.97, so
        # boxes at a real +10-14% read under 10% and were left: 63 of 125 margin moves and deletions in 48 hours.
        # 193 TH/s on a $0.19/hr 4080: +13% at Kryptex's 0.97, +6% at HeroMiners' 0.90.
        self.pools()
        k, h = self.group(pri="medium"), self.group(pri="medium")
        k["kx"] = True
        for g, m in ((k, "mk"), (h, "mh")):
            self.step(g, 1, m)
            self.mine(g, m, 193, 10)
        self.assertFalse(self.http.made("POST", "/instances/inst-mk/reallocate"))   # Kryptex box kept
        self.assertTrue(self.http.made("POST", "/instances/inst-mh/reallocate"))    # HeroMiners box left
        self.assertAlmostEqual(self.x.pc_margin(k), 1 - 0.19 / (193 * USD_TH_HR * 0.97))

    def test_a_new_group_and_a_climb_are_priced_at_the_pool_they_mine_on(self):
        self.pools()
        rate = 193
        self.x.st["pc_rates"] = {"RTX 4080 (16 GB)": {"m1": [rate, self.clock[0]]}}
        self.x.cfg["kryptex_groups"] = 10              # a new group starts on Kryptex
        self.assertTrue(self.x.new_on_kx())
        self.assertGreater(self.x.margin("RTX 4080 (16 GB)", "medium"), 0.10)
        self.assertLess(self.x.margin("RTX 4080 (16 GB)", "medium", kx=False), 0.10)
        self.x.cfg["kryptex_groups"] = 0               # a new group starts on HeroMiners
        self.assertLess(self.x.margin("RTX 4080 (16 GB)", "medium"), 0.10)
        # A Kryptex group with no PC at low for 10 minutes climbs to medium, which clears 10% on Kryptex.
        g = self.group(pri="low")
        g.update(kx=True, status="deploying")
        self.step(g, 11)
        self.assertEqual(g["pri"], "medium")
        self.assertFalse(g["ended"])

    def left_at(self, ths, pri="medium", kx=False, m="m1"):
        """A 4080 group that mines at `ths` on `m` and leaves it for its margin; the bad-list entry it leaves."""
        g = self.group(pri=pri)
        g["kx"] = kx
        self.step(g, 1, m)
        self.mine(g, m, ths, 5)
        self.assertIn("under 10%", self.x.st["bad_pcs"][m]["why"])
        return self.x.st["bad_pcs"][m]

    def test_a_pc_left_for_its_rate_is_kept_by_a_group_that_rate_clears_for(self):
        # 22 October: a PC left at high was refused at a cheaper priority where it cleared, 21 of 681 bad-list moves to
        # 23 October at PRL's 02:34Z price.
        bad = self.left_at(170)                    # $0.199/hr at medium's $0.19: +4.5%, left
        self.assertEqual(bad["ths"], 170)
        g = self.group(pri="low")                  # $0.15/hr: 170 TH/s is +25%
        n = len(self.http.made("POST", "/reallocate"))
        self.step(g, 1, "m1")
        self.assertIn("NOTE biz-rtx4080-2 keeps PC m1: biz-rtx4080 left it at 170 TH/s, which clears 10% at this "
                      "group's $0.150/hr", self.events())
        self.mine(g, "m1", 170, 10)               # and its own readings keep it there
        self.assertEqual(len(self.http.made("POST", "/reallocate")), n)
        self.assertEqual(g["machine"], "m1")

    def test_a_pc_left_for_its_rate_is_still_left_by_a_group_it_doesn_t_clear_for(self):
        self.left_at(170)
        g = self.group(pri="medium")               # the same price: still +4.5%
        n = len(self.http.made("POST", "/reallocate"))
        self.step(g, 1, "m1")
        self.assertEqual(len(self.http.made("POST", "/reallocate")), n + 1)
        self.assertIn("(biz-rtx4080 left this PC at", self.events())
        self.assertNotIn("NOTE biz-rtx4080-2 keeps", self.events())

    def test_a_pc_left_on_herominers_is_kept_by_a_kryptex_group_it_clears_for(self):
        # 193 TH/s on a $0.19/hr 4080: +6.5% at HeroMiners' 0.90, +13% at Kryptex's 0.97.
        self.pools()
        self.left_at(193, kx=False)
        g = self.group(pri="medium")
        g["kx"] = True
        n = len(self.http.made("POST", "/reallocate"))
        self.step(g, 1, "m1")
        self.assertEqual(len(self.http.made("POST", "/reallocate")), n)
        self.assertIn("NOTE biz-rtx4080-2 keeps PC m1", self.events())

    def test_an_entry_from_before_the_rate_was_kept_is_read_from_its_reason(self):
        self.x.st.setdefault("bad_pcs", {})["m1"] = {"t": self.clock[0], "group": "biz-rtx4080-9", "why": (
            "earns $0.199/hr at 170 TH/s on PC m1 against its $0.190/hr (+4%, under 10%)")}
        self.assertEqual(w.W.bad_ths(self.x.st["bad_pcs"]["m1"]), 170.0)
        self.assertIsNone(w.W.bad_ths({"t": 0, "group": "g", "why": "no mining reading 10 min after getting PC m1"}))
        self.assertIsNone(w.W.bad_ths({"t": 0, "group": "g", "why": "PC blocks outbound port 1200", "ports": [1200]}))
        g = self.group(pri="low")
        self.step(g, 1, "m1")
        self.assertFalse(self.http.made("POST", "/reallocate"))
        self.assertIn("NOTE biz-rtx4080 keeps PC m1: biz-rtx4080-9 left it at 170 TH/s", self.events())

    def test_a_pc_left_for_another_reason_is_left_whatever_the_price(self):
        self.x.st.setdefault("bad_pcs", {})["m1"] = {"t": self.clock[0], "group": "biz-rtx4080-9",
                                                     "why": "no mining reading 10 min after getting PC m1"}
        g = self.group(pri="batch")
        self.step(g, 1, "m1")
        self.assertTrue(self.http.made("POST", "/instances/inst-m1/reallocate"))

    def test_a_pc_whose_measured_rate_fails_is_left_after_its_bad_list_entry_expires(self):
        # Bad-list entries last 24 h; a PC's measured rate is kept 7 days. 150 TH/s at medium's $0.19 is -8%.
        self.x.st["pc_rates"] = {"RTX 4080 (16 GB)": {"m1": [150.0, self.clock[0] - 2 * 86400]}}
        g = self.group(pri="medium")
        self.step(g, 1, "m1")
        self.assertTrue(self.http.made("POST", "/instances/inst-m1/reallocate"))
        self.assertIn("off PC m1 (PC m1 made 150 TH/s 48 h ago, -8% at this group's $0.190/hr, under 10%); "
                      "not counted toward its 3", self.events())
        self.assertEqual(g["reallocs"], 0)

    def test_a_pc_whose_measured_rate_clears_for_this_group_is_kept(self):
        self.x.st["pc_rates"] = {"RTX 4080 (16 GB)": {"m1": [150.0, self.clock[0] - 2 * 86400]}}
        g = self.group(pri="batch")                # $0.11/hr: 150 TH/s is +37%
        self.step(g, 1, "m1")
        self.assertFalse(self.http.made("POST", "/reallocate"))

    def test_a_run_of_pcs_left_for_their_record_still_meets_the_20_minute_rule(self):
        # 3090ti-132 and 133, 19-20 November: every PC Salad handed them had made under the bar at their price, each
        # was left in a minute, and the new PC and the move each restarted the lost clock, so they idled for 90 min.
        self.x.st["pc_rates"] = {"RTX 4080 (16 GB)": {f"m{i}": [150.0, self.clock[0]] for i in range(1, 12)}}
        g = self.group(pri="medium")               # $0.19/hr: 150 TH/s is -8%
        self.step(g, 1, "m1")
        self.assertIn("off PC m1 (PC m1 made 150 TH/s", self.events())
        start = g["lost_since"]
        for i in range(2, 12):
            self.step(g, 1, None)
            self.step(g, 1, f"m{i}")
            if g["ended"] or g["pri"] != "medium":
                break
            self.assertEqual(g["lost_since"], start)
        self.step(g, 1, None)
        self.assertTrue(g["ended"] or g["pri"] != "medium")
        self.assertRegex(self.events(), r"no other in 20 min|no PC since losing one 20 min ago")

    def test_a_measured_rate_older_than_rate_days_is_not_used(self):
        self.x.st["pc_rates"] = {"RTX 4080 (16 GB)": {"m1": [150.0, self.clock[0] - 8 * 86400]}}
        g = self.group(pri="medium")
        self.step(g, 1, "m1")
        self.assertFalse(self.http.made("POST", "/reallocate"))

    def monero(self, *khs):
        """Monero on, at $0.005 a kH/s-hour, with a live box the pools saw at each of `khs` kH/s just now."""
        self.x.cfg.update(xmr_wallet="88" + "x" * 93, xmr_groups=["*"])
        self.x.st["xmr_mkt"] = {"t": self.clock[0], "price": 300.0, "per_hash": 0, "usd_khs_hr": 0.005}
        for k in khs:
            o = self.group(cls="RTX 2060 (6 GB)")
            o.update(has_pc=True, xmr_khs=k, xmr_seen=self.clock[0])

    def test_the_rules_count_a_box_s_monero(self):
        # 22 October: the rules counted Pearl only, so boxes that cleared 10% with their Monero were left.
        # 175 TH/s at medium's $0.19: $0.205 from Pearl is +7%; with $0.010 of Monero, $0.215 is +12%.
        self.monero(1.0, 2.0, 6.0)                  # the median box: 2 kH/s, $0.010/hr (the mean is 3)
        self.assertAlmostEqual(self.x.xmr_usd(), 0.010)
        g = self.group(pri="medium")
        self.assertTrue(g["xmr"])
        self.step(g, 1, "m1")
        self.mine(g, "m1", 175, 10)
        self.assertFalse(self.http.made("POST", "/instances/inst-m1/reallocate"))
        self.assertAlmostEqual(self.x.pc_margin(g), 1 - 0.19 / (175 * USD_TH_HR + 0.010))
        self.assertAlmostEqual(self.x.margin("RTX 4080 (16 GB)", "medium", rate=175),
                               1 - 0.19 / (175 * USD_TH_HR + 0.010))

    def test_a_box_under_the_margin_with_its_monero_is_still_left(self):
        self.monero(2.0)
        g = self.group(pri="medium")
        self.step(g, 1, "m1")
        self.mine(g, "m1", 165, 5)                  # $0.193 + $0.010 is +6%
        self.assertTrue(self.http.made("POST", "/instances/inst-m1/reallocate"))
        self.assertIn("earns $0.203/hr at 165 TH/s (Monero $0.010 of it) on PC m1 against its $0.190/hr (+6%, "
                      "under 10%)", self.events())
        self.assertEqual(self.x.st["bad_pcs"]["m1"]["ths"], 165)

    def test_the_report_values_kryptex_monero_at_what_kryptex_pays(self):
        # 200 TH/s ($0.234) and 100 kH/s on Kryptex at $0.002 a kH/s-hour, 94% of the network's pay against
        # HeroMiners' 99.1%: $0.190, so $0.424 earned against $0.19 is +$0.23 (+55%); at 99.1% it read +$0.24.
        self.x.cfg.update(xmr_wallet="88" + "x" * 93, xmr_groups=["*"])
        self.x.st["xmr_mkt"] = {"t": self.clock[0], "price": 300.0, "per_hash": 0, "usd_khs_hr": 0.002}
        g = self.group(pri="medium")
        self.step(g, 1, "m1")
        self.mine(g, "m1", 200, 5)
        g.update(kxx_khs=100.0, kxx_seen=self.clock[0])
        self.x.write_report()
        with open(os.path.join(TMP, "report.md"), encoding="utf-8") as f:
            self.assertIn(f"| 0.19 | +0.23*{w.NB}(+55%*) |", f.read())

    def test_the_median_of_an_even_count_is_the_mean_of_the_middle_two(self):
        self.monero(1.0, 3.0)
        self.assertAlmostEqual(self.x.xmr_usd(), 0.010)

    def test_kryptex_monero_is_valued_at_what_kryptex_pays(self):
        self.monero()
        o = self.group(cls="RTX 2060 (6 GB)")
        o.update(has_pc=True, kxx_khs=2.0, kxx_seen=self.clock[0])
        self.assertAlmostEqual(self.x.xmr_usd(), 2.0 * 0.94 / 0.991 * 0.005)

    def test_a_box_long_on_its_pc_counts_its_own_monero(self):
        # The median stands in only while the pools' 30-minute averages still hold the old PC: after that a box
        # whose Monero doesn't reach the pool counts none, and one that mines more counts its own.
        self.monero(2.0, 2.0, 2.0)
        g = self.group(pri="medium")
        g.update(has_pc=True, machine="m1", pc_since=self.clock[0])
        for i in range(8):                           # reads every 5 minutes for 40 minutes, at 0.2 kH/s
            self.clock[0] += 300
            g.update(xmr_khs=0.2, xmr_seen=self.clock[0])
            for o in self.x.st["groups"].values():
                if o is not g:
                    o["xmr_seen"] = self.clock[0]
            self.x.record_rates(self.clock[0])
        self.assertAlmostEqual(self.x.xmr_usd(g), 0.2 * 0.005)
        # A new PC: its class's figures again (its own on m1, not the 2060s' median) until 30 minutes of its own.
        g.update(machine="m2", pc_since=self.clock[0])
        self.assertAlmostEqual(self.x.xmr_usd(g), 0.2 * 0.005)

    def test_a_box_the_pools_never_see_counts_no_monero_after_45_minutes(self):
        self.monero(2.0, 2.0, 2.0)
        g = self.group(pri="medium")
        g.update(has_pc=True, machine="m1", pc_since=self.clock[0])
        def others_seen():
            for o in self.x.st["groups"].values():
                if o is not g:
                    o["xmr_seen"] = self.clock[0]
        self.clock[0] += 44 * 60
        others_seen()
        self.assertAlmostEqual(self.x.xmr_usd(g), 2.0 * 0.005)   # still the median: it may not show yet
        self.clock[0] += 2 * 60
        others_seen()
        self.assertEqual(self.x.xmr_usd(g), 0.0)
        g.update(xmr_khs=0.4, xmr_seen=self.clock[0])                # seen at last, 46 minutes in: its own figure
        self.x.record_rates(self.clock[0])
        self.assertAlmostEqual(self.x.xmr_usd(g), 0.4 * 0.005)

    def test_a_new_box_s_monero_comes_from_its_own_class(self):
        # 23 October: the fleet median (3060s at 3–5 kH/s) credited a new 4060, whose PCs make 0.5–1.3, with about
        # twice its Monero, so it kept a PC it left 8 minutes later (OPEN.md #65).
        self.monero(4.0, 4.0, 4.0)                                  # three 2060s at 4 kH/s: the fleet median
        t = self.clock[0]
        self.x.st["xmr_rates"] = {"RTX 4080 (16 GB)": {"m1": [0.5, t], "m2": [1.0, t], "m3": [1.3, t]}}
        self.assertAlmostEqual(self.x.xmr_usd(cls="RTX 4080 (16 GB)"), 1.0 * 0.005)
        self.assertAlmostEqual(self.x.xmr_usd(cls="RTX 4070 (12 GB)"), 4.0 * 0.005)   # none stored: the fleet's
        self.assertAlmostEqual(self.x.xmr_usd(), 4.0 * 0.005)
        g = self.group(pri="medium")
        g.update(has_pc=True, machine="m9", pc_since=self.clock[0])   # on a PC, no reads of its own yet
        self.assertAlmostEqual(self.x.xmr_usd(g), 1.0 * 0.005)
        self.assertAlmostEqual(self.x.margin("RTX 4080 (16 GB)", "medium", rate=175),
                               1 - 0.19 / (175 * USD_TH_HR + 0.005))

    def test_a_box_on_a_pc_its_class_has_measured_counts_that_pc_s_monero(self):
        # 31 October: the class median kept a new 3070 on a PC whose CPU made less, which the 10% rule then left.
        self.monero(4.0, 4.0, 4.0)
        t = self.clock[0]
        self.x.st["xmr_rates"] = {"RTX 4080 (16 GB)": {"m1": [0.5, t], "m2": [1.0, t], "m3": [1.3, t]}}
        g = self.group(pri="medium")
        g.update(has_pc=True, machine="m1", pc_since=t)               # no reads of its own yet; m1 made 0.5
        self.assertAlmostEqual(self.x.xmr_usd(g), 0.5 * 0.005)

    def test_a_box_s_own_monero_is_stored_for_its_class_for_rate_days(self):
        self.monero()
        g = self.group(pri="medium")
        g.update(has_pc=True, machine="m1", pc_since=self.clock[0])
        for i in range(8):                           # reads every 5 minutes for 40 minutes, at 0.6 kH/s
            self.clock[0] += 300
            g.update(xmr_khs=0.6, xmr_seen=self.clock[0])
            self.x.record_rates(self.clock[0])
        self.assertAlmostEqual(self.x.st["xmr_rates"]["RTX 4080 (16 GB)"]["m1"][0], 0.6)
        g.update(has_pc=False, machine=None, pc_since=None)
        self.clock[0] += 7 * 86400
        self.x.record_rates(self.clock[0])
        self.assertEqual(self.x.st["xmr_rates"]["RTX 4080 (16 GB)"], {})

    def test_monero_counts_only_for_a_box_that_mines_it_and_from_fresh_figures(self):
        self.assertEqual(self.x.xmr_usd(), 0.0)    # Monero off
        self.monero(2.0)
        g = self.group()
        g["xmr"] = False
        self.assertEqual(self.x.xmr_usd(g), 0.0)
        self.clock[0] += 16 * 60                    # the pools last saw the Monero box 16 minutes ago
        self.assertEqual(self.x.xmr_usd(), 0.0)

    def test_a_box_is_priced_at_the_pool_its_pc_mines_on(self):
        # A Kryptex group whose box was seen mining on HeroMiners at its PC (a command change that landed as Salad
        # handed it the PC: 3060-45 on 19 October) is judged at HeroMiners' ratio there.
        self.pools()
        g = self.group(pri="medium")
        g["kx"] = True
        self.step(g, 1, "mh")
        g["pc_pool"] = {"mh": False}                   # its shares were seen at HeroMiners on this PC
        self.mine(g, "mh", 193, 10)
        self.assertTrue(self.http.made("POST", "/instances/inst-mh/reallocate"))

    def test_kryptex_s_ratio_holds_while_its_api_is_down(self):
        # The estimate keeps growing while Kryptex's totals can't be read; the ratio stays at its last read.
        self.pools()
        self.x.st["kx_tot"]["prl_kx"] = 10.0
        live = self.group()
        live["prl_kx"] = 10.0                          # mined since the last read
        self.assertAlmostEqual(self.x.kx_ratio(), 0.97)

    def test_the_search_checks_the_margin_again_after_a_create_fills_kryptex(self):
        # Two slots, one Kryptex slot left: the second group starts on HeroMiners, so it needs to clear 10% there.
        self.pools()
        self.x.cfg.update(kryptex_groups=1, max_active=2, max_new_per_hour=5)
        self.http.on("POST", "availability", (200, {f"available_gpu_{p}": 1 for p in w.PRIS}))
        self.x.st["pc_rates"] = {"RTX 4080 (16 GB)": {m: [110, self.clock[0]] for m in ("m1", "m2", "m3")}}   # batch: +12% Kryptex, +5% HM
        self.assertGreater(self.x.margin("RTX 4080 (16 GB)", "batch", kx=True), 0.10)
        self.assertLess(self.x.margin("RTX 4080 (16 GB)", "batch", kx=False), 0.10)
        self.x.search()
        live = [g for g in self.x.st["groups"].values() if not g["ended"]]
        for g in live:
            self.assertGreaterEqual(self.x.margin(g["class"], g["pri"], kx=bool(g["kx"])), 0.10, g["name"])
        self.assertTrue(live)
        # The CREATED line gives the margin at the pool the group was made for.
        for g in live:
            line = next(l for l in self.events().splitlines() if f"CREATED {g['name']}:" in l)
            self.assertIn(f"{self.x.margin(g['class'], g['pri'], kx=bool(g['kx'])) * 100:+.0f}% margin", line)

    def test_the_bar_comes_from_config(self):
        self.x.cfg["min_margin"] = 0.0
        g = self.group(pri="medium")
        self.step(g, 1, "m1")
        self.mine(g, "m1", 170, 10)
        self.assertFalse(self.http.made("POST", "/reallocate"))

    def test_warm_up_is_ignored(self):
        g = self.group(pri="medium")
        self.step(g, 1, "m1")
        self.mine(g, "m1", 50, 2)
        self.mine(g, "m1", 199, 30)
        self.assertFalse(self.http.made("POST", "/reallocate"))

    def test_it_keeps_checking_while_it_mines(self):
        g = self.group(pri="medium")
        self.step(g, 1, "m1")
        self.mine(g, "m1", 199, 30)
        self.mine(g, "m1", 120, 3)  # the owner starts using the card
        self.assertTrue(self.http.made("POST", "/reallocate"))

    def test_one_slow_reading_is_averaged_out(self):
        g = self.group(pri="medium")
        self.step(g, 1, "m1")
        self.mine(g, "m1", 199, 10)
        self.mine(g, "m1", 160, 1)  # the 3 readings average 186 TH/s: +13%
        self.mine(g, "m1", 199, 5)
        self.assertFalse(self.http.made("POST", "/reallocate"))

    def test_class_that_never_paid_is_deleted_released_and_the_pc_barred(self):
        # Left for its rate, the PC was at fault: it's barred, and the class may be tried again on another PC.
        g = self.group(cls="RTX 4070 (12 GB)", pri="low")  # $0.09/hr; 50 TH/s earns $0.059
        self.step(g, 1, "m1")
        self.mine(g, "m1", 50, 5)
        self.assertEqual(g["end_kind"], "released")
        self.assertEqual(self.x.st["bad_pcs"]["m1"]["group"], g["name"])
        self.assertEqual(self.x.st["pc_rates"]["RTX 4070 (12 GB)"]["m1"][0], 50.0)


class TestPaidClasses(Base):
    def test_a_thin_class_that_pays_here_counts_as_paid(self):
        g = self.group(cls="RTX 4070 (12 GB)", pri="low")  # never paid on the first account
        self.step(g, 1, "m1")
        self.mine(g, "m1", 120, 12)  # $0.140/hr > $0.09/hr, with shares
        self.assertIn("RTX 4070 (12 GB)", self.x.st["paid_classes"])
        self.assertIn("PAID biz-rtx4070", self.events())
        self.mine(g, "m1", 60, 3)  # then this PC slows down: the PC is the problem now, not the class
        self.assertTrue(self.http.made("POST", "/reallocate"))
        self.assertIsNone(g["ended"])


class TestDeleteReason(Base):
    def test_a_deletion_carries_the_boxes_last_lines(self):
        g = self.group(cls="RTX 4070 (12 GB)", pri="low")
        self.step(g, 1, "m1")
        lines = [("2027-01-15T08:30:00Z", "[run] g0 miner exited 08:30:00 (restart 1): out of memory"),
                 ("2027-01-15T08:29:00Z", "[mining g0] 08:29:00 0.0 TH/s")]  # newest first: the watcher sorts them
        self.http.on("POST", "/log-entries", lambda b: (200, {"items": [{"time": tm, "text_log": l} for tm, l in lines]}))
        self.mine(g, "m1", 50, 5)
        ev = self.events()
        self.assertIn("DELETED biz-rtx4070", ev)
        self.assertIn("WHY biz-rtx4070: [mining g0] 08:29:00 0.0 TH/s\n    WHY biz-rtx4070: [run] g0 miner exited", ev)
        body = self.http.made("POST", "/log-entries")[0][2]
        self.assertIn('container_group_name = "biz-rtx4070"', body["query"])


class TestSweep(Base):
    def listing(self, *names):
        self.http.on("GET", "/containers$", (200, {"items": [{"name": n} for n in names]}))

    def sweep_at(self, minutes):
        self.clock[0] = T0 + minutes * w.MIN
        self.x.sweep(self.clock[0])

    def test_a_group_the_ledger_let_go_is_deleted_after_10_min(self):
        g = self.group()
        g["ended"] = T0  # the watcher deleted it, Salad answered 202 and kept it
        self.listing(g["name"])
        self.sweep_at(0)
        self.sweep_at(5)
        self.assertEqual(self.http.made("DELETE", "/containers/"), [])
        self.sweep_at(10)
        self.assertEqual(len(self.http.made("DELETE", f"/containers/{g['name']}$")), 1)
        self.assertIn(f"SWEPT {g['name']}: on Salad for 10 min", self.events())

    def test_live_groups_and_other_names_are_left_alone(self):
        g = self.group()
        self.listing(g["name"], "someone-elses-group")
        for m in (0, 10, 20):
            self.sweep_at(m)
        self.assertEqual(self.http.made("DELETE", "/containers/"), [])

    def test_a_stray_that_goes_away_by_itself_is_not_deleted(self):
        self.listing("biz-rtx3070-8")
        self.sweep_at(0)
        self.listing()
        self.sweep_at(5)
        self.listing("biz-rtx3070-8")  # back again: the 10 minutes start over
        self.sweep_at(10)
        self.assertEqual(self.http.made("DELETE", "/containers/"), [])

    def test_runs_at_most_every_5_min(self):
        self.listing()
        self.sweep_at(0)
        self.sweep_at(2)
        self.assertEqual(len(self.http.made("GET", "/containers$")), 1)

    def test_says_it_once_and_keeps_trying(self):
        self.listing("biz-rtx3070-8")
        self.http.on("DELETE", "/containers/", (202, {}))
        for m in (0, 10, 15, 20):
            self.sweep_at(m)
        self.assertEqual(len(self.http.made("DELETE", "/containers/biz-rtx3070-8$")), 3)
        self.assertEqual(self.events().count("SWEPT biz-rtx3070-8"), 1)



class TestRule6PortBlocked(Base):
    def test_reallocates_without_using_a_move_then_counts_after_6(self):
        # 22 October: 4060-54 was deleted on its fourth PC for a blocked port, the PC's fault, not the group's.
        g = self.group()
        self.step(g, 1, "m1")
        g["blocked"].append("m1")
        self.step(g, 1, "m1")
        self.assertEqual(g["reallocs"], 0)
        self.assertIn("REALLOCATED biz-rtx4080 off PC m1 (PC blocks outbound port 1200); not counted toward its 3",
                      self.events())
        # A group that keeps landing on blocked PCs counts them from the seventh, so it can't move for ever.
        g["reallocs"], g["port_moves"] = 3, 6
        self.step(g, 11, "m2")
        g["blocked"].append("m2")
        self.step(g, 1, "m2")
        # Out of moves means bad PCs, not a bad class: released, so the class can still get new groups.
        self.assertEqual(g["ended"] is not None, True)
        self.assertEqual(g["end_kind"], "released")
        self.assertIn("already reallocated 3 times", g["end_reason"])

    def test_a_blocked_pc_goes_on_the_bad_list_and_the_next_group_leaves_it_free(self):
        a = self.group()
        self.step(a, 1, "m1")
        a["blocked"].append("m1")
        self.step(a, 1, "m1")
        self.assertEqual(self.x.st["bad_pcs"]["m1"]["why"], "PC blocks outbound port 1200")
        b = self.group()
        self.step(b, 1, "m1")                      # Salad hands the same PC to another group
        self.assertEqual(b["reallocs"], 0)         # moved off at once, without using one of its 3
        self.assertIn("(biz-rtx4080 left this PC at 08:02Z: PC blocks outbound port 1200); not counted toward its 3",
                      self.events())

    def test_a_box_already_mining_on_a_pc_marked_for_not_mining_keeps_it(self):
        # 10 November: 52f2bbd7 was marked when 5060ti-368 showed no reading for 6 min. Twice a 5060 Ti sent it a
        # share and was moved off it at once for that mark.
        self.x.st.setdefault("bad_pcs", {})["m1"] = {"t": self.clock[0], "group": "biz-rtx4080-9",
                                                      "why": "no mining reading for 6 min on PC m1"}
        g = self.group()
        g["readings"].append([self.clock[0], "m1", 100.0, 1, "1m", [0]])
        self.step(g, 1, "m1")
        self.assertEqual(g["machine"], "m1")
        self.assertNotIn("m1", self.x.st["bad_pcs"])
        self.assertIn("keeps PC m1: it already mines there, so biz-rtx4080-9's mark", self.events())

    def test_a_share_counts_as_mining_only_when_it_came_after_the_box_left_its_last_pc(self):
        self.x.st.setdefault("bad_pcs", {})["m1"] = {"t": self.clock[0], "group": "biz-rtx4080-9",
                                                      "why": "no mining reading for 6 min on PC m1"}
        g = self.group()
        g.update(last_share=self.clock[0] - 120, left_t=self.clock[0] - 60)   # a share on the PC it left
        self.step(g, 1, "m1")
        self.assertIsNone(g["machine"])
        self.assertIn("m1", self.x.st["bad_pcs"])
        g = self.group()
        g.update(last_share=self.clock[0], left_t=self.clock[0] - 60)         # a share since, but it may be the old PC's
        self.step(g, 1, "m1")
        self.assertIsNone(g["machine"])
        g = self.group()
        g.update(last_share=self.clock[0], left_t=self.clock[0] - 15 * 60)    # a share 15 min after: from this PC
        self.step(g, 1, "m1")
        self.assertEqual(g["machine"], "m1")

    def test_a_box_handed_back_a_pc_it_mined_well_on_keeps_it_over_an_old_rate_mark(self):
        # 10 November: 9070xt-68 mined 125-136 TH/s on 7d460310 for an hour, lost it, got it back 3 min later, and was
        # moved off for a 35 TH/s mark another 9070 XT had left there that morning.
        self.x.st.setdefault("bad_pcs", {})["m1"] = {"t": self.clock[0], "group": "biz-rtx4080-9",
                                                      "why": "earns $0.03/hr at 35 TH/s", "ths": 35.0}
        self.x.st.setdefault("pc_rates", {}).setdefault("RTX 4080 (16 GB)", {})["m1"] = [35.0, self.clock[0]]
        g = self.group()
        g["readings"] += [[self.clock[0] - 60 * i, "m1", 200.0, 1, "1h", [0]] for i in range(5, 10)]
        self.step(g, 1, "m1")
        self.assertEqual(g["machine"], "m1")
        self.assertNotIn("m1", self.x.st["bad_pcs"])
        self.assertEqual(self.x.st["pc_rates"]["RTX 4080 (16 GB)"]["m1"][0], 200.0)
        self.assertIn("keeps PC m1: it mined 200 TH/s there in the last 30 min", self.events())

    def test_a_good_rate_another_box_measured_after_a_mark_outweighs_it(self):
        # 10 November: 9070xt-68 mined 7d460310 at 135 TH/s until 20:51Z; 9070xt-71 was still moved off it at 23:02Z
        # for a 35 TH/s mark from 13:08Z.
        self.x.st.setdefault("bad_pcs", {})["m1"] = {"t": self.clock[0] - 7200, "group": "biz-rtx4080-9",
                                                      "why": "earns $0.03/hr at 35 TH/s", "ths": 35.0}
        self.x.st.setdefault("pc_rates", {}).setdefault("RTX 4080 (16 GB)", {})["m1"] = [200.0, self.clock[0] - 3600]
        g = self.group()
        self.step(g, 1, "m1")
        self.assertEqual(g["machine"], "m1")
        self.assertNotIn("m1", self.x.st["bad_pcs"])
        self.assertIn("keeps PC m1: it made 200 TH/s there", self.events())

    def test_a_good_rate_from_before_the_mark_doesnt_outweigh_it(self):
        self.x.st.setdefault("bad_pcs", {})["m1"] = {"t": self.clock[0] - 3600, "group": "biz-rtx4080-9",
                                                      "why": "earns $0.03/hr at 35 TH/s", "ths": 35.0}
        self.x.st.setdefault("pc_rates", {}).setdefault("RTX 4080 (16 GB)", {})["m1"] = [200.0, self.clock[0] - 7200]
        g = self.group()
        self.step(g, 1, "m1")
        self.assertIsNone(g["machine"])
        self.assertIn("m1", self.x.st["bad_pcs"])

    def test_a_share_from_a_pc_the_box_lost_doesnt_count(self):
        # 10 November: 3070-258 lost 3bfd17f1, and its last share there kept d9f81543, marked for no reading.
        self.x.st.setdefault("bad_pcs", {})["m1"] = {"t": self.clock[0], "group": "biz-rtx4080-9",
                                                      "why": "no mining reading 12 min after getting PC m1"}
        g = self.group()
        g.update(last_share=self.clock[0] - 60, left_t=self.clock[0] - 3600, lost_since=self.clock[0] - 30)
        self.step(g, 1, "m1")
        self.assertIsNone(g["machine"])
        self.assertIn("m1", self.x.st["bad_pcs"])

    def test_a_blocked_port_mark_stands_even_for_a_box_that_mines(self):
        a = self.group()
        self.step(a, 1, "m1")
        a["blocked"].append("m1")
        self.step(a, 1, "m1")
        b = self.group()
        b["readings"].append([self.clock[0], "m1", 100.0, 1, "1m", [0]])
        self.step(b, 1, "m1")
        self.assertIsNone(b["machine"])
        self.assertIn("m1", self.x.st["bad_pcs"])

    def test_a_pc_left_on_an_earlier_day_says_which_day(self):
        # At 15:04Z on 23 Oct an event said a PC was left "at 15:54Z": it was 15:54Z the day before.
        a = self.group()
        self.step(a, 1, "m1")
        a["blocked"].append("m1")
        self.step(a, 1, "m1")
        self.x.st["bad_pcs"]["m1"]["t"] = T0 - (16 * 3600 + 6 * 60)   # 15:54Z on 14 Jan; the clock is 15 Jan
        b = self.group()
        self.step(b, 1, "m1")
        self.assertIn("(biz-rtx4080 left this PC at 14 Jan 15:54Z: PC blocks outbound port 1200)", self.events())

    def test_old_pc_still_showing_after_a_reallocation_is_not_a_new_pc(self):
        g = self.group()
        self.step(g, 1, "m1")
        g["blocked"].append("m1")
        self.step(g, 1, "m1")
        self.step(g, 1, "m1")  # Salad still lists the old PC
        self.assertEqual(g["port_moves"], 1)
        self.assertIsNone(g["machine"])
        self.step(g, 1, "m2")
        self.assertEqual(g["machine"], "m2")
        self.assertIn("NEW PC biz-rtx4080", self.events())


class TestRule7Credit(Base):
    def test_stopped_after_mining_means_credit_ran_out(self):
        g = self.group()
        self.step(g, 1, "m1")
        g["status"] = "stopped"
        n = len(self.http.calls)
        self.step(g, 1, None)
        self.assertTrue(self.x.st["credits_out"])
        self.assertEqual(len(self.http.calls), n)  # left alone
        self.assertIsNone(g["ended"])

    def test_stopped_before_any_pc_is_started(self):
        g = self.group(status="stopped")
        self.step(g, 1, None)
        self.assertTrue(self.http.made("POST", "/containers/biz-rtx4080/start"))
        self.assertFalse(self.x.st["credits_out"])
        self.assertIn("POST /start -> HTTP 200\n", self.events())

    def test_a_refused_start_logs_salad_s_reason(self):
        self.http.on("POST", "/start$", (400, {"type": "invalid_state", "detail": "the image is still downloading"}))
        g = self.group(status="stopped")
        self.step(g, 1, None)
        self.assertIn("POST /start -> HTTP 400 {'type': 'invalid_state', 'detail': 'the image is still downloading'}",
                      self.events())
        self.assertIsNone(g["ended"])                       # tried again in 5 minutes

    def test_a_start_refused_for_the_replica_quota_deletes_the_group(self):
        # 28 October: 3080-83 sat stopped, refused every 5 minutes, holding a replica while the account was full.
        self.http.on("POST", "/start$", (400, {"type": "replicas_quota_exceeded", "title": "Bad Request"}))
        g = self.group(status="stopped")
        self.step(g, 1, None)
        self.assertEqual(g["end_kind"], "released")
        self.assertIn("Salad's replica quota is full, so it can't start", self.events())

    def test_no_credits_on_create(self):
        self.http.on("POST", "/containers$", (400, {"errors": {"code": ["no_credits_available"]}}))
        self.assertFalse(self.x.create("RTX 4080 (16 GB)", "batch"))
        self.assertTrue(self.x.st["credits_out"])

    def test_a_create_that_times_out_but_was_made_is_kept(self):
        # 29 October: Salad's gateway answered 504 to creates it had carried out; the groups sat outside the ledger.
        self.http.on("POST", "/containers$", (504, {"title": "Error 504: Gateway time-out"}))
        self.http.on("GET", "/containers/biz-rtx4080$", (200, {"name": "biz-rtx4080"}))
        self.assertTrue(self.x.create("RTX 4080 (16 GB)", "batch"))
        self.assertEqual([g["name"] for g in self.x.st["groups"].values()], ["biz-rtx4080"])
        self.assertIn("(Salad answered HTTP 504 but made it)", self.events())

    def test_a_create_that_times_out_and_wasnt_made_fails(self):
        self.http.on("POST", "/containers$", (0, {"error": "The read operation timed out"}))
        self.http.on("GET", "/containers/biz-rtx4080$", (404, {}))
        self.assertFalse(self.x.create("RTX 4080 (16 GB)", "batch"))
        self.assertEqual(self.x.st["groups"], {})
        self.assertIn("CREATE FAILED biz-rtx4080", self.events())


class TestSearch(Base):
    def test_picks_the_paid_class_at_its_cheapest_free_priority(self):
        avail = {"c4080": {"available_gpu_batch": 0, "available_gpu_low": 5},
                 "c2060": {"available_gpu_low": 3},
                 "c4070": {"available_gpu_batch": 9}}
        self.http.on("POST", "/availability/", lambda b: (200, avail.get(b["gpu_classes"][0], {})))
        self.http.on("GET", "/quotas", (200, {"container_groups_quotas": {"container_replicas_quota": 10}}))
        self.x.cfg["max_active"] = 2
        self.x.search()
        made = [(c[2]["name"], c[2]["container"]["priority"]) for c in self.http.made("POST", "/containers$")]
        self.assertEqual(made, [("biz-rtx4080", "low"), ("biz-rtx2060", "low")])

    def test_the_search_trusts_salad_s_count_of_replicas_in_use(self):
        # 22 October: Salad counted one replica more than we had at times all day, so every search sent creates it then
        # refused with created_replicas_quota_exceeded. And Salad won't start a group once its count, which takes in
        # stopped groups and other sessions', is at the quota (28 October), so at most 9 of 10 run: with 1 group of
        # ours and 8 of 10 replicas in use there's room for 1, and with 9 in use none.
        self.http.on("POST", "/availability/", (200, {"available_gpu_low": 5}))
        self.http.on("GET", "/quotas", (200, {"container_groups_quotas": {"container_replicas_quota": 10,
                                                                         "container_replicas_used": 8}}))
        self.group(cls="RTX 4070 (12 GB)", pri="low")
        n = len(self.http.made("POST", "/containers$"))
        self.x.cfg["max_active"] = 10
        self.x.search()
        self.assertEqual(len(self.http.made("POST", "/containers$")) - n, 1)
        self.http.on("GET", "/quotas", (200, {"container_groups_quotas": {"container_replicas_quota": 10,
                                                                         "container_replicas_used": 9}}))
        self.x.search()
        self.assertEqual(len(self.http.made("POST", "/containers$")) - n, 1)

    def test_the_search_stops_at_the_first_quota_refusal(self):
        self.http.on("POST", "/availability/", (200, {"available_gpu_low": 5}))
        self.http.on("GET", "/quotas", (200, {"container_groups_quotas": {"container_replicas_quota": 10}}))
        self.http.on("POST", "/containers$", (400, {"type": "created_replicas_quota_exceeded"}))
        self.x.cfg["max_active"] = 10
        self.x.search()
        self.assertEqual(len(self.http.made("POST", "/containers$")), 1)   # not one refused create per class
        self.assertEqual(self.events().count("CREATE FAILED"), 1)
        self.http.on("POST", "/containers$", (201, {}))
        self.x.search()                                                    # the next search tries again
        self.assertGreater(len(self.http.made("POST", "/containers$")), 2)

    def test_the_search_stops_when_a_create_gets_no_answer(self):
        # 29 October: with Salad's gateway timing out, one search sent 10 creates and waited 30 s on each.
        self.http.on("POST", "/availability/", (200, {"available_gpu_low": 5}))
        self.http.on("GET", "/quotas", (200, {"container_groups_quotas": {"container_replicas_quota": 10}}))
        self.http.on("POST", "/containers$", (504, {"title": "Error 504: Gateway time-out"}))
        self.http.on("GET", "/containers/biz-", (404, {}))
        self.x.cfg["max_active"] = 10
        self.x.search()
        self.assertEqual(len(self.http.made("POST", "/containers$")), 1)
        self.http.on("POST", "/containers$", (201, {}))
        self.x.search()                                                    # the next search tries again
        self.assertGreater(len(self.http.made("POST", "/containers$")), 2)

    def searched(self, kind, minutes_ago):
        """Search after a 4080 group ended `minutes_ago` with `kind`; return the groups created by the search."""
        self.http.on("POST", "/availability/", (200, {"available_gpu_low": 5}))
        self.http.on("GET", "/quotas", (200, {"container_groups_quotas": {"container_replicas_quota": 10}}))
        g = self.group(cls="RTX 4080 (16 GB)", pri="low")
        g["ended"], g["end_kind"] = self.clock[0], kind
        self.clock[0] += minutes_ago * 60
        self.x.cfg["max_active"] = 10
        self.x.search()
        return [c[2]["name"] for c in self.http.made("POST", "/containers$")][1:]

    def test_a_class_that_failed_is_not_tried_again_within_a_day(self):
        made = self.searched("failed", 300)
        self.assertNotIn("biz-rtx4080-2", made)
        self.assertIn("biz-rtx2060", made)  # classes not tried yet still are

    def test_a_class_that_failed_is_tried_again_after_retry_failed_h(self):
        self.assertNotIn("biz-rtx4080-2", self.searched("failed", 24 * 60 - 1))
        self.setUp()
        self.assertIn("biz-rtx4080-2", self.searched("failed", 24 * 60 + 1))
        self.setUp()
        self.x.cfg["retry_failed_h"] = 48
        self.assertNotIn("biz-rtx4080-2", self.searched("failed", 24 * 60 + 1))

    def test_an_old_failure_doesnt_stop_a_paying_class_getting_a_second_group(self):
        old = self.group(cls="RTX 4080 (16 GB)", pri="low")
        old["ended"], old["end_kind"] = self.clock[0], "failed"
        self.clock[0] += 25 * 3600
        g = self.paying_4080()
        self.mine(g, "m1", 199, 6)
        self.x.search()
        self.assertIn("biz-rtx4080-3", [c[2]["name"] for c in self.http.made("POST", "/containers$")])

    def test_a_recent_failure_still_stops_a_second_group(self):
        old = self.group(cls="RTX 4080 (16 GB)", pri="low")
        old["ended"], old["end_kind"] = self.clock[0], "failed"
        self.clock[0] += 3600
        g = self.paying_4080()
        self.mine(g, "m1", 199, 6)
        self.x.search()
        self.assertNotIn("biz-rtx4080-3", [c[2]["name"] for c in self.http.made("POST", "/containers$")])

    def test_a_class_that_got_no_pc_is_tried_again_an_hour_later(self):
        self.assertEqual(self.searched("released", 59), ["biz-rtx2060", "biz-rtx4070"])
        self.setUp()
        self.assertEqual(self.searched("released", 61), ["biz-rtx4080-2", "biz-rtx2060", "biz-rtx4070"])  # its old name is skipped

    def test_a_class_with_a_live_group_is_not_doubled(self):
        self.http.on("POST", "/availability/", (200, {"available_gpu_low": 5}))
        self.http.on("GET", "/quotas", (200, {"container_groups_quotas": {"container_replicas_quota": 10}}))
        self.group(cls="RTX 4080 (16 GB)", pri="low")
        self.x.cfg["max_active"] = 10
        self.x.search()
        self.assertNotIn("biz-rtx4080-2", [c[2]["name"] for c in self.http.made("POST", "/containers$")])

    def test_at_most_3_new_groups_an_hour(self):
        self.http.on("POST", "/availability/", (200, {"available_gpu_low": 5}))
        self.http.on("GET", "/quotas", (200, {"container_groups_quotas": {"container_replicas_quota": 10}}))
        self.x.cfg["max_active"] = 10
        self.group(cls="RTX 4080 (16 GB)", pri="low")
        self.group(cls="RTX 2060 (6 GB)", pri="low")  # two made this hour already
        self.x.search()
        made = [c[2]["name"] for c in self.http.made("POST", "/containers$")]
        self.assertEqual(made[2:], ["biz-rtx4070"])  # one more this hour, though the 3060 Ti also qualifies
        self.clock[0] += 3600  # the next hour
        self.x.search()
        made = [c[2]["name"] for c in self.http.made("POST", "/containers$")]
        self.assertEqual(made[3:], ["biz-rtx3060ti"])

    def paying_4080(self):
        self.http.on("POST", "/availability/", (200, {"available_gpu_low": 5}))
        self.http.on("GET", "/quotas", (200, {"container_groups_quotas": {"container_replicas_quota": 10}}))
        self.x.cfg.update(max_active=10, max_new_per_hour=10, max_per_class=2)
        g = self.group(cls="RTX 4080 (16 GB)", pri="low")
        self.step(g, 1, "m1")
        return g

    def test_a_class_paying_on_its_pc_gets_a_second_group(self):
        g = self.paying_4080()
        self.mine(g, "m1", 199, 6)
        self.x.search()
        names = [c[2]["name"] for c in self.http.made("POST", "/containers$")]
        self.assertIn("biz-rtx4080-2", names)
        self.x.search()  # but not a third
        self.assertNotIn("biz-rtx4080-3", [c[2]["name"] for c in self.http.made("POST", "/containers$")])

    def test_no_second_group_before_the_first_proves_itself(self):
        g = self.paying_4080()
        self.mine(g, "m1", 199, 3)  # still warming up
        self.x.search()
        self.assertNotIn("biz-rtx4080-2", [c[2]["name"] for c in self.http.made("POST", "/containers$")])

    def test_the_hourly_cap_comes_from_config(self):
        self.http.on("POST", "/availability/", (200, {"available_gpu_low": 5}))
        self.http.on("GET", "/quotas", (200, {"container_groups_quotas": {"container_replicas_quota": 10}}))
        self.x.cfg.update(max_active=10, max_new_per_hour=10)
        self.x.search()
        self.assertEqual(len(self.http.made("POST", "/containers$")), 4)  # every class in the fixture

    def test_the_retry_wait_comes_from_config(self):
        self.x.cfg["retry_after_min"] = 10
        self.assertIn("biz-rtx4080-2", self.searched("released", 11))

    def held_4080(self, tries="low", avail=("medium",), placed="medium"):
        """A 4080 that last got a PC at `placed`, then three groups with no PC at `tries` (a priority or a list)."""
        self.http.on("POST", "/availability/", lambda b: (200, {f"available_gpu_{p}": 5 for p in avail}
                                                          if b["gpu_classes"][0] == "c4080" else {}))
        self.http.on("GET", "/quotas", (200, {"container_groups_quotas": {"container_replicas_quota": 10}}))
        self.x.cfg.update(max_active=10, retry_after_min=10)
        p = self.group(cls="RTX 4080 (16 GB)", pri=placed)
        p.update(had_pc=True, ended=self.clock[0], end_kind="released")
        for pri in ([tries] * 3 if isinstance(tries, str) else tries):
            self.clock[0] += 900
            g = self.group(cls="RTX 4080 (16 GB)", pri=pri)
            g["ended"], g["end_kind"] = self.clock[0], "released"
        self.clock[0] += 900
        n = len(self.http.made("POST", "/containers$"))
        self.x.search()
        return [(c[2]["name"], c[2]["container"]["priority"]) for c in self.http.made("POST", "/containers$")[n:]]

    def test_a_class_held_for_cheaper_tries_is_tried_at_the_priority_it_places_at(self):
        self.assertEqual(self.held_4080(), [("biz-rtx4080-5", "medium")])

    def test_not_while_that_priority_fails_the_margin(self):
        self.x.st["classes"] = json.loads(json.dumps(CLASSES))               # a copy: CLASSES is shared
        self.x.st["classes"]["RTX 4080 (16 GB)"]["prices"]["medium"] = 0.23   # medium no longer clears
        self.assertEqual(self.held_4080(avail=("medium", "low")), [])

    def test_a_class_with_a_no_pc_try_at_its_priority_stays_held(self):
        self.assertEqual(self.held_4080(tries=["low", "medium", "low"]), [])

    def test_a_class_that_keeps_getting_no_pc_is_left_out(self):
        self.http.on("POST", "/availability/", (200, {"available_gpu_low": 5}))
        self.http.on("GET", "/quotas", (200, {"container_groups_quotas": {"container_replicas_quota": 10}}))
        self.x.cfg.update(max_active=10, max_new_per_hour=1, retry_after_min=10, max_per_class=3)
        for _ in range(3):
            g = self.group(cls="RTX 4080 (16 GB)", pri="low")
            g["ended"], g["end_kind"] = self.clock[0], "released"   # never had a PC
            self.clock[0] += 3600
        self.x.search()
        self.assertEqual(self.http.made("POST", "/containers$")[-1][2]["name"], "biz-rtx2060")  # not the 4080
        self.clock[0] += 181 * 60  # the hold ends
        self.x.search()
        self.assertEqual(self.http.made("POST", "/containers$")[-1][2]["name"], "biz-rtx4080-4")

    def test_a_class_that_keeps_getting_no_pc_doesnt_take_a_slot_nothing_else_wants(self):
        # 22 October: such classes went last but still took any free slot, so for 324 of the 722-723 minutes every
        # allowed slot was full that day a group of one held a slot, and 3 times a class that gets PCs was refused.
        avail = {"c4080": {"available_gpu_low": 5}}            # only the 4080 has a free GPU
        self.http.on("POST", "/availability/", lambda b: (200, avail.get(b["gpu_classes"][0], {})))
        self.http.on("GET", "/quotas", (200, {"container_groups_quotas": {"container_replicas_quota": 10}}))
        self.x.cfg.update(max_active=10, retry_after_min=10)
        for _ in range(3):
            g = self.group(cls="RTX 4080 (16 GB)", pri="low")
            g["ended"], g["end_kind"] = self.clock[0], "released"   # never had a PC
            self.clock[0] += 3600
        n = len(self.http.made("POST", "/containers$"))
        self.x.search()
        self.assertEqual(len(self.http.made("POST", "/containers$")), n)
        self.assertIn("SEARCH found nothing to create", self.events())
        self.clock[0] += 121 * 60                                # 3 h after the last one ended
        self.x.search()
        self.assertEqual(self.http.made("POST", "/containers$")[-1][2]["name"], "biz-rtx4080-4")

    def test_a_class_that_mined_isnt_held_back(self):
        self.http.on("POST", "/availability/", (200, {"available_gpu_low": 5}))
        self.http.on("GET", "/quotas", (200, {"container_groups_quotas": {"container_replicas_quota": 10}}))
        self.x.cfg.update(max_active=10, max_new_per_hour=1, retry_after_min=10)
        for had in (False, True, False):
            g = self.group(cls="RTX 4080 (16 GB)", pri="low")
            g["ended"], g["end_kind"], g["had_pc"] = self.clock[0], "released", had
            g["mined_min"] = 30 if had else 0
            self.clock[0] += 3600
        self.x.search()
        self.assertEqual(self.http.made("POST", "/containers$")[-1][2]["name"], "biz-rtx4080-4")

    def test_a_class_whose_groups_only_got_pcs_they_left_unmined_is_held_back(self):
        # 7 November: Salad offered 3070s only f321d0cf (30 TH/s, -112%) twelve times; each new group refused it,
        # waited 20 minutes for another, was deleted, and the search made the next one at once.
        self.http.on("POST", "/availability/", (200, {"available_gpu_low": 5}))
        self.http.on("GET", "/quotas", (200, {"container_groups_quotas": {"container_replicas_quota": 10}}))
        self.x.cfg.update(max_active=10, max_new_per_hour=1, retry_after_min=10, max_per_class=3)
        for _ in range(3):
            g = self.group(cls="RTX 4080 (16 GB)", pri="low")
            g.update(ended=self.clock[0], end_kind="released", had_pc=True, mined_min=0)   # a PC, but never mined
            self.clock[0] += 3600
        self.x.search()
        self.assertEqual(self.http.made("POST", "/containers$")[-1][2]["name"], "biz-rtx2060")  # not the 4080

    def start_after(self, tries):
        """Search after 4080 groups ended as (priority, had_pc), oldest first; return the new 4080's priority."""
        self.http.on("POST", "/availability/", (200, {f"available_gpu_{p}": 5 for p in w.PRIS}))
        self.http.on("GET", "/quotas", (200, {"container_groups_quotas": {"container_replicas_quota": 10}}))
        self.x.cfg.update(max_active=10, max_new_per_hour=10, retry_after_min=10)
        for pri, had in tries:
            g = self.group(cls="RTX 4080 (16 GB)", pri=pri)
            g["ended"], g["end_kind"], g["had_pc"] = self.clock[0], "released", had
            g["mined_min"] = 30 if had else 0   # a PC it mined on
            self.clock[0] += 3600
        self.x.search()
        return next(c[2]["container"]["priority"] for c in self.http.made("POST", "/containers$")[len(tries):]
                    if c[2]["name"].startswith("biz-rtx4080"))

    def test_a_class_whose_last_try_got_no_pc_starts_where_it_last_got_one(self):
        self.assertEqual(self.start_after([("medium", True), ("high", False)]), "medium")
        self.setUp()
        self.assertEqual(self.start_after([("high", True), ("medium", True), ("high", False)]), "medium")  # the latest PC

    def test_a_class_whose_last_try_got_a_pc_starts_at_batch(self):
        self.assertEqual(self.start_after([("high", False), ("medium", True)]), "batch")
        self.setUp()
        self.assertEqual(self.start_after([("high", False)]), "batch")  # never placed: nothing to go on

    def dear(self, high=1.0, medium=0.19):
        """The 4080 at a high price that clears no margin, and at `medium`."""
        self.x.st["classes"] = dict(CLASSES, **{"RTX 4080 (16 GB)": {"id": "c4080", "prices": {
            "batch": 0.11, "low": 0.15, "medium": medium, "high": high}}})

    def test_a_start_priority_that_no_longer_clears_the_margin_falls_back_to_a_cheaper_one(self):
        self.dear()
        self.assertEqual(self.start_after([("high", True), ("high", False)]), "medium")  # the dearest that clears it
        self.setUp()
        self.dear(medium=1.0)
        self.assertEqual(self.start_after([("high", True), ("high", False)]), "low")

    def test_the_fallback_needs_a_gpu_free(self):
        self.dear()
        self.http.on("POST", "/availability/", lambda b: (200, {"available_gpu_high": 5, "available_gpu_low": 5}))
        self.x.cfg.update(max_active=10, max_new_per_hour=10, retry_after_min=10)
        self.http.on("GET", "/quotas", (200, {"container_groups_quotas": {"container_replicas_quota": 10}}))
        for had in (True, False):
            g = self.group(cls="RTX 4080 (16 GB)", pri="high")
            g["ended"], g["end_kind"], g["had_pc"] = self.clock[0], "released", had
            self.clock[0] += 3600
        self.x.search()
        made = [(c[2]["name"], c[2]["container"]["priority"]) for c in self.http.made("POST", "/containers$")][2:]
        self.assertIn(("biz-rtx4080-3", "low"), made)   # none free at medium

    def test_respects_max_active(self):
        self.http.on("POST", "/availability/", (200, {"available_gpu_low": 5}))
        self.group(cls="RTX 2060 (6 GB)", pri="low")
        n = len(self.http.made("POST", "/containers$"))
        self.x.search()
        self.assertEqual(len(self.http.made("POST", "/containers$")), n)


class TestOrgs(Base):
    """28 October: groups in a second org (llmjob2), which has its own replica quota and credit (config org_slots)."""
    def setUp(self):
        super().setUp()
        self.x.cfg.update(max_active=3, org_slots={w.ORG: 1, "llmjob2": 2})
        self.http.on("POST", "/availability/", (200, {"available_gpu_low": 5}))
        self.http.on("GET", "/quotas", (200, {"container_groups_quotas": {"container_replicas_quota": 10,
                                                                         "container_replicas_used": 0}}))

    def orgs_made(self):
        return [c[1].split("/organizations/")[1].split("/")[0] for c in self.http.made("POST", "/containers$")]

    def test_a_group_in_another_org_is_made_and_run_there(self):
        self.assertTrue(self.x.create("RTX 4080 (16 GB)", "batch", org="llmjob2"))
        g = list(self.x.st["groups"].values())[-1]
        self.assertEqual(g["org"], "llmjob2")
        self.assertIn("CREATED biz-rtx4080 in llmjob2: ", self.events())
        g.update(machine="m1", instance="inst-m1", had_pc=True)
        self.x.set_priority(g, "low")
        self.x.reallocate(g, "slow")
        self.x.delete(g, "released", "done")              # reads its last log lines first
        urls = [c[1] for c in self.http.calls]
        self.assertEqual(len(urls), 5)
        self.assertTrue(all("/organizations/llmjob2/" in u for u in urls), urls)

    def test_the_search_fills_each_org_in_order_up_to_its_slots(self):
        self.x.search()
        self.assertEqual(self.orgs_made(), [w.ORG, "llmjob2", "llmjob2"])
        self.assertEqual(self.x.st["quota"], 20)
        self.assertEqual(self.x.slots(), 3)

    def test_each_org_s_room_is_against_its_own_quota(self):
        self.http.on("GET", "/llmjob2/quotas", (200, {"container_groups_quotas": {"container_replicas_quota": 10,
                                                                                 "container_replicas_used": 9}}))
        self.x.search()
        self.assertEqual(self.orgs_made(), [w.ORG])        # the pearl2dev session's boxes fill llmjob2's quota

    def test_a_quota_refusal_stops_only_that_org(self):
        self.http.on("POST", "/llmjob2/projects/default/containers$", (400, {"type": "created_replicas_quota_exceeded"}))
        self.x.cfg["org_slots"] = {"llmjob2": 2, w.ORG: 1}
        self.x.search()
        self.assertEqual(self.orgs_made(), ["llmjob2", w.ORG])

    def test_credit_out_in_one_org_leaves_the_other_running(self):
        self.http.on("POST", "/llmjob2/projects/default/containers$", (400, {"errors": {"code": ["no_credits_available"]}}))
        self.assertFalse(self.x.create("RTX 4080 (16 GB)", "batch", org="llmjob2"))
        self.assertEqual(self.x.st["credits_out"], ["llmjob2"])
        self.assertIn("ALERT Salad says no credits are available in llmjob2", self.events())
        g = self.group(status="stopped")                   # in llmjob, which still has credit: started as usual
        self.step(g, 1, None)
        self.assertTrue(self.http.made("POST", f"/organizations/{w.ORG}/projects/default/containers/biz-rtx4080/start"))
        g["ended"] = self.clock[0]
        n = len(self.orgs_made())
        self.x.search()
        self.assertEqual(self.orgs_made()[n:], [w.ORG])    # llmjob2 isn't tried until a top-up
        self.x.write_report()
        with open(os.path.join(TMP, "report.md"), encoding="utf-8") as f:
            self.assertIn("⚠️ Credit ran out in llmjob2: Salad stopped the groups there.", f.read())

    def test_a_state_from_before_orgs_keeps_its_credit_flag(self):
        for old, new in ((True, [w.ORG]), (False, [])):
            w.save(w.STATE, {"groups": {}, "credits_out": old})
            self.assertEqual(w.W().st["credits_out"], new)

    def test_strays_are_swept_in_each_org(self):
        self.http.on("GET", "/llmjob2/projects/default/containers$", (200, {"items": [{"name": "biz-rtx4080-9"},
                                                                                   {"name": "bench-30-rtx3080-1"}]}))
        self.x.sweep(self.clock[0])
        self.clock[0] += 11 * 60
        self.x.sweep(self.clock[0])
        self.assertTrue(self.http.made("DELETE", "/llmjob2/projects/default/containers/biz-rtx4080-9$"))
        self.assertFalse(self.http.made("DELETE", "bench"))
        self.assertIn("SWEPT llmjob2/biz-rtx4080-9: ", self.events())

    def test_logs_are_read_in_each_org_and_a_failure_in_one_is_read_again(self):
        g = self.group()
        self.x.logs([g])
        self.assertEqual([c[1].split("/organizations/")[1] for c in self.http.made("POST", "/log-entries")],
                         [f"{w.ORG}/log-entries", "llmjob2/log-entries"])
        end = self.x.st["last_log_end"]
        self.clock[0] += 60
        self.http.on("POST", "/llmjob2/log-entries", (408, {}))
        self.assertEqual(self.x.logs([g]), [])
        self.assertEqual(self.x.st["last_log_end"], end)   # not moved on: next round reads this minute again

    def test_a_waiting_group_never_moves_above_another_of_its_class_on_a_pc(self):
        # 13 October: 4080-35 at medium got 4080-33's PC at low, twice. With groups in two orgs it's likelier.
        a = self.group(cls="RTX 4080 (16 GB)", pri="low")
        a["has_pc"] = True
        self.assertTrue(self.x.create("RTX 4080 (16 GB)", "batch", org="llmjob2"))
        b = list(self.x.st["groups"].values())[-1]
        b["status"] = "running"
        self.assertEqual(self.x.next_pri(b), "low")        # up to a's priority, not past it
        b["pri"] = "low"
        self.assertIsNone(self.x.next_pri(b))
        self.step(b, 11, None)
        self.assertEqual(b["end_kind"], "released")
        self.assertIn("no PC at low and a higher priority could take the PC of another group of its class",
                      self.events())

    def test_a_group_at_high_says_it_is_at_the_top(self):
        g = self.group(cls="RTX 4080 (16 GB)", pri="high")
        self.assertEqual(self.x.stuck(g), "it's at the highest priority already")

    def test_the_search_doesnt_make_a_group_above_another_of_its_class_on_a_pc(self):
        self.x.cfg["max_per_class"] = 2
        self.x.pc_margin = lambda g: 0.5                   # the 4080 on its PC clears the margin, so a second may come
        a = self.group(cls="RTX 4080 (16 GB)", pri="batch")
        a["has_pc"] = True
        made = lambda: [(c, p) for *_, c, p in self.x.candidates([a], self.clock[0]) if c == "RTX 4080 (16 GB)"]
        self.assertEqual(made(), [])                       # GPUs free only at low, above a's batch
        a["pri"] = "low"
        self.assertEqual(made(), [("RTX 4080 (16 GB)", "low")])

    def test_another_session_s_group_on_a_pc_caps_its_class_too(self):
        def other(name, gpu, counts):
            return {"name": name, "priority": "batch", "container": {"resources": {"gpu_classes": [gpu]}},
                    "current_state": {"instance_status_counts": counts}}
        self.http.on("GET", "/llmjob2/projects/default/containers$", (200, {"items": [
            other("bench-30-rtx4080-1", "c4080", {"running_count": 1}),
            other("bench-30-rtx2060-1", "c2060", {"allocating_count": 1})]}))
        self.x.sweep(self.clock[0])
        self.assertEqual(self.x.pri_cap("RTX 4080 (16 GB)"), 0)   # on a PC at batch: ours stay at batch
        self.assertEqual(self.x.pri_cap("RTX 2060 (6 GB)"), 3)    # still waiting for a PC: no cap


class TestUpgrade(Base):
    def full_with_a_2060(self, avail, placed=True):
        """Every slot taken by one 2060 mining at 40 TH/s at low: $0.017/hr. A 4080 at low should make $0.083/hr,
        less about $0.018 to switch (the 2060's profit for 20 min, the 4080's bill for 5): $0.048 more.
        With placed, an earlier 4080 group had a PC here, at low."""
        self.http.on("POST", "/availability/", lambda b: (200, avail if b["gpu_classes"][0] == "c4080" else {}))
        self.http.on("GET", "/quotas", (200, {"container_groups_quotas": {"container_replicas_quota": 10}}))
        self.x.cfg.update(max_active=1, max_new_per_hour=10)
        old = self.group(cls="RTX 4080 (16 GB)", pri="low")
        old.update(ended=self.clock[0], end_kind="released", had_pc=placed)
        self.clock[0] += 3600
        g = self.group(cls="RTX 2060 (6 GB)", pri="low")
        self.step(g, 1, "m1")
        self.mine(g, "m1", 40, 6)
        return g

    def made(self):
        return [(c[2]["name"], c[2]["container"]["priority"]) for c in self.http.made("POST", "/containers$")][2:]

    def test_the_weakest_group_is_swapped_for_a_class_that_should_make_more(self):
        g = self.full_with_a_2060({"available_gpu_low": 5})
        self.x.cfg["upgrade_gain"] = 0.04
        self.x.upgrade(self.clock[0])
        self.assertEqual(g["end_kind"], "released")
        self.assertTrue(self.http.made("DELETE", "/containers/biz-rtx2060$"))
        self.assertEqual(self.made(), [("biz-rtx4080-2", "low")])
        self.assertIn("UPGRADE biz-rtx2060", self.events())

    def test_the_cost_of_switching_counts(self):
        # $0.066 more an hour, but $0.018 of it goes on switching: under a $0.05 bar.
        g = self.full_with_a_2060({"available_gpu_low": 5})
        self.x.upgrade(self.clock[0])
        self.assertIsNone(g["ended"])
        self.x.cfg["swap_wait_min"] = 0
        self.x.upgrade(self.clock[0])
        self.assertEqual(g["end_kind"], "released")

    def test_a_class_is_priced_where_it_last_got_a_pc(self):
        # The last 4080 only got a PC at medium: $0.043/hr there, not $0.083 at low.
        g = self.full_with_a_2060({"available_gpu_low": 5})
        [old] = [x for x in self.x.st["groups"].values() if x["class"] == "RTX 4080 (16 GB)"]
        old["pri"] = "medium"
        self.x.cfg.update(upgrade_gain=0.0, swap_wait_min=0)
        self.x.upgrade(self.clock[0])
        self.assertIn("a RTX 4080 (16 GB) should make $+0.043/hr", self.events())
        self.assertEqual(self.made(), [("biz-rtx4080-2", "low")])  # still asked for at its free priority

    def test_no_swap_to_a_class_whose_latest_group_got_no_pc(self):
        g = self.full_with_a_2060({"available_gpu_low": 5})
        self.x.cfg["upgrade_gain"] = 0.04
        self.clock[0] += 60
        nopc = self.group(cls="RTX 4080 (16 GB)", pri="medium")
        nopc.update(ended=self.clock[0] - 3600, end_kind="released")
        self.clock[0] += 3600
        self.x.upgrade(self.clock[0])
        self.assertIsNone(g["ended"])

    def test_no_swap_to_a_class_that_never_had_a_pc_here(self):
        g = self.full_with_a_2060({"available_gpu_low": 5}, placed=False)
        self.x.upgrade(self.clock[0])
        self.assertIsNone(g["ended"])
        self.assertEqual(self.made(), [])

    def test_no_swap_when_the_gain_is_too_small(self):
        g = self.full_with_a_2060({"available_gpu_low": 5})
        self.x.cfg["upgrade_gain"] = 0.07
        self.x.upgrade(self.clock[0])
        self.assertIsNone(g["ended"])
        self.assertEqual(self.made(), [])

    def test_a_free_batch_pc_is_counted_at_the_low_price(self):
        # At batch a 4080 would make $0.123/hr, $0.106 more; counted at low it's $0.066 more, $0.048 after switching.
        g = self.full_with_a_2060({"available_gpu_batch": 5})
        self.x.cfg["upgrade_gain"] = 0.05
        self.x.upgrade(self.clock[0])
        self.assertIsNone(g["ended"])
        self.x.cfg["upgrade_gain"] = 0.04
        self.x.upgrade(self.clock[0])
        self.assertEqual(self.made(), [("biz-rtx4080-2", "batch")])  # still asked for at batch

    def test_a_group_still_warming_up_is_left_alone(self):
        self.http.on("POST", "/availability/", (200, {"available_gpu_low": 5}))
        self.x.cfg.update(max_active=1, max_new_per_hour=10)
        g = self.group(cls="RTX 2060 (6 GB)", pri="low")
        self.step(g, 1, "m1")
        self.mine(g, "m1", 40, 2)
        self.x.upgrade(self.clock[0])
        self.assertIsNone(g["ended"])

    def test_off_when_upgrade_gain_is_unset(self):
        g = self.full_with_a_2060({"available_gpu_low": 5})
        self.x.cfg["upgrade_gain"] = None
        self.x.upgrade(self.clock[0])
        self.assertIsNone(g["ended"])

    def test_it_checks_every_15_min_once_full_and_not_while_a_slot_is_empty(self):
        self.http.on("GET", "/quotas", (200, {"container_groups_quotas": {"container_replicas_quota": 10}}))
        for full in (True, False):
            self.setUp()
            w.save(w.CFG, {"max_active": 0 if full else 10, "search_every_min": 5})
            checks = []
            self.x.upgrade = lambda t: (checks.append(t), self.x.st.update(last_upgrade=t))
            self.x.search = lambda: None
            for _ in range(31):
                self.clock[0] += 60
                self.x.round()
            self.assertEqual(len(checks), 2 if full else 0)

    def test_salads_quota_caps_the_slots_when_max_active_is_higher(self):
        # max_active is set above the quota so a raised quota is used at once. Until then, full means full.
        self.group(cls="RTX 2060 (6 GB)", pri="low")
        self.x.st["quota"] = 1
        w.save(w.CFG, {"max_active": 30, "search_every_min": 5})
        calls = []
        self.x.search = lambda: calls.append(1)
        self.x.upgrade = lambda t: self.x.st.update(last_upgrade=t)
        for _ in range(16):
            self.clock[0] += 60
            self.x.round()
        self.assertEqual(len(calls), 1)  # only the hourly search
        self.x.st["quota"] = 2           # Salad raises the quota
        for _ in range(16):
            self.clock[0] += 60
            self.x.round()
        self.assertGreater(len(calls), 2)  # now a slot is empty


class TestSearchTiming(Base):
    def rounds(self, minutes, empty=True):
        w.save(w.CFG, {"search_every_min": 5, "max_active": 10 if empty else 0})  # round() re-reads config.json
        self.http.on("GET", "/quotas", (200, {"container_groups_quotas": {"container_replicas_quota": 10}}))
        calls = []
        self.x.search = lambda: calls.append(self.clock[0])
        for _ in range(minutes):
            self.clock[0] += 60
            self.x.round()
        return calls

    def test_it_searches_every_5_min_while_a_slot_is_empty(self):
        self.assertEqual(len(self.rounds(16)), 4)  # at 08:01 (the hour's), 08:06, 08:11 and 08:16

    def test_full_means_only_the_hourly_search(self):
        self.assertEqual(len(self.rounds(16, empty=False)), 1)


class TestLogOutage(Base):
    def test_a_log_outage_doesnt_drop_a_mining_pc(self):
        g = self.group(pri="medium")
        self.step(g, 1, "m1")
        self.mine(g, "m1", 199, 10, shares=False)
        self.x.st["last_log_ok"] = self.clock[0]  # then Salad's log reads fail
        self.step(g, 8, "m1")
        self.assertFalse(self.http.made("POST", "/reallocate"))
        self.x.st["last_log_ok"] = self.clock[0]  # reads work again, and still no reading: the miner stopped
        self.step(g, 1, "m1")
        self.assertTrue(self.http.made("POST", "/instances/inst-m1/reallocate"))

    def test_pool_shares_keep_a_pc_whose_readings_stopped(self):
        g = self.group(pri="medium")
        self.step(g, 1, "m1")
        self.mine(g, "m1", 199, 10)
        for _ in range(8):
            g["last_share"] = self.clock[0]  # the pool still gets shares, though no reading comes
            self.step(g, 1, "m1")
        self.assertFalse(self.http.made("POST", "/reallocate"))

    def test_a_long_outage_is_reported_once(self):
        g = self.group()
        self.x.st["last_log_ok"] = self.clock[0] - 11 * 60
        self.http.on("POST", "/log-entries", (408, {}))
        self.x.logs([g])
        self.x.logs([g])
        self.assertEqual(self.events().count("WARN Salad log reads have failed for 11 min"), 1)


class TestNoLogPc(Base):
    """30 October: 5090-47's PC sent no log lines for 4¾ h while Kryptex credited its shares at about $0.28/hr against
    its $0.33/hr, and no rule judged it. Such a box is judged on its last full hour of Kryptex credit."""
    def run_on(self, per_bucket, minutes, read=0):
        g = self.group()
        g["kx"] = True
        share = USD_TH_HR / PRICE * 2 ** 32 / 3.6e15 * 2 ** 21                          # PRL the network pays a share
        self.step(g, 1, "m1")
        self.mine(g, "m1", 199, read)            # readings for its first `read` minutes, then none
        for _ in range(minutes):
            self.clock[0] += 60
            t = self.clock[0]
            g["last_share"] = t                                                          # Kryptex gets its shares...
            g["kx_b"] = {str(s * 1000): [per_bucket, share]
                         for s in range(int(g["pc_since"]) // 600 * 600, int(t), 600)}
            self.x.st["kx_count_t"] = g["kx_chart_t"] = t
            g["has_pc"], g["_machine"], g["instance"] = True, "m1", "inst-m1"            # ...but no reading comes
            self.x.rules(g, t)
            if g["ended"] or g["machine"] is None:
                break
        return g

    def test_a_box_whose_own_chart_read_failed_isnt_judged_on_it(self):
        # The global read time moves on even when this group's chart read fails (an outage, a bot-check page): its
        # missing buckets would count as no credit at all.
        g = self.group()
        g["kx"], t = True, self.clock[0] + 3 * 3600
        self.x.st["kx_count_t"] = t
        g["kx_chart_t"] = t - 20 * 60
        self.assertIsNone(self.x.credit_rate(g, self.clock[0], t))
        g["kx_chart_t"] = t
        self.assertEqual(self.x.credit_rate(g, self.clock[0], t), 0)

    def test_a_pc_whose_credit_doesnt_clear_the_bar_is_left(self):
        g = self.run_on(5, 100)                  # 30 shares an hour: about $0.08 against $0.11
        # Left for its rate, as rule 5 leaves: the PC keeps that rate, and an unpaid class isn't held 24 h as failed.
        self.assertGreater(self.x.st["bad_pcs"]["m1"]["ths"], 0)
        self.assertIn("by Kryptex's count of its shares over the last hour (its PC sends no log lines) on PC m1",
                      self.events())

    def test_one_whose_credit_clears_it_stays(self):
        g = self.run_on(10, 100)                 # 60 shares an hour: about $0.17
        self.assertFalse(self.http.made("POST", "/reallocate"))
        self.assertFalse(g["ended"])
        self.assertEqual(g["machine"], "m1")

    def test_it_waits_for_a_full_hour_of_credit(self):
        g = self.run_on(5, 80)                   # the hour ending 25 min ago doesn't start after it got the PC yet
        self.assertFalse(self.http.made("POST", "/reallocate"))
        self.assertFalse(g["ended"])

    def test_a_pc_whose_logs_stop_is_judged_on_its_credit_too(self):
        # 31 October: 5070-127's readings on 69461ace stopped 5 minutes in while its shares kept coming.
        g = self.run_on(5, 100, read=5)          # 199 TH/s clears the bar, but Kryptex credits about $0.08
        self.assertIn("by Kryptex's count of its shares over the last hour (no reading from its PC for", self.events())
        self.assertIsNone(g["machine"])

    def test_one_whose_logs_stop_and_whose_credit_clears_stays(self):
        g = self.run_on(10, 100, read=5)
        self.assertFalse(self.http.made("POST", "/reallocate"))
        self.assertEqual(g["machine"], "m1")

    def test_a_stale_chart_read_judges_nothing(self):
        g = self.group()
        g["kx"], g["kx_b"] = True, {}
        self.x.st["kx_count_t"] = self.clock[0] - 20 * 60
        self.assertIsNone(self.x.credit_rate(g, self.clock[0] - 3 * 3600, self.clock[0]))


class TestPoolTotals(Base):
    POOL = {"stats": {"paid": "156064257", "balance": "20000000", "hashes": "8875147264", "hashrate_1h": 264765.8},
            "unconfirmed": [{"reward": "102092647"}, {"reward": "50000000"}],
            "unlocked": ["126028:4f27:2262:2266:92794907", "1791673994", "126003:bbff:2260:2266:56925295", "1791670000"],
            "workers": []}

    def test_the_pool_totals_are_read(self):
        self.x.cfg["wallet"] = os.environ["PRL_WALLET"]
        self.http.on("GET", "herominers", (200, self.POOL))
        self.x.pool()
        pt = self.x.st["pool_tot"]
        self.assertAlmostEqual(pt["paid"], 1.56064257)
        self.assertAlmostEqual(pt["balance"], 0.2)
        self.assertAlmostEqual(pt["unconfirmed"], 1.52092647)
        self.assertEqual(pt["blocks"], 4)
        self.assertAlmostEqual(pt["ths_1h"], 264765.8 * 419 / 93644)

    def test_each_boxs_work_at_herominers_is_valued_as_it_comes_in(self):
        g = self.group()
        unit = USD_TH_HR / PRICE * 2 ** 32 / 3.6e15                                     # PRL for one unit of work (2^32 hashes)
        row = lambda shares: {"hashes": str(shares * 2 ** 21), "lastShare": g["created"] + 60}
        self.x.hm_count(g, row(1))                                       # one share
        self.assertAlmostEqual(g["hm_gross"], 2 ** 21 * unit)
        self.x.st["mkt"]["prl_th_hr"] *= 2                               # the network pays twice as much now
        self.x.hm_count(g, row(3))                                       # two more shares, at the new pay
        self.assertAlmostEqual(g["hm_gross"], 5 * 2 ** 21 * unit)
        self.x.hm_count(g, row(1))                                       # the pool started the worker's count again
        self.assertAlmostEqual(g["hm_gross"], 7 * 2 ** 21 * unit)
        self.x.hm_count(g, None)                                         # no row: nothing changes
        self.assertAlmostEqual(g["hm_gross"], 7 * 2 ** 21 * unit)

    def test_work_an_earlier_group_of_the_same_name_left_doesnt_count(self):
        g = self.group()
        self.x.hm_count(g, {"hashes": str(5 * 2 ** 21), "lastShare": g["created"] - 600})
        self.assertEqual(g["hm_gross"], 0)
        self.x.hm_count(g, {"hashes": str(6 * 2 ** 21), "lastShare": g["created"] + 60})   # this group's first share
        self.assertAlmostEqual(g["hm_gross"], 2 ** 21 * USD_TH_HR / PRICE * 2 ** 32 / 3.6e15)

    def test_the_report_shows_what_the_pool_credited(self):
        g = self.group()
        g["prl"], g["spend"], g["hm_units"], g["hm_gross"] = 8.0, 6.0, 1.0, 8.0
        self.x.st["pool_tot"] = {"t": T0, "paid": 1.5, "balance": 0.5, "unconfirmed": 4.0, "blocks": 6,
                                 "hashes": 0, "ths_1h": 0}
        self.x.write_report()
        with open(os.path.join(TMP, "report.md"), encoding="utf-8") as f:
            report = f.read()
        # Work worth 8 PRL at the network's rate; in under 10 blocks the pool's credit ratio isn't used yet.
        self.assertIn("| **8.000\\*** |\n", report)  # the All row
        self.assertIn("| ⛏️ PRL | 0 TH/s | 0.500 | 4.000 | 1.500 |", shown(report))  # straight from the pool: no stars
        self.assertNotIn("has credited", report)   # the ratio is in the notes, not the report, since 20 October
        self.assertNotIn("Locked", report)


class TestCreditRatio(Base):
    """Once the pool has credited us in 10 blocks, the table counts on the share of our estimate it credited."""
    def report(self, blocks=20, cfg=None):
        g = self.group()
        g["prl"], g["spend"], g["hm_units"], g["hm_gross"] = 8.0, 6.0, 1.0, 8.0
        self.x.st["pool_tot"] = {"t": T0, "paid": 1.5, "balance": 0.5, "unconfirmed": 4.0, "blocks": blocks,
                                 "hashes": 0, "ths_1h": 0}
        self.x.cfg.update(cfg or {})
        self.x.write_report()
        with open(os.path.join(TMP, "report.md"), encoding="utf-8") as f:
            return f.read()

    def test_the_first_line_starts_with_a_readable_time(self):
        self.assertTrue(self.report().startswith("**3:00 am Fri** · 0/"))  # no rule above it; no zone or date since 3 Nov

    def test_the_time_is_new_york_time_and_says_edt_in_summer(self):
        t = w.parse_iso("2026-10-17T15:53:00Z")
        self.assertEqual(w.stamp(t), "11:53 am EDT, Sat, Oct 17")

    def test_the_date_is_in_us_style(self):
        self.assertEqual(w.stamp(w.parse_iso("2026-10-20T00:09:00Z")), "8:09 pm EDT, Mon, Oct 19")
        self.assertEqual(w.stamp(w.parse_iso("2026-11-01T15:00:00Z")), "10:00 am EST, Sun, Nov 1")  # no 0 before the day

    def test_the_time_is_on_the_12_hour_clock(self):
        at = lambda s: w.clock(w.parse_iso(s))
        self.assertEqual(at("2026-10-20T00:00:00Z"), "8:00 pm EDT")     # 20:00 in New York
        self.assertEqual(at("2026-10-19T16:05:00Z"), "12:05 pm EDT")    # noon
        self.assertEqual(at("2026-10-20T04:30:00Z"), "12:30 am EDT")    # midnight
        self.assertEqual(at("2027-01-15T14:00:00Z"), "9:00 am EST")

    def test_the_first_line_leaves_out_what_the_all_row_shows(self):
        first = self.report().split("\n")[0]
        # The credit left ($100 less $6.00 spent); no box is billing, so no hours.
        self.assertEqual(first, "**3:00 am Fri** · 0/1 mining · Salad $94.00* left")

    def test_the_empty_slots_share_one_row_with_their_count(self):
        report = self.report(cfg={"max_active": 10})
        empty = f"| ⬜{w.NB}empty{w.NB}×9 | — | — | — | — |"
        self.assertEqual(report.count(empty + "\n"), 1)              # 1 group, 10 slots: one row for the other 9
        self.assertEqual(report.count("empty"), 1)
        self.assertIn(" · 0/10 mining · Salad $", report)                    # counted against the slots, not the groups
        rows =[l for l in report.split("\n") if l.startswith("| ")]
        self.assertLess(rows.index(empty), rows.index(next(l for l in rows if l.startswith("| **All**"))))
        self.assertTrue(all(len(shown(l)) <= 90 for l in rows))

    def test_nothing_but_the_tables_under_the_heading(self):
        self.x.st["kx_tot"] = {"t": T0, "total": 1.0, "confirmed": 1.0, "unconfirmed": 0.0, "paid": 0.0}
        self.x.cfg["safetrade"] = {"sold": 1.0, "received": 1.5, "fees": 0.0, "usdt": 1.5}
        report = self.report(cfg={"max_active": 10, "xmr_wallet": "4" + "a" * 94, "xmr_groups": ["*"]})
        lines = report.split("\n")
        self.assertEqual(lines[next(i for i, l in enumerate(lines) if l.startswith("| **All**")) + 1], "")  # All ends it
        self.assertTrue(report.endswith(" |\n"))                     # nothing under the tables
        for gone in ("⛏️ mining ·", "our own count or estimate", "(K) mines Pearl on Kryptex", "is Salad's bill",
                     "has credited", "pays out from", "SafeTrade", "have mined", "credit_offset", "on Salad for",
                     "spent", "Cost per", "Credit left", "costs us"):
            self.assertNotIn(gone, report)

    def test_the_heading_says_how_many_days_the_credit_lasts(self):
        self.group(pri="low")["has_pc"] = True                      # $0.15/hr against $94.00 of credit: 627 h
        self.assertIn(" · Salad $94.00* left · 26*d\n", self.report(cfg={"max_active": 2}))

    def test_under_a_day_of_credit_shows_in_hours(self):
        self.assertEqual([w.short_lasts(h) for h in (627, 36, 24, 23.6, 5)], ["26d", "2d", "1d", "24h", "5h"])

    def test_a_full_account_has_no_empty_rows(self):
        report = self.report()                                       # 1 group, 1 slot
        self.assertNotIn("empty", report)

    def test_salads_quota_caps_the_rows_too(self):
        self.x.st["quota"] = 3
        report = self.report(cfg={"max_active": 10})
        self.assertIn(f"| ⬜{w.NB}empty{w.NB}×2 |", report)
        self.assertIn(" · 0/3 mining · Salad $", report)

    def test_an_empty_slot_has_a_cell_for_monero_when_it_is_on(self):
        self.x.cfg["xmr_wallet"] = "4abc"
        self.assertIn(f"| ⬜{w.NB}empty{w.NB}×1 | — | — | — | — | — | — |\n", self.report(cfg={"max_active": 2}))

    def test_the_table_counts_on_what_the_pool_credits(self):
        report = self.report()
        # The box's work is worth 8 PRL at the network's rate; the pool credits 75%: 6.
        self.assertIn(f"| 4080{w.NB}bat. | ⏳ | — | — | 6.000* |\n", report)
        self.assertIn("| **6.000\\*** |\n", report)  # the All row

    def test_the_ratio_has_a_floor(self):
        # 8 × 90% = 7.20 PRL, not 8 × 75%
        self.assertIn("| **7.200\\*** |\n", self.report(cfg={"yield_floor": 0.9}))
        self.assertAlmostEqual(self.x.credit_ratio(), 0.9)

    def test_the_rules_use_config_yield(self):
        self.report()
        self.assertAlmostEqual(self.x.usd(), USD_TH_HR * 0.75)        # "auto": the credit ratio
        self.x.cfg["yield"] = 1.0
        self.assertAlmostEqual(self.x.usd(), USD_TH_HR)               # fixed: the network's rate
        self.x.write_report()
        with open(os.path.join(TMP, "report.md"), encoding="utf-8") as f:
            # the table still counts on the ratio: 6 PRL, not 8
            self.assertIn("| **6.000\\*** |\n", f.read())

    def test_a_pc_judged_at_the_credited_rate(self):
        # 199 TH/s at medium clears 10% at the network's rate (+18%), not at 75% of it (−9%).
        self.report()
        g = list(self.x.st["groups"].values())[0]
        g.update(pri="medium", price=0.19)
        self.x.st["paid_classes"] = []
        self.step(g, 1, "m1")
        self.mine(g, "m1", 199, 6)
        self.assertIn("REALLOCATED", self.events())


class TestMeasuredRates(Base):
    """A class is judged on the median TH/s of the PCs it has mined on here, not its benchmark."""
    def mined(self, cls, pcs, pri="low"):
        for i, ths in enumerate(pcs):
            g = self.group(cls=cls, pri=pri)
            self.step(g, 1, f"p{len(self.x.st['groups'])}")
            self.mine(g, g["machine"], ths, 6)
            self.x.record_rates(self.clock[0])

    def test_the_benchmark_until_a_pc_has_mined(self):
        self.assertEqual(self.x.rate("RTX 4080 (16 GB)"), 199)

    def test_the_median_of_the_pcs_it_mined_on(self):
        self.mined("RTX 4080 (16 GB)", [150, 210, 220], pri="medium")
        self.assertEqual(self.x.rate("RTX 4080 (16 GB)"), 210)

    def test_a_faster_measured_rate_lets_a_class_move_up(self):
        # At its 40 TH/s benchmark a 2060 clears 10% only up to medium ($0.040, +15%) and not high ($0.050).
        # Measured at 60 here, high clears too: 60 × 0.00117 = $0.070 against $0.050 (+29%).
        self.assertLess(self.x.margin("RTX 2060 (6 GB)", "high"), 0.10)
        self.mined("RTX 2060 (6 GB)", [60])
        self.assertGreater(self.x.margin("RTX 2060 (6 GB)", "high"), 0.10)

    def test_old_pcs_are_forgotten(self):
        self.mined("RTX 4080 (16 GB)", [150], pri="medium")
        self.clock[0] += 8 * 86400
        self.x.record_rates(self.clock[0])
        self.assertEqual(self.x.rate("RTX 4080 (16 GB)"), 199)

    def test_the_first_time_it_fills_from_the_ledger(self):
        for m in ("m1", "m2", "m3"):
            g = self.group(pri="medium")
            g["readings"] = [[self.clock[0] + 60 * i, m, 180.0, 0] for i in range(6)]
            g["ended"] = self.clock[0]
        self.x.record_rates(self.clock[0] + 600)
        self.assertEqual(self.x.rate("RTX 4080 (16 GB)"), 180)

    def test_one_or_two_slow_pcs_don_t_lower_the_benchmark(self):
        # OPEN.md #62: a 5090 left at 131 TH/s would have set the class's rate to 131 against its 418.
        self.mined("RTX 4080 (16 GB)", [150], pri="medium")
        self.assertEqual(self.x.rate("RTX 4080 (16 GB)"), 199)
        self.mined("RTX 4080 (16 GB)", [160], pri="medium")
        self.assertEqual(self.x.rate("RTX 4080 (16 GB)"), 199)
        self.mined("RTX 4080 (16 GB)", [170], pri="medium")   # the third PC: now the median rules
        self.assertEqual(self.x.rate("RTX 4080 (16 GB)"), 160)

    def test_a_new_group_is_created_at_the_measured_rate(self):
        self.mined("RTX 4080 (16 GB)", [210], pri="medium")
        g = self.group(pri="low")
        self.assertEqual(g["rate"], 210)
        self.assertIn("margin at 210 TH/s", self.events())


class TestStartingBoxes(Base):
    def test_a_box_starting_on_a_new_pc_is_left_out_of_the_profit_total(self):
        a, b = self.group(pri="medium"), self.group(cls="RTX 2060 (6 GB)", pri="low")
        self.step(a, 1, "m1")
        self.mine(a, "m1", 200, 5)
        self.step(b, 0, "m2")
        self.x.write_report()
        with open(os.path.join(TMP, "report.md"), encoding="utf-8") as f:
            report = f.read()
        self.assertIn(f"| 2060{w.NB}low | 0 | 0.03 | — |", report)
        # $/hr counts both bills; Profit/hr only the 4080: 200 × 0.00117 − 0.19 = +0.044.
        self.assertIn(f"| **All** | **200** | **0.22** | **+0.04\\*{w.NB}(+19%\\*)** |", report)
        self.assertIn(" · 1/2 mining · Salad $", report)  # the starting box counts as not mining yet

    def test_stars_inside_bold_are_escaped(self):
        # "**+0.27* (+24%*)**" doesn't render as bold: Markdown takes the stars for more emphasis.
        self.assertEqual(w.bold("+0.27* (+24%*)"), "**+0.27\\* (+24%\\*)**")

    def test_ended_groups_are_one_row_with_their_count(self):
        for kind in ("released", "released", "failed"):
            g = self.group()
            g["ended"], g["end_kind"], g["prl"], g["spend"] = self.clock[0], kind, 1.0, 1.0
        self.x.write_report()
        with open(os.path.join(TMP, "report.md"), encoding="utf-8") as f:
            report = f.read()
        # They ended before the pools' counts were kept: 1 PRL each by the ledger's estimate, before 10 blocks.
        self.assertIn(f"| Ended{w.NB}×3 | — | — | — | 3.000* |", report)

    def test_estimates_are_starred_and_api_figures_are_not(self):
        a = self.group(pri="medium")
        self.step(a, 1, "m1")
        self.mine(a, "m1", 200, 5)
        self.x.write_report()
        with open(os.path.join(TMP, "report.md"), encoding="utf-8") as f:
            report = f.read()
        # TH/s (the miner's log) and $/hr (Salad's price list) come from an API; the rest is our own count.
        self.assertIn(f"| 4080{w.NB}med | 200 | 0.19 | +0.04*{w.NB}(+19%*) |", report)
        self.assertRegex(report, r" · Salad \$[\d.]+\* left · \d+\*(h|d)\n")

    def test_a_box_with_no_reading_after_15_min_counts_again(self):
        a = self.group(pri="medium")
        self.step(a, 1, "m1")
        self.clock[0] += 16 * 60
        self.x.write_report()
        with open(os.path.join(TMP, "report.md"), encoding="utf-8") as f:
            self.assertIn("| 0 | 0.19 | -0.19* |", f.read())


class TestBadPcs(Base):
    def test_a_pc_another_group_left_is_left_at_once(self):
        a = self.group(pri="medium")
        self.step(a, 1, "m1")
        self.mine(a, "m1", 120, 6)   # slow: left
        self.assertIn("REALLOCATED biz-rtx4080 off PC m1", self.events())
        b = self.group(pri="medium")
        self.step(b, 1, "m1")        # another group gets the same PC
        self.assertEqual(len(self.http.made("POST", "/instances/inst-m1/reallocate")), 2)
        self.assertIn("REALLOCATED biz-rtx4080-2 off PC m1 (biz-rtx4080 left this PC at", self.events())
        self.assertIn("not counted toward its 3", self.events())
        self.assertEqual(b["reallocs"], 0)

    def test_after_a_day_the_rate_a_pc_was_left_at_still_counts(self):
        # The bad list forgets a PC after 24 h, but the rate it was left at is kept 7 days (pc_rates), even when it
        # was left at its first judgment: until the 22 October review it was never recorded then.
        a = self.group(pri="medium")
        self.step(a, 1, "m1")
        self.mine(a, "m1", 120, 6)                   # $0.140/hr against $0.19: left at its first judgment
        self.assertEqual(self.x.st["pc_rates"]["RTX 4080 (16 GB)"]["m1"][0], 120)
        self.clock[0] += 25 * 3600
        b = self.group(pri="medium")
        self.step(b, 1, "m1")
        self.assertEqual(len(self.http.made("POST", "/instances/inst-m1/reallocate")), 2)
        self.assertIn("(PC m1 made 120 TH/s 25 h ago,", self.events())
        self.assertEqual(b["reallocs"], 0)
        c = self.group(pri="batch")                  # at $0.11/hr 120 TH/s is +22%: the PC is kept
        self.step(c, 1, "m1")
        self.assertEqual(len(self.http.made("POST", "/instances/inst-m1/reallocate")), 2)

    def test_a_pc_salad_took_back_isnt_bad(self):
        a = self.group(pri="medium")
        self.step(a, 1, "m1")
        self.mine(a, "m1", 200, 6)
        self.step(a, 1, None)       # Salad takes the PC back
        self.assertEqual(self.x.st.get("bad_pcs", {}), {})

    def test_one_low_reading_doesnt_move_a_box_but_two_do(self):
        # Rule 5 judges the median of the last 3 readings: on 20 October 5070-31 was moved off a PC at 133 TH/s for
        # one reading of 3 between two of 133.
        g = self.group(pri="medium")               # $0.19/hr: 200 TH/s is +19%, 120 is -35%
        self.step(g, 1, "m1")
        self.mine(g, "m1", 200, 5)
        self.mine(g, "m1", 50, 1)                  # one bad minute: the mean of 200, 200, 50 would be under 10%
        self.mine(g, "m1", 200, 3)
        self.assertEqual(self.http.made("POST", "/reallocate"), [])
        self.assertEqual(self.x.pc_rate(g), 200)
        self.mine(g, "m1", 120, 2)                 # the PC really slows: left on the second low reading
        self.assertEqual(len(self.http.made("POST", "/reallocate")), 1)
        self.assertIn("at 120 TH/s on PC m1", self.events())

    def test_a_pc_salad_takes_back_three_times_in_a_day_goes_on_the_bad_list(self):
        # 17-19 October: 3323a855 was handed to 3090 Ti groups 19 times in 38 hours and taken back within minutes
        # nearly every time.
        a = self.group(pri="medium")
        for i in range(3):
            self.step(a, 1, "m1")
            self.step(a, 3, None)    # taken back 3 minutes after it was handed over
            self.assertEqual("m1" in self.x.st.get("bad_pcs", {}), i == 2)
        self.assertIn("NOTE PC m1 goes on the bad list: Salad took it back within 10 min of handing it over, or "
                      "before it mined, 3 times in 24 h", self.events())
        self.assertNotIn("m1", self.x.st["pc_drops"])
        b = self.group(pri="medium")
        self.step(b, 1, "m1")        # the next group that gets it moves off at once, uncounted
        self.assertEqual(len(self.http.made("POST", "/instances/inst-m1/reallocate")), 1)
        self.assertIn("REALLOCATED biz-rtx4080-2 off PC m1 (biz-rtx4080 left this PC at", self.events())
        self.assertEqual(b["reallocs"], 0)

    def test_a_pc_taken_back_before_the_box_mined_counts_though_it_held_it_longer(self):
        # 2-3 November: ffa8ce60 held 2070 boxes 18-19 minutes, never mining, six times.
        a = self.group(pri="medium")
        for i in range(3):
            self.step(a, 1, "m1")
            self.step(a, 19, None)   # 19 minutes, no mining reading
            self.assertEqual("m1" in self.x.st.get("bad_pcs", {}), i == 2)
        b = self.group(pri="medium")
        self.step(b, 1, "m2")
        self.step(b, 35, None)       # held over drop_unmined_min: not a drop
        self.assertNotIn("m2", self.x.st.get("pc_drops", {}))

    def test_only_quick_drops_within_a_day_count(self):
        a = self.group(pri="medium")
        self.step(a, 1, "m1")
        self.step(a, 3, None)                        # a quick drop
        self.step(a, 1, "m1")
        self.mine(a, "m1", 200, 12)
        self.step(a, 1, None)                        # taken back after 13 minutes: not a drop
        self.assertEqual(len(self.x.st["pc_drops"]["m1"]), 1)
        self.clock[0] += 25 * 3600                   # the first drop is over a day old
        b = self.group(pri="medium")
        for _ in range(2):
            self.step(b, 1, "m1")
            self.step(b, 2, None)
        self.assertEqual(len(self.x.st["pc_drops"]["m1"]), 2)
        self.assertNotIn("m1", self.x.st.get("bad_pcs", {}))


class TestCritic(Base):
    def setUp(self):
        super().setUp()
        self.x.st["created"] = T0 - 7200
        self.g = self.group()

    def pool(self, ths_1h=200.0, work=None, cred=None, blocks=100):
        work = self.g["prl"] if work is None else work
        hashes = work * 3600 / (419 / 93644 * USD_TH_HR / PRICE)
        cred = work if cred is None else cred
        self.x.st["pool_tot"] = {"t": self.clock[0], "paid": cred, "balance": 0.0, "unconfirmed": 0.0,
                                 "blocks": blocks, "hashes": hashes, "ths_1h": ths_1h}

    def mined_an_hour(self, ths=200.0):
        self.g["readings"] = [[self.clock[0] - 60 * i, "m1", ths, 0] for i in range(60)]
        self.g["prl"] = 5.0

    def test_no_drift_when_the_pool_agrees(self):
        self.mined_an_hour()
        self.pool(ths_1h=190.0)
        self.x.critic(self.clock[0])
        self.assertNotIn("DRIFT", self.events())

    def test_the_pool_seeing_less_hashrate_is_drift(self):
        self.mined_an_hour()
        self.pool(ths_1h=150.0)
        self.x.critic(self.clock[0])
        self.assertIn("DRIFT hashrate: the pool saw 150 TH/s over the last hour; the miners reported 200 (-25%)", self.events())
        self.x.critic(self.clock[0] + 60)  # once an hour
        self.assertEqual(self.events().count("DRIFT"), 1)

    def test_a_ledger_ahead_of_the_pools_work_is_drift(self):
        self.mined_an_hour()
        self.pool(work=4.0)
        self.x.critic(self.clock[0])
        self.assertIn("DRIFT ledger: the pool's count of our work is worth 4.000 PRL; the ledger says 5.000 (-20%)",
                      self.events())

    def test_credit_short_by_more_than_luck_is_drift(self):
        self.mined_an_hour()
        self.pool(cred=3.0, blocks=100)  # 2 / sqrt(100) = 20%; 40% short
        self.x.critic(self.clock[0])
        self.assertIn("DRIFT credit: the pool has credited 3.000 PRL for work worth 5.000 (-40%", self.events())

    def test_no_ledger_or_credit_drift_with_the_fleet_on_kryptex(self):
        # 14 November: everything on Kryptex, HeroMiners' totals frozen, and "DRIFT ledger ... (-38%)" every hour.
        self.mined_an_hour()
        self.g["kx"] = True
        self.pool(work=3.0, cred=1.0)
        self.x.critic(self.clock[0])
        self.assertNotIn("DRIFT", self.events())

    def test_credit_short_over_few_blocks_is_luck(self):
        self.mined_an_hour()
        self.pool(cred=3.0, blocks=6)  # 2 / sqrt(6) = 82%
        self.x.critic(self.clock[0])
        self.assertNotIn("DRIFT", self.events())


class TestSafeTrade(Base):
    BAL = [{"currency": "pearl", "balance": "1.1461474", "locked": "0.5"},
           {"currency": "usdt", "balance": "9.0505421", "locked": "0"},
           {"currency": "xmr", "balance": "0.000008", "locked": "0"}]

    def fill(self, fid, market="pearlusdt", amount=2.0, price=1.9, order_side="sell", side="buy", order=None):
        return {"id": fid, "order_id": order or fid * 10, "market": market, "price": str(price), "amount": str(amount),
                "total": str(amount * price), "side": side, "order_side": order_side, "fee_currency": "usdt",
                "fee": str(amount * price / 1000), "created_at": w.iso(self.clock[0] - 3600)}

    def setUp(self):
        super().setUp()
        os.environ["SAFETRADE_API_KEY"], os.environ["SAFETRADE_API_SECRET"] = "k" * 16, "s" * 32
        self.addCleanup(os.environ.pop, "SAFETRADE_API_KEY", None)
        self.addCleanup(os.environ.pop, "SAFETRADE_API_SECRET", None)
        self.x.cfg.update(xmr_wallet="4" + "a" * 94)
        # Newest first, as SafeTrade lists them. The buy of USDC isn't a sale.
        self.fills = [self.fill(5), self.fill(4, amount=1.0, price=2.0), self.fill(3, price=1.5),
                      self.fill(2, market="xmrusdt", amount=0.01, price=620.1),
                      self.fill(1, market="usdcusdt", amount=10.0, price=0.999, order_side="buy", side="sell")]
        self.http.on("GET", r"safetrade\.com/api/v2/trade/account/balances/spot$", (200, self.BAL))
        self.http.on("GET", r"safetrade\.com/api/v2/trade/market/trades\?", self.page)
        # Deposits by coin: two pages of PRL (one rejected), one of XMR.
        self.deposits = {"pearl": [{"amount": "1.5", "status": "collected"}] * 100 + [{"amount": "2.0", "status": "collected"},
                                   {"amount": "9.0", "status": "rejected"}],
                         "xmr": [{"amount": "0.010368", "status": "collected"}]}
        self.http.on("GET", r"safetrade\.com/api/v2/trade/account/deposits\?", self.deposit_page)
        # The USDC bought (fill 1) withdrawn, some USDT withdrawn, and a failed withdrawal that doesn't count.
        self.http.on("GET", r"safetrade\.com/api/v2/trade/account/withdraws\?", (200, [
            {"currency_id": "usdt", "amount": "2.0", "fee": "1", "status": "succeed"},
            {"currency_id": "usdt", "amount": "50.0", "fee": "1", "status": "failed"},
            {"currency_id": "usdc", "amount": "9.0", "fee": "0.9", "status": "succeed"}]))
        st = self.x.st
        st["pool_tot"] = {"t": T0, "ths_1h": 0, "balance": 0.744, "unconfirmed": 0.0, "paid": 151.622, "blocks": 0}
        st["xmr_tot"] = {"khs_1h": 5.1, "balance": 0.000949, "pending": 0.000094, "paid": 0.010368}

    def page(self, _):
        n = int(re.search(r"page=(\d+)", self.http.calls[-1][1]).group(1))
        return 200, self.fills[(n - 1) * 100:n * 100]

    def deposit_page(self, _):
        url = self.http.calls[-1][1]
        coin, n = re.search(r"currency=(\w+)", url).group(1), int(re.search(r"page=(\d+)", url).group(1))
        return 200, self.deposits.get(coin, [])[(n - 1) * 100:n * 100]

    def row(self, coin):
        return next(shown(l) for l in self.report().splitlines()
                    if l.startswith(f"| {coin} |") or re.match(rf"\| (⛏️|🪙) {re.escape(coin)}( \(\$[\d.]+\))? \|", shown(l)))

    def report(self):
        self.x.write_report()
        with open(os.path.join(TMP, "report.md"), encoding="utf-8") as f:
            return f.read()

    def test_off_without_keys(self):
        del os.environ["SAFETRADE_API_KEY"]
        self.x.safetrade()
        self.assertFalse(self.http.made("GET", "safetrade"))
        self.assertNotIn("SafeTrade", self.report())

    def test_one_table_from_pools_paid_to_the_usdt_left(self):
        self.x.st["kx_tot"] = {"confirmed": 0.0, "unconfirmed": 2.6, "paid": 45.121}
        self.x.safetrade()
        report = self.report()
        self.assertNotIn("| Pool |", report)           # the pools are in this table since 3 November
        rows = [shown(l) for l in report.splitlines() if l.startswith("| ")]
        head = "| 💵 SafeTrade | At pool | Paid | Unsold | Sold | Fees | USDT |"
        # At pool: HeroMiners' 0.744 unpaid, Kryptex's 2.6 pending, and the 44.743 paid that hasn't reached SafeTrade
        # (196.743 paid by both, 152.000 received: the deposits less the rejected one). Waiting held plus in open
        # orders; Sold every sale: 2.0 at 1.9, 1.0 at 2.0 and 2.0 at 1.5 make 8.8 USDT, of which 0.1% fees.
        self.assertEqual(rows[rows.index(head) + 1:], [
            "| ⛏️ PRL ($1.39) | 48.087 | 196.743 | 1.646 | 5.000 | $0.01 | +$8.79 |",   # PRL's price beside it
            "| 🪙 XMR | 0.001043 | 0.010368 | 0.000008 | 0.010000 | $0.01 | +$6.19 |",
            # The 9 USDC and 2 USDT sent to the bank have no dates here, so they aren't this month's.
            "| Withdrawn in Jan | | | | | $0.00 | $0.00 |",
            "| On SafeTrade | | | | | $1.93 | $9.05 |"])  # every fee ($0.91 and $1.00 for the 9 USDC and 2 USDT sent), the USDT held
        self.assertEqual(len(self.http.made("GET", "deposits")), 3)   # two pages of PRL, one of XMR
        # XMR's price beside it too once the market's read (10 November), in whole dollars.
        self.x.st["xmr_mkt"] = {"t": self.clock[0], "price": 596.48, "per_hash": 1e-13, "usd_khs_hr": 0.001}
        self.assertIn("| 🪙 XMR ($596) | 0.001043 |", "\n".join(shown(l) for l in self.report().splitlines()))

    def test_usdt_sent_to_the_salad_wallet_is_its_own_row_not_the_banks(self):
        # 28 October: 5 USDT to the top-up wallet (1 of the 6 asked went in fees) paid for $5 of Salad credit; it was
        # counted in USDT out, the money that reached the bank. The bank's rows went on 2 November.
        self.http.on("GET", r"safetrade\.com/api/v2/trade/account/withdraws\?", (200, [
            {"currency_id": "usdt", "amount": "2.0", "fee": "1", "status": "succeed", "rid": "0xbank"},
            {"currency_id": "usdt", "amount": "5.0", "fee": "1", "status": "succeed", "rid": self.x.cfg["salad_wallet"]},
            {"currency_id": "usdc", "amount": "9.0", "fee": "0.9", "status": "succeed"}]))
        self.x.safetrade()
        rows = [shown(l) for l in self.report().splitlines() if l.startswith("| ")]
        self.assertEqual(rows[-4:], [
            "| 🪙 XMR | 0.001043 | 0.010368 | 0.000008 | 0.010000 | $0.01 | +$6.19 |",
            "| USDT to Salad | | | | | $1.00 | −$5.00 |",
            "| Withdrawn in Jan | | | | | $0.00 | $0.00 |",
            "| On SafeTrade | | | | | $2.93 | $9.05 |"])        # its fee counts with the rest

    def test_usdt_sent_to_clore_is_its_own_row_too(self):
        # 9 November: 50 USDT (3 fee) to the Clore business account's deposit address, which SafeTrade gives in lower
        # case. It paid for Clore credit, so it gets its own row and stays out of Withdrawn.
        now = self.clock[0]
        self.http.on("GET", r"safetrade\.com/api/v2/trade/account/withdraws\?", (200, [
            {"currency_id": "usdt", "amount": "50.0", "fee": "3", "status": "confirming", "created_at": w.iso(now - 3600),
             "rid": self.x.cfg["clore_wallet"].lower()},
            {"currency_id": "usdt", "amount": "5.0", "fee": "1", "status": "succeed", "rid": self.x.cfg["salad_wallet"]}]))
        self.x.safetrade()
        rows = [shown(l) for l in self.report().splitlines() if l.startswith("| ")]
        self.assertEqual(rows[-5:-1], [
            "| 🪙 XMR | 0.001043 | 0.010368 | 0.000008 | 0.010000 | $0.01 | +$6.19 |",
            "| USDT to Clore | | | | | $3.00 | −$50.00 |",
            "| USDT to Salad | | | | | $1.00 | −$5.00 |",
            "| Withdrawn in Jan | | | | | $0.00 | $0.00 |"])

    def test_withdrawn_is_this_months_transfers_to_our_other_accounts(self):
        now = self.clock[0]
        self.http.on("GET", r"safetrade\.com/api/v2/trade/account/withdraws\?", (200, [
            {"currency_id": "usdt", "amount": "20.0", "fee": "1", "status": "succeed", "created_at": w.iso(now - 3600)},
            {"currency_id": "usdt", "amount": "7.0", "fee": "1", "status": "succeed", "created_at": w.iso(now - 40 * 86400)},
            {"currency_id": "usdt", "amount": "5.0", "fee": "1", "status": "succeed", "created_at": w.iso(now - 3600),
             "rid": self.x.cfg["salad_wallet"]}]))
        self.x.safetrade()
        # Only the 20 sent this month: last month's 7 and the 5 to Salad's top-up wallet aren't in it.
        self.assertEqual(self.row("Withdrawn in Jan"), "| Withdrawn in Jan | | | | | $1.00 | −$20.00 |")

    def test_only_our_own_sell_orders_count(self):
        # A fill whose taker sold into our buy order is a buy of ours.
        self.fills = [self.fill(1, order_side="buy", side="sell")]
        self.x.safetrade()
        self.assertEqual(self.row("PRL"), "| ⛏️ PRL ($1.39) | 0.744 | 151.622 | 1.646 | 0.000 | $0.00 | +$0.00 |")

    def test_every_page_of_fills_counts(self):
        self.fills = [self.fill(300 - i, amount=1.0, price=2.0) for i in range(250)]
        self.x.safetrade()
        self.assertEqual(len(self.http.made("GET", "market/trades")), 3)
        self.assertIn("| 250.000 | $0.50 | +$499.50 |", self.row("PRL"))

    def test_a_new_sale_is_an_event_with_its_usdt_and_old_ones_are_not(self):
        self.x.safetrade()
        self.assertNotIn("SOLD", self.events())
        # One order filled twice, then a newer order: one event each, oldest first.
        self.fills = [self.fill(8, amount=0.5, price=2.0, order=200), self.fill(7, amount=1.0, price=2.1, order=100),
                      self.fill(6, amount=1.0, price=1.9, order=100)] + self.fills
        self.clock[0] += 60 * self.x.cfg["report_min"]   # the next report's read
        self.x.safetrade()
        sold = [l for l in self.events().splitlines() if " SOLD " in l]
        self.assertEqual(len(sold), 2)
        self.assertIn("SOLD 2.000 PRL on SafeTrade for $4.00 USDT after fees ($2.00 each)", sold[0])
        self.assertIn("SOLD 0.500 PRL on SafeTrade for $1.00 USDT after fees ($2.00 each)", sold[1])

    def test_requests_are_signed(self):
        self.x.safetrade()
        h = self.http.headers
        self.assertEqual(h["X-Auth-Apikey"], "k" * 16)
        want = w.hmac.new(b"s" * 32, (h["X-Auth-Nonce"] + "k" * 16).encode(), w.hashlib.sha256).hexdigest()
        self.assertEqual(h["X-Auth-Signature"], want)
        self.assertFalse([c for c in self.http.calls if c[0] != "GET"])

    def test_read_once_a_report_in_its_first_round(self):
        self.x.cfg["report_min"] = 15
        reads = lambda: len(self.http.made("GET", "balances"))
        self.x.safetrade()
        for _ in range(14):   # the rest of the quarter hour
            self.clock[0] += 60
            self.x.safetrade()
        self.assertEqual(reads(), 1)
        self.clock[0] += 60   # T0 + 15 min: the next report's first round
        self.x.safetrade()
        self.assertEqual(reads(), 2)

    def test_a_failed_read_is_tried_again_5_minutes_later(self):
        self.x.cfg["report_min"] = 15
        self.http.on("GET", r"safetrade\.com", (500, {}))
        self.x.safetrade()
        for _ in range(5):
            self.clock[0] += 60
            self.x.safetrade()
        self.assertEqual(len(self.http.made("GET", "balances")), 2)   # T0 and T0 + 5 min

    def test_a_refused_read_warns_once_keeps_the_last_and_says_when_it_was(self):
        self.x.safetrade()
        self.http.on("GET", r"safetrade\.com", (403, {"raw": ""}))
        for _ in range(4):
            self.clock[0] += 300
            self.x.safetrade()
        self.assertEqual(self.events().count("WARN can't read SafeTrade /account/balances/spot: HTTP 403"), 1)
        self.assertIn(f"| 💵 SafeTrade{w.NB}(read{w.NB}3:00{w.NB}am) | At pool |", shown(self.report()))
        self.assertEqual(self.row("PRL"), "| ⛏️ PRL ($1.39) | 0.744 | 151.622 | 1.646 | 5.000 | $0.01 | +$8.79 |")

    def test_a_read_from_before_deposits_and_withdrawals_were_read_shows_what_it_has(self):
        self.x.st["st_acct"] = {"t": self.clock[0], "coins": {"pearl": [1.0, 0.0], "usdt": [3.8, 0.0]},
                                "sold": {"pearl": [2.0, 3.8]}}
        self.assertEqual(self.row("PRL"), "| ⛏️ PRL ($1.39) | 0.744 | 151.622 | 1.000 | 2.000 | $0.00 | +$3.80 |")
        self.assertEqual(self.row("**On SafeTrade**"), "| On SafeTrade | | | | | $0.00 | $3.80 |")

    def test_a_read_from_before_the_totals_shows_no_row_until_the_next(self):
        self.x.st["st_acct"] = {"t": self.clock[0], "coins": {}, "sales": {}}
        self.assertNotIn("SafeTrade", self.report())


class TestClassPrices(Base):
    def test_a_running_group_takes_a_new_price(self):
        g = self.group(cls="RTX 4080 (16 GB)", pri="low")
        old = self.group(cls="RTX 4080 (16 GB)", pri="low")
        old["ended"] = True
        items = [{"name": n, "id": c["id"], "prices": [{"priority": p, "price": v} for p, v in c["prices"].items()]}
                 for n, c in CLASSES.items()]
        items[0]["prices"][1]["price"] = 0.163   # 4080 at low: 0.15 → 0.163
        self.http.on("GET", "/gpu-classes$", (200, {"items": items}))
        self.x.st["classes_t"] = 0
        self.x.classes()
        self.assertEqual(g["price"], 0.163)
        self.assertEqual(old["price"], 0.15)          # an ended group keeps what it cost
        self.assertEqual(self.events().count("PRICE"), 1)
        self.assertIn("now $0.163/hr (was $0.150)", self.events())
        self.x.classes()                              # within the hour: no read, no second event
        self.assertEqual(self.events().count("PRICE"), 1)


class TestSell(Base):
    """The PRL autoseller, moved in from the Railway trader service (removed); the book and numbers are its tests'."""
    BOOK = {"bids": [{"price": "1.40", "remaining_volume": "3"}, {"price": "1.38", "remaining_volume": "2"},
                     {"price": "1.30", "remaining_volume": "50"}], "asks": []}
    MKT = {"id": "pearlusdt", "base_unit": "pearl", "state": "enabled", "amount_precision": 2, "price_precision": 4,
           "min_amount": "0.1"}

    def setUp(self):
        super().setUp()
        os.environ["SAFETRADE_API_KEY"], os.environ["SAFETRADE_API_SECRET"] = "k" * 16, "s" * 32
        self.addCleanup(os.environ.pop, "SAFETRADE_API_KEY", None)
        self.addCleanup(os.environ.pop, "SAFETRADE_API_SECRET", None)
        w.time.sleep, real_sleep = (lambda s: None), w.time.sleep
        self.addCleanup(setattr, w.time, "sleep", real_sleep)
        self.x.cfg["sell"] = {"live": True}
        self.book(self.BOOK)
        self.http.on("GET", r"/public/markets/pearlusdt$", (200, self.MKT))
        self.http.on("GET", r"/market/orders\?market=pearlusdt&state=wait&side=sell$", (200, []))
        self.http.on("GET", r"/account/balances/spot$", (200, [{"currency": "usdt", "balance": "9"},
                                                               {"currency": "pearl", "balance": "4.123"}]))
        self.http.on("POST", r"/market/orders$", (201, {"id": 77, "state": "wait"}))
        self.http.on("POST", r"/cancel$", (200, {}))
        self.clock[0] = T0 - T0 % 3600 + 5 * 60          # :05 past the hour

    def book(self, b):
        self.http.on("GET", r"/public/markets/pearlusdt/depth\?limit=50$", (200, b))

    def orders(self):
        return [c[2] for c in self.http.made("POST", r"/market/orders$")]

    def test_sells_what_the_book_takes_within_slippage(self):
        self.x.sell(self.clock[0])
        # 3% under the best bid of 1.40 is 1.358: the bids at 1.40 and 1.38 (5 PRL) qualify; we have 4.123
        self.assertEqual(self.orders(), [{"market": "pearlusdt", "side": "sell", "amount": 4.12, "price": 1.358}])
        self.assertIn("SELL: order 77 for 4.12 PRL with a limit at 1.358 (best bid 1.4, balance 4.123)", self.events())
        self.assertTrue(self.http.headers["X-Auth-Apikey"])

    def test_sells_only_what_the_bids_above_the_floor_take(self):
        self.http.on("GET", r"/account/balances/spot$", (200, [{"currency": "pearl", "balance": "20"}]))
        self.x.sell(self.clock[0])
        self.assertEqual(self.orders()[0]["amount"], 5.0)

    def test_never_under_min_price(self):
        self.x.cfg["sell"]["min_price"] = 1.45
        self.x.sell(self.clock[0])
        self.assertEqual(self.orders(), [])
        self.assertIn("nothing to sell (best bid 1.4 is under the floor 1.45)", self.events())

    def test_dust_and_the_markets_minimum_are_left(self):
        self.http.on("GET", r"/account/balances/spot$", (200, [{"currency": "pearl", "balance": "0.3"}]))
        self.x.sell(self.clock[0])
        self.assertEqual(self.orders(), [])
        self.assertIn("nothing to sell (only 0.3 PRL", self.events())
        self.assertEqual(w.sell_plan(1.5, [(1.4, 10)], dict(self.MKT, min_amount="2"), {}),
                         (None, "only 1.5 PRL to sell (balance 1.5, bids down to 1.358 take 10.0000)"))

    def test_last_runs_open_sell_is_cancelled_first(self):
        self.http.on("GET", r"/market/orders\?market=pearlusdt&state=wait&side=sell$",
                     (200, [{"id": 5, "side": "sell", "state": "wait", "origin_amount": "2", "filled_amount": "1", "price": "1.5"},
                            {"id": 6, "side": "sell", "state": "done"}]))
        self.x.sell(self.clock[0])
        posts = [c[1].split("/api/v2/trade")[1] for c in self.http.calls if c[0] == "POST"]
        self.assertEqual(posts, ["/market/orders/5/cancel", "/market/orders"])   # only what's open, then the sale
        self.assertIn("SELL: cancelled open sell 5, 1 PRL at 1.5", self.events())

    def test_book_as_price_volume_pairs(self):
        self.book({"bids": [["1.40", "10"]], "asks": []})
        self.x.sell(self.clock[0])
        self.assertEqual(self.orders()[0]["amount"], 4.12)

    def test_amounts_round_down_never_up(self):
        self.assertEqual(w.floor_to(4.12999999999995, 4), 4.1299)
        self.assertEqual(w.floor_to(4.12, 2), 4.12)
        self.assertEqual(w.floor_to(0.30000000000000004, 1), 0.3)

    def test_a_dry_run_places_and_cancels_nothing(self):
        self.x.cfg["sell"] = {}                              # live isn't set
        self.http.on("GET", r"/market/orders\?market=pearlusdt&state=wait&side=sell$",
                     (200, [{"id": 5, "side": "sell", "state": "wait", "origin_amount": "1", "price": "1.5"}]))
        self.x.sell(self.clock[0])
        self.assertFalse([c for c in self.http.calls if c[0] == "POST"])
        self.assertIn("SELL DRY RUN: would cancel open sell 5, 1 PRL at 1.5", self.events())
        self.assertIn("SELL DRY RUN: would sell 4.12 PRL with a limit at 1.358 (best bid 1.4, balance 4.123)", self.events())

    def test_once_an_hour_from_its_minute(self):
        self.x.cfg["sell"]["minute"] = 10
        self.x.sell(self.clock[0])                           # :05, before :10
        self.assertEqual(self.orders(), [])
        self.clock[0] += 5 * 60
        self.x.sell(self.clock[0])
        self.x.sell(self.clock[0] + 600)                     # same hour: no second run
        self.assertEqual(len(self.orders()), 1)
        self.x.sell(self.clock[0] + 3600)
        self.assertEqual(len(self.orders()), 2)

    def test_off_without_its_config_or_the_keys(self):
        del self.x.cfg["sell"]
        self.x.sell(self.clock[0])
        self.x.cfg["sell"] = {"live": True}
        del os.environ["SAFETRADE_API_SECRET"]
        self.x.sell(self.clock[0])
        self.assertFalse(self.http.calls)

    def test_the_retired_prl_market_is_passed_over_and_errors_are_one_warning(self):
        self.http.on("GET", r"/public/markets/pearlusdt$", (200, dict(self.MKT, state="disabled")))
        self.http.on("GET", r"/public/markets/prlusdt$", (404, {}))
        self.x.sell(self.clock[0])
        self.assertEqual(self.orders(), [])
        self.assertIn("WARN SELL failed: no enabled PRL/USDT market", self.events())
        self.http.on("GET", r"/public/markets/pearlusdt$", (200, self.MKT))
        self.http.on("POST", r"/market/orders$", (422, {"errors": ["market.order.insufficient_funds"]}))
        self.x.sell(self.clock[0] + 3600)
        self.assertIn("WARN SELL failed: sell order: HTTP 422", self.events())


class TestSaladBalance(Base):
    def setUp(self):
        super().setUp()
        os.environ["SALAD_USER"], os.environ["SALAD_PASS"] = "u@x", "pw"
        self.addCleanup(os.environ.pop, "SALAD_USER", None)
        self.addCleanup(os.environ.pop, "SALAD_PASS", None)
        self.reads, self.answer = [], (200, 22865, None)
        self.real_balance = real = w.portal_balance
        w.portal_balance = lambda u, p, orgs=None: self.reads.append((u, p)) or self.orgs.append(orgs) or self.answer
        self.orgs = []
        self.addCleanup(setattr, w, "portal_balance", real)
        self.x.cfg.update(credit_start=100.0, credit_offset=401.01)

    def head(self):
        self.x.write_report()
        with open(os.path.join(TMP, "report.md"), encoding="utf-8") as f:
            return f.readline()

    def report(self):
        self.x.write_report()
        with open(os.path.join(TMP, "report.md"), encoding="utf-8") as f:
            return f.read()

    def test_clore_joins_the_credit_table(self):
        # 9 November: $50 sent to the Clore business account. One Salad org: its credit moves into the table too.
        real, asked = w.http, []
        w.http = lambda m, u, body=None, headers=None, timeout=60, **k: asked.append((u, headers)) or (200, {"code": 0, "wallets": [
            {"name": "bitcoin", "balance": 0}, {"name": "USD-Blockchain", "balance": 50}]})
        self.addCleanup(setattr, w, "http", real)
        real_env = w.user_env
        w.user_env = lambda n: "ck" if n == "CLORE_API_KEY" else real_env(n)
        self.addCleanup(setattr, w, "user_env", real_env)
        self.x.salad_balance()
        self.x.clore_balance()
        self.assertEqual(asked, [("https://api.clore.ai/v1/wallets", {"auth": "ck"})])
        self.assertNotIn("Salad $", self.head())
        rep = self.report()
        self.assertIn("| [Salad](https://portal.salad.com) | $228.65 | ", rep)
        # How long it lasts (10 November): none running, so just idle.
        self.assertIn("| [Clore](https://clore.ai) | $50.00 | idle |\n| **All** | **$278.65** | |\n", rep)
        # A box running at $0.25/hr: 200 h, 8 days; once it ends, idle again.
        self.x.st.setdefault("clore", {})["orders"] = {"7": {
            "id": "7", "name": "clore-7", "server": 5, "kind": "on-demand", "price_day": 6.0, "price_hr": 0.25,
            "label": "4080", "threads": 32, "desc": "4080, US, server 5", "created": self.clock[0], "readings": [],
            "prl": 0.0, "prl_kx": 0.0, "xmr_coins": 0.0, "spend": 0.0, "setup_tries": 0}}
        self.assertIn("| [Clore](https://clore.ai) | $50.00 | 8d |", self.report())
        self.x.st["clore"]["orders"]["7"]["paused_since"] = self.clock[0]   # outbid on spot: nothing billed
        self.assertIn("| [Clore](https://clore.ai) | $50.00 | idle |", self.report())
        self.x.st["clore"]["orders"]["7"]["paused_since"] = None
        self.x.st["clore"]["orders"]["7"]["ended"] = self.clock[0]
        self.assertIn("| [Clore](https://clore.ai) | $50.00 | idle |", self.report())
        # Once a report: a second read in the same quarter hour asks nothing.
        self.x.clore_balance()
        self.assertEqual(len(asked), 1)
        # A failed read warns once and keeps the last balance.
        w.http = lambda *a, **k: (401, {"code": 3})
        for _ in range(2):
            self.clock[0] += 900
            self.x.clore_balance()
        self.assertEqual(self.events().count("WARN can't read Clore's balance"), 1)
        self.assertIn("| [Clore](https://clore.ai) | $50.00 |", self.report())

    def test_vast_joins_the_credit_table(self):
        # 10 November: the founder asked for Vast in the credit table too. Nothing rents there, so it's idle.
        real, asked = w.http, []
        w.http = lambda m, u, body=None, headers=None, timeout=60, **k: asked.append((u, headers)) or (
            200, {"id": 1, "email": "x@y", "credit": 12.5})
        self.addCleanup(setattr, w, "http", real)
        real_env = w.user_env
        w.user_env = lambda n: "vk" if n == "VAST_API_KEY" else None if n == "CLORE_API_KEY" else real_env(n)
        self.addCleanup(setattr, w, "user_env", real_env)
        self.x.salad_balance()
        self.x.vast_balance()
        self.assertEqual(asked, [("https://console.vast.ai/api/v0/users/current/", {"Authorization": "Bearer vk"})])
        rep = self.report()
        self.assertIn("| [Vast](https://vast.ai) | $12.50 | idle |\n| **All** | **$241.15** | |\n", rep)
        w.http = lambda *a, **k: (401, {"error": "bad key"})
        for _ in range(2):
            self.clock[0] += 900
            self.x.vast_balance()
        self.assertEqual(self.events().count("WARN can't read Vast's balance"), 1)
        self.assertIn("| [Vast](https://vast.ai) | $12.50 |", self.report())   # keeps the last

    def test_salads_own_balance_shows_without_a_star(self):
        self.x.salad_balance()
        self.assertEqual(self.reads, [("u@x", "pw")])
        self.assertIn("Salad $228.65 left", self.head())

    def test_shows_it_out_of_all_the_credit_bought(self):
        self.answer = (200, 20237, 500.0)
        self.x.salad_balance()
        self.assertIn("Salad $202.37 left", self.head())
        self.assertEqual(self.x.st["salad_bought"], 500.0)
        self.answer = (200, 20137, None)   # the invoices didn't read: keep the last total
        self.clock[0] += 900
        self.x.salad_balance()
        self.assertIn("Salad $201.37 left", self.head())
        self.assertEqual(self.x.st["salad_bought"], 500.0)

    def test_credit_bought_is_every_grant_not_voided(self):
        # A crypto top-up makes a Metronome credit grant and no purchase invoice (28 October: $5 in USDT).
        grants = [{"amount_granted": "40000", "voided_at": None}, {"amount_granted": "40000", "voided_at": "2026-10-14"},
                  {"amount_granted": "10000", "voided_at": None}, {"amount_granted": "500", "voided_at": None}]
        asked = []

        class R(io.BytesIO):
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def opener(down=False):
            # salad_ledger's client with its HTTP opener answered here: the dashboard session, then Metronome.
            class Op:
                def open(self, req, timeout=None):
                    asked.append((req.full_url, req.headers.get("Authorization")))
                    if down:
                        raise w.urllib.error.HTTPError(req.full_url, 500, "down", {}, io.BytesIO(b"down"))
                    if req.full_url.endswith("/dashboard-sessions/credits"):
                        return R(json.dumps({"embed_url": "https://x/embed?token=t1"}).encode())
                    return R(json.dumps({"data": {"Customer": [{"CreditGrants": grants}]}}).encode())
            sal = w.ledger.Salad.__new__(w.ledger.Salad)
            sal.agent, sal.timeout, sal.op = "test", 30, Op()
            return sal

        self.assertEqual(w.bought(opener()), 505.0)
        self.assertEqual(asked[-1], (w.ledger.GQL, "Bearer t1"))   # Metronome, with the dashboard session's token
        self.assertIsNone(w.bought(opener(down=True)))

    def test_every_org_in_salad_orgs_adds_up(self):
        # 28 October: llmjob mines, llmjob2 got $10 of its own; the heading is both.
        self.x.salad_balance()
        self.assertEqual(self.orgs, [[w.ORG]])                 # none set: just the org the boxes run in
        self.x.cfg["salad_orgs"] = ["llmjob", "llmjob2"]
        self.clock[0] += 900
        self.x.salad_balance()
        self.assertEqual(self.orgs[-1], ["llmjob", "llmjob2"])
        bal = {"llmjob": 17533, "llmjob2": 1000}
        grants = {"llmjob": 505.0, "llmjob2": 10.0}

        def call(method, path, body=None):
            if path == "/users/login":
                return 204, None
            org = path.split("/")[2]
            if path.endswith("/credits-balance"):
                return 200, {"amount": bal[org]}
            return 404, None
        class Sal:   # salad_ledger's client, logged in: each call answered by `ask` on the portal path
            def __init__(self, ask):
                self.ask = ask

            def call(self, url, method="GET", body=None, headers=None):
                return self.ask(method, url[len(w.ledger.PORTAL):], body)
        real = w.bought
        w.bought = lambda c, org=None: grants[org]
        self.addCleanup(setattr, w, "bought", real)
        self.assertEqual(self.real_balance("u", "p", ["llmjob", "llmjob2"], Sal(call)),
                         (200, 18533, 515.0, {"llmjob": (17533, 505.0), "llmjob2": (1000, 10.0)}))
        grants["llmjob2"] = None                               # one org's grants didn't read: no total
        self.assertEqual(self.real_balance("u", "p", ["llmjob", "llmjob2"], Sal(call))[:3], (200, 18533, None))
        bal.pop("llmjob2")                                     # one org's balance didn't read: no balance at all
        self.assertEqual(self.real_balance("u", "p", ["llmjob", "llmjob2"], Sal(lambda m, p, b=None:
                                           (204, None) if p == "/users/login" else
                                           (200, {"amount": 1}) if "/llmjob/" in p else (500, "down")))[:2], (500, "down"))

    def two_orgs(self, steps):
        """Reads of llmjob and llmjob2, a quarter-hour apart: steps is [(llmjob $, llmjob2 $, llmjob2 bought $)]."""
        self.x.cfg["salad_orgs"] = ["llmjob", "llmjob2"]
        for i, (a, b, paid2) in enumerate(steps):
            if i:
                self.clock[0] += 900
            self.answer = (200, round((a + b) * 100), 505.0 + paid2,
                           {"llmjob": (round(a * 100), 505.0), "llmjob2": (round(b * 100), paid2)})
            self.x.salad_balance()

    def test_each_org_lasts_on_its_own_and_one_not_spending_is_shown_idle(self):
        # The fleet (all in llmjob) is one 4080 on a PC; llmjob2 spends nothing yet. It's still shown (1 November), as
        # "idle" alone, no time (11 November: "How can it be both 5d and idle").
        g = self.group()
        self.step(g, 1, "m1")
        self.two_orgs([(175.0, 10.0, 10.0)] * 9)
        self.assertTrue(self.head().endswith(" mining\n"))      # the credit is its own table now (9 November)
        rep = self.report()
        self.assertIn("| 💳 Credit | Left | Lasts |\n|---|---|---|\n| [Salad](https://portal.salad.com) llmjob | $175.00 | ", rep)
        self.assertIn("| [Salad](https://portal.salad.com) llmjob2 | $10.00 | idle |\n| **All** | **$185.00** | |\n", rep)
        self.assertNotIn("ALERT llmjob2", self.events())
        # Once it has spent, an idle spell is timed at the last $/hr it spent.
        self.x.st["org_rate"]["llmjob2"] = 0.5
        self.assertIn("| [Salad](https://portal.salad.com) llmjob2 | $10.00 | idle |", self.report())
        # A box of its own waiting for a PC spends nothing: still idle, not timed at a measured trickle (3 November:
        # "597d" with a 2070 waiting in llmjob2).
        self.group(cls="RTX 2060 (6 GB)")["org"] = "llmjob2"
        self.x.org_burn = lambda o, t: 0.001
        self.assertIn("| [Salad](https://portal.salad.com) llmjob2 | $10.00 | idle |", self.report())
        # A trickle measured as it wound down doesn't stretch it past the fleet's $/hr (3 November: "595d idle").
        self.x.st["org_rate"]["llmjob2"] = 0.003
        self.assertIn("| [Salad](https://portal.salad.com) llmjob2 | $10.00 | idle |", self.report())

    def test_an_org_the_watcher_doesnt_run_is_timed_by_its_measured_spend(self):
        # llmjob2 falls $1 an hour (0.25 a quarter), with a $10 top-up two hours in that isn't spend.
        steps = [(175.0, 10.0 - 0.25 * i + (10.0 if i >= 8 else 0.0), 10.0 + (10.0 if i >= 8 else 0.0)) for i in range(12)]
        self.two_orgs(steps)
        self.assertAlmostEqual(self.x.org_burn("llmjob2", self.clock[0]), 1.0)
        self.assertIn("| [Salad](https://portal.salad.com) llmjob2 | $17.25 | 17h |", self.report())          # $17.25 at $1/hr; the fleet here has no box, so no llmjob
        # And it warns once it's under 12 h, for that org.
        self.x.st["org_bal"] = {}
        self.two_orgs([(175.0, 9.0 - 0.25 * i, 20.0) for i in range(12)])
        self.head()
        self.assertIn("ALERT llmjob2's credit $6.25 lasts about 6.2 h", self.events())

    def test_an_org_spending_a_trickle_reads_idle(self):
        # 13 November: one cent out of llmjob2 in two hours, and it read "596d" with $51.99 left.
        self.x.st['org_rate'] = {'llmjob2': 0.5}            # it spent before, as llmjob2 had
        self.two_orgs([(175.0, 52.0 - (0.01 if i >= 10 else 0.0), 10.0) for i in range(12)])
        self.assertIn("| [Salad](https://portal.salad.com) llmjob2 | $51.99 | idle |", self.report())

    def test_an_org_at_no_credit_gets_no_runway_alert(self):
        # 30 October: llmjob2 spent down to $0.00 and the alert's $/hr (balance / hours) divided by zero.
        self.two_orgs([(175.0, 0.25 * (11 - i), 20.0) for i in range(12)])
        self.assertIn("| [Salad](https://portal.salad.com) llmjob2 | $0.00 | 0h |", self.report())
        self.assertNotIn("ALERT llmjob2", self.events())

    def test_an_org_with_boxes_of_ours_lasts_at_their_cost(self):
        # 28 October: llmjob2 got 2 of the slots (config org_slots); each org lasts at its own boxes' $/hr.
        self.x.cfg["org_slots"] = {"llmjob": 8, "llmjob2": 2}
        g = self.group()                                    # a 4080 at $0.11/hr in llmjob
        self.step(g, 1, "m1")
        self.assertTrue(self.x.create("RTX 2060 (6 GB)", "batch", org="llmjob2"))   # $0.02/hr in llmjob2
        g2 = list(self.x.st["groups"].values())[-1]
        g2["status"] = "running"
        self.step(g2, 1, "m2")
        self.two_orgs([(11.0, 1.0, 10.0)] * 9)
        # $11 at $0.11/hr, $1 at $0.02/hr; $12 in all.
        self.assertIn("| [Salad](https://portal.salad.com) llmjob | $11.00 | 4d |\n| [Salad](https://portal.salad.com) llmjob2 | $1.00 | 2d |\n| **All** | **$12.00** | |\n", self.report())
        with open(os.path.join(TMP, "report.md"), encoding="utf-8") as f:
            self.assertIn(f"2060{w.NB}bat.² |", f.read())       # the box says which org it's in, short

    def test_off_without_the_login(self):
        del os.environ["SALAD_PASS"]
        self.x.salad_balance()
        self.assertEqual(self.reads, [])
        self.assertIn("Salad $501.01* left", self.head())

    def test_read_once_a_report_in_its_first_round(self):
        self.x.cfg["report_min"] = 15
        for _ in range(16):   # T0 to T0 + 15 min, a round a minute
            self.x.salad_balance()
            self.clock[0] += 60
        self.assertEqual(len(self.reads), 2)   # at T0 and at T0 + 15 min

    def test_a_read_sets_our_count_so_a_stale_read_falls_back_close_to_it(self):
        self.x.salad_balance()
        g = self.group()
        g["spend"] = 0.5
        self.clock[0] += 3601
        # No read for over an hour: our count, starred, from Salad's last figure less what was spent since.
        self.assertIn("Salad $228.15* left", self.head())

    def test_a_failed_read_warns_once_and_keeps_the_last(self):
        self.x.salad_balance()
        self.answer = (401, "Unauthorized", None)
        for _ in range(3):
            self.clock[0] += 600
            self.x.salad_balance()
        self.assertEqual(self.events().count("WARN can't read Salad's balance from the portal: HTTP 401"), 1)
        self.assertIn("Salad $228.65 left", self.head())


class TestRound(Base):
    def test_logs_and_pool_feed_the_ledger(self):
        self.x.cfg["search"] = False
        self.x.cfg["wallet"] = os.environ["PRL_WALLET"]
        g = self.group()
        self.http.on("GET", "/containers/biz-rtx4080", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": "m1", "state": "running"}]}))
        logs = [("2027-01-15T08:05:00.1234Z", "[card] 0, NVIDIA GeForce RTX 4080, 570.1, 320.00 W, 3105 MHz, 8.9"),
                ("2027-01-15T08:06:00Z", "[mining g0] 08:06:00 198.0 TH/s · 0 accepted · 0 rejected · up 0h 1m"),
                ("2027-01-15T08:07:00Z", "[mining g0] 08:07:00 200.0 TH/s · 2 accepted · 0 rejected · up 0h 2m")]
        items = [{"text_log": txt, "time": tm, "resource": {"labels": {"container_group_name": "biz-rtx4080", "machine_id": "m1"}}}
                 for tm, txt in logs]
        self.http.on("POST", "/log-entries", (200, {"items": items}))
        self.http.on("POST", "/log-entries", lambda b: (200, {"items": items}) if b["page_size"] <= 100 else (400, {}))
        self.http.on("GET", "herominers", (200, {"workers": [{"name": "biz-rtx4080-g0", "hashrate": 44500,
                                                               "lastShare": int(T0) + 400, "hashes": str(2 ** 22)}]}))
        g["created"] = T0 - 3600
        self.clock[0] = T0 + 500
        w.save(w.CFG, dict(w.load(w.CFG, {}), log_every_s=0))   # read every round, so the second reads the same lines
        self.x.round()
        self.x.round()  # the same log lines again are not counted twice
        self.assertAlmostEqual(g["prl"], 398 / 60 * USD_TH_HR / PRICE)
        self.assertAlmostEqual(g["hm_gross"], 2 ** 22 * USD_TH_HR / PRICE * 2 ** 32 / 3.6e15)   # its 2 shares, once
        self.assertEqual(g["mined_min"], 2)
        self.assertEqual(g["last_share"], T0 + 420)  # the log's share at 08:07 is later than the pool's
        self.assertEqual(g["machine"], "m1")
        self.assertAlmostEqual(g["pool_ths"], 44500 * 419 / 93644)
        self.assertEqual(len(self.http.made("POST", "/log-entries")), 2)
        ev = self.events()
        self.assertIn("CARD biz-rtx4080", ev)
        self.assertIn("FIRST SHARE biz-rtx4080", ev)
        with open(os.path.join(TMP, "report.md"), encoding="utf-8") as f:
            report = f.read()
        self.assertIn(f"| 4080{w.NB}bat. | 199 |", report)
        self.assertIn(" · 1/1 mining · Salad $", report)
        self.assertTrue(all(l.count("|") == 6 for l in report.splitlines() if l.startswith("|")))

    def test_boxes_are_sorted_by_profit_an_hour(self):
        slow = self.group(cls="RTX 2060 (6 GB)", pri="low")
        fast = self.group(cls="RTX 4080 (16 GB)", pri="low")
        self.group(cls="RTX 4070 (12 GB)", pri="low")  # waiting: no PC
        for g, m, ths in ((slow, "m1", 40), (fast, "m2", 199)):
            g["has_pc"], g["machine"] = True, m
            g["readings"] = [[self.clock[0] - 60, m, float(ths), 0]]
        self.x.write_report()
        with open(os.path.join(TMP, "report.md"), encoding="utf-8") as f:
            boxes = [l.split(" | ")[0] for l in f.read().splitlines() if re.match(r"\| \d{4}", l)]
        self.assertEqual([b[2:].split("\u00a0")[0] for b in boxes], ["4080", "2060", "4070"])

    def test_medium_is_shortened_in_the_table(self):
        g = self.group(pri="medium")
        g["has_pc"], g["machine"] = True, "abcdef1234"
        self.x.write_report()
        with open(os.path.join(TMP, "report.md"), encoding="utf-8") as f:
            self.assertIn(f"| 4080{w.NB}med |", f.read())

    def test_a_busy_round_reads_more_pages(self):
        g = self.group()
        g["created"] = T0 - 3600
        lines = [{"text_log": f"[mining g0] 07:{i // 60:02d}:{i % 60:02d} 199.0 TH/s · {i} accepted · 0 rejected · up 1h",
                  "time": w.iso(T0 - 600 + 4 * i), "resource": {"labels": {"container_group_name": "biz-rtx4080", "machine_id": "m1"}}}
                 for i in range(150)]  # a line every 4 s: busier than 10 boxes starting at once
        def page(b):  # like Salad: at most page_size lines from the window, and not the oldest ones
            start, end = w.parse_iso(b["start_time"]), w.parse_iso(b["end_time"])
            return 200, {"items": [x for x in lines if start <= w.parse_iso(x["time"]) <= end][-b["page_size"]:]}
        self.http.on("POST", "/log-entries", page)
        got = self.x.logs([g])
        self.assertEqual(len(got), 150)  # every line, and the one on the split counted once
        self.assertLess(len(self.http.made("POST", "/log-entries")), 10)
        self.assertEqual(self.x.st["last_log_end"], self.clock[0])

    def test_a_line_that_reaches_salad_late_is_still_read(self):
        # 28 October: 5070-97's lines reached Salad 2.5-4 min late, behind a 2 min overlap, and were never read.
        g = self.group()
        g["created"] = T0 - 3600
        line = lambda tm, n: {"text_log": f"[mining g0] 08:00:00 132.0 TH/s · {n} accepted · 0 rejected · up 1h {n}m",
                              "time": w.iso(tm), "resource": {"labels": {"container_group_name": "biz-rtx4080",
                                                                         "machine_id": "m1"}}}
        lines = [line(T0 - 30, 1)]
        self.x.cfg["log_every_s"] = 0
        self.http.on("POST", "/log-entries", lambda b: (200, {"items": [
            x for x in lines if w.parse_iso(b["start_time"]) <= w.parse_iso(x["time"]) <= w.parse_iso(b["end_time"])]}))
        self.assertEqual(len(self.x.logs([g])), 1)
        self.clock[0] += 60
        lines.append(line(T0 - 240, 2))                    # stamped 4 min before the last read, arriving only now
        got = self.x.logs([g])
        self.assertEqual([x[0] for x in got], [T0 - 240])  # read now, and the line read before isn't counted again

    def test_logs_are_read_every_two_minutes_at_most(self):
        # Salad's daily log query limit (2 December): 3,000 an org. A read a minute with 20 boxes went past it.
        g = self.group()
        self.x.logs([g])
        n = len(self.http.made("POST", "/log-entries"))
        self.clock[0] += 60
        self.assertEqual(self.x.logs([g]), [])
        self.assertEqual(len(self.http.made("POST", "/log-entries")), n)   # too soon: no query
        self.clock[0] += 60
        self.x.logs([g])
        self.assertEqual(len(self.http.made("POST", "/log-entries")), 2 * n)

    def test_a_failed_read_waits_its_turn_too(self):
        g = self.group()
        self.http.on("POST", "/log-entries", (429, {}))
        self.x.logs([g])
        n = len(self.http.made("POST", "/log-entries"))
        self.clock[0] += 60
        self.x.logs([g])
        self.assertEqual(len(self.http.made("POST", "/log-entries")), n)   # no retry a minute later past the limit

    def test_a_busy_window_is_cut_up_front_so_no_full_answer_is_thrown_away(self):
        g = self.group()
        g["created"] = T0 - 3600
        lab = {"labels": {"container_group_name": "biz-rtx4080", "machine_id": "m1"}}
        lines = [{"text_log": f"[mining g0] {i} 199.0 TH/s · {i} accepted · 0 rejected · up 1h", "time": w.iso(T0 - 1800 + 3 * i),
                  "resource": lab} for i in range(1200)]   # 20 boxes' worth: a line every 3 s
        def page(b):
            start, end = w.parse_iso(b["start_time"]), w.parse_iso(b["end_time"])
            return 200, {"items": [x for x in lines if start <= w.parse_iso(x["time"]) <= end][-b["page_size"]:]}
        self.http.on("POST", "/log-entries", page)
        self.x.logs([g])                                     # the first read learns the rate
        self.clock[0] += 120
        lines += [dict(lines[-1], text_log=f"new {i}", time=w.iso(T0 + 3 * i)) for i in range(1, 41)]
        made = len(self.http.made("POST", "/log-entries"))
        got = self.x.logs([g])
        self.assertEqual(len([x for x in got if x[3].startswith("new")]), 40)
        calls = self.http.made("POST", "/log-entries")[made:]
        # 7 min at a line every 3 s is 140 lines in each org: 2 pieces under 100, read once each, in both orgs.
        self.assertLessEqual(len(calls), 4)

    def test_a_failed_read_is_tried_again_next_round(self):
        g = self.group()
        self.x.st["last_log_end"] = self.clock[0] - 120
        self.http.on("POST", "/log-entries", (408, {}))
        self.assertEqual(self.x.logs([g]), [])
        self.assertEqual(self.x.st["last_log_end"], self.clock[0] - 120)

    def test_billing_counts_only_minutes_on_a_pc(self):
        self.x.cfg["search"] = False
        g = self.group()
        self.http.on("GET", "/containers/biz-rtx4080", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "state": "allocating"}]}))
        self.x.round()
        self.clock[0] += 300
        self.x.round()
        self.assertEqual(g["spend"], 0)
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": "m1", "state": "running"}]}))
        self.clock[0] += 600
        self.x.round()
        self.assertAlmostEqual(g["spend"], 0.11 * 600 / 3600)


    def test_billing_skips_a_pc_still_downloading_but_the_rules_see_it(self):
        # Salad bills only a running instance; a downloading one has a PC for the rules (bad list, NEW PC) already.
        self.x.cfg["search"] = False
        g = self.group()
        self.http.on("GET", "/containers/biz-rtx4080", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": "m1", "state": "downloading"}]}))
        self.x.round()
        self.clock[0] += 120
        self.x.round()
        self.assertTrue(g["has_pc"])
        self.assertEqual(g["machine"], "m1")
        self.assertEqual(g["spend"], 0)
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": "m1", "state": "running"}]}))
        self.clock[0] += 60
        self.x.round()
        self.assertAlmostEqual(g["spend"], 0.11 * 60 / 3600)

XMR = "8" + "a" * 94


class TestMonero(Base):
    """Monero on the box's CPU: the groups config names get release v0.6.0, more vCPUs and the address."""
    def setUp(self):
        super().setUp()
        self.x.cfg.update(xmr_wallet=XMR, xmr_groups=["biz-rtx4080"])

    @needs_sh
    def test_the_command_adds_the_worker_and_the_address(self):
        cmd = w.cmd_for("biz-rtx4080", "prl1abc", "v0.6.0", XMR)
        sed = re.search(r"(sed .*?) > /root/box\.sh", cmd).group(1)
        # The three box.sh lines it changes, as they are at the pinned commit.
        box = ("  declare -A dl; for f in llmjob-earn-cli-linux pearl_core.node pearl_core_cu13.node; do   # all three at once\n"
               "BASE='{\"core\":\"release\",\"env\":{},\"flags\":\"\"}'\n"
               "  rm -rf $R && mkdir -p $R && cp $D/rel/cli $R/\n")
        import subprocess
        out = subprocess.run(["sh", "-c", sed], input=box, capture_output=True, encoding="utf-8").stdout
        self.assertIn("pearl_core_cu13.node llmjob-xmr-worker; do", out)
        self.assertIn(f"BASE='{{\"core\":\"release\",\"env\":{{}},\"flags\":\"--xmr-address {XMR}\"}}'", out)
        self.assertIn("cp $D/rel/cli $D/rel/llmjob-xmr-worker $R/ && chmod +x $R/llmjob-xmr-worker", out)
        self.assertIn("--cpu-threads 3", w.cmd_for("biz-rtx4080", "prl1abc", "v0.6.0", XMR, 3))
        self.assertNotIn("xmr", w.cmd_for("biz-rtx4080", "prl1abc", "v0.6.0"))

    @needs_sh
    def test_a_v070_box_fetches_the_rotation_folds_cubins_beside_the_core(self):
        # 13 November: v0.7.0 turned the rotation fold on, and the core loads its cubin from beside itself. box.sh's
        # pinned copy fetched none, so every Salad box on v0.7.0 mined on the release fold.
        cmd = w.cmd_for("biz-rtx4080", "prl1abc", "v0.7.0", XMR, 8, "prl-us.kryptex.network:7048")
        sed = re.search(r"(sed .*?) > /root/box\.sh", cmd).group(1)
        box = ("  declare -A dl; for f in llmjob-earn-cli-linux pearl_core.node pearl_core_cu13.node; do   # all three at once\n"
               "    release) cp $D/rel/pearl_core.node $D/rel/pearl_core_cu13.node $R/ ;;\n")
        import subprocess
        out = subprocess.run(["sh", "-c", sed], input=box, capture_output=True, encoding="utf-8").stdout
        self.assertIn("pearl_core_cu13.node llmjob-xmr-worker pearl_rot_sm86.cubin pearl_rot_sm89.cubin "
                      "pearl_rot_sm120.cubin; do   # all at once", out)
        self.assertIn("release) cp $D/rel/pearl_core.node $D/rel/pearl_core_cu13.node $D/rel/pearl_rot_sm*.cubin $R/ ;;", out)

    def test_only_a_release_with_the_cubins_asks_for_them(self):
        self.assertNotIn("pearl_rot", w.cmd_for("biz-rtx4080", "prl1abc", "v0.6.17", XMR, 8))   # none in v0.6.17
        self.assertNotIn("pearl_rot", w.cmd_for("biz-rx9070xt", "prl1abc", "v0.7.0", amd=True))  # NVIDIA only
        self.assertIn("pearl_rot_sm89.cubin", w.clore_start_script("v0.7.0", "true"))
        self.assertNotIn("pearl_rot", w.clore_start_script("v0.6.17", "true"))

    def test_a_named_group_is_created_with_monero(self):
        g = self.group()
        body = self.http.made("POST", "/containers$")[-1][2]
        res = body["container"]["resources"]
        self.assertEqual((res["cpu"], res["memory"], res["gpu_classes"]), (8, 8192, ["c4080"]))
        self.assertIn(f"--xmr-address {XMR}", body["container"]["command"][2])
        self.assertIn("VER=v0.6.0;", body["container"]["command"][2])
        self.assertTrue(g["xmr"])
        self.assertEqual(g["ver"], "v0.6.0")
        self.assertIn("Monero on 8 vCPUs", self.events())

    def test_other_groups_are_created_as_before(self):
        self.x.cfg["xmr_groups"] = []
        g = self.group()
        body = self.http.made("POST", "/containers$")[-1][2]
        self.assertEqual((body["container"]["resources"]["cpu"], body["container"]["resources"]["memory"]), (2, 4096))
        self.assertNotIn("xmr", body["container"]["command"][2])
        self.assertFalse(g["xmr"])

    def test_a_running_group_is_switched_on_and_off(self):
        self.x.cfg["xmr_groups"] = []
        g = self.group()
        self.x.cfg["xmr_groups"] = ["*"]
        g.update(has_pc=True, instance="i1")
        self.http.on("PATCH", "/containers/biz-rtx4080", (200, {}))
        self.http.on("POST", "/instances/i1/restart", (202, {}))
        self.x.xmr_sync([g], self.clock[0])
        patch = self.http.made("PATCH", "/containers/biz-rtx4080")[-1][2]["container"]
        self.assertEqual(patch["resources"], {"cpu": 8, "memory": 8192})
        self.assertIn(XMR, patch["command"][2])
        self.assertTrue(g["xmr"])
        # A running instance keeps its old command until it restarts, so the box is restarted.
        self.assertEqual(len(self.http.made("POST", "/containers/biz-rtx4080/instances/i1/restart")), 1)
        self.assertIn("MONERO ON biz-rtx4080: miner v0.6.0 on 8 vCPUs and 8 GB; box restarted",
                      self.events())
        g["has_pc"] = False  # no PC: nothing to restart
        self.x.xmr_sync([g], self.clock[0] + 700)  # already on: nothing sent
        self.assertEqual(len(self.http.made("PATCH", "/containers/biz-rtx4080")), 1)
        self.x.cfg["xmr_wallet"] = ""
        self.x.xmr_sync([g], self.clock[0] + 1400)
        patch = self.http.made("PATCH", "/containers/biz-rtx4080")[-1][2]["container"]
        self.assertEqual(patch["resources"], {"cpu": 2, "memory": 4096})
        self.assertNotIn("xmr", patch["command"][2])
        self.assertFalse(g["xmr"])
        self.assertIn("MONERO OFF biz-rtx4080: miner v0.5.13 on 2 vCPUs and 4 GB; it starts that way on its next PC",
                      self.events())
        self.assertEqual(len(self.http.made("POST", "/restart")), 1)

    def test_a_box_salad_dropped_on_the_switch_is_said_so(self):
        # A PC that can't give the new vCPUs loses the instance at the PATCH, so the restart finds none (404).
        self.x.cfg["xmr_groups"] = []
        g = self.group()
        self.x.cfg["xmr_groups"] = ["*"]
        g.update(has_pc=True, instance="i1", machine="m1")
        self.http.on("PATCH", "/containers/biz-rtx4080", (200, {}))
        self.http.on("POST", "/instances/i1/restart", (404, {}))
        self.x.xmr_sync([g], self.clock[0])
        self.assertTrue(g["xmr"])
        self.assertIn("Salad dropped its instance (the PC can't take the new size); it starts that way on its next PC",
                      self.events())

    def test_a_refused_switch_is_tried_again_after_10_minutes(self):
        self.x.cfg["xmr_groups"] = []
        g = self.group()
        self.x.cfg["xmr_groups"] = ["biz-rtx4080"]
        self.http.on("PATCH", "/containers/biz-rtx4080", (400, {"title": "nope"}))
        self.x.xmr_sync([g], self.clock[0])
        self.x.xmr_sync([g], self.clock[0] + 300)
        self.assertEqual(len(self.http.made("PATCH", "/containers/biz-rtx4080")), 1)
        self.assertIn("WARN Monero on for biz-rtx4080 refused: HTTP 400", self.events())
        self.http.on("PATCH", "/containers/biz-rtx4080", (200, {}))
        self.x.xmr_sync([g], self.clock[0] + 600)
        self.assertTrue(g["xmr"])

    def pool(self, hashes, hashrate=900, name="biz-rtx4080-g0"):
        return 200, {"stats": {"balance": "5000000000", "paid": "0", "hashrate_1h": 32078.2},
                     "unconfirmed": [{"reward": "1000000000"}],
                     "workers": [{"name": name, "hashes": str(hashes), "hashrate": hashrate},
                                 {"name": "rig01", "hashes": "999999999", "hashrate": 700}]}

    def test_the_pool_counts_each_box_s_new_hashes(self):
        g = self.group()
        self.x.st["xmr_mkt"] = {"t": self.clock[0], "price": 500.0, "per_hash": 1e-12, "usd_khs_hr": 1e-12 * 3.6e6 * 500}
        self.http.on("GET", "stats_address", self.pool(4_000_000))
        self.x.xmr_pool([g], self.clock[0])
        self.assertAlmostEqual(g["xmr_coins"], 4e-6)
        self.assertEqual(g["xmr_khs"], 0.9)
        self.http.on("GET", "stats_address", self.pool(5_000_000))
        self.x.xmr_pool([g], self.clock[0] + 60)
        self.assertAlmostEqual(g["xmr_coins"], 5e-6)  # only the million new hashes
        self.http.on("GET", "stats_address", self.pool(200_000))  # the pool restarted its count
        self.x.xmr_pool([g], self.clock[0] + 120)
        self.assertAlmostEqual(g["xmr_coins"], 5.2e-6)
        self.assertAlmostEqual(self.x.st["xmr_tot"]["balance"], 0.005)
        self.assertAlmostEqual(self.x.st["xmr_tot"]["pending"], 0.001)   # the unconfirmed rewards
        self.assertAlmostEqual(self.x.st["xmr_tot"]["khs_1h"], 32.0782)  # the pool's own 1-hour hashrate

    def prl_market(self, difficulty="68000000.5", reward="207758316437", price="1.42", status=200):
        self.http.on("GET", "pearl.herominers.com/api/stats$",
                     (status, {"lastblock": {"difficulty": difficulty, "reward": reward}, "pool": {"price": {"usd": price}}}))
        self.x.st["mkt_t"] = 0
        self.x.market()

    def test_the_pearl_market_comes_from_herominers(self):
        # prlscan's free API was shut off on 14 December (#340).
        self.x.st["mkt"] = None
        self.prl_market()
        mk = self.x.st["mkt"]
        th_hr = 1e12 * 3600 / (68000000.5 * 2 ** 48) * 2077.58316437
        self.assertAlmostEqual(mk["prl_th_hr"] / th_hr, 1)
        self.assertAlmostEqual(mk["usd_th_hr"] / (th_hr * 1.42), 1)
        self.assertEqual(self.x.st["mkt_t"], self.clock[0])

    def test_a_failed_pearl_market_read_keeps_the_last_one(self):
        self.x.st["mkt"] = None
        self.prl_market()
        good = dict(self.x.st["mkt"])
        self.prl_market(status=500)
        self.prl_market(difficulty="0")
        self.prl_market(price=None)
        self.assertEqual(self.x.st["mkt"], good)
        self.assertEqual(self.x.st["mkt_t"], 0)

    def test_a_far_off_pearl_market_read_is_set_aside_until_it_repeats(self):
        self.x.st["mkt"] = None
        self.prl_market()
        good = dict(self.x.st["mkt"])
        self.prl_market(reward="2077583164")                 # a reward 100 times too small
        self.clock[0] += 19 * 60
        self.prl_market(reward="2077583164")
        self.assertEqual(self.x.st["mkt"], good)
        self.clock[0] += 61                                  # held 20 minutes, so it is real
        self.prl_market(reward="2077583164")
        self.assertAlmostEqual(self.x.st["mkt"]["prl_th_hr"] / (good["prl_th_hr"] / 100), 1, places=6)
        self.assertNotIn("mkt_odd", self.x.st)

    def test_the_market_gives_what_a_hash_earns(self):
        self.http.on("GET", "monero.herominers.com/api/stats$",
                     (200, {"network": {"difficulty": 600_000_000_000}, "lastblock": {"reward": 600_000_000_000}}))
        self.http.on("GET", "coingecko", (200, {"monero": {"usd": 500}}))
        self.x.xmr_market()
        mk = self.x.st["xmr_mkt"]
        self.assertAlmostEqual(mk["per_hash"] / (0.6 / 6e11 * 0.991), 1)
        self.assertAlmostEqual(mk["usd_khs_hr"] / (0.6 / 6e11 * 0.991 * 3.6e6 * 500), 1)

    def test_the_price_is_read_with_no_monero_box(self):
        # 13 November: with renting off, the SafeTrade table's XMR price and balance stayed put for 5 hours.
        w.save(w.CFG, dict(wallet=os.environ["PRL_WALLET"], search=False, xmr_wallet=XMR))
        self.http.on("GET", "monero.herominers.com/api/stats$",
                     (200, {"network": {"difficulty": 600_000_000_000}, "lastblock": {"reward": 600_000_000_000}}))
        self.http.on("GET", "coingecko", (200, {"monero": {"usd": 500}}))
        self.http.on("GET", r"xmr/api/v1/miner/balance/", (200, {"confirmed": 0.03, "unconfirmed": 0.006}))
        self.x.round()
        self.assertEqual(self.x.st["xmr_mkt"]["price"], 500)
        self.assertEqual(self.x.st["kxx_tot"]["confirmed"], 0.03)       # and Kryptex's Monero balance

    def test_a_failed_market_read_is_tried_again_5_minutes_later(self):
        self.http.on("GET", "monero.herominers.com/api/stats$",
                     (200, {"network": {"difficulty": 600_000_000_000}, "lastblock": {"reward": 600_000_000_000}}))
        self.http.on("GET", "coingecko", (429, {}))
        self.x.xmr_market()
        self.clock[0] += 240
        self.x.xmr_market()
        self.assertEqual(len(self.http.made("GET", "coingecko")), 1)
        self.clock[0] += 61
        self.x.xmr_market()
        self.assertEqual(len(self.http.made("GET", "coingecko")), 2)

    def market(self, reward, price=600):
        self.http.on("GET", "monero.herominers.com/api/stats$",
                     (200, {"network": {"difficulty": 800_000_000_000}, "lastblock": {"reward": reward}}))
        self.http.on("GET", "coingecko", (200, {"monero": {"usd": price}}))

    def test_a_far_off_market_read_is_set_aside_until_it_repeats(self):
        # 22 October: at least 15 reads of HeroMiners' stats gave a hash about 8 to 2,200 times too little.
        self.market(620_000_000_000)
        self.x.xmr_market()
        good = dict(self.x.st["xmr_mkt"])
        self.market(12_400_000_000)                  # a reward 50 times too small, read for 19 minutes
        self.clock[0] += 300
        for _ in range(20):
            self.x.xmr_market()
            self.assertEqual(self.x.st["xmr_mkt"], good)
            self.clock[0] += 60
        self.market(620_000_000_000, price=650)      # then a right read again
        self.x.xmr_market()
        self.assertAlmostEqual(self.x.st["xmr_mkt"]["price"], 650)
        self.assertNotIn("xmr_odd", self.x.st)
        self.clock[0] += 300
        self.market(62_000_000_000)                  # a real 10-fold fall is taken once it has held 20 minutes
        for _ in range(20):
            self.x.xmr_market()
            self.assertAlmostEqual(self.x.st["xmr_mkt"]["per_hash"] / (0.62 / 8e11 * 0.991), 1)
            self.clock[0] += 60
        self.x.xmr_market()
        self.assertAlmostEqual(self.x.st["xmr_mkt"]["per_hash"] / (0.062 / 8e11 * 0.991), 1)

    def test_a_box_paused_for_a_prompt_or_without_a_pearl_reading_has_no_margin(self):
        # 22 October: 3060-70, paused for Gemma's speed test 20 minutes into its PC, showed "-0.05* (-3180%*)"
        # from its Monero alone, and its bill turned the All row's margin negative.
        t = self.clock[0]
        self.x.st["xmr_mkt"] = {"t": t, "price": 500.0, "per_hash": 1e-12, "usd_khs_hr": 0.002}
        p, d, ok = self.group(), self.group(cls="RTX 2060 (6 GB)"), self.group(cls="RTX 4070 (12 GB)")
        for g in (p, d, ok):
            g.update(has_pc=True, machine="m1", pc_since=t - 1800, xmr=True, xmr_khs=1.0, xmr_seen=t)
        p.update(readings=[[t - 900, "m1", 200.0, 0]], pause_since=t - 600, paused_t=t - 60)
        d["readings"] = [[t - 900, "m1", 40.0, 0]]       # no reading for 15 minutes, not paused: a quiet miner
        ok["readings"] = [[t - 60, "m1", 200.0, 0]]
        self.x.write_report()
        with open(os.path.join(TMP, "report.md"), encoding="utf-8") as f:
            report = f.read()
        self.assertIn(f"| 🧠{w.NB}4080{w.NB}bat. | 0 | 1.0 | 0.11 | — |", report)   # like a box starting
        self.assertIn(f"| 2060{w.NB}bat. | 0 | 1.0 | {d['price']:.2f} | {0.002 - d['price']:+.2f}* |", report)  # no margin
        rows = [l for l in report.splitlines() if l.startswith("| ") and "%" in l.split("|")[5]]
        self.assertEqual(len(rows), 2)                     # the box with a reading, and the All row
        # The paused box's bill is left out of the total, as a starting box's is; the quiet one's counts.
        earn = 200 * self.x.st["mkt"]["usd_th_hr"] * self.x.credit_ratio() + 3 * 0.002
        hr = earn - ok["price"] - d["price"]
        self.assertIn(f"| **All** | **200** | **3.0** | **{p['price'] + d['price'] + ok['price']:.2f}** | "
                      f"**{hr:+.2f}\\*{w.NB}({hr / earn * 100:+.0f}%\\*)** |", report)

    def test_the_table_shows_monero(self):
        g = self.group()
        plain = self.group(cls="RTX 2060 (6 GB)")
        self.x.st["xmr_mkt"] = {"t": self.clock[0], "price": 500.0, "per_hash": 1e-12, "usd_khs_hr": 0.002}
        self.x.st["xmr_tot"] = {"balance": 0.005, "paid": 0.0, "pending": 0.0001, "khs_1h": 1.5}
        g.update(has_pc=True, machine="m1", readings=[[self.clock[0] - 60, "m1", 200.0, 0]],
                 xmr_khs=2.0, xmr_seen=self.clock[0], xmr_coins=0.0001)
        self.x.write_report()
        with open(os.path.join(TMP, "report.md"), encoding="utf-8") as f:
            report = f.read()
        self.assertIn("| Box | TH/s | kH/s | $/hr | Profit/hr (margin) | PRL | XMR |", report)
        # 200 TH/s × 0.00117 + 2 kH/s × 0.002 = 0.238 an hour, less 0.11 billed. No Pearl counted at a pool yet;
        # 0.0001 XMR from HeroMiners' count of its Monero work, starred.
        self.assertIn(f"| 4080{w.NB}bat. | 200 | 2.0 | 0.11 | +0.13*{w.NB}(+54%*) | 0.000 | 0.000100* |", report)
        self.assertIn(f"| 2060{w.NB}bat. | ⏳ | ⏳ | — | — | 0.000 | 0.000000 |", report)   # nothing to star
        self.assertIn("| **All** | **200** | **2.0** | **0.11** |", report)
        self.assertIn("| Pool | Hashrate (1h) | Confirmed | Pending | Paid |", report)
        self.assertIn("| 🪙 XMR HeroMiners | 1.5 kH/s | 0.005000 | 0.000100 | 0.000000 |", shown(report))  # straight from the pool: no stars
        rows =[l for l in report.split("| Pool |")[0].splitlines() if l.startswith("|")]
        self.assertTrue(all(l.count("|") == 8 for l in rows))  # one table, with kH/s and XMR columns
        # each row on one line in a chat window, as shown (bold marks and escapes aren't)
        self.assertTrue(all(len(shown(l)) <= 90 for l in rows), max(rows, key=len))

    def kx_api(self, balance=(200, {"confirmed": 2.061e-06, "unconfirmed": 5e-07, "threshold": 0.1})):
        self.x.cfg["xmr_wallet"] = "4xyz"
        self.http.on("GET", "kryptex.com/xmr/api/v1/miner/balance/4xyz$", balance)
        self.http.on("GET", "kryptex.com/xmr/api/v1/miner/payouts/4xyz$",
                     (200, {"count": 2, "results": [{"received": "0.1"}, {"received": "0.12"}]}))
        self.http.on("GET", "kryptex.com/xmr/api/v3/miner/workers/4xyz$",
                     (200, {"results": [{"worker": "a", "avg_hashrate_30m": "1500"}, {"worker": "b", "avg_hashrate_30m": "500"}]}))

    def test_box_rates_on_kryptex_are_read_even_when_the_balance_fails(self):
        self.kx_api(balance=(503, {}))
        self.http.on("GET", "kryptex.com/xmr/api/v3/miner/workers/4xyz$",
                     (200, {"results": [{"worker": "biz-rtx4080-g0", "avg_hashrate_30m": "1500"}]}))
        g = self.group()
        self.x.kx_xmr([g], self.clock[0])
        self.assertEqual((g["kxx_khs"], g["kxx_seen"]), (1.5, self.clock[0]))
        self.assertNotIn("kxx_tot", self.x.st)

    def test_kryptexs_monero_pool_is_read_at_most_every_5_minutes(self):
        self.kx_api()
        t = self.clock[0]
        self.x.kx_xmr([], t)
        kxx = self.x.st["kxx_tot"]
        self.assertAlmostEqual(kxx["confirmed"], 2.061e-06)
        self.assertAlmostEqual(kxx["unconfirmed"], 5e-07)
        self.assertAlmostEqual(kxx["paid"], 0.22)  # the sum of its payouts
        self.assertAlmostEqual(kxx["khs"], 2.0)    # the workers' 30-minute hashrates, in kH/s
        self.x.kx_xmr([], t + 240)
        self.assertEqual(len(self.http.made("GET", "xmr/api/v1/miner/balance")), 1)
        self.x.kx_xmr([], t + 300)
        self.assertEqual(len(self.http.made("GET", "xmr/api/v1/miner/balance")), 2)

    def test_every_page_of_kryptexs_monero_payouts_is_counted(self):
        self.kx_api()
        self.http.on("GET", "kryptex.com/xmr/api/v1/miner/payouts/4xyz$",
                     (200, {"count": 3, "next": "https://x/?page=2", "results": [{"received": "0.1"}, {"received": "0.12"}]}))
        self.http.on("GET", r"kryptex.com/xmr/api/v1/miner/payouts/4xyz\?page=2$", (200, {"results": [{"received": "0.05"}]}))
        self.x.kx_xmr([], self.clock[0])
        self.assertAlmostEqual(self.x.st["kxx_tot"]["paid"], 0.27)

    def test_a_failed_read_of_kryptexs_monero_pool_keeps_the_last_and_waits_5_minutes(self):
        self.kx_api()
        t = self.clock[0]
        self.x.kx_xmr([], t)
        self.kx_api(balance=(500, {}))
        self.x.kx_xmr([], t + 300)
        self.assertEqual(self.x.st["kxx_tot"]["t"], t)
        self.x.kx_xmr([], t + 540)  # 4 minutes after the failed try
        self.assertEqual(len(self.http.made("GET", "xmr/api/v1/miner/balance")), 2)

    def test_the_pool_table_shows_kryptexs_monero_pool(self):
        self.group()
        self.x.cfg["xmr_wallet"] = "4xyz"
        self.x.st["xmr_tot"] = {"balance": 0.005, "paid": 0.0, "pending": 0.0001, "khs_1h": 1.5}
        self.x.st["kxx_tot"] = {"t": self.clock[0], "confirmed": 2.061e-06, "unconfirmed": 0.0, "paid": 0.0, "khs": 0.0}
        self.x.write_report()
        with open(os.path.join(TMP, "report.md"), encoding="utf-8") as f:
            report = f.read()
        self.assertIn("| 🪙 [XMR Kryptex](https://pool.kryptex.com/xmr/miner/stats/4xyz) | 0.0 kH/s "
                      "| 0.000002 | 0.000000 | 0.000000 |", report)
        rows = report.split("| Pool |")[1].splitlines()
        self.assertTrue(rows.index(next(l for l in rows if "XMR Kryptex" in l))
                        > rows.index(next(l for l in rows if "XMR HeroMiners" in l)))  # under HeroMiners' row

    def test_with_xmr_kx_the_command_sends_monero_to_kryptex_on_v0_6_6(self):
        cmd = w.cmd_for("biz-rtx4080", "prl1abc", "v0.6.6", XMR, xmr_pool="xmr-us.kryptex.network:7029")
        self.assertIn(f"--xmr-address {XMR} --xmr-pool xmr-us.kryptex.network:7029", cmd)
        self.assertNotIn("--xmr-pool", w.cmd_for("biz-rtx4080", "prl1abc", "v0.6.6", XMR))
        self.x.cfg["xmr_kx"] = True
        for kx in (False, True):
            ver, c, res = self.x.box("biz-rtx4080", True, kx)
            self.assertEqual(ver, "v0.6.6")
            self.assertIn("VER=v0.6.6;", c[2])
            self.assertIn("--xmr-pool xmr-us.kryptex.network:7029", c[2])
            self.assertEqual(res, {"cpu": 8, "memory": 8192})
        self.assertNotIn("--xmr", self.x.box("biz-rtx4080", False)[1][2])   # no Monero, no Monero pool
        self.assertIn('grep -a "cpu: "', cmd)                            # the CLI's Monero lines, as [xmr gN]
        self.assertIn("[xmr g$g]", cmd)
        self.assertNotIn("[xmr g$g]", w.cmd_for("biz-rtx4080", "prl1abc", "v0.6.6"))
        self.x.cfg["ver_override"] = {"biz-rtx4080": "v0.7.0"}
        self.assertEqual(self.x.box("biz-rtx4080", True)[0], "v0.7.0")       # never lowered
        self.x.cfg.update(xmr_kx=False, ver_override={})
        self.assertNotIn("--xmr-pool", self.x.box("biz-rtx4080", True)[1][2])

    def test_the_ledgers_pearl_pool_isnt_fooled_by_the_monero_pool_flag(self):
        self.x.cfg["xmr_kx"] = True
        g = self.group()
        self.assertFalse(g["kx"])
        self.x.kx_follow(g, {"container": {"command": self.x.box(g["name"], True)[1]}}, self.clock[0] + 600)
        self.assertFalse(g["kx"])   # --xmr-pool isn't --pool: Pearl stays on HeroMiners

    def test_a_new_monero_group_sends_it_to_kryptex(self):
        self.x.cfg["xmr_kx"] = True
        g = self.group()
        self.assertTrue(g["xmr_kx"])
        self.assertIn("--xmr-pool xmr-us.kryptex.network:7029",
                      self.http.made("POST", "/containers$")[-1][2]["container"]["command"][2])
        self.assertIn(", Monero on 8 vCPUs to Kryptex", self.events())
        plain = self.group(cls="RTX 2060 (6 GB)")   # not in xmr_groups
        self.assertFalse(plain["xmr_kx"])

    def test_with_follow_latest_the_fleet_takes_the_newest_release_once_its_files_are_up(self):
        # Founder, 7 November: "Please always keep the fleet up to date with the latest version."
        t = self.clock[0]
        files = [{"name": n} for n in ("llmjob-earn-cli-linux", "pearl_core.node", "pearl_core_cu13.node",
                                       "llmjob-xmr-worker", "pearl_core_hip.node")]
        pub = lambda ago: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t - ago))
        self.x.cfg.update(box_ver="v0.6.13", follow_latest=True)
        self.http.on("GET", "releases/latest", (200, {"tag_name": "v0.6.14", "published_at": pub(600), "assets": files}))
        self.x.follow_latest(t)
        self.assertEqual(self.x.cfg["box_ver"], "v0.6.13")       # 10 minutes old: its files may still be uploading
        self.http.on("GET", "releases/latest", (200, {"tag_name": "v0.6.14", "published_at": pub(3600), "assets": files[:2]}))
        self.x.follow_latest(t + 3600)
        self.assertEqual(self.x.cfg["box_ver"], "v0.6.13")       # an hour old, but missing files a box downloads
        self.http.on("GET", "releases/latest", (200, {"tag_name": "v0.6.14", "published_at": pub(3600), "assets": files}))
        self.x.follow_latest(t + 3 * 3600)
        self.assertEqual(self.x.cfg["box_ver"], "v0.6.14")
        self.assertIn("RELEASE latest is v0.6.14: the fleet moves to it from v0.6.13", self.events())
        self.x.cfg["box_ver"] = "v0.6.13"                       # config read again next round: still moved up, said once
        self.x.follow_latest(t + 3 * 3600 + 60)
        self.assertEqual(self.x.cfg["box_ver"], "v0.6.14")
        self.assertEqual(self.events().count("RELEASE latest is v0.6.14"), 1)
        # The next release names the one the fleet was on, not the config file's pin (18 Nov: "from v0.6.13" twice).
        self.x.cfg["box_ver"] = "v0.6.13"
        self.http.on("GET", "releases/latest", (200, {"tag_name": "v0.6.15", "published_at": pub(3600), "assets": files}))
        self.x.follow_latest(t + 4 * 3600 + 7200)
        self.assertIn("RELEASE latest is v0.6.15: the fleet moves to it from v0.6.14", self.events())
        self.x.cfg.update(box_ver="v0.6.13", follow_latest=False)
        self.x.follow_latest(t + 3 * 3600 + 120)
        self.assertEqual(self.x.cfg["box_ver"], "v0.6.13")       # off: config's release stands

    def test_turning_xmr_kx_on_updates_each_monero_group_without_moving_a_box_that_mines(self):
        self.x.cfg["xmr_groups"] = ["biz-rtx4080", "biz-rtx4080-2", "biz-rtx4080-3"]
        mining, waiting, preparing = self.group(), self.group(status="deploying"), self.group(status="pending")
        plain = self.group(cls="RTX 2060 (6 GB)")
        mining.update(has_pc=True, machine="m1", instance="inst-m1")
        self.http.on("PATCH", "/containers/", (200, {}))
        self.x.cfg["xmr_kx"] = True
        t = self.clock[0]
        self.x.xmr_kx_sync([mining, waiting, preparing, plain], t)
        made = self.http.made("PATCH", "/containers/")
        self.assertEqual(len(made), 2)   # not the group still preparing its image, nor the one without Monero
        self.assertTrue(all("--xmr-pool xmr-us.kryptex.network:7029" in c[2]["container"]["command"][2] for c in made))
        self.assertTrue(all(list(c[2]["container"]) == ["command"] for c in made))   # same vCPUs and RAM
        self.assertFalse(self.http.made("POST", "/restart") or self.http.made("POST", "/reallocate"))   # keeps its PC
        self.assertTrue(mining["xmr_kx"] and waiting["xmr_kx"] and not preparing.get("xmr_kx"))
        self.assertEqual(mining["ver"], "v0.6.6")
        self.assertIn(f"MONERO ON KRYPTEX {mining['name']}: miner v0.6.6; it keeps this PC, where Salad usually "
                      "restarts it that way within minutes", self.events())
        self.assertIn(f"MONERO ON KRYPTEX {waiting['name']}: miner v0.6.6; it starts that way on its next PC",
                      self.events())
        self.x.xmr_kx_sync([mining, waiting, plain], t + 60)   # done: nothing more to send
        self.assertEqual(len(self.http.made("PATCH", "/containers/")), 2)
        # A refused update is tried again after 10 minutes.
        preparing["status"] = "deploying"
        self.http.on("PATCH", "/containers/", (409, {"error": "busy"}))
        self.x.xmr_kx_sync([preparing], t + 60)
        self.assertIn(f"WARN Monero to Kryptex for {preparing['name']} refused: HTTP 409", self.events())
        self.x.xmr_kx_sync([preparing], t + 5 * 60)
        self.assertEqual(len(self.http.made("PATCH", "/containers/")), 3)
        self.x.xmr_kx_sync([preparing], t + 11 * 60)
        self.assertEqual(len(self.http.made("PATCH", "/containers/")), 4)
        # Off again: back to HeroMiners.
        self.http.on("PATCH", "/containers/", (200, {}))
        self.x.cfg["xmr_kx"] = False
        self.x.xmr_kx_sync([mining], t + 20 * 60)
        self.assertNotIn("--xmr-pool", self.http.made("PATCH", "/containers/")[-1][2]["container"]["command"][2])
        self.assertFalse(mining["xmr_kx"])
        self.assertIn(f"MONERO ON HEROMINERS {mining['name']}: miner v0.6.0", self.events())   # config's release again

    def test_any_command_update_records_where_its_monero_goes(self):
        self.x.cfg["xmr_groups"] = ["*"]
        a, b, c = self.group(), self.group(), self.group()
        self.http.on("PATCH", "/containers/", (200, {}))
        self.x.cfg.update(xmr_kx=True, llm=True)
        t = self.clock[0]
        self.x.llm_sync([a], t)                         # Gemma's update carries --xmr-pool too
        self.assertTrue(a["xmr_kx"])
        self.assertTrue(self.x.kx_switch(b, True, t, "test", in_place=True))
        self.assertTrue(b["xmr_kx"])
        c["xmr"] = False
        self.x.xmr_sync([c], t)                         # Monero back on, to Kryptex
        self.assertTrue(c["xmr_kx"])
        n = len(self.http.made("PATCH", "/containers/"))
        self.x.xmr_kx_sync([a, b, c], t + 11 * 60)      # so none is sent again
        self.assertEqual(len(self.http.made("PATCH", "/containers/")), n)

    def test_a_newer_release_in_config_moves_each_group_in_place(self):
        self.x.cfg["xmr_groups"] = ["*"]
        mining, waiting, preparing = self.group(), self.group(status="deploying"), self.group(status="pending")
        mining.update(has_pc=True, machine="m1", instance="inst-m1")
        self.http.on("PATCH", "/containers/", (200, {}))
        t = self.clock[0]
        self.x.ver_sync([mining, waiting, preparing], t)
        self.assertFalse(self.http.made("PATCH", "/containers/"))   # each runs config's release already
        self.x.cfg["box_ver"] = "v0.6.7"
        self.x.ver_sync([mining, waiting, preparing], t)
        made = self.http.made("PATCH", "/containers/")
        self.assertEqual(len(made), 2)   # not the group still preparing its image
        self.assertTrue(all("VER=v0.6.7;" in c[2]["container"]["command"][2] for c in made))
        self.assertTrue(all(list(c[2]["container"]) == ["command"] for c in made))   # same vCPUs and RAM
        self.assertFalse(self.http.made("POST", "/restart") or self.http.made("POST", "/reallocate"))   # keeps its PC
        self.assertEqual((mining["ver"], waiting["ver"], preparing["ver"]), ("v0.6.7", "v0.6.7", "v0.6.0"))
        self.assertIn(f"RELEASE {mining['name']}: miner v0.6.0 -> v0.6.7; it keeps this PC, where Salad usually "
                      "restarts it that way within minutes", self.events())
        self.assertIn(f"RELEASE {waiting['name']}: miner v0.6.0 -> v0.6.7; it starts that way on its next PC",
                      self.events())
        self.x.ver_sync([mining, waiting], t + 11 * 60)   # done: nothing more to send
        self.assertEqual(len(self.http.made("PATCH", "/containers/")), 2)

    def test_one_group_can_go_first_and_no_release_is_lowered(self):
        a, b = self.group(), self.group(cls="RTX 2060 (6 GB)")   # b mines no Monero: config's v0.5.13
        self.http.on("PATCH", "/containers/", (200, {}))
        t = self.clock[0]
        self.x.cfg["ver_override"] = {b["name"]: "v0.6.7"}
        self.x.ver_sync([a, b], t)
        self.assertEqual([c[1].rsplit("/", 1)[1] for c in self.http.made("PATCH", "/containers/")], [b["name"]])
        self.assertEqual((a["ver"], b["ver"]), ("v0.6.0", "v0.6.7"))
        self.x.cfg.update(ver_override={a["name"]: "v0.5.0"}, box_ver="v0.5.0")
        self.x.ver_sync([a, b], t + 11 * 60)
        self.assertEqual(len(self.http.made("PATCH", "/containers/")), 1)   # neither goes back
        self.assertEqual((a["ver"], b["ver"]), ("v0.6.0", "v0.6.7"))
        # Named in ver_override, a group does go back, to leave a bad release.
        self.x.cfg["ver_override"] = {b["name"]: "v0.6.6"}
        self.x.ver_sync([a, b], t + 22 * 60)
        self.assertIn("VER=v0.6.6;", self.http.made("PATCH", "/containers/")[-1][2]["container"]["command"][2])
        self.assertEqual(len(self.http.made("PATCH", "/containers/")), 2)
        self.assertEqual(b["ver"], "v0.6.6")
        self.assertIn(f"RELEASE {b['name']}: miner v0.6.7 -> v0.6.6", self.events())

    def test_a_refused_release_update_is_tried_again_after_10_minutes(self):
        g = self.group()
        self.http.on("PATCH", "/containers/", (409, {"error": "busy"}))
        self.x.cfg["box_ver"] = "v0.6.7"
        t = self.clock[0]
        self.x.ver_sync([g], t)
        self.assertIn(f"WARN release v0.6.7 for {g['name']} refused: HTTP 409", self.events())
        self.assertEqual(g["ver"], "v0.6.0")
        self.x.ver_sync([g], t + 5 * 60)
        self.assertEqual(len(self.http.made("PATCH", "/containers/")), 1)
        self.http.on("PATCH", "/containers/", (200, {}))
        self.x.ver_sync([g], t + 11 * 60)
        self.assertEqual(len(self.http.made("PATCH", "/containers/")), 2)
        self.assertEqual(g["ver"], "v0.6.7")

    def test_a_round_moves_groups_to_a_newer_release(self):
        self.x.cfg["search"] = False
        g = self.group()
        g["created"] = T0 - 3600
        self.http.on("GET", "/containers/biz-rtx4080", (200, {"current_state": {"status": "running"}}))
        self.http.on("PATCH", "/containers/biz-rtx4080", (200, {}))
        w.save(w.CFG, {"search": False, "xmr_wallet": XMR, "xmr_groups": ["biz-rtx4080"], "box_ver": "v0.6.7"})
        self.x.round()   # it re-reads config.json
        self.assertIn("VER=v0.6.7;", self.http.made("PATCH", "/containers/biz-rtx4080")[-1][2]["container"]["command"][2])
        self.assertEqual(g["ver"], "v0.6.7")

    def test_a_round_switches_monero_to_kryptex_and_reads_kryptex(self):
        self.x.cfg["search"] = False
        g = self.group()
        g["created"] = T0 - 3600
        self.http.on("GET", "/containers/biz-rtx4080", (200, {"current_state": {"status": "running"}}))
        self.http.on("PATCH", "/containers/biz-rtx4080", (200, {}))
        self.http.on("GET", "kryptex.com/xmr/api/v1/miner/(balance|payouts)/", (200, {}))
        self.http.on("GET", "kryptex.com/xmr/api/v3/miner/workers/",
                     (200, {"results": [{"worker": "biz-rtx4080-g0", "avg_hashrate_30m": "1500"}]}))
        w.save(w.CFG, {"search": False, "xmr_wallet": XMR, "xmr_groups": ["biz-rtx4080"], "xmr_kx": True})
        self.x.round()   # it re-reads config.json
        self.assertIn("--xmr-pool", self.http.made("PATCH", "/containers/biz-rtx4080")[-1][2]["container"]["command"][2])
        self.assertEqual(g["kxx_khs"], 1.5)   # its rate on Kryptex

    def xmr_chart(self, g, *buckets):
        """Kryptex's chart for the box's Monero worker: (seconds after the group began, hashrate in H/s) a bucket."""
        self.http.on("GET", rf"kryptex.com/xmr/api/v1/miner/chart/4xyz/{g['name']}-g0\?days=2$",
                     (200, [{"timestamp": (g["created"] + s) * 1000, "valid": 1, "hashrate": hr} for s, hr in buckets]))

    def kx_box(self, per_hash=1e-10, **kw):
        """A box mining Monero on Kryptex, with what a hash earns on the network (HeroMiners' figure, less its fee)."""
        g = self.group()
        g.update(dict(xmr_kx=True, had_pc=True), **kw)
        self.kx_api()
        self.x.st["xmr_mkt"] = {"t": self.clock[0], "price": 500.0, "per_hash": per_hash * (1 - w.XMR_FEE),
                                "usd_khs_hr": 0.002}
        return g

    def xmr_row(self, name):
        self.x.write_report()
        with open(os.path.join(TMP, "report.md"), encoding="utf-8") as f:
            return next(l for l in f.read().splitlines() if name in l)

    def test_each_boxs_work_on_kryptex_is_counted_from_its_worker_chart(self):
        g = self.kx_box()
        t = self.clock[0]
        # A bucket that ended before the group began, one it began in, one filling and one with no work.
        self.xmr_chart(g, (-1200, 5000.0), (-300, 1000.0), (300, 2000.0), (900, 0.0))
        self.x.kx_xmr([g], t)
        self.assertAlmostEqual(g["kxx_gross"] / ((600_000 + 1_200_000) * 1e-10), 1, places=9)   # hashrate × 600
        self.assertEqual(g["xmr_coins"], 0.0)
        self.assertEqual(len(g["kxx_b"]), 2)
        # 5 minutes on, a hash pays twice as much: the filling bucket keeps its first value, the new one gets the new.
        self.x.st["xmr_mkt"]["per_hash"] *= 2
        self.xmr_chart(g, (-300, 1000.0), (300, 3000.0), (900, 1000.0))
        self.x.kx_xmr([g], t + 300)
        self.assertAlmostEqual(g["kxx_gross"] / ((600_000 + 1_800_000) * 1e-10 + 600_000 * 2e-10), 1, places=9)
        self.xmr_chart(g, (300, 1500.0))   # a smaller reading of a bucket never lowers it
        self.x.kx_xmr([g], t + 600)
        self.assertAlmostEqual(g["kxx_gross"] / 3.6e-4, 1, places=9)
        # At what Kryptex pays for the network's work (94%), with no star: 0.000360 × 0.94.
        self.assertIn("| 0.000 | 0.000338 |", self.xmr_row("4080"))
        self.x.cfg["kryptex_xmr_pay"] = 0.5
        self.assertIn("| 0.000 | 0.000180 |", self.xmr_row("4080"))

    def test_buckets_valued_from_a_bad_market_read_are_valued_again(self):
        # 22 October: at least 35 buckets held a pay about 8 to 2,200 times too low, kept since a bucket keeps its first.
        g = self.kx_box()
        start = int(g["created"]) * 1000
        g["kxx_b"] = {str(start + 600_000 * i): [600_000.0, 1e-10] for i in range(1, 13)}
        g["kxx_b"].update({str(start + 600_000 * i): [600_000.0, 4e-14] for i in (13, 14)})
        self.x.st["xmr_mkt"]["per_hash"] = 5e-14 * (1 - w.XMR_FEE)   # and the market read is off now
        self.xmr_chart(g, (600 * 15, 1000.0))
        self.x.kx_xmr([g], self.clock[0])
        self.assertEqual({ph for _, ph in g["kxx_b"].values()}, {1e-10})
        self.assertAlmostEqual(g["kxx_gross"], (14 * 600_000 + 600_000) * 1e-10)

    def test_the_first_chart_read_drops_the_estimates_from_the_kryptex_rate(self):
        # 0.0005 XMR so far: HeroMiners' count of its 2 million hashes there, and estimates from its rate on Kryptex.
        g = self.kx_box(xmr_coins=0.0005, xmr_hashes=2e6)
        self.xmr_chart(g, (300, 1000.0))
        t = self.clock[0]
        self.x.kx_xmr([g], t)
        self.assertAlmostEqual(g["xmr_coins"], 2e6 * 1e-10 * (1 - w.XMR_FEE))   # HeroMiners' count alone
        g["xmr_coins"] += 1e-5   # more work on HeroMiners (xmr_pool)
        self.x.kx_xmr([g], t + 300)
        self.assertAlmostEqual(g["xmr_coins"], 2e6 * 1e-10 * (1 - w.XMR_FEE) + 1e-5)   # not dropped again
        # Starred, for its HeroMiners part: 0.0001982 + 0.00001 + 600,000 hashes × 1e-10 × 94% = 0.0002646.
        self.assertIn("| 0.000 | 0.000265* |", self.xmr_row("4080"))

    def test_a_box_is_read_once_it_has_had_a_pc_with_its_monero_on_kryptex(self):
        g = self.kx_box(had_pc=False)
        t = self.clock[0]
        self.x.kx_xmr([g], t)
        g.update(had_pc=True, xmr_kx=False)          # Monero on HeroMiners
        self.x.kx_xmr([g], t + 300)
        self.assertFalse(self.http.made("GET", "xmr/api/v1/miner/chart/"))
        self.assertNotIn("kxx_b", g)
        g["xmr_kx"] = True
        self.http.on("GET", "xmr/api/v1/miner/chart/", (500, []))   # a failed read changes nothing
        self.x.kx_xmr([g], t + 600)
        self.assertEqual(len(self.http.made("GET", "xmr/api/v1/miner/chart/")), 1)
        self.assertNotIn("kxx_b", g)
        self.xmr_chart(g, (300, 1000.0))
        self.x.kx_xmr([g], t + 900)
        g["xmr_kx"] = False                          # back on HeroMiners: its last Kryptex buckets are still read
        self.x.kx_xmr([g], t + 1200)
        self.assertEqual(len(self.http.made("GET", "xmr/api/v1/miner/chart/")), 3)
        self.x.st["xmr_mkt"] = None                  # with nothing to value it at, the chart isn't read
        self.x.kx_xmr([g], t + 1500)
        self.assertEqual(len(self.http.made("GET", "xmr/api/v1/miner/chart/")), 3)

    def test_an_ended_box_keeps_its_kryptex_total_without_its_buckets(self):
        g = self.kx_box()
        self.xmr_chart(g, (300, 1000.0))
        self.x.kx_xmr([g], self.clock[0])
        g["ended"] = self.clock[0] + 60
        self.x.kx_xmr([], self.clock[0] + 120)
        self.assertNotIn("kxx_b", g)
        self.assertAlmostEqual(g["kxx_gross"], 6e-5)
        old = self.group()
        old.update(ended=self.clock[0], xmr_coins=0.0001)   # ended before the charts: its rate over time, starred
        self.assertIn("| 0.000 | 0.000156* |", self.xmr_row(f"Ended{w.NB}×2"))   # 0.0001 + 0.00006 × 94%

    def test_a_boxs_khs_counts_each_monero_pool_that_saw_it_lately(self):
        g = self.group()
        t = self.clock[0]
        self.x.st["xmr_mkt"] = {"t": t, "price": 500.0, "per_hash": 1e-12, "usd_khs_hr": 0.002}
        g.update(has_pc=True, machine="m1", readings=[[t - 60, "m1", 200.0, 0]], kxx_khs=2.0, kxx_seen=t)

        def row():
            self.x.write_report()
            with open(os.path.join(TMP, "report.md"), encoding="utf-8") as f:
                return next(l for l in f.read().splitlines() if "4080" in l)
        self.assertIn("| 200 | 2.0 |", row())
        g.update(xmr_khs=1.0, xmr_seen=t - 60)   # HeroMiners still sees it just after a switch
        self.assertIn("| 200 | 3.0 |", row())
        g["kxx_seen"] = t - 15 * w.MIN           # Kryptex hasn't seen it for 15 minutes
        self.assertIn("| 200 | 1.0 |", row())

    def test_a_kryptex_outage_doesnt_zero_a_boxs_monero(self):
        # 7 November: Kryptex's API served a bot-check page for an hour. Every box's Monero went to 0 after 15
        # minutes, so boxes near the keep bar looked under it. Seen at the last good read, a box keeps its figure.
        g = self.group()
        t = self.clock[0]
        self.x.st["xmr_mkt"] = {"t": t, "price": 500.0, "per_hash": 1e-12, "usd_khs_hr": 0.002}
        g.update(has_pc=True, machine="m1", xmr=True, kxx_khs=2.0, kxx_seen=t - 40 * w.MIN)
        self.x.st["kxx_read_t"] = t - 40 * w.MIN          # Kryptex's last good answer, 40 minutes ago
        self.assertGreater(self.x.box_khs(g, t), 0)
        self.x.st["kxx_read_t"] = t - 60                  # it answers again, without this box
        self.assertEqual(self.x.box_khs(g, t), 0)

    def test_without_an_address_the_table_is_unchanged(self):
        self.x.cfg["xmr_wallet"] = ""
        self.group()
        self.x.st["kxx_tot"] = {"t": self.clock[0], "confirmed": 2.061e-06, "unconfirmed": 0.0, "paid": 0.0, "khs": 0.0}
        self.x.write_report()
        with open(os.path.join(TMP, "report.md"), encoding="utf-8") as f:
            report = f.read()
        self.assertNotIn("kH/s", report)
        self.assertNotIn("Monero", report)
        self.assertNotIn("XMR", report)


class TestKryptex(Base):
    """kryptex_groups groups mine Pearl on Kryptex's PPS+ pool."""
    def setUp(self):
        super().setUp()
        self.x.cfg.update(wallet=os.environ["PRL_WALLET"], kryptex_groups=1)
        self.x.st["kx_read_t"] = self.clock[0]   # Kryptex's workers were just read

    def group(self, *a, kx=False, **kw):
        """A new group on HeroMiners, or on Kryptex with kx. (create puts a new group on Kryptex while fewer than
        kryptex_groups are; see test_new_groups_start_on_kryptex_while_fewer_than_the_count_are.)"""
        want = self.x.cfg["kryptex_groups"]
        self.x.cfg["kryptex_groups"] = 99 if kx else 0
        try:
            return super().group(*a, **kw)
        finally:
            self.x.cfg["kryptex_groups"] = want

    def config_file(self, **kw):
        """config.json for a whole round(), which re-reads it: one group on Kryptex, no search."""
        w.save(w.CFG, dict(dict(wallet=os.environ["PRL_WALLET"], kryptex_groups=1, search=False), **kw))

    def report(self):
        self.x.write_report()
        with open(os.path.join(TMP, "report.md"), encoding="utf-8") as f:
            return f.read()

    def mining(self, machine, since_min, ths=199.0, pri="medium"):
        """A HeroMiners group on `machine` for `since_min` minutes, with a reading a minute for the last 6."""
        g = self.group(pri=pri)
        t = self.clock[0]
        g.update(has_pc=True, had_pc=True, machine=machine, pc_since=t - since_min * 60, instance="inst-" + machine,
                 readings=[[t - k * 60, machine, ths, 10 - k, f"1h {60 - k}m"] for k in range(6, 0, -1)])
        return g

    def commands(self):
        return [c[2]["container"]["command"][2] for c in self.http.made("PATCH", "/containers/")]

    @needs_sh
    def test_the_command_points_the_miner_at_kryptex_with_pool(self):
        cmd = w.cmd_for("biz-rtx4080", "prl1abc", "v0.6.1", kryptex="prl-us.kryptex.network:7048")
        sed = re.search(r"(sed .*?) > /root/box\.sh", cmd).group(1)
        import subprocess
        base = "BASE='{\"core\":\"release\",\"env\":{},\"flags\":\"\"}'\n"
        out = subprocess.run(["sh", "-c", sed], input=base, capture_output=True, encoding="utf-8").stdout
        self.assertEqual(out, "BASE='{\"core\":\"release\",\"env\":{},\"flags\":\"--pool prl-us.kryptex.network:7048\"}'\n")
        # With Monero too, both flags go in, and the CPU worker is downloaded as before.
        both = w.cmd_for("biz-rtx4080", "prl1abc", "v0.6.1", XMR, 0, "prl-us.kryptex.network:7048")
        sed = re.search(r"(sed .*?) > /root/box\.sh", both).group(1)
        out = subprocess.run(["sh", "-c", sed], input=base, capture_output=True, encoding="utf-8").stdout
        self.assertIn(f"\"flags\":\"--pool prl-us.kryptex.network:7048 --xmr-address {XMR}\"", out)
        self.assertIn("llmjob-xmr-worker", both)
        # No /etc/hosts redirect or local forward any more (the file is read-only on Salad), and no "; curl".
        for c in (cmd, both):
            self.assertNotIn("socat", c)
            self.assertNotIn("hosts", c)
            self.assertNotIn("; curl", c)

    # box.sh's port check, as it is at the pinned commit.
    PORT_CHECK = ("  ok=0; for h in us us2 ca de; do timeout 5 bash -c \"exec 3<>/dev/tcp/$h.pearl.herominers.com/1200\" "
                  "2>/dev/null && { ok=1; break; }; done\n"
                  "  [ $ok = 1 ] || { echo \"[run] FAIL: outbound port 1200 blocked\"; sleep infinity; }\n")

    def port_check(self, cmd):
        if not HAS_SH:
            self.skipTest("needs sh, as the boxes have")
        import subprocess
        sed = re.search(r"(sed .*?) > /root/box\.sh", cmd).group(1)
        return subprocess.run(["sh", "-c", sed], input=self.PORT_CHECK, capture_output=True, encoding="utf-8").stdout

    def test_a_kryptex_box_checks_kryptexs_port_and_others_check_1200_as_before(self):
        out = self.port_check(w.cmd_for("biz-rtx4080", "prl1abc", "v0.6.1", XMR, 0, "prl-us.kryptex.network:7048"))
        self.assertIn("for h in prl-us.kryptex.network; do timeout 5 bash -c \"exec 3<>/dev/tcp/$h/7048\" 2>/dev/null", out)
        # 10 November: and on a PC that blocks it, which other ports it lets out (Kryptex's TLS 8048, 7048 and 443
        # anywhere, the Monero pool's port), for whether a relay on 443 would get through.
        self.assertIn("echo \"[run] FAIL: outbound port 7048 blocked;$(for x in prl-us.kryptex.network:8048 "
                      "portquiz.net:7048 portquiz.net:443; do if timeout 5 bash -c \"exec 3<>/dev/tcp/${x%:*}/${x##*:}\"", out)
        self.assertNotIn("1200", out)
        import subprocess
        self.assertEqual(subprocess.run(["bash", "-n"], input=out, capture_output=True, encoding="utf-8").returncode,
                         0)   # it parses
        both = w.cmd_for("biz-rtx4080", "prl1abc", "v0.6.14", XMR, 0, "prl-us.kryptex.network:7048",
                         xmr_pool="xmr-us.kryptex.network:7029")
        self.assertIn("portquiz.net:443 xmr-us.kryptex.network:7029; do", self.port_check(both))
        self.assertEqual(self.port_check(w.cmd_for("biz-rtx4080", "prl1abc", "v0.6.0", XMR)), self.PORT_CHECK)

    # box.sh's line that reads a card's flags (start_gpu), as it is at the pinned commit, in a function that prints
    # them, and a call with a Kryptex box's flags.
    FLAGS_LINE = ("f() {\n"
                  "  local core flags; core=$(echo \"$cfg\" | jq -r '.core // \"release\"'); "
                  "flags=$(echo \"$cfg\" | jq -r '.flags // \"\"')\n"
                  "  echo \"FLAGS $flags\"\n}\n")
    KX_FLAGS = "--pool prl-us.kryptex.network:7048 --xmr-address 4X --xmr-pool xmr-us.kryptex.network:7029"

    def port_run(self, cmd, shut):
        """What a box prints at its port check and the flags its miner then gets, on a PC that blocks the ports in
        `shut`. No network: timeout, which runs each connection, fails for those ports and passes for the rest, and
        the flags come from KX_FLAGS instead of jq."""
        if not HAS_SH:
            self.skipTest("needs sh, as the boxes have")
        sed = re.search(r"(sed .*?) > /root/box\.sh", cmd).group(1)
        box = subprocess.run(["sh", "-c", sed], input=self.PORT_CHECK + self.FLAGS_LINE, capture_output=True,
                             encoding="utf-8").stdout
        with tempfile.TemporaryDirectory() as d:
            fake = ("timeout() { case \"$*\" in " + "".join(f"*/{p}\\\"*|*/{p}) return 1;; " for p in shut)
                    + "esac; return 0; }\nsleep() { exit 9; }\njq() { echo \"$KX_FLAGS\"; }\n")
            run = subprocess.run(["bash", "-c", fake + box + "f\n"], capture_output=True, encoding="utf-8",
                                 env={"D": d.replace("\\", "/"), "KX_FLAGS": self.KX_FLAGS, "PATH": os.environ["PATH"]})
        return run.returncode, run.stdout

    def kx78(self, xmr=True):
        return w.cmd_for("biz-rtx4080", "prl1abc", "v0.7.8", XMR if xmr else None, 0, "prl-us.kryptex.network:7048",
                         xmr_pool="xmr-us.kryptex.network:7029" if xmr else None)

    def test_from_v0_7_8_a_box_whose_pc_blocks_7048_mines_on_kryptexs_tls_port(self):
        # Issue #323, 20 November: Kryptex publishes one other port a coin, its TLS one (Pearl 8048, Monero 8029), and
        # v0.7.8's CLI speaks TLS to an ssl:// pool. A PC that blocks only the plain ports keeps its box.
        code, out = self.port_run(self.kx78(), [7048, 7029])
        self.assertEqual(code, 0)
        self.assertIn("[run] pool port 7048 shut; using ssl://prl-us.kryptex.network:8048\n", out)
        self.assertIn("[run] pool port 7029 shut; using ssl://xmr-us.kryptex.network:8029\n", out)
        self.assertIn("FLAGS --pool ssl://prl-us.kryptex.network:8048 --xmr-address 4X "
                      "--xmr-pool ssl://xmr-us.kryptex.network:8029\n", out)
        self.assertNotIn("FAIL", out)
        # Each pool by itself: a PC that blocks only Monero's port keeps Pearl on 7048.
        code, out = self.port_run(self.kx78(), [7029])
        self.assertEqual(out, "[run] pool port 7029 shut; using ssl://xmr-us.kryptex.network:8029\n"
                              "FLAGS --pool prl-us.kryptex.network:7048 --xmr-address 4X "
                              "--xmr-pool ssl://xmr-us.kryptex.network:8029\n")

    def test_a_pc_that_blocks_nothing_mines_on_the_plain_ports_as_before(self):
        self.assertEqual(self.port_run(self.kx78(), []), (0, "FLAGS " + self.KX_FLAGS + "\n"))
        # Monero's pool with both its ports shut: no choice is kept, and the miner tries 7029 as before.
        code, out = self.port_run(self.kx78(), [7029, 8029])
        self.assertEqual(out, "FLAGS " + self.KX_FLAGS + "\n")

    def test_port_blocked_is_said_only_when_the_tls_port_is_shut_too(self):
        code, out = self.port_run(self.kx78(), [7048, 8048, 7029, 8029])
        self.assertEqual(code, 9)   # sleep infinity: the box waits for the watcher to move it
        self.assertEqual(out, "[run] FAIL: outbound port 7048 blocked; prl-us.kryptex.network:8048 shut "
                              "portquiz.net:7048 shut portquiz.net:443 open xmr-us.kryptex.network:7029 shut\n")

    def test_the_tls_fallback_needs_v0_7_8_and_a_port_kryptex_has_a_tls_port_for(self):
        old = w.cmd_for("biz-rtx4080", "prl1abc", "v0.7.7", XMR, 0, "prl-us.kryptex.network:7048",
                        xmr_pool="xmr-us.kryptex.network:7029")
        self.assertNotIn("ssl://", old)                      # v0.7.7's CLI refuses an ssl:// pool
        self.assertNotIn("ssl://", w.cmd_for("biz-rtx4080", "prl1abc", "v0.7.8", kryptex="pool.example:3333"))
        self.assertNotIn("ssl://", w.cmd_for("biz-rtx4080", "prl1abc", "v0.7.8", XMR))   # HeroMiners: as before
        new = self.kx78(xmr=False)
        self.assertIn("ssl://prl-us.kryptex.network:8048", new)
        self.assertNotIn("xpool", new)                       # no Monero, no Monero choice
        self.assertNotIn("; curl", new)                      # Salad refuses a command holding it
        box = self.port_check(self.kx78())
        self.assertEqual(subprocess.run(["bash", "-n"], input=box, capture_output=True, encoding="utf-8").returncode, 0)
        code, out = self.port_run(new, [7048])
        self.assertIn("FLAGS --pool ssl://prl-us.kryptex.network:8048 --xmr-address 4X "
                      "--xmr-pool xmr-us.kryptex.network:7029\n", out)

    def test_the_round_says_once_a_pc_that_a_box_mines_on_the_tls_port(self):
        self.config_file()
        g = self.group(kx=True)
        self.http.on("GET", "/containers/biz-rtx4080", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": "m1", "state": "running"}]}))
        line = "[run] pool port 7048 shut; using ssl://prl-us.kryptex.network:8048"
        items = [{"text_log": line, "time": f"2027-01-15T08:0{k}:00Z",
                  "resource": {"labels": {"container_group_name": "biz-rtx4080", "machine_id": "m1"}}} for k in (1, 2)]
        self.http.on("POST", "/log-entries", (200, {"items": items}))
        self.clock[0] += 120
        self.x.round()
        self.assertEqual(g["tls_pcs"], ["m1"])
        self.assertEqual(g["blocked"], [])                   # not a blocked PC: the box stays
        said = [e for e in self.events().splitlines() if "PORT FALLBACK" in e]
        self.assertEqual(len(said), 1)
        self.assertIn("PORT FALLBACK biz-rtx4080 on PC m1: pool port 7048 shut; using "
                      "ssl://prl-us.kryptex.network:8048", said[0])

    def test_a_box_on_the_tls_port_that_gets_no_job_lists_the_pc_for_kryptexs_port(self):
        # The miner names the port it used. The bad list and rule 6 know a Kryptex box by 7048.
        why = "no answer from prl-us.kryptex.network:8048 in 20 s"
        g = self.no_job_round(self.NO_JOB.format(gi=0, n=5, why=why))
        self.assertEqual(g["blocked_port"], {"m1": 7048})
        self.assertEqual(self.x.plain_port(8048), 7048)
        self.assertEqual(self.x.plain_port(1200), 1200)

    def test_the_round_reads_which_port_a_box_found_blocked(self):
        self.config_file()
        g = self.group(kx=True)
        self.http.on("GET", "/containers/biz-rtx4080", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": "m1", "state": "running"}]}))
        items = [{"text_log": "[run] FAIL: outbound port 7048 blocked", "time": "2027-01-15T08:01:00Z",
                  "resource": {"labels": {"container_group_name": "biz-rtx4080", "machine_id": "m1"}}}]
        self.http.on("POST", "/log-entries", (200, {"items": items}))
        self.clock[0] += 120
        self.x.round()
        self.assertEqual(g["blocked_port"], {"m1": 7048})
        self.assertIn("PORT BLOCKED biz-rtx4080 on PC m1: [run] FAIL: outbound port 7048 blocked", self.events())

    NO_JOB = ("[mining g{gi}] 08:01:00  0.0 TH/s · 0 accepted · 0 rejected · up 05m 05s · no pool job for {n} min"
              " ({why})")
    KX_TIMEOUT = "no answer from prl-us.kryptex.network:7048 in 20 s"

    def no_job_round(self, line, kx=True, other=True, mach="m1", recent=None):
        self.config_file()
        g = self.group(kx=kx)
        if recent is not None:
            g["readings"].append([self.clock[0] + 120 - recent * 60, "m1", 150.0, 10, "01h 00m"])
        if other:                                               # another box mining on the same pool: it's up
            o = self.group(cls="RTX 2060 (6 GB)", kx=kx)
            o["readings"].append([self.clock[0] + 60, "m9", 120.0, 5, "01h 00m"])
        self.http.on("GET", "/containers/biz-rtx4080", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": "m1", "state": "running"}]}))
        items = [{"text_log": line, "time": "2027-01-15T08:01:00Z",
                  "resource": {"labels": {"container_group_name": "biz-rtx4080", "machine_id": mach}}}]
        self.http.on("POST", "/log-entries", (200, {"items": items}))
        self.clock[0] += 120
        self.x.round()
        return g

    def test_a_no_pool_job_line_marks_the_pc_as_unable_to_reach_the_pool(self):
        # v0.7.3: a miner the pool never sent a job says so at the end of its rate line (15 November: PC cf5c8758
        # never reached Kryptex, and two 5070 Tis lost a counted move to it).
        g = self.no_job_round(self.NO_JOB.format(gi=0, n=5, why=self.KX_TIMEOUT))
        self.assertIn("m1", g["blocked"])
        self.assertEqual(g["blocked_port"], {"m1": 7048})
        self.assertIn("NO POOL JOB biz-rtx4080 on PC m1: no job for 5 min (" + self.KX_TIMEOUT + ")", self.events())

    def test_a_socket_error_without_a_port_uses_the_boxs_pool_port(self):
        g = self.no_job_round(self.NO_JOB.format(gi=0, n=5, why="connect ECONNREFUSED 10.0.0.1"), kx=False)
        self.assertEqual(g["blocked_port"], {"m1": 1200})

    def test_no_pool_job_marks_nothing_when_it_isnt_the_pcs_network(self):
        for why in ("the pool rejected the wallet: invalid address", "the pool took the login but sent no job",
                    "no answer from the pool yet"):
            g = self.no_job_round(self.NO_JOB.format(gi=0, n=5, why=why))
            self.assertNotIn("m1", g["blocked"], why)
        self.assertNotIn("NO POOL JOB", self.events())

    def test_no_pool_job_waits_4_min(self):
        g = self.no_job_round(self.NO_JOB.format(gi=0, n=3, why=self.KX_TIMEOUT))
        self.assertNotIn("m1", g["blocked"])

    def test_no_pool_job_marks_nothing_while_no_other_box_mines_on_that_pool(self):
        g = self.no_job_round(self.NO_JOB.format(gi=0, n=5, why=self.KX_TIMEOUT), other=False)
        self.assertNotIn("m1", g["blocked"])

    def test_no_pool_job_from_a_pc_the_box_left_marks_nothing(self):
        g = self.no_job_round(self.NO_JOB.format(gi=0, n=5, why=self.KX_TIMEOUT), mach="m0")
        self.assertNotIn("m0", g["blocked"])

    def test_no_pool_job_on_one_card_marks_nothing_while_the_pc_mines(self):
        g = self.no_job_round(self.NO_JOB.format(gi=1, n=5, why=self.KX_TIMEOUT), recent=1)
        self.assertNotIn("m1", g["blocked"])

    def test_a_rate_line_without_the_no_job_note_marks_nothing(self):
        g = self.no_job_round("[mining g0] 08:01:00  0.0 TH/s · 0 accepted · 0 rejected · up 03m 05s")
        self.assertNotIn("m1", g["blocked"])
        self.assertNotIn("NO POOL JOB", self.events())

    def test_a_pc_that_cant_reach_the_pool_is_left_without_counting_the_move(self):
        g = self.group()
        self.step(g, 1, "m1")
        g["blocked"].append("m1")
        g.setdefault("blocked_port", {})["m1"] = 1200
        g.setdefault("blocked_why", {})["m1"] = "PC can't reach the pool (no answer from pool.example:1200 in 20 s)"
        self.step(g, 1, "m1")
        self.assertTrue(self.http.made("POST", "/instances/inst-m1/reallocate"))
        self.assertEqual(g["reallocs"], 0)
        self.assertIn("PC can't reach the pool (no answer from pool.example:1200 in 20 s)", self.events())
        self.assertEqual(self.x.st["bad_pcs"]["m1"]["ports"], [1200])

    def test_a_blocked_port_seen_only_after_a_counted_move_gives_that_move_back(self):
        # 10 Nov 03:21Z: 9060xt-47 left PC 2c06d261 for "no mining reading 10 min", using its second move. The
        # PC's "port 7048 blocked" line came in a minute later. A blocked port is the PC's fault: no move used.
        self.config_file()
        g = self.group(kx=True)
        g.update(reallocs=1, left=["m1"], last_move={"pc": "m1", "t": self.clock[0], "counted": True})
        self.http.on("GET", "/containers/biz-rtx4080", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": "m2", "state": "running"}]}))
        items = [{"text_log": "[run] FAIL: outbound port 7048 blocked", "time": "2027-01-15T08:01:00Z",
                  "resource": {"labels": {"container_group_name": "biz-rtx4080", "machine_id": "m1"}}}]
        self.http.on("POST", "/log-entries", (200, {"items": items}))
        self.clock[0] += 120
        self.x.round()
        self.assertEqual((g["reallocs"], g["port_moves"]), (0, 1))
        self.assertIn("MOVE BACK biz-rtx4080: PC m1 blocks outbound port 7048", self.events())
        self.clock[0] += 120                                    # the same line again doesn't give back another
        self.x.round()
        self.assertEqual(g["reallocs"], 0)

    def blocked_on_kryptex(self, works=True, all_shut=False):
        """A Kryptex box on m1 that found Kryptex's port blocked; `works`: another box's work reached Kryptex lately;
        `all_shut`: portquiz.net:443 was shut too."""
        if works:
            self.group(kx=True)["kx_share"] = self.clock[0]
        g = self.group(kx=True)
        self.step(g, 1, "m1")
        g["blocked"].append("m1")
        g["blocked_port"] = {"m1": 7048}
        if all_shut:
            g["blocked_all"] = ["m1"]
        self.step(g, 1, "m1")
        return g

    def test_a_kryptex_box_leaves_a_pc_blocking_kryptexs_port_and_lists_it_for_kryptex_boxes_only(self):
        g = self.blocked_on_kryptex()
        self.assertEqual((g["reallocs"], g["port_moves"]), (0, 1))     # moved, without using one of its 3
        self.assertTrue(g["kx"])                                          # a PC problem: it stays on Kryptex
        self.assertEqual(self.x.st["bad_pcs"]["m1"]["ports"], [7048])
        hm = self.group()                                                 # a HeroMiners box checks 1200: m1 may suit it
        self.step(hm, 1, "m1")
        self.assertEqual(hm["machine"], "m1")
        kb = self.group(kx=True)                                          # another Kryptex box doesn't take it
        self.step(kb, 1, "m1")
        self.assertIsNone(kb["machine"])
        self.assertEqual(kb["reallocs"], 0)

    def test_a_pc_that_blocks_both_ports_stays_listed_for_both(self):
        # On 19 October e8c084ab blocked 1200 for a HeroMiners box, then 7048 for a Kryptex box.
        self.x.st["bad_pcs"] = {"m1": {"t": self.clock[0], "group": "biz-rtx3060", "why": "PC blocks outbound port 1200",
                                       "ports": [1200]}}
        self.blocked_on_kryptex()
        self.assertEqual(self.x.st["bad_pcs"]["m1"]["ports"], [1200, 7048])
        self.assertEqual(self.x.st["bad_pcs"]["m1"]["why"], "PC blocks outbound ports 1200 and 7048")
        for kx in (False, True):
            g = self.group(kx=kx)
            self.step(g, 1, "m1")
            self.assertIsNone(g["machine"])                               # neither pool's boxes take it

    def test_a_pc_bad_for_every_box_isnt_narrowed_to_a_port(self):
        self.x.st["bad_pcs"] = {"m1": {"t": self.clock[0], "group": "biz-rtx3060", "why": "no mining reading"}}
        g = self.group(kx=True)
        self.step(g, 1, "m1")                                             # moved off at once, as before
        self.assertIsNone(g["machine"])
        # A box that still runs on it (the list was written after it got the PC) and finds a port blocked
        # leaves the entry as it was.
        h = self.group()
        h.update(has_pc=True, machine="m1", pc_since=self.clock[0], instance="inst-m1", blocked=["m1"],
                 blocked_port={"m1": 1200})
        self.step(h, 1, "m1")
        self.assertEqual(self.x.st["bad_pcs"]["m1"]["why"], "no mining reading")
        self.assertIsNone(w.W.bad_ports(self.x.st["bad_pcs"]["m1"]))

    def test_a_kryptex_box_keeps_a_pc_that_blocks_only_1200(self):
        self.x.st["bad_pcs"] = {"m1": {"t": self.clock[0], "group": "biz-rtx3060", "why": "PC blocks outbound port 1200",
                                       "port": 1200}}
        kb = self.group(kx=True)
        self.step(kb, 1, "m1")
        self.assertEqual(kb["machine"], "m1")
        hm = self.group()
        self.step(hm, 1, "m1")                                            # a HeroMiners box still leaves it
        self.assertIsNone(hm["machine"])

    def test_kryptexs_port_unreachable_with_no_proof_kryptex_works_is_a_kryptex_failure(self):
        self.http.on("PATCH", "/containers/", (200, {}))
        self.http.on("POST", "/reallocate", (202, {}))
        g = self.blocked_on_kryptex(works=False)
        self.assertFalse(g["kx"])                                         # back to HeroMiners, as a box with no shares
        self.assertEqual(self.x.st["kx_fails"], 1)
        self.assertNotIn("m1", self.x.st.get("bad_pcs", {}))              # the PC isn't blamed
        self.assertNotIn("--pool", w.cmd_for("biz-rtx4080", "prl1abc", "v0.6.0"))
        self.assertNotIn("--pool", w.cmd_for("biz-rtx4080", "prl1abc", "v0.6.0", XMR))

    def test_a_pc_that_reaches_nothing_outside_isnt_a_kryptex_failure(self):
        # 13 November: 9070xt-90 and -91 both got PC 51a4b5c2, which had portquiz.net:443 shut too, at night with no
        # Salad box mining; the two stopped the Kryptex test for every box.
        g = self.blocked_on_kryptex(works=False, all_shut=True)
        self.assertTrue(g["kx"])                                          # a PC problem: it stays on Kryptex
        self.assertEqual(self.x.st.get("kx_fails", 0), 0)
        self.assertIn("m1", self.x.st["bad_pcs"])

    def test_the_round_notes_a_pc_that_reaches_nothing_outside(self):
        self.config_file()
        g = self.group(kx=True)
        self.http.on("GET", "/containers/biz-rtx4080", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": "m1", "state": "running"}]}))
        line = ("[run] FAIL: outbound port 7048 blocked; prl-us.kryptex.network:8048 shut portquiz.net:7048 shut "
                "portquiz.net:443 shut")
        items = [{"text_log": line, "time": "2027-01-15T08:01:00Z",
                  "resource": {"labels": {"container_group_name": "biz-rtx4080", "machine_id": "m1"}}}]
        self.http.on("POST", "/log-entries", (200, {"items": items}))
        self.clock[0] += 120
        self.x.round()
        self.assertEqual(g["blocked_all"], ["m1"])

    def test_a_kryptex_box_gets_at_least_the_release_with_pool(self):
        self.x.cfg.update(box_ver="v0.5.13", xmr_ver="v0.6.0", xmr_wallet=XMR, xmr_groups=["*"])
        cmd = self.x.box("biz-rtx4080", True, True)[1][2]
        self.assertIn(f"--pool prl-us.kryptex.network:7048 --xmr-address {XMR}", cmd)
        self.assertIn("VER=v0.6.1;", cmd)
        self.assertNotIn("--pool", self.x.box("biz-rtx4080", True, False)[1][2])
        self.assertEqual(self.x.box("biz-rtx4080", False, True)[0], "v0.6.1")
        self.assertEqual(self.x.box("biz-rtx4080", True, True)[0], "v0.6.1")
        self.assertEqual(self.x.box("biz-rtx4080", True, False)[0], "v0.6.0")
        self.assertEqual(self.x.box("biz-rtx4080", False, False)[0], "v0.5.13")
        self.assertIn("VER=v0.6.1;", self.x.box("biz-rtx4080", False, True)[1][2])
        self.x.cfg["box_ver"] = "v0.6.2"
        self.assertEqual(self.x.box("biz-rtx4080", True, True)[0], "v0.6.2")   # never lowered

    def test_turning_monero_on_or_off_keeps_a_kryptex_box_on_kryptex(self):
        g = self.mining("m1", 300)
        g.update(kx=True, ver="v0.6.1", xmr=False)
        self.x.cfg.update(xmr_wallet=XMR, xmr_groups=["*"])
        self.x.xmr_sync([g], self.clock[0])
        cmd = self.commands()[-1]
        self.assertIn(f"--pool prl-us.kryptex.network:7048 --xmr-address {XMR}", cmd)
        self.assertIn("VER=v0.6.1;", cmd)
        self.assertEqual(g["ver"], "v0.6.1")
        self.x.cfg.update(xmr_wallet="", xmr_groups=[])
        g["xmr_try"] = 0
        self.clock[0] += 3600
        self.x.xmr_sync([g], self.clock[0])
        cmd = self.commands()[-1]
        self.assertIn("--pool prl-us.kryptex.network:7048", cmd)
        self.assertNotIn("--xmr-address", cmd)

    def test_new_groups_start_on_kryptex_while_fewer_than_the_count_are(self):
        self.x.cfg["kryptex_groups"] = 2
        a, b, c = (Base.group(self) for _ in range(3))
        self.assertEqual([g["kx"] for g in (a, b, c)], [True, True, False])
        self.assertEqual((a["kx_since"], c["kx_since"]), (a["created"], None))
        posts = [p[2]["container"]["command"][2] for p in self.http.made("POST", "/containers$")]
        self.assertEqual(["--pool" in p for p in posts], [True, True, False])
        self.assertEqual(self.events().count(", Pearl on Kryptex"), 2)   # in their CREATED lines
        a["ended"] = self.clock[0]                          # a is deleted: the next new group takes its place
        self.assertTrue(Base.group(self)["kx"])
        self.x.st["kx_fails"] = 2                           # the test stopped: none until kryptex_token changes
        b["ended"] = self.clock[0]
        self.assertFalse(Base.group(self)["kx"])

    def test_a_box_that_is_mining_is_never_moved_to_kryptex(self):
        a, b = self.mining("m1", 300, ths=150.0), self.mining("m2", 30)
        for _ in range(3):
            self.x.kx_sync([a, b], self.clock[0])
            self.clock[0] += 16 * 60
        self.assertFalse(a["kx"] or b["kx"])
        self.assertFalse(self.http.made("PATCH", "/containers/"))
        self.assertFalse(self.http.made("POST", "/reallocate$"))

    def test_with_kx_in_place_a_mining_box_is_switched_by_its_command_on_its_pc(self):
        self.x.cfg.update(kx_in_place=True, kryptex_groups=2)
        dear, cheap, waiting = self.mining("m1", 300, ths=150.0), self.mining("m2", 30), self.group()
        dear["price"], cheap["price"] = 0.20, 0.05
        t = self.clock[0]
        self.x.kx_sync([dear, cheap, waiting], t)
        self.assertTrue(waiting["kx"] and cheap["kx"])          # the group waiting first, then the cheaper box
        self.assertFalse(dear["kx"])                            # only as many as are missing
        self.assertFalse(self.http.made("POST", "/reallocate$"))   # it keeps its PC
        patch = self.http.made("PATCH", f"/containers/{cheap['name']}$")
        self.assertIn("--pool", patch[0][2]["container"]["command"][2])
        self.assertIn(f"KRYPTEX ON {cheap['name']} (mining on HeroMiners): Pearl on Kryptex; switched by its command; "
                      "it keeps this PC, where Salad usually restarts it that way within minutes", self.events())
        # Its readings count to Kryptex from the switch: until Salad restarts it the PC still mines on HeroMiners.
        self.assertFalse(self.x.on_kx(cheap, "m2", t - 60))
        self.assertTrue(self.x.on_kx(cheap, "m2", t + 60))
        self.assertEqual(cheap["sw_in_place"], t)

    def test_after_a_switch_in_place_the_old_pools_shares_wait_for_the_restart(self):
        self.x.cfg.update(kx_in_place=True, kryptex_groups=1)
        g = self.mining("m2", 30)
        t = self.clock[0]
        self.x.kx_sync([g], t)
        g["_machine"] = None
        hm = lambda m: {"name": f"{g['name']}-g0", "lastShare": int(t + m * 60), "hashrate": 1000}
        self.x.pc_pool(g, None, hm(10))                         # Salad hasn't restarted it yet: no conclusion
        self.assertFalse(g.get("pc_pool"))
        self.assertNotIn("mines Pearl on HeroMiners", self.events())
        self.x.pc_pool(g, None, hm(16))                         # still on HeroMiners 16 min on: it stayed there
        self.assertEqual(g["pc_pool"], {"m2": False})
        self.assertIn(f"WARN {g['name']} mines Pearl on HeroMiners on PC m2", self.events())

    def test_a_group_waiting_for_a_pc_is_switched_by_its_command_the_cheapest_first(self):
        box, dear, cheap = self.mining("m1", 300), self.group(), self.group()
        dear["price"], cheap["price"] = 0.20, 0.10
        self.x.kx_sync([box, dear, cheap], self.clock[0])
        self.assertTrue(cheap["kx"])
        self.assertFalse(dear["kx"] or box["kx"])
        patch = self.http.made("PATCH", "/containers/biz-rtx4080-3$")
        self.assertEqual(len(patch), 1)
        self.assertEqual(list(patch[0][2]["container"]), ["command"])  # resources stay as they are
        self.assertIn("--pool", patch[0][2]["container"]["command"][2])
        self.assertEqual(len(self.http.made("PATCH", "/containers/")), 1)
        self.assertFalse(self.http.made("POST", "/reallocate$"))      # no PC to leave
        self.assertEqual(cheap["kx_since"], self.clock[0])
        self.assertIn("KRYPTEX ON biz-rtx4080-3 (waiting for a PC): Pearl on Kryptex; it starts that way on its "
                      "next PC", self.events())

    def test_only_as_many_waiting_groups_as_are_missing_are_switched(self):
        self.x.cfg["kryptex_groups"] = 5
        kx = [self.group(kx=True) for _ in range(4)]
        waiting = [self.group() for _ in range(3)]
        for i, g in enumerate(waiting):
            g["price"] = 0.10 + i / 100
        self.x.kx_sync(kx + waiting, self.clock[0])
        self.assertEqual([g["kx"] for g in waiting], [True, False, False])   # 4 + 1: the cheapest
        self.assertEqual(len(self.http.made("PATCH", "/containers/")), 1)

    def test_with_none_on_kryptex_the_cheapest_waiting_groups_fill_every_slot_at_once(self):
        self.x.cfg["kryptex_groups"] = 5
        waiting = [self.group() for _ in range(7)]
        for i, g in enumerate(waiting):
            g["price"] = 0.20 - i / 100                   # the last five are the cheapest
        self.x.kx_sync(waiting, self.clock[0])
        self.assertEqual([g["kx"] for g in waiting], [False, False, True, True, True, True, True])
        self.clock[0] += 60
        self.x.kx_sync(waiting, self.clock[0])
        self.assertEqual(len(self.http.made("PATCH", "/containers/")), 5)   # none the round after

    def test_a_group_still_preparing_its_image_is_not_switched(self):
        self.x.cfg["kryptex_groups"] = 4
        gs = [self.group(status=s) for s in ("pending", "failed", "deploying", "stopped")]
        self.x.kx_sync(gs, self.clock[0])
        # Salad refuses an update while the image is prepared; a deploying group is waiting for a PC (rule 2).
        self.assertEqual([g["kx"] for g in gs], [False, False, True, True])

    def test_a_refused_switch_back_by_command_is_tried_again_in_15_minutes(self):
        g = self.group(kx=True)
        g["kx_since"] = self.clock[0] - 3600
        self.x.cfg["kryptex_groups"] = 0
        self.http.on("PATCH", "/containers/", (502, {}))
        for _ in range(15):
            self.x.kx_sync([g], self.clock[0])
            self.clock[0] += 60
        self.assertEqual(len(self.http.made("PATCH", "/containers/")), 1)
        self.x.kx_sync([g], self.clock[0])
        self.assertEqual(len(self.http.made("PATCH", "/containers/")), 2)

    def test_a_refused_update_is_tried_again_in_15_minutes_and_the_next_group_takes_the_slot(self):
        cheap, dear = self.group(), self.group()
        cheap["price"], dear["price"] = 0.05, 0.20
        self.http.on("PATCH", "/containers/biz-rtx4080$", (502, {}))
        self.x.kx_sync([cheap, dear], self.clock[0])
        self.assertFalse(cheap["kx"])
        self.assertTrue(dear["kx"])                       # the slot is filled this round
        self.x.cfg["kryptex_groups"] = 2
        for _ in range(14):
            self.clock[0] += 60
            self.x.kx_sync([cheap, dear], self.clock[0])
        self.assertEqual(len(self.http.made("PATCH", "/containers/biz-rtx4080$")), 1)
        self.assertEqual(self.events().count("WARN Kryptex on for biz-rtx4080 refused"), 1)
        self.clock[0] += 60
        self.x.kx_sync([cheap, dear], self.clock[0])
        self.assertEqual(len(self.http.made("PATCH", "/containers/biz-rtx4080$")), 2)

    def test_a_waiting_group_whose_read_failed_is_not_switched(self):
        g = self.group()
        g["_skip"] = True                                 # it may have a PC by now
        self.x.kx_sync([g], self.clock[0])
        self.assertFalse(g["kx"])
        self.assertFalse(self.http.made("PATCH", "/containers/"))

    def test_a_group_whose_state_salad_did_not_answer_is_left_alone_that_round(self):
        self.config_file()
        box, w = self.mining("m1", 300), self.group()
        box.update(machine="m1", pc_since=self.clock[0] - 300 * 60)
        self.http.on("GET", "/containers/biz-rtx4080(-2)?$", (502, {}))
        self.clock[0] += 60
        self.x.round()                                    # no rule runs on last round's state
        self.assertEqual((box["machine"], box["has_pc"], box["_skip"]), ("m1", True, True))
        self.assertFalse(w["kx"])                         # nor a switch: w may have got a PC
        self.assertFalse(self.http.made("PATCH", "/containers/"))
        self.assertNotIn("NEW PC", self.events())

    def test_a_late_line_from_the_pc_a_group_just_left_counts_to_its_old_pool(self):
        g = self.mining("m0", 300)
        self.x.reallocate(g, "slow")                      # it left m0 and waits for a PC
        self.x.kx_sync([g], self.clock[0])
        self.assertTrue(g["kx"])
        self.assertEqual((g["sw_from"], g["sw_prev"]), ("m0", False))

    def test_a_kryptex_group_keeps_kryptex_when_it_loses_its_pc(self):
        k, box = self.mining("m1", 300), self.mining("m2", 300, ths=150.0)
        k.update(kx=True, kx_since=self.clock[0] - 3600)
        k.update(has_pc=False, machine=None, pc_since=None)     # Salad took its PC back
        for _ in range(4):
            self.clock[0] += 15 * 60
            self.x.kx_sync([k, box], self.clock[0])
        self.assertTrue(k["kx"])                                 # it starts on Kryptex at its next PC
        self.assertFalse(box["kx"])                              # and the box that is mining is left alone
        self.assertFalse(self.http.made("PATCH", "/containers/"))
        self.assertFalse(self.http.made("POST", "/reallocate$"))

    def test_lowering_the_count_switches_groups_back_once_they_have_no_pc(self):
        k, w = self.mining("m1", 300), self.group()
        for g in (k, w):
            g.update(kx=True, kx_since=self.clock[0] - 3600)
        self.x.cfg["kryptex_groups"] = 0
        self.x.kx_sync([k, w], self.clock[0])
        self.assertFalse(w["kx"])                       # waiting for a PC: its command is updated
        self.assertTrue(k["kx"])                        # mining: left on its PC
        self.assertIn("KRYPTEX OFF biz-rtx4080-2 (more Kryptex groups than config asks): Pearl on HeroMiners; "
                      "it starts that way on its next PC", self.events())
        k.update(has_pc=False, machine=None)            # Salad takes its PC back
        self.clock[0] += 60
        self.x.kx_sync([k, w], self.clock[0])
        self.assertFalse(k["kx"])
        self.assertNotIn("--pool", self.commands()[-1])
        self.assertFalse(self.http.made("POST", "/reallocate$"))

    def test_a_kryptex_box_with_no_shares_goes_back_and_its_pc_stays_off_the_bad_list(self):
        g = self.mining("m1", 300)
        g.update(kx=True, kx_since=self.clock[0] - 3600)
        self.x.leave(g, "no share for 25 min on PC m1")
        self.assertFalse(g["kx"])
        self.assertFalse(g["ended"])
        self.assertNotIn("m1", self.x.st.get("bad_pcs", {}))
        self.assertEqual(g["reallocs"], 0)   # not counted toward its 3
        self.assertNotIn("--pool", self.commands()[-1])
        self.assertIn("KRYPTEX OFF biz-rtx4080 (on Kryptex: no share for 25 min on PC m1)", self.events())
        self.assertEqual(self.x.st["kx_fails"], 1)
        # A HeroMiners box leaves its PC as before.
        g.update(has_pc=True, machine="m3", pc_since=self.clock[0], instance="inst-m3")
        self.x.leave(g, "no share for 25 min on PC m3")
        self.assertIn("m3", self.x.st["bad_pcs"])

    def test_two_failures_stop_the_test_until_the_token_changes(self):
        self.x.cfg["kryptex_groups"] = 3
        a, b, c = self.mining("m1", 300), self.mining("m2", 200), self.mining("m3", 100)
        for g in (a, b, c):
            g.update(kx=True, kx_since=self.clock[0] - 3600)
        for g in (a, b):
            self.x.leave(g, "no mining reading 12 min after getting PC")
        self.assertIn("WARN Kryptex test stopped: 2 Kryptex boxes mined no shares", self.events())
        # c is still on Kryptex with a PC, and Kryptex isn't taking the work: it is moved at once.
        self.x.kx_sync([a, b, c], self.clock[0])
        self.assertFalse(c["kx"])
        self.assertTrue(self.http.made("POST", "/instances/inst-m3/reallocate"))
        self.assertIn("KRYPTEX OFF biz-rtx4080-3 (the Kryptex test stopped after 2 boxes mined no shares there)",
                      self.events())
        # While the test is stopped, groups waiting for a PC and new groups stay on HeroMiners.
        self.clock[0] += 16 * 60
        d = Base.group(self)
        self.x.kx_sync([a, b, c, d], self.clock[0])
        self.assertFalse(a["kx"] or b["kx"] or c["kx"] or d["kx"])
        self.x.cfg["kryptex_token"] = 1
        self.assertTrue(Base.group(self)["kx"])

    def test_a_refused_move_leaves_the_box_as_it_was(self):
        g = self.mining("m1", 300)
        g.update(kx=True, kx_since=self.clock[0] - 3600)
        self.x.st["kx_fails"] = 2                       # the test stopped: a Kryptex box with a PC is moved
        self.http.on("POST", "/reallocate$", (500, {}))
        self.x.kx_sync([g], self.clock[0])
        self.assertTrue(g["kx"])
        self.assertEqual((g["machine"], g["has_pc"]), ("m1", True))
        cmds = self.commands()
        self.assertEqual(len(cmds), 2)                  # the HeroMiners command, then the Kryptex one put back
        self.assertNotIn("--pool", cmds[0])
        self.assertIn("--pool", cmds[1])
        self.assertIn("WARN Kryptex off for biz-rtx4080: Salad refused to move it to a new PC", self.events())
        self.assertNotIn("KRYPTEX OFF", self.events())

    def test_an_instance_salad_no_longer_has_counts_as_moved(self):
        g = self.mining("m1", 300)
        g.update(kx=True, kx_since=self.clock[0] - 3600)
        self.x.st["kx_fails"] = 2                       # the test stopped: a box with a PC is moved
        self.http.on("POST", "/reallocate$", (404, {"type": "container_group_instance_not_found"}))
        self.x.kx_sync([g], self.clock[0])
        self.assertFalse(g["kx"])                         # the switch stands: the next instance starts on HeroMiners
        self.assertEqual(len(self.commands()), 1)        # nothing put back
        self.assertIn("KRYPTEX OFF biz-rtx4080", self.events())

    def test_a_failed_switch_back_is_no_strike_and_the_pc_is_left_as_usual(self):
        g = self.mining("m1", 300)
        g.update(kx=True, kx_since=self.clock[0] - 3600)
        self.http.on("PATCH", "/containers/", (503, {}))
        self.x.leave(g, "no share for 25 min on PC m1")
        self.assertEqual(self.x.st.get("kx_fails", 0), 0)
        self.assertIn("m1", self.x.st["bad_pcs"])      # nothing mined there: the PC goes on the list as for any box

    def test_a_group_that_failed_on_kryptex_is_not_switched_again(self):
        a = self.mining("m1", 300)
        a.update(kx=True, kx_since=self.clock[0] - 3600, price=0.01)
        self.x.leave(a, "no share for 25 min on PC m1")
        self.assertFalse(a["kx"])
        self.assertFalse(a["has_pc"])                    # moved, and waiting for its new PC
        b = self.group()
        self.x.kx_sync([a, b], self.clock[0] + 16 * 60)
        self.assertFalse(a["kx"])                        # cheaper, but it failed on Kryptex: b is taken instead
        self.assertTrue(b["kx"])

    def test_a_kryptex_box_that_sends_nothing_while_others_reach_kryptex_has_a_pc_problem(self):
        self.x.cfg["kryptex_groups"] = 2
        g, other = self.mining("m1", 300), self.mining("m2", 300)
        for x in (g, other):
            x.update(kx=True, kx_since=self.clock[0] - 3600)
        other["kx_share"] = self.clock[0] - 600          # Kryptex took other's work 10 min ago
        self.x.leave(g, "no mining reading 12 min after getting PC m1")
        self.assertTrue(g["kx"])                         # still on Kryptex, moved off a bad PC
        self.assertEqual(self.x.st.get("kx_fails", 0), 0)
        self.assertIn("m1", self.x.st["bad_pcs"])
        other["kx_share"] = self.clock[0] - 31 * 60      # nothing reached Kryptex for 30 min: a Kryptex failure
        g.update(has_pc=True, machine="m3", pc_since=self.clock[0] - 720, instance="inst-m3")
        self.x.leave(g, "no mining reading 12 min after getting PC m3")
        self.assertFalse(g["kx"])
        self.assertEqual(self.x.st["kx_fails"], 1)
        self.assertNotIn("m3", self.x.st["bad_pcs"])

    def test_a_kryptex_box_whose_read_failed_keeps_its_slot(self):
        k, h = self.mining("m1", 300), self.group()
        k.update(kx=True, kx_since=self.clock[0] - 3600, _skip=True)   # its instances read failed this round
        self.x.kx_sync([k, h], self.clock[0])
        self.assertTrue(k["kx"])
        self.assertFalse(h["kx"])
        self.assertFalse(self.http.made("PATCH", "/containers/"))

    def test_a_kryptex_box_that_had_shares_and_stops_is_a_pc_problem(self):
        g = self.mining("m1", 300)
        g.update(kx=True, kx_since=self.clock[0] - 3600, kx_share=self.clock[0] - 1800)   # Kryptex took its work
        self.x.leave(g, "no mining reading for 7 min on PC m1")
        self.assertTrue(g["kx"])                         # still a Kryptex box, moved off a bad PC
        self.assertEqual(self.x.st.get("kx_fails", 0), 0)
        self.assertIn("m1", self.x.st["bad_pcs"])

    def test_a_late_herominers_share_is_no_proof_kryptex_works(self):
        self.x.cfg["search"] = False
        g = self.group()
        g.update(kx=True, kx_since=T0 + 300, sw_t=T0 + 300, sw_from="m0", sw_prev=False, created=T0 - 3600,
                 acc={"m0": 10})
        self.http.on("GET", "/containers/biz-rtx4080", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": "m1", "state": "running"}]}))
        # The PC it left sends one more HeroMiners share after the switch.
        items = [{"text_log": "[mining g0] 08:06:00 198.0 TH/s · 11 accepted · 0 rejected · up 4h 3m",
                  "time": "2027-01-15T08:06:00Z",
                  "resource": {"labels": {"container_group_name": "biz-rtx4080", "machine_id": "m0"}}}]
        self.http.on("POST", "/log-entries", (200, {"items": items}))
        self.clock[0] = T0 + 500
        self.x.round()
        self.assertGreater(g["last_share"], g["kx_since"])
        self.assertIsNone(g.get("kx_share"))
        g.update(has_pc=True, machine="m1", pc_since=self.clock[0], instance="inst-m1")
        self.x.leave(g, "no mining reading 10 min after getting PC m1")
        self.assertFalse(g["kx"])                        # a Kryptex failure: back to HeroMiners
        self.assertEqual(self.x.st["kx_fails"], 1)
        self.assertNotIn("m1", self.x.st.get("bad_pcs", {}))

    def test_while_kryptex_cannot_be_read_the_miners_own_counts_stand_in(self):
        self.x.cfg["kryptex_groups"] = 2
        g, other = self.mining("m1", 300), self.mining("m2", 300)
        for x in (g, other):
            x.update(kx=True, kx_since=self.clock[0] - 3600)
        self.x.st["kx_read_t"] = self.clock[0] - 31 * 60   # Kryptex's API unread for 31 min,
        # but other's miner counts accepted shares on Kryptex (mining() gives it a rising count).
        self.x.leave(g, "no mining reading 12 min after getting PC m1")
        self.assertTrue(g["kx"])                             # Kryptex's pool works: a PC problem
        self.assertEqual(self.x.st.get("kx_fails", 0), 0)
        self.assertIn("m1", self.x.st["bad_pcs"])

    def test_an_outage_of_kryptex_s_api_and_pool_is_still_a_kryptex_failure(self):
        self.x.cfg["kryptex_groups"] = 2
        g, other = self.mining("m1", 300), self.mining("m2", 300)
        for x in (g, other):
            x.update(kx=True, kx_since=self.clock[0] - 3600)
        self.x.st["kx_read_t"] = self.clock[0] - 31 * 60
        other["kx_share"] = self.clock[0] - 35 * 60           # Kryptex's count, from before its API went down
        for r in g["readings"] + other["readings"]:
            r[3] = 0                                         # and no miner has counted an accepted share
        self.x.leave(g, "no mining reading 12 min after getting PC m1")
        self.assertFalse(g["kx"])                            # no box's miner counts a share there either
        self.assertEqual(self.x.st["kx_fails"], 1)
        self.assertNotIn("m1", self.x.st.get("bad_pcs", {}))

    def test_a_lone_kryptex_box_s_own_log_shares_stand_in_while_kryptex_cannot_be_read(self):
        g = self.mining("m1", 60)                         # a rising accepted count on m1, an hour on it
        g.update(kx=True, kx_since=self.clock[0] - 3000)
        self.x.st["kx_read_t"] = self.clock[0] - 40 * 60
        self.x.leave(g, "no mining reading for 7 min on PC m1")
        self.assertTrue(g["kx"])                          # it mined on Kryptex: a PC problem
        self.assertEqual(self.x.st.get("kx_fails", 0), 0)
        self.assertIn("m1", self.x.st["bad_pcs"])

    def test_log_shares_count_from_the_moment_kryptex_s_api_stops_answering(self):
        self.x.cfg["kryptex_groups"] = 2
        g, other = self.mining("m1", 300), self.mining("m2", 300)
        for x in (g, other):
            x.update(kx=True, kx_since=self.clock[0] - 3600)
        for r in g["readings"]:
            r[3] = 5
        other["kx_share"] = self.clock[0] - 35 * 60
        self.x.st["kx_read_t"] = self.clock[0]            # read this round: Kryptex's own count decides
        self.assertFalse(self.x.kx_works(g, self.clock[0]))
        self.x.st["kx_read_t"] = self.clock[0] - 3 * 60   # no answer for 3 min: other's log shares since then count
        self.assertTrue(self.x.kx_works(g, self.clock[0]))
        self.x.st["kx_read_t"] = self.clock[0] - 90       # one missed round isn't an outage
        self.assertFalse(self.x.kx_works(g, self.clock[0]))
        self.x.st["kx_read_t"] = self.clock[0] - 3 * 60
        for r in other["readings"]:
            r[0] -= 10 * 60                               # its log shares are from before Kryptex's last answer,
        self.assertFalse(self.x.kx_works(g, self.clock[0]))   # which had no share from it

    def test_the_miner_s_own_count_is_proof_only_on_a_pc_mining_on_kryptex(self):
        g = self.mining("m1", 60)
        g.update(kx=True, kx_since=self.clock[0] - 7200)
        last = g["readings"][-1][0]
        self.assertEqual(self.x.kx_log_proof(g), last)
        g["pc_pool"] = {"m1": False}                      # seen mining on HeroMiners there
        self.assertEqual(self.x.kx_log_proof(g), 0)
        g["pc_pool"] = {}
        g["pc_since"] = self.clock[0] - 4 * 60            # its first 5 minutes there: not yet
        self.assertEqual(self.x.kx_log_proof(g), 0)
        g["machine"] = "m9"                               # once it has left m1, m1's shares count again,
        self.assertEqual(self.x.kx_log_proof(g), last)    # from 5 minutes after its first reading there
        g["readings"] = [r for r in g["readings"] if r[0] >= last - 4 * 60]
        self.assertEqual(self.x.kx_log_proof(g), 0)       # left within 5 minutes: never seen, so no proof
        g["pc_pool"] = {"m1": True}                       # unless seen mining on Kryptex
        self.assertEqual(self.x.kx_log_proof(g), last)

    def test_a_box_that_just_switched_shows_no_hashrate_until_its_new_pool_has_a_row(self):
        self.config_file()
        k, h = self.two_on_pcs()
        k["pool_ths"] = 160.0                             # from HeroMiners, before its switch
        k["readings"] = [[self.clock[0] - n * 60, "m1", 160.0, 10 - n, f"1h {60 - n}m"] for n in range(5, 0, -1)]
        k["last_share"] = self.clock[0] - 60              # mining on Kryptex since its switch
        self.http.on("GET", "herominers", (200, {"workers": [{"name": "biz-rtx4080-2-g0", "hashrate": 33000,
                                                               "lastShare": int(self.clock[0]) - 30}]}))
        self.x.round()                                    # Kryptex has no row for it yet
        self.assertIsNone(k["pool_ths"])
        self.assertAlmostEqual(h["pool_ths"], 33000 * w.UNIT_TH)
        self.x.st["kx_tot"] = {"t": T0, "total": 0.5, "confirmed": 0.3, "unconfirmed": 0.2, "paid": 0.0}
        self.assertIn(f"| ⛏️ PRL{w.NB}Kryptex | 0 TH/s |", shown(self.report()))

    def test_the_kryptex_row_sums_the_boxes_that_mine_there(self):
        k, h = self.group(kx=True), self.group()
        k.update(has_pc=True, machine="m1", pc_pool={"m1": False}, pool_ths=199.0)   # its box mines on HeroMiners
        h.update(has_pc=True, machine="m2", pc_pool={"m2": True}, pool_ths=150.0)    # its box mines on Kryptex
        self.x.st["pool_tot"] = {"t": T0, "paid": 6.0, "balance": 1.0, "unconfirmed": 1.0, "blocks": 20,
                                 "hashes": 0, "ths_1h": 199}
        self.x.st["kx_tot"] = {"t": T0, "total": 0.5, "confirmed": 0.3, "unconfirmed": 0.2, "paid": 0.0}
        self.assertIn(f"| ⛏️ PRL{w.NB}Kryptex | 150 TH/s |", shown(self.report()))

    def test_kryptex_s_workers_read_is_dated_only_when_it_works(self):
        self.config_file()
        g = self.group(kx=True)
        self.http.on("GET", "/containers/biz-rtx4080$", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": []}))
        self.x.st.pop("kx_read_t")
        self.x.round()
        self.assertEqual(self.x.st["kx_read_t"], self.clock[0])
        t0 = self.clock[0]
        self.http.on("GET", "v3/miner/workers", (503, {}))
        self.clock[0] += 60
        self.x.round()
        self.assertEqual(self.x.st["kx_read_t"], t0)

    def test_a_kryptex_box_seen_mining_on_herominers_at_its_pc_counts_there(self):
        g = self.mining("m1", 20)
        g.update(kx=True, kx_since=self.clock[0] - 25 * 60, sw_t=self.clock[0] - 25 * 60)
        t = self.clock[0]
        self.x.pc_pool(g, None, {"lastShare": g["pc_since"] + 4 * 60})   # within 5 min of the PC: not yet
        self.assertNotIn("pc_pool", g)
        self.x.pc_pool(g, None, {"lastShare": t - 60})
        self.assertEqual(g["pc_pool"], {"m1": False})
        self.assertIn("WARN biz-rtx4080 mines Pearl on HeroMiners on PC m1, though its command is for Kryptex: it "
                      "got the PC as its command changed. This PC's readings count to HeroMiners; its next PC starts "
                      "on Kryptex", self.events())
        self.x.pc_pool(g, None, {"lastShare": t})
        self.assertEqual(self.events().count("mines Pearl on HeroMiners on PC m1"), 1)   # said once
        # Its PC failing is no Kryptex failure: the box wasn't on Kryptex.
        self.x.leave(g, "no mining reading for 7 min on PC m1")
        self.assertTrue(g["kx"])
        self.assertEqual(self.x.st.get("kx_fails", 0), 0)
        self.assertIn("m1", self.x.st["bad_pcs"])

    def test_a_herominers_box_seen_mining_on_kryptex_at_its_pc_counts_there(self):
        g = self.mining("m1", 20)
        self.x.pc_pool(g, {"last_share": int(self.clock[0] - 60) * 1000}, None)
        self.assertEqual(g["pc_pool"], {"m1": True})
        self.assertIn("WARN biz-rtx4080 mines Pearl on Kryptex on PC m1, though its command is for HeroMiners",
                      self.events())

    def two_on_pcs(self):
        """A Kryptex group on m1 and a HeroMiners group on m2, both an hour on their PCs, for whole rounds."""
        k, h = self.group(kx=True), self.group()
        for g, m in ((k, "m1"), (h, "m2")):
            g.update(has_pc=True, had_pc=True, machine=m, pc_since=self.clock[0] - 3600, created=self.clock[0] - 7200)
            self.http.on("GET", f"/containers/{g['name']}/instances",
                         (200, {"instances": [{"id": "i-" + m, "machine_id": m, "state": "running"}]}))
        self.http.on("GET", "/containers/biz-rtx4080(-2)?$", (200, {"current_state": {"status": "running"}}))
        return k, h

    def test_a_round_sees_which_pool_a_box_mines_on(self):
        self.config_file()
        k, h = self.two_on_pcs()
        self.http.on("GET", "v3/miner/workers", (200, {"results": [
            {"worker": "biz-rtx4080-2-g0", "avg_hashrate_30m": "199000000000000", "last_share": int(self.clock[0]) - 60}]}))
        self.x.round()
        self.assertEqual(h["pc_pool"], {"m2": True})         # its Kryptex row: the box on m2 mines there
        self.assertNotIn("pc_pool", k)
        self.assertEqual(h["kx_share"], self.clock[0] - 60)  # a HeroMiners group's Kryptex share is proof too
        self.assertIn("WARN biz-rtx4080-2 mines Pearl on Kryptex on PC m2", self.events())

    def test_kryptex_is_read_for_a_switched_group_with_none_on_kryptex(self):
        self.config_file(kryptex_groups=0)
        k, h = self.two_on_pcs()
        k["ended"] = self.clock[0]                           # no group on Kryptex
        h.update(sw_t=self.clock[0] - 3600, sw_from="m0", sw_prev=True)   # switched off an hour ago
        self.http.on("GET", "v3/miner/workers", (200, {"results": [
            {"worker": "biz-rtx4080-2-g0", "avg_hashrate_30m": "199000000000000", "last_share": int(self.clock[0]) - 60}]}))
        self.x.round()
        self.assertTrue(self.http.made("GET", "v3/miner/workers"))
        self.assertEqual(h["pc_pool"], {"m2": True})
        # Two hours after the switch the workers are still read: its box on m2 mines on Kryptex.
        self.clock[0] += 3600 + 60
        n = len(self.http.made("GET", "v3/miner/workers"))
        self.x.round()
        self.assertEqual(len(self.http.made("GET", "v3/miner/workers")), n + 1)
        # Once it is on a PC mining on HeroMiners, they aren't.
        h["pc_pool"] = {}
        self.clock[0] += 60
        self.x.round()
        self.assertEqual(len(self.http.made("GET", "v3/miner/workers")), n + 1)

    def test_a_box_seen_on_herominers_takes_its_last_share_from_there(self):
        self.config_file()
        k, h = self.two_on_pcs()
        k["pc_pool"], k["last_share"] = {"m1": False}, self.clock[0] - 900
        self.http.on("GET", "herominers", (200, {"workers": [{"name": "biz-rtx4080-g0", "hashrate": 199,
                                                               "lastShare": int(self.clock[0]) - 30}]}))
        self.x.round()
        self.assertEqual(k["last_share"], self.clock[0] - 30)

    def test_a_new_box_on_a_pc_seen_before_starts_unseen(self):
        g = self.mining("m1", 300)
        g.update(kx=True, machine=None, has_pc=False, pc_pool={"m1": False})
        self.step(g, 1, "m1")                                # Salad hands it m1 again: a new box there
        self.assertEqual(g["pc_pool"], {})
        self.assertTrue(self.x.on_kx(g, "m1", self.clock[0]))

    def test_a_stopped_test_leaves_a_box_already_on_herominers_on_its_pc(self):
        g = self.mining("m1", 300)
        g.update(kx=True, kx_since=self.clock[0] - 3600, pc_pool={"m1": False})
        self.x.st["kx_fails"] = 2
        self.x.kx_sync([g], self.clock[0])
        self.assertFalse(g["kx"])
        self.assertFalse(self.http.made("POST", "/reallocate$"))
        self.assertIn("KRYPTEX OFF biz-rtx4080 (the Kryptex test stopped after 2 boxes mined no shares there): Pearl "
                      "on HeroMiners; it mines that way on this PC already", self.events())
        self.assertEqual((g["sw_from"], g["sw_prev"]), ("m1", False))   # m1's box mined on HeroMiners all along
        g.update(machine=None, has_pc=False)              # Salad takes m1 back, and hands it back later
        self.step(g, 1, "m1")
        self.assertIsNone(g["sw_from"])                   # the new box there runs the group's command
        self.assertFalse(self.x.on_kx(g, "m1", self.clock[0]))

    def test_the_hashrate_check_counts_a_box_seen_on_herominers(self):
        a, k = self.group(), self.group()
        t = self.clock[0]
        self.x.st["created"], self.x.st["kx_any_t"] = t - 7200, t - 5 * 3600
        a["readings"] = [[t - n * 60, "m0", 200.0, 1, "1h"] for n in range(60)]
        k.update(kx=True, pc_pool={"m1": False}, readings=[[t - n * 60, "m1", 199.0, 1, "1h"] for n in range(60)])
        self.x.st["pool_tot"] = {"t": t, "paid": 0, "balance": 0, "unconfirmed": 0, "blocks": 0, "hashes": 0,
                                 "ths_1h": 399.0}
        self.x.critic(t)
        self.assertNotIn("DRIFT hashrate", self.events())

    def test_the_ledger_follows_salad_back_to_herominers(self):
        self.config_file()
        g = self.group(kx=True)
        g.update(kx_since=self.clock[0] - 3600, kx_share=self.clock[0] - 600)
        box = "apt-get ...; curl -fsSL x | sed > /root/box.sh; bash /root/box.sh"
        self.http.on("GET", "/containers/biz-rtx4080$", (200, {"current_state": {"status": "running"},
                                                              "container": {"command": ["/bin/sh", "-c", box]}}))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": "m1", "state": "running"}]}))
        self.clock[0] += 60
        self.x.round()
        self.assertFalse(g["kx"])
        self.assertIsNone(g["kx_since"])
        self.assertEqual(g["kx_share"], self.clock[0] - 660)   # its Kryptex shares stay proof
        self.assertTrue(g["sw_prev"])                           # the PC it's on stays booked to Kryptex
        self.assertIn("WARN biz-rtx4080: Salad has the HeroMiners command for it, though the ledger said Kryptex",
                      self.events())

    def test_following_salad_keeps_what_the_pc_it_left_or_is_on_was_booked_to(self):
        g = self.group()
        g.update(left=["m0"])                                 # waiting, just left m0
        on = {"container": {"command": ["/bin/sh", "-c", "bash /root/box.sh --pool prl-us.kryptex.network:7048"]}}
        self.x.kx_follow(g, on, self.clock[0])
        self.assertEqual((g["sw_from"], g["sw_prev"]), ("m0", False))
        # A switch off whose move Salad refused and whose put-back timed out but went through: the box on m1 kept
        # its Kryptex command, and stays booked there when the ledger follows Salad.
        h = self.mining("m1", 300)
        h.update(kx=False, sw_t=self.clock[0] - 300, sw_from="m1", sw_prev=True)
        self.x.kx_follow(h, on, self.clock[0])
        self.assertTrue(h["kx"])
        self.assertTrue(self.x.on_kx(h, "m1", self.clock[0]))

    def test_readings_from_a_pc_seen_on_herominers_count_there(self):
        self.config_file()
        g = self.group()
        g.update(kx=True, kx_since=T0, created=T0 - 3600, pc_pool={"m1": False})
        self.http.on("GET", "/containers/biz-rtx4080", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": "m1", "state": "running"}]}))
        items = [{"text_log": "[mining g0] 08:06:00 198.0 TH/s · 2 accepted · 0 rejected · up 4h 3m",
                  "time": "2027-01-15T08:06:00Z",
                  "resource": {"labels": {"container_group_name": "biz-rtx4080", "machine_id": "m1"}}}]
        self.http.on("POST", "/log-entries", (200, {"items": items}))
        self.clock[0] = T0 + 500
        self.x.round()
        self.assertGreater(g["prl"], 0)
        self.assertEqual(g.get("prl_kx", 0.0), 0.0)
        self.assertEqual(self.x.kx_log_proof(g), 0)        # its shares went to HeroMiners

    def test_only_kryptex_s_own_count_proves_it_takes_a_box_s_work(self):
        self.config_file()
        g = self.group()
        g.update(kx=True, kx_since=T0, created=T0 - 3600)
        self.http.on("GET", "/containers/biz-rtx4080", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": "m1", "state": "running"}]}))
        items = [{"text_log": "[mining g0] 08:06:00 198.0 TH/s · 2 accepted · 0 rejected · up 4h 3m",
                  "time": "2027-01-15T08:06:00Z",
                  "resource": {"labels": {"container_group_name": "biz-rtx4080", "machine_id": "m1"}}}]
        self.http.on("POST", "/log-entries", (200, {"items": items}))
        self.clock[0] = T0 + 500
        self.x.round()
        self.assertGreater(g.get("prl_kx", 0.0), 0)       # booked to Kryptex, as its command says
        self.assertIsNone(g.get("kx_share"))
        self.http.on("GET", "v3/miner/workers", (200, {"results": [
            {"worker": "biz-rtx4080-g0", "avg_hashrate_30m": "198000000000000", "last_share": int(T0) + 520}]}))
        self.clock[0] += 60
        self.x.round()
        self.assertEqual(g["kx_share"], T0 + 520)

    def test_a_release_update_keeps_a_kryptex_box_on_kryptex(self):
        g = self.group(kx=True)
        self.http.on("PATCH", "/containers/", (200, {}))
        self.x.cfg["box_ver"] = "v0.6.7"
        self.x.ver_sync([g], self.clock[0])
        cmd = self.http.made("PATCH", "/containers/")[-1][2]["container"]["command"][2]
        self.assertIn("--pool prl-us.kryptex.network:7048", cmd)
        self.assertEqual(w.cmd_ver(cmd), "v0.6.7")
        self.assertEqual(w.cmd_ver(w.cmd_for("biz-rtx4080", "prl1abc", "v0.5.13")), "v0.5.13")   # box.sh's own

    def test_the_ledger_follows_the_command_salad_has(self):
        self.config_file()
        g = self.group()
        box = "apt-get ...; curl -fsSL x | sed > /root/box.sh; bash /root/box.sh"
        cmd = {"current_state": {"status": "running"},
               "container": {"command": ["/bin/sh", "-c", box.replace(
                   "sed", "sed -e 's/^VER=v0.5.13;/VER=v0.6.1;/' -e '--pool prl-us.kryptex.network:7048'")]}}
        self.http.on("GET", "/containers/biz-rtx4080$", (200, cmd))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": "m1", "state": "running"}]}))
        g["sw_t"] = self.clock[0]                          # just switched: Salad may not show it yet
        self.clock[0] += 60
        self.x.round()
        self.assertFalse(g["kx"])
        self.clock[0] += 61
        self.x.round()                                     # an update that timed out went through
        self.assertTrue(g["kx"])
        self.assertEqual(g["kx_since"], self.clock[0])
        self.assertEqual((g["sw_from"], g["sw_prev"]), ("m1", False))   # the box on m1 started on HeroMiners
        self.assertEqual(g["ver"], "v0.6.1")                            # and the release Salad has
        self.assertIn("WARN biz-rtx4080: Salad has the Kryptex command for it, though the ledger said HeroMiners",
                      self.events())
        self.assertFalse(self.http.made("PATCH", "/containers/"))   # one on Kryptex: nothing else switched

    def test_without_a_box_on_kryptex_only_the_totals_are_read_every_5_minutes(self):
        self.x.cfg["wallet"] = os.environ["PRL_WALLET"]
        self.http.on("GET", "v1/miner/balance", (503, {}))
        for _ in range(7):
            self.x.kx_pool(workers=False)
            self.clock[0] += 60
        self.assertFalse(self.http.made("GET", "v3/miner/workers"))
        self.assertEqual(len(self.http.made("GET", "v1/miner/balance")), 2)   # 08:00 and 08:05, though both failed

    def test_if_salad_refuses_the_move_and_the_put_back_the_ledger_follows_salad(self):
        g = self.mining("m1", 300)
        g.update(kx=True, kx_since=self.clock[0] - 3600)
        self.x.st["kx_fails"] = 2
        self.http.on("POST", "/reallocate$", (500, {}))
        self.http.on("PATCH", "/containers/", lambda b: (503, {}) if "--pool" in b["container"]["command"][2] else (200, {}))
        self.x.kx_sync([g], self.clock[0])
        self.assertFalse(g["kx"])                        # Salad has the HeroMiners command: the next PC starts on it
        self.assertEqual((g["machine"], g["sw_from"], g["sw_prev"]), ("m1", "m1", True))   # this PC stays Kryptex
        self.assertIn("refused to move it and to put its command back (HTTP 503)", self.events())

    def test_a_refused_switch_back_waits_15_minutes(self):
        g = self.mining("m1", 300)
        g.update(kx=True, kx_since=self.clock[0] - 3600)
        self.x.st["kx_fails"] = 2
        self.http.on("POST", "/reallocate$", (409, {}))
        for _ in range(5):
            self.x.kx_sync([g], self.clock[0])
            self.clock[0] += 60
        self.assertEqual(len(self.http.made("POST", "/reallocate$")), 1)
        self.clock[0] += 11 * 60
        self.x.kx_sync([g], self.clock[0])
        self.assertEqual(len(self.http.made("POST", "/reallocate$")), 2)

    def test_a_box_that_changed_pc_this_round_waits_a_round(self):
        g = self.mining("m1", 300)
        g.update(kx=True, kx_since=self.clock[0] - 3600)
        self.x.st["kx_fails"] = 2
        g["_machine"] = "m5"                             # Salad moved it; rules() hasn't seen the new PC yet
        self.x.kx_sync([g], self.clock[0])
        self.assertTrue(g["kx"])
        self.assertFalse(self.http.made("PATCH", "/containers/"))

    def test_a_late_reading_after_a_switch_back_counts_as_kryptex(self):
        self.x.cfg["search"] = False
        g = self.group()
        g.update(kx=False, sw_t=T0 + 300, sw_from="m0", sw_prev=True, created=T0 - 3600)
        self.http.on("GET", "/containers/biz-rtx4080", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": "m1", "state": "running"}]}))
        items = [{"text_log": "[mining g0] 08:06:00 198.0 TH/s · 2 accepted · 0 rejected · up 4h 3m",
                  "time": "2027-01-15T08:06:00Z",
                  "resource": {"labels": {"container_group_name": "biz-rtx4080", "machine_id": "m0"}}}]
        self.http.on("POST", "/log-entries", (200, {"items": items}))
        self.clock[0] = T0 + 500
        self.x.round()
        self.assertAlmostEqual(g["prl_kx"], 198 / 60 * USD_TH_HR / PRICE)

    def test_kryptex_totals_are_still_read_after_the_last_box_leaves(self):
        g = self.group()
        g.update(kx=False, prl=1.0, prl_kx=0.5)
        self.x.cfg["search"] = False
        self.http.on("GET", "/containers/biz-rtx4080", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": []}))
        self.x.round()
        self.assertTrue(self.http.made("GET", "v1/miner/balance"))

    def test_the_hashrate_check_waits_an_hour_after_a_switch(self):
        g = self.group()
        t = self.clock[0]
        self.x.st["created"] = t - 7200
        g["readings"] = [[t - k * 60, "m1", 100.0, 1, "1h"] for k in range(60)]
        self.x.st["pool_tot"] = {"t": t, "paid": 0, "balance": 0, "unconfirmed": 0, "blocks": 0, "hashes": 0,
                                 "ths_1h": 200.0}
        self.x.st["kx_any_t"] = t - 600
        self.x.critic(t)
        self.assertNotIn("DRIFT hashrate", self.events())
        self.x.st["kx_any_t"], self.x.st["critic_hour"] = t - 4000, None
        self.x.critic(t)
        self.assertIn("DRIFT hashrate", self.events())

    def test_kryptex_workers_and_totals_are_read(self):
        wl = os.environ["PRL_WALLET"]
        self.http.on("GET", f"v3/miner/workers/{wl}", (200, {"results": [
            {"worker": "biz-rtx4080-g0", "valid": 12, "avg_hashrate_30m": "200000000000000.5", "last_share": int(T0)}]}))
        self.http.on("GET", f"v1/miner/balance/{wl}", (200, {"total": 0.6, "confirmed": 0.4, "unconfirmed": 0.2}))
        self.http.on("GET", f"v1/miner/payouts/{wl}", (200, {"results": [{"received": 1.5}, {"received": 1.0}]}))
        ws = self.x.kx_pool()
        self.assertEqual(ws["biz-rtx4080-g0"]["valid"], 12)
        kt = self.x.st["kx_tot"]
        self.assertEqual((kt["total"], kt["confirmed"], kt["unconfirmed"], kt["paid"]), (0.6, 0.4, 0.2, 2.5))
        self.clock[0] += 60
        self.x.kx_pool()
        self.assertEqual(len(self.http.made("GET", "v1/miner/balance")), 1)  # totals at most every 5 minutes
        self.assertEqual(len(self.http.made("GET", "v3/miner/workers")), 2)

    def test_a_worker_that_isnt_ours_leaves_kryptex_s_ratio_where_it_was(self):
        # The founder's dev4090 mined to the same wallet from 4 November: its PRL lands in the totals but not in our
        # boxes' estimate, so the ratio stays at its last value instead of rising with it.
        wl = os.environ["PRL_WALLET"]
        live = self.group()
        live["prl_kx"] = 10.0
        self.x.st["kx_tot"] = {"t": T0, "total": 2.0, "confirmed": 2.0, "unconfirmed": 0, "paid": 7.7, "prl_kx": 10.0}
        self.assertAlmostEqual(self.x.kx_ratio(), 0.97)
        self.http.on("GET", f"v3/miner/workers/{wl}", (200, {"results": [{"worker": "biz-rtx4080-g0", "valid": 3}]}))
        self.x.kx_pool()
        self.assertNotIn("kx_foreign", self.x.st)          # only our boxes: nothing noted
        self.http.on("GET", f"v3/miner/workers/{wl}", (200, {"results": [
            {"worker": w_, "valid": 3} for w_ in ("biz-rtx4090-g1", "clore-2433408-g0", "vast-60432572-g1")]}))
        self.x.kx_pool()
        self.assertNotIn("kx_foreign", self.x.st)          # our Clore and Vast boxes and a second card are ours too
        self.http.on("GET", f"v3/miner/workers/{wl}", (200, {"results": [
            {"worker": "biz-rtx4080-g0", "valid": 3}, {"worker": "dev4090", "valid": 6}]}))
        self.x.kx_pool()
        self.assertEqual(self.x.st["kx_foreign"]["workers"], ["dev4090"])
        self.assertIn("NOTE Kryptex worker dev4090 isn't one of our boxes", self.events())
        self.assertIn("stays at 0.970", self.events())
        self.x.st["kx_tot"].update(total=8.0)              # dev4090's PRL credited: 15.7 for our 10
        self.assertAlmostEqual(self.x.kx_ratio(), 0.97)
        self.http.on("GET", f"v3/miner/workers/{wl}", (200, {"results": [{"worker": "biz-rtx4080-g0", "valid": 3}]}))
        self.x.kx_pool()                                   # gone from the list, its PRL still in the totals
        self.assertAlmostEqual(self.x.kx_ratio(), 0.97)
        self.assertEqual(self.events().count("NOTE Kryptex worker"), 1)

    def test_every_page_of_kryptexs_payouts_is_counted(self):
        # Kryptex lists 15 payouts a page, newest first. Summing only the first page made the paid total drop
        # as old payouts left it (16.677, then 16.655 after a payout, of 23.452 paid on 22 October).
        wl = os.environ["PRL_WALLET"]
        self.http.on("GET", f"v1/miner/balance/{wl}", (200, {"total": 0.5, "confirmed": 0.3, "unconfirmed": 0.2}))
        self.http.on("GET", f"v1/miner/payouts/{wl}$", (200, {"count": 17, "next": f"https://x/?page=2",
                                                             "results": [{"received": 1.0}] * 15}))
        self.http.on("GET", rf"v1/miner/payouts/{wl}\?page=2$", (200, {"count": 17, "next": None,
                                                                      "results": [{"received": 0.5}] * 2}))
        self.x.kx_pool()
        self.assertAlmostEqual(self.x.st["kx_tot"]["paid"], 16.0)
        # Our own API base with ?page=N, not the "next" link, which names another host; nothing past the last page.
        self.assertEqual([c[1].split("/payouts/")[1] for c in self.http.made("GET", "v1/miner/payouts")],
                         [wl, f"{wl}?page=2"])
        self.assertTrue(all(c[1].startswith(w.KX_API) for c in self.http.made("GET", "v1/miner/payouts")))
        # A page that fails leaves the last totals as they were, rather than a sum short of some payouts.
        self.http.on("GET", rf"v1/miner/payouts/{wl}\?page=2$", (502, None))
        self.http.on("GET", f"v1/miner/balance/{wl}", (200, {"total": 9.0, "confirmed": 9.0, "unconfirmed": 0}))
        self.clock[0] += 300
        self.x.kx_pool()
        self.assertEqual((self.x.st["kx_tot"]["paid"], self.x.st["kx_tot"]["total"]), (16.0, 0.5))
        self.assertEqual(w.kx_paid(w.KX_API, wl, most=1), None)  # more pages than it reads: no total

    def test_each_pool_has_its_own_credit_ratio_and_a_switched_box_is_split(self):
        kg, hg = self.group(), self.group()
        kg.update(kx=True, prl=6.0, prl_kx=4.0)   # 2 PRL mined on HeroMiners before the switch, 4 on Kryptex
        hg["prl"] = 8.0
        self.x.st["pool_tot"] = {"t": T0, "paid": 6.0, "balance": 1.0, "unconfirmed": 1.0, "blocks": 20,
                                 "hashes": 0, "ths_1h": 0}
        self.assertAlmostEqual(self.x.credit_ratio(), 0.8)  # 8 credited for HeroMiners' 10, not for all 14
        self.assertAlmostEqual(self.x.kx_ratio(), 0.94)     # nothing read from Kryptex yet: what it was measured to pay
        self.x.st["kx_tot"] = {"t": T0, "total": 1.76, "confirmed": 1.0, "unconfirmed": 0.76, "paid": 2.0}
        self.assertAlmostEqual(self.x.kx_ratio(), 0.94)
        self.assertAlmostEqual(self.x.ratio(kg), 0.94)
        self.assertAlmostEqual(self.x.ratio(hg), 0.8)
        self.assertAlmostEqual(self.x.credited(kg), 2 * 0.8 + 4 * 0.94)

    def test_prl_mined_while_on_kryptex_is_counted_apart(self):
        self.x.cfg["search"] = False
        g = self.group()
        g.update(kx=True, kx_since=T0, created=T0 - 3600)
        self.http.on("GET", "/containers/biz-rtx4080", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": "m1", "state": "running"}]}))
        items = [{"text_log": "[mining g0] 08:06:00 198.0 TH/s · 2 accepted · 0 rejected · up 0h 1m",
                  "time": "2027-01-15T08:06:00Z",
                  "resource": {"labels": {"container_group_name": "biz-rtx4080", "machine_id": "m1"}}}]
        self.http.on("POST", "/log-entries", (200, {"items": items}))
        self.clock[0] = T0 + 500
        self.x.round()
        self.assertAlmostEqual(g["prl_kx"], 198 / 60 * USD_TH_HR / PRICE)
        self.assertAlmostEqual(g["prl"], g["prl_kx"])

    def test_a_late_reading_from_the_pc_a_box_left_counts_as_herominers(self):
        self.x.cfg["search"] = False
        g = self.group()
        g.update(kx=True, kx_since=T0 + 300, sw_t=T0 + 300, sw_from="m0", sw_prev=False, created=T0 - 3600)
        self.http.on("GET", "/containers/biz-rtx4080", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": "m1", "state": "running"}]}))
        line = lambda tm, mach, up: {"text_log": f"[mining g0] {tm[11:19]} 198.0 TH/s · 2 accepted · 0 rejected · up {up}",
                                     "time": tm, "resource": {"labels": {"container_group_name": "biz-rtx4080",
                                                                         "machine_id": mach}}}
        # The switch was at 08:05. 08:04: the old PC, before it; 08:06: the old PC again, a late line after it;
        # 08:07: the new PC.
        items = [line("2027-01-15T08:04:00Z", "m0", "4h 1m"), line("2027-01-15T08:06:00Z", "m0", "4h 3m"),
                 line("2027-01-15T08:07:00Z", "m1", "0h 1m")]
        self.http.on("POST", "/log-entries", (200, {"items": items}))
        self.clock[0] = T0 + 500
        self.x.round()
        one = 198 / 60 * USD_TH_HR / PRICE
        self.assertAlmostEqual(g["prl"], 3 * one)
        self.assertAlmostEqual(g["prl_kx"], one)   # only the new PC's reading

    def test_each_kryptex_boxs_shares_are_read_from_its_chart(self):
        g, h = self.group(kx=True), self.group()
        share = USD_TH_HR / PRICE * 2 ** 32 / 3.6e15 * 2 ** 21                         # PRL the network pays for one share
        t0 = int(g["created"]) * 1000
        chart = [{"timestamp": t0, "valid": 3}, {"timestamp": t0 + 600000, "valid": 2}, {"timestamp": t0 + 1200000, "valid": 0}]
        self.http.on("GET", f"/v1/miner/chart/.*/{g['name']}-g0", lambda body: (200, chart))
        t = self.clock[0]
        self.x.kx_count([g, h], t)
        self.assertEqual(len(self.http.made("GET", "/miner/chart/")), 1)   # not for the box on HeroMiners
        self.assertEqual(g["kx_shares"], 5)
        self.assertAlmostEqual(g["kx_gross"], 5 * share)
        self.x.kx_count([g, h], t + 4 * 60)                                  # at most every 5 minutes
        self.assertEqual(len(self.http.made("GET", "/miner/chart/")), 1)
        # The bucket still filling gets 2 more shares, and a new one starts, while the network pays twice as much:
        # each bucket keeps the pay of when it was first seen.
        self.x.st["mkt"]["prl_th_hr"] *= 2
        chart[1]["valid"], chart[2]["valid"] = 4, 1
        self.x.kx_count([g, h], t + 5 * 60)
        self.assertEqual(g["kx_shares"], 8)
        self.assertAlmostEqual(g["kx_gross"], 7 * share + 2 * share)
        # Once the group ends its buckets go; what it earned stays.
        g["ended"] = t
        self.x.kx_count([], t + 6 * 60)
        self.assertNotIn("kx_b", g)
        self.assertEqual(g["kx_shares"], 8)

    def test_a_box_that_just_left_kryptex_is_read_for_an_hour(self):
        g = self.group()
        g["sw_t"] = self.clock[0] - 50 * 60
        self.http.on("GET", "/miner/chart/", (200, [{"timestamp": int(g["created"]) * 1000, "valid": 2}]))
        self.x.kx_count([g], self.clock[0])
        self.assertEqual(g["kx_shares"], 2)
        g["sw_t"] = self.clock[0] - 61 * 60
        self.x.kx_count([g], self.clock[0] + 5 * 60)
        self.assertEqual(len(self.http.made("GET", "/miner/chart/")), 1)

    def test_a_box_that_mined_on_kryptex_before_the_counts_began_is_read_once(self):
        g = self.group()
        g["prl_kx"] = 0.5                                            # in the ledger, from before 20 October
        self.http.on("GET", "/miner/chart/", (200, [{"timestamp": int(g["created"]) * 1000, "valid": 2}]))
        self.x.kx_count([g], self.clock[0])
        self.assertEqual(g["kx_shares"], 2)
        self.x.kx_count([g], self.clock[0] + 5 * 60)
        self.assertEqual(len(self.http.made("GET", "/miner/chart/")), 1)

    def test_the_prl_column_is_by_the_pools_counts(self):
        kg, mixed, old, new = self.group(kx=True), self.group(kx=True), self.group(), self.group()
        kg.update(kx_shares=100, kx_gross=1.0)                       # only Kryptex: 94% of 1.0, not starred
        mixed.update(kx_shares=100, kx_gross=1.0, hm_units=1.0, hm_gross=1.0)   # and HeroMiners before it switched
        old.update(ended=self.clock[0], prl=2.0)                     # ended before the counts: the ledger's estimate
        new.update(ended=self.clock[0], hm_units=1.0, hm_gross=0.5)  # ended since
        report = self.report()
        self.assertRegex(report, rf"4080{w.NB}bat\. \|[^\n]*\| 0\.940 \|\n")
        self.assertRegex(report, rf"4080{w.NB}bat\. \|[^\n]*\| 1\.940\* \|\n")  # 0.94 + 1.0 before 10 blocks
        self.assertIn(f"| Ended{w.NB}×2 | — | — | — | 2.500* |\n", report)
        self.assertIn("| **5.380\\*** |\n", report)

    def test_the_report_marks_kryptex_boxes_and_shows_both_pools(self):
        kg = self.group()
        hg = self.group()
        kg.update(kx=True, prl=4.0, prl_kx=4.0, spend=3.0, has_pc=True, pool_ths=199.6, kx_shares=2000, kx_gross=4.0)
        hg.update(prl=10.0, spend=8.0, hm_units=1.0, hm_gross=10.0)
        self.x.st["pool_tot"] = {"t": T0, "paid": 6.0, "balance": 1.0, "unconfirmed": 1.0, "blocks": 20,
                                 "hashes": 0, "ths_1h": 0}
        self.x.st["kx_tot"] = {"t": T0, "total": 1.88, "confirmed": 1.0, "unconfirmed": 0.88, "paid": 2.0}
        report = self.report()
        self.assertIn(f"| 4080{w.NB}bat.{w.NB}(K) |", report)
        self.assertIn(f"| 4080{w.NB}bat. |", report)                # no group number: biz-rtx4080-2 is "4080"
        self.assertNotIn("4080-2", report)
        self.assertIn(f"| ⛏️ PRL{w.NB}HeroMiners | 0 TH/s | 1.000 | 1.000 | 6.000 |", shown(report))
        self.assertIn(f"| ⛏️ PRL{w.NB}Kryptex | 200 TH/s | 1.000 | 0.880 | 2.000 |", shown(report))
        self.assertAlmostEqual(self.x.kx_ratio(), 0.97)
        self.assertAlmostEqual(self.x.credit_ratio(), 0.8)
        # Kryptex pays 94% of a share's value, so its shares (4 PRL at the network's rate) are 3.76 PRL, not starred.
        # HeroMiners' count (10 PRL of work) at its credit ratio is 8, starred: it pays by its luck.
        self.assertRegex(report, r"\(K\) \|[^\n]*\| 3\.760 \|\n")
        self.assertRegex(report, rf"4080{w.NB}bat\. \|[^\n]*\| 8\.000\* \|\n")
        self.assertIn("| **11.760\\*** |\n", report)

    def test_each_pools_name_links_to_its_page_for_our_address(self):
        self.x.cfg.update(wallet="prl1abc", xmr_wallet="4xyz", xmr_groups=["*"])
        self.group(kx=True)["xmr_kx"] = True   # its Monero on Kryptex too
        self.x.st["pool_tot"] = {"t": T0, "paid": 1.0, "balance": 0.0, "unconfirmed": 0.0, "blocks": 20,
                                 "hashes": 0, "ths_1h": 0}
        self.x.st["kx_tot"] = {"t": T0, "total": 0.0, "confirmed": 0.0, "unconfirmed": 0.0, "paid": 0.0}
        self.x.st["xmr_tot"] = {"t": T0, "balance": 0.0, "paid": 0.0, "pending": 0.0, "khs_1h": 0.0}
        # Nothing mined on HeroMiners in the last hour and every box on Kryptex: its rows are gone.
        report = self.report()
        self.assertNotIn("HeroMiners", report)
        self.x.st["pool_tot"]["ths_1h"], self.x.st["xmr_tot"]["khs_1h"] = 5, 0.5
        report = self.report()
        self.assertIn(f"| ⛏️ [PRL{w.NB}HeroMiners](https://pearl.herominers.com/?wallet=prl1abc) |", report)
        self.assertIn(f"| ⛏️ [PRL{w.NB}Kryptex](https://pool.kryptex.com/prl/miner/stats/prl1abc) |", report)
        self.assertIn("| 🪙 [XMR HeroMiners](https://monero.herominers.com/?wallet=4xyz) |", report)
        self.assertIn(f"| ⛏️ PRL{w.NB}Kryptex | 0 TH/s |", shown(report))   # in a chat window: just the name

    def test_an_amd_box_drops_rx_from_its_name_as_nvidia_drops_rtx(self):
        a = self.group(kx=True)
        a["name"] = "biz-rx9070xt-35"                     # founder, 7 Nov: "You can drop the rx for these cards"
        self.assertIn(f"| 9070xt{w.NB}bat. |", self.report())

    def test_with_every_box_on_kryptex_the_report_drops_the_k_mark(self):
        a, b, gone = self.group(kx=True), self.group(kx=True), self.group()
        gone["ended"] = self.clock[0]                     # an ended HeroMiners group doesn't bring the mark back
        report = self.report()
        self.assertEqual(report.count(f"| 4080{w.NB}bat. |"), 2)   # both boxes, without their numbers
        self.assertNotIn("(K)", report)
        b["kx"] = False                                   # one box back on HeroMiners: Kryptex boxes are marked again
        self.assertIn(f"| 4080{w.NB}bat.{w.NB}(K) |", self.report())

    def test_a_round_reads_a_kryptex_box_from_kryptex_and_logs_its_miner_lines(self):
        self.x.cfg["search"] = False
        g = self.group()
        g.update(kx=True, kx_since=T0)
        self.http.on("GET", "/containers/biz-rtx4080", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": "m1", "state": "running"}]}))
        items = [{"text_log": "[minerlog g0] pool accepted login as biz-rtx4080-g0", "time": "2027-01-15T08:06:00Z",
                  "resource": {"labels": {"container_group_name": "biz-rtx4080", "machine_id": "m1"}}},
                 {"text_log": "[xmr g0] cpu: RandomX self-test passed (812 ms)", "time": "2027-01-15T08:07:00Z",
                  "resource": {"labels": {"container_group_name": "biz-rtx4080", "machine_id": "m1"}}}]
        # Its routine Monero lines: shares and difficulty dropped, one hashrate line kept in 10 minutes.
        for i, line in enumerate(["cpu: XMR share accepted", "cpu: pool difficulty 200007",
                                  "cpu: 3.21 kH/s · 47 accepted · 0 rejected · 7 threads",
                                  "cpu: 3.08 kH/s · 48 accepted · 0 rejected · 7 threads",
                                  "cpu: load 7.95 7.80 7.62 on 8 CPUs", "cpu: load 7.99 7.81 7.62 on 8 CPUs"]):
            items.append({"text_log": f"[xmr g0] {line}", "time": f"2027-01-15T08:07:{10 + i * 5}Z",
                          "resource": {"labels": {"container_group_name": "biz-rtx4080", "machine_id": "m1"}}})
        self.http.on("POST", "/log-entries", (200, {"items": items}))
        # HeroMiners has a worker of that name too (an earlier group): a Kryptex box must not take its figures.
        self.http.on("GET", "herominers", (200, {"workers": [{"name": "biz-rtx4080-g0", "hashrate": 44500,
                                                               "lastShare": int(T0) + 450}]}))
        self.http.on("GET", "v3/miner/workers", (200, {"results": [
            {"worker": "biz-rtx4080-g0", "valid": 3, "avg_hashrate_30m": "200000000000000", "last_share": (int(T0) + 400) * 1000}]}))
        # Its chart: 4 shares in a bucket since the group began, and 9 in one that ended before (the earlier group's).
        self.http.on("GET", "/miner/chart/", (200, [{"timestamp": int(T0 - 7200) * 1000, "valid": 9},
                                                     {"timestamp": int(T0 - 600) * 1000, "valid": 4}]))
        self.x.st["kx_tot"] = {"t": T0 + 400, "total": 0, "confirmed": 0, "unconfirmed": 0, "paid": 0}
        g["created"] = T0 - 3600
        self.clock[0] = T0 + 500
        self.x.round()
        self.assertEqual(g["kx_shares"], 4)
        self.assertEqual(g["last_share"], T0 + 400)
        self.assertAlmostEqual(g["pool_ths"], 200.0)
        self.assertTrue(g["kx"])   # it has a PC: nothing to switch
        self.assertIn("LOG biz-rtx4080 PC m1: [minerlog g0] pool accepted login as biz-rtx4080-g0", self.events())
        self.assertIn("LOG biz-rtx4080 PC m1: [xmr g0] cpu: RandomX self-test passed (812 ms)", self.events())
        self.assertIn("[xmr g0] cpu: 3.21 kH/s", self.events())
        self.assertIn("[xmr g0] cpu: load 7.95 7.80 7.62 on 8 CPUs", self.events())   # its load, once in 10 minutes
        for dropped in ("3.08 kH/s", "share accepted", "pool difficulty", "load 7.99"):
            self.assertNotIn(dropped, self.events())

    def test_an_ended_kryptex_group_that_never_mined_there_leaves_the_table_as_before(self):
        g = self.group()
        g.update(kx=True, ended=self.clock[0], prl=0.0)
        h = self.group()
        h["prl"], h["spend"] = 8.0, 6.0
        self.x.st["pool_tot"] = {"t": T0, "paid": 1.5, "balance": 0.5, "unconfirmed": 4.0, "blocks": 6,
                                 "hashes": 0, "ths_1h": 0}
        self.x.st["kx_tot"] = {"t": T0, "total": 0.0, "confirmed": 0.0, "unconfirmed": 0.0, "paid": 0.0}
        report = self.report()
        self.assertIn("| ⛏️ PRL | 0 TH/s | 0.500 | 4.000 | 1.500 |", shown(report))
        self.assertNotIn("Kryptex", report)

    def test_without_kryptex_groups_the_report_is_unchanged(self):
        self.x.cfg["kryptex_groups"] = 0
        g = self.group()
        g["prl"], g["spend"] = 8.0, 6.0
        self.x.st["pool_tot"] = {"t": T0, "paid": 1.5, "balance": 0.5, "unconfirmed": 4.0, "blocks": 6,
                                 "hashes": 0, "ths_1h": 0}
        report = self.report()
        self.assertIn("| ⛏️ PRL | 0 TH/s | 0.500 | 4.000 | 1.500 |", shown(report))
        self.assertNotIn("Kryptex", report)
        self.assertNotIn("(K)", report)


class TestGemma(Base):
    """Config "llm": the box runs Gemma beside the miner, and mining that pauses for a prompt isn't read as dead."""
    # The box.sh lines it changes, as they are at the pinned commit.
    BOX = ("  cd $R; env $envs ./cli -a $W --mode mining -w $WORKER-g$g --no-serve --no-update $flags >> $D/g$g.log 2>&1 &\n"
           "    line=$(tr -d '\\r' < $D/g$g.log | grep -oE '[0-9.]+ TH/s · [0-9,]+ accepted · [0-9,]+ rejected · up "
           "[0-9]+[hm] [0-9]+[ms]' | tail -1)\n"
           "    echo \"[mining g$g] $(now) $line\"\n")

    def sed(self, cmd, text):
        if not HAS_SH:
            self.skipTest("needs sh, as the boxes have")
        import subprocess
        sed = re.search(r"(sed .*?) > /root/box\.sh", cmd).group(1)
        return subprocess.run(["sh", "-c", sed], input=text, capture_output=True, encoding="utf-8").stdout

    @needs_sh
    def test_the_command_runs_auto_mode_serving_and_says_when_mining_pauses(self):
        out = self.sed(w.cmd_for("biz-rtx4080", "prl1abc", "v0.6.5", XMR, 0, "prl-us.kryptex.network:7048", True), self.BOX)
        self.assertIn("./cli -a $W --mode auto -w $WORKER-g$g --no-update $flags", out)
        self.assertNotIn("--no-serve", out)
        # box.sh's status line, run on a miner's log: its hashrate while mining, "paused" while the LLM has the card.
        import subprocess, tempfile
        loop = out.split("\n", 1)[1].replace("$(now)", "02:30:00")
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "g0.log")
            def line(text):
                with open(log, "a", encoding="utf-8") as f:
                    f.write(text)
                out = subprocess.run(["bash", "-c", loop], env={"D": d, "g": "0", "PATH": os.environ["PATH"]},
                                     capture_output=True, encoding="utf-8").stdout
                # A Monero box also echoes its CPU lines and load each minute ([xmr gN], cmd_for); the status is [mining gN].
                return [l for l in out.splitlines() if l.startswith("[mining")][-1]
            mine = "121.0 TH/s · 22 accepted · 0 rejected · up 0h 31m"
            self.assertEqual(line("⛏  " + mine + "\n"), "[mining g0] 02:30:00 " + mine)
            self.assertEqual(line("mining paused on GPU 0 while the local LLM answers a prompt\n"),
                             "[mining g0] 02:30:00 paused for a prompt")
            again = "119.0 TH/s · 23 accepted · 0 rejected · up 0h 33m"
            self.assertEqual(line("mining resumed on GPU 0\n⛏  " + again + "\n"), "[mining g0] 02:30:00 " + again)

    @needs_sh
    def test_the_box_echoes_where_the_llm_runs_once_each_time_it_changes(self):
        # 22 November: the CLI (v0.8.0 on) prints "LLM device: ..." after the 12 [minerlog] lines box.sh echoes, so
        # the box echoes the newest one each minute as [llm gN], but only when it differs from the last it echoed.
        out = self.sed(w.cmd_for("biz-rtx4080", "prl1abc", "v0.8.0", llm=True), self.BOX)
        import subprocess, tempfile
        loop = out.split("\n", 1)[1].replace("$(now)", "02:30:00")
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "g0.log")
            def llm(text):
                with open(log, "a", encoding="utf-8", newline="") as f:
                    f.write(text)
                out = subprocess.run(["bash", "-c", loop], env={"D": d, "g": "0", "PATH": os.environ["PATH"]},
                                     capture_output=True, encoding="utf-8").stdout
                return [l for l in out.splitlines() if l.startswith("[llm")]
            self.assertEqual(llm("⛏  121.0 TH/s · 22 accepted · 0 rejected · up 0h 31m\n"), [])   # none yet
            cuda = "LLM device: CUDA0 (NVIDIA GeForce RTX 3060) for GPU 0"
            self.assertEqual(llm(cuda + "\r\n"), ["[llm g0] " + cuda])
            self.assertEqual(llm("⛏  121.0 TH/s · 23 accepted · 0 rejected · up 0h 32m\n"), [])  # the same: not again
            cpu = "LLM device: CPU (llama-server lists no GPU) " + "x" * 200
            self.assertEqual(llm(cpu + "\n"), ["[llm g0] " + cpu[:160]])                          # changed, cut to 160
        self.assertNotIn("[llm g$g]", w.cmd_for("biz-rtx4080", "prl1abc", "v0.8.0"))

    def test_a_round_logs_the_boxs_llm_device_line(self):
        self.x.cfg["search"] = False
        self.group()
        self.http.on("GET", "/containers/biz-rtx4080", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": "m1", "state": "running"}]}))
        self.http.on("POST", "/log-entries", (200, {"items": [
            {"text_log": "[llm g0] LLM device: CUDA0 (NVIDIA GeForce RTX 3060) for GPU 0", "time": "2027-01-15T08:07:00Z",
             "resource": {"labels": {"container_group_name": "biz-rtx4080", "machine_id": "m1"}}}]}))
        self.clock[0] = T0 + 500
        self.x.round()
        self.assertIn("LOG biz-rtx4080 PC m1: [llm g0] LLM device: CUDA0 (NVIDIA GeForce RTX 3060) for GPU 0",
                      self.events())

    def test_without_it_the_command_is_unchanged(self):
        for args in (("v0.6.0",), ("v0.6.0", XMR), ("v0.6.1", XMR, 0, "prl-us.kryptex.network:7048")):
            self.assertEqual(w.cmd_for("biz-rtx4080", "prl1abc", *args), w.cmd_for("biz-rtx4080", "prl1abc", *args, llm=False)
                             if len(args) == 4 else w.cmd_for("biz-rtx4080", "prl1abc", *args))
            out = self.sed(w.cmd_for("biz-rtx4080", "prl1abc", *args), self.BOX)
            # A Monero box's status loop also echoes its CPU lines ([xmr gN]); Gemma's own changes are what must be absent.
            self.assertTrue(set(self.BOX.splitlines()) <= set(out.splitlines()))
            self.assertNotIn("--mode auto", out)
            self.assertNotIn("paused for a prompt", out)
        self.x.cfg["xmr_wallet"], self.x.cfg["xmr_groups"] = XMR, ["*"]
        self.assertNotIn("--mode auto", self.x.box("biz-rtx4080", True, True)[1][2])

    def test_a_box_gets_release_llm_ver_or_later(self):
        self.x.cfg.update(llm=True, xmr_wallet=XMR)
        for xmr, kx in ((False, False), (True, False), (True, True)):
            ver, cmd, _ = self.x.box("biz-rtx4080", xmr, kx)
            self.assertEqual(ver, "v0.6.5")
            self.assertIn("VER=v0.6.5;", cmd[2])
            self.assertIn("--mode auto", cmd[2])
        self.x.cfg["ver_override"] = {"biz-rtx4080": "v0.7.0"}
        self.assertEqual(self.x.box("biz-rtx4080", True, True)[0], "v0.7.0")   # never lowered

    def test_a_new_group_runs_gemma(self):
        self.x.cfg["llm"] = True
        g = self.group()
        self.assertTrue(g["llm"])
        self.assertIn("--mode auto", self.http.made("POST", "/containers$")[-1][2]["container"]["command"][2])
        self.assertIn(", Gemma", self.events())

    def test_turning_it_on_updates_each_group_without_moving_a_box_that_mines(self):
        mining, waiting, preparing = self.group(), self.group(status="deploying"), self.group(status="pending")
        mining.update(has_pc=True, machine="m1", instance="inst-m1")
        self.http.on("PATCH", "/containers/", (200, {}))
        self.x.cfg["llm"] = True
        t = self.clock[0]
        self.x.llm_sync([mining, waiting, preparing], t)
        patched = [c[1] for c in self.http.made("PATCH", "/containers/")]
        self.assertEqual(len(patched), 2)                       # not the group still preparing its image
        self.assertTrue(all("--mode auto" in c[2]["container"]["command"][2] for c in self.http.made("PATCH", "/containers/")))
        self.assertFalse(self.http.made("POST", "/restart") or self.http.made("POST", "/reallocate"))   # keeps its PC
        self.assertTrue(mining["llm"] and waiting["llm"] and not preparing.get("llm"))
        self.assertIn(f"GEMMA ON {mining['name']}: miner v0.6.5; it keeps this PC, where Salad usually restarts it "
                      "that way within minutes", self.events())
        self.assertIn(f"GEMMA ON {waiting['name']}: miner v0.6.5; it starts that way on its next PC", self.events())
        self.x.llm_sync([mining, waiting], t + 60)              # done: nothing more to send
        self.assertEqual(len(self.http.made("PATCH", "/containers/")), 2)
        # A refused update is tried again after 10 minutes.
        preparing["status"] = "deploying"
        self.http.on("PATCH", "/containers/", (409, {"error": "busy"}))
        self.x.llm_sync([preparing], t + 60)
        self.assertIn(f"WARN Gemma on for {preparing['name']} refused: HTTP 409", self.events())
        self.x.llm_sync([preparing], t + 5 * 60)
        self.assertEqual(len(self.http.made("PATCH", "/containers/")), 3)
        self.x.llm_sync([preparing], t + 11 * 60)
        self.assertEqual(len(self.http.made("PATCH", "/containers/")), 4)

    def test_a_pause_shows_only_while_box_sh_says_so_and_for_15_minutes_at_most(self):
        g, t = self.group(), self.clock[0]
        g.update(pause_since=t, paused_t=t)
        self.assertTrue(self.x.paused(g, t + 4 * w.MIN))
        self.assertFalse(self.x.paused(g, t + 5 * w.MIN))          # box.sh stopped saying so: not paused any more
        g["paused_t"] = t + 15 * w.MIN
        self.assertTrue(self.x.paused(g, t + 15 * w.MIN - 1))
        self.assertFalse(self.x.paused(g, t + 15 * w.MIN))         # longer than the CLI ever pauses

    def test_a_new_pc_starts_with_no_pause(self):
        g = self.group(pri="medium")
        self.step(g, 1, "m1")
        self.mine(g, "m1", 199, 5)
        self.paused(g, 3)
        self.step(g, 1, "m2")                                   # Salad hands it another PC
        self.assertIsNone(g["pause_since"])
        self.assertIsNone(g["paused_t"])
        self.step(g, 10, "m2")                                  # never mines there: left at 10 min, as on any PC
        self.assertIn("no mining reading 10 min after getting PC m2", self.events())

    def test_switching_a_groups_pool_or_monero_keeps_gemma(self):
        self.x.cfg.update(llm=True, xmr_wallet=XMR, xmr_groups=["*"], kryptex_groups=1)
        g = self.group(status="deploying")
        g["llm"] = False                                        # as if made before Gemma was on
        self.http.on("PATCH", "/containers/", (200, {}))
        self.x.kx_switch(g, not g["kx"], self.clock[0], "test")
        self.assertIn("--mode auto", self.http.made("PATCH", "/containers/")[-1][2]["container"]["command"][2])
        self.assertTrue(g["llm"])
        g["llm"] = False
        self.x.cfg["xmr_groups"] = []
        self.x.xmr_sync([g], self.clock[0])
        self.assertIn("--mode auto", self.http.made("PATCH", "/containers/")[-1][2]["container"]["command"][2])
        self.assertTrue(g["llm"])

    def paused(self, g, minutes, machine="m1"):
        """box.sh says "paused" a minute at a time for `minutes`, with no readings, the rules running each minute."""
        for _ in range(minutes):
            self.clock[0] += 60
            g["paused_t"], g["pause_since"] = self.clock[0], g.get("pause_since") or self.clock[0]
            g["has_pc"], g["_machine"], g["instance"] = True, machine, "inst-" + machine
            self.x.rules(g, self.clock[0])

    def test_a_box_paused_for_a_prompt_keeps_its_pc(self):
        g = self.group(pri="medium")
        self.step(g, 1, "m1")
        self.mine(g, "m1", 199, 10)
        self.paused(g, 9)                                       # a long prompt: no readings, no shares
        self.assertFalse(self.http.made("POST", "/reallocate"))
        g["pause_since"] = None                                 # mining again
        self.mine(g, "m1", 199, 5)
        self.assertFalse(self.http.made("POST", "/reallocate"))

    def test_a_pause_counts_for_15_minutes_at_most(self):
        g = self.group(pri="medium")
        self.step(g, 1, "m1")
        self.mine(g, "m1", 199, 10)
        self.paused(g, 20)                                      # the CLI resumes after 10: this miner isn't coming back
        self.assertFalse(self.http.made("POST", "/reallocate"))  # 15 min of the pause, then 6 with nothing
        self.paused(g, 2)
        self.assertTrue(self.http.made("POST", "/instances/inst-m1/reallocate"))
        self.assertIn("no mining reading for", self.events())

    def test_the_readings_just_after_a_pause_get_a_warm_up(self):
        g = self.group(pri="medium")                            # $0.19/hr: 100 TH/s is under 10%
        self.step(g, 1, "m1")
        self.mine(g, "m1", 199, 10)
        self.paused(g, 2)
        g["pause_since"] = None
        self.mine(g, "m1", 100, 2)                              # the card coming back up to speed
        self.assertFalse(self.http.made("POST", "/reallocate"))
        self.mine(g, "m1", 199, 5)
        self.assertFalse(self.http.made("POST", "/reallocate"))

    def test_the_share_clock_starts_again_after_a_pause(self):
        g = self.group(pri="medium")
        self.step(g, 1, "m1")
        self.mine(g, "m1", 199, 21)
        self.paused(g, 9)
        g["pause_since"] = None
        self.mine(g, "m1", 199, 9, shares=False)                # 18 min since its last share, 9 since the pause
        self.assertNotIn("no share", self.events())

    def test_the_round_reads_paused_lines_and_a_reading_ends_the_pause(self):
        self.x.cfg["search"] = False
        g = self.group()
        g.update(created=T0 - 3600, machine="m1", has_pc=True, had_pc=True, pc_since=T0 - 1800)
        self.http.on("GET", "/containers/biz-rtx4080", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": "m1", "state": "running"}]}))
        lab = {"labels": {"container_group_name": "biz-rtx4080", "machine_id": "m1"}}
        items = [{"text_log": "[mining g0] 08:05:00 199.0 TH/s · 9 accepted · 0 rejected · up 0h 30m",
                  "time": "2027-01-15T08:05:00Z", "resource": lab},
                 {"text_log": "[mining g0] 08:06:00 paused for a prompt", "time": "2027-01-15T08:06:00Z", "resource": lab},
                 {"text_log": "[mining g0] 08:07:00 paused for a prompt", "time": "2027-01-15T08:07:00Z", "resource": lab}]
        self.http.on("POST", "/log-entries", (200, {"items": items}))
        self.clock[0] = T0 + 500
        w.save(w.CFG, dict(w.load(w.CFG, {}), log_every_s=0))   # round() re-reads config.json
        self.x.round()
        self.assertEqual((g["pause_since"], g["paused_t"]), (T0 + 360, T0 + 420))
        self.assertEqual(self.events().count("PAUSED biz-rtx4080: mining stopped on PC m1 while Gemma answers a prompt"), 1)
        self.assertTrue(self.x.paused(g, self.clock[0]))
        with open(os.path.join(TMP, "report.md"), encoding="utf-8") as f:
            self.assertIn(f"| 🧠{w.NB}4080{w.NB}bat. |", f.read())
        items.append({"text_log": "[mining g0] 08:09:00 199.0 TH/s · 10 accepted · 0 rejected · up 0h 34m",
                      "time": "2027-01-15T08:09:00Z", "resource": lab})
        self.clock[0] = T0 + 600
        self.x.round()
        self.assertIsNone(g["pause_since"])
        self.assertIn("RESUMED biz-rtx4080: mining again on PC m1 after 3 min paused for Gemma", self.events())
        self.assertEqual(g["paused_t"], T0 + 420)               # its end still gives the next readings their warm-up
        self.assertFalse(self.x.paused(g, self.clock[0]))


class TestPickMargin(Base):
    """The search, and a waiting group moving up a priority, price a class at a slower-than-median PC (OPEN.md #69)."""
    def setUp(self):
        super().setUp()
        self.x.cfg["yield"] = 1.0
        t = self.clock[0]
        self.x.st["pc_rates"] = {"RTX 4080 (16 GB)": {f"m{i}": [r, t] for i, r in enumerate((150, 170, 185, 190, 200))}}
        self.http.on("GET", "/quotas", (200, {"container_groups_quotas": {"container_replicas_quota": 10}}))

    def test_the_rate_at_a_share_of_the_stored_pcs(self):
        self.assertEqual(self.x.rate("RTX 4080 (16 GB)"), 185)                       # the median
        self.assertAlmostEqual(self.x.rate("RTX 4080 (16 GB)", 0.35), 176)            # 170 + 0.4 of the way to 185
        self.assertAlmostEqual(self.x.pick_margin("RTX 4080 (16 GB)", "medium"), 1 - 0.19 / (176 * USD_TH_HR))

    def test_the_search_skips_a_price_only_the_median_pc_clears(self):
        # At medium the median PC (185 TH/s) makes +12%, but one at 176 makes +8%: 2 of the 5 stored PCs fail.
        self.assertGreater(self.x.margin("RTX 4080 (16 GB)", "medium"), 0.10)
        avail = {"c4080": {"available_gpu_medium": 5}}
        self.http.on("POST", "/availability/", lambda b: (200, avail.get(b["gpu_classes"][0], {})))
        self.x.cfg["max_active"] = 2
        self.x.search()
        self.assertFalse(self.http.made("POST", "/containers$"))
        self.assertIn("SEARCH found nothing to create", self.events())
        avail["c4080"]["available_gpu_low"] = 5                                     # low clears at 176: +27%
        self.x.search()
        made = [(c[2]["name"], c[2]["container"]["priority"]) for c in self.http.made("POST", "/containers$")]
        self.assertEqual(made, [("biz-rtx4080", "low")])

    def test_a_waiting_group_moves_up_only_to_a_price_a_slower_pc_clears(self):
        g = self.group(pri="low")
        self.step(g, 10, None)
        self.assertFalse(self.http.made("PATCH", ""))
        self.assertEqual(g["end_kind"], "released")
        self.assertIn("no PC at low and no higher priority clears 10%", self.events())


class TestMoveCountReset(Base):
    """A group's count of moves starts again after 2 h above the bar on one PC (OPEN.md #68)."""
    def test_the_count_starts_again_after_2_h_on_a_pc(self):
        g = self.group(pri="medium")
        g["reallocs"] = 2
        self.step(g, 1, "m1")
        self.mine(g, "m1", 199, 119)                 # 119 min on the PC
        self.assertEqual(g["reallocs"], 2)
        self.mine(g, "m1", 199, 1)
        self.assertEqual(g["reallocs"], 0)
        self.assertIn("MOVES biz-rtx4080: 2 h above 10% on PC m1, so its count of moves starts again (it had used 2 "
                      "of 3)", self.events())

    def test_a_restart_on_the_pc_starts_the_2_h_again(self):
        g = self.group(pri="medium")
        g["reallocs"] = 1
        self.step(g, 1, "m1")
        self.mine(g, "m1", 199, 60)
        g["restart_t"] = self.clock[0]               # Salad restarted the box here an hour in
        self.mine(g, "m1", 199, 70)
        self.assertEqual(g["reallocs"], 1)
        self.mine(g, "m1", 199, 50)
        self.assertEqual(g["reallocs"], 0)


class TestNodeIdentity(Base):
    """A Gemma box keeps one LLMJob node identity across its PCs, so the server's speed test (and its pause in
    mining) comes once a day a group, not once a PC (OPEN.md #11)."""
    def node(self, cmd):
        m = re.search(r"printf '%s' '(\{.*?\})' > \$d/node.json", cmd)
        return json.loads(m.group(1)) if m else None

    def test_a_gemma_box_keeps_one_identity_across_commands(self):
        self.x.cfg["llm"] = True
        a = self.node(self.x.box("biz-rtx4080", False)[1][2])
        b = self.node(self.x.box("biz-rtx4080", True)[1][2])
        self.assertEqual(a, b)
        self.assertEqual(set(a), {"nodeId", "publicKey", "secretKey", "name", "connected", "createdAt"})
        self.assertIsNone(a["name"])
        self.assertFalse(a["connected"])
        # The CLI's form: tweetnacl's 64-byte secret key (seed, then public key) and the id the server computes.
        pub, sec = w.base64.b64decode(a["publicKey"]), w.base64.b64decode(a["secretKey"])
        self.assertEqual((len(pub), len(sec), sec[32:]), (32, 64, pub))
        self.assertEqual(a["nodeId"], w.hashlib.sha256(a["publicKey"].encode()).hexdigest()[:16])
        sk = w.Ed25519PrivateKey.from_private_bytes(sec[:32])
        sk.public_key().verify(sk.sign(b"id:123"), b"id:123")
        self.assertEqual(sk.public_key().public_bytes(w.serialization.Encoding.Raw, w.serialization.PublicFormat.Raw),
                         pub)
        self.assertNotEqual(self.node(self.x.box("biz-rtx4080-2", False)[1][2]), a)   # another group, another node

    def test_no_identity_without_gemma_or_on_an_amd_box(self):
        self.assertNotIn("node.json", self.x.box("biz-rtx4080", False)[1][2])
        self.x.cfg["llm"] = True
        self.assertNotIn("node.json", self.x.box("biz-rx9070xt", False)[1][2])
        self.assertNotIn("biz-rx9070xt", self.x.st.get("node_keys", {}))

    def test_create_sends_the_group_s_identity(self):
        self.x.cfg["llm"] = True
        self.group()
        cmd = self.http.made("POST", "/containers$")[-1][2]["container"]["command"][2]
        self.assertEqual(self.node(cmd)["nodeId"], self.x.st["node_keys"]["biz-rtx4080"]["nodeId"])

    @needs_sh
    def test_the_step_writes_the_cli_s_node_json(self):
        import subprocess, stat
        k = self.x.node_key("biz-rtx4080")
        home = tempfile.mkdtemp()
        subprocess.run(["/bin/sh", "-c", w.node_step(k)], env={"HOME": home, "PATH": os.environ["PATH"]}, check=True)
        path = os.path.join(home, ".local", "share", "llmjob-earn", "node.json")
        with open(path, encoding="utf-8") as f:
            self.assertEqual(json.load(f), {"nodeId": k["nodeId"], "publicKey": k["publicKey"], "secretKey": k["secretKey"],
                                            "name": None, "connected": False, "createdAt": k["createdAt"]})
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)

    def test_a_live_groups_identity_stays_however_long_it_runs(self):
        g = self.group()
        self.x.node_key(g["name"])
        self.clock[0] += 8 * 86400
        self.x.record_rates(self.clock[0])
        self.assertIn(g["name"], self.x.st["node_keys"])

    def test_an_identity_no_live_group_uses_goes_after_rate_days(self):
        self.x.node_key("biz-rtx4080")
        self.clock[0] += 7 * 86400 - 60
        self.x.record_rates(self.clock[0])
        self.assertIn("biz-rtx4080", self.x.st["node_keys"])
        self.clock[0] += 60
        self.x.record_rates(self.clock[0])
        self.assertNotIn("biz-rtx4080", self.x.st["node_keys"])


class TestFilesAreUtf8(Base):
    """Python on Windows (before 3.15) opens text in cp1252 unless told otherwise, which has no ⛏️: the watcher's
    first report there would have crashed it."""
    def test_every_file_the_watcher_writes_or_reads_is_opened_as_utf8(self):
        import builtins
        seen = []
        def spy(file, mode="r", *a, **kw):
            seen.append((os.path.basename(str(file)), mode, kw.get("encoding")))
            return builtins.open(file, mode, *a, **kw)
        w.open = spy
        try:
            w.event("PORT BLOCKED — ⛏️ ×3")
            w.save(w.STATE, {"note": "⏳"})
            w.load(w.STATE, None)
            self.group()
            self.x.write_report()
        finally:
            del w.open
        self.assertTrue(seen)
        self.assertEqual([s for s in seen if s[2] != "utf-8"], [])
        with open(os.path.join(TMP, "report.md"), encoding="utf-8") as f:
            self.assertIn("⏳", f.read())


class TestClore(Base):
    """Renting Clore servers (founder, 10 November, with a $10/day cap)."""
    def setUp(self):
        super().setUp()
        real_pause, real_env, real_ssh = w.clore_pause, w.user_env, w.ssh_run
        w.clore_pause = lambda: None
        w.user_env = lambda n: "ck" if n == "CLORE_API_KEY" else real_env(n)
        self.ssh = []

        class Proc:
            def __init__(self, rc):
                self.returncode = rc

            def poll(self):
                return self.returncode
        self.rc = 0
        w.ssh_run = lambda args: self.ssh.append(args) or Proc(self.rc)
        self.addCleanup(setattr, w, "clore_pause", real_pause)
        self.addCleanup(setattr, w, "user_env", real_env)
        self.addCleanup(setattr, w, "ssh_run", real_ssh)
        self.key = os.path.join(TMP, "clore_id")
        for f, text in ((self.key, "private"), (self.key + ".pub", "ssh-ed25519 AAAA test")):
            with open(f, "w") as fh:
                fh.write(text)
        self.x.cfg.update(clore=True, clore_key_file=self.key, min_margin=0.05, keep_margin=0.02)
        self.x.st["xmr_mkt"] = {"t": T0, "price": 550.0, "per_hash": 1e-13, "usd_khs_hr": 0.0005}
        self.board = []
        self.http.on("GET", r"/api/miners", lambda b: (200, {"miners": self.board}))

    @staticmethod
    def server(sid, gpu="1x NVIDIA GeForce RTX 4080", od=None, spot=None, cc="US", rented=False, cpus="16/32"):
        return {"id": sid, "rented": rented, "mrl": 6, "specs": {"gpu": gpu, "net": {"cc": cc}, "cpus": cpus},
                "price": {"on_demand": {"USD-Blockchain": od} if od else {"bitcoin": 0.0001},
                          "spot": {"USD-Blockchain": spot} if spot else {}}}

    def market(self, *servers):
        self.http.on("GET", r"clore\.ai/v1/marketplace", (200, {"code": 0, "servers": list(servers)}))

    def creates(self):
        return [c[2] for c in self.http.made("POST", r"clore\.ai/v1/create_order")]

    def live(self, oid="77", price_day=3.0, **o):
        """A live order of ours on server 5 and its my_orders entry."""
        rec = {"id": oid, "name": f"clore-{oid}", "server": 5, "kind": "on-demand", "price_day": price_day,
               "price_hr": price_day / 24, "label": "4080", "threads": 32, "desc": "4080, US, server 5",
               "created": self.clock[0], "readings": [], "prl": 0.0, "prl_kx": 0.0, "xmr_coins": 0.0, "spend": 0.0,
               "setup_tries": 0}
        self.x.st.setdefault("clore", {}).setdefault("orders", {})[oid] = rec
        order = dict({"id": int(oid), "si": 5, "price": price_day, "spend": 0.0, "online": True, "paused": False,
                      "pub_cluster": ["n1.de.clorecloud.net"], "tcp_ports": ["22:2773"]}, **o)
        self.http.on("GET", r"clore\.ai/v1/my_orders", lambda b: (200, {"code": 0, "orders": [order]}))
        return rec, order

    def tick(self, minutes=1, ths=None):
        for _ in range(minutes):
            self.clock[0] += 60
            if ths is not None:
                self.board = [{"addr": self.x.cfg["wallet"], "worker": "clore-77-g0", "hash": ths, "xmrHashrate": 0}]
            self.x.clore_round(self.clock[0])

    def test_off_by_default(self):
        self.x.cfg["clore"] = w.DEFAULT_CFG["clore"]
        self.market(self.server(5, od=3.0))
        self.x.clore_round(self.clock[0])
        self.assertFalse(w.DEFAULT_CFG["clore"])
        self.assertEqual(self.http.made("GET", r"clore\.ai"), [])

    def test_search_rents_the_best_on_demand_server_that_clears_and_skips_the_rest(self):
        self.x.st["clore"] = {"bad": {"9": {"t": self.clock[0], "why": "no mining reading", "ths": None}}}
        self.market(self.server(1, od=1.0, cc="RU"),                                 # Russia: unreachable
                    self.server(2, od=None),                                         # no USD price
                    self.server(3, gpu="1x NVIDIA GeForce RTX 3090", od=1.0),        # no measured rate
                    self.server(4, gpu="2x NVIDIA GeForce RTX 4080", od=1.0, rented=True),
                    self.server(9, od=1.0),                                          # cancelled lately
                    self.server(6, od=4.5),                                          # clears, but makes less
                    self.server(5, od=3.0))
        self.x.clore_round(self.clock[0])
        body = self.creates()[0]
        self.assertEqual((body["renting_server"], body["type"], body["required_price"], body["rental_hours"]),
                         (5, "on-demand", 3.0, 6))
        self.assertEqual(body["ssh_key"], "ssh-ed25519 AAAA test")
        self.assertIn("5", self.x.st["clore"]["pending"])
        self.x.clore_round(self.clock[0] + 60)   # searches at most every 10 min
        self.assertEqual(len(self.creates()), 1)

    def test_a_server_whose_cards_are_power_capped_is_skipped(self):
        # 10 November: the 5080 on server 122420 was set to 250 W (stock 360) and mined 197 TH/s, not 223.
        capped, full = self.server(5, od=3.0), self.server(6, od=3.2)
        capped["specs"]["pl"], full["specs"]["pl"] = [250], [320]   # a 4080's stock limit is 320 W
        self.market(capped, full)
        self.x.clore_round(self.clock[0])
        self.assertEqual([b["renting_server"] for b in self.creates()], [6])

    def test_nothing_clears_the_bar_rents_nothing(self):
        self.market(self.server(5, od=5.5))   # 4080 earns about $5.3 a day
        self.x.clore_round(self.clock[0])
        self.assertEqual(self.creates(), [])

    def test_the_day_cap_blocks_a_rental(self):
        day = w.dt.datetime.fromtimestamp(self.clock[0], w.NY).strftime("%Y-%m-%d")
        self.x.st["clore"] = {"day": {day: 10.0}}
        self.market(self.server(5, od=3.0))
        self.x.clore_round(self.clock[0])
        self.assertEqual(self.http.made("GET", r"marketplace"), [])
        self.x.st["clore"]["day"] = {day: 0.0}
        self.x.cfg["clore_day_cap"] = 2.0       # a box at $3 a day would cost more than the cap
        self.x.clore_round(self.clock[0])
        self.assertEqual(self.creates(), [])

    def test_a_spot_bid_raises_once_to_the_least_clore_takes_if_that_still_clears(self):
        self.market(self.server(5, spot=2.0))
        answers = [(200, {"error": "below_min_raise_step", "min_price": 3.2, "code": 6}), (200, {"code": 0})]
        self.http.on("POST", r"create_order", lambda b: answers.pop(0))
        self.x.clore_round(self.clock[0])
        self.assertEqual([(b["type"], b["spotprice"]) for b in self.creates()], [("spot", 2.0), ("spot", 3.2)])
        self.assertEqual(self.x.st["clore"]["pending"]["5"]["price_day"], 3.2)

    def test_a_spot_bid_that_would_not_clear_is_not_raised(self):
        self.market(self.server(5, spot=2.0))
        self.http.on("POST", r"create_order", (200, {"error": "below_min_raise_step", "min_price": 5.4, "code": 6}))
        self.x.clore_round(self.clock[0])
        self.assertEqual(len(self.creates()), 1)
        self.assertIn("spot needs $5.40/day, which doesn't clear 5%", self.events())

    def test_a_server_we_already_have_an_order_on_is_not_rented_again(self):
        # 10 November: a paused spot order of ours on 114311 was bid on again; Clore said you_already_have_spot_order.
        self.live(oid="77", kind="spot")                       # our order on server 5
        self.x.st["clore"]["orders"]["77"]["paused_since"] = self.clock[0]
        self.market(self.server(5, spot=1.0), self.server(6, gpu="1x NVIDIA GeForce RTX 3080", od=1.5))
        self.x.cfg["clore_max"] = 3
        self.x.clore_round(self.clock[0])
        self.assertEqual([b["renting_server"] for b in self.creates()], [6])

    def test_an_outbid_spot_server_is_set_aside_and_the_next_offer_rented(self):
        # 10 November: the first live search tried only a 4070 Ti outbid above what cleared, and would have tried it
        # again every 10 min, never reaching the 3080 behind it.
        self.market(self.server(5, spot=2.0), self.server(6, gpu="1x NVIDIA GeForce RTX 3080", od=1.5))
        self.http.on("POST", r"create_order", lambda b: (200, {"error": "below_min_raise_step", "min_price": 5.4,
                                                               "code": 6}) if b["renting_server"] == 5 else (200, {"code": 0}))
        self.x.clore_round(self.clock[0])
        self.assertEqual([b["renting_server"] for b in self.creates()], [5, 6])
        self.assertIn("6", self.x.st["clore"]["pending"])
        self.assertIn("5", self.x.st["clore"]["outbid"])

    def test_the_new_order_is_adopted_and_started_once_over_ssh(self):
        self.x.cfg["xmr_wallet"] = "8" + "a" * 94
        self.market(self.server(5, od=3.0, cpus="16/32"))
        self.x.clore_round(self.clock[0])
        order = {"id": 77, "si": 5, "price": 3.0, "spend": 0.0, "online": True, "paused": False,
                 "pub_cluster": ["n1.de.clorecloud.net"], "tcp_ports": ["22:2773"]}
        self.http.on("GET", r"clore\.ai/v1/my_orders", (200, {"code": 0, "orders": [order]}))
        self.tick()
        self.assertIn("CREATED clore-77 on Clore: 4080, US, server 5, on demand at $0.125/hr", self.events())
        self.assertEqual(len(self.ssh), 1)
        args = self.ssh[0]
        self.assertEqual(args[args.index("-p") + 1], "2773")
        self.assertIn("root@n1.de.clorecloud.net", args)
        script = w.base64.b64decode(re.search(r"echo (\S+) \| base64 -d", args[-1]).group(1)).decode()
        self.assertIn('curl -fsSL --http1.1 -C - --connect-timeout 20 -o $D/rel/$f "$REL/$f"', script)
        self.assertIn("touch $D/setup", script)
        self.assertIn("apt-get install -y -qq curl ca-certificates procps jq", script)   # box.sh needs jq for a core
        self.assertIn("s/^WORKER=__WORKER__$/WORKER=clore-77/", script)
        self.assertIn("--cpu-threads 8", script)                    # 32 threads: Monero on 8
        self.tick(10)
        self.assertEqual(len(self.ssh), 1)                          # started once

    def test_a_failed_start_is_tried_again_in_5_min_up_to_3_times(self):
        self.rc = 255
        self.live()
        self.tick(30)
        self.assertEqual(len(self.ssh), 3)

    def test_no_monero_under_8_cpu_threads(self):
        rec, _ = self.live()
        rec["threads"] = 4
        self.x.cfg["xmr_wallet"] = "8" + "a" * 94
        self.tick()
        self.assertNotIn("--xmr-address", w.base64.b64decode(re.search(r"echo (\S+) \|", self.ssh[0][-1]).group(1)).decode())

    def test_a_box_under_the_keep_bar_after_10_min_of_readings_is_cancelled_and_listed(self):
        self.live()
        self.http.on("POST", r"cancel_order", (200, {"code": 0}))
        self.tick(10, ths=199)
        self.assertEqual(self.http.made("POST", r"cancel_order"), [])
        self.tick(12, ths=90)                                       # its last 10 min at 90 TH/s: a loss
        self.assertEqual(self.http.made("POST", r"cancel_order")[0][2], {"id": 77})
        rec = self.x.st["clore"]["orders"]["77"]
        self.assertTrue(rec["ended"])
        self.assertLess(self.x.st["clore"]["bad"]["5"]["ths"], 120)   # judged on its last 10 min
        self.assertIn("CANCELLED clore-77 on Clore (4080, US, server 5): earns", self.events())
        self.assertGreater(rec["prl"], 0)

    def test_a_box_that_clears_the_keep_bar_stays(self):
        self.live()
        self.tick(30, ths=199)
        self.assertEqual(self.http.made("POST", r"cancel_order"), [])

    def test_no_reading_40_min_after_it_came_online_cancels(self):
        self.live()
        self.http.on("POST", r"cancel_order", (200, {"code": 0}))
        self.tick(40)                                               # online from the first round: 39 min
        self.assertEqual(self.http.made("POST", r"cancel_order"), [])
        self.tick(1)
        self.assertIn("no mining reading 40 min after it came online", self.events())
        self.assertIsNone(self.x.st["clore"]["bad"]["5"]["ths"])

    def test_a_spot_order_outbid_for_15_min_is_cancelled(self):
        self.live(paused=True, tcp_ports=None, pub_cluster=None)
        self.http.on("POST", r"cancel_order", (200, {"code": 0}))
        self.tick(15)                                               # paused from the first round: 14 min
        self.assertEqual(self.http.made("POST", r"cancel_order"), [])
        self.tick(1)
        self.assertIn("outbid on spot for 15 min", self.events())

    def test_an_order_gone_from_clore_ends(self):
        rec, _ = self.live()
        self.http.on("GET", r"clore\.ai/v1/my_orders", (200, {"code": 0, "orders": []}))
        self.tick()
        self.assertTrue(rec["ended"])

    def test_spend_is_counted_per_day(self):
        rec, order = self.live()
        order["spend"] = 0.4
        self.tick()
        order["spend"] = 0.7
        self.tick()
        day = w.dt.datetime.fromtimestamp(self.clock[0], w.NY).strftime("%Y-%m-%d")
        self.assertAlmostEqual(self.x.st["clore"]["day"][day], 0.7)

    def test_the_report_shows_a_clore_box_and_counts_it_in_the_all_row(self):
        rec, _ = self.live()
        self.x.write_report()
        report = open(os.path.join(TMP, "report.md"), encoding="utf-8").read()
        self.assertIn(f"| ☁️{w.NB}4080{w.NB}Clore | ⏳ | 0.12 | — |", report)   # waiting for its first reading
        self.tick(5, ths=199)
        self.x.write_report()
        report = open(os.path.join(TMP, "report.md"), encoding="utf-8").read()
        self.assertIn(f"| ☁️{w.NB}4080{w.NB}Clore | 199 | 0.12 |", report)
        self.assertIn("| **All** | **199** | **0.12** |", report)
        rec["ended"] = self.clock[0]
        self.x.write_report()
        report = open(os.path.join(TMP, "report.md"), encoding="utf-8").read()
        self.assertIn(f"| Ended{w.NB}×1 |", report)                            # it joins the Ended row

    def test_a_clore_boxs_prl_comes_from_kryptex_once_its_chart_shows_work(self):
        # 10 November: the founder asked why the Clore row's PRL and XMR were starred; the Salad boxes show Kryptex's.
        rec, _ = self.live()
        self.tick(5, ths=199)
        self.x.write_report()
        report = open(os.path.join(TMP, "report.md"), encoding="utf-8").read()
        row = [l for l in report.splitlines() if "Clore |" in l][0]
        self.assertTrue(row.rstrip(" |").endswith("*"))                         # the estimate, until Kryptex counts
        asked = []
        self.http.on("GET", r"prl/api/v1/miner/chart/.*/clore-77-g0",
                     lambda b: asked.append(1) or (200, [{"timestamp": ms, "valid": 4}, {"timestamp": ms + 600_000, "valid": 6}]))
        ms = int(rec["created"]) * 1000
        self.clock[0] += 300
        self.x.clore_kx(self.clock[0])
        self.assertEqual(asked, [1])
        per_share = self.x.prl_unit() * 2 ** 21
        self.assertAlmostEqual(rec["kx_gross"], 10 * per_share)
        self.x.write_report()
        report = open(os.path.join(TMP, "report.md"), encoding="utf-8").read()
        row = [l for l in report.splitlines() if "Clore |" in l][0]
        self.assertTrue(row.endswith(f"| {10 * per_share * self.x.cfg['kryptex_pay']:.3f} |"))   # Kryptex's count, no star


class TestClorePause(unittest.TestCase):
    def test_it_waits_only_the_rest_of_3_seconds_since_the_last_call(self):
        # Every Clore call slept 3 s, so a round with several calls stood still for 12-15 s.
        clock, slept = [1000.0], []
        real_sleep, real_mono, last = w.time.sleep, w.time.monotonic, w._clore_last[0]
        w.time.sleep = lambda s: slept.append(round(s, 3)) or clock.__setitem__(0, clock[0] + s)
        w.time.monotonic = lambda: clock[0]
        self.addCleanup(setattr, w.time, "sleep", real_sleep)
        self.addCleanup(setattr, w.time, "monotonic", real_mono)
        self.addCleanup(w._clore_last.__setitem__, 0, last)
        w._clore_last[0] = 0.0
        w.clore_pause()
        self.assertEqual(slept, [])                 # long since the last call: no wait
        clock[0] += 1
        w.clore_pause()
        self.assertEqual(slept, [2.0])              # 1 s since: the other 2


class TestVast(Base):
    """Renting Vast.ai interruptible instances (founder, 11 November: funded Vast with $50 for it)."""
    def setUp(self):
        super().setUp()
        real_env = w.user_env
        w.user_env = lambda n: "vk" if n == "VAST_API_KEY" else real_env(n)
        self.addCleanup(setattr, w, "user_env", real_env)
        # Most tests bid 10% over Vast's least; test_a_spot_bid_is_the_most_that_leaves_the_bid_margin checks the default.
        self.x.cfg.update(vast=True, min_margin=0.05, keep_margin=0.02, vast_bid_margin=None)
        self.x.st["xmr_mkt"] = {"t": T0, "price": 550.0, "per_hash": 1e-13, "usd_khs_hr": 0.0005}
        self.board = []
        self.http.on("GET", r"/api/miners", lambda b: (200, {"miners": self.board}))
        self.http.on("PUT", r"vast\.ai/api/v0/asks/", lambda b: (200, {"success": True, "new_contract": 900}))
        self.http.on("DELETE", r"vast\.ai/api/v0/instances/", (200, {"success": True}))
        self.listed = []
        self.http.on("GET", r"vast\.ai/api/v1/instances/", lambda b: (200, {"instances": self.listed}))

    @staticmethod
    def offer(oid, gpu="RTX 4080", bid=0.10, machine=None, power=320.0, cpus=16.0):
        return {"id": oid, "machine_id": machine or oid + 1000, "gpu_name": gpu, "min_bid": bid,
                "storage_total_cost": 0.005, "gpu_max_power": power, "cpu_cores_effective": cpus,
                "geolocation": "Germany, DE"}

    def market(self, *offers):
        self.http.on("POST", r"vast\.ai/api/v0/bundles/", (200, {"offers": list(offers)}))

    def bids(self):
        return [(re.search(r"asks/(\d+)/", c[1]).group(1), c[2]) for c in self.http.made("PUT", r"vast\.ai/api/v0/asks/")]

    def live(self, status="running"):
        self.market(self.offer(5))
        self.x.vast_round(self.clock[0])
        self.listed = [{"id": 900, "actual_status": status}]
        return self.x.st["vast"]["inst"]["900"]

    def tick(self, minutes=1, ths=None):
        for _ in range(minutes):
            self.clock[0] += 60
            if ths is not None:
                self.board = [{"addr": self.x.cfg["wallet"], "worker": "vast-5-g0", "hash": ths, "xmrHashrate": 0}]
            self.x.vast_round(self.clock[0])

    def test_off_by_default(self):
        self.x.cfg["vast"] = w.DEFAULT_CFG["vast"]
        self.market(self.offer(5))
        self.x.vast_round(self.clock[0])
        self.assertFalse(w.DEFAULT_CFG["vast"])
        self.assertEqual(self.http.made("POST", r"vast\.ai"), [])

    def test_search_bids_on_the_best_offer_that_clears_and_skips_the_rest(self):
        self.x.st["vast"] = {"bad": {"1009": {"t": self.clock[0], "why": "no mining reading", "ths": None}}}
        self.market(self.offer(1, gpu="RTX 3090", bid=0.01),        # no measured rate
                    self.offer(2, bid=0.05, power=200.0),           # card capped at 200 W of a 4080's 320
                    self.offer(9, bid=0.05),                        # machine judged lately
                    self.offer(3, bid=0.21),                        # doesn't clear 5%
                    self.offer(4, bid=0.12),                        # clears, but makes less
                    self.offer(5, bid=0.10))
        self.x.vast_round(self.clock[0])
        (oid, body), = self.bids()
        self.assertEqual(oid, "5")
        self.assertEqual((body["price"], body["image"], body["disk"], body["label"]), (0.11, w.IMAGE, 10, "vast-5"))
        rec = self.x.st["vast"]["inst"]["900"]
        self.assertEqual((rec["machine"], rec["price_hr"]), (1005, 0.115))
        self.assertIn("CREATED vast-5 on Vast (instance 900): 4080, DE, machine 1005, spot at $0.115/hr", self.events())
        self.x.vast_round(self.clock[0] + 60)   # searches at most every 10 min
        self.assertEqual(len(self.bids()), 1)

    def test_an_answer_with_a_contract_counts_as_made_even_when_it_says_success_false(self):
        # 11 November: a 5090 bid came back success false with a contract; the instance was real.
        self.http.on("PUT", r"vast\.ai/api/v0/asks/", (200, {"success": False, "new_contract": 901}))
        self.market(self.offer(5), self.offer(6, bid=0.105))
        self.x.vast_round(self.clock[0])
        self.assertEqual(len(self.bids()), 1)                                # no second rental
        self.assertIn("901", self.x.st["vast"]["inst"])

    def test_a_chart_bucket_from_before_the_box_is_an_earlier_rentals(self):
        # A machine keeps its offer id between rentals, so vast-<offer>-g0 can carry an earlier box's work.
        rec = self.live()
        ms = int(rec["created"]) * 1000
        self.http.on("GET", r"prl/api/v1/miner/chart/.*/vast-5-g0",
                     (200, [{"timestamp": ms - 1_200_000, "valid": 50}, {"timestamp": ms, "valid": 6}]))
        self.clock[0] += 300
        self.x.clore_kx(self.clock[0], store="vast", recs="inst")
        self.assertAlmostEqual(rec["kx_gross"], 6 * self.x.prl_unit() * 2 ** 21)

    def test_a_rented_box_gets_the_release_its_options_need(self):
        self.x.cfg.update(box_ver="v0.5.13", follow_latest=False, xmr_wallet=XMR, xmr_kx=True)
        self.assertEqual(self.x.rented_ver(True), (self.x.cfg["xmr_kx_ver"], self.x.cfg["xmr_kx_host"])
                         if w.vnum(self.x.cfg["xmr_kx_ver"]) >= w.vnum(self.x.cfg["kryptex_ver"]) else
                         (self.x.cfg["kryptex_ver"], self.x.cfg["xmr_kx_host"]))
        self.x.cfg["xmr_kx"] = False
        ver, pool = self.x.rented_ver(True)
        self.assertIsNone(pool)                               # Monero to HeroMiners, as config says
        self.assertGreaterEqual(w.vnum(ver), w.vnum(self.x.cfg["xmr_ver"]))
        self.assertGreaterEqual(w.vnum(self.x.rented_ver(False)[0]), w.vnum(self.x.cfg["kryptex_ver"]))

    def test_the_onstart_script_fits_vasts_limit_and_carries_the_box_command(self):
        self.x.cfg["xmr_wallet"] = "8" + "a" * 94
        self.market(self.offer(5))
        self.x.vast_round(self.clock[0])
        on = self.bids()[0][1]["onstart"]
        self.assertLessEqual(len(on), 4048)
        script = w.gzip.decompress(w.base64.b64decode(on.split()[1])).decode()
        self.assertIn("WORKER=vast-5", script)
        self.assertIn("--xmr-address 8" + "a" * 94, script)        # 16 CPUs: Monero on 8 threads
        self.assertIn("touch $D/setup", script)                    # the download is skipped after a restart

    def test_a_spot_bid_is_the_most_that_leaves_the_bid_margin(self):
        # 11 November: bids 10% over Vast's least were stopped by higher bids within minutes, five boxes in an hour.
        self.x.cfg["vast_bid_margin"] = w.DEFAULT_CFG["vast_bid_margin"]
        self.market(self.offer(5, bid=0.10))
        self.x.vast_round(self.clock[0])
        earn = 199 * self.x.usd(True)
        self.assertEqual(self.bids()[0][1]["price"], round(earn * 0.85 - 0.005, 4))
        self.assertAlmostEqual(w.margin_of(earn, self.x.st["vast"]["inst"]["900"]["price_hr"]), 0.15, places=3)

    def test_a_bid_that_only_clears_at_vasts_least_goes_in_at_the_least(self):
        self.market(self.offer(5, bid=0.200))   # 10% over would be $0.225/hr with the disk, under 5%
        self.x.vast_round(self.clock[0])
        self.assertEqual(self.bids()[0][1]["price"], 0.201)

    def test_an_on_demand_offer_is_rented_when_it_makes_more_and_clears(self):
        # Founder, 11 November: "and also on demand if its profitable".
        od = dict(self.offer(7, gpu="RTX 4090", bid=0.0, power=450.0), dph_total=0.22)    # a 4090 at $0.22/hr clears, and makes more
        self.http.on("POST", r"vast\.ai/api/v0/bundles/",
                     lambda b: (200, {"offers": [self.offer(5)] if b["type"] == "bid" else [od]}))
        self.x.vast_round(self.clock[0])
        (oid, body), = self.bids()
        self.assertEqual(oid, "7")
        self.assertNotIn("price", body)                                      # no bid on demand
        rec = self.x.st["vast"]["inst"]["900"]
        self.assertEqual((rec["kind"], rec["price_hr"]), ("on-demand", 0.22))
        self.assertIn("on demand at $0.220/hr", self.events())

    def test_an_on_demand_offer_that_doesnt_clear_is_left(self):
        od = dict(self.offer(7, gpu="RTX 4090", bid=0.0, power=450.0), dph_total=0.38)    # 11 November's cheapest 4090
        self.http.on("POST", r"vast\.ai/api/v0/bundles/",
                     lambda b: (200, {"offers": [] if b["type"] == "bid" else [od]}))
        self.x.vast_round(self.clock[0])
        self.assertEqual(self.bids(), [])

    def test_the_caps_hold(self):
        day = w.dt.datetime.fromtimestamp(self.clock[0], w.NY).strftime("%Y-%m-%d")
        self.x.st["vast"] = {"day": {day: 10.0}}
        self.market(self.offer(5))
        self.x.vast_round(self.clock[0])
        self.assertEqual(self.http.made("POST", r"bundles"), [])
        self.x.st["vast"]["day"] = {day: 0.0}
        self.x.cfg["vast_day_cap"] = 2.0         # $0.115/hr is $2.76 a day
        self.x.vast_round(self.clock[0])
        self.assertEqual(self.bids(), [])
        self.x.cfg.update(vast_day_cap=10.0, vast_max=1)
        self.x.st["vast"]["search_t"] = 0
        self.live()
        self.x.st["vast"]["search_t"] = 0
        self.tick()
        self.assertEqual(len(self.bids()), 1)    # one live box fills vast_max 1

    def test_a_box_under_the_keep_bar_is_destroyed_and_its_machine_set_aside(self):
        rec = self.live()
        self.tick(12, ths=100)                    # 100 TH/s of a 4080 earns well under $0.115/hr
        self.assertEqual([c[1] for c in self.http.made("DELETE", r"vast")][-1:],
                         [w.VAST + "v0/instances/900/"])
        self.assertTrue(rec["ended"])
        self.assertEqual(self.x.st["vast"]["bad"]["1005"]["ths"], 100)
        self.assertIn("CANCELLED vast-5 on Vast", self.events())

    def test_a_box_that_mines_well_is_kept(self):
        rec = self.live()
        self.tick(15, ths=199)
        self.assertEqual(self.http.made("DELETE", r"vast"), [])
        self.assertFalse(rec.get("ended"))
        self.assertIn("STARTED vast-5 on Vast", self.events())

    def test_one_that_never_starts_is_destroyed_after_30_min(self):
        rec = self.live(status="loading")
        self.tick(29)
        self.assertFalse(rec.get("ended"))
        self.tick(1)
        self.assertIn("never started in 30 min", rec["end_reason"])

    def test_an_outbid_box_pays_its_disk_and_goes_after_15_min(self):
        rec = self.live()
        self.tick(5, ths=199)
        self.listed[0]["actual_status"] = "exited"
        self.tick(1)
        self.assertIn("NOTE vast-5 on Vast stopped (exited): likely outbid", self.events())
        spent = rec["spend"]
        self.tick(10)
        self.assertAlmostEqual(rec["spend"] - spent, 10 / 60 * 0.005)   # the disk alone while stopped
        self.assertFalse(rec.get("ended"))
        self.tick(5)
        self.assertEqual(rec["end_reason"], "stopped (outbid) for 15 min")

    def test_one_no_longer_listed_ends(self):
        rec = self.live()
        self.listed = []
        self.tick(5)
        self.assertFalse(rec.get("ended"))        # a new instance can take a moment to list
        self.tick(5)
        self.assertIn("ENDED vast-5 on Vast", self.events())

    def test_the_report_shows_a_vast_box_and_its_credit_lasting(self):
        rec = self.live()
        self.x.st["vast_bal"] = {"t": self.clock[0], "usd": 50.0}
        self.tick(5, ths=199)
        self.x.write_report()
        report = open(os.path.join(TMP, "report.md"), encoding="utf-8").read()
        self.assertIn(f"| ☁️{w.NB}4080{w.NB}Vast | 199 | 0.12 |", report)
        self.assertIn("| [Vast](https://vast.ai) | $50.00 | 18d |", report)
        rec["ended"] = self.clock[0]
        self.x.write_report()
        report = open(os.path.join(TMP, "report.md"), encoding="utf-8").read()
        self.assertIn(f"| Ended{w.NB}×1 |", report)
        self.assertIn("| [Vast](https://vast.ai) | $50.00 | idle |", report)


class TestSpot(Base):
    """Spot checks in fleet boxes (spot.sh, W.spot_pick, W.spotting, W.spot_end)."""
    COMMIT = "c" * 40

    def on(self, **kw):
        self.x.cfg.update(spot=True, spot_commit=self.COMMIT, spot_restart=True, **kw)

    def command(self, g):
        return [c for c in self.http.calls if c[0] == "POST" and re.search("/containers$", c[1])
                and c[2]["name"] == g["name"]][0][2]["container"]["command"][2]

    @staticmethod
    def bench_lines(ours, peak, srb, ozm, n=20):
        out = ["[bench] 08:02:00 card NVIDIA GeForce RTX 4080, 580.1, 320 W, 320 W, 16376 MiB, 8.9"]
        for k, v in (("ours", ours), ("peak", peak), ("srb", srb), ("ozm", ozm)):
            out += [f"[bench] 08:03:00 sample {k} t={15 * i} hs={v * 1e12:.0f} acc=1 rej=0" for i in range(n)]
        return out + ["[bench] 08:30:00 all done"]

    def spot_round(self, g, lines, mach="m1"):
        self.http.on("GET", f"/containers/{g['name']}", (200, {"current_state": {"status": "running"}}))
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": mach, "state": "running"}]}))
        items = [{"text_log": l, "time": w.dt.datetime.fromtimestamp(self.clock[0] + 60 + i, w.dt.timezone.utc)
                  .strftime("%Y-%m-%dT%H:%M:%SZ"),
                  "resource": {"labels": {"container_group_name": g["name"], "machine_id": mach}}}
                 for i, l in enumerate(lines)]
        self.http.on("POST", "/log-entries", (200, {"items": items}))
        self.clock[0] += 120
        self.x.round()

    def test_off_by_default(self):
        g = self.group()
        self.assertNotIn("spot.sh", self.command(g))
        self.assertFalse(w.DEFAULT_CFG["spot"])

    def test_no_check_without_a_pinned_commit(self):
        self.x.cfg.update(spot=True)
        g = self.group()
        self.assertNotIn("spot.sh", self.command(g))

    def test_a_picked_group_runs_spot_sh_at_the_pinned_commit(self):
        self.on()
        g = self.group()
        c = self.command(g)
        self.assertIn(f"super3/llmjob/{self.COMMIT}/earn/tuning/salad/spot.sh", c)
        self.assertIn(f"SPOT_BENCH=https://raw.githubusercontent.com/super3/llmjob/{self.COMMIT}/earn/tuning/salad/bench.sh", c)
        self.assertIn("SPOT_AFTER_MIN=120 SPOT_ORDER=ours,peak,srb,ozm", c)
        self.assertIn("[ -f $D/spot.on ] \\&\\& continue", c)
        # Salad refuses a command holding "; curl" or "|| curl" (16 November: the first live test box got HTTP 400).
        self.assertNotRegex(c, r"(;|\|\|)\s*curl")

    def test_at_most_spot_max_groups_are_picked(self):
        self.on(spot_max=1)
        g1 = self.group()
        g2 = self.group(cls="RTX 2060 (6 GB)")
        self.assertIn("spot.sh", self.command(g1))
        self.assertNotIn("spot.sh", self.command(g2))

    def test_a_class_with_two_scored_checks_at_this_commit_is_not_picked(self):
        self.on()
        cls = "RTX 4080 (16 GB)"
        with open(os.path.join(TMP, "spot.jsonl"), "a", encoding="utf-8") as f:
            for c in (self.COMMIT, self.COMMIT, "d" * 40):
                f.write(json.dumps({"class": cls, "commit": c, "pct": 99.0}) + "\n")
        g1 = self.group(cls=cls)
        g2 = self.group(cls="RTX 2060 (6 GB)")
        self.assertNotIn("spot.sh", self.command(g1))          # two at this commit already
        self.assertIn("spot.sh", self.command(g2))
        os.remove(os.path.join(TMP, "spot.jsonl"))

    def test_one_scored_check_leaves_room_for_one_more_of_the_class(self):
        self.on()
        cls = "RTX 4080 (16 GB)"
        with open(os.path.join(TMP, "spot.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"class": cls, "commit": self.COMMIT, "pct": 99.0}) + "\n")
        g1 = self.group(cls=cls)
        g2 = self.group(cls=cls)
        self.assertIn("spot.sh", self.command(g1))
        self.assertNotIn("spot.sh", self.command(g2))         # the second data point is already being taken
        os.remove(os.path.join(TMP, "spot.jsonl"))

    def test_a_box_mining_steadily_gets_a_check_by_a_command_update(self):
        g = self.group()
        self.mine(g, "m1", 199, 10)
        self.on(spot_after_min=5)
        self.x.spot_sync([g], self.clock[0])
        patch = self.http.made("PATCH", f"/containers/{g['name']}")
        self.assertEqual(len(patch), 1)
        self.assertIn("spot.sh", patch[0][2]["container"]["command"][2])
        self.assertIn(g["name"], self.x.st["spot_names"])
        self.assertIn(f"SPOT PICK {g['name']} on PC m1", self.events())
        self.x.spot_sync([g], self.clock[0] + 3600)              # picked once
        self.assertEqual(len(self.http.made("PATCH", f"/containers/{g['name']}")), 1)

    def test_a_picked_box_whose_check_has_not_started_is_restarted_once(self):
        g = self.group()
        self.mine(g, "m1", 199, 10)
        self.on(spot_after_min=5)
        self.x.spot_sync([g], self.clock[0])
        self.x.spot_sync([g], self.clock[0] + 5 * 60)          # too soon
        self.assertEqual(self.http.made("POST", "/restart$"), [])
        self.x.spot_sync([g], self.clock[0] + 11 * 60)
        self.assertEqual(len(self.http.made("POST", "/restart$")), 1)
        self.assertIn(f"SPOT RESTART {g['name']}", self.events())
        self.assertEqual(g["restart_t"], self.clock[0] + 11 * 60)   # judged afresh: no "no reading" move
        self.x.spot_sync([g], self.clock[0] + 30 * 60)         # once only
        self.assertEqual(len(self.http.made("POST", "/restart$")), 1)

    def test_a_pick_that_never_starts_after_its_restart_gives_its_place_up(self):
        g = self.group()
        self.mine(g, "m1", 199, 10)
        self.on(spot_after_min=5)
        t = self.clock[0]
        self.x.spot_sync([g], t)
        self.x.spot_sync([g], t + 11 * 60)                     # restarted
        self.x.spot_sync([g], t + 35 * 60)                     # 24 min after the restart: still waiting
        self.assertIn(g["name"], self.x.st["spot_names"])
        self.x.spot_sync([g], t + 42 * 60)
        self.assertNotIn(g["name"], self.x.st["spot_names"])
        self.assertIn(f"SPOT DROP {g['name']}", self.events())
        self.assertTrue(g["spot_done"])                        # not picked again

    def test_a_box_salad_restarted_after_its_pick_is_not_restarted_again(self):
        g = self.group()
        self.mine(g, "m1", 199, 10)
        self.on(spot_after_min=5)
        t = self.clock[0]
        self.x.spot_sync([g], t)
        g["restart_t"] = t + 3 * 60                             # Salad restarted it with the check
        self.x.spot_sync([g], t + 11 * 60)
        self.assertEqual(self.http.made("POST", "/restart$"), [])

    def test_a_picked_box_on_another_pc_is_not_restarted(self):
        g = self.group()
        self.mine(g, "m1", 199, 10)
        self.on(spot_after_min=5)
        t = self.clock[0]
        self.x.spot_sync([g], t)
        g["machine"] = "m2"                                     # it moved: spot.sh runs afresh there
        self.x.spot_sync([g], t + 11 * 60)
        self.assertEqual(self.http.made("POST", "/restart$"), [])

    def test_a_box_whose_check_started_is_not_restarted(self):
        g = self.group()
        self.mine(g, "m1", 199, 10)
        self.on(spot_after_min=5)
        t = self.clock[0]
        self.x.spot_sync([g], t)
        g["spot_started"] = t + 6 * 60
        self.x.spot_sync([g], t + 11 * 60)
        self.assertEqual(self.http.made("POST", "/restart$"), [])

    def test_a_box_whose_check_is_over_loses_spot_sh_from_its_command(self):
        g = self.group()
        self.mine(g, "m1", 199, 10)
        self.on(spot_after_min=5)
        t = self.clock[0]
        self.x.spot_sync([g], t)                                # picked: spot.sh added
        g["spot_since"] = t + 60
        self.x.spot_sync([g], t + 120)                          # racing: left alone
        self.assertEqual(len(self.http.made("PATCH", f"/containers/{g['name']}")), 1)
        self.x.st["spot_names"].remove(g["name"])               # scored
        g["spot_since"], g["spot_done"] = None, t + 30 * 60
        self.x.spot_sync([g], t + 31 * 60)
        patch = self.http.made("PATCH", f"/containers/{g['name']}")
        self.assertEqual(len(patch), 2)
        self.assertNotIn("spot.sh", patch[-1][2]["container"]["command"][2])
        self.assertFalse(g["spot_cmd"])
        self.assertIn(f"SPOT OFF {g['name']}", self.events())
        self.x.spot_sync([g], t + 60 * 60)                      # once
        self.assertEqual(len(self.http.made("PATCH", f"/containers/{g['name']}")), 2)

    def test_no_restart_while_spot_restart_is_off(self):
        g = self.group()
        self.mine(g, "m1", 199, 10)
        self.on(spot_after_min=5)
        self.x.cfg["spot_restart"] = False
        t = self.clock[0]
        self.x.spot_sync([g], t)
        self.x.spot_sync([g], t + 11 * 60)
        self.assertEqual(self.http.made("POST", "/restart$"), [])
        self.assertFalse(w.DEFAULT_CFG["spot_restart"])

    def test_a_box_not_mining_steadily_is_not_picked(self):
        g = self.group()
        self.mine(g, "m1", 199, 2)
        self.mine(g, "m1", 0, 1)
        self.on(spot_after_min=1)
        self.x.spot_sync([g], self.clock[0])
        self.assertEqual(self.http.made("PATCH", f"/containers/{g['name']}"), [])

    def test_a_box_that_already_had_a_check_is_not_picked_again(self):
        g = self.group()
        self.mine(g, "m1", 199, 10)
        g["spot_done"] = self.clock[0]
        self.on(spot_after_min=5)
        self.x.spot_sync([g], self.clock[0])
        self.assertEqual(self.http.made("PATCH", f"/containers/{g['name']}"), [])

    def test_the_rules_wait_while_a_box_tests(self):
        g = self.group()
        self.step(g, 1, "m1")
        self.mine(g, "m1", 199, 5)
        g.update(spot_since=self.clock[0], spot_pc="m1", spot_lines=[])
        self.step(g, 30, "m1")                                 # 30 min with no reading: our miner is stopped
        self.assertFalse(self.http.made("POST", "/reallocate"))
        self.assertIsNone(g["ended"])

    def test_a_check_with_no_end_line_is_over_after_50_min(self):
        g = self.group()
        self.step(g, 1, "m1")
        self.mine(g, "m1", 199, 5)
        g.update(spot_since=self.clock[0], spot_pc="m1", spot_lines=[])
        self.step(g, 51, "m1")
        self.assertIsNone(g["spot_since"])
        self.assertIn("no end line in 50 min", self.events())
        self.assertEqual(g["restart_t"], g["spot_done"])       # judged afresh from the check's end

    def test_a_finished_check_is_scored_and_the_box_judged_afresh(self):
        self.on()
        g = self.group()
        self.spot_round(g, [])                                  # it gets its PC, and mines a while
        self.spot_round(g, ["[spot] start 08:01:00"] + self.bench_lines(210.0, 212.0, 211.0, 205.0)
                        + ["[spot] end 08:31:00 done"])
        ev = self.events()
        self.assertIn(f"SPOT START {g['name']} on PC m1", ev)
        self.assertIn(f"SPOT {g['name']} on PC m1 (NVIDIA GeForce RTX 4080): done; ours 210.0, PeakMiner 212.0, "
                      "SRBMiner 211.0, OneZeroMiner 205.0; 99.1% of the best competitor", ev)
        rec = json.loads(open(os.path.join(TMP, "spot.jsonl"), encoding="utf-8").read().splitlines()[-1])
        self.assertEqual((rec["pc"], rec["class"], round(rec["pct"], 1)), ("m1", g["class"], 99.1))
        self.assertIsNone(g["spot_since"])
        self.assertEqual((g["restart_pc"], g["restart_t"]), ("m1", g["spot_done"]))
        self.assertNotIn(g["name"], self.x.st.get("spot_names", []))

    def test_a_skipped_check_frees_its_place(self):
        self.on(spot_max=1)
        g = self.group()
        self.spot_round(g, ["[spot] skip 10:01:00 miner not steady"])
        self.assertIn("SPOT SKIP", self.events())
        self.assertEqual(self.x.st["spot_names"], [])

    def test_lines_from_another_pc_dont_start_a_check(self):
        self.on()
        g = self.group()
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": "m2", "state": "running"}]}))
        self.spot_round(g, ["[spot] start 08:01:00"], mach="m2")
        g2 = self.x.st["groups"][g["name"]] if g["name"] in self.x.st["groups"] else g
        self.assertTrue(g2.get("spot_since"))                  # its own PC: started
        g2.update(spot_since=None)
        self.http.on("GET", "/instances", (200, {"instances": [{"id": "i1", "machine_id": "m2", "state": "running"}]}))
        items = [{"text_log": "[spot] start 08:05:00", "time": "2027-01-15T08:05:00Z",
                  "resource": {"labels": {"container_group_name": g["name"], "machine_id": "m9"}}}]
        self.http.on("POST", "/log-entries", (200, {"items": items}))
        self.clock[0] += 120
        self.x.round()
        self.assertFalse(g2.get("spot_since"))                 # a PC it isn't on

    def test_the_score_matches_bench_py(self):
        spec = importlib.util.spec_from_file_location("bench_spot", os.path.join(HERE, "bench.py"))
        b = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(b)
        lines = self.bench_lines(150.0, 152.0, 151.0, 149.0)
        plain = w.spot_score(lines)["miners"]["ours"]
        for t, same in ((0, True), (75, False)):    # no rate yet: left out in the first minute, 0 after it
            more = lines[:1] + [f"[bench] 08:03:00 sample ours t={t} hs=? acc=0 rej=0"] + lines[1:]
            got = w.spot_score(more)
            parsed = b.parse(tuple(more))
            for k in ("ours", "peak", "srb", "ozm"):
                self.assertAlmostEqual(got["miners"][k], b.figure(parsed["miners"][k])[0])
            self.assertEqual(got["miners"]["ours"] == plain, same)

    @needs_sh
    def test_spot_sh_runs_bench_sh_and_mines_again(self):
        # spot.sh as box.sh sources it, with box.sh's functions stubbed, a fake bench.sh, and no waiting.
        d = tempfile.mkdtemp()
        stub = os.path.join(d, "bin")
        os.makedirs(stub)
        for name, body in {"sleep": "exit 0", "pkill": "exit 0", "pgrep": "exit 0",
                           "curl": 'while [ $# -gt 1 ]; do [ "$1" = -o ] && out=$2; shift; done; cp "$1" "$out"'}.items():
            with open(os.path.join(stub, name), "w", newline="\n") as f:
                f.write("#!/bin/sh\n" + body + "\n")
            os.chmod(os.path.join(stub, name), 0o755)
        fake = os.path.join(d, "fake-bench.sh")
        with open(fake, "w", newline="\n") as f:
            f.write('echo "[bench] 08:00:00 card RTX 4080, 580, 320 W"\necho "ORDER=$ORDER OURS_REL_DIR=$OURS_REL_DIR"\n'
                    'echo "[bench] 08:00:01 sample ours t=0 hs=2e14 acc=0 rej=0"\necho "[bench] 08:00:02 all done"\n')
        with open(os.path.join(d, "g0.log"), "w", newline="\n") as f:
            f.write("".join("201.0 TH/s · 1 accepted\n" for _ in range(600)))
        script = (f'D={d}; N=1; W=prl1x; VER=v0.7.3; now() {{ echo 08:00:00; }}\n'
                  f'stop_gpu() {{ echo "stop $1" >> $D/calls; }}\nstart_gpu() {{ echo "start $1 $2" >> $D/calls; }}\n'
                  f'echo \'{{"core":"release"}}\' > $D/g0.cfg\n'
                  f'SPOT_AFTER_MIN=0 SPOT_ORDER=ours,peak SPOT_BENCH={fake}\n. {os.path.join(HERE, "spot.sh")}\nwait\n')
        env = dict(os.environ, PATH=stub + os.pathsep + os.environ["PATH"])
        out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env, timeout=60).stdout
        self.assertIn("[spot] start 08:00:00", out)
        self.assertIn("[bench] 08:00:01 sample ours t=0 hs=2e14 acc=0 rej=0", out)
        self.assertIn("[spot] end 08:00:00 done", out)
        self.assertNotIn("ORDER=", out)                         # only bench.sh's [bench] lines reach the log
        calls = open(os.path.join(d, "calls")).read()
        self.assertEqual(calls, 'stop 0\nstart 0 {"core":"release"}\n')
        self.assertTrue(os.path.exists(os.path.join(d, "spot.done")))
        self.assertFalse(os.path.exists(os.path.join(d, "spot.on")))
        self.assertIn(f"ORDER=ours,peak OURS_REL_DIR={d}/rel", open(os.path.join(d, "spot.log")).read())


if __name__ == "__main__":
    unittest.main()
