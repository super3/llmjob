#!/usr/bin/env python3
# Runs earn/tuning/benchmark.md's GTX 10- and 16-series benchmark on Salad: one high-priority box at a time, card class by
# card class from the top of the tables, two PCs per card. Each box runs bench.sh (PeakMiner, SRBMiner and our
# miner, 5 minutes each after a warm-up; on RTX also OneZeroMiner, since 9 November) and prints "[bench]" lines,
# which this reads from Salad's logs. Each miner's figure is the mean of the hashrate it displayed in its 15 s
# samples over its whole run, startup included (figure). Every 15
# minutes it writes both tables, filled so far, with what the box is doing now, to bench_status.md and a STATUS
# line to bench.log. State is in bench.json, so a restart carries on. Uses the watcher's Salad client; groups are
# named "bench-...", which the watcher's sweep and guard.py leave alone (they only touch "biz-").
# BENCH_SET=amd runs the Radeon cards instead (our HIP core against SRBMiner), in one run or two lanes.
# BENCH_SET=rtx reruns the RTX 20- to 50-series rows on Salad PCs, one lane a series.
# `bench.py table [STATE...]` prints the set's whole table from its lanes' state files.
import functools, json, os, re, subprocess, sys, time, importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("watcher", os.path.join(HERE, "watcher.py"))
w = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(w)
_lspec = importlib.util.spec_from_file_location("testlease", os.path.join(HERE, "testlease.py"))
lease = importlib.util.module_from_spec(_lspec)
_lspec.loader.exec_module(lease)

# BENCH_SET picks the cards: "gtx" (the GTX 10- and 16-series), "amd" (the Radeon cards) or "rtx" (the RTX 20- and
# 30-series). Each set has its own state, status and log files, so two runs never share a place in a plan.
SET = os.environ.get("BENCH_SET", "gtx")
# BENCH_LANE (AMD: "a", "b" or "c"; RTX: "20", "30", "40" or "50") splits the set into runs that go at the same time, one Salad
# slot each. Each lane has its own files and group names and takes its own classes. No lane: the whole set in one
# run. The RX 7800 XT was lane a's last class until 22 October; it has a lane of its own so a third slot can take it.
LANE = os.environ.get("BENCH_LANE", "")
# BENCH_PART: a second run of a lane's rows (with BENCH_CLASSES naming the classes it takes), in files and group
# names of its own, so a slot that is done with its own lane can take some of another lane's classes.
PART = os.environ.get("BENCH_PART", "")
# BENCH_TAG: a word put in every group name of the run ("n12-" makes bench-n12-40-rtx4090-1). Salad keeps a deleted
# group's name for days and refuses it to a new one (name_conflict, then 404 on a GET), so a rerun of a set whose
# names an earlier run used would pass over each name in turn (12 November: bench-40-rtx4090-1 and -1r1).
TAG = os.environ.get("BENCH_TAG", "")
# BENCH_PREFIX: what every group name starts with, "bench-" by default. A run that shares an org with other agents'
# groups takes a prefix of its own ("b1114-", 14 November), so its groups are told apart by name.
PREFIX = os.environ.get("BENCH_PREFIX", "bench-")
# A t<slot>-<agent>- prefix (t6-bnv2030-) makes a leased run in llmjob2 (testlease.py; README.md, "Test-box
# leases"): it needs that agent's lease on that slot, records each group in it (creating, live, deleting, then out),
# refreshes the heartbeat on every poll and deletes with the verified delete, so the reaper can tell its boxes apart.
LEASED = lease.parse_prefix(PREFIX)
LANES = {"amd": {"a": ["RX 9070 XT", "RX 9060 XT"], "b": ["RX 7900 XTX", "RX 7900 XT"], "c": ["RX 7800 XT"]},
         "rtx": {"20": ["RTX 2080 Ti", "RTX 2080", "RTX 2070 Super", "RTX 2070", "RTX 2060 Super", "RTX 2060"],
                 "30": ["RTX 3090 Ti", "RTX 3090", "RTX 3080 Ti", "RTX 3080", "RTX 3070 Ti", "RTX 3070", "RTX 3060 Ti",
                        "RTX 3060"],
                 "40": ["RTX 4090", "RTX 4090D", "RTX 4080 Super", "RTX 4080", "RTX 4070 Ti Super", "RTX 4070 Ti",
                        "RTX 4070 Super", "RTX 4070", "RTX 4060 Ti", "RTX 4060"],
                 "50": ["RTX 5090", "RTX 5080", "RTX 5070 Ti", "RTX 5070", "RTX 5060 Ti", "RTX 5060"]}}.get(SET, {})
NAME = f"bench{'' if SET == 'gtx' else '-' + SET}{'-' + LANE if LANE else ''}{PART}"
STATE, STATUS, LOG = (os.path.join(w.D, NAME + x) for x in (".json", "_status.md", ".log"))
COMMIT = os.environ.get("BENCH_COMMIT", "")   # the commit whose bench.sh the boxes run (pinned, like box.sh)
SRB_EXTRA = os.environ.get("BENCH_SRB_EXTRA", "")   # extra SRBMiner flags, e.g. --gpu-sensors-disable
# NVIDIA: every miner mines through sharetap.py, and each run ends with its shares decoded (bench.sh, TAP=1).
TAP = os.environ.get("BENCH_TAP", "") == "1"
# AMD set: the commit whose HIP core the boxes build (our miner there; the full SHA, which git fetch needs), and
# how long the hit check runs.
BASE_SHA = os.environ.get("BENCH_BASE_SHA") or COMMIT
VERIFY_SECS = int(os.environ.get("BENCH_VERIFY_SECS") or 600)
# BENCH_AMD_REL=1 (AMD set, with BENCH_VER and BENCH_BASE_SHA the release's commit): ours is the published release's
# CLI and pearl_core_hip.node, downloaded, not built. Releases have shipped that core since v0.6.8.
AMD_REL = os.environ.get("BENCH_AMD_REL", "") == "1"
# NVIDIA sets: our miner built on the box at BASE_SHA and run from source (bench.sh's OURS_SRC=1) rather than a
# release. BENCH_FOLD=1 runs it with --rotation-fold, and BENCH_NOFOLD=1 adds a second leg of the same build
# without it ("ours0", the old kernel), so each row shows both.
OURS_SRC = os.environ.get("BENCH_OURS_SRC", "") == "1"
FOLD = os.environ.get("BENCH_FOLD", "") == "1"
NOFOLD = os.environ.get("BENCH_NOFOLD", "") == "1"
# NVIDIA with OURS_SRC: every miner mines on bench.sh's stand-in pool at target 2^BENCH_VPOOL, which proves each
# share, so each run also gets the rate its shares prove ("credit" lines) beside the miner's own figure.
# BENCH_SECS sets each competitor's run length (bench.sh's SECS, 300). The audit of displayed against proved rates
# (16 Nov) runs longer legs, since a rate from n shares is only good to about 1/sqrt(n).
VPOOL = os.environ.get("BENCH_VPOOL", "")
# BENCH_VER: the release of ours an NVIDIA box downloads (bench.sh's VER, v0.6.13 by default), e.g. v0.7.8 for the
# 21 November rerun. With BENCH_VPOOL and no OURS_SRC the release's cores mine on the stand-in pool too, and
# BENCH_VERIFY_SECS (when set) runs bench.sh's hit check on each of them first.
VER = os.environ.get("BENCH_VER", "")
NV_VERIFY = os.environ.get("BENCH_VERIFY_SECS", "") if SET == "rtx" and VPOOL else ""
SECS = os.environ.get("BENCH_SECS", "")
# BENCH_VER: the release of ours an NVIDIA box downloads (bench.sh's VER, e.g. v0.7.8). Unset, bench.sh's own default.
REL_VER = os.environ.get("BENCH_VER", "")


@functools.lru_cache(maxsize=None)
def salad_dir(commit):
    """Where commit keeps these tools: earn/tuning/salad, or tuning/salad before they moved on 7 November. A commit
    this checkout doesn't have gets the new path."""
    if not commit:
        return "earn/tuning/salad"
    try:
        r = subprocess.run(["git", "-C", os.path.join(HERE, "..", "..", ".."), "cat-file", "-e",
                            f"{commit}:tuning/salad/bench.sh"], capture_output=True)
    except OSError:
        return "earn/tuning/salad"
    return "tuning/salad" if r.returncode == 0 else "earn/tuning/salad"
# Salad's AMD PCs run containers in WSL2 with the GPU behind /dev/dxg; the image brings its own ROCm (7.1 or later).
AMD_IMAGE = "rocm/dev-ubuntu-24.04:7.2"
MIN = 60
# Lanes share whatever Salad quota the watcher leaves. With room for one more box only, the lane that frees a
# replica took it back within the minute and the other waited: on 28 October the RTX 20 lane waited 55 minutes
# while the 30 lane ran three PCs. So a lane the quota turns away flags it in its own bench-<set>-<lane>.waiting.json
# until its box gets a PC, and a lane about to start a new box leaves the freed replica to the lane that has waited
# longest. A flag counts for TURN_MIN minutes after its lane's last refused try, so a lane that stopped holds no one
# back.
TURN_MIN = 3
HOSTS = 2               # PCs per card, as in earn/tuning/benchmark.md
MAX_TRIES = 10          # boxes per class before moving on (the 1070/1080/1080 Ti class may not show all three)
NO_PC_MIN = 30          # minutes to wait for a PC before moving on
RUN_MIN = 45            # minutes from a PC to "all done" before moving the box on
STATUS_MIN = 15

# Salad's class, the rows it can fill (earn/tuning/benchmark.md's order) and how long our miner runs (90 s where the release
# has no build for the card, 300 s where it does).
PLAN = [
    ("GTX 1070, 1080, 1080Ti (8 GB)", ["GTX 1080 Ti", "GTX 1080", "GTX 1070"], 90),
    ("GTX 1060 (6 GB)", ["GTX 1060"], 90),
    ("GTX 1050 Ti (4 GB)", ["GTX 1050 Ti"], 90),
    ("GTX 1660 Super (6 GB)", ["GTX 1660 Super"], 300),
    ("GTX 1660 (6 GB)", ["GTX 1660"], 300),
    ("GTX 1650 (4 GB)", ["GTX 1650"], 300),
]
# Cards a class also hands out that aren't rows of their own: recorded in their own row when they turn up, but not
# waited for. Salad's "GTX 1660" class gave a GTX 1660 Ti on 17 October.
EXTRA = {"GTX 1660 (6 GB)": ["GTX 1660 Ti"]}
SECTIONS = [("GTX 10-series (Pascal, sm_61, on Salad)", ["GTX 1080 Ti", "GTX 1080", "GTX 1070", "GTX 1060", "GTX 1050 Ti"]),
            ("GTX 16-series (Turing without tensor cores, sm_75, on Salad)",
             ["GTX 1660 Super", "GTX 1660 Ti", "GTX 1660", "GTX 1650"])]
MEM = {"GTX 1060": "6 GB", "GTX 1050 Ti": "4 GB", "GTX 1660 Super": "6 GB", "GTX 1660 Ti": "6 GB", "GTX 1660": "6 GB",
       "GTX 1650": "4 GB"}
if SET == "amd":
    # Our miner and SRBMiner, 5 minutes each. No release has an AMD build, so ours is the HIP core at BASE_SHA,
    # built on the box and run through the CLI from source after a hit check (bench.sh). PeakMiner has no Pearl
    # kernel for AMD and isn't run.
    PLAN = [("AMD RX 9070 XT (16GB)", ["RX 9070 XT"], 300), ("AMD RX 9060 XT (16GB)", ["RX 9060 XT"], 300),
            ("AMD RX 7900 XTX (24GB)", ["RX 7900 XTX"], 300), ("AMD RX 7900 XT (20GB)", ["RX 7900 XT"], 300),
            ("AMD RX 7800 XT (16GB)", ["RX 7800 XT"], 300)]
    EXTRA = {}
    SECTIONS = [("AMD Radeon (RDNA 3 and 4, on Salad)", ["RX 9070 XT", "RX 9060 XT", "RX 7900 XTX", "RX 7900 XT",
                                                         "RX 7800 XT"])]
    MEM = {"RX 9070 XT": "16 GB", "RX 9060 XT": "16 GB", "RX 7900 XTX": "24 GB", "RX 7900 XT": "20 GB",
           "RX 7800 XT": "16 GB"}
    # On a PC that has the image: setup 1-4 min (apt is the slow part), build under a minute, the hit check,
    # SRBMiner's device list up to 1 min, then the warm-up and two 5-minute runs, about 12 min with the pauses
    # between them. 16-19 min plus the check in all; 40 plus the check leaves 20 min for the image to download.
    # 50 with the default 10-minute check.
    RUN_MIN = 40 + -(-VERIFY_SECS // 60)
if SET == "rtx":
    # earn/tuning/benchmark.md's RTX 20- to 50-series rows, rerun on Salad PCs with every miner at its newest (bench.sh).
    # Five miners since 9 November, about 31 minutes of mining after the downloads, so a box gets an hour.
    RUN_MIN = 60
    if OURS_SRC:
        # The toolkit, the checkout and the build for one card: 8-15 minutes on a Salad PC. The leg without the
        # fold is 5 minutes more.
        RUN_MIN = 80 + (10 if NOFOLD else 0)
        # The stand-in pool runs the hit check first (VERIFY_SECS), and longer legs take longer: four legs a box.
        RUN_MIN += (-(-VERIFY_SECS // 60) if VPOOL else 0) + (4 * -(-(int(SECS) - 300) // 60) if SECS else 0)
    elif NV_VERIFY:
        # The release's hit check: up to two cores (CUDA 12 and 13) a box, each VERIFY_SECS plus loading.
        RUN_MIN += 2 * -(-int(NV_VERIFY) // 60) + 2
    # Salad has no 2060 Super or 2070 Super class, so those rows fill only if another class hands one out, and only
    # a 12 GB RTX 3060 class is run, as earn/tuning/benchmark.md's 3060 rows are 12 GB cards. It has no 3050 row.
    PLAN = [("RTX 2080 Ti (11 GB)", ["RTX 2080 Ti"], 300), ("RTX 2080 (8 GB)", ["RTX 2080"], 300),
            ("RTX 2070 (8 GB)", ["RTX 2070"], 300), ("RTX 2060 (6 GB)", ["RTX 2060"], 300),
            ("RTX 3090 Ti (24 GB)", ["RTX 3090 Ti"], 300), ("RTX 3090 (24 GB)", ["RTX 3090"], 300),
            ("RTX 3080 Ti (12 GB)", ["RTX 3080 Ti"], 300), ("RTX 3080 (10 GB)", ["RTX 3080"], 300),
            ("RTX 3070 Ti (8 GB)", ["RTX 3070 Ti"], 300), ("RTX 3070 (8 GB)", ["RTX 3070"], 300),
            ("RTX 3060 Ti (8 GB)", ["RTX 3060 Ti"], 300), ("RTX 3060 (12 GB)", ["RTX 3060"], 300),
            # Salad has no 4090D, 4080 Super or 4070 Super class either (EXTRA), and its 4060 Ti and 5060 Ti come in
            # 8 and 16 GB classes: the 16 GB ones had 4-6 times the PCs on 29 October.
            ("RTX 4090 (24 GB)", ["RTX 4090"], 300), ("RTX 4080 (16 GB)", ["RTX 4080"], 300),
            ("RTX 4070 Ti Super (16 GB)", ["RTX 4070 Ti Super"], 300), ("RTX 4070 Ti (12 GB)", ["RTX 4070 Ti"], 300),
            ("RTX 4070 (12 GB)", ["RTX 4070"], 300), ("RTX 4060 Ti (16 GB)", ["RTX 4060 Ti"], 300),
            ("RTX 4060 (8 GB)", ["RTX 4060"], 300),
            ("RTX 5090 (32 GB)", ["RTX 5090"], 300), ("RTX 5080 (16 GB)", ["RTX 5080"], 300),
            ("RTX 5070 Ti (16 GB)", ["RTX 5070 Ti"], 300), ("RTX 5070 (12 GB)", ["RTX 5070"], 300),
            ("RTX 5060 Ti (16 GB)", ["RTX 5060 Ti"], 300), ("RTX 5060 (8 GB)", ["RTX 5060"], 300)]
    EXTRA = {"RTX 2070 (8 GB)": ["RTX 2070 Super"], "RTX 2060 (6 GB)": ["RTX 2060 Super"],
             "RTX 4090 (24 GB)": ["RTX 4090D"], "RTX 4080 (16 GB)": ["RTX 4080 Super"],
             "RTX 4070 (12 GB)": ["RTX 4070 Super"]}
    SECTIONS = [("RTX 20-series (on Salad)", LANES["20"]), ("RTX 30-series (on Salad)", LANES["30"]),
                ("RTX 40-series (on Salad)", LANES["40"]), ("RTX 50-series (on Salad)", LANES["50"])]
    MEM = {"RTX 2060": "6 GB", "RTX 3060": "12 GB", "RTX 4060 Ti": "16 GB", "RTX 5060 Ti": "16 GB"}
ALL_SECTIONS = SECTIONS          # every row of the set, for `table`
if LANE in LANES:
    PLAN = [p for p in PLAN if p[1][0] in LANES[LANE]]
    # A section none of the lane's rows are in (RTX: the other series) isn't written at all.
    SECTIONS = [(t, [r for r in rows if r in LANES[LANE]]) for t, rows in SECTIONS
                if any(r in LANES[LANE] for r in rows)]
# A probe rather than a table: BENCH_CLASSES (Salad class names, ";" between them, as some names hold commas) runs
# only those classes of the set, and BENCH_HOSTS how many PCs per card (earn/tuning/benchmark.md's 2 by default).
ONLY = [c.strip() for c in os.environ.get("BENCH_CLASSES", "").split(";") if c.strip()]
if ONLY:
    PLAN = [p for p in PLAN if p[0] in ONLY]
HOSTS = int(os.environ.get("BENCH_HOSTS") or HOSTS)
# BENCH_SECOND=1: this run is a card's second PC, when each PC is a run of its own (BENCH_HOSTS=1) so they race at the
# same time. It takes the order the second PC takes (see order); without it both PCs would run ours first.
SECOND = 1 if os.environ.get("BENCH_SECOND", "") == "1" else 0
# BENCH_WANT: the table rows a probe is after (";" between them), when they are cards a class only sometimes hands
# out (EXTRA): a 4070 Super from the 4070 class (16 November, to replace a 14 November row). The class's boxes go
# on until each is recorded HOSTS times; a card that isn't wanted is still recorded, under its own row.
WANT = [r.strip() for r in os.environ.get("BENCH_WANT", "").split(";") if r.strip()]
# BENCH_WANT_ONLY=1: a card the class hands out that isn't in BENCH_WANT is moved on at once, not raced, so a hunt
# for a rare card (a 2060 Super from the 2060 class, 26 November) doesn't pay for races nobody asked for.
WANT_ONLY = bool(WANT) and os.environ.get("BENCH_WANT_ONLY", "") == "1"


def log(msg):
    line = f"{time.strftime('%H:%M', time.gmtime(w.now()))}Z {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def row_for(card, rows):
    """The table row a card name is, the whole name without "NVIDIA GeForce" or "AMD Radeon", so neither
    "GTX 1080 Ti" nor "GTX 1660 Ti" is read as the card without the Ti, nor "RX 7900 XTX" as "RX 7900 XT". Spaces don't
    count: nvidia-smi calls the 4090D "RTX 4090 D"."""
    c = re.sub(r"^(NVIDIA\s+)?(GEFORCE\s+)?(AMD\s+)?(RADEON\s+)?", "", card.strip().upper()).replace(" ", "")
    return next((r for r in rows if r.upper().replace(" ", "") == c), None)


def hit_check(body):
    """bench.sh's "hitcheck PASS|FAIL secs=600 hits=2202 verified=400 failed=0 salts=277" line, which can end in
    "why=..." (the first failed hit's reason) or "error=..." (no result from verify-hits.js)."""
    m = re.match(r"hitcheck (PASS|FAIL)\b(.*)", body)
    if not m:
        return None
    rest, out = m.group(2), {"pass": m.group(1) == "PASS"}
    free = re.search(r"\b(why|error)=(.*)$", rest)
    if free:
        out[free.group(1)] = free.group(2).strip()
        rest = rest[:free.start()]
    for k, v in re.findall(r"(\w+)=(\S+)", rest):
        out[k] = int(v) if v.isdigit() else None
    return out


# A share from a second card, in the last lines of SRBMiner, PeakMiner and OneZeroMiner (they number from 0):
# "GPU1[t0] share accepted", "GPU 1  lat 141ms", "GPU 1 Share accepted".
SECOND_CARD = re.compile(r"GPU ?[1-9]\d*(?:\[t\d+\])?\s+(?:[Ss]hare accepted|lat )")


def parse(lines):
    """A box's "[bench]" lines into what it did: the card, each miner's samples, end, exit, and whether it's done.
    On AMD also the PC's copy rate, the hit check, the core's commit and any miner the box left out, and why."""
    out = {"card": None, "miners": {}, "done": False, "fail": None, "phase": None, "copy": None, "hitcheck": None,
           "core": None, "loaded": None, "skipped": {}, "fold": {}, "built": [], "hitchecks": [],
           "checked": None, "second": False}
    for text in lines:
        m = re.search(r"\[bench\] \S+ (.*)", text)
        if not m:
            continue
        body = m.group(1).strip()
        if body.startswith("copy "):
            c = re.match(r"copy (\d+(?:\.\d+)?) GB/s", body)
            out["copy"] = float(c.group(1)) if c else None
        elif body.startswith("hitcheck "):
            # A release box checks up to two cores, and says "hitcheck <core> ..." around each: every result is
            # kept, and the last one stays in "hitcheck".
            h = hit_check(body)
            if re.match(r'hitcheck \S+ \{"device":\{"index":[1-9]', body):
                out["second"] = True
            dev = re.match(r'hitcheck \S+ \{"device":\{"index":0,"name":"([^"]+)"', body)
            if dev:
                out["checked"] = dev.group(1)      # the card the hit check ran on, for a box whose card line is lost
            if h is not None or not out["hitchecks"]:
                out["hitcheck"] = h
            if h is not None:
                out["hitchecks"].append(h)
        elif re.match(r"end (srb|peak|ozm):", body):
            out["second"] = out["second"] or bool(SECOND_CARD.search(body))
        elif body.startswith("skip "):
            s = re.match(r"skip (\w+): (.*)", body)
            if s:
                out["skipped"][s.group(1)] = s.group(2)
        elif body.startswith("fold "):
            # OURS_SRC: "fold ours rotation fold passed its check (...)", or "fold ours0 none".
            f = body.split(" ", 2)
            if len(f) == 3:
                out["fold"][f[1]] = f[2]
        elif body.startswith("built "):
            out["built"].append(body[6:])
        elif body.startswith("loaded "):
            # Our CLI's "Pearl core:" line, e.g. "CUDA 13 build; driver 621, ...": the label before the ";".
            out["loaded"] = body[7:].split(";")[0].strip() or None
        elif body.startswith("fetch ok "):
            out["core"] = body.split()[2]
        elif body.startswith("card "):
            f = [x.strip() for x in body[5:].split(",")]
            out["card"] = {"name": f[0], "driver": f[1] if len(f) > 1 else "", "power": f[2] if len(f) > 2 else "",
                           "mem": f[4] if len(f) > 4 else ""}
        elif body.startswith("FAIL "):
            out["fail"] = body[5:]
        elif body == "all done":
            out["done"] = True
        elif body.startswith("start "):
            out["phase"] = body
        elif body.startswith("sample "):
            s = re.match(r"sample (\w+) t=(\d+) hs=(\S+) acc=(\S+) rej=(\S+)(?: gpu=(\S*))?", body)
            if s:
                name, t, hs = s.group(1), int(s.group(2)), s.group(3)
                mm = out["miners"].setdefault(name, {"samples": []})
                try:
                    v = float(hs)
                    th = v / 1e12 if v > 1e9 else v
                except ValueError:
                    th = None
                # gpu= starts with the card's power draw in watts (nvidia-smi power.draw); "[N/A]" or empty is None.
                pw = (s.group(6) or "").split(",")[0]
                mm["samples"].append({"t": t, "th": th, "acc": s.group(4), "rej": s.group(5),
                                      "w": float(pw) if re.fullmatch(r"\d+(\.\d+)?", pw) else None})
                out["phase"] = f"{name} {t}s"
        elif body.startswith("retry "):
            # "retry ozm: no rate in 300s, restarting it": bench.sh ran that leg again. Its samples so far are kept
            # apart, and the figure comes from the second leg's.
            r = re.match(r"retry (\w+): (.*)", body)
            if r:
                mm = out["miners"].setdefault(r.group(1), {"samples": []})
                mm["retry"] = {"why": r.group(2), "first": mm["samples"]}
                mm["samples"] = []
        elif body.startswith("exited "):
            # "exited srb t=15:" with nothing after it: SRBMiner 3.8.6 quit with no output (9 November).
            e = re.match(r"exited (\w+) t=(\d+):\s*(.*)", body)
            if e:
                out["miners"].setdefault(e.group(1), {"samples": []})["exited"] = e.group(3)[:200] or "no output"
    return out


def whole_run(samples):
    """A miner's readings over its whole run, startup included, in TH/s. A sample with no reading ("hs=?") is left
    out: in the first minute the miner isn't showing a rate yet, and later it is a failed read of its API or log.
    Only a miner still without its first reading after a minute gets 0 for each such sample: it is slow to start.
    Until 22 December the first minute's counted as 0 too. SRBMiner's first one is sometimes missing, which took 5%
    off its 5-minute mean and put three of our rows above 100% (RX 9070 XT, RX 9060 XT, RTX 4080)."""
    out, seen = [], False
    for x in samples:
        if x["th"] is None:
            if not seen and x["t"] >= 60:
                out.append(0.0)
            continue
        seen = True
        out.append(x["th"])
    return out


def figure(m):
    """A miner's TH/s: the mean of every hashrate it displayed over its whole run, startup included, the same rule
    for every miner (the founder, 15 November). Until then ours was its mean after the first minute and a
    competitor's its last reading after the first minute."""
    if not m:
        return None, "not run"
    vals = whole_run(m.get("samples", []))
    # Only a miner that showed a rate for at least half of its run: one on a PC that loses the pool shows a rate
    # for its first seconds and 0 after (SRBMiner on a GTX 1660, 17 October).
    good = [v for v in vals if v > 0]
    if good and len(good) * 2 >= len(vals):
        return sum(vals) / len(vals), None
    return None, ("didn't start" if m.get("exited") and not m.get("samples") else "no rate")


def mean_watts(m):
    """A miner's mean power draw over its leg, in watts, from the power.draw in each sample's gpu=; None when the
    card reported none."""
    ws = [x["w"] for x in (m or {}).get("samples", []) if x.get("w") is not None]
    return round(sum(ws) / len(ws), 1) if ws else None


def late_mean(m):
    """The mean of a miner's rates after its first minute, the rule ours was scored by until 15 November. Shown under
    the table beside each row's figure (steady_note), because a miner that is slow to start scores low there."""
    late = [x["th"] for x in (m or {}).get("samples", []) if x["t"] >= 60 and x["th"]]
    return sum(late) / len(late) if late else None


def quota_refused(s, j):
    """Salad's answer when the organization's container replicas are all in use ("created_replicas_quota_exceeded"
    on a create, "replicas_quota_exceeded" on a start)."""
    return s == 400 and "quota_exceeded" in str((j or {}).get("type", "") if isinstance(j, dict) else j)


# The competitors, in the tables' column order. OneZeroMiner joined the RTX and AMD sets on 9 November; a result
# from before then has no figure for it and shows "not run". WildRig Multi ran for an afternoon and was dropped
# (the founder, 9 November): it mines NVIDIA cards through OpenCL, which Salad's WSL2 containers don't have, so it
# can't be measured on Salad. bench.sh can still run it (ORDER with "wild") where it can.
COMPETITORS = {"gtx": ("peak", "srb")}.get(SET, ("peak", "srb", "ozm"))
# Miners with no Pearl kernel for the set's cards: they mine nothing there, so their cells say 0 rather than
# "not run" (the founder, 9 November). PeakMiner has no AMD kernel and OneZeroMiner no AMD support.
UNSUPPORTED = {"amd": ("peak", "ozm")}.get(SET, ())
NAMES = {"peak": "PeakMiner", "srb": "SRBMiner", "wild": "WildRig", "ozm": "OneZeroMiner"}


def cell(v, why):
    return f"{v:.1f}" if v is not None else why


def steady_note(row, h):
    """The line under the table for one PC: each miner's mean after the first minute, and ours against the best of
    them. None for a result without them (from before 11 November)."""
    m = h.get("means") or {}
    theirs = {k: m[k] for k in COMPETITORS if m.get(k)}
    if not m.get("ours") or not theirs:
        return None
    best = max(theirs, key=theirs.get)
    return (f"- {row} `{h['machine'][:8]}` after the first minute: ours {m['ours']:.1f}, "
            + ", ".join(f"{NAMES[k]} {v:.1f}" for k, v in theirs.items())
            + f": {m['ours'] / theirs[best] * 100:.1f}% of {NAMES[best]}.")


def pc_note(row, h):
    """The line under the AMD table for one PC: its device copy rate, the hit check, and which miner went first.
    Hits a salt is hits / salts; the hit check's target makes it 8."""
    parts = [f"copy {h['copy']:.0f} GB/s" if h.get("copy") else "copy not measured"]
    hc = h.get("hitcheck")
    if hc:
        s = f"hit check {'PASS' if hc['pass'] else 'FAIL'}"
        if hc.get("hits") is not None:
            s += (f", {hc.get('verified')} of {hc['hits']} hits verified, {hc.get('failed')} failed, "
                  f"{hc.get('salts')} salts in {hc.get('secs')} s")
            if hc.get("salts"):
                s += f", {hc['hits'] / hc['salts']:.2f} hits a salt"
        if hc.get("why") or hc.get("error"):
            s += f" ({hc.get('why') or hc.get('error')})"
        parts.append(s)
    else:
        parts.append("no hit check")
    if h.get("order"):
        parts.append(("ours" if h["order"].startswith("ours") else "SRBMiner") + " ran first")
    return f"- `{h['machine'][:8]}` ({row}): " + "; ".join(parts) + "."


def render(st, sections=None):
    """Both tables, in earn/tuning/benchmark.md's shape, with what's filled so far. On AMD PeakMiner and OneZeroMiner
    aren't run and show 0, so "% of best" is ours against SRBMiner, and a line for each PC under the table
    gives its copy rate and hit check. Every set has a line for each PC with the rates after the first minute."""
    out = []
    for title, rows in sections or SECTIONS:
        # A section whose results have a leg without the rotation fold (BENCH_NOFOLD) shows it beside ours, and
        # how much faster the fold was.
        two = NOFOLD or any(h.get("ours0") for r in rows for h in st["results"].get(r, []))
        out += [f"## {title}", "", "| Card | Host | Machine ID | Ours | " + ("Ours, no fold | " if two else "")
                + " | ".join(NAMES[k] for k in COMPETITORS) + " | % of best |" + (" Fold gain |" if two else ""),
                "|---|---|---|---|" + ("---|" if two else "") + "---|" * len(COMPETITORS) + "---|"
                + ("---|" if two else "")]
        notes = [pc_note(r, h) for r in rows for h in st["results"].get(r, []) if SET == "amd"]
        notes += [n for r in rows for h in st["results"].get(r, []) if (n := steady_note(r, h))]
        for r in rows:
            hosts = st["results"].get(r, [])
            extra = any(r in e for e in EXTRA.values())
            for i in range(len(hosts) if extra else HOSTS):    # a card no class is for: only the hosts it had
                mem = f", {MEM[r]}" if r in MEM else ""
                if i >= len(hosts):
                    out.append(f"| {r} | Salad (— W{mem}) | — | not run | " + ("not run | " if two else "")
                               + "".join("0 | " if k in UNSUPPORTED else "not run | " for k in COMPETITORS) + "— |"
                               + (" — |" if two else ""))
                    continue
                h = hosts[i]
                # nvidia-smi says "[N/A]" on a PC whose driver doesn't report a power limit.
                p = re.sub(r"\.0+ W$", " W", h["power"]) if re.match(r"\d", h.get("power") or "") else "— W"
                o, ow = h["ours"]
                theirs = [tuple(h.get(k) or (None, "not run")) for k in COMPETITORS]
                best = max([v for v, _ in theirs if v] or [0])
                pct = f"{o / best * 100:.0f}%" if o and best else "—"
                o0 = tuple(h.get("ours0") or (None, "not run"))
                gain = f"{(o / o0[0] - 1) * 100:+.1f}%" if o and o0[0] else "—"
                out.append(f"| {r} | Salad ({p}{mem}) | {h['machine'][:8]} | {cell(o, ow)} | "
                           + (f"{cell(*o0)} | " if two else "")
                           + " | ".join("0" if k in UNSUPPORTED else cell(*x) for k, x in zip(COMPETITORS, theirs))
                           + f" | {pct} |" + (f" {gain} |" if two else ""))
        out.append("")
        if notes:
            out += notes + [""]
    return "\n".join(out)


def table(paths):
    """The set's whole table from several state files (two lanes'), their results put together."""
    st = {"results": {}}
    for p in paths:
        for row, hosts in ((w.load(p, None) or {}).get("results") or {}).items():
            st["results"].setdefault(row, []).extend(hosts)
    return render(st, ALL_SECTIONS)


class Bench:
    def __init__(self):
        self.st = w.load(STATE, None) or {"cls": 0, "tries": 0, "group": None, "results": {}, "seen": [],
                                         "notes": [], "status_t": 0}
        self.classes = {}

    def save(self):
        w.save(STATE, self.st)

    def class_id(self, name):
        if not self.classes:
            s, j = w.http("GET", f"{w.BASE}/gpu-classes")
            self.classes = {c["name"]: c["id"] for c in (j or {}).get("items", [])} if s == 200 else {}
        return self.classes.get(name)

    def plan(self):
        return PLAN[self.st["cls"]] if self.st["cls"] < len(PLAN) else None

    def full(self, rows):
        return all(len(self.st["results"].get(r, [])) >= HOSTS for r in (WANT or rows))

    def order(self):
        """Which miner goes first, and so gets the warm-up. GTX: by box. AMD and RTX: by how many PCs of the class
        are recorded, so its two PCs take turns (each gets a group of its own, see move_on). RTX alternates ours
        first and SRBMiner first, as earn/tuning/benchmark.md's "How a host is tested" does."""
        n = SECOND + sum(len(self.st["results"].get(r, [])) for r in self.plan()[1])
        if SET == "amd":
            return "ours,srb" if n % 2 == 0 else "srb,ours"
        if SET == "rtx" and NOFOLD:
            return "ours,ours0,peak,srb,ozm" if n % 2 == 0 else "srb,peak,ozm,ours0,ours"
        if SET == "rtx":
            return "ours,peak,srb,ozm" if n % 2 == 0 else "srb,peak,ozm,ours"
        return "peak,srb,ours" if self.st["tries"] % 2 == 0 else "srb,peak,ours"

    def command(self, ours_secs, order):
        if SECS:
            ours_secs = int(SECS)   # our legs as long as the others', so the two rates rest on as many shares
        raw =f"https://raw.githubusercontent.com/super3/llmjob/{COMMIT}/{salad_dir(COMMIT)}"
        url = f"{raw}/bench.sh"
        extra = f" SRB_EXTRA='{SRB_EXTRA}'" if SRB_EXTRA else ""
        if SET == "amd":
            # bench.sh builds and runs our core with amdtest.sh's functions, from the same commit, beside it.
            return (f"apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq curl ca-certificates >/dev/null 2>&1 && "
                    f"curl -fsSL {url} -o /root/bench.sh && curl -fsSL {raw}/amdtest.sh -o /root/amdtest.sh && "
                    f"W={self.wallet} ORDER={order} OURS_SECS={ours_secs} BASE_SHA={BASE_SHA} "
                    f"VERIFY_SECS={VERIFY_SECS}{extra}{f' AMD_REL=1 VER={REL_VER}' if AMD_REL and REL_VER else ''}"
                    f" bash /root/bench.sh 2>&1 | tee -a /root/bench.log")
        tap = f" && curl -fsSL {raw}/sharetap.py -o /root/sharetap.py" if TAP else ""
        src = ""
        if OURS_SRC:
            # bench.sh builds our core at BASE_SHA with nvtest.sh's setup, cuda and fetch, from the same commit.
            tap += f" && curl -fsSL {raw}/nvtest.sh -o /root/nvtest.sh"
            src = (f" OURS_SRC=1 BASE_SHA={BASE_SHA}{' FOLD=1' if FOLD else ''}"
                   f"{f' VPOOL={int(VPOOL)}' if VPOOL else ''}")
        elif VPOOL:
            # The release on the stand-in pool, which needs BASE_SHA for verify-pool.js and verify-hits.js.
            src = f" BASE_SHA={BASE_SHA} VPOOL={int(VPOOL)}{f' VERIFY_SECS={int(NV_VERIFY)}' if NV_VERIFY else ''}"
        if VER:
            src += f" VER={VER}"
        if SECS:
            src += f" SECS={int(SECS)}"
        return (f"apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq curl ca-certificates >/dev/null 2>&1 && "
                f"curl -fsSL {url} -o /root/bench.sh{tap} && W={self.wallet} ORDER={order} OURS_SECS={ours_secs}{extra}"
                f"{' TAP=1' if TAP else ''}{src} bash /root/bench.sh 2>&1 | tee -a /root/bench.log")

    def create(self):
        cls, rows, ours = self.plan()
        cid = self.class_id(cls)
        if not cid:
            self.note(f"{cls}: no such class on Salad; skipped")
            self.next_class()
            return
        slug = re.sub(r"[^a-z0-9]", "", cls.split("(")[0].lower().replace("amd", "")) if SET == "amd" else \
            w.slug(cls) if SET == "rtx" else w.slug(cls).replace("rtx", "gtx")
        bump = self.st.get("bump", 0)       # names Salad holds but can't show (below), passed over
        name = f"{PREFIX}{TAG}{LANE + PART + '-' if LANE else ''}{slug}-{self.st['tries'] + 1}{f'r{bump}' if bump else ''}"[:60]
        if LEASED:
            p = lease.parse_name(name)
            if not p or p[:2] != LEASED:
                sys.exit(f"{name} is not a t<slot>-<agent>-[<lane>-]<card>-<n> name for {PREFIX}: leave BENCH_TAG out "
                         "or make it part of the lane")
            if not self.lease_ok():
                return
            try:
                lease.require_racewatch()
            except SystemExit as e:
                log(f"{e} The lane asks again on its next tick.")
                return
            self.record(name, "creating")   # before the POST, so a crash mid-create still leaves a record
        order = self.order()
        # The HIP build on an AMD box needs amdtest's 4 vCPUs and 8 GB.
        cpu, mem = (4, 8192) if SET == "amd" or OURS_SRC else (2, 4096)   # and nvcc's, with OURS_SRC
        body = {"name": name, "display_name": name, "replicas": 1, "restart_policy": "never",
                "autostart_policy": True,
                "container": {"image": AMD_IMAGE if SET == "amd" else w.IMAGE, "priority": "high",
                              "resources": {"cpu": cpu, "memory": mem, "gpu_classes": [cid],
                                            "storage_amount": 10737418240},
                              "command": ["/bin/sh", "-c", self.command(ours, order)]}}
        s, j = w.http("POST", w.CB, body)
        t = w.now()
        if s == 400 and "name_conflict" in str(j):
            # A create that errored can still have made the group: on 28 October Salad's gateway answered one with
            # a 504 and made it. One we can see is ours, so it's watched rather than left billing. One Salad holds
            # under the name but can't show or delete (404) is passed over with the next name; that one also held a
            # replica of the quota, which only Salad can give back.
            g, _ = w.http("GET", f"{w.CB}/{name}")
            if 200 <= g < 300:
                self.st.update(group=name, created=t, pc_t=None, machine=None, instance=None, log_t=t - 120,
                               lines=[], order=order)
                self.record(name, "live")
                log(f"ADOPTED {name} ({cls}): a create that errored had made it")
                return
            self.forget(name)                # not one we can see, so not ours to list
            self.st["bump"] = bump + 1
            self.note(f"{name}: Salad has a group by that name that it can't show or delete (HTTP {g}); "
                      "the next box takes another name")
            return
        if not 200 <= s < 300:
            log(f"FAIL create {name}: HTTP {s} {str(j)[:200]}")
            # A failed POST can still have made the group, so it leaves the lease only when Salad says 404. One that
            # exists is adopted by the next create of the same name.
            if LEASED and w.http("GET", f"{w.CB}/{name}")[0] == 404:
                self.forget(name)
            self.waiting(quota_refused(s, j))
            return
        # A lane's waiting flag stays until its box gets a PC: at 21:26 on 28 October the RTX 20 lane's create went
        # through, Salad then stopped the box for want of a replica, and the RTX 30 lane, seeing no flag, took it.
        self.st.update(group=name, created=t, pc_t=None, machine=None, instance=None, log_t=t - 120, lines=[],
                       order=order)
        self.record(name, "live")
        log(f"CREATED {name} ({cls}, high)")

    def wait_file(self, lane):
        return os.path.join(w.D, f"bench-{SET}-{lane}.waiting.json")

    def lanes(self):
        """Every lane of the set, and every part (BENCH_PART) that has a waiting flag."""
        pre = f"bench-{SET}-"
        flagged = [f[len(pre):-len(".waiting.json")] for f in os.listdir(w.D)
                   if f.startswith(pre) and f.endswith(".waiting.json")] if os.path.isdir(w.D) else []
        return sorted(set(LANES) | set(flagged))

    def waiting(self, on):
        """Flag (or clear) that Salad's quota turned this lane away, for the set's other lanes (TURN_MIN)."""
        self.st["waiting"] = bool(on)
        if not LANE:
            return
        p = self.wait_file(LANE + PART)
        if on:
            w.save(p, {"since": (w.load(p, None) or {}).get("since") or w.now(), "last": w.now()})
        elif os.path.exists(p):
            os.remove(p)

    def ahead(self):
        """The lane to leave a free replica to, or None: of the lanes the quota turned away in the last TURN_MIN
        minutes, the one that has waited longest, unless that's this lane."""
        t = w.now()
        fresh = {}
        for lane in self.lanes():
            v = w.load(self.wait_file(lane), None)
            if v and t - v.get("last", 0) <= TURN_MIN * MIN:
                fresh[lane] = v
        first = min(fresh, key=lambda lane: (fresh[lane].get("since", 0), lane), default=None)
        return None if first == LANE + PART else first

    def note(self, msg):
        self.st["notes"].append(f"{time.strftime('%d %b %H:%M', time.gmtime(w.now()))}Z {msg}")
        log(f"NOTE {msg}")

    # Leases (a leased run only; see LEASED) ---------------------------------------------------------------------

    def lease_ok(self):
        """True when salad-<slot>'s lease is still this run's agent's. Logs once when that changes."""
        got = (lease.read_lease(LEASED[0]) or {}).get("agent")
        ok = got == LEASED[1]
        if ok != self.st.get("lease_ok", True):
            log(f"LEASE salad-{LEASED[0]} is {LEASED[1]}'s again" if ok else
                f"NO LEASE salad-{LEASED[0]} is {got!r}'s, not {LEASED[1]}'s; no new box until it is")
        self.st["lease_ok"] = ok
        return ok

    def beat(self):
        """Every poll: refresh the lease's heartbeat, so the reaper leaves this run's boxes alone."""
        if LEASED and self.lease_ok():
            lease.heartbeat(LEASED[0])

    def record(self, name, state):
        if not LEASED:
            return
        try:
            lease.set_state(LEASED[0], name, state)
        except SystemExit as e:              # the lease is gone; the run carries on, and the reaper reports the box
            log(f"LEASE can't record {name} as {state}: {e}")

    def forget(self, name):
        if LEASED:
            lease.remove_group(LEASED[0], name)

    def adopt_lease(self):
        """At start: a group in bench.json that the lease doesn't list yet (a run begun before bench.py used
        leases) goes in, so a restart picks it up."""
        listed = {g.get("name") for g in (lease.read_lease(LEASED[0]) or {}).get("groups", [])}
        for name, state in [(self.st.get("group"), "live")] + [(g, "deleting") for g in self.st.get("gone") or {}]:
            if name and name not in listed:
                self.record(name, state)

    def delete(self):
        g = self.st["group"]
        if g and LEASED:
            # The verified delete: DELETE, then wait for Salad's 404 (testlease.py). Only then out of the lease.
            self.record(g, "deleting")
            api = lease.Salad(lambda *a, **k: w.http(*a, **k), w.ORG, w.PROJECT)
            ok, detail = lease.verified_delete(api, g, sleep=lambda s: time.sleep(s), clock=lambda: w.now())
            log(f"DELETED {g}: {detail}")
            if ok:
                self.forget(g)
            else:                     # check_gone keeps trying; the lease lists it as deleting till then
                t = w.now()
                self.st.setdefault("gone", {})[g] = {"t": t, "try": t, "said": False}
        elif g:
            s, _ = w.http("DELETE", f"{w.CB}/{g}")
            log(f"DELETED {g}: HTTP {s}")
            if s != 404:              # looked at again until Salad says it's gone (check_gone)
                t = w.now()
                self.st.setdefault("gone", {})[g] = {"t": t, "try": t, "said": False}
        self.st["group"] = None

    def check_gone(self):
        """Salad sometimes answers a delete with 202 and keeps the group (watcher.py's sweep), and a delete can
        fail outright. Such a box sleeps on its PC at high, billing and holding a slot, and the watcher's sweep
        only looks at "biz-" names. So 5 minutes after each delete the group is looked at again, and deleted
        again until Salad answers 404. A note says so once it's still there 10 minutes after the first delete."""
        t = w.now()
        gone = self.st.setdefault("gone", {})
        for g, d in list(gone.items()):
            if t - d["try"] < 5 * MIN:
                continue
            s, _ = w.http("GET", f"{w.CB}/{g}")
            if s == 404:
                del gone[g]
                self.forget(g)
                log(f"GONE {g}")
                continue
            if s != 200:
                continue                  # no answer: the next tick asks again
            s, _ = w.http("DELETE", f"{w.CB}/{g}")
            d["try"] = t
            log(f"DELETED {g} again: HTTP {s}")
            if not d["said"] and t - d["t"] >= 10 * MIN:
                d["said"] = True
                self.note(f"{g} still on Salad {(t - d['t']) / MIN:.0f} min after its delete; deleting it again "
                          "every 5 min")

    def next_class(self):
        self.delete()
        self.st["cls"] += 1
        self.st["tries"] = 0

    def move_on(self, why):
        """Done with this PC: another PC in the same class, or the next class."""
        cls, rows, _ = self.plan()
        self.st["tries"] += 1
        if self.full(rows) or self.st["tries"] >= MAX_TRIES:
            if not self.full(rows):
                self.note(f"{cls}: stopped after {self.st['tries']} boxes with rows still empty")
            self.next_class()
            return
        if SET in ("amd", "rtx") and why == "done":
            # A moved instance keeps its group's command, so the next PC gets a new group: the other order.
            log(f"NEW GROUP for the next PC of {cls}, so the other miner goes first")
            self.delete()
            return
        inst = self.st.get("instance")
        s = 0
        if inst:
            s, _ = w.http("POST", f"{w.CB}/{self.st['group']}/instances/{inst}/reallocate")
        if 200 <= s < 300 or s == 404:
            log(f"MOVED {self.st['group']} to a new PC ({why})")
            t = w.now()
            self.st.update(pc_t=None, machine=None, instance=None, log_t=t - 30, lines=[], created=t)
        else:
            log(f"reallocate refused (HTTP {s}); new box instead ({why})")
            self.delete()

    def read(self):
        t = w.now()
        body = {"start_time": w.iso(self.st["log_t"]), "end_time": w.iso(t), "page_size": 100, "sort_order": "asc",
                "query": f'resource.type = "container" AND resource.labels.container_group_name = "{self.st["group"]}"'}
        s, j = w.http("POST", f"{w.BASE}/log-entries", body, timeout=90)
        if s != 200:
            return
        items = sorted((j or {}).get("items") or [], key=lambda it: it.get("time") or "")
        seen = set(self.st["lines"])
        for it in items:
            mach = ((it.get("resource") or {}).get("labels") or {}).get("machine_id")
            # Salad files some lines as JSON with the text in json_log.message: WildRig's "end" and "diag" lines,
            # read as blank until 9 November.
            text = it.get("text_log") or ((it.get("json_log") or {}).get("message") if isinstance(it.get("json_log"), dict) else "") or ""
            if "[bench]" in text and (not self.st.get("machine") or mach == self.st["machine"]):
                key = f"{it.get('time')}|{text.strip()}"
                if key not in seen:
                    self.st["lines"].append(key)
                    seen.add(key)
        if items:
            self.st["log_t"] = max(self.st["log_t"], w.parse_iso(items[-1]["time"]) - 30)

    def raced_beside(self, machine):
        """True when another run of the set, in this folder, has recorded this PC. Runs of one PC each (BENCH_HOSTS=1)
        go side by side with a state file each: on 22 December one was given the RX 7900 XT PC the other had raced."""
        for f in os.listdir(w.D) if LANE and HOSTS == 1 else []:
            if re.fullmatch(rf"bench-{SET}-\w+\.json", f) and f != os.path.basename(STATE):
                for hosts in ((w.load(os.path.join(w.D, f), None) or {}).get("results") or {}).values():
                    if any(h.get("machine") == machine for h in hosts):
                        return True
        return False

    def stopped(self):
        s, j = w.http("GET", f"{w.CB}/{self.st['group']}")
        return s == 200 and ((j or {}).get("current_state") or {}).get("status") == "stopped"

    def tick(self):
        if not self.plan():
            return False
        cls, rows, ours = self.plan()
        if self.full(rows):
            self.next_class()
            return True
        if not self.st["group"]:
            other = self.ahead()
            if other:
                # The lane that has waited longest goes first; the others leave the freed replica to it.
                if self.st.get("yielded") != other:
                    log(f"YIELD to lane {other}: the quota turned it away, so it gets the next free replica")
                self.st["yielded"] = other
                return True
            self.st["yielded"] = None
            self.create()
            return True
        t = w.now()
        s, j = w.http("GET", f"{w.CB}/{self.st['group']}/instances")
        insts = (j or {}).get("instances") or (j or {}).get("items") or [] if s == 200 else []
        on = [i for i in insts if i.get("machine_id") and i.get("state") in ("downloading", "creating", "running")]
        if on:
            if self.st.get("waiting"):
                self.waiting(False)
            m = on[0]["machine_id"]
            if m != self.st.get("machine"):
                # A new PC, by our move or by Salad's own, which shows only as a new machine_id (README, "Salad API
                # notes"): its row is built from its own lines only. Reading back 2 minutes catches its first
                # lines; read() drops the old PC's.
                old = self.st.get("machine")
                self.st.update(machine=m, instance=on[0].get("instance_id") or on[0].get("id"), pc_t=t, lines=[],
                               log_t=t - 120)
                log(f"PC {self.st['group']}: {m[:8]}" + (f" (was {old[:8]})" if old else ""))
                if m in self.st["seen"] or self.raced_beside(m):
                    self.move_on(f"PC {m[:8]} was benchmarked already")
                    return True
        elif not self.st.get("pc_t") and t - self.st.get("start_t", 0) >= MIN and self.stopped():
            # Salad sometimes stops a new group before it gets a PC, as the watcher sees too. Start it again, every
            # minute: until 28 October every 5, and a start the quota refused cost 5 minutes each time.
            s, j = w.http("POST", f"{w.CB}/{self.st['group']}/start")
            self.st["start_t"] = t
            log(f"STARTED {self.st['group']} again: it was stopped with no PC (HTTP {s})")
            if quota_refused(s, j):
                # Held back by the quota, not by the class having no PC: that wait doesn't count to NO_PC_MIN.
                self.st["created"] = t
                self.waiting(True)
        elif not self.st.get("pc_t") and t - self.st["created"] >= NO_PC_MIN * MIN:
            self.note(f"{cls}: no PC at high in {NO_PC_MIN} min")
            self.next_class()
            return True
        if not self.st.get("machine"):
            return True
        self.read()
        r = parse(x.split("|", 1)[1] for x in self.st["lines"])
        if r["card"]:
            row = row_for(r["card"]["name"], rows + EXTRA.get(cls, []))
            unwanted = WANT_ONLY and row is not None and row not in WANT
            if row is None or unwanted or len(self.st["results"].get(row, [])) >= HOSTS:
                self.st["seen"].append(self.st["machine"])
                self.move_on(f"{r['card']['name']}: " + ("not a card in this class's rows" if row is None
                                                        else f"not {' or '.join(WANT)} (BENCH_WANT_ONLY)"
                                                        if unwanted else f"{row} has its {HOSTS} hosts"))
                return True
        if r["second"] and not r["fail"]:
            r["fail"] = "more than one card on this PC, and a row is one card"      # bench.sh's own count missed it
        if r["fail"]:
            self.note(f"{self.st['machine'][:8]}: {r['fail']}")
            self.st["seen"].append(self.st["machine"])
            self.move_on(r["fail"])
            return True
        if r["done"] and not r["card"] and self.st.get("reread") != self.st["machine"]:
            # A box's lines carry its PC's own clock. One ran 4 minutes slow on 22 December, so its first lines were
            # stamped before the 2 minutes we read back, and the race wasn't recorded. Read again from 30 minutes back.
            log(f"REREAD {self.st['group']}: done, but no card line; reading again from 30 min before its PC")
            self.st.update(reread=self.st["machine"], lines=[], log_t=self.st["pc_t"] - 1800)
            return True
        if r["done"] and not r["card"] and r["checked"]:
            # Salad lost another box's first lines that day. The hit check names the card; its driver and power
            # limit stay blank.
            r["card"] = {"name": r["checked"], "driver": "", "power": "", "mem": ""}
        if r["done"] and r["card"]:
            row = row_for(r["card"]["name"], rows + EXTRA.get(cls, []))
            res = {"machine": self.st["machine"], "card": r["card"]["name"], "power": r["card"]["power"],
                   "driver": r["card"]["driver"], "loaded": r["loaded"], "group": self.st["group"],
                   "ours": figure(r["miners"].get("ours")),
                   "ours0": figure(r["miners"].get("ours0")) if NOFOLD else None,
                   "fold": r["fold"] or None, "built": r["built"] or None,
                   "base_sha": BASE_SHA if OURS_SRC else None, "ver": VER or None,
                   "hitchecks": r.get("hitchecks") or None,
                   "peak": figure(r["miners"].get("peak")), "srb": figure(r["miners"].get("srb")),
                   "wild": figure(r["miners"].get("wild")), "ozm": figure(r["miners"].get("ozm")),
                   "exits": {k: v.get("exited") for k, v in r["miners"].items() if v.get("exited")},
                   # Every miner's samples, and its mean after the first minute (the old rule for ours) beside
                   # the figure above, so a row can be scored again another way later. The 9-10 November run
                   # kept only the one figure for each miner, and its rows could not be re-scored (11 November).
                   "samples": {k: [[x["t"], x["th"]] for x in v.get("samples", [])]
                               for k, v in r["miners"].items()},
                   "means": {k: late_mean(v) for k, v in r["miners"].items()},
                   "watts": {k: mean_watts(v) for k, v in r["miners"].items()},
                   # A leg that showed no rate at all and ran again: the first leg's samples, and why.
                   "retries": {k: {"why": v["retry"]["why"],
                                   "first": [[x["t"], x["th"]] for x in v["retry"]["first"]]}
                               for k, v in r["miners"].items() if v.get("retry")} or None}
            if res["ours"][0] is None and res["ours"][1] in ("didn't start", "no rate", "not run") and ours == 90:
                res["ours"] = (None, "no build")
            if SET == "amd":
                res.update(copy=r["copy"], hitcheck=r["hitcheck"], core=r["core"], order=self.st.get("order"))
                if r["skipped"].get("ours"):     # the core didn't build, or the hit check failed
                    res["ours"] = (None, r["skipped"]["ours"])
                    # bench.sh left ours out of the order too, so SRBMiner went first.
                    res["order"] = ",".join(x for x in (res["order"] or "").split(",") if x and x != "ours") or None
            for k in COMPETITORS:        # a retried leg that still showed no rate
                if res[k][0] is None and k in (res["retries"] or {}):
                    self.note(f"{self.st['machine'][:8]} ({r['card']['name']}): {NAMES[k]} showed no rate in its "
                              "leg or in its retry")
            for k in COMPETITORS:        # a competitor the box left out, and why ("skip wild: no OpenCL")
                if res[k][0] is None and r["skipped"].get(k):
                    res[k] = (None, r["skipped"][k])
            if OURS_SRC and r["skipped"].get("ours"):   # our core didn't build on the box: both legs say so
                res["ours"] = (None, "build failed")
                if NOFOLD:
                    res["ours0"] = (None, "build failed")
            if ours != 90 and all(res[k][0] is None for k in ("ours",) + COMPETITORS):
                # Where our release has a build, a PC on which no miner gets work points at its network, not the
                # card: try another PC instead of filling the row with it.
                self.note(f"{self.st['machine'][:8]} ({r['card']['name']}): no miner got work from the pool; "
                          "not recorded")
                self.st["seen"].append(self.st["machine"])
                self.move_on("no miner got work")
                return True
            self.st["results"].setdefault(row, []).append(res)
            self.st["seen"].append(self.st["machine"])
            log(f"RESULT {row} on {self.st['machine'][:8]}: ours {cell(*res['ours'])}, "
                + (f"no fold {cell(*res['ours0'])}, " if res.get("ours0") else "")
                + ", ".join(f"{NAMES[k]} {cell(*res[k])}" for k in COMPETITORS))
            self.status(force=True)
            self.move_on("done")
            return True
        if self.st.get("pc_t") and t - self.st["pc_t"] >= RUN_MIN * MIN:
            self.note(f"{self.st['machine'][:8]}: not done {RUN_MIN} min after getting the PC")
            self.st["seen"].append(self.st["machine"])
            self.move_on("too slow")
        self.st["phase"] = r["phase"] or ("setting up" if not r["card"] else "downloading miners")
        self.st["card"] = r["card"]["name"] if r["card"] else None
        return True

    def now_line(self):
        p = self.plan()
        if not p:
            left = sorted(self.st.get("gone") or {})
            return "All classes done." + (f" Waiting for Salad to remove {', '.join(left)}." if left else "")
        g = self.st.get("group")
        if not g:
            if self.st.get("yielded"):
                return f"Next: {p[0]}, once lane {self.st['yielded']} has its box (it was waiting for a replica)."
            return f"Next: {p[0]}." + (" Salad's quota is full; trying every minute." if self.st.get("waiting") else "")
        if not self.st.get("machine"):
            return f"Now: {g} ({p[0]}, high) waiting for a PC since {time.strftime('%H:%M', time.gmtime(self.st['created']))}Z."
        return (f"Now: {g} on PC {self.st['machine'][:8]}" + (f" ({self.st.get('card')})" if self.st.get("card") else "")
                + f", {self.st.get('phase') or 'setting up'}.")

    def status(self, force=False):
        t = w.now()
        if not force and t - self.st.get("status_t", 0) < STATUS_MIN * MIN:
            return
        self.st["status_t"] = t
        text = render(self.st) + "\n" + self.now_line() + "\n"
        if self.st["notes"]:
            text += "\nNotes:\n" + "\n".join(f"- {n}" for n in self.st["notes"][-8:]) + "\n"
        with open(STATUS, "w") as f:
            f.write(text)
        log("STATUS")

    def run(self):
        self.wallet = os.environ.get("PRL_WALLET") or w.load(w.CFG, {}).get("wallet", "")
        if not self.wallet.startswith("prl1") or not COMMIT:
            sys.exit("needs PRL_WALLET (or the watcher's config wallet) and BENCH_COMMIT")
        if LANE and LANE not in LANES:
            sys.exit("BENCH_LANE is a, b or c with BENCH_SET=amd, or 20, 30, 40 or 50 with BENCH_SET=rtx")
        if (SET == "amd" or OURS_SRC or VPOOL) and not re.fullmatch(r"[0-9a-f]{40}", BASE_SHA):
            # A short one is fine in the raw URL, but git fetch on the box finds no such ref, and every box fails.
            sys.exit("BENCH_BASE_SHA (or BENCH_COMMIT) must be a full 40-character commit: the box git-fetches it")
        if LEASED:
            if w.ORG != lease.ORG:
                sys.exit(f"a t<slot>-<agent>- prefix is a test box in {lease.ORG}: set SALAD_ORG={lease.ORG} "
                         f"(it is {w.ORG})")
            lease.require_lease(*LEASED)
            self.adopt_lease()
        elif re.match(r"t[0-9]+-", PREFIX):
            sys.exit(f"BENCH_PREFIX {PREFIX!r} looks like a test-box prefix but isn't one: use t<slot>-<agent>- "
                     "(slot 5-44, agent 1-16 lowercase letters or digits), e.g. t6-bnv2030-")
        while True:
            try:
                self.beat()
                going = self.tick()
                self.check_gone()
                self.status()
                self.save()
                if not going and not self.st.get("gone"):    # done once Salad has removed every group too
                    self.status(force=True)
                    self.save()
                    log("FINISHED")
                    return
            except Exception as e:  # keep going; the next tick tries again
                log(f"ERROR {type(e).__name__}: {e}")
            time.sleep(MIN)


if __name__ == "__main__":
    if sys.argv[1:2] == ["table"]:
        # Default: the set's lane files where it has lanes (bench-amd-a.json, bench-rtx-20.json, ...), else its own.
        print(table(sys.argv[2:] or ([os.path.join(w.D, f"bench-{SET}-{x}.json") for x in LANES] if LANES
                                     else [STATE])))
    else:
        Bench().run()
