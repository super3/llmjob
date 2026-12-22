#!/usr/bin/env python3
"""New boxes are leased: take a lock with testlease.py and name the group t<slot>-<agent>-[<lane>-]<card>-<n>
(t5-q4nv30-3090-1). create refuses any other name; the older names below can still be read, stopped and deleted.
See "Test-box leases" in README.md.

Test boxes for the AMD (HIP) Pearl core on Salad's AMD classes, and for our own NVIDIA builds on its RTX 30
classes. Manages only the groups amdtest-rdna3 and amdtest-rdna4, nvtest-rtx2060 to nvtest-rtx5090,
nvtest-gtx1650, nvtest-gtx1660 and nvtest-gtx1660super, or those with -2 to -99 after them (it refuses any other
name, so it can never touch the mining fleet's biz- groups). An amdtest box runs amdtest.sh, which prints
"[amdtest] HH:MM:SS <tag> ..." lines; an nvtest box runs nvtest.sh (compilers.sh's builds and races on the card),
which prints "[nvtest] HH:MM:SS ..." lines. `logs` and `wait` read them back.

  amdtest.py create NAME CLASS --sha SHA [--tasks LIST] [--env K=V ...] [--patch-from DIR] [--cpu 4 --mem 8192]
                                [--retry SECS]
  amdtest.py set-env NAME [K=V ...] [--sha SHA] [--tasks LIST] [--unset K ...] [--patch-from DIR | --no-patch]
                          [--no-restart]
  amdtest.py status NAME
  amdtest.py logs NAME [--since 30m] [--any-machine] [--grep REGEX]
  amdtest.py wait NAME --until REGEX [--since 2m] [--timeout 480]
  amdtest.py patch DIR [--sha SHA]     size of the patch --patch-from would send
  amdtest.py start|stop|realloc|delete NAME

CLASS is Salad's name ("AMD RX 7900 XTX (24GB)") or a short one: 7900xtx, 7900xt, 7800xt, 9070xt, 9060xt, and
for nvtest boxes 3090ti, 3090, 3080ti, 3080, 3070ti, 3070, 3060ti, 3060, and 4090, 4080, 4070ti, 4070, 4060ti,
4060 (RTX 40, the other cp.async card a tall-fold change has to be raced on), and 2080ti, 2080, 2070, 2060 (RTX 20,
for the B-direct fold), and 5090, 5080, 5070ti, 5070, 5060ti, 5060 (RTX 50, for the TMA tall fold; CUDA_VER=13.3
builds with the toolkit their cu13 core ships with), and 1660super, 1660, 1650 (GTX 16, for the dp4a fold).
The box's command never changes: it fetches amdtest.sh at SCRIPT_SHA or BASE_SHA and runs it, so `set-env` is
how a new run starts. It updates the environment and then restarts the instance (--no-restart leaves that to
Salad). See "AMD test boxes" in README.md for how long that took. --patch-from DIR sends DIR's uncommitted and
untracked changes against BASE_SHA as PATCH_GZ_B64, so a change can be tried without pushing it. But on 22
October no box given a patch printed anything (README.md, "AMD test boxes"): push and use --sha instead.

Uses watcher.py's Salad client. The key is added by the proxy (or SALAD_API_KEY); nothing here prints it or any
environment variable of the box.
"""
import argparse, base64, datetime as dt, gzip, importlib.util, os, re, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("SALAD_MINE_DIR", tempfile.mkdtemp())   # never the live watcher's directory
_spec = importlib.util.spec_from_file_location("watcher", os.path.join(HERE, "watcher.py"))
w = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(w)
_spec = importlib.util.spec_from_file_location("testlease", os.path.join(HERE, "testlease.py"))
lease = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lease)

# Box timers. Change them here. The boot command gets them as defaults; create sets BOX_MAX_SECS from
# testlease.cap_secs (3 h, or longer only with a coordinator's approval in locks/approvals).
BOX_IDLE_EXIT_SECS = 10 * 60       # exit this long after the job is done (or says idle) with no new job
BOX_MAX_SECS = lease.DEFAULT_CAP_SECS   # exit this long after boot, job or not
BOX_ALIVE_SECS = 4 * 60            # while a job runs, print "boot job running" this often, so a long silent step
                                   # never looks idle to the reaper (it reaps after 10 min with no job line)
BOX_POLL_SECS = 30
BOX_VARS = ("BOX_MAX_SECS", "BOX_IDLE_SECS", "BOX_ALIVE_SECS", "BOX_POLL_SECS")

NAMES = ("amdtest-rdna3", "amdtest-rdna4")
IMAGE = "rocm/dev-ubuntu-24.04:7.2"
CLASSES = {"7900xtx": "AMD RX 7900 XTX (24GB)", "7900xt": "AMD RX 7900 XT (20GB)", "7800xt": "AMD RX 7800 XT (16GB)",
           "9070xt": "AMD RX 9070 XT (16GB)", "9060xt": "AMD RX 9060 XT (16GB)"}
TAG = "[amdtest]"
# nvtest boxes: the fleet's image, which Salad has ready at once (the CUDA 12.8.1 one sat in "preparing" for 45+
# minutes); nvtest.sh installs CUDA 12.8.1's compiler itself (13.3.1's with CUDA_VER=13.3).
NV_IMAGE = w.IMAGE
NV_CLASSES = {"3090ti": "RTX 3090 Ti (24 GB)", "3090": "RTX 3090 (24 GB)", "3080ti": "RTX 3080 Ti (12 GB)",
              "3080": "RTX 3080 (10 GB)", "3070ti": "RTX 3070 Ti (8 GB)", "3070": "RTX 3070 (8 GB)",
              "3060ti": "RTX 3060 Ti (8 GB)", "3060": "RTX 3060 (12 GB)",
              "4090": "RTX 4090 (24 GB)", "4080": "RTX 4080 (16 GB)", "4070ti": "RTX 4070 Ti (12 GB)",
              "4070": "RTX 4070 (12 GB)", "4060ti": "RTX 4060 Ti (16 GB)", "4060": "RTX 4060 (8 GB)",
              "2080ti": "RTX 2080 Ti (11 GB)", "2080": "RTX 2080 (8 GB)", "2070": "RTX 2070 (8 GB)",
              "2060": "RTX 2060 (6 GB)",
              "5090": "RTX 5090 (32 GB)", "5080": "RTX 5080 (16 GB)", "5070ti": "RTX 5070 Ti (16 GB)",
              "5070": "RTX 5070 (12 GB)", "5060ti": "RTX 5060 Ti (16 GB)", "5060": "RTX 5060 (8 GB)",
              # GTX 16 (sm_75 without tensor cores), for the dp4a fold (PEARL_DP4A_TURING). Salad's "GTX 1660"
              # class gave a GTX 1660 Ti on 17 October (bench.py).
              "1650": "GTX 1650 (4 GB)", "1660": "GTX 1660 (6 GB)", "1660super": "GTX 1660 Super (6 GB)"}
NV_TAG = "[nvtest]"

# The container command. It never changes; the environment says what to run. dash, not bash.
# Salad refuses a command with "|| curl" or "; curl" in it (HTTP 400, container_group_update_exception; found
# 10 November), so the fetch goes through a function.
# The script lives in earn/tuning/salad, and lived in tuning/salad before 7 November, so a commit from before then
# is fetched from the old path.
# The box exits on its own instead of sleeping forever: BOX_IDLE_EXIT_SECS after its job is done (the script
# ended, or its last line says "idle" or "all done") with no new job, and BOX_MAX_SECS after boot no matter what.
# A new job is a set-env, which restarts the container, so both clocks start again with it. While a job runs it
# prints "boot job running" every BOX_ALIVE_SECS to stdout only (not the job's log, which it reads to see whether
# the job is idle). The shell is PID 1, so when it exits the container and everything in it stops.
# restart_policy stays "never", so Salad doesn't start it again.
# TODO (live check, once): confirm that Salad stops billing a group whose container has exited this way. If it
# doesn't, the reaper's stop and delete are still the backstop.
BOOT = r"""say() { echo "[amdtest] $(date -u +%T) $*"; }
say "boot container started"
t0=$(date +%s); cap=${BOX_MAX_SECS:-@MAX@}; idle=${BOX_IDLE_SECS:-@IDLE@}; alive=${BOX_ALIVE_SECS:-@ALIVE@}; poll=${BOX_POLL_SECS:-@POLL@}
job=""; log=/root/amdtest.log
watch() {
  i0=""; last=$t0
  while :; do
    now=$(date +%s)
    if [ $((now - t0)) -ge "$cap" ]; then say "boot exit: hard cap of ${cap}s reached"; exit 0; fi
    if [ -n "$job" ] && kill -0 "$job" 2>/dev/null && ! tail -n 1 "$log" 2>/dev/null | grep -Eq '\] [0-9:]+ (\[[^]]*\] )?(idle|all done)'; then
      i0=""
      if [ $((now - last)) -ge "$alive" ]; then say "boot job running"; last=$now; fi
    else
      [ -n "$i0" ] || i0=$now
      if [ $((now - i0)) -ge "$idle" ]; then say "boot exit: no new job for ${idle}s"; exit 0; fi
    fi
    sleep "$poll"
  done
}
if [ -z "$BASE_SHA" ]; then say "boot no BASE_SHA; idle"; watch; fi
command -v curl >/dev/null 2>&1 || { apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq --no-install-recommends curl ca-certificates >/dev/null 2>&1; }
u="https://raw.githubusercontent.com/super3/llmjob/${SCRIPT_SHA:-$BASE_SHA}/earn/tuning/salad/amdtest.sh"
o="https://raw.githubusercontent.com/super3/llmjob/${SCRIPT_SHA:-$BASE_SHA}/tuning/salad/amdtest.sh"
n=0
get() { curl -fsSL "$1" -o /root/amdtest.sh; }
until get "$u" || get "$o"; do n=$((n+1)); if [ $n -ge 5 ]; then say "boot FAIL fetch $u"; watch; fi; sleep 20; done
bash /root/amdtest.sh 2>&1 | tee -a "$log" &
job=$!
watch""".replace("@MAX@", str(BOX_MAX_SECS)).replace("@IDLE@", str(BOX_IDLE_EXIT_SECS)).replace(
    "@ALIVE@", str(BOX_ALIVE_SECS)).replace("@POLL@", str(BOX_POLL_SECS))
# An nvtest box's: the same, for nvtest.sh and its tag.
NV_BOOT = BOOT.replace("amdtest", "nvtest")


def is_nv(name):
    p = lease.parse_name(name)
    return p[2] in NV_CLASSES if p else name.startswith("nvtest-")


def leased(name):
    """True for a t<slot>-<agent>-[<lane>-]<card>-<n> name, which testlease ties to a lock."""
    return lease.parse_name(name) is not None


def own(name):
    """For a t-name: refuses unless this runs against llmjob2 and the slot's lease is the name's agent's, and
    refreshes the lease's heartbeat. Returns the slot (None for an old-style name)."""
    if not leased(name):
        return None
    if w.ORG != lease.ORG:
        sys.exit(f"t- test boxes live in {lease.ORG}: set SALAD_ORG={lease.ORG} (it is {w.ORG})")
    slot, _ = lease.require_owner(name)
    lease.heartbeat(slot)
    return slot


def touch(name):
    """A read-only command on a t-name refreshes its lease's heartbeat when the lease is the name's agent's, and
    refuses nothing."""
    p = lease.parse_name(name)
    if p and (lease.read_lease(p[0]) or {}).get("agent") == p[1]:
        lease.heartbeat(p[0])


def lease_api():
    return lease.Salad(w.http, w.ORG, w.PROJECT)


def tag(name):
    return NV_TAG if is_nv(name) else TAG


def check_name(name):
    """One of NAMES, nvtest-rtx<card> (nvtest-rtx3090ti, nvtest-rtx4070, nvtest-rtx5090) or nvtest-gtx<card>
    (nvtest-gtx1650, nvtest-gtx1660, nvtest-gtx1660super), or one with a number after it (amdtest-rdna4-2).
    Salad holds a deleted group's name for hours, so a box deleted once can't be made again under the same
    name.
    New boxes use t<slot>-<agent>-[<lane>-]<card>-<n> (testlease.py), with card one of the short class names."""
    p = lease.parse_name(name)
    if p:
        if p[2] not in CLASSES and p[2] not in NV_CLASSES:
            sys.exit(f"card {p[2]!r} in {name!r} is not a short class name: {sorted(CLASSES) + sorted(NV_CLASSES)}")
        return name
    if not re.fullmatch(r"(amdtest-rdna[34]|nvtest-rtx(20|30|40|50)[6-9]0(ti)?|nvtest-gtx(1650|1660|1660super))"
                        r"(-[2-9]|-[1-9][0-9])?", name):
        sys.exit(f"amdtest.py manages only {', '.join(NAMES)}, nvtest-rtx2060 to nvtest-rtx5090 and nvtest-gtx1650, "
                 f"-gtx1660 and -gtx1660super (or -2 to -99 after them), not {name!r}")
    return name


def class_name(arg, nv=False):
    """A class name from Salad's name or a short one (7900xtx, 3090ti, 1660super). Exact short names only, so
    7900xt is never read as 7900xtx, nor 3090 as 3090ti, nor 1660 as 1660super."""
    if nv:
        key = re.sub(r"[^a-z0-9]", "", arg.lower().replace("nvidia", "").replace("geforce", "").replace("rtx", "")
                     .replace("gtx", ""))
        return NV_CLASSES.get(key, arg)
    key = re.sub(r"[^a-z0-9]", "", arg.lower().replace("amd", "").replace("rx", ""))
    return CLASSES.get(key, arg)


def parse_kv(items):
    out = {}
    for it in items or []:
        if "=" not in it:
            sys.exit(f"not K=V: {it!r}")
        k, v = it.split("=", 1)
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", k):
            sys.exit(f"bad variable name {k!r}")
        out[k] = v
    return out


def body(name, class_id, env, cpu=4, mem=8192, storage_gb=10, priority="high"):
    """The create request: one replica, high priority, the ROCm image and BOOT as the command, or NV_IMAGE and
    NV_BOOT for an nvtest box."""
    nv = is_nv(name)
    return {"name": name, "display_name": name, "replicas": 1, "restart_policy": "never", "autostart_policy": True,
            "container": {"image": NV_IMAGE if nv else IMAGE, "priority": priority,
                          "resources": {"cpu": cpu, "memory": mem, "gpu_classes": [class_id],
                                        "storage_amount": storage_gb * 1024 ** 3},
                          "command": ["/bin/sh", "-c", NV_BOOT if nv else BOOT], "environment_variables": env}}


REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))


def moved(sha, repo=REPO):
    """True when sha keeps the Salad tools in earn/tuning/salad, False when in tuning/salad (before they moved on
    7 November), None when this checkout doesn't have the commit."""
    for path, new in (("earn/tuning/salad/amdtest.sh", True), ("tuning/salad/amdtest.sh", False)):
        try:
            r = subprocess.run(["git", "-C", repo, "cat-file", "-e", f"{sha}:{path}"], capture_output=True)
        except OSError:
            return None
        if r.returncode == 0:
            return new
    return None


def old_boot(g):
    """A box created before the move: its fixed boot command fetches the script from tuning/salad only."""
    cmd = " ".join(((g or {}).get("container") or {}).get("command") or [])
    return "/tuning/salad/" in cmd and "/earn/tuning/salad/" not in cmd


def env_patch(current, sets, unsets):
    """The update body for new variables. Salad replaces the whole environment_variables map on a PATCH (it does
    not merge it, and stores a null as a value: found 22 October), so this sends the full map: the current one
    with sets applied and unsets left out."""
    env = {k: v for k, v in (current or {}).items() if v is not None and k not in unsets}
    env.update(sets)
    return {"container": {"environment_variables": env}}


def since_t(s, now):
    """A start time from "30m", "2h", "90s", "13:20" or "13:20:30" (UTC, today, or yesterday if that is in the future) or ISO."""
    m = re.match(r"^(\d+)([smh])$", s)
    if m:
        return now - int(m.group(1)) * {"s": 1, "m": 60, "h": 3600}[m.group(2)]
    m = re.match(r"^(\d\d?):(\d\d)(?::(\d\d))?$", s)
    if m:
        d = dt.datetime.fromtimestamp(now, dt.timezone.utc).replace(hour=int(m.group(1)), minute=int(m.group(2)),
                                                                     second=int(m.group(3) or 0), microsecond=0)
        t = d.timestamp()
        return t - 86400 if t > now + 60 else t
    return w.parse_iso(s)


def pick_lines(items, machine=None, grep=None, tag=TAG):
    """Salad log items into (time, machine, text) for amdtest lines (or the tag given), oldest first, without
    repeats. machine: only that PC's lines (None: every PC)."""
    out, seen = [], set()
    for it in sorted(items, key=lambda it: it.get("time") or ""):
        text = (it.get("text_log") or "").strip()
        mach = ((it.get("resource") or {}).get("labels") or {}).get("machine_id") or ""
        if tag not in text or (machine and mach != machine):
            continue
        text = text[text.index(tag):]
        if grep and not re.search(grep, text):
            continue
        key = (it.get("time"), mach, text)
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def fmt_line(t, mach, text):
    return f"{(mach or '?')[:8]} {text}"


def make_patch(repo, base):
    """gzip+base64 of every change in repo's working tree against base, untracked files included, using a
    throwaway index so the repo's own index is left alone. Returns (b64, raw diff bytes)."""
    idx = tempfile.NamedTemporaryFile(delete=False)
    idx.close()
    try:
        env = dict(os.environ, GIT_INDEX_FILE=idx.name)
        subprocess.run(["git", "-C", repo, "read-tree", base], env=env, check=True)
        subprocess.run(["git", "-C", repo, "add", "-A"], env=env, check=True)
        diff = subprocess.run(["git", "-C", repo, "diff", "--cached", "--binary", base], env=env, check=True,
                              capture_output=True).stdout
    finally:
        os.unlink(idx.name)
    return base64.b64encode(gzip.compress(diff, 9)).decode(), diff


def head(repo):
    return subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()


# Salad calls -------------------------------------------------------------------------------------------------

def class_id(name):
    s, j = w.http("GET", f"{w.BASE}/gpu-classes")
    ids = {c["name"]: c["id"] for c in (j or {}).get("items", [])} if s == 200 else {}
    if name not in ids:
        sys.exit(f"no Salad class {name!r}; AMD classes: {sorted(n for n in ids if 'AMD' in n)}")
    return ids[name]


def group(name):
    s, j = w.http("GET", f"{w.CB}/{name}")
    return j if s == 200 else None


def instances(name):
    s, j = w.http("GET", f"{w.CB}/{name}/instances")
    return ((j or {}).get("instances") or (j or {}).get("items") or []) if s == 200 else []


def current(name):
    """The instance on a PC now (downloading, creating or running), or None."""
    on = [i for i in instances(name) if i.get("machine_id") and i.get("state") in ("downloading", "creating",
                                                                                      "running")]
    return on[0] if on else None


def read_logs(name, start, end, depth=0):
    """Every log line of the group in [start, end]. Salad returns at most 100 a call, so a full window is split
    in half and read again (as watcher.py does), up to 9 times: 512 windows, about 35 s each over 5 hours. An
    nvtest race with its clock lines logs a line about every 2.4 s. A window still full after that says so."""
    q = f'resource.type = "container" AND resource.labels.container_group_name = "{name}"'
    b = {"start_time": w.iso(start), "end_time": w.iso(end), "query": q, "page_size": 100, "sort_order": "asc"}
    for attempt in range(3):   # the log service times out now and then (HTTP 408)
        s, j = w.http("POST", f"{w.BASE}/log-entries", b, timeout=90)
        if s == 200:
            break
        sys.stderr.write(f"log-entries: HTTP {s} {str(j)[:120]}\n")
        time.sleep(5)
    else:
        return []
    items = (j or {}).get("items") or []
    if len(items) < 100:
        return items
    if depth >= 9 or end - start < 2:
        sys.stderr.write(f"log-entries: {w.iso(start)}..{w.iso(end)} still has 100+ lines after {depth} splits; "
                         "some may be missed\n")
        return items
    mid = start + (end - start) / 2
    return read_logs(name, start, mid, depth + 1) + read_logs(name, mid, end, depth + 1)


def env_summary(env):
    """Variables as K=V, with a patch or script shown by its size only, and a wallet, key or token only as set:
    these lines land in logs and transcripts."""
    out = []
    for k in sorted(env or {}):
        v = env[k]
        if k.endswith("_GZ_B64"):
            out.append(f"{k}=<{len(v)} chars>")
        elif "WALLET" in k or k.endswith(("_KEY", "_TOKEN")):
            out.append(f"{k}=<set>")
        else:
            out.append(f"{k}={v}")
    return " ".join(out)


def no_box_vars(env):
    bad = [k for k in env if k in BOX_VARS]
    if bad:
        sys.exit(f"{', '.join(bad)} can't be set by hand. The cap is 3 h; for longer, run testlease.py extend and "
                 "ask the coordinator to approve it.")


def cmd_create(a):
    name = check_name(a.name)
    if not leased(name):
        sys.exit(f"create needs a leased name: take a lock (testlease.py take --agent NAME) and name the group "
                 f"t<slot>-<agent>-[<lane>-]<card>-<n>, e.g. t5-q4nv30-3090-1. Old names ({name}) can't be created "
                 "any more.")
    slot = own(name)
    cls = class_name(a.cls or lease.parse_name(name)[2], is_nv(name))
    env = parse_kv(a.env)
    no_box_vars(env)
    env["BOX_MAX_SECS"] = str(lease.cap_secs(name))
    env.setdefault("WORKER", name)
    if a.sha:
        env["BASE_SHA"] = a.sha
    if a.tasks:
        env["TASKS"] = a.tasks
    if "BASE_SHA" not in env:
        sys.exit("needs --sha (a pushed commit)")
    if a.patch_from:
        env["PATCH_GZ_B64"], diff = make_patch(a.patch_from, env["BASE_SHA"])
        print(f"patch: {len(diff)} bytes, {len(env['PATCH_GZ_B64'])} chars as gzip+base64")
    b = body(name, class_id(cls), env, a.cpu, a.mem, a.storage_gb, a.priority)
    t_end = time.time() + min(a.retry, 520)
    lease.require_racewatch()                 # one lock makes many boxes, so taking it isn't the only check
    lease.set_state(slot, name, "creating")   # before the POST, so a crash mid-create still leaves a record
    while True:
        s, j = w.http("POST", w.CB, b)
        if 200 <= s < 300:
            lease.set_state(slot, name, "live")
            print(f"created {name} on {cls}, {a.priority}, {a.cpu} vCPU, {a.mem} MB: {env_summary(env)}")
            # Salad sometimes stops a new group at once, before it has a PC (amdtest-rdna4, 22 October). Start it.
            time.sleep(20)
            if ((group(name) or {}).get("current_state") or {}).get("status") == "stopped":
                s, _ = w.http("POST", f"{w.CB}/{name}/start")
                print(f"it was stopped at once; started it again: HTTP {s}")
            return
        msg = str(j)[:300]
        print(f"{time.strftime('%H:%M:%S', time.gmtime())}Z create {name}: HTTP {s} {msg}", flush=True)
        if "quota" not in msg or time.time() + 60 > t_end:
            # Only forget the group when Salad says it doesn't exist (a timed-out POST may have made it).
            if w.http("GET", f"{w.CB}/{name}")[0] == 404:
                lease.remove_group(slot, name)
            else:
                lease.set_state(slot, name, "live")
            sys.exit(1)
        time.sleep(60)


def cmd_set_env(a):
    name = check_name(a.name)
    own(name)
    g = group(name)
    if not g:
        sys.exit(f"no group {name}")
    cur = (g.get("container") or {}).get("environment_variables") or {}
    sets = parse_kv(a.env)
    if a.sha:
        sets["BASE_SHA"] = a.sha
    if a.tasks:
        sets["TASKS"] = a.tasks
    no_box_vars(sets)
    no_box_vars(a.unset or [])
    # The restart reads the cap again: 3 h, or to the end of a coordinator's approval (testlease.py approve).
    sets["BOX_MAX_SECS"] = str(lease.cap_secs(name))
    unsets = list(a.unset or [])
    if a.patch_from:
        base = sets.get("BASE_SHA") or cur.get("BASE_SHA")
        sets["PATCH_GZ_B64"], diff = make_patch(a.patch_from, base)
        print(f"patch: {len(diff)} bytes against {base[:12]}, {len(sets['PATCH_GZ_B64'])} chars as gzip+base64")
    elif a.no_patch:
        unsets.append("PATCH_GZ_B64")
    # A box created before the move can't run a commit from after it: its boot command can't find the new script,
    # and the old script hands over to a path the new commit doesn't have. It would sit on a billed PC doing
    # nothing, so say so instead. (nvtest.sh doesn't hand over, so only its script's commit matters.)
    if old_boot(g):
        env = {k: v for k, v in cur.items() if k not in unsets}
        env.update(sets)
        script, base = env.get("SCRIPT_SHA") or env.get("BASE_SHA"), env.get("BASE_SHA")
        if (script and moved(script)) or (not is_nv(name) and base and moved(base)):
            sys.exit(f"{name} was created before the Salad tools moved to earn/tuning/salad (7 November), so it "
                     f"can't run a commit from after that. Delete it and create a new box.")
    # A value that is already set doesn't make a new version, and Salad wouldn't restart the box, so a run can
    # always be repeated: RUN_ID changes every time.
    sets["RUN_ID"] = str(int(time.time()))
    s, j = w.http("PATCH", f"{w.CB}/{name}", env_patch(cur, sets, unsets), ctype="application/merge-patch+json")
    if not 200 <= s < 300:
        sys.exit(f"set-env {name}: HTTP {s} {str(j)[:300]}")
    new = ((j or {}).get("container") or {}).get("environment_variables") or {}
    print(f"set-env {name} at {time.strftime('%H:%M:%S', time.gmtime())}Z: {env_summary(new)}")
    if a.restart:
        inst = current(name)
        if inst:
            rs, rj = w.http("POST", f"{w.CB}/{name}/instances/{inst.get('instance_id') or inst.get('id')}/restart")
            print(f"restart: HTTP {rs} {'' if 200 <= rs < 300 else str(rj)[:200]}")
        else:
            print("restart: no instance on a PC")


def cmd_status(a):
    name = check_name(a.name)
    touch(name)
    g = group(name)
    if not g:
        print(f"{name}: no such group")
        return
    cs = g.get("current_state") or {}
    c = g.get("container") or {}
    res = c.get("resources") or {}
    print(f"{name}: {cs.get('status')} ({cs.get('description') or ''}), version {g.get('version')}, "
          f"{g.get('priority') or c.get('priority')}, {res.get('cpu')} vCPU, {res.get('memory')} MB, image {c.get('image')}")
    print(f"  env: {env_summary(c.get('environment_variables'))}")
    if cs.get("status") == "stopped":
        print("  stopped: `amdtest.py start` it (Salad stops a new group before a PC sometimes)")
    for i in instances(name):
        print(f"  instance {i.get('instance_id') or i.get('id')}: {i.get('state')}, machine {i.get('machine_id')}, "
              f"version {i.get('version')}, updated {i.get('update_time')}")


def cmd_logs(a):
    name = check_name(a.name)
    touch(name)
    t = time.time()
    mach = None
    if not a.any_machine:
        inst = current(name)
        mach = inst.get("machine_id") if inst else None
    lines = pick_lines(read_logs(name, since_t(a.since, t), t), mach, a.grep, tag(name))
    for ln in lines:
        print(fmt_line(*ln))
    if not lines:
        print(f"(no {tag(name)} lines since {a.since}" + (f" from machine {mach[:8]}" if mach else "") + ")")


def cmd_wait(a):
    """Polls the logs every 30 s and prints new lines until one matches --until, or --timeout (at most 520 s)."""
    name = check_name(a.name)
    touch(name)
    t0 = time.time()
    start = since_t(a.since, t0)
    shown = set()
    while True:
        t = time.time()
        for ln in pick_lines(read_logs(name, start, t), tag=tag(name)):
            if ln in shown:
                continue
            shown.add(ln)
            print(fmt_line(*ln), flush=True)
            if re.search(a.until, ln[2]):
                return
        if t - t0 > min(a.timeout, 520):
            print(f"(no line matched {a.until!r} in {int(t - t0)} s)")
            sys.exit(1)
        time.sleep(30)


def cmd_patch(a):
    base = a.sha or head(a.dir)
    b64, diff = make_patch(a.dir, base)
    print(f"patch against {base[:12]}: {len(diff)} bytes, {len(b64)} chars as gzip+base64")


def cmd_simple(a):
    name = check_name(a.name)
    own(name)
    if a.cmd == "delete":
        # A verified delete: Salad must answer 404 before the group counts as gone (and leaves a t- box's lease).
        if leased(name):
            ok, detail = lease.delete_leased(lease_api(), name)
        else:
            ok, detail = lease.verified_delete(lease_api(), name)
        print(f"delete {name}: {detail}")
        if not ok:
            sys.exit(1)
        print(f"note: Salad holds the name {name} for a while; `create {name}` fails with name_conflict until then")
        return
    elif a.cmd == "realloc":
        inst = current(name) or (instances(name) or [None])[0]
        if not inst:
            sys.exit(f"{name}: no instance to reallocate")
        s, j = w.http("POST", f"{w.CB}/{name}/instances/{inst.get('instance_id') or inst.get('id')}/reallocate")
    else:
        s, j = w.http("POST", f"{w.CB}/{name}/{a.cmd}")
    print(f"{a.cmd} {name}: HTTP {s} {'' if 200 <= s < 300 else str(j)[:300]}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create")
    c.add_argument("name")
    c.add_argument("cls", nargs="?", help="default: the card in a t- name")
    c.add_argument("--sha")
    c.add_argument("--tasks")
    c.add_argument("--env", nargs="*", default=[])
    c.add_argument("--patch-from")
    c.add_argument("--cpu", type=int, default=4)
    c.add_argument("--mem", type=int, default=8192)
    c.add_argument("--storage-gb", type=int, default=10)
    c.add_argument("--priority", default="high", choices=w.PRIS)
    c.add_argument("--retry", type=int, default=0, help="seconds to keep retrying a quota error (at most 520)")
    c.set_defaults(fn=cmd_create)
    e = sub.add_parser("set-env")
    e.add_argument("name")
    e.add_argument("env", nargs="*")
    e.add_argument("--sha")
    e.add_argument("--tasks")
    e.add_argument("--unset", nargs="*", default=[])
    e.add_argument("--patch-from")
    e.add_argument("--no-patch", action="store_true")
    e.add_argument("--no-restart", dest="restart", action="store_false",
                   help="don't restart the instance; wait for Salad to (slow: often 8+ min, or not at all)")
    e.set_defaults(fn=cmd_set_env)
    s = sub.add_parser("status")
    s.add_argument("name")
    s.set_defaults(fn=cmd_status)
    lg = sub.add_parser("logs")
    lg.add_argument("name")
    lg.add_argument("--since", default="30m")
    lg.add_argument("--any-machine", action="store_true")
    lg.add_argument("--grep")
    lg.set_defaults(fn=cmd_logs)
    wt = sub.add_parser("wait")
    wt.add_argument("name")
    wt.add_argument("--until", required=True)
    wt.add_argument("--since", default="2m")
    wt.add_argument("--timeout", type=int, default=480)
    wt.set_defaults(fn=cmd_wait)
    pt = sub.add_parser("patch")
    pt.add_argument("dir")
    pt.add_argument("--sha")
    pt.set_defaults(fn=cmd_patch)
    for n in ("start", "stop", "realloc", "delete"):
        x = sub.add_parser(n)
        x.add_argument("name")
        x.set_defaults(fn=cmd_simple)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
