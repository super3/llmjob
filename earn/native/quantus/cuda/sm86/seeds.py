"""seeds.py: build.py's kernels must not depend on Python's hash seed.

  python seeds.py <nvcc> <nvdisasm> <build dir> <arch> [<arch> ...]     e.g. sm_75 sm_86 sm_89 sm_120

For each arch whose header <build dir>/sm<NN>/qc_sm<NN>_cubin.h build.py already wrote, build.py runs again under
PYTHONHASHSEED 1 and 2, and each run must write a header with the same hash. The hand-written bodies (sm75/full75.py,
sm120/full120.py, sm89/hand.py) iterate sets of strings, whose order changes with the seed; a choice that followed
that order would build another kernel on some machines, or none. An arch with no header is skipped (its build step
has already failed and said so). Exit 1 on any difference or failed build.

Since 29 Nov 2026: an RTX 4090 race box's sm_89 build died with "TypeError: 'Opd' object is not subscriptable" in
the hand body's timing pass and its core ran the compiled kernel, while five other RTX 40 boxes built e84ef079 from
the same commit. Hash seeds were the suspect, but not the cause: on rig01 sm_89 built e84ef079 under 444 seeds, and
every arch built its listed hash in 16 runs each where every set of strings or objects iterated in a random order.
No seed changes the kernel today. This check keeps it that way.
"""
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def header_hash(path):
    m = re.search(r'_hash\[\] = "([0-9a-f]+)"', open(path, encoding="utf-8").read())
    return m[1] if m else None


def main():
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    nvcc, nvdisasm, root = sys.argv[1:4]
    bad = 0
    for arch in sys.argv[4:]:
        tag = arch.replace("_", "")
        want = os.path.join(root, tag, "qc_%s_cubin.h" % tag)
        if not os.path.exists(want):
            print("%s: no header in %s, skipped" % (arch, os.path.dirname(want)))
            continue
        h0 = header_hash(want)
        for seed in ("1", "2"):
            with tempfile.TemporaryDirectory() as d:
                env = dict(os.environ, PYTHONHASHSEED=seed)
                r = subprocess.run([sys.executable, os.path.join(HERE, "build.py"), nvcc, nvdisasm, d, "--arch", arch],
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, env=env)
                hdr = os.path.join(d, "qc_%s_cubin.h" % tag)
                h = header_hash(hdr) if os.path.exists(hdr) else None
            if h == h0:
                print("%s PYTHONHASHSEED=%s: %s, the same" % (arch, seed, h[:8]))
                continue
            bad += 1
            print("%s PYTHONHASHSEED=%s: %s, the first build %s. build.py said:\n%s"
                  % (arch, seed, h[:8] if h else "no kernel (exit %d)" % r.returncode, h0[:8],
                     "\n".join(r.stdout.strip().splitlines()[-6:])))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
