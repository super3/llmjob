"""full120.py: the RTX 50 (sm_120) kernel's body from the first round's layer to the last S-boxes, written by hand.

  python full120.py <in.cubin built with -DQC_COMPACT=2 -DQC_HAND75=2> <out.cubin> [key=value ...]

It is sm75/full75.py's body (the same blocks, arithmetic, scheduler, allocator and simulation) with what sm_120
needs done differently:

  * No uniform registers and no IMAD.X or IMAD.MOV: ptxas writes none of them for sm_120's adds. The partial
    rounds' constant comes through an LDC.64 by a pointer register, the last round's constants are immediates,
    and copies are MOVs.
  * The interface: ptxas loads the launch's zero from constant memory inside the function and makes small
    constants with HFMA2, so the entry and exit are read by pattern here (find_iface).
  * Branches are encoded from one of the cubin's own (sm120/fuse.py's bra_words).
  * .nv.capmerc.text is rebuilt for the new code (sm120/capmerc.py): which instructions have records, and the
    records of the constant loads.
  * fr=1 (full75.py's; a kernel built with -DQC_HAND75=3): the line's constants by an LDC.64 each from the parameter
    block in bank 0, and CUDA 13's return, which copies the address (MOV R2, R4) after its in-place MOV: both MOVs
    stay where ptxas put them, and the tail zeroes R3 and branches to the copy. fc=4 and frp=1..3 are card
    diagnostics with wrong hashes.

On an RTX 50 a nonce's time is its instruction count, an IMAD.WIDE counting about 3.5 and anything else 1
(quantus-ledger.md, 28 Nov), so the options that move work to the multiplier pipe (imx, anch, sq2) stay off.
mx and mxa (12 Dec) are the exception: an add with one carry in and no carry out written as IMAD.X in place of IADD.X,
so the count stays; with sbatch=4 and limit=26 that ran 1.4% faster a clock on an RTX 5070 and an RTX 5060 Ti.
RTX 40's reuse pass (reuse=2, swap=N, reuse2 below) lost 0.1-1.3% on both: the cache does not pay here.
Latencies: ptxas's own shortest distances in sm_120 code are 4 (add to add), 3 (WIDE to add), 5 (add to WIDE),
4 (WIDE to WIDE), 6 after a three-input add; lat=6 keeps every one of them, and with six warps a scheduler a
longer wait costs nothing.
"""
import os
import random
import re
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for d in ("sm89", "sm75", "sm86"):
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), d))
sys.path.insert(0, HERE)
import enc  # noqa: E402
import gen  # noqa: E402
import hand  # noqa: E402
import iface as IF  # noqa: E402
import patch as P89  # noqa: E402
import ref  # noqa: E402
import patch75  # noqa: E402
import full75 as F  # noqa: E402
import capmerc  # noqa: E402
import fuse  # noqa: E402
try:
    import templates120 as TB  # noqa: E402
except ImportError:             # before the first dump (QC_DUMP_TEMPLATES)
    TB = None

hx = gen.hx
OPT = F.OPT
# ldcs=4: a load's scoreboard has to be up before anything that waits on it is issued. With the pointer's step one
# cycle behind the first round's load, some warps of a block still stepped it too early (RTX 5070, 28 Nov).
DEFAULTS = dict(lat=6, plat=6, imx=0, anch=0, sq2=0, dmx=0, sqmul=0, ldcs=4)
P = ref.P


class WriteAfterWrite(dict):
    """hand.LATW for sm_120. full75.timing lets a second write to a register or predicate follow the first by
    LATW[first's unit] - LATW.get(second's unit) + 1 cycles, with Ada's figures (a WIDE lands two cycles after an
    add). On sm_120 ptxas reads a WIDE's result after 3 cycles and an add's after 4, and never puts two writes to
    one register closer than 4 or 5 whatever their units, so Ada's rule let an older write land last: the first
    hand kernels gave wrong hits at every latency (28 Nov). Here every second write waits waw cycles."""
    def __getitem__(self, k):
        return OPT.get("waw", 6)

    def get(self, k, d=None):
        return 1


def clean(text):
    t = re.sub(r"\s*[&?]\S+", "", text).replace(".reuse", "")
    return re.sub(r"\s+", " ", t).strip().rstrip(";").strip()


def canon(t):
    """An IADD3 or IADD3.X as nvdisasm prints it for sm_120: always with both carry-out fields."""
    m = re.match(r"((?:@!?P\d )?)(IADD3(?:\.X)?) (.*)$", t)
    if not m:
        return t
    a = [x.strip() for x in m[3].split(",")]
    npo = len(a) - 1 - (5 if m[2].endswith(".X") else 3)
    a = a[:1 + npo] + ["PT"] * (2 - npo) + a[1 + npo:]
    if m[2] == "IADD3" and OPT.get("x3", 1):
        # x3 (default): no plain IADD3. On sm_120 only IADD3.X has been seen to give two carry outs right
        # (sm120/fuse.py's fused adds); a plain one is written as IADD3.X with no carry in.
        # (-R is ~R + 1: the 1 comes in as a carry)
        neg = [i for i in range(3, 6) if a[i].startswith("-R")]
        assert len(neg) <= 1, t
        for i in neg:
            a[i] = "~" + a[i][1:]
        return m[1] + "IADD3.X " + ", ".join(a + ["PT" if neg else "!PT", "!PT"])
    return m[1] + m[2] + " " + ", ".join(a)


def dest_regs(t):
    """Registers an instruction writes, for the ones find_iface has to follow."""
    t = re.sub(r"^@!?P\d ", "", t)
    op, _, rest = t.partition(" ")
    a = [x.strip() for x in rest.split(",")] if rest else []
    if not a or not re.fullmatch(r"R\d+", a[0]) or op.startswith(("ST", "BRA", "RET", "CALL", "ISETP", "ATOM")):
        return []
    d = int(a[0][1:])
    return [d, d + 1] if ("WIDE" in op or ".64" in op) else [d]


def find_iface(cubin):
    body, labels, entry, ret, retreg = IF.function(cubin)
    texts = [clean(r["text"]) for r in body]
    mark = re.compile(r"IMAD R(\d+), R(\d+), 0x([0-9a-f]+), R(\d+)$")
    fr = OPT.get("fr", 0)
    inp = [[None, None] for _ in range(2 if fr else 12)]
    zreg = None
    origin = {}
    lab_addrs = set(labels.values())
    for r, t in zip(body, texts):
        if (r["addr"] in lab_addrs and r["addr"] != entry) or "BRA" in t:
            break
        m = mark.match(t)
        if m and 0x1001 <= int(m[3], 16) < 0x1200:
            k = int(m[3], 16) - 0x1001
            inp[(k % 0x100) // 2][k // 0x100] = origin.get(int(m[4]), int(m[4]))
            zreg = int(m[2])
            origin[int(m[1])] = int(m[1])
            continue
        m2 = re.match(r"MOV R(\d+), R(\d+)$", t)
        if m2:
            origin[int(m2[1])] = origin.get(int(m2[2]), int(m2[2]))
            continue
        for d in dest_regs(t):
            origin[d] = d
    assert all(x is not None for p in inp for x in p), inp
    first = next(i for i, t in enumerate(texts) if mark.match(t) and 0x2001 <= int(mark.match(t)[3], 16) < 0x2200)
    # the exit begins where the straight-line run that holds the output markers begins
    start = first
    while start > 0 and body[start]["addr"] not in lab_addrs and "BRA" not in texts[start - 1]:
        start -= 1
    tok = {}
    for t in texts[start:]:
        if t.startswith("RET"):
            break
        assert not t.startswith("@") and "BRA" not in t, "the exit is not straight-line: " + t
        m = mark.match(t)
        m2 = re.match(r"MOV R(\d+), R(\d+)$", t)
        if m and 0x2001 <= int(m[3], 16) < 0x2200:
            k = int(m[3], 16) - 0x2001
            tok[int(m[1])] = ((k % 0x100) // 2, k // 0x100)
        elif m2:
            if int(m2[2]) in tok:
                tok[int(m2[1])] = tok[int(m2[2])]
            else:
                tok.pop(int(m2[1]), None)
        else:
            for d in dest_regs(t):
                tok.pop(d, None)
    out = [[[], []] for _ in range(1 if fr else 12)]
    for r, (i, h) in tok.items():
        out[i][h].append(r)
    assert all(o[0] and o[1] for o in out), out
    cbase = None
    if fr:
        # fr=1: z (QcLaunch.zero, offset 0x88 in the parameter block) is loaded from constant bank 0 here, and the
        # line's constants are QcLaunch.c at the block's start
        zl = [t for t in texts if re.fullmatch(r"LDC R%d, c\[0x0\]\[0x[0-9a-f]+\]" % zreg, t)]
        assert zl, "fr=1: z is not loaded from the parameter block"
        cbase = int(re.search(r"0x([0-9a-f]+)\]$", zl[0])[1], 16) - 0x88
    # the return address: the RET's pair as the compiled exit leaves it (an immediate and a zero). With fr=1 CUDA 13
    # sets another register to the immediate and copies it to the RET's register at the end (MOV R2, R4): the
    # immediate's MOV stays in place and the copy follows it in the tail.
    retfix, ret_copy = [], None
    for rr in (retreg, retreg + 1):
        defs = [t for t in texts if rr in dest_regs(t)]
        assert defs, "R%d, which the return needs, is not set in the function" % rr
        t = defs[-1]
        mc = re.match(r"MOV R%d, R(\d+)$" % rr, t)
        if mc and rr == retreg:
            src = int(mc[1])
            ret_copy = [r["addr"] for r, x in zip(body, texts) if x == t][-1]
            t = [x for x in texts if src in dest_regs(x)][-1]
            rr = src
        m = re.match(r"MOV R%d, (0x[0-9a-f]+)$" % rr, t)
        if m:
            retfix.append("MOV R%d, %s" % (rr, m[1]))
            ret_mov = [r["addr"] for r, x in zip(body, texts) if x == t][-1]
        elif re.match(r"HFMA2 R%d, -RZ, RZ, 0, 0$" % rr, t):
            retfix.append("MOV R%d, 0x0" % rr)
        else:
            raise AssertionError("the return register R%d is set by %r" % (rr, t))
    regs_w, preds_w = set(), set()
    for t in texts:
        regs_w.update(dest_regs(t))
        tt = re.sub(r"^@!?P\d ", "", t)
        op, _, rest = tt.partition(" ")
        a = [x.strip() for x in rest.split(",")]
        if op.startswith(("IADD3", "IMAD.WIDE")):
            preds_w.update(int(x[1]) for x in a[1:3] if re.fullmatch(r"P\d", x))
        if op.startswith("ISETP") and re.fullmatch(r"P\d", a[0]):
            preds_w.add(int(a[0][1]))
    return dict(inp=inp, out=out, entry=entry, ret=ret, retreg=retreg, retfix=retfix, keep=[],
                clob=sorted(regs_w), cpreds=sorted(preds_w), n=len(body), exit_at=body[start]["addr"],
                ret_mov=ret_mov, ret_copy=ret_copy, cbase=cbase)


GLOBAL1 = ["cnt", "rcp", "k", "pp", "zr"]
CONSTS = [None]
BASE = gen.Prog      # sm89/gen.py's own class, before run() points gen.Prog at this file's


class Prog120(F.ProgAll):
    """full75's program with switches that put one kind of instruction back to a form ptxas itself writes for
    sm_120, to find on a card which hand form the card computes differently (each costs instructions):
      arith=0   products and squares as sm89/gen.py has them (five WIDE, single carries) in place of gen75's folds
      e2=1      the external layer's sums two values at a time with single carries
      s2=1      the partial rounds' sums one term at a time with single carries"""

    def fold(self, L0, L1, M0, u, T, pa, pb, out=None, plus=None):
        # zt=1: where a fold has no T it takes ~%zr (a register that holds zero) in place of the immediate -1, so
        # its first add is the all-register form the S-boxes use
        # plus: sm75/full75.py's dl=1 puts an operand in that slot instead (its dmul passes plus=None without dl)
        if T is None and plus is None and OPT.get("zt", 0):
            T = "%zr"
        return super().fold(L0, L1, M0, u, T, pa, pb, out=out, plus=plus)

    def line_const(self, off):
        # fr=1: no IADD3 with a bank-0 operand to take the form from in a CUDA 13 cubin; an LDC.64 per constant
        if OPT.get("fc", 0) == 4:
            return ("x", "RZ", "RZ")        # fc=4, a card diagnostic: no constant loaded (wrong hashes)
        name = self.tmp("lc")
        self.pairs.add(name)
        self.emit("LDC.64 %%%s, c[0x0][0x%x]" % (name, off))
        return ("x", "%%%s.0" % name, "%%%s.1" % name)

    def _out(self, v, out):
        if out is None:
            return v
        self.emit("MOV %s, %s" % (out[0], v[0]))
        self.emit("MOV %s, %s" % (out[1], v[1]))
        return out

    def mul(self, a, b, out=None):
        if OPT.get("arith", 1):
            return super().mul(a, b, out=out)
        return self._out(BASE.mul(self, a, b), out)

    def sqr(self, x):
        if OPT.get("arith", 1):
            return super().sqr(x)
        return BASE.sqr(self, x)

    def dmul(self, a, i, L, H, out=None):
        if OPT.get("arith", 1):
            return super().dmul(a, i, L, H, out=out)
        return BASE.dmul(self, a, i, L, H, out=out)

    def step(self, *ins, out3=None):
        if not OPT.get("e2", 0):
            return super().step(*ins, out3=out3)
        if len(ins) == 3:
            return self.step(self.step(ins[0], ins[1]), ins[2], out3=out3)
        w = out3 or tuple("%" + self.tmp("q") for _ in range(3))
        a, b = ins
        p1, q1 = self.pred(), self.pred()
        top = [v[3] for v in ins if len(v) > 3]
        self.emit("IADD3 %s, %s, %s, %s, RZ" % (w[0], p1, a[1], b[1]))
        self.emit("IADD3.X %s, %s, %s, %s, RZ, %s, !PT" % (w[1], q1, a[2], b[2], p1))
        self.emit("IADD3.X %s, %s, %s, !PT" % (w[2], ", ".join((top + ["RZ", "RZ", "RZ"])[:3]), q1))
        return ("q",) + tuple(w)

    def sum12(self, terms, S=None):
        if not OPT.get("s2", 0):
            return super().sum12(terms, S)
        S = S or self.tmp("S")
        self.pairs.add(S)
        p = self.pred()
        self.emit("IADD3 %%%s.0, %s, %s, %s, RZ" % (S, p, terms[0], terms[1]))
        self.emit("IADD3.X %%%s.1, RZ, RZ, RZ, %s, !PT" % (S, p))
        for t in terms[2:]:
            p = self.pred()
            self.emit("IADD3 %%%s.0, %s, %%%s.0, %s, RZ" % (S, p, S, t))
            self.emit("IADD3.X %%%s.1, RZ, RZ, %%%s.1, %s, !PT" % (S, S, p))
        return S


def build(c, cbase=None):
    """full75.build with the partial rounds' constants through LDC.64 [%pp] and the last round's as immediates."""
    g = Prog120()
    S = [("%%s%dl" % i, "%%s%dh" % i) for i in range(12)]
    g.pairs.update(F.GLOBAL2)

    def sums(y):
        if OPT.get("kf", 0):
            # kf=1 (full75.py's): the round's constant is the sum's thirteenth value, the tables in bank 3 rewritten
            # (full75.kf_consts), so no 64-bit add of the constant follows the sum
            rc = g.tmp("rc")
            g.pairs.add(rc)
            g.emit("LDC.64 %%%s, c[0x3][%%pp]" % rc)
            g.sums2([y[0]] + [S[i][0] for i in range(1, 12)], [y[1]] + [S[i][1] for i in range(1, 12)],
                    ("%%%s.0" % rc, "%%%s.1" % rc))
            return "L", "H"
        if OPT["sum2"]:
            g.sums2([y[0]] + [S[i][0] for i in range(1, 12)], [y[1]] + [S[i][1] for i in range(1, 12)])
        else:
            g.sum12([y[0]] + [S[i][0] for i in range(1, 12)], "L")
            g.sum12([y[1]] + [S[i][1] for i in range(1, 12)], "H")
        rc = g.tmp("rc")
        g.pairs.add(rc)
        g.emit("LDC.64 %%%s, c[0x3][%%pp]" % rc)
        return g.add64("L", "%%%s.0" % rc), g.add64("H", "%%%s.1" % rc)

    g.block = "ent"
    # probe=N (tools/qcdrv.cu probe, sm120/probe_ref.py): a short path through the same code, to find on a card
    # which block computes something else than the simulator: 1 nothing (in and out), 2 the S-boxes once,
    # 3 one external layer (row 2's constants) then the S-boxes, 4 the 22 partial rounds then the S-boxes.
    probe = OPT.get("probe", 0)
    g.emit("IADD3 %%cnt, RZ, 0x%x, RZ" % ({2: 0xf, 3: 0xe, 4: 0xf}.get(probe, 0)))
    g.emit("IADD3 %%rcp, RZ, 0x%x, RZ" % (c["seq"] + 2 * 0x60))
    g.emit("IADD3 %zr, RZ, 0x0, RZ")
    if OPT["sum2"]:
        g.emit("IADD3 %L.1, RZ, RZ, RZ")      # sums2 never writes the low sum's high word
    if OPT.get("fr", 0):
        # fr=1 (full75.py's): the first round (block F) and element 0 of the last layer (block Z) by hand too
        g.block = "F"
        frp = OPT.get("frp", 0)         # card diagnostics (wrong hashes): 1 F then Z, 2 straight to Z
        if frp == 2:
            g.emit("BRA .EXIT")
        g.first(("%xa0", "%xa1"), ("%xb0", "%xb1"), S, cbase)
        g.sub = 9
        g.emit("BRA .EXIT" if frp == 1 else "BRA .S")
        g.sub = 0
        g.block = "Z"
        g.ext0(S, None, ("%hlo", "%hhi"))
    g.block = "Ppro"
    g.emit("IADD3 %%pp, RZ, 0x%x, RZ" % c["p22"])
    y = g.sbox(S[0])
    L0, H0 = sums(y)
    g.dmul(y, 0, L0, H0, out=S[0])
    g.emit("IADD3 %k, RZ, 0x1, RZ")
    g.emit("IADD3 %pp, %pp, 0x8, RZ")
    g.block = "Ploop"
    for i in range(1, 12):
        g.dmul(S[i], i, "L", "H", out=S[i])
    y = g.sbox(S[0])
    L0, H0 = sums(y)
    g.dmul(y, 0, L0, H0, out=S[0])
    g.emit("IADD3 %pp, %pp, 0x8, RZ")
    g.emit("IADD3 %k, %k, 0x1, RZ")
    g.emit("ISETP.NE.AND $q, PT, %k, 0x16, PT")
    g.emit("@$q BRA .LOOP")
    g.block = "Pepi"
    for i in range(1, 12):
        g.sub = (i - 1) // 4
        if OPT.get("kt", 0):
            # kt=1: the terminal constants ride the layer before the partial rounds (full75.kf_consts)
            g.dmul(S[i], i, "L", "H", out=S[i])
            continue
        Li = g.add64("L", hx(ref.RC_T0[i] & 0xFFFFFFFF))
        Hi = g.add64("H", hx(ref.RC_T0[i] >> 32))
        g.dmul(S[i], i, Li, Hi, out=S[i])
    g.sub = 0
    # sq3=1 (full75.py's, q8-nv on sm_120): a full round's S-box hands the layer three words, the high sum's
    # carries counted into the third, and the layer takes the fold's corrections (with imx bit 4, as IADD.X here)
    C = ["%%s%dc" % i for i in range(12)] if OPT.get("sq3", 0) else None
    g.block = "S"
    for i in range(12):
        g.sub = i // OPT["sbatch"]
        g.sbox(S[i], out=S[i], cnt=C[i] if C else None)
    g.sub = 0
    g.block = "Sx"
    g.emit("ISETP.NE.AND $pe, PT, %cnt, 0xf, PT")
    g.emit("@!$pe BRA .EXIT")
    g.block = "E"
    g.ext(S, C)
    g.sub = 0
    g.block = "Ex"
    g.emit("IADD3 %cnt, %cnt, 0x1, RZ")
    g.emit("IADD3 %rcp, %rcp, 0x60, RZ")
    g.emit("ISETP.NE.AND $xa, PT, %cnt, 0x3, PT")
    g.emit("ISETP.NE.AND $xb, PT, %cnt, 0xc, PT")
    g.emit("ISETP.NE.AND $xc, PT, %cnt, 0x7, PT")
    g.emit("@!$xa BRA .P")
    g.emit("@!$xb BRA .P")
    g.emit("@$xc BRA .S")
    g.emit("IADD3 %%rcp, RZ, 0x%x, RZ" % c["seq"])
    if C:
        # the one layer that follows a layer takes two-word inputs (its table row is left alone): counts zero
        for i in range(12):
            g.emit("IADD3 %s, RZ, 0x0, RZ" % C[i])
    g.emit("BRA .E")
    return g, S


def probe_ref(probe, s):
    """What the function returns for the state s: the whole body, or a probe's short path."""
    s = [v % P for v in s]
    if not probe:
        return F.ref_all(s)
    if probe == 3:
        s = F.ext(s, F.RC_SEQ[2])
    if probe == 4:
        x = s[0]
        for r in range(22):
            x = ref.partial(s, ref.sbox(x), F.RC_P22[r])
        s[0] = x
        for i in range(1, 12):
            s[i] = (s[i] + ref.RC_T0[i]) % P
    if probe >= 2:
        s = [ref.sbox(v) for v in s]
    return s


I2_RE = re.compile(r"IADD3\.X (R\d+), (P\d|PT), PT, (R\d+|RZ), (R\d+|RZ), RZ, (P\d|!PT), !PT$")


I3_RE = re.compile(r"IADD3\.X (R\d+), (P\d|PT), PT, (R\d+), ~(R\d+), RZ, PT, !PT$")


def to_iadd(t):
    """i2=1: an add of two registers with at most one carry in and one carry out, as CUDA 13 writes it for sm_120
    (IADD / IADD.X, two sources) in place of the three-input IADD3.X; None when it is not of that shape."""
    m = I2_RE.match(t)
    if not m and OPT.get("i3", 0):
        # i3=1: a - b (canon's IADD3.X a, ~b with the 1 as a carry in) as the two-source IADD a, -b, carry out kept
        m3 = I3_RE.match(t)
        if m3:
            d, co, a, b = m3.groups()
            return "IADD %s, %s%s, -%s" % (d, "" if co == "PT" else co + ", ", a, b)
    if not m:
        return None
    d, co, a, b, ci = m.groups()
    outs = "" if co == "PT" else co + ", "
    if ci == "!PT":
        return "IADD %s, %s%s, %s" % (d, outs, a, b)
    return "IADD.X %s, %s%s, %s, %s" % (d, outs, a, b, ci)


X3_RE = re.compile(r"IADD3\.X (R\d+), (PT|P\d), (PT|P\d), ([^,]+), ([^,]+), ([^,]+), (!?P[0-9T]), (!?P[0-9T])$")
SP_BLOCKS = {1: "S", 2: "E", 4: "P"}


def split_adds(code, mask, blocks=0):
    """sp=mask (q8-nv): three-input adds as two two-input ones (IADD / IADD.X, one carry in and one out each).
    On sm_120 an IADD3 holds the ALU two cycles, as an IMAD.WIDE does, while a two-source IADD runs where the WIDE's
    multiplier work does, one cycle. The body is ALU-bound, so trading one IADD3 for two IADDs moves load to the other
    side. x + y + z + c1 + c2 with carry outs P, Q becomes t = x + y + c1 (out P'), d = t + z + c2 (out Q'): the two
    outs count the same overflow as the IADD3's two, and every reader takes both, so only their sum matters.
    mask 1: three registers (two carry outs or none); 2: two sources (a register and a register, RZ or an
    immediate), two carry ins, no carry out (the folds' corrections); 4: one source and two carry ins.
    blocks (spb): blocks to leave alone (1 S, 2 E, 4 partial rounds)."""
    out, n = [], 0
    for x in code:
        t, unit, b = x
        m = X3_RE.match(t)
        skip = any(blocks & k and (b == v or (v == "P" and b.startswith("P"))) for k, v in SP_BLOCKS.items())
        if not m or skip:
            out.append(x)
            continue
        d, co1, co2, a, bb, c, ci1, ci2 = m.groups()
        srcs = [s for s in (a, bb, c) if s != "RZ"]
        cins = [p for p in (ci1, ci2) if p != "!PT"]
        couts = [p for p in (co1, co2) if p != "PT"]
        kind = 1 if len(srcs) == 3 else 2 if len(srcs) == 2 else 4 if len(srcs) == 1 else 0
        if not (mask & kind) or len(couts) == 1 or (kind != 1 and (len(cins) != 2 or couts)):
            out.append(x)
            continue
        isneg = lambda s: s.startswith(("~", "-")) and not s.startswith("-0x")
        isimm = lambda s: s.startswith(("0x", "-0x"))
        if sum(1 for s in srcs if isneg(s) or isimm(s)) > 1:
            out.append(x)
            continue
        while len(srcs) < 3:
            srcs.append("RZ")
        while len(cins) < 2:
            cins.append("!PT")
        # the first add takes the source that is also the destination (so the second never reads a clobbered one)
        # and the negated or immediate source, which an IADD takes only second
        must = [i for i, s in enumerate(srcs) if s.lstrip("~-") == d or isneg(s) or isimm(s)]
        if len(must) > 2:
            out.append(x)
            continue
        order = must + [i for i in range(3) if i not in must]
        p1, r = [srcs[order[0]], srcs[order[1]]], srcs[order[2]]
        if isneg(p1[0]) or isimm(p1[0]):
            p1 = [p1[1], p1[0]]
        if p1[1] == "RZ" and r != "RZ":
            p1[1], r = r, "RZ"
        # carries: the first add's out must not be the second add's in
        ciA, ciB = cins
        if couts:
            pick = lambda ci: (couts[0], couts[1]) if couts[0] != ci.lstrip("!") else (couts[1], couts[0])
            coA, coB = pick(ciB)
            if coA == ciB.lstrip("!"):
                ciA, ciB = ciB, ciA
                coA, coB = pick(ciB)
                if coA == ciB.lstrip("!"):
                    out.append(x)
                    continue
        else:
            coA = coB = "PT"
        out.append(["IADD3.X %s, %s, PT, %s, %s, RZ, %s, !PT" % (d, coA, p1[0], p1[1], ciA), unit, b])
        out.append(["IADD3.X %s, %s, PT, %s, %s, RZ, %s, !PT" % (d, coB, d, r, ciB), unit, b])
        n += 1
    return out, n


WIDE0_RE = re.compile(r"IMAD\.WIDE\.U32 R(\d+), (R\d+), (R\d+), RZ$")


def split_wides(code, blocks=0):
    """hl=1 (q8-nv): an IMAD.WIDE.U32 with no addend and no carry out as IMAD (low word) + IMAD.HI.U32 (high word).
    On sm_120 a WIDE holds the ALU two of its four multiplier cycles (lab, 29 Nov), and the hand body is ALU-bound
    with the multiplier about a fifth below it; whether IMAD.HI holds the ALU is what the trial measures.
    hlb: blocks to leave alone (1 S, 2 E, 4 partial rounds). The half that would clobber a source goes last."""
    out, n = [], 0
    for x in code:
        t, unit, b = x
        m = WIDE0_RE.match(t)
        skip = any(blocks & k and (b == v or (v == "P" and b.startswith("P"))) for k, v in SP_BLOCKS.items())
        if not m or skip:
            out.append(x)
            continue
        d, a, bb = int(m[1]), m[2], m[3]
        srcs = (int(a[1:]), int(bb[1:]))
        lo = ["IMAD R%d, %s, %s, RZ" % (d, a, bb), "M", b]
        hi = ["IMAD.HI.U32 R%d, %s, %s, RZ" % (d + 1, a, bb), "M", b]
        if d in srcs and d + 1 in srcs:
            out.append(x)
            continue
        out += [hi, lo] if d in srcs else [lo, hi]
        n += 1
    return out, n


def split_xc(code, blocks=0):
    """xc=1 (q8-nv): an add with two carries in, at most two sources and no carry out (the folds' corrections,
    x + imm + c1 + c2) as IADD.X t = x + imm + c1 and IMAD.X d = RZ * RZ + t + c2, so one carry goes through the
    multiplier, which on sm_120 has room while the ALU binds. xcb: blocks to leave alone (1 S, 2 E, 4 partial)."""
    out, n = [], 0
    for x in code:
        t, unit, b = x
        m = X3_RE.match(t)
        skip = any(blocks & k and (b == v or (v == "P" and b.startswith("P"))) for k, v in SP_BLOCKS.items())
        if not m or skip:
            out.append(x)
            continue
        d, co1, co2, a, bb, c, ci1, ci2 = m.groups()
        srcs = [s for s in (a, bb, c) if s != "RZ"]
        if co1 != "PT" or co2 != "PT" or len(srcs) > 2 or "!PT" in (ci1, ci2) or c != "RZ":
            out.append(x)
            continue
        if len(srcs) == 2 and (a.startswith(("~", "-")) and not a.startswith("-0x")):
            out.append(x)
            continue
        out.append(["IADD3.X %s, PT, PT, %s, %s, RZ, %s, !PT" % (d, a, bb, ci1), unit, b])
        out.append(["IMAD.X %s, RZ, RZ, %s, %s" % (d, d, ci2), "M", b])
        n += 1
    return out, n


def enc_imadx(t):
    """IMAD.X d, RZ, RZ, c, [!]P for sm_120 (CUDA 13's own: opcode 0x224, bits 73 and 74, carry in 87, negation 90)."""
    m = re.fullmatch(r"IMAD\.X R(\d+), RZ, RZ, R(\d+), (!?)P([0-6T])", t)
    assert m, t
    ci = 7 if m[4] == "T" else int(m[4])
    lo = 0x224 | 7 << 12 | int(m[1]) << 16 | 255 << 24 | 255 << 32
    hi = int(m[2]) | 0x600 | 7 << 17 | ci << 23 | (1 << 26 if m[3] else 0)
    return lo, hi


def enc_imadx2(t):
    """mx=1: full75.py's imx adds kept on the multiplier as IMAD.X d, a, 0x1, c, [!]P or IMAD.X d, RZ, RZ, c, [!]P.
    enc_imadx's fields, with the immediate form's opcode 0x824 (b at 32..63), as IADD and IMAD.WIDE take theirs."""
    m = re.fullmatch(r"IMAD\.X R(\d+), (R\d+|RZ), (0x[0-9a-f]+|RZ), (R\d+|RZ), (!?)P([0-6T])", t)
    assert m, t
    reg = lambda s: 255 if s == "RZ" else int(s[1:])
    ci = 7 if m[6] == "T" else int(m[6])
    if m[3] == "RZ":
        lo = 0x224 | 255 << 32
    else:
        lo = 0x824 | int(m[3], 16) << 32
    lo |= 7 << 12 | int(m[1]) << 16 | reg(m[2]) << 24
    hi = reg(m[4]) | 0x600 | 7 << 17 | ci << 23 | (1 << 26 if m[5] else 0)
    return lo, hi


def enc_imad(t):
    """IMAD / IMAD.HI.U32 words for sm_120 (CUDA 13's own: opcode 0x224 with bit 73, 0x227; c at 64)."""
    m = re.fullmatch(r"(IMAD|IMAD\.HI\.U32) R(\d+), R(\d+), R(\d+), (R\d+|RZ)", t)
    assert m, t
    reg = lambda s: 255 if s == "RZ" else int(s[1:])
    lo = (0x224 if m[1] == "IMAD" else 0x227) | 7 << 12 | int(m[2]) << 16 | int(m[3]) << 24 | int(m[4]) << 32
    hi = reg(m[5]) | (0x200 if m[1] == "IMAD" else 0) | 7 << 17 | 15 << 23
    return lo, hi


I4_RE = re.compile(r"IADD3\.X (R\d+), (P\d|PT), PT, (R\d+|RZ), (~R\d+|R\d+|RZ|-?0x[0-9a-f]+), RZ, (!?P[0-9T]), !PT$")


def to_iadd4(t):
    """sp or i4=1 (q8-nv): any two-source IADD3.X with one carry in and one out as IADD / IADD.X (encoded by
    enc_iadd). Also full75.py's IMAD.X d, a, 0x1, c, P and IMAD.X d, RZ, RZ, c, P (imx: adds on Ada's multiplier)
    as IADD.X d, a, c, P: sm_120 has no such IMAD.X to encode from, and an IADD.X holds its ALU only one cycle."""
    mx = re.fullmatch(r"IMAD\.X (R\d+), (R\d+|RZ), 0x1, (R\d+|RZ), (!?P[0-6T])", t) or \
        re.fullmatch(r"IMAD\.X (R\d+), RZ, RZ, (R\d+|RZ), (!?P[0-6T])", t)
    if mx:
        g = mx.groups()
        return "IADD.X %s, %s, %s, %s" % (g if len(g) == 4 else (g[0], g[1], "RZ", g[2]))
    m = I4_RE.match(t)
    if not m:
        return None
    d, co, a, b, ci = m.groups()
    outs = "" if co == "PT" else co + ", "
    if ci == "!PT" and not b.startswith("~"):
        return "IADD %s, %s%s, %s" % (d, outs, a, b)
    if ci == "PT" and b.startswith("~"):
        return "IADD %s, %s%s, -%s" % (d, outs, a, b[1:])
    return "IADD.X %s, %s%s, %s, %s" % (d, outs, a, b, ci)


IADD_ANY = re.compile(r"(IADD(?:\.X)?) (R\d+), (?:(P\d), )?(R\d+|RZ), ([-~]?R\d+|RZ|-?0x[0-9a-f]+)(?:, (!?P[0-9T]))?$")


def enc_iadd(t):
    """IADD / IADD.X words for sm_120 from the fields read off CUDA 13's own (q8-nv, 28 Nov): opcode 0x235 (0x835
    with an immediate source at 32..63), destination 16, sources 24 and 32, b negated 63 (a register), .X 74, carry
    out 81 (7 = none), carry in 87 with its negation at 90 (7 and 1 = none). Control bits are left zero."""
    m = IADD_ANY.fullmatch(t)
    assert m, t
    op, d, co, a, b, ci = m.groups()
    reg = lambda s: 255 if s == "RZ" else int(s[1:])
    if b.startswith(("0x", "-0x")):
        lo = 0x835 | int(b, 16) % (1 << 32) << 32
    else:
        lo = 0x235 | reg(b.lstrip("-~")) << 32 | (1 << 63 if b[0] in "-~" else 0)
    lo |= 7 << 12 | int(d[1:]) << 16 | reg(a) << 24      # guard PT at 12
    cin, cneg = (7, 1) if ci is None else (7 if ci.endswith("T") else int(ci[-1]), 1 if ci.startswith("!") else 0)
    hi = (1 << 10 if op == "IADD.X" else 0) | (7 if co is None else int(co[1:])) << 17 | cin << 23 | cneg << 26
    return lo, hi


def from_iadd4(t):
    """The IADD3.X an IADD / IADD.X of any form stands for (the simulator's reading)."""
    m = IADD_ANY.fullmatch(t)
    if not m:
        return t
    op, d, co, a, b, ci = m.groups()
    if op == "IADD":
        assert ci is None, t
        if b.startswith("-R"):
            b, ci = "~" + b[1:], "PT"
        else:
            ci = "!PT"
    return "IADD3.X %s, %s, PT, %s, %s, RZ, %s, !PT" % (d, co or "PT", a, b, ci)


def from_iadd(t):
    """The IADD3.X that to_iadd turned into t (for the simulator); t itself when it is not an IADD."""
    if (OPT.get("sp", 0) or OPT.get("i4", 0)) and t.startswith("IADD") and not t.startswith(("IADD3", "IADD.64")):
        return from_iadd4(t)
    mn = re.fullmatch(r"IADD (R\d+), (?:(P\d), )?(R\d+), -(R\d+)", t)
    if mn:
        d, co, a, b = mn.groups()
        return "IADD3.X %s, %s, PT, %s, ~%s, RZ, PT, !PT" % (d, co or "PT", a, b)
    m = re.fullmatch(r"(IADD(?:\.X)?) (R\d+), (?:(P\d), )?(R\d+|RZ), (R\d+|RZ)(?:, (P\d))?", t)
    if not m or m[2] is None:
        return t
    op, d, co, a, b, ci = m.groups()
    if op == "IADD" and ci is not None:
        return t
    return "IADD3.X %s, %s, PT, %s, %s, RZ, %s, !PT" % (d, co or "PT", a, b, ci or "!PT")


def iadd_shape(t):
    m = re.fullmatch(r"(IADD(?:\.X)?) R\d+, (?:(P\d), )?(R\d+|RZ), (-?)(R\d+|RZ)(?:, (P\d))?", t)
    return None if m is None else (m[1], m[2] is not None, m[4] == "-", m[6] is not None)


def iadd_words(text, rows):
    """IADD / IADD.X from one of the kernel's own of the same shape: destination at bit 16, sources at 24 and 32,
    carry out at 81, carry in at 87 (sm89/enc.py's IADD3 fields; the read back checks them)."""
    sh = iadd_shape(text)
    tm = next(r for r in rows if iadd_shape(clean(r["text"])) == sh)
    m = re.fullmatch(r"IADD(?:\.X)? R(\d+), (?:P(\d), )?(R\d+|RZ), -?(R\d+|RZ)(?:, P(\d))?", text)
    reg = lambda x: 255 if x == "RZ" else int(x[1:])
    w = tm["lo"] | (tm["hi"] & ~enc.CTRL_MASK) << 64
    w = enc.setf(w, 16, 8, int(m[1]))
    w = enc.setf(w, 24, 8, reg(m[3]))
    w = enc.setf(w, 32, 8, reg(m[4]))
    if m[2] is not None:
        w = enc.setf(w, 81, 3, int(m[2]))
    if m[5] is not None:
        w = enc.setf(w, 87, 3, int(m[5]))
    return w & ((1 << 64) - 1), w >> 64


def bra_words(text, here, labs, tmpl):
    """[@[!]Pn] BRA <label> from one of the cubin's own branches: the guard at bit 12 (15 = not), the distance
    as fuse.bra_words writes it."""
    m = re.match(r"(?:@(!?)P(\d) )?BRA (\S+)$", text)
    lo, hi = fuse.bra_words(tmpl, labs[m[3]] - (here + 16))
    lo = enc.setf(lo, 12, 4, 7 if m[2] is None else int(m[2]) | (8 if m[1] else 0))
    return lo, hi


class Templates(patch75.Templates):
    """Encodings by shape. templates120.py holds one instruction of every shape this file writes, taken from a
    CUDA 12.8 cubin, so a kernel compiled by another toolkit (CUDA 13 writes its adds as other instructions) gets
    the same body. A shape not listed there is looked for in the cubin, as sm75/patch75.py does; QC_DUMP_TEMPLATES
    =<file> writes the table again with whatever this run added."""
    used = {}

    def get(self, text):
        sh = enc.shape(text)
        if TB is not None and sh in TB.TEMPLATES:
            Templates.used[sh] = TB.TEMPLATES[sh]
            return enc.encode(text, TB.TEMPLATES[sh])
        real = enc.encode

        def spy(t, tmpl):
            Templates.used[sh] = (tmpl[0], tmpl[1])
            return real(t, tmpl)
        enc.encode = spy
        try:
            return super().get(text)
        finally:
            enc.encode = real

    def raw(self, sh):
        if TB is not None and sh in TB.TEMPLATES:
            Templates.used[sh] = TB.TEMPLATES[sh]
            return TB.TEMPLATES[sh]
        lo, hi, _ = self.t[sh]
        Templates.used[sh] = (lo, hi)
        return lo, hi


def dump_templates(path):
    t = dict(TB.TEMPLATES) if TB is not None else {}
    t.update(Templates.used)
    nl = chr(10)
    lines = ['"""templates120.py: one sm_120 instruction of each shape sm120/full120.py writes, as (low word, high word',
             'without its control field). Made by full120.py with QC_DUMP_TEMPLATES from a CUDA 12.8 cubin. Do not edit."""',
             "TEMPLATES = {"]
    for k in sorted(t):
        lines.append("    %r: (0x%016x, 0x%016x)," % (k, t[k][0], t[k][1] & ~enc.CTRL_MASK))
    lines.append("}")
    with open(path, "w", newline=nl) as f:
        f.write(nl.join(lines) + nl)


def mov_words(text, T):
    """MOV Rd, Rs or MOV Rd, <immediate>: the source sits in the second source's field (bit 32), which
    sm89/enc.py's encoder does not know for a MOV."""
    m = re.match(r"MOV R(\d+), (?:R(\d+)|(-?0x[0-9a-f]+))$", text)
    lo, hi = T.raw("MOV R,R" if m[2] else "MOV R,I")
    w = enc.setf(lo | hi << 64, 16, 8, int(m[1]))
    if m[2]:
        w = enc.setf(w, 32, 8, int(m[2]))
    else:
        w = enc.setf(w, 32, 32, int(m[3], 16) & 0xFFFFFFFF)
    return w & ((1 << 64) - 1), w >> 64


def reuse2(code, idx, stalls, T):
    """reuse=2 (full75.py's, Workflow 2): flags kept over up to rgap instructions that read the other bank in the
    slot, and with swap=N the commutative operands put in the slots that let the cache serve them (sm75/reuse75.py).
    The cache model is Ada's (ub75.py's probes on an RTX 4090, 11 Dec 2026). What sm_120 does differently here:
      * Ada's IMAD.X d, a, 0x1, c (imx) is written as the IADD3.X that i2/i4 turn into IADD.X d, a, c, so the pass
        sees the slots the card reads; RZ keeps its slot, so a two-source add is still an IADD after a swap.
      * Flags only on IADD3 and IMAD.WIDE, in slots a and b (q8-nv's rule for reuse=1); rc=1 also allows slot c of an
        add that stays three-input, rcw=1 a WIDE's addend pair.
    Changes code in place (slot orders only) and returns the flags."""
    import collections
    import reuse75
    for x in code:
        if x[0].startswith("IMAD.X ") and not OPT.get("mx", 0):
            y = to_iadd4(x[0])
            if y is not None:
                x[0] = from_iadd4(y)

    def two(t):
        return bool(OPT.get("i4", 0)) and to_iadd4(t) is not None

    def allowed(t):
        if t.startswith("IADD3"):
            return 3 if two(t) else 3 | (4 if OPT.get("rc", 0) else 0)
        if t.startswith("IMAD.WIDE"):
            return 3 | (4 if OPT.get("rcw", 0) else 0)
        return 0

    def ok(t):
        if two(t):
            return True
        try:
            T.get(t)
            return True
        except Exception:
            return False
    gaps = [OPT.get("rgap" + x[2][0], OPT["rgap"]) for x in code]
    nobc = [max(stalls[i], OPT["stall"]) > OPT["ybit"] for i in range(len(code))]
    mult = collections.Counter(F.PATH)
    reuse75.FIXRZ[0] = True
    reuse75.MASK[0] = [allowed(x[0]) for x in code]
    reuse75.RAND[0] = OPT.get("srand", 0) or None
    try:
        if OPT["swap"]:
            sel = lambda b: OPT["swapb"] >> {"S": 0, "P": 1, "E": 2}.get(b[0], 3) & 1
            reuse75.OBJ[0] = OPT["sobj"]
            new, nsw, tot = reuse75.swap(code, idx, gaps, [mult[x[2]] * sel(x[2]) for x in code], ok, OPT["swap"],
                                         nobc, OPT["sneg"])
            for x, y in zip(code, new):
                x[0] = y[0]
            F.STATS["swapped"], F.STATS["read_cost"] = nsw, tot
        m = reuse75.MASK[0]
        if OPT.get("rkeep", 0):
            # a probe: the slot orders above with reuse=1's flags, to time the orders alone
            rbits = [b & 3 if x[0].startswith(("IADD3", "IMAD.WIDE")) else 0
                     for b, x in zip(F.reuse_bits(code, idx), code)]
        else:
            rbits = [b & m[i] for i, b in enumerate(F.reuse_bits2(code, idx, gaps, nobc))]
    finally:
        reuse75.FIXRZ[0], reuse75.MASK[0], reuse75.RAND[0] = False, None, None
    F.STATS["reuse_flags"] = sum(bin(b).count("1") for b in rbits)
    F.STATS["reuse_hits"] = sum(bin(b).count("1") * mult[code[i][2]] for i, b in enumerate(rbits))
    return rbits


def run(cubin, out, **opt):
    OPT.update(DEFAULTS)
    OPT.update(opt)
    IF.NVDISASM[0] = os.environ.get("NVDISASM", "nvdisasm")
    F.GLOBAL1[:] = GLOBAL1
    F.layout()
    info = find_iface(cubin)
    const = IF.const_bank3(cubin)
    c = dict(seq=patch75.find_u64(const, [v for row in F.RC_SEQ for v in row]), p22=patch75.find_u64(const, F.RC_P22))
    CONSTS[0] = c
    gen.Prog = Prog120
    hand.gen_lat = patch75.gen_lat
    hand.cells = F.cells
    hand.LIMIT[0] = OPT["limit"]
    hand.PLIMIT[0] = OPT["plimit"]
    hand.LATW = WriteAfterWrite()
    # sjit=N (a trial): the scheduler's order nudged by seed N, sjamp cycles at most (hand.JIT)
    hand.JIT[0] = (random.Random(OPT["sjit"]), OPT.get("sjamp", 3)) if OPT.get("sjit", 0) else None
    g, S = build(c, info["cbase"])
    F.g_pairs[0] = g.pairs
    avail = [r for r in info["clob"] if r != 1]
    top = sorted(avail)[-24:]
    home = [(top[2 * i], top[2 * i + 1]) for i in range(12)]
    pre = {}
    for i in range(12):
        pre[S[i][0][1:]], pre[S[i][1][1:]] = home[i]
    F.CNT_CELLS.clear()
    F.CNT_REGS[0] = None
    if OPT.get("sq3", 0):
        assert not OPT.get("fr", 0), "sq3=1 is not built with fr=1 here"
        F.CNT_REGS[0] = sorted(avail)[-36:-24]
        for i in range(12):
            pre["s%dc" % i] = F.CNT_REGS[0][i]
            F.CNT_CELLS.add("s%dc" % i)
    F.IO_CELLS.clear()
    fr = OPT.get("fr", 0)
    if fr:
        io = {"xa0": info["inp"][0][0], "xa1": info["inp"][0][1], "xb0": info["inp"][1][0], "xb1": info["inp"][1][1],
              "hlo": info["out"][0][0][0], "hhi": info["out"][0][1][0]}
        assert not set(io.values()) & set(r for h in home for r in h), "fr=1: an input or the result is in a home"
        pre.update(io)
        F.IO_CELLS.update(io)
    mv = [] if fr else \
        [(home[i][h], info["inp"][i][h]) for i in range(12) for h in range(2) if home[i][h] != info["inp"][i][h]]
    busy_mv = set(d for d, _ in mv) | set(s_ for _, s_ in mv)
    ent = [gen.V("MOV R%d, R%d" % m, "ent") for m in hand.parallel_moves(mv, [r for r in avail if r not in busy_mv])]
    for o in ent:
        o.sub = 0
    g.ops = ent + g.ops
    carried = set(pre) | set(GLOBAL1) | set(F.GLOBAL2)
    blocks = {}
    for b in F.ORDER[:-1]:
        ops = [o for o in g.ops if o.block == b]
        if b in F.FIXED:
            blocks[b] = ops
        else:
            blocks[b] = []
            for sub in sorted(set(o.sub for o in ops)):
                blocks[b] += hand.schedule_block([o for o in ops if o.sub == sub], carried)
    loc = F.allocate(blocks, pre, avail, npred=len(info["cpreds"]))
    assert info["cpreds"] == list(range(len(info["cpreds"]))), info["cpreds"]
    if not fr:
        blocks["ent"].append(gen.V("BRA " + {1: ".EXIT", 3: ".E", 4: ".P"}.get(OPT.get("probe", 0), ".S"), "ent"))
    elif OPT.get("frp", 0) == 3:
        blocks["ent"].append(gen.V("BRA .EXIT", "ent"))     # a card diagnostic: the last layer and the return only
    code = [[canon(hand.lower(o.text, loc)), o.unit, b] for b in F.ORDER[:-1] for o in blocks[b]]
    moves = []
    if F.CNT_REGS[0]:
        # sq3=1: the last S-boxes' outputs are three words; the fold's two corrections are made here
        for i in range(12):
            lo, hi, cn = home[i][0], home[i][1], F.CNT_REGS[0][i]
            code.append(["IADD3.X R%d, PT, PT, R%d, -0x2, R%d, !PT, !PT" % (hi, hi, cn), "A", "exit"])
            code.append(["IADD3.X R%d, P0, PT, R%d, ~R%d, RZ, PT, !PT" % (lo, lo, cn), "A", "exit"])
    for i in range(0 if fr else 12):
        for h in range(2):
            for dst in info["out"][i][h]:
                if dst != home[i][h]:
                    moves.append((dst, home[i][h]))
    if fr:
        for h in range(2):
            for dst in info["out"][0][h][1:]:
                moves.append((dst, info["out"][0][h][0]))
    used = set(d for d, _ in moves) | set(s for _, s in moves)
    for d, s in hand.parallel_moves(moves, [r for r in avail if r not in used]):
        code.append(["MOV R%d, R%d" % (d, s), "A", "exit"])
    # The return address. ptxas keeps it as an immediate in the function (MOV R4, <the call's next instruction>),
    # and the cubin's Mercury half has a relocation on that MOV, placed through .nv.capmerc.text. So the MOV stays
    # where ptxas put it, bit for bit, and the section stays as compiled; the hand code branches to it. (With the
    # MOV written elsewhere and the section rebuilt, every hand kernel gave wrong hits on an RTX 5070, 28 Nov.)
    code.append(["BRA .RA", "B", "exit"])
    if OPT.get("sp", 0):
        code, nsp = split_adds(code, OPT["sp"], OPT.get("spb", 0))
        print("sp: %d three-input adds split into two-input pairs" % nsp)
    if OPT.get("hl", 0):
        code, nhl = split_wides(code, OPT.get("hlb", 0))
        print("hl: %d IMAD.WIDE without an addend as IMAD + IMAD.HI" % nhl)
    if OPT.get("xc", 0):
        OPT["i4"] = 1       # the IADD.X half needs i4's forms (a negated carry in, an immediate)
        code, nxc = split_xc(code, OPT.get("xcb", 0))
        print("xc: %d two-carry adds with one carry in an IMAD.X" % nxc)
    if OPT.get("rpair", 0):
        code = F.reuse_pairs(code, OPT["rpair"])
    idx = {b: [i for i, x in enumerate(code) if x[2] == b] for b in F.ORDER}
    stalls, wait, wsb = F.timing(code, idx)
    # reuse=1 (full75.py's, q8-nv on sm_120): operand reuse flags where the next instruction reads the same register
    # in the same slot (the IADD3.X forms here keep their slots when i2 / i4 write them as IADD)
    rbits = F.reuse_bits(code, idx) if OPT.get("reuse", 0) == 1 else [0] * len(code)
    # sm_120: slots a and b only, and only on IADD3 and IMAD.WIDE (a WIDE's c flag and a MOV's do not read back)
    rbits = [r & 3 if x[0].startswith(("IADD3", "IMAD.WIDE")) else 0 for r, x in zip(rbits, code)]
    # reuse=2: set below (reuse2), once the templates are read, before i2 writes the adds as IADD
    stalls[-1] = max(stalls[-1], 9)
    # A constant load reads its pointer when it runs, not when it is issued: the partial rounds' pointer was
    # stepped a few instructions after its LDC.64, and on an RTX 5070 some warps then loaded a later round's
    # constant (the probes: S-boxes and layers right, partial rounds wrong, differently in a block's two halves).
    # So whatever writes a load's pointer register waits on that load's scoreboard, as its readers do.
    for name, ix in idx.items():
        pend = {}
        for i in ix:
            x = code[i][0]
            if x.startswith("LDC.64"):
                pend[wsb[i]] = F.Ldc(x).b
            elif "BRA" not in x:
                for sb, base_reg in pend.items():
                    if base_reg in dest_regs(x):
                        wait[i] |= 1 << sb
    entry, ret = info["entry"], info["ret"]
    room = (ret - entry) // 16
    xi = (info["ret_mov"] - entry) // 16
    if info["ret_copy"]:
        # the copy stays where ptxas put it, bit for bit, as the immediate's MOV does: R3 is zeroed and the tail
        # branches to it, and it falls into the RET (an RTX 5070 broke its context with the copy written new)
        tail = {xi + 1: (info["retfix"][1], 9), xi + 2: ("BRA .RC", 5)}
        assert xi + 2 < room and info["ret_copy"] + 16 == ret
    else:
        tail = {xi + 1: (info["retfix"][1], 9), xi + 2: ("BRA .RET", 5)}
        assert xi + 2 < room and info["retfix"][0].startswith("MOV R%d," % info["retreg"])
    assert len(code) <= xi, "the hand code has %d instructions, the function has room for %d" % (len(code), xi)
    labs = {k: entry + 16 * idx[v][0] for k, v in F.LABEL.items()}
    labs[".RET"] = ret
    labs[".RA"] = info["ret_mov"]
    if info["ret_copy"]:
        labs[".RC"] = info["ret_copy"]
    # nvdisasm prints sm_120's control fields after each instruction: taken off before anything reads the text
    rows = [dict(r, text=clean(r["text"])) for r in IF.listing(cubin)[0]]
    extra = [[dict(r, text=clean(r["text"])) for r in IF.listing(p)[0]]
             for p in os.environ.get("QC_TEMPLATES", "").split(os.pathsep) if p]
    T = Templates([rows] + extra)
    for r in rows:      # the two shapes the encoders below take whole
        if re.match(r"LDC\.64 R\d+, c\[0x3\]\[R\d+", r["text"]):
            T.t.setdefault("LDC.64 R,[R]", (r["lo"], r["hi"] & ~enc.CTRL_MASK, r["text"]))
        if re.match(r"(@!?P\d )?BRA ", r["text"]):
            T.t.setdefault("BRA", (r["lo"], r["hi"] & ~enc.CTRL_MASK, r["text"]))
    ldc_t = T.raw("LDC.64 R,[R]")
    ldc0_t = next(((r["lo"], r["hi"] & ~enc.CTRL_MASK) for r in rows
                   if re.fullmatch(r"LDC\.64 R\d+, c\[0x0\]\[0x[0-9a-f]+\]", r["text"])), None)
    bra_t = dict(zip(("lo", "hi"), T.raw("BRA")))
    if OPT.get("reuse", 0) >= 2:
        rbits = reuse2(code, idx, stalls, T)
    b = bytearray(open(cubin, "rb").read())
    if OPT.get("kf", 0):
        assert OPT["sum2"] and OPT.get("kt", 0), "kf=1 here needs sum2=1 and kt=1"
        cpatch = F.kf_consts(CONSTS[0])
        if OPT.get("sq3", 0):
            cpatch.update(F.sq3_consts(CONSTS[0], cpatch))
        # nothing outside this function may read constant bank 3 through a register, or at the patched offsets
        for r in rows:
            if entry <= r["addr"] <= ret or "c[0x3]" not in r["text"]:
                continue
            m = re.search(r"c\[0x3\]\[0x([0-9a-f]+)\]", r["text"])
            assert m and int(m[1], 16) & ~7 not in cpatch, "the kernel reads a patched constant: " + r["text"]
        secs = IF.sections(bytes(b))
        coff = secs[[n for n in secs if n.startswith(".nv.constant3")][0]][0]
        for o, v in cpatch.items():
            struct.pack_into("<Q", b, coff + o, v)
    off, _size = P89.text_section(b)
    base = rows[0]["addr"]
    if OPT.get("i2", 0):
        # i2=1: two-input adds as IADD / IADD.X, where the kernel's own code has the form to take the encoding from
        n2 = 0
        for x in code:
            if OPT.get("sp", 0) or OPT.get("i4", 0):
                if OPT.get("mx", 0) and x[0].startswith("IMAD.X "):
                    continue        # mx=1: the add stays on the multiplier (enc_imadx2)
                y = to_iadd4(x[0])
                if y is None:
                    continue
                # mxa=mask (with mx=1): an IADD.X with no carry out and two plain sources as IMAD.X d, a, 0x1, b, P
                # on the multiplier, in the blocks of the mask (1 S, 2 E, 4 the partial rounds, 8 the rest)
                mm = re.fullmatch(r"IADD\.X (R\d+), (R\d+|RZ), (R\d+|RZ), (!?P[0-6T])", y)
                bm = {"S": 1, "E": 2, "P": 4}.get(x[2][0], 8)
                if mm and OPT.get("mx", 0) and OPT.get("mxa", 0) & bm:
                    d, a, bb, ci = mm.groups()
                    x[0] = "IMAD.X %s, %s, %s, %s, %s" % ((d, a, "0x1", bb, ci) if a != "RZ" else (d, "RZ", "RZ", bb, ci))
                    n2 += 1
                    continue
                x[0] = y
                n2 += 1
                continue
            y = to_iadd(x[0])
            if y is None or not any(iadd_shape(clean(r["text"])) == iadd_shape(y) for r in rows):
                continue
            x[0] = y
            n2 += 1
        print("i2: %d adds as IADD / IADD.X" % n2)
    want, special = {}, {}
    for i in range(room):
        a = entry + 16 * i
        if i < len(code):
            x = code[i][0]
            if "BRA" in x:
                lo, hi = bra_words(x, a, labs, bra_t)
            elif x.startswith("LDC.64 ") and "c[0x0]" in x:
                # fr=1: a line constant from bank 0, encoded from the kernel's own LDC.64 of a parameter
                op = F.Ldc(x)
                w = ldc0_t[0] | ldc0_t[1] << 64
                w = enc.setf(enc.setf(w, 16, 8, op.d), 40, 14, op.off >> 2)
                lo, hi = w & ((1 << 64) - 1), w >> 64
                special[a] = x
            elif x.startswith("LDC.64"):
                lo, hi = F.encode_ldc(x, ldc_t)
                special[a] = x
            elif x.startswith("MOV "):
                lo, hi = mov_words(x, T)
            elif x.startswith("IMAD.X ") and OPT.get("mx", 0):
                lo, hi = enc_imadx2(x)
            elif x.startswith("IMAD.X ") and OPT.get("xc", 0):
                lo, hi = enc_imadx(x)
            elif x.startswith(("IMAD R", "IMAD.HI.U32 ")) and OPT.get("hl", 0):
                lo, hi = enc_imad(x)
            elif (x.startswith("IADD ") or x.startswith("IADD.X ")) and (OPT.get("sp", 0) or OPT.get("i4", 0)):
                lo, hi = enc_iadd(x)
                if iadd_shape(x) and any(iadd_shape(clean(r["text"])) == iadd_shape(x) for r in rows):
                    assert (lo, hi & ~enc.CTRL_MASK) == iadd_words(x, rows), "enc_iadd: " + x
            elif x.startswith("IADD ") or x.startswith("IADD.X "):
                lo, hi = iadd_words(x, rows)
            else:
                lo, hi = T.get(x)
                if x.startswith("IMAD.WIDE.U32.X"):
                    special[a] = x
            s = max(stalls[i], OPT["stall"], OPT["ldcs"] if x.startswith("LDC") else 0)
            bn = code[i][2]
            if OPT["slow"] & ((1 if bn[0] == "P" else 2 if bn == "S" else 4 if bn == "E" else 8)
                              | {"Ppro": 16, "Ploop": 32, "Pepi": 64}.get(bn, 0)):
                s = 15
            ct = (s & 15) | ((1 if s <= OPT["ybit"] else 0) << 4) | (wsb[i] << 5) | (7 << 8) | (wait[i] << 11) | (rbits[i] << 17)
            hi = (hi & ~enc.CTRL_MASK) | (ct << 41)
            want[a] = x
        elif i == xi or (info["ret_copy"] and a == info["ret_copy"]):
            continue
        elif i in tail:
            x, st = tail[i]
            lo, hi = bra_words(x, a, labs, bra_t) if "BRA" in x else mov_words(x, T)
            hi = (hi & ~enc.CTRL_MASK) | (((st & 15) | (7 << 5) | (7 << 8)) << 41)
            want[a] = x
        else:
            lo, hi = fuse.NOP[0], ((7 << 5) | (7 << 8)) << 41
        struct.pack_into("<QQ", b, off + a - base, lo, hi)
    # cap=1 (a trial): .nv.capmerc.text rebuilt for the new code, where its layout is the one capmerc.py knows
    # (CUDA 12.8's). Off by default: see the return address above.
    try:
        if not OPT.get("cap", 0):
            raise ValueError("left as compiled")
        cm = capmerc.parse(b)
        recs = capmerc.records_of(cm)
        i0 = (entry - base) // 16
        ldc_r = next(recs[(r["addr"] - base) // 16] for r in rows
                     if entry <= r["addr"] < ret and re.match(r"LDC\.64 R\d+, c\[0x3\]\[R\d+", r["text"]))
        for i in range(room):
            a = entry + 16 * i
            x = special.get(a)
            if x is None:
                recs[i0 + i] = None
            elif x.startswith("LDC.64"):
                op = F.Ldc(x)
                recs[i0 + i] = capmerc.ldc64(ldc_r, op.d, op.b, op.off)
            else:
                recs[i0 + i] = capmerc.WIDE_X_IMM if re.search(r", -?0x[0-9a-f]+, R\d+, P\d$", x) else capmerc.WIDE_X_REG
        cm["bits"] = [1 if r is None else 0 for r in recs]
        cm["recs"] = [r for r in recs if r is not None]
        b = capmerc.replace(b, cm)
    except (ValueError, StopIteration):
        pass
    open(out, "wb").write(b)
    if os.environ.get("QC_DUMP_TEMPLATES"):
        dump_templates(os.environ["QC_DUMP_TEMPLATES"])
    # read back
    rows2, labels2, _ = IF.listing(out)
    got = {r["addr"]: clean(r["text"]) for r in rows2}
    bad = 0
    for a, x in want.items():
        h = got.get(a, "?")
        if "BRA" in x:
            m = re.search(r"\((\.L_x_\d+)\)", h)
            ok = bool(m) and labels2.get(m[1]) == labs[x.split()[-1]] and x.split("BRA")[0] == h.split("BRA")[0]
        else:
            ok = h == x
        if not ok:
            bad += 1
            if bad < 8:
                print("MISMATCH %05x asked %r got %r" % (a, x, h))
    assert bad == 0, "%d instructions read back differently" % bad
    if OPT.get("kf", 0):
        const = IF.const_bank3(out)
    # simulate the patched function from the cubin
    body = [r for r in rows2 if entry <= r["addr"] <= ret]
    sops = [F.mkop(from_iadd(clean(r["text"]))) for r in body]
    at = {r["addr"]: i for i, r in enumerate(body)}
    rnd = random.Random(11)
    steps = 0
    for _trial in range(3):
        s = [rnd.randrange(P) for _ in range(12)]
        cc = dict(const)
        if fr:
            lc = [rnd.randrange(P) for _ in range(12)]
            for i in range(12):
                cc[(0, info["cbase"] + 8 * i)], cc[(0, info["cbase"] + 8 * i + 4)] = lc[i] & 0xFFFFFFFF, lc[i] >> 32
            s = s[:2]
        m = F.Machine(cc)
        for r in range(256):
            m.r[r] = 0xA000 + r
        for i in range(len(s)):
            m.r[info["inp"][i][0]], m.r[info["inp"][i][1]] = s[i] & 0xFFFFFFFF, s[i] >> 32
        i, steps = 0, 0
        while not sops[i].op.startswith("RET"):
            if m.run(sops[i]) == "BRA":
                i = at[labels2[re.search(r"\((\.L_x_\d+)\)", sops[i].target)[1]]]
            else:
                i += 1
            steps += 1
            assert steps < 400000
        w = [F.ref_ext0(F.ref_all(F.ref_first(s[0], s[1], lc)))] if fr else probe_ref(OPT.get("probe", 0), s)
        if OPT.get("fc", 0) == 4 or OPT.get("frp", 0):
            break                           # its hashes are wrong on purpose
        for i in range(len(w)):
            for lo in info["out"][i][0]:
                for hi in info["out"][i][1]:
                    assert (m.r[lo] | m.r[hi] << 32) % P == w[i], "simulation: element %d is wrong" % i
    per = {bn: (len(idx[bn]), sum(stalls[i] for i in idx[bn])) for bn in F.ORDER}
    return code, stalls, per, steps


if __name__ == "__main__":
    kv = dict(a.split("=") for a in sys.argv[3:])
    code, stalls, per, steps = run(sys.argv[1], sys.argv[2], **{k: int(v) for k, v in kv.items()})
    from collections import Counter
    print("instructions %d; a call runs %d" % (len(code), steps))
    for bn in F.ORDER:
        u = Counter(x[1] for x in code if x[2] == bn)
        print("%-6s %4d instructions, %5d cycles for one warp, %s" % (bn, per[bn][0], per[bn][1], dict(u)))
