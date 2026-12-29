"""reuse75.py: operand reuse for the hand body (full75.py reuse=2, swap=N).

The cache model was measured on an RTX 4090 (ub75.py's probes, 11 Dec 2026): one reuse entry per operand slot and
register bank. A flagged read stays cached over later instructions that read the other bank in that slot, or no
register there, and is dropped by a read of that slot from the same bank or a write to the register. full75.py's
reuse_bits2 sets the flags under that model, with the operands where the generator put them.

swap=N also chooses which commutative operand goes in which slot, so more reads come from the cache. It adds no
instruction and no register and keeps the order: only the slot order of a sum's sources (IADD3, IADD3.X; a negated
source only into a slot that held a negated one) and the two factors of a product (IMAD.WIDE.U32[.X], IMAD.X) change. Immediates, constants and uniform
registers stay in the slot they are in. A form with no encoding template is left as it is.

Objective, per block and weighted by how often the block runs a call: the register-read cycles left after the cache
(the larger of the two banks' uncached reads an instruction, a WIDE's addend pair one read on each), then the reads.
swap=1 sweeps each block greedily until nothing improves; swap=2 also tries pairs of neighbouring instructions.
"""
import itertools
import os
import re

import sass

OBJ = [0]          # sobj: 0 read cycles then reads, 1 reads then cycles, 2 the two summed (cycles twice)
FIXRZ = [False]    # sm_120 (full120.py): RZ stays in its slot, so a two-source add still becomes an IADD
RAND = [None]      # a probe (full120.py srand=N): random slot orders, seed N, after the search
MASK = [None]      # sm_120: per instruction, the slots a flag may be set on (bit k for slot k); None: all
SKIP = ('LDC', 'ULDC', 'UMOV', 'UIADD3', 'ISETP')
REG = re.compile(r'[-~]?(R\d+|RZ)$')


class Ins:
    """One instruction, split so its source slots can be permuted."""
    __slots__ = ('text', 'head', 'srcs', 'tail', 'pred', 'wide', 'dregs', 'perms', 'barrier', 'kind')

    def __init__(self, text, sneg=0):
        self.text = text
        self.barrier = True
        self.perms = [(0, 1, 2)]
        self.srcs = []
        self.pred = False
        self.wide = False
        self.dregs = set()
        if 'BRA' in text or text.startswith(SKIP):
            return
        try:
            op = sass.Op(text)
        except Exception:
            return
        self.barrier = False
        self.pred = bool(op.pred)
        self.wide = 'WIDE' in op.op
        self.dregs = set(op.dregs)
        t = re.sub(r'^@!?P\d ', '', text)
        opname, _, rest = t.partition(' ')
        args = [a.strip() for a in rest.split(',')]
        k = 1 + sass.npreds(opname, args)
        self.head = (text[:len(text) - len(t)] + opname, args[:k])
        self.srcs = args[k:k + 3]
        self.tail = args[k + 3:]
        self.kind = opname
        movable = [i for i, s in enumerate(self.srcs) if REG.match(s) and not (FIXRZ[0] and s == 'RZ')]
        if opname.startswith('IADD3'):
            pos = movable
        elif opname.startswith(('IMAD.WIDE', 'IMAD.X')):
            pos = [i for i in movable if i < 2]
            if len(pos) < 2:
                pos = []
        else:
            pos = []
        if len(pos) >= 2 and not self.pred:
            perms = set()
            for p in itertools.permutations(pos):
                m = list(range(len(self.srcs)))
                for a, b in zip(pos, p):
                    m[a] = b
                # a negated source keeps to a slot that was negated: an RTX 4090 ran IADD3.X R, P, P, ~R, ~R, R
                # from a swap as an illegal instruction (nvdisasm reads it back fine)
                if sneg or all(self.srcs[m[i]][:1] == self.srcs[i][:1] or
                       (self.srcs[m[i]][:1] not in '-~' and self.srcs[i][:1] not in '-~') for i in range(len(m))):
                    perms.add(tuple(m))
            self.perms = sorted(perms)
            self.perms.remove(tuple(range(len(self.srcs))))
            self.perms.insert(0, tuple(range(len(self.srcs))))
        else:
            self.perms = [tuple(range(len(self.srcs)))]

    def render(self, perm):
        if self.barrier or list(perm) == list(range(len(self.srcs))):
            return self.text
        s = [self.srcs[perm[i]] for i in range(len(self.srcs))]
        pre, outs = self.head
        return pre + ' ' + ', '.join(outs + s + self.tail)

    def slots(self, perm):
        """[(reg or None, pair?)] for slots 0..2 under perm."""
        out = []
        for i in range(3):
            if i >= len(self.srcs):
                out.append((None, False))
                continue
            s = self.srcs[perm[i]]
            m = REG.match(s)
            if not m or m[1] == 'RZ':
                out.append((None, False))
            else:
                out.append((int(m[1][1:]), self.wide and i == 2))
        return out


def flags(ins, sl, lo, hi, gap, starts, n, nobc):
    """reuse_bits2's rule over instructions lo..hi-1 (flag owners), reading ahead up to gap + 1 places (not past n).
    sl[i]: slots of instruction i. Returns {i: mask}, {j: set of slots served from the cache}."""
    bits, served = {}, {}
    mask = MASK[0]
    for i in range(lo, hi):
        a = ins[i]
        if a.barrier or a.pred:
            continue
        g = gap[i]
        for k in range(3):
            r, pair = sl[i][k]
            if r is None or (mask is not None and not mask[i] >> k & 1):
                continue
            regs = {r, r + 1} if pair else {r}
            if regs & a.dregs:
                continue
            if k == 2 and bits.get(i, 0) & 2 and nobc[i]:
                continue          # b and c both flagged: no encoding without the yield bit
            for j in range(i + 1, min(n, i + g + 2)):
                c = ins[j]
                if j in starts or c.barrier or c.pred:
                    break
                y, py = sl[j][k]
                if y is not None:
                    if y == r and py == pair:
                        bits[i] = bits.get(i, 0) | 1 << k
                        served.setdefault(j, set()).add(k)
                        break
                    if pair or py or (y & 1) == (r & 1):
                        break
                if regs & c.dregs:
                    break
    return bits, served


def cost(ins, sl, i, served):
    """(read cycles, reads) of instruction i after the cache."""
    a = ins[i]
    if a.barrier:
        return 0, 0
    bk = [0, 0]
    for k in range(3):
        r, pair = sl[i][k]
        if r is None or k in served.get(i, ()):
            continue
        if pair:
            bk[0] += 1
            bk[1] += 1
        else:
            bk[r & 1] += 1
    return max(bk), bk[0] + bk[1]


def window_score(ins, sl, lo, hi, gaps, starts, n, w, gmax, nobc):
    """Weighted (cycles, reads) of instructions lo..hi-1, with flags from lo - gmax - 1 on."""
    f0 = max(0, lo - gmax - 1)
    _bits, served = flags(ins, sl, f0, hi, gaps, starts, n, nobc)
    c = r = 0
    for i in range(lo, hi):
        x, y = cost(ins, sl, i, served)
        c += x * w[i]
        r += y * w[i]
    if OBJ[0] == 1:
        return r, c
    if OBJ[0] == 2:
        return 2 * c + r, 0
    if OBJ[0] == 3:       # a probe: the slot orders the model calls worst
        return -c, -r
    return c, r


def swap(code, idx, gaps, weight, ok, rounds=1, nobc=None, sneg=0):
    """Returns code with source slots permuted to lower the read cost. weight[i]: how often instruction i runs a
    call; ok(text): an encoding exists."""
    n = len(code)
    ins = [Ins(x[0], sneg) for x in code]
    starts = {v[0] for v in idx.values() if v}
    choice = [0] * n
    for i, a in enumerate(ins):
        a.perms = [p for p in a.perms if p == a.perms[0] or ok(a.render(p))]
    sl = [ins[i].slots(ins[i].perms[0]) for i in range(n)]
    gap = max(gaps)
    nobc = nobc or [True] * n
    span = 2 * gap + 4

    def score_at(i):
        lo, hi = max(0, i - gap - 1), min(n, i + span)
        return window_score(ins, sl, lo, hi, gaps, starts, n, weight, gap, nobc)

    for _sweep in range(20):
        changed = 0
        for i in range(n):
            a = ins[i]
            if len(a.perms) < 2 or not weight[i]:
                continue
            best, bestk = score_at(i), choice[i]
            for k in range(len(a.perms)):
                if k == choice[i]:
                    continue
                sl[i] = a.slots(a.perms[k])
                s = score_at(i)
                if s < best:
                    best, bestk = s, k
            if bestk != choice[i]:
                changed += 1
            choice[i] = bestk
            sl[i] = a.slots(a.perms[bestk])
        if rounds >= 2:
            # pairs of movable instructions within gap + 1 of each other: what a single change cannot reach
            for i in range(n):
                if len(ins[i].perms) < 2 or not weight[i]:
                    continue
                for j in range(i + 1, min(n, i + gap + 2)):
                    if len(ins[j].perms) < 2:
                        continue
                    lo, hi = max(0, i - gap - 1), min(n, j + span)
                    best = window_score(ins, sl, lo, hi, gaps, starts, n, weight, gap, nobc)
                    bi, bj = choice[i], choice[j]
                    for ki in range(len(ins[i].perms)):
                        for kj in range(len(ins[j].perms)):
                            if (ki, kj) == (choice[i], choice[j]):
                                continue
                            sl[i] = ins[i].slots(ins[i].perms[ki])
                            sl[j] = ins[j].slots(ins[j].perms[kj])
                            s = window_score(ins, sl, lo, hi, gaps, starts, n, weight, gap, nobc)
                            if s < best:
                                best, bi, bj = s, ki, kj
                    if (bi, bj) != (choice[i], choice[j]):
                        changed += 1
                    choice[i], choice[j] = bi, bj
                    sl[i] = ins[i].slots(ins[i].perms[bi])
                    sl[j] = ins[j].slots(ins[j].perms[bj])
        if not changed:
            break
    seed = RAND[0] or os.environ.get('REUSE75_RAND')     # experiments: random slot orders where weight is set
    if seed:
        import random
        rnd = random.Random(int(seed))
        for i in range(n):
            if weight[i] and len(ins[i].perms) > 1 and rnd.random() < 0.5:
                choice[i] = rnd.randrange(len(ins[i].perms))
                sl[i] = ins[i].slots(ins[i].perms[choice[i]])
    out = [list(x) for x in code]
    nsw = 0
    only = os.environ.get('REUSE75_ONLY')      # debugging: apply only the swaps at these indices (a:b range)
    lim = range(*map(int, only.split(':'))) if only else range(n)
    for i in lim:
        if choice[i]:
            out[i][0] = ins[i].render(ins[i].perms[choice[i]])
            nsw += 1
    total = window_score(ins, sl, 0, n, gaps, starts, n, weight, gap, nobc)
    return out, nsw, total
