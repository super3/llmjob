"""ub75.py: timing kernels for the card, made with full75.py's tools. Not part of any build.

  python ub75.py <in.cubin built with -DQC_HAND75=2> <out dir> [only=name,name] [dump=streams.json]
                 [sets=tag:key=value,key=value;tag2:...] [key=value ...]

Each test replaces qc_hand_loopall's body with a loop of one instruction pattern (or one of the hand body's own
blocks; "base" is six adds, once) and writes <out dir>/<name>.cubin. The kernels compute nothing useful: tools/qcdrv.cu times them
("time" mode, no check), and the rate with the card's clock gives SM-cycles a call. With the "base" test (an empty
loop) taken off, that is the cost of the pattern's instructions as they really issue, six warps a scheduler, with
the control fields full75.py would give them.

A pattern is a list of forms (FORMS below). Six chains each have their own source and destination registers, so
nothing waits on a result; a form's carries stay inside its group of three chains. Prints one line a test:
  ubt <name> K=<instructions a trip> N=<trips a call> <form>=<count a trip> ...
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import full75  # noqa: E402

gen, hand, IF = full75.gen, full75.hand, full75.IF

FORMS = {
    'a1': 'IADD3 {d}, {x}, RZ, RZ',
    'a2': 'IADD3 {d}, {x}, {y}, RZ',
    'a1c': 'IADD3 {d}, RZ, RZ, {x}',                                     # the register in slot c
    'a2c': 'IADD3 {d}, {x}, RZ, {y}',
    'a2xic': 'IADD3.X {e}, RZ, -0x2, {x}, {p}, {q}',
    'a3': 'IADD3 {d}, {x}, {y}, {a}',
    'a2i': 'IADD3 {d}, {x}, 0x5bd1e995, RZ',
    'a3i': 'IADD3 {d}, {x}, 0x5bd1e995, {y}',
    'a2o': 'IADD3 {d}, {p}, {x}, {y}, RZ',                              # a carry out
    'a2x': 'IADD3.X {e}, {y}, {a}, RZ, {p}, !PT',                       # and the add that takes it
    'a3oo': 'IADD3 {d}, {p}, {q}, {x}, {y}, {a}',                       # two carries out
    'a3xx': 'IADD3.X {e}, {p}, {q}, {x}, {y}, {a}, {p}, {q}',           # two in, two out (the fold's high word)
    'a3n': 'IADD3.X {d}, {p}, {q}, {x}, ~{y}, ~{a}, !{p}, !{q}',        # the fold's low word
    'a2xi': 'IADD3.X {e}, {x}, -0x2, RZ, {p}, {q}',                     # the fold's last two
    'a1x': 'IADD3.X {e}, RZ, RZ, {x}, {p}, {q}',                        # a count of two carries
    'w': 'IMAD.WIDE.U32 {w}, {x}, {y}, RZ',
    'wa': 'IMAD.WIDE.U32 {w}, {x}, {y}, {v}',
    'wi': 'IMAD.WIDE.U32 {w}, {x}, 0x1e3779b9, RZ',
    'wai': 'IMAD.WIDE.U32 {w}, {x}, 0x1e3779b9, {v}',
    'wo': 'IMAD.WIDE.U32 {w}, {p}, {x}, {y}, {v}',                      # addend and carry out
    'mx0': 'IMAD.X {d}, RZ, RZ, {x}, {p}',
    'mx1': 'IMAD.X {d}, {x}, 0x1, {y}, {p}',
    'mm': 'IMAD.MOV.U32 {d}, RZ, RZ, {x}',
    'ld': 'LDC.64 {w}, c[0x3][{b}]',                                    # a constant load, as the layer's
}

# name: (pattern, order). Orders: g groups of three chains, form by form (the default); c chain by chain.
TESTS = [
    ('base', 'a1', 'g'),
    ('a1', 'a1', 'g'), ('a2', 'a2', 'g'), ('a3', 'a3', 'g'), ('a2i', 'a2i', 'g'), ('a3i', 'a3i', 'g'),
    ('c64', 'a2o a2x', 'g'), ('c96', 'a3oo a3xx', 'g'), ('fold', 'a3n a3xx a2xi a2xi', 'g'), ('a1x', 'a2o a1x', 'g'),
    ('w', 'w', 'g'), ('wa', 'wa', 'g'), ('wi', 'wi', 'g'), ('wai', 'wai', 'g'), ('wo', 'wo a1x', 'g'),
    ('mx0', 'mx0', 'g'), ('mx1', 'mx1', 'g'), ('mm', 'mm', 'g'),
    ('w_a2', 'w a2', 'g'), ('w_2a2', 'w a2 a2', 'g'), ('w_3a2', 'w a2 a2 a2', 'g'), ('w_4a2', 'w a2 a2 a2 a2', 'g'),
    ('w_6a2', 'w a2 a2 a2 a2 a2 a2', 'g'),
    ('wa_a2', 'wa a2', 'g'), ('wa_2a2', 'wa a2 a2', 'g'), ('wa_3a2', 'wa a2 a2 a2', 'g'), ('wa_4a2', 'wa a2 a2 a2 a2', 'g'),
    ('w_a3', 'w a3', 'g'), ('w_2a3', 'w a3 a3', 'g'), ('w_3a3', 'w a3 a3 a3', 'g'),
    ('wa_a3', 'wa a3', 'g'), ('wa_2a3', 'wa a3 a3', 'g'),
    ('w_mx0', 'w mx0', 'g'), ('w_2mx0', 'w mx0 mx0', 'g'), ('w_mx1', 'w mx1', 'g'), ('w_mm', 'w mm', 'g'),
    ('w_2mm', 'w mm mm', 'g'),
    ('a2_mx0', 'a2 mx0', 'g'), ('a2_mx1', 'a2 mx1', 'g'), ('a2_mm', 'a2 mm', 'g'), ('a3_mx0', 'a3 mx0', 'g'),
    ('2a2_mx0', 'a2 a2 mx0', 'g'), ('a2_2mx0', 'a2 mx0 mx0', 'g'),
    ('w_2a2_mx0', 'w a2 a2 mx0', 'g'), ('w_2a2_2mx0', 'w a2 a2 mx0 mx0', 'g'), ('w_4a2_2mx0', 'w a2 a2 a2 a2 mx0 mx0', 'g'),
    ('wa_2a2_mm', 'wa a2 a2 mm', 'g'), ('w_3a2_c', 'w a2 a2 a2', 'c'), ('wa_3a2_c', 'wa a2 a2 a2', 'c'),
    ('mulA', 'w wo w wa mm a3n a3xx a2xi a2xi', 'g'),       # the shipped multiply's mix
    ('mulB', 'w wo w wa mm a3n a3xx mx0 mx0', 'g'),         # its last two on the multiplier
    ('mulC', 'w wo w w a2o a3n a3xx a2xi a2xi', 'g'),       # no anchor
    ('dm', 'wa wo wa wo a3n a3xx a2xi a2xi', 'g'),          # the diagonal multiply's mix
    ('wa_3a3', 'wa a3 a3 a3', 'g'), ('wa_a2_a3', 'wa a2 a3', 'g'), ('2wa_2a3', 'wa wa a3 a3', 'g'),
    ('2wa_2a2', 'wa wa a2 a2', 'g'), ('2w_2a3', 'w w a3 a3', 'g'), ('wa_c96', 'wa a3oo a3xx', 'g'),
    ('wa_c64', 'wa a2o a2x', 'g'), ('wo_2a3', 'wo a3 a3', 'g'), ('wai_2a3', 'wai a3 a3', 'g'),
    # short loops (48 instructions a trip, so ten times the loop edges), and the same with the counter and its
    # compare moved 12 instructions ahead of the branch: what does a loop edge cost, and how much of it is the wait?
    ('a2_s', 'a2', 's'), ('a2_e', 'a2', 'e'), ('w2a2_s', 'w a2 a2', 's'), ('w2a2_e', 'w a2 a2', 'e'),
    ('wa2mx_s', 'w a2 a2 mx0', 's'), ('wa2mx_e', 'w a2 a2 mx0', 'e'),
    ('ld', 'ld', 'g'), ('ld_a2', 'ld a2', 'g'), ('ld_3a2', 'ld a2 a2 a2', 'g'), ('ld_mx0', 'ld mx0', 'g'),
    # chain by chain (12 Dec, RTX 20/30): does an addend WIDE cost less when the op after it reads one register?
    ('wa_a3_c', 'wa a3', 'c'), ('w_a3_c', 'w a3', 'c'), ('wa_a1_c', 'wa a1', 'c'), ('w_a1_c', 'w a1', 'c'),
    ('wa_a2xi_a3_c', 'wa a2xi a3', 'c'), ('wa_a3_a2xi_c', 'wa a3 a2xi', 'c'), ('w_a2xi_a3_c', 'w a2xi a3', 'c'),
    ('wa_mx0_a3_c', 'wa mx0 a3', 'c'), ('wa_a3_mx0_c', 'wa a3 mx0', 'c'), ('w_mx0_a3_c', 'w mx0 a3', 'c'),
    ('wa_a2xi_2a3_c', 'wa a2xi a3 a3', 'c'), ('wa_2a3_a2xi_c', 'wa a3 a3 a2xi', 'c'), ('w_a2xi_2a3_c', 'w a2xi a3 a3', 'c'),
    ('wa_a2_c', 'wa a2', 'c'), ('w_a2_c', 'w a2', 'c'), ('wai_a3_c', 'wai a3', 'c'), ('wi_a3_c', 'wi a3', 'c'),
    # the same with a register in the add's slot c (a2c, a1c, a2xic): is it slot c beside the WIDE that costs?
    ('wa_a2c_c', 'wa a2c', 'c'), ('w_a2c_c', 'w a2c', 'c'), ('wa_a1c_c', 'wa a1c', 'c'), ('wa_a2xic_c', 'wa a2xic', 'c'),
    ('wa_a2xi_c', 'wa a2xi', 'c'), ('wa_a2_a3_a2_c', 'wa a2 a3 a2', 'c'), ('w_a2_a3_a2_c', 'w a2 a3 a2', 'c'),
    ('wa_a2xi_a3_a2xi_c', 'wa a2xi a3 a2xi', 'c'), ('wa_a3_a2_c', 'wa a3 a2', 'c'), ('wa_a2_a3_c', 'wa a2 a3', 'c'),
    ('wa_a2_a2c_c', 'wa a2 a2c', 'c'), ('wa_wa_a2_a2_c', 'wa a2 wa a2', 'c'), ('wa_a3x_c', 'wa a3xx', 'c'),
    ('wa_a3n_c', 'wa a3n', 'c'), ('wa_mm_c', 'wa mm', 'c'), ('wa_mx1_c', 'wa mx1', 'c'),
]


# Reuse-cache probes (Workflow 2, 11 Dec 2026). Each is one trip of instructions, repeated to fill the loop. Sources are
# constants nothing writes, so nothing waits; only the register reads and the pipes limit the rate. Placeholders: {e}
# the next of 13 bank-0 (even) sources, {o} the next of 7 bank-1 (odd) ones, X a fixed bank-0 source, {d} the next of 6
# ALU destinations, {w} the next of 6 WIDE destination pairs, {v} the next of 3 addend pairs, V a fixed addend pair.
# ".reuse" after an operand sets that slot's reuse flag. A test and its twin with every ".reuse" taken off ("<name>n")
# differ only in the flags, so any rate difference is the reuse cache.
PROBES = [
    ('p_mix', ['IADD3 {d}, {e}, {o}, {e}']),                                     # 2 bank-0 reads: no conflict
    ('p_b3', ['IADD3 {d}, {e}, {e}, {e}']),                                      # 3 bank-0 reads: a conflict
    ('p_rall', ['IADD3 {d}, X.reuse, {e}, {e}']),                                # X from the cache every time
    ('p_r1', ['IADD3 {d}, X.reuse, {e}, {e}', 'IADD3 {d}, X, {e}, {e}']),        # next instruction only
    ('p_g1o', ['IADD3 {d}, X.reuse, {e}, {e}', 'IADD3 {d}, {o}, {e}, {e}', 'IADD3 {d}, X, {e}, {e}']),
    ('p_g1s', ['IADD3 {d}, X.reuse, {e}, {e}', 'IADD3 {d}, {e}, {o}, {e}', 'IADD3 {d}, X, {e}, {e}']),
    ('p_g1b', ['IADD3 {d}, X.reuse, {e}, {e}', 'IADD3 {d}, {o}, {o}, {e}', 'IADD3 {d}, X, {e}, {e}']),
    ('p_g2o', ['IADD3 {d}, X.reuse, {e}, {e}', 'IADD3 {d}, {o}, {e}, {e}', 'IADD3 {d}, {o}, {e}, {e}',
               'IADD3 {d}, X, {e}, {e}']),
    ('p_g2s', ['IADD3 {d}, X.reuse, {e}, {e}', 'IADD3 {d}, {e}, {o}, {e}', 'IADD3 {d}, {e}, {o}, {e}',
               'IADD3 {d}, X, {e}, {e}']),
    ('p_g1w', ['IADD3 {d}, X.reuse, {e}, {e}', 'IMAD.WIDE.U32 {w}, {o}, {o}, RZ', 'IADD3 {d}, X, {e}, {e}']),
    # which reads of the add between evict X: slot b or c from bank 1, all three from bank 1, a register-free slot a
    ('p_g1c', ['IADD3 {d}, X.reuse, {e}, {e}', 'IADD3 {d}, {o}, {e}, {o}', 'IADD3 {d}, X, {e}, {e}']),
    ('p_g1t', ['IADD3 {d}, X.reuse, {e}, {e}', 'IADD3 {d}, {o}, {o}, {o}', 'IADD3 {d}, X, {e}, {e}']),
    ('p_g1z', ['IADD3 {d}, X.reuse, {e}, {e}', 'IADD3 {d}, RZ, {e}, {e}', 'IADD3 {d}, X, {e}, {e}']),
    ('p_g1y', ['IADD3 {d}, X.reuse, {e}, {e}', 'IADD3 {d}, {e}, {e}, {e}', 'IADD3 {d}, X, {e}, {e}']),
    # X kept in slot b, the add between reading bank 1 in slot b
    ('p_g1ob', ['IADD3 {d}, {e}, X.reuse, {e}', 'IADD3 {d}, {e}, {o}, {e}', 'IADD3 {d}, {e}, X, {e}']),
    # the multiplier: X in a WIDE's slot a, kept over one or two adds that read bank 1 (o) or bank 0 (s) in slot a
    ('pw_1o', ['IMAD.WIDE.U32 {w}, X.reuse, {e}, {v}', 'IADD3 {d}, {o}, {e}, {e}']),
    ('pw_1s', ['IMAD.WIDE.U32 {w}, X.reuse, {e}, {v}', 'IADD3 {d}, {e}, {o}, {e}']),
    ('pw_2o', ['IMAD.WIDE.U32 {w}, X.reuse, {e}, {v}', 'IADD3 {d}, {o}, {e}, {e}', 'IADD3 {d}, {o}, {e}, {e}']),
    ('pw_2s', ['IMAD.WIDE.U32 {w}, X.reuse, {e}, {v}', 'IADD3 {d}, {e}, {o}, {e}', 'IADD3 {d}, {e}, {o}, {e}']),
    # the addend pair (slot c) kept over two adds
    ('pw_2v', ['IMAD.WIDE.U32 {w}, {e}, {e}, V.reuse', 'IADD3 {d}, {o}, {e}, {e}', 'IADD3 {d}, {o}, {e}, {e}']),
    # WIDE after WIDE, X in slot a, adds between as the body has them
    ('pw_ww', ['IMAD.WIDE.U32 {w}, X.reuse, {e}, {v}', 'IMAD.WIDE.U32 {w}, X.reuse, {e}, {v}',
               'IADD3 {d}, {o}, {e}, {e}', 'IADD3 {d}, {o}, {e}, {e}', 'IADD3 {d}, {o}, {e}, {e}',
               'IADD3 {d}, {o}, {e}, {e}']),
]


def probe_regs(avail, taken):
    pool = [r for r in sorted(avail) if r not in taken]
    used = set()

    def pairs(n):
        out = []
        for r in reversed(pool):
            if r % 2 == 0 and r + 1 in pool and r not in used and r + 1 not in used:
                out.append(r)
                used.update((r, r + 1))
                if len(out) == n:
                    return out
        raise KeyError('pairs')

    def regs(n, bank=None):
        out = [r for r in pool if r not in used and (bank is None or r % 2 == bank)][:n]
        assert len(out) == n, 'registers'
        used.update(out)
        return out

    g = dict(w=pairs(6), v=pairs(3), V=pairs(1)[0])
    g.update(X=regs(1, 0)[0], e=regs(13, 0), o=regs(7, 1), d=regs(6))
    return g


def probe_loop(trip, g, room):
    """The trip repeated to fill room instructions: [[text, unit, 'S', reuse mask]] and the form counts."""
    nxt = {k: 0 for k in 'edwvo'}

    def take(k):
        r = g[k][nxt[k] % len(g[k])]
        nxt[k] += 1
        return r

    reps = max(1, min(480, room) // len(trip))
    loop, counts = [], {}
    for _ in range(reps):
        for t in trip:
            op, rest = t.split(' ', 1)
            args, mask = [], 0
            for j, a in enumerate(x.strip() for x in rest.split(',')):
                reuse = a.endswith('.reuse')
                a = a.replace('.reuse', '')
                if a in ('{e}', '{o}', '{d}', '{w}', '{v}'):
                    a = 'R%d' % take(a[1])
                elif a == 'X':
                    a = 'R%d' % g['X']
                elif a == 'V':
                    a = 'R%d' % g['V']
                if reuse:
                    mask |= 1 << (j - 1)        # slot a is the first source (j = 1)
                args.append(a)
            text = op + ' ' + ', '.join(args)
            loop.append([text, gen.unit_of(text), 'S', mask])
            f = 'w' if 'WIDE' in op else 'a'
            counts[f] = counts.get(f, 0) + 1
    return loop, counts


def chains(avail, n=6):
    pool = sorted(avail)
    pairs = [r for r in pool if r % 2 == 0 and r + 1 in pool]
    used, ch = set(), []

    def pair():
        r = next(r for r in pairs if r not in used and r + 1 not in used)
        used.update((r, r + 1))
        return r

    def single():
        r = next(r for r in sorted(pool, key=lambda r: ((r ^ 1) in pool and (r ^ 1) not in used, r)) if r not in used)
        used.add(r)
        return r

    cnt = single()
    for c in range(n):
        d = dict(w='R%d' % pair(), v='R%d' % pair())
        for k in 'xyade':
            d[k] = 'R%d' % single()
        d['p'], d['q'] = 'P%d' % (2 * (c % 3)), 'P%d' % (2 * (c % 3) + 1)
        ch.append(d)
    return cnt, ch


def pattern(pat, order, ch, room):
    forms = pat.split()
    step = []
    if order == 'c':
        for d in ch:
            step += [FORMS[f].format(**d) for f in forms]
    else:
        for g in (ch[:3], ch[3:]):
            for f in forms:
                step += [FORMS[f].format(**d) for d in g]
    reps = max(1, min(480, room) // max(1, len(step)))
    names = []
    if order == 'c':
        for _d in ch:
            names += forms
    else:
        for g in (ch[:3], ch[3:]):
            for f in forms:
                names += [f] * len(g)
    return step * reps, {f: forms.count(f) * len(ch) * reps for f in set(forms)}, names * reps


def block_code(code, names):
    """The hand body's own blocks as one loop body: the lines of these blocks without their loop bookkeeping."""
    out = []
    for text, unit, b in code:
        if b not in names or 'BRA' in text or text.startswith(('UIADD3', 'ISETP')):
            continue
        m = re.fullmatch(r'IADD3 (R\d+), (R\d+), 0x1, RZ', text)
        if m and m[1] == m[2]:
            continue
        if text.startswith('UMOV'):
            continue
        out.append([text, unit, 'S'])
    return out


def main():
    cubin, outdir = sys.argv[1], sys.argv[2]
    kv = dict(a.split('=', 1) for a in sys.argv[3:])
    only = kv.pop('only', '')
    only = only.split(',') if only else None
    calls = int(kv.pop('calls', 16000))
    dump = kv.pop('dump', '')
    # sets=tag:key=value,key=value;tag2:... : the body's blocks again with these options over the given ones, as
    # tests S.tag, E.tag, P.tag
    sets = [s.split(':', 1) for s in kv.pop('sets', '').split(';') if s]
    streams = {}
    base_opt = dict(full75.OPT)
    base_opt.update({k: int(v) for k, v in kv.items()})
    saved = (full75.ORDER, full75.LABEL, full75.PATH)
    os.makedirs(outdir, exist_ok=True)

    def body(extra):
        full75.ORDER, full75.LABEL, full75.PATH = saved
        full75.OPT.clear()
        full75.OPT.update(base_opt)
        full75.OPT.update(extra)
        r = full75.body_code(cubin)
        full75.ORDER = ['ent', 'S', 'Sx', 'exit']
        full75.LABEL = {'.S': 'S'}
        full75.PATH = ['ent'] + ['S', 'Sx'] * 3 + ['exit']
        return r

    def emit(name, ent, loop, fnames, c, counts, info, early=0, probe=False):
        n = 1 if name == 'base' else max(1, round(calls / len(loop)))
        book = [['IADD3 R%d, R%d, 0x1, RZ' % (c, c), 'A', 'Sx'], ['ISETP.NE.AND P6, PT, R%d, 0x%x, PT' % (c, n), 'A', 'Sx']]
        if early:
            loop = loop[:-early] + [[x[0], x[1], 'S'] for x in book] + loop[-early:]
            fnames = fnames[:-early] + ['a2', 'a2'] + fnames[-early:]
            book = []
        prog = ent + loop + book + [['@P6 BRA .S', 'B', 'Sx']]
        rb = {i: x[3] for i, x in enumerate(prog) if len(x) > 3 and x[3]}
        prog = [x[:3] for x in prog]
        full75.RBITS = rb if probe else None
        for x in info['retfix']:
            prog.append([x, gen.unit_of(x), 'exit'])
        prog.append(['BRA .RET', 'B', 'exit'])
        try:
            stalls, per, _rows, _labels = full75.finish(cubin, os.path.join(outdir, name + '.cubin'), info, prog)
        except KeyError as e:
            print('ubt %s SKIP %s' % (name, e))
            return
        finally:
            full75.RBITS = None
        k0 = len(ent)
        streams[name] = dict(n=n, loop=[[f, stalls[k0 + j]] for j, f in enumerate(fnames)],
                             tail=[stalls[k0 + len(loop) + j] for j in range(len(prog) - k0 - len(loop)) if j < 3])
        print('ubt %s K=%d N=%d cyc1=%d %s' % (name, len(loop), n, per['S'][1],
                                              ' '.join('%s=%d' % kv_ for kv_ in sorted(counts.items()))))

    def blocks(tag, code, info):
        ent0 = [x for x in code if x[2] == 'ent' and 'BRA' not in x[0]] +                [[x[0], x[1], 'ent'] for x in code if x[0].startswith('UMOV')]
        c = int(re.search(r'IADD3 R(\d+), RZ, 0x0, RZ', ' ; '.join(x[0] for x in ent0))[1])
        for order in ('S', 'E', 'P', 'SE', 'SEi'):
            name = order + tag
            if only and name not in only and order not in only:
                continue
            names = {'S': ('S',), 'E': ('E',), 'P': ('Ploop',), 'SE': ('S', 'E'), 'SEi': ('S', 'E')}[order]
            loop = block_code(code, names)
            if order == 'SEi':
                # the layer's instructions spread evenly among the S-boxes'. The values are wrong (the layer reads
                # S-boxes that have not run); only the time means anything: what would merging the two blocks buy?
                s_, e_ = block_code(code, ('S',)), block_code(code, ('E',))
                loop, k = [], 0
                for j, x in enumerate(s_):
                    loop.append(x)
                    while k < len(e_) and (k + 1) * len(s_) <= (j + 1) * len(e_):
                        loop.append(e_[k])
                        k += 1
                loop += e_[k:]
            fnames = [full75.form(x[0]) for x in loop]
            counts = {}
            for f in fnames:
                counts[f] = counts.get(f, 0) + 1
            emit(name, list(ent0), loop, fnames, c, counts, info)

    info, const, code, _home, avail = body({})
    room = (info['ret'] - info['entry']) // 16
    cnt, ch = chains(avail)
    used = set(int(v[1:]) for d in ch for k, v in d.items() if k not in 'pq') | {cnt}
    used |= set(int(d[k][1:]) + 1 for d in ch for k in 'wv')
    cb = next(r for r in sorted(avail) if r not in used)       # the loads' base register
    for d in ch:
        d['b'] = 'R%d' % cb
    for name, pat, order in TESTS:
        if pat is None or (only and name not in only):
            continue
        loop, counts, fnames = pattern(pat, order, ch, 48 if order in 'se' else room - 40)
        if name == 'base':
            loop, counts, fnames = loop[:6], {'a1': 6}, fnames[:6]
        loop = [[t_, 'A' if t_.startswith('LDC') else gen.unit_of(t_), 'S'] for t_ in loop]
        ent = [['IADD3 R%d, RZ, 0x0, RZ' % cnt, 'A', 'ent'],
               ['IADD3 R%d, RZ, 0x%x, RZ' % (cb, full75.CONSTS[0]['seq']), 'A', 'ent']]
        emit(name, ent, loop, fnames, cnt, counts, info, early=12 if order == 'e' else 0)
    g = probe_regs(avail, {cnt, cb})      # a probe kernel uses no chain
    for name, trip in PROBES:
        for nm, tr, pr in ((name, trip, True), (name + 'n', [t.replace('.reuse', '') for t in trip], False)):
            if name == 'p_mix' or name == 'p_b3':
                if pr:
                    continue
                nm = name
            if only and nm not in only and 'probes' not in only:
                continue
            loop, counts = probe_loop(tr, g, room - 40)
            ent = [['IADD3 R%d, RZ, 0x0, RZ' % cnt, 'A', 'ent'],
                   ['IADD3 R%d, RZ, 0x%x, RZ' % (cb, full75.CONSTS[0]['seq']), 'A', 'ent']]
            emit(nm, ent, loop, ['a'] * len(loop), cnt, counts, info, probe=pr)
    blocks('', code, info)
    for tag, opts in sets:
        try:
            info, const, code, _home, avail = body({k: int(v) for k, v in (x.split('=') for x in opts.split(','))})
        except Exception as e:
            print('ubt S.%s SKIP %s' % (tag, e))
            continue
        blocks('.' + tag, code, info)
    if dump:
        import json
        json.dump(streams, open(dump, 'w'))


if __name__ == '__main__':
    main()
