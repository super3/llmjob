# goal/s4-amd: counts the instructions of the fold's hottest loop in an llvm-objdump listing: the span of the
# backward branch that holds the most WMMAs.
import re, sys
ins = []
for line in open(sys.argv[1]):
    m = re.match(r'\s+(\w+)\s*(.*?)\s*//\s*([0-9A-F]+):', line)
    if m: ins.append((int(m.group(3), 16), m.group(1), m.group(2)))
if not ins: sys.exit('no instructions')
at = {a: i for i, (a, _, _) in enumerate(ins)}
base = ins[0][0]
best = None
for i, (a, op, arg) in enumerate(ins):
    if not op.startswith(('s_cbranch', 's_branch')): continue
    # the target is 4 + 4 * simm16 past the branch
    m = re.match(r'(\d+)', arg)
    if not m: continue
    d = int(m.group(1)); d = d - 65536 if d > 32767 else d
    j = at.get(a + 4 + 4 * d)
    if j is None or j > i: continue
    n = sum(1 for x in ins[j:i + 1] if x[1].startswith('v_wmma'))
    if best is None or n > best[0]: best = (n, j, i)
if best is None: sys.exit('no loop found among %d' % len(ins))
n, j, i = best
L = ins[j:i + 1]
c = lambda *p: sum(1 for x in L if x[1].startswith(p))
print('wmma %d bufload %d dsxor %d vxor %d barrier %d delay %d wait %d scratch %d vmov %d other-valu %d total %d' % (
    n, c('buffer_load'), c('ds_xor'), c('v_xor'), c('s_barrier'), c('s_delay'), c('s_wait'), c('scratch'),
    c('v_mov'), sum(1 for x in L if x[1].startswith('v_') and not x[1].startswith(('v_wmma', 'v_xor', 'v_mov'))), len(L)))
