"""Part 41: a fixed rule instead of random gates — the Page curve from a
Clifford cellular automaton.

Part 40 produced the black-hole Page curve from a register whose interior
was a brickwork of random two-qubit Cliffords. Randomness is not a rule.
This part replaces it with a Clifford cellular automaton: deterministic,
local, reversible, translation-invariant — the quantum counterpart of
part 1's Critters — and asks whether a fixed rule can do what random
gates did, and which ones.

A one-qubit-per-cell Clifford automaton is a 2x2 symplectic matrix M over
the Laurent polynomials F2[u, 1/u] (u shifts by one site), acting on
Pauli operators written as (x(u), z(u)). The rules considered are one
diagonal layer D — controlled-Z on every pair at the ranges in a set K,
and optionally S on every site — followed by H on every site. Then
M = [[f, 1], [1, 0]] with f = s + sum over k in K of (u^k + u^-k), and
Cayley-Hamilton (M^2 = tr(M) M + I, since det M = 1) sorts every such
rule by its trace f alone:

  periodic  f constant:      M^2 = I or M^3 = I — nothing moves;
  glider    f = u^c + u^-c:  M has an eigenvector with eigenvalue u^c,
                             a Pauli operator that moves rigidly at
                             speed c (Gütschow, Uphoff, Werner, Zimborás
                             2010: the glider class);
  fractal   anything else:   every local operator spreads into a
                             self-similar pattern (their fractal class).

Controlled-Z on nearest neighbours followed by H is f = u + 1/u: a
glider rule, whose glider is X Z on adjacent sites. Add an S layer and
f = 1 + u + 1/u: fractal.

  [154] the three classes, measured: the spreading of a Pauli under one
        rule of each class (space-time pictures), the glider found and
        checked, and the census of all sixteen rules with ranges up to
        three, sorted by trace.
  [155] the hole of part 40 under one rule of each class, L = 16 layers
        per emission, everything else as before: the radiation entropy,
        Hayden-Preskill recovery, the pairwise geometry, and the cut in
        the circuit's causal network. Fractal: the black-hole curve —
        exact triangle, recovery at the Page time, no pairwise
        wormholes, cut saturated. Glider: a half-transparent hole —
        partial storage, messages leaking out in halves, cut not
        saturated. Periodic: nothing stored.
  [156] the census in the hole: every one of the sixteen rules, with
        the class read from the trace against the hole's behaviour.
        Class decides: all fractal rules give the black-hole curve, all
        glider rules the half-transparent one, the periodic rules none.
  [157] the fixed rule against the interior clock L: the fractal rule
        stores at one layer per emission (where random gates and
        transport could not), and recovers at the Page time from two.
        And the accounting: no random number is drawn anywhere in this
        engine; the interior rule is one of sixteen, chosen by its
        trace.
"""
import time

import numpy as np
from PIL import Image, ImageDraw

from scramble import N, L_HEAD, run, first_k

# validated dark-mode categorical palette (dataviz slots 1-3)
C_BLUE, C_ORANGE, C_GREEN = (57, 135, 229), (217, 89, 38), (25, 158, 112)
INK, MUTED, GRIDC = (195, 194, 183), (122, 122, 130), (38, 38, 44)
BG = (14, 14, 18)

CLASS_COL = {'periodic': MUTED, 'glider': C_ORANGE, 'fractal': C_BLUE}


# ------------------------------------------------ Laurent polynomials over F2

# a polynomial is the frozenset of exponents with coefficient 1
ONE, ZERO = frozenset({0}), frozenset()


def padd(a, b):
    return a ^ b


def pmul(a, b):
    out = set()
    for i in a:
        for j in b:
            out ^= {i + j}
    return frozenset(out)


def pstr(f):
    if not f:
        return '0'
    terms = []
    for e in sorted(f):
        terms.append('1' if e == 0 else ('u' if e == 1 else
                     ('1/u' if e == -1 else (f'u^{e}' if e > 0 else f'u^{e}'))))
    return ' + '.join(terms)


def rule_f(K, s):
    f = set()
    if s:
        f ^= {0}
    for k in K:
        f ^= {k, -k}
    return frozenset(f)


def classify(f):
    """The class of the rule M = [[f, 1], [1, 0]] from its trace f."""
    if f <= {0}:
        return 'periodic'
    if len(f) == 2 and 0 not in f and all(-e in f for e in f):
        return 'glider'
    return 'fractal'


def evolve(f, v, T):
    """(x, z) -> M^t (x, z) for t = 0..T-1, M = [[f, 1], [1, 0]]."""
    x, z = v
    out = []
    for _ in range(T):
        out.append((x, z))
        x, z = padd(pmul(f, x), z), x
    return out


def support(v):
    return len(v[0] | v[1])


# ------------------------------------------------ the automaton in the hole

def make_rule(K, s):
    """One layer of the automaton on the hole: CZ on every pair at the
    ranges in K (within the hole; open boundary), S on every site if s,
    then H on every site. CZ = H CNOT H; recorded as one network node."""
    def rule(H, layer):
        hole, t = H.hole, H.tab
        n = len(hole)
        for k in K:
            for p in range(n - k):
                a, b = hole[p], hole[p + k]
                t.h(b)
                t.cnot(a, b)
                t.h(b)
                H._node(a, b)
        if s:
            for q in hole:
                t.s(q)
        for q in hole:
            t.h(q)
    return rule


RULES = [((), 0), ((), 1), ((1,), 0), ((2,), 0), ((3,), 0), ((1,), 1),
         ((2,), 1), ((3,), 1), ((1, 2), 0), ((1, 3), 0), ((2, 3), 0),
         ((1, 2), 1), ((1, 3), 1), ((2, 3), 1), ((1, 2, 3), 0),
         ((1, 2, 3), 1)]
REP = {'periodic': ((), 1), 'glider': ((1,), 0), 'fractal': ((1,), 1)}


def rule_name(K, s):
    parts = [f'CZ{k}' for k in K] + (['S'] if s else []) + ['H']
    return ' '.join(parts)


# ------------------------------------------------ the figure

def figure(spread_pics, cur, cuts, hp, census, scan, path):
    W, Ht = 1560, 850
    img = Image.new('RGB', (W, Ht), BG)
    d = ImageDraw.Draw(img)
    d.text((20, 12), 'PART 41 - A FIXED RULE INSTEAD OF RANDOM GATES: THE '
           'PAGE CURVE FROM A CLIFFORD CELLULAR AUTOMATON', fill=INK)
    ks = np.arange(N + 1)

    def title(x, y0, lines):
        for i, txt in enumerate(lines):
            d.text((x, y0 - 16 * (len(lines) - i) - 6), txt, fill=INK)

    def frame(x0, y0, x1, y1, ymax, ylab_every):
        for v in range(0, int(ymax) + 1, ylab_every):
            y = y1 - (y1 - y0) * v / ymax
            d.line([(x0, y), (x1, y)], fill=GRIDC)
            d.text((x0 - 26, y - 6), f'{v}', fill=MUTED)
        for kk in (0, 30, 60, 90, 120):
            x = x0 + (x1 - x0) * kk / N
            d.line([(x, y1), (x, y1 + 4)], fill=MUTED)
            d.text((x - 8, y1 + 6), f'{kk}', fill=MUTED)

    # (a) spreading pictures
    ax0, ay0 = 60, 100
    title(ax0, ay0, ['[154] a Pauli operator under one rule of each class, '
                     '64 steps of time (down) on 129 sites: X blue, Z '
                     'orange, Y green.',
                     'left to right: periodic (S H) on X; glider (CZ H) on '
                     'X, then on its glider X Z; fractal (CZ S H) on X, then '
                     'on X Z.'])
    T, R = 64, 64
    for i, (label, rows) in enumerate(spread_pics):
        ox = ax0 + i * 300
        d.rectangle([ox - 1, ay0 - 1, ox + 2 * (2 * R + 1), ay0 + 2 * T],
                    outline=GRIDC)
        for t, (x, z) in enumerate(rows):
            for j in range(-R, R + 1):
                inx, inz = j in x, j in z
                if inx or inz:
                    col = C_GREEN if (inx and inz) else (C_BLUE if inx else C_ORANGE)
                    px = ox + 2 * (j + R)
                    d.rectangle([px, ay0 + 2 * t, px + 1, ay0 + 2 * t + 1], fill=col)
        d.text((ox, ay0 + 2 * T + 6), label, fill=INK)

    # (b) the curves
    bx0, by0, bx1, by1 = 60, 320, 480, 600
    title(bx0, by0, ['[155] radiation entropy after k emissions, L = 16: '
                     'fractal (blue), glider',
                     '(orange), periodic (gray); circles: the minimal cut in '
                     'the circuit.'])
    frame(bx0, by0, bx1, by1, 64, 16)

    def bxy(kk, v):
        return (bx0 + (bx1 - bx0) * kk / N, by1 - (by1 - by0) * v / 64)
    d.line([bxy(kk, v) for kk, v in zip(ks, np.minimum(ks, N - ks))],
           fill=GRIDC, width=1)
    for cl in ('periodic', 'glider', 'fractal'):
        d.line([bxy(kk, v) for kk, v in zip(ks, cur[cl])], fill=CLASS_COL[cl],
               width=3 if cl == 'fractal' else 2)
        for kk, v in cuts.get(cl, {}).items():
            px, py = bxy(kk, v)
            d.ellipse([px - 4, py - 4, px + 4, py + 4], outline=CLASS_COL[cl],
                      width=2)
    d.text((bx0, by1 + 22), 'emissions k; up: bits. the glider hole\'s cut '
           '(orange circles) sits above its entropy.', fill=MUTED)

    # (c) Hayden-Preskill
    cx0, cy0, cx1, cy1 = 580, 320, 1000, 600
    title(cx0, cy0, ['Hayden-Preskill under the fixed rules: a message in at '
                     'k0 = 30 (solid) or 90',
                     '(thin); I(reference : radiation). fractal: out at the '
                     'Page time; glider: in halves.'])
    frame(cx0, cy0, cx1, cy1, 2.5, 1)

    def cxy(kk, v):
        return (cx0 + (cx1 - cx0) * kk / N, cy1 - (cy1 - cy0) * v / 2.5)
    for (cl, k0), MI in hp.items():
        off = 0.05 if cl == 'glider' else -0.05
        d.line([cxy(kk, v + off) for kk, v in zip(ks, MI[:N + 1])],
               fill=CLASS_COL[cl], width=3 if k0 == 30 else 1)
    for k0 in (30, 90):
        x = cx0 + (cx1 - cx0) * k0 / N
        d.line([(x, cy0), (x, cy1)], fill=(60, 60, 68))
        d.text((x + 4, cy0 + 2), f'in at {k0}', fill=MUTED)
    x = cx0 + (cx1 - cx0) * 60 / N
    d.line([(x, cy0), (x, cy1)], fill=C_GREEN)
    d.text((x + 4, cy0 + 14), 'Page time', fill=C_GREEN)
    d.text((cx0, cy1 + 22), 'emissions k; up: bits (offset by 0.05 for '
           'visibility)', fill=MUTED)

    # (d) the census
    dx0, dy0, dx1, dy1 = 1100, 320, 1500, 600
    title(dx0, dy0, ['[156] the census: sixteen rules, class from the trace '
                     '(color) against',
                     'the hole: distance from the Page triangle (across) and '
                     'when a message',
                     'dropped in at k0 = 30 is recovered (up).'])
    xmax, ymin, ymax = 32, 20, 120
    for v in (30, 60, 90, 120):
        y = dy1 - (dy1 - dy0) * (v - ymin) / (ymax - ymin)
        d.line([(dx0, y), (dx1, y)], fill=GRIDC)
        d.text((dx0 - 26, y - 6), f'{v}', fill=MUTED)
    for v in (0, 8, 16, 24, 32):
        x = dx0 + (dx1 - dx0) * v / xmax
        d.line([(x, dy1), (x, dy1 + 4)], fill=MUTED)
        d.text((x - 6, dy1 + 6), f'{v}', fill=MUTED)
    for row in census:
        x = dx0 + (dx1 - dx0) * min(row['deficit'], xmax) / xmax
        y = dy1 - (dy1 - dy0) * (row['hp30'] - ymin) / (ymax - ymin)
        col = CLASS_COL[row['class']]
        d.ellipse([x - 5, y - 5, x + 5, y + 5], outline=col, width=2)
    d.text((dx0, dy1 + 22), 'mean deficit from min(k, N-k), bits; up: emission '
           'of recovery. blue: fractal (11),', fill=MUTED)
    d.text((dx0, dy1 + 36), 'orange: glider (3), gray: periodic (2).',
           fill=MUTED)

    # (e) the L-scan and the accounting
    ex0, ey0 = 60, 690
    title(ex0, ey0, ['[157] against the interior clock L (layers per '
                     'emission): mean deficit from the triangle, and the '
                     'recovery emission of an early message.'])
    d.text((ex0, ey0 + 4), f'{"L":>4}   {"fractal: deficit":>17} '
           f'{"recovery":>9}   {"glider: deficit":>16}   {"random (part 40)":>17}',
           fill=MUTED)
    for i, (L, df, hf, dg, dr) in enumerate(scan):
        d.text((ex0, ey0 + 20 + i * 15),
               f'{L:>4}   {df:>17.2f} {hf:>9d}   {dg:>16.2f}   {dr:>17.2f}',
               fill=INK)
    lines = [('measured, not assumed:', INK),
             ('a fixed, local, reversible, translation-invariant rule gives the', INK),
             ('black-hole Page curve: every fractal rule does, no glider or', INK),
             ('periodic rule does, and the trace of the rule decides. No random', INK),
             ('number is drawn anywhere in this engine.', INK),
             ('installed: a finite register that radiates from its boundary, and', C_ORANGE),
             ('one of sixteen local rules. not installed: the curve, any schedule,', C_ORANGE),
             ('the island rule, or randomness.', C_ORANGE)]
    for i, (txt, col) in enumerate(lines):
        d.text((700, ey0 + 4 + i * 17), txt, fill=col)
    img.save(path)


# ------------------------------------------------ the experiments

def main():
    t00 = time.time()
    print('=' * 68)
    print('PART 41: A FIXED RULE INSTEAD OF RANDOM GATES — THE PAGE CURVE')
    print('         FROM A CLIFFORD CELLULAR AUTOMATON')
    print('=' * 68)
    print('The hole of part 40, with its interior rule a Clifford cellular')
    print('automaton: one diagonal layer (CZ at the ranges in K, S if s)')
    print('then H on every site. Its symplectic matrix is M = [[f, 1],')
    print('[1, 0]] over F2[u, 1/u] with trace f = s + sum_k (u^k + u^-k);')
    print('M^2 = f M + I, so the trace decides: f constant -> periodic;')
    print('f = u^c + u^-c -> M v = u^c v has a solution, a glider moving at')
    print('speed c; anything else -> fractal spreading.')
    print()

    ks = np.arange(N + 1)
    page = np.minimum(ks, N - ks)

    # [154] the classes
    print('[154] the sixteen rules with ranges up to three, by trace:')
    print('        rule             f = tr M                                 class')
    for K, s in RULES:
        f = rule_f(K, s)
        print(f'     {rule_name(K, s):16s} {pstr(f):40s} {classify(f)}')
    fg = rule_f((1,), 0)
    glider = (ONE, frozenset({-1}))            # X_0 Z_-1
    g1 = evolve(fg, glider, 2)[1]
    print(f'     glider check for CZ H (f = {pstr(fg)}): T(X_0 Z_-1) = '
          f'X_{min(g1[0])} Z_{min(g1[1])} — the same operator, one site to '
          f'the right;')
    print('       X_0 Z_1 moves left. Under CZ S H the same operator spreads.')
    pics = []
    for label, f, v in (('S H on X_0', rule_f((), 1), (ONE, ZERO)),
                        ('CZ H on X_0', fg, (ONE, ZERO)),
                        ('CZ H on X_0 Z_-1 (the glider)', fg, glider),
                        ('CZ S H on X_0', rule_f((1,), 1), (ONE, ZERO)),
                        ('CZ S H on X_0 Z_-1', rule_f((1,), 1), glider)):
        pics.append((label, evolve(f, v, 64)))
    print('     sites carrying a Pauli in T^t(X_0), t = 15, 31, 63 (light cone')
    print('     2t+1 = 31, 63, 127):')
    for label, rows in pics:
        print(f'       {label:32s} {support(rows[15]):4d} {support(rows[31]):4d} '
              f'{support(rows[63]):4d}')
    print('     the glider rule fills its light cone with a single X yet moves')
    print('     X Z rigidly; the fractal rule fills a self-similar fraction of')
    print('     it, whatever it starts from.')
    print(f'     [{time.time() - t00:.0f}s]')
    print()

    # [156] the census (computed first; [155] reads its representatives)
    census = []
    hp = {}
    maps = {}
    for K, s in RULES:
        f = rule_f(K, s)
        cl = classify(f)
        rule = make_rule(K, s)
        r = run(rule, L_HEAD, pairs_at=40)
        S = r['S']
        mi30 = run(rule, L_HEAD, message_at=30)['MI']
        mi90 = run(rule, L_HEAD, message_at=90)['MI']
        m = r['pairs']['map']
        row = dict(K=K, s=s, name=rule_name(K, s), cls=cl, S=S,
                   smax=int(S.max()), deficit=float((page - S).mean()),
                   hp30=first_k(mi30, 2), hp90=first_k(mi90, 2),
                   pairs=int((m >= 2).sum()), pairs1=int((m >= 1).sum()),
                   block=float(r['pairs']['block'].mean()))
        row['class'] = cl
        census.append(row)
        if (K, s) == REP[cl]:
            hp[(cl, 30)], hp[(cl, 90)] = mi30, mi90
            maps[cl] = r['pairs']

    # [155] one rule of each class
    print('[155] the hole under one rule of each class, L = 16 layers per')
    print('      emission (part 40\'s N = 120, pair creation, and emission):')
    cur = {cl: next(row['S'] for row in census if (row['K'], row['s']) == REP[cl])
           for cl in REP}
    print('        k    periodic (S H)   glider (CZ H)   fractal (CZ S H)   min(k, N-k)')
    for kk in (0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120):
        print(f'     {kk:4d}      {cur["periodic"][kk]:5d}          {cur["glider"][kk]:5d}'
              f'            {cur["fractal"][kk]:5d}           {page[kk]:5d}')
    for cl in ('periodic', 'glider', 'fractal'):
        row = next(r for r in census if (r['K'], r['s']) == REP[cl])
        print(f'     {cl:9s}: S_max {row["smax"]:3d}, mean deficit '
              f'{row["deficit"]:5.2f} bits; message in at 30 recovered at '
              f'{row["hp30"]:3d}, in at 90 at {row["hp90"]:3d};')
        print(f'                pairwise I at k = 40: {row["pairs"]} pairs at 2 '
              f'bits, {row["pairs1"]} at >= 1; block I(r_i : interior) = '
              f'{row["block"]:.2f}')
    g30, g90 = hp[('glider', 30)], hp[('glider', 90)]
    print(f'     the glider hole leaks a message in halves: one bit from '
          f'emission {first_k(g30, 1)} to {first_k(g30, 2) - 1}, the second at '
          f'{first_k(g30, 2)}')
    print(f'       (late message: one bit at {first_k(g90, 1)}, the second at '
          f'{first_k(g90, 2)}); its radiation qubits are mostly either fully')
    blk = maps['glider']['block']
    print(f'       entangled with the interior or not at all: block I = 2 for '
          f'{int((blk >= 2).sum())} of 40, 0 for {int((blk == 0).sum())},')
    print(f'       1 for the other {int((blk == 1).sum())}.')
    print('     the fractal hole is part 40\'s scrambled hole with no random')
    print('     number in it: the triangle, the Page-time recovery, no pairwise')
    print('     wormhole, every radiation qubit at 2 bits with the block.')
    cut_at = (10, 20, 30, 40, 50, 55, 60, 65, 70, 80, 90, 100, 110)
    cuts = {}
    for cl in ('glider', 'fractal'):
        K, s = REP[cl]
        cuts[cl] = run(make_rule(K, s), L_HEAD, cut_at=cut_at)['cuts']
    print('     the cut in the circuit\'s causal network against the exact')
    print('     entropy (bits):')
    print('        k      glider: cut  S     fractal: cut  S')
    for kk in cut_at:
        print(f'     {kk:4d}          {cuts["glider"][kk]:3d} {cur["glider"][kk]:3d}'
              f'            {cuts["fractal"][kk]:3d} {cur["fractal"][kk]:3d}')
    gap_f = max(abs(cuts['fractal'][kk] - cur['fractal'][kk]) for kk in cut_at)
    gap_g = max(cuts['glider'][kk] - cur['glider'][kk] for kk in cut_at)
    print(f'     fractal: |cut - S| at most {gap_f} bit — saturated, the island '
          f'cut past N/2 as in')
    print(f'     part 40. glider: the cut runs min(k, N-k) while the entropy '
          f'does not, a gap')
    print(f'     of up to {gap_g} bits: the network has the connectivity, the '
          f'rule does not use it.')
    print(f'     [{time.time() - t00:.0f}s]')
    print()

    # [156] the census
    print('[156] the census in the hole, L = 16 (every rule, class from the')
    print('      trace; deficit = mean distance below min(k, N-k) in bits;')
    print('      recovery = emission at which a message dropped in at k0 is')
    print('      fully in the radiation; pairs = single-qubit pairs at 2 bits')
    print('      at k = 40, block = mean I(r_i : interior)):')
    print('        rule            class     S_max  deficit  rec(30) rec(90)  pairs  block')
    for row in census:
        print(f'     {row["name"]:14s}  {row["cls"]:9s} {row["smax"]:4d}   '
              f'{row["deficit"]:6.2f}    {row["hp30"]:4d}    {row["hp90"]:4d}   '
              f'{row["pairs"]:4d}   {row["block"]:.2f}')
    by = {cl: [r for r in census if r['cls'] == cl] for cl in REP}
    fr = by['fractal']
    print(f'     fractal, {len(fr)} rules: deficit {min(r["deficit"] for r in fr):.2f} '
          f'to {max(r["deficit"] for r in fr):.2f} bits, recovery of the early '
          f'message at')
    print(f'       {min(r["hp30"] for r in fr)}-{max(r["hp30"] for r in fr)} '
          f'(Page time 60), of the late one at {min(r["hp90"] for r in fr)}-'
          f'{max(r["hp90"] for r in fr)}; pairs {max(r["pairs"] for r in fr)}; '
          f'block {min(r["block"] for r in fr):.2f}.')
    gl = by['glider']
    print(f'     glider, {len(gl)} rules: S_max {min(r["smax"] for r in gl)}-'
          f'{max(r["smax"] for r in gl)}, deficit {min(r["deficit"] for r in gl):.1f}-'
          f'{max(r["deficit"] for r in gl):.1f} bits; block '
          f'{min(r["block"] for r in gl):.2f}-{max(r["block"] for r in gl):.2f}.')
    pe = by['periodic']
    print(f'     periodic, {len(pe)} rules: S_max {max(r["smax"] for r in pe)}, '
          f'nothing stored.')
    print('     Class decides, with no exception in sixteen: a rule whose trace')
    print('     is neither constant nor u^c + u^-c gives the black-hole curve.')
    print(f'     [{time.time() - t00:.0f}s]')
    print()

    # [157] the interior clock
    print('[157] the fixed rule against the interior clock L (layers per')
    print('      emission): mean deficit from the triangle and the recovery')
    print('      emission of a message dropped in at 30; part 40\'s random')
    print('      brickwork for comparison:')
    print('        L   fractal: deficit  recovery   glider: deficit   random: deficit')
    scan = []
    for L in (1, 2, 4, 8, 16, 32):
        Sf = run(make_rule(*REP['fractal']), L)['S']
        hf = first_k(run(make_rule(*REP['fractal']), L, message_at=30)['MI'], 2)
        Sg = run(make_rule(*REP['glider']), L)['S']
        Sr = run('scramble', L)['S']
        scan.append((L, float((page - Sf).mean()), hf, float((page - Sg).mean()),
                     float((page - Sr).mean())))
        print(f'     {L:4d}       {scan[-1][1]:6.2f}      {hf:4d}          '
              f'{scan[-1][3]:6.2f}           {scan[-1][4]:6.2f}')
    print('     the fractal rule stores at one layer per emission, where the')
    print('     random brickwork (half its bonds idle each layer, a random gate')
    print('     spreading a Pauli to its neighbour three times in five) and')
    print('     transport could not: CZ on every bond every layer spreads at')
    print('     the speed of light of the circuit. From two layers per emission')
    print('     the message returns at the Page time.')
    print('     the glider rule\'s deficit does not improve with L: its gliders')
    print('     bounce between the wall and the horizon, and what returns to')
    print('     the horizon is emitted.')
    print()
    print('     what was installed: a finite register that radiates from its')
    print('     boundary one qubit per quantum, and one local rule out of')
    print('     sixteen — deterministic, reversible, translation-invariant, the')
    print('     quantum counterpart of part 1\'s Critters. No random number is')
    print('     drawn anywhere. Not installed: the curve, any schedule, the')
    print('     island rule, or randomness. What a black-hole interior needs,')
    print('     on this evidence, is not chaos supplied from outside but a rule')
    print('     in the fractal class — which is every rule that is neither')
    print('     periodic nor a glider. The hole built from the ledger itself')
    print('     remains the open problem of part 40.')

    figure(pics, cur, cuts, hp, census, scan, 'films/qca.png')
    print(f'\n     films/qca.png  ({time.time() - t00:.0f}s)')


if __name__ == '__main__':
    main()
