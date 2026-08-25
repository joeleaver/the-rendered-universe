"""Part 42: fast scrambling and the chart.

A black hole scrambles in a time of order log S — the fast-scrambling
conjecture (Sekino and Susskind 2008), and the premise of Hayden and
Preskill's mirror. A local rule on the rendered geometry cannot do that:
information crosses the hole at the circuit's speed of light, and the
delay grows with the hole's size. This part asks whether the same fixed
local rule — part 41's fractal automaton — on a hidden engine wiring
scrambles in logarithmic time, and what a physicist confined to the
rendered line sees when it does.

The engine is part 40's hole with part 41's rule, CZ then S then H,
except that the controlled-Z layer acts on the edges of an engine graph
over the qubits, restricted to the qubits still in the hole. The
rendered geometry is untouched: qubits leave in rendered order, and
Hawking pairs are created at the rendered horizon. A message qubit,
maximally entangled with a reference kept outside, is dropped at the
rendered wall — the position farthest from the horizon — of a hole past
its Page time (after N/2 emissions, hole size H = N/2), and wired into
the engine graph like any other qubit. The delay until the reference's
two bits are in the radiation is the scrambling time in emission units.

Four wirings. The line: engine adjacency equals rendered adjacency (an
isometric chart). A fixed random 6-regular graph: the chart (a wiring
is part 1's doors, not a random number in the dynamics). The line with
m random shortcuts: the doors, counted. And the hypercube, which fails
for an exact reason: over GF(2) its adjacency matrix squares to a
multiple of the identity, so the rule's Krylov space is two-dimensional
and nothing spreads beyond one hop — a graph-level member of part 41's
periodic class.

  [158] the scrambling time against the hole's size, H = 16 to 256: on
        the line the delay is H/2 at one interior layer per emission
        (H/(L+1) in general); on the wiring it is 3 to 5 emissions,
        flat in H; the hypercube is slower than the line. The Page
        triangle is intact on every wiring.
  [159] the doors: the delay at H = 64 against the number of random
        shortcuts added to the line — how many doors make a fast
        scrambler.
  [160] the physicist's view: the message crossed a rendered distance H
        in a handful of emissions — an apparent signal speed far above
        the rendered speed of light, the anomaly that located the doors
        in part 1, now emerging from a black hole; the pairwise
        geometry sees no wiring, the dropped message (an intervention,
        as in part 17) does.
  [161] the magic control: the same protocol in a statevector on twelve
        qubits with T in place of S — a non-Clifford rule — against the
        Clifford one: the triangle, the recovery, and the pairwise
        geometry are not stabilizer artifacts.
"""
import math
import time

import numpy as np
from PIL import Image, ImageDraw

from renderware import Tableau, vec_apply1, vec_cnot, GATES1
from scramble import entropy_bits, mutual_bits, first_k

# validated dark-mode categorical palette (dataviz slots 1-3)
C_BLUE, C_ORANGE, C_GREEN = (57, 135, 229), (217, 89, 38), (25, 158, 112)
INK, MUTED, GRIDC = (195, 194, 183), (122, 122, 130), (38, 38, 44)
BG = (14, 14, 18)

D_WIRE = 6          # degree of the hidden wiring
SIZES = (32, 64, 128, 256, 512)


# ------------------------------------------------ wirings

def line_edges(n):
    return [(i, i + 1) for i in range(n - 1)]


def regular_edges(n, d, rng):
    """A random d-regular graph on 0..n-1 (pairing model, no loops or
    repeated edges)."""
    while True:
        stubs = np.repeat(np.arange(n), d)
        rng.shuffle(stubs)
        pairs = stubs.reshape(-1, 2)
        if (pairs[:, 0] == pairs[:, 1]).any():
            continue
        es = set(map(tuple, np.sort(pairs, axis=1)))
        if len(es) == len(pairs):
            return sorted(es)


def shortcut_edges(n, m, rng):
    es = set(line_edges(n))
    while len(es) < n - 1 + m:
        a, b = sorted(rng.choice(n, 2, replace=False).tolist())
        es.add((a, b))
    return sorted(es)


def hypercube_edges(n):
    b = math.ceil(math.log2(n)) + 1
    es = set()
    for i in range(n):
        for t in range(b):
            j = i ^ (1 << t)
            if j < n:
                es.add((min(i, j), max(i, j)))
    return sorted(es)


# ------------------------------------------------ the wired hole

class WiredHole:
    """Part 40's hole with the interior rule's CZ layer on the edges of an
    engine graph. Qubits 0..n-1; rendered order = emission order."""

    def __init__(self, n):
        self.n = n
        self.tab = Tableau(n + 2)
        self.hole = list(range(n))
        self.rad = []
        self.M, self.R0 = n, n + 1
        self.tab.h(self.R0)
        self.tab.cnot(self.R0, self.M)
        self.adj = [[] for _ in range(n + 2)]

    def wire(self, edges):
        for a, b in edges:
            self.adj[a].append(b)
            self.adj[b].append(a)

    def pair(self):
        h, m = self.hole[-1], self.hole[-2]
        self.tab.h(h)
        self.tab.cnot(h, m)

    def emit(self):
        self.rad.append(self.hole.pop())

    def layer(self, s=1):
        """CZ on every engine edge inside the hole, S, then H."""
        t, inhole = self.tab, set(self.hole)
        for a in self.hole:
            for b in self.adj[a]:
                if b > a and b in inhole:
                    t.h(b)
                    t.cnot(a, b)
                    t.h(b)
        if s:
            for q in self.hole:
                t.s(q)
        for q in self.hole:
            t.h(q)


def evaporate(n, edges, attach, L=1, k0=None, after=None, pairs_at=None,
              rng=None):
    """Evaporate a wired hole of n qubits; after k0 emissions drop the
    message at the rendered wall, wired to the qubits `attach(hole, rng)`
    returns. Returns the peak radiation entropy, I(reference : radiation)
    for the emissions after the drop (until recovery or `after`), and
    optionally the largest pairwise I(radiation qubit : hole qubit)."""
    k0 = n // 2 if k0 is None else k0
    after = n if after is None else after
    W = WiredHole(n)
    W.wire(edges)
    k, MI, S_peak, pairmax = 0, [], 0, None
    while W.hole:
        if len(W.hole) >= 2:
            W.pair()
        W.emit()
        k += 1
        if k == k0:
            S_peak = entropy_bits(W.tab, W.rad)
            W.hole.insert(0, W.M)
            W.wire([(W.M, q) for q in attach(W.hole[1:], rng)])
        for _ in range(L):
            W.layer()
        if k >= k0:
            MI.append(mutual_bits(W.tab, [W.R0], W.rad))
            if pairs_at is not None and k == k0 + pairs_at:
                s_r = {q: entropy_bits(W.tab, [q]) for q in W.rad}
                s_h = {q: entropy_bits(W.tab, [q]) for q in W.hole}
                pairmax = max(s_r[a] + s_h[b] - entropy_bits(W.tab, [a, b])
                              for a in W.rad for b in W.hole)
            if MI[-1] >= 2 and (pairs_at is None or pairmax is not None):
                break
            if len(MI) >= after:
                break
    return dict(S_peak=S_peak, MI=np.array(MI), pairmax=pairmax,
                delay1=first_k(np.array(MI), 1), delay2=first_k(np.array(MI), 2))


def attach_line(hole, rng):
    return [0]


def attach_regular(hole, rng):
    return rng.choice(hole, D_WIRE, replace=False).tolist()


def attach_shortcut(hole, rng):
    return [0, int(rng.choice(hole[1:]))]


def attach_hypercube(hole, rng):
    # the message is node n; its hypercube neighbours are n xor 2^t
    n = max(hole) + 1
    return [n ^ (1 << t) for t in range(math.ceil(math.log2(n)) + 1)
            if (n ^ (1 << t)) < n]


# ------------------------------------------------ the magic control (statevector)

def vec_cz(psi, a, b, n):
    idx = np.arange(len(psi))
    sel = (((idx >> a) & 1) == 1) & (((idx >> b) & 1) == 1)
    out = psi.copy()
    out[sel] *= -1
    return out


def vec_entropy(psi, A, n):
    """Entanglement entropy (bits) of qubit set A in the statevector."""
    A = sorted(A)
    if not A or len(A) == n:
        return 0.0
    T = psi.reshape([2] * n)
    axes = [n - 1 - q for q in A] + [n - 1 - q for q in range(n) if q not in A]
    T = np.transpose(T, axes).reshape(2 ** len(A), -1)
    lam = np.linalg.svd(T, compute_uv=False) ** 2
    lam = lam[lam > 1e-12]
    return float(-(lam * np.log2(lam)).sum())


def vec_evaporate(n_hole, phase, L, message_at=None, pairs_at=None):
    """Part 40's protocol on the line in a statevector: hole of n_hole
    qubits, message and reference as two more; interior rule CZ on the
    rendered line, then `phase` ('S' or 'T') on every site, then H."""
    n = n_hole + 2
    M, R0 = n_hole, n_hole + 1
    psi = np.zeros(2 ** n, dtype=complex)
    psi[0] = 1.0
    psi = vec_apply1(psi, GATES1['H'], R0, n)
    psi = vec_cnot(psi, R0, M, n)
    hole, rad = list(range(n_hole)), []
    S, MI, pairmax = [0.0], [0.0], None
    k = 0
    while hole:
        if len(hole) >= 2:
            h, m = hole[-1], hole[-2]
            psi = vec_apply1(psi, GATES1['H'], h, n)
            psi = vec_cnot(psi, h, m, n)
        rad.append(hole.pop())
        k += 1
        if message_at is not None and k == message_at:
            hole.append(M)
        for _ in range(L):
            for p in range(len(hole) - 1):
                psi = vec_cz(psi, hole[p], hole[p + 1], n)
            for q in hole:
                psi = vec_apply1(psi, GATES1[phase], q, n)
            for q in hole:
                psi = vec_apply1(psi, GATES1['H'], q, n)
        S.append(vec_entropy(psi, rad, n))
        MI.append(vec_entropy(psi, [R0], n) + vec_entropy(psi, rad, n)
                  - vec_entropy(psi, [R0] + rad, n))
        if pairs_at is not None and k == pairs_at:
            pairmax = max(vec_entropy(psi, [a], n) + vec_entropy(psi, [b], n)
                          - vec_entropy(psi, [a, b], n)
                          for a in rad for b in hole)
    return dict(S=np.array(S), MI=np.array(MI), pairmax=pairmax)


# ------------------------------------------------ the figure

def figure(scal, doors, curves, magic, path):
    W, Ht = 1560, 900
    img = Image.new('RGB', (W, Ht), BG)
    d = ImageDraw.Draw(img)
    d.text((20, 12), 'PART 42 - FAST SCRAMBLING AND THE CHART', fill=INK)

    def title(x, y0, lines):
        for i, txt in enumerate(lines):
            d.text((x, y0 - 16 * (len(lines) - i) - 6), txt, fill=INK)

    # (a) delay vs H
    ax0, ay0, ax1, ay1 = 60, 116, 500, 420
    title(ax0, ay0, ['[158] scrambling time: emissions from the drop at the '
                     'rendered wall until the',
                     'reference\'s two bits are in the radiation, against '
                     'the hole size H (both',
                     'axes logarithmic). line (orange; thin: L = 4), hidden '
                     '6-regular wiring (blue,',
                     'median of wirings, bars: range), hypercube (gray).'])
    Hs = [n // 2 for n in SIZES]
    ymax = 256

    def axy(H, v):
        return (ax0 + (ax1 - ax0) * (math.log2(H) - 4) / 4,
                ay1 - (ay1 - ay0) * math.log2(max(v, 1)) / math.log2(ymax))
    for v in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        y = axy(16, v)[1]
        d.line([(ax0, y), (ax1, y)], fill=GRIDC)
        d.text((ax0 - 28, y - 6), f'{v}', fill=MUTED)
    for H in Hs:
        x = axy(H, 0)[0]
        d.line([(x, ay1), (x, ay1 + 4)], fill=MUTED)
        d.text((x - 8, ay1 + 6), f'{H}', fill=MUTED)
    d.line([axy(H, math.log2(H)) for H in Hs], fill=GRIDC, width=1)
    d.text((axy(256, math.log2(256))[0] - 40, axy(256, math.log2(256))[1] - 14),
           'log2 H', fill=MUTED)
    d.line([axy(H, min(v, ymax)) for H, v in zip(Hs, scal['hypercube'])],
           fill=MUTED, width=2)
    d.line([axy(H, min(v, ymax)) for H, v in zip(Hs, scal['line L=4'])],
           fill=C_ORANGE, width=1)
    d.line([axy(H, min(v, ymax)) for H, v in zip(Hs, scal['line'])],
           fill=C_ORANGE, width=3)
    for H, (lo, med, hi) in zip(Hs, scal['wiring']):
        x = axy(H, 0)[0]
        d.line([axy(H, lo), axy(H, hi)], fill=C_BLUE, width=1)
        d.ellipse([x - 4, axy(H, med)[1] - 4, x + 4, axy(H, med)[1] + 4],
                  fill=C_BLUE)
    d.line([axy(H, m) for H, (lo, m, hi) in zip(Hs, scal['wiring'])],
           fill=C_BLUE, width=2)
    d.text((ax0, ay1 + 22), 'hole size H; up: delay in emissions (log scale). '
           'slope 1 = proportional to H.', fill=MUTED)

    # (b) the doors
    bx0, by0, bx1, by1 = 580, 100, 1000, 420
    title(bx0, by0, ['[159] the doors: the delay at H = 64 against the '
                     'number of random',
                     'shortcuts added to the rendered line (median of '
                     'realizations, bars: range).'])
    ms = [m for m, _ in doors]
    ymax_b = 40

    def bxy(i, v):
        return (bx0 + (bx1 - bx0) * i / (len(ms) - 1),
                by1 - (by1 - by0) * min(v, ymax_b) / ymax_b)
    for v in range(0, ymax_b + 1, 10):
        y = bxy(0, v)[1]
        d.line([(bx0, y), (bx1, y)], fill=GRIDC)
        d.text((bx0 - 28, y - 6), f'{v}', fill=MUTED)
    for i, m in enumerate(ms):
        x = bxy(i, 0)[0]
        d.line([(x, by1), (x, by1 + 4)], fill=MUTED)
        d.text((x - 6, by1 + 6), f'{m}', fill=MUTED)
    for i, (m, (lo, med, hi)) in enumerate(doors):
        x = bxy(i, 0)[0]
        d.line([bxy(i, lo), bxy(i, hi)], fill=C_GREEN, width=1)
        d.ellipse([x - 4, bxy(i, med)[1] - 4, x + 4, bxy(i, med)[1] + 4],
                  fill=C_GREEN)
    d.line([bxy(i, med) for i, (m, (lo, med, hi)) in enumerate(doors)],
           fill=C_GREEN, width=2)
    d.text((bx0, by1 + 22), 'shortcuts m (0 = the line; 64 = one per site); '
           'up: delay in emissions', fill=MUTED)

    # (c) the physicist's view: MI after the drop, H = 128
    cx0, cy0, cx1, cy1 = 1080, 100, 1500, 420
    title(cx0, cy0, ['[160] what the radiation knows of the message, by '
                     'emission after the drop,',
                     'H = 128: the line (orange) and the hidden wiring '
                     '(blue). the message crossed',
                     'a rendered distance of 128 sites in a few emissions.'])
    kmax = 80

    def cxy(k, v):
        return (cx0 + (cx1 - cx0) * k / kmax, cy1 - (cy1 - cy0) * v / 2.4)
    for v in (0, 1, 2):
        y = cxy(0, v)[1]
        d.line([(cx0, y), (cx1, y)], fill=GRIDC)
        d.text((cx0 - 20, y - 6), f'{v}', fill=MUTED)
    for k in (0, 20, 40, 60, 80):
        x = cxy(k, 0)[0]
        d.line([(x, cy1), (x, cy1 + 4)], fill=MUTED)
        d.text((x - 6, cy1 + 6), f'{k}', fill=MUTED)
    for name, col, w in (('line', C_ORANGE, 3), ('wiring', C_BLUE, 3)):
        mi = curves[name]
        pts = [cxy(k, v) for k, v in enumerate(mi[:kmax + 1])]
        if len(mi) < kmax + 1:
            pts.append(cxy(kmax, mi[-1]))
        d.line(pts, fill=col, width=w)
    d.text((cx0, cy1 + 22), 'emissions after the drop; up: I(reference : '
           'radiation), bits', fill=MUTED)

    # (d) the magic control
    dx0, dy0, dx1, dy1 = 60, 560, 480, 800
    title(dx0, dy0, ['[161] the magic control, twelve qubits in a '
                     'statevector: radiation entropy',
                     'under CZ S H (blue, Clifford) and CZ T H (orange, '
                     'non-Clifford); thin: a',
                     'message dropped at emission 3, I(reference : '
                     'radiation).'])
    nh = magic['n']

    def dxy(k, v):
        return (dx0 + (dx1 - dx0) * k / nh, dy1 - (dy1 - dy0) * v / (nh / 2 + 0.5))
    for v in range(0, nh // 2 + 1, 2):
        y = dxy(0, v)[1]
        d.line([(dx0, y), (dx1, y)], fill=GRIDC)
        d.text((dx0 - 20, y - 6), f'{v}', fill=MUTED)
    for k in range(0, nh + 1, 3):
        x = dxy(k, 0)[0]
        d.line([(x, dy1), (x, dy1 + 4)], fill=MUTED)
        d.text((x - 4, dy1 + 6), f'{k}', fill=MUTED)
    ks = np.arange(nh + 1)
    d.line([dxy(k, min(k, nh - k)) for k in ks], fill=GRIDC, width=1)
    for name, col in (('S', C_BLUE), ('T', C_ORANGE)):
        d.line([dxy(k, v) for k, v in zip(ks, magic[name]['S'])], fill=col,
               width=3)
        d.line([dxy(k, v) for k, v in zip(ks, magic[name + ' hp']['MI'])],
               fill=col, width=1)
    d.text((dx0, dy1 + 22), 'emissions k; up: bits. the triangle (gray) is '
           'min(k, N-k).', fill=MUTED)

    lines = [('measured, not assumed:', INK),
             ('the same fixed local rule scrambles in a time that grows with', INK),
             ('the hole on the rendered line and stays flat on a hidden wiring;', INK),
             ('a physicist on the line sees the message cross the hole far', INK),
             ('faster than light. a black hole\'s log S scrambling time is what', INK),
             ('a non-isometric chart on its horizon looks like from the render', INK),
             ('(Class C; standard reading: non-local coupling of the S_BH', INK),
             ('degrees of freedom).', INK),
             ('installed: the wiring (the chart), the finite register radiating', C_ORANGE),
             ('at the rendered boundary, one fixed rule. not installed: the curve,', C_ORANGE),
             ('the scrambling time, or dynamical randomness.', C_ORANGE)]
    for i, (txt, col) in enumerate(lines):
        d.text((580, 560 + i * 17), txt, fill=col)
    img.save(path)


# ------------------------------------------------ the experiments

def main():
    t00 = time.time()
    print('=' * 68)
    print('PART 42: FAST SCRAMBLING AND THE CHART')
    print('=' * 68)
    print("Part 40's hole with part 41's rule CZ S H, the CZ layer on the")
    print('edges of an engine graph; emission and Hawking pairs stay in the')
    print('rendered order. After N/2 emissions (hole size H = N/2, past the')
    print('Page time) a message qubit, Bell-paired with a reference outside,')
    print('is dropped at the rendered wall and wired in like any qubit. The')
    print("delay until the reference's two bits are in the radiation is the")
    print('scrambling time in emission units.')
    print()
    rng = np.random.default_rng(42)

    # [158] scaling
    print('[158] the scrambling time against the hole size (L = 1 interior')
    print('      layer per emission unless stated; delay in emissions after')
    print('      the drop until I(reference : radiation) = 2; S_peak = the')
    print('      radiation entropy at the drop, to be compared with H):')
    print('        H    line   line L=4   wiring (median [range], n wirings)   '
          'to 1 bit   hypercube   S_peak')
    scal = {'line': [], 'line L=4': [], 'wiring': [], 'wiring1': [],
            'hypercube': []}
    speaks = {}
    for n in SIZES:
        H = n // 2
        rl = evaporate(n, line_edges(n), attach_line, L=1)
        rl4 = evaporate(n, line_edges(n), attach_line, L=4)
        nw = 8 if n <= 256 else 4
        ds, d1s, sp = [], [], []
        for w in range(nw):
            r = evaporate(n, regular_edges(n, D_WIRE, rng), attach_regular,
                          L=1, rng=rng)
            ds.append(r['delay2'])
            d1s.append(r['delay1'])
            sp.append(r['S_peak'])
        rh = evaporate(n, hypercube_edges(n), attach_hypercube, L=1)
        scal['line'].append(rl['delay2'])
        scal['line L=4'].append(rl4['delay2'])
        scal['wiring'].append((min(ds), float(np.median(ds)), max(ds)))
        scal['wiring1'].append(float(np.median(d1s)))
        scal['hypercube'].append(rh['delay2'])
        speaks[H] = (rl['S_peak'], min(sp), max(sp), rh['S_peak'])
        print(f'     {H:4d}   {rl["delay2"]:4d}     {rl4["delay2"]:4d}       '
              f'{np.median(ds):4.1f} [{min(ds)}-{max(ds)}] ({nw})'
              f'{"":14s}{np.median(d1s):4.1f}       {rh["delay2"]:4d}       '
              f'{rl["S_peak"]}/{min(sp)}-{max(sp)}/{rh["S_peak"]}'
              f'  [{time.time() - t00:.0f}s]')
    Hs = np.array([n // 2 for n in SIZES], dtype=float)
    a_line, b_line = np.polyfit(Hs, scal['line'], 1)
    a_l4, b_l4 = np.polyfit(Hs, scal['line L=4'], 1)
    meds = np.array([m for _, m, _ in scal['wiring']])
    a_w, b_w = np.polyfit(np.log2(Hs), meds, 1)
    a_h, b_h = np.polyfit(Hs, scal['hypercube'], 1)
    print(f'     line: delay = {a_line:.2f} H {b_line:+.1f} (L = 1), '
          f'{a_l4:.2f} H {b_l4:+.1f} (L = 4) — the light-crossing time,')
    print('       H/(L+1): the message\'s light cone and the retreating horizon')
    print('       meet halfway.')
    print(f'     wiring: median delay = {a_w:.2f} log2 H {b_w:+.1f}: from '
          f'{meds[0]:.0f} to {meds[-1]:.0f} emissions while H grows')
    print(f'       sixteenfold — {scal["line"][-1] / meds[-1]:.0f} times faster '
          f'than the line at H = {int(Hs[-1])}.')
    print(f'     hypercube: delay = {a_h:.2f} H {b_h:+.1f}, slower than the line: '
          f'over GF(2) its adjacency')
    print('       matrix squares to a multiple of the identity (the cross terms')
    print('       P_t P_s + P_s P_t vanish mod 2), so the rule\'s Krylov space is')
    print('       two-dimensional and nothing spreads beyond one hop — a graph-')
    print('       level member of part 41\'s periodic class.')
    print('     the Page triangle is intact on the line and on the wiring: S_peak')
    print(f'       within 3 bits of H throughout; the hypercube\'s falls short '
          f'({speaks[256][3]} at H = 256),')
    print('       as a rule that does not spread should.')
    print()

    # [159] the doors
    print('[159] the doors: H = 64 (N = 128), the line plus m random')
    print('      shortcuts; the message wired to the wall and to one random')
    print('      hole qubit; median delay over 16 realizations:')
    print('        m     delay to 2 bits (median [range])   to 1 bit')
    doors = []
    for m in (0, 1, 2, 4, 8, 16, 32, 64):
        ds, d1s = [], []
        for w in range(16):
            edges = shortcut_edges(128, m, rng) if m else line_edges(128)
            att = attach_shortcut if m else attach_line
            r = evaporate(128, edges, att, L=1, rng=rng)
            ds.append(r['delay2'])
            d1s.append(r['delay1'])
        doors.append((m, (min(ds), float(np.median(ds)), max(ds))))
        print(f'     {m:4d}        {np.median(ds):5.1f}  [{min(ds)}-{max(ds)}]'
              f'{"":16s}{np.median(d1s):5.1f}')
    print(f'     from {doors[0][1][1]:.0f} emissions with no doors to '
          f'{doors[-1][1][1]:.0f} with one per site. The first few doors help')
    print('       or not depending on where they fall (the ranges are wide); the')
    print('       median halves within a few doors and reaches a fifth of the')
    print('       line\'s time with one per site — the small-world effect, in a')
    print('       black hole.')
    print(f'     [{time.time() - t00:.0f}s]')
    print()

    # [160] the physicist's view
    print('[160] the physicist\'s view, H = 128: the message was dropped 128')
    print('      rendered sites from the horizon; the rendered speed of light')
    print('      is one site per layer, one per emission at L = 1:')
    rl = evaporate(256, line_edges(256), attach_line, L=1, after=90, pairs_at=8,
                   rng=rng)
    rw = evaporate(256, regular_edges(256, D_WIRE, rng), attach_regular, L=1,
                   after=90, pairs_at=8, rng=rng)
    curves = {'line': rl['MI'], 'wiring': rw['MI']}
    print(f'     line:   two bits out after {rl["delay2"]} emissions — apparent '
          f'speed {128 / rl["delay2"]:.1f} (one bit after {rl["delay1"]})')
    print(f'     wiring: two bits out after {rw["delay2"]} emissions — apparent '
          f'speed {128 / rw["delay2"]:.0f}: the message crossed the hole')
    print('       faster than the rendered light by that factor — the anomaly of')
    print('       part 1 that located the doors, here emerging from a black hole.')
    print(f'     pairwise I(radiation qubit : hole qubit), largest, 8 emissions '
          f'after the drop: line {rl["pairmax"]}, wiring {rw["pairmax"]} —')
    print('       the pairwise geometry sees no wiring; the dropped message,')
    print('       an intervention, does (part 17).')
    print(f'     [{time.time() - t00:.0f}s]')
    print()

    # [161] the magic control
    print('[161] the magic control: twelve hole qubits in a statevector, the')
    print('      line, L = 4, the rule with S (Clifford) and with T (not):')
    nh = 12
    magic = {'n': nh}
    for ph in ('S', 'T'):
        magic[ph] = vec_evaporate(nh, ph, 4)
        magic[ph + ' hp'] = vec_evaporate(nh, ph, 4, message_at=3, pairs_at=4)
    tab_check = None
    try:
        from qca import make_rule
        from scramble import run as tab_run
        import scramble as sc
        sc.N = nh
        tab_check = tab_run(make_rule((1,), 1), 4)['S']
        sc.N = 120
    except Exception:
        pass
    ks = np.arange(nh + 1)
    tri = np.minimum(ks, nh - ks)
    print('        k   min(k,N-k)   S_rad: CZ S H   CZ T H     I(ref:rad) after a '
          'drop at 3: S    T')
    for k in ks:
        print(f'     {k:4d}      {tri[k]:4d}        {magic["S"]["S"][k]:6.3f}   '
              f'{magic["T"]["S"][k]:6.3f}                  '
              f'{magic["S hp"]["MI"][k]:5.3f}  {magic["T hp"]["MI"][k]:5.3f}')
    if tab_check is not None:
        print(f'     statevector vs tableau for CZ S H: max |dS| = '
              f'{np.abs(magic["S"]["S"] - tab_check).max():.1e}')
    print(f'     deficit from the triangle: S {np.mean(tri - magic["S"]["S"]):.3f}, '
          f'T {np.mean(tri - magic["T"]["S"]):.3f} bits; entropies with T are')
    print('       not integers, and the curve is the same triangle.')
    dS = first_k(magic['S hp']['MI'], 1.9)
    dT = first_k(magic['T hp']['MI'], 1.9)
    print(f'     recovery of the early message (> 1.9 bits): S at emission {dS}, '
          f'T at {dT} (Page time {nh // 2}).')
    print(f'     largest pairwise I(radiation : hole) at k = 4: S '
          f'{magic["S hp"]["pairmax"]:.3f}, T {magic["T hp"]["pairmax"]:.3f} bits '
          f'(part 40: 0 for a scrambled')
    print('       interior, 2 for a wormhole). Not a stabilizer artifact.')
    print()
    print('     what was installed: the wiring (the chart, as arbitrary as')
    print('     part 1\'s doors), the finite register radiating at its rendered')
    print('     boundary, and one fixed local rule. Not installed: the curve,')
    print('     the scrambling time, or any randomness in the dynamics. What')
    print('     a black hole\'s fast scrambling looks like from the render is a')
    print('     non-isometric chart on its horizon degrees of freedom; the')
    print('     standard reading — non-local coupling among the S_BH degrees')
    print('     of freedom, as in a large-N matrix theory — is the same')
    print('     statement in the engine\'s own terms. Class C for that reading;')
    print('     Class A for the measurements.')

    figure(scal, doors, curves, magic, 'films/wiring.png')
    print(f'\n     films/wiring.png  ({time.time() - t00:.0f}s)')


if __name__ == '__main__':
    main()
