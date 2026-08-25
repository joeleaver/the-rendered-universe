"""Part 40: the Page curve from unitarity and a finite hole, with a
scrambling interior.

Part 39 ended with a diagnosis: the evaporating hole of part 24 stores
information by volume in an integrable medium, so its radiation entropy
is the quasiparticle curve, with the release at the end. A black-hole
Page curve needs a hole whose capacity shrinks as it radiates and whose
interior scrambles. This part builds the smallest engine with both and
asks what the curve, on its own, can and cannot tell about the interior.

The engine is a register of N qubits under Clifford dynamics (the
tableau of part 15), so every entropy is exact for hundreds of qubits:
S(A) = rank over GF(2) of the stabilizer generators restricted to A,
minus |A|. The hole is qubits 0..N-1 (0 the inner wall, N-1 the
horizon), initially |0...0>; the radiation register starts empty. Each
emission: (a) a Hawking pair is created at the horizon (H on the horizon
qubit, CNOT into its inward neighbour); (b) the horizon qubit leaves and
joins the radiation, and no gate touches it again — the hole shrinks by
one qubit per quantum, which is the whole of the capacity assumption;
(c) the remaining hole runs L layers of an interior rule. Three rules,
everything else identical: STATIC (no interior dynamics), TRANSPORT
(each stored partner moves one site inward per layer if the site is
free — the integrable rule; partners pile up at the wall), SCRAMBLING
(a brickwork of uniformly random two-qubit Cliffords). L, the number of
interior layers per emission, is the ratio of the hole's internal clock
to its emission rate; a local rule has a light cone of one site per
layer, and the horizon retreats one site per emission.

  [150] the radiation entropy S_rad(k) after k emissions for the three
        rules, and against L. Transport and scrambling give the same
        curve, the Page triangle min(k, N-k) ln 2, once L exceeds the
        speed of the horizon; at L = 1 transport stores nothing and a
        scrambler a third of a bit per emission. The curve is unitarity
        plus a finite hole; it does not say what the interior does.
  [151] Hayden-Preskill: a message qubit, maximally entangled with a
        reference kept outside, falls in at the horizon, early (before
        the Page time) or late (after it); the mutual information
        between the reference and the radiation is tracked emission by
        emission. Scrambled: the early message comes out at the Page
        time, the late one after the hole's light-crossing time in
        emission units. Transport: at its turn in the pile — last in,
        first out.
  [152] the derived geometry of postulate 2, pairwise: the mutual
        information between single radiation qubits and single interior
        qubits. Transport: one maximal pair per emitted quantum (a
        wormhole per partner). Scrambled: every pairwise value is zero
        while each radiation qubit is fully entangled with the interior
        as a block — the pairwise geometry is blind to a scrambled
        interior, as watching was blind to space in part 17.
  [153] the cut in the engine's causal geometry: the circuit as a
        tensor network (worldline segments as unit-capacity edges,
        two-qubit gates as nodes, initial |0> legs free); the minimal
        cut separating the radiation's final legs from the hole's,
        against the exact entropy. The cut saturates for all three
        rules, and once the radiation outnumbers the hole the minimal
        cut goes around the interior: the island, as a cut in the
        engine's causal geometry rather than a rule installed.
"""
import math
import time
from collections import deque

import numpy as np
from PIL import Image, ImageDraw

from renderware import Tableau, vec_apply1, vec_cnot, GATES1

# validated dark-mode categorical palette (dataviz slots 1-3)
C_BLUE, C_ORANGE, C_GREEN = (57, 135, 229), (217, 89, 38), (25, 158, 112)
INK, MUTED, GRIDC = (195, 194, 183), (122, 122, 130), (38, 38, 44)
BG = (14, 14, 18)

N = 120            # hole qubits: 0 = inner wall, N-1 = horizon
L_HEAD = 16        # interior layers per emission in the headline runs


# ------------------------------------------------ GF(2) linear algebra

def gf2_rank(M):
    """Rank over GF(2) of a uint8 matrix (Gaussian elimination, XOR rows)."""
    M = M.copy()
    rows, cols = M.shape
    r = 0
    for c in range(cols):
        piv = np.nonzero(M[r:, c])[0]
        if not len(piv):
            continue
        p = r + piv[0]
        if p != r:
            M[[r, p]] = M[[p, r]]
        below = np.nonzero(M[r + 1:, c])[0] + r + 1
        if len(below):
            M[below] ^= M[r]
        r += 1
        if r == rows:
            break
    return r


def entropy_bits(tab, A):
    """Entanglement entropy of qubit set A in a pure stabilizer state."""
    A = list(A)
    if not A:
        return 0
    n = tab.n
    M = np.concatenate([tab.x[n:, A], tab.z[n:, A]], axis=1)
    return gf2_rank(M) - len(A)


def mutual_bits(tab, A, B):
    return entropy_bits(tab, A) + entropy_bits(tab, B) - entropy_bits(tab, list(A) + list(B))


# ------------------------------------------------ the two-qubit Clifford group

def _sp4_words():
    """Every element of Sp(4, GF(2)) — the two-qubit Clifford group modulo
    Paulis, which is all that entanglement can see — as a shortest word
    in {H, S, CNOT} on the pair, by breadth-first search."""
    # a Pauli on two qubits is 4 bits: x1 z1 x2 z2; an element is the
    # image of the basis X1, Z1, X2, Z2
    def h(v, q):
        x, z = (v >> (2 * q)) & 1, (v >> (2 * q + 1)) & 1
        v &= ~(3 << (2 * q))
        return v | (z << (2 * q)) | (x << (2 * q + 1))

    def s(v, q):
        x = (v >> (2 * q)) & 1
        return v ^ (x << (2 * q + 1))

    def cnot(v, c, t):
        xc, zt = (v >> (2 * c)) & 1, (v >> (2 * t + 1)) & 1
        return v ^ (xc << (2 * t)) ^ (zt << (2 * c + 1))

    gens = [(('h', 0), lambda v: h(v, 0)), (('h', 1), lambda v: h(v, 1)),
            (('s', 0), lambda v: s(v, 0)), (('s', 1), lambda v: s(v, 1)),
            (('cnot', 0, 1), lambda v: cnot(v, 0, 1)),
            (('cnot', 1, 0), lambda v: cnot(v, 1, 0))]
    ident = (1, 2, 4, 8)
    words = {ident: []}
    queue = deque([ident])
    while queue:
        el = queue.popleft()
        for g, f in gens:
            nxt = tuple(f(v) for v in el)
            if nxt not in words:
                words[nxt] = words[el] + [g]
                queue.append(nxt)
    assert len(words) == 720, len(words)
    return list(words.values())


WORDS = _sp4_words()


# ------------------------------------------------ the hole

class Hole:
    """A finite register that radiates from its boundary, with its circuit
    recorded as a causal network (two-qubit gates as nodes, worldline
    segments as unit-capacity edges)."""

    def __init__(self, n_extra=2):
        self.tab = Tableau(N + n_extra)
        self.hole = list(range(N))       # wall ... horizon
        self.rad = []
        self.stored = set()              # hole positions holding a partner
        self.last = {}                   # qubit -> last node on its worldline
        self.arcs = []                   # (node, node) worldline segments
        self.n_nodes = 0

    def _node(self, a, b):
        u = self.n_nodes
        self.n_nodes += 1
        for q in (a, b):
            if q in self.last:
                self.arcs.append((self.last[q], u))
            self.last[q] = u

    def swap(self, a, b):
        t = self.tab
        t.cnot(a, b)
        t.cnot(b, a)
        t.cnot(a, b)
        self._node(a, b)

    def clifford2(self, a, b, word):
        t, qs = self.tab, (a, b)
        for g in word:
            if g[0] == 'h':
                t.h(qs[g[1]])
            elif g[0] == 's':
                t.s(qs[g[1]])
            else:
                t.cnot(qs[g[1]], qs[g[2]])
        self._node(a, b)

    def pair(self):
        """Hawking pair at the horizon: H on the horizon qubit, CNOT into
        its inward neighbour (a Bell pair when both are in |0>)."""
        h, m = self.hole[-1], self.hole[-2]
        self.tab.h(h)
        self.tab.cnot(h, m)
        self._node(h, m)
        self.stored.add(len(self.hole) - 2)

    def emit(self):
        q = self.hole.pop()
        self.rad.append(q)
        self.stored.discard(len(self.hole))

    def transport_layer(self):
        for p in sorted(self.stored):
            if p > 0 and (p - 1) not in self.stored:
                self.swap(self.hole[p], self.hole[p - 1])
                self.stored.remove(p)
                self.stored.add(p - 1)

    def scramble_layer(self, parity, rng):
        n = len(self.hole)
        idx = rng.integers(len(WORDS), size=n // 2 + 1)
        for j, p in enumerate(range(parity, n - 1, 2)):
            self.clifford2(self.hole[p], self.hole[p + 1], WORDS[idx[j]])

    def min_cut(self, bound):
        """Minimal cut (bits) separating the radiation's final legs from
        the hole's in the recorded network, by max-flow (Dinic). `bound`
        is the smaller of the two trivial cuts; the flow stops there."""
        src, snk = self.n_nodes, self.n_nodes + 1
        n = self.n_nodes + 2
        adj = [[] for _ in range(n)]
        to, cap = [], []

        def add(u, v, c, rc):
            adj[u].append(len(to))
            to.append(v)
            cap.append(c)
            adj[v].append(len(to))
            to.append(u)
            cap.append(rc)
        for u, v in self.arcs:
            add(u, v, 1, 1)
        for q in self.rad:
            if q in self.last:
                add(src, self.last[q], 1, 0)
        for q in self.hole:
            if q in self.last:
                add(self.last[q], snk, 1, 0)
        flow = 0
        while flow < bound:
            level = [-1] * n
            level[src] = 0
            queue = deque([src])
            while queue:
                u = queue.popleft()
                for e in adj[u]:
                    v = to[e]
                    if cap[e] > 0 and level[v] < 0:
                        level[v] = level[u] + 1
                        queue.append(v)
            if level[snk] < 0:
                break
            it = [0] * n
            while flow < bound:
                path, u = [], src
                while u != snk:
                    found = False
                    while it[u] < len(adj[u]):
                        e = adj[u][it[u]]
                        v = to[e]
                        if cap[e] > 0 and level[v] == level[u] + 1:
                            path.append(e)
                            u = v
                            found = True
                            break
                        it[u] += 1
                    if not found:
                        if u == src:
                            break
                        level[u] = -1
                        e = path.pop()
                        u = to[e ^ 1]
                        it[u] += 1
                if u != snk:
                    break
                for e in path:
                    cap[e] -= 1
                    cap[e ^ 1] += 1
                flow += 1
        return flow


def run(rule, L, seed=0, message_at=None, pairs_at=None, cut_at=()):
    """Evaporate one hole. Returns S_rad(k) in bits after k emissions,
    and optionally MI(reference : radiation)(k), a pairwise MI map at
    one snapshot, and minimal cuts at chosen snapshots. `rule` is
    'static', 'transport', 'scramble', or a callable rule(H, layer)
    applying one interior layer (part 41's automata)."""
    rng = np.random.default_rng(seed)
    H = Hole()
    M, R0 = N, N + 1
    if message_at is not None:
        H.tab.h(R0)
        H.tab.cnot(R0, M)
    S, MI, cuts, pairs = [0], [0], {}, None
    k, parity = 0, 0
    while H.hole:
        if len(H.hole) >= 2:
            H.pair()
        H.emit()
        k += 1
        if message_at is not None and k == message_at:
            H.hole.append(M)
            H.stored.add(len(H.hole) - 1)
        for layer in range(L):
            if rule == 'transport':
                H.transport_layer()
            elif rule == 'scramble':
                H.scramble_layer(parity, rng)
                parity ^= 1
            elif callable(rule):
                rule(H, layer)
        S.append(entropy_bits(H.tab, H.rad))
        if message_at is not None:
            MI.append(mutual_bits(H.tab, [R0], H.rad))
        if k == pairs_at:
            rad, hole = list(H.rad), list(H.hole)
            s_r = [entropy_bits(H.tab, [q]) for q in rad]
            s_h = [entropy_bits(H.tab, [q]) for q in hole]
            m = np.zeros((len(rad), len(hole)))
            for i, qr in enumerate(rad):
                for j, qh in enumerate(hole):
                    m[i, j] = s_r[i] + s_h[j] - entropy_bits(H.tab, [qr, qh])
            block = [mutual_bits(H.tab, [q], hole) for q in rad]
            pairs = dict(map=m, block=np.array(block), k=k)
        if k in cut_at:
            cuts[k] = H.min_cut(min(len(H.rad), len(H.hole)))
    return dict(S=np.array(S), MI=np.array(MI), pairs=pairs, cuts=cuts,
                nodes=H.n_nodes)


# ------------------------------------------------ import-time validation

def _validate():
    """Rank entropies must agree with statevector entropies on random
    Clifford circuits, or we refuse to run."""
    rng = np.random.default_rng(7)
    n = 5
    for trial in range(20):
        tab = Tableau(n)
        psi = np.zeros(2 ** n, dtype=complex)
        psi[0] = 1.0
        for _ in range(6):
            a, b = rng.choice(n, 2, replace=False)
            for g in WORDS[rng.integers(len(WORDS))]:
                if g[0] == 'h':
                    tab.h((a, b)[g[1]])
                    psi = vec_apply1(psi, GATES1['H'], (a, b)[g[1]], n)
                elif g[0] == 's':
                    tab.s((a, b)[g[1]])
                    psi = vec_apply1(psi, GATES1['S'], (a, b)[g[1]], n)
                else:
                    c, t = (a, b)[g[1]], (a, b)[g[2]]
                    tab.cnot(c, t)
                    psi = vec_cnot(psi, c, t, n)
        A = sorted(rng.choice(n, rng.integers(1, n), replace=False).tolist())
        T = psi.reshape([2] * n)
        axes = [n - 1 - q for q in A] + [n - 1 - q for q in range(n) if q not in A]
        T = np.transpose(T, axes).reshape(2 ** len(A), -1)
        lam = np.linalg.svd(T, compute_uv=False) ** 2
        lam = lam[lam > 1e-12]
        s_vec = float(-(lam * np.log2(lam)).sum())
        s_tab = entropy_bits(tab, A)
        assert abs(s_vec - s_tab) < 1e-6, (s_vec, s_tab)


_validate()


# ------------------------------------------------ the figure

def figure(cur, hp, maps, cuts, path):
    W, Ht = 1560, 940
    img = Image.new('RGB', (W, Ht), BG)
    d = ImageDraw.Draw(img)
    d.text((20, 12), 'PART 40 - THE PAGE CURVE FROM UNITARITY AND A FINITE '
           'HOLE, WITH A SCRAMBLING INTERIOR', fill=INK)
    ks = np.arange(N + 1)
    COL = {'static': MUTED, 'transport': C_GREEN, 'scramble': C_BLUE}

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

    # (a) the curves
    ax0, ay0, ax1, ay1 = 60, 100, 520, 420
    title(ax0, ay0, ['[150] radiation entropy after k emissions, three '
                     'interior rules',
                     f'(L = {L_HEAD} interior layers per emission): '
                     'transport (green, wide) and',
                     'scrambling (blue) coincide; static (gray); scrambling '
                     'at L = 1 (dotted).'])
    frame(ax0, ay0, ax1, ay1, 64, 16)

    def axy(kk, v):
        return (ax0 + (ax1 - ax0) * kk / N, ay1 - (ay1 - ay0) * v / 64)
    d.line([axy(kk, v) for kk, v in zip(ks, cur['transport'])],
           fill=C_GREEN, width=5)
    d.line([axy(kk, v) for kk, v in zip(ks, cur['scramble'])],
           fill=C_BLUE, width=2)
    d.line([axy(kk, v) for kk, v in zip(ks, cur['static'])],
           fill=MUTED, width=2)
    for kk in range(0, N, 3):
        d.line([axy(kk, cur['scramble L=1'][kk]),
                axy(kk + 1, cur['scramble L=1'][kk + 1])], fill=C_BLUE, width=1)
    d.text((ax0, ay1 + 22), 'emissions k; up: S_rad in bits. the triangle '
           'min(k, N-k) is unitarity plus a finite hole.', fill=MUTED)

    # (b) Hayden-Preskill
    bx0, by0, bx1, by1 = 600, 100, 1060, 420
    title(bx0, by0, ['[151] Hayden-Preskill: a message falls in at k0 = 30 '
                     '(solid) or',
                     'k0 = 90 (thin); mutual information of its reference '
                     'with the',
                     'radiation. scrambled: out at the Page time; transport: '
                     'at its turn.'])
    frame(bx0, by0, bx1, by1, 2.5, 1)

    def bxy(kk, v):
        return (bx0 + (bx1 - bx0) * kk / N, by1 - (by1 - by0) * v / 2.5)
    for (rule, k0), MI in hp.items():
        w = 3 if k0 == 30 else 1
        off = {'static': 0.0, 'transport': 0.05, 'scramble': -0.05}[rule]
        pts = [bxy(kk, v + off) for kk, v in zip(ks, MI[:N + 1])]
        d.line(pts, fill=COL[rule], width=w)
    for k0 in (30, 90):
        x = bx0 + (bx1 - bx0) * k0 / N
        d.line([(x, by0), (x, by1)], fill=(60, 60, 68))
        d.text((x + 4, by0 + 2), f'in at {k0}', fill=MUTED)
    x = bx0 + (bx1 - bx0) * 60 / N
    d.line([(x, by0), (x, by1)], fill=C_ORANGE)
    d.text((x + 4, by0 + 14), 'Page time', fill=C_ORANGE)
    d.text((bx0, by1 + 22), 'emissions k; up: I(reference : radiation) in '
           'bits (curves offset by 0.05 for visibility)', fill=MUTED)

    # (c) the pairwise maps
    cx0, cy0 = 60, 550
    title(cx0, cy0, ['[152] the pairwise geometry at k = 40: mutual '
                     'information between each radiation qubit',
                     '(rows, in emission order) and each interior qubit '
                     '(columns, wall to horizon). transport: one',
                     'maximal pair per quantum; scrambled: nothing, while '
                     'every radiation qubit has 2 bits with the block.'])
    sc = 4
    for i, rule in enumerate(('transport', 'scramble')):
        m = maps[rule]['map']
        ox = cx0 + i * (m.shape[1] * sc + 60)
        d.rectangle([ox - 1, cy0 - 1, ox + m.shape[1] * sc, cy0 + m.shape[0] * sc],
                    outline=GRIDC)
        for r in range(m.shape[0]):
            for c in range(m.shape[1]):
                v = m[r, c] / 2.0
                if v > 0:
                    col = tuple(int(BG[t] + (COL[rule][t] - BG[t]) * v)
                                for t in range(3))
                    d.rectangle([ox + c * sc, cy0 + r * sc, ox + c * sc + sc - 1,
                                 cy0 + r * sc + sc - 1], fill=col)
        blk = maps[rule]['block']
        d.text((ox, cy0 + m.shape[0] * sc + 8),
               f'{rule}: {int((m >= 2).sum())} pairs at 2 bits, largest '
               f'pairwise {m.max():.0f}; block I(r_i : interior) = '
               f'{blk.mean():.2f} bits', fill=COL[rule])
    d.text((cx0, cy0 + maps['transport']['map'].shape[0] * sc + 26),
           'the derived geometry of postulate 2, read pairwise, sees the '
           'integrable interior and is blind to the scrambled one.', fill=MUTED)

    # (d) the cut
    dx0, dy0, dx1, dy1 = 900, 550, 1200, 870
    title(dx0, dy0, ['[153] the minimal cut in the circuit\'s causal network',
                     '(circles) against the exact entropy (lines): saturated by',
                     'all three rules; not by the starved scrambler at L = 1.'])
    frame(dx0, dy0, dx1, dy1, 64, 16)

    def dxy(kk, v):
        return (dx0 + (dx1 - dx0) * kk / N, dy1 - (dy1 - dy0) * v / 64)
    for name, col, w in (('transport', C_GREEN, 5), ('scramble', C_BLUE, 2),
                         ('static', MUTED, 2)):
        d.line([dxy(kk, v) for kk, v in zip(ks, cur[name])], fill=col, width=w)
    for kk in range(0, N, 3):
        d.line([dxy(kk, cur['scramble L=1'][kk]),
                dxy(kk + 1, cur['scramble L=1'][kk + 1])], fill=C_BLUE, width=1)
    for name, col in (('transport', C_GREEN), ('scramble', C_BLUE),
                      ('static', MUTED), ('scramble L=1', C_BLUE)):
        for kk, v in cuts[name].items():
            px, py = dxy(kk, v)
            d.ellipse([px - 4, py - 4, px + 4, py + 4], outline=col, width=2)
    x = dx0 + (dx1 - dx0) * 60 / N
    d.line([(x, dy0), (x, dy1)], fill=C_ORANGE)
    d.text((dx0 + 6, dy0 + 4), 'right of the line (k > N/2)', fill=C_ORANGE)
    d.text((dx0 + 6, dy0 + 16), 'the cut goes around the', fill=C_ORANGE)
    d.text((dx0 + 6, dy0 + 28), 'interior: the island', fill=C_ORANGE)
    d.text((dx0, dy1 + 22), 'emissions k; up: bits. left of N/2 the cut is the',
           fill=MUTED)
    d.text((dx0, dy1 + 36), 'radiation\'s legs, right of it the hole\'s.',
           fill=MUTED)

    lines = [('measured, not assumed:', INK),
             ('the curve is the same for an integrable', INK),
             ('and a scrambling interior; only the', INK),
             ('recovery time of a message, the', INK),
             ('pairwise geometry, and the cut tell', INK),
             ('them apart.', INK),
             ('installed: a finite register that', C_ORANGE),
             ('radiates from its boundary, and a', C_ORANGE),
             ('local interior rule. not installed:', C_ORANGE),
             ('the curve, any schedule, or the', C_ORANGE),
             ('island rule.', C_ORANGE)]
    for i, (txt, col) in enumerate(lines):
        d.text((1250, 560 + i * 17), txt, fill=col)
    img.save(path)


# ------------------------------------------------ the experiments

def first_k(MI, level):
    hit = np.nonzero(MI >= level)[0]
    return int(hit[0]) if len(hit) else -1


def main():
    t00 = time.time()
    print('=' * 68)
    print('PART 40: THE PAGE CURVE FROM UNITARITY AND A FINITE HOLE,')
    print('         WITH A SCRAMBLING INTERIOR')
    print('     (validated at import: rank entropies vs statevectors)')
    print('=' * 68)
    print(f'A register of N = {N} qubits; the hole is qubits 0..{N - 1}')
    print('(0 the inner wall, N-1 the horizon), initially |0...0>. Each')
    print('emission: a Hawking pair at the horizon (H, CNOT inward), the')
    print('horizon qubit leaves for the radiation register, and the hole')
    print('runs L layers of its interior rule. Every entropy is exact:')
    print('S(A) = rank_GF(2)(stabilizers on A) - |A|. Two-qubit Cliffords')
    print(f'are drawn uniformly from Sp(4,2) ({len(WORDS)} elements, words of')
    print(f'at most {max(len(w) for w in WORDS)} gates).')
    print()

    ks = np.arange(N + 1)
    page = np.minimum(ks, N - ks)

    # [150] the curves
    print('[150] the radiation entropy S_rad(k), in bits, three rules,')
    print(f'      L = {L_HEAD} interior layers per emission:')
    cur = {'static': run('static', 1)['S'],
           'transport': run('transport', L_HEAD)['S'],
           'scramble': run('scramble', L_HEAD)['S'],
           'scramble L=1': run('scramble', 1)['S']}
    print('        k    static  transport  scrambled   min(k, N-k)')
    for kk in (0, 10, 20, 30, 40, 50, 55, 60, 65, 70, 80, 90, 100, 110, 120):
        print(f'     {kk:4d}   {cur["static"][kk]:5d}    {cur["transport"][kk]:5d}'
              f'      {cur["scramble"][kk]:5d}       {page[kk]:5d}')
    defs = []
    for seed in range(6):
        S = run('scramble', L_HEAD, seed=seed)['S']
        defs.append(((page - S).mean(), (page - S).max()))
    print(f'     transport: |S - min(k, N-k)| = {np.abs(cur["transport"] - page).max()} '
          f'at every k. scrambled, six seeds:')
    print(f'       mean deficit {np.mean([x[0] for x in defs]):.2f} bits from the '
          f'triangle, largest {np.mean([x[1] for x in defs]):.1f} bits (a')
    print('       random stabilizer state sits within a bit of Page\'s value).')
    print('       static: 1 bit, flat — the partner sits at the horizon and')
    print('       leaves with the next quantum.')
    print('     The two interiors that store give the same curve.')
    print()
    print('     against L (layers of the interior rule per emission; the')
    print('     horizon retreats one site per emission, a local rule spreads')
    print('     one site per layer):')
    print('        L    transport: S_max  deficit   scrambled: S_max  deficit')
    for L in (1, 2, 4, 8, 16, 32):
        St = run('transport', L)['S']
        Ss = run('scramble', L)['S']
        print(f'     {L:4d}         {St.max():5d}   {(page - St).mean():6.2f}'
              f'            {Ss.max():5d}   {(page - Ss).mean():6.2f}')
    print('     at L = 1 transport stores nothing (the partner is always the')
    print('     next quantum out) and the scrambler stores about a third of a')
    print('     bit per emission, in a curve that peaks late; storage needs the')
    print('     interior to move information faster than the horizon retreats.')
    print(f'     [{time.time() - t00:.0f}s]')
    print()

    # [151] Hayden-Preskill
    print('[151] Hayden-Preskill: a message qubit, maximally entangled with a')
    print('      reference kept outside, falls in at the horizon after k0')
    print('      emissions; I(reference : radiation) in bits, by emission:')
    hp = {}
    for rule in ('static', 'transport', 'scramble'):
        for k0 in (30, 90):
            L = 1 if rule == 'static' else L_HEAD
            hp[(rule, k0)] = run(rule, L, message_at=k0)['MI']
    print('        rule        k0   first I >= 1   I = 2 (recovered)')
    for (rule, k0), MI in hp.items():
        print(f'     {rule:10s}  {k0:4d}      {first_k(MI, 1):4d}          '
              f'{first_k(MI, 2):4d}')
    rec = {k0: [first_k(run('scramble', L_HEAD, seed=s, message_at=k0)['MI'], 2)
                for s in range(5)] for k0 in (30, 90)}
    print(f'     scrambled, five seeds: the early message (k0 = 30) is')
    print(f'       recovered at k = {np.mean(rec[30]):.1f} +/- '
          f'{np.std(rec[30]):.1f} — the Page time, N/2 = {N // 2}; the late')
    print(f'       message (k0 = 90) at k = {np.mean(rec[90]):.1f} +/- '
          f'{np.std(rec[90]):.1f}, i.e. {np.mean(rec[90]) - 90:.1f} emissions after')
    print(f'       it fell in (the hole\'s light-crossing time, {N - 90} sites at')
    print(f'       L = {L_HEAD} sites per emission, is about 2 emissions).')
    print(f'     transport: the early message comes out at k = '
          f'{first_k(hp[("transport", 30)], 2)} = N - k0 + 1, its turn')
    print('       in the pile (last in, first out); the late one at once, as it')
    print('       sits on top of a full pile. static: at once, always.')
    print(f'     [{time.time() - t00:.0f}s]')
    print()

    # [152] the pairwise geometry
    print('[152] the derived geometry of postulate 2, pairwise: I(r_i : h_j)')
    print('      between single radiation and single interior qubits at k = 40')
    print('      (40 radiation qubits, 80 in the hole):')
    maps = {}
    for rule in ('static', 'transport', 'scramble'):
        L = 1 if rule == 'static' else L_HEAD
        maps[rule] = run(rule, L, pairs_at=40)['pairs']
        m, blk = maps[rule]['map'], maps[rule]['block']
        print(f'     {rule:10s}  pairs at 2 bits {int((m >= 2).sum()):3d}, '
              f'at >= 1 bit {int((m >= 1).sum()):3d}, largest {m.max():.0f}; '
              f'I(r_i : interior as a block) = {blk.mean():.2f} '
              f'(min {blk.min():.0f})')
    ii, jj = np.nonzero(maps['transport']['map'] >= 2)
    print(f'     transport: radiation qubit i is paired with interior slot '
          f'{jj[0]}, {jj[1]}, {jj[2]}, ... for i = 0, 1, 2, ...')
    print('       — a wormhole per partner, at distance -log I = -log(2 ln 2)')
    print('       in the derived geometry. scrambled: not one pair carries a')
    print('       bit, while every radiation qubit is fully entangled with the')
    print('       interior as a whole: the correlations are multipartite, and')
    print('       the pairwise geometry sees nothing. As in part 17, where')
    print('       watching gave no map and intervening did: [153] asks the')
    print('       engine\'s causal geometry instead.')
    print(f'     [{time.time() - t00:.0f}s]')
    print()

    # [153] the cut
    print('[153] the cut: the circuit as a tensor network (worldline segments')
    print('      as edges of capacity 1 bit, two-qubit gates as nodes, initial')
    print('      |0> legs free); the minimal cut separating the radiation\'s')
    print('      final legs from the hole\'s, by max-flow, against the exact')
    print('      entropy:')
    cut_at = (10, 20, 30, 40, 50, 55, 58, 60, 62, 65, 70, 80, 90, 100, 110)
    cuts, nodes = {}, {}
    for name, rule, L in (('static', 'static', 1),
                          ('transport', 'transport', L_HEAD),
                          ('scramble', 'scramble', L_HEAD),
                          ('scramble L=1', 'scramble', 1)):
        r = run(rule, L, cut_at=cut_at)
        cuts[name], nodes[name] = r['cuts'], r['nodes']
    print('        k    |rad| |hole|   static      transport    scrambled    '
          'scrambled L=1')
    print('                            cut  S       cut  S       cut  S       '
          'cut  S')
    for kk in cut_at:
        row = f'     {kk:4d}    {kk:3d}   {N - kk:3d}   '
        for name in ('static', 'transport', 'scramble', 'scramble L=1'):
            row += f'  {cuts[name][kk]:3d} {cur[name][kk]:3d}    '
        print(row)
    sat = {name: max(abs(cuts[name][kk] - cur[name][kk]) for kk in cut_at)
           for name in cuts}
    gap = max(cuts['scramble L=1'][kk] - cur['scramble L=1'][kk] for kk in cut_at)
    print(f'     networks of {nodes["static"]}, {nodes["transport"]}, '
          f'{nodes["scramble"]}, {nodes["scramble L=1"]} nodes. cut - S at most')
    print(f'       {sat["static"]} (static), {sat["transport"]} (transport), '
          f'{sat["scramble"]} (scrambled) bits; the starved scrambler')
    print(f'       at L = 1 leaves a gap of up to {gap} bits: the cut is a bound, '
          'and a')
    print('       random network saturates it only with enough randomness per')
    print('       bond.')
    print('     For k < N/2 the minimal cut is the radiation\'s own legs (cost')
    print('     |rad|); for k > N/2 it is the cut around the interior (cost')
    print('     |hole|): the radiation\'s entanglement wedge contains the')
    print('     interior. That is the island, as a minimal cut in the engine\'s')
    print('     causal geometry. In the static rule the flow finds a bulk cut')
    print('     of one bit — the single entangled bond at the horizon.')
    print()
    print('     what was installed: a finite register that radiates from its')
    print('     boundary one qubit per quantum, and a local interior rule. Not')
    print('     installed: the curve, any schedule, or the island rule. The')
    print('     curve is Page\'s theorem — unitarity and a hole whose capacity')
    print('     shrinks as it radiates — and it is the same for a transport')
    print('     interior and a scrambling one; the interior is read off the')
    print('     recovery time of a message, the pairwise geometry, and the cut.')
    print('     A hole built from the derived geometry itself — a horizon of')
    print('     part 37\'s thermal chain, evaporating with interacting matter —')
    print('     remains out of reach: it needs exact entropies of interacting')
    print('     matter at the size of the evaporating region.')

    figure(cur, hp, maps, cuts, 'films/scramble.png')
    print(f'\n     films/scramble.png  ({time.time() - t00:.0f}s)')


if __name__ == '__main__':
    main()
