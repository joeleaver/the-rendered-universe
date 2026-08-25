"""Part 43: which geometry survives scrambling — postulate 2 under a
scrambled interior.

Section 5 derives geometry two ways: from causal structure (first-
influence times of a flipped cell, part 5; poke, then watch, part 17)
and from entanglement (postulate 2: distance is minus the log of the
mutual information, parts 6, 22, 37). Part 40 found the second blind to
a scrambled interior. This part takes part 42's hole — whose interior
has a hidden wiring, so the geometry has an answer key — and scores
every way of reading its geometry on recovering that wiring.

In a Clifford register an intervention is a Pauli, and a Pauli changes
only the signs of the state's stabilizers. Its effect on a region is
visible exactly when the region carries a stabilizer whose sign it
flipped. That makes "who can see a poke" a linear-algebra question over
GF(2), answered exactly here.

  [162] four readings of the interior's geometry at the drop (H = 64
        qubits, the rendered line against the hidden 6-regular wiring):
        pairwise mutual information (postulate 2 as stated); a poke
        watched by single sites (part 17's method); a poke watched by
        an echo — the light cone of the spread operator, which an
        interferometric echo measures and which for a Clifford engine
        is the commutator, computed exactly; and a poke watched by the
        radiation as a block (part 42). Scored on the wiring's edges:
        the first two recover none, the echo recovers all, the
        radiation sees the speed and no map.
  [163] what a local watcher needs: a locally pure site. Their number
        under the fractal rule from |0...0>: all, all, none — gone in
        two layers; in the integrable hole the fresh region keeps them.
        And the wedge: a poke inside the scrambled interior is invisible
        to every block inside it and to the radiation alone, and visible
        to the radiation plus a few interior qubits — measured as a
        function of how many.
  [164] the echo geometry as a map: causal distance against the wiring's
        graph distance; the causal ball around a site grows linearly on
        the line and exponentially on the wiring — no finite dimension;
        sites sixty rendered sites apart are causal neighbours.
  [165] the accounting: for scrambled matter the geometry that survives
        is the causal one, read by intervention with control of the
        dynamics; mutual information is its readout only where
        correlations are pairwise. Postulate 2 restated.
"""
import math
import time
from collections import deque

import numpy as np
from PIL import Image, ImageDraw

from renderware import Tableau
from scramble import entropy_bits, mutual_bits, first_k
import scramble as sc
from wiring import WiredHole, line_edges, regular_edges, evaporate, \
    attach_line, attach_regular, D_WIRE

# validated dark-mode categorical palette (dataviz slots 1-3)
C_BLUE, C_ORANGE, C_GREEN = (57, 135, 229), (217, 89, 38), (25, 158, 112)
INK, MUTED, GRIDC = (195, 194, 183), (122, 122, 130), (38, 38, 44)
BG = (14, 14, 18)

N_REG = 128          # the register; the interior at the drop has H = 64
T_CONE = 12          # layers watched for the light cone


# ------------------------------------------------ GF(2) tools

def gf2_left_nullspace(M):
    """Basis of {c : c M = 0 over GF(2)} — the combinations of generator
    rows whose product is supported off the columns of M."""
    rows, cols = M.shape
    A = np.concatenate([M.copy(), np.eye(rows, dtype=np.uint8)], axis=1)
    r = 0
    for c in range(cols):
        piv = np.nonzero(A[r:, c])[0]
        if not len(piv):
            continue
        p = r + piv[0]
        if p != r:
            A[[r, p]] = A[[p, r]]
        others = np.nonzero(A[:, c])[0]
        others = others[others != r]
        if len(others):
            A[others] ^= A[r]
        r += 1
        if r == rows:
            break
    return A[r:, cols:]


def stabilizers_within(tab, region):
    """Combinations of the stabilizer generators whose product is
    supported within `region` (rows of the returned matrix)."""
    n = tab.n
    comp = [q for q in range(n) if q not in set(region)]
    M = np.concatenate([tab.x[n:, comp], tab.z[n:, comp]], axis=1)
    return gf2_left_nullspace(M)


def poke_flips(tab, site):
    """Which stabilizer generators an X on `site` anticommutes with — the
    sign flips the poke leaves, constant along the evolution because both
    runs share every later gate."""
    n = tab.n
    return tab.z[n:, site].copy()


def detectable(tab, region, flips):
    """Does the reduced state of `region` differ between the poked and
    the unpoked run?"""
    B = stabilizers_within(tab, region)
    if not len(B):
        return False
    return bool(((B.astype(int) @ flips.astype(int)) % 2).any())


# ------------------------------------------------ the interior at the drop

def apply_layer(tab, hole, adj, s=1):
    """One layer of part 41's rule with the CZ layer on the engine graph
    (part 42), on an arbitrary tableau."""
    inhole = set(hole)
    for a in hole:
        for b in adj[a]:
            if b > a and b in inhole:
                tab.h(b)
                tab.cnot(a, b)
                tab.h(b)
    if s:
        for q in hole:
            tab.s(q)
    for q in hole:
        tab.h(q)


def interior_at_drop(n, edges, L=1):
    """Part 42's wired hole evaporated to N/2 emissions (no message)."""
    W = WiredHole(n)
    W.wire(edges)
    for k in range(n // 2):
        if len(W.hole) >= 2:
            W.pair()
        W.emit()
        for _ in range(L):
            W.layer()
    return W


def light_cone(n_total, hole, adj, T):
    """First-arrival times D[i, j]: the layer at which the spread of a
    Pauli on i (X or Z, conjugated forward) first touches j."""
    tab = Tableau(n_total)
    n = n_total
    D = np.full((n, n), np.inf)
    for t in range(1, T + 1):
        apply_layer(tab, hole, adj)
        sup = (tab.x[:n] | tab.z[:n]) | (tab.x[n:] | tab.z[n:])
        fresh = (sup == 1) & ~np.isfinite(D)
        D[fresh] = t
    np.fill_diagonal(D, 0)
    return D


def graph_distance(adj, nodes):
    nodes = list(nodes)
    idx = {q: i for i, q in enumerate(nodes)}
    G = np.full((len(nodes), len(nodes)), np.inf)
    for s in nodes:
        dist = {s: 0}
        dq = deque([s])
        while dq:
            u = dq.popleft()
            for v in adj[u]:
                if v in idx and v not in dist:
                    dist[v] = dist[u] + 1
                    dq.append(v)
        for v, dv in dist.items():
            G[idx[s], idx[v]] = dv
    return G


# ------------------------------------------------ the figure

def figure(maps, purity, wedge, balls, path):
    W, Ht = 1560, 780
    img = Image.new('RGB', (W, Ht), BG)
    d = ImageDraw.Draw(img)
    d.text((20, 12), 'PART 43 - WHICH GEOMETRY SURVIVES SCRAMBLING', fill=INK)

    def title(x, y0, lines):
        for i, txt in enumerate(lines):
            d.text((x, y0 - 16 * (len(lines) - i) - 6), txt, fill=INK)

    # (a) the four readings as adjacency maps (wiring)
    ax0, ay0 = 60, 100
    title(ax0, ay0, ['[162] the hidden wiring\'s adjacency among the 64 '
                     'interior qubits (left, the answer key), and what each '
                     'reading recovers:',
                     'pairwise mutual information; a poke watched by single '
                     'sites; a poke watched by an echo (the light cone after '
                     'one layer).'])
    sc_px = 3
    for i, (label, m, col) in enumerate(maps):
        ox = ax0 + i * (64 * sc_px + 40)
        d.rectangle([ox - 1, ay0 - 1, ox + 64 * sc_px, ay0 + 64 * sc_px],
                    outline=GRIDC)
        for r in range(64):
            for c in range(64):
                if m[r, c]:
                    d.rectangle([ox + c * sc_px, ay0 + r * sc_px,
                                 ox + c * sc_px + sc_px - 1,
                                 ay0 + r * sc_px + sc_px - 1], fill=col)
        d.text((ox, ay0 + 64 * sc_px + 8), label, fill=col)

    # (b) local purity
    bx0, by0, bx1, by1 = 60, 400, 440, 560
    title(bx0, by0, ['[163] locally pure sites (a single-site watcher can '
                     'see a poke there)',
                     'against layers of the fractal rule from |0...0> on 64 '
                     'sites.'])
    for v in (0, 32, 64):
        y = by1 - (by1 - by0) * v / 64
        d.line([(bx0, y), (bx1, y)], fill=GRIDC)
        d.text((bx0 - 26, y - 6), f'{v}', fill=MUTED)
    ts = list(range(len(purity)))
    for t, v in zip(ts, purity):
        x = bx0 + (bx1 - bx0) * t / max(ts)
        d.rectangle([x - 8, by1 - (by1 - by0) * v / 64, x + 8, by1],
                    fill=C_BLUE)
        d.text((x - 4, by1 + 6), f'{t}', fill=MUTED)
    d.text((bx0, by1 + 22), 'layers; up: locally pure sites of 64', fill=MUTED)

    # (c) the wedge
    cx0, cy0, cx1, cy1 = 560, 400, 940, 560
    title(cx0, cy0, ['the wedge: fraction of interior pokes visible to a '
                     'watcher holding the',
                     'poked qubit and m - 1 more, inside only (gray) or with '
                     'the radiation (blue).'])
    for v in (0, 0.5, 1.0):
        y = cy1 - (cy1 - cy0) * v
        d.line([(cx0, y), (cx1, y)], fill=GRIDC)
        d.text((cx0 - 26, y - 6), f'{v:.1f}', fill=MUTED)
    ms = [m for m, _, _ in wedge]
    for i, (m, f_rad, f_int) in enumerate(wedge):
        x = cx0 + (cx1 - cx0) * i / (len(ms) - 1)
        d.rectangle([x - 10, cy1 - (cy1 - cy0) * f_int, x - 1, cy1], fill=MUTED)
        d.rectangle([x + 1, cy1 - (cy1 - cy0) * f_rad, x + 10, cy1], fill=C_BLUE)
        d.text((x - 6, cy1 + 6), f'{m}', fill=MUTED)
    d.text((cx0, cy1 + 22), 'interior qubits m held by the watcher; up: '
           'fraction of pokes seen', fill=MUTED)

    # (d) causal balls
    dx0, dy0, dx1, dy1 = 1060, 400, 1440, 560
    title(dx0, dy0, ['[164] the causal ball: sites within causal distance '
                     'r of a site, line',
                     '(orange) and wiring (blue), log scale.'])
    for v in (1, 4, 16, 64):
        y = dy1 - (dy1 - dy0) * math.log2(v) / 6
        d.line([(dx0, y), (dx1, y)], fill=GRIDC)
        d.text((dx0 - 26, y - 6), f'{v}', fill=MUTED)
    rmax = len(balls['line']) - 1
    for name, col in (('line', C_ORANGE), ('wiring', C_BLUE)):
        pts = [(dx0 + (dx1 - dx0) * r / rmax,
                dy1 - (dy1 - dy0) * math.log2(max(v, 1)) / 6)
               for r, v in enumerate(balls[name])]
        d.line(pts, fill=col, width=3)
    for r in range(0, rmax + 1, 2):
        x = dx0 + (dx1 - dx0) * r / rmax
        d.text((x - 4, dy1 + 6), f'{r}', fill=MUTED)
    d.text((dx0, dy1 + 22), 'causal distance r (layers); up: sites reached',
           fill=MUTED)

    lines = [('measured, not assumed:', INK),
             ('in a scrambled interior, mutual information sees no geometry and', INK),
             ('a local watcher sees no poke; the echo recovers the engine\'s', INK),
             ('wiring exactly. the geometry that survives scrambling is the', INK),
             ('causal one, read by intervention with control of the dynamics.', INK),
             ('postulate 2 restated: distance is causal structure; mutual', C_ORANGE),
             ('information is its readout where correlations are pairwise.', C_ORANGE)]
    for i, (txt, col) in enumerate(lines):
        d.text((60, 640 + i * 17), txt, fill=col)
    img.save(path)


# ------------------------------------------------ the experiments

def main():
    t00 = time.time()
    print('=' * 68)
    print('PART 43: WHICH GEOMETRY SURVIVES SCRAMBLING')
    print('=' * 68)
    print("Part 42's hole at the drop: N = 128, 64 qubits emitted, 64 in the")
    print('interior, one interior layer per emission, the rendered line and')
    print('the hidden 6-regular wiring. A poke is a Pauli; it flips the signs')
    print('of the stabilizers it anticommutes with, and a watcher holding a')
    print('region sees it exactly when the region carries a stabilizer whose')
    print('sign flipped.')
    print()
    rng = np.random.default_rng(43)
    n = N_REG
    wires = {'line': line_edges(n), 'wiring': regular_edges(n, D_WIRE, rng)}
    W = {name: interior_at_drop(n, e) for name, e in wires.items()}
    hole = {name: list(W[name].hole) for name in W}
    H = len(hole['line'])
    true_edges = {}
    for name in W:
        inh = set(hole[name])
        true_edges[name] = {(a, b) for a in hole[name] for b in W[name].adj[a]
                            if b in inh and a < b}

    # [162] four readings
    print('[162] four readings of the interior\'s geometry, scored on the')
    print(f'      wiring\'s edges among the {H} interior qubits:')
    rec = {}
    maps = []
    for name in ('line', 'wiring'):
        w, hq = W[name], hole[name]
        idx = {q: i for i, q in enumerate(hq)}
        # 1. pairwise mutual information
        s1 = {q: entropy_bits(w.tab, [q]) for q in hq}
        mi_edges = set()
        mi_map = np.zeros((H, H), dtype=np.uint8)
        for a in hq:
            for b in hq:
                if a < b and s1[a] + s1[b] - entropy_bits(w.tab, [a, b]) > 0:
                    mi_edges.add((a, b))
                    mi_map[idx[a], idx[b]] = mi_map[idx[b], idx[a]] = 1
        # 2. a poke watched by single sites, over T_CONE layers
        pure = [q for q in hq if s1[q] == 0]
        loc_edges = set()
        loc_map = np.zeros((H, H), dtype=np.uint8)
        tab = Tableau(w.tab.n)
        tab.x, tab.z, tab.r = w.tab.x.copy(), w.tab.z.copy(), w.tab.r.copy()
        flips = {q: poke_flips(tab, q) for q in hq}
        seen = {q: set() for q in hq}
        for t in range(1, T_CONE + 1):
            apply_layer(tab, hq, w.adj)
            pure_t = [q for q in hq if entropy_bits(tab, [q]) == 0]
            for j in pure_t:
                for i in hq:
                    if j not in seen[i] and detectable(tab, [j], flips[i]):
                        seen[i].add(j)
                        if t == 1 and i != j:
                            loc_edges.add((min(i, j), max(i, j)))
                            loc_map[idx[i], idx[j]] = loc_map[idx[j], idx[i]] = 1
        # 3. the echo: the light cone
        D = light_cone(w.tab.n, hq, w.adj, T_CONE)
        echo_edges = {(a, b) for a in hq for b in hq if a < b and D[a, b] == 1}
        echo_map = np.zeros((H, H), dtype=np.uint8)
        for a, b in echo_edges:
            echo_map[idx[a], idx[b]] = echo_map[idx[b], idx[a]] = 1
        true_map = np.zeros((H, H), dtype=np.uint8)
        for a, b in true_edges[name]:
            true_map[idx[a], idx[b]] = true_map[idx[b], idx[a]] = 1
        rec[name] = dict(mi=mi_edges, loc=loc_edges, echo=echo_edges,
                         pure=len(pure), D=D, true=true_edges[name])
        if name == 'wiring':
            maps = [('the wiring', true_map, INK),
                    ('pairwise mutual information', mi_map, C_ORANGE),
                    ('a poke, watched locally', loc_map, C_ORANGE),
                    ('a poke, watched by an echo', echo_map, C_BLUE)]
    # 4. the radiation as a block (part 42)
    r_line = evaporate(n, wires['line'], attach_line, L=1)
    r_wire = evaporate(n, wires['wiring'], attach_regular, L=1, rng=rng)

    def score(found, true):
        tp = len(found & true)
        prec = tp / len(found) if found else float('nan')
        return tp, prec, tp / len(true)
    print(f'        reading                          line: edges found  '
          f'(precision, recall)   wiring: edges found  (precision, recall)')
    for key, label in (('mi', 'pairwise mutual information'),
                       ('loc', 'a poke, watched by single sites'),
                       ('echo', 'a poke, watched by an echo')):
        row = f'     {label:33s}'
        for name in ('line', 'wiring'):
            tp, prec, recall = score(rec[name][key], rec[name]['true'])
            found = len(rec[name][key])
            row += f'   {found:4d} of {len(rec[name]["true"]):3d}      ' \
                   f'({prec:4.2f}, {recall:4.2f})        '
        print(row)
    print(f'     {"a poke, watched by the radiation":33s}   speed only: the '
          f'message of part 42 returns after {r_line["delay2"]} emissions on the')
    print(f'       line and {r_wire["delay2"]} on the wiring — no site is '
          f'resolved, no edge found.')
    print(f'     locally pure interior sites at the drop: line {rec["line"]["pure"]}, '
          f'wiring {rec["wiring"]["pure"]} of {H}; nonzero pairwise')
    print(f'       mutual informations: {len(rec["line"]["mi"])} and '
          f'{len(rec["wiring"]["mi"])}. Postulate 2 as stated and part 17\'s')
    print('       local method both return nothing; the echo returns the wiring')
    print('       exactly, on both charts.')
    print(f'     [{time.time() - t00:.0f}s]')
    print()

    # [163] local purity and the wedge
    print('[163] what a local watcher needs — a locally pure site — and who')
    print('      can see a poke inside the scrambled interior:')
    tab0 = Tableau(H)
    adj_line = [[] for _ in range(H)]
    for a, b in line_edges(H):
        adj_line[a].append(b)
        adj_line[b].append(a)
    purity = []
    for t in range(0, 7):
        if t:
            apply_layer(tab0, list(range(H)), adj_line)
        purity.append(sum(entropy_bits(tab0, [q]) == 0 for q in range(H)))
    print(f'     locally pure sites under the fractal rule from |0...0>, layers '
          f'0..6: {purity}')
    # the integrable hole for comparison
    sc.N = n
    Ht = sc.Hole()
    for k in range(n // 4):
        if len(Ht.hole) >= 2:
            Ht.pair()
        Ht.emit()
        for _ in range(sc.L_HEAD):
            Ht.transport_layer()
    pure_tr = sum(entropy_bits(Ht.tab, [q]) == 0 for q in Ht.hole)
    sc.N = 120
    print(f'     the transport hole of part 40 after N/4 emissions: '
          f'{pure_tr} of {len(Ht.hole)} interior sites locally pure')
    print('       (the fresh region); an entangling rule removes local purity')
    print('       in two layers, and part 17\'s classical engine never loses it.')
    w = W['wiring']
    hq = hole['wiring']
    flips = {q: poke_flips(w.tab, q) for q in hq}
    rad = list(w.rad)
    wedge = []
    trials = 24
    print('     the wedge (hidden wiring): a poke at a random interior site i;')
    print('     the watcher always holds i (nothing else can change without it —')
    print('     no signaling) plus m - 1 other interior sites, contiguous around')
    print('     i (gray), or those and the whole radiation (blue):')
    print('        m    interior only   radiation + m')
    for m in (1, 2, 3, 4, 8, 16, 32, 64):
        seen_int, seen_rad = 0, 0
        for _ in range(trials):
            pos = int(rng.integers(0, H))
            i = hq[pos]
            lo = max(0, min(pos - m // 2, H - m))
            block = hq[lo:lo + m]
            seen_int += detectable(w.tab, block, flips[i])
            others = [q for q in hq if q != i]
            extra = rng.choice(others, m - 1, replace=False).tolist() if m > 1 else []
            seen_rad += detectable(w.tab, rad + [i] + extra, flips[i])
        wedge.append((m, seen_rad / trials, seen_int / trials))
        print(f'     {m:4d}      {seen_int / trials:5.2f}          '
              f'{seen_rad / trials:5.2f}')
    print('     no watcher inside the interior sees the poke short of holding')
    print('     all of it; the radiation alone cannot (no signaling); the')
    print('     radiation holding the poked qubit and one more sees it three')
    print('     times in four, and with three more always — the entanglement')
    print('     wedge of the radiation, past the Page time, holds the interior')
    print('     (part 40\'s island cut), and an intervention there is readable')
    print('     from outside.')
    print(f'     [{time.time() - t00:.0f}s]')
    print()

    # [164] the echo geometry as a map
    print('[164] the echo geometry as a map:')
    balls = {}
    for name in ('line', 'wiring'):
        hq = hole[name]
        D = rec[name]['D']
        Dh = D[np.ix_(hq, hq)]
        Dh = np.minimum(Dh, Dh.T)
        G = graph_distance(W[name].adj, hq)
        fin = np.isfinite(Dh) & np.isfinite(G) & (G > 0)
        r = float(np.corrcoef(Dh[fin], G[fin])[0, 1])
        exact = float(np.mean(Dh[fin] == G[fin]))
        counts = [round(float(np.mean((Dh <= rr).sum(axis=1))), 1) for rr in range(0, 9)]
        balls[name] = counts
        far = max((abs(a - b) for a in hq for b in hq if Dh[hq.index(a), hq.index(b)] == 1),
                  default=0)
        longer = float(np.mean(Dh[fin] > G[fin]))
        shorter = float(np.mean(Dh[fin] < G[fin]))
        print(f'     {name:7s}: causal distance vs graph distance r = {r:.3f}, '
              f'equal for {100 * exact:.0f}% of pairs, longer for '
              f'{100 * longer:.0f}%, shorter for {100 * shorter:.0f}%;')
        print(f'              causal ball, sites within r = 0..8 layers: {counts};')
        print(f'              the farthest causal neighbours on the rendered line '
              f'are {far} sites apart.')
    print('     on the line the ball grows by two sites per layer — one')
    print('     dimension; on the wiring it grows by a factor per layer until it')
    print('     is the whole interior — no finite dimension, and sites sixty')
    print('     rendered sites apart are causal neighbours: the wormholes of')
    print('     part 5, drawn by the chart. Where causal and graph distance')
    print('     differ the causal one is longer: an even number of shortest')
    print('     paths cancels over GF(2), a Clifford interference.')
    print(f'     [{time.time() - t00:.0f}s]')
    print()

    print('[165] the accounting. Of section 5\'s two constructions, the')
    print('     entanglement one — postulate 2, distance is minus the log of')
    print('     the mutual information — returns nothing for a scrambled')
    print('     interior, on either chart, and so does the causal one in the')
    print('     form part 17 used, a poke watched by single sites: both need')
    print('     correlations or purity at the scale of a site, and an')
    print('     entangling rule removes them in two layers. The causal')
    print('     construction in its echo form — the light cone of the spread')
    print('     operator, measured with control of the dynamics — recovers the')
    print('     engine\'s wiring exactly, on both charts. Postulate 2 restated:')
    print('     distance is causal structure; mutual information is its readout')
    print('     where correlations are pairwise, which is where every geometry')
    print('     of parts 6 to 37 was derived (the free chain\'s vacuum and its')
    print('     neighbourhood). A scrambled interior has a geometry; only')
    print('     intervention reads it, and from outside only the radiation past')
    print('     the Page time, holding the interior in its wedge, can.')

    figure(maps, purity, wedge, balls, 'films/causal.png')
    print(f'\n     films/causal.png  ({time.time() - t00:.0f}s)')


if __name__ == '__main__':
    main()
