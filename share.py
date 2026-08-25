"""Part 45: Ryu-Takayanagi as a pairwise minimal cut, and the pairwise
share of entanglement.

Part 37 measured the dictionary in 1+1 dimensions: an interval's entropy
is the derived distance between its endpoints over 4G. In 2+1 dimensions
the dictionary is still imported (part 28). Parts 39, 40 and 44 recast
RT as a minimal cut — through the derived geometry, through the circuit
that made the state. This part asks the version that needs no bulk at
all: is a region's entropy the minimal cut of the network whose edges
carry the pairwise mutual information between sites — half the mutual
information summed over the pairs the boundary separates (a Bell pair
carries I = 2 and S = 1)? Measured on the chain, where the answer can
be checked against part 37, and on the 2+1d critical lattice of part
28, where it would replace the import. And, since the answer is a
proportion, the proportion itself — the pairwise share of the entropy
— across states, from the vacuum to a thermal state to a scrambled
register: the quantity that decides where postulate 2's mutual-
information readout applies.

  [170] the derived geometry of the 2+1d vacuum: minus the log of the
        mutual information between small blocks grows as 4.3 ln r on
        the pi-flux lattice — hyperbolic, as the chain's 2 ln r was,
        with the slope 2 x 2 Delta (Delta = 1 for the Dirac fermion,
        1/2 for the chain) times the AdS geodesic's 2 ln r.
  [171] the pairwise cut on the chain: S(interval) and the cut both
        grow as ln(length), with S = 1.6 x cut — proportional, the
        ratio drifting 3% over five doublings. The pairwise network
        carries the scaling and 63% of the value.
  [172] the pairwise cut in 2+1 dimensions: squares and disks, S and
        the cut both obey the area law, S = 1.7-1.8 x cut for squares
        and 1.6-1.7 for disks, the ratio drifting with size and shape;
        three quarters of the cut is carried by nearest neighbours.
        Proportional, not equal: the dictionary stays imported.
  [173] the pairwise share across states: 63% in the chain's vacuum,
        57-61% in the 2+1d vacuum, falling to 0.5% by T = 1 in the
        thermal chain; 100% in the transport hole's pile, 0 in the
        scrambled register. Postulate 2's readout works in proportion
        to this share.
"""
import math
import time

import numpy as np
from PIL import Image, ImageDraw

from einstein import hamiltonian, region_entropy
import scramble as sc

# validated dark-mode categorical palette (dataviz slots 1-3)
C_BLUE, C_ORANGE, C_GREEN = (57, 135, 229), (217, 89, 38), (25, 158, 112)
INK, MUTED, GRIDC = (195, 194, 183), (122, 122, 130), (38, 38, 44)
BG = (14, 14, 18)

L2 = 40           # the 2+1d lattice
N1 = 512          # the chain
ELLS = (4, 8, 16, 32, 64, 128)
SQUARES = (2, 4, 6, 8, 10, 12, 14)
DISKS = (1.5, 2.5, 3.5, 4.5, 5.5, 6.5)
TEMPS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)


# ------------------------------------------------ free-fermion tools

def h2(nu):
    nu = np.clip(nu, 1e-15, 1 - 1e-15)
    return -(nu * np.log(nu) + (1 - nu) * np.log(1 - nu))


def correlations(H, T=0.0):
    w, v = np.linalg.eigh(H)
    occ = (w < 0).astype(float) if T <= 0 else 1 / (1 + np.exp(w / T))
    return (v * occ) @ v.T


def pair_mi(C):
    """Mutual information (nats) between every pair of single sites, from
    the 2x2 blocks of the correlation matrix."""
    d = np.diag(C)
    S1 = h2(d)
    m = (d[:, None] + d[None, :]) / 2
    r = np.sqrt(((d[:, None] - d[None, :]) / 2) ** 2 + C ** 2)
    I = S1[:, None] + S1[None, :] - (h2(m + r) + h2(m - r))
    np.fill_diagonal(I, 0)
    return I


def pair_cut(I, A):
    """Half the pairwise mutual information across the boundary of A —
    the minimal cut of the pairwise network when every site is a
    terminal."""
    A = np.asarray(sorted(A))
    B = np.setdiff1d(np.arange(I.shape[0]), A)
    return 0.5 * I[np.ix_(A, B)].sum()


def entropy(C, A):
    A = sorted(A)
    return region_entropy(C[np.ix_(A, A)])


def block_mi(C, A, B):
    return entropy(C, A) + entropy(C, B) - entropy(C, A + B)


def chain(n):
    H = np.zeros((n, n))
    for i in range(n - 1):
        H[i, i + 1] = H[i + 1, i] = -1.0
    return H


# ------------------------------------------------ the figure

def figure(geo, one, two, shares, path):
    W, Ht = 1560, 560
    img = Image.new('RGB', (W, Ht), BG)
    d = ImageDraw.Draw(img)
    d.text((20, 12), 'PART 45 - RYU-TAKAYANAGI AS A PAIRWISE MINIMAL CUT, AND '
           'THE PAIRWISE SHARE OF ENTANGLEMENT', fill=INK)

    def title(x, y0, lines):
        for i, txt in enumerate(lines):
            d.text((x, y0 - 16 * (len(lines) - i) - 6), txt, fill=INK)

    # (a) the derived geometry
    ax0, ay0, ax1, ay1 = 60, 110, 440, 400
    title(ax0, ay0, ['[170] the 2+1d vacuum\'s derived geometry: d = -ln I '
                     'between 2x2 blocks',
                     'against ln r, along a row (blue) and the diagonal '
                     '(orange); the chain\'s',
                     '2 ln r (gray, part 37).'])
    lr = np.log(np.array([r for r, _, _ in geo], dtype=float))
    xlo, xhi, ylo, yhi = 0.5, 3.4, 0, 14

    def axy(x, y):
        return (ax0 + (ax1 - ax0) * (x - xlo) / (xhi - xlo),
                ay1 - (ay1 - ay0) * (y - ylo) / (yhi - ylo))
    for v in (0, 4, 8, 12):
        d.line([axy(xlo, v), axy(xhi, v)], fill=GRIDC)
        d.text((ax0 - 22, axy(xlo, v)[1] - 6), f'{v}', fill=MUTED)
    for r in (2, 4, 8, 16, 24):
        x = axy(math.log(r), ylo)[0]
        d.line([(x, ay1), (x, ay1 + 4)], fill=MUTED)
        d.text((x - 6, ay1 + 6), f'{r}', fill=MUTED)
    d.line([axy(x, 2 * x) for x in (xlo, xhi)], fill=MUTED, width=1)
    for col, idx in ((C_BLUE, 1), (C_ORANGE, 2)):
        for g in geo:
            if np.isfinite(g[idx]):
                px, py = axy(math.log(g[0]), g[idx])
                d.ellipse([px - 3, py - 3, px + 3, py + 3], fill=col)
    a, b = np.polyfit(lr[1:], np.array([g[1] for g in geo])[1:], 1)
    d.line([axy(x, a * x + b) for x in (lr[1], xhi)], fill=C_BLUE, width=2)
    d.text((ax0, ay1 + 22), f'separation r (log); up: d, nats. row fit d = '
           f'{a:.2f} ln r {b:+.2f}', fill=MUTED)

    # (b) S vs cut
    bx0, by0, bx1, by1 = 540, 110, 920, 400
    title(bx0, by0, ['[171]-[172] entropy against the pairwise cut: chain '
                     'intervals (gray), 2+1d',
                     'squares (blue) and disks (orange); the line S = cut '
                     '(thin) and S = 1.7 cut.'])
    vmax = 18

    def bxy(x, y):
        return (bx0 + (bx1 - bx0) * x / vmax, by1 - (by1 - by0) * y / vmax)
    for v in range(0, vmax + 1, 6):
        d.line([bxy(0, v), bxy(vmax, v)], fill=GRIDC)
        d.text((bx0 - 22, bxy(0, v)[1] - 6), f'{v}', fill=MUTED)
        x = bxy(v, 0)[0]
        d.line([(x, by1), (x, by1 + 4)], fill=MUTED)
        d.text((x - 6, by1 + 6), f'{v}', fill=MUTED)
    d.line([bxy(0, 0), bxy(vmax, vmax)], fill=GRIDC, width=1)
    d.line([bxy(0, 0), bxy(vmax / 1.7, vmax)], fill=MUTED, width=1)
    for col, rows in ((MUTED, one), (C_BLUE, two['square']), (C_ORANGE, two['disk'])):
        for row in rows:
            px, py = bxy(row[2], row[1])
            d.ellipse([px - 4, py - 4, px + 4, py + 4], fill=col)
    d.text((bx0, by1 + 22), 'across: half the pairwise mutual information '
           'over the boundary (nats); up: S(A), nats', fill=MUTED)

    # (c) the share
    cx0, cy0, cx1, cy1 = 1020, 110, 1400, 400
    title(cx0, cy0, ['[173] the pairwise share cut/S of the chain\'s '
                     'interval of 64 sites against',
                     'temperature (green); marks: the 2+1d vacuum, the '
                     'transport pile, the scrambled register.'])
    Ts = [t for t, _ in shares['thermal']]
    xs = [math.log10(max(t, 0.005)) for t in Ts]
    xlo, xhi = -2.4, 0.1

    def cxy(x, y):
        return (cx0 + (cx1 - cx0) * (x - xlo) / (xhi - xlo), cy1 - (cy1 - cy0) * y)
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        d.line([cxy(xlo, v), cxy(xhi, v)], fill=GRIDC)
        d.text((cx0 - 26, cxy(xlo, v)[1] - 6), f'{v:.2f}', fill=MUTED)
    for t in (0.01, 0.1, 1.0):
        x = cxy(math.log10(t), 0)[0]
        d.line([(x, cy1), (x, cy1 + 4)], fill=MUTED)
        d.text((x - 8, cy1 + 6), f'{t}', fill=MUTED)
    pts = [cxy(x, s) for x, (t, s) in zip(xs, shares['thermal'])]
    d.line(pts, fill=C_GREEN, width=3)
    for px, py in pts:
        d.ellipse([px - 3, py - 3, px + 3, py + 3], fill=C_GREEN)
    for label, val, col, dy in (('2+1d vacuum', shares['vacuum2d'], C_BLUE, 0),
                                ('transport pile', shares['transport'], C_ORANGE, 0),
                                ('scrambled register', shares['scrambled'], C_ORANGE, -16)):
        px, py = cxy(xlo + 0.15, val)
        d.ellipse([px - 4, py - 4, px + 4, py + 4], outline=col, width=2)
        d.text((px + 10, py - 6 + dy), f'{label} {val:.2f}', fill=col)
    d.text((cx0, cy1 + 22), 'temperature (log); up: pairwise share of the '
           'entropy. T = 0 drawn at the left edge.', fill=MUTED)

    lines = [('measured, not assumed: the pairwise network carries the scaling of '
              'the entropy in both dimensions and about 60% of its value in the '
              'vacuum;', INK),
             ('the rest is multipartite. RT is not a pairwise cut, and the 2+1d '
              'dictionary stays imported. postulate 2\'s readout works in '
              'proportion to the pairwise share.', C_ORANGE)]
    for i, (txt, col) in enumerate(lines):
        d.text((60, 470 + i * 17), txt, fill=col)
    img.save(path)


# ------------------------------------------------ the experiments

def main():
    t00 = time.time()
    print('=' * 68)
    print('PART 45: RYU-TAKAYANAGI AS A PAIRWISE MINIMAL CUT, AND THE')
    print('         PAIRWISE SHARE OF ENTANGLEMENT')
    print('=' * 68)
    print('The pairwise network: every pair of sites joined by an edge of')
    print('capacity half their mutual information (a Bell pair has I = 2 ln 2')
    print('and S = ln 2). With every site a terminal, the minimal')
    print('cut separating a region is half the mutual information summed')
    print('over the pairs its boundary separates. Is that the entropy?')
    print()

    # [170] the 2+1d derived geometry
    print(f'[170] the derived geometry of the 2+1d vacuum (pi-flux lattice,')
    print(f'      L = {L2}): d = -ln I between 2x2 blocks, along a row and')
    print('      along the diagonal:')
    C2 = correlations(hamiltonian(L2))

    def blk(x, y):
        return [y * L2 + x, y * L2 + x + 1, (y + 1) * L2 + x, (y + 1) * L2 + x + 1]
    geo = []
    print('        r    d_row    d_diag')
    for r in (2, 3, 4, 6, 8, 12, 16, 24):
        dr = float(np.mean([-math.log(block_mi(C2, blk(8 + k, 19), blk(8 + k + r, 19)))
                            for k in range(3)]))
        dd = (-math.log(block_mi(C2, blk(8, 8), blk(8 + r, 8 + r)))
              if 8 + r + 1 < L2 else float('nan'))
        geo.append((r, dr, dd))
        print(f'     {r:4d}   {dr:6.3f}   {dd:6.3f}')
    rs = np.array([g[0] for g in geo if g[0] >= 3], dtype=float)
    a_row, b_row = np.polyfit(np.log(rs), [g[1] for g in geo if g[0] >= 3], 1)
    print(f'     row: d = {a_row:.2f} ln r {b_row:+.2f} — hyperbolic. Part 37\'s '
          f'chain: 2 ln r; the AdS')
    print('     geodesic between boundary points: 2 ln r. The slope is 2 x 2 Delta,')
    print('     Delta the lightest operator (1 for the Dirac fermion, 1/2 for')
    print('     the chain): postulate 2\'s geometry of the 2+1d vacuum is the')
    print('     hyperbolic one with lengths 2 Delta times the AdS geodesic; the')
    print('     diagonal offset is the lattice\'s anisotropy.')
    print(f'     [{time.time() - t00:.0f}s]')
    print()

    # [171] the chain
    print(f'[171] the pairwise cut on the chain (N = {N1}, centred intervals):')
    H1 = chain(N1)
    C1 = correlations(H1)
    I1 = pair_mi(C1)
    one = []
    print('        length     S       cut     S/cut   (1/3) ln length')
    for ell in ELLS:
        A = list(range(N1 // 2 - ell // 2, N1 // 2 + ell - ell // 2))
        S, cut = entropy(C1, A), pair_cut(I1, A)
        one.append((ell, S, cut))
        print(f'     {ell:6d}   {S:6.3f}  {cut:6.3f}   {S / cut:5.3f}     '
              f'{math.log(ell) / 3:6.3f}')
    a1, b1 = np.polyfit([o[2] for o in one], [o[1] for o in one], 1)
    print(f'     S = {a1:.2f} cut {b1:+.2f}; both grow as ln(length) — the cut at '
          f'{(one[-1][2] - one[0][2]) / math.log(32):.3f} per unit of')
    print(f'     ln(length), the entropy at {(one[-1][1] - one[0][1]) / math.log(32):.3f} '
          f'(c/3 = 0.333). Proportional, the ratio')
    print(f'     drifting from {one[0][1] / one[0][2]:.2f} to {one[-1][1] / one[-1][2]:.2f} '
          f'over five doublings; the pairwise share')
    print(f'     of the entropy is {one[-1][2] / one[-1][1]:.2f}.')
    print(f'     [{time.time() - t00:.0f}s]')
    print()

    # [172] 2+1d
    print('[172] the pairwise cut in 2+1 dimensions (squares and disks centred')
    print(f'      on the L = {L2} lattice; per = perimeter):')
    I2 = pair_mi(C2)
    xs, ys = np.meshgrid(np.arange(L2), np.arange(L2))
    xs, ys = xs.ravel(), ys.ravel()
    c0 = L2 / 2 - 0.5
    two = {'square': [], 'disk': []}
    print('        shape   size   |A|     S       cut    S/cut   S/per   cut/per')
    for side in SQUARES:
        A = [i for i in range(L2 * L2) if abs(xs[i] - c0) < side / 2 and abs(ys[i] - c0) < side / 2]
        S, cut = entropy(C2, A), pair_cut(I2, A)
        two['square'].append((side, S, cut, 4 * side))
        print(f'     square  {side:5.1f}  {len(A):4d}  {S:7.3f}  {cut:6.3f}  {S / cut:5.3f}   '
              f'{S / (4 * side):5.3f}   {cut / (4 * side):5.3f}')
    for rad in DISKS:
        A = [i for i in range(L2 * L2) if (xs[i] - c0) ** 2 + (ys[i] - c0) ** 2 < rad ** 2]
        S, cut = entropy(C2, A), pair_cut(I2, A)
        two['disk'].append((rad, S, cut, 2 * math.pi * rad))
        print(f'     disk    {rad:5.1f}  {len(A):4d}  {S:7.3f}  {cut:6.3f}  {S / cut:5.3f}   '
              f'{S / (2 * math.pi * rad):5.3f}   {cut / (2 * math.pi * rad):5.3f}')
    A = [i for i in range(L2 * L2) if abs(xs[i] - c0) < 4 and abs(ys[i] - c0) < 4]
    B = np.setdiff1d(np.arange(L2 * L2), A)
    dist = np.abs(xs[:, None] - xs[None, :]) + np.abs(ys[:, None] - ys[None, :])
    sub, dd = I2[np.ix_(A, B)], dist[np.ix_(A, B)]
    tot = sub.sum()
    nn = float(sub[dd == 1].sum() / tot)
    far = float(sub[dd > 5].sum() / tot)
    rq = two['square'][-1][1] / two['square'][-1][2]
    rd = two['disk'][-1][1] / two['disk'][-1][2]
    print(f'     both obey the area law (S at {two["square"][-1][1] / two["square"][-1][3]:.2f} '
          f'nats per unit perimeter for the largest square,')
    print(f'     part 28: 0.31-0.33 at L = 80). S/cut = {two["square"][0][1] / two["square"][0][2]:.2f} '
          f'to {rq:.2f} for squares, {rd:.2f} for the')
    print(f'     largest disk: proportional, and the ratio moves with size and shape.')
    print(f'     {100 * nn:.0f}% of the cut is carried by nearest-neighbour pairs, '
          f'{100 * far:.0f}% by pairs more')
    print('     than five sites apart. A pairwise minimal cut is not the')
    print('     dictionary: it carries the area law and about 57% of the value.')
    print('     The 2+1d dictionary stays imported.')
    print(f'     [{time.time() - t00:.0f}s]')
    print()

    # [173] the share across states
    print('[173] the pairwise share of the entropy, cut/S, across states:')
    shares = {'thermal': []}
    A = list(range(N1 // 2 - 32, N1 // 2 + 32))
    print('        chain interval of 64 sites, temperature T:')
    w, v = np.linalg.eigh(H1)
    for T in TEMPS:
        occ = (w < 0).astype(float) if T <= 0 else 1 / (1 + np.exp(w / T))
        CT = (v * occ) @ v.T
        S, cut = entropy(CT, A), pair_cut(pair_mi(CT), A)
        shares['thermal'].append((T, cut / S))
        print(f'        T = {T:4.2f}   S = {S:7.3f}   cut = {cut:6.3f}   share = {cut / S:5.3f}')
    shares['vacuum2d'] = two['square'][-1][2] / two['square'][-1][1]
    # the register of part 40 at k = 40: the transport pile and the scrambled interior
    reg = {}
    for rule in ('transport', 'scramble'):
        r = sc.run(rule, sc.L_HEAD, pairs_at=40)
        m = r['pairs']['map']            # bits, radiation x interior
        S_rad = r['S'][40]
        reg[rule] = 0.5 * m.sum() / S_rad
    shares['transport'], shares['scrambled'] = reg['transport'], reg['scramble']
    print(f'        the 2+1d vacuum (largest square): {shares["vacuum2d"]:.2f}')
    print(f'        part 40\'s register at 40 emissions: transport pile '
          f'{reg["transport"]:.2f}, scrambled interior {reg["scramble"]:.2f}')
    print('     The share is the fraction of the entropy that pairwise mutual')
    print('     information can see: about 60% in a vacuum, all of it in a pile')
    print('     of Bell pairs, none in a scrambled or hot state. Postulate 2\'s')
    print('     readout — distance as mutual information — works in proportion')
    print('     to it, which is the measured form of part 43\'s restatement:')
    print('     causal structure is the geometry; mutual information reads it')
    print('     where correlations are pairwise, and here is how pairwise each')
    print('     state is.')

    figure(geo, one, two, shares, 'films/share.png')
    print(f'\n     films/share.png  ({time.time() - t00:.0f}s)')


if __name__ == '__main__':
    main()
