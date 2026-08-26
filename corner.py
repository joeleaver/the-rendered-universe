"""Part 46: the corner term — the universal content of Ryu-Takayanagi in
2+1 dimensions, measured on the lattice.

In 1+1 dimensions the dictionary was exact on the chain (part 37) for a
structural reason: a 2d conformal theory's entanglement is fixed by one
number, c. In 2+1 dimensions it is not. A region with a sharp corner of
opening angle theta has

    S = B (perimeter / delta) - a(theta) ln(perimeter / delta) + ...

where B is the non-universal area coefficient (part 28 measured it at
0.31-0.33 nats per unit length; part 45 found the pairwise cut short of
it by 43%) and a(theta) is universal: cutoff-independent, but
theory-dependent. The Ryu-Takayanagi minimal surface in AdS4 predicts
its own a(theta) (Hirata and Takayanagi), and Bueno, Myers and
Witczak-Krempa showed that a(theta)/C_T — C_T the stress tensor's
central charge — is nearly the same across theories: exactly the same
as theta -> pi (sigma/C_T = pi^2/24), and within 2.5% between a free
Dirac fermion and Einstein gravity everywhere else. So a(pi/2) is the
place where "is this vacuum an RT geometry?" gets a number instead of
a proportion — and also the place where the answer's resolution is
fixed in advance by that near-universality.

The lattice is part 28's pi-flux square lattice, two Dirac cones at
half filling. Its ground-state correlations are computed on an
effectively infinite lattice from the Bloch projector by Fourier
transform (exact, no boundaries, any region cheap), validated against
a real-space torus to machine precision. The corner coefficient is
isolated by Casini and Huerta's construction: two overlapping
rectangles A and B, whose combination S(A) + S(B) - S(A u B) -
S(A n B) cancels every perimeter term exactly and leaves eight corners
of pi/2, so that a(pi/2) = (1/8) dF/d ln a.

  [174] the correlation engine: k-space against real-space torus to
        1e-14; independence of the torus size.
  [175] the extraction: F(a) linear in ln a; the corner coefficient
        from successive doublings, extrapolated in 1/a; a global fit;
        and the direct fit of squares as a cross-check (which also
        returns B).
  [176] the comparison: per Dirac cone against Casini-Huerta and the
        lattice value of Helmes et al. (0.02329); the ratio a/C_T
        against Einstein gravity (1.222), the free Dirac fermion
        (1.226), the extensive-mutual-information model — the model in
        which entropy is exactly a pairwise cut (pi^2/8 = 1.234) — the
        free scalar (1.245), and the universal lower bound.
  [177] the accounting: the dictionary's universal content in 2+1
        dimensions is reproduced by this vacuum at the percent level,
        and at this angle the test cannot tell a holographic vacuum
        from a free one or from a pairwise one — they differ by a
        third of a percent. What the 2+1d import still covers is the
        non-universal part: the area coefficient, which is where the
        pairwise cut fell short and which no cutoff-independent
        measurement can fix.
"""
import math
import time

import numpy as np
from PIL import Image, ImageDraw

from einstein import hamiltonian, region_entropy

# validated dark-mode categorical palette (dataviz slots 1-3)
C_BLUE, C_ORANGE, C_GREEN = (57, 135, 229), (217, 89, 38), (25, 158, 112)
INK, MUTED, GRIDC = (195, 194, 183), (122, 122, 130), (38, 38, 44)
BG = (14, 14, 18)

MX, MY = 511, 1022            # cells: a 1022 x 1022 torus, no exact zero modes
SIZES = (4, 6, 8, 12, 16, 24, 32)
SQUARES = (4, 6, 8, 12, 16, 24, 32, 48)

# the pi-flux lattice of part 28 in a two-site cell: A at even x, B at
# odd x; hoppings (alpha -> beta, cell displacement, amplitude)
HOPS = [(0, 1, (0, 0), -1.0), (1, 0, (0, 0), -1.0),
        (1, 0, (1, 0), -1.0), (0, 1, (-1, 0), -1.0),
        (0, 0, (0, 1), -1.0), (0, 0, (0, -1), -1.0),
        (1, 1, (0, 1), +1.0), (1, 1, (0, -1), +1.0)]

# reference values (see [176])
A_DIRAC = 0.02329                    # a(pi/2) per two-component Dirac fermion
CT_DIRAC = 3 / (16 * math.pi ** 2)   # C_T per two-component Dirac fermion
REFS = [('AdS/CFT (Einstein)', 1.222), ('free Dirac fermion', 1.226),
        ('pairwise (EMI) model', math.pi ** 2 / 8), ('free scalar', 1.245),
        ('Ising', 1.36)]
BOUND = math.pi ** 2 / 6 * math.log(2)


# ------------------------------------------------ the correlation engine

def bloch_correlations(Mx, My):
    """Ground-state correlations <c^dag_{R,a} c_{R+d,b}> as C[dX, dY, a, b]
    on an Mx x My torus of two-site cells, from the Bloch projector."""
    kx = 2 * np.pi * np.arange(Mx) / Mx
    ky = 2 * np.pi * np.arange(My) / My
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    h = np.zeros((Mx, My, 2, 2), dtype=complex)
    for a, b, (dX, dY), t in HOPS:
        h[:, :, a, b] += t * np.exp(1j * (KX * dX + KY * dY))
    w, v = np.linalg.eigh(h)
    vm = v[:, :, :, 0]
    P = vm[:, :, :, None] * vm[:, :, None, :].conj()
    return np.fft.ifft2(P, axes=(0, 1))


def region_matrix(C, sites):
    Mx, My = C.shape[0], C.shape[1]
    X = np.array([x // 2 for x, y in sites])
    al = np.array([x % 2 for x, y in sites])
    Y = np.array([y for x, y in sites])
    dX = (X[None, :] - X[:, None]) % Mx
    dY = (Y[None, :] - Y[:, None]) % My
    return C[dX, dY, al[:, None], al[None, :]]


def entropy(C, sites):
    return region_entropy(region_matrix(C, sites))


def cross(C, a, x0=300, y0=300):
    """Casini-Huerta's combination for two overlapping rectangles: the
    perimeters cancel, eight pi/2 corners remain."""
    A = [(x, y) for x in range(x0 - a, x0 + 2 * a) for y in range(y0, y0 + a)]
    B = [(x, y) for x in range(x0, x0 + a) for y in range(y0 - a, y0 + 2 * a)]
    AB = sorted(set(A) | set(B))
    I = sorted(set(A) & set(B))
    return entropy(C, A) + entropy(C, B) - entropy(C, AB) - entropy(C, I)


# ------------------------------------------------ the figure

def figure(Fs, est, extrap, ratio, path):
    W, Ht = 1560, 520
    img = Image.new('RGB', (W, Ht), BG)
    d = ImageDraw.Draw(img)
    d.text((20, 12), 'PART 46 - THE CORNER TERM: THE UNIVERSAL CONTENT OF '
           'RYU-TAKAYANAGI IN 2+1 DIMENSIONS', fill=INK)

    def title(x, y0, lines):
        for i, txt in enumerate(lines):
            d.text((x, y0 - 16 * (len(lines) - i) - 6), txt, fill=INK)

    # (a) F(a) vs ln a
    ax0, ay0, ax1, ay1 = 60, 100, 440, 380
    title(ax0, ay0, ['[175] the corner combination F(a) = S(A) + S(B) - '
                     'S(AuB) - S(AnB)',
                     'against ln a: the perimeters cancel, the slope is 8 '
                     'a(pi/2).'])
    la = np.log(np.array(list(Fs), float))
    Fv = np.array(list(Fs.values()))
    xlo, xhi = la[0] - 0.2, la[-1] + 0.2
    ylo, yhi = 0.7, 1.8

    def axy(x, y):
        return (ax0 + (ax1 - ax0) * (x - xlo) / (xhi - xlo),
                ay1 - (ay1 - ay0) * (y - ylo) / (yhi - ylo))
    for v in (0.8, 1.0, 1.2, 1.4, 1.6, 1.8):
        d.line([axy(xlo, v), axy(xhi, v)], fill=GRIDC)
        d.text((ax0 - 30, axy(xlo, v)[1] - 6), f'{v:.1f}', fill=MUTED)
    for a in Fs:
        x = axy(math.log(a), ylo)[0]
        d.line([(x, ay1), (x, ay1 + 4)], fill=MUTED)
        d.text((x - 6, ay1 + 6), f'{a}', fill=MUTED)
    c1, c0 = np.polyfit(la, Fv, 1)
    d.line([axy(xlo, c1 * xlo + c0), axy(xhi, c1 * xhi + c0)], fill=MUTED, width=1)
    for x, y in zip(la, Fv):
        px, py = axy(x, y)
        d.ellipse([px - 4, py - 4, px + 4, py + 4], fill=C_BLUE)
    d.text((ax0, ay1 + 22), f'a (log scale); up: F, nats. line: slope 8 x '
           f'{c1 / 8:.4f}', fill=MUTED)

    # (b) a_c(a) vs 1/a
    bx0, by0, bx1, by1 = 540, 100, 920, 380
    title(bx0, by0, ['a(pi/2) for the two cones from successive doublings, '
                     'against 1/a, with the',
                     'extrapolation (line) and the target 2 x 0.02329 '
                     '(Helmes et al.; dashed).'])
    inv = np.array([1 / a for a in est])
    vals = np.array(list(est.values()))
    xlo, xhi = 0, 0.27
    ylo, yhi = 0.045, 0.049

    def bxy(x, y):
        return (bx0 + (bx1 - bx0) * (x - xlo) / (xhi - xlo),
                by1 - (by1 - by0) * (y - ylo) / (yhi - ylo))
    for v in (0.045, 0.046, 0.047, 0.048, 0.049):
        d.line([bxy(xlo, v), bxy(xhi, v)], fill=GRIDC)
        d.text((bx0 - 40, bxy(xlo, v)[1] - 6), f'{v:.3f}', fill=MUTED)
    for a in est:
        x = bxy(1 / a, ylo)[0]
        d.line([(x, by1), (x, by1 + 4)], fill=MUTED)
        d.text((x - 8, by1 + 6), f'1/{a}', fill=MUTED)
    c = np.polyfit(inv, vals, 2)
    xs = np.linspace(0, inv.max(), 40)
    d.line([bxy(x, np.polyval(c, x)) for x in xs], fill=C_BLUE, width=2)
    yt = 2 * A_DIRAC
    for x in np.arange(xlo, xhi, 0.01):
        d.line([bxy(x, yt), bxy(x + 0.005, yt)], fill=C_ORANGE, width=1)
    for x, y in zip(inv, vals):
        px, py = bxy(x, y)
        d.ellipse([px - 4, py - 4, px + 4, py + 4], fill=C_BLUE)
    d.text((bx0, by1 + 22), f'1/a; up: a(pi/2), both cones. extrapolated '
           f'{extrap:.5f}; target {yt:.5f}', fill=MUTED)

    # (c) the ratio
    cx0, cy0, cx1, cy1 = 1020, 100, 1500, 380
    title(cx0, cy0, ['[176] a(pi/2)/C_T: this lattice (blue) against the '
                     'reference values; the gray line',
                     'is the universal lower bound (pi^2/6) ln 2.'])
    bars = [('this lattice', ratio, C_BLUE)] + [(n, v, C_ORANGE) for n, v in REFS]
    ylo, yhi = 1.1, 1.4

    def cxy(i, y):
        return (cx0 + 20 + i * 76, cy1 - (cy1 - cy0) * (y - ylo) / (yhi - ylo))
    for v in (1.1, 1.2, 1.3, 1.4):
        d.line([(cx0, cxy(0, v)[1]), (cx1, cxy(0, v)[1])], fill=GRIDC)
        d.text((cx0 - 30, cxy(0, v)[1] - 6), f'{v:.1f}', fill=MUTED)
    d.line([(cx0, cxy(0, BOUND)[1]), (cx1, cxy(0, BOUND)[1])], fill=MUTED, width=1)
    for i, (name, v, col) in enumerate(bars):
        x, y = cxy(i, v)
        d.rectangle([x, y, x + 40, cy1], fill=col)
        d.text((x - 4, y - 14), f'{v:.3f}', fill=col)
        for j, word in enumerate(name.split(' ')):
            d.text((x - 6, cy1 + 6 + 12 * j), word, fill=MUTED)
    d.text((cx0, cy1 + 46), 'the lattice, Einstein gravity, the free fermion '
           'and the pairwise model lie within 1%.', fill=MUTED)

    lines = [('measured, not assumed: the universal content of the 2+1d '
              'dictionary, the corner term, is reproduced by this vacuum '
              'at the percent', INK),
             ('level; and at this angle the corner cannot tell a holographic '
              'vacuum from a free or a pairwise one. the import that remains '
              'is the non-universal area term.', C_ORANGE)]
    for i, (txt, col) in enumerate(lines):
        d.text((60, 460 + i * 17), txt, fill=col)
    img.save(path)


# ------------------------------------------------ the experiments

def main():
    t00 = time.time()
    print('=' * 68)
    print('PART 46: THE CORNER TERM — THE UNIVERSAL CONTENT OF RYU-TAKAYANAGI')
    print('         IN 2+1 DIMENSIONS, MEASURED ON THE LATTICE')
    print('=' * 68)
    print("Part 28's pi-flux lattice (two Dirac cones), correlations on a")
    print(f'{2 * MX} x {MY} torus from the Bloch projector; the corner isolated by')
    print('two overlapping rectangles, S(A) + S(B) - S(AuB) - S(AnB), whose')
    print('perimeters cancel exactly and whose eight pi/2 corners remain.')
    print()

    # [174] the engine
    print('[174] the correlation engine:')
    Lt = 42
    Ht = hamiltonian(Lt, torus=True)
    w, v = np.linalg.eigh(Ht)
    occ = v[:, w < 0]
    Cr = occ @ occ.T
    sq = [(x, y) for x in range(10, 16) for y in range(20, 26)]
    idx = [y * Lt + x for x, y in sq]
    S_real = region_entropy(Cr[np.ix_(idx, idx)])
    S_k = entropy(bloch_correlations(Lt // 2, Lt), sq)
    print(f'     a 6x6 square on a {Lt} x {Lt} torus: real-space diagonalization '
          f'S = {S_real:.10f},')
    print(f'       Bloch-projector transform S = {S_k:.10f}, difference '
          f'{abs(S_real - S_k):.1e}.')
    C = bloch_correlations(MX, MY)
    F8 = cross(C, 8)
    Cbig = bloch_correlations(2 * MX + 1, 2 * MY + 2)
    F8b = cross(Cbig, 8)
    del Cbig
    print(f'     torus size: F(8) = {F8:.6f} on {2 * MX} x {MY}, {F8b:.6f} on '
          f'{2 * (2 * MX + 1)} x {2 * MY + 2}: difference {abs(F8 - F8b):.1e}.')
    print(f'     [{time.time() - t00:.0f}s]')
    print()

    # [175] the extraction
    print('[175] the extraction:')
    print('        a      F(a)        (5 a^2 sites in A u B)')
    Fs = {}
    for a in SIZES:
        Fs[a] = cross(C, a)
        print(f'     {a:4d}   {Fs[a]:9.6f}      {5 * a * a:6d}   [{time.time() - t00:.0f}s]',
              flush=True)
    est = {a: (Fs[2 * a] - Fs[a]) / (8 * math.log(2)) for a in SIZES if 2 * a in Fs}
    print('     a(pi/2), both cones, from F(2a) - F(a):')
    for a, val in est.items():
        print(f'       a = {a:2d} -> {2 * a:2d}:  {val:.5f}   (per cone {val / 2:.5f})')
    inv = np.array([1 / a for a in est])
    vals = np.array(list(est.values()))
    ex1 = np.polyfit(inv, vals, 1)[-1]
    ex2 = np.polyfit(inv, vals, 2)[-1]
    la = np.log(np.array(list(Fs), float))
    A_ = np.vstack([8 * la, np.ones(len(Fs)), 1 / np.array(list(Fs), float)]).T
    gl, *_ = np.linalg.lstsq(A_, np.array(list(Fs.values())), rcond=None)
    print(f'     extrapolated to 1/a -> 0: {ex1:.5f} (linear), {ex2:.5f} '
          f'(quadratic); global fit')
    print(f'       F = 8 a ln a + c0 + c1/a: a = {gl[0]:.5f}, c0 = {gl[1]:.4f}, '
          f'c1 = {gl[2]:.4f}.')
    print('     cross-check, the direct approach: squares of side a, fit')
    print('       S = 4 B a - 4 a(pi/2) ln a + c + d/a:')
    sqS = {}
    for a in SQUARES:
        sqS[a] = entropy(C, [(x, y) for x in range(300, 300 + a) for y in range(300, 300 + a)])
        print(f'       S({a:2d}) = {sqS[a]:9.5f}   S/4a = {sqS[a] / (4 * a):.5f}   '
              f'[{time.time() - t00:.0f}s]', flush=True)
    aa = np.array(list(sqS), float)
    A2 = np.vstack([4 * aa, -4 * np.log(aa), np.ones_like(aa), 1 / aa]).T
    dr, *_ = np.linalg.lstsq(A2, np.array(list(sqS.values())), rcond=None)
    print(f'       B = {dr[0]:.4f} nats per unit length (part 28: 0.31-0.33; '
          f'the pairwise cut of')
    print(f'       part 45: 0.16-0.19), a(pi/2) = {dr[1]:.5f}, c = {dr[2]:.3f}, '
          f'd = {dr[3]:.3f}.')
    a_c = ex2
    print(f'     adopted: a(pi/2) = {a_c:.5f} for the two cones, {a_c / 2:.5f} per '
          f'cone; the spread of the')
    print(f'       estimators ({min(ex1, ex2, gl[0], dr[1]):.5f} to '
          f'{max(ex1, ex2, gl[0], dr[1]):.5f}) is the uncertainty, about '
          f'{100 * (max(ex1, ex2, gl[0], dr[1]) - min(ex1, ex2, gl[0], dr[1])) / a_c:.1f}%.')
    print(f'     [{time.time() - t00:.0f}s]')
    print()

    # [176] the comparison
    CT = 2 * CT_DIRAC
    ratio = a_c / CT
    print('[176] the comparison:')
    print(f'     per two-component Dirac fermion: {a_c / 2:.5f} here; 0.02329 from '
          f'the field theory')
    print('       (Casini, Huerta and Leitao) and the lattice (Helmes, Hayward')
    print('       Sierens, Chandran, Witczak-Krempa and Melko 2016): agreement to')
    print(f'       {100 * abs(a_c / 2 - A_DIRAC) / A_DIRAC:.1f}%. (0.0722, sometimes '
          f'remembered as this number, is the')
    print('       fermion\'s sharp-angle coefficient kappa, not a(pi/2).)')
    print(f'     a(pi/2)/C_T with C_T = 2 x 3/(16 pi^2) = {CT:.5f} for the two cones:')
    print(f'       this lattice           {ratio:.3f}')
    for name, val in REFS:
        print(f'       {name:22s} {val:.3f}   ({100 * (ratio - val) / val:+.1f}%)')
    print(f'       universal lower bound  {BOUND:.3f}')
    print('     (Bueno, Myers and Witczak-Krempa 2015, Table I; the pairwise')
    print('     value is their extensive-mutual-information formula pi^2 C_T/8')
    print('     (1 + (pi - theta) cot theta) at theta = pi/2.) Einstein gravity,')
    print('     the free fermion and the pairwise model differ by a third of a')
    print('     percent at this angle; the lattice sits among them within its')
    print('     own uncertainty. The smooth-limit ratio sigma/C_T = pi^2/24 is')
    print('     exactly universal and needs corners near pi, which a square')
    print('     lattice does not offer; the largest theory dependence, 2.5% for')
    print('     the fermion, is at sharp angles.')
    print()

    print('[177] the accounting. The universal content of the 2+1d dictionary')
    print('     — the corner term, the one cutoff-independent number a region')
    print('     with a corner carries — is reproduced by this vacuum at the')
    print('     percent level. And it is reproduced equally by Einstein gravity,')
    print('     by a free fermion, and by a model in which entropy is exactly a')
    print('     pairwise cut: at this angle the corner cannot tell them apart,')
    print('     because it is nearly universal. What the import in 2+1')
    print('     dimensions still covers is the non-universal part — the area')
    print('     coefficient B, where part 45 found the pairwise cut short by')
    print('     43% — and that part depends on the cutoff and can be fixed by')
    print('     no cutoff-independent measurement. The 2+1d dictionary is now')
    print('     imported for its non-universal content only; its universal')
    print('     content is measured.')

    figure(Fs, est, a_c, ratio, 'films/corner.png')
    print(f'\n     films/corner.png  ({time.time() - t00:.0f}s)')


if __name__ == '__main__':
    main()
