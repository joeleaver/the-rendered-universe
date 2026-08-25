"""Part 37: Ryu-Takayanagi, measured.

Parts 22, 25, 26 and 28 translated boundary results into bulk claims
through the Ryu-Takayanagi dictionary — entropies are geodesic lengths
in a dual bulk — installed, as the Born rule was in part 7 and the
singlet law in part 2. This part measures it.

Postulate 2 already defines a geometry: distance is -log I. On the
critical fermion chain of part 22, that geometry and the interval
entropies are two different observables of one Gaussian state, and the
dictionary is a claim about how they are related. So relate them.

  [139] the derived geometry is hyperbolic. d(r) = -ln I between
        two-site blocks r apart grows as 2 ln r in the vacuum — the
        geodesic length between two boundary points of AdS3 — and at
        temperature T as 2 ln[(v/pi T) sinh(pi T r/v)], the BTZ
        geodesic: logarithmic at short range, linear beyond the
        horizon depth v/(pi T). One additive constant, nothing else.
  [140] RT. S(interval) against d(endpoints) is ONE straight line for
        every length and every temperature, with slope c/6 — the
        Brown-Henneaux 1/4G in these units — where c is measured
        independently from the vacuum entropy. Entropies are geodesic
        lengths in the derived geometry: measured, not installed.
  [141] the horizon. In the thermal state the derived distance grows
        linearly beyond v/(pi T): the geodesic runs along a horizon,
        and the thermal entropy density is that horizon length per
        unit boundary length over 4G — Bekenstein-Hawking, in the
        derived geometry.
  [142] the first law, geometrically. Warming the chain changes every
        interval's entropy by 1/4G times the change of the derived
        distance between its endpoints — global heat and a local warm
        landscape alike. Part 22's z^2 statement is now a statement
        about d: the response of the derived geometry to heat.

What this does not do: the 2+1-dimensional case (part 28), where the RT
surface is a curve rather than a pair of points, remains an imported
dictionary; and nothing here makes the derived geometry obey a bulk
equation of motion without the geometric reasoning of parts 22 and 28.
"""
import math
import time

import numpy as np
from PIL import Image, ImageDraw

from observatory.quantum import region_entropy, mutual_information
from firstlaw import chain, gibbs, interval, local_gibbs, VF, N

# validated dark-mode categorical palette (dataviz slots 1-3)
C_BLUE, C_ORANGE, C_GREEN = (57, 135, 229), (217, 89, 38), (25, 158, 112)
C_GOLD = (200, 170, 60)
INK, MUTED, GRIDC = (195, 194, 183), (122, 122, 130), (38, 38, 44)
BG = (14, 14, 18)

TEMPS = (0.0, 0.005, 0.01, 0.02, 0.04)
SEPS = (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 320)
LENS = (4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 320)


D_FLOOR = 22.0   # -ln I beyond this, I < 3e-10 sits on the numerical floor


def valid(T, r):
    """Separations whose BTZ length stays above the mutual-information
    floor: I ~ exp(-2 pi T r / v) must stay well above 1e-12."""
    return 2 * math.pi * T * np.asarray(r, dtype=float) / VF < D_FLOOR


def block(i):
    return [i, i + 1]


def mi_distance(C, i, j):
    """Postulate 2 between two-site blocks starting at i and j."""
    return -math.log(mutual_information(C, block(i), block(j)))


def distance_curve(C, c0, seps, navg=4):
    """d(r), averaged over a few placements to wash out the chain's
    parity ripple."""
    out = []
    for r in seps:
        vals = [mi_distance(C, c0 - r // 2 - 1 + k, c0 - r // 2 - 1 + k + r)
                for k in range(navg)]
        out.append(float(np.mean(vals)))
    return np.array(out)


def btz_length(r, T):
    """Geodesic length between boundary points r apart in BTZ (T > 0)
    or AdS3 (T = 0), up to the cutoff constant."""
    r = np.asarray(r, dtype=float)
    if T <= 0:
        return 2 * np.log(r)
    a = math.pi * T / VF
    return 2 * np.log(np.sinh(a * r) / a)


def endpoint_distance(C, c0, ell):
    """Derived distance between the two blocks straddling an interval's
    two entangling cuts."""
    R = ell // 2
    return mi_distance(C, c0 - R - 1, c0 + R - 1)


def fit_line(x, y):
    A = np.vstack([x, np.ones_like(x)]).T
    (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(a), float(b)


def figure(rs, dcurves, ells, Sall, dall, alpha, c_eff, hz, fl, path):
    W, Ht = 1560, 640
    img = Image.new('RGB', (W, Ht), BG)
    d = ImageDraw.Draw(img)
    d.text((20, 12), 'PART 37 - RYU-TAKAYANAGI, MEASURED: entropies are '
           'geodesic lengths in the derived geometry', fill=INK)
    tcol = {0.0: INK, 0.005: C_GREEN, 0.01: C_BLUE, 0.02: C_ORANGE,
            0.04: C_GOLD}

    # (a) d(r): hyperbolic, then BTZ
    ax0, ay0, ax1, ay1 = 70, 90, 500, 520
    d.text((ax0, ay0 - 40), '[139] derived distance d = -ln I between '
           'blocks r apart.', fill=INK)
    d.text((ax0, ay0 - 24), 'lines: 2 ln r (vacuum) and the BTZ geodesic '
           '2 ln[sinh(pi T r/v)/(pi T/v)],', fill=INK)
    d.text((ax0, ay0 - 8), 'one additive constant each. points: measured.',
           fill=INK)
    dmin = min(dc.min() for dc in dcurves.values()) - 0.5
    dmax = D_FLOOR + 1.0

    def axy(r, dv):
        return (ax0 + (ax1 - ax0) * math.log(r / 2) / math.log(320 / 2),
                ay1 - (ay1 - ay0) * (dv - dmin) / (dmax - dmin))
    for r in (2, 8, 32, 128):
        px = axy(r, dmin)[0]
        d.line([(px, ay0), (px, ay1)], fill=GRIDC)
        d.text((px - 6, ay1 + 6), f'{r}', fill=MUTED)
    for dv in range(int(dmin) + 1, int(dmax) + 1, 2):
        py = axy(2, dv)[1]
        d.line([(ax0, py), (ax1, py)], fill=GRIDC)
        d.text((ax0 - 30, py - 6), f'{dv}', fill=MUTED)
    rr = np.geomspace(2, 320, 120)
    for T, dc in dcurves.items():
        ok = valid(T, rs) & (rs >= 8)
        b = float(np.mean((dc - btz_length(rs, T))[ok]))
        rr_ok = rr[valid(T, rr)]
        d.line([axy(x, y) for x, y in zip(rr_ok, btz_length(rr_ok, T) + b)],
               fill=tcol[T], width=1)
        for x, y, good in zip(rs, dc, valid(T, rs)):
            if not good:
                continue
            px, py = axy(x, y)
            d.ellipse([px - 4, py - 4, px + 4, py + 4], outline=tcol[T],
                      width=2)
    d.text((ax0, ay1 + 24), 'separation r (log scale). ink: T = 0; green '
           '0.005; blue 0.01; orange 0.02; gold 0.04', fill=MUTED)

    # (b) RT: S vs d, all T, one line
    bx0, by0, bx1, by1 = 590, 90, 1020, 520
    d.text((bx0, by0 - 40), '[140] S(interval) vs d(endpoints), every '
           'length, every T:', fill=INK)
    d.text((bx0, by0 - 24), f'one line, slope {alpha:.4f} = c/6 with c = '
           f'{c_eff:.3f} measured', fill=INK)
    d.text((bx0, by0 - 8), 'from the vacuum entropy. That slope is 1/4G.',
           fill=INK)
    dl = np.concatenate([dall[T] for T in TEMPS])
    Sl = np.concatenate([Sall[T] for T in TEMPS])
    x0, x1 = dl.min() - 0.3, dl.max() + 0.3
    y0, y1 = Sl.min() - 0.1, Sl.max() + 0.1

    def bxy(dv, sv):
        return (bx0 + (bx1 - bx0) * (dv - x0) / (x1 - x0),
                by1 - (by1 - by0) * (sv - y0) / (y1 - y0))
    for sv in np.arange(math.ceil(y0 * 2) / 2, y1, 0.5):
        py = bxy(x0, sv)[1]
        d.line([(bx0, py), (bx1, py)], fill=GRIDC)
        d.text((bx0 - 36, py - 6), f'{sv:.1f}', fill=MUTED)
    a, b = fit_line(dl, Sl)
    d.line([bxy(x0, a * x0 + b), bxy(x1, a * x1 + b)], fill=MUTED, width=1)
    for T in TEMPS:
        for dv, sv in zip(dall[T], Sall[T]):
            px, py = bxy(dv, sv)
            d.ellipse([px - 4, py - 4, px + 4, py + 4], outline=tcol[T],
                      width=2)
    d.text((bx0, by1 + 8), 'derived distance between the interval\'s '
           'endpoints (nats)', fill=MUTED)
    d.text((bx0, by1 + 24), 'up: entanglement entropy of the interval (nats)',
           fill=MUTED)

    # (c) the first law geometrically
    cx0, cy0, cx1, cy1 = 1110, 90, 1380, 360
    d.text((cx0, cy0 - 40), '[142] dS vs (1/4G) dd for', fill=INK)
    d.text((cx0, cy0 - 24), 'global heat (rings) and the', fill=INK)
    d.text((cx0, cy0 - 8), 'warm landscape (dots).', fill=INK)
    gx, gy, lx_, ly_ = fl
    allv = np.concatenate([gx, gy, lx_, ly_])
    allv = allv[allv > 0]
    lo, hi = allv.min() / 1.5, allv.max() * 1.5

    def cxy(u, w):
        return (cx0 + (cx1 - cx0) * math.log(u / lo) / math.log(hi / lo),
                cy1 - (cy1 - cy0) * math.log(w / lo) / math.log(hi / lo))
    for dec in (1e-3, 1e-2, 1e-1, 1.0):
        if lo < dec < hi:
            d.line([(cx0, cxy(lo, dec)[1]), (cx1, cxy(lo, dec)[1])], fill=GRIDC)
            d.text((cx0 - 40, cxy(lo, dec)[1] - 6), f'{dec:g}', fill=MUTED)
    d.line([cxy(lo, lo), cxy(hi, hi)], fill=MUTED, width=1)
    for u, w in zip(lx_, ly_):
        if u > 0 and w > 0:
            px, py = cxy(u, w)
            d.ellipse([px - 2, py - 2, px + 2, py + 2], fill=C_ORANGE)
    for u, w in zip(gx, gy):
        if u > 0 and w > 0:
            px, py = cxy(u, w)
            d.ellipse([px - 4, py - 4, px + 4, py + 4], outline=C_BLUE,
                      width=2)
    d.text((cx0, cy1 + 8), '(1/4G) x change of derived endpoint', fill=MUTED)
    d.text((cx0, cy1 + 24), 'distance; up: dS. log-log, line: equal.',
           fill=MUTED)

    # (d) the horizon, in words
    dx0, dy0 = 1110, 410
    lines = [
        ('[141] the horizon:', INK),
        ('beyond r ~ v/(pi T) the derived', INK),
        ('distance grows linearly - the', INK),
        ('geodesic runs along a horizon.', INK),
        (f'horizon length per unit boundary', MUTED),
        (f'length, over 4G: {hz[0]:.4f}', MUTED),
        (f'thermal entropy density: {hz[1]:.4f}', MUTED),
        (f'(CFT: pi c T/(3 v) = {hz[2]:.4f} at T = {hz[3]})', MUTED),
        ('', INK),
        ('installed in parts 22-28: the dictionary.', C_ORANGE),
        ('measured here: the dictionary, on the chain.', C_GREEN),
    ]
    for i, (txt, col) in enumerate(lines):
        d.text((dx0, dy0 + i * 17), txt, fill=col)
    img.save(path)


def main():
    t00 = time.time()
    print('=' * 68)
    print('PART 37: RYU-TAKAYANAGI, MEASURED')
    print('=' * 68)
    print('Matter: the critical fermion chain of part 22 (N = %d, v = %g).' % (N, VF))
    print('Geometry: postulate 2, d = -ln I between two-site blocks.')
    print('Entropies: exact (Gaussian state). The dictionary relates them.')
    print()

    H, w, v = chain()
    c0 = N // 2
    Cs = {T: gibbs(w, v, T) for T in TEMPS}
    C0 = Cs[0.0]

    # independent c from the vacuum entropy
    ls = np.array([8, 16, 32, 64, 128, 256])
    Ss = np.array([region_entropy(C0, interval(c0, l // 2)) for l in ls])
    c_eff = 3 * np.polyfit(np.log(ls), Ss, 1)[0]

    # [139] the derived geometry
    rs = np.array(SEPS, dtype=float)
    dcurves = {T: distance_curve(Cs[T], c0, SEPS) for T in TEMPS}
    print('[139] the derived geometry, d(r) = -ln I:')
    slope0 = np.polyfit(np.log(rs[rs >= 8]), dcurves[0.0][rs >= 8], 1)[0]
    print(f'     vacuum: d = {slope0:.3f} ln r + const over r = 8..320 '
          f'(AdS3 geodesic: 2 ln r)')
    short = rs < 8
    for T in TEMPS[1:]:
        ok = valid(T, rs)
        pred = btz_length(rs, T)
        b = float(np.mean((dcurves[T] - pred)[ok & ~short]))
        res = dcurves[T] - pred - b
        rms = float(np.sqrt(np.mean(res[ok & ~short] ** 2)))
        big = (rs > 2 * VF / (math.pi * T)) & ok
        if big.sum() >= 2:
            lin = np.polyfit(rs[big], dcurves[T][big], 1)[0]
            lin_txt = (f'; large-r slope {lin:.4f} vs 2 pi T/v = '
                       f'{2 * math.pi * T / VF:.4f}')
        else:
            lin_txt = ''
        drop = int((~ok).sum())
        drop_txt = f' ({drop} points past the MI floor dropped)' if drop else ''
        print(f'     T = {T:.3f}: BTZ form 2 ln[sinh(pi T r/v)/(pi T/v)] + '
              f'{b:.3f}: rms residual {rms:.3f} nats over r = 8..320'
              f'{lin_txt}{drop_txt}')
    res0 = dcurves[0.0] - btz_length(rs, 0.0)
    res0 -= res0[~short].mean()
    print(f'     short range (r < 8): the lattice shows — residuals '
          f'{", ".join(f"{x:+.2f}" for x in res0[short])} nats at r = '
          f'{", ".join(str(int(x)) for x in rs[short])}')
    print('     -> logarithmic at short range, linear beyond v/(pi T):')
    print('        the derived space is AdS3 in the vacuum and BTZ when')
    print('        warm, with the boundary points at one fixed cutoff.')
    print()

    # [140] RT
    Sall, dall, Lall = {}, {}, {}
    for T in TEMPS:
        ls_ok = [l for l in LENS if valid(T, l)]
        Lall[T] = np.array(ls_ok, dtype=float)
        Sall[T] = np.array([region_entropy(Cs[T], interval(c0, l // 2))
                            for l in ls_ok])
        dall[T] = np.array([endpoint_distance(Cs[T], c0, l) for l in ls_ok])
    dl = np.concatenate([dall[T] for T in TEMPS])
    Sl = np.concatenate([Sall[T] for T in TEMPS])
    alpha, beta = fit_line(dl, Sl)
    resid = Sl - (alpha * dl + beta)
    r_all = float(np.corrcoef(dl, Sl)[0, 1])
    print('[140] Ryu-Takayanagi: S(interval) against d(endpoints),')
    print(f'     {len(LENS)} lengths x {len(TEMPS)} temperatures, {len(dl)} '
          f'points above the MI floor:')
    print(f'     one line: S = {alpha:.4f} d + {beta:.3f}, r = {r_all:.5f}, '
          f'rms residual {np.sqrt(np.mean(resid ** 2)):.4f} nats')
    for T in TEMPS:
        a_t, _ = fit_line(dall[T], Sall[T])
        print(f'       T = {T:.3f}: slope {a_t:.4f}')
    print(f'     slope predicted by c/6 with c measured from the vacuum '
          f'entropy ({c_eff:.4f}): {c_eff / 6:.4f}')
    print('     -> entropies are geodesic lengths in the derived geometry,')
    print('        one constant of proportionality for every interval at')
    print('        every temperature. That constant is 1/4G (Brown-')
    print('        Henneaux: 1/4G = c/6 when lengths are in these units).')
    print('        The dictionary parts 22-28 installed is, on this chain,')
    print('        a measurement.')
    print()

    # [141] the horizon
    T = 0.02
    big = (rs > 2 * VF / (math.pi * T)) & valid(T, rs)
    dslope = np.polyfit(rs[big], dcurves[T][big], 1)[0]
    ells = Lall[T]
    bigl = ells > 2 * VF / (math.pi * T)
    sdens = np.polyfit(ells[bigl], Sall[T][bigl], 1)[0]
    cft_s = math.pi * c_eff * T / (3 * VF)
    hz = (alpha * dslope, sdens, cft_s, T)
    print(f'[141] the horizon (T = {T}):')
    print(f'     derived distance per unit separation at large r: '
          f'{dslope:.4f} (BTZ: 2 pi T/v = {2 * math.pi * T / VF:.4f})')
    print(f'     times 1/4G: {alpha * dslope:.4f}; thermal entropy density '
          f'measured: {sdens:.4f}; CFT pi c T/(3v): {cft_s:.4f}')
    print('     -> a geodesic between far points runs along a horizon in')
    print('        the derived geometry, and the thermal entropy is that')
    print('        horizon\'s length over 4G: Bekenstein-Hawking, measured')
    print('        in a geometry nobody drew.')
    print()

    # [142] the first law, geometrically
    gx, gy = [], []
    S0 = dict(zip(Lall[0.0], Sall[0.0]))
    d0 = dict(zip(Lall[0.0], dall[0.0]))
    for T in TEMPS[1:]:
        for l, S_T, d_T in zip(Lall[T], Sall[T], dall[T]):
            dS = S_T - S0[l]
            dd = d_T - d0[l]
            if dS > 2e-3:
                gx.append(alpha * dd)
                gy.append(dS)
    gx, gy = np.array(gx), np.array(gy)
    ratio_g = float(np.mean(gy / gx))
    j = np.arange(N)
    T0 = 0.010
    Tprof = T0 + 0.035 * np.exp(-(j - (c0 - 260)) ** 2 / (2 * 70.0 ** 2)) \
        + 0.022 * np.exp(-(j - (c0 + 280)) ** 2 / (2 * 95.0 ** 2))
    C1 = local_gibbs(H, Tprof)
    Cref = gibbs(w, v, T0)
    R = 12
    cs = np.arange(c0 - 560, c0 + 581, 6)
    lx_, ly_ = [], []
    for c in cs:
        A = interval(int(c), R)
        dS = region_entropy(C1, A) - region_entropy(Cref, A)
        dd = mi_distance(C1, int(c) - R - 1, int(c) + R - 1) \
            - mi_distance(Cref, int(c) - R - 1, int(c) + R - 1)
        lx_.append(alpha * dd)
        ly_.append(dS)
    lx_, ly_ = np.array(lx_), np.array(ly_)
    sel = ly_ > 0.015
    ratio_l = float(np.mean(ly_[sel] / lx_[sel]))
    r_l = float(np.corrcoef(lx_, ly_)[0, 1])
    print('[142] the first law, geometrically: dS = (1/4G) x (change of')
    print('      the derived distance between the interval\'s endpoints)')
    print(f'     global heat, {len(gx)} (length, T) pairs: dS / [(1/4G) dd] = '
          f'{ratio_g:.3f} +/- {np.std(gy / gx):.3f}, r = '
          f'{np.corrcoef(gx, gy)[0, 1]:.4f}')
    print(f'     warm landscape (two warm regions on T = {T0}), sliding '
          f'interval of {2 * R}: ratio {ratio_l:.3f}, r = {r_l:.4f}')
    print('     -> heat moves the boundary points apart in the derived')
    print('        geometry, and every interval\'s entropy follows the')
    print('        geodesic at 1/4G. Part 22 read its x^2 law through the')
    print('        dictionary; here the geodesic lengths are measured, and')
    print('        the same statement is about the geometry directly.')
    print()
    print('     not done here: the 2+1-dimensional case of part 28, where')
    print('     the RT surface is a curve, keeps its imported dictionary;')
    print('     and no equation of motion for the derived geometry is')
    print('     derived without the geometric reasoning of parts 22 and 28.')

    figure(rs, dcurves, LENS, Sall, dall, alpha, c_eff, hz,
           (gx, gy, lx_, ly_), 'films/rt.png')
    print(f'\n     films/rt.png  ({time.time() - t00:.0f}s)')


if __name__ == '__main__':
    main()
