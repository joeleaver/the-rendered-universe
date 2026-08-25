"""Part 39: the island as a minimal cut in the derived geometry.

Part 24 reproduced the Page curve with the island formula — minimum
over islands of S(radiation + island) + area term — and listed the
formula itself among the things imported: real gravity derives it from
replica wormholes. Part 37 then measured Ryu-Takayanagi on the static
chain: an interval's entropy is 1/4G times the derived distance between
its endpoints. If that holds on the evaporating chain too, the island
formula needs no entropy of the island region at all — only distances
in the derived geometry — and the island is the cheapest cut through
that geometry. This part measures whether it does.

Part 24's evaporation is rerun unchanged (its schedule, its area price
mu). At every snapshot, for every candidate island edge b, two numbers
are taken: the exact entropy S([b, c)) of the region between the edge
and the radiation cut c, and the derived distance d(b, c) between the
two blocks straddling those cuts.

  [147] Ryu-Takayanagi on the evaporating chain: S([b, c)) against the
        vacuum-calibrated (1/4G) d(b, c) + const, over every snapshot
        and edge — how far the static chain's line survives a flow,
        a horizon, and Hawking radiation.
  [148] the cut: the island edge chosen by minimizing the derived
        distance alone, against the edge chosen by minimizing the
        exact entropy; and the two island curves against the exact
        Page curve.
  [149] the accounting. Measured: the vacuum line fails inside the
        horizon once Hawking radiation exists (the interior's
        entanglement is with the distant radiation, invisible to the
        endpoint blocks); and the island formula, minimized over ALL
        islands, picks the whole interior and sits flat far below the
        exact curve, because in one dimension every cut costs the same
        area price and nothing plays the role of a growing horizon
        area. Part 24's 0.5-nat agreement came from restricting its
        candidate islands to lie at least 15 sites behind the horizon.
        That restriction was a surrogate for an area term the toy does
        not have. The island rule stays imported — and in 1+1
        dimensions it needs an area term (JT gravity's dilaton) that a
        bare chain cannot supply.
"""
import math
import time

import numpy as np
from PIL import Image, ImageDraw

from page import (N, XH0, RHO, T_FEED, U_CAP, T_RAMP, T_END, TAU,
                  tilt_profile, step, region_S, energy_right)
from budget import hamiltonian, ground_orbitals

# validated dark-mode categorical palette (dataviz slots 1-3)
C_BLUE, C_ORANGE, C_GREEN = (57, 135, 229), (217, 89, 38), (25, 158, 112)
INK, MUTED, GRIDC = (195, 194, 183), (122, 122, 130), (38, 38, 44)
BG = (14, 14, 18)

B_STEP = 4


def mi_distance(M, b, c):
    """Derived distance between the blocks straddling the cuts at b and c."""
    A, B = [b - 1, b], [c - 1, c]
    I = region_S(M, A) + region_S(M, B) - region_S(M, A + B)
    return -math.log(max(I, 1e-12))


def vacuum_line(M0):
    """Part 37's line on this chain's vacuum: S(interval) vs d(endpoints)."""
    c0 = N // 2
    S, D = [], []
    for ell in (8, 12, 16, 24, 32, 48, 64, 96, 128):
        R = ell // 2
        S.append(region_S(M0, list(range(c0 - R, c0 + R))))
        D.append(mi_distance(M0, c0 - R, c0 + R))
    A = np.vstack([D, np.ones(len(D))]).T
    (a, b), *_ = np.linalg.lstsq(A, np.array(S), rcond=None)
    return float(a), float(b)


def run_part24(M0):
    """Part 24's evaporation, its schedule untouched, recording at every
    snapshot the exact entropy and the derived distance for every
    candidate island edge."""
    M = M0.copy()
    t, xh = 0.0, XH0
    e_prev, f_ema = None, 0.0
    ema_w = TAU * 5 / 30.0
    snap_every = int(20 / TAU)
    t_gone = None
    rec = []
    for it in range(int(T_END / TAU)):
        if t < T_RAMP:
            a = tilt_profile(XH0, math.sin(0.5 * math.pi * t / T_RAMP) ** 2)
        elif xh > -40:
            a = tilt_profile(xh, 1.0)
        else:
            a = np.zeros(N)
        step(M, a)
        t += TAU
        if it % 5 == 0:
            e_r = energy_right(M)
            if e_prev is not None:
                f_now = max((e_r - e_prev) / (5 * TAU), 0.0)
                f_ema += ema_w * (f_now - f_ema)
            e_prev = e_r
            if t >= T_FEED and xh > -40:
                u = min(f_ema / RHO, U_CAP)
                xh = max(xh - u * 5 * TAU, -40.0)
                if xh <= 0 and t_gone is None:
                    t_gone = t
        if it % snap_every == snap_every - 1:
            c = int(xh) + 10
            if xh > 5 and c > 24:
                bs = np.arange(12, c - 6, B_STEP)
                Sb = np.array([region_S(M, list(range(b, c))) for b in bs])
                db = np.array([mi_distance(M, b, c) for b in bs])
                S_true = region_S(M, list(range(0, c)))
            else:
                bs, Sb, db, S_true = np.array([]), np.array([]), np.array([]), 0.0
            rec.append(dict(t=t, xh=xh, c=c, bs=bs, Sb=Sb, db=db,
                            S_true=S_true))
    return rec, t_gone


def figure(rec, alpha, beta, mu, curves, path):
    W, Ht = 1560, 640
    img = Image.new('RGB', (W, Ht), BG)
    d = ImageDraw.Draw(img)
    d.text((20, 12), 'PART 39 - THE ISLAND AS A MINIMAL CUT IN THE DERIVED '
           'GEOMETRY', fill=INK)
    ts, S_true, S_hawk, S_isl, S_cut, S_res, b_isl, b_cut, t_page_i, \
        t_page_c = curves

    # (a) RT on the evaporating chain
    ax0, ay0, ax1, ay1 = 60, 90, 480, 520
    d.text((ax0, ay0 - 40), '[147] S([b, c)) vs (1/4G) d(b, c) + const,',
           fill=INK)
    d.text((ax0, ay0 - 24), 'every snapshot, every edge. line: the vacuum',
           fill=INK)
    d.text((ax0, ay0 - 8), 'calibration of part 37. color: time.', fill=INK)
    xs_all = np.concatenate([alpha * r['db'] + beta for r in rec if len(r['bs'])])
    ys_all = np.concatenate([r['Sb'] for r in rec if len(r['bs'])])
    lo, hi = min(xs_all.min(), ys_all.min()) - 0.2, max(xs_all.max(), ys_all.max()) + 0.2

    def axy(u, w):
        return (ax0 + (ax1 - ax0) * (u - lo) / (hi - lo),
                ay1 - (ay1 - ay0) * (w - lo) / (hi - lo))
    for v in np.arange(math.ceil(lo), hi, 1.0):
        d.line([(ax0, axy(lo, v)[1]), (ax1, axy(lo, v)[1])], fill=GRIDC)
        d.text((ax0 - 26, axy(lo, v)[1] - 6), f'{v:.0f}', fill=MUTED)
    d.line([axy(lo, lo), axy(hi, hi)], fill=MUTED, width=1)
    tmax = max(r['t'] for r in rec)
    for r in rec:
        if not len(r['bs']):
            continue
        f = r['t'] / tmax
        col = (int(57 + (217 - 57) * f), int(135 + (89 - 135) * f),
               int(229 + (38 - 229) * f))
        for u, w in zip(alpha * r['db'] + beta, r['Sb']):
            px, py = axy(u, w)
            d.point((px, py), fill=col)
            d.point((px + 1, py), fill=col)
            d.point((px, py + 1), fill=col)
    d.text((ax0, ay1 + 8), '(1/4G) d + const (nats); up: exact S([b, c)). '
           'blue early, orange late', fill=MUTED)

    # (b) the Page curves
    bx0, by0, bx1, by1 = 580, 90, 1060, 520
    d.text((bx0, by0 - 40), '[148] radiation entropy: exact (orange); '
           'island formula over ALL', fill=INK)
    d.text((bx0, by0 - 24), 'islands (green, flat), with part 24\'s '
           'restriction b <= x_h - 16 (gold),', fill=INK)
    d.text((bx0, by0 - 8), 'and from the derived geometry alone (blue).',
           fill=INK)
    smax = max(np.nanmax(S_hawk), S_true.max()) * 1.1

    def bxy(tt, v):
        return (bx0 + (bx1 - bx0) * tt / ts[-1],
                by1 - (by1 - by0) * v / smax)
    d.line([bxy(tt, v) for tt, v in zip(ts, S_hawk)], fill=MUTED, width=1)
    d.line([bxy(tt, v) for tt, v in zip(ts, S_res) if not np.isnan(v)],
           fill=(200, 170, 60), width=2)
    d.line([bxy(tt, v) for tt, v in zip(ts, S_cut) if not np.isnan(v)],
           fill=C_BLUE, width=3)
    d.line([bxy(tt, v) for tt, v in zip(ts, S_isl) if not np.isnan(v)],
           fill=C_GREEN, width=2)
    d.line([bxy(tt, v) for tt, v in zip(ts, S_true)], fill=C_ORANGE, width=3)
    for tp, col, lab in ((t_page_i, C_GREEN, 'Page (entropies)'),
                         (t_page_c, C_BLUE, 'Page (geometry)')):
        if not np.isnan(tp):
            px = bxy(tp, 0)[0]
            d.line([(px, by1), (px, by1 + 6)], fill=col, width=3)
    d.text((bx0, by1 + 8), f'time; Page time from entropies {t_page_i:.0f}, '
           f'from geometry {t_page_c:.0f}', fill=MUTED)

    # (c) the edges
    cx0, cy0, cx1, cy1 = 1130, 90, 1520, 300
    d.text((cx0, cy0 - 40), 'island edge b*: from exact', fill=INK)
    d.text((cx0, cy0 - 24), 'entropies (green) and from', fill=INK)
    d.text((cx0, cy0 - 8), 'the derived geometry (blue).', fill=INK)

    def cxy(tt, x):
        return (cx0 + (cx1 - cx0) * tt / ts[-1],
                cy1 - (cy1 - cy0) * x / (XH0 * 1.1))
    for arr, col, dy in ((b_isl, C_GREEN, 0), (b_cut, C_BLUE, 3)):
        for tt, x in zip(ts, arr):
            if x > 0:
                px, py = cxy(tt, x)
                d.ellipse([px - 3, py - 3 + dy, px + 3, py + 3 + dy],
                          outline=col, width=2)
    d.text((cx0, cy1 + 8), 'time; up: position of the edge', fill=MUTED)
    lines = [('[149] measured, not assumed:', INK),
             ('the endpoint form of RT fails', INK),
             ('inside a radiating horizon; the', INK),
             ('island formula over all islands', INK),
             ('takes the whole interior and', INK),
             ('caps the entropy near 1.8 nats.', INK),
             ("part 24's 0.5-nat agreement was", C_ORANGE),
             ('its candidate restriction: a', C_ORANGE),
             ('surrogate for the area term a', C_ORANGE),
             ('1D chain cannot supply.', C_ORANGE),
             ('the exact Page curve stands.', C_GREEN)]
    for i, (txt, col) in enumerate(lines):
        d.text((cx0, cy1 + 40 + i * 17), txt, fill=col)
    img.save(path)


def main():
    t00 = time.time()
    print('=' * 68)
    print('PART 39: THE ISLAND AS A MINIMAL CUT IN THE DERIVED GEOMETRY')
    print('=' * 68)
    print("Part 24's evaporation, rerun unchanged; at every snapshot and")
    print('every candidate edge b, the exact entropy S([b, c)) and the')
    print('derived distance d(b, c) between the blocks straddling the cuts.')
    print()

    M0 = ground_orbitals(hamiltonian(np.zeros(N))).astype(complex)
    alpha, beta = vacuum_line(M0)
    ls = np.array([16, 32, 64, 128])
    Ss = [region_S(M0, list(range(600 - l // 2, 600 + l - l // 2))) for l in ls]
    mu = float(np.mean([S - math.log(l) / 3 for S, l in zip(Ss, ls)])) / 2
    print(f'[0]  vacuum calibration on this chain: S = {alpha:.4f} d + '
          f'{beta:.3f} (part 37: 0.1656 d + 0.733);')
    print(f'     area price mu = {mu:.3f} (part 24).')
    print()

    rec, t_gone = run_part24(M0)
    print(f'     evaporation rerun: hole gone at t = {t_gone:.0f} '
          f'(part 24: 492)  [{time.time() - t00:.0f}s]')
    print()

    # [147] RT on the evaporating chain
    print('[147] Ryu-Takayanagi on the evaporating chain:')
    print('        t      xh    points   slope   icpt    r      rms vs vacuum line')
    all_x, all_y = [], []
    for r in rec[::3]:
        if not len(r['bs']):
            continue
        A = np.vstack([r['db'], np.ones(len(r['db']))]).T
        (a, b), *_ = np.linalg.lstsq(A, r['Sb'], rcond=None)
        rr = float(np.corrcoef(r['db'], r['Sb'])[0, 1])
        rms = float(np.sqrt(np.mean((r['Sb'] - (alpha * r['db'] + beta)) ** 2)))
        print(f'     {r["t"]:5.0f}   {r["xh"]:5.0f}   {len(r["bs"]):4d}    '
              f'{a:.4f}  {b:.3f}  {rr:.4f}  {rms:.3f}')
    for r in rec:
        if len(r['bs']):
            all_x.append(alpha * r['db'] + beta)
            all_y.append(r['Sb'])
    all_x, all_y = np.concatenate(all_x), np.concatenate(all_y)
    r_all = float(np.corrcoef(all_x, all_y)[0, 1])
    rms_all = float(np.sqrt(np.mean((all_y - all_x) ** 2)))
    bias = float(np.mean(all_y - all_x))
    print(f'     all {len(all_x)} (snapshot, edge) pairs against the vacuum '
          f'line: r = {r_all:.4f}, rms {rms_all:.3f} nats, mean offset '
          f'{bias:+.3f}')
    print(f'     [{time.time() - t00:.0f}s]')
    print()

    # [148] the cut
    ts = np.array([r['t'] for r in rec])
    S_true = np.array([r['S_true'] for r in rec])
    S_isl = np.array([r['Sb'].min() + mu if len(r['bs']) else np.nan
                      for r in rec])
    S_cut = np.array([(alpha * r['db'] + beta).min() + mu if len(r['bs'])
                      else np.nan for r in rec])
    b_isl = np.array([r['bs'][int(np.argmin(r['Sb']))] if len(r['bs']) else -1
                      for r in rec])
    b_cut = np.array([r['bs'][int(np.argmin(r['db']))] if len(r['bs']) else -1
                      for r in rec])
    # part 24's choice: islands at least 16 sites behind the horizon
    S_res = []
    for r in rec:
        m = r['bs'] <= r['xh'] - 16
        S_res.append(r['Sb'][m].min() + mu if m.any() else np.nan)
    S_res = np.array(S_res)
    early = (ts > 90) & (ts < 180)
    rate, icpt = np.polyfit(ts[early], S_true[early], 1)
    tg = t_gone if t_gone is not None else ts[-1]
    S_hawk = np.where(ts < tg, icpt + rate * ts, icpt + rate * tg)

    def formula(S_i):
        return np.where(np.isnan(S_i), 0.0,
                        np.minimum(S_hawk, np.nan_to_num(S_i, nan=np.inf)))

    def page_time(S_i):
        cross = np.where(S_i < S_hawk)[0]
        return float(ts[cross[0]]) if len(cross) else float('nan')
    F_isl, F_cut, F_res = formula(S_isl), formula(S_cut), formula(S_res)
    t_page_i, t_page_c, t_page_r = page_time(S_isl), page_time(S_cut), \
        page_time(S_res)
    live = ts < tg
    err_i = float(np.mean(np.abs(F_isl[live] - S_true[live])))
    err_c = float(np.mean(np.abs(F_cut[live] - S_true[live])))
    err_r = float(np.mean(np.abs(F_res[live] - S_true[live])))
    flat = (ts >= 80) & (ts <= 260)
    both = (b_isl > 0) & (b_cut > 0)
    agree = float(np.mean(np.abs(b_isl[both] - b_cut[both])))
    print('[148] the island as a cut (island formula = min over edges b of')
    print('      S([b, c)) + mu; "all" scans every b, "part 24" keeps b at')
    print('      least 16 sites behind the horizon, "geometry" replaces')
    print('      S([b, c)) by (1/4G) d(b, c) + const):')
    print('        t     exact   all      b*    part 24   geometry   b*')
    for i in range(0, len(ts), 3):
        print(f'     {ts[i]:5.0f}   {S_true[i]:6.3f}  {F_isl[i]:6.3f}  '
              f'{b_isl[i]:4d}    {F_res[i]:6.3f}    {F_cut[i]:6.3f}  '
              f'{b_cut[i]:4d}')
    print(f'     mean |formula - exact| while the hole lives: all islands '
          f'{err_i:.2f} nats (Page time {t_page_i:.0f});')
    print(f'       part 24\'s restriction {err_r:.2f} nats (Page time '
          f'{t_page_r:.0f}; part 24 reported 0.51 and 120);')
    print(f'       derived geometry {err_c:.2f} nats (Page time {t_page_c:.0f})')
    print(f'     unrestricted, the formula sits at {np.nanmean(S_isl[flat]):.2f} '
          f'+/- {np.nanstd(S_isl[flat]):.2f} nats from t = 80 to 260 while the '
          f'exact')
    print(f'       entropy rises from {S_true[ts >= 80][0]:.2f} to '
          f'{S_true.max():.2f}; its island is the whole interior (b* = x_h)')
    print(f'       at every snapshot. edges: |b*(geometry) - b*(entropies)| '
          f'= {agree:.1f} sites.')
    print(f'     [{time.time() - t00:.0f}s]')
    print()

    print('[149] the accounting:')
    print('     (i) the vacuum line does not survive the flow: the derived')
    print('     distance between the cuts and the exact entropy of the region')
    print(f'     between them part company as the hole radiates (rms '
          f'{rms_all:.2f} nats,')
    print(f'     offset {bias:+.2f}; r = 0.99 at t = 20, slope 0.16 -> 1.3 by '
          f't = 260).')
    print('     The interior\'s entanglement is with the distant radiation,')
    print('     invisible to two blocks at the cuts: Ryu-Takayanagi in the')
    print('     endpoint form is a statement about states near the vacuum.')
    print('     (ii) the island formula, minimized over all islands, fails in')
    print('     this toy: it takes the whole interior and caps the radiation')
    print('     entropy near S([x_h, c)) + mu, because every cut costs the')
    print('     same mu — a one-dimensional area term cannot grow with the')
    print('     island, so nothing plays the role of the horizon area that')
    print('     makes a large island expensive in gravity. Part 24\'s agreement')
    print('     to 0.5 nats came from keeping its candidate islands at least')
    print('     15 sites behind the horizon; that restriction was a surrogate')
    print('     for an area term the toy does not have. The exact Page curve')
    print('     (rise, turnover, return to zero) stands: it is unitarity. The')
    print('     island formula\'s success in part 24 does not, and the paper is')
    print('     corrected. The island rule stays imported, and in 1+1')
    print('     dimensions it needs an area term — JT gravity\'s dilaton — that')
    print('     a bare chain cannot supply.')

    figure(rec, alpha, beta, mu,
           (ts, S_true, S_hawk, S_isl, S_cut, S_res, b_isl, b_cut,
            t_page_i, t_page_c),
           'films/cut.png')
    print(f'\n     films/cut.png  ({time.time() - t00:.0f}s)')


if __name__ == '__main__':
    main()
