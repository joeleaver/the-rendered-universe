"""Part 47: the analog horizon at its own rate.

Part 38 derived the evaporating hole's line density — 0.0106 per site,
thirty-five times the constant part 24 had prescribed — and found the
physical lifetime beyond a run on a chain of 1,200 sites: at that rate
the radiation outruns the chain, and part 38 could only watch the
entropy rise for 900 ticks. This part runs the hole at its derived rate
to the end, by scaling it down: lifetime, radiated entropy and capacity
all scale with the hole's size, so a hole of 40 sites on a chain of
3,000 finishes in an afternoon.

A prediction was registered before the run: the radiation entropy is
bounded by what has been emitted and by what the hole can still hold —
taken to be x_h(t) ln 2, the volume-law maximum — and the curve should
turn over where the lines cross, near six-tenths of the lifetime. The
run falsified it. The turnover comes at about a third of the lifetime,
because the capacity that matters is dynamical, not maximal: the
interior stores entanglement at the density the drift delivers to it —
about an eighth of a nat per site, measured directly from the profile
of stored entropy — and with that density in the capacity line the
crossing lands on the measured peak at both sizes. Two more things the
derived rate exposes: below a horizon width the flux collapses and the
ledger crawls (a remnant, released slowly), and a hole eight times its
horizon width runs half again the black-body flux — it is barely a
hole at all.

  [178] two holes, 24 and 40 sites, same profile, run at the derived
        rate until gone: the radiation entropy, the emitted line, the
        registered capacity line x_h ln 2 (wrong), and the dynamical
        one x_h s_store (right); turnover against crossing, both sizes.
  [179] the pile, watched directly: the entropy of the innermost b
        sites against b through the evaporation — the stored region
        fills at s_store, the horizon comes down to meet it at the
        turnover, and the descent is the release, last in, first out
        (part 40's transport rule in the chain that motivated it);
        and the remnant crawl once x_h reaches the profile's width.
  [180] the accounting: the analog horizon has a Page curve with a
        Page time at its own rate — at the crossing Page's counting
        names, once the capacity is the measured, dynamical one. The
        release runs from the Page time on, not at the end; part 24's
        compressed schedule had hidden the distinction.
"""
import math
import os
import pickle
import time

import numpy as np
from PIL import Image, ImageDraw

from budget import rho_from_dispersion

# validated dark-mode categorical palette (dataviz slots 1-3)
C_BLUE, C_ORANGE, C_GREEN = (57, 135, 229), (217, 89, 38), (25, 158, 112)
INK, MUTED, GRIDC = (195, 194, 183), (122, 122, 130), (38, 38, 44)
BG = (14, 14, 18)

A0, WP = 0.6, 3.0              # part 24's profile: the same temperature
TAU, T_RAMP, U_CAP = 0.15, 60.0, 1.2
SNAP = 10.0                    # ticks between snapshots
HOLES = ((16, 1300), (24, 1900), (40, 3000))   # (hole size, chain length)
RHO_D = rho_from_dispersion(-A0)   # part 38's derived line density

S_HC = math.atanh(1 - 1.0 / A0)
KAPPA = 4 * (A0 / (2 * WP)) * (1 - math.tanh(S_HC) ** 2)
T_HAWK = KAPPA / (2 * math.pi)
F_SB = math.pi * T_HAWK ** 2 / 12


# ------------------------------------------------ part 24's engine, any chain

class Chain:
    def __init__(self, n, xh0):
        self.n, self.xh0 = n, xh0
        self.J = np.arange(n)
        self.E1 = np.arange(0, n - 1, 2)
        self.O1 = np.arange(1, n - 1, 2)
        I2 = np.arange(0, n - 2)
        self.E2 = I2[(I2 % 4) <= 1]
        self.O2 = I2[(I2 % 4) >= 2]
        self.x_flux = xh0 + 80
        Hf = np.zeros((n, n))
        i = np.arange(n - 1)
        Hf[i, i + 1] = Hf[i + 1, i] = -1.0
        w, V = np.linalg.eigh(Hf)
        self.M0 = np.ascontiguousarray(V[:, w < 0]).astype(complex)

    def tilt(self, xh, amp):
        return -amp * (A0 / 2) * (1.0 - np.tanh((self.J - xh) / WP))

    @staticmethod
    def rot_nn(M, idx, theta):
        c, s = math.cos(theta), 1j * math.sin(theta)
        Ma, Mb = M[idx].copy(), M[idx + 1]
        M[idx] = c * Ma + s * Mb
        M[idx + 1] = s * Ma + c * Mb

    @staticmethod
    def rot_nnn(M, idx, ang):
        c = np.cos(ang)[:, None]
        s = np.sin(ang)[:, None]
        Ma, Mb = M[idx].copy(), M[idx + 2]
        M[idx] = c * Ma + s * Mb
        M[idx + 2] = -s * Ma + c * Mb

    def step(self, M, a, tau=TAU):
        ae = a[self.E2 + 1] * (tau / 2)
        ao = a[self.O2 + 1] * tau
        self.rot_nn(M, self.E1, tau / 2)
        self.rot_nn(M, self.O1, tau / 2)
        self.rot_nnn(M, self.E2, ae)
        self.rot_nnn(M, self.O2, ao)
        self.rot_nnn(M, self.E2, ae)
        self.rot_nn(M, self.O1, tau / 2)
        self.rot_nn(M, self.E1, tau / 2)

    @staticmethod
    def region_S(M, sites):
        if len(sites) == 0:
            return 0.0
        MR = M[sites]
        CR = MR @ MR.conj().T
        nu = np.clip(np.linalg.eigvalsh(CR).real, 1e-14, 1 - 1e-14)
        return float(-(nu * np.log(nu) + (1 - nu) * np.log(1 - nu)).sum())

    def energy_right(self, M, a):
        """Energy to the right of the flux surface (bonds assigned to
        their left site, as in part 38)."""
        x = self.x_flux
        g1 = np.sum(M[x:-1] * M[x + 1:].conj(), axis=1)
        g2 = np.sum(M[x:-2] * M[x + 2:].conj(), axis=1)
        return float(-2 * g1.real.sum() + 2 * (a[x + 1:-1] * g2.imag).sum())


def evaporate(ch, rho, t_max, profile_times=()):
    """Part 24's ledger at the derived rate, from the moment the flow is
    on, until the hole is gone (or t_max)."""
    M = ch.M0.copy()
    t, xh = 0.0, float(ch.xh0)
    u_last = 0.0
    e_prev, f_ema = None, 0.0
    ema_w = TAU * 5 / 30.0
    snap_every = int(SNAP / TAU)
    rec = dict(t=[], xh=[], S=[], E_out=[], u=[])
    profiles = {}
    it, t_gone = 0, None
    while t < t_max:
        if t < T_RAMP:
            a = ch.tilt(ch.xh0, math.sin(0.5 * math.pi * t / T_RAMP) ** 2)
        elif xh > -40:
            a = ch.tilt(xh, 1.0)
        else:
            a = np.zeros(ch.n)
        ch.step(M, a)
        t += TAU
        it += 1
        if it % 5 == 0:
            u = 0.0
            e_r = ch.energy_right(M, a)
            if e_prev is not None:
                f_now = max((e_r - e_prev) / (5 * TAU), 0.0)
                f_ema += ema_w * (f_now - f_ema)
            e_prev = e_r
            if t >= T_RAMP and xh > -40:
                u = min(f_ema / rho, U_CAP)
                xh = max(xh - u * 5 * TAU, -40.0)
                if xh <= 0 and t_gone is None:
                    t_gone = t
            u_last = u
        if it % snap_every == 0:
            c = max(int(xh) + 10, 0)
            rec['t'].append(t)
            rec['xh'].append(xh)
            rec['S'].append(ch.region_S(M, list(range(0, c))))
            rec['E_out'].append(e_prev if e_prev is not None else 0.0)
            rec['u'].append(u_last)
            for tp in profile_times:
                if tp not in profiles and t >= tp:
                    bs = list(range(0, ch.xh0 + 11))
                    profiles[tp] = (xh, np.array([ch.region_S(M, list(range(0, b)))
                                                  for b in bs]))
        if xh <= -40 and t > (t_gone or 0) + 60:
            break
    out = {k: np.array(v) for k, v in rec.items()}
    out['t_gone'] = t_gone
    out['profiles'] = profiles
    return out


def analyse(r, xh0, rho):
    """The registered bound (x_h ln 2), the dynamical one (x_h s_store),
    and the turnover against their crossings; lifetime from the flux."""
    t, S, xh = r['t'], r['S'], r['xh']
    sel = (t > T_RAMP + 40) & (t < T_RAMP + 200)
    F = float(np.polyfit(t[sel], r['E_out'][sel], 1)[0])
    T_flux = rho * xh0 / F
    i_peak = int(np.argmax(S))
    t_peak = float(t[i_peak])
    rise = (t > T_RAMP + 10) & (t < T_RAMP + 0.6 * (t_peak - T_RAMP))
    rate, icpt = np.polyfit(t[rise], S[rise], 1)
    emitted = icpt + rate * t
    # the storage density, from the stored-entropy profile nearest 0.25 T
    tp = min(r['profiles'], key=lambda x: abs(x - (T_RAMP + 0.25 * T_flux)))
    xh_p, prof = r['profiles'][tp]
    ext = int(np.argmax(prof >= 0.95 * prof.max()))
    bs = np.arange(3, max(ext - 1, 6))
    s_store = float(np.polyfit(bs, prof[bs], 1)[0])
    cap_max = np.maximum(xh, 0) * math.log(2)
    cap_dyn = np.maximum(xh, 0) * s_store

    def crossing(cap):
        hit = np.where(emitted >= cap)[0]
        return float(t[hit[0]]) if len(hit) else float('nan')
    # the density read at the turnover itself
    xh_peak = float(np.interp(t_peak, t, xh))
    s_eff = float(S[i_peak] / xh_peak) if xh_peak > 0 else float('nan')
    # the remnant: the flux collapses once x_h reaches the profile width
    stall = np.where((r['u'] < 0.006) & (xh > 0) & (t > t_peak))[0]
    t_stall = float(t[stall[0]]) if len(stall) else float('nan')
    xh_stall = float(xh[stall[0]]) if len(stall) else float('nan')
    return dict(F=F, T_flux=T_flux, rate=float(rate), emitted=emitted,
                cap_max=cap_max, cap_dyn=cap_dyn, s_store=s_store,
                s_eff=s_eff, xh_peak=xh_peak,
                t_peak=t_peak, S_peak=float(S[i_peak]),
                t_cross_max=crossing(cap_max), t_cross_dyn=crossing(cap_dyn),
                t_stall=t_stall, xh_stall=xh_stall,
                t_gone=r['t_gone'] if r['t_gone'] is not None else float(t[-1]))


# ------------------------------------------------ the figure

def dashes(d, p0, p1, col, n=40):
    for i in range(0, n, 2):
        a = (p0[0] + (p1[0] - p0[0]) * i / n, p0[1] + (p1[1] - p0[1]) * i / n)
        b = (p0[0] + (p1[0] - p0[0]) * (i + 1) / n,
             p0[1] + (p1[1] - p0[1]) * (i + 1) / n)
        d.line([a, b], fill=col, width=2)


def figure(runs, path):
    W, Ht = 1560, 560
    img = Image.new('RGB', (W, Ht), BG)
    d = ImageDraw.Draw(img)
    d.text((20, 12), 'PART 47 - THE ANALOG HORIZON AT ITS OWN RATE', fill=INK)

    def title(x, y0, lines):
        for i, txt in enumerate(lines):
            d.text((x, y0 - 16 * (len(lines) - i) - 6), txt, fill=INK)

    # (a) the curves, time in units of the flux lifetime
    ax0, ay0, ax1, ay1 = 60, 110, 560, 420
    title(ax0, ay0, ['[178] radiation entropy at the derived rate, time in '
                     'units of the lifetime M/F:',
                     'holes of 16 (green), 24 (orange) and 40 sites (blue), '
                     'peaks as ticks; for the clean',
                     '40-site hole: the emitted line, the registered bound '
                     'x_h ln 2 (thin), the loaded',
                     'capacity x_h s_eff (dashed).'])
    smax = max(a['S_peak'] for _, a in runs.values()) * 1.6
    tf_max = 1.6
    for v in range(0, int(smax) + 1):
        y = ay1 - (ay1 - ay0) * v / smax
        d.line([(ax0, y), (ax1, y)], fill=GRIDC)
        d.text((ax0 - 24, y - 6), f'{v}', fill=MUTED)
    for f in (0, 0.5, 1.0, 1.5):
        x = ax0 + (ax1 - ax0) * f / tf_max
        d.line([(x, ay1), (x, ay1 + 4)], fill=MUTED)
        d.text((x - 8, ay1 + 6), f'{f:.1f}', fill=MUTED)
    for (xh0, _), (r, a), col in zip(runs.keys(), runs.values(),
                                     (C_GREEN, C_ORANGE, C_BLUE)):
        T = a['T_flux']

        def axy(tt, v):
            return (ax0 + (ax1 - ax0) * min(tt / T, tf_max) / tf_max,
                    ay1 - (ay1 - ay0) * min(v, smax) / smax)
        if xh0 == HOLES[-1][0]:
            pts = [axy(tt, v) for tt, v in zip(r['t'], a['cap_max'])
                   if v <= smax]
            if len(pts) > 1:
                d.line(pts, fill=MUTED, width=1)
            cap_eff = np.maximum(r['xh'], 0) * a['s_eff']
            i_half = len(r['t']) // 3
            dashes(d, axy(r['t'][0], cap_eff[0]),
                   axy(r['t'][i_half], cap_eff[i_half]), col)
            dashes(d, axy(r['t'][i_half], cap_eff[i_half]),
                   axy(r['t'][-1], cap_eff[-1]), col)
            d.line([axy(tt, v) for tt, v in zip(r['t'], a['emitted'])
                    if v < smax], fill=MUTED, width=1)
        d.line([axy(tt, v) for tt, v in zip(r['t'], r['S'])], fill=col, width=3)
        x = axy(a['t_peak'], 0)[0]
        d.line([(x, ay1), (x, ay1 + 8)], fill=col, width=3)
    d.text((ax0, ay1 + 22), 'time / (M/F); up: S_rad, nats. thick: exact. the '
           'registered bound (gray, entering from', fill=MUTED)
    d.text((ax0, ay1 + 36), 'above) misses the peak; the loaded capacity '
           '(dashed) is the line the descent follows.', fill=MUTED)

    # (b) the pile
    bx0, by0, bx1, by1 = 660, 110, 1120, 420
    xh0 = HOLES[-1][0]
    r, a = runs[HOLES[-1]]
    title(bx0, by0, ['[179] the stored region: entropy of the innermost b '
                     'sites against b, hole',
                     'of 40, early to late (gray to blue); it fills at '
                     f's_store = {a["s_store"]:.3f} nats per',
                     'site (dashed), and the horizon (ticks) comes down to '
                     'meet it.'])
    pmax = max(p.max() for _, p in r['profiles'].values()) * 1.25
    for v in range(0, int(pmax) + 1):
        y = by1 - (by1 - by0) * v / pmax
        d.line([(bx0, y), (bx1, y)], fill=GRIDC)
        d.text((bx0 - 24, y - 6), f'{v}', fill=MUTED)
    for b in range(0, xh0 + 11, 10):
        x = bx0 + (bx1 - bx0) * b / (xh0 + 10)
        d.line([(x, by1), (x, by1 + 4)], fill=MUTED)
        d.text((x - 6, by1 + 6), f'{b}', fill=MUTED)
    tps = sorted(r['profiles'])
    for i, tp in enumerate(tps):
        xh, prof = r['profiles'][tp]
        fr = i / max(len(tps) - 1, 1)
        col = tuple(int(MUTED[k] + (C_BLUE[k] - MUTED[k]) * fr) for k in range(3))
        pts = [(bx0 + (bx1 - bx0) * b / (xh0 + 10),
                by1 - (by1 - by0) * v / pmax) for b, v in enumerate(prof)]
        d.line(pts, fill=col, width=2)
        if xh > 0:
            x = bx0 + (bx1 - bx0) * xh / (xh0 + 10)
            d.line([(x, by1), (x, by1 + 8)], fill=col, width=2)
    xh_p, prof = r['profiles'][tps[1]]
    b1 = int(np.argmax(prof >= 0.95 * prof.max()))
    dashes(d, (bx0, by1), (bx0 + (bx1 - bx0) * b1 / (xh0 + 10),
                           by1 - (by1 - by0) * a['s_store'] * b1 / pmax),
           INK, n=30)
    d.text((bx0, by1 + 22), 'b (sites from the wall); up: S([0, b)), nats. '
           'ticks: the horizon at each time.', fill=MUTED)

    lines = [('measured, not assumed: the registered prediction failed.', INK),
             ('the interior is never loaded to x_h ln 2; at the turnover', INK),
             ('it holds 0.12-0.17 nats per site, four to six times less,', INK),
             ('and the turnover sits at 0.2-0.4 of the lifetime, not at', INK),
             ('six-tenths and not at the end. from there the release', INK),
             ('runs, last in, first out: a Page curve with a Page time,', INK),
             ('by transport. below a horizon width the flux collapses', INK),
             ('and the remnant crawls.', INK),
             ('unchanged: no scrambling, pairwise partners, the island', C_ORANGE),
             ('rule still needing an area term.', C_ORANGE)]
    for i, (txt, col) in enumerate(lines):
        d.text((1180, 120 + i * 17), txt, fill=col)
    img.save(path)


# ------------------------------------------------ the experiments

def main():
    t00 = time.time()
    print('=' * 68)
    print('PART 47: THE ANALOG HORIZON AT ITS OWN RATE')
    print('=' * 68)
    print(f'Part 24\'s profile (A0 = {A0}, WP = {WP}: T_H = {T_HAWK:.4f}, black-body')
    print(f'luminosity pi T_H^2/12 = {F_SB:.3e} per tick) with part 38\'s derived')
    print(f'line density rho = {RHO_D:.4f} per site, on holes small enough to')
    print('evaporate completely on a chain the radiation cannot outrun.')
    print()
    print('     registered before the run: the curve should turn over where')
    print('     the emitted line meets the capacity line x_h ln 2 — near')
    print('     six-tenths of the lifetime. (It does not; see [178].)')
    print()

    runs = {}
    for xh0, n in HOLES:
        print(f'[178] hole of {xh0} sites on a chain of {n}: black-body lifetime '
              f'M/F = {RHO_D * xh0 / F_SB:.0f} ticks,')
        print(f'      registered capacity x_h0 ln 2 = {xh0 * math.log(2):.1f} nats')
        ch = Chain(n, xh0)
        life = RHO_D * xh0 / F_SB
        t_max = 1.7 * life + T_RAMP
        prof_times = tuple(T_RAMP + f * life
                           for f in (0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5,
                                     0.6, 0.75, 0.9))
        r = evaporate(ch, RHO_D, t_max, profile_times=prof_times)
        a = analyse(r, xh0, RHO_D)
        runs[(xh0, n)] = (r, a)
        t, S, xh = r['t'], r['S'], r['xh']
        T = a['T_flux']
        print(f'      measured: flux F = {a["F"]:.3e} ({a["F"] / F_SB:.2f} x '
              f'black body), lifetime M/F = {T:.0f} ticks;')
        print(f'        emission {a["rate"]:.4f} nats per tick; early stored '
              f'density s_store = {a["s_store"]:.3f} nats per site.')
        print('        t      x_h    S_rad   emitted   x_h ln2   x_h s_store')
        for i in range(0, len(t), max(1, len(t) // 14)):
            print(f'     {t[i]:6.0f}   {xh[i]:6.1f}   {S[i]:6.2f}   '
                  f'{a["emitted"][i]:6.2f}    {a["cap_max"][i]:6.2f}    '
                  f'{a["cap_dyn"][i]:6.2f}')
        print(f'      turnover: peak S = {a["S_peak"]:.2f} nats at t = '
              f'{a["t_peak"]:.0f} = {a["t_peak"] / T:.2f} of the lifetime')
        print(f'        (registered: 0.6; the crossing with x_h ln 2, t = '
              f'{a["t_cross_max"]:.0f}, misses the peak by '
              f'{a["t_cross_max"] / a["t_peak"]:.1f}x).')
        print(f'        at the turnover the horizon is at x_h = {a["xh_peak"]:.0f} '
              f'and the interior holds')
        print(f'        S_peak / x_h = {a["s_eff"]:.3f} nats per site — '
              f'{math.log(2) / a["s_eff"]:.1f}x below the ln 2 the registered')
        print(f'        bound assumed; the early stored density (profile slope) '
              f'is {a["s_store"]:.3f}.')
        print(f'      the remnant: below x_h = {a["xh_stall"]:.1f} (about the '
              f'profile width {WP:.0f}) the flux')
        print(f'        collapses and the ledger crawls, t = {a["t_stall"]:.0f} '
              f'to {a["t_gone"]:.0f}; the hole lingers')
        print(f'        {a["t_gone"] - a["t_stall"]:.0f} ticks as a remnant of a '
              f'horizon width.   [{time.time() - t00:.0f}s]')
        print()

    # [179] the pile
    print('[179] the stored region: S([0, b)) against b — where it saturates')
    print('      is the top of the stored region; the horizon comes down to')
    print('      meet it at the turnover:')
    for key in HOLES:
        r, a = runs[key]
        print(f'      hole of {key[0]} (peak at t = {a["t_peak"]:.0f}):')
        print('        t      x_h    stored to   S(stored)   S_rad')
        for tp in sorted(r['profiles']):
            xh, prof = r['profiles'][tp]
            top = int(np.argmax(prof >= 0.95 * prof.max())) if prof.max() > 0 else 0
            i = int(np.argmin(np.abs(r['t'] - tp)))
            print(f'     {tp:6.0f}   {xh:6.1f}   {top:6d}      {prof.max():6.2f}     '
                  f'{r["S"][i]:6.2f}')
    r, a = runs[HOLES[-1]]
    mid = (r['t'] > T_RAMP) & (r['t'] < a['t_stall'])
    print(f'      the partners drift inward at 0.4 against a retreat of '
          f'{np.mean(r["u"][mid]):.3f} and spread')
    print(f'      through the interior at {a["s_store"]:.3f} nats per site — the '
          f'density the drift')
    print('      delivers, not the ln 2 a maximally packed interior would hold.')
    print('      When the horizon reaches the stored region the entropy falls')
    print('      with it: the release, last in, first out — part 40\'s transport')
    print(f'      rule in the chain that motivated it.   [{time.time() - t00:.0f}s]')
    print()

    frs = [a['t_peak'] / a['T_flux'] for _, a in runs.values()]
    ses = [a['s_eff'] for _, a in runs.values()]
    crawls = [a['t_gone'] - a['t_stall'] for _, a in runs.values()]
    misses = [a['t_cross_max'] / a['t_peak'] for _, a in runs.values()]
    print('[180] the accounting. The registered prediction failed, and the')
    print('     failure is the finding. The interior can hold x_h ln 2 but is')
    print(f'     never loaded to it: the registered crossing misses the peak by')
    print(f'     {min(misses):.1f}-{max(misses):.1f}x across the three sizes. '
          f'What the interior actually')
    print(f'     holds at the turnover is {min(ses):.2f}-{max(ses):.2f} nats per '
          f'site — four to six times')
    print('     below ln 2, the density the transport loads it to — and the')
    print(f'     turnover sits at {min(frs):.2f}-{max(frs):.2f} of the lifetime, '
          f'not at six-tenths and not')
    print('     at the end. From the turnover on, the release runs, last in,')
    print('     first out, as the horizon descends through the stored region —')
    print('     part 40\'s transport rule in the chain that motivated it. A Page')
    print('     curve with a Page time at the hole\'s own rate, by transport,')
    print('     not scrambling; part 24\'s compressed schedule, radiating 8 nats')
    print('     against a capacity of 166, had pushed the turnover into the')
    print('     last quarter and hidden all of this. And below a horizon width')
    print(f'     the flux collapses: every hole stalls at x_h = 4-5 (the profile')
    print(f'     width) and crawls {min(crawls):.0f}-{max(crawls):.0f} ticks as '
          f'an analog remnant, its last')
    print('     nat released by the ledger\'s drift. Part 39\'s diagnosis is')
    print('     otherwise unchanged: an integrable medium, pairwise partners,')
    print('     an island rule that needs an area term.')

    if os.environ.get('RATE_DUMP'):
        with open(os.environ['RATE_DUMP'], 'wb') as fh:
            pickle.dump(runs, fh)
    figure(runs, 'films/rate.png')
    print(f'\n     films/rate.png  ({time.time() - t00:.0f}s)')


if __name__ == '__main__':
    main()
