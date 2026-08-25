"""Part 38: the hole's energy budget, derived.

Part 24 evaporated its horizon under a ledger: the hole was assigned an
energy M = rho * x_h with rho = 3e-4 per unit length prescribed, the
outgoing flux was measured, and the horizon retreated at dM/dt = -F.
The paper's closing box lists rho among the things assumed. This part
derives it, and reports what the derived value does to part 24.

The flow is a term in the Hamiltonian, H(a) = hopping + tilt, and for a
static profile H(a) is conserved exactly. The state is the vacuum of
H(0), which is not the ground state of H(a): inside the flow it carries
an excess energy density above the flowing ground state, and that
excess is the only reservoir the radiation can draw on. So

    rho = e_state(x) - e_ground(x)      deep inside the flow,

computable two ways: from the dispersion of the uniformly tilted chain
(the energy of the wrongly occupied modes) and from the state itself.

  [143] the reservoir: rho from the dispersion and from the state. The
        excess energy density is a plateau inside the flow and zero
        outside; M = rho * x_h once the flow is on.
  [144] conservation and luminosity: under the static flow the interior
        drains and the exterior gains at one rate — the Hawking flux —
        and that flux is the Stefan-Boltzmann luminosity of a one-
        dimensional fermionic horizon, pi T_H^2 / 12, to 12%, with the
        split-step's energy drift and the switch-on background
        accounting for the excess.
  [145] the lifetime: M / F is tens of thousands of ticks. Part 24's
        prescribed rho compressed it by rho_derived / rho, and at the
        physical rate the retreat is far slower than the 0.4 inward
        drift of the stored partners, so part 24's overtaking mechanism
        does not operate. Run at the physical rate for 900 ticks the
        hole shrinks by a fifth and the radiation entropy only rises:
        the turnover lies at the far end of a run this toy cannot
        afford, behind an inner boundary it does not model.
  [146] what survives: the exact turnover depends on the schedule, and
        moves out of reach. The island crossing of part 24 (t = 120)
        fell in the static phase and is unchanged — but part 39 shows
        what that crossing rested on. The prescribed constant is
        retired; the price is that the physical Page curve of this hole
        is out of reach.
"""
import math
import time

import numpy as np
from PIL import Image, ImageDraw

from page import (N, J, A0, XH0, RHO, U_CAP, X_FLUX, T_RAMP, T_END, TAU,
                  T_HAWK, tilt_profile, step, region_S)

# validated dark-mode categorical palette (dataviz slots 1-3)
C_BLUE, C_ORANGE, C_GREEN = (57, 135, 229), (217, 89, 38), (25, 158, 112)
INK, MUTED, GRIDC = (195, 194, 183), (122, 122, 130), (38, 38, 44)
BG = (14, 14, 18)

SNAP = 10.0            # ticks between energy snapshots
V_DRIFT = 0.4          # inward drift of the stored partner quanta (part 24)


def hamiltonian(a):
    """H(a): the matrix that page.step() splits. Tilt bond (i, i+2)
    carries the flow value at i+1, exactly as the split-step does."""
    H = np.zeros((N, N), dtype=complex)
    i1 = np.arange(N - 1)
    H[i1, i1 + 1] = H[i1 + 1, i1] = -1.0
    i2 = np.arange(N - 2)
    H[i2, i2 + 2] = 1j * a[i2 + 1]
    H[i2 + 2, i2] = -1j * a[i2 + 1]
    return H


def site_energy(M, a):
    """Energy per site, each bond assigned to its left site:
    e(x) = -2 Re G[x, x+1] + 2 a[x+1] Im G[x, x+2], G = M M+."""
    e = np.zeros(N)
    g1 = np.sum(M[:-1] * M[1:].conj(), axis=1)
    g2 = np.sum(M[:-2] * M[2:].conj(), axis=1)
    e[:-1] += -2 * g1.real
    e[:-2] += 2 * a[1:-1] * g2.imag
    return e


def ground_orbitals(H):
    w, V = np.linalg.eigh(H)
    return np.ascontiguousarray(V[:, w < 0])


def rho_from_dispersion(a):
    """Excess energy per site of the H(0) sea evaluated under uniform
    tilt a: the wrongly occupied modes, integrated over the zone."""
    k = np.linspace(-math.pi, math.pi, 200001)
    eps = -2 * np.cos(k) - 2 * a * np.sin(2 * k)
    sea = np.abs(k) < math.pi / 2
    e_state = eps[sea].sum() * (k[1] - k[0]) / (2 * math.pi)
    e_gs = eps[eps < 0].sum() * (k[1] - k[0]) / (2 * math.pi)
    return e_state - e_gs


def run_static(M0, e_gs_fn, t_end):
    """Switch the flow on and hold it: energies inside and outside."""
    M = M0.copy()
    t = 0.0
    a_full = tilt_profile(XH0, 1.0)
    rec = dict(t=[], E_in=[], E_out=[], M_res=[], E_tot=[])
    profile = None
    nxt = 0.0
    while t < t_end - 1e-9:
        amp = math.sin(0.5 * math.pi * min(t / T_RAMP, 1.0)) ** 2
        a = tilt_profile(XH0, amp)
        step(M, a)
        t += TAU
        if t >= nxt - 1e-9:
            nxt += SNAP
            e = site_energy(M, a_full if t >= T_RAMP else a)
            rec['t'].append(t)
            rec['E_in'].append(float(e[:X_FLUX].sum()))
            rec['E_out'].append(float(e[X_FLUX:].sum()))
            rec['E_tot'].append(float(e.sum()))
            rec['M_res'].append(float((e - e_gs_fn)[:int(XH0)].sum()))
            if profile is None and t >= T_RAMP + 40:
                profile = e - e_gs_fn
    return {k: np.array(v) for k, v in rec.items()}, profile


def run_evaporation(M0, rho, mu):
    """Part 24's loop with the derived rho: feedback from the moment
    the flow is fully on, no static shining phase needed."""
    M = M0.copy()
    t, xh = 0.0, XH0
    rec = dict(t=[], xh=[], S_true=[], S_gap=[], b_star=[])
    e_prev, f_ema = None, 0.0
    ema_w = TAU * 5 / 30.0
    u_hist = []
    snap_every = int(20 / TAU)
    for it in range(int(T_END / TAU)):
        if t < T_RAMP:
            a = tilt_profile(XH0, math.sin(0.5 * math.pi * t / T_RAMP) ** 2)
        else:
            a = tilt_profile(xh, 1.0)
        step(M, a)
        t += TAU
        if it % 5 == 0:
            e_r = float(site_energy(M, a)[X_FLUX:].sum())
            if e_prev is not None:
                f_now = max((e_r - e_prev) / (5 * TAU), 0.0)
                f_ema += ema_w * (f_now - f_ema)
            e_prev = e_r
            if t >= T_RAMP:
                u = min(f_ema / rho, U_CAP)
                u_hist.append(u)
                xh = max(xh - u * 5 * TAU, -40.0)
        if it % snap_every == snap_every - 1:
            rec['t'].append(t)
            rec['xh'].append(xh)
            rec['S_true'].append(region_S(M, list(range(0, int(xh) + 10))))
            cands = [b for b in (int(xh) - 15, int(xh) - 40,
                                 int(xh) - 70, int(xh) - 100) if b > 10]
            vals = [region_S(M, list(range(b, int(xh) + 10))) for b in cands]
            i = int(np.argmin(vals))
            rec['S_gap'].append(vals[i] + mu)
            rec['b_star'].append(cands[i])
    out = {k: np.array(v) for k, v in rec.items()}
    out['u'] = np.array(u_hist)
    return out


def figure(rec, profile, rho_d, rho_s, F, F_sb, ev, t_page, path):
    W, Ht = 1560, 620
    img = Image.new('RGB', (W, Ht), BG)
    d = ImageDraw.Draw(img)
    d.text((20, 12), "PART 38 - THE HOLE'S ENERGY BUDGET, DERIVED", fill=INK)

    # (a) the reservoir profile
    ax0, ay0, ax1, ay1 = 60, 90, 480, 320
    d.text((ax0, ay0 - 40), '[143] excess energy per site above the '
           'flowing', fill=INK)
    d.text((ax0, ay0 - 24), f'ground state, 40 ticks after switch-on. '
           f'plateau {rho_s:.4f};', fill=INK)
    d.text((ax0, ay0 - 8), f'dispersion {rho_d:.4f}; part 24 prescribed '
           f'{RHO:.0e}.', fill=INK)
    prof = np.convolve(profile, np.ones(4) / 4, mode='same')
    pmax = max(prof[20:600].max(), rho_d) * 1.4

    def axy(x, v):
        return (ax0 + (ax1 - ax0) * x / 600.0,
                ay1 - (ay1 - ay0) * v / pmax)
    d.line([axy(0, rho_d), axy(600, rho_d)], fill=GRIDC)
    d.line([axy(0, 0), axy(600, 0)], fill=GRIDC)
    d.line([axy(x, v) for x, v in enumerate(prof[:600])], fill=C_ORANGE,
           width=2)
    px = axy(XH0, 0)[0]
    d.line([(px, ay0), (px, ay1)], fill=MUTED)
    d.text((px + 4, ay0), 'horizon', fill=MUTED)
    d.text((ax0, ay1 + 8), 'position (first 600 sites, 4-site average); '
           'line: the dispersion value', fill=MUTED)

    # (b) conservation: interior drains, exterior gains
    bx0, by0, bx1, by1 = 60, 400, 480, 580
    d.text((bx0, by0 - 40), '[144] static flow: reservoir (orange) and '
           'exterior', fill=INK)
    d.text((bx0, by0 - 24), f'gain (blue); total energy drifts '
           f'{abs(rec["E_tot"][-1] - rec["E_tot"][10]):.1e}. flux F = '
           f'{F:.2e}', fill=INK)
    d.text((bx0, by0 - 8), f'vs pi T_H^2/12 = {F_sb:.2e} (ratio '
           f'{F / F_sb:.2f}: black body to 12%).', fill=INK)
    t = rec['t']
    res = rec['M_res']
    gain = rec['E_out'] - rec['E_out'][0]
    vmax = max(res.max(), gain.max()) * 1.1

    def bxy(tt, v):
        return (bx0 + (bx1 - bx0) * tt / t[-1],
                by1 - (by1 - by0) * v / vmax)
    d.line([bxy(tt, v) for tt, v in zip(t, res)], fill=C_ORANGE, width=2)
    d.line([bxy(tt, v) for tt, v in zip(t, gain)], fill=C_BLUE, width=2)
    d.text((bx0, by1 + 8), 'time; up: energy', fill=MUTED)

    # (c) evaporation at the physical rate
    cx0, cy0, cx1, cy1 = 580, 90, 1060, 520
    d.text((cx0, cy0 - 40), '[145] evaporation at the physical rate: '
           'radiation entropy', fill=INK)
    d.text((cx0, cy0 - 24), '(orange), island formula (green), horizon '
           'position (blue, right', fill=INK)
    d.text((cx0, cy0 - 8), 'axis). Marks: part 24\'s turnover (359) and '
           'hole-gone (492).', fill=INK)
    smax = max(ev['S_true'].max(), ev['S_gap'].max()) * 1.1

    def cxy(tt, v):
        return (cx0 + (cx1 - cx0) * tt / T_END,
                cy1 - (cy1 - cy0) * v / smax)
    for tm in (359, 492):
        px = cxy(tm, 0)[0]
        d.line([(px, cy0), (px, cy1)], fill=GRIDC)
        d.text((px + 3, cy0 + 2), f'{tm}', fill=MUTED)
    d.line([cxy(tt, v) for tt, v in zip(ev['t'], ev['S_gap'])],
           fill=C_GREEN, width=3)
    d.line([cxy(tt, v) for tt, v in zip(ev['t'], ev['S_true'])],
           fill=C_ORANGE, width=3)
    xs = ev['xh']
    d.line([(cx0 + (cx1 - cx0) * tt / T_END,
             cy1 - (cy1 - cy0) * x / (XH0 * 1.1)) for tt, x in zip(ev['t'], xs)],
           fill=C_BLUE, width=2)
    d.text((cx0, cy1 + 8), f'time; the hole retreats from {XH0:.0f} to '
           f'{xs[-1]:.0f} in {T_END:.0f} ticks; island crossing at '
           f't = {t_page:.0f}', fill=MUTED)

    # (d) the accounting
    dx0, dy0 = 1130, 90
    lines = [
        ('the budget, in numbers:', INK),
        ('', INK),
        (f'rho (dispersion):      {rho_d:.4f}', C_ORANGE),
        (f'rho (state plateau):   {rho_s:.4f}', C_ORANGE),
        (f'rho (part 24, given):  {RHO:.1e}', MUTED),
        (f'compression factor:    {rho_s / RHO:.0f}x', MUTED),
        ('', INK),
        (f'reservoir M = rho x_h: {rho_s * XH0:.3f}', INK),
        (f'flux F (measured):     {F:.2e}', INK),
        (f'lifetime M / F:        {rho_s * XH0 / F:.0f} ticks', INK),
        (f'part 24 lifetime:      492 ticks', MUTED),
        ('', INK),
        (f'retreat rate F / rho:  {F / rho_s:.4f}', INK),
        (f'partner drift:         {V_DRIFT}', INK),
        ('the partners reach the inner wall', INK),
        ('long before the hole is gone.', INK),
        ('', INK),
        ('retired: the prescribed rho.', C_GREEN),
        ('out of reach: the physical Page', C_ORANGE),
        ('curve of this hole (10^4 ticks,', C_ORANGE),
        ('and an inner boundary the toy', C_ORANGE),
        ('does not model).', C_ORANGE),
    ]
    for i, (txt, col) in enumerate(lines):
        d.text((dx0, dy0 + i * 19), txt, fill=col)
    img.save(path)


def main():
    t00 = time.time()
    print('=' * 68)
    print("PART 38: THE HOLE'S ENERGY BUDGET, DERIVED")
    print('=' * 68)
    print('Part 24 prescribed rho = %.1e. The flow is a term in H(a), and' % RHO)
    print('H(a) is conserved under a static profile, so the only energy the')
    print('radiation can draw on is the excess of the state above the')
    print('flowing ground state. That is rho.')
    print()

    Hf = hamiltonian(np.zeros(N))
    M0 = ground_orbitals(Hf).astype(complex)
    a_full = tilt_profile(XH0, 1.0)
    Hfull = hamiltonian(a_full)
    Mgs = ground_orbitals(Hfull).astype(complex)
    e_gs = site_energy(Mgs, a_full)
    e_vac = site_energy(M0, a_full)
    rho_d = rho_from_dispersion(-A0)
    ls = np.array([16, 32, 64, 128])
    Ss = [region_S(M0, list(range(600 - l // 2, 600 + l - l // 2))) for l in ls]
    mu = float(np.mean([S - math.log(l) / 3 for S, l in zip(Ss, ls)])) / 2

    print('[143] the reservoir:')
    print(f'     uniform tilt a = {-A0}: the H(0) sea holds '
          f'{rho_d:.4f} per site above the')
    print('     flowing ground state (wrongly occupied modes of the tilted')
    print('     dispersion, integrated over the zone).')
    inner = slice(40, int(XH0) - 30)
    print(f'     the vacuum state under the full profile, before any '
          f'dynamics: excess')
    print(f'     {float((e_vac - e_gs)[inner].mean()):.4f} per site deep '
          f'inside, {float((e_vac - e_gs)[400:1100].mean()):.1e} outside.')

    rec, profile = run_static(M0, e_gs, 900.0)
    rho_s = float(profile[inner].mean())
    print(f'     40 ticks after switch-on: plateau {rho_s:.4f} inside '
          f'({float(profile[400:1100].mean()):.1e} outside);')
    print(f'     M = rho x_h = {rho_s * XH0:.3f} at x_h = {XH0:.0f}. Part 24 '
          f'prescribed rho = {RHO:.1e}: a factor')
    print(f'     {rho_s / RHO:.0f} smaller than the reservoir the engine '
          f'actually holds.')
    print(f'     [{time.time() - t00:.0f}s]')
    print()

    t = rec['t']
    sel = (t >= 200) & (t <= 800)
    F = float(np.polyfit(t[sel], rec['E_out'][sel], 1)[0])
    F_in = float(-np.polyfit(t[sel], rec['M_res'][sel], 1)[0])
    F_sb = math.pi * T_HAWK ** 2 / 12
    drift = float(abs(rec['E_tot'][-1] - rec['E_tot'][10]))
    drift_rate = drift / (t[-1] - t[10])
    print('[144] conservation and luminosity (static flow, t = 200-800):')
    print(f'     total energy under H(a): drift {drift:.1e} over the run, '
          f'{drift_rate:.1e} per tick')
    print(f'     ({100 * drift_rate / F:.0f}% of the flux: the split-step\'s '
          'floor)')
    print(f'     exterior gains at {F:.3e} per tick; the reservoir drains '
          f'at {F_in:.3e}')
    print(f'     Stefan-Boltzmann for a 1D fermionic horizon, pi T_H^2/12 '
          f'at T_H = {T_HAWK:.4f}: {F_sb:.3e}')
    print(f'     ratio {F / F_sb:.2f}: the black-body luminosity to '
          f'{100 * abs(F / F_sb - 1):.0f}%, the excess within the')
    print('     split-step drift and the broadband background the switch-on '
          'leaves')
    print('     (part 24). The dispersive cutoff, which would lower it, is '
          'not resolved')
    print('     at this precision.')
    print(f'     [{time.time() - t00:.0f}s]')
    print()

    life = rho_s * XH0 / F
    u_phys = F / rho_s
    print('[145] the lifetime:')
    print(f'     M / F = {life:.0f} ticks; part 24\'s hole was gone at 492 '
          f'— its schedule was')
    print(f'     compressed by {rho_s / RHO:.0f}x. Physical retreat rate '
          f'F/rho = {u_phys:.4f} against the')
    print(f'     partners\' inward drift of {V_DRIFT}: the partners reach '
          'the inner wall at')
    print(f'     x = 0 after ~{XH0 / V_DRIFT:.0f} ticks, {life / (XH0 / V_DRIFT):.0f}x '
          'before the hole is gone. Part 24\'s')
    print('     overtaking mechanism was the compression.')
    ev = run_evaporation(M0, rho_s, mu)
    early = (ev['t'] > 90) & (ev['t'] < 180)
    rate, icpt = np.polyfit(ev['t'][early], ev['S_true'][early], 1)
    S_hawk = icpt + rate * ev['t']
    cross = np.where(ev['S_gap'] < S_hawk)[0]
    t_page = float(ev['t'][cross[0]]) if len(cross) else float('nan')
    i_turn = int(np.argmax(ev['S_true']))
    print(f'     run at the physical rate for {T_END:.0f} ticks: the hole '
          f'retreats {XH0 - ev["xh"][-1]:.1f} sites')
    print(f'     ({100 * (XH0 - ev["xh"][-1]) / XH0:.1f}%); mean retreat '
          f'rate {ev["u"].mean():.4f}; the radiation entropy')
    print(f'     rises from {ev["S_true"][0]:.2f} to {ev["S_true"][-1]:.2f} '
          f'nats with its maximum at the last')
    print(f'     snapshot ({ev["t"][i_turn]:.0f}): no turnover in the run.')
    print(f'     [{time.time() - t00:.0f}s]')
    print()

    print('[146] what survives:')
    print(f'     part 24\'s island crossing (its candidate islands, its area '
          f'price mu = {mu:.3f})')
    print(f'     is at t = {t_page:.0f} here as there: it fell in the static '
          'phase and knows')
    print('     nothing of the schedule — and part 39 measures what that '
          'crossing rested')
    print('     on. The exact turnover does depend on the schedule: part 24 '
          'measured it')
    print(f'     at 359 under a clock compressed {rho_s / RHO:.0f}x, and at '
          f'the physical rate it lies')
    print(f'     near the lifetime, ~{life:.0f} ticks, beyond this toy\'s '
          'reach and behind an')
    print('     inner boundary it does not model.')
    print('     Retired: the prescribed rho. Still prescribed: the profile\'s '
          'shape, and')
    print('     the retreat as the form of backreaction.')

    figure(rec, profile, rho_d, rho_s, F, F_sb, ev, t_page, 'films/budget.png')
    print(f'\n     films/budget.png  ({time.time() - t00:.0f}s)')


if __name__ == '__main__':
    main()
