"""Part 36: the Born rule, derived — and where the derivation stops.

Part 7's renderer produced its clicks by sampling positions from the
wave's intensity: the Born rule, installed (the paper's section 7 says
so). This part replaces the sampler with a physical detector and asks
what comes out of it.

The detector (render/detector.py): a column of absorbing cells at the
screen, each with an internal phase in [0, 1). A shot deposits energy
into each cell; a cell clicks when its phase completes a cycle. The
phases are not drawn from a random-number generator. They are read
from the engine's own gas — part 9's equilibrium — through a parity
readout whose uniformity is measured here. Nothing random happens at
detection; the randomness is the detector's pre-existing microstate.

  [135] the microstate: phases read from the thermal gas are uniform
        (Kolmogorov-Smirnov against tens of thousands of samples),
        independent across cells, and decorrelated between shots.
  [136] linear response: every cell's click probability is
        proportional to the energy it absorbed — slope one per
        quantum, exponent 1.00 — for the thermal detector, and also
        for a detector whose microstate density is non-uniform but
        smooth (half the rate, the same law). A cold detector, every
        phase at zero, never clicks: no cell ever receives a whole
        quantum. Born's |psi|^2 for positions is the linear response
        of a thermal absorber to weak deposits: derived, not installed.
  [137] the double slit through the physical detector: the click
        histogram against the wave's energy at the screen, the fringe
        spacing and visibility, the pattern assembling shot by shot.
  [138] where the derivation stops: the anticorrelation test. Split
        the screen into halves; one quantum's worth of field clicks in
        both halves at once at the classical rate g2 = 1, where a
        photon gives 0 (Grangier-Roger 1986 measured 0.18 +/- 0.06)
        and part 7's sampler gave exactly 0 by construction. Clicks per
        shot are Poisson-distributed, not one. What the sampler had
        installed was not the Born rule but the indivisibility of the
        quantum — and that, like the Bell correlations of part 35,
        needs a quantum engine.
"""
import math

import numpy as np
from PIL import Image, ImageDraw

from engine.substrate import Substrate
from engine.field import Field
from render.detector import ThermalScreen, gas_phases
from duality import (NY, NX, SCREEN_X, K_X, slit_mass, render_clicks,
                     fringe_spacing)
from eraser import visibility

GAS_N, GAS_DENSITY, GAS_WARMUP, SHOT_GAP = 192, 0.25, 2000, 5
SHOTS = 6000
KAPPA = 0.05          # fraction of the screen column's energy absorbed per step
AMPS = (0.5, 0.71, 1.0, 1.41, 2.0)
GR_1986 = (0.18, 0.06)  # Grangier-Roger anticorrelation parameter, single photons

# validated dark-mode categorical palette (dataviz slots 1-3)
C_BLUE, C_ORANGE, C_GREEN = (57, 135, 229), (217, 89, 38), (25, 158, 112)
INK, MUTED, GRIDC = (195, 194, 183), (122, 122, 130), (38, 38, 44)
BG = (14, 14, 18)


def thermal_gas(seed=9):
    """A typical state of the Critters gas (part 9 [23]: random states
    at the same matter count all sit at equilibrium), run on under the
    engine so that what the detector reads is engine output."""
    rng = np.random.default_rng(seed)
    sub = Substrate(GAS_N)
    sub.grid[:] = (rng.random((GAS_N, GAS_N)) < GAS_DENSITY).astype(np.uint8)
    for _ in range(GAS_WARMUP):
        sub.step()
    return sub


def gas_frame(sub):
    return sub.grid ^ (sub.t % 2)


def deposits(amp=1.0, t_max=220.0):
    """The double slit of part 7 with an absorbing screen column: the
    energy each detector cell takes out of the field in one shot, and
    the time-integrated energy density part 7 sampled from."""
    f = Field(NY, NX, slit_mass())
    f.add_packet(48, 30, K_X, wy=26, wx=6)
    f.phi *= amp
    f.pi *= amp
    dep, inten = np.zeros(NY), np.zeros(NY)
    keep = math.sqrt(1 - KAPPA)
    while f.t < t_max:
        f.step(2)
        e = f.energy()[:, SCREEN_X]
        inten += e
        dep += KAPPA * e
        f.phi[:, SCREEN_X] *= keep
        f.pi[:, SCREEN_X] *= keep
    return dep, inten


def ks_uniform(x):
    x = np.sort(np.asarray(x).reshape(-1))
    n = x.size
    return float(max(np.abs(x - np.arange(1, n + 1) / n).max(),
                     np.abs(x - np.arange(n) / n).max())), 1.36 / math.sqrt(n)


def linear_fit(x, y):
    A = np.vstack([x, np.ones_like(x)]).T
    (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(a), float(b)


def loglog_exponent(x, y):
    m = (x > 0) & (y > 0)
    a, _ = linear_fit(np.log(x[m]), np.log(y[m]))
    return a


def film_buildup(shot_clicks, path, per_frame=50):
    """The pattern assembling shot by shot: some shots no click, some
    two — the detector's own statistics, not a sampler's."""
    scale, w = 5, 220
    rng = np.random.default_rng(1)
    screen = np.full((NY * scale, w, 3), 16.0)
    frames, n_clicks = [], 0
    for s, row in enumerate(shot_clicks):
        for y in np.nonzero(row)[0]:
            for _ in range(int(row[y])):
                cy = y * scale + int(rng.integers(0, scale))
                x = int(rng.integers(6, w - 6))
                screen[max(cy - 1, 0):cy + 2, max(x - 1, 0):x + 2] += (
                    95, 165, 205)
                n_clicks += 1
        if (s + 1) % per_frame == 0:
            img = Image.fromarray(
                np.clip(screen, 0, 255).astype(np.uint8), 'RGB')
            d = ImageDraw.Draw(img)
            d.text((8, 6), f'{s + 1} shots, {n_clicks} clicks',
                   fill=(200, 200, 210))
            frames.append(img)
    frames[0].save(path, save_all=True, append_images=frames[1:],
                   duration=50, loop=0)


def figure(fills, x, p_therm, p_sq, hist, inten, hist_sampler, ks, pn,
           g2, path):
    W, Ht = 1560, 640
    img = Image.new('RGB', (W, Ht), BG)
    d = ImageDraw.Draw(img)
    d.text((20, 12), 'PART 36 - THE BORN RULE, DERIVED: a thermal detector '
           'in place of the installed sampler, and where the derivation '
           'stops', fill=INK)

    # (a) the microstate
    ax0, ay0, ax1, ay1 = 60, 90, 360, 500
    d.text((ax0, ay0 - 40), '[135] detector phases read from', fill=INK)
    d.text((ax0, ay0 - 24), f'the engine\'s gas. KS {ks[0]:.4f}', fill=INK)
    d.text((ax0, ay0 - 8), f'(threshold {ks[1]:.4f}): uniform.', fill=INK)
    nb = 20
    h, _ = np.histogram(fills, bins=nb, range=(0, 1))
    h = h / h.mean()
    bw = (ax1 - ax0) / nb
    for i, v in enumerate(h):
        top = ay1 - (ay1 - ay0) * v / 1.5
        d.rectangle([ax0 + i * bw + 1, top, ax0 + (i + 1) * bw - 1, ay1],
                    fill=C_BLUE)
    yy = ay1 - (ay1 - ay0) / 1.5
    d.line([(ax0, yy), (ax1, yy)], fill=INK)
    d.text((ax0, ay1 + 8), 'phase 0 .. 1; line: uniform density', fill=MUTED)

    # (b) linear response
    bx0, by0, bx1, by1 = 440, 90, 860, 500
    d.text((bx0, by0 - 40), '[136] click probability per cell vs energy '
           'absorbed (quanta).', fill=INK)
    d.text((bx0, by0 - 24), 'blue: thermal detector, slope 1. orange: '
           'phase^2 detector, slope 1/2.', fill=INK)
    d.text((bx0, by0 - 8), 'green: cold detector (all phases 0): never '
           'clicks.', fill=INK)
    xm = float(x.max()) * 1.08

    def bxy(xv, pv):
        return (bx0 + (bx1 - bx0) * xv / xm, by1 - (by1 - by0) * pv / xm)
    for fr in (0.25, 0.5, 0.75, 1.0):
        d.line([bxy(0, xm * fr), bxy(xm, xm * fr)], fill=GRIDC)
        d.text((bx0 - 44, bxy(0, xm * fr)[1] - 6), f'{xm * fr:.3f}',
               fill=MUTED)
    d.line([bxy(0, 0), bxy(xm, xm)], fill=MUTED, width=1)
    d.line([bxy(0, 0), bxy(xm, xm / 2)], fill=MUTED, width=1)
    for xv, pv in zip(x, p_sq):
        px, py = bxy(xv, pv)
        d.ellipse([px - 3, py - 3, px + 3, py + 3], fill=C_ORANGE)
    for xv, pv in zip(x, p_therm):
        px, py = bxy(xv, pv)
        d.ellipse([px - 3, py - 3, px + 3, py + 3], fill=C_BLUE)
    for xv in x:
        px, py = bxy(xv, 0.0)
        d.ellipse([px - 2, py - 2, px + 2, py + 2], fill=C_GREEN)
    d.text((bx0, by1 + 8), 'energy absorbed per shot, in quanta '
           '(one quantum = one packet)', fill=MUTED)

    # (c) fringes
    cx0, cy0, cx1, cy1 = 940, 90, 1240, 500
    d.text((cx0, cy0 - 40), '[137] the double slit through', fill=INK)
    d.text((cx0, cy0 - 24), 'the detector: clicks (blue) vs', fill=INK)
    d.text((cx0, cy0 - 8), 'wave energy (orange); sampler gray.', fill=INK)
    hm = max(hist.max(), hist_sampler.max()) * 1.05

    def cxy(yv, v):
        return (cx0 + (cx1 - cx0) * v / hm, cy0 + (cy1 - cy0) * yv / (NY - 1))
    d.line([cxy(y, v) for y, v in enumerate(hist_sampler)], fill=(90, 90, 98),
           width=1)
    d.line([cxy(y, v) for y, v in
            enumerate(inten / inten.sum() * hist.sum())], fill=C_ORANGE,
           width=2)
    d.line([cxy(y, v) for y, v in enumerate(hist)], fill=C_BLUE, width=2)
    d.text((cx0, cy1 + 8), 'screen position down; clicks across', fill=MUTED)

    # (d) anticorrelation
    dx0, dy0 = 1300, 90
    d.text((dx0, dy0 - 40), '[138] one quantum, two halves', fill=INK)
    d.text((dx0, dy0 - 24), 'of the screen: coincidences.', fill=INK)
    rows = [('thermal detector', g2, C_ORANGE),
            ("part 7's sampler", 0.0, C_BLUE),
            ('single photons (1986)', GR_1986[0], C_GREEN)]
    for i, (lab, v, col) in enumerate(rows):
        y = dy0 + 10 + i * 44
        d.text((dx0, y), lab, fill=INK)
        d.rectangle([dx0, y + 16, dx0 + 200 * min(v, 1.2), y + 28], fill=col)
        d.text((dx0 + 6 + 200 * min(v, 1.2), y + 15), f'g2 = {v:.2f}',
               fill=col)
    y = dy0 + 150
    d.text((dx0, y), 'clicks per shot, thermal detector:', fill=INK)
    for i, (k, v) in enumerate(pn):
        d.text((dx0, y + 18 + i * 16), f'  {k}: {v:.3f}', fill=MUTED)
    d.text((dx0, y + 90), 'Poisson(1): 0.368 / 0.368 / 0.264', fill=MUTED)
    d.text((dx0, y + 106), 'the sampler: 0 / 1 / 0, by decree.', fill=MUTED)
    d.text((dx0, y + 140), 'derived here: P(click) ~ |psi|^2.', fill=INK)
    d.text((dx0, y + 156), 'not derivable here: one quantum,', fill=INK)
    d.text((dx0, y + 172), 'one click. A classical field spreads;', fill=INK)
    d.text((dx0, y + 188), 'a photon does not.', fill=INK)
    img.save(path)


def main():
    print('=' * 68)
    print('PART 36: THE BORN RULE, DERIVED — AND WHERE THE DERIVATION STOPS')
    print('     (render/detector.py validated at import)')
    print('=' * 68)
    print("Part 7's sampler is gone. The screen is a column of absorbing")
    print('cells whose phases are read from the engine\'s thermal gas.')
    print()

    gas = thermal_gas()
    dep, inten = {}, None
    for a in AMPS:
        dep[a], it = deposits(a)
        if a == 1.0:
            inten = it
    eps = float(dep[1.0].sum())      # one quantum per packet
    x = dep[1.0] / eps
    screen = ThermalScreen(NY, eps)

    fills = np.zeros((SHOTS, NY))
    c_therm = np.zeros((SHOTS, NY), dtype=int)
    c_sq = np.zeros((SHOTS, NY), dtype=int)
    c_cold = 0
    rate = {a: 0.0 for a in AMPS}
    for s in range(SHOTS):
        for _ in range(SHOT_GAP):
            gas.step()
        ph = gas_phases(gas_frame(gas), NY)
        fills[s] = ph
        c_therm[s] = screen.shot(dep[1.0], ph)
        c_sq[s] = screen.shot(dep[1.0], ph ** 2)
        c_cold += int(screen.shot(dep[1.0], np.zeros(NY)).sum())
        for a in AMPS:
            rate[a] += screen.shot(dep[a], ph).sum()

    # [135] the microstate
    ks = ks_uniform(fills)
    ac = float(np.mean([np.corrcoef(fills[:-1, c], fills[1:, c])[0, 1]
                        for c in range(NY)]))
    cc = np.corrcoef(fills.T)
    off = cc[~np.eye(NY, dtype=bool)]
    print(f'[135] the detector\'s microstate, read from a {GAS_N}x{GAS_N} '
          f'Critters gas at')
    print(f'     density {GAS_DENSITY} (12-bit parity readout, groups of 32 '
          f'bits, {SHOT_GAP} ticks between shots):')
    print(f'     uniformity: KS = {ks[0]:.4f} over {fills.size:,} samples '
          f'(rejection threshold {ks[1]:.4f}); mean {fills.mean():.4f}')
    print(f'     independence: cell-cell correlation {off.mean():+.4f} '
          f'(largest |r| {np.abs(off).max():.2f}); shot-to-shot '
          f'autocorrelation {ac:+.4f}')
    print('     -> thermal, and the engine made it: no random-number')
    print('        generator is called anywhere in the detector.')
    print()

    # [136] linear response
    p_therm = c_therm.mean(axis=0)
    p_sq = c_sq.mean(axis=0)
    a_t, b_t = linear_fit(x, p_therm)
    a_s, b_s = linear_fit(x, p_sq)
    sel = x > 0.25 * x.max()
    ex_t = loglog_exponent(x[sel], p_therm[sel])
    amps = np.array(AMPS)
    rates = np.array([rate[a] / SHOTS for a in AMPS])
    dsum = np.array([dep[a].sum() / eps for a in AMPS])
    ex_amp = loglog_exponent(amps, rates)
    ex_dep = loglog_exponent(amps, dsum)
    print(f'[136] linear response, {SHOTS} shots, one quantum = one packet '
          f'(eps = {eps:.3f}):')
    print(f'     thermal detector:  P(click) = {a_t:.3f} x (energy/quantum) '
          f'{b_t:+.4f}; exponent {ex_t:.2f}')
    print(f'     phase^2 detector:  P(click) = {a_s:.3f} x (energy/quantum) '
          f'{b_s:+.4f}   (density at threshold 1/2)')
    print(f'     cold detector:     {c_cold} clicks in {SHOTS} shots '
          f'(largest single-cell deposit {x.max():.3f} quanta)')
    print(f'     amplitude sweep {AMPS}: deposit ~ amp^{ex_dep:.2f}, '
          f'clicks/shot ~ amp^{ex_amp:.2f}')
    print('     -> P ~ |psi|^2 is the linear response of a thermal absorber')
    print('        to weak deposits: any smooth microstate density gives')
    print('        the law (only its rate changes); a cold one gives')
    print('        nothing. Born, for positions, derived.')
    print()

    # [137] the double slit
    hist = c_therm.sum(axis=0).astype(float)
    rng = np.random.default_rng(7)
    hist_s = np.bincount(render_clicks(inten, rng, int(hist.sum())),
                         minlength=NY).astype(float)
    r_hist = float(np.corrcoef(hist, inten)[0, 1])
    r_samp = float(np.corrcoef(hist_s, inten)[0, 1])
    expect = SHOTS * x
    m = expect > 5
    chi2 = float(np.mean((hist[m] - expect[m]) ** 2 / expect[m]))
    sm = np.convolve(hist, np.ones(3) / 3, mode='same')
    spacing, peaks = fringe_spacing(sm)
    sp_w, pk_w = fringe_spacing(inten)
    print(f'[137] the double slit through the physical detector:')
    print(f'     {int(hist.sum())} clicks from {SHOTS} shots; histogram vs '
          f'wave energy r = {r_hist:.4f} (part 7\'s sampler, same count: '
          f'{r_samp:.4f}); reduced chi^2 vs the linear law {chi2:.2f}')
    print(f'     fringes: {len(peaks)} maxima, spacing {spacing:.1f} cells '
          f'(wave: {len(pk_w)}, {sp_w:.1f}); visibility '
          f'{visibility(sm):.2f} (wave {visibility(inten):.2f})')
    print('     -> the pattern assembles shot by shot from a detector that')
    print('        was never told the Born rule (films/born_buildup.gif).')
    print()

    # [138] anticorrelation
    NA = c_therm[:, :NY // 2].sum(axis=1)
    NB = c_therm[:, NY // 2:].sum(axis=1)
    g2 = float(np.mean(NA * NB) / (NA.mean() * NB.mean()))
    N = NA + NB
    pn = [('0', float(np.mean(N == 0))), ('1', float(np.mean(N == 1))),
          ('2 or more', float(np.mean(N >= 2)))]
    print('[138] where the derivation stops — one quantum, two halves of')
    print('      the screen:')
    print(f'     coincidence ratio g2 = <N_A N_B>/(<N_A><N_B>) = {g2:.3f}')
    print(f'     (classical field: 1; single photons: {GR_1986[0]} ± '
          f'{GR_1986[1]}, Grangier-Roger 1986; part 7\'s sampler: 0)')
    print(f'     clicks per shot: P(0) = {pn[0][1]:.3f}, P(1) = '
          f'{pn[1][1]:.3f}, P(2+) = {pn[2][1]:.3f}   (Poisson(1): '
          f'0.368, 0.368, 0.264)')
    print('     -> a classical field spreads its energy over the whole')
    print('        screen and thermal cells click independently, so one')
    print('        quantum arrives in two places at the classical rate,')
    print('        or nowhere. What part 7\'s sampler had installed was')
    print('        not the Born rule — that is derived above — but the')
    print('        indivisibility of the quantum: one packet, one click.')
    print('        That needs a quantum engine, as part 35\'s singlet did.')
    print('        The seam between classical and quantum is measured')
    print('        here at g2: intensity statistics on one side, particle')
    print('        number and Bell correlations on the other.')

    figure(fills, x, p_therm, p_sq, hist, inten, hist_s, ks, pn, g2,
           'films/born.png')
    film_buildup(c_therm, 'films/born_buildup.gif')
    print('\n     films/born.png, films/born_buildup.gif')


if __name__ == '__main__':
    main()
