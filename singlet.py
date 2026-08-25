"""Part 35: the singlet, derived.

Part 2 installed the singlet law. When a deep pair's two ends were
engine-adjacent, one random draw resolved both outcomes, with B
agreeing with A at probability sin^2((ta - tb)/2). The Tsirelson value
and the flat marginals followed from that formula — which is why the
paper's section 3 carried an honest-accounting box: no-signaling was
engineered, not derived.

This part removes the formula. The deep sector is now a quantum
register (engine/qdeep.py): a pair is two qubits prepared in the
singlet by local unitary gates, an analyzer is a single-qubit
rotation, and readout is the engine's one measurement rule — the Born
rule, which part 11 [37] derived from branch-swap symmetry and which
is installed here as the register's readout. That is the only
installed component left in the experiment. Everything the physicist
measures now has to come out of the state.

  [131] the physicist's part-2 experiment, rerun UNCHANGED on the new
        engine (behind the firewall it cannot tell the engine changed):
        |S| at the predicted placement and at the control.
  [132] the correlation curve E(delta) across a sweep of relative
        analyzer angles: the singlet's -cos(delta), the separable
        control's -cos(delta)/2, and Bell's deterministic model's
        straight lines (part 2's classical branch) for comparison.
  [133] |S| as the analyzer offset is swept: the Tsirelson peak at
        45 degrees, above the classical bound of 2 across a band.
  [134] no-signaling, derived: the creator's log computes each end's
        reduced state under both far settings (identical to machine
        precision); the physicist's audit measures the marginals.

The chain this part makes explicit: part 11 derives the Born rule ->
installed as the engine's readout -> the singlet correlations,
Tsirelson's bound, and no-signaling are theorems of the state ->
part 2's result stands with its installed formula removed.
"""
import itertools
import math

import numpy as np
from PIL import Image, ImageDraw

from engine.substrate import Substrate
from engine.deep import COHERENCE_LENGTH
from engine import qdeep
from render.screen import Renderer
from physicist.instruments import Instruments
from physicist import bell_experiments as bx
from physicist import singlet_experiments as sx

SIZE = 128
PORTALS = [((16, 16), (96, 32), (12, 12))]

# validated dark-mode categorical palette (dataviz slots 1-3)
C_BLUE, C_ORANGE, C_GREEN = (57, 135, 229), (217, 89, 38), (25, 158, 112)
INK, MUTED, GRIDC = (195, 194, 183), (122, 122, 130), (38, 38, 44)
BG = (14, 14, 18)

_seed_counter = itertools.count(5000)
_last_deep = []


def make_lab():
    """Same universe as parts 1 and 2 — same rule, same chart — with
    the quantum register in place of the installed deep-matter law."""
    def new_universe():
        sub = Substrate(SIZE)
        ren = Renderer(sub, swaps=PORTALS)
        deep = qdeep.QuantumDeepField(sub, np.random.default_rng(
            next(_seed_counter)))
        _last_deep.append(deep)

        def tick(k=1):
            for _ in range(k):
                sub.step()
                deep.tick()

        def emit_pair(sa, sb):
            ea = (int(ren.src_y[sa]), int(ren.src_x[sa]))
            eb = (int(ren.src_y[sb]), int(ren.src_x[sb]))
            deep.emit(ea, eb)

        def set_analyzer(s, theta):
            e = (int(ren.src_y[s]), int(ren.src_x[s]))
            deep.set_setting(e, theta)

        return Instruments(ren.frame, ren.poke, tick, emit_pair, set_analyzer)
    return new_universe


def bell_model(delta):
    """Bell's 1964 deterministic model, part 2's classical branch:
    A = sign cos(ta - lam), B = -sign cos(tb - lam), lam uniform."""
    d = abs(delta) % (2 * math.pi)
    d = min(d, 2 * math.pi - d)
    return -(1 - 2 * d / math.pi)


def figure(deltas, E_q, e_q, E_c, e_c, offsets, S_q, S_c, marg, rho_diff,
           path):
    W, Ht = 1560, 600
    img = Image.new('RGB', (W, Ht), BG)
    d = ImageDraw.Draw(img)
    d.text((20, 12), 'PART 35 - THE SINGLET, DERIVED: a quantum register '
           'in place of the installed law', fill=INK)

    # (a) correlation curve
    ax0, ay0, ax1, ay1 = 70, 80, 520, 500
    d.text((ax0, ay0 - 40), '[132] E(delta) = <AB> vs relative analyzer '
           'angle. points: measured', fill=INK)
    d.text((ax0, ay0 - 24), 'from screen flashes; lines: -cos (singlet), '
           '-cos/2 (separable), Bell 1964.', fill=INK)

    def axy(deg, E):
        return (ax0 + (ax1 - ax0) * deg / 180.0,
                ay1 - (ay1 - ay0) * (E + 1) / 2.0)
    for Ev in (-1.0, -0.5, 0.0, 0.5, 1.0):
        d.line([axy(0, Ev), axy(180, Ev)], fill=GRIDC)
        d.text((ax0 - 36, axy(0, Ev)[1] - 6), f'{Ev:+.1f}', fill=MUTED)
    for deg in (0, 45, 90, 135, 180):
        d.text((axy(deg, -1)[0] - 8, ay1 + 8), f'{deg}', fill=MUTED)
    d.text((ax0 + 150, ay1 + 26), 'relative angle (degrees)', fill=MUTED)
    fine = np.linspace(0, math.pi, 200)
    d.line([axy(math.degrees(x), -math.cos(x)) for x in fine],
           fill=MUTED, width=2)
    d.line([axy(math.degrees(x), -0.5 * math.cos(x)) for x in fine],
           fill=MUTED, width=1)
    pts = [axy(math.degrees(x), bell_model(x)) for x in fine]
    for i in range(0, len(pts) - 4, 8):
        d.line(pts[i:i + 4], fill=C_GREEN, width=1)
    for (E, e, col) in ((E_c, e_c, C_ORANGE), (E_q, e_q, C_BLUE)):
        for x, Ev, ee in zip(deltas, E, e):
            px, py = axy(math.degrees(x), Ev)
            y1, y2 = axy(0, Ev - ee)[1], axy(0, Ev + ee)[1]
            d.line([(px, y1), (px, y2)], fill=col, width=1)
            d.ellipse([px - 4, py - 4, px + 4, py + 4], fill=col)
    d.line([(ax0 + 14, ay0 + 12), (ax0 + 40, ay0 + 12)], fill=C_BLUE, width=3)
    d.text((ax0 + 48, ay0 + 6), 'engine-adjacent ends (singlet)', fill=INK)
    d.line([(ax0 + 14, ay0 + 32), (ax0 + 40, ay0 + 32)], fill=C_ORANGE,
           width=3)
    d.text((ax0 + 48, ay0 + 26), 'engine-far ends (separable control)',
           fill=INK)
    d.line([(ax0 + 14, ay0 + 52), (ax0 + 40, ay0 + 52)], fill=C_GREEN,
           width=1)
    d.text((ax0 + 48, ay0 + 46), "Bell's deterministic model (part 2's "
           'control)', fill=INK)

    # (b) CHSH sweep
    bx0, by0, bx1, by1 = 620, 80, 1040, 500
    d.text((bx0, by0 - 40), '[133] |S| as the B analyzers turn by a '
           'common offset.', fill=INK)
    d.text((bx0, by0 - 24), 'A in {0, 90}; B in {phi, phi + 90}. '
           'phi = 45 is the part-2 game.', fill=INK)

    def bxy(deg, S):
        return (bx0 + (bx1 - bx0) * deg / 90.0,
                by1 - (by1 - by0) * S / 3.0)
    for Sv in (0.0, 1.0, 2.0, 3.0):
        d.line([bxy(0, Sv), bxy(90, Sv)], fill=GRIDC)
        d.text((bx0 - 30, bxy(0, Sv)[1] - 6), f'{Sv:.0f}', fill=MUTED)
    for deg in (0, 15, 30, 45, 60, 75, 90):
        d.text((bxy(deg, 0)[0] - 8, by1 + 8), f'{deg}', fill=MUTED)
    d.text((bx0 + 130, by1 + 26), 'offset phi (degrees)', fill=MUTED)
    yb = bxy(0, 2.0)[1]
    for xx in range(bx0, bx1, 10):
        d.line([(xx, yb), (xx + 5, yb)], fill=INK)
    d.text((bx0 + 6, yb - 16), 'classical / screen-local bound 2', fill=INK)
    yt = bxy(0, 2 * math.sqrt(2))[1]
    for xx in range(bx0, bx1, 10):
        d.line([(xx, yt), (xx + 5, yt)], fill=MUTED)
    d.text((bx0 + 6, yt - 16), 'Tsirelson 2 sqrt 2 = 2.828', fill=MUTED)
    for (S, col) in ((S_c, C_ORANGE), (S_q, C_BLUE)):
        pts = [bxy(math.degrees(p), s) for p, s in zip(offsets, S)]
        d.line(pts, fill=col, width=2)
        for px, py in pts:
            d.ellipse([px - 4, py - 4, px + 4, py + 4], fill=col)
    d.text((bx0 + 6, by1 - 60), 'blue: singlet, rises above the bound',
           fill=C_BLUE)
    d.text((bx0 + 6, by1 - 44), 'orange: separable control, never does',
           fill=C_ORANGE)

    # (c) no-signaling audit
    cx0, cy0, cx1, cy1 = 1140, 80, 1520, 500
    d.text((cx0, cy0 - 40), '[134] no-signaling. each station\'s mean',
           fill=INK)
    d.text((cx0, cy0 - 24), 'outcome, split by the FAR setting.', fill=INK)

    def cxy(i, m):
        return (cx0 + 30 + i * 36, cy1 - (cy1 - cy0) * (m + 0.12) / 0.24)
    for mv in (-0.1, -0.05, 0.0, 0.05, 0.1):
        d.line([(cx0, cxy(0, mv)[1]), (cx1, cxy(0, mv)[1])], fill=GRIDC)
        d.text((cx0 - 40, cxy(0, mv)[1] - 6), f'{mv:+.2f}', fill=MUTED)
    i = 0
    for side in ('A', 'B'):
        for own in (0, 1):
            for far in (0, 1):
                m, se = marg[side][own][far]
                px, py = cxy(i, m)
                col = C_BLUE if far == 0 else C_ORANGE
                y1, y2 = cxy(0, m - 2 * se)[1], cxy(0, m + 2 * se)[1]
                d.line([(px, y1), (px, y2)], fill=col, width=2)
                d.ellipse([px - 5, py - 5, px + 5, py + 5], fill=col)
                if far == 0:
                    d.text((px - 6, cy1 + 8), f'{side}{own}', fill=MUTED)
                i += 1
            i += 1
    d.text((cx0, cy1 + 26), 'blue: far setting 0; orange: far setting 1;',
           fill=MUTED)
    d.text((cx0, cy1 + 42), 'bars: 2 standard errors.', fill=MUTED)
    d.text((cx0, cy0 + 8), 'engine: reduced state of each end under',
           fill=INK)
    d.text((cx0, cy0 + 24), f'the two far settings differ by {rho_diff:.1e}',
           fill=INK)
    d.text((cx0, cy0 + 40), '(a theorem of the algebra, not a tuning).',
           fill=INK)
    d.text((cx0, cy0 + 70), 'installed here: the Born rule (part 11 [37]).',
           fill=MUTED)
    d.text((cx0, cy0 + 86), 'derived here: singlet law, Tsirelson,',
           fill=MUTED)
    d.text((cx0, cy0 + 102), 'no-signaling.', fill=MUTED)
    img.save(path)


def main():
    lab = make_lab()
    print('=' * 68)
    print('PART 35: THE SINGLET, DERIVED')
    print('     (engine/qdeep.py validated at import: singlet preparation,')
    print('      singlet law, and reduced-state invariance)')
    print('=' * 68)
    print('The deep sector is now a quantum register. The formula')
    print('sin^2((ta - tb)/2) of part 2 appears nowhere in the engine.')
    print('Installed: the Born rule, derived in part 11 [37].')
    print()

    # [131] the physicist's part-2 code, unchanged
    main_r = bx.deep_chsh(lab, bx.DEEP_L, bx.DEEP_R)
    ctrl_r = bx.deep_chsh(lab, bx.DEEP_CTRL_L, bx.DEEP_CTRL_R, seed=18)
    se = 2 / math.sqrt(main_r['n_used'] / 4)
    print('[131] the part-2 experiment, rerun unchanged on the new engine:')
    print(f'     predicted placement:  |S| = {abs(main_r["S"]):.3f} '
          f'± {se:.3f}   (classical bound 2, Tsirelson 2.828)')
    print(f'     control placement:    |S| = {abs(ctrl_r["S"]):.3f} '
          f'± {se:.3f}   (separable: the source had no entangling gate)')
    print(f'     physicist\'s no-signaling audit, predicted placement: max')
    print(f'     marginal shift under the far setting = '
          f'{main_r["signal_leak"]:.3f}')
    print('     -> the physicist\'s code is part 2\'s, byte for byte. Behind')
    print('        the firewall it cannot tell that the installed law is')
    print('        gone; the numbers it measures are unchanged.')
    print()

    # [132] correlation curve
    deltas = np.linspace(0, math.pi, 19)
    E_q, e_q = sx.correlation_curve(lab, bx.DEEP_L, bx.DEEP_R, deltas)
    E_c, e_c = sx.correlation_curve(lab, bx.DEEP_CTRL_L, bx.DEEP_CTRL_R,
                                    deltas, seed=24)
    pred_q = -np.cos(deltas)
    pred_c = -0.5 * np.cos(deltas)
    rms_q = float(np.sqrt(np.mean((E_q - pred_q) ** 2)))
    rms_c = float(np.sqrt(np.mean((E_c - pred_c) ** 2)))
    ok = e_q > 0  # perfect (anti)correlation at 0 and 180 has no scatter
    chi_q = float(np.mean(((E_q[ok] - pred_q[ok]) / e_q[ok]) ** 2))
    print('[132] the correlation curve, 19 relative angles x 1500 pairs:')
    print(f'     engine-adjacent: E(delta) vs -cos(delta): rms residual '
          f'{rms_q:.3f}, reduced chi^2 {chi_q:.2f}')
    print(f'     engine-far:      E(delta) vs -cos(delta)/2: rms residual '
          f'{rms_c:.3f}')
    print(f'     E at 0 / 90 / 180 degrees, adjacent: {E_q[0]:+.3f} '
          f'{E_q[9]:+.3f} {E_q[18]:+.3f}; far: {E_c[0]:+.3f} '
          f'{E_c[9]:+.3f} {E_c[18]:+.3f}')
    print('     -> the singlet law is now a measurement of the state, not')
    print('        a formula in the engine. The separable control keeps')
    print("        half the amplitude; Bell's deterministic model (part 2's")
    print('        control) would give straight lines.')
    print()

    # [133] CHSH sweep
    offsets = np.linspace(0, math.pi / 2, 9)
    S_q = sx.chsh_sweep(lab, bx.DEEP_L, bx.DEEP_R, offsets)
    S_c = sx.chsh_sweep(lab, bx.DEEP_CTRL_L, bx.DEEP_CTRL_R, offsets, seed=30)
    se_s = 2 / math.sqrt(2000 / 4)
    band = [math.degrees(p) for p, s in zip(offsets, S_q)
            if s - 2.0 > 2 * se_s]
    print('[133] |S| against the analyzer offset, 9 offsets x 2000 pairs')
    print(f'     (standard error on |S|: {se_s:.2f}):')
    print(f'     singlet:  ' + ' '.join(f'{s:.2f}' for s in S_q))
    print(f'     control:  ' + ' '.join(f'{s:.2f}' for s in S_c))
    print(f'     peak {S_q.max():.3f} at {math.degrees(offsets[S_q.argmax()]):.0f}'
          f' degrees (Tsirelson 2.828); more than two standard errors above')
    print(f'     the bound of 2 from {band[0]:.0f} to {band[-1]:.0f} degrees; '
          f'at 0 and 90 the singlet sits AT the bound, as it should.')
    print(f'     control peak {S_c.max():.3f}: never above 2.')
    print()

    # [134] no-signaling
    marg = sx.marginal_audit(lab, bx.DEEP_L, bx.DEEP_R, bx.ANGLES_B)
    worst = 0.0
    for side in ('A', 'B'):
        for own in (0, 1):
            (m0, s0), (m1, s1) = marg[side][own][0], marg[side][own][1]
            z = abs(m0 - m1) / math.sqrt(s0 ** 2 + s1 ** 2)
            worst = max(worst, z)
    psi = qdeep.singlet()
    rho_diff = 0.0
    for ta in (0.0, math.pi / 2, 1.234):
        ra = [qdeep.reduced_a(qdeep.analyzed(psi, ta, tb))
              for tb in bx.ANGLES_B]
        rb = [qdeep.reduced_b(qdeep.analyzed(psi, tb, ta))
              for tb in bx.ANGLES_A]
        rho_diff = max(rho_diff, float(np.abs(ra[0] - ra[1]).max()),
                       float(np.abs(rb[0] - rb[1]).max()))
    print('[134] no-signaling, derived:')
    print('     physicist: mean outcome per station, split by own and far')
    print('     setting (12000 pairs):')
    for side in ('A', 'B'):
        for own in (0, 1):
            (m0, s0), (m1, s1) = marg[side][own][0], marg[side][own][1]
            print(f'       <{side}|own={own}>: far=0: {m0:+.3f}±{s0:.3f}   '
                  f'far=1: {m1:+.3f}±{s1:.3f}')
    print(f'     largest far-setting shift: {worst:.2f} standard errors')
    print(f'     creator: reduced state of each end under the two far')
    print(f'     settings differs by {rho_diff:.1e} — the analyzer rotation')
    print('     on one qubit commutes with everything done to the other.')
    print('     Part 2 engineered flat marginals into its formula; here')
    print('     they are a theorem of the algebra.')
    print()

    print('=' * 68)
    print("CREATOR'S LOG (what actually happened in the engine)")
    print('=' * 68)
    joint = next(t for dd in _last_deep for t in dd.trace
                 if t['mode'] == 'joint')
    cls = next(t for dd in _last_deep for t in dd.trace
               if t['mode'] == 'classical')
    amp = qdeep.singlet()
    print('predicted placement: ends engine-adjacent (distance '
          f'{joint["engine_dist"]} <= {COHERENCE_LENGTH}); the source applied')
    print('  X(b) H(a) CNOT(a,b) Z(a) to |00> and holds ONE two-qubit state:')
    print(f'  amplitudes |00> {amp[0, 0].real:+.3f}  |01> {amp[0, 1].real:+.3f}'
          f'  |10> {amp[1, 0].real:+.3f}  |11> {amp[1, 1].real:+.3f}')
    print(f'control placement:   ends engine-far (distance '
          f'{cls["engine_dist"]}); no entangling gate can reach across;')
    print('  the source emitted a product state with a shared polarization.')
    print()
    print('What was removed: the formula. What was installed: the Born')
    print('rule, from part 11. What emerged: the singlet law, the Tsirelson')
    print('value, and no-signaling. The pair still never had two locations')
    print('in the mechanism; separation was a property of the rendering.')

    figure(deltas, E_q, e_q, E_c, e_c, offsets, S_q, S_c, marg, rho_diff,
           'films/singlet.png')
    print('\n     films/singlet.png')


if __name__ == '__main__':
    main()
