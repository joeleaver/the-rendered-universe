"""Part 44: emission from the rule, not from a gate.

Parts 40 to 43 created every Hawking pair by hand: H on the horizon
qubit, CNOT into its neighbour, then the horizon qubit leaves. In parts
23 and 24 the radiation was not installed — it emerged from the flow,
which split the vacuum's own entanglement across the horizon. This part
removes the gate. The only boundary operation left is that the horizon
qubit leaves; whatever entanglement it carries out must come from the
interior rule acting on it before it goes, or from the state's own
entanglement across the cut.

  [166] the gate removed, |0...0> start, part 41's fractal rule: the
        radiation entropy after k emissions against the Page triangle,
        for L = 16 and L = 1 interior layers per emission, next to the
        gated curve of part 40. The rule entangles the horizon qubit
        with the interior before it leaves; the triangle is intact.
  [167] a vacuum with its own entanglement across every cut — the
        cluster state, one bit per cut — in place of |0...0>, and no
        gate: under the static rule the radiation entropy is one bit,
        flat (the cut's bit, re-emitted every time: part 23's horizon
        that radiates but stores nothing); under transport, where the
        emitted qubit's partner is its neighbour and is carried to the
        pile, the triangle; under the fractal rule, the triangle.
  [168] the whole of part 40's battery with no gate anywhere: message
        recovery at the Page time, no pairwise wormhole, the circuit's
        minimal cut saturated and going around the interior past N/2.
  [169] the accounting: the register's installed list is now a finite
        register, one local rule, and a boundary where qubits leave.
        Pair creation was the rule's own entangling of the boundary
        qubit before it left — in the flow of part 23, the vacuum's
        entanglement split by the horizon; here, the rule's.
"""
import time

import numpy as np
from PIL import Image, ImageDraw

import scramble as sc
from scramble import N, L_HEAD, Hole, entropy_bits, mutual_bits, first_k
from qca import make_rule

# validated dark-mode categorical palette (dataviz slots 1-3)
C_BLUE, C_ORANGE, C_GREEN = (57, 135, 229), (217, 89, 38), (25, 158, 112)
INK, MUTED, GRIDC = (195, 194, 183), (122, 122, 130), (38, 38, 44)
BG = (14, 14, 18)

FRACTAL = make_rule((1,), 1)     # CZ S H on the rendered line


def cluster_vacuum(H):
    """|+...+> then CZ on every bond of the hole: one bit across every
    cut, recorded in the causal network like any other gate."""
    t = H.tab
    for q in H.hole:
        t.h(q)
    for p in range(len(H.hole) - 1):
        a, b = H.hole[p], H.hole[p + 1]
        t.h(b)
        t.cnot(a, b)
        t.h(b)
        H._node(a, b)


def run(rule, L, vacuum='zero', seed=0, message_at=None, pairs_at=None,
        cut_at=()):
    """Part 40's evaporation with no pair-creation gate: each step the
    horizon qubit leaves, then the interior runs L layers of `rule`
    ('static', 'transport', or a callable). Under transport the emitted
    qubit's neighbour is taken as its partner and carried to the pile."""
    rng = np.random.default_rng(seed)
    H = Hole()
    M, R0 = N, N + 1
    if vacuum == 'cluster':
        cluster_vacuum(H)
    if message_at is not None:
        H.tab.h(R0)
        H.tab.cnot(R0, M)
    S, MI, cuts, pairs = [0], [0], {}, None
    k = 0
    while H.hole:
        H.emit()
        if rule == 'transport' and H.hole:
            H.stored.add(len(H.hole) - 1)
        k += 1
        if message_at is not None and k == message_at:
            H.hole.append(M)
            H.stored.add(len(H.hole) - 1)
        for layer in range(L):
            if rule == 'transport':
                H.transport_layer()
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
            pairs = dict(map=m, block=np.array(block))
        if k in cut_at:
            cuts[k] = H.min_cut(min(len(H.rad), len(H.hole)))
    return dict(S=np.array(S), MI=np.array(MI), pairs=pairs, cuts=cuts,
                nodes=H.n_nodes)


# ------------------------------------------------ the figure

def figure(cur, gated, vac, hp, cuts, path):
    W, Ht = 1560, 560
    img = Image.new('RGB', (W, Ht), BG)
    d = ImageDraw.Draw(img)
    d.text((20, 12), 'PART 44 - EMISSION FROM THE RULE, NOT FROM A GATE',
           fill=INK)
    ks = np.arange(N + 1)
    page = np.minimum(ks, N - ks)

    def title(x, y0, lines):
        for i, txt in enumerate(lines):
            d.text((x, y0 - 16 * (len(lines) - i) - 6), txt, fill=INK)

    def frame(x0, y0, x1, y1, ymax, step):
        for v in range(0, int(ymax) + 1, step):
            y = y1 - (y1 - y0) * v / ymax
            d.line([(x0, y), (x1, y)], fill=GRIDC)
            d.text((x0 - 26, y - 6), f'{v}', fill=MUTED)
        for kk in (0, 30, 60, 90, 120):
            x = x0 + (x1 - x0) * kk / N
            d.line([(x, y1), (x, y1 + 4)], fill=MUTED)
            d.text((x - 8, y1 + 6), f'{kk}', fill=MUTED)

    # (a) no gate, |0...0>
    ax0, ay0, ax1, ay1 = 60, 110, 460, 420
    title(ax0, ay0, ['[166] no gate, from |0...0>: the fractal rule at L = '
                     '16 (blue) and',
                     'L = 1 (dotted); part 40\'s gated hole (gray); the '
                     'triangle (thin).'])
    frame(ax0, ay0, ax1, ay1, 64, 16)

    def axy(kk, v):
        return (ax0 + (ax1 - ax0) * kk / N, ay1 - (ay1 - ay0) * v / 64)
    d.line([axy(kk, v) for kk, v in zip(ks, page)], fill=GRIDC, width=1)
    d.line([axy(kk, v) for kk, v in zip(ks, gated)], fill=MUTED, width=4)
    d.line([axy(kk, v) for kk, v in zip(ks, cur['L16'])], fill=C_BLUE, width=2)
    for kk in range(0, N, 3):
        d.line([axy(kk, cur['L1'][kk]), axy(kk + 1, cur['L1'][kk + 1])],
               fill=C_BLUE, width=1)
    for kk, v in cuts.items():
        px, py = axy(kk, v)
        d.ellipse([px - 4, py - 4, px + 4, py + 4], outline=C_ORANGE, width=2)
    d.text((ax0, ay1 + 22), 'emissions k; up: S_rad, bits. circles: the '
           'minimal cut in the circuit.', fill=MUTED)

    # (b) the cluster vacuum
    bx0, by0, bx1, by1 = 560, 110, 960, 420
    title(bx0, by0, ['[167] a vacuum with a bit across every cut (the '
                     'cluster state), no gate:',
                     'static (gray), transport (green), the fractal rule '
                     '(blue).'])
    frame(bx0, by0, bx1, by1, 64, 16)

    def bxy(kk, v):
        return (bx0 + (bx1 - bx0) * kk / N, by1 - (by1 - by0) * v / 64)
    d.line([bxy(kk, v) for kk, v in zip(ks, page)], fill=GRIDC, width=1)
    d.line([bxy(kk, v) for kk, v in zip(ks, vac['transport'])], fill=C_GREEN,
           width=5)
    d.line([bxy(kk, v) for kk, v in zip(ks, vac['fractal'])], fill=C_BLUE,
           width=2)
    d.line([bxy(kk, v) for kk, v in zip(ks, vac['static'])], fill=MUTED, width=2)
    d.text((bx0, by1 + 22), 'emissions k; up: S_rad, bits', fill=MUTED)

    # (c) Hayden-Preskill without a gate
    cx0, cy0, cx1, cy1 = 1060, 110, 1460, 420
    title(cx0, cy0, ['[168] a message in at k0 = 30 (solid) or 90 (thin), '
                     'no gate: I(reference :',
                     'radiation); the fractal rule from |0...0> (blue) and '
                     'from the cluster vacuum (green).'])
    frame(cx0, cy0, cx1, cy1, 2.5, 1)

    def cxy(kk, v):
        return (cx0 + (cx1 - cx0) * kk / N, cy1 - (cy1 - cy0) * v / 2.5)
    for (name, k0), MI in hp.items():
        col = C_BLUE if name == 'zero' else C_GREEN
        off = -0.05 if name == 'zero' else 0.05
        d.line([cxy(kk, v + off) for kk, v in zip(ks, MI[:N + 1])], fill=col,
               width=3 if k0 == 30 else 1)
    x = cx0 + (cx1 - cx0) * 60 / N
    d.line([(x, cy0), (x, cy1)], fill=C_ORANGE)
    d.text((x + 4, cy0 + 2), 'Page time', fill=C_ORANGE)
    d.text((cx0, cy1 + 22), 'emissions k; up: bits (offset by 0.05 for '
           'visibility)', fill=MUTED)

    lines = [('measured, not assumed: the pair-creation gate was never needed. '
              'the rule entangles the boundary qubit before it leaves, and '
              'the curve,', INK),
             ('the recovery, the pairwise blindness, and the cut are unchanged. '
              'installed now: a finite register, one local rule, a boundary '
              'where qubits leave.', C_ORANGE)]
    for i, (txt, col) in enumerate(lines):
        d.text((60, 480 + i * 17), txt, fill=col)
    img.save(path)


# ------------------------------------------------ the experiments

def main():
    t00 = time.time()
    print('=' * 68)
    print('PART 44: EMISSION FROM THE RULE, NOT FROM A GATE')
    print('=' * 68)
    print(f'Part 40\'s hole, N = {N}, with the Hawking-pair gate removed: each')
    print('step the horizon qubit leaves, then the interior runs L layers of')
    print('its rule. Nothing else touches the boundary.')
    print()
    ks = np.arange(N + 1)
    page = np.minimum(ks, N - ks)

    # [166] no gate, |0...0>
    print('[166] the gate removed, |0...0> start, the fractal rule CZ S H:')
    cur = {'L16': run(FRACTAL, L_HEAD)['S'], 'L1': run(FRACTAL, 1)['S']}
    gated = sc.run(FRACTAL, L_HEAD)['S']
    print('        k    no gate L=16   no gate L=1   gated (part 41)   min(k, N-k)')
    for kk in (0, 1, 2, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120):
        print(f'     {kk:4d}       {cur["L16"][kk]:5d}          {cur["L1"][kk]:5d}'
              f'          {gated[kk]:5d}            {page[kk]:5d}')
    for name, S in (('L = 16', cur['L16']), ('L = 1', cur['L1'])):
        print(f'     no gate, {name}: S_max {S.max()}, mean deficit from the '
              f'triangle {(page - S).mean():.2f} bits, deficit')
        print(f'       from the gated curve {(gated - S).mean():+.2f}')
    print('     the first qubit leaves in |0> and carries nothing; every later')
    print('     one has been through the rule, which entangles it with the')
    print('     interior — the rule is the pair creation. The curve is the')
    print('     triangle one emission late at L = 16 and two late at L = 1,')
    print('     where the boundary qubit gets a single CZ with its neighbour')
    print('     before it leaves.')
    print(f'     [{time.time() - t00:.0f}s]')
    print()

    # [167] the cluster vacuum
    print('[167] a vacuum with its own entanglement — the cluster state, one')
    print('      bit across every cut — in place of |0...0>, and no gate:')
    vac = {'static': run('static', 1, vacuum='cluster')['S'],
           'transport': run('transport', L_HEAD, vacuum='cluster')['S'],
           'fractal': run(FRACTAL, L_HEAD, vacuum='cluster')['S']}
    print('        k    static   transport   fractal   min(k, N-k)')
    for kk in (0, 1, 2, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120):
        print(f'     {kk:4d}    {vac["static"][kk]:5d}     {vac["transport"][kk]:5d}'
              f'       {vac["fractal"][kk]:5d}       {page[kk]:5d}')
    print(f'     static: {vac["static"].max()} bit, flat — the cut\'s bit, carried '
          f'out and replaced by the next cut\'s: part 23\'s')
    print('       horizon, radiating without storing. transport: the emitted')
    print(f'       qubit\'s partner is its neighbour, carried to the pile — deficit '
          f'{(page - vac["transport"]).mean():.2f} bits; fractal:')
    print(f'       deficit {(page - vac["fractal"]).mean():.2f}. The vacuum\'s '
          f'own entanglement across the horizon is the pair.')
    print(f'     [{time.time() - t00:.0f}s]')
    print()

    # [168] the battery
    print('[168] part 40\'s battery with no gate anywhere (fractal rule, L = 16):')
    hp = {}
    for vacuum in ('zero', 'cluster'):
        for k0 in (30, 90):
            hp[(vacuum, k0)] = run(FRACTAL, L_HEAD, vacuum=vacuum, message_at=k0)['MI']
    print('        start      k0   first I >= 1   I = 2 (recovered)')
    for (vacuum, k0), MI in hp.items():
        print(f'     {vacuum:9s}  {k0:4d}      {first_k(MI, 1):4d}          '
              f'{first_k(MI, 2):4d}')
    pr = run(FRACTAL, L_HEAD, pairs_at=40)['pairs']
    m, blk = pr['map'], pr['block']
    print(f'     pairwise I(radiation : interior) at k = 40: {int((m >= 1).sum())} '
          f'pairs at >= 1 bit, largest {m.max():.0f}; block I = {blk.mean():.2f}')
    cut_at = (10, 20, 30, 40, 50, 55, 60, 65, 70, 80, 90, 100, 110)
    rc = run(FRACTAL, L_HEAD, cut_at=cut_at)
    cuts = rc['cuts']
    print('        k    cut    S')
    for kk in cut_at:
        print(f'     {kk:4d}   {cuts[kk]:4d}  {rc["S"][kk]:4d}')
    gap = max(abs(cuts[kk] - rc['S'][kk]) for kk in cut_at)
    print(f'     |cut - S| at most {gap} bit over {rc["nodes"]} nodes; past N/2 '
          f'the cut is the hole\'s legs — the')
    print('     island, as in part 40. Message recovery at the Page time for')
    print('     an early drop and within a few emissions for a late one, no')
    print('     pairwise wormhole, the cut saturated: nothing changed.')
    print(f'     [{time.time() - t00:.0f}s]')
    print()

    print('[169] the accounting. The Hawking-pair gate of parts 40 to 43 was')
    print('     never needed. With it removed, the horizon qubit carries out')
    print('     whatever entanglement the rule gave it in the layers before it')
    print('     left — or, from a vacuum with a bit across every cut, the')
    print('     cut\'s own bit — and the radiation entropy, the Page-time')
    print('     recovery, the pairwise blindness and the saturated cut are as')
    print('     they were. That is what pair creation was in part 23 as well:')
    print('     the vacuum\'s entanglement across the horizon, split by the')
    print('     flow. The register\'s installed list is now a finite register,')
    print('     one local rule, and a boundary where qubits leave. The static')
    print('     vacuum, radiating one bit forever without storing, is the')
    print('     non-shrinking horizon of part 23 in four lines of code.')

    figure(cur, gated, vac, hp, cuts, 'films/nogate.png')
    print(f'\n     films/nogate.png  ({time.time() - t00:.0f}s)')


if __name__ == '__main__':
    main()
