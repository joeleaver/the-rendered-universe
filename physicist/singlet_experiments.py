"""Part 35 experiments: the correlation curve, the CHSH sweep, and the
marginal audit.

Like everything in this package, these see only frames and instrument
handles. The flash readout and the CHSH bookkeeping are part 2's, reused
unchanged.
"""
import math

import numpy as np

from physicist.bell_experiments import _read_flash, _chsh, ANGLES_A


def _one_pair(lab, loc_l, loc_r, ta, tb):
    u = lab()
    u.emit_pair(loc_l, loc_r)
    u.set_analyzer(loc_l, ta)
    u.set_analyzer(loc_r, tb)
    u.tick(1)
    f = u.frame()
    return _read_flash(f, loc_l), _read_flash(f, loc_r)


def correlation_curve(lab, loc_l, loc_r, deltas, trials=1500, seed=23):
    """E(delta) = <A B> with the two analyzers delta apart. The absolute
    angle is randomized each trial, so only the relative angle can
    matter. Returns (E, standard error) per delta."""
    rng = np.random.default_rng(seed)
    E, err = [], []
    for delta in deltas:
        prods = []
        for _ in range(trials):
            ta = float(rng.uniform(0.0, 2 * math.pi))
            a, b = _one_pair(lab, loc_l, loc_r, ta, ta + delta)
            if a and b:
                prods.append(a * b)
        prods = np.array(prods, dtype=float)
        E.append(float(prods.mean()))
        err.append(float(prods.std() / math.sqrt(len(prods))))
    return np.array(E), np.array(err)


def chsh_sweep(lab, loc_l, loc_r, offsets, trials=2000, seed=29):
    """|S| as the B analyzers are turned by a common offset phi:
    A in {0, pi/2}, B in {phi, phi + pi/2}. phi = pi/4 is part 2's game."""
    rng = np.random.default_rng(seed)
    out = []
    for phi in offsets:
        tally = {(x, y): [] for x in (0, 1) for y in (0, 1)}
        for _ in range(trials):
            x, y = int(rng.integers(2)), int(rng.integers(2))
            a, b = _one_pair(lab, loc_l, loc_r, ANGLES_A[x],
                             phi + y * math.pi / 2)
            if a and b:
                tally[(x, y)].append(a * b)
        E = {xy: float(np.mean(v)) for xy, v in tally.items()}
        out.append(abs(_chsh(E)))
    return np.array(out)


def marginal_audit(lab, loc_l, loc_r, angles_b, trials=12000, seed=31):
    """Each station's mean outcome, split by ITS OWN setting and by the
    FAR station's setting. No-signaling: the far split must be flat.
    Returns {'A': table, 'B': table} with table[own][far] = (mean, se)."""
    rng = np.random.default_rng(seed)
    rec = {(x, y): [] for x in (0, 1) for y in (0, 1)}
    for _ in range(trials):
        x, y = int(rng.integers(2)), int(rng.integers(2))
        a, b = _one_pair(lab, loc_l, loc_r, ANGLES_A[x], angles_b[y])
        if a and b:
            rec[(x, y)].append((a, b))

    def stat(vals):
        v = np.array(vals, dtype=float)
        return float(v.mean()), float(v.std() / math.sqrt(len(v)))

    table = {'A': {}, 'B': {}}
    for own in (0, 1):
        table['A'][own] = {far: stat([ab[0] for ab in rec[(own, far)]])
                           for far in (0, 1)}
        table['B'][own] = {far: stat([ab[1] for ab in rec[(far, own)]])
                           for far in (0, 1)}
    return table
