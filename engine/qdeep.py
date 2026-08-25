"""Deep matter, second version: a quantum register.

Part 2's deep pair resolved its two outcomes with an installed formula:
one random draw, B agreeing with A with probability sin^2((ta-tb)/2).
Here the formula is gone. A deep pair is two qubits of an engine-side
register, prepared by local unitary gates and read out by the engine's
one measurement rule. The singlet correlations, the Tsirelson value,
and no-signaling all have to come out of the state.

Engine locality for the register is the rule part 2 already had: a
two-qubit gate can act only on qubits whose loci are within
COHERENCE_LENGTH engine cells of each other. A source whose two ends
are farther apart than that has no entangling gate available; the
best it can do is correlate the ends through a shared classical
variable — a product state with a common polarization angle.

The one installed component: readout. P(outcome) = |amplitude|^2, the
Born rule. It is not derived here; part 11 [37] derived it from
branch-swap symmetry (envariance), and this module installs that
result as the register's readout.

No-signaling is NOT installed. An analyzer rotation on one qubit
commutes with everything done to the other, so each end's marginal is
fixed by its own reduced state whatever the far setting is. The
creator's log computes that; the physicist's audit measures it.

Screen coordinates never enter. Outcomes are flashed into the pixel
field exactly as in part 2, so the physicist's part-2 code runs
unchanged on this engine.
"""
import math

import numpy as np

from engine.deep import COHERENCE_LENGTH, _tordist

# single-qubit gates
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)


def ry(theta):
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def apply_a(psi, U):
    """U on the first qubit; psi is indexed [a, b]."""
    return U @ psi


def apply_b(psi, U):
    return psi @ U.T


def cnot_ab(psi):
    out = psi.copy()
    out[1] = psi[1][::-1]
    return out


def singlet():
    """|01> - |10> over sqrt 2, built from |00> by local gates:
    X on b, H on a, CNOT(a -> b), Z on a."""
    psi = np.zeros((2, 2), dtype=complex)
    psi[0, 0] = 1.0
    psi = apply_b(psi, X)
    psi = apply_a(psi, H)
    psi = cnot_ab(psi)
    psi = apply_a(psi, Z)
    return psi


def product(lam):
    """The separable fallback: both ends polarized along a shared
    classical angle, antiparallel — a source with no entangling gate."""
    ka = ry(lam) @ np.array([1, 0], dtype=complex)
    kb = ry(lam + math.pi) @ np.array([1, 0], dtype=complex)
    return np.outer(ka, kb)


def analyzed(psi, ta, tb):
    """Rotate each end so that a Z readout is a spin measurement along
    the analyzer angle in the x-z plane."""
    return apply_b(apply_a(psi, ry(-ta)), ry(-tb))


def reduced_a(psi):
    return psi @ psi.conj().T


def reduced_b(psi):
    return psi.T @ psi.conj()


def born(psi, rng):
    """The engine's readout. Sequential: end a from its marginal, end b
    from the state conditioned on a. Returns (+1|-1, +1|-1)."""
    p1 = float((np.abs(psi[1]) ** 2).sum())
    ka = int(rng.random() < p1)
    cond = psi[ka]
    cond = cond / np.linalg.norm(cond)
    p1b = float(abs(cond[1]) ** 2)
    kb = int(rng.random() < p1b)
    return (1 - 2 * ka, 1 - 2 * kb)


class QuantumDeepField:
    def __init__(self, substrate, rng):
        self.sub = substrate
        self.rng = rng
        self.pairs = []
        self.trace = []  # engine-side log, for the creator's eyes only

    def emit(self, locus_a, locus_b):
        n = self.sub.n
        d = _tordist(locus_a, locus_b, n)
        if d <= COHERENCE_LENGTH:
            psi, mode = singlet(), 'joint'
        else:
            psi, mode = product(float(self.rng.uniform(0, 2 * math.pi))), \
                'classical'
        self.pairs.append({
            'ends': [tuple(locus_a), tuple(locus_b)],
            'settings': [None, None],
            'psi': psi, 'mode': mode, 'engine_dist': d,
            'resolved': False,
        })

    def set_setting(self, engine_locus, theta):
        """Attach an analyzer setting to the pair end at this locus."""
        n = self.sub.n
        for pair in self.pairs:
            for i, end in enumerate(pair['ends']):
                if not pair['resolved'] and pair['settings'][i] is None \
                        and _tordist(end, engine_locus, n) <= 3:
                    pair['settings'][i] = float(theta)
                    return True
        return False

    def _flash(self, locus, outcome):
        """Write the outcome into the pixel field as a 2x2 flash."""
        g, n, t = self.sub.grid, self.sub.n, self.sub.t
        bright = 1 ^ (t % 2)  # phase-corrected 'lit'
        y, x = locus
        if outcome < 0:
            x += 4
        for dy in (0, 1):
            for dx in (0, 1):
                g[(y + dy) % n, (x + dx) % n] = bright

    def tick(self):
        for pair in self.pairs:
            if pair['resolved'] or None in pair['settings']:
                continue
            (ea, eb), (ta, tb) = pair['ends'], pair['settings']
            a, b = born(analyzed(pair['psi'], ta, tb), self.rng)
            pair['resolved'] = True
            self._flash(ea, a)
            self._flash(eb, b)
            self.trace.append({'ends': (ea, eb),
                               'engine_dist': pair['engine_dist'],
                               'mode': pair['mode'], 'outcomes': (a, b)})


def _validate():
    """The register must reproduce textbook singlet statistics before
    anyone is allowed to measure with it."""
    psi = singlet()
    target = np.array([[0, 1], [-1, 0]], dtype=complex) / math.sqrt(2)
    assert np.allclose(psi, target), 'singlet preparation is wrong'
    for ta, tb in ((0.0, 0.0), (0.3, 1.1), (2.0, 0.4)):
        r = analyzed(psi, ta, tb)
        probs = np.abs(r) ** 2
        E = probs[0, 0] + probs[1, 1] - probs[0, 1] - probs[1, 0]
        assert abs(E + math.cos(ta - tb)) < 1e-12, 'singlet law not reproduced'
    # no-signaling is a property of the algebra, not a tuning
    for tb1, tb2 in ((0.0, 2.2), (math.pi / 4, 3 * math.pi / 4)):
        ra1 = reduced_a(analyzed(psi, 0.7, tb1))
        ra2 = reduced_a(analyzed(psi, 0.7, tb2))
        assert np.allclose(ra1, ra2, atol=1e-15)


_validate()
