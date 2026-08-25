"""A physical detector screen: absorbing cells with a thermal microstate.

Part 7's renderer produced clicks by sampling positions from the wave's
intensity — the Born rule, installed. Here the screen is a column of
detector cells, each a physical system with an internal coordinate: a
fill level in [0, 1) that stands for the phase of the cell's own
cycle. A deposit of energy d (in units of the quantum eps) advances
the fill; when the fill crosses 1 the cell clicks and keeps the
remainder. That is all a detector cell does.

Where the fills come from. A detector at equilibrium has its internal
phases spread uniformly (Liouville's theorem on a cycle). This module
does not draw them from a random-number generator: it reads them from
the engine's own thermalized gas — the Critters equilibrium of part 9 —
by combining disjoint groups of gas bits with parity. The gas is at
25% density, so a single bit is far from fair; the parity of 32
independent such bits has bias 0.5^32 ~ 1e-10. The bits of one group
are spread across the whole grid (stride = number of cells), so no
single particle — a few cells of even parity — ever sits inside one
group; contiguous groups measurably fail this. Uniformity and
independence are measured, not assumed (born.py [135]).

Nothing random happens at detection. The randomness of a click is the
detector's pre-existing microstate — a local hidden variable in Bell's
sense — which is exactly why this construction can reproduce intensity
statistics and cannot reproduce Bell correlations (part 35 needed a
quantum register for those).
"""
import numpy as np

BITS = 12          # phase resolution 1/4096
GROUP = 32         # gas bits per parity bit


def gas_phases(grid, n_cells):
    """n_cells fill levels in [0, 1), each the 12-bit parity readout of
    its own disjoint, grid-wide interleaved set of GROUP*BITS gas cells."""
    need = n_cells * BITS * GROUP
    flat = np.asarray(grid, dtype=np.uint8).reshape(-1)
    if flat.size < need:
        raise ValueError(f'gas too small: {flat.size} bits for {need}')
    bits = flat[:need].reshape(BITS * GROUP, n_cells).T.reshape(
        n_cells, BITS, GROUP)
    parity = bits.sum(axis=2) & 1
    weights = (2 ** np.arange(BITS)).astype(np.int64)
    return (parity * weights).sum(axis=1) / float(2 ** BITS)


class ThermalScreen:
    """A column of detector cells fed by a thermal microstate.

    deposits: energy delivered to each cell in one shot, in units of the
    quantum. fills: each cell's phase before the shot. A cell clicks
    once for every whole quantum the deposit completes."""

    def __init__(self, n_cells, quantum):
        self.n = n_cells
        self.quantum = float(quantum)

    def shot(self, deposits, fills):
        total = fills + np.asarray(deposits, dtype=float) / self.quantum
        return np.floor(total).astype(int)


def _validate():
    rng = np.random.default_rng(0)
    # a fair gas gives uniform phases; a 12.5% gas must too, after parity
    for p in (0.5, 0.125):
        g = (rng.random((192, 192)) < p).astype(np.uint8)
        ph = gas_phases(g, 96)
        assert ph.min() >= 0 and ph.max() < 1
        # 96 samples: crude but catches a sign or shape error
        assert abs(ph.mean() - 0.5) < 0.12, ph.mean()
    # the click rule: uniform fills + small deposit -> linear probability
    fills = rng.random(200000)
    scr = ThermalScreen(200000, 1.0)
    for d in (0.02, 0.1, 0.3):
        rate = scr.shot(np.full(200000, d), fills).mean()
        assert abs(rate - d) < 3e-3, (d, rate)


_validate()
