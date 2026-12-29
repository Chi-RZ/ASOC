"""Alternating state-operator compression (ASOC).

The package contracts the folded spacetime network <<O| W_K ... W_1 |rho_0>> in the
real Pauli basis along time, with snake-ordered MPS boundaries. The gates of each
Trotter step are grouped into MPO layers along the snake. A first pass by successive
deterministic compression (SDC) is followed by alternating forward and backward
sweeps. Each sweep compresses every layer against the opposite boundary by its reduced
transition matrix (RTM). The result is the overlap <<O|rho_K>> at the final cut of the
last forward sweep.

    network   snake order, gate grouping into MPO layers, Pauli basis
    compress  RTM compression (one zip per layer), SDC, zip-up, kernels
    sweep     the alternating sweep (sweep_mpos), circuit growth (grow_init),
              the overlap of two MPS (pair)
    models    chain (1D mixed-field Ising), tfim2d (open square-lattice TFIM),
              quantinuum (periodic-lattice digital quench), xy (magnon protocol
              on the diamond-shaped XY lattice), each with an exact reference
"""
__version__ = "0.1.0"

from .network import snake_order, circuit_mpos, pauli_basis  # noqa: F401
from .compress import apply_compress, sdc_compress  # noqa: F401
from .sweep import sweep_mpos, grow_init, pair  # noqa: F401
