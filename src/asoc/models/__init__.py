"""The circuits of the paper as folded snake networks.

Each model also has an exact statevector reference for small sizes.

    chain       1D mixed-field Ising chain (open, Strang steps)
    tfim2d      open square-lattice TFIM: Trotter slices and the folded network
                (``tfim_network``)
    quantinuum  the digital ZZ+X quench on a periodic lattice, <Z_tot^2>
    xy          the magnon protocol on a diamond-shaped XY lattice, G(t) of the lowest mode
"""
import numpy as np


def _on_every_site(u, psi, n):
    """Return (u (x) u (x) ... (x) u) psi for a statevector psi of n qubits."""
    p = psi.reshape([2] * n)
    for k in range(n):
        p = np.moveaxis(np.tensordot(u, p, axes=([1], [k])), 0, k)
    return p.reshape(-1)
