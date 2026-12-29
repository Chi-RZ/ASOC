"""Thermal-weighted L2BP compression of a PEPO in the Heisenberg picture.

The discarded part Delta O of U^dag O U is weighted by a Gibbs state matched to the
energy of the initial state. The cost is ||rho_beta^{1/4} Delta O rho_beta^{1/4}||_F^2.
The two thermal factors and the three operator layers form five doubled layers. BP
keeps one message per layer on each bond, and the messages give the bond projectors as
in ordinary L2BP. The projectors act on the operator layers only.

    bp_compress  per-tensor L2BP projectors, ordinary or thermal-weighted
    evolve       beta matching, rho_beta^{1/4} by imaginary time, the operator evolution,
                 product-state readout
    thermal      Tr(rho) and Tr(H rho), for the beta matching
    trotter      Strang-step PEPO, local Hamiltonian, product PEPOs
"""
__version__ = "0.1.0"

from .bp_compress import compress_projector_bp  # noqa: F401
from .evolve import imaginary_time, match_beta, thermal_weight, evolve_operator, expect_product  # noqa: F401
