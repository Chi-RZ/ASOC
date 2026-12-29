"""Thermal-weighted and ordinary L2BP.

Without truncation both evolve the operator exactly. The thermal weight is a
normalized positive operator."""
import numpy as np
import pytest

from asoc.models.tfim2d import tfim_reference
from thermal_bp import evolve_operator, expect_product, match_beta, thermal_weight
from thermal_bp.thermal import pepo_trace
from thermal_bp.trotter import single_site_pepo

H, J, DT = 3.04438, 1.0, 0.04


@pytest.fixture(scope="module")
def rho_quarter():
    return thermal_weight(3, 3, H, J, 0.5, D_rho=4, dtau=0.01)


def test_weight_normalized(rho_quarter):
    assert abs(pepo_trace(rho_quarter) - 1.0) < 1e-10
    dense = rho_quarter.to_dense([rho_quarter.upper_ind(i, j) for i in range(3) for j in range(3)],
                                 [rho_quarter.lower_ind(i, j) for i in range(3) for j in range(3)])
    w = np.linalg.eigvalsh(0.5 * (dense + dense.conj().T))
    assert w.min() > -1e-10


@pytest.mark.parametrize("weighted", [False, True])
def test_untruncated_is_exact(rho_quarter, weighted):
    exact = tfim_reference(Lx=3, Ly=3, h=H, J=J, dt=DT, n=2, obs_site=(1, 1))
    plus = [[np.array([1.0, 1.0]) / np.sqrt(2)] * 3 for _ in range(3)]
    O = single_site_pepo(3, 3, op="x", site=(1, 1))
    vals = [expect_product(o, plus) for o in
            evolve_operator(O, 3, 3, H, J, DT, 2, D=64, cutoff=1e-14,
                            rho_quarter=rho_quarter if weighted else None)]
    assert np.allclose(np.real(vals), exact[1:], atol=1e-8)


def _exact_beta(L, energy):
    """Return the beta of the dense Gibbs state of the L x L TFIM.

    beta is chosen so that the energy per site equals ``energy``."""
    from scipy.optimize import brentq
    N = L * L
    X, Z, I = np.array([[0, 1], [1, 0.]]), np.diag([1., -1.]), np.eye(2)

    def op(o, s):
        m = np.array([[1.]])
        for k in range(N):
            m = np.kron(m, o if k == s else I)
        return m
    ham = -H * sum(op(X, s) for s in range(N))
    for x in range(L):
        for y in range(L):
            for dx, dy in ((1, 0), (0, 1)):
                if x + dx < L and y + dy < L:
                    ham = ham - J * op(Z, x * L + y) @ op(Z, (x + dx) * L + y + dy)
    w = np.linalg.eigvalsh(ham)

    def e(b):
        p = np.exp(-b * (w - w[0]))
        return float(w @ p / p.sum()) / N
    return brentq(lambda b: e(b) - energy, 1e-6, 5.0)


def test_match_beta_against_exact_gibbs():
    beta = match_beta(3, 3, H, J, -H, D_rho=4, dtau=0.01)
    assert abs(beta - _exact_beta(3, -H)) < 2e-3


def test_match_beta_unreached():
    with pytest.raises(ValueError):
        match_beta(3, 3, H, J, -H, D_rho=4, dtau=0.01, tau_max=0.05)
