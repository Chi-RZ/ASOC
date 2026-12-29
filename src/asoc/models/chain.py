"""The 1D mixed-field Ising chain as a folded network for ``sweep_mpos``.

The Hamiltonian is H = J sum_x Z_x Z_{x+1} + hx sum_x X_x + hz sum_x Z_x on an open
chain of L sites. One Strang step,
exp(-i dt/2 (hx X + hz Z)) exp(-i J dt ZZ) exp(-i dt/2 (hx X + hz Z)),
is one MPO along the chain (bond 4 when folded), in the real Pauli basis. The bottom
boundary is vec of the all-+x product state. The top boundary is vec of X on
``obs_site`` and the identity elsewhere. The value is <X_obs(n dt)>.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from ..network import I2, X, Z, circuit_mpos, pauli_basis
from . import _on_every_site

__all__ = ["chain_slices", "chain_network", "chain_reference", "chain_state"]

_PLUS = np.array([1.0, 1.0], dtype=complex) / math.sqrt(2)


def _half_field(hx, hz, dt):
    """Return exp(-i dt/2 (hx X + hz Z))."""
    h = math.hypot(hx, hz)
    if h == 0.0:
        return np.eye(2, dtype=complex)
    a = h * dt / 2
    return math.cos(a) * np.eye(2) - 1j * math.sin(a) * (hx * X + hz * Z) / h


def chain_slices(*, L, J, hx, hz, dt, n):
    """Return n Strang steps as slices {pre, post, gates}, the form ``_slice_mpo`` reads.

    pre and post are exp(-i dt/2 (hx X + hz Z)) on every site. The gates are
    exp(-i J dt Z Z) = exp(i theta ZZ), with theta = -J dt, on every bond."""
    u = _half_field(hx, hz, dt)
    sites = [(x, 0) for x in range(L)]
    gates = [((x, 0), (x + 1, 0), -J * dt) for x in range(L - 1)]
    return [{"pre": {q: u for q in sites}, "post": {q: u for q in sites},
             "gates": list(gates)} for _ in range(n)]


def chain_network(*, L, J, hx, hz, dt, n, obs_site=None, device="cpu"):
    """Return (mpos, B0, TK, order) for ``sweep_mpos``.

    There is one folded MPO per step, in the Pauli basis (float64). ``obs_site``
    defaults to the centre, L // 2."""
    c = L // 2 if obs_site is None else obs_site
    order = [(x, 0) for x in range(L)]
    mpos = circuit_mpos(chain_slices(L=L, J=J, hx=hx, hz=hz, dt=dt, n=n), order,
                        cap=None, device=device)
    E = pauli_basis(1)
    bot = E.conj().T @ np.kron(_PLUS, _PLUS.conj())
    tops = [E.T @ (X if x == c else I2).T.reshape(4) for x in range(L)]
    assert np.abs(bot.imag).max() < 1e-14 and max(np.abs(v.imag).max() for v in tops) < 1e-14
    B0 = ([torch.as_tensor(bot.real.reshape(1, 4, 1).copy(), device=device) for _ in order], 0.0)
    TK = ([torch.as_tensor(np.ascontiguousarray(v.real).reshape(1, 4, 1), device=device)
           for v in tops], 0.0)
    return mpos, B0, TK, order


def chain_state(*, L, J, hx, hz, dt, n):
    """Return the statevector after n Strang steps from the all-+x state.

    Site 0 is the most significant bit. The vector is dense, so L <= ~22."""
    u = _half_field(hx, hz, dt)
    psi = np.ones(2 ** L, dtype=complex) / math.sqrt(2 ** L)
    z = [1 - 2 * ((np.arange(2 ** L) >> (L - 1 - x)) & 1) for x in range(L)]
    phase = np.exp(-1j * J * dt * sum(z[x] * z[x + 1] for x in range(L - 1)))
    for _ in range(n):
        psi = _on_every_site(u, phase * _on_every_site(u, psi, L), L)
    return psi


def chain_reference(*, L, J, hx, hz, dt, n, obs_site=None):
    """Return <X_obs> after n Strang steps, from the statevector."""
    c = L // 2 if obs_site is None else obs_site
    psi = chain_state(L=L, J=J, hx=hx, hz=hz, dt=dt, n=n).reshape([2] * L)
    return float(np.vdot(psi, np.flip(psi, axis=c)).real)
