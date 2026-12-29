"""Square-lattice transverse-field Ising circuit for the folded snake sweep.

The circuit is made of second-order Trotter steps U(dt) = X(dt/2) ZZ(dt) X(dt/2) on
an open Lx x Ly lattice (``trotter_slices``). The module builds the folded snake
network from them (``tfim_network``), with each step's gates regrouped into MPO layers
along the column snake. It also gives the dense statevector reference for small
lattices (``tfim_reference``).
"""
from __future__ import annotations

import numpy as np
import torch

from ..network import I2, X, circuit_mpos, pauli_basis, snake_order
from . import _on_every_site

__all__ = ["nn_bonds", "trotter_slices", "tfim_network", "tfim_reference"]


# ----------------------------------------------------------------- the gates

def nn_bonds(Lx, Ly):
    return [((x, y), (x + dx, y + dy)) for x in range(Lx) for y in range(Ly)
            for dx, dy in ((1, 0), (0, 1)) if x + dx < Lx and y + dy < Ly]


def _x_rot(a):
    return np.array([[np.cos(a), 1j * np.sin(a)],
                     [1j * np.sin(a), np.cos(a)]], dtype=complex)


def trotter_slices(*, Lx, Ly, h, J, dt, n):
    """Return (slices, plus): the n forward Trotter steps of the folded network.

    The slices run from bottom to top, one per step. A slice is
    {"pre": {s: 2x2}, "post": {s: 2x2}, "gates": [(s, s', theta)]} and acts as
    post . ZZ-gates . pre. ``plus`` is the |+x> vector. The folded sweep applies each
    slice as U (x) U* to vec(rho) and closes on vec(O)."""
    sites = [(x, y) for x in range(Lx) for y in range(Ly)]
    bonds = nn_bonds(Lx, Ly)
    xh = _x_rot(h * dt / 2.0)

    def step():
        return {"pre": {s: xh for s in sites}, "post": {s: xh for s in sites},
                "gates": [(a, b, J * dt) for a, b in bonds]}

    return [step() for _ in range(n)], np.full(2, 2.0 ** -0.5, dtype=complex)


# ------------------------------------------------------- the folded network

def tfim_network(*, Lx, Ly, h, J, dt, n, obs_site, cap=2, device="cpu"):
    """Return (mpos, B0, TK, order) for ``sweep_mpos``, the folded network of n steps.

    The Trotter steps come from ``models.tfim2d.trotter_slices`` and are laid along the
    column snake. Every leg is in the Pauli basis, as in ``digital_network``, so the
    tensors are real float64. Each step's gates are packed greedily, longest first,
    into MPOs with at most ``cap`` gate lines over any bond (``_regroup``).
    The bottom is vec(|+x><+x|) on every site. The top is vec(X) at ``obs_site`` and the
    identity elsewhere."""
    slices, plus = trotter_slices(Lx=Lx, Ly=Ly, h=h, J=J, dt=dt, n=n)
    order = snake_order(Lx, Ly)
    mpos = circuit_mpos(slices, order, cap=cap, device=device)
    bot = np.kron(plus, plus.conj())
    top = {s: (X if s == tuple(obs_site) else I2).T.reshape(4)
           for s in order}
    E = pauli_basis(1)
    bot = E.conj().T @ bot
    top = {s: E.T @ v for s, v in top.items()}
    assert np.abs(bot.imag).max() < 1e-14
    assert max(np.abs(v.imag).max() for v in top.values()) < 1e-14
    bot, top = bot.real, {s: np.ascontiguousarray(v.real) for s, v in top.items()}
    B0 = ([torch.as_tensor(bot.reshape(1, -1, 1).copy(), device=device) for _ in order], 0.0)
    TK = ([torch.as_tensor(top[s].reshape(1, -1, 1).copy(), device=device) for s in order], 0.0)
    return mpos, B0, TK, order


# ------------------------------------------------------------- the reference

def tfim_reference(*, Lx, Ly, h, J, dt, n, obs_site):
    """Return the exact <sigma_x> after k = 0..n steps of the same circuit, shape (n+1,).

    The reference is a dense statevector of 2^(Lx*Ly) entries, with site
    s = ix*Ly + iy and the all-x initial state. It uses the identical Strang split
    U_X(dt/2) U_ZZ(dt) U_X(dt/2), so the only difference from a swept run is the
    absence of compression. It is feasible up to Lx*Ly = 16.
    """
    N = Lx * Ly
    x_half = _x_rot(h * dt / 2.0)
    z = 1.0 - 2.0 * ((np.arange(2 ** N)[:, None] >> np.arange(N - 1, -1, -1)) & 1)
    zz_phase = np.exp(1j * J * dt * sum(z[:, a[0] * Ly + a[1]] * z[:, b[0] * Ly + b[1]]
                                        for a, b in nn_bonds(Lx, Ly)))
    obs_s = obs_site[0] * Ly + obs_site[1]
    psi = np.full(2 ** N, 2.0 ** (-N / 2), dtype=complex)
    out = []
    for _ in range(n + 1):
        flipped = np.moveaxis(psi.reshape([2] * N), obs_s, 0)[::-1]
        out.append(float(np.real(np.vdot(psi, np.moveaxis(flipped, 0, obs_s).reshape(-1)))))
        psi = _on_every_site(x_half, zz_phase * _on_every_site(x_half, psi, N), N)
    return np.array(out)
