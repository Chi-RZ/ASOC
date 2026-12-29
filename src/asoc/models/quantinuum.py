"""The digital quench on a periodic lattice as input for the snake MPS sweep.

The Hamiltonian is H = -J sum_<ij> Z_i Z_j + h sum_i X_i on an Lx x Ly torus, with the
second-order Strang step

    U(dt) = exp(-i h dt/2 sum X) . exp(+i J dt sum ZZ) . exp(-i h dt/2 sum X).

The initial state is the tilted product state (cos(theta/2)|0> + sin(theta/2)|1>)^N.
The observable is O = ((1/N) sum_i Z_i)^2 (``total_sq_mpo``, "S^2"), read through the
folded network Tr(O rho(t)) = <vec O^T| (U (x) U*)^n |vec rho_0>.

Construction: there is one slice per step. The X half-steps are its single-site pre
and post, and the ZZ layer is its gates. The ZZ gates are diagonal, so they commute,
and ``circuit_mpos`` packs them into groups freely, ``cap`` lines per bond, the
wrap-around bonds included. O is the exact bond-3 MPO
W = [[1, 2Z, 1], [0, 1, Z], [0, 0, 1]] / N^(2/N) per site. The folded top is the
per-site transpose of W, flattened.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from ..network import I2, Z, circuit_mpos, pauli_basis, snake_order
from . import _on_every_site

__all__ = ["torus_bonds", "strang_slices", "total_sq_mpo", "digital_network",
           "digital_reference"]

def torus_bonds(Lx, Ly):
    """Return the nearest-neighbour bonds ((x, y), (x', y')) of the Lx x Ly torus.

    Each bond appears once, the wrap-around ones included. Each side must be at least
    3, so that no bond is counted twice."""
    if min(Lx, Ly) < 3:
        raise ValueError("a periodic side shorter than 3 repeats bonds")
    out = []
    for x in range(Lx):
        for y in range(Ly):
            out.append(((x, y), ((x + 1) % Lx, y)))
            out.append(((x, y), (x, (y + 1) % Ly)))
    return out


def strang_slices(*, Lx, Ly, h, J, dt, n):
    """Return n Strang steps as slices {pre, post, gates}.

    pre and post are exp(-i h dt/2 X) on every site. The gates are exp(+i J dt Z Z) on
    every bond, in the gate convention exp(i th ZZ), th = J dt, of
    ``asoc.models.tfim2d.trotter_slices``."""
    c, s = math.cos(h * dt / 2), math.sin(h * dt / 2)
    ux = np.array([[c, -1j * s], [-1j * s, c]])
    sites = [(x, y) for x in range(Lx) for y in range(Ly)]
    gates = [(a, b, J * dt) for a, b in torus_bonds(Lx, Ly)]
    return [{"pre": {q: ux for q in sites}, "post": {q: ux for q in sites},
             "gates": list(gates)} for _ in range(n)]


def total_sq_mpo(N):
    """Return (W, log) with ((1/N) sum Z)^2 = exp(log) * prod_j W[j].

    Each W[j] has indices (l, o, i, r) and bond 3. (sum Z)^2 = N + 2 sum_{i<j} Z_i Z_j
    is counted by a 3-state automaton: 0 means no Z yet, 1 means one Z placed, 2 means
    done. The constant N is spread as 1 per site."""
    w = np.zeros((3, 2, 2, 3), dtype=complex)
    w[0, :, :, 0] = I2
    w[0, :, :, 1] = 2 * Z
    w[0, :, :, 2] = I2
    w[1, :, :, 1] = I2
    w[1, :, :, 2] = Z
    w[2, :, :, 2] = I2
    W = [w.copy() for _ in range(N)]
    W[0] = W[0][:1]
    W[-1] = W[-1][..., 2:]
    return W, -2 * math.log(N)


def digital_network(*, Lx, Ly, h, J, dt, n, theta, cap=2, device="cpu"):
    """Return (mpos, B0, TK, order) for ``sweep_mpos``. The value is <O>, with O
    from ``total_sq_mpo``.

    The slices are grouped ``cap`` lines per bond along the column snake
    (``network.snake_order``, the paper's path through Lx columns of Ly sites).
    B0 = vec rho_0 has bond 1, the n steps enter as U (x) U*, and TK = vec O^T has
    bond 3.

    Every folded leg is in the Pauli basis E = [vec I, vec X, vec Y, vec Z] / sqrt 2.
    The MPOs are E^dag W E (on the bonds too), B0 is E^dag vec rho_0 and TK is
    E^T vec O^T. All of them are real (float64), because rho, U (x) U* and O are
    Hermitian or Hermiticity-preserving. E is unitary, so every truncation is the same
    as in the z basis."""
    order = snake_order(Lx, Ly)
    sl = strang_slices(Lx=Lx, Ly=Ly, h=h, J=J, dt=dt, n=n)
    v = np.array([math.cos(theta / 2), math.sin(theta / 2)], dtype=complex)
    W, log = total_sq_mpo(len(order))
    mpos = circuit_mpos(sl, order, cap=cap, device=device)
    bot = np.kron(v, v.conj())
    top = [np.ascontiguousarray(w.transpose(0, 2, 1, 3)).reshape(w.shape[0], 4, w.shape[3])
           for w in W]
    E = pauli_basis(1)
    bot = E.conj().T @ bot
    top = [np.einsum("xa,lxr->lar", E, t) for t in top]
    assert np.abs(bot.imag).max() < 1e-14 and max(np.abs(t.imag).max() for t in top) < 1e-14
    bot, top = bot.real, [np.ascontiguousarray(t.real) for t in top]
    B0 = ([torch.as_tensor(bot.reshape(1, 4, 1).copy(), device=device) for _ in order], 0.0)
    TK = ([torch.as_tensor(t, device=device) for t in top], log)
    return mpos, B0, TK, order


def digital_reference(*, Lx, Ly, h, J, dt, n, theta):
    """Return <O>(t_k) for k = 0..n, from the statevector (N <= ~24).

    It uses the same Strang step, with O = ((1/N) sum Z)^2 diagonal."""
    N = Lx * Ly
    idx = {(x, y): x * Ly + y for x in range(Lx) for y in range(Ly)}
    bits = (np.arange(2 ** N)[:, None] >> (N - 1 - np.arange(N))) & 1
    z = 1 - 2 * bits                                     # Z eigenvalues, site k = bit k
    zz = sum(z[:, idx[a]] * z[:, idx[b]] for a, b in torus_bonds(Lx, Ly))
    phase = np.exp(1j * J * dt * zz)
    m2 = (z.sum(1) / N) ** 2
    c, s = math.cos(h * dt / 2), math.sin(h * dt / 2)
    ux = np.array([[c, -1j * s], [-1j * s, c]])
    v = np.array([math.cos(theta / 2), math.sin(theta / 2)], dtype=complex)
    psi = v
    for _ in range(N - 1):
        psi = np.kron(psi, v)
    out = [float(np.vdot(psi, m2 * psi).real)]
    for _ in range(n):
        psi = _on_every_site(ux, phase * _on_every_site(ux, psi, N), N)
        out.append(float(np.vdot(psi, m2 * psi).real))
    return np.array(out)
