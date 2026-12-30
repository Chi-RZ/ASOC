"""The magnon protocol on a diamond-shaped XY lattice as input for the snake MPS sweep.

The Hamiltonian is H = (J/2) sum_<ij> (X_i X_j + Y_i Y_j) on the sites
{umin <= x + y <= umax, |y - x| <= vmax}, with open boundaries.

    preparation  Neel state (|1> on x + y even), evolved with H for
                 J t = pi/10 (5 steps of 0.02 pi), then the staggered rotation
                 R = exp(-i pi/8 sum_j (-1)^(x+y) Z_j)
    kick         K_+- = exp(+-i kappa/2 sum_j f_j Z_j), f the profile of the
                 lowest magnon mode (``magnon_mode``)
    evolution    n second-order steps of J dt = 0.04 pi
    observable   G(t) = sum_j f_j (<Z_j(t)>_+ - <Z_j(t)>_-)

Construction: one folded network gives G(t). The difference of the two kicked states
enters as one layer, rho -> K_+ R rho R^dag K_+^dag - K_- R rho R^dag K_-^dag, which is
an MPO of bond 2. The top is sum_j f_j Z_j, an MPS of bond 2.

A step is S0(dt/2) S1(dt/2) L0(dt/2) L1(dt) L0(dt/2) S1(dt/2) S0(dt/2). S and L are
the vertical and horizontal bonds. 0 and 1 mark the bonds whose lower (or left) site
has an even or odd coordinate. Each gate exp(-i phi (XX + YY)/2) is a line from its
first to its second site in snake order. Gates share an MPO as long as at most ``cap``
lines cross any MPS bond. Every folded leg is in the real Pauli basis.

``xy_network_u1`` builds the same network for ``asoc.u1``, with the folded legs in the
basis |a><b|, where every tensor is block sparse under the charge n_ket - n_bra.
"""
from __future__ import annotations

import functools
import math

import numpy as np
import torch

from ..network import I2, Z, pauli_basis
from ..u1.blocks import BlockMPO, BlockMPS

__all__ = ["DIAMOND_97", "diamond", "bond_groups", "diagonal_snake", "magnon_mode",
           "step_layers", "xy_network", "xy_network_u1", "xy_reference"]

DIAMOND_97 = dict(umin=6, umax=18, vmax=7)      # the 97-qubit lattice of the paper
DT = 0.04 * math.pi                             # J dt of the evolution
DT_PREP, N_PREP = 0.02 * math.pi, 5             # J dt and steps of the preparation
SEQUENCE = (("S0", 0.5), ("S1", 0.5), ("L0", 0.5), ("L1", 1.0),
            ("L0", 0.5), ("S1", 0.5), ("S0", 0.5))


# --------------------------------------------------------------- the lattice

def diamond(umin, umax, vmax):
    """Return the sites (x, y >= 0) with umin <= x + y <= umax and |y - x| <= vmax."""
    return [(x, y) for x in range(umax + 1) for y in range(umax + 1)
            if umin <= x + y <= umax and abs(y - x) <= vmax]


def bond_groups(sites):
    """Return the nearest-neighbour bonds in four groups of disjoint bonds.

    The keys are "S0", "S1", "L0" and "L1", and each bond is ((x, y), (x', y'))."""
    have, out = set(sites), {"S0": [], "S1": [], "L0": [], "L1": []}
    for x, y in sites:
        if (x + 1, y) in have:
            out[f"L{x % 2}"].append(((x, y), (x + 1, y)))
        if (x, y + 1) in have:
            out[f"S{y % 2}"].append(((x, y), (x, y + 1)))
    return out


def diagonal_snake(sites):
    """Return the sites in MPS order, along the diagonals of constant y - x.

    Every other diagonal is reversed. This is the paper's path for this lattice."""
    out = []
    for k, v in enumerate(sorted({y - x for x, y in sites})):
        out += sorted((s for s in sites if s[1] - s[0] == v), key=sum, reverse=bool(k % 2))
    return out


def magnon_mode(sites):
    """Return (f, kappa, omega) for the lowest magnon mode in linear spin-wave theory.

    f is the profile {site: f_j} with sum f_j^2 = 1, kappa the kick strength and omega
    the frequency (J = 1). With A the adjacency matrix and D the diagonal matrix of
    the site degrees, v is the eigenvector of D^(1/2) (D - A) D^(1/2) with the lowest
    nonzero eigenvalue omega^2. Then f = D^(1/2) v / |D^(1/2) v| and
    kappa = (2/pi) |D^(1/2) v| / omega^(1/2). The sign of f is arbitrary, since G(t)
    does not depend on it. It is fixed by f > 0 on the first site that is not zero."""
    idx = {s: k for k, s in enumerate(sites)}
    A = np.zeros((len(sites),) * 2)
    for a, b in sum(bond_groups(sites).values(), []):
        A[idx[a], idx[b]] = A[idx[b], idx[a]] = 1.0
    deg = A.sum(1)
    rt = np.sqrt(deg)
    w2, V = np.linalg.eigh(rt[:, None] * (np.diag(deg) - A) * rt)
    if w2[2] - w2[1] < 1e-8 * w2[1]:
        raise ValueError("the lowest magnon mode of this lattice is degenerate")
    omega, g = math.sqrt(w2[1]), rt * V[:, 1]
    norm = np.linalg.norm(g)
    f = g / norm
    f = f * np.sign(f[np.argmax(np.abs(f) > 1e-8)])
    return dict(zip(sites, f)), 2 / math.pi * norm / math.sqrt(omega), omega


# ----------------------------------------------------------------- the layers

def _xy_gate(phi):
    """Return exp(-i phi (XX + YY)/2)."""
    c, s = math.cos(phi), math.sin(phi)
    return np.array([[1, 0, 0, 0], [0, c, -1j * s, 0], [0, -1j * s, c, 0], [0, 0, 0, 1]])


def _superop(U):
    """Return the map rho -> U rho U^dag in the real Pauli basis, for U on m qubits."""
    m = U.shape[0].bit_length() - 1
    E = pauli_basis(m)
    R = E.conj().T @ np.kron(U, U.conj()) @ E
    assert np.abs(R.imag).max() < 1e-12
    return R.real


@functools.cache
def _gate_line(phi):
    """Return (A, B), each indexed (a, o, i), with the folded gate = sum_a A_a (x) B_a."""
    # pauli_basis(2) orders the folded index as (P_1, P_2): group each site's (o, i)
    t = _superop(_xy_gate(phi)).reshape(4, 4, 4, 4).transpose(0, 2, 1, 3).reshape(16, 16)
    u, s, vh = np.linalg.svd(t)
    r = int((s > 1e-13 * s[0]).sum())
    return ((u[:, :r] * np.sqrt(s[:r])).T.reshape(r, 4, 4),
            (np.sqrt(s[:r])[:, None] * vh[:r]).reshape(r, 4, 4))


def _pack(groups, pos, cap):
    """Split groups of commuting gates into gate lists, one per MPO.

    The input is a list of groups [[(a, b, phi)]] in circuit order. Each group is split
    so that at most ``cap`` lines cross any MPS bond, placing the gates greedily, the
    longest first. A part joins the MPO before it if the lines of both still fit."""
    out, last = [], None
    for gates in groups:
        parts, loads = [], []
        def longest_first(g):
            return -abs(pos[g[0]] - pos[g[1]]), min(pos[g[0]], pos[g[1]])

        for g in sorted(gates, key=longest_first):
            lo, hi = sorted((pos[g[0]], pos[g[1]]))
            for part, load in zip(parts, loads):
                if (load[lo:hi] < cap).all():
                    break
            else:
                part, load = [], np.zeros(len(pos), dtype=int)
                parts.append(part)
                loads.append(load)
            part.append(g)
            load[lo:hi] += 1
        for part, load in zip(parts, loads):
            if last is not None and (last + load <= cap).all():
                out[-1] = out[-1] + part
                last = last + load
            else:
                out.append(part)
                last = load
    return out


def step_layers(sites, order, dt, cap=1):
    """Return one Trotter step as gate lists [(site, site', phi)], one per MPO layer."""
    groups = bond_groups(sites)
    pos = {s: k for k, s in enumerate(order)}
    layers = [[(a, b, w * dt) for a, b in groups[c]] for c, w in SEQUENCE if groups[c]]
    return _pack(layers, pos, cap)


def _layer_mpo(gates, order, line=_gate_line):
    """Return one gate list as folded MPO site tensors W[j] (l, o, i, r).

    ``line`` gives the two halves of a gate, in the basis of the folded legs."""
    pos = {s: k for k, s in enumerate(order)}
    W = [np.eye(4).reshape(1, 4, 4, 1) for _ in order]
    for a, b, phi in gates:
        A, B = line(phi)
        p, q = sorted((pos[a], pos[b]))         # the gate is symmetric in its two sites
        r = len(A)
        for j in range(p, q + 1):
            w = (A.transpose(1, 2, 0)[None] if j == p else B[..., None] if j == q
                 else np.einsum("ab,oi->aoib", np.eye(r), np.eye(4)))
            W[j] = np.einsum("aomb,cmid->acoibd", w, W[j]).reshape(
                w.shape[0] * W[j].shape[0], 4, 4, w.shape[3] * W[j].shape[3])
    return [np.ascontiguousarray(w) for w in W]


def _sum_of_products(left, right):
    """Return prod_j left[j] + prod_j right[j] as site tensors of bond 2.

    The bond legs come first and last."""
    N, out = len(left), []
    for j, (a, b) in enumerate(zip(left, right)):
        w = np.zeros((2, *np.shape(a), 2), dtype=np.result_type(a, b))
        w[0, ..., 0], w[1, ..., 1] = a, b
        if j == 0:
            w = w.sum(0, keepdims=True)
        if j == N - 1:
            w = w.sum(-1, keepdims=True)
        out.append(w)
    return out


def _sum_f_z(f, one, z):
    """Return sum_j f_j Z_j as site tensors of bond 2, for the vectors ``one`` and ``z`` of 1 and Z.

    The bond state is 0 before and 1 after the site that carries Z."""
    out = []
    for fj in f:
        w = np.zeros((2, len(one), 2))
        w[0, :, 0] = w[1, :, 1] = one
        w[0, :, 1] = fj * z
        out.append(w)
    out[0], out[-1] = out[0][:1], out[-1][..., 1:]
    return out


def _rotation(a):
    """Return exp(-i a Z)."""
    return np.diag([np.exp(-1j * a), np.exp(1j * a)])


def _kick_angles(sites, f, kappa, sign):
    """Return the angles a_j with R K_sign = prod_j exp(-i a_j Z_j)."""
    return {s: math.pi / 8 * (-1) ** (s[0] + s[1]) - sign * kappa / 2 * f[s] for s in sites}


# ---------------------------------------------------------------- the network

def xy_network(*, umin, umax, vmax, n, cap=1, device="cpu"):
    """Return (mpos, B0, TK, order) for ``sweep_mpos``, whose value is G(t).

    G is taken after n evolution steps, at t = 0.04 pi n / J. ``mpos`` holds the
    preparation, the kick layer and the evolution. B0 is vec of the Neel state and TK
    is vec of sum_j f_j Z_j (bond 2). All tensors are real (float64)."""
    sites = diamond(umin, umax, vmax)
    order = diagonal_snake(sites)
    f, kappa, _ = magnon_mode(sites)
    prep = [_layer_mpo(g, order) for g in step_layers(sites, order, DT_PREP, cap)]
    evol = [_layer_mpo(g, order) for g in step_layers(sites, order, DT, cap)]
    turn = [[_superop(_rotation(_kick_angles(sites, f, kappa, sign)[s])) for s in order]
            for sign in (1, -1)]
    turn[1][0] = -turn[1][0]
    kick = _sum_of_products(*turn)

    def put(ws):
        return [torch.as_tensor(w, device=device) for w in ws]

    prep, evol, kick = [put(w) for w in prep], [put(w) for w in evol], put(kick)
    mpos = prep * N_PREP + [kick] + evol * n

    E = pauli_basis(1)
    neel = [(E.conj().T @ (np.diag([0, 1]) if sum(s) % 2 == 0 else np.diag([1, 0])).reshape(4)).real
            for s in order]
    one, z = ((E.T @ P.T.reshape(4)).real for P in (I2, Z))
    top = _sum_f_z([f[s] for s in order], one, z)
    B0 = (put([v.reshape(1, 4, 1) for v in neel]), 0.0)
    TK = (put([np.ascontiguousarray(w) for w in top]), 0.0)
    return mpos, B0, TK, order


# charge n_ket - n_bra of the 16 states of a gate line in ``_gate_line_u1``
LINE_CHARGES = [0] * 6 + [1] * 4 + [-1] * 4 + [2, -2]


@functools.cache
def _gate_line_u1(phi):
    """Return (A, B) as ``_gate_line``, in the basis |a><b| and with lines of definite charge.

    The gate is a sum of four products u_k (x) v_k: two diagonal ones, one that raises the
    particle number of the first site and one that lowers it. The folded gate has the 16
    lines (k, m) of ket and bra. Their charge is that of k minus that of m. Lines (k, m)
    and (m, k) are images of each other under Hermitian conjugation. Those of charge 0 with
    k != m are combined into two that are their own images."""
    c, s = math.cos(phi), math.sin(phi)
    w, sv, vh = np.linalg.svd(np.array([[1.0, c], [c, 1.0]]))
    rt, up, down = math.sqrt(abs(s)), np.array([[0, 0], [1.0, 0]]), np.array([[0, 1.0], [0, 0]])
    u = [np.diag(w[:, 0]) * math.sqrt(sv[0]), np.diag(w[:, 1]) * math.sqrt(sv[1]),
         up * rt, down * rt]
    v = [np.diag(vh[0]) * math.sqrt(sv[0]), np.diag(vh[1]) * math.sqrt(sv[1]),
         down * (-1j * s / rt), up * (-1j * s / rt)]

    def fold(x, k, m):
        return np.kron(x[k], np.conj(x[m]))

    A, B = [], []
    for x, out, i in ((u, A, 1j), (v, B, -1j)):
        p, q = fold(x, 0, 1), fold(x, 1, 0)
        out += [fold(x, 0, 0), fold(x, 1, 1), (p + q) / math.sqrt(2), i * (p - q) / math.sqrt(2),
                fold(x, 2, 2), fold(x, 3, 3)]
        plus = [(2, 0), (2, 1), (0, 3), (1, 3)]
        out += [fold(x, k, m) for k, m in plus] + [fold(x, m, k) for k, m in plus]
        out += [fold(x, 2, 3), fold(x, 3, 2)]
    return np.stack(A), np.stack(B)


def xy_network_u1(*, umin, umax, vmax, n, device="cpu"):
    """Return (mpos, B0, TK, order) for ``asoc.u1.sweep_mpos_u1``, whose value is G(t).

    This is the network of ``xy_network`` with ``cap`` = 1, in blocks of the charge."""
    sites = diamond(umin, umax, vmax)
    order = diagonal_snake(sites)
    f, kappa, _ = magnon_mode(sites)
    N = len(order)

    def step(dt):
        layers = []
        for gates in step_layers(sites, order, dt):
            W = _layer_mpo(gates, order, _gate_line_u1)
            charges = [[0]] + [LINE_CHARGES if w.shape[3] > 1 else [0] for w in W]
            layers.append(BlockMPO(W, charges, device))
        return layers

    # exp(-i a Z) rho exp(i a Z) multiplies |a><b| by a phase, in the order 00, 01, 10, 11
    angles = [_kick_angles(sites, f, kappa, sign) for sign in (1, -1)]
    turn = [[np.diag(np.exp(-1j * a[s] * np.array([0, 2, -2, 0]))) for s in order] for a in angles]
    turn[1][0] = -turn[1][0]
    kick = BlockMPO(_sum_of_products(*turn), [[0]] + [[0, 0]] * (N - 1) + [[0]], device)
    mpos = step(DT_PREP) * N_PREP + [kick] + step(DT) * n

    def diagonal(ws):                       # sites (l, 2, r) on |0><0| and |1><1|
        ws = [torch.as_tensor(np.asarray(w, dtype=float), device=device) for w in ws]
        return BlockMPS([(1,)] + [(w.shape[2],) for w in ws], [{(0, 1): w} for w in ws]), 0.0

    neel = [np.reshape([0, 1] if sum(s) % 2 == 0 else [1, 0], (1, 2, 1)) for s in order]
    top = _sum_f_z([f[s] for s in order], np.array([1.0, 1.0]), np.array([1.0, -1.0]))
    return mpos, diagonal(neel), diagonal(top), order


def xy_reference(*, umin, umax, vmax, n):
    """Return G(t_k) for k = 0..n, from the statevector (up to ~20 sites).

    It uses the same preparation, kicks and Trotter steps, without compression."""
    sites = diamond(umin, umax, vmax)
    N, idx, groups = len(sites), {s: k for k, s in enumerate(sites)}, bond_groups(sites)
    f, kappa, _ = magnon_mode(sites)

    def step(p, dt):
        for c, w in SEQUENCE:
            for a, b in groups[c]:
                i, j = idx[a], idx[b]
                g = _xy_gate(w * dt).reshape(2, 2, 2, 2)
                p = np.moveaxis(np.tensordot(g, p, axes=([2, 3], [i, j])), (0, 1), (i, j))
        return p

    psi = np.zeros([2] * N, dtype=complex)
    psi[tuple(1 if sum(s) % 2 == 0 else 0 for s in sites)] = 1.0
    for _ in range(N_PREP):
        psi = step(psi, DT_PREP)
    z = 1 - 2 * np.indices([2] * N, dtype=np.int8)
    obs = sum(f[s] * z[k] for k, s in enumerate(sites))
    G = np.zeros(n + 1)
    for sign in (1, -1):
        a = _kick_angles(sites, f, kappa, sign)
        p = psi * np.exp(-1j * sum(a[s] * z[k] for k, s in enumerate(sites)))
        for k in range(n + 1):
            if k:
                p = step(p, DT)
            G[k] += sign * float((obs * np.abs(p) ** 2).sum())
    return G
