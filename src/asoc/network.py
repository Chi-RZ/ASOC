"""Snake order and the layer MPOs along it.

An MPS is a pair (sites, log). sites[j] has indices (left bond, physical, right bond)
and the sites follow the snake order (``snake_order``). The value of the MPS is
exp(log) times the contraction of its sites.

A gate group, such as a slice of ``asoc.models.tfim2d.trotter_slices``, is an MPO along
the same order. Every ZZ gate exp(i th ZZ) = sum_a A_a (x) A_a, with
A_0 = sqrt(cos th) 1 and A_1 = sqrt(i sin th) Z, is a line of dimension 2 from its
first to its second site in snake order. The line passes the sites in between as an
identity channel.

The module holds the snake orders, the regrouping of gate slices into MPO layers
(``_regroup``), the folded Pauli basis (``pauli_basis``) and the layer MPOs
(``circuit_mpos``).
"""
from __future__ import annotations

import functools
import itertools
import math

import numpy as np
import torch

__all__ = ["snake_order", "circuit_mpos", "pauli_basis"]


def snake_order(Lx, Ly):
    """Return the sites in MPS order, boustrophedon by columns.

    Columns are taken in order of x, and each column is run through in y, upward for
    even x and downward for odd x. This is the path of the paper for the open lattices
    and the torus alike."""
    return [(x, y) for x in range(Lx)
            for y in (range(Ly) if x % 2 == 0 else range(Ly - 1, -1, -1))]


def _regroup(slices, order, cap):
    """Split each slice's gates into groups with at most ``cap`` gate lines over any bond.

    The bonds are those of the MPS in ``order``. Gates are placed greedily, the longest
    first. The slice's pre goes to its first group and its post to its last."""
    pos = {q: i for i, q in enumerate(order)}
    eye = np.eye(2, dtype=complex)
    out = []
    for sl in slices:
        gates = sorted(sl["gates"], key=lambda g: -abs(pos[g[0]] - pos[g[1]]))
        groups, loads = [], []
        for g in gates:
            lo, hi = sorted((pos[g[0]], pos[g[1]]))
            for grp, load in zip(groups, loads):
                if all(load[b] < cap for b in range(lo, hi)):
                    grp.append(g)
                    for b in range(lo, hi):
                        load[b] += 1
                    break
            else:
                load = [0] * len(order)
                for b in range(lo, hi):
                    load[b] = 1
                groups.append([g])
                loads.append(load)
        if not groups:
            out.append(sl)
            continue
        for i, grp in enumerate(groups):
            out.append({"pre": sl["pre"] if i == 0 else {q: eye for q in sl["pre"]},
                        "post": (sl["post"] if i == len(groups) - 1
                                 else {q: eye for q in sl["post"]}),
                        "gates": grp})
    return out


def _gate_factor(theta):
    """Return f with f[z, a] = A_a(z), for exp(i theta Z Z) = sum_a A_a (x) A_a."""
    z = np.array([1.0, -1.0])
    return np.stack([np.sqrt(complex(np.cos(theta))) * np.ones(2),
                     np.sqrt(1j * np.sin(theta)) * z], axis=1)


I2, X, Y, Z = (np.array(m, dtype=complex) for m in
               ([[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]))


@functools.cache
def pauli_basis(m):
    """Return the unitary 4^m x 4^m matrix T from folded indices to Pauli coefficients.

    Column a of T is vec(sigma_a) / 2^(m/2), where sigma_a runs over the m-site Pauli
    strings and vec is row-major. T maps the folded index (ket, bra) of m lines or
    sites to the Pauli-coefficient index. The result is cached, so treat it as
    read-only."""
    ops = [np.eye(1, dtype=complex)]
    for _ in range(m):
        ops = [np.kron(o, q) for o in ops for q in (I2, X, Y, Z)]
    return np.stack([o.reshape(-1) for o in ops], axis=1) / math.sqrt(2 ** m)


def _to_pauli(W, nlines):
    """Return a folded MPO in the real Pauli basis, as float64 tensors.

    The input is W (x) W*, with every leg a (ket, bra) pair. The physical legs become
    T^dag W T. The bond after site j carries ``nlines[j]`` gate lines and gets T_m on
    its left side and T_m^dag on its right. Every map here preserves Hermiticity, so
    the result is real. The maps are unitary, so the singular values, the RTM row space
    and the fill are unchanged."""
    T1 = pauli_basis(1)
    out = []
    for j, w in enumerate(W):
        w = np.einsum("ox,loir,iy->lxyr", T1.conj(), w, T1)    # T^dag W T
        if j > 0:
            Tm = pauli_basis(nlines[j - 1])
            w = np.einsum("la,loir->aoir", Tm.conj(), w)
        if j < len(W) - 1:
            Tm = pauli_basis(nlines[j])
            w = np.einsum("loir,rb->loib", w, Tm)
        im = np.abs(w.imag).max()
        assert im <= 1e-12 * max(1.0, np.abs(w.real).max()), f"Pauli-basis MPO not real: {im:.1e}"
        out.append(np.ascontiguousarray(w.real))
    return out


def _slice_mpo(sl, order):
    """Return one slice (pre, post, gates) as folded MPO site tensors W[j] (l, o, i, r).

    The MPO is W (x) W* in the real Pauli basis (``_to_pauli``)."""
    pos = {s: k for k, s in enumerate(order)}
    N = len(order)
    lines = []                              # (start, end, theta), start < end in snake order
    for a, b, th in sl["gates"]:
        pa, pb = pos[a], pos[b]
        lines.append((min(pa, pb), max(pa, pb), th))
    # bond j joins sites j and j + 1
    active = [[li for li, (p, q, _) in enumerate(lines) if p <= j < q] for j in range(N)]
    W = []
    for j, s in enumerate(order):
        left = active[j - 1] if j > 0 else []
        right = active[j]
        touch = [li for li, (p, q, _) in enumerate(lines) if p == j or q == j]
        f = {li: _gate_factor(lines[li][2]) for li in touch}
        dl, dr = 2 ** len(left), 2 ** len(right)
        w = np.zeros((dl, 2, 2, dr), dtype=complex)
        pre, post = sl["pre"][s], sl["post"][s]
        for al in itertools.product((0, 1), repeat=len(left)):
            va = dict(zip(left, al))
            for ar in itertools.product((0, 1), repeat=len(right)):
                vb = dict(zip(right, ar))
                if any(va[li] != vb[li] for li in left if li in vb):
                    continue                # a passing line keeps its value
                val = {**va, **vb}
                diag = np.ones(2, dtype=complex)
                for li in touch:
                    diag = diag * f[li][:, val[li]]
                il = int("".join(map(str, al)) or "0", 2)
                ir = int("".join(map(str, ar)) or "0", 2)
                w[il, :, :, ir] = post @ np.diag(diag) @ pre
        wf = np.einsum("aoib,cpjd->acopijbd", w, w.conj())
        W.append(wf.reshape(dl * dl, 4, 4, dr * dr))
    return _to_pauli(W, [len(a) for a in active])


def circuit_mpos(slices, order, *, cap, device="cpu"):
    """Return the MPOs along ``order`` for a list of slices (pre, post, ZZ gates).

    ``_regroup`` splits each slice into groups with at most ``cap`` gate lines over any
    bond. With ``cap`` None there is one MPO per slice. Each group becomes one folded
    MPO W (x) W*, with bond 4 per line, real in the Pauli basis."""
    groups = _regroup(slices, order, cap) if cap is not None else slices
    return [[torch.as_tensor(w, device=device) for w in _slice_mpo(sl, order)]
            for sl in groups]
