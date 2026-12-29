"""Trotter layers, Hamiltonian and product operators of the 2D ZZ+X TFIM.

    H = -J sum_<ij> Z_i Z_j - h sum_i X_i,
    U(dt) = U_X(dt/2) U_ZZ(dt) U_X(dt/2)   (one PEPO layer, virtual bond 2).

PEPO convention: ``upper_ind_id="k{},{}"`` is the ket and ``lower_ind_id="b{},{}"``
the bra. The dense form is M[k, b] = <k|U|b>.
"""
from __future__ import annotations

from itertools import product as iproduct

import numpy as np
import quimb as qu
import quimb.tensor as qtn
from quimb.tensor.tensor_core import Tensor


def _zz_layer(Lx, Ly, J, dt) -> qtn.PEPO:
    """Return exp(+i J dt sum_<ij> Z_i Z_j) as a PEPO.

    Every bond gate is split in two and applied to the identity. Each site is then
    contracted to one tensor."""
    ham = qtn.LocalHam2D(Lx, Ly, H2=-J * (qu.pauli("Z") & qu.pauli("Z")), H1=None)
    pepo = identity_pepo(Lx, Ly)
    for coo_a, coo_b in ham.terms:
        U = np.reshape(ham.get_gate_expm((coo_a, coo_b), -1j * dt), (2, 2, 2, 2))
        ki, kj = pepo.upper_ind(*coo_a), pepo.upper_ind(*coo_b)
        bi, bj = pepo.lower_ind(*coo_a), pepo.lower_ind(*coo_b)
        tnU = Tensor(data=U, inds=(ki, kj, bi, bj)).split(
            left_inds=(ki, bi), ltags=pepo.site_tag(*coo_a), rtags=pepo.site_tag(*coo_b))
        pepo.gate_inds_with_tn_(inds=(ki, kj), gate=tnU, gate_inds_inner=(bi, bj),
                                gate_inds_outer=(ki, kj))        # pepo <- G pepo
    for i, j in iproduct(range(Lx), range(Ly)):
        pepo ^= pepo.site_tag(i, j)
    return pepo


def build_second_trotter_pepo_zzx(Lx: int, Ly: int, h: float, J: float, dt) -> qtn.PEPO:
    """Return the Strang step U(dt) as a PEPO on the open Lx x Ly lattice.

    U(dt) = exp(+i (dt/2) h sum X) exp(+i J dt sum ZZ) exp(+i (dt/2) h sum X), and
    ``dt`` may be complex (imaginary time). The ZZ layer is exact. The one-site half
    step is cos(a) I + i sin(a) X sign(h), with a = |h| dt / 2."""
    pepo = _zz_layer(Lx, Ly, J, dt)
    omega = abs(h)
    if omega == 0.0:
        x_mat = np.eye(2, dtype=complex)
    else:
        a = omega * dt / 2.0
        c, s = np.cos(a), 1j * np.sin(a) / omega
        x_mat = np.array([[c, s * h], [s * h, c]], dtype=complex)
    for i, j in iproduct(range(Lx), range(Ly)):
        T = pepo[pepo.site_tag(i, j)]
        k_ax = T.inds.index(pepo.upper_ind(i, j))
        b_ax = T.inds.index(pepo.lower_ind(i, j))
        n = T.ndim
        out = list(range(n))
        inp = [n if ax == k_ax else n + 1 if ax == b_ax else ax for ax in out]
        # x_mat[k, k'] T[.., k', .., b', ..] x_mat[b', b]
        T.modify(data=np.einsum(np.asarray(T.data), inp, x_mat, [k_ax, n],
                                x_mat, [n + 1, b_ax], out))
    return pepo


def build_zzx_local_ham(Lx, Ly, h, J):
    """Return the LocalHam2D of the open-boundary TFIM, H = -J sum ZZ - h sum X."""
    return qtn.LocalHam2D(Lx, Ly, H2=-J * (qu.pauli("Z") & qu.pauli("Z")), H1=-h * qu.pauli("X"))


def single_site_pepo(Lx: int, Ly: int, op: str = "x", site=None) -> qtn.PEPO:
    """Return a PEPO with Pauli ``op`` at ``site`` and the identity elsewhere.

    ``site`` defaults to the center."""
    if site is None:
        site = (Lx // 2, Ly // 2)
    ops = [[np.eye(2, dtype=complex) for _ in range(Ly)] for _ in range(Lx)]
    ops[site[0]][site[1]] = np.array(qu.pauli(op.upper()), dtype=complex)   # a writable copy
    return qtn.PEPO_product_operator(ops)


def identity_pepo(Lx: int, Ly: int) -> qtn.PEPO:
    """Return the bond-1 identity PEPO on the Lx x Ly lattice."""
    return qtn.PEPO_product_operator([[np.eye(2, dtype=complex) for _ in range(Ly)]
                                      for _ in range(Lx)])
