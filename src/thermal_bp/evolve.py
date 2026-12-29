"""Thermal-weighted PEPO evolution of an observable, and its readout.

* ``match_beta`` finds the beta at which the imaginary-time state has a given energy
  per site, that of the initial state.
* ``thermal_weight`` builds rho_beta^{1/4} by imaginary-time Strang steps from the
  identity, each compressed by ordinary L2BP and trace-normalized. The weight is the
  state at tau = beta / 4.
* ``evolve_operator`` applies O <- U^dag O U, one second-order Trotter step at a time,
  compressed to bond D by L2BP projectors. The projectors are ordinary (Frobenius norm
  of the discarded part) or, given ``rho_quarter``, thermal-weighted (the norm
  ||rho^{1/4} Delta O rho^{1/4}||_F, with the weight fixed throughout).
* ``expect_product`` returns <psi|O|psi> for a product state psi, exactly or by
  boundary contraction. The thermal weight enters only the compression.

The model is H = -J sum_<ij> Z_i Z_j - h sum_i X_i on an open lattice
(``trotter.build_second_trotter_pepo_zzx``).
"""
from __future__ import annotations

import autoray as ar
import numpy as np
import quimb.tensor as qtn

from .bp_compress import compress_projector_bp
from .thermal import pepo_expect_ham_env, pepo_trace
from .trotter import build_second_trotter_pepo_zzx, build_zzx_local_ham, identity_pepo

__all__ = ["imaginary_time", "match_beta", "thermal_weight", "evolve_operator", "expect_product"]


def imaginary_time(Lx, Ly, h, J, *, steps, D_rho, dtau, cutoff=1e-12, chi=None):
    """Yield (tau, rho) after each of ``steps`` imaginary-time steps.

    Each step sets rho <- L2BP_{D_rho}(U(-i dtau) rho), then divides rho by Tr(rho) and
    equalizes the norms, so that rho(tau) ~ exp(-tau H) / Tr. ``chi`` is the boundary
    bond of the trace (None: exact, for small lattices)."""
    U = build_second_trotter_pepo_zzx(Lx, Ly, h, J, dt=-1j * dtau)
    rho = identity_pepo(Lx, Ly)
    for step in range(1, steps + 1):
        rho = compress_projector_bp(U.apply(rho, contract=False), max_bond=D_rho, cutoff=cutoff)
        rho = rho / pepo_trace(rho, max_bond=chi, mode="src" if chi else "mps")
        rho.equalize_norms_()
        yield step * dtau, rho


def match_beta(Lx, Ly, h, J, energy, *, D_rho, dtau, tau_max=1.0, cutoff=1e-12, chi=None):
    """Return beta such that the imaginary-time state has energy per site ``energy``.

    The energy per site is Tr(H rho) / Tr(rho) / N for rho(beta) from
    ``imaginary_time``, with the same arguments. ``energy`` is that of the initial
    state (-h for |+x> everywhere). The energy is read after every step from tau = 0,
    where it is 0, until it falls below ``energy``. beta is then interpolated linearly
    between the last two steps.

    Raises ValueError if ``energy`` is not reached by ``tau_max``. Pass the result to
    ``thermal_weight`` with the same D_rho, dtau, cutoff and chi."""
    ham = build_zzx_local_ham(Lx, Ly, h, J)
    n = Lx * Ly
    taus, energies = [0.0], [0.0]
    for tau, rho in imaginary_time(Lx, Ly, h, J, steps=int(round(tau_max / dtau)), D_rho=D_rho,
                                   dtau=dtau, cutoff=cutoff, chi=chi):
        e = pepo_expect_ham_env(rho, ham, max_bond=chi) / pepo_trace(rho, max_bond=chi)
        taus.append(tau)
        energies.append(float(np.real(e)) / n)
        if energies[-1] < energy:
            return float(np.interp(energy, energies[-2:][::-1], taus[-2:][::-1]))
    raise ValueError(f"energy per site {energy} not reached by tau = {tau_max} "
                     f"(last {energies[-1]:.6f})")


def thermal_weight(Lx, Ly, h, J, beta, *, D_rho, dtau, cutoff=1e-12, chi=None):
    """Return rho_beta^{1/4}, the trace-normalized imaginary-time state at beta / 4.

    The state is taken at the step nearest to beta / 4, and at least one step."""
    n_quarter = max(1, int(round((beta / 4) / dtau)))
    for _, rho in imaginary_time(Lx, Ly, h, J, steps=n_quarter, D_rho=D_rho, dtau=dtau,
                                 cutoff=cutoff, chi=chi):
        pass
    rq = rho.copy()
    return rq / pepo_trace(rq, max_bond=chi)


def evolve_operator(O, Lx, Ly, h, J, dt, steps, *, D, cutoff=1e-10, rho_quarter=None,
                    reduce_opts=None, device=None, bp_info=None):
    """Yield O(t_k) for k = 1..steps, evolving O <- U^dag O U.

    Each second-order Trotter step advances by ``dt``. The product is applied
    uncontracted and compressed to bond ``D`` by L2BP projectors. Without
    ``rho_quarter`` this is ordinary L2BP. With it, it is the thermal-weighted L2BP of
    the (rho^{1/4})^dag O rho^{1/4} sandwich.

    Options:

    - ``cutoff`` (default 1e-10): the relative discarded squared weight at which the
      projectors truncate.
    - ``rho_quarter`` (default None): the thermal weight rho_beta^{1/4}.
    - ``device`` (default None): "cuda" or any torch device runs on a GPU in
      complex128. None or "cpu" uses numpy.
    - ``reduce_opts`` (default None): as in quimb, e.g. {"method": "svd"} on a GPU.
    - ``bp_info`` (default None): a dict that receives each step's BP convergence.
    """
    U = build_second_trotter_pepo_zzx(Lx, Ly, h=h, J=J, dt=dt)
    Udag = build_second_trotter_pepo_zzx(Lx, Ly, h=h, J=J, dt=-dt)
    rho_q = None
    if rho_quarter is not None:
        rho_q = rho_quarter.copy()
        if rho_q.max_bond() > 1:                  # gauge the fixed weight once
            gauges = {}
            rho_q.gauge_all_simple_(gauges=gauges)
            rho_q.gauge_simple_insert(gauges)
            rho_q.equalize_norms_()
    if device not in (None, "cpu"):
        import torch

        def to_device(tn):
            tn = tn.copy()
            tn.apply_to_arrays(lambda x: torch.as_tensor(np.asarray(x), device=device,
                                                         dtype=torch.complex128))
            return tn

        U, Udag, O = map(to_device, (U, Udag, O))
        if rho_q is not None:
            rho_q = to_device(rho_q)
    for _ in range(steps):
        evolved = Udag.apply(O, contract=False).apply(U, contract=False)
        O = compress_projector_bp(evolved, max_bond=D, cutoff=cutoff, rho_quarter=rho_q,
                                  reduce_opts=reduce_opts, bp_info=bp_info)
        yield O


def expect_product(O, states, *, max_bond=None):
    """Return <psi|O|psi> for the product state psi = (x) states[i][j] and a PEPO O.

    Each states[i][j] is a 2-vector. O has the dense form O[k, b] = <k|O|b> and may be
    in numpy or on a GPU. conj(psi) is put on every ket leg and psi on every bra leg.
    The scalar network is then contracted on the host, exactly (``max_bond`` None) or
    by boundary MPS of bond ``max_bond``."""
    tn = O.copy()
    tn.apply_to_arrays(ar.to_numpy)
    for i in range(O.Lx):
        for j in range(O.Ly):
            v = np.asarray(states[i][j], dtype=complex)
            tn |= qtn.Tensor(v.conj(), inds=(O.upper_ind(i, j),), tags=(O.site_tag(i, j),))
            tn |= qtn.Tensor(v, inds=(O.lower_ind(i, j),), tags=(O.site_tag(i, j),))
    if max_bond is None:
        out = tn.contract(all)
    else:
        for i in range(O.Lx):
            for j in range(O.Ly):
                tn.contract_tags_(O.site_tag(i, j))
        out = tn.contract_boundary(max_bond=max_bond, cutoff=0.0)
    return complex(np.asarray(out.data if hasattr(out, "data") else out).reshape(()))
