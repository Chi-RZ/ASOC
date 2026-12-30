# Classical simulation of long-time quench dynamics in two dimensions

Code and figure data for the paper by R. Chi, X.-Y. Ouyang, Y. Yang, L. Lin, and G. K.-L. Chan, [arXiv:2612.46167](https://arxiv.org/abs/2612.46167) (2026).

- **`asoc`**: alternating state–operator compression
- **`asoc.u1`**: the same in blocks of the U(1) charge, used for the 97-qubit XY runs
- **`thermal_bp`**: thermal-weighted L2BP for PEPO evolution

## Install

```bash
git clone https://github.com/Chi-RZ/asoc.git && cd asoc
pip install -e .
python -m pytest -q
```

Tested with Python 3.11, numpy 2.3.5, scipy 1.17.0, torch 2.10.0, opt_einsum 3.4.0 and cotengra 0.7.5.

## Quick start

```python
from asoc import sweep_mpos
from asoc.models.tfim2d import tfim_network

# 4x4 TFIM at h = 3.04438 J, 10 Trotter steps of J dt = 0.04, <X> at site (2, 2)
mpos, B0, TK, order = tfim_network(Lx=4, Ly=4, h=3.04438, J=1.0, dt=0.04, n=10,
                                   obs_site=(2, 2), cap=2, device="cpu")
value, info = sweep_mpos(mpos, B0, TK, chi=64, sweeps=12, tol=1e-3)
```

`value` is ⟨O⟩(T), read at the end of the last forward sweep. With `tol`, the
sweeps stop once the average overlap over all cuts settles to within `tol`
(the paper uses 10⁻³); the docstring of `sweep_mpos` has the other options.

`sweep_mpos` works for any circuit written as MPO layers between two MPS. The
other circuits of the paper are in `asoc.models` (`chain_network`,
`digital_network`, `xy_network`), each with an exact reference for small sizes.

### U(1) blocks

The XY circuit conserves the particle number. `asoc.u1` uses this together with the
Hermiticity of ρ and O: the folded legs are kept in the basis |a⟩⟨b|, every MPS and MPO is
block sparse under the charge n_ket − n_bra, and only the blocks of charge ≥ 0 are stored
and compressed. The network and the meaning of χ are the same as in `asoc`.

```python
from asoc.models.xy import DIAMOND_97, xy_network_u1
from asoc.u1 import Store, sweep_mpos_u1

mpos, B0, TK, order = xy_network_u1(umin=1, umax=4, vmax=2, n=8)     # 10 sites; 97: **DIAMOND_97
value, info = sweep_mpos_u1(mpos, B0, TK, chi=32, sweeps=12, tol=1e-3)
```

Here `tol` compares the values of successive forward sweeps, the criterion of the paper's
XY runs. The sweep keeps about one message per layer. `Store` says where: on the GPU, in
host memory or in files, with 64, 32, 16 or 12 bits per number. `grow_init_u1` extends a run
to a later time (`examples/asoc_xy_u1.py`).

One RTM compression on the 97-qubit lattice, on one NVIDIA H200 (random messages at full
bond, with the sector sizes found in an XY run):

| | χ = 1024 | χ = 2048 |
|---|---|---|
| `asoc`, time per layer and site | 15 ms | 84 ms |
| `asoc.u1`, time per layer and site | 8.4 ms | 20 ms |
| `asoc`, GPU memory / one stored message (32 bits) | 23 / 1.4 GiB | 90 / 5.5 GiB |
| `asoc.u1`, GPU memory / one stored message (32 bits) | 9 / 0.24 GiB | 28 / 0.8 GiB |

At small χ the blocks bring no speed.

`thermal_bp` evolves the observable itself, as a PEPO in the Heisenberg picture.
The same quench with thermal-weighted L2BP:

```python
import numpy as np
from thermal_bp import match_beta, thermal_weight, evolve_operator, expect_product
from thermal_bp.trotter import single_site_pepo

h, J = 3.04438, 1.0
# the Gibbs state whose energy per site equals that of |+x>, -h; its quarter power is the weight
beta = match_beta(4, 4, h, J, -h, D_rho=8, dtau=0.005)
rho_q = thermal_weight(4, 4, h, J, beta, D_rho=8, dtau=0.005)

# X at site (2, 2), evolved 10 steps of J dt = 0.04 at bond D = 4; <+x|X(t)|+x> after each step
plus = [[np.array([1.0, 1.0]) / np.sqrt(2)] * 4 for _ in range(4)]
O = single_site_pepo(4, 4, op="x", site=(2, 2))
for O_t in evolve_operator(O, 4, 4, h, J, 0.04, 10, D=4, rho_quarter=rho_q):
    print(expect_product(O_t, plus).real)
```

With `rho_quarter=None`, `evolve_operator` uses ordinary L2BP.

## Examples

Each example compares the method with an exact statevector simulation of the
same Trotter circuit.

| command | system |
|---|---|
| `python examples/asoc_chain.py` | 12-site mixed-field Ising chain, T = 3, χ = 16, 32, 64 |
| `python examples/asoc_tfim2d.py` | 4×4 critical TFIM, grown to Jt = 0.96, χ = 64 |
| `python examples/asoc_xy.py` | XY magnon protocol on a 10-site diamond, G(t) to Jt = 1.0, χ = 32 |
| `python examples/asoc_xy_u1.py` | the same in U(1) blocks, Jt = 0.13 to 1.0 |
| `python examples/thermal_bp_tfim2d.py` | 4×4 critical TFIM, ordinary and thermal-weighted L2BP, D = 4 |

Add `--device cuda` for a GPU.

## Layout

| path | what |
|---|---|
| `src/asoc/` | ASOC: network construction, compression, the alternating sweep, the paper's Ising and XY circuits |
| `src/asoc/u1/` | ASOC in U(1) blocks: block tensors, compression, sweep, storage of the messages |
| `src/thermal_bp/` | thermal-weighted L2BP: compression, operator evolution, β matching |
| `examples/` | the five runs above |
| `tests/` | checks against the statevector |
| `figures/` | one folder per figure of the paper, with its data and script; `bash figures/make_figures.sh` draws them all (`figures/README.md`) |

## Citation

```bibtex
@misc{chi2026classical,
  title         = {Classical simulation of long-time quench dynamics in two dimensions},
  author        = {Chi, Runze and Ouyang, Xiao-Yu and Yang, Yilun and Lin, Lin and Chan, Garnet Kin-Lic},
  year          = {2026},
  eprint        = {2612.46167},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph}
}
```

## License

MIT, see `LICENSE`.
