# Classical simulation of long-time quench dynamics in two dimensions

Code and figure data for the paper by R. Chi, X.-Y. Ouyang, Y. Yang, L. Lin, and G. K.-L. Chan, [arXiv:2612.46167](https://arxiv.org/abs/2612.46167) (2026).

- **`asoc`**: alternating state–operator compression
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
| `python examples/thermal_bp_tfim2d.py` | 4×4 critical TFIM, ordinary and thermal-weighted L2BP, D = 4 |

Add `--device cuda` for a GPU.

## Layout

| path | what |
|---|---|
| `src/asoc/` | ASOC: network construction, compression, the alternating sweep, the paper's Ising and XY circuits |
| `src/thermal_bp/` | thermal-weighted L2BP: compression, operator evolution, β matching |
| `examples/` | the four runs above |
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
