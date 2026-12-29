"""Check that the site order and MPO layers drawn in Figs. S3, S7 and S9 match the package.

The drawn layouts are the "open" entry of figures/figS3/snake_layers.json and the
"torus" entry of figures/figS9/snake_layers.json. The package side is
asoc.network.snake_order and _regroup at two gate lines per MPS bond, for one Trotter
step of the open 11x11 TFIM and of the 7x8 torus (Lx = 8, Ly = 7). Fig. S7 draws
figures/figS7/xy97_lattice.json and mode_profile.csv; the package side is asoc.models.xy
on the 97-qubit lattice."""
import csv
import json
from pathlib import Path

import pytest

from asoc.models import xy
from asoc.models.quantinuum import strang_slices
from asoc.models.tfim2d import trotter_slices
from asoc.network import _regroup, snake_order

FIGURES = Path(__file__).resolve().parents[1] / "figures"
CAP = 2


def layout(slices, Lx, Ly, pbc):
    order = snake_order(Lx, Ly)
    groups = _regroup(slices, order, CAP)
    return {"shape": [Lx, Ly], "pbc": pbc, "cap": CAP,
            "order": [list(q) for q in order],
            "groups": [[[list(u), list(v), float(theta)] for u, v, theta in g["gates"]]
                       for g in groups]}


@pytest.mark.parametrize("fig, key", [("figS3", "open"), ("figS9", "torus")])
def test_figure_layout_matches_package(fig, key):
    if fig == "figS3":
        slices, _ = trotter_slices(Lx=11, Ly=11, h=3.04438, J=1.0, dt=0.04, n=1)
        expected = layout(slices, 11, 11, False)
    else:
        expected = layout(strang_slices(Lx=8, Ly=7, h=2.0, J=1.0, dt=0.25, n=1), 8, 7, True)
    frozen = json.loads((FIGURES / fig / "snake_layers.json").read_text())[key]
    assert {k: frozen[k] for k in expected} == expected


def test_figS7_lattice_matches_package():
    drawn = json.loads((FIGURES / "figS7" / "xy97_lattice.json").read_text())
    coords = [tuple(q) for q in drawn["sites"]]
    sites = xy.diamond(**xy.DIAMOND_97)
    order = xy.diagonal_snake(sites)
    assert set(coords) == set(sites)
    assert [coords[k] for k in drawn["mps_order"]] == order

    # each drawn bond is [site, site, matching, MPO layer], layers counted from 1
    matching = {frozenset(b): name for name, bonds in xy.bond_groups(sites).items() for b in bonds}
    in_figure = {frozenset((coords[i], coords[j])): (name, layer)
                 for i, j, name, layer in drawn["bonds"]}
    layers = xy.step_layers(sites, order, xy.DT)
    in_package = {frozenset((a, b)): (matching[frozenset((a, b))], k + 1)
                  for k, gates in enumerate(layers[:max(v[1] for v in in_figure.values())])
                  for a, b, _ in gates}
    assert in_figure == in_package

    f = xy.magnon_mode(sites)[0]
    with open(FIGURES / "figS7" / "mode_profile.csv") as fh:
        profile = [float(r["f_j"]) for r in csv.DictReader(fh)]
    assert max(abs(f[s] - x) for s, x in zip(order, profile)) < 1e-9
