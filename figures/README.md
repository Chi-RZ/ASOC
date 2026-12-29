# Figures

One folder per figure of the paper, numbered as in the paper. Each folder holds the script and the
data it plots; `paper_style.py` is the style shared by the scripts. The diagrams are PDFs (`figN.pdf`).

```bash
bash figures/make_figures.sh                        # every figure into figures/out/
python3 figures/fig2/fig2.py --out figures/out      # one figure
```

The data are our own calculations.

| figure | what | data |
|---|---|---|
| Fig. 1 | the ASOC schematic | `fig1.pdf` |
| Fig. 2 | ⟨X_c(t)⟩ of the 11×11 critical TFIM: ASOC, PEPS, PEPO, PEPS+PEPO | `asoc_11x11.csv`, `tn_11x11.csv` |
| Fig. 3 | the 11×11 TFIM to Jt = 10 and the thermal value | `asoc_11x11_long.csv`, `gibbs.csv` |
| Fig. 4 | lowest magnon mode of the 97-qubit XY lattice | `asoc.csv`, `tebd.csv`, `omega_gamma.csv`, `../figS8/peps_pepo_97.csv` |
| Fig. 5 | ⟨Z_tot²⟩ on the 7×8 torus, with the χ → ∞ extrapolation | `asoc_final_cut.csv`, `peps_sampled.csv` |
| Fig. 6 | the mixed-field Ising chain: L = 30, diagonal weights, error split | `fig6a_*.csv`, `fig6b_*.csv`, `fig6c_*.csv` |
| Fig. S1 | the ASOC projector | `figS1.pdf` |
| Fig. S2 | twelve-site chain: midpoint errors, error split | `figS2a_*.csv`, `figS2b_*.csv` |
| Fig. S3 | snake order and MPO layers of the 11×11 lattice; the 6×6 TFIM | `snake_layers.json`, `tfim6x6.csv` |
| Fig. S4 | thermal-weighted PEPO compression | `figS4.pdf` |
| Fig. S5 | β matching; ordinary and thermal BP on the 11×11 TFIM | `energy_vs_beta.csv`, `xc_11x11.csv` |
| Fig. S6 | the PEPS+PEPO network | `figS6.pdf` |
| Fig. S7 | the 97-qubit XY lattice: site order, mode profile, MPO layers | `xy97_lattice.json`, `mode_profile.csv` |
| Fig. S8 | PEPS and PEPO on the 97-qubit lattice; truncation weights on 31 qubits | `peps_pepo_97.csv`, `peps_pepo_31.csv`, `exact_31.csv`, `../fig4/*.csv` |
| Fig. S9 | snake order and gate layers on the 7×8 torus | `snake_layers.json` |
| Fig. S10 | the fits in χ behind Fig. 5 | `asoc_final_cut.csv` |
| Fig. S11 | a periodic PEPS amplitude by folding the torus | `figS11.pdf` |
| Fig. S12 | importance sampling of the torus PEPS | `peps_sampled.csv` |
| Fig. S13 | (a) the three networks of A + B − O; (b) PEPS+PEPO on the torus | `abo_lineC_uniform.csv`, `asoc_final_cut.csv`, `peps_sampled.csv` |
