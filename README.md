# AmorphSkin-Q

A 3-qubit model of a PtNi-Se_x amorphous-shell liner, used as a hydrogen-recombination catalyst on the inner wall of steel H2 pipelines, coupled to a synthetic failure-risk benchmark.

Every physical parameter is stored in `src/literature.py` with its value, unit, source, kind and a note. Running `python -m src.literature` writes `data/parameter_provenance.csv`.

## Run (from repo root)

```bash
pip install -r requirements.txt
python -m src.literature     # parameter table + REFERENCES.md + references.bib
python -m src.hamiltonian    # fig1: volcano + trap-type bars
python -m src.quantum_vqe    # fig2 + data/vqe_validation_offline.json (local simulation)
python -m src.failure_ml     # fig3 + data/pipeline_benchmark_metrics.json (synthetic)
# optional, needs QBRAID_API_KEY: see src/qbraid_runner.py
```

## Model in one screen

Qubits (Qiskit little-endian 'q2 q1 q0'): q0, q1 = adjacent H* sites on the liner surface (Tafel recombination partners, H*+H* -> H2); q2 = H in a steel trap (P_ingress, the embrittlement precursor).

- Gas-side chemical potential: μ_gas = ½ kT ln f_H2. The fugacity f uses the Abel-Noble equation, f = p·exp(bp/RT) with b = 15.84 cm³/mol (San Marchi et al. 2007). The ½ is the Sieverts exponent (Callister Eq. 5.16a).
- Surface level: e0 = ΔG_H*(x) + CO poisoning − μ. ΔG_H* runs from −0.35 eV (PtNi) to −0.04 eV (PtNi-Se), from Zeng 2026, Fig. 6h.
- Wet film: μ gets an extra 0.24·f_solv·(1 + 0.48φ) term. The 0.48 is the fractional drop in the water-dissociation barrier (0.50 → 0.26 eV; Zeng, Fig. 6i). ε_r comes from the dew margin, up to ε_water = 78.54 (Gmehling 2019, Table 7.2).
- Trap level: e2 = −E_b(trap) − 0.30·f_solv − μ + 1.42φ + 0.45θ_mod. E_b is taken from literature steel trap energies (Laureys 2020; Findley 2015): 29, 58 and 95 kJ/mol are experimental, 30, 60 and 77 kJ/mol are ab initio values compiled by Laureys. The default trap is the dislocation core (58 kJ/mol).
- Couplings: the Tafel recombination J rises with the Se volcano factor φ and is scaled by (1 − θ_H2S), because H2S is a recombination poison (Callister; Findley). Ingress hopping is suppressed by the shell.
- Observables come from exact diagonalization: P_ingress (trap occupancy), C_tafel and ΔE_solv.

## Key outputs (current run)

| Point | Shell (nm) | E0 (eV) | P_ingress |
|---|---|---|---|
| x = 0 (PtNi energetics, no Se shell) | 0.00 | −1.753 | 0.734 |
| Se0.5 | 0.40 | −1.012 | 0.053 |
| Se1 | 0.70 | −1.033 | 0.013 |
| Se2 (extrapolated) | 1.30 | −1.018 | 0.099 |

- VQE (statevector) matches exact diagonalization to about 1e-11 eV at all four points.
- Physics-driven labels: adding the physics features lifts ROC-AUC only a little (logistic regression 0.788 → 0.799; GBDT 0.777 → 0.797).
- Null test (macro-only labels): no lift, as expected (about 0.60–0.66).
- What-if for X80 at 30% H2: the generator gives 78–85% risk without the Se shell, compared with 4–7% with an Se1 liner. A 500 mg/L inhibitor lowers risk slightly on top of the liner.
- The GBDT does not reproduce the trend with wetness when there is no shell (it predicts falling risk). This is an extrapolation failure of the tree model, which is why figure 3 shows the generator's truth as bars and the model's predictions as diamonds.

## Parameter kinds

| Kind | Count | Examples |
|---|---|---|
| reported | 30 | ΔG_H*, barriers, d-band, shell thickness, U_Ni = 6.4 eV (Zeng); trap energies (Laureys, Findley); D_H in X80 (Cheng); f_ref 106 MPa, 586 MPa yield onset (Harris & Somerday); Abel-Noble b; ε_water; 97% inhibitor efficiency (Ma) |
| derived | 3 | ΔG_H* shift 0.31 eV, d-band shift −0.122 eV, barrier reduction 0.48 |
| standard | 4 | API 5L (46th ed.) SMYS: X52 360, X65 450, X70 485, X80 555 MPa |
| model_estimate | 13 | MU_WET_COEFF 0.24, TRAP_SOLV_COEFF 0.30, LINER_TRAP_COUPLING 1.42, J_TAFEL 0.08/0.48, T_INGRESS 0.26, shell block 0.72, CO terms, H2S_K 10 ppm, INHIB_K 100 mg/L, pipe OD 457 mm, T = 298.15 K |

The model_estimate values are tuning choices. The literature fixes the direction of each effect, not its magnitude.

## What this is and is not

- The 3-qubit Hamiltonian is a minimal lattice-gas/Ising-type model parameterized from DFT numbers. It is not an ab initio electronic-structure calculation. The classical baseline it points to is Zeng's PBE+U (U_Ni = 6.4 eV) + D3 (recorded in the VQE manifest).
- Zeng's ΔG_H* values are for Pt sites on PtNi(-Se) nanowires in electrolyte. Transferring them to a gas-pipeline liner is a hypothesis.
- The failure dataset is synthetic. No PHMSA or field data is used. The coefficients in the label generator are model estimates, and the hoop-stress, fugacity and yield-strength terms follow the literature in form.
- Se2 (x > 1) is extrapolated. Zeng reports shell thickness only for Se0.5 and Se1.
- Shell-thickness values are reported. Vacancy-formation energies are described only qualitatively in Zeng and are not used numerically.
- The IonQ job IDs in the manifest are only for jobs that were submitted separately. The figure-2 data are local simulations.

## Files

- `src/literature.py`: references, parameter table, trap library
- `src/hamiltonian.py`: Hamiltonian, fugacity, solvation and fig1
- `src/quantum_vqe.py`: VQE, readout mitigation, manifest and fig2
- `src/failure_ml.py`: synthetic benchmark, null test, what-if and fig3
- `src/qbraid_runner.py`: hardware submission through qBraid
- `REFERENCES.md`, `references.bib`: ACS-style list and BibTeX, generated from `src/literature.py` (do not edit by hand)
